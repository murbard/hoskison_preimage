#!/usr/bin/env python3
"""
Compiles a plain-text corpus of candidate titles (`data/blind_titles.txt`) into a
compact, exact 4-gram Witten-Bell Deterministic Finite Automaton (`model_4gram.bin`)
with Q8 fixed-point surprisal costs (1 bit = 256 units) for GPU/CPU IDA* search.

Zero target information: neither the target title nor its hash appears in this script.
"""

import argparse
import collections
import math
import os
import re
import struct
from typing import Dict, List, Tuple

TOKEN_RE = re.compile(r" ?[A-Za-z]+|-[A-Za-z]+| ?[0-9]+|[\s\S]")
BOS1, BOS2, BOS3, STOP = "<BOS1>", "<BOS2>", "<BOS3>", "<STOP>"
Q8_SCALE = 256.0  # 1 bit = 256 integer cost units


def tokenize(s: str) -> List[str]:
    toks = TOKEN_RE.findall(s)
    assert "".join(toks) == s
    return toks


def to_q8(prob: float) -> int:
    if prob <= 0.0:
        return 65535
    return min(65535, max(0, int(round(-math.log2(prob) * Q8_SCALE))))


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile 4-gram Witten-Bell DFA for GPU/CPU cracker.")
    parser.add_argument("--corpus", default="data/blind_titles.txt", help="Input candidate titles file")
    parser.add_argument("--out", default="model_4gram.bin", help="Output compiled binary DFA")
    args = parser.parse_args()

    with open(args.corpus, encoding="utf-8") as fp:
        titles = list(dict.fromkeys(ln.strip() for ln in fp if len(ln.strip()) >= 20))

    seqs = [tokenize(t) + [STOP] for t in titles]
    nonstop_vocab = sorted({tok for seq in seqs for tok in seq if tok != STOP})
    V = len(nonstop_vocab)  # Non-STOP tokens: indices 0 .. V-1
    tok_to_id = {t: i for i, t in enumerate(nonstop_vocab)}

    c4: Dict[Tuple[str, str, str], Dict[str, int]] = collections.defaultdict(lambda: collections.defaultdict(int))
    c3: Dict[Tuple[str, str], Dict[str, int]] = collections.defaultdict(lambda: collections.defaultdict(int))
    c2: Dict[Tuple[str], Dict[str, int]] = collections.defaultdict(lambda: collections.defaultdict(int))
    c1: Dict[str, int] = collections.defaultdict(int)

    for seq in seqs:
        pad = [BOS3, BOS2, BOS1] + seq
        for i in range(3, len(pad)):
            w = pad[i]
            c4[(pad[i - 3], pad[i - 2], pad[i - 1])][w] += 1
            c3[(pad[i - 2], pad[i - 1])][w] += 1
            c2[(pad[i - 1],)][w] += 1
            c1[w] += 1

    tot_c1 = sum(c1.values())

    def wb_step(cnt_dict: Dict[str, int] | None, w: str, bp: float) -> float:
        if not cnt_dict:
            return bp
        n = sum(cnt_dict.values())
        u = len(cnt_dict)
        return (cnt_dict.get(w, 0) + u * bp) / (n + u)

    def prob_wb(w: str, h_tuple: Tuple[str, ...]) -> float:
        pu = c1[w] / tot_c1
        if len(h_tuple) == 0:
            return pu
        pb = wb_step(c2.get((h_tuple[-1],)), w, pu)
        if len(h_tuple) == 1:
            return pb
        pt = wb_step(c3.get((h_tuple[-2], h_tuple[-1])), w, pb)
        if len(h_tuple) == 2:
            return pt
        return wb_step(c4.get((h_tuple[-3], h_tuple[-2], h_tuple[-1])), w, pt)

    def backoff_alpha(h_tuple: Tuple[str, ...]) -> float:
        alpha = 1.0
        if len(h_tuple) >= 1 and (h_tuple[-1],) in c2:
            d2 = c2[(h_tuple[-1],)]
            n2, u2 = sum(d2.values()), len(d2)
            alpha *= u2 / (n2 + u2)
        if len(h_tuple) >= 2 and (h_tuple[-2], h_tuple[-1]) in c3:
            d3 = c3[(h_tuple[-2], h_tuple[-1])]
            n3, u3 = sum(d3.values()), len(d3)
            alpha *= u3 / (n3 + u3)
        if len(h_tuple) >= 3 and (h_tuple[-3], h_tuple[-2], h_tuple[-1]) in c4:
            d4 = c4[(h_tuple[-3], h_tuple[-2], h_tuple[-1])]
            n4, u4 = sum(d4.values()), len(d4)
            alpha *= u4 / (n4 + u4)
        return alpha

    # Enumerate all exact suffix-closed DFA states:
    # State 0 is initial state (BOS3, BOS2, BOS1); state 1 is empty/unigram root ()
    state_list: List[Tuple[str, ...]] = [(BOS3, BOS2, BOS1), ()]
    state_set = set(state_list)
    for k1 in sorted(c2.keys()):
        if k1 not in state_set:
            state_list.append(k1)
            state_set.add(k1)
    for k2 in sorted(c3.keys()):
        if k2 not in state_set:
            state_list.append(k2)
            state_set.add(k2)
    for k3 in sorted(c4.keys()):
        if k3 not in state_set:
            state_list.append(k3)
            state_set.add(k3)

    state_to_id = {st: idx for idx, st in enumerate(state_list)}
    num_states = len(state_list)
    assert num_states < 65535, f"Too many states for uint16: {num_states}"

    def next_state_id(h_tuple: Tuple[str, ...], w_tok: str) -> int:
        cand = (h_tuple + (w_tok,))[-3:]
        while cand:
            if cand in state_to_id:
                return state_to_id[cand]
            cand = cand[1:]
        return state_to_id[()]

    # Sort global unigram fallback tokens (0 .. V-1) by ascending unigram cost
    unigram_items = []
    for tok in nonstop_vocab:
        tid = tok_to_id[tok]
        u_cost = to_q8(c1[tok] / tot_c1)
        ns = next_state_id((), tok)
        unigram_items.append((u_cost, tid, ns))
    unigram_items.sort(key=lambda x: (x[0], x[1]))
    # Map original tok_id -> sorted unigram rank 0..V-1 for compact bitmask indexing
    tid_to_urank = {tid: rank for rank, (_, tid, _) in enumerate(unigram_items)}

    bitmap_words = (V + 31) // 32
    c2_keys_sorted = sorted(c2.keys())
    c2_to_bmidx = {k1: i + 1 for i, k1 in enumerate(c2_keys_sorted)}  # 0 = empty bitmap (no seen tokens)
    bitmaps: List[List[int]] = [[0] * bitmap_words]
    for k1 in c2_keys_sorted:
        bm = [0] * bitmap_words
        for w in c2[k1]:
            if w != STOP:
                ur = tid_to_urank[tok_to_id[w]]
                bm[ur >> 5] |= 1 << (ur & 31)
        bitmaps.append(bm)

    # Build per-state metadata and flat sorted seen-edge array
    state_records = []
    edge_tok = []
    edge_cost = []
    edge_next = []

    for st in state_list:
        stop_c = to_q8(prob_wb(STOP, st))
        bo_c = to_q8(backoff_alpha(st))
        last_k1 = (st[-1],) if len(st) >= 1 else None
        bm_idx = c2_to_bmidx.get(last_k1, 0) if last_k1 else 0

        seen_words = [w for w in c2.get(last_k1, ()) if w != STOP] if last_k1 else []
        edges = []
        for w in seen_words:
            tid = tok_to_id[w]
            c_q8 = to_q8(prob_wb(w, st))
            ns = next_state_id(st, w)
            edges.append((c_q8, tid, ns))
        edges.sort(key=lambda x: (x[0], x[1]))

        e_off = len(edge_tok)
        for c_q8, tid, ns in edges:
            edge_tok.append(tid)
            edge_cost.append(c_q8)
            edge_next.append(ns)
        state_records.append((stop_c, bo_c, bm_idx, e_off, len(edges)))

    with open(args.out, "wb") as fp:
        fp.write(
            struct.pack(
                "<IIIIIIII",
                0x34474446,  # Magic 'FG4\x34'
                V,
                num_states,
                len(edge_tok),
                len(bitmaps),
                bitmap_words,
                int(Q8_SCALE),
                0,
            )
        )
        # Vocabulary strings (0 .. V-1)
        for tok in nonstop_vocab:
            b = tok.encode("utf-8")
            assert len(b) < 64
            fp.write(struct.pack("<B", len(b)) + b)

        # Sorted unigram fallback table (V entries: uint16 u_cost, uint16 tok_id, uint16 next_state, uint16 pad)
        for u_cost, tid, ns in unigram_items:
            fp.write(struct.pack("<HHHH", u_cost, tid, ns, 0))

        # Seen-token bitmaps (len(bitmaps) * bitmap_words uint32)
        for bm in bitmaps:
            fp.write(struct.pack(f"<{bitmap_words}I", *bm))

        # State table (num_states entries: uint16 stop_c, uint16 bo_c, uint16 bm_idx, uint16 n_edges, uint32 e_off)
        for stop_c, bo_c, bm_idx, e_off, n_ed in state_records:
            fp.write(struct.pack("<HHHH I", stop_c, bo_c, bm_idx, n_ed, e_off))

        # Seen edges (len(edge_tok) entries: uint16 cost, uint16 tok_id, uint16 next_state, uint16 pad)
        for tid, c_q8, ns in zip(edge_tok, edge_cost, edge_next):
            fp.write(struct.pack("<HHHH", c_q8, tid, ns, 0))

    print(
        f"Compiled {len(titles)} titles -> {args.out}: "
        f"V={V} tokens, {num_states} DFA states, {len(edge_tok)} sorted edges "
        f"({os.path.getsize(args.out) / 1024:.1f} KB)"
    )


if __name__ == "__main__":
    main()
