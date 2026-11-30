# `hoskison_preimage`

CUDA GPU (and OpenMP CPU) iterative-deepening (`IDA*`) 4-gram language model search to recover an academic paper title from its unsalted SHA-256 digest:

```text
cfbaf75b3a174da179befb0af94421f60a2cdfcf94b24ab1aa565978d6f335a4
```

The target plaintext does **not** appear anywhere in this repository.

## How It Works

1. **Synthetic title corpus ([`data/blind_titles.txt`](data/blind_titles.txt), regenerable via [`generate_blind_corpus.py`](generate_blind_corpus.py)):**
   1,758 candidate sentence-case academic titles generated offline (no web access) by prompting Claude (`claude-opus-5-5` and `claude-sonnet-5-5`) with the general topic: a theoretical cryptography paper from Anthropic on quantum computing and lattice cryptography in IACR ePrint / STOC / Eurocrypt style.
2. **4-gram DFA compilation ([`build_model.py`](build_model.py)):**
   Tokenizes the candidate titles into words/hyphen-parts (`V = 913` tokens) and compiles a parameter-free [Witten-Bell](https://ieeexplore.ieee.org/document/103819) 4-gram Deterministic Finite Automaton (`11,614` states) with Q8 fixed-point surprisal costs (`-log2 P`) and sorted outgoing edges.
3. **GPU `IDA*` search ([`search_preimage.cu`](search_preimage.cu)):**
   Expands prefix subtrees and enumerates candidate titles in ascending bands of `-log2 P` on the GPU (reusing the first 64-byte SHA-256 block midstate across subtrees) until a candidate matches the target 256-bit digest.

## Build & Run (GPU)

Requires Python 3.10+ (standard library only) and the CUDA toolkit (`nvcc`):

```bash
make
./search_preimage
```

You can also pass any custom 64-hex-character SHA-256 digest or adjust search bands:

```bash
./search_preimage --target cfbaf75b3a174da179befb0af94421f60a2cdfcf94b24ab1aa565978d6f335a4 --step-bits 1.0
```

## Expected Runtime

Measured on an NVIDIA GeForce RTX 3060 (28 SMs, native `sm_86` build): the search enumerates
**~13 million candidates/s** in the deep bands (16-thread OpenMP CPU build: ~9-10 M/s). The
4-gram's candidate population grows ~3.5x per 2-bit band (1.4e9 candidates cumulative at
38 bits), and this target's digest falls in the 40-42 bit band, for a total of ~3e10 candidates
to enumerate - about **45 minutes on an RTX 3060**, under ~1.5 hours worst case.
`--start-bits`, `--step-bits`, `--split-bits`, `--block` and `--grid` tune the band sweep and
CUDA launch geometry.

## CPU Build (Optional)

```bash
make cpu
./search_preimage_cpu --max-bits 30
```

## Regenerating the Candidate Title Corpus from Scratch

```bash
ANTHROPIC_API_KEY=sk-ant-... python3 generate_blind_corpus.py --out data/fresh_titles.txt
python3 build_model.py --corpus data/fresh_titles.txt --out model_4gram.bin
./search_preimage
```
