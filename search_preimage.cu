/*
 * search_preimage.cu
 *
 * Iterative-deepening (IDA*) 4-gram language model search on CUDA GPU (or OpenMP CPU).
 * Enumerates candidate academic paper titles in ascending order of Witten-Bell
 * surprisal (-log2 P, in Q8 fixed-point where 1 bit = 256 units) and checks each
 * candidate's FIPS 180-4 SHA-256 digest against the target hash.
 *
 * Build (GPU):  nvcc -O3 search_preimage.cu -o search_preimage
 * Build (CPU):  g++ -O3 -fopenmp -x c++ search_preimage.cu -o search_preimage_cpu
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <algorithm>
#include <vector>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#define HD_INLINE __host__ __device__ __forceinline__
#else
#ifdef _OPENMP
#include <omp.h>
#endif
#define HD_INLINE inline
#endif

static const char *DEFAULT_TARGET_HEX =
    "cfbaf75b3a174da179befb0af94421f60a2cdfcf94b24ab1aa565978d6f335a4";

struct UnigramItem {
    uint16_t u_cost;
    uint16_t tok_id;
    uint16_t next_state;
    uint16_t pad;
};

struct StateRec {
    uint16_t stop_cost;
    uint16_t bo_cost;
    uint16_t bm_idx;
    uint16_t n_edges;
    uint32_t e_off;
};

struct EdgeRec {
    uint16_t cost;
    uint16_t tok_id;
    uint16_t next_state;
    uint16_t pad;
};

struct TokBytes {
    uint8_t len;
    char    str[31];
};

struct PrefixTask {
    uint16_t state;
    uint16_t cost;
    uint16_t len;
    uint16_t pad;
    uint8_t  bytes[88];
};

#ifdef __CUDACC__
__constant__ uint32_t d_sha_k[64] = {
    0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U, 0x3956c25bU, 0x59f111f1U, 0x923f82a4U, 0xab1c5ed5U,
    0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U, 0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U,
    0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU, 0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
    0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U, 0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U,
    0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U, 0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U,
    0xa2bfe8a1U, 0xa81a664bU, 0xc24b8b70U, 0xc76c51a3U, 0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
    0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U, 0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
    0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U, 0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U
};
#endif

static const uint32_t h_sha_k[64] = {
    0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U, 0x3956c25bU, 0x59f111f1U, 0x923f82a4U, 0xab1c5ed5U,
    0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U, 0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U,
    0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU, 0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
    0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U, 0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U,
    0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U, 0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U,
    0xa2bfe8a1U, 0xa81a664bU, 0xc24b8b70U, 0xc76c51a3U, 0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
    0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U, 0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
    0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U, 0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U
};

HD_INLINE uint32_t rotr32(uint32_t x, int n) {
    return (x >> n) | (x << (32 - n));
}

HD_INLINE void sha256_block(uint32_t st[8], const uint8_t blk[64]) {
    uint32_t w[16];
    #pragma unroll
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)blk[i * 4 + 0] << 24) |
               ((uint32_t)blk[i * 4 + 1] << 16) |
               ((uint32_t)blk[i * 4 + 2] <<  8) |
               ((uint32_t)blk[i * 4 + 3]);
    }
    uint32_t a = st[0], b = st[1], c = st[2], d = st[3];
    uint32_t e = st[4], f = st[5], g = st[6], h = st[7];

    #ifdef __CUDA_ARCH__
    const uint32_t *sha_k = d_sha_k;
    #else
    const uint32_t *sha_k = h_sha_k;
    #endif
    #pragma unroll
    for (int i = 0; i < 64; i++) {
        uint32_t wi;
        if (i < 16) {
            wi = w[i];
        } else {
            uint32_t w15 = w[(i - 15) & 15];
            uint32_t w2  = w[(i -  2) & 15];
            uint32_t s0  = rotr32(w15, 7) ^ rotr32(w15, 18) ^ (w15 >> 3);
            uint32_t s1  = rotr32(w2, 17) ^ rotr32(w2, 19) ^ (w2  >> 10);
            wi = w[i & 15] + s0 + w[(i - 7) & 15] + s1;
            w[i & 15] = wi;
        }
        uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + sha_k[i] + wi;
        uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    st[0] += a; st[1] += b; st[2] += c; st[3] += d;
    st[4] += e; st[5] += f; st[6] += g; st[7] += h;
}

HD_INLINE bool check_sha256_with_midstate(
    const uint8_t *buf, int len,
    const uint32_t *mid64, bool has_mid64,
    const uint32_t target[8]
) {
    uint32_t st[8];
    int offset = 0;
    if (has_mid64 && len >= 64) {
        #pragma unroll
        for (int i = 0; i < 8; i++) st[i] = mid64[i];
        offset = 64;
    } else {
        st[0] = 0x6a09e667U; st[1] = 0xbb67ae85U; st[2] = 0x3c6ef372U; st[3] = 0xa54ff53aU;
        st[4] = 0x510e527fU; st[5] = 0x9b05688cU; st[6] = 0x1f83d9abU; st[7] = 0x5be0cd19U;
    }

    while (len - offset >= 64) {
        sha256_block(st, buf + offset);
        offset += 64;
    }

    uint8_t tail[64];
    int rem = len - offset;
    for (int i = 0; i < 64; i++) tail[i] = 0;
    for (int i = 0; i < rem; i++) tail[i] = buf[offset + i];
    tail[rem] = 0x80U;

    uint64_t bit_len = (uint64_t)len * 8ULL;
    if (rem >= 56) {
        sha256_block(st, tail);
        for (int i = 0; i < 64; i++) tail[i] = 0;
    }
    for (int i = 0; i < 8; i++) {
        tail[56 + i] = (uint8_t)(bit_len >> (56 - i * 8));
    }
    sha256_block(st, tail);

    for (int i = 0; i < 8; i++) {
        if (st[i] != target[i]) return false;
    }
    return true;
}

struct StackFrame {
    uint16_t state;
    uint16_t cost;
    uint16_t pos;
    uint16_t idx;
    uint8_t  phase; // 0 = seen edges, 1 = unseen unigrams
};

HD_INLINE uint64_t search_subtree(
    const PrefixTask &task,
    uint32_t min_cost,
    uint32_t max_cost,
    uint32_t V,
    uint32_t bm_words,
    const TokBytes * __restrict__ vocab,
    const UnigramItem * __restrict__ unigrams,
    const uint32_t * __restrict__ bitmaps,
    const StateRec * __restrict__ states,
    const EdgeRec * __restrict__ edges,
    const uint32_t target[8],
    int * __restrict__ found_flag,
    char * __restrict__ found_out
) {
    uint8_t buf[256];
    for (int i = 0; i < task.len; i++) buf[i] = task.bytes[i];

    uint32_t mid64[8];
    int mid64_depth = -1;
    if (task.len >= 64) {
        mid64[0] = 0x6a09e667U; mid64[1] = 0xbb67ae85U; mid64[2] = 0x3c6ef372U; mid64[3] = 0xa54ff53aU;
        mid64[4] = 0x510e527fU; mid64[5] = 0x9b05688cU; mid64[6] = 0x1f83d9abU; mid64[7] = 0x5be0cd19U;
        sha256_block(mid64, buf);
        mid64_depth = 0;
    }

    StackFrame stk[28];
    int sp = 0;
    stk[0] = {task.state, task.cost, task.len, 0, 0};

    // Check STOP at root of subtree
    uint64_t checked = 0;
    {
        uint32_t sc = (uint32_t)task.cost + states[task.state].stop_cost;
        if (sc > min_cost && sc <= max_cost) {
            checked++;
            if (check_sha256_with_midstate(buf, task.len, mid64, mid64_depth >= 0, target)) {
                #ifdef __CUDA_ARCH__
                if (atomicCAS(found_flag, 0, 1) == 0)
                #else
                bool win = false;
                #ifdef _OPENMP
                #pragma omp critical
                #endif
                { if (*found_flag == 0) { *found_flag = 1; win = true; } }
                if (win)
                #endif
                {
                    for (int i = 0; i < task.len; i++) found_out[i] = (char)buf[i];
                    found_out[task.len] = '\0';
                }
                return checked;
            }
        }
    }

    while (sp >= 0) {
        if (*found_flag) return checked;
        if (mid64_depth > sp) mid64_depth = -1;

        StackFrame &fr = stk[sp];
        const StateRec &st = states[fr.state];
        uint32_t rem = max_cost - fr.cost;

        if (fr.phase == 0) {
            if (fr.idx < st.n_edges) {
                const EdgeRec &ed = edges[st.e_off + fr.idx];
                fr.idx++;
                if (ed.cost > rem) {
                    fr.phase = 1;
                    fr.idx = 0;
                    continue;
                }
                const TokBytes &tb = vocab[ed.tok_id];
                int npos = fr.pos + tb.len;
                if (npos <= 220) {
                    for (int i = 0; i < tb.len; i++) buf[fr.pos + i] = (uint8_t)tb.str[i];
                    uint32_t ncost = (uint32_t)fr.cost + ed.cost;
                    bool just_crossed = (mid64_depth < 0 && npos >= 64);
                    if (just_crossed) {
                        mid64[0] = 0x6a09e667U; mid64[1] = 0xbb67ae85U; mid64[2] = 0x3c6ef372U; mid64[3] = 0xa54ff53aU;
                        mid64[4] = 0x510e527fU; mid64[5] = 0x9b05688cU; mid64[6] = 0x1f83d9abU; mid64[7] = 0x5be0cd19U;
                        sha256_block(mid64, buf);
                        mid64_depth = sp + 1;
                    }
                    uint32_t stop_tot = ncost + states[ed.next_state].stop_cost;
                    if (stop_tot > min_cost && stop_tot <= max_cost) {
                        checked++;
                        if (check_sha256_with_midstate(buf, npos, mid64, mid64_depth >= 0, target)) {
                            #ifdef __CUDA_ARCH__
                            if (atomicCAS(found_flag, 0, 1) == 0)
                            #else
                            bool win = false;
                            #ifdef _OPENMP
                            #pragma omp critical
                            #endif
                            { if (*found_flag == 0) { *found_flag = 1; win = true; } }
                            if (win)
                            #endif
                            {
                                for (int i = 0; i < npos; i++) found_out[i] = (char)buf[i];
                                found_out[npos] = '\0';
                            }
                            return checked;
                        }
                    }
                    if (sp + 1 < 27 && ncost < max_cost) {
                        sp++;
                        stk[sp] = {ed.next_state, (uint16_t)ncost, (uint16_t)npos, 0, 0};
                    } else if (just_crossed) {
                        mid64_depth = -1;
                    }
                }
                continue;
            } else {
                fr.phase = 1;
                fr.idx = 0;
            }
        }

        // Phase 1: unseen unigrams (globally sorted by ascending u_cost)
        if (st.bo_cost > rem || fr.idx >= V) {
            sp--;
            continue;
        }
        uint32_t max_u = rem - st.bo_cost;
        const uint32_t *bm = bitmaps + (size_t)st.bm_idx * bm_words;
        bool pushed = false;
        while (fr.idx < V) {
            uint32_t u_idx = fr.idx++;
            const UnigramItem &ui = unigrams[u_idx];
            if (ui.u_cost > max_u) {
                fr.idx = (uint16_t)V;
                break;
            }
            if ((bm[u_idx >> 5] >> (u_idx & 31)) & 1U) continue;

            const TokBytes &tb = vocab[ui.tok_id];
            int npos = fr.pos + tb.len;
            if (npos <= 220) {
                for (int i = 0; i < tb.len; i++) buf[fr.pos + i] = (uint8_t)tb.str[i];
                uint32_t ncost = (uint32_t)fr.cost + st.bo_cost + ui.u_cost;
                bool just_crossed = (mid64_depth < 0 && npos >= 64);
                if (just_crossed) {
                    mid64[0] = 0x6a09e667U; mid64[1] = 0xbb67ae85U; mid64[2] = 0x3c6ef372U; mid64[3] = 0xa54ff53aU;
                    mid64[4] = 0x510e527fU; mid64[5] = 0x9b05688cU; mid64[6] = 0x1f83d9abU; mid64[7] = 0x5be0cd19U;
                    sha256_block(mid64, buf);
                    mid64_depth = sp + 1;
                }
                uint32_t stop_tot = ncost + states[ui.next_state].stop_cost;
                if (stop_tot > min_cost && stop_tot <= max_cost) {
                    checked++;
                    if (check_sha256_with_midstate(buf, npos, mid64, mid64_depth >= 0, target)) {
                        #ifdef __CUDA_ARCH__
                        if (atomicCAS(found_flag, 0, 1) == 0)
                        #else
                        bool win = false;
                        #ifdef _OPENMP
                        #pragma omp critical
                        #endif
                        { if (*found_flag == 0) { *found_flag = 1; win = true; } }
                        if (win)
                        #endif
                        {
                            for (int i = 0; i < npos; i++) found_out[i] = (char)buf[i];
                            found_out[npos] = '\0';
                        }
                        return checked;
                    }
                }
                if (sp + 1 < 27 && ncost < max_cost) {
                    sp++;
                    stk[sp] = {ui.next_state, (uint16_t)ncost, (uint16_t)npos, 0, 0};
                    pushed = true;
                    break;
                } else if (just_crossed) {
                    mid64_depth = -1;
                }
            }
        }
        if (!pushed && fr.idx >= V) {
            sp--;
        }
    }
    return checked;
}

#ifdef __CUDACC__
__global__ void search_kernel(
    const PrefixTask * __restrict__ tasks,
    uint32_t n_tasks,
    uint32_t * __restrict__ next_task_idx,
    uint32_t min_cost,
    uint32_t max_cost,
    uint32_t V,
    uint32_t bm_words,
    const TokBytes * __restrict__ vocab,
    const UnigramItem * __restrict__ unigrams,
    const uint32_t * __restrict__ bitmaps,
    const StateRec * __restrict__ states,
    const EdgeRec * __restrict__ edges,
    uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3,
    uint32_t t4, uint32_t t5, uint32_t t6, uint32_t t7,
    int * __restrict__ found_flag,
    char * __restrict__ found_out,
    unsigned long long * __restrict__ total_checked
) {
    uint32_t target[8] = {t0, t1, t2, t3, t4, t5, t6, t7};
    uint64_t local_checked = 0;
    while (!(*found_flag)) {
        uint32_t idx = atomicAdd(next_task_idx, 1U);
        if (idx >= n_tasks) break;
        PrefixTask tk = tasks[idx];
        if (tk.cost > max_cost) continue;
        local_checked += search_subtree(
            tk, min_cost, max_cost, V, bm_words,
            vocab, unigrams, bitmaps, states, edges,
            target, found_flag, found_out
        );
    }
    atomicAdd(total_checked, (unsigned long long)local_checked);
}
#endif

static bool parse_hex32(const char *hex, uint32_t out[8]) {
    if (strlen(hex) != 64) return false;
    for (int i = 0; i < 8; i++) {
        char tmp[9];
        memcpy(tmp, hex + i * 8, 8);
        tmp[8] = '\0';
        char *end = NULL;
        out[i] = (uint32_t)strtoul(tmp, &end, 16);
        if (!end || *end != '\0') return false;
    }
    return true;
}

static double now_sec() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

int main(int argc, char **argv) {
    const char *model_path = "model_4gram.bin";
    const char *target_hex = DEFAULT_TARGET_HEX;
    double start_bits = 0.0;
    double max_bits = 44.0;
    double step_bits = 2.0;
    double split_bits = 14.0;
    int block_threads = 128;
    int grid_mult = 8;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--model") && i + 1 < argc) model_path = argv[++i];
        else if (!strcmp(argv[i], "--target") && i + 1 < argc) target_hex = argv[++i];
        else if (!strcmp(argv[i], "--start-bits") && i + 1 < argc) start_bits = atof(argv[++i]);
        else if (!strcmp(argv[i], "--max-bits") && i + 1 < argc) max_bits = atof(argv[++i]);
        else if (!strcmp(argv[i], "--step-bits") && i + 1 < argc) step_bits = atof(argv[++i]);
        else if (!strcmp(argv[i], "--split-bits") && i + 1 < argc) split_bits = atof(argv[++i]);
        else if (!strcmp(argv[i], "--block") && i + 1 < argc) block_threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--grid") && i + 1 < argc) grid_mult = atoi(argv[++i]);
        else if (strlen(argv[i]) == 64) target_hex = argv[i];
    }

    uint32_t target[8];
    if (!parse_hex32(target_hex, target)) {
        fprintf(stderr, "Invalid 64-hex-char SHA-256 digest: %s\n", target_hex);
        return 1;
    }

    FILE *fp = fopen(model_path, "rb");
    if (!fp) {
        fprintf(stderr, "Cannot open %s (run `python3 build_model.py` first)\n", model_path);
        return 1;
    }

    uint32_t hdr[8];
    if (fread(hdr, sizeof(uint32_t), 8, fp) != 8 || hdr[0] != 0x34474446U) {
        fprintf(stderr, "Invalid model header in %s\n", model_path);
        return 1;
    }
    uint32_t V = hdr[1], n_states = hdr[2], n_edges = hdr[3];
    uint32_t n_bms = hdr[4], bm_words = hdr[5], q8_scale = hdr[6];

    std::vector<TokBytes> vocab(V);
    for (uint32_t i = 0; i < V; i++) {
        uint8_t l = 0;
        if (fread(&l, 1, 1, fp) != 1 || l >= 31) return 1;
        vocab[i].len = l;
        if (l > 0 && fread(vocab[i].str, 1, l, fp) != l) return 1;
        vocab[i].str[l] = '\0';
    }
    std::vector<UnigramItem> unigrams(V);
    std::vector<uint32_t> bitmaps((size_t)n_bms * bm_words);
    std::vector<StateRec> states(n_states);
    std::vector<EdgeRec> edges(n_edges);

    if (fread(unigrams.data(), sizeof(UnigramItem), V, fp) != V) return 1;
    if (fread(bitmaps.data(), sizeof(uint32_t), bitmaps.size(), fp) != bitmaps.size()) return 1;
    if (fread(states.data(), sizeof(StateRec), n_states, fp) != n_states) return 1;
    if (fread(edges.data(), sizeof(EdgeRec), n_edges, fp) != n_edges) return 1;
    fclose(fp);

    printf("Target SHA-256 : %s\n", target_hex);
    printf("Loaded 4-gram  : V=%u tokens, %u states, %u edges\n", V, n_states, n_edges);

    // Expand parallel frontier prefixes up to split_cost on host
    uint32_t split_cost = (uint32_t)(split_bits * q8_scale);
    std::vector<PrefixTask> frontier;
    std::vector<PrefixTask> tasks;
    PrefixTask root = {0, 0, 0, 0, {0}};
    frontier.push_back(root);

    int host_found = 0;
    char host_found_str[256] = {0};
    uint64_t shallow_checked = 0;

    while (!frontier.empty()) {
        PrefixTask cur = frontier.back();
        frontier.pop_back();

        // Check complete title at internal frontier node
        uint32_t sc = (uint32_t)cur.cost + states[cur.state].stop_cost;
        shallow_checked++;
        if (check_sha256_with_midstate(cur.bytes, cur.len, NULL, false, target)) {
            memcpy(host_found_str, cur.bytes, cur.len);
            host_found_str[cur.len] = '\0';
            printf("\n[FOUND AT SHALLOW FRONTIER (%.2f bits)] %s\n", (double)sc / q8_scale, host_found_str);
            return 0;
        }

        if (cur.cost >= split_cost || cur.len >= 68) {
            tasks.push_back(cur);
            continue;
        }

        const StateRec &st = states[cur.state];
        for (uint16_t j = 0; j < st.n_edges; j++) {
            const EdgeRec &ed = edges[st.e_off + j];
            const TokBytes &tb = vocab[ed.tok_id];
            if (cur.len + tb.len <= 86) {
                PrefixTask nxt = cur;
                memcpy(nxt.bytes + nxt.len, tb.str, tb.len);
                nxt.len += tb.len;
                nxt.cost += ed.cost;
                nxt.state = ed.next_state;
                frontier.push_back(nxt);
            }
        }
        const uint32_t *bm = bitmaps.data() + (size_t)st.bm_idx * bm_words;
        for (uint32_t u = 0; u < V; u++) {
            if ((bm[u >> 5] >> (u & 31)) & 1U) continue;
            const UnigramItem &ui = unigrams[u];
            const TokBytes &tb = vocab[ui.tok_id];
            if (cur.len + tb.len <= 86) {
                PrefixTask nxt = cur;
                memcpy(nxt.bytes + nxt.len, tb.str, tb.len);
                nxt.len += tb.len;
                nxt.cost = (uint16_t)(cur.cost + st.bo_cost + ui.u_cost);
                nxt.state = ui.next_state;
                if (nxt.cost <= (uint32_t)(max_bits * q8_scale)) {
                    frontier.push_back(nxt);
                }
            }
        }
    }

    std::sort(tasks.begin(), tasks.end(), [](const PrefixTask &a, const PrefixTask &b) {
        return a.cost < b.cost;
    });
    printf("Parallel work queue: %zu prefix subtrees (shallow checked: %llu)\n\n",
           tasks.size(), (unsigned long long)shallow_checked);

#ifdef __CUDACC__
    int n_dev = 0;
    cudaError_t cerr = cudaGetDeviceCount(&n_dev);
    if (cerr != cudaSuccess || n_dev == 0) {
        fprintf(stderr, "CUDA driver/device unavailable (%s). Run `./search_preimage_cpu` or check GPU driver.\n",
                cudaGetErrorString(cerr));
        return 1;
    }
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    printf("Execution device: CUDA GPU (%s, %d SMs)\n\n", prop.name, prop.multiProcessorCount);

    PrefixTask *d_tasks = NULL;
    TokBytes *d_vocab = NULL;
    UnigramItem *d_unigrams = NULL;
    uint32_t *d_bitmaps = NULL, *d_next_idx = NULL;
    StateRec *d_states = NULL;
    EdgeRec *d_edges = NULL;
    int *d_found = NULL;
    char *d_found_str = NULL;
    unsigned long long *d_total_checked = NULL;

    cudaMalloc(&d_tasks, tasks.size() * sizeof(PrefixTask));
    cudaMalloc(&d_vocab, vocab.size() * sizeof(TokBytes));
    cudaMalloc(&d_unigrams, unigrams.size() * sizeof(UnigramItem));
    cudaMalloc(&d_bitmaps, bitmaps.size() * sizeof(uint32_t));
    cudaMalloc(&d_states, states.size() * sizeof(StateRec));
    cudaMalloc(&d_edges, edges.size() * sizeof(EdgeRec));
    cudaMalloc(&d_next_idx, sizeof(uint32_t));
    cudaMalloc(&d_found, sizeof(int));
    cudaMalloc(&d_found_str, 256);
    cudaMalloc(&d_total_checked, sizeof(unsigned long long));

    cudaMemcpy(d_tasks, tasks.data(), tasks.size() * sizeof(PrefixTask), cudaMemcpyHostToDevice);
    cudaMemcpy(d_vocab, vocab.data(), vocab.size() * sizeof(TokBytes), cudaMemcpyHostToDevice);
    cudaMemcpy(d_unigrams, unigrams.data(), unigrams.size() * sizeof(UnigramItem), cudaMemcpyHostToDevice);
    cudaMemcpy(d_bitmaps, bitmaps.data(), bitmaps.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_states, states.data(), states.size() * sizeof(StateRec), cudaMemcpyHostToDevice);
    cudaMemcpy(d_edges, edges.data(), edges.size() * sizeof(EdgeRec), cudaMemcpyHostToDevice);
    cudaMemset(d_found, 0, sizeof(int));
    cudaMemset(d_found_str, 0, 256);

    int blocks = prop.multiProcessorCount * grid_mult;
    int threads = block_threads;
#else
    printf("Execution device: OpenMP CPU\n\n");
#endif

    double t_start = now_sec();
    uint64_t cumulative_hashes = shallow_checked;

    for (double b_lo = start_bits; b_lo < max_bits; b_lo += step_bits) {
        double b_hi = std::min(max_bits, b_lo + step_bits);
        uint32_t c_lo = (b_lo <= 0.0) ? 0U : (uint32_t)(b_lo * q8_scale);
        uint32_t c_hi = (uint32_t)(b_hi * q8_scale);
        double tb0 = now_sec();
        uint64_t band_checked = 0;

#ifdef __CUDACC__
        uint32_t zero_u = 0;
        unsigned long long zero_ull = 0;
        cudaMemcpy(d_next_idx, &zero_u, sizeof(uint32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_total_checked, &zero_ull, sizeof(unsigned long long), cudaMemcpyHostToDevice);

        search_kernel<<<blocks, threads>>>(
            d_tasks, (uint32_t)tasks.size(), d_next_idx,
            c_lo, c_hi, V, bm_words,
            d_vocab, d_unigrams, d_bitmaps, d_states, d_edges,
            target[0], target[1], target[2], target[3],
            target[4], target[5], target[6], target[7],
            d_found, d_found_str, d_total_checked
        );
        cudaDeviceSynchronize();

        unsigned long long gpu_cnt = 0;
        cudaMemcpy(&gpu_cnt, d_total_checked, sizeof(unsigned long long), cudaMemcpyDeviceToHost);
        cudaMemcpy(&host_found, d_found, sizeof(int), cudaMemcpyDeviceToHost);
        band_checked = (uint64_t)gpu_cnt;
        if (host_found) {
            cudaMemcpy(host_found_str, d_found_str, 256, cudaMemcpyDeviceToHost);
        }
#else
        #pragma omp parallel for schedule(dynamic, 16) reduction(+:band_checked)
        for (size_t i = 0; i < tasks.size(); i++) {
            if (host_found) continue;
            if (tasks[i].cost > c_hi) continue;
            band_checked += search_subtree(
                tasks[i], c_lo, c_hi, V, bm_words,
                vocab.data(), unigrams.data(), bitmaps.data(), states.data(), edges.data(),
                target, &host_found, host_found_str
            );
        }
#endif
        cumulative_hashes += band_checked;
        double dt = std::max(1e-6, now_sec() - tb0);
        printf("[Band %5.2f .. %5.2f bits] %12llu candidates | %7.2f M/s | cumulative: %13llu (%.1fs)\n",
               b_lo, b_hi, (unsigned long long)band_checked,
               (band_checked / 1e6) / dt,
               (unsigned long long)cumulative_hashes, now_sec() - t_start);
        fflush(stdout);

        if (host_found) {
            printf("\n====================================================================\n");
            printf("FOUND PREIMAGE: %s\n", host_found_str);
            printf("Total candidates hashed: %llu (elapsed: %.2fs)\n",
                   (unsigned long long)cumulative_hashes, now_sec() - t_start);
            printf("====================================================================\n");
            return 0;
        }
    }

    printf("\nReached %.2f bits without match (%llu candidates hashed).\n",
           max_bits, (unsigned long long)cumulative_hashes);
    return 1;
}
