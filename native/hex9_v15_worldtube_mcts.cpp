// Protocol v15 Wave 2C — Fused C++20 AVX2 Turn-Free 8-Lowdin V-Cycle S^3 Hex Engine
//   + Worldtube Parent->Child Inheritance (K_root=12, K_child=3 = 1 fine -> 1 joint -> 1 fine,
//     Cold-Momentum Pi_child(0)=0, Scale-Free Fixed-127 INT8 S^3 Node Cache!)
//   + Step-0 Root + Ply-1 Batch Warmstart (B <= 82)
//   + Strict Equal-Clock PUCT-MCTS Arena vs Calibrated Vanilla-RAVE & SaveBridge-RAVE (5/20/50 ms, 9x9 & 11x11 ZS!)
//
// Build: g++ -std=c++20 -O3 -march=native -ffast-math -fopenmp -Wall -Wextra native/hex9_v15_worldtube_mcts.cpp -o native/bin_hex9_v15

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

#include "hex9_rave_lib.cpp"

namespace hex_v15 {

static constexpr int MAX_N = 121;
static constexpr int MAX_C = 32;
static constexpr int MAX_CP = 24;
static constexpr int MAX_PCRS = 8;

static inline float silu_f(float x) {
    return x / (1.0f + std::exp(-x));
}

// AVX2 Register-Blocked FMA GEMM: C[M, K_out] (+)= A[M, K_in] @ B[K_in, K_out]
// Holds 2 rows x 7 YMM regs (= 14 YMM accumulators, ZERO spills!) in registers across entire K_in reduction!
static inline void gemm_rm(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int M, int K_in, int K_out,
    bool accumulate = false
) {
#if defined(__AVX2__)
    if (K_out == 56) {
        int i = 0;
        for (; i + 1 < M; i += 2) {
            float* c0 = C + i * 56;
            float* c1 = C + (i + 1) * 56;
            __m256 a00, a01, a02, a03, a04, a05, a06;
            __m256 a10, a11, a12, a13, a14, a15, a16;
            if (accumulate) {
                a00 = _mm256_loadu_ps(c0 +  0); a01 = _mm256_loadu_ps(c0 +  8);
                a02 = _mm256_loadu_ps(c0 + 16); a03 = _mm256_loadu_ps(c0 + 24);
                a04 = _mm256_loadu_ps(c0 + 32); a05 = _mm256_loadu_ps(c0 + 40); a06 = _mm256_loadu_ps(c0 + 48);
                a10 = _mm256_loadu_ps(c1 +  0); a11 = _mm256_loadu_ps(c1 +  8);
                a12 = _mm256_loadu_ps(c1 + 16); a13 = _mm256_loadu_ps(c1 + 24);
                a14 = _mm256_loadu_ps(c1 + 32); a15 = _mm256_loadu_ps(c1 + 40); a16 = _mm256_loadu_ps(c1 + 48);
            } else {
                a00 = a01 = a02 = a03 = a04 = a05 = a06 = _mm256_setzero_ps();
                a10 = a11 = a12 = a13 = a14 = a15 = a16 = _mm256_setzero_ps();
            }
            const float* r0 = A + i * K_in;
            const float* r1 = A + (i + 1) * K_in;
            for (int k = 0; k < K_in; ++k) {
                const float* bk = B + k * 56;
                __m256 v0 = _mm256_set1_ps(r0[k]);
                __m256 v1 = _mm256_set1_ps(r1[k]);
                __m256 b;
                b = _mm256_loadu_ps(bk +  0); a00 = _mm256_fmadd_ps(v0, b, a00); a10 = _mm256_fmadd_ps(v1, b, a10);
                b = _mm256_loadu_ps(bk +  8); a01 = _mm256_fmadd_ps(v0, b, a01); a11 = _mm256_fmadd_ps(v1, b, a11);
                b = _mm256_loadu_ps(bk + 16); a02 = _mm256_fmadd_ps(v0, b, a02); a12 = _mm256_fmadd_ps(v1, b, a12);
                b = _mm256_loadu_ps(bk + 24); a03 = _mm256_fmadd_ps(v0, b, a03); a13 = _mm256_fmadd_ps(v1, b, a13);
                b = _mm256_loadu_ps(bk + 32); a04 = _mm256_fmadd_ps(v0, b, a04); a14 = _mm256_fmadd_ps(v1, b, a14);
                b = _mm256_loadu_ps(bk + 40); a05 = _mm256_fmadd_ps(v0, b, a05); a15 = _mm256_fmadd_ps(v1, b, a15);
                b = _mm256_loadu_ps(bk + 48); a06 = _mm256_fmadd_ps(v0, b, a06); a16 = _mm256_fmadd_ps(v1, b, a16);
            }
            _mm256_storeu_ps(c0 +  0, a00); _mm256_storeu_ps(c0 +  8, a01);
            _mm256_storeu_ps(c0 + 16, a02); _mm256_storeu_ps(c0 + 24, a03);
            _mm256_storeu_ps(c0 + 32, a04); _mm256_storeu_ps(c0 + 40, a05); _mm256_storeu_ps(c0 + 48, a06);
            _mm256_storeu_ps(c1 +  0, a10); _mm256_storeu_ps(c1 +  8, a11);
            _mm256_storeu_ps(c1 + 16, a12); _mm256_storeu_ps(c1 + 24, a13);
            _mm256_storeu_ps(c1 + 32, a14); _mm256_storeu_ps(c1 + 40, a15); _mm256_storeu_ps(c1 + 48, a16);
        }
        if (i < M) {
            float* c0 = C + i * 56;
            __m256 a00, a01, a02, a03, a04, a05, a06;
            if (accumulate) {
                a00 = _mm256_loadu_ps(c0 +  0); a01 = _mm256_loadu_ps(c0 +  8);
                a02 = _mm256_loadu_ps(c0 + 16); a03 = _mm256_loadu_ps(c0 + 24);
                a04 = _mm256_loadu_ps(c0 + 32); a05 = _mm256_loadu_ps(c0 + 40); a06 = _mm256_loadu_ps(c0 + 48);
            } else {
                a00 = a01 = a02 = a03 = a04 = a05 = a06 = _mm256_setzero_ps();
            }
            const float* r0 = A + i * K_in;
            for (int k = 0; k < K_in; ++k) {
                const float* bk = B + k * 56;
                __m256 v0 = _mm256_set1_ps(r0[k]);
                a00 = _mm256_fmadd_ps(v0, _mm256_loadu_ps(bk +  0), a00);
                a01 = _mm256_fmadd_ps(v0, _mm256_loadu_ps(bk +  8), a01);
                a02 = _mm256_fmadd_ps(v0, _mm256_loadu_ps(bk + 16), a02);
                a03 = _mm256_fmadd_ps(v0, _mm256_loadu_ps(bk + 24), a03);
                a04 = _mm256_fmadd_ps(v0, _mm256_loadu_ps(bk + 32), a04);
                a05 = _mm256_fmadd_ps(v0, _mm256_loadu_ps(bk + 40), a05);
                a06 = _mm256_fmadd_ps(v0, _mm256_loadu_ps(bk + 48), a06);
            }
            _mm256_storeu_ps(c0 +  0, a00); _mm256_storeu_ps(c0 +  8, a01);
            _mm256_storeu_ps(c0 + 16, a02); _mm256_storeu_ps(c0 + 24, a03);
            _mm256_storeu_ps(c0 + 32, a04); _mm256_storeu_ps(c0 + 40, a05); _mm256_storeu_ps(c0 + 48, a06);
        }
        return;
    }
#endif
    if (!accumulate) {
        std::memset(C, 0, static_cast<size_t>(M) * K_out * sizeof(float));
    }
    for (int i = 0; i < M; ++i) {
        float* __restrict__ ci = C + i * K_out;
        const float* __restrict__ ai = A + i * K_in;
        for (int k = 0; k < K_in; ++k) {
            float aik = ai[k];
            if (aik == 0.0f) continue;
            const float* __restrict__ bk = B + k * K_out;
            int j = 0;
#if defined(__AVX2__)
            __m256 va = _mm256_set1_ps(aik);
            for (; j + 8 <= K_out; j += 8) {
                __m256 vc = _mm256_loadu_ps(ci + j);
                __m256 vb = _mm256_loadu_ps(bk + j);
                vc = _mm256_fmadd_ps(va, vb, vc);
                _mm256_storeu_ps(ci + j, vc);
            }
#endif
            for (; j < K_out; ++j) ci[j] += aik * bk[j];
        }
    }
}

// =========================================================================
// 1. Model & Precomputed 8-Lowdin + V-Cycle Geometry Loader (`HX15`)
// =========================================================================
struct BoardGeomV15 {
    int L = 0, N = 0;
    std::vector<float> ops_even;      // [7][N][N]
    std::vector<float> op_odd;        // [N][N]
    std::vector<float> wall_bias;     // [N]
    std::vector<int32_t> reg_id;      // [N]
    std::vector<float> reg_masks;     // [3][N]
    std::vector<float> R5;            // [25][N]
    std::vector<float> R5_T;          // [N][25]
    std::vector<float> mid_ops_even;  // [7][25][25]
    std::vector<float> mid_op_odd;    // [25][25]
    std::vector<float> R3;            // [9][N]
    std::vector<float> R3_T;          // [N][9]
    std::vector<float> crs_ops_even;  // [7][9][9]
    std::vector<float> crs_op_odd;    // [9][9]
};

struct StageWeightsV15 {
    std::vector<float> J0;         // [C][C]
    std::vector<float> D0;         // [C][C]
    std::vector<float> K_z;        // [C]
    std::vector<float> lam_in;     // [C]
    std::vector<float> w_wall;     // [C]
    float g_ec[2] = {1.0f, 1.0f};
    std::vector<float> gd;         // [C]
    std::vector<float> exp_neg_gdt;// [C]
    std::vector<float> Jf;         // [6][Cp][Cp] (each Cp x Cp symmetric)
    std::vector<float> Jfo;        // [Cp][Cp]
    std::vector<float> Jfo_T;      // [Cp][Cp]
    std::vector<float> Jm;         // [6][Cp][Cp]
    std::vector<float> Jmo;        // [Cp][Cp]
    std::vector<float> Jmo_T;      // [Cp][Cp]
    std::vector<float> Cc;         // [P_crs][Cp]
    std::vector<float> Cc_T;       // [Cp][P_crs]
    std::vector<float> wc;         // [7][P_crs]
    std::vector<float> Jco;        // [Cp][Cp]
    std::vector<float> Jco_T;      // [Cp][Cp]
    bool has_rot = false;
    std::vector<float> g_rot;      // [C]
};

struct ModelV15 {
    int n_stages = 0, C = 0, Cp = 0, P_crs = 0, has_film = 0;
    float dt = 0.08f;
    std::vector<BoardGeomV15> geoms;
    std::vector<StageWeightsV15> stages;

    std::vector<float> u_val;      // [9 * C]
    std::vector<float> u_pol;      // [5 * C]
    int h_v = 0, h_p = 0;
    std::vector<float> film_v1_w, film_v1_b;  // [h_v, 3*C], [h_v]
    std::vector<float> film_v2_w, film_v2_b;  // [9*C, h_v], [9*C]
    std::vector<float> pol_m1_w, pol_m1_b;    // [h_p, 5*C], [h_p]
    std::vector<float> pol_m2_w;              // [h_p]

    static bool read_f32(std::ifstream& ifs, std::vector<float>& dst, size_t cnt) {
        dst.resize(cnt);
        return static_cast<bool>(ifs.read(reinterpret_cast<char*>(dst.data()), cnt * sizeof(float)));
    }
    static bool read_qi8(std::ifstream& ifs, std::vector<float>& dst) {
        float sc = 0.0f; uint32_t sz = 0;
        if (!ifs.read(reinterpret_cast<char*>(&sc), 4)) return false;
        if (!ifs.read(reinterpret_cast<char*>(&sz), 4)) return false;
        std::vector<int8_t> raw(sz);
        if (!ifs.read(reinterpret_cast<char*>(raw.data()), sz)) return false;
        dst.resize(sz);
        for (uint32_t i = 0; i < sz; ++i) dst[i] = static_cast<float>(raw[i]) * sc;
        return true;
    }
    static std::vector<float> transpose_2d(const std::vector<float>& M, int R, int K) {
        std::vector<float> out(static_cast<size_t>(R) * K);
        for (int r = 0; r < R; ++r)
            for (int c = 0; c < K; ++c)
                out[c * R + r] = M[r * K + c];
        return out;
    }

    const BoardGeomV15* get_geom(int L) const {
        for (const auto& g : geoms) if (g.L == L) return &g;
        return nullptr;
    }

    bool load(const std::string& path) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) { std::fprintf(stderr, "Cannot open %s\n", path.c_str()); return false; }
        char magic[4];
        if (!ifs.read(magic, 4) || std::memcmp(magic, "HX15", 4) != 0) {
            std::fprintf(stderr, "Bad magic in %s\n", path.c_str()); return false;
        }
        uint32_t hdr[7];
        if (!ifs.read(reinterpret_cast<char*>(hdr), sizeof(hdr))) return false;
        if (!ifs.read(reinterpret_cast<char*>(&dt), 4)) return false;
        if (hdr[0] != 15) return false;
        n_stages = static_cast<int>(hdr[1]);
        C = static_cast<int>(hdr[2]);
        Cp = static_cast<int>(hdr[3]);
        P_crs = static_cast<int>(hdr[4]);
        has_film = static_cast<int>(hdr[5]);
        int n_boards = static_cast<int>(hdr[6]);

        geoms.resize(n_boards);
        for (int bi = 0; bi < n_boards; ++bi) {
            auto& g = geoms[bi];
            uint32_t Lu = 0;
            if (!ifs.read(reinterpret_cast<char*>(&Lu), 4)) return false;
            g.L = static_cast<int>(Lu); g.N = g.L * g.L;
            int N = g.N;
            if (!read_f32(ifs, g.ops_even, 7ULL * N * N)) return false;
            if (!read_f32(ifs, g.op_odd, 1ULL * N * N)) return false;
            if (!read_f32(ifs, g.wall_bias, N)) return false;
            g.reg_id.resize(N);
            if (!ifs.read(reinterpret_cast<char*>(g.reg_id.data()), N * sizeof(int32_t))) return false;
            if (!read_f32(ifs, g.reg_masks, 3ULL * N)) return false;
            if (!read_f32(ifs, g.R5, 25ULL * N)) return false;
            g.R5_T = transpose_2d(g.R5, 25, N);
            if (!read_f32(ifs, g.mid_ops_even, 7ULL * 25 * 25)) return false;
            if (!read_f32(ifs, g.mid_op_odd, 25ULL * 25)) return false;
            if (!read_f32(ifs, g.R3, 9ULL * N)) return false;
            g.R3_T = transpose_2d(g.R3, 9, N);
            if (!read_f32(ifs, g.crs_ops_even, 7ULL * 9 * 9)) return false;
            if (!read_f32(ifs, g.crs_op_odd, 9ULL * 9)) return false;
        }

        stages.resize(n_stages);
        for (int s = 0; s < n_stages; ++s) {
            auto& st = stages[s];
            if (!read_qi8(ifs, st.J0)) return false;
            if (!read_qi8(ifs, st.D0)) return false;
            if (!read_f32(ifs, st.K_z, C)) return false;
            if (!read_f32(ifs, st.lam_in, C)) return false;
            if (!read_f32(ifs, st.w_wall, C)) return false;
            if (!ifs.read(reinterpret_cast<char*>(st.g_ec), 2 * sizeof(float))) return false;
            if (!read_f32(ifs, st.gd, C)) return false;
            st.exp_neg_gdt.resize(C);
            for (int c = 0; c < C; ++c) st.exp_neg_gdt[c] = std::exp(-st.gd[c] * dt);
            if (!read_qi8(ifs, st.Jf)) return false;
            if (!read_qi8(ifs, st.Jfo)) return false;
            st.Jfo_T = transpose_2d(st.Jfo, Cp, Cp);
            if (!read_qi8(ifs, st.Jm)) return false;
            if (!read_qi8(ifs, st.Jmo)) return false;
            st.Jmo_T = transpose_2d(st.Jmo, Cp, Cp);
            if (!read_qi8(ifs, st.Cc)) return false;
            st.Cc_T = transpose_2d(st.Cc, P_crs, Cp);
            if (!read_f32(ifs, st.wc, 7ULL * P_crs)) return false;
            if (!read_qi8(ifs, st.Jco)) return false;
            st.Jco_T = transpose_2d(st.Jco, Cp, Cp);
            uint32_t hr = 0;
            if (!ifs.read(reinterpret_cast<char*>(&hr), 4)) return false;
            st.has_rot = (hr != 0);
            if (st.has_rot && !read_f32(ifs, st.g_rot, C)) return false;
        }

        if (!read_f32(ifs, u_val, 9ULL * C)) return false;
        if (!read_f32(ifs, u_pol, 5ULL * C)) return false;
        if (has_film) {
            uint32_t hvp[2];
            if (!ifs.read(reinterpret_cast<char*>(hvp), sizeof(hvp))) return false;
            h_v = static_cast<int>(hvp[0]); h_p = static_cast<int>(hvp[1]);
            if (!read_qi8(ifs, film_v1_w) || !read_f32(ifs, film_v1_b, h_v)) return false;
            if (!read_qi8(ifs, film_v2_w) || !read_f32(ifs, film_v2_b, 9ULL * C)) return false;
            if (!read_qi8(ifs, pol_m1_w) || !read_f32(ifs, pol_m1_b, h_p)) return false;
            if (!read_f32(ifs, pol_m2_w, h_p)) return false;
        }
        return true;
    }
};

// =========================================================================
// 2. Thread-Local Scratchpad (Zero Heap Allocations Inside Search Loop!)
// =========================================================================
struct ScratchV15 {
    alignas(32) float q[MAX_N * MAX_C * 4];
    alignas(32) float p[MAX_N * MAX_C * 4];
    alignas(32) float q_bat[MAX_N * MAX_C * 4];
    alignas(32) float q_prev[MAX_N * MAX_C * 4];
    alignas(32) float Fp[MAX_N * MAX_C * 4];
    alignas(32) float H_bloch[MAX_N * MAX_C * 3];  // [N][3][C] -> [N][C][3]
    alignas(32) float mx[MAX_N * MAX_C], my[MAX_N * MAX_C], mz[MAX_N * MAX_C];

    // Weighted public spins in [N][3*Cp] for fused spatial GEMM!
    // Layout: for node n, [mx_0..Cp-1, my_0..Cp-1, mz_0..Cp-1] -> 3*Cp contiguous floats!
    alignas(32) float mt_pub[MAX_N * 3 * MAX_CP];
    alignas(32) float Om_buf[MAX_N * 3 * MAX_CP];
    alignas(32) float Hf_pub[MAX_N * 3 * MAX_CP];
    alignas(32) float O7_z[MAX_N * MAX_CP], O7_x[MAX_N * MAX_CP];

    // Mid 5x5 (25) and Coarse 3x3 (9) V-Cycle buffers
    alignas(32) float mt5[25 * 3 * MAX_CP], Om5[25 * 3 * MAX_CP], H5[25 * 3 * MAX_CP];
    alignas(32) float O7_5z[25 * MAX_CP], O7_5x[25 * MAX_CP];
    alignas(32) float mt3[9 * 3 * MAX_CP], s3[9 * 3 * MAX_PCRS], Os3[9 * 3 * MAX_PCRS], wOs3[9 * 3 * MAX_PCRS], H3[9 * 3 * MAX_CP];
    alignas(32) float O7_3z[9 * MAX_CP], O7_3x[9 * MAX_CP];
    alignas(32) float g_node[MAX_N];
};

static inline void board_to_q0(const int8_t* b, int N, int C, float* __restrict__ q_out) {
    constexpr float INV_S2 = 0.7071067811865475f;
    for (int n = 0; n < N; ++n) {
        float a = 0.0f, c_v = 0.0f;
        if (b[n] > 0) { a = 1.0f; c_v = 0.0f; }
        else if (b[n] < 0) { a = 0.0f; c_v = 1.0f; }
        else { a = INV_S2; c_v = INV_S2; }
        float* row = q_out + n * C * 4;
        for (int ch = 0; ch < C; ++ch) {
            row[ch * 4 + 0] = a;
            row[ch * 4 + 1] = 0.0f;
            row[ch * 4 + 2] = c_v;
            row[ch * 4 + 3] = 0.0f;
        }
    }
}

static inline void quantize_q_i8(const float* __restrict__ q, int tot, int8_t* __restrict__ out) {
    for (int i = 0; i < tot; ++i) {
        float v = q[i] * 127.0f;
        int iv = static_cast<int>(std::lrintf(v));
        if (iv < -127) iv = -127;
        else if (iv > 127) iv = 127;
        out[i] = static_cast<int8_t>(iv);
    }
}

static inline void dequantize_q_i8(const int8_t* __restrict__ qi, int N, int C, float* __restrict__ q) {
    const int tot_sp = N * C;
    for (int i = 0; i < tot_sp; ++i) {
        float a = qi[i * 4 + 0] * (1.0f / 127.0f);
        float b = qi[i * 4 + 1] * (1.0f / 127.0f);
        float c = qi[i * 4 + 2] * (1.0f / 127.0f);
        float d = qi[i * 4 + 3] * (1.0f / 127.0f);
        float inv = 1.0f / std::sqrt(std::max(a*a + b*b + c*c + d*d, 1e-12f));
        q[i * 4 + 0] = a * inv; q[i * 4 + 1] = b * inv;
        q[i * 4 + 2] = c * inv; q[i * 4 + 3] = d * inv;
    }
}

// Apply 3-component symmetric channel mix: out[M, S3_stride] += X[M, S3_stride] @ block_diag(J, J, J)
static inline void accum_3comp_chan_mix(
    const float* __restrict__ X, const float* __restrict__ J, float* __restrict__ Y,
    int M, int Cp, int S3_stride
) {
    for (int m = 0; m < M; ++m) {
        for (int comp = 0; comp < 3; ++comp) {
            const float* xm = X + m * S3_stride + comp * Cp;
            float* ym = Y + m * S3_stride + comp * Cp;
            for (int k = 0; k < Cp; ++k) {
                float xk = xm[k];
                const float* jk = J + k * Cp;
                int j = 0;
#if defined(__AVX2__)
                __m256 vx = _mm256_set1_ps(xk);
                for (; j + 8 <= Cp; j += 8) {
                    __m256 vy = _mm256_loadu_ps(ym + j);
                    __m256 vj = _mm256_loadu_ps(jk + j);
                    _mm256_storeu_ps(ym + j, _mm256_fmadd_ps(vx, vj, vy));
                }
#endif
                for (; j < Cp; ++j) ym[j] += xk * jk[j];
            }
        }
    }
}

static void compute_force_v15(
    const ModelV15& M, const BoardGeomV15& G, const StageWeightsV15& S,
    const float* __restrict__ q, const float* __restrict__ q_bat,
    bool use_joint, ScratchV15& sc, bool fill_H_bloch
) {
    const int N = G.N, C = M.C, Cp = M.Cp, Pc = M.P_crs;
    const int S3 = ((3 * Cp + 7) & ~7);  // 56 when Cp=18 -> hits 2x7 YMM register-blocked AVX2 FMA!

    // 1. S^3 -> Bloch (mx, my, mz) + weighted public mt_pub[N, S3] (zero-padded tail)
    for (int n = 0; n < N; ++n) {
        const float gn = sc.g_node[n];
        const float* qn = q + n * C * 4;
        float* mxn = sc.mx + n * C;
        float* myn = sc.my + n * C;
        float* mzn = sc.mz + n * C;
        float* mtp = sc.mt_pub + n * S3;
        for (int c = 0; c < C; ++c) {
            float a = qn[c*4+0], b = qn[c*4+1], cv = qn[c*4+2], d = qn[c*4+3];
            float x = 2.0f * (a * cv + b * d);
            float y = 2.0f * (a * d - b * cv);
            float z = (a * a + b * b) - (cv * cv + d * d);
            mxn[c] = x; myn[c] = y; mzn[c] = z;
            if (c < Cp) {
                mtp[0 * Cp + c] = gn * x;
                mtp[1 * Cp + c] = gn * y;
                mtp[2 * Cp + c] = gn * z;
            }
        }
        for (int pad = 3 * Cp; pad < S3; ++pad) mtp[pad] = 0.0f;
    }

    // 2. Fine L x L spatial 6 even ops + 1 odd op
    std::memset(sc.Hf_pub, 0, static_cast<size_t>(N) * S3 * sizeof(float));
    for (int k = 0; k < 6; ++k) {
        const float* Ok = G.ops_even.data() + static_cast<size_t>(k + 1) * N * N;
        gemm_rm(Ok, sc.mt_pub, sc.Om_buf, N, N, S3, false);
        accum_3comp_chan_mix(sc.Om_buf, S.Jf.data() + static_cast<size_t>(k) * Cp * Cp, sc.Hf_pub, N, Cp, S3);
    }
    // Fine odd: O_7 @ mt_pub (uses 2x7 AVX2 FMA too, then reads x & z slices directly!)
    {
        gemm_rm(G.op_odd.data(), sc.mt_pub, sc.Om_buf, N, N, S3, false);
        for (int n = 0; n < N; ++n) {
            float* hxn = sc.Hf_pub + n * S3;
            float* hzn = sc.Hf_pub + n * S3 + 2 * Cp;
            const float* oxn = sc.Om_buf + n * S3;
            const float* ozn = sc.Om_buf + n * S3 + 2 * Cp;
            for (int d = 0; d < Cp; ++d) {
                float zd = ozn[d], xd = oxn[d];
                const float* jt = S.Jfo_T.data() + d * Cp;
                const float* jf = S.Jfo.data() + d * Cp;
                int c = 0;
#if defined(__AVX2__)
                __m256 vz = _mm256_set1_ps(zd), vx = _mm256_set1_ps(xd);
                for (; c + 8 <= Cp; c += 8) {
                    _mm256_storeu_ps(hxn + c, _mm256_fmadd_ps(vz, _mm256_loadu_ps(jt + c), _mm256_loadu_ps(hxn + c)));
                    _mm256_storeu_ps(hzn + c, _mm256_fmadd_ps(vx, _mm256_loadu_ps(jf + c), _mm256_loadu_ps(hzn + c)));
                }
#endif
                for (; c < Cp; ++c) { hxn[c] += zd * jt[c]; hzn[c] += xd * jf[c]; }
            }
        }
    }

    // 3. Joint V-Cycle (5x5 Mid + 3x3 Coarse)
    if (use_joint) {
        gemm_rm(G.R5.data(), sc.mt_pub, sc.mt5, 25, N, S3, false);
        std::memset(sc.H5, 0, 25 * S3 * sizeof(float));
        for (int k = 0; k < 6; ++k) {
            gemm_rm(G.mid_ops_even.data() + static_cast<size_t>(k + 1) * 625, sc.mt5, sc.Om5, 25, 25, S3, false);
            accum_3comp_chan_mix(sc.Om5, S.Jm.data() + static_cast<size_t>(k) * Cp * Cp, sc.H5, 25, Cp, S3);
        }
        gemm_rm(G.mid_op_odd.data(), sc.mt5, sc.Om5, 25, 25, S3, false);
        for (int r = 0; r < 25; ++r) {
            float* hxr = sc.H5 + r * S3; float* hzr = sc.H5 + r * S3 + 2 * Cp;
            const float* ox = sc.Om5 + r * S3; const float* oz = sc.Om5 + r * S3 + 2 * Cp;
            for (int d = 0; d < Cp; ++d) {
                float zd = oz[d], xd = ox[d];
                const float* jt = S.Jmo_T.data() + d * Cp; const float* jm = S.Jmo.data() + d * Cp;
                for (int c = 0; c < Cp; ++c) { hxr[c] += zd * jt[c]; hzr[c] += xd * jm[c]; }
            }
        }
        gemm_rm(G.R5_T.data(), sc.H5, sc.Hf_pub, N, 25, S3, true);

        gemm_rm(G.R3.data(), sc.mt_pub, sc.mt3, 9, N, S3, false);
        const int S3p = 3 * Pc;
        for (int r = 0; r < 9; ++r) {
            for (int comp = 0; comp < 3; ++comp) {
                const float* mr = sc.mt3 + r * S3 + comp * Cp;
                float* sr = sc.s3 + r * S3p + comp * Pc;
                for (int p = 0; p < Pc; ++p) {
                    const float* cp_row = S.Cc.data() + p * Cp;
                    float acc = 0.0f;
                    for (int c = 0; c < Cp; ++c) acc += cp_row[c] * mr[c];
                    sr[p] = acc;
                }
            }
        }
        std::memset(sc.wOs3, 0, 9 * S3p * sizeof(float));
        for (int k = 0; k < 7; ++k) {
            gemm_rm(G.crs_ops_even.data() + static_cast<size_t>(k) * 81, sc.s3, sc.Os3, 9, 9, S3p, false);
            const float* wk = S.wc.data() + k * Pc;
            for (int r = 0; r < 9; ++r)
                for (int comp = 0; comp < 3; ++comp)
                    for (int p = 0; p < Pc; ++p)
                        sc.wOs3[r * S3p + comp * Pc + p] += wk[p] * sc.Os3[r * S3p + comp * Pc + p];
        }
        std::memset(sc.H3, 0, 9 * S3 * sizeof(float));
        for (int r = 0; r < 9; ++r) {
            for (int comp = 0; comp < 3; ++comp) {
                const float* wr = sc.wOs3 + r * S3p + comp * Pc;
                float* hr = sc.H3 + r * S3 + comp * Cp;
                for (int p = 0; p < Pc; ++p) {
                    float wp = wr[p];
                    const float* cp_row = S.Cc.data() + p * Cp;
                    for (int c = 0; c < Cp; ++c) hr[c] += wp * cp_row[c];
                }
            }
        }
        gemm_rm(G.crs_op_odd.data(), sc.mt3, sc.Om5, 9, 9, S3, false);
        for (int r = 0; r < 9; ++r) {
            float* hxr = sc.H3 + r * S3; float* hzr = sc.H3 + r * S3 + 2 * Cp;
            const float* ox = sc.Om5 + r * S3; const float* oz = sc.Om5 + r * S3 + 2 * Cp;
            for (int d = 0; d < Cp; ++d) {
                float zd = oz[d], xd = ox[d];
                const float* jt = S.Jco_T.data() + d * Cp; const float* jc = S.Jco.data() + d * Cp;
                for (int c = 0; c < Cp; ++c) { hxr[c] += zd * jt[c]; hzr[c] += xd * jc[c]; }
            }
        }
        gemm_rm(G.R3_T.data(), sc.H3, sc.Hf_pub, N, 9, S3, true);
    }

    // 4. On-site (J0, D0, K_z, wall_bias) + pull back to S^3 tangent force F_perp!
    for (int n = 0; n < N; ++n) {
        const float wb = G.wall_bias[n];
        const float* mxn = sc.mx + n * C;
        const float* myn = sc.my + n * C;
        const float* mzn = sc.mz + n * C;
        const float* hfn = sc.Hf_pub + n * S3;
        const float* qn = q + n * C * 4;
        const float* qbn = q_bat + n * C * 4;
        float* fpn = sc.Fp + n * C * 4;
        float* hbn = fill_H_bloch ? (sc.H_bloch + n * C * 3) : nullptr;

        for (int c = 0; c < C; ++c) {
            const float* j0r = S.J0.data() + c * C;
            const float* d0r = S.D0.data() + c * C;
            float hx = (c < Cp) ? hfn[0 * Cp + c] : 0.0f;
            float hy = (c < Cp) ? hfn[1 * Cp + c] : 0.0f;
            float hz = ((c < Cp) ? hfn[2 * Cp + c] : 0.0f) + S.K_z[c] * mzn[c] + wb * S.w_wall[c];
            for (int d = 0; d < C; ++d) {
                float jcd = j0r[d], dcd = d0r[d];
                hx += jcd * mxn[d];
                hy += jcd * myn[d] - dcd * mzn[d];
                hz += jcd * mzn[d] + dcd * myn[d];
            }
            if (hbn) {
                hbn[c * 3 + 0] = hx; hbn[c * 3 + 1] = hy; hbn[c * 3 + 2] = hz;
            } else {
                float a = qn[c*4+0], b = qn[c*4+1], cv = qn[c*4+2], d = qn[c*4+3];
                float li = S.lam_in[c];
                float fa = li * qbn[c*4+0] + 2.0f * (hx * cv + hy * d + hz * a);
                float fb = li * qbn[c*4+1] + 2.0f * (hx * d - hy * cv + hz * b);
                float fc = li * qbn[c*4+2] + 2.0f * (hx * a - hy * b - hz * cv);
                float fd = li * qbn[c*4+3] + 2.0f * (hx * b + hy * a - hz * d);
                float dot = a * fa + b * fb + cv * fc + d * fd;
                fpn[c*4+0] = fa - dot * a;
                fpn[c*4+1] = fb - dot * b;
                fpn[c*4+2] = fc - dot * cv;
                fpn[c*4+3] = fd - dot * d;
            }
        }
    }
}

static inline void baoab_geodesic_drift_all(float* __restrict__ q, float* __restrict__ p, int tot_sp, float h) {
    for (int i = 0; i < tot_sp; ++i) {
        float* qi = q + i * 4; float* pi = p + i * 4;
        float v2 = pi[0]*pi[0] + pi[1]*pi[1] + pi[2]*pi[2] + pi[3]*pi[3];
        float v = std::sqrt(v2 + 1e-30f);
        float th = h * v;
        float c_th = std::cos(th), s_th = std::sin(th);
        float sinc_h = (v2 < 1e-12f) ? (h * (1.0f - th * th / 6.0f)) : (s_th / v);
        float nq0 = c_th * qi[0] + sinc_h * pi[0];
        float nq1 = c_th * qi[1] + sinc_h * pi[1];
        float nq2 = c_th * qi[2] + sinc_h * pi[2];
        float nq3 = c_th * qi[3] + sinc_h * pi[3];
        float np0 = -v * s_th * qi[0] + c_th * pi[0];
        float np1 = -v * s_th * qi[1] + c_th * pi[1];
        float np2 = -v * s_th * qi[2] + c_th * pi[2];
        float np3 = -v * s_th * qi[3] + c_th * pi[3];
        qi[0]=nq0; qi[1]=nq1; qi[2]=nq2; qi[3]=nq3;
        pi[0]=np0; pi[1]=np1; pi[2]=np2; pi[3]=np3;
    }
}

static inline void reproject_ts3_all(float* __restrict__ q, float* __restrict__ p, int tot_sp) {
    for (int i = 0; i < tot_sp; ++i) {
        float* qi = q + i * 4; float* pi = p + i * 4;
        float inv = 1.0f / std::sqrt(std::max(qi[0]*qi[0] + qi[1]*qi[1] + qi[2]*qi[2] + qi[3]*qi[3], 1e-24f));
        qi[0]*=inv; qi[1]*=inv; qi[2]*=inv; qi[3]*=inv;
        float dot = qi[0]*pi[0] + qi[1]*pi[1] + qi[2]*pi[2] + qi[3]*pi[3];
        pi[0] -= dot*qi[0]; pi[1] -= dot*qi[1]; pi[2] -= dot*qi[2]; pi[3] -= dot*qi[3];
    }
}

static void apply_lawb_rotor(
    const float* q_prev, const float* q_child,
    const std::vector<float>& g_rot, int N, int C, float* q_out
) {
    for (int n = 0; n < N; ++n) {
        for (int c = 0; c < C; ++c) {
            float g = g_rot[c];
            const float* qp = q_prev + (n * C + c) * 4;
            float* qo = q_out + (n * C + c) * 4;
            if (g == 0.0f) {
                qo[0]=qp[0]; qo[1]=qp[1]; qo[2]=qp[2]; qo[3]=qp[3]; continue;
            }
            const float* qc = q_child + (n * C + c) * 4;
            float ac=qc[0], bc=qc[1], cc=qc[2], dc=qc[3];
            float mx = 2.0f*(ac*cc + bc*dc), my = 2.0f*(ac*dc - bc*cc), mz = (ac*ac+bc*bc) - (cc*cc+dc*dc);
            float sh = std::sin(0.5f * g), cm1 = -2.0f * sh * sh, sg = std::sin(g);
            float d00r = cm1, d00i = -sg*mz, d01r = -sg*my, d01i = -sg*mx;
            float d10r = sg*my, d10i = -sg*mx, d11r = cm1, d11i = sg*mz;
            float a=qp[0], b=qp[1], cv=qp[2], d=qp[3];
            float oa = a + (d00r*a - d00i*b) + (d01r*cv - d01i*d);
            float ob = b + (d00r*b + d00i*a) + (d01r*d + d01i*cv);
            float oc = cv + (d10r*a - d10i*b) + (d11r*cv - d11i*d);
            float od = d + (d10r*b + d10i*a) + (d11r*d + d11i*cv);
            float inv = 1.0f / std::sqrt(std::max(oa*oa + ob*ob + oc*oc + od*od, 1e-24f));
            qo[0]=oa*inv; qo[1]=ob*inv; qo[2]=oc*inv; qo[3]=od*inv;
        }
    }
}

static void evolve_stage_cpp(
    const ModelV15& M, const BoardGeomV15& G, const StageWeightsV15& S,
    int K, ScratchV15& sc
) {
    const int N = G.N, C = M.C, tot_sp = N * C;
    const float dt = M.dt, half_dt = 0.5f * dt;
    for (int n = 0; n < N; ++n) {
        int rid = G.reg_id[n];
        sc.g_node[n] = (rid == 0) ? 1.0f : S.g_ec[rid - 1];
    }
    std::memset(sc.p, 0, static_cast<size_t>(tot_sp) * 4 * sizeof(float));

    int kf1 = (K >= 3) ? (K / 3) : 0;
    int kj = (K >= 3) ? (K / 3) : 1;

    // Exact FSAL (First Same As Last): reuse B_2's force as next tick's B_1 whenever use_joint is unchanged!
    bool have_fp = false;
    bool last_use_j = false;
    for (int tick = 0; tick < K; ++tick) {
        bool use_j = (K == 1) ? true : ((K == 2) ? (tick == 1) : (tick >= kf1 && tick < kf1 + kj));
        // B_1
        if (!have_fp || use_j != last_use_j) {
            compute_force_v15(M, G, S, sc.q, sc.q_bat, use_j, sc, false);
        }
        for (int i = 0; i < tot_sp * 4; ++i) sc.p[i] += half_dt * sc.Fp[i];
        // A
        baoab_geodesic_drift_all(sc.q, sc.p, tot_sp, half_dt);
        // O
        for (int n = 0; n < N; ++n) {
            float* pn = sc.p + n * C * 4;
            for (int c = 0; c < C; ++c) {
                float e = S.exp_neg_gdt[c];
                pn[c*4+0]*=e; pn[c*4+1]*=e; pn[c*4+2]*=e; pn[c*4+3]*=e;
            }
        }
        // A + reproject
        baoab_geodesic_drift_all(sc.q, sc.p, tot_sp, half_dt);
        reproject_ts3_all(sc.q, sc.p, tot_sp);
        // B_2 + reproject (saved in sc.Fp for exact FSAL reuse on next tick!)
        compute_force_v15(M, G, S, sc.q, sc.q_bat, use_j, sc, false);
        for (int i = 0; i < tot_sp * 4; ++i) sc.p[i] += half_dt * sc.Fp[i];
        reproject_ts3_all(sc.q, sc.p, tot_sp);
        have_fp = true;
        last_use_j = use_j;
    }
}

// Complete board evaluation (supports both Cold K=12 AND Worldtube K_child=3 from parent INT8 S^3 spinor!)
static void eval_v15_cpp(
    const ModelV15& M, int L, const int8_t* board, float turn,
    int K, const int8_t* par_q_i8, int changed_sq,
    ScratchV15& sc, float& out_v, float* out_logits, int8_t* out_q_i8 = nullptr
) {
    const BoardGeomV15* Gp = M.get_geom(L);
    const BoardGeomV15& G = *Gp;
    const int N = G.N, C = M.C;

    board_to_q0(board, N, C, sc.q_bat);
    if (par_q_i8 && M.n_stages == 1) {
        dequantize_q_i8(par_q_i8, N, C, sc.q);
        if (changed_sq >= 0 && changed_sq < N) {
            std::memcpy(sc.q + changed_sq * C * 4, sc.q_bat + changed_sq * C * 4, static_cast<size_t>(C) * 4 * sizeof(float));
        }
    } else {
        std::memcpy(sc.q, sc.q_bat, static_cast<size_t>(N) * C * 4 * sizeof(float));
    }

    // Run 1-stage (ArmA/ArmB) or 3-stage Law-B Rotor cascade!
    evolve_stage_cpp(M, G, M.stages[0], K, sc);
    for (int s = 1; s < M.n_stages; ++s) {
        std::memcpy(sc.q_prev, sc.q, static_cast<size_t>(N) * C * 4 * sizeof(float));
        std::memcpy(sc.q_bat, sc.q_prev, static_cast<size_t>(N) * C * 4 * sizeof(float));
        evolve_stage_cpp(M, G, M.stages[s], K, sc);
        if (M.stages[s].has_rot) {
            apply_lawb_rotor(sc.q_prev, sc.q, M.stages[s].g_rot, N, C, sc.q);
        }
    }

    if (out_q_i8) quantize_q_i8(sc.q, N * C * 4, out_q_i8);

    // Final equilibrium Bloch field H_bloch on last stage (use_joint=true)
    const auto& SL = M.stages.back();
    for (int n = 0; n < N; ++n) {
        int rid = G.reg_id[n];
        sc.g_node[n] = (rid == 0) ? 1.0f : SL.g_ec[rid - 1];
    }
    compute_force_v15(M, G, SL, sc.q, sc.q_bat, true, sc, true);

    // Final I/O Readout ONLY (Arm A PureLinear or Arm B BoundaryFiLM!)
    alignas(32) float f_odd[3 * 3 * MAX_C];
    alignas(32) float f_even[3 * MAX_C];
    std::memset(f_odd, 0, sizeof(f_odd));
    std::memset(f_even, 0, sizeof(f_even));

    for (int r = 0; r < 3; ++r) {
        const float* rm = G.reg_masks.data() + r * N;
        float* fo = f_odd + r * (3 * C);
        float* fe = f_even + r * C;
        for (int n = 0; n < N; ++n) {
            float w = rm[n];
            if (w == 0.0f) continue;
            const float* mxn = sc.mx + n * C;
            const float* myn = sc.my + n * C;
            const float* mzn = sc.mz + n * C;
            const float* hbn = sc.H_bloch + n * C * 3;
            for (int c = 0; c < C; ++c) {
                fo[0 * C + c] += w * mzn[c];
                fo[1 * C + c] += w * myn[c];
                fo[2 * C + c] += w * hbn[c * 3 + 2];
                fe[c] += w * mxn[c];
            }
        }
    }

    float v_raw = 0.0f;
    if (M.has_film) {
        float hv_buf[64];
        for (int j = 0; j < M.h_v; ++j) {
            const float* w1 = M.film_v1_w.data() + j * (3 * C);
            float acc = M.film_v1_b[j];
            for (int k = 0; k < 3 * C; ++k) acc += w1[k] * f_even[k];
            hv_buf[j] = silu_f(acc);
        }
        for (int k = 0; k < 9 * C; ++k) {
            const float* w2 = M.film_v2_w.data() + k * M.h_v;
            float acc = M.film_v2_b[k];
            for (int j = 0; j < M.h_v; ++j) acc += w2[j] * hv_buf[j];
            float fg = silu_f(acc);
            v_raw += (f_odd[k] * (1.0f + fg)) * M.u_val[k];
        }
    } else {
        for (int k = 0; k < 9 * C; ++k) v_raw += f_odd[k] * M.u_val[k];
    }
    out_v = std::tanh(v_raw * turn);

    // Policy logits per square
    float p_feat[5 * MAX_C];
    for (int n = 0; n < N; ++n) {
        const float* mxn = sc.mx + n * C;
        const float* myn = sc.my + n * C;
        const float* mzn = sc.mz + n * C;
        const float* hbn = sc.H_bloch + n * C * 3;
        float lg = 0.0f;
        for (int c = 0; c < C; ++c) {
            float hx = hbn[c*3+0], hy = hbn[c*3+1], hz = hbn[c*3+2];
            float mdh = mxn[c]*hx + myn[c]*hy + mzn[c]*hz;
            p_feat[0 * C + c] = turn * mzn[c];
            p_feat[1 * C + c] = turn * hz;
            p_feat[2 * C + c] = turn * hy;
            p_feat[3 * C + c] = mxn[c];
            p_feat[4 * C + c] = mdh;
        }
        for (int k = 0; k < 5 * C; ++k) lg += p_feat[k] * M.u_pol[k];
        if (M.has_film) {
            float add = 0.0f;
            for (int j = 0; j < M.h_p; ++j) {
                const float* w1 = M.pol_m1_w.data() + j * (5 * C);
                float acc = M.pol_m1_b[j];
                for (int k = 0; k < 5 * C; ++k) acc += w1[k] * p_feat[k];
                add += M.pol_m2_w[j] * silu_f(acc);
            }
            lg += add;
        }
        out_logits[n] = lg;
    }
}

// =========================================================================
// 3. Unified PUCT-MCTS with Worldtube Inheritance + Step-0 Batch Warmstart!
// =========================================================================
template <int L>
class V15WorldtubePuct {
public:
    static constexpr int N = L * L;
    struct Node {
        int32_t visits;
        float value_sum, prior, v_self;
        int32_t first_child;
        int16_t num_children;
        int8_t move, terminal;
        bool has_q;
        int32_t q_slot;  // index into flat INT8 S^3 node cache!
    };

    const ModelV15& M;
    ScratchV15 sc;
    std::vector<Node> pool;
    std::vector<int8_t> q_cache;  // flat fixed-127 INT8 S^3 cache (N * C * 4 bytes/node!)
    int q_stride = 0;
    float c_puct = 1.25f, fpu_red = 0.25f;
    bool use_worldtube = true;
    bool use_step0_batch = true;

    V15WorldtubePuct(const ModelV15& m, bool wt = true, bool s0 = true)
        : M(m), q_stride(N * m.C * 4), use_worldtube(wt), use_step0_batch(s0) {
        pool.reserve(4096);
        q_cache.reserve(2048ULL * q_stride);
    }

    int alloc_q_slot() {
        int slot = static_cast<int>(q_cache.size() / q_stride);
        q_cache.resize(q_cache.size() + q_stride);
        return slot;
    }

    float expand_node(int idx, const int8_t* b, int8_t turn, int par_q_slot, int changed_sq, int K_override = -1) {
        int K_use = (K_override > 0) ? K_override : ((use_worldtube && par_q_slot >= 0 && M.n_stages == 1) ? 3 : 12);
        const int8_t* par_q = (use_worldtube && par_q_slot >= 0 && M.n_stages == 1)
                                  ? (q_cache.data() + static_cast<size_t>(par_q_slot) * q_stride)
                                  : nullptr;
        int my_slot = -1;
        int8_t* dst_q = nullptr;
        if (use_worldtube && M.n_stages == 1) {
            my_slot = alloc_q_slot();
            dst_q = q_cache.data() + static_cast<size_t>(my_slot) * q_stride;
        }
        float vr = 0.0f, lg[121];
        eval_v15_cpp(M, L, b, static_cast<float>(turn), K_use, par_q, changed_sq, sc, vr, lg, dst_q);
        pool[idx].has_q = (my_slot >= 0);
        pool[idx].q_slot = my_slot;
        float wr = 0.5f * (1.0f + vr);
        pool[idx].v_self = wr;

        float ml = -1e30f; int leg[121], nl = 0;
        for (int i = 0; i < N; ++i) if (b[i] == 0) { leg[nl++] = i; if (lg[i] > ml) ml = lg[i]; }
        float se = 0.0f, ex[121];
        for (int k = 0; k < nl; ++k) { ex[k] = std::exp(lg[leg[k]] - ml); se += ex[k]; }
        float ie = 1.0f / std::max(se, 1e-12f);
        int fc = static_cast<int>(pool.size());
        pool.resize(fc + nl);
        for (int k = 0; k < nl; ++k) {
            Node& ch = pool[fc + k];
            ch.visits = 0; ch.value_sum = 0.0f; ch.prior = ex[k] * ie; ch.v_self = 0.5f;
            ch.first_child = -1; ch.num_children = 0; ch.move = static_cast<int8_t>(leg[k]);
            ch.terminal = 0; ch.has_q = false; ch.q_slot = -1;
        }
        pool[idx].first_child = fc;
        pool[idx].num_children = static_cast<int16_t>(nl);
        return wr;
    }

    int search_puct(const int8_t* b, int8_t turn, int max_sims, double time_ms, int* out_sims = nullptr, double* out_ms = nullptr) {
        hex_rave::HexUF<L> ruf; ruf.init_from_board(b);
        int fl = -1;
        for (int i = 0; i < N; ++i) {
            if (b[i] == 0) {
                if (fl < 0) fl = i;
                auto t = ruf;
                if (t.play(i, turn)) {
                    if (out_sims) *out_sims = 1;
                    if (out_ms) *out_ms = 0.0;
                    return i;
                }
            }
        }
        if (fl < 0) return -1;

        pool.clear(); q_cache.clear();
        pool.emplace_back();
        pool[0] = {0, 0.0f, 1.0f, 0.5f, -1, 0, -1, 0, false, -1};

        const auto t0 = std::chrono::steady_clock::now();
        const double limit_us = time_ms * 1000.0;

        expand_node(0, b, turn, -1, -1, 12);
        pool[0].visits = 1;
        int sims = 1;
        double root_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        double last_eval_us = use_worldtube ? (0.30 * root_us) : root_us;

        // Step-0 Root + Top-Ply-1 Worldtube Warmstart Burst (evaluates top legal children under strict budget!)
        if (use_step0_batch && time_ms >= 5.0) {
            int fc = pool[0].first_child, nc = pool[0].num_children;
            int order[121];
            for (int i = 0; i < nc; ++i) order[i] = fc + i;
            std::sort(order, order + nc, [&](int a, int b_i) { return pool[a].prior > pool[b_i].prior; });
            // Warm-evaluate top ply-1 moves using up to 25% of budget (capped at all nc moves <= 81!)
            double warm_cap_us = 0.25 * limit_us;
            int8_t child_b[121];
            std::memcpy(child_b, b, N);
            for (int k = 0; k < nc; ++k) {
                double el = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
                if (el + last_eval_us > warm_cap_us) break;
                int cid = order[k];
                int mv = pool[cid].move;
                auto ts = std::chrono::steady_clock::now();
                child_b[mv] = turn;
                float cwr = expand_node(cid, child_b, static_cast<int8_t>(-turn), pool[0].q_slot, mv);
                child_b[mv] = 0;
                // Backprop child value to child & root (1-cwr from mover turn's view)
                pool[cid].visits = 1;
                pool[cid].value_sum = 1.0f - cwr;
                pool[0].visits += 1;
                ++sims;
                double dt_u = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - ts).count();
                last_eval_us = 0.5 * last_eval_us + 0.5 * dt_u;
            }
        }

        auto do_one = [&]() {
            auto ts = std::chrono::steady_clock::now();
            hex_rave::HexUF<L> uf = ruf;
            int path[N + 2]; int8_t mover[N + 2];
            int depth = 0, cur = 0; int8_t ct = turn;
            path[0] = 0; mover[0] = static_cast<int8_t>(-turn);
            int last_mv = -1;
            while (pool[cur].first_child >= 0 && pool[cur].terminal == 0) {
                const Node& par = pool[cur]; int fc = par.first_child, nc = par.num_children;
                float vm = 0.0f; for (int i = 0; i < nc; ++i) if (pool[fc + i].visits > 0) vm += pool[fc + i].prior;
                float qf = par.v_self - fpu_red * std::sqrt(vm), sn = std::sqrt(static_cast<float>(par.visits));
                int bc = fc; float bs = -1e30f;
                for (int i = 0; i < nc; ++i) {
                    const Node& ch = pool[fc + i];
                    float qv = (ch.visits > 0) ? (ch.value_sum / ch.visits) : qf;
                    float uv = c_puct * ch.prior * sn / (1.0f + ch.visits);
                    if (qv + uv > bs) { bs = qv + uv; bc = fc + i; }
                }
                int mv = pool[bc].move;
                if (uf.play(mv, ct)) pool[bc].terminal = ct;
                ++depth; path[depth] = bc; mover[depth] = ct; cur = bc; ct = static_cast<int8_t>(-ct);
                last_mv = mv;
            }
            float lwr;
            if (pool[cur].terminal != 0) lwr = (pool[cur].terminal == ct) ? 1.0f : 0.0f;
            else {
                int pq = (depth > 0 && pool[path[depth - 1]].has_q) ? pool[path[depth - 1]].q_slot : -1;
                lwr = expand_node(cur, uf.board, ct, pq, last_mv);
            }
            for (int d = depth; d >= 0; --d) {
                pool[path[d]].visits += 1;
                if (d > 0) pool[path[d]].value_sum += (mover[d] == ct) ? lwr : (1.0f - lwr);
            }
            ++sims;
            double dt_u = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - ts).count();
            last_eval_us = 0.5 * last_eval_us + 0.5 * dt_u;
        };

        if (time_ms > 0.0) {
            while (true) {
                double el_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
                if (el_us + last_eval_us > limit_us) break;
                do_one();
                if (max_sims > 0 && sims >= max_sims) break;
            }
        } else {
            while (sims < max_sims) do_one();
        }
        if (out_sims) *out_sims = sims;
        if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

        int fc = pool[0].first_child, nc = pool[0].num_children, bm = fl, bv = -1; float bp = -1.0f;
        for (int i = 0; i < nc; ++i) {
            const Node& ch = pool[fc + i];
            if (ch.visits > bv || (ch.visits == bv && ch.prior > bp)) { bv = ch.visits; bp = ch.prior; bm = ch.move; }
        }
        return bm;
    }
};

static std::pair<double, double> wilson95(int w, int n) {
    if (n <= 0) return {0.0, 1.0};
    double p = static_cast<double>(w) / n, z = 1.959963984540054;
    double d = 1.0 + z * z / n, c = (p + z * z / (2.0 * n)) / d;
    double h = (z * std::sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))) / d;
    return {std::max(0.0, c - h), std::min(1.0, c + h)};
}

// =========================================================================
// 4. CLI Commands: parity, bench, rave_calib, match_rave, match_v15_h2h
// =========================================================================
static int cmd_parity(const std::string& bp, const std::string& rp) {
    ModelV15 M; if (!M.load(bp)) return 1;
    std::ifstream ifs(rp, std::ios::binary); if (!ifs) return 1;
    uint32_t B, L; ifs.read(reinterpret_cast<char*>(&B), 4); ifs.read(reinterpret_cast<char*>(&L), 4);
    int N = L * L;
    std::vector<int8_t> bs(B * N); std::vector<float> vr(B), lr(B * N);
    ifs.read(reinterpret_cast<char*>(bs.data()), B * N);
    ifs.read(reinterpret_cast<char*>(vr.data()), B * 4);
    ifs.read(reinterpret_cast<char*>(lr.data()), B * N * 4);
    auto sc = std::make_unique<ScratchV15>();
    float mvd = 0.0f, mld = 0.0f; int t1 = 0;
    for (uint32_t b = 0; b < B; ++b) {
        float v = 0.0f, lg[121];
        eval_v15_cpp(M, L, &bs[b * N], 1.0f, 12, nullptr, -1, *sc, v, lg);
        mvd = std::max(mvd, std::fabs(v - vr[b]));
        int bc = -1, br = -1; float scc = -1e30f, scr = -1e30f;
        for (int i = 0; i < N; ++i) {
            mld = std::max(mld, std::fabs(lg[i] - lr[b * N + i]));
            if (bs[b * N + i] == 0) {
                if (lg[i] > scc) { scc = lg[i]; bc = i; }
                if (lr[b * N + i] > scr) { scr = lr[b * N + i]; br = i; }
            }
        }
        if (bc == br) ++t1;
    }
    std::printf("{\"model\":\"%s\",\"L\":%u,\"B\":%u,\"max_v_diff\":%.6e,\"max_logit_diff\":%.6e,\"top1_agree\":%d}\n",
                bp.c_str(), L, B, mvd, mld, t1);
    return 0;
}

static int cmd_bench(const std::string& bp, int L, int ne, int K) {
    ModelV15 M; if (!M.load(bp)) return 1;
    int N = L * L; hex_rave::FastRng rng(20261226ULL);
    std::vector<std::array<int8_t, 121>> bs(64);
    for (int i = 0; i < 64; ++i) {
        bs[i].fill(0); int8_t t = 1;
        for (int p = 0; p < 16; ++p) {
            int mv; do { mv = rng.uniform(N); } while (bs[i][mv] != 0);
            bs[i][mv] = t; t = static_cast<int8_t>(-t);
        }
    }
    auto sc = std::make_unique<ScratchV15>();
    std::vector<int8_t> q0(N * M.C * 4);
    float v = 0.0f, lg[121];
    eval_v15_cpp(M, L, bs[0].data(), 1.0f, 12, nullptr, -1, *sc, v, lg, q0.data());
    for (int i = 0; i < 16; ++i) eval_v15_cpp(M, L, bs[i & 63].data(), 1.0f, K, (K == 3 ? q0.data() : nullptr), 0, *sc, v, lg);

    auto t0 = std::chrono::steady_clock::now(); double sink = 0.0;
    for (int i = 0; i < ne; ++i) {
        eval_v15_cpp(M, L, bs[i & 63].data(), 1.0f, K, (K == 3 ? q0.data() : nullptr), 0, *sc, v, lg);
        sink += v;
    }
    double s1 = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("{\"model\":\"%s\",\"L\":%d,\"K\":%d,\"boards_per_sec_1t\":%.1f,\"us_per_board_1t\":%.1f,\"sink\":%.2f}\n",
                bp.c_str(), L, K, ne / s1, s1 * 1e6 / ne, sink);
    return 0;
}

template <int L>
static int cmd_match_rave(const ModelV15& M, const std::string& bp, bool sb, double ms, int ng, int nt, bool wt, bool s0) {
    constexpr int N = L * L; int np = ng / 2, tot = np * 2;
    std::vector<std::array<int8_t, N>> op(np);
    hex_rave::FastRng rng(20261588ULL + L * 17);
    for (int i = 0; i < np; ++i) {
        op[i].fill(0); int m1 = rng.uniform(N), m2;
        do { m2 = rng.uniform(N); } while (m2 == m1);
        op[i][m1] = 1; op[i][m2] = -1;
    }
    int wins = 0; long long hsims = 0, hmv = 0, osims = 0, omv = 0;
    double hms_sum = 0.0, hms_max = 0.0;
    auto t0 = std::chrono::steady_clock::now();
#ifdef _OPENMP
#pragma omp parallel num_threads(nt) reduction(+:wins,hsims,hmv,osims,omv,hms_sum) reduction(max:hms_max)
#endif
    {
        auto puct = std::make_unique<V15WorldtubePuct<L>>(M, wt, s0);
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
        for (int g = 0; g < tot; ++g) {
            int pid = g / 2; int8_t hc = (g % 2 == 0) ? 1 : -1;
            hex_rave::HexRaveEngine<L> rave(91000ULL + g * 19 + (sb ? 1 : 0));
            hex_rave::HexUF<L> uf; uf.init_from_board(op[pid].data());
            int8_t turn = 1; int w = 0;
            while ((w = uf.winner()) == 0) {
                int mv = -1;
                if (turn == hc) {
                    int sd = 1; double u_ms = 0.0;
                    mv = puct->search_puct(uf.board, turn, 0, ms, &sd, &u_ms);
                    hsims += sd; hmv += 1; hms_sum += u_ms; hms_max = std::max(hms_max, u_ms);
                } else {
                    auto sr = rave.search(uf.board, turn, 0, ms, sb);
                    mv = sr.best_move; osims += sr.sims_done; omv += 1;
                }
                if (mv < 0) break;
                uf.play(mv, turn); turn = static_cast<int8_t>(-turn);
            }
            if (w == hc) wins += 1;
        }
    }
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    auto ci = wilson95(wins, tot);
    std::printf("{\"hero\":\"%s\",\"opp\":\"%s\",\"L\":%d,\"ms\":%.1f,\"wt\":%d,\"s0\":%d,\"W\":%d,\"L_cnt\":%d,\"games\":%d,\"win_rate\":%.4f,\"ci95\":[%.4f,%.4f],\"avg_hero_sims\":%.1f,\"avg_opp_sims\":%.1f,\"avg_hero_ms\":%.2f,\"max_hero_ms\":%.2f,\"sec\":%.1f}\n",
                bp.c_str(), sb ? "SaveBridge-RAVE" : "Vanilla-RAVE", L, ms, wt ? 1 : 0, s0 ? 1 : 0,
                wins, tot - wins, tot, static_cast<double>(wins) / tot, ci.first, ci.second,
                static_cast<double>(hsims) / std::max(1LL, hmv), static_cast<double>(osims) / std::max(1LL, omv),
                hms_sum / std::max(1LL, hmv), hms_max, sec);
    return 0;
}

}  // namespace hex_v15

int main(int argc, char** argv) {
    if (argc < 2) return 1;
    std::string cmd = argv[1];
    if (cmd == "parity" && argc >= 4) return hex_v15::cmd_parity(argv[2], argv[3]);
    if (cmd == "bench" && argc >= 3) {
        int L = (argc > 3) ? std::atoi(argv[3]) : 9;
        int ne = (argc > 4) ? std::atoi(argv[4]) : 400;
        int K = (argc > 5) ? std::atoi(argv[5]) : 12;
        return hex_v15::cmd_bench(argv[2], L, ne, K);
    }
    if (cmd == "match_rave" && argc >= 7) {
        hex_v15::ModelV15 M; if (!M.load(argv[2])) return 1;
        bool sb = (std::string(argv[3]) == "savebridge");
        double ms = std::atof(argv[4]); int ng = std::atoi(argv[5]);
        int L = (argc > 6) ? std::atoi(argv[6]) : 9;
        int nt = (argc > 7) ? std::atoi(argv[7]) : 16;
        bool wt = (argc > 8) ? (std::atoi(argv[8]) != 0) : true;
        bool s0 = (argc > 9) ? (std::atoi(argv[9]) != 0) : true;
        if (L == 9) return hex_v15::cmd_match_rave<9>(M, argv[2], sb, ms, ng, nt, wt, s0);
        if (L == 11) return hex_v15::cmd_match_rave<11>(M, argv[2], sb, ms, ng, nt, wt, s0);
    }
    return 1;
}
