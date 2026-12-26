// Protocol v11-Hex Phase 3 — Fused L1-Cache C++20 SIMD (4x16 Channel-Major AVX2 W8A8->INT32 & FP32) + Unified PUCT-MCTS.
//
// Zero horizontal reductions (hsum), zero scalar lrintf, zero int16 saturation:
//   - Channel-major, node-contiguous 32-byte aligned layout: [3][C][N_pad] (N_pad=96 for 9x9, 128 for 11x11).
//   - Exact 4x16 register-blocked AVX2 W8A8->INT32 microkernel:
//       * On AVX-VNNI: 4-way k-interleaved uint8(q+128) x int8 via vpdpbusd + exact 128*row_sum subtraction.
//       * On AVX2 (Zen 2 / Haswell+): 2-way k-interleaved full 8-bit [-127,+127] x [-127,+127] via _mm256_madd_epi16
//         directly into 8x int32 YMM accumulators (4 output rows x 16 board squares, ZERO saturation, ZERO hsum!).
//   - Exact 4x16 register-blocked AVX2 FP32 FMA microkernel (8 FMAs per 2 loads, ZERO hsum!).
//   - Fully AVX2-vectorized 4-substep ComplexWave Jacobi, Meissner backreaction, and Cayley LLG across N_pad.
//   - Unified Single-Tree PUCT-MCTS with mandatory FPU reduction (Q_fpu = V_parent - 0.25*sqrt(visited_policy_mass))
//     and 4-iter warm-started Wall-Battery PCG from parent potentials.
//
// Build: g++ -std=c++20 -O3 -march=native -ffast-math -fopenmp native/hex9_spinor_mcts.cpp -o bin_hex9_spinor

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

#if defined(__AVX2__) || defined(__AVXVNNI__)
#include <immintrin.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

#include "hex9_rave_lib.cpp"

namespace hex_spinor {

static inline float fp16_to_f32(uint16_t h) {
    uint32_t s = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x03FFu;
    uint32_t bits;
    if (e == 0) {
        if (m == 0) { bits = s; }
        else {
            e = 127 - 14;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            m &= 0x03FFu;
            bits = s | (e << 23) | (m << 13);
        }
    } else if (e == 31) {
        bits = s | 0x7F800000u | (m << 13);
    } else {
        bits = s | ((e + (127 - 15)) << 23) | (m << 13);
    }
    float out;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
}

static inline int pad16(int x) { return (x + 15) & ~15; }

// =========================================================================
// 1. Precomputed Hex Geometry (L=9 or L=11)
// =========================================================================
static constexpr int H1_DR[6] = {-1, +1, 0, 0, -1, +1};
static constexpr int H1_DC[6] = { 0,  0,-1,+1, +1, -1};
static constexpr int B2_DR[6] = {+1, -1, +1, -1, +2, -2};
static constexpr int B2_DC[6] = {-2, +2, +1, -1, -1, +1};
static constexpr int B2_E1R[6]= { 0,  0, +1, -1, +1, -1};
static constexpr int B2_E1C[6]= {-1, +1,  0,  0,  0,  0};
static constexpr int B2_E2R[6]= {+1, -1,  0,  0, +1, -1};
static constexpr int B2_E2C[6]= {-1, +1, +1, -1, -1, +1};

struct StaticHexGeom {
    int L, N, N_pad;
    int S1, h1_j0, h1_j1;   // 1-cell halo for Pond Jacobi (prefix=16, stride=S1=L+2)
    int S2, h2_j0, h2_j1;   // 2-cell halo for 1-ring + 2-bridge (prefix=32, stride=S2=L+4)
    int o1_h1[6];           // 6 1-ring offsets in 1-cell halo
    int o1_h2[6];           // 6 1-ring offsets in 2-cell halo
    int o2_h2[6];           // 6 2-bridge offsets in 2-cell halo

    std::vector<std::array<int, 6>> n1_idx;
    std::vector<int> n1_cnt;
    alignas(32) float deg_frac[128];
    alignas(32) float deg_frac_h1[224];
    alignas(32) float mask_h1[224];
    alignas(32) float wall_bias[128];
    uint8_t reg_id[128];
    float inv_reg_cnt[3];

    struct B2Edge { int j, e1, e2; };
    std::vector<std::array<B2Edge, 6>> b2_list;
    std::vector<int> b2_cnt;

    struct B2Quad { int u, v, e1, e2; };
    std::vector<B2Quad> b2_quads;

    struct WallBr { int anc, e1, e2; };
    std::vector<WallBr> rn, rs, bw, be;
    uint8_t is_red_top[128], is_red_bot[128], is_blu_lft[128], is_blu_rgt[128];

    explicit StaticHexGeom(int L_) : L(L_), N(L_ * L_), N_pad(pad16(L_ * L_)) {
        S1 = L + 2;
        h1_j0 = (16 + S1) & ~7;
        h1_j1 = ((16 + (L + 1) * S1) + 7) & ~7;
        S2 = L + 4;
        h2_j0 = (32 + 2 * S2) & ~7;
        h2_j1 = ((32 + (L + 2) * S2) + 7) & ~7;
        for (int k = 0; k < 6; ++k) {
            o1_h1[k] = H1_DR[k] * S1 + H1_DC[k];
            o1_h2[k] = H1_DR[k] * S2 + H1_DC[k];
            o2_h2[k] = B2_DR[k] * S2 + B2_DC[k];
        }
        n1_idx.resize(N);
        n1_cnt.assign(N, 0);
        b2_list.resize(N);
        b2_cnt.assign(N, 0);
        std::memset(deg_frac, 0, sizeof(deg_frac));
        std::memset(deg_frac_h1, 0, sizeof(deg_frac_h1));
        std::memset(mask_h1, 0, sizeof(mask_h1));
        std::memset(wall_bias, 0, sizeof(wall_bias));
        std::memset(reg_id, 0, sizeof(reg_id));
        std::memset(is_red_top, 0, sizeof(is_red_top));
        std::memset(is_red_bot, 0, sizeof(is_red_bot));
        std::memset(is_blu_lft, 0, sizeof(is_blu_lft));
        std::memset(is_blu_rgt, 0, sizeof(is_blu_rgt));

        int rcnt[3] = {0, 0, 0};
        for (int r = 0; r < L; ++r) {
            for (int c = 0; c < L; ++c) {
                int i = r * L + c;
                int hi1 = 16 + (r + 1) * S1 + (c + 1);
                mask_h1[hi1] = 1.0f;
                bool on_r = (r == 0 || r == L - 1);
                bool on_c = (c == 0 || c == L - 1);
                uint8_t rid = (on_r && on_c) ? 2 : ((on_r || on_c) ? 1 : 0);
                reg_id[i] = rid;
                rcnt[rid]++;
                float wb = 0.0f;
                if (on_r) wb += 1.0f;
                if (on_c) wb -= 1.0f;
                wall_bias[i] = wb;
                if (r == 0) is_red_top[i] = 1;
                if (r == L - 1) is_red_bot[i] = 1;
                if (c == 0) is_blu_lft[i] = 1;
                if (c == L - 1) is_blu_rgt[i] = 1;

                for (int k = 0; k < 6; ++k) {
                    int nr = r + H1_DR[k], nc = c + H1_DC[k];
                    if (nr >= 0 && nr < L && nc >= 0 && nc < L) n1_idx[i][n1_cnt[i]++] = nr * L + nc;
                }
                deg_frac[i] = static_cast<float>(n1_cnt[i]) / 6.0f;
                deg_frac_h1[hi1] = deg_frac[i];

                for (int k = 0; k < 6; ++k) {
                    int nr = r + B2_DR[k], nc = c + B2_DC[k];
                    if (nr >= 0 && nr < L && nc >= 0 && nc < L) {
                        int j = nr * L + nc;
                        int e1 = (r + B2_E1R[k]) * L + (c + B2_E1C[k]);
                        int e2 = (r + B2_E2R[k]) * L + (c + B2_E2C[k]);
                        b2_list[i][b2_cnt[i]++] = B2Edge{j, e1, e2};
                        if (i < j) b2_quads.push_back(B2Quad{i, j, e1, e2});
                    }
                }
            }
        }
        for (int q = 0; q < 3; ++q) inv_reg_cnt[q] = 1.0f / std::max(1, rcnt[q]);
        for (int c = 0; c < L - 1; ++c) rn.push_back({1 * L + c, c, c + 1});
        for (int c = 1; c < L; ++c)     rs.push_back({(L - 2) * L + c, (L - 1) * L + c, (L - 1) * L + c - 1});
        for (int r = 0; r < L - 1; ++r) bw.push_back({r * L + 1, r * L, (r + 1) * L});
        for (int r = 1; r < L; ++r)     be.push_back({r * L + (L - 2), r * L + (L - 1), (r - 1) * L + (L - 1)});
    }
};

static inline const StaticHexGeom& get_static_geom(int L) {
    static const StaticHexGeom g9(9);
    static const StaticHexGeom g11(11);
    return (L == 9) ? g9 : g11;
}

// =========================================================================
// 2. Exact O(E) Anshelevich Wall-Battery PCG (Cold 16 / Warm 4 iters)
// =========================================================================
struct WallBattResult {
    alignas(32) float u_even[2][128];
    alignas(32) float u_odd[2][128];
    float dlogG[2];
    float phi[4][121];
};

static void solve_one_wb_pcg(
    const StaticHexGeom& G, const int8_t* b, int color, bool use_2br, int n_iters,
    const float* phi_init, float* phi_out, float* u_out, float& E_wall_out
) {
    const int N = G.N;
    float r_node[121];
    uint8_t is_o[121], is_e[121];
    constexpr float R_F = 1.0f / 32.0f;
    constexpr float SIG_INS = 1e-4f;

    for (int i = 0; i < N; ++i) {
        int v = static_cast<int>(b[i]) * color;
        is_o[i] = (v < 0) ? 1 : 0;
        is_e[i] = (v == 0) ? 1 : 0;
        r_node[i] = (v > 0) ? R_F : 1.0f;
    }

    float sig1[121][6], sig_w1[121], sig_w2[121], sig_w1_tot[121], sig_w2_tot[121];
    const uint8_t* w1m = (color == 1) ? G.is_red_top : G.is_blu_lft;
    const uint8_t* w2m = (color == 1) ? G.is_red_bot : G.is_blu_rgt;

    for (int i = 0; i < N; ++i) {
        int nc = G.n1_cnt[i];
        for (int k = 0; k < nc; ++k) {
            int j = G.n1_idx[i][k];
            sig1[i][k] = (is_o[i] || is_o[j]) ? SIG_INS : (2.0f / (r_node[i] + r_node[j]));
        }
        float sw = is_o[i] ? SIG_INS : (2.0f / r_node[i]);
        sig_w1[i] = w1m[i] ? sw : 0.0f;
        sig_w2[i] = w2m[i] ? sw : 0.0f;
        sig_w1_tot[i] = sig_w1[i];
        sig_w2_tot[i] = sig_w2[i];
    }

    float sig2[121][6];
    const auto& wb1 = (color == 1) ? G.rn : G.bw;
    const auto& wb2 = (color == 1) ? G.rs : G.be;
    float w1_br[16], w2_br[16];

    if (use_2br) {
        for (int i = 0; i < N; ++i) {
            int bc = G.b2_cnt[i];
            for (int k = 0; k < bc; ++k) {
                const auto& e = G.b2_list[i][k];
                sig2[i][k] = (!is_o[i] && !is_o[e.j] && is_e[e.e1] && is_e[e.e2]) ? 16.0f : 0.0f;
            }
        }
        for (size_t q = 0; q < wb1.size(); ++q) {
            w1_br[q] = (!is_o[wb1[q].anc] && is_e[wb1[q].e1] && is_e[wb1[q].e2]) ? 16.0f : 0.0f;
            sig_w1_tot[wb1[q].anc] += w1_br[q];
        }
        for (size_t q = 0; q < wb2.size(); ++q) {
            w2_br[q] = (!is_o[wb2[q].anc] && is_e[wb2[q].e1] && is_e[wb2[q].e2]) ? 16.0f : 0.0f;
            sig_w2_tot[wb2[q].anc] += w2_br[q];
        }
    }

    float diag_A[121], inv_diag[121], rhs[121];
    for (int i = 0; i < N; ++i) {
        float d = sig_w1_tot[i] + sig_w2_tot[i];
        int nc = G.n1_cnt[i];
        for (int k = 0; k < nc; ++k) d += sig1[i][k];
        if (use_2br) {
            int bc = G.b2_cnt[i];
            for (int k = 0; k < bc; ++k) d += sig2[i][k];
        }
        diag_A[i] = d;
        inv_diag[i] = 1.0f / std::max(d, 1e-12f);
        rhs[i] = sig_w1_tot[i] - sig_w2_tot[i];
    }

    auto matvec = [&](const float* x, float* y) {
        for (int i = 0; i < N; ++i) {
            float acc = diag_A[i] * x[i];
            int nc = G.n1_cnt[i];
            for (int k = 0; k < nc; ++k) acc -= sig1[i][k] * x[G.n1_idx[i][k]];
            if (use_2br) {
                int bc = G.b2_cnt[i];
                for (int k = 0; k < bc; ++k) {
                    if (sig2[i][k] > 0.0f) acc -= sig2[i][k] * x[G.b2_list[i][k].j];
                }
            }
            y[i] = acc;
        }
    };

    float r[121], z[121], p[121], Ap[121];
    if (phi_init) {
        std::memcpy(phi_out, phi_init, N * sizeof(float));
        matvec(phi_out, Ap);
        for (int i = 0; i < N; ++i) r[i] = rhs[i] - Ap[i];
    } else {
        std::memset(phi_out, 0, N * sizeof(float));
        std::memcpy(r, rhs, N * sizeof(float));
    }

    double rz = 0.0;
    for (int i = 0; i < N; ++i) {
        z[i] = inv_diag[i] * r[i];
        p[i] = z[i];
        rz += static_cast<double>(r[i]) * static_cast<double>(z[i]);
    }

    for (int it = 0; it < n_iters; ++it) {
        if (rz <= 1e-26) break;
        matvec(p, Ap);
        double pAp = 0.0;
        for (int i = 0; i < N; ++i) pAp += static_cast<double>(p[i]) * static_cast<double>(Ap[i]);
        if (pAp <= 1e-30) break;
        float alpha = static_cast<float>(rz / pAp);
        double rz_new = 0.0;
        for (int i = 0; i < N; ++i) {
            phi_out[i] += alpha * p[i];
            r[i] -= alpha * Ap[i];
            z[i] = inv_diag[i] * r[i];
            rz_new += static_cast<double>(r[i]) * static_cast<double>(z[i]);
        }
        float beta = static_cast<float>(rz_new / rz);
        for (int i = 0; i < N; ++i) p[i] = z[i] + beta * p[i];
        rz = rz_new;
    }

    for (int i = 0; i < N; ++i) {
        float acc = 0.0f;
        int nc = G.n1_cnt[i];
        for (int k = 0; k < nc; ++k) {
            float df = phi_out[i] - phi_out[G.n1_idx[i][k]];
            acc += sig1[i][k] * df * df;
        }
        float d1 = phi_out[i] - 1.0f, d2 = phi_out[i] + 1.0f;
        u_out[i] = 0.5f * acc + sig_w1[i] * d1 * d1 + sig_w2[i] * d2 * d2;
    }
    if (use_2br) {
        for (const auto& q : G.b2_quads) {
            if (!is_o[q.u] && !is_o[q.v] && is_e[q.e1] && is_e[q.e2]) {
                float df = phi_out[q.u] - phi_out[q.v];
                float e4 = 4.0f * df * df;
                u_out[q.u] += e4; u_out[q.v] += e4; u_out[q.e1] += e4; u_out[q.e2] += e4;
            }
        }
        for (size_t q = 0; q < wb1.size(); ++q) {
            if (w1_br[q] > 0.0f) {
                float df = phi_out[wb1[q].anc] - 1.0f;
                float e3 = (16.0f / 3.0f) * df * df;
                u_out[wb1[q].anc] += e3; u_out[wb1[q].e1] += e3; u_out[wb1[q].e2] += e3;
            }
        }
        for (size_t q = 0; q < wb2.size(); ++q) {
            if (w2_br[q] > 0.0f) {
                float df = phi_out[wb2[q].anc] + 1.0f;
                float e3 = (16.0f / 3.0f) * df * df;
                u_out[wb2[q].anc] += e3; u_out[wb2[q].e1] += e3; u_out[wb2[q].e2] += e3;
            }
        }
    }
    float Etot = 0.0f;
    for (int i = 0; i < N; ++i) Etot += u_out[i];
    E_wall_out = Etot;
}

static void compute_wall_battery_cpp(
    int L, const int8_t* board, int n_iters, const float (*phi_inits)[121], WallBattResult& out
) {
    const auto& G = get_static_geom(L);
    const int N = G.N;
    float u_p1[121], u_m1[121], u_p2[121], u_m2[121];
    float E_p1 = 0.0f, E_m1 = 0.0f, E_p2 = 0.0f, E_m2 = 0.0f;
    solve_one_wb_pcg(G, board, +1, false, n_iters, phi_inits ? phi_inits[0] : nullptr, out.phi[0], u_p1, E_p1);
    solve_one_wb_pcg(G, board, -1, false, n_iters, phi_inits ? phi_inits[1] : nullptr, out.phi[1], u_m1, E_m1);
    solve_one_wb_pcg(G, board, +1, true,  n_iters, phi_inits ? phi_inits[2] : nullptr, out.phi[2], u_p2, E_p2);
    solve_one_wb_pcg(G, board, -1, true,  n_iters, phi_inits ? phi_inits[3] : nullptr, out.phi[3], u_m2, E_m2);

    constexpr float EPS = 1e-6f;
    const float inv_p1 = static_cast<float>(N) / (E_p1 + EPS);
    const float inv_m1 = static_cast<float>(N) / (E_m1 + EPS);
    const float inv_p2 = static_cast<float>(N) / (E_p2 + EPS);
    const float inv_m2 = static_cast<float>(N) / (E_m2 + EPS);

    std::memset(out.u_even, 0, sizeof(out.u_even));
    std::memset(out.u_odd, 0, sizeof(out.u_odd));
    for (int i = 0; i < N; ++i) {
        float tp1 = std::log1p(u_p1[i] * inv_p1);
        float tm1 = std::log1p(u_m1[i] * inv_m1);
        float tp2 = std::log1p(u_p2[i] * inv_p2);
        float tm2 = std::log1p(u_m2[i] * inv_m2);
        out.u_even[0][i] = tp1 + tm1;
        out.u_odd[0][i]  = tp1 - tm1;
        out.u_even[1][i] = tp2 + tm2;
        out.u_odd[1][i]  = tp2 - tm2;
    }
    out.dlogG[0] = std::log((E_p1 + EPS) / (E_m1 + EPS));
    out.dlogG[1] = std::log((E_p2 + EPS) / (E_m2 + EPS));
}

// =========================================================================
// 3. Channel-Major 4x16 Register-Blocked AVX2 Microkernels (FP32 FMA & L1-INT8 W8A32 FMA!)
// =========================================================================
static constexpr int NP_STRIDE = 144;   // 576 B = 9 * 64B: 32-byte aligned AND coprime to 4096 (zero L1 set aliasing!)
static constexpr int POND_STRIDE = 224; // 896 B = 14 * 64B: 1-cell halo layout for L=9 (11x11) and L=11 (13x13)
static constexpr int HALO2_SIZE = 320;  // 2-cell halo buffer with 32-float guard prefix for 1-ring + 2-bridge AVX2!

struct ChannelMatrix {
    int rows = 0;
    int cols = 0;
    bool is_i8 = false;
    float scale = 1.0f;
    std::vector<float> f32;   // rows * cols (used only for FP32 models)
    std::vector<int8_t> i8;   // rows * cols (compact L1-resident INT8 weights: <= 32 KiB total!)

    void init_fp32(int R, int K, const float* src) {
        rows = R; cols = K; is_i8 = false; scale = 1.0f;
        f32.assign(src, src + static_cast<size_t>(R) * K);
        i8.clear();
    }

    void init_int8(int R, int K, float sc, const int8_t* src) {
        rows = R; cols = K; is_i8 = true; scale = sc;
        i8.assign(src, src + static_cast<size_t>(R) * K);
        f32.clear();
    }
};

// Core 4x16 Channel-Major AVX2 FMA GEMM: Y[r * NP_STRIDE + j] (+)= sign_mul * sum_k W[r, k] * X[k * NP_STRIDE + j]
// For INT8 models: weights stay compact as int8_t in L1d (<= 32 KiB!), unpacked on-the-fly in registers and scaled ONCE!
static inline void gemm_channel_4x16(
    const ChannelMatrix& W,
    const float* __restrict__ X,
    int N_pad,
    float* __restrict__ Y,
    bool add_to_y,
    float sign_mul = 1.0f
) {
    const int R = W.rows;
    const int K = W.cols;
    if (!W.is_i8) {
#if defined(__AVX2__)
        const float* __restrict__ wf = W.f32.data();
        const __m256 vsgn = _mm256_set1_ps(sign_mul);
        int r = 0;
        for (; r + 3 < R; r += 4) {
            const float* w0 = wf + static_cast<size_t>(r + 0) * K;
            const float* w1 = wf + static_cast<size_t>(r + 1) * K;
            const float* w2 = wf + static_cast<size_t>(r + 2) * K;
            const float* w3 = wf + static_cast<size_t>(r + 3) * K;
            float* y0 = Y + static_cast<size_t>(r + 0) * NP_STRIDE;
            float* y1 = Y + static_cast<size_t>(r + 1) * NP_STRIDE;
            float* y2 = Y + static_cast<size_t>(r + 2) * NP_STRIDE;
            float* y3 = Y + static_cast<size_t>(r + 3) * NP_STRIDE;
            for (int j = 0; j < N_pad; j += 16) {
                __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
                __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
                __m256 a20 = _mm256_setzero_ps(), a21 = _mm256_setzero_ps();
                __m256 a30 = _mm256_setzero_ps(), a31 = _mm256_setzero_ps();
                const float* xk = X + j;
                for (int k = 0; k < K; ++k, xk += NP_STRIDE) {
                    __m256 x0 = _mm256_load_ps(xk);
                    __m256 x1 = _mm256_load_ps(xk + 8);
                    __m256 vw0 = _mm256_set1_ps(w0[k]);
                    __m256 vw1 = _mm256_set1_ps(w1[k]);
                    __m256 vw2 = _mm256_set1_ps(w2[k]);
                    __m256 vw3 = _mm256_set1_ps(w3[k]);
                    a00 = _mm256_fmadd_ps(vw0, x0, a00); a01 = _mm256_fmadd_ps(vw0, x1, a01);
                    a10 = _mm256_fmadd_ps(vw1, x0, a10); a11 = _mm256_fmadd_ps(vw1, x1, a11);
                    a20 = _mm256_fmadd_ps(vw2, x0, a20); a21 = _mm256_fmadd_ps(vw2, x1, a21);
                    a30 = _mm256_fmadd_ps(vw3, x0, a30); a31 = _mm256_fmadd_ps(vw3, x1, a31);
                }
                if (sign_mul != 1.0f) {
                    a00 = _mm256_mul_ps(a00, vsgn); a01 = _mm256_mul_ps(a01, vsgn);
                    a10 = _mm256_mul_ps(a10, vsgn); a11 = _mm256_mul_ps(a11, vsgn);
                    a20 = _mm256_mul_ps(a20, vsgn); a21 = _mm256_mul_ps(a21, vsgn);
                    a30 = _mm256_mul_ps(a30, vsgn); a31 = _mm256_mul_ps(a31, vsgn);
                }
                if (add_to_y) {
                    _mm256_store_ps(y0 + j,     _mm256_add_ps(_mm256_load_ps(y0 + j),     a00));
                    _mm256_store_ps(y0 + j + 8, _mm256_add_ps(_mm256_load_ps(y0 + j + 8), a01));
                    _mm256_store_ps(y1 + j,     _mm256_add_ps(_mm256_load_ps(y1 + j),     a10));
                    _mm256_store_ps(y1 + j + 8, _mm256_add_ps(_mm256_load_ps(y1 + j + 8), a11));
                    _mm256_store_ps(y2 + j,     _mm256_add_ps(_mm256_load_ps(y2 + j),     a20));
                    _mm256_store_ps(y2 + j + 8, _mm256_add_ps(_mm256_load_ps(y2 + j + 8), a21));
                    _mm256_store_ps(y3 + j,     _mm256_add_ps(_mm256_load_ps(y3 + j),     a30));
                    _mm256_store_ps(y3 + j + 8, _mm256_add_ps(_mm256_load_ps(y3 + j + 8), a31));
                } else {
                    _mm256_store_ps(y0 + j, a00); _mm256_store_ps(y0 + j + 8, a01);
                    _mm256_store_ps(y1 + j, a10); _mm256_store_ps(y1 + j + 8, a11);
                    _mm256_store_ps(y2 + j, a20); _mm256_store_ps(y2 + j + 8, a21);
                    _mm256_store_ps(y3 + j, a30); _mm256_store_ps(y3 + j + 8, a31);
                }
            }
        }
        for (; r < R; ++r) {
            const float* wr = wf + static_cast<size_t>(r) * K;
            float* yr = Y + static_cast<size_t>(r) * NP_STRIDE;
            for (int j = 0; j < N_pad; ++j) {
                float acc = 0.0f;
                for (int k = 0; k < K; ++k) acc += wr[k] * X[static_cast<size_t>(k) * NP_STRIDE + j];
                if (add_to_y) yr[j] += sign_mul * acc; else yr[j] = sign_mul * acc;
            }
        }
#else
        const float* wf = W.f32.data();
        for (int r = 0; r < R; ++r) {
            const float* wr = wf + static_cast<size_t>(r) * K;
            float* yr = Y + static_cast<size_t>(r) * NP_STRIDE;
            for (int j = 0; j < N_pad; ++j) {
                float acc = 0.0f;
                for (int k = 0; k < K; ++k) acc += wr[k] * X[static_cast<size_t>(k) * NP_STRIDE + j];
                if (add_to_y) yr[j] += sign_mul * acc; else yr[j] = sign_mul * acc;
            }
        }
#endif
    } else {
        const float comb = sign_mul * W.scale;
#if defined(__AVX2__)
        const int8_t* __restrict__ wq = W.i8.data();
        const __m256 vsc = _mm256_set1_ps(comb);
        alignas(32) float rw[4][88];  // 1.4 KB L1-hot unpacked int8->float tile (converted ONCE per 4 rows!)
        int r = 0;
        for (; r + 3 < R; r += 4) {
            for (int q = 0; q < 4; ++q) {
                const int8_t* wr = wq + static_cast<size_t>(r + q) * K;
                int k = 0;
                for (; k + 7 < K; k += 8) {
                    __m128i b8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(wr + k));
                    __m256 f8 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b8)), vsc);
                    _mm256_store_ps(rw[q] + k, f8);
                }
                for (; k < K; ++k) rw[q][k] = static_cast<float>(wr[k]) * comb;
            }
            float* y0 = Y + static_cast<size_t>(r + 0) * NP_STRIDE;
            float* y1 = Y + static_cast<size_t>(r + 1) * NP_STRIDE;
            float* y2 = Y + static_cast<size_t>(r + 2) * NP_STRIDE;
            float* y3 = Y + static_cast<size_t>(r + 3) * NP_STRIDE;
            for (int j = 0; j < N_pad; j += 16) {
                __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
                __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
                __m256 a20 = _mm256_setzero_ps(), a21 = _mm256_setzero_ps();
                __m256 a30 = _mm256_setzero_ps(), a31 = _mm256_setzero_ps();
                const float* xk = X + j;
                for (int k = 0; k < K; ++k, xk += NP_STRIDE) {
                    __m256 x0 = _mm256_load_ps(xk);
                    __m256 x1 = _mm256_load_ps(xk + 8);
                    __m256 vw0 = _mm256_set1_ps(rw[0][k]);
                    __m256 vw1 = _mm256_set1_ps(rw[1][k]);
                    __m256 vw2 = _mm256_set1_ps(rw[2][k]);
                    __m256 vw3 = _mm256_set1_ps(rw[3][k]);
                    a00 = _mm256_fmadd_ps(vw0, x0, a00); a01 = _mm256_fmadd_ps(vw0, x1, a01);
                    a10 = _mm256_fmadd_ps(vw1, x0, a10); a11 = _mm256_fmadd_ps(vw1, x1, a11);
                    a20 = _mm256_fmadd_ps(vw2, x0, a20); a21 = _mm256_fmadd_ps(vw2, x1, a21);
                    a30 = _mm256_fmadd_ps(vw3, x0, a30); a31 = _mm256_fmadd_ps(vw3, x1, a31);
                }
                if (add_to_y) {
                    _mm256_store_ps(y0 + j,     _mm256_add_ps(_mm256_load_ps(y0 + j),     a00));
                    _mm256_store_ps(y0 + j + 8, _mm256_add_ps(_mm256_load_ps(y0 + j + 8), a01));
                    _mm256_store_ps(y1 + j,     _mm256_add_ps(_mm256_load_ps(y1 + j),     a10));
                    _mm256_store_ps(y1 + j + 8, _mm256_add_ps(_mm256_load_ps(y1 + j + 8), a11));
                    _mm256_store_ps(y2 + j,     _mm256_add_ps(_mm256_load_ps(y2 + j),     a20));
                    _mm256_store_ps(y2 + j + 8, _mm256_add_ps(_mm256_load_ps(y2 + j + 8), a21));
                    _mm256_store_ps(y3 + j,     _mm256_add_ps(_mm256_load_ps(y3 + j),     a30));
                    _mm256_store_ps(y3 + j + 8, _mm256_add_ps(_mm256_load_ps(y3 + j + 8), a31));
                } else {
                    _mm256_store_ps(y0 + j, a00); _mm256_store_ps(y0 + j + 8, a01);
                    _mm256_store_ps(y1 + j, a10); _mm256_store_ps(y1 + j + 8, a11);
                    _mm256_store_ps(y2 + j, a20); _mm256_store_ps(y2 + j + 8, a21);
                    _mm256_store_ps(y3 + j, a30); _mm256_store_ps(y3 + j + 8, a31);
                }
            }
        }
        for (; r < R; ++r) {
            const int8_t* wr = wq + static_cast<size_t>(r) * K;
            float* yr = Y + static_cast<size_t>(r) * NP_STRIDE;
            for (int j = 0; j < N_pad; ++j) {
                float acc = 0.0f;
                for (int k = 0; k < K; ++k) acc += static_cast<float>(wr[k]) * X[static_cast<size_t>(k) * NP_STRIDE + j];
                if (add_to_y) yr[j] += comb * acc; else yr[j] = comb * acc;
            }
        }
#else
        const int8_t* wq = W.i8.data();
        for (int r = 0; r < R; ++r) {
            const int8_t* wr = wq + static_cast<size_t>(r) * K;
            float* yr = Y + static_cast<size_t>(r) * NP_STRIDE;
            for (int j = 0; j < N_pad; ++j) {
                float acc = 0.0f;
                for (int k = 0; k < K; ++k) acc += static_cast<float>(wr[k]) * X[static_cast<size_t>(k) * NP_STRIDE + j];
                if (add_to_y) yr[j] += comb * acc; else yr[j] = comb * acc;
            }
        }
#endif
    }
}

// =========================================================================
// 4. Spinor Model Binary Loader & Channel-Major SIMD Forward Engine
// =========================================================================
struct SpinorStageData {
    int C, C_priv, C_pub, P_spec, P_half, use_wb, C_prev, n_pond_substeps, spin_iters;
    float dt, g_edge, g_cor;
    bool is_i8 = false;

    std::vector<float> init_sin, init_cos, K_anis, bx_base, bz_turn, b_wall, lam_in, c_prec, c_damp;
    std::vector<float> src_c, src_d, src_e;
    std::vector<float> inv_norm, ksq, w_spec, taus, tau_w, mu_opp, mu_emp;

    ChannelMatrix J_self, D_self, J_1r, J_2br, C_spec, C_spec_T, C_1to2;
    std::vector<float> eta_wb_even, eta_wb_odd;
};

struct SpinorModel {
    uint32_t magic = 0;
    bool is_i8 = false;
    bool is_wb1k = false;
    int n_stages = 0, K1 = 0, K2 = 0;
    std::vector<SpinorStageData> stages;
    int n_val = 0, n_pol = 0;
    std::vector<float> val_weight, pol_weight;

    int wb1k_d = 8;
    std::vector<float> wb_in_e, wb_in_o, wb_self_e, wb_self_o, wb_1r_e, wb_1r_o, wb_2b_e, wb_2b_o;

    bool load(const std::string& path) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) { std::fprintf(stderr, "ERROR: Cannot open %s\n", path.c_str()); return false; }
        auto rd_u32 = [&]() -> uint32_t { uint32_t v; ifs.read(reinterpret_cast<char*>(&v), 4); return v; };
        auto rd_i32 = [&]() -> int32_t  { int32_t v;  ifs.read(reinterpret_cast<char*>(&v), 4); return v; };
        auto rd_f32 = [&]() -> float    { float v;    ifs.read(reinterpret_cast<char*>(&v), 4); return v; };

        magic = rd_u32();
        if (magic == 0x5742314Bu) {
            is_wb1k = true;
            wb1k_d = static_cast<int>(rd_u32());
            int d = wb1k_d;
            auto rd_vec = [&](int n) { std::vector<float> v(n); ifs.read(reinterpret_cast<char*>(v.data()), n * 4); return v; };
            wb_in_e = rd_vec(4 * d); wb_in_o = rd_vec(4 * d);
            wb_self_e = rd_vec(d * d); wb_self_o = rd_vec(d * d);
            wb_1r_e = rd_vec(d * d); wb_1r_o = rd_vec(d * d);
            wb_2b_e = rd_vec(d * d); wb_2b_o = rd_vec(d * d);
            val_weight = rd_vec(3 * d + 2);
            pol_weight = rd_vec(2 * d + 4);
            return true;
        }
        if (magic != 0x48584633u && magic != 0x48584938u) {
            std::fprintf(stderr, "ERROR: Unknown magic 0x%08x\n", magic); return false;
        }
        is_i8 = (magic == 0x48584938u);
        n_stages = static_cast<int>(rd_u32());
        K1 = static_cast<int>(rd_u32());
        K2 = static_cast<int>(rd_u32());
        stages.resize(n_stages);

        auto rd_scal = [&](int n) -> std::vector<float> {
            std::vector<float> v(n);
            if (is_i8) {
                std::vector<uint16_t> h(n); ifs.read(reinterpret_cast<char*>(h.data()), n * 2);
                for (int i = 0; i < n; ++i) v[i] = fp16_to_f32(h[i]);
            } else {
                ifs.read(reinterpret_cast<char*>(v.data()), n * 4);
            }
            return v;
        };
        auto rd_raw_mat = [&](int n, float& out_sc, std::vector<float>& out_f, std::vector<int8_t>& out_q) {
            if (is_i8) { out_sc = rd_f32(); out_q.resize(n); ifs.read(reinterpret_cast<char*>(out_q.data()), n); }
            else       { out_sc = 1.0f; out_f.resize(n); ifs.read(reinterpret_cast<char*>(out_f.data()), n * 4); }
        };

        for (int si = 0; si < n_stages; ++si) {
            auto& st = stages[si];
            st.is_i8 = is_i8;
            st.C = rd_i32(); st.C_priv = rd_i32(); st.P_spec = rd_i32();
            st.use_wb = rd_i32(); st.C_prev = rd_i32();
            st.n_pond_substeps = rd_i32(); st.spin_iters = rd_i32();
            st.dt = rd_f32(); st.g_edge = rd_f32(); st.g_cor = rd_f32();
            st.C_pub = st.C - st.C_priv;
            st.P_half = st.P_spec / 2;

            auto thetas = rd_scal(st.C);
            st.init_sin.resize(st.C); st.init_cos.resize(st.C);
            for (int c = 0; c < st.C; ++c) { st.init_sin[c] = std::sin(thetas[c]); st.init_cos[c] = std::cos(thetas[c]); }
            st.K_anis = rd_scal(st.C); st.bx_base = rd_scal(st.C); st.bz_turn = rd_scal(st.C);
            st.b_wall = rd_scal(st.C); st.lam_in = rd_scal(st.C);
            st.c_prec = rd_scal(st.C); st.c_damp = rd_scal(st.C);
            st.src_c = rd_scal(st.C_pub); st.src_d = rd_scal(st.C_pub); st.src_e = rd_scal(st.C_pub);
            st.inv_norm = rd_scal(st.P_spec); st.ksq = rd_scal(st.P_spec); st.w_spec = rd_scal(st.P_spec);
            st.taus = rd_scal(st.P_spec); st.tau_w = rd_scal(st.P_spec);
            st.mu_opp = rd_scal(st.P_spec); st.mu_emp = rd_scal(st.P_spec);

            int C = st.C, n_off = C * (C - 1) / 2, n_sym = C * (C + 1) / 2;
            float sc; std::vector<float> vf; std::vector<int8_t> vq;

            rd_raw_mat(n_off, sc, vf, vq);
            if (is_i8) {
                std::vector<int8_t> M(C * C, 0); int idx = 0;
                for (int r = 1; r < C; ++r) for (int c = 0; c < r; ++c) { int8_t v = vq[idx++]; M[r*C+c]=v; M[c*C+r]=v; }
                st.J_self.init_int8(C, C, sc, M.data());
            } else {
                std::vector<float> M(C * C, 0.0f); int idx = 0;
                for (int r = 1; r < C; ++r) for (int c = 0; c < r; ++c) { float v = vf[idx++]; M[r*C+c]=v; M[c*C+r]=v; }
                st.J_self.init_fp32(C, C, M.data());
            }

            rd_raw_mat(n_off, sc, vf, vq);
            if (is_i8) {
                std::vector<int8_t> M(C * C, 0); int idx = 0;
                for (int r = 1; r < C; ++r) for (int c = 0; c < r; ++c) { int8_t v = vq[idx++]; M[r*C+c]=v; M[c*C+r]=static_cast<int8_t>(-v); }
                st.D_self.init_int8(C, C, sc, M.data());
            } else {
                std::vector<float> M(C * C, 0.0f); int idx = 0;
                for (int r = 1; r < C; ++r) for (int c = 0; c < r; ++c) { float v = vf[idx++]; M[r*C+c]=v; M[c*C+r]=-v; }
                st.D_self.init_fp32(C, C, M.data());
            }

            auto load_sym = [&](ChannelMatrix& dst) {
                rd_raw_mat(n_sym, sc, vf, vq);
                if (is_i8) {
                    std::vector<int8_t> M(C * C, 0); int idx = 0;
                    for (int r = 0; r < C; ++r) for (int c = 0; c <= r; ++c) { int8_t v = vq[idx++]; M[r*C+c]=v; M[c*C+r]=v; }
                    dst.init_int8(C, C, sc, M.data());
                } else {
                    std::vector<float> M(C * C, 0.0f); int idx = 0;
                    for (int r = 0; r < C; ++r) for (int c = 0; c <= r; ++c) { float v = vf[idx++]; M[r*C+c]=v; M[c*C+r]=v; }
                    dst.init_fp32(C, C, M.data());
                }
            };
            load_sym(st.J_1r);
            load_sym(st.J_2br);

            rd_raw_mat(st.P_spec * st.C_pub, sc, vf, vq);
            if (is_i8) {
                st.C_spec.init_int8(st.P_spec, st.C_pub, sc, vq.data());
                std::vector<int8_t> T(st.C_pub * st.P_spec);
                for (int p = 0; p < st.P_spec; ++p) for (int c = 0; c < st.C_pub; ++c) T[c * st.P_spec + p] = vq[p * st.C_pub + c];
                st.C_spec_T.init_int8(st.C_pub, st.P_spec, sc, T.data());
            } else {
                st.C_spec.init_fp32(st.P_spec, st.C_pub, vf.data());
                std::vector<float> T(st.C_pub * st.P_spec);
                for (int p = 0; p < st.P_spec; ++p) for (int c = 0; c < st.C_pub; ++c) T[c * st.P_spec + p] = vf[p * st.C_pub + c];
                st.C_spec_T.init_fp32(st.C_pub, st.P_spec, T.data());
            }

            if (st.use_wb) {
                rd_raw_mat(2 * C, sc, vf, vq);
                st.eta_wb_even.resize(2 * C);
                for (int i = 0; i < 2 * C; ++i) st.eta_wb_even[i] = is_i8 ? (sc * vq[i]) : vf[i];
                rd_raw_mat(2 * C, sc, vf, vq);
                st.eta_wb_odd.resize(2 * C);
                for (int i = 0; i < 2 * C; ++i) st.eta_wb_odd[i] = is_i8 ? (sc * vq[i]) : vf[i];
            }
            if (st.C_prev > 0) {
                rd_raw_mat(C * st.C_prev, sc, vf, vq);
                if (is_i8) st.C_1to2.init_int8(C, st.C_prev, sc, vq.data());
                else       st.C_1to2.init_fp32(C, st.C_prev, vf.data());
            }
        }

        n_val = static_cast<int>(rd_u32());
        n_pol = static_cast<int>(rd_u32());
        val_weight.resize(n_val); pol_weight.resize(n_pol);
        if (is_i8) {
            float sv = rd_f32(); std::vector<int8_t> qv(n_val); ifs.read(reinterpret_cast<char*>(qv.data()), n_val);
            for (int i = 0; i < n_val; ++i) val_weight[i] = sv * qv[i];
            float sp = rd_f32(); std::vector<int8_t> qp(n_pol); ifs.read(reinterpret_cast<char*>(qp.data()), n_pol);
            for (int i = 0; i < n_pol; ++i) pol_weight[i] = sp * qp[i];
        } else {
            ifs.read(reinterpret_cast<char*>(val_weight.data()), n_val * 4);
            ifs.read(reinterpret_cast<char*>(pol_weight.data()), n_pol * 4);
        }
        return true;
    }
};

// Compact, zero-aliasing 32-byte aligned per-thread L1/L2 scratch workspace!
// Every plane uses NP_STRIDE=144 (576 B, coprime to 4096) and packs tightly by active stage C!
struct EvalScratch {
    static constexpr int MAX_C = 80;
    static constexpr int MAX_P = 20;

    WallBattResult wb;
    int b2_act_j[121][6];
    int b2_act_cnt[121];
    alignas(32) float b2_mask_h2[6][HALO2_SIZE];  // precomputed (1/6) active 2-bridge direction masks in 2-cell halo!

    alignas(32) float m[3 * MAX_C * NP_STRIDE];
    alignas(32) float m_stage1[3 * MAX_C * NP_STRIDE];
    alignas(32) float m_next[3 * MAX_C * NP_STRIDE];
    alignas(32) float m_mid[3 * MAX_C * NP_STRIDE];
    alignas(32) float h_ext[3 * MAX_C * NP_STRIDE];
    alignas(32) float H[3 * MAX_C * NP_STRIDE];
    alignas(32) float S1_buf[MAX_C * NP_STRIDE];
    alignas(32) float S2_buf[MAX_C * NP_STRIDE];
    alignas(32) float src_p_in[3 * MAX_C * NP_STRIDE];
    alignas(32) float src_m_in[3 * MAX_C * NP_STRIDE];
    alignas(32) float Fp[3 * MAX_C * NP_STRIDE];
    alignas(32) float Fm[3 * MAX_C * NP_STRIDE];

    // Pond buffers stored directly in 1-cell halo layout [4][3][MAX_P][POND_STRIDE] (zero memcpy, L1-hot 4-substep loop!)
    alignas(32) float Psi_h[4][3][MAX_P][POND_STRIDE];
    alignas(32) float s_p[3 * MAX_P * NP_STRIDE];
    alignas(32) float s_m[3 * MAX_P * NP_STRIDE];
    alignas(32) float wA_tmp[MAX_P * NP_STRIDE];
};

static inline void compact_to_h1(const float* src, int L, int S1, float* dst) {
    std::memset(dst, 0, POND_STRIDE * sizeof(float));
    for (int r = 0; r < L; ++r) std::memcpy(dst + 16 + (r + 1) * S1 + 1, src + r * L, L * sizeof(float));
}
static inline void h1_to_compact(const float* src, int L, int S1, float* dst, int Np) {
    for (int r = 0; r < L; ++r) std::memcpy(dst + r * L, src + 16 + (r + 1) * S1 + 1, L * sizeof(float));
    for (int i = L * L; i < Np; ++i) dst[i] = 0.0f;
}

static inline void eval_stage_cpp(
    const SpinorStageData& st,
    const StaticHexGeom& G,
    const int8_t* board,
    int K,
    float turn,
    const WallBattResult* wb,
    bool has_prev,
    EvalScratch& sc
) {
    const int L = G.L, N = G.N, Np = G.N_pad;
    const int C = st.C, Cpub = st.C_pub, P = st.P_spec, Ph = st.P_half;
    const int S1 = G.S1, S2 = G.S2;
    const float inv_Cp = 1.0f / static_cast<float>(Cpub);
    const float h_sub = st.dt / static_cast<float>(st.n_pond_substeps);
    const size_t axis_stride = static_cast<size_t>(C) * NP_STRIDE;
    const size_t p_axis_stride = static_cast<size_t>(P) * NP_STRIDE;

    auto m_ptr    = [&](const float* base, int s, int c) -> const float* { return base + (static_cast<size_t>(s) * C + c) * NP_STRIDE; };
    auto m_mut    = [&](float* base, int s, int c) -> float*             { return base + (static_cast<size_t>(s) * C + c) * NP_STRIDE; };

    alignas(32) float g_1d[NP_STRIDE] = {};
    alignas(32) float b_f[NP_STRIDE] = {}, occ_f[NP_STRIDE] = {}, emp_f[NP_STRIDE] = {};
    for (int i = 0; i < N; ++i) {
        uint8_t rid = G.reg_id[i];
        g_1d[i] = (rid == 0) ? 1.0f : ((rid == 1) ? st.g_edge : st.g_cor);
        int bv = board[i];
        b_f[i] = static_cast<float>(bv);
        occ_f[i] = (bv != 0) ? 1.0f : 0.0f;
        emp_f[i] = 1.0f - occ_f[i];
    }

    // 1. Init spins m and static h_ext
    for (int c = 0; c < C; ++c) {
        float st_s = st.init_sin[c], st_c = st.init_cos[c];
        float bx = st.bx_base[c], bzt = st.bz_turn[c] * turn, bw = st.b_wall[c], li = st.lam_in[c];
        float e0 = (st.use_wb && wb) ? st.eta_wb_even[c] : 0.0f;
        float e1 = (st.use_wb && wb) ? st.eta_wb_even[C + c] : 0.0f;
        float o0 = (st.use_wb && wb) ? st.eta_wb_odd[c] : 0.0f;
        float o1 = (st.use_wb && wb) ? st.eta_wb_odd[C + c] : 0.0f;
        float* mxp = m_mut(sc.m, 0, c); float* myp = m_mut(sc.m, 1, c); float* mzp = m_mut(sc.m, 2, c);
        float* hxp = m_mut(sc.h_ext, 0, c); float* hyp = m_mut(sc.h_ext, 1, c); float* hzp = m_mut(sc.h_ext, 2, c);
        for (int i = 0; i < N; ++i) {
            float mx = emp_f[i] + occ_f[i] * st_s;
            float mz = b_f[i] * st_c;
            mxp[i] = mx; myp[i] = 0.0f; mzp[i] = mz;
            float hx = bx + li * mx;
            float hz = bzt + bw * G.wall_bias[i] + li * mz;
            if (st.use_wb && wb) {
                hx += e0 * wb->u_even[0][i] + e1 * wb->u_even[1][i];
                hz += o0 * wb->u_odd[0][i]  + o1 * wb->u_odd[1][i];
            }
            hxp[i] = hx; hyp[i] = 0.0f; hzp[i] = hz;
        }
        for (int i = N; i < Np; ++i) mxp[i] = myp[i] = mzp[i] = hxp[i] = hyp[i] = hzp[i] = 0.0f;
    }

    if (has_prev && st.C_prev > 0) {
        for (int s = 0; s < 3; ++s) {
            gemm_channel_4x16(st.C_1to2, sc.m_stage1 + static_cast<size_t>(s) * st.C_prev * NP_STRIDE, Np,
                              sc.h_ext + static_cast<size_t>(s) * axis_stride, true);
        }
    }

    // Zero halo Psi_h
    for (int comp = 0; comp < 4; ++comp)
        for (int s = 0; s < 3; ++s)
            for (int p = 0; p < P; ++p)
                std::memset(sc.Psi_h[comp][s][p], 0, POND_STRIDE * sizeof(float));

    auto compute_H_at = [&](const float* m_in) {
        // Start H from h_ext + K_anis * m_z
        for (int s = 0; s < 3; ++s) {
            for (int c = 0; c < C; ++c) {
                float* Hsc = m_mut(sc.H, s, c);
                const float* he = m_ptr(sc.h_ext, s, c);
                if (s == 2) {
                    const float* mzc = m_ptr(m_in, 2, c);
#if defined(__AVX2__)
                    __m256 vka = _mm256_set1_ps(st.K_anis[c]);
                    for (int i = 0; i < Np; i += 8) _mm256_store_ps(Hsc + i, _mm256_fmadd_ps(vka, _mm256_load_ps(mzc + i), _mm256_load_ps(he + i)));
#else
                    float ka = st.K_anis[c];
                    for (int i = 0; i < Np; ++i) Hsc[i] = he[i] + ka * mzc[i];
#endif
                } else {
                    std::memcpy(Hsc, he, Np * sizeof(float));
                }
            }
        }

        // 1. On-site J_self * m AND Chiral DMI
        for (int s = 0; s < 3; ++s) {
            const float* m_ax = m_in + static_cast<size_t>(s) * axis_stride;
            gemm_channel_4x16(st.J_self, m_ax, Np, sc.H + static_cast<size_t>(s) * axis_stride, true, +1.0f);
            if (s == 2)      gemm_channel_4x16(st.D_self, m_ax, Np, sc.H + 1 * axis_stride, true, -1.0f);
            else if (s == 1) gemm_channel_4x16(st.D_self, m_ax, Np, sc.H + 2 * axis_stride, true, +1.0f);
        }

        // 2. Fused L1-hot Halo AVX2 1-ring + 2-bridge gather (ZERO indirect n1_idx / b2_act_j!) -> 4x16 GEMM!
        constexpr float INV6 = 1.0f / 6.0f;
        alignas(32) float halo2[HALO2_SIZE] = {};  // zero-initialized ONCE; border zeros never touched!
        alignas(32) float out1_h2[HALO2_SIZE];
        alignas(32) float out2_h2[HALO2_SIZE];
        const int o1_0 = G.o1_h2[0], o1_1 = G.o1_h2[1], o1_2 = G.o1_h2[2], o1_3 = G.o1_h2[3], o1_4 = G.o1_h2[4], o1_5 = G.o1_h2[5];
        const int o2_0 = G.o2_h2[0], o2_1 = G.o2_h2[1], o2_2 = G.o2_h2[2], o2_3 = G.o2_h2[3], o2_4 = G.o2_h2[4], o2_5 = G.o2_h2[5];
        const int j0 = G.h2_j0, j1 = G.h2_j1;

        for (int s = 0; s < 3; ++s) {
            for (int c = 0; c < C; ++c) {
                const float* mc = m_ptr(m_in, s, c);
                for (int r = 0; r < L; ++r) {
                    float* dst = halo2 + 32 + (r + 2) * S2 + 2;
                    const float* sr = mc + r * L;
                    const float* gr = g_1d + r * L;
                    for (int col = 0; col < L; ++col) dst[col] = gr[col] * sr[col];
                }
#if defined(__AVX2__)
                const __m256 vinv6 = _mm256_set1_ps(INV6);
                for (int j = j0; j < j1; j += 8) {
                    __m256 s1 = _mm256_add_ps(_mm256_loadu_ps(halo2 + j + o1_0), _mm256_loadu_ps(halo2 + j + o1_1));
                    __m256 s2 = _mm256_add_ps(_mm256_loadu_ps(halo2 + j + o1_2), _mm256_loadu_ps(halo2 + j + o1_3));
                    __m256 s3 = _mm256_add_ps(_mm256_loadu_ps(halo2 + j + o1_4), _mm256_loadu_ps(halo2 + j + o1_5));
                    _mm256_store_ps(out1_h2 + j, _mm256_mul_ps(_mm256_add_ps(_mm256_add_ps(s1, s2), s3), vinv6));

                    __m256 b = _mm256_mul_ps(_mm256_load_ps(sc.b2_mask_h2[0] + j), _mm256_loadu_ps(halo2 + j + o2_0));
                    b = _mm256_fmadd_ps(_mm256_load_ps(sc.b2_mask_h2[1] + j), _mm256_loadu_ps(halo2 + j + o2_1), b);
                    b = _mm256_fmadd_ps(_mm256_load_ps(sc.b2_mask_h2[2] + j), _mm256_loadu_ps(halo2 + j + o2_2), b);
                    b = _mm256_fmadd_ps(_mm256_load_ps(sc.b2_mask_h2[3] + j), _mm256_loadu_ps(halo2 + j + o2_3), b);
                    b = _mm256_fmadd_ps(_mm256_load_ps(sc.b2_mask_h2[4] + j), _mm256_loadu_ps(halo2 + j + o2_4), b);
                    b = _mm256_fmadd_ps(_mm256_load_ps(sc.b2_mask_h2[5] + j), _mm256_loadu_ps(halo2 + j + o2_5), b);
                    _mm256_store_ps(out2_h2 + j, b);
                }
#else
                for (int j = j0; j < j1; ++j) {
                    out1_h2[j] = (halo2[j+o1_0]+halo2[j+o1_1]+halo2[j+o1_2]+halo2[j+o1_3]+halo2[j+o1_4]+halo2[j+o1_5]) * INV6;
                    out2_h2[j] = sc.b2_mask_h2[0][j]*halo2[j+o2_0] + sc.b2_mask_h2[1][j]*halo2[j+o2_1]
                               + sc.b2_mask_h2[2][j]*halo2[j+o2_2] + sc.b2_mask_h2[3][j]*halo2[j+o2_3]
                               + sc.b2_mask_h2[4][j]*halo2[j+o2_4] + sc.b2_mask_h2[5][j]*halo2[j+o2_5];
                }
#endif
                float* d1 = sc.S1_buf + static_cast<size_t>(c) * NP_STRIDE;
                float* d2 = sc.S2_buf + static_cast<size_t>(c) * NP_STRIDE;
                for (int r = 0; r < L; ++r) {
                    int off = 32 + (r + 2) * S2 + 2;
                    std::memcpy(d1 + r * L, out1_h2 + off, L * sizeof(float));
                    std::memcpy(d2 + r * L, out2_h2 + off, L * sizeof(float));
                }
                for (int i = N; i < Np; ++i) { d1[i] = 0.0f; d2[i] = 0.0f; }
            }
            gemm_channel_4x16(st.J_1r,  sc.S1_buf, Np, sc.H + static_cast<size_t>(s) * axis_stride, true);
            gemm_channel_4x16(st.J_2br, sc.S2_buf, Np, sc.H + static_cast<size_t>(s) * axis_stride, true);
        }

        // 3. Compartment-2 ComplexWave + MeissnerPair backreaction on public spins
        const size_t pub_axis_stride = static_cast<size_t>(Cpub) * NP_STRIDE;
        for (int s = 0; s < 3; ++s) {
            for (int p = 0; p < P; ++p) {
                float wp = st.w_spec[p];
                float* dst = sc.wA_tmp + static_cast<size_t>(p) * NP_STRIDE;
                const float* src = sc.Psi_h[0][s][p];
                for (int r = 0; r < L; ++r) {
                    const float* sr = src + 16 + (r + 1) * S1 + 1;
                    float* dr = dst + r * L;
                    for (int col = 0; col < L; ++col) dr[col] = wp * sr[col];
                }
                for (int i = N; i < Np; ++i) dst[i] = 0.0f;
            }
            gemm_channel_4x16(st.C_spec_T, sc.wA_tmp, Np, sc.Fp + static_cast<size_t>(s) * pub_axis_stride, false);

            for (int p = 0; p < P; ++p) {
                float wp = st.w_spec[p];
                float* dst = sc.wA_tmp + static_cast<size_t>(p) * NP_STRIDE;
                const float* src = sc.Psi_h[2][s][p];
                for (int r = 0; r < L; ++r) {
                    const float* sr = src + 16 + (r + 1) * S1 + 1;
                    float* dr = dst + r * L;
                    for (int col = 0; col < L; ++col) dr[col] = wp * sr[col];
                }
                for (int i = N; i < Np; ++i) dst[i] = 0.0f;
            }
            gemm_channel_4x16(st.C_spec_T, sc.wA_tmp, Np, sc.Fm + static_cast<size_t>(s) * pub_axis_stride, false);
        }

        // Compute Ip, Im energy densities directly in 1-cell halo using AVX2, then pack Up, Um, Ue!
        alignas(32) float Up_h1[POND_STRIDE] = {}, Um_h1[POND_STRIDE] = {}, Ue_h1[POND_STRIDE] = {};
        const int pj0 = G.h1_j0, pj1 = G.h1_j1;
        for (int p = 0; p < P; ++p) {
            float we = 0.5f * st.w_spec[p] * st.inv_norm[p];
            float we_opp = we * st.mu_opp[p], we_emp = we * st.mu_emp[p];
#if defined(__AVX2__)
            __m256 vopp = _mm256_set1_ps(we_opp), vemp = _mm256_set1_ps(we_emp);
            for (int j = pj0; j < pj1; j += 8) {
                __m256 Ip = _mm256_setzero_ps(), Im = _mm256_setzero_ps();
                for (int s = 0; s < 3; ++s) {
                    __m256 pr = _mm256_load_ps(sc.Psi_h[0][s][p] + j), pi = _mm256_load_ps(sc.Psi_h[1][s][p] + j);
                    __m256 mr = _mm256_load_ps(sc.Psi_h[2][s][p] + j), mi = _mm256_load_ps(sc.Psi_h[3][s][p] + j);
                    Ip = _mm256_fmadd_ps(pr, pr, _mm256_fmadd_ps(pi, pi, Ip));
                    Im = _mm256_fmadd_ps(mr, mr, _mm256_fmadd_ps(mi, mi, Im));
                }
                _mm256_store_ps(Up_h1 + j, _mm256_fmadd_ps(vopp, Ip, _mm256_load_ps(Up_h1 + j)));
                _mm256_store_ps(Um_h1 + j, _mm256_fmadd_ps(vopp, Im, _mm256_load_ps(Um_h1 + j)));
                _mm256_store_ps(Ue_h1 + j, _mm256_fmadd_ps(vemp, _mm256_add_ps(Ip, Im), _mm256_load_ps(Ue_h1 + j)));
            }
#else
            for (int j = pj0; j < pj1; ++j) {
                float Ip = 0.0f, Im = 0.0f;
                for (int s = 0; s < 3; ++s) {
                    float pr = sc.Psi_h[0][s][p][j], pi = sc.Psi_h[1][s][p][j];
                    float mr = sc.Psi_h[2][s][p][j], mi = sc.Psi_h[3][s][p][j];
                    Ip += pr * pr + pi * pi; Im += mr * mr + mi * mi;
                }
                Up_h1[j] += we_opp * Ip; Um_h1[j] += we_opp * Im; Ue_h1[j] += we_emp * (Ip + Im);
            }
#endif
        }
        alignas(32) float Up[NP_STRIDE], Um[NP_STRIDE], Ue[NP_STRIDE];
        h1_to_compact(Up_h1, L, S1, Up, Np);
        h1_to_compact(Um_h1, L, S1, Um, Np);
        h1_to_compact(Ue_h1, L, S1, Ue, Np);

        for (int c = 0; c < Cpub; ++c) {
            const float* mxp = m_ptr(m_in, 0, c); const float* myp = m_ptr(m_in, 1, c); const float* mzp = m_ptr(m_in, 2, c);
            const float* fpxp = sc.Fp + (0 * pub_axis_stride + static_cast<size_t>(c) * NP_STRIDE);
            const float* fpyp = sc.Fp + (1 * pub_axis_stride + static_cast<size_t>(c) * NP_STRIDE);
            const float* fpzp = sc.Fp + (2 * pub_axis_stride + static_cast<size_t>(c) * NP_STRIDE);
            const float* fmxp = sc.Fm + (0 * pub_axis_stride + static_cast<size_t>(c) * NP_STRIDE);
            const float* fmyp = sc.Fm + (1 * pub_axis_stride + static_cast<size_t>(c) * NP_STRIDE);
            const float* fmzp = sc.Fm + (2 * pub_axis_stride + static_cast<size_t>(c) * NP_STRIDE);
            float* hxp = m_mut(sc.H, 0, c); float* hyp = m_mut(sc.H, 1, c); float* hzp = m_mut(sc.H, 2, c);
#if defined(__AVX2__)
            __m256 vsc = _mm256_set1_ps(st.src_c[c]), vsd = _mm256_set1_ps(st.src_d[c]), vse = _mm256_set1_ps(st.src_e[c]);
            __m256 vinvCp = _mm256_set1_ps(inv_Cp), vhalfCp = _mm256_set1_ps(0.5f * inv_Cp);
            __m256 vone = _mm256_set1_ps(1.0f), vtwo = _mm256_set1_ps(2.0f);
            for (int i = 0; i < Np; i += 8) {
                __m256 mx = _mm256_load_ps(mxp + i), my = _mm256_load_ps(myp + i), mz = _mm256_load_ps(mzp + i);
                __m256 fpx = _mm256_load_ps(fpxp + i), fpy = _mm256_load_ps(fpyp + i), fpz = _mm256_load_ps(fpzp + i);
                __m256 fmx = _mm256_load_ps(fmxp + i), fmy = _mm256_load_ps(fmyp + i), fmz = _mm256_load_ps(fmzp + i);
                __m256 up = _mm256_load_ps(Up + i), um = _mm256_load_ps(Um + i), ue = _mm256_load_ps(Ue + i);
                __m256 bp = _mm256_fmadd_ps(vsd, mx, vsc);
                __m256 pp = _mm256_fmadd_ps(vse, mz, bp);
                __m256 pm = _mm256_fnmadd_ps(vse, mz, bp);
                __m256 mdp = _mm256_fmadd_ps(mx, fpx, _mm256_fmadd_ps(my, fpy, _mm256_mul_ps(mz, fpz)));
                __m256 mdm = _mm256_fmadd_ps(mx, fmx, _mm256_fmadd_ps(my, fmy, _mm256_mul_ps(mz, fmz)));
                __m256 t_u = _mm256_fnmadd_ps(vtwo, ue, _mm256_fmadd_ps(up, _mm256_sub_ps(vone, mz), _mm256_mul_ps(um, _mm256_add_ps(vone, mz))));
                __m256 dx = _mm256_fmadd_ps(pp, fpx, _mm256_fmadd_ps(pm, fmx, _mm256_fmadd_ps(vsd, _mm256_add_ps(mdp, mdm), _mm256_mul_ps(_mm256_mul_ps(vinvCp, t_u), mx))));
                __m256 dy = _mm256_fmadd_ps(pp, fpy, _mm256_mul_ps(pm, fmy));
                __m256 omx2 = _mm256_fnmadd_ps(mx, mx, vone);
                __m256 dz = _mm256_fmadd_ps(pp, fpz, _mm256_fmadd_ps(pm, fmz, _mm256_fmadd_ps(vse, _mm256_sub_ps(mdp, mdm), _mm256_mul_ps(_mm256_mul_ps(vhalfCp, _mm256_sub_ps(up, um)), omx2))));
                _mm256_store_ps(hxp + i, _mm256_add_ps(_mm256_load_ps(hxp + i), dx));
                _mm256_store_ps(hyp + i, _mm256_add_ps(_mm256_load_ps(hyp + i), dy));
                _mm256_store_ps(hzp + i, _mm256_add_ps(_mm256_load_ps(hzp + i), dz));
            }
#else
            float sc_c = st.src_c[c], sd_c = st.src_d[c], se_c = st.src_e[c];
            for (int i = 0; i < N; ++i) {
                float mx = mxp[i], my = myp[i], mz = mzp[i];
                float bp = sc_c + sd_c * mx, pp = bp + se_c * mz, pm = bp - se_c * mz;
                float mdp = mx*fpxp[i] + my*fpyp[i] + mz*fpzp[i], mdm = mx*fmxp[i] + my*fmyp[i] + mz*fmzp[i];
                hxp[i] += pp*fpxp[i] + pm*fmxp[i] + sd_c*(mdp+mdm) + inv_Cp*(Up[i]*(1.0f-mz) + Um[i]*(1.0f+mz) - 2.0f*Ue[i])*mx;
                hyp[i] += pp*fpyp[i] + pm*fmyp[i];
                hzp[i] += pp*fpzp[i] + pm*fmzp[i] + se_c*(mdp-mdm) + 0.5f*inv_Cp*(Up[i]-Um[i])*(1.0f-mx*mx);
            }
#endif
        }
    };

    const int pj0 = G.h1_j0, pj1 = G.h1_j1;
    const int p_o0 = G.o1_h1[0], p_o1 = G.o1_h1[1], p_o2 = G.o1_h1[2], p_o3 = G.o1_h1[3], p_o4 = G.o1_h1[4], p_o5 = G.o1_h1[5];
    const size_t pub_axis_stride = static_cast<size_t>(Cpub) * NP_STRIDE;

    // Outer loop over K physical ticks!
    for (int k = 1; k <= K; ++k) {
        // --- Half-Step 1: Pond Sources + L1-Hot Loop-Interchanged 4-Substep AVX2 ComplexWave Jacobi ---
        alignas(32) float rp[NP_STRIDE] = {}, rm[NP_STRIDE] = {}, re[NP_STRIDE] = {};
        for (int c = 0; c < Cpub; ++c) {
            const float* mxp = m_ptr(sc.m, 0, c); const float* myp = m_ptr(sc.m, 1, c); const float* mzp = m_ptr(sc.m, 2, c);
            float* spx = sc.src_p_in + 0 * pub_axis_stride + static_cast<size_t>(c) * NP_STRIDE;
            float* spy = sc.src_p_in + 1 * pub_axis_stride + static_cast<size_t>(c) * NP_STRIDE;
            float* spz = sc.src_p_in + 2 * pub_axis_stride + static_cast<size_t>(c) * NP_STRIDE;
            float* smx = sc.src_m_in + 0 * pub_axis_stride + static_cast<size_t>(c) * NP_STRIDE;
            float* smy = sc.src_m_in + 1 * pub_axis_stride + static_cast<size_t>(c) * NP_STRIDE;
            float* smz = sc.src_m_in + 2 * pub_axis_stride + static_cast<size_t>(c) * NP_STRIDE;
#if defined(__AVX2__)
            __m256 vsc = _mm256_set1_ps(st.src_c[c]), vsd = _mm256_set1_ps(st.src_d[c]), vse = _mm256_set1_ps(st.src_e[c]);
            __m256 vone = _mm256_set1_ps(1.0f), vhalf = _mm256_set1_ps(0.5f);
            for (int i = 0; i < Np; i += 8) {
                __m256 mx = _mm256_load_ps(mxp + i), my = _mm256_load_ps(myp + i), mz = _mm256_load_ps(mzp + i);
                __m256 gv = _mm256_load_ps(g_1d + i);
                __m256 mx2 = _mm256_mul_ps(mx, mx), omx2 = _mm256_sub_ps(vone, mx2);
                _mm256_store_ps(re + i, _mm256_add_ps(_mm256_load_ps(re + i), mx2));
                _mm256_store_ps(rp + i, _mm256_fmadd_ps(_mm256_mul_ps(vhalf, omx2), _mm256_add_ps(vone, mz), _mm256_load_ps(rp + i)));
                _mm256_store_ps(rm + i, _mm256_fmadd_ps(_mm256_mul_ps(vhalf, omx2), _mm256_sub_ps(vone, mz), _mm256_load_ps(rm + i)));
                __m256 bp = _mm256_fmadd_ps(vsd, mx, vsc);
                __m256 pp = _mm256_mul_ps(_mm256_fmadd_ps(vse, mz, bp), gv);
                __m256 pm = _mm256_mul_ps(_mm256_fnmadd_ps(vse, mz, bp), gv);
                _mm256_store_ps(spx + i, _mm256_mul_ps(pp, mx)); _mm256_store_ps(spy + i, _mm256_mul_ps(pp, my)); _mm256_store_ps(spz + i, _mm256_mul_ps(pp, mz));
                _mm256_store_ps(smx + i, _mm256_mul_ps(pm, mx)); _mm256_store_ps(smy + i, _mm256_mul_ps(pm, my)); _mm256_store_ps(smz + i, _mm256_mul_ps(pm, mz));
            }
#else
            float sc_c = st.src_c[c], sd_c = st.src_d[c], se_c = st.src_e[c];
            for (int i = 0; i < N; ++i) {
                float mx = mxp[i], my = myp[i], mz = mzp[i], mx2 = mx*mx, omx2 = 1.0f - mx2;
                re[i] += mx2; rp[i] += 0.5f*omx2*(1.0f+mz); rm[i] += 0.5f*omx2*(1.0f-mz);
                float bp = sc_c + sd_c*mx, pp = (bp + se_c*mz)*g_1d[i], pm = (bp - se_c*mz)*g_1d[i];
                spx[i]=pp*mx; spy[i]=pp*my; spz[i]=pp*mz; smx[i]=pm*mx; smy[i]=pm*my; smz[i]=pm*mz;
            }
            for (int i = N; i < Np; ++i) spx[i]=spy[i]=spz[i]=smx[i]=smy[i]=smz[i]=0.0f;
#endif
        }
        for (int s = 0; s < 3; ++s) {
            gemm_channel_4x16(st.C_spec, sc.src_p_in + static_cast<size_t>(s) * pub_axis_stride, Np, sc.s_p + static_cast<size_t>(s) * p_axis_stride, false);
            gemm_channel_4x16(st.C_spec, sc.src_m_in + static_cast<size_t>(s) * pub_axis_stride, Np, sc.s_m + static_cast<size_t>(s) * p_axis_stride, false);
        }

        alignas(32) float rp_h1[POND_STRIDE], rm_h1[POND_STRIDE], re_h1[POND_STRIDE], g_h1[POND_STRIDE];
        for (int i = 0; i < N; ++i) { rp[i] *= inv_Cp; rm[i] *= inv_Cp; re[i] *= inv_Cp; }
        compact_to_h1(rp, L, S1, rp_h1); compact_to_h1(rm, L, S1, rm_h1);
        compact_to_h1(re, L, S1, re_h1); compact_to_h1(g_1d, L, S1, g_h1);

        // LOOP-INTERCHANGED: for p -> compute coefficients once in L1, then for s -> run ALL 4 substeps in 7 KB L1 ping-pong!
        constexpr float INV6 = 1.0f / 6.0f;
        alignas(32) float dp_h1[POND_STRIDE], dm_h1[POND_STRIDE];
        alignas(32) float cpr_h1[POND_STRIDE], cpi_h1[POND_STRIDE], cmr_h1[POND_STRIDE], cmi_h1[POND_STRIDE];
        alignas(32) float sp_h1[POND_STRIDE] = {}, sm_h1[POND_STRIDE] = {};
        alignas(32) float ping[4][POND_STRIDE] = {}, pong[4][POND_STRIDE] = {};

        for (int p = 0; p < P; ++p) {
            float inrm = st.inv_norm[p], k2 = st.ksq[p], mo = st.mu_opp[p], me = st.mu_emp[p];
            float td = st.taus[p], tw = st.tau_w[p];
            float eps = (p < Ph) ? -INV6 : +INV6;
            for (int j = pj0; j < pj1; ++j) {
                float gi = g_h1[j];
                float dp = inrm * (k2 + gi * (mo * rm_h1[j] + me * re_h1[j]));
                float dm = inrm * (k2 + gi * (mo * rp_h1[j] + me * re_h1[j]));
                dp_h1[j] = dp; dm_h1[j] = dm;
                float de = inrm * G.deg_frac_h1[j];
                float ap = td + h_sub * (de + dp), idp = h_sub / (ap * ap + tw * tw);
                cpr_h1[j] = ap * idp; cpi_h1[j] = -tw * idp;
                float am = td + h_sub * (de + dm), idm = h_sub / (am * am + tw * tw);
                cmr_h1[j] = am * idm; cmi_h1[j] = -tw * idm;
            }
            for (int s = 0; s < 3; ++s) {
                const float* sps = sc.s_p + static_cast<size_t>(s) * p_axis_stride + static_cast<size_t>(p) * NP_STRIDE;
                const float* sms = sc.s_m + static_cast<size_t>(s) * p_axis_stride + static_cast<size_t>(p) * NP_STRIDE;
                for (int r = 0; r < L; ++r) {
                    int off = 16 + (r + 1) * S1 + 1;
                    std::memcpy(sp_h1 + off, sps + r * L, L * sizeof(float));
                    std::memcpy(sm_h1 + off, sms + r * L, L * sizeof(float));
                }
                // Ping-pong pointers starting from sc.Psi_h (read) -> ping -> pong -> ... -> write back once!
                float* cur[4] = { sc.Psi_h[0][s][p], sc.Psi_h[1][s][p], sc.Psi_h[2][s][p], sc.Psi_h[3][s][p] };
                float* nxt[4] = { ping[0], ping[1], ping[2], ping[3] };
                for (int sub = 0; sub < st.n_pond_substeps; ++sub) {
                    if (sub == st.n_pond_substeps - 1) {
                        nxt[0] = sc.Psi_h[0][s][p]; nxt[1] = sc.Psi_h[1][s][p];
                        nxt[2] = sc.Psi_h[2][s][p]; nxt[3] = sc.Psi_h[3][s][p];
                    }
                    const float* P0 = cur[0]; const float* P1 = cur[1]; const float* P2 = cur[2]; const float* P3 = cur[3];
                    float* N0 = nxt[0]; float* N1 = nxt[1]; float* N2 = nxt[2]; float* N3 = nxt[3];
#if defined(__AVX2__)
                    const __m256 vinrm = _mm256_set1_ps(inrm), veps = _mm256_set1_ps(eps);
                    for (int j = pj0; j < pj1; j += 8) {
                        __m256 msk = _mm256_load_ps(G.mask_h1 + j);
                        __m256 df  = _mm256_load_ps(G.deg_frac_h1 + j);
                        __m256 dpv = _mm256_load_ps(dp_h1 + j), dmv = _mm256_load_ps(dm_h1 + j);
                        __m256 cpr = _mm256_load_ps(cpr_h1 + j), cpi = _mm256_load_ps(cpi_h1 + j);
                        __m256 cmr = _mm256_load_ps(cmr_h1 + j), cmi = _mm256_load_ps(cmi_h1 + j);

                        __m256 nb0 = _mm256_add_ps(_mm256_add_ps(_mm256_loadu_ps(P0+j+p_o0), _mm256_loadu_ps(P0+j+p_o1)),
                                     _mm256_add_ps(_mm256_add_ps(_mm256_loadu_ps(P0+j+p_o2), _mm256_loadu_ps(P0+j+p_o3)),
                                                   _mm256_add_ps(_mm256_loadu_ps(P0+j+p_o4), _mm256_loadu_ps(P0+j+p_o5))));
                        __m256 nb1 = _mm256_add_ps(_mm256_add_ps(_mm256_loadu_ps(P1+j+p_o0), _mm256_loadu_ps(P1+j+p_o1)),
                                     _mm256_add_ps(_mm256_add_ps(_mm256_loadu_ps(P1+j+p_o2), _mm256_loadu_ps(P1+j+p_o3)),
                                                   _mm256_add_ps(_mm256_loadu_ps(P1+j+p_o4), _mm256_loadu_ps(P1+j+p_o5))));
                        __m256 nb2 = _mm256_add_ps(_mm256_add_ps(_mm256_loadu_ps(P2+j+p_o0), _mm256_loadu_ps(P2+j+p_o1)),
                                     _mm256_add_ps(_mm256_add_ps(_mm256_loadu_ps(P2+j+p_o2), _mm256_loadu_ps(P2+j+p_o3)),
                                                   _mm256_add_ps(_mm256_loadu_ps(P2+j+p_o4), _mm256_loadu_ps(P2+j+p_o5))));
                        __m256 nb3 = _mm256_add_ps(_mm256_add_ps(_mm256_loadu_ps(P3+j+p_o0), _mm256_loadu_ps(P3+j+p_o1)),
                                     _mm256_add_ps(_mm256_add_ps(_mm256_loadu_ps(P3+j+p_o2), _mm256_loadu_ps(P3+j+p_o3)),
                                                   _mm256_add_ps(_mm256_loadu_ps(P3+j+p_o4), _mm256_loadu_ps(P3+j+p_o5))));

                        __m256 pr = _mm256_load_ps(P0 + j), pi = _mm256_load_ps(P1 + j);
                        __m256 mr = _mm256_load_ps(P2 + j), mi = _mm256_load_ps(P3 + j);
                        __m256 rpr = _mm256_sub_ps(_mm256_load_ps(sp_h1 + j), _mm256_fmadd_ps(vinrm, _mm256_fmadd_ps(veps, nb0, _mm256_mul_ps(df, pr)), _mm256_mul_ps(dpv, pr)));
                        __m256 rpi = _mm256_sub_ps(_mm256_setzero_ps(),       _mm256_fmadd_ps(vinrm, _mm256_fmadd_ps(veps, nb1, _mm256_mul_ps(df, pi)), _mm256_mul_ps(dpv, pi)));
                        __m256 rmr = _mm256_sub_ps(_mm256_load_ps(sm_h1 + j), _mm256_fmadd_ps(vinrm, _mm256_fmadd_ps(veps, nb2, _mm256_mul_ps(df, mr)), _mm256_mul_ps(dmv, mr)));
                        __m256 rmi = _mm256_sub_ps(_mm256_setzero_ps(),       _mm256_fmadd_ps(vinrm, _mm256_fmadd_ps(veps, nb3, _mm256_mul_ps(df, mi)), _mm256_mul_ps(dmv, mi)));

                        _mm256_store_ps(N0 + j, _mm256_mul_ps(msk, _mm256_fnmadd_ps(cpi, rpi, _mm256_fmadd_ps(cpr, rpr, pr))));
                        _mm256_store_ps(N1 + j, _mm256_mul_ps(msk, _mm256_fmadd_ps(cpi, rpr, _mm256_fmadd_ps(cpr, rpi, pi))));
                        _mm256_store_ps(N2 + j, _mm256_mul_ps(msk, _mm256_fnmadd_ps(cmi, rmi, _mm256_fmadd_ps(cmr, rmr, mr))));
                        _mm256_store_ps(N3 + j, _mm256_mul_ps(msk, _mm256_fmadd_ps(cmi, rmr, _mm256_fmadd_ps(cmr, rmi, mi))));
                    }
#else
                    for (int j = pj0; j < pj1; ++j) {
                        float msk = G.mask_h1[j]; if (msk == 0.0f) { N0[j]=N1[j]=N2[j]=N3[j]=0.0f; continue; }
                        float nb0 = P0[j+p_o0]+P0[j+p_o1]+P0[j+p_o2]+P0[j+p_o3]+P0[j+p_o4]+P0[j+p_o5];
                        float nb1 = P1[j+p_o0]+P1[j+p_o1]+P1[j+p_o2]+P1[j+p_o3]+P1[j+p_o4]+P1[j+p_o5];
                        float nb2 = P2[j+p_o0]+P2[j+p_o1]+P2[j+p_o2]+P2[j+p_o3]+P2[j+p_o4]+P2[j+p_o5];
                        float nb3 = P3[j+p_o0]+P3[j+p_o1]+P3[j+p_o2]+P3[j+p_o3]+P3[j+p_o4]+P3[j+p_o5];
                        float df = G.deg_frac_h1[j], pr = P0[j], pi = P1[j], mr = P2[j], mi = P3[j];
                        float rpr = sp_h1[j] - (inrm*(df*pr + eps*nb0) + dp_h1[j]*pr);
                        float rpi = -(inrm*(df*pi + eps*nb1) + dp_h1[j]*pi);
                        float rmr = sm_h1[j] - (inrm*(df*mr + eps*nb2) + dm_h1[j]*mr);
                        float rmi = -(inrm*(df*mi + eps*nb3) + dm_h1[j]*mi);
                        N0[j] = pr + cpr_h1[j]*rpr - cpi_h1[j]*rpi;
                        N1[j] = pi + cpr_h1[j]*rpi + cpi_h1[j]*rpr;
                        N2[j] = mr + cmr_h1[j]*rmr - cmi_h1[j]*rmi;
                        N3[j] = mi + cmr_h1[j]*rmi + cmi_h1[j]*rmr;
                    }
#endif
                    if (sub == 0) {
                        for (int q = 0; q < 4; ++q) { cur[q] = ping[q]; nxt[q] = pong[q]; }
                    } else {
                        for (int q = 0; q < 4; ++q) std::swap(cur[q], nxt[q]);
                    }
                }
            }
        }

        // --- Half-Step 2: AVX2 Vectorized Picard Cayley LLG ---
        const float hdt = 0.5f * st.dt;
        for (int it = 0; it < st.spin_iters; ++it) {
            if (it == 0) {
                compute_H_at(sc.m);
            } else {
                for (int c = 0; c < C; ++c) {
                    const float* m0x = m_ptr(sc.m, 0, c); const float* m0y = m_ptr(sc.m, 1, c); const float* m0z = m_ptr(sc.m, 2, c);
                    const float* m1x = m_ptr(sc.m_next, 0, c); const float* m1y = m_ptr(sc.m_next, 1, c); const float* m1z = m_ptr(sc.m_next, 2, c);
                    float* mmx = m_mut(sc.m_mid, 0, c); float* mmy = m_mut(sc.m_mid, 1, c); float* mmz = m_mut(sc.m_mid, 2, c);
#if defined(__AVX2__)
                    __m256 vhalf = _mm256_set1_ps(0.5f), veps = _mm256_set1_ps(1e-12f);
                    for (int i = 0; i < Np; i += 8) {
                        __m256 x = _mm256_mul_ps(vhalf, _mm256_add_ps(_mm256_load_ps(m0x+i), _mm256_load_ps(m1x+i)));
                        __m256 y = _mm256_mul_ps(vhalf, _mm256_add_ps(_mm256_load_ps(m0y+i), _mm256_load_ps(m1y+i)));
                        __m256 z = _mm256_mul_ps(vhalf, _mm256_add_ps(_mm256_load_ps(m0z+i), _mm256_load_ps(m1z+i)));
                        __m256 n2 = _mm256_max_ps(veps, _mm256_fmadd_ps(x, x, _mm256_fmadd_ps(y, y, _mm256_mul_ps(z, z))));
                        __m256 inv = _mm256_div_ps(_mm256_set1_ps(1.0f), _mm256_sqrt_ps(n2));
                        _mm256_store_ps(mmx+i, _mm256_mul_ps(x, inv));
                        _mm256_store_ps(mmy+i, _mm256_mul_ps(y, inv));
                        _mm256_store_ps(mmz+i, _mm256_mul_ps(z, inv));
                    }
                    for (int i = N; i < Np; ++i) mmx[i] = mmy[i] = mmz[i] = 0.0f;
#else
                    for (int i = 0; i < N; ++i) {
                        float x = 0.5f*(m0x[i]+m1x[i]), y = 0.5f*(m0y[i]+m1y[i]), z = 0.5f*(m0z[i]+m1z[i]);
                        float inv = 1.0f / std::sqrt(std::max(x*x + y*y + z*z, 1e-12f));
                        mmx[i]=x*inv; mmy[i]=y*inv; mmz[i]=z*inv;
                    }
                    for (int i = N; i < Np; ++i) mmx[i] = mmy[i] = mmz[i] = 0.0f;
#endif
                }
                compute_H_at(sc.m_mid);
            }
            const float* mu = (it == 0) ? sc.m : sc.m_mid;
            const bool is_blend = (it < st.spin_iters - 1);
            for (int c = 0; c < C; ++c) {
                const float* mux = m_ptr(mu, 0, c); const float* muy = m_ptr(mu, 1, c); const float* muz = m_ptr(mu, 2, c);
                const float* m0x = m_ptr(sc.m, 0, c); const float* m0y = m_ptr(sc.m, 1, c); const float* m0z = m_ptr(sc.m, 2, c);
                const float* hx  = m_ptr(sc.H, 0, c); const float* hy  = m_ptr(sc.H, 1, c); const float* hz  = m_ptr(sc.H, 2, c);
                float* mnx = m_mut(sc.m_next, 0, c); float* mny = m_mut(sc.m_next, 1, c); float* mnz = m_mut(sc.m_next, 2, c);
#if defined(__AVX2__)
                __m256 vcp = _mm256_set1_ps(hdt * st.c_prec[c]), vcd = _mm256_set1_ps(hdt * st.c_damp[c]);
                __m256 vone = _mm256_set1_ps(1.0f), vtwo = _mm256_set1_ps(2.0f), vhalf = _mm256_set1_ps(0.5f), veps = _mm256_set1_ps(1e-12f);
                for (int i = 0; i < Np; i += 8) {
                    __m256 mx = _mm256_load_ps(mux+i), my = _mm256_load_ps(muy+i), mz = _mm256_load_ps(muz+i);
                    __m256 hxv = _mm256_load_ps(hx+i), hyv = _mm256_load_ps(hy+i), hzv = _mm256_load_ps(hz+i);
                    __m256 ux = _mm256_fmadd_ps(vcp, hxv, _mm256_mul_ps(vcd, _mm256_fmsub_ps(my, hzv, _mm256_mul_ps(mz, hyv))));
                    __m256 uy = _mm256_fmadd_ps(vcp, hyv, _mm256_mul_ps(vcd, _mm256_fmsub_ps(mz, hxv, _mm256_mul_ps(mx, hzv))));
                    __m256 uz = _mm256_fmadd_ps(vcp, hzv, _mm256_mul_ps(vcd, _mm256_fmsub_ps(mx, hyv, _mm256_mul_ps(my, hxv))));
                    __m256 inv = _mm256_div_ps(vtwo, _mm256_fmadd_ps(ux, ux, _mm256_fmadd_ps(uy, uy, _mm256_fmadd_ps(uz, uz, vone))));
                    __m256 s0x = _mm256_load_ps(m0x+i), s0y = _mm256_load_ps(m0y+i), s0z = _mm256_load_ps(m0z+i);
                    __m256 tx = _mm256_fmsub_ps(uy, s0z, _mm256_mul_ps(uz, s0y));
                    __m256 ty = _mm256_fmsub_ps(uz, s0x, _mm256_mul_ps(ux, s0z));
                    __m256 tz = _mm256_fmsub_ps(ux, s0y, _mm256_mul_ps(uy, s0x));
                    __m256 nx = _mm256_fmadd_ps(inv, _mm256_add_ps(tx, _mm256_fmsub_ps(uy, tz, _mm256_mul_ps(uz, ty))), s0x);
                    __m256 ny = _mm256_fmadd_ps(inv, _mm256_add_ps(ty, _mm256_fmsub_ps(uz, tx, _mm256_mul_ps(ux, tz))), s0y);
                    __m256 nz = _mm256_fmadd_ps(inv, _mm256_add_ps(tz, _mm256_fmsub_ps(ux, ty, _mm256_mul_ps(uy, tx))), s0z);
                    if (is_blend) {
                        __m256 ax = _mm256_mul_ps(vhalf, _mm256_add_ps(_mm256_load_ps(mnx+i), nx));
                        __m256 ay = _mm256_mul_ps(vhalf, _mm256_add_ps(_mm256_load_ps(mny+i), ny));
                        __m256 az = _mm256_mul_ps(vhalf, _mm256_add_ps(_mm256_load_ps(mnz+i), nz));
                        __m256 ia = _mm256_div_ps(vone, _mm256_sqrt_ps(_mm256_max_ps(veps, _mm256_fmadd_ps(ax, ax, _mm256_fmadd_ps(ay, ay, _mm256_mul_ps(az, az))))));
                        _mm256_store_ps(mnx+i, _mm256_mul_ps(ax, ia));
                        _mm256_store_ps(mny+i, _mm256_mul_ps(ay, ia));
                        _mm256_store_ps(mnz+i, _mm256_mul_ps(az, ia));
                    } else {
                        _mm256_store_ps(mnx+i, nx); _mm256_store_ps(mny+i, ny); _mm256_store_ps(mnz+i, nz);
                    }
                }
                for (int i = N; i < Np; ++i) mnx[i] = mny[i] = mnz[i] = 0.0f;
#else
                float cp = hdt * st.c_prec[c], cd = hdt * st.c_damp[c];
                for (int i = 0; i < N; ++i) {
                    float mx = mux[i], my = muy[i], mz = muz[i], hxv = hx[i], hyv = hy[i], hzv = hz[i];
                    float ux = cp*hxv + cd*(my*hzv - mz*hyv), uy = cp*hyv + cd*(mz*hxv - mx*hzv), uz = cp*hzv + cd*(mx*hyv - my*hxv);
                    float inv = 2.0f / (1.0f + ux*ux + uy*uy + uz*uz);
                    float tx = uy*m0z[i] - uz*m0y[i], ty = uz*m0x[i] - ux*m0z[i], tz = ux*m0y[i] - uy*m0x[i];
                    float nx = m0x[i] + inv*(tx + uy*tz - uz*ty), ny = m0y[i] + inv*(ty + uz*tx - ux*tz), nz = m0z[i] + inv*(tz + ux*ty - uy*tx);
                    if (is_blend) {
                        float ax = 0.5f*(mnx[i]+nx), ay = 0.5f*(mny[i]+ny), az = 0.5f*(mnz[i]+nz);
                        float ia = 1.0f / std::sqrt(std::max(ax*ax+ay*ay+az*az, 1e-12f));
                        mnx[i]=ax*ia; mny[i]=ay*ia; mnz[i]=az*ia;
                    } else { mnx[i]=nx; mny[i]=ny; mnz[i]=nz; }
                }
                for (int i = N; i < Np; ++i) mnx[i] = mny[i] = mnz[i] = 0.0f;
#endif
            }
        }
        std::memcpy(sc.m, sc.m_next, 3 * axis_stride * sizeof(float));
    }

    compute_H_at(sc.m);
}

static void eval_model_cpp(
    const SpinorModel& model, int L, const int8_t* board, float turn, int pcg_iters,
    const float (*phi_inits)[121], EvalScratch& sc, float& out_v, float* out_logits
) {
    const auto& G = get_static_geom(L);
    const int N = G.N, S1 = G.S1, S2 = G.S2;

    // Precompute active 2-bridge lists (for wb1k) AND 6 halo2 direction masks (for AVX2 2-bridge!)
    std::memset(sc.b2_mask_h2, 0, sizeof(sc.b2_mask_h2));
    constexpr float INV6 = 1.0f / 6.0f;
    for (int r = 0; r < L; ++r) {
        for (int c = 0; c < L; ++c) {
            int i = r * L + c;
            int hi2 = 32 + (r + 2) * S2 + (c + 2);
            int cnt = 0;
            for (int k = 0; k < 6; ++k) {
                int nr = r + B2_DR[k], nc = c + B2_DC[k];
                if (nr >= 0 && nr < L && nc >= 0 && nc < L) {
                    int e1 = (r + B2_E1R[k]) * L + (c + B2_E1C[k]);
                    int e2 = (r + B2_E2R[k]) * L + (c + B2_E2C[k]);
                    if (board[e1] == 0 && board[e2] == 0) {
                        sc.b2_act_j[i][cnt++] = nr * L + nc;
                        sc.b2_mask_h2[k][hi2] = INV6;
                    }
                }
            }
            sc.b2_act_cnt[i] = cnt;
        }
    }

    bool need_wb = model.is_wb1k || (model.n_stages > 0 && model.stages[0].use_wb != 0);
    if (need_wb) compute_wall_battery_cpp(L, board, pcg_iters, phi_inits, sc.wb);

    if (model.is_wb1k) {
        int d = model.wb1k_d;
        float he[121][16], ho[121][16], he2[121][16], ho2[121][16];
        for (int i = 0; i < N; ++i) {
            float emp = (board[i] == 0) ? 1.0f : 0.0f;
            float xe[4] = {emp, 1.0f - emp, sc.wb.u_even[0][i], sc.wb.u_even[1][i]};
            float xo[4] = {static_cast<float>(board[i]), G.wall_bias[i], sc.wb.u_odd[0][i], sc.wb.u_odd[1][i]};
            for (int c = 0; c < d; ++c) {
                float ae = 0.0f, ao = 0.0f;
                for (int q = 0; q < 4; ++q) { ae += xe[q] * model.wb_in_e[q * d + c]; ao += xo[q] * model.wb_in_o[q * d + c]; }
                he[i][c] = ae; ho[i][c] = ao;
            }
        }
        for (int step = 0; step < 2; ++step) {
            for (int i = 0; i < N; ++i) {
                float s1e[16] = {}, s1o[16] = {}, s2e[16] = {}, s2o[16] = {};
                int nc = G.n1_cnt[i];
                for (int k = 0; k < nc; ++k) { int j = G.n1_idx[i][k]; for (int c = 0; c < d; ++c) { s1e[c]+=he[j][c]; s1o[c]+=ho[j][c]; } }
                int bc = sc.b2_act_cnt[i];
                for (int k = 0; k < bc; ++k) { int j = sc.b2_act_j[i][k]; for (int c = 0; c < d; ++c) { s2e[c]+=he[j][c]; s2o[c]+=ho[j][c]; } }
                for (int c = 0; c < d; ++c) { s1e[c]*=INV6; s1o[c]*=INV6; s2e[c]*=INV6; s2o[c]*=INV6; }
                for (int c = 0; c < d; ++c) {
                    float ae = 0.0f, ao = 0.0f;
                    for (int k = 0; k < d; ++k) {
                        ae += he[i][k]*model.wb_self_e[k*d+c] + s1e[k]*model.wb_1r_e[k*d+c] + s2e[k]*model.wb_2b_e[k*d+c];
                        ao += ho[i][k]*model.wb_self_o[k*d+c] + s1o[k]*model.wb_1r_o[k*d+c] + s2o[k]*model.wb_2b_o[k*d+c];
                    }
                    he2[i][c] = ae; ho2[i][c] = ao;
                }
            }
            std::memcpy(he, he2, sizeof(he)); std::memcpy(ho, ho2, sizeof(ho));
        }
        float v_reg[3][16] = {};
        for (int i = 0; i < N; ++i) { uint8_t r = G.reg_id[i]; for (int c = 0; c < d; ++c) v_reg[r][c] += ho[i][c] * G.inv_reg_cnt[r]; }
        float vdot = 0.0f;
        for (int r = 0; r < 3; ++r) for (int c = 0; c < d; ++c) vdot += v_reg[r][c] * model.val_weight[r * d + c];
        vdot += sc.wb.dlogG[0] * model.val_weight[3 * d] + sc.wb.dlogG[1] * model.val_weight[3 * d + 1];
        out_v = std::tanh(vdot);
        for (int i = 0; i < N; ++i) {
            float ld = 0.0f;
            for (int c = 0; c < d; ++c) ld += he[i][c]*model.pol_weight[c] + (turn*ho[i][c])*model.pol_weight[d+c];
            ld += sc.wb.u_even[0][i]*model.pol_weight[2*d] + sc.wb.u_even[1][i]*model.pol_weight[2*d+1];
            ld += (turn*sc.wb.u_odd[0][i])*model.pol_weight[2*d+2] + (turn*sc.wb.u_odd[1][i])*model.pol_weight[2*d+3];
            out_logits[i] = ld;
        }
        return;
    }

    eval_stage_cpp(model.stages[0], G, board, model.K1, turn, need_wb ? &sc.wb : nullptr, false, sc);
    const SpinorStageData* last_st = &model.stages[0];
    if (model.n_stages == 2) {
        size_t sz1 = static_cast<size_t>(3) * model.stages[0].C * NP_STRIDE * sizeof(float);
        std::memcpy(sc.m_stage1, sc.m, sz1);
        eval_stage_cpp(model.stages[1], G, board, model.K2, turn, nullptr, true, sc);
        last_st = &model.stages[1];
    }

    // Gauss's-Law Linear Boltzmann Readout
    const int C = last_st->C, P = last_st->P_spec;
    const int F_v = 3 * C + 2 * P;
    float v_reg[3][320];
    for (int r = 0; r < 3; ++r) std::memset(v_reg[r], 0, F_v * sizeof(float));
    std::memset(out_logits, 0, N * sizeof(float));

    const float* pw = model.pol_weight.data();
    for (int c = 0; c < C; ++c) {
        float w0 = turn * pw[0*C+c], w1 = turn * pw[1*C+c], w2 = pw[2*C+c], w3 = pw[3*C+c], w4 = turn * pw[4*C+c];
        const float* mxp = sc.m + (static_cast<size_t>(0)*C + c)*NP_STRIDE;
        const float* myp = sc.m + (static_cast<size_t>(1)*C + c)*NP_STRIDE;
        const float* mzp = sc.m + (static_cast<size_t>(2)*C + c)*NP_STRIDE;
        const float* hxp = sc.H + (static_cast<size_t>(0)*C + c)*NP_STRIDE;
        const float* hyp = sc.H + (static_cast<size_t>(1)*C + c)*NP_STRIDE;
        const float* hzp = sc.H + (static_cast<size_t>(2)*C + c)*NP_STRIDE;
        for (int i = 0; i < N; ++i) {
            uint8_t r = G.reg_id[i]; float rw = G.inv_reg_cnt[r];
            float mx = mxp[i], my = myp[i], mz = mzp[i];
            float hx = hxp[i], hy = hyp[i], hz = hzp[i];
            v_reg[r][0*C+c] += mz * rw;
            v_reg[r][1*C+c] += my * rw;
            v_reg[r][2*C+c] += hz * rw;
            out_logits[i] += w0 * hz + w1 * hy + w2 * (mx * hx + my * hy + mz * hz) + w3 * mx + w4 * mz;
        }
    }
    const float* pwp = pw + 5 * C;
    for (int p = 0; p < P; ++p) {
        float wp0 = turn * pwp[0*P+p], wp1 = turn * pwp[1*P+p], wp2 = pwp[2*P+p], wp3 = turn * pwp[3*P+p];
        for (int row = 0; row < L; ++row) {
            int hrow = 16 + (row + 1) * S1 + 1;
            for (int col = 0; col < L; ++col) {
                int i = row * L + col, hi = hrow + col;
                uint8_t r = G.reg_id[i]; float rw = G.inv_reg_cnt[r];
                float zre = sc.Psi_h[0][2][p][hi] + sc.Psi_h[2][2][p][hi];
                float zim = sc.Psi_h[1][2][p][hi] + sc.Psi_h[3][2][p][hi];
                v_reg[r][3*C + 0*P + p] += zre * rw;
                v_reg[r][3*C + 1*P + p] += zim * rw;
                float Ip = 0.0f, Im = 0.0f;
                for (int s = 0; s < 3; ++s) {
                    float pr = sc.Psi_h[0][s][p][hi], pi = sc.Psi_h[1][s][p][hi];
                    float mr = sc.Psi_h[2][s][p][hi], mi = sc.Psi_h[3][s][p][hi];
                    Ip += pr * pr + pi * pi; Im += mr * mr + mi * mi;
                }
                out_logits[i] += wp0 * zre + wp1 * zim + wp2 * (Ip + Im) + wp3 * (Ip - Im);
            }
        }
    }

    float vdot = 0.0f;
    for (int r = 0; r < 3; ++r) {
        const float* vw = model.val_weight.data() + r * F_v;
        for (int f = 0; f < F_v; ++f) vdot += v_reg[r][f] * vw[f];
    }
    out_v = std::tanh(vdot);
}

// Color-canonicalized evaluation (always calls model at Red-to-move turn=+1 via exact Z_2 x Transpose!)
static inline void eval_canonical_cpp(
    const SpinorModel& model, int L, const int8_t* board, int8_t turn, int pcg_iters,
    const float (*parent_phi_canon)[121], EvalScratch& sc,
    float& out_v_for_turn, float* out_logits_board, float (*out_phi_canon)[121] = nullptr
) {
    const int N = L * L;
    int8_t b_can[121];
    float lg_can[121];
    if (turn == 1) {
        std::memcpy(b_can, board, N);
        eval_model_cpp(model, L, b_can, 1.0f, pcg_iters, parent_phi_canon, sc, out_v_for_turn, out_logits_board);
        if (out_phi_canon) std::memcpy(out_phi_canon, sc.wb.phi, sizeof(sc.wb.phi));
    } else {
        for (int r = 0; r < L; ++r) for (int c = 0; c < L; ++c) b_can[r * L + c] = static_cast<int8_t>(-board[c * L + r]);
        float warm_phi[4][121];
        const float (*wp)[121] = nullptr;
        if (parent_phi_canon) {
            for (int r = 0; r < L; ++r) {
                for (int c = 0; c < L; ++c) {
                    int dst = r * L + c, src = c * L + r;
                    warm_phi[0][dst] = parent_phi_canon[1][src];
                    warm_phi[1][dst] = parent_phi_canon[0][src];
                    warm_phi[2][dst] = parent_phi_canon[3][src];
                    warm_phi[3][dst] = parent_phi_canon[2][src];
                }
            }
            wp = warm_phi;
        }
        eval_model_cpp(model, L, b_can, 1.0f, pcg_iters, wp, sc, out_v_for_turn, lg_can);
        for (int r = 0; r < L; ++r) for (int c = 0; c < L; ++c) out_logits_board[r * L + c] = lg_can[c * L + r];
        if (out_phi_canon) std::memcpy(out_phi_canon, sc.wb.phi, sizeof(sc.wb.phi));
    }
}

// =========================================================================
// 5. Unified Single-Tree PUCT-MCTS with Mandatory FPU Reduction + Warm PCG!
// =========================================================================
template <int L>
class SpinorPuctEngine {
public:
    static constexpr int N = L * L;
    struct PuctNode {
        int32_t visits;
        float value_sum;
        float prior;
        float v_self;
        int32_t first_child;
        int16_t num_children;
        int8_t move;
        int8_t terminal;
        bool has_phi;
        float phi_canon[4][121];
    };

    const SpinorModel& model;
    EvalScratch sc;
    std::vector<PuctNode> pool;
    float c_puct;
    float fpu_reduction;
    int cold_pcg_iters;
    int warm_pcg_iters;

    explicit SpinorPuctEngine(const SpinorModel& m, float cp = 1.25f, float fpu = 0.25f, int cold_i = 16, int warm_i = 4)
        : model(m), c_puct(cp), fpu_reduction(fpu), cold_pcg_iters(cold_i), warm_pcg_iters(warm_i) {
        pool.reserve(4096);
    }

    int choose_0ply(const int8_t* board, int8_t turn) {
        hex_rave::HexUF<L> uf;
        uf.init_from_board(board);
        for (int i = 0; i < N; ++i) {
            if (board[i] == 0) { auto tmp = uf; if (tmp.play(i, turn)) return i; }
        }
        float v = 0.0f, logits[121];
        eval_canonical_cpp(model, L, board, turn, cold_pcg_iters, nullptr, sc, v, logits);
        int best = -1; float best_l = -1e30f;
        for (int i = 0; i < N; ++i) if (board[i] == 0 && logits[i] > best_l) { best_l = logits[i]; best = i; }
        return best;
    }

    int choose_1ply(const int8_t* board, int8_t turn) {
        hex_rave::HexUF<L> uf;
        uf.init_from_board(board);
        int best = -1; float best_v = -1e30f;
        float rv = 0.0f, rlg[121], rphi[4][121];
        eval_canonical_cpp(model, L, board, turn, cold_pcg_iters, nullptr, sc, rv, rlg, rphi);
        int8_t b_child[121];
        std::memcpy(b_child, board, N);
        for (int i = 0; i < N; ++i) {
            if (board[i] != 0) continue;
            auto tmp = uf;
            if (tmp.play(i, turn)) return i;
            b_child[i] = turn;
            float opp_v = 0.0f, clg[121];
            eval_canonical_cpp(model, L, b_child, static_cast<int8_t>(-turn), warm_pcg_iters, rphi, sc, opp_v, clg);
            b_child[i] = 0;
            if (-opp_v > best_v) { best_v = -opp_v; best = i; }
        }
        return best;
    }

    float evaluate_and_expand(int node_idx, const int8_t* board, int8_t turn, const float (*par_phi)[121]) {
        float v_raw = 0.0f, logits[121];
        int iters = par_phi ? warm_pcg_iters : cold_pcg_iters;
        eval_canonical_cpp(model, L, board, turn, iters, par_phi, sc, v_raw, logits, pool[node_idx].phi_canon);
        pool[node_idx].has_phi = true;
        float v_wr = 0.5f * (1.0f + v_raw);
        pool[node_idx].v_self = v_wr;

        float max_l = -1e30f;
        int legal[121], n_leg = 0;
        for (int i = 0; i < N; ++i) {
            if (board[i] == 0) { legal[n_leg++] = i; if (logits[i] > max_l) max_l = logits[i]; }
        }
        float sum_e = 0.0f, exps[121];
        for (int k = 0; k < n_leg; ++k) { exps[k] = std::exp(logits[legal[k]] - max_l); sum_e += exps[k]; }
        float inv_e = 1.0f / std::max(sum_e, 1e-12f);

        int fc = static_cast<int>(pool.size());
        pool.resize(fc + n_leg);
        for (int k = 0; k < n_leg; ++k) {
            PuctNode& ch = pool[fc + k];
            ch.visits = 0; ch.value_sum = 0.0f; ch.prior = exps[k] * inv_e; ch.v_self = 0.5f;
            ch.first_child = -1; ch.num_children = 0; ch.move = static_cast<int8_t>(legal[k]);
            ch.terminal = 0; ch.has_phi = false;
        }
        pool[node_idx].first_child = fc;
        pool[node_idx].num_children = static_cast<int16_t>(n_leg);
        return v_wr;
    }

    int search_puct(const int8_t* board, int8_t turn, int max_sims, double time_ms, int* out_sims = nullptr) {
        hex_rave::HexUF<L> root_uf;
        root_uf.init_from_board(board);
        int first_legal = -1;
        for (int i = 0; i < N; ++i) {
            if (board[i] == 0) {
                if (first_legal < 0) first_legal = i;
                auto tmp = root_uf;
                if (tmp.play(i, turn)) { if (out_sims) *out_sims = 1; return i; }
            }
        }
        if (first_legal < 0) return -1;

        pool.clear();
        pool.emplace_back();
        pool[0].visits = 0; pool[0].value_sum = 0.0f; pool[0].prior = 1.0f;
        pool[0].first_child = -1; pool[0].num_children = 0; pool[0].move = -1; pool[0].terminal = 0; pool[0].has_phi = false;

        const auto t_start = std::chrono::steady_clock::now();
        const double limit_us = time_ms * 1000.0;
        evaluate_and_expand(0, board, turn, nullptr);
        pool[0].visits = 1;
        int sims = 1;

        auto do_one = [&]() {
            hex_rave::HexUF<L> uf = root_uf;
            int path[N + 2]; int8_t mover[N + 2];
            int depth = 0, cur = 0;
            int8_t cur_turn = turn;
            path[0] = 0; mover[0] = static_cast<int8_t>(-turn);

            while (pool[cur].first_child >= 0 && pool[cur].terminal == 0) {
                const PuctNode& par = pool[cur];
                int fc = par.first_child, nc = par.num_children;
                float vis_mass = 0.0f;
                for (int i = 0; i < nc; ++i) if (pool[fc + i].visits > 0) vis_mass += pool[fc + i].prior;
                float q_fpu = par.v_self - fpu_reduction * std::sqrt(vis_mass);
                float sqrt_n = std::sqrt(static_cast<float>(par.visits));

                int best_ch = fc; float best_sc = -1e30f;
                for (int i = 0; i < nc; ++i) {
                    const PuctNode& ch = pool[fc + i];
                    float q = (ch.visits > 0) ? (ch.value_sum / static_cast<float>(ch.visits)) : q_fpu;
                    float u = c_puct * ch.prior * sqrt_n / (1.0f + static_cast<float>(ch.visits));
                    if (q + u > best_sc) { best_sc = q + u; best_ch = fc + i; }
                }
                int mv = pool[best_ch].move;
                if (uf.play(mv, cur_turn)) pool[best_ch].terminal = cur_turn;
                ++depth; path[depth] = best_ch; mover[depth] = cur_turn;
                cur = best_ch; cur_turn = static_cast<int8_t>(-cur_turn);
            }

            float leaf_wr;
            if (pool[cur].terminal != 0) {
                leaf_wr = (pool[cur].terminal == cur_turn) ? 1.0f : 0.0f;
            } else {
                const float (*par_phi)[121] = (depth > 0 && pool[path[depth - 1]].has_phi) ? pool[path[depth - 1]].phi_canon : nullptr;
                leaf_wr = evaluate_and_expand(cur, uf.board, cur_turn, par_phi);
            }
            for (int d = depth; d >= 0; --d) {
                PuctNode& nd = pool[path[d]];
                nd.visits += 1;
                if (d > 0) nd.value_sum += (mover[d] == cur_turn) ? leaf_wr : (1.0f - leaf_wr);
            }
            ++sims;
        };

        if (time_ms > 0.0) {
            while (true) {
                double el_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t_start).count();
                if (el_us >= limit_us) break;
                do_one();
                if (max_sims > 0 && sims >= max_sims) break;
            }
        } else {
            while (sims < max_sims) do_one();
        }
        if (out_sims) *out_sims = sims;
        int fc = pool[0].first_child, nc = pool[0].num_children;
        int best_mv = first_legal, best_v = -1; float best_p = -1.0f;
        for (int i = 0; i < nc; ++i) {
            const PuctNode& ch = pool[fc + i];
            if (ch.visits > best_v || (ch.visits == best_v && ch.prior > best_p)) {
                best_v = ch.visits; best_p = ch.prior; best_mv = ch.move;
            }
        }
        return best_mv;
    }
};

// =========================================================================
// 6. CLI Commands
// =========================================================================
static std::pair<double, double> wilson_ci95(int w, int n) {
    if (n <= 0) return {0.0, 1.0};
    double p = static_cast<double>(w) / n, z = 1.959963984540054;
    double den = 1.0 + z * z / n, cen = (p + z * z / (2.0 * n)) / den;
    double half = (z * std::sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))) / den;
    return {std::max(0.0, cen - half), std::min(1.0, cen + half)};
}

static int cmd_parity(const std::string& bin_p, const std::string& ref_p) {
    SpinorModel m; if (!m.load(bin_p)) return 1;
    std::ifstream ifs(ref_p, std::ios::binary);
    if (!ifs) { std::fprintf(stderr, "Cannot open ref %s\n", ref_p.c_str()); return 1; }
    uint32_t B, L; ifs.read(reinterpret_cast<char*>(&B), 4); ifs.read(reinterpret_cast<char*>(&L), 4);
    int N = static_cast<int>(L * L);
    std::vector<int8_t> boards(B * N); std::vector<float> v_ref(B), lg_ref(B * N);
    ifs.read(reinterpret_cast<char*>(boards.data()), B * N);
    ifs.read(reinterpret_cast<char*>(v_ref.data()), B * 4);
    ifs.read(reinterpret_cast<char*>(lg_ref.data()), B * N * 4);

    auto sc = std::make_unique<EvalScratch>();
    float max_vd = 0.0f, max_ld = 0.0f; int top1_ok = 0;
    for (uint32_t b = 0; b < B; ++b) {
        float v = 0.0f, lg[121];
        eval_model_cpp(m, static_cast<int>(L), &boards[b * N], 1.0f, 16, nullptr, *sc, v, lg);
        max_vd = std::max(max_vd, std::fabs(v - v_ref[b]));
        int best_c = -1, best_r = -1; float bc = -1e30f, br = -1e30f;
        for (int i = 0; i < N; ++i) {
            max_ld = std::max(max_ld, std::fabs(lg[i] - lg_ref[b * N + i]));
            if (boards[b * N + i] == 0) {
                if (lg[i] > bc) { bc = lg[i]; best_c = i; }
                if (lg_ref[b * N + i] > br) { br = lg_ref[b * N + i]; best_r = i; }
            }
        }
        if (best_c == best_r) top1_ok++;
    }
    std::printf("{\"model\": \"%s\", \"is_i8\": %s, \"B\": %u, \"L\": %u, \"max_v_diff\": %.6e, \"max_logit_diff\": %.6e, \"top1_agree\": %d}\n",
                bin_p.c_str(), m.is_i8 ? "true" : "false", B, L, max_vd, max_ld, top1_ok);
    return 0;
}

static int cmd_bench(const std::string& bin_p, int L, int n_evals, int warm_pcg) {
    SpinorModel m; if (!m.load(bin_p)) return 1;
    int N = L * L;
    hex_rave::FastRng rng(20261224ULL);
    std::vector<std::array<int8_t, 121>> bs(64);
    for (int i = 0; i < 64; ++i) {
        bs[i].fill(0); int8_t t = 1;
        for (int p = 0; p < 16; ++p) {
            int mv; do { mv = rng.uniform(N); } while (bs[i][mv] != 0);
            bs[i][mv] = t; t = static_cast<int8_t>(-t);
        }
    }
    auto sc = std::make_unique<EvalScratch>();
    float v = 0.0f, lg[121], warm_phi[4][121];
    eval_model_cpp(m, L, bs[0].data(), 1.0f, 16, nullptr, *sc, v, lg);
    std::memcpy(warm_phi, sc->wb.phi, sizeof(warm_phi));
    for (int i = 0; i < 32; ++i) eval_model_cpp(m, L, bs[i & 63].data(), 1.0f, warm_pcg ? 4 : 16, warm_pcg ? warm_phi : nullptr, *sc, v, lg);

    auto t0 = std::chrono::steady_clock::now();
    double sink = 0.0;
    for (int i = 0; i < n_evals; ++i) {
        eval_model_cpp(m, L, bs[i & 63].data(), 1.0f, warm_pcg ? 4 : 16, warm_pcg ? warm_phi : nullptr, *sc, v, lg);
        sink += v;
    }
    double sec_1t = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    double bps_1t = n_evals / sec_1t, us_1t = sec_1t * 1e6 / n_evals;

    int nt = 8;
#ifdef _OPENMP
    nt = std::min(8, omp_get_max_threads());
#endif
    int mt_evals = n_evals * nt;
    auto t1 = std::chrono::steady_clock::now();
#ifdef _OPENMP
#pragma omp parallel num_threads(nt) reduction(+:sink)
#endif
    {
        auto tsc = std::make_unique<EvalScratch>();
        float tv = 0.0f, tlg[121];
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (int i = 0; i < mt_evals; ++i) {
            eval_model_cpp(m, L, bs[i & 63].data(), 1.0f, warm_pcg ? 4 : 16, warm_pcg ? warm_phi : nullptr, *tsc, tv, tlg);
            sink += tv;
        }
    }
    double sec_mt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
    std::printf("{\"model\": \"%s\", \"is_i8\": %s, \"L\": %d, \"warm_pcg\": %d, \"boards_per_sec_1t\": %.1f, \"us_per_board_1t\": %.1f, \"threads\": %d, \"boards_per_sec_mt\": %.1f, \"sink\": %.3f}\n",
                bin_p.c_str(), m.is_i8 ? "true" : "false", L, warm_pcg, bps_1t, us_1t, nt, mt_evals / sec_mt, sink);
    return 0;
}

template <int L>
static int run_match_rave_impl(
    const SpinorModel& model, const std::string& bin_p, bool save_bridge,
    const std::string& mode, double hero_budget, double opp_budget, int n_games, int n_threads
) {
    constexpr int N = L * L;
    int n_pairs = n_games / 2, total = n_pairs * 2;
    std::vector<std::array<int8_t, N>> openings(n_pairs);
    {
        hex_rave::FastRng rng(20261299ULL + L * 31);
        for (int i = 0; i < n_pairs; ++i) {
            openings[i].fill(0);
            int m1 = rng.uniform(N), m2; do { m2 = rng.uniform(N); } while (m2 == m1);
            openings[i][m1] = 1; openings[i][m2] = -1;
        }
    }
    int wins = 0;
    long long hero_sims_sum = 0, hero_moves = 0, opp_sims_sum = 0, opp_moves = 0;
    auto t0 = std::chrono::steady_clock::now();

#ifdef _OPENMP
#pragma omp parallel num_threads(n_threads) reduction(+:wins,hero_sims_sum,hero_moves,opp_sims_sum,opp_moves)
#endif
    {
        auto puct = std::make_unique<SpinorPuctEngine<L>>(model);
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
        for (int g = 0; g < total; ++g) {
            int pid = g / 2; int8_t hero_col = (g % 2 == 0) ? 1 : -1;
            hex_rave::HexRaveEngine<L> rave(50000ULL + g * 13 + (save_bridge ? 1 : 0));
            hex_rave::HexUF<L> uf; uf.init_from_board(openings[pid].data());
            int8_t turn = 1; int w = 0;
            while ((w = uf.winner()) == 0) {
                int mv = -1;
                if (turn == hero_col) {
                    int sdone = 1;
                    if (mode == "0ply")      mv = puct->choose_0ply(uf.board, turn);
                    else if (mode == "1ply") mv = puct->choose_1ply(uf.board, turn);
                    else if (mode == "sims") mv = puct->search_puct(uf.board, turn, static_cast<int>(hero_budget), 0.0, &sdone);
                    else if (mode == "ms")   mv = puct->search_puct(uf.board, turn, 0, hero_budget, &sdone);
                    hero_sims_sum += sdone; hero_moves += 1;
                } else {
                    auto sr = (mode == "ms")
                        ? rave.search(uf.board, turn, 0, opp_budget, save_bridge)
                        : rave.search(uf.board, turn, static_cast<int>(opp_budget), 0.0, save_bridge);
                    mv = sr.best_move; opp_sims_sum += sr.sims_done; opp_moves += 1;
                }
                if (mv < 0) break;
                uf.play(mv, turn); turn = static_cast<int8_t>(-turn);
            }
            if (w == hero_col) wins += 1;
        }
    }
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    auto ci = wilson_ci95(wins, total);
    std::printf("{\"hero\": \"%s\", \"opp\": \"%s\", \"L\": %d, \"mode\": \"%s\", \"hero_budget\": %.1f, \"opp_budget\": %.1f, "
                "\"W\": %d, \"L_cnt\": %d, \"games\": %d, \"win_rate\": %.4f, \"ci95\": [%.4f, %.4f], "
                "\"avg_hero_sims\": %.1f, \"avg_opp_sims\": %.1f, \"sec\": %.1f}\n",
                bin_p.c_str(), save_bridge ? "SaveBridge-RAVE" : "Vanilla-RAVE", L, mode.c_str(),
                hero_budget, opp_budget, wins, total - wins, total, static_cast<double>(wins) / total,
                ci.first, ci.second, static_cast<double>(hero_sims_sum) / std::max(1LL, hero_moves),
                static_cast<double>(opp_sims_sum) / std::max(1LL, opp_moves), sec);
    return 0;
}

template <int L>
static int run_match_models_impl(
    const SpinorModel& mA, const std::string& pA, const SpinorModel& mB, const std::string& pB,
    const std::string& mode, double budget, int n_games, int n_threads
) {
    constexpr int N = L * L;
    int n_pairs = n_games / 2, total = n_pairs * 2;
    std::vector<std::array<int8_t, N>> openings(n_pairs);
    {
        hex_rave::FastRng rng(20262299ULL + L * 41);
        for (int i = 0; i < n_pairs; ++i) {
            openings[i].fill(0);
            int m1 = rng.uniform(N), m2; do { m2 = rng.uniform(N); } while (m2 == m1);
            openings[i][m1] = 1; openings[i][m2] = -1;
        }
    }
    int wins = 0;
    auto t0 = std::chrono::steady_clock::now();
#ifdef _OPENMP
#pragma omp parallel num_threads(n_threads) reduction(+:wins)
#endif
    {
        auto pA_eng = std::make_unique<SpinorPuctEngine<L>>(mA);
        auto pB_eng = std::make_unique<SpinorPuctEngine<L>>(mB);
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
        for (int g = 0; g < total; ++g) {
            int pid = g / 2; int8_t a_col = (g % 2 == 0) ? 1 : -1;
            hex_rave::HexUF<L> uf; uf.init_from_board(openings[pid].data());
            int8_t turn = 1; int w = 0;
            while ((w = uf.winner()) == 0) {
                auto* eng = (turn == a_col) ? pA_eng.get() : pB_eng.get();
                int mv = -1;
                if (mode == "0ply")      mv = eng->choose_0ply(uf.board, turn);
                else if (mode == "1ply") mv = eng->choose_1ply(uf.board, turn);
                else if (mode == "sims") mv = eng->search_puct(uf.board, turn, static_cast<int>(budget), 0.0);
                if (mv < 0) break;
                uf.play(mv, turn); turn = static_cast<int8_t>(-turn);
            }
            if (w == a_col) wins += 1;
        }
    }
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    auto ci = wilson_ci95(wins, total);
    std::printf("{\"hero\": \"%s\", \"opp\": \"%s\", \"L\": %d, \"mode\": \"%s\", \"budget\": %.1f, "
                "\"W\": %d, \"L_cnt\": %d, \"games\": %d, \"win_rate\": %.4f, \"ci95\": [%.4f, %.4f], \"sec\": %.1f}\n",
                pA.c_str(), pB.c_str(), L, mode.c_str(), budget, wins, total - wins, total,
                static_cast<double>(wins) / total, ci.first, ci.second, sec);
    return 0;
}

}  // namespace hex_spinor

int main(int argc, char** argv) {
    if (argc < 2) return 1;
    std::string cmd = argv[1];
    if (cmd == "parity" && argc >= 4) return hex_spinor::cmd_parity(argv[2], argv[3]);
    if (cmd == "bench" && argc >= 3) {
        int L = (argc > 3) ? std::atoi(argv[3]) : 9;
        int n = (argc > 4) ? std::atoi(argv[4]) : 500;
        int w = (argc > 5) ? std::atoi(argv[5]) : 0;
        return hex_spinor::cmd_bench(argv[2], L, n, w);
    }
    if (cmd == "match_rave" && argc >= 8) {
        hex_spinor::SpinorModel m; if (!m.load(argv[2])) return 1;
        bool sb = (std::string(argv[3]) == "savebridge");
        std::string mode = argv[4];
        double hb = std::atof(argv[5]), ob = std::atof(argv[6]);
        int ng = std::atoi(argv[7]), L = (argc > 8) ? std::atoi(argv[8]) : 9, nt = (argc > 9) ? std::atoi(argv[9]) : 16;
        if (L == 9)  return hex_spinor::run_match_rave_impl<9>(m, argv[2], sb, mode, hb, ob, ng, nt);
        if (L == 11) return hex_spinor::run_match_rave_impl<11>(m, argv[2], sb, mode, hb, ob, ng, nt);
    }
    if (cmd == "match_models" && argc >= 7) {
        hex_spinor::SpinorModel mA, mB;
        if (!mA.load(argv[2]) || !mB.load(argv[3])) return 1;
        std::string mode = argv[4]; double budget = std::atof(argv[5]);
        int ng = std::atoi(argv[6]), L = (argc > 7) ? std::atoi(argv[7]) : 9, nt = (argc > 8) ? std::atoi(argv[8]) : 16;
        if (L == 9)  return hex_spinor::run_match_models_impl<9>(mA, argv[2], mB, argv[3], mode, budget, ng, nt);
        if (L == 11) return hex_spinor::run_match_models_impl<11>(mA, argv[2], mB, argv[3], mode, budget, ng, nt);
    }
    return 1;
}
