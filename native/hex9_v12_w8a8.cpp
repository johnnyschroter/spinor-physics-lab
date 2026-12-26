// Protocol v12 Wave 3 — Fused L1-Cache C++20 True-W8A8->INT32 SIMD (vpmaddubsw + vpmaddwd, ZERO saturation!)
// + 3x-Smaller Scalar Cavity-Magnon Pond + Live Smooth 2-Bridge + Living Glia + Edge Bonds + Strict <=5ms PUCT-MCTS!
//
// Audited v11 Fixes Enforced:
//   1. Strict Equal-Clock guard: breaks BEFORE do_one() whenever (el_us + last_eval_us > limit_us) -> ZERO 5ms overshoot!
//   2. True W8A8 -> INT32 4x16 AVX2 microkernel:
//        x_q in [-63, +63] -> u_q = x_q + 64 in [1, 127] (uint8)
//        w_q in [-127, +127] (int8)
//        max |u0*w0 + u1*w1| = 127*127*2 = 32,258 < 32,767 -> 0.0% int16 saturation in _mm256_maddubs_epi16!
//        Exact bias subtraction: acc32 -= 64 * sum_k w[r, k] (precomputed once at load!)
//        4x fewer k-iterations than FP32, ZERO hsum, ZERO scalar lrintf!
//   3. 3x-smaller scalar complex Cavity-Magnon pond Psi[4][P][POND_STRIDE] with loop-interchanged L1-hot Jacobi!
//
// Build: g++ -std=c++20 -O3 -march=native -ffast-math -fopenmp -Wall -Wextra native/hex9_v12_w8a8.cpp -o native/bin_hex9_v12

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

namespace hex_v12 {

static inline float fp16_to_f32(uint16_t h) {
    uint32_t s = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x03FFu;
    uint32_t bits;
    if (e == 0) {
        if (m == 0) bits = s;
        else {
            e = 127 - 14;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            m &= 0x03FFu;
            bits = s | (e << 23) | (m << 13);
        }
    } else if (e == 31) bits = s | 0x7F800000u | (m << 13);
    else bits = s | ((e + (127 - 15)) << 23) | (m << 13);
    float out;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
}

static inline int pad16(int x) { return (x + 15) & ~15; }
static constexpr int NP_STRIDE = 144;    // 576 B = 9 * 64B (32B aligned + coprime to 4096)
static constexpr int POND_STRIDE = 224;  // 1-cell halo layout for L=9 (11x11) and L=11 (13x13)

// =========================================================================
// 1. Precomputed Hex Geometry (L=9 or L=11, Undirected Edges E1=212, E2=200 on 9x9!)
// =========================================================================
static constexpr int H1_DR[6] = {-1, +1, 0, 0, -1, +1};
static constexpr int H1_DC[6] = { 0,  0,-1,+1, +1, -1};
static constexpr int B2_DR[6] = {+1, -1, +1, -1, +2, -2};
static constexpr int B2_DC[6] = {-2, +2, +1, -1, -1, +1};
static constexpr int B2_E1R[6]= { 0,  0, +1, -1, +1, -1};
static constexpr int B2_E1C[6]= {-1, +1,  0,  0,  0,  0};
static constexpr int B2_E2R[6]= {+1, -1,  0,  0, +1, -1};
static constexpr int B2_E2C[6]= {-1, +1, +1, -1, -1, +1};

struct StaticHexGeomV12 {
    int L, N, N_pad, E1, E2;
    int S1, h1_j0, h1_j1;
    int o1_h1[6];

    std::vector<std::array<int, 6>> n1_idx;
    std::vector<int> n1_cnt;
    alignas(32) float deg_frac[128];
    alignas(32) float deg_frac_h1[224];
    alignas(32) float mask_h1[224];
    alignas(32) float wall_bias[128];
    uint8_t reg_id[128];
    float inv_reg_cnt[3];

    struct E1Edge { int u, v; };
    struct E2Quad { int u, v, c1, c2; };
    std::vector<E1Edge> e1_edges;
    std::vector<E2Quad> e2_quads;

    // Adjacency lists indexing undirected edge IDs for fast O(E) sparse neighbor sums!
    std::vector<std::array<int, 6>> n1_eid;
    std::vector<std::array<int, 6>> b2_nbr;
    std::vector<std::array<int, 6>> b2_eid;
    std::vector<int> b2_cnt;

    struct B2Full { int j, e1, e2; };
    std::vector<std::array<B2Full, 6>> b2_list;

    struct WallBr { int anc, e1, e2; };
    std::vector<WallBr> rn, rs, bw, be;
    uint8_t is_red_top[128], is_red_bot[128], is_blu_lft[128], is_blu_rgt[128];

    explicit StaticHexGeomV12(int L_) : L(L_), N(L_ * L_), N_pad(pad16(L_ * L_)) {
        S1 = L + 2;
        h1_j0 = (16 + S1) & ~7;
        h1_j1 = ((16 + (L + 1) * S1) + 7) & ~7;
        for (int k = 0; k < 6; ++k) o1_h1[k] = H1_DR[k] * S1 + H1_DC[k];

        n1_idx.resize(N); n1_eid.resize(N); n1_cnt.assign(N, 0);
        b2_nbr.resize(N); b2_eid.resize(N); b2_cnt.assign(N, 0);
        b2_list.resize(N);
        std::memset(deg_frac, 0, sizeof(deg_frac));
        std::memset(deg_frac_h1, 0, sizeof(deg_frac_h1));
        std::memset(mask_h1, 0, sizeof(mask_h1));
        std::memset(wall_bias, 0, sizeof(wall_bias));
        std::memset(reg_id, 0, sizeof(reg_id));
        std::memset(is_red_top, 0, sizeof(is_red_top));
        std::memset(is_red_bot, 0, sizeof(is_red_bot));
        std::memset(is_blu_lft, 0, sizeof(is_blu_lft));
        std::memset(is_blu_rgt, 0, sizeof(is_blu_rgt));

        std::vector<int> e1_lookup(N * N, -1);
        std::vector<int> e2_lookup(N * N, -1);
        int rcnt[3] = {0, 0, 0};

        for (int r = 0; r < L; ++r) {
            for (int c = 0; c < L; ++c) {
                int i = r * L + c;
                int hi1 = 16 + (r + 1) * S1 + (c + 1);
                mask_h1[hi1] = 1.0f;
                bool on_r = (r == 0 || r == L - 1), on_c = (c == 0 || c == L - 1);
                uint8_t rid = (on_r && on_c) ? 2 : ((on_r || on_c) ? 1 : 0);
                reg_id[i] = rid; rcnt[rid]++;
                wall_bias[i] = (on_r ? 1.0f : 0.0f) - (on_c ? 1.0f : 0.0f);
                if (r == 0) is_red_top[i] = 1;
                if (r == L - 1) is_red_bot[i] = 1;
                if (c == 0) is_blu_lft[i] = 1;
                if (c == L - 1) is_blu_rgt[i] = 1;

                for (int k = 0; k < 6; ++k) {
                    int nr = r + H1_DR[k], nc = c + H1_DC[k];
                    if (nr >= 0 && nr < L && nc >= 0 && nc < L) {
                        int j = nr * L + nc;
                        if (i < j) {
                            int eid = static_cast<int>(e1_edges.size());
                            e1_edges.push_back({i, j});
                            e1_lookup[i * N + j] = eid;
                            e1_lookup[j * N + i] = eid;
                        }
                    }
                }
                for (int k = 0; k < 6; ++k) {
                    int nr = r + B2_DR[k], nc = c + B2_DC[k];
                    if (nr >= 0 && nr < L && nc >= 0 && nc < L) {
                        int j = nr * L + nc;
                        int e1 = (r + B2_E1R[k]) * L + (c + B2_E1C[k]);
                        int e2 = (r + B2_E2R[k]) * L + (c + B2_E2C[k]);
                        if (i < j) {
                            int eid = static_cast<int>(e2_quads.size());
                            e2_quads.push_back({i, j, e1, e2});
                            e2_lookup[i * N + j] = eid;
                            e2_lookup[j * N + i] = eid;
                        }
                    }
                }
            }
        }
        E1 = static_cast<int>(e1_edges.size());
        E2 = static_cast<int>(e2_quads.size());
        for (int r = 0; r < L; ++r) {
            for (int c = 0; c < L; ++c) {
                int i = r * L + c;
                int hi1 = 16 + (r + 1) * S1 + (c + 1);
                for (int k = 0; k < 6; ++k) {
                    int nr = r + H1_DR[k], nc = c + H1_DC[k];
                    if (nr >= 0 && nr < L && nc >= 0 && nc < L) {
                        int j = nr * L + nc;
                        int slot = n1_cnt[i]++;
                        n1_idx[i][slot] = j;
                        n1_eid[i][slot] = e1_lookup[i * N + j];
                    }
                }
                deg_frac[i] = static_cast<float>(n1_cnt[i]) / 6.0f;
                deg_frac_h1[hi1] = deg_frac[i];

                for (int k = 0; k < 6; ++k) {
                    int nr = r + B2_DR[k], nc = c + B2_DC[k];
                    if (nr >= 0 && nr < L && nc >= 0 && nc < L) {
                        int j = nr * L + nc;
                        int e1 = (r + B2_E1R[k]) * L + (c + B2_E1C[k]);
                        int e2 = (r + B2_E2R[k]) * L + (c + B2_E2C[k]);
                        int slot = b2_cnt[i]++;
                        b2_nbr[i][slot] = j;
                        b2_eid[i][slot] = e2_lookup[i * N + j];
                        b2_list[i][slot] = {j, e1, e2};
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

static inline const StaticHexGeomV12& get_geom_v12(int L) {
    static const StaticHexGeomV12 g9(9);
    static const StaticHexGeomV12 g11(11);
    return (L == 9) ? g9 : g11;
}

// =========================================================================
// 2. Exact O(E) Anshelevich Wall-Battery PCG (Cold 16 / Warm 4 iters)
// =========================================================================
struct WallBattRes {
    alignas(32) float u_even[2][128];
    alignas(32) float u_odd[2][128];
    float dlogG[2];
    float phi[4][121];
};

static void solve_wb_pcg_v12(
    const StaticHexGeomV12& G, const int8_t* b, int color, bool use_2br, int n_iters,
    const float* phi_init, float* phi_out, float* u_out, float& E_out
) {
    const int N = G.N;
    float r_node[121]; uint8_t is_o[121], is_e[121];
    constexpr float R_F = 1.0f / 32.0f, SIG_INS = 1e-4f;
    for (int i = 0; i < N; ++i) {
        int v = static_cast<int>(b[i]) * color;
        is_o[i] = (v < 0) ? 1 : 0; is_e[i] = (v == 0) ? 1 : 0;
        r_node[i] = (v > 0) ? R_F : 1.0f;
    }
    float sig1[121][6], sig_w1[121], sig_w2[121], sw1t[121], sw2t[121];
    const uint8_t* w1m = (color == 1) ? G.is_red_top : G.is_blu_lft;
    const uint8_t* w2m = (color == 1) ? G.is_red_bot : G.is_blu_rgt;
    for (int i = 0; i < N; ++i) {
        int nc = G.n1_cnt[i];
        for (int k = 0; k < nc; ++k) {
            int j = G.n1_idx[i][k];
            sig1[i][k] = (is_o[i] || is_o[j]) ? SIG_INS : (2.0f / (r_node[i] + r_node[j]));
        }
        float sw = is_o[i] ? SIG_INS : (2.0f / r_node[i]);
        sig_w1[i] = w1m[i] ? sw : 0.0f; sig_w2[i] = w2m[i] ? sw : 0.0f;
        sw1t[i] = sig_w1[i]; sw2t[i] = sig_w2[i];
    }
    float sig2[121][6], w1_br[16], w2_br[16];
    const auto& wb1 = (color == 1) ? G.rn : G.bw;
    const auto& wb2 = (color == 1) ? G.rs : G.be;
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
            sw1t[wb1[q].anc] += w1_br[q];
        }
        for (size_t q = 0; q < wb2.size(); ++q) {
            w2_br[q] = (!is_o[wb2[q].anc] && is_e[wb2[q].e1] && is_e[wb2[q].e2]) ? 16.0f : 0.0f;
            sw2t[wb2[q].anc] += w2_br[q];
        }
    }
    float diag_A[121], inv_diag[121], rhs[121];
    for (int i = 0; i < N; ++i) {
        float d = sw1t[i] + sw2t[i];
        int nc = G.n1_cnt[i];
        for (int k = 0; k < nc; ++k) d += sig1[i][k];
        if (use_2br) { int bc = G.b2_cnt[i]; for (int k = 0; k < bc; ++k) d += sig2[i][k]; }
        diag_A[i] = d; inv_diag[i] = 1.0f / std::max(d, 1e-12f); rhs[i] = sw1t[i] - sw2t[i];
    }
    auto matvec = [&](const float* x, float* y) {
        for (int i = 0; i < N; ++i) {
            float acc = diag_A[i] * x[i];
            int nc = G.n1_cnt[i];
            for (int k = 0; k < nc; ++k) acc -= sig1[i][k] * x[G.n1_idx[i][k]];
            if (use_2br) { int bc = G.b2_cnt[i]; for (int k = 0; k < bc; ++k) if (sig2[i][k] > 0.0f) acc -= sig2[i][k] * x[G.b2_list[i][k].j]; }
            y[i] = acc;
        }
    };
    float r[121], z[121], p[121], Ap[121];
    if (phi_init) { std::memcpy(phi_out, phi_init, N * 4); matvec(phi_out, Ap); for (int i = 0; i < N; ++i) r[i] = rhs[i] - Ap[i]; }
    else          { std::memset(phi_out, 0, N * 4); std::memcpy(r, rhs, N * 4); }
    double rz = 0.0;
    for (int i = 0; i < N; ++i) { z[i] = inv_diag[i] * r[i]; p[i] = z[i]; rz += static_cast<double>(r[i]) * z[i]; }
    for (int it = 0; it < n_iters; ++it) {
        if (rz <= 1e-26) break;
        matvec(p, Ap);
        double pAp = 0.0;
        for (int i = 0; i < N; ++i) pAp += static_cast<double>(p[i]) * Ap[i];
        if (pAp <= 1e-30) break;
        float alpha = static_cast<float>(rz / pAp);
        double rz_new = 0.0;
        for (int i = 0; i < N; ++i) {
            phi_out[i] += alpha * p[i]; r[i] -= alpha * Ap[i]; z[i] = inv_diag[i] * r[i];
            rz_new += static_cast<double>(r[i]) * z[i];
        }
        float beta = static_cast<float>(rz_new / rz);
        for (int i = 0; i < N; ++i) p[i] = z[i] + beta * p[i];
        rz = rz_new;
    }
    for (int i = 0; i < N; ++i) {
        float acc = 0.0f; int nc = G.n1_cnt[i];
        for (int k = 0; k < nc; ++k) { float df = phi_out[i] - phi_out[G.n1_idx[i][k]]; acc += sig1[i][k] * df * df; }
        float d1 = phi_out[i] - 1.0f, d2 = phi_out[i] + 1.0f;
        u_out[i] = 0.5f * acc + sig_w1[i] * d1 * d1 + sig_w2[i] * d2 * d2;
    }
    if (use_2br) {
        for (const auto& q : G.e2_quads) {
            if (!is_o[q.u] && !is_o[q.v] && is_e[q.c1] && is_e[q.c2]) {
                float df = phi_out[q.u] - phi_out[q.v], e4 = 4.0f * df * df;
                u_out[q.u] += e4; u_out[q.v] += e4; u_out[q.c1] += e4; u_out[q.c2] += e4;
            }
        }
        for (size_t q = 0; q < wb1.size(); ++q) if (w1_br[q] > 0.0f) { float df = phi_out[wb1[q].anc] - 1.0f, e3 = (16.0f / 3.0f) * df * df; u_out[wb1[q].anc] += e3; u_out[wb1[q].e1] += e3; u_out[wb1[q].e2] += e3; }
        for (size_t q = 0; q < wb2.size(); ++q) if (w2_br[q] > 0.0f) { float df = phi_out[wb2[q].anc] + 1.0f, e3 = (16.0f / 3.0f) * df * df; u_out[wb2[q].anc] += e3; u_out[wb2[q].e1] += e3; u_out[wb2[q].e2] += e3; }
    }
    float Et = 0.0f; for (int i = 0; i < N; ++i) Et += u_out[i]; E_out = Et;
}

static void compute_wb_v12(int L, const int8_t* b, int iters, const float (*phi_in)[121], WallBattRes& out) {
    const auto& G = get_geom_v12(L); const int N = G.N;
    float up1[121], um1[121], up2[121], um2[121], Ep1=0, Em1=0, Ep2=0, Em2=0;
    solve_wb_pcg_v12(G, b, +1, false, iters, phi_in ? phi_in[0] : nullptr, out.phi[0], up1, Ep1);
    solve_wb_pcg_v12(G, b, -1, false, iters, phi_in ? phi_in[1] : nullptr, out.phi[1], um1, Em1);
    solve_wb_pcg_v12(G, b, +1, true,  iters, phi_in ? phi_in[2] : nullptr, out.phi[2], up2, Ep2);
    solve_wb_pcg_v12(G, b, -1, true,  iters, phi_in ? phi_in[3] : nullptr, out.phi[3], um2, Em2);
    constexpr float EPS = 1e-6f;
    float ip1 = N/(Ep1+EPS), im1 = N/(Em1+EPS), ip2 = N/(Ep2+EPS), im2 = N/(Em2+EPS);
    std::memset(out.u_even, 0, sizeof(out.u_even)); std::memset(out.u_odd, 0, sizeof(out.u_odd));
    for (int i = 0; i < N; ++i) {
        float t1p = std::log1p(up1[i]*ip1), t1m = std::log1p(um1[i]*im1);
        float t2p = std::log1p(up2[i]*ip2), t2m = std::log1p(um2[i]*im2);
        out.u_even[0][i] = t1p + t1m; out.u_odd[0][i] = t1p - t1m;
        out.u_even[1][i] = t2p + t2m; out.u_odd[1][i] = t2p - t2m;
    }
    out.dlogG[0] = std::log((Ep1+EPS)/(Em1+EPS));
    out.dlogG[1] = std::log((Ep2+EPS)/(Em2+EPS));
}

// =========================================================================
// 3. True W8A8 -> INT32 AVX2 (vpmaddubsw + vpmaddwd, ZERO Saturation!) & FP32 FMA 4x16 Microkernel!
// =========================================================================
struct MatrixV12 {
    int R = 0, K = 0, K4 = 0;
    bool is_i8 = false;
    float scale = 1.0f;
    std::vector<float> f32;
    std::vector<int8_t> i8;
    std::vector<int32_t> w_pack4;   // R * (K4/4): 4 consecutive int8 weights packed into 1 int32 for 1-inst broadcast!
    std::vector<int32_t> row_bias;  // 64 * sum_k w[r, k] for exact uint8(q + 64) bias correction!

    void init_fp32(int rows, int cols, const float* src) {
        R = rows; K = cols; K4 = (cols + 3) & ~3; is_i8 = false; scale = 1.0f;
        f32.assign(src, src + static_cast<size_t>(R) * K);
    }

    void init_int8(int rows, int cols, float sc, const int8_t* src) {
        R = rows; K = cols; K4 = (cols + 3) & ~3; is_i8 = true; scale = sc;
        i8.assign(static_cast<size_t>(R) * K4, 0);
        w_pack4.assign(static_cast<size_t>(R) * (K4 / 4), 0);
        row_bias.assign(R, 0);
        for (int r = 0; r < R; ++r) {
            int32_t rsum = 0;
            for (int k = 0; k < K; ++k) {
                int8_t v = src[static_cast<size_t>(r) * K + k];
                i8[static_cast<size_t>(r) * K4 + k] = v;
                rsum += static_cast<int32_t>(v);
            }
            row_bias[r] = 64 * rsum;
            for (int kp = 0; kp < K4 / 4; ++kp) {
                uint32_t b0 = static_cast<uint8_t>(i8[static_cast<size_t>(r) * K4 + 4*kp + 0]);
                uint32_t b1 = static_cast<uint8_t>(i8[static_cast<size_t>(r) * K4 + 4*kp + 1]);
                uint32_t b2 = static_cast<uint8_t>(i8[static_cast<size_t>(r) * K4 + 4*kp + 2]);
                uint32_t b3 = static_cast<uint8_t>(i8[static_cast<size_t>(r) * K4 + 4*kp + 3]);
                w_pack4[static_cast<size_t>(r) * (K4 / 4) + kp] = static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
            }
        }
    }
};

// AVX2-vectorized packing of FP32 X[K * NP_STRIDE] -> 4-way k-interleaved uint8 X_u8[K4/4][4 * 128]
// Quantized to [-63, +63] + 64 = [1, 127] -> GUARANTEED 0.0% int16 saturation in _mm256_maddubs_epi16!
static inline float quantize_pack_u8_k4(const float* __restrict__ X, int K, int N_pad, uint8_t (*X_u8)[512]) {
    const int Kp4 = (K + 3) / 4;
#if defined(__AVX2__)
    __m256 vabs = _mm256_setzero_ps();
    const __m256 sm = _mm256_set1_ps(-0.0f);
    for (int k = 0; k < K; ++k) {
        const float* xk = X + static_cast<size_t>(k) * NP_STRIDE;
        for (int j = 0; j < N_pad; j += 8) vabs = _mm256_max_ps(vabs, _mm256_andnot_ps(sm, _mm256_load_ps(xk + j)));
    }
    alignas(32) float t8[8]; _mm256_store_ps(t8, vabs);
    float amax = std::max({t8[0], t8[1], t8[2], t8[3], t8[4], t8[5], t8[6], t8[7]});
    if (amax < 1e-12f) return 0.0f;
    const __m256 vinv = _mm256_set1_ps(63.0f / amax);
    const __m256 vmin = _mm256_set1_ps(-63.0f), vmax = _mm256_set1_ps(63.0f);
    const __m256i v64 = _mm256_set1_epi32(64);
    for (int kp = 0; kp < Kp4; ++kp) {
        int k0 = 4*kp, k1 = 4*kp+1, k2 = 4*kp+2, k3 = 4*kp+3;
        auto load_q = [&](int kk, int j) -> __m256i {
            if (kk >= K) return v64;
            __m256 fv = _mm256_min_ps(vmax, _mm256_max_ps(vmin, _mm256_mul_ps(_mm256_load_ps(X + static_cast<size_t>(kk)*NP_STRIDE + j), vinv)));
            return _mm256_add_epi32(_mm256_cvtps_epi32(fv), v64);  // 8 int32 in [1, 127]
        };
        for (int j = 0; j < N_pad; j += 8) {
            __m256i q0 = load_q(k0, j);
            __m256i q1 = _mm256_slli_epi32(load_q(k1, j), 8);
            __m256i q2 = _mm256_slli_epi32(load_q(k2, j), 16);
            __m256i q3 = _mm256_slli_epi32(load_q(k3, j), 24);
            __m256i packed = _mm256_or_si256(_mm256_or_si256(q0, q1), _mm256_or_si256(q2, q3));
            _mm256_store_si256(reinterpret_cast<__m256i*>(&X_u8[kp][4 * j]), packed);
        }
    }
    return amax / 63.0f;
#else
    float amax = 0.0f;
    for (int k = 0; k < K; ++k) for (int j = 0; j < N_pad; ++j) amax = std::max(amax, std::fabs(X[static_cast<size_t>(k)*NP_STRIDE + j]));
    if (amax < 1e-12f) return 0.0f;
    float inv = 63.0f / amax;
    for (int kp = 0; kp < Kp4; ++kp) {
        for (int j = 0; j < N_pad; ++j) {
            for (int d = 0; d < 4; ++d) {
                int kk = 4*kp + d;
                int q = (kk < K) ? std::clamp(static_cast<int>(std::lrintf(X[static_cast<size_t>(kk)*NP_STRIDE + j] * inv)), -63, 63) : 0;
                X_u8[kp][4*j + d] = static_cast<uint8_t>(q + 64);
            }
        }
    }
    return amax / 63.0f;
#endif
}

// Core 4x16 GEMM: supports BOTH FP32 FMA AND True W8A8 -> INT32 (vpmaddubsw + vpmaddwd)!
static inline void gemm_v12_4x16(
    const MatrixV12& W,
    const float* __restrict__ X_f32,
    const uint8_t (*X_u8)[512],
    float x_scale,
    int N_pad,
    float* __restrict__ Y,
    bool add_to_y,
    float sign_mul = 1.0f
) {
    const int R = W.R, K = W.K;
    if (!W.is_i8) {
#if defined(__AVX2__)
        const float* __restrict__ wf = W.f32.data();
        const __m256 vsgn = _mm256_set1_ps(sign_mul);
        int r = 0;
        for (; r + 3 < R; r += 4) {
            const float* w0 = wf + static_cast<size_t>(r+0)*K;
            const float* w1 = wf + static_cast<size_t>(r+1)*K;
            const float* w2 = wf + static_cast<size_t>(r+2)*K;
            const float* w3 = wf + static_cast<size_t>(r+3)*K;
            float* y0 = Y + static_cast<size_t>(r+0)*NP_STRIDE;
            float* y1 = Y + static_cast<size_t>(r+1)*NP_STRIDE;
            float* y2 = Y + static_cast<size_t>(r+2)*NP_STRIDE;
            float* y3 = Y + static_cast<size_t>(r+3)*NP_STRIDE;
            for (int j = 0; j < N_pad; j += 16) {
                __m256 a00=_mm256_setzero_ps(), a01=_mm256_setzero_ps(), a10=_mm256_setzero_ps(), a11=_mm256_setzero_ps();
                __m256 a20=_mm256_setzero_ps(), a21=_mm256_setzero_ps(), a30=_mm256_setzero_ps(), a31=_mm256_setzero_ps();
                const float* xk = X_f32 + j;
                for (int k = 0; k < K; ++k, xk += NP_STRIDE) {
                    __m256 x0 = _mm256_load_ps(xk), x1 = _mm256_load_ps(xk + 8);
                    __m256 v0 = _mm256_set1_ps(w0[k]), v1 = _mm256_set1_ps(w1[k]), v2 = _mm256_set1_ps(w2[k]), v3 = _mm256_set1_ps(w3[k]);
                    a00 = _mm256_fmadd_ps(v0, x0, a00); a01 = _mm256_fmadd_ps(v0, x1, a01);
                    a10 = _mm256_fmadd_ps(v1, x0, a10); a11 = _mm256_fmadd_ps(v1, x1, a11);
                    a20 = _mm256_fmadd_ps(v2, x0, a20); a21 = _mm256_fmadd_ps(v2, x1, a21);
                    a30 = _mm256_fmadd_ps(v3, x0, a30); a31 = _mm256_fmadd_ps(v3, x1, a31);
                }
                if (sign_mul != 1.0f) {
                    a00=_mm256_mul_ps(a00,vsgn); a01=_mm256_mul_ps(a01,vsgn); a10=_mm256_mul_ps(a10,vsgn); a11=_mm256_mul_ps(a11,vsgn);
                    a20=_mm256_mul_ps(a20,vsgn); a21=_mm256_mul_ps(a21,vsgn); a30=_mm256_mul_ps(a30,vsgn); a31=_mm256_mul_ps(a31,vsgn);
                }
                if (add_to_y) {
                    _mm256_store_ps(y0+j, _mm256_add_ps(_mm256_load_ps(y0+j), a00)); _mm256_store_ps(y0+j+8, _mm256_add_ps(_mm256_load_ps(y0+j+8), a01));
                    _mm256_store_ps(y1+j, _mm256_add_ps(_mm256_load_ps(y1+j), a10)); _mm256_store_ps(y1+j+8, _mm256_add_ps(_mm256_load_ps(y1+j+8), a11));
                    _mm256_store_ps(y2+j, _mm256_add_ps(_mm256_load_ps(y2+j), a20)); _mm256_store_ps(y2+j+8, _mm256_add_ps(_mm256_load_ps(y2+j+8), a21));
                    _mm256_store_ps(y3+j, _mm256_add_ps(_mm256_load_ps(y3+j), a30)); _mm256_store_ps(y3+j+8, _mm256_add_ps(_mm256_load_ps(y3+j+8), a31));
                } else {
                    _mm256_store_ps(y0+j, a00); _mm256_store_ps(y0+j+8, a01); _mm256_store_ps(y1+j, a10); _mm256_store_ps(y1+j+8, a11);
                    _mm256_store_ps(y2+j, a20); _mm256_store_ps(y2+j+8, a21); _mm256_store_ps(y3+j, a30); _mm256_store_ps(y3+j+8, a31);
                }
            }
        }
        for (; r < R; ++r) {
            const float* wr = wf + static_cast<size_t>(r)*K;
            float* yr = Y + static_cast<size_t>(r)*NP_STRIDE;
            for (int j = 0; j < N_pad; ++j) {
                float acc = 0.0f;
                for (int k = 0; k < K; ++k) acc += wr[k] * X_f32[static_cast<size_t>(k)*NP_STRIDE + j];
                if (add_to_y) yr[j] += sign_mul * acc; else yr[j] = sign_mul * acc;
            }
        }
#else
        for (int r = 0; r < R; ++r) {
            const float* wr = W.f32.data() + static_cast<size_t>(r)*K;
            float* yr = Y + static_cast<size_t>(r)*NP_STRIDE;
            for (int j = 0; j < N_pad; ++j) {
                float acc = 0.0f;
                for (int k = 0; k < K; ++k) acc += wr[k] * X_f32[static_cast<size_t>(k)*NP_STRIDE + j];
                if (add_to_y) yr[j] += sign_mul * acc; else yr[j] = sign_mul * acc;
            }
        }
#endif
    } else {
        const float comb = sign_mul * W.scale * x_scale;
        if (comb == 0.0f) {
            if (!add_to_y) for (int r = 0; r < R; ++r) std::memset(Y + static_cast<size_t>(r)*NP_STRIDE, 0, N_pad * 4);
            return;
        }
        const int Kp4 = W.K4 / 4;
#if defined(__AVX2__)
        const int32_t* __restrict__ wp = W.w_pack4.data();
        const int32_t* __restrict__ rb = W.row_bias.data();
        const __m256 vsc = _mm256_set1_ps(comb);
        const __m256i ones16 = _mm256_set1_epi16(1);
        int r = 0;
        for (; r + 3 < R; r += 4) {
            const int32_t* w0 = wp + static_cast<size_t>(r+0)*Kp4;
            const int32_t* w1 = wp + static_cast<size_t>(r+1)*Kp4;
            const int32_t* w2 = wp + static_cast<size_t>(r+2)*Kp4;
            const int32_t* w3 = wp + static_cast<size_t>(r+3)*Kp4;
            const __m256i b0 = _mm256_set1_epi32(rb[r+0]), b1 = _mm256_set1_epi32(rb[r+1]);
            const __m256i b2 = _mm256_set1_epi32(rb[r+2]), b3 = _mm256_set1_epi32(rb[r+3]);
            float* y0 = Y + static_cast<size_t>(r+0)*NP_STRIDE;
            float* y1 = Y + static_cast<size_t>(r+1)*NP_STRIDE;
            float* y2 = Y + static_cast<size_t>(r+2)*NP_STRIDE;
            float* y3 = Y + static_cast<size_t>(r+3)*NP_STRIDE;
            for (int j = 0; j < N_pad; j += 16) {
                __m256i a00=_mm256_setzero_si256(), a01=_mm256_setzero_si256(), a10=_mm256_setzero_si256(), a11=_mm256_setzero_si256();
                __m256i a20=_mm256_setzero_si256(), a21=_mm256_setzero_si256(), a30=_mm256_setzero_si256(), a31=_mm256_setzero_si256();
                for (int kp = 0; kp < Kp4; ++kp) {
                    __m256i x0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&X_u8[kp][4 * j]));
                    __m256i x1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&X_u8[kp][4 * (j + 8)]));
                    __m256i v0 = _mm256_set1_epi32(w0[kp]), v1 = _mm256_set1_epi32(w1[kp]);
                    __m256i v2 = _mm256_set1_epi32(w2[kp]), v3 = _mm256_set1_epi32(w3[kp]);
                    a00 = _mm256_add_epi32(a00, _mm256_madd_epi16(_mm256_maddubs_epi16(x0, v0), ones16));
                    a01 = _mm256_add_epi32(a01, _mm256_madd_epi16(_mm256_maddubs_epi16(x1, v0), ones16));
                    a10 = _mm256_add_epi32(a10, _mm256_madd_epi16(_mm256_maddubs_epi16(x0, v1), ones16));
                    a11 = _mm256_add_epi32(a11, _mm256_madd_epi16(_mm256_maddubs_epi16(x1, v1), ones16));
                    a20 = _mm256_add_epi32(a20, _mm256_madd_epi16(_mm256_maddubs_epi16(x0, v2), ones16));
                    a21 = _mm256_add_epi32(a21, _mm256_madd_epi16(_mm256_maddubs_epi16(x1, v2), ones16));
                    a30 = _mm256_add_epi32(a30, _mm256_madd_epi16(_mm256_maddubs_epi16(x0, v3), ones16));
                    a31 = _mm256_add_epi32(a31, _mm256_madd_epi16(_mm256_maddubs_epi16(x1, v3), ones16));
                }
                __m256 f00 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(a00, b0)), vsc);
                __m256 f01 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(a01, b0)), vsc);
                __m256 f10 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(a10, b1)), vsc);
                __m256 f11 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(a11, b1)), vsc);
                __m256 f20 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(a20, b2)), vsc);
                __m256 f21 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(a21, b2)), vsc);
                __m256 f30 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(a30, b3)), vsc);
                __m256 f31 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(a31, b3)), vsc);
                if (add_to_y) {
                    _mm256_store_ps(y0+j, _mm256_add_ps(_mm256_load_ps(y0+j), f00)); _mm256_store_ps(y0+j+8, _mm256_add_ps(_mm256_load_ps(y0+j+8), f01));
                    _mm256_store_ps(y1+j, _mm256_add_ps(_mm256_load_ps(y1+j), f10)); _mm256_store_ps(y1+j+8, _mm256_add_ps(_mm256_load_ps(y1+j+8), f11));
                    _mm256_store_ps(y2+j, _mm256_add_ps(_mm256_load_ps(y2+j), f20)); _mm256_store_ps(y2+j+8, _mm256_add_ps(_mm256_load_ps(y2+j+8), f21));
                    _mm256_store_ps(y3+j, _mm256_add_ps(_mm256_load_ps(y3+j), f30)); _mm256_store_ps(y3+j+8, _mm256_add_ps(_mm256_load_ps(y3+j+8), f31));
                } else {
                    _mm256_store_ps(y0+j, f00); _mm256_store_ps(y0+j+8, f01); _mm256_store_ps(y1+j, f10); _mm256_store_ps(y1+j+8, f11);
                    _mm256_store_ps(y2+j, f20); _mm256_store_ps(y2+j+8, f21); _mm256_store_ps(y3+j, f30); _mm256_store_ps(y3+j+8, f31);
                }
            }
        }
        for (; r < R; ++r) {
            const int8_t* wr = W.i8.data() + static_cast<size_t>(r)*W.K4;
            float* yr = Y + static_cast<size_t>(r)*NP_STRIDE;
            for (int j = 0; j < N_pad; ++j) {
                int32_t acc = -rb[r];
                for (int kp = 0; kp < Kp4; ++kp) {
                    for (int d = 0; d < 4; ++d) acc += static_cast<int32_t>(wr[4*kp+d]) * static_cast<int32_t>(X_u8[kp][4*j+d]);
                }
                float fv = static_cast<float>(acc) * comb;
                if (add_to_y) yr[j] += fv; else yr[j] = fv;
            }
        }
#else
        for (int r = 0; r < R; ++r) {
            const int8_t* wr = W.i8.data() + static_cast<size_t>(r)*W.K4;
            float* yr = Y + static_cast<size_t>(r)*NP_STRIDE;
            for (int j = 0; j < N_pad; ++j) {
                int32_t acc = -W.row_bias[r];
                for (int kp = 0; kp < Kp4; ++kp)
                    for (int d = 0; d < 4; ++d) acc += static_cast<int32_t>(wr[4*kp+d]) * static_cast<int32_t>(X_u8[kp][4*j+d]);
                float fv = static_cast<float>(acc) * comb;
                if (add_to_y) yr[j] += fv; else yr[j] = fv;
            }
        }
#endif
    }
}

// =========================================================================
// 4. V12 Model Loader & Purified Single-Stage Forward Engine
// =========================================================================
struct ModelV12 {
    bool is_i8 = false;
    int C = 0, C_priv = 0, C_pub = 0, P = 0, Ph = 0, K = 0;
    int use_wb = 0, use_live_2br = 1, use_living_glia = 0, n_sub = 4, spin_iters = 2, em_code = 0;
    float dt = 0.07f, g_edge = 1.25f, g_cor = 1.65f;
    float chi_b1 = 0.35f, chi_b2 = 0.35f, tau_b1 = 0.0f, tau_b2 = 0.0f;

    std::vector<float> init_sin, init_cos, w_all, K_anis, bx_base, bz_turn, b_wall, lam_in;
    std::vector<float> alpha0, gamma0, c_prec, c_damp;
    std::vector<float> src_c, src_d, src_e, inv_norm, ksq, w_spec, taus, tau_w, mu_opp, mu_emp;
    std::vector<float> ka_coh, ka_glia, kg_frust, kg_glia;
    float W_tot = 1.0f, W_pub = 1.0f, inv_Wp = 1.0f;

    MatrixV12 J_self, D_self, J_1r, J_2br, C_spec, C_spec_T;
    std::vector<float> eta_wb_even, eta_wb_odd;
    std::vector<float> spin_val_w, spin_pol_w, pond_val_w, pond_pol_w;

    bool load(const std::string& path) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) { std::fprintf(stderr, "ERROR: Cannot open %s\n", path.c_str()); return false; }
        auto rd_u32 = [&]() -> uint32_t { uint32_t v; ifs.read(reinterpret_cast<char*>(&v), 4); return v; };
        auto rd_f32 = [&]() -> float    { float v;    ifs.read(reinterpret_cast<char*>(&v), 4); return v; };
        uint32_t magic = rd_u32();
        if (magic != 0x56313246u && magic != 0x56313249u) {
            std::fprintf(stderr, "ERROR: Unknown V12 magic 0x%08x\n", magic); return false;
        }
        is_i8 = (magic == 0x56313249u);
        C = rd_u32(); C_priv = rd_u32(); P = rd_u32(); K = rd_u32();
        use_wb = rd_u32(); use_live_2br = rd_u32(); use_living_glia = rd_u32();
        n_sub = rd_u32(); spin_iters = rd_u32();
        dt = rd_f32(); g_edge = rd_f32(); g_cor = rd_f32();
        C_pub = C - C_priv; Ph = P / 2;

        auto rd_scal = [&](int n) -> std::vector<float> {
            std::vector<float> v(n);
            if (is_i8) { std::vector<uint16_t> h(n); ifs.read(reinterpret_cast<char*>(h.data()), n*2); for (int i=0;i<n;++i) v[i]=fp16_to_f32(h[i]); }
            else ifs.read(reinterpret_cast<char*>(v.data()), n*4);
            return v;
        };
        auto rd_raw = [&](int n, float& sc, std::vector<float>& vf, std::vector<int8_t>& vq) {
            if (is_i8) { sc = rd_f32(); vq.resize(n); ifs.read(reinterpret_cast<char*>(vq.data()), n); }
            else       { sc = 1.0f; vf.resize(n); ifs.read(reinterpret_cast<char*>(vf.data()), n*4); }
        };

        auto th = rd_scal(C);
        init_sin.resize(C); init_cos.resize(C);
        for (int c = 0; c < C; ++c) { init_sin[c] = std::sin(th[c]); init_cos[c] = std::cos(th[c]); }
        w_all = rd_scal(C);
        W_tot = 0.0f; W_pub = 0.0f;
        for (int c = 0; c < C; ++c) { W_tot += w_all[c]; if (c < C_pub) W_pub += w_all[c]; }
        inv_Wp = 1.0f / std::max(W_pub, 1e-8f);
        K_anis = rd_scal(C); bx_base = rd_scal(C); bz_turn = rd_scal(C); b_wall = rd_scal(C); lam_in = rd_scal(C);
        alpha0 = rd_scal(C); gamma0 = rd_scal(C); c_prec = rd_scal(C); c_damp = rd_scal(C);
        src_c = rd_scal(C_pub); src_d = rd_scal(C_pub); src_e = rd_scal(C_pub);
        inv_norm = rd_scal(P); ksq = rd_scal(P); w_spec = rd_scal(P);
        taus = rd_scal(P); tau_w = rd_scal(P); mu_opp = rd_scal(P); mu_emp = rd_scal(P);
        if (use_living_glia) { ka_coh = rd_scal(C); ka_glia = rd_scal(C); kg_frust = rd_scal(C); kg_glia = rd_scal(C); }
        em_code = rd_u32();
        if (em_code > 0) { chi_b1 = rd_f32(); chi_b2 = rd_f32(); tau_b1 = rd_f32(); tau_b2 = rd_f32(); }

        int n_off = C*(C-1)/2, n_sym = C*(C+1)/2;
        float sc; std::vector<float> vf; std::vector<int8_t> vq;
        auto load_stril = [&](MatrixV12& dst, bool skew) {
            rd_raw(n_off, sc, vf, vq);
            if (is_i8) {
                std::vector<int8_t> M(C*C, 0); int idx=0;
                for (int r=1;r<C;++r) for (int c=0;c<r;++c) { int8_t v=vq[idx++]; M[r*C+c]=v; M[c*C+r]=skew ? static_cast<int8_t>(-v) : v; }
                dst.init_int8(C, C, sc, M.data());
            } else {
                std::vector<float> M(C*C, 0.0f); int idx=0;
                for (int r=1;r<C;++r) for (int c=0;c<r;++c) { float v=vf[idx++]; M[r*C+c]=v; M[c*C+r]=skew ? -v : v; }
                dst.init_fp32(C, C, M.data());
            }
        };
        auto load_sym = [&](MatrixV12& dst) {
            rd_raw(n_sym, sc, vf, vq);
            if (is_i8) {
                std::vector<int8_t> M(C*C, 0); int idx=0;
                for (int r=0;r<C;++r) for (int c=0;c<=r;++c) { int8_t v=vq[idx++]; M[r*C+c]=v; M[c*C+r]=v; }
                dst.init_int8(C, C, sc, M.data());
            } else {
                std::vector<float> M(C*C, 0.0f); int idx=0;
                for (int r=0;r<C;++r) for (int c=0;c<=r;++c) { float v=vf[idx++]; M[r*C+c]=v; M[c*C+r]=v; }
                dst.init_fp32(C, C, M.data());
            }
        };
        load_stril(J_self, false); load_stril(D_self, true);
        load_sym(J_1r); load_sym(J_2br);

        rd_raw(P * C_pub, sc, vf, vq);
        if (is_i8) {
            C_spec.init_int8(P, C_pub, sc, vq.data());
            std::vector<int8_t> T(C_pub * P);
            for (int p=0;p<P;++p) for (int c=0;c<C_pub;++c) T[c*P+p] = vq[p*C_pub+c];
            C_spec_T.init_int8(C_pub, P, sc, T.data());
        } else {
            C_spec.init_fp32(P, C_pub, vf.data());
            std::vector<float> T(C_pub * P);
            for (int p=0;p<P;++p) for (int c=0;c<C_pub;++c) T[c*P+p] = vf[p*C_pub+c];
            C_spec_T.init_fp32(C_pub, P, T.data());
        }
        auto rd_vec_mat = [&](int n) -> std::vector<float> {
            rd_raw(n, sc, vf, vq);
            std::vector<float> out(n);
            for (int i=0;i<n;++i) out[i] = is_i8 ? (sc * vq[i]) : vf[i];
            return out;
        };
        if (use_wb) { eta_wb_even = rd_vec_mat(2 * C); eta_wb_odd = rd_vec_mat(2 * C); }
        spin_val_w = rd_vec_mat(C * 9);
        spin_pol_w = rd_vec_mat(C * 5);
        pond_val_w = rd_vec_mat(P * 6);
        pond_pol_w = rd_vec_mat(P * 4);
        return true;
    }
};

struct ScratchV12 {
    static constexpr int MAX_C = 48;
    static constexpr int MAX_P = 16;
    WallBattRes wb;

    alignas(32) float m[3 * MAX_C * NP_STRIDE];
    alignas(32) float m_next[3 * MAX_C * NP_STRIDE];
    alignas(32) float m_mid[3 * MAX_C * NP_STRIDE];
    alignas(32) float wm[3 * MAX_C * NP_STRIDE];
    alignas(32) float J2_wm[3 * MAX_C * NP_STRIDE];
    alignas(32) float h_ext[3 * MAX_C * NP_STRIDE];
    alignas(32) float H[3 * MAX_C * NP_STRIDE];
    alignas(32) float S_tmp[MAX_C * NP_STRIDE];
    alignas(32) float src_in[4 * MAX_C * NP_STRIDE];
    alignas(32) float F_pond[4 * MAX_C * NP_STRIDE];
    alignas(32) float wA_tmp[4 * MAX_P * NP_STRIDE];
    alignas(32) float s_pond[4 * MAX_P * NP_STRIDE];
    alignas(32) float Psi_h[4][MAX_P][POND_STRIDE];  // 3x smaller scalar pond!
    alignas(32) uint8_t X_u8[MAX_C / 4 + 2][512];     // 4-way k-interleaved uint8 for True W8A8!

    float b_1r[384], b_2br[384];
};

static inline void compact_to_h1(const float* src, int L, int S1, float* dst) {
    for (int r = 0; r < L; ++r) std::memcpy(dst + 16 + (r + 1) * S1 + 1, src + r * L, L * 4);
}

static void eval_v12_cpp(
    const ModelV12& M, int L, const int8_t* board, float turn, int pcg_iters,
    const float (*phi_in)[121], ScratchV12& sc, float& out_v, float* out_logits
) {
    const auto& G = get_geom_v12(L);
    const int N = G.N, Np = G.N_pad, S1 = G.S1, E1 = G.E1, E2 = G.E2;
    const int C = M.C, Cpub = M.C_pub, P = M.P, Ph = M.Ph;
    const size_t ax = static_cast<size_t>(C) * NP_STRIDE;
    const size_t pax = static_cast<size_t>(Cpub) * NP_STRIDE;
    const size_t p_ax = static_cast<size_t>(P) * NP_STRIDE;
    const float inv_Wp = M.inv_Wp;
    const float h_sub = M.dt / static_cast<float>(M.n_sub);

    if (M.use_wb) compute_wb_v12(L, board, pcg_iters, phi_in, sc.wb);

    alignas(32) float g_1d[NP_STRIDE] = {}, b_f[NP_STRIDE] = {}, occ_f[NP_STRIDE] = {}, emp_f[NP_STRIDE] = {};
    for (int i = 0; i < N; ++i) {
        uint8_t r = G.reg_id[i];
        g_1d[i] = (r == 0) ? 1.0f : ((r == 1) ? M.g_edge : M.g_cor);
        int bv = board[i]; b_f[i] = static_cast<float>(bv);
        occ_f[i] = (bv != 0) ? 1.0f : 0.0f; emp_f[i] = 1.0f - occ_f[i];
    }

    for (int c = 0; c < C; ++c) {
        float ss = M.init_sin[c], cs = M.init_cos[c], bx = M.bx_base[c], bzt = M.bz_turn[c]*turn, bw = M.b_wall[c], li = M.lam_in[c];
        float e0 = M.use_wb ? M.eta_wb_even[c] : 0.0f, e1 = M.use_wb ? M.eta_wb_even[C+c] : 0.0f;
        float o0 = M.use_wb ? M.eta_wb_odd[c] : 0.0f,  o1 = M.use_wb ? M.eta_wb_odd[C+c] : 0.0f;
        float* mx = sc.m + c*NP_STRIDE; float* my = sc.m + ax + c*NP_STRIDE; float* mz = sc.m + 2*ax + c*NP_STRIDE;
        float* hx = sc.h_ext + c*NP_STRIDE; float* hy = sc.h_ext + ax + c*NP_STRIDE; float* hz = sc.h_ext + 2*ax + c*NP_STRIDE;
        for (int i = 0; i < N; ++i) {
            float x = emp_f[i] + occ_f[i]*ss, z = b_f[i]*cs;
            mx[i] = x; my[i] = 0.0f; mz[i] = z;
            hx[i] = bx + li*x + (M.use_wb ? (e0*sc.wb.u_even[0][i] + e1*sc.wb.u_even[1][i]) : 0.0f);
            hy[i] = 0.0f;
            hz[i] = bzt + bw*G.wall_bias[i] + li*z + (M.use_wb ? (o0*sc.wb.u_odd[0][i] + o1*sc.wb.u_odd[1][i]) : 0.0f);
        }
        for (int i = N; i < Np; ++i) mx[i]=my[i]=mz[i]=hx[i]=hy[i]=hz[i]=0.0f;
    }

    for (int comp = 0; comp < 4; ++comp)
        for (int p = 0; p < P; ++p) std::memset(sc.Psi_h[comp][p], 0, POND_STRIDE * 4);
    if (M.em_code > 0) {
        for (int e = 0; e < E1; ++e) sc.b_1r[e] = 1.0f;
        for (int e = 0; e < E2; ++e) sc.b_2br[e] = 1.0f;
    }

    auto compute_H_at = [&](const float* m_in) {
        // Compute mass-weighted wm = w * m_in & smooth rho_emp!
        alignas(32) float rho_emp[NP_STRIDE] = {};
        for (int c = 0; c < C; ++c) {
            float wc = M.w_all[c];
            const float* mx = m_in + c*NP_STRIDE; const float* my = m_in + ax + c*NP_STRIDE; const float* mz = m_in + 2*ax + c*NP_STRIDE;
            float* wx = sc.wm + c*NP_STRIDE; float* wy = sc.wm + ax + c*NP_STRIDE; float* wz = sc.wm + 2*ax + c*NP_STRIDE;
            for (int i = 0; i < N; ++i) { wx[i]=wc*mx[i]; wy[i]=wc*my[i]; wz[i]=wc*mz[i]; }
            for (int i = N; i < Np; ++i) wx[i]=wy[i]=wz[i]=0.0f;
            if (c < Cpub) for (int i = 0; i < N; ++i) rho_emp[i] += wc * mx[i] * mx[i];
        }
        for (int i = 0; i < N; ++i) rho_emp[i] *= inv_Wp;

        // Start H = h_ext + K_anis * m_z
        for (int s = 0; s < 3; ++s) {
            for (int c = 0; c < C; ++c) {
                float* Hsc = sc.H + s*ax + c*NP_STRIDE;
                const float* he = sc.h_ext + s*ax + c*NP_STRIDE;
                if (s == 2) {
                    const float* mzc = m_in + 2*ax + c*NP_STRIDE; float ka = M.K_anis[c];
                    for (int i = 0; i < Np; ++i) Hsc[i] = he[i] + ka * mzc[i];
                } else std::memcpy(Hsc, he, Np * 4);
            }
        }

        // 1. On-site J_self, D_self & J_2br (reusing quantized wm[s] for ALL THREE!)
        for (int s = 0; s < 3; ++s) {
            const float* wms = sc.wm + s * ax;
            float xsc = M.is_i8 ? quantize_pack_u8_k4(wms, C, Np, sc.X_u8) : 1.0f;
            gemm_v12_4x16(M.J_self, wms, sc.X_u8, xsc, Np, sc.H + s*ax, true, +1.0f);
            if (s == 2)      gemm_v12_4x16(M.D_self, wms, sc.X_u8, xsc, Np, sc.H + 1*ax, true, -1.0f);
            else if (s == 1) gemm_v12_4x16(M.D_self, wms, sc.X_u8, xsc, Np, sc.H + 2*ax, true, +1.0f);
            gemm_v12_4x16(M.J_2br, wms, sc.X_u8, xsc, Np, sc.J2_wm + s*ax, false, +1.0f);
        }

        // 2. 1-ring spatial exchange (optionally weighted by b_1r)
        constexpr float INV6 = 1.0f / 6.0f;
        for (int s = 0; s < 3; ++s) {
            for (int c = 0; c < C; ++c) {
                const float* wmc = sc.wm + s*ax + c*NP_STRIDE;
                float* dst = sc.S_tmp + c*NP_STRIDE;
                for (int i = 0; i < N; ++i) {
                    float acc = 0.0f; int nc = G.n1_cnt[i];
                    if (M.em_code == 0) {
                        for (int k = 0; k < nc; ++k) { int j = G.n1_idx[i][k]; acc += g_1d[j] * wmc[j]; }
                    } else {
                        for (int k = 0; k < nc; ++k) { int j = G.n1_idx[i][k]; acc += sc.b_1r[G.n1_eid[i][k]] * g_1d[j] * wmc[j]; }
                    }
                    dst[i] = acc * INV6;
                }
                for (int i = N; i < Np; ++i) dst[i] = 0.0f;
            }
            float xsc1 = M.is_i8 ? quantize_pack_u8_k4(sc.S_tmp, C, Np, sc.X_u8) : 1.0f;
            gemm_v12_4x16(M.J_1r, sc.S_tmp, sc.X_u8, xsc1, Np, sc.H + s*ax, true);
        }

        // 3. 2-bridge endpoint exchange + Law-3 exact carrier backreaction!
        float eff_b2[384];
        for (int e = 0; e < E2; ++e) {
            const auto& q = G.e2_quads[e];
            float wv = M.use_live_2br ? (rho_emp[q.c1] * rho_emp[q.c2]) : ((board[q.c1] == 0 && board[q.c2] == 0) ? 1.0f : 0.0f);
            eff_b2[e] = ((M.em_code > 0) ? (sc.b_2br[e] * wv) : wv) * INV6;
        }
        for (int s = 0; s < 3; ++s) {
            for (int c = 0; c < C; ++c) {
                const float* j2c = sc.J2_wm + s*ax + c*NP_STRIDE;
                float* Hsc = sc.H + s*ax + c*NP_STRIDE;
                for (int i = 0; i < N; ++i) {
                    float acc = 0.0f; int bc = G.b2_cnt[i];
                    for (int k = 0; k < bc; ++k) {
                        int j = G.b2_nbr[i][k];
                        acc += eff_b2[G.b2_eid[i][k]] * g_1d[j] * j2c[j];
                    }
                    Hsc[i] += acc;
                }
            }
        }
        if (M.use_live_2br) {
            float V_vac[128] = {};
            for (int e = 0; e < E2; ++e) {
                const auto& q = G.e2_quads[e];
                float dot2 = 0.0f;
                for (int s = 0; s < 3; ++s)
                    for (int c = 0; c < C; ++c)
                        dot2 += sc.wm[s*ax + c*NP_STRIDE + q.u] * sc.J2_wm[s*ax + c*NP_STRIDE + q.v];
                float Qe = INV6 * g_1d[q.u] * g_1d[q.v] * dot2 * ((M.em_code > 0) ? sc.b_2br[e] : 1.0f);
                V_vac[q.c1] += Qe * rho_emp[q.c2];
                V_vac[q.c2] += Qe * rho_emp[q.c1];
            }
            for (int c = 0; c < Cpub; ++c) {
                const float* mxc = m_in + c*NP_STRIDE;
                float* Hxc = sc.H + c*NP_STRIDE;
                for (int i = 0; i < N; ++i) Hxc[i] += (2.0f * inv_Wp) * (V_vac[i] / g_1d[i]) * mxc[i];
            }
        }

        // 4. Scalar Cavity-Magnon Pond + Meissner Backreaction (4 scalar components, 3x smaller!)
        for (int comp = 0; comp < 4; ++comp) {
            float* wt = sc.wA_tmp + comp * p_ax;
            for (int p = 0; p < P; ++p) {
                float wp = M.w_spec[p];
                float* dst = wt + p * NP_STRIDE;
                const float* src = sc.Psi_h[comp][p];
                for (int r = 0; r < L; ++r) {
                    const float* sr = src + 16 + (r + 1) * S1 + 1;
                    float* dr = dst + r * L;
                    for (int col = 0; col < L; ++col) dr[col] = wp * sr[col];
                }
                for (int i = N; i < Np; ++i) dst[i] = 0.0f;
            }
            float xsp = M.is_i8 ? quantize_pack_u8_k4(wt, P, Np, sc.X_u8) : 1.0f;
            gemm_v12_4x16(M.C_spec_T, wt, sc.X_u8, xsp, Np, sc.F_pond + comp * pax, false);
        }

        float U_rm[128] = {}, U_rp[128] = {}, U_emp[128] = {};
        for (int p = 0; p < P; ++p) {
            float we = 0.5f * M.w_spec[p] * M.inv_norm[p];
            float wo = we * M.mu_opp[p], wem = we * M.mu_emp[p];
            for (int r = 0; r < L; ++r) {
                int hr = 16 + (r + 1) * S1 + 1;
                for (int col = 0; col < L; ++col) {
                    int i = r * L + col, hi = hr + col;
                    float Ip = sc.Psi_h[0][p][hi]*sc.Psi_h[0][p][hi] + sc.Psi_h[1][p][hi]*sc.Psi_h[1][p][hi];
                    float Im = sc.Psi_h[2][p][hi]*sc.Psi_h[2][p][hi] + sc.Psi_h[3][p][hi]*sc.Psi_h[3][p][hi];
                    U_rm[i] += wo * Ip; U_rp[i] += wo * Im; U_emp[i] += wem * (Ip + Im);
                }
            }
        }
        for (int c = 0; c < Cpub; ++c) {
            const float* mx = m_in + c*NP_STRIDE; const float* my = m_in + ax + c*NP_STRIDE; const float* mz = m_in + 2*ax + c*NP_STRIDE;
            const float* fpr = sc.F_pond + 0*pax + c*NP_STRIDE; const float* fpi = sc.F_pond + 1*pax + c*NP_STRIDE;
            const float* fmr = sc.F_pond + 2*pax + c*NP_STRIDE; const float* fmi = sc.F_pond + 3*pax + c*NP_STRIDE;
            float* Hx = sc.H + c*NP_STRIDE; float* Hy = sc.H + ax + c*NP_STRIDE; float* Hz = sc.H + 2*ax + c*NP_STRIDE;
            float s_c = M.src_c[c], s_d = M.src_d[c], s_e = M.src_e[c];
            for (int i = 0; i < N; ++i) {
                float bp = s_c + s_d * mx[i], pp = bp + s_e * mz[i], pm = bp - s_e * mz[i];
                float bet_p = mz[i]*fpr[i] + my[i]*fpi[i], bet_m = mz[i]*fmr[i] + my[i]*fmi[i];
                Hx[i] += s_d*(bet_p + bet_m) + inv_Wp*(U_rm[i]*(1.0f - mz[i]) + U_rp[i]*(1.0f + mz[i]) - 2.0f*U_emp[i])*mx[i];
                Hy[i] += pp*fpi[i] + pm*fmi[i];
                Hz[i] += pp*fpr[i] + pm*fmr[i] + s_e*(bet_p - bet_m) + 0.5f*inv_Wp*(U_rm[i] - U_rp[i])*(1.0f - mx[i]*mx[i]);
            }
        }
    };

    const int pj0 = G.h1_j0, pj1 = G.h1_j1;
    const int po0 = G.o1_h1[0], po1 = G.o1_h1[1], po2 = G.o1_h1[2], po3 = G.o1_h1[3], po4 = G.o1_h1[4], po5 = G.o1_h1[5];
    alignas(32) float g_h1[POND_STRIDE] = {};
    compact_to_h1(g_1d, L, S1, g_h1);

    // Outer loop over K ticks: STRICT 3-block operator-split descent: (1) Spin -> (2) Pond -> (3) Bonds!
    for (int k = 1; k <= M.K; ++k) {
        // --- Block 1: Spin Picard Cayley LLG ---
        const float hdt = 0.5f * M.dt;
        std::memcpy(sc.m_next, sc.m, 3 * ax * 4);
        // Precompute I_glia(i) if Living Glia enabled (Psi frozen during spin block!)
        float I_gl[128] = {};
        if (M.use_living_glia) {
            float invP = 1.0f / static_cast<float>(P);
            for (int p = 0; p < P; ++p)
                for (int r = 0; r < L; ++r) {
                    int hr = 16 + (r + 1) * S1 + 1;
                    for (int col = 0; col < L; ++col) {
                        int i = r*L + col, hi = hr + col;
                        I_gl[i] += invP * (sc.Psi_h[0][p][hi]*sc.Psi_h[0][p][hi] + sc.Psi_h[1][p][hi]*sc.Psi_h[1][p][hi]
                                         + sc.Psi_h[2][p][hi]*sc.Psi_h[2][p][hi] + sc.Psi_h[3][p][hi]*sc.Psi_h[3][p][hi]);
                    }
                }
        }
        for (int it = 0; it < M.spin_iters; ++it) {
            const float* mu = sc.m;
            if (it == 0) compute_H_at(sc.m);
            else {
                for (int c = 0; c < C; ++c) {
                    for (int i = 0; i < N; ++i) {
                        float x = 0.5f*(sc.m[c*NP_STRIDE+i] + sc.m_next[c*NP_STRIDE+i]);
                        float y = 0.5f*(sc.m[ax+c*NP_STRIDE+i] + sc.m_next[ax+c*NP_STRIDE+i]);
                        float z = 0.5f*(sc.m[2*ax+c*NP_STRIDE+i] + sc.m_next[2*ax+c*NP_STRIDE+i]);
                        float inv = 1.0f / std::sqrt(std::max(x*x+y*y+z*z, 1e-12f));
                        sc.m_mid[c*NP_STRIDE+i]=x*inv; sc.m_mid[ax+c*NP_STRIDE+i]=y*inv; sc.m_mid[2*ax+c*NP_STRIDE+i]=z*inv;
                    }
                    for (int i = N; i < Np; ++i) sc.m_mid[c*NP_STRIDE+i]=sc.m_mid[ax+c*NP_STRIDE+i]=sc.m_mid[2*ax+c*NP_STRIDE+i]=0.0f;
                }
                compute_H_at(sc.m_mid);
                mu = sc.m_mid;
            }
            float Phi_c[128] = {};
            if (M.use_living_glia) {
                float invW = 1.0f / std::max(M.W_tot, 1e-8f);
                for (int i = 0; i < N; ++i) {
                    float bx=0, by=0, bz=0;
                    for (int c = 0; c < C; ++c) { float wc = M.w_all[c]; bx += wc*mu[c*NP_STRIDE+i]; by += wc*mu[ax+c*NP_STRIDE+i]; bz += wc*mu[2*ax+c*NP_STRIDE+i]; }
                    bx*=invW; by*=invW; bz*=invW;
                    Phi_c[i] = std::clamp(bx*bx + by*by + bz*bz, 0.0f, 1.0f);
                }
            }
            const bool is_blend = (it < M.spin_iters - 1);
            for (int c = 0; c < C; ++c) {
                const float* mux=mu+c*NP_STRIDE, *muy=mu+ax+c*NP_STRIDE, *muz=mu+2*ax+c*NP_STRIDE;
                const float* m0x=sc.m+c*NP_STRIDE, *m0y=sc.m+ax+c*NP_STRIDE, *m0z=sc.m+2*ax+c*NP_STRIDE;
                const float* hx=sc.H+c*NP_STRIDE, *hy=sc.H+ax+c*NP_STRIDE, *hz=sc.H+2*ax+c*NP_STRIDE;
                float* mnx=sc.m_next+c*NP_STRIDE, *mny=sc.m_next+ax+c*NP_STRIDE, *mnz=sc.m_next+2*ax+c*NP_STRIDE;
                for (int i = 0; i < N; ++i) {
                    float cp, cd;
                    if (!M.use_living_glia) { cp = hdt * M.c_prec[c]; cd = hdt * M.c_damp[c]; }
                    else {
                        float a = M.alpha0[c] * (1.0f + M.ka_coh[c]*Phi_c[i]) / (1.0f + M.ka_glia[c]*I_gl[i]);
                        float g = std::clamp(M.gamma0[c] * (1.0f + M.kg_frust[c]*(1.0f - Phi_c[i]) + M.kg_glia[c]*(I_gl[i]/(1.0f+I_gl[i]))), -3.5f, 3.5f);
                        float den = 1.0f / (1.0f + a*a);
                        cp = hdt * g * den; cd = hdt * a * std::sqrt(g*g + 1.0f) * den;
                    }
                    float mx=mux[i], my=muy[i], mz=muz[i], hxv=hx[i], hyv=hy[i], hzv=hz[i];
                    float ux=cp*hxv+cd*(my*hzv-mz*hyv), uy=cp*hyv+cd*(mz*hxv-mx*hzv), uz=cp*hzv+cd*(mx*hyv-my*hxv);
                    float inv = 2.0f / (1.0f + ux*ux + uy*uy + uz*uz);
                    float tx=uy*m0z[i]-uz*m0y[i], ty=uz*m0x[i]-ux*m0z[i], tz=ux*m0y[i]-uy*m0x[i];
                    float nx=m0x[i]+inv*(tx+uy*tz-uz*ty), ny=m0y[i]+inv*(ty+uz*tx-ux*tz), nz=m0z[i]+inv*(tz+ux*ty-uy*tx);
                    if (is_blend) {
                        float a1=0.5f*(mnx[i]+nx), a2=0.5f*(mny[i]+ny), a3=0.5f*(mnz[i]+nz);
                        float ia = 1.0f / std::sqrt(std::max(a1*a1+a2*a2+a3*a3, 1e-12f));
                        mnx[i]=a1*ia; mny[i]=a2*ia; mnz[i]=a3*ia;
                    } else { mnx[i]=nx; mny[i]=ny; mnz[i]=nz; }
                }
                for (int i = N; i < Np; ++i) mnx[i]=mny[i]=mnz[i]=0.0f;
            }
        }
        std::memcpy(sc.m, sc.m_next, 3 * ax * 4);

        // --- Block 2: Scalar Cavity-Magnon Pond (4 L1-hot AVX2 Jacobi substeps, 3x smaller!) ---
        alignas(32) float rp[NP_STRIDE] = {}, rm[NP_STRIDE] = {}, re[NP_STRIDE] = {};
        for (int c = 0; c < Cpub; ++c) {
            float wc = M.w_all[c], s_c = M.src_c[c], s_d = M.src_d[c], s_e = M.src_e[c];
            const float* mx = sc.m + c*NP_STRIDE; const float* my = sc.m + ax + c*NP_STRIDE; const float* mz = sc.m + 2*ax + c*NP_STRIDE;
            float* s0 = sc.src_in + 0*pax + c*NP_STRIDE; float* s1 = sc.src_in + 1*pax + c*NP_STRIDE;
            float* s2 = sc.src_in + 2*pax + c*NP_STRIDE; float* s3 = sc.src_in + 3*pax + c*NP_STRIDE;
            for (int i = 0; i < N; ++i) {
                float x=mx[i], y=my[i], z=mz[i], x2=x*x, ox2=1.0f-x2;
                re[i] += wc*x2; rp[i] += 0.5f*wc*ox2*(1.0f+z); rm[i] += 0.5f*wc*ox2*(1.0f-z);
                float bp = s_c + s_d*x, pp = (bp + s_e*z)*g_1d[i]*wc, pm = (bp - s_e*z)*g_1d[i]*wc;
                s0[i]=pp*z; s1[i]=pp*y; s2[i]=pm*z; s3[i]=pm*y;
            }
            for (int i = N; i < Np; ++i) s0[i]=s1[i]=s2[i]=s3[i]=0.0f;
        }
        for (int comp = 0; comp < 4; ++comp) {
            const float* si = sc.src_in + comp * pax;
            float xss = M.is_i8 ? quantize_pack_u8_k4(si, Cpub, Np, sc.X_u8) : 1.0f;
            gemm_v12_4x16(M.C_spec, si, sc.X_u8, xss, Np, sc.s_pond + comp * p_ax, false);
        }
        alignas(32) float rp_h1[POND_STRIDE]={}, rm_h1[POND_STRIDE]={}, re_h1[POND_STRIDE]={};
        for (int i = 0; i < N; ++i) { rp[i]*=inv_Wp; rm[i]*=inv_Wp; re[i]*=inv_Wp; }
        compact_to_h1(rp, L, S1, rp_h1); compact_to_h1(rm, L, S1, rm_h1); compact_to_h1(re, L, S1, re_h1);

        alignas(32) float dp_h1[POND_STRIDE], dm_h1[POND_STRIDE], cpr[POND_STRIDE], cpi[POND_STRIDE], cmr[POND_STRIDE], cmi[POND_STRIDE];
        alignas(32) float sp0[POND_STRIDE]={}, sp1[POND_STRIDE]={}, sm0[POND_STRIDE]={}, sm1[POND_STRIDE]={};
        alignas(32) float ping[4][POND_STRIDE]={}, pong[4][POND_STRIDE]={};
        constexpr float INV6 = 1.0f / 6.0f;

        for (int p = 0; p < P; ++p) {
            float inrm = M.inv_norm[p], k2 = M.ksq[p], mo = M.mu_opp[p], me = M.mu_emp[p], td = M.taus[p], tw = M.tau_w[p];
            float eps = (p < Ph) ? -INV6 : +INV6;
            for (int j = pj0; j < pj1; ++j) {
                float gi = g_h1[j];
                float dp = inrm*(k2 + gi*(mo*rm_h1[j] + me*re_h1[j])), dm = inrm*(k2 + gi*(mo*rp_h1[j] + me*re_h1[j]));
                dp_h1[j]=dp; dm_h1[j]=dm;
                float de = inrm*G.deg_frac_h1[j];
                float ap = td + h_sub*(de+dp), idp = h_sub/(ap*ap+tw*tw);
                cpr[j]=ap*idp; cpi[j]=-tw*idp;
                float am = td + h_sub*(de+dm), idm = h_sub/(am*am+tw*tw);
                cmr[j]=am*idm; cmi[j]=-tw*idm;
            }
            compact_to_h1(sc.s_pond + 0*p_ax + p*NP_STRIDE, L, S1, sp0);
            compact_to_h1(sc.s_pond + 1*p_ax + p*NP_STRIDE, L, S1, sp1);
            compact_to_h1(sc.s_pond + 2*p_ax + p*NP_STRIDE, L, S1, sm0);
            compact_to_h1(sc.s_pond + 3*p_ax + p*NP_STRIDE, L, S1, sm1);

            float* cur[4] = { sc.Psi_h[0][p], sc.Psi_h[1][p], sc.Psi_h[2][p], sc.Psi_h[3][p] };
            float* nxt[4] = { ping[0], ping[1], ping[2], ping[3] };
            for (int sub = 0; sub < M.n_sub; ++sub) {
                if (sub == M.n_sub - 1) for (int q=0;q<4;++q) nxt[q] = sc.Psi_h[q][p];
                const float* P0=cur[0], *P1=cur[1], *P2=cur[2], *P3=cur[3];
                float* N0=nxt[0], *N1=nxt[1], *N2=nxt[2], *N3=nxt[3];
#if defined(__AVX2__)
                const __m256 vinrm = _mm256_set1_ps(inrm), veps = _mm256_set1_ps(eps);
                for (int j = pj0; j < pj1; j += 8) {
                    __m256 msk=_mm256_load_ps(G.mask_h1+j), df=_mm256_load_ps(G.deg_frac_h1+j);
                    __m256 dpv=_mm256_load_ps(dp_h1+j), dmv=_mm256_load_ps(dm_h1+j);
                    __m256 vrp=_mm256_load_ps(cpr+j), vip=_mm256_load_ps(cpi+j), vrm=_mm256_load_ps(cmr+j), vim=_mm256_load_ps(cmi+j);
                    __m256 nb0=_mm256_add_ps(_mm256_add_ps(_mm256_loadu_ps(P0+j+po0),_mm256_loadu_ps(P0+j+po1)),_mm256_add_ps(_mm256_add_ps(_mm256_loadu_ps(P0+j+po2),_mm256_loadu_ps(P0+j+po3)),_mm256_add_ps(_mm256_loadu_ps(P0+j+po4),_mm256_loadu_ps(P0+j+po5))));
                    __m256 nb1=_mm256_add_ps(_mm256_add_ps(_mm256_loadu_ps(P1+j+po0),_mm256_loadu_ps(P1+j+po1)),_mm256_add_ps(_mm256_add_ps(_mm256_loadu_ps(P1+j+po2),_mm256_loadu_ps(P1+j+po3)),_mm256_add_ps(_mm256_loadu_ps(P1+j+po4),_mm256_loadu_ps(P1+j+po5))));
                    __m256 nb2=_mm256_add_ps(_mm256_add_ps(_mm256_loadu_ps(P2+j+po0),_mm256_loadu_ps(P2+j+po1)),_mm256_add_ps(_mm256_add_ps(_mm256_loadu_ps(P2+j+po2),_mm256_loadu_ps(P2+j+po3)),_mm256_add_ps(_mm256_loadu_ps(P2+j+po4),_mm256_loadu_ps(P2+j+po5))));
                    __m256 nb3=_mm256_add_ps(_mm256_add_ps(_mm256_loadu_ps(P3+j+po0),_mm256_loadu_ps(P3+j+po1)),_mm256_add_ps(_mm256_add_ps(_mm256_loadu_ps(P3+j+po2),_mm256_loadu_ps(P3+j+po3)),_mm256_add_ps(_mm256_loadu_ps(P3+j+po4),_mm256_loadu_ps(P3+j+po5))));
                    __m256 pr=_mm256_load_ps(P0+j), pi=_mm256_load_ps(P1+j), mr=_mm256_load_ps(P2+j), mi=_mm256_load_ps(P3+j);
                    __m256 rpr=_mm256_sub_ps(_mm256_load_ps(sp0+j), _mm256_fmadd_ps(vinrm, _mm256_fmadd_ps(veps, nb0, _mm256_mul_ps(df, pr)), _mm256_mul_ps(dpv, pr)));
                    __m256 rpi=_mm256_sub_ps(_mm256_load_ps(sp1+j), _mm256_fmadd_ps(vinrm, _mm256_fmadd_ps(veps, nb1, _mm256_mul_ps(df, pi)), _mm256_mul_ps(dpv, pi)));
                    __m256 rmr=_mm256_sub_ps(_mm256_load_ps(sm0+j), _mm256_fmadd_ps(vinrm, _mm256_fmadd_ps(veps, nb2, _mm256_mul_ps(df, mr)), _mm256_mul_ps(dmv, mr)));
                    __m256 rmi=_mm256_sub_ps(_mm256_load_ps(sm1+j), _mm256_fmadd_ps(vinrm, _mm256_fmadd_ps(veps, nb3, _mm256_mul_ps(df, mi)), _mm256_mul_ps(dmv, mi)));
                    _mm256_store_ps(N0+j, _mm256_mul_ps(msk, _mm256_fnmadd_ps(vip, rpi, _mm256_fmadd_ps(vrp, rpr, pr))));
                    _mm256_store_ps(N1+j, _mm256_mul_ps(msk, _mm256_fmadd_ps(vip, rpr, _mm256_fmadd_ps(vrp, rpi, pi))));
                    _mm256_store_ps(N2+j, _mm256_mul_ps(msk, _mm256_fnmadd_ps(vim, rmi, _mm256_fmadd_ps(vrm, rmr, mr))));
                    _mm256_store_ps(N3+j, _mm256_mul_ps(msk, _mm256_fmadd_ps(vim, rmr, _mm256_fmadd_ps(vrm, rmi, mi))));
                }
#else
                for (int j = pj0; j < pj1; ++j) {
                    if (G.mask_h1[j] == 0.0f) { N0[j]=N1[j]=N2[j]=N3[j]=0.0f; continue; }
                    float nb0=P0[j+po0]+P0[j+po1]+P0[j+po2]+P0[j+po3]+P0[j+po4]+P0[j+po5];
                    float nb1=P1[j+po0]+P1[j+po1]+P1[j+po2]+P1[j+po3]+P1[j+po4]+P1[j+po5];
                    float nb2=P2[j+po0]+P2[j+po1]+P2[j+po2]+P2[j+po3]+P2[j+po4]+P2[j+po5];
                    float nb3=P3[j+po0]+P3[j+po1]+P3[j+po2]+P3[j+po3]+P3[j+po4]+P3[j+po5];
                    float df=G.deg_frac_h1[j], pr=P0[j], pi=P1[j], mr=P2[j], mi=P3[j];
                    float rpr=sp0[j]-(inrm*(df*pr+eps*nb0)+dp_h1[j]*pr), rpi=sp1[j]-(inrm*(df*pi+eps*nb1)+dp_h1[j]*pi);
                    float rmr=sm0[j]-(inrm*(df*mr+eps*nb2)+dm_h1[j]*mr), rmi=sm1[j]-(inrm*(df*mi+eps*nb3)+dm_h1[j]*mi);
                    N0[j]=pr+cpr[j]*rpr-cpi[j]*rpi; N1[j]=pi+cpr[j]*rpi+cpi[j]*rpr;
                    N2[j]=mr+cmr[j]*rmr-cmi[j]*rmi; N3[j]=mi+cmr[j]*rmi+cmi[j]*rmr;
                }
#endif
                if (sub == 0) { for (int q=0;q<4;++q) { cur[q]=ping[q]; nxt[q]=pong[q]; } }
                else          { for (int q=0;q<4;++q) std::swap(cur[q], nxt[q]); }
            }
        }

        // --- Block 3: Compartment-3 Proximal Backward-Euler Edge Bonds b_e ---
        if (M.em_code > 0) {
            for (int c = 0; c < C; ++c) {
                float wc = M.w_all[c];
                for (int s = 0; s < 3; ++s) {
                    const float* ms = sc.m + s*ax + c*NP_STRIDE; float* ws = sc.wm + s*ax + c*NP_STRIDE;
                    for (int i = 0; i < N; ++i) ws[i] = wc * ms[i];
                    for (int i = N; i < Np; ++i) ws[i] = 0.0f;
                }
            }
            // Reuse sc.H as J1_wm and sc.J2_wm as J2_wm!
            for (int s = 0; s < 3; ++s) {
                const float* wms = sc.wm + s*ax;
                float xsc = M.is_i8 ? quantize_pack_u8_k4(wms, C, Np, sc.X_u8) : 1.0f;
                gemm_v12_4x16(M.J_1r,  wms, sc.X_u8, xsc, Np, sc.H + s*ax, false);
                gemm_v12_4x16(M.J_2br, wms, sc.X_u8, xsc, Np, sc.J2_wm + s*ax, false);
            }
            float t1 = M.tau_b1, t2 = M.tau_b2, i2c1 = 0.5f/M.chi_b1, i2c2 = 0.5f/M.chi_b2;
            float inv_d1 = 1.0f/(t1 + M.dt), inv_d2 = 1.0f/(t2 + M.dt);
            for (int e = 0; e < E1; ++e) {
                const auto& ed = G.e1_edges[e];
                float dot = 0.0f;
                for (int s = 0; s < 3; ++s) for (int c = 0; c < C; ++c) dot += sc.wm[s*ax+c*NP_STRIDE+ed.u]*sc.H[s*ax+c*NP_STRIDE+ed.v];
                float u1 = (1.0f/3.0f) * g_1d[ed.u] * g_1d[ed.v] * dot;
                sc.b_1r[e] = std::clamp((t1*sc.b_1r[e] + M.dt*(1.0f + u1*i2c1)) * inv_d1, 0.0f, 1.0f);
            }
            for (int e = 0; e < E2; ++e) {
                const auto& q = G.e2_quads[e];
                float dot = 0.0f;
                for (int s = 0; s < 3; ++s) for (int c = 0; c < C; ++c) dot += sc.wm[s*ax+c*NP_STRIDE+q.u]*sc.J2_wm[s*ax+c*NP_STRIDE+q.v];
                float wv = M.use_live_2br ? (re[q.c1]*re[q.c2]) : ((board[q.c1]==0 && board[q.c2]==0)?1.0f:0.0f);
                float u2 = (1.0f/3.0f) * wv * g_1d[q.u] * g_1d[q.v] * dot;
                sc.b_2br[e] = std::clamp((t2*sc.b_2br[e] + M.dt*(1.0f + u2*i2c2)) * inv_d2, 0.0f, 1.0f);
            }
        }
    }

    // Final H for readout (zero dead intermediate calls!)
    compute_H_at(sc.m);

    // Mass-Weighted Gauss's-Law Linear Readout (14 spin weights per channel + 10 pond weights per mode!)
    float vdot = 0.0f;
    std::memset(out_logits, 0, N * 4);
    for (int c = 0; c < C; ++c) {
        float wc = M.w_all[c];
        const float* mx = sc.m + c*NP_STRIDE, *my = sc.m + ax + c*NP_STRIDE, *mz = sc.m + 2*ax + c*NP_STRIDE;
        const float* hx = sc.H + c*NP_STRIDE, *hy = sc.H + ax + c*NP_STRIDE, *hz = sc.H + 2*ax + c*NP_STRIDE;
        float vr[3][3] = {};
        const float* pw = &M.spin_pol_w[c * 5];
        float p0=turn*wc*pw[0], p1=turn*wc*pw[1], p2=wc*pw[2], p3=wc*pw[3], p4=turn*wc*pw[4];
        for (int i = 0; i < N; ++i) {
            uint8_t r = G.reg_id[i]; float rw = G.inv_reg_cnt[r] * wc;
            vr[r][0] += mz[i]*rw; vr[r][1] += my[i]*rw; vr[r][2] += hz[i]*rw;
            out_logits[i] += p0*hz[i] + p1*hy[i] + p2*(mx[i]*hx[i]+my[i]*hy[i]+mz[i]*hz[i]) + p3*mx[i] + p4*mz[i];
        }
        const float* vw = &M.spin_val_w[c * 9];
        for (int r = 0; r < 3; ++r) vdot += vr[r][0]*vw[r*3+0] + vr[r][1]*vw[r*3+1] + vr[r][2]*vw[r*3+2];
    }
    for (int p = 0; p < P; ++p) {
        float vp[3][2] = {};
        const float* pw = &M.pond_pol_w[p * 4];
        float p0=turn*pw[0], p1=turn*pw[1], p2=pw[2], p3=turn*pw[3];
        for (int row = 0; row < L; ++row) {
            int hr = 16 + (row + 1) * S1 + 1;
            for (int col = 0; col < L; ++col) {
                int i = row*L + col, hi = hr + col;
                uint8_t r = G.reg_id[i]; float rw = G.inv_reg_cnt[r];
                float pr=sc.Psi_h[0][p][hi], pi=sc.Psi_h[1][p][hi], mr=sc.Psi_h[2][p][hi], mi=sc.Psi_h[3][p][hi];
                float zre = pr + mr, zim = pi + mi, Ip = pr*pr + pi*pi, Im = mr*mr + mi*mi;
                vp[r][0] += zre*rw; vp[r][1] += zim*rw;
                out_logits[i] += p0*zre + p1*zim + p2*(Ip+Im) + p3*(Ip-Im);
            }
        }
        const float* vw = &M.pond_val_w[p * 6];
        for (int r = 0; r < 3; ++r) vdot += vp[r][0]*vw[r*2+0] + vp[r][1]*vw[r*2+1];
    }
    out_v = std::tanh(vdot);
}

static inline void eval_canon_v12(
    const ModelV12& M, int L, const int8_t* b, int8_t turn, int pcg_iters,
    const float (*par_phi)[121], ScratchV12& sc, float& out_v, float* out_lg, float (*out_phi)[121] = nullptr
) {
    if (turn == 1) {
        eval_v12_cpp(M, L, b, 1.0f, pcg_iters, par_phi, sc, out_v, out_lg);
        if (out_phi) std::memcpy(out_phi, sc.wb.phi, sizeof(sc.wb.phi));
    } else {
        int8_t bc[121]; float lgc[121];
        for (int r=0;r<L;++r) for (int c=0;c<L;++c) bc[r*L+c] = static_cast<int8_t>(-b[c*L+r]);
        float wphi[4][121]; const float (*wp)[121] = nullptr;
        if (par_phi) {
            for (int r=0;r<L;++r) for (int c=0;c<L;++c) {
                int d=r*L+c, s=c*L+r;
                wphi[0][d]=par_phi[1][s]; wphi[1][d]=par_phi[0][s]; wphi[2][d]=par_phi[3][s]; wphi[3][d]=par_phi[2][s];
            }
            wp = wphi;
        }
        eval_v12_cpp(M, L, bc, 1.0f, pcg_iters, wp, sc, out_v, lgc);
        for (int r=0;r<L;++r) for (int c=0;c<L;++c) out_lg[r*L+c] = lgc[c*L+r];
        if (out_phi) std::memcpy(out_phi, sc.wb.phi, sizeof(sc.wb.phi));
    }
}

// =========================================================================
// 5. Unified PUCT-MCTS with Strict <=5ms Equal-Clock Guard (el_us + last_eval_us > limit_us!)
// =========================================================================
template <int L>
class V12PuctEngine {
public:
    static constexpr int N = L * L;
    struct Node {
        int32_t visits; float value_sum, prior, v_self;
        int32_t first_child; int16_t num_children; int8_t move, terminal;
        bool has_phi; float phi_canon[4][121];
    };
    const ModelV12& M;
    ScratchV12 sc;
    std::vector<Node> pool;
    float c_puct = 1.25f, fpu_red = 0.25f;

    explicit V12PuctEngine(const ModelV12& m) : M(m) { pool.reserve(4096); }

    float expand(int idx, const int8_t* b, int8_t turn, const float (*par_phi)[121]) {
        float vr = 0.0f, lg[121];
        eval_canon_v12(M, L, b, turn, par_phi ? 4 : 16, par_phi, sc, vr, lg, pool[idx].phi_canon);
        pool[idx].has_phi = true;
        float wr = 0.5f * (1.0f + vr); pool[idx].v_self = wr;
        float ml = -1e30f; int leg[121], nl = 0;
        for (int i=0;i<N;++i) if (b[i]==0) { leg[nl++]=i; if (lg[i]>ml) ml=lg[i]; }
        float se=0.0f, ex[121];
        for (int k=0;k<nl;++k) { ex[k]=std::exp(lg[leg[k]]-ml); se+=ex[k]; }
        float ie = 1.0f / std::max(se, 1e-12f);
        int fc = static_cast<int>(pool.size()); pool.resize(fc + nl);
        for (int k=0;k<nl;++k) {
            Node& ch = pool[fc+k];
            ch.visits=0; ch.value_sum=0; ch.prior=ex[k]*ie; ch.v_self=0.5f;
            ch.first_child=-1; ch.num_children=0; ch.move=static_cast<int8_t>(leg[k]); ch.terminal=0; ch.has_phi=false;
        }
        pool[idx].first_child = fc; pool[idx].num_children = static_cast<int16_t>(nl);
        return wr;
    }

    int search_puct(const int8_t* b, int8_t turn, int max_sims, double time_ms, int* out_sims = nullptr, double* out_ms = nullptr) {
        hex_rave::HexUF<L> ruf; ruf.init_from_board(b);
        int fl = -1;
        for (int i=0;i<N;++i) if (b[i]==0) { if (fl<0) fl=i; auto t=ruf; if (t.play(i, turn)) { if (out_sims) *out_sims=1; if (out_ms) *out_ms=0.0; return i; } }
        if (fl < 0) return -1;
        pool.clear(); pool.emplace_back();
        pool[0].visits=0; pool[0].value_sum=0; pool[0].prior=1; pool[0].first_child=-1; pool[0].num_children=0; pool[0].move=-1; pool[0].terminal=0; pool[0].has_phi=false;

        const auto t0 = std::chrono::steady_clock::now();
        const double limit_us = time_ms * 1000.0;
        expand(0, b, turn, nullptr);
        pool[0].visits = 1; int sims = 1;
        double last_eval_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();

        auto do_one = [&]() {
            auto ts = std::chrono::steady_clock::now();
            hex_rave::HexUF<L> uf = ruf;
            int path[N+2]; int8_t mover[N+2]; int depth=0, cur=0; int8_t ct=turn;
            path[0]=0; mover[0]=static_cast<int8_t>(-turn);
            while (pool[cur].first_child >= 0 && pool[cur].terminal == 0) {
                const Node& par = pool[cur]; int fc=par.first_child, nc=par.num_children;
                float vm=0.0f; for (int i=0;i<nc;++i) if (pool[fc+i].visits>0) vm+=pool[fc+i].prior;
                float qf = par.v_self - fpu_red * std::sqrt(vm), sn = std::sqrt(static_cast<float>(par.visits));
                int bc = fc; float bs = -1e30f;
                for (int i=0;i<nc;++i) {
                    const Node& ch = pool[fc+i];
                    float q = (ch.visits>0) ? (ch.value_sum/ch.visits) : qf;
                    float u = c_puct * ch.prior * sn / (1.0f + ch.visits);
                    if (q+u > bs) { bs=q+u; bc=fc+i; }
                }
                int mv = pool[bc].move;
                if (uf.play(mv, ct)) pool[bc].terminal = ct;
                ++depth; path[depth]=bc; mover[depth]=ct; cur=bc; ct=static_cast<int8_t>(-ct);
            }
            float lwr;
            if (pool[cur].terminal != 0) lwr = (pool[cur].terminal == ct) ? 1.0f : 0.0f;
            else {
                const float (*pp)[121] = (depth>0 && pool[path[depth-1]].has_phi) ? pool[path[depth-1]].phi_canon : nullptr;
                lwr = expand(cur, uf.board, ct, pp);
            }
            for (int d=depth; d>=0; --d) {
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
                // STRICT Wave-3 Equal-Clock Guard: stop BEFORE exceeding limit_us!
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
        for (int i=0;i<nc;++i) {
            const Node& ch = pool[fc+i];
            if (ch.visits > bv || (ch.visits == bv && ch.prior > bp)) { bv=ch.visits; bp=ch.prior; bm=ch.move; }
        }
        return bm;
    }
};

static std::pair<double, double> wilson95(int w, int n) {
    if (n <= 0) return {0.0, 1.0};
    double p = static_cast<double>(w)/n, z = 1.959963984540054;
    double d = 1.0 + z*z/n, c = (p + z*z/(2.0*n))/d, h = (z*std::sqrt(p*(1.0-p)/n + z*z/(4.0*n*n)))/d;
    return {std::max(0.0, c-h), std::min(1.0, c+h)};
}

static int cmd_parity(const std::string& bp, const std::string& rp) {
    ModelV12 M; if (!M.load(bp)) return 1;
    std::ifstream ifs(rp, std::ios::binary); if (!ifs) return 1;
    uint32_t B, L; ifs.read(reinterpret_cast<char*>(&B), 4); ifs.read(reinterpret_cast<char*>(&L), 4);
    int N = L * L;
    std::vector<int8_t> bs(B*N); std::vector<float> vr(B), lr(B*N);
    ifs.read(reinterpret_cast<char*>(bs.data()), B*N); ifs.read(reinterpret_cast<char*>(vr.data()), B*4); ifs.read(reinterpret_cast<char*>(lr.data()), B*N*4);
    auto sc = std::make_unique<ScratchV12>();
    float mvd=0, mld=0; int t1=0;
    for (uint32_t b=0; b<B; ++b) {
        float v=0, lg[121];
        eval_v12_cpp(M, L, &bs[b*N], 1.0f, 16, nullptr, *sc, v, lg);
        mvd = std::max(mvd, std::fabs(v - vr[b]));
        int bc=-1, br=-1; float sc_c=-1e30f, sc_r=-1e30f;
        for (int i=0;i<N;++i) {
            mld = std::max(mld, std::fabs(lg[i] - lr[b*N+i]));
            if (bs[b*N+i]==0) { if (lg[i]>sc_c){sc_c=lg[i];bc=i;} if (lr[b*N+i]>sc_r){sc_r=lr[b*N+i];br=i;} }
        }
        if (bc == br) t1++;
    }
    std::printf("{\"model\":\"%s\",\"is_i8\":%s,\"B\":%u,\"L\":%u,\"max_v_diff\":%.6e,\"max_logit_diff\":%.6e,\"top1_agree\":%d}\n",
                bp.c_str(), M.is_i8?"true":"false", B, L, mvd, mld, t1);
    return 0;
}

static int cmd_bench(const std::string& bp, int L, int ne, int wp) {
    ModelV12 M; if (!M.load(bp)) return 1;
    int N = L * L; hex_rave::FastRng rng(20261225ULL);
    std::vector<std::array<int8_t, 121>> bs(64);
    for (int i=0;i<64;++i) { bs[i].fill(0); int8_t t=1; for (int p=0;p<16;++p) { int mv; do { mv=rng.uniform(N); } while (bs[i][mv]!=0); bs[i][mv]=t; t=static_cast<int8_t>(-t); } }
    auto sc = std::make_unique<ScratchV12>();
    float v=0, lg[121], wphi[4][121];
    eval_v12_cpp(M, L, bs[0].data(), 1.0f, 16, nullptr, *sc, v, lg);
    std::memcpy(wphi, sc->wb.phi, sizeof(wphi));
    for (int i=0;i<32;++i) eval_v12_cpp(M, L, bs[i&63].data(), 1.0f, wp?4:16, wp?wphi:nullptr, *sc, v, lg);

    auto t0 = std::chrono::steady_clock::now(); double sink=0;
    for (int i=0;i<ne;++i) { eval_v12_cpp(M, L, bs[i&63].data(), 1.0f, wp?4:16, wp?wphi:nullptr, *sc, v, lg); sink += v; }
    double s1 = std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();

    int nt = 8;
#ifdef _OPENMP
    nt = std::min(8, omp_get_max_threads());
#endif
    int me = ne * nt;
    auto t1 = std::chrono::steady_clock::now();
#ifdef _OPENMP
#pragma omp parallel num_threads(nt) reduction(+:sink)
#endif
    {
        auto tsc = std::make_unique<ScratchV12>(); float tv=0, tlg[121];
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (int i=0;i<me;++i) { eval_v12_cpp(M, L, bs[i&63].data(), 1.0f, wp?4:16, wp?wphi:nullptr, *tsc, tv, tlg); sink += tv; }
    }
    double sm = std::chrono::duration<double>(std::chrono::steady_clock::now()-t1).count();
    std::printf("{\"model\":\"%s\",\"is_i8\":%s,\"L\":%d,\"warm_pcg\":%d,\"boards_per_sec_1t\":%.1f,\"us_per_board_1t\":%.1f,\"threads\":%d,\"boards_per_sec_mt\":%.1f,\"sink\":%.2f}\n",
                bp.c_str(), M.is_i8?"true":"false", L, wp, ne/s1, s1*1e6/ne, nt, me/sm, sink);
    return 0;
}

template <int L>
static int cmd_match_rave(const ModelV12& M, const std::string& bp, bool sb, double ms, int ng, int nt) {
    constexpr int N = L * L; int np = ng / 2, tot = np * 2;
    std::vector<std::array<int8_t, N>> op(np);
    hex_rave::FastRng rng(20261288ULL + L*17);
    for (int i=0;i<np;++i) { op[i].fill(0); int m1=rng.uniform(N), m2; do{m2=rng.uniform(N);}while(m2==m1); op[i][m1]=1; op[i][m2]=-1; }
    int wins = 0; long long hsims=0, hmv=0, osims=0, omv=0; double hms_sum=0.0, hms_max=0.0;
    auto t0 = std::chrono::steady_clock::now();
#ifdef _OPENMP
#pragma omp parallel num_threads(nt) reduction(+:wins,hsims,hmv,osims,omv,hms_sum) reduction(max:hms_max)
#endif
    {
        auto puct = std::make_unique<V12PuctEngine<L>>(M);
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
        for (int g=0; g<tot; ++g) {
            int pid=g/2; int8_t hc=(g%2==0)?1:-1;
            hex_rave::HexRaveEngine<L> rave(80000ULL + g*19 + (sb?1:0));
            hex_rave::HexUF<L> uf; uf.init_from_board(op[pid].data());
            int8_t turn=1; int w=0;
            while ((w=uf.winner()) == 0) {
                int mv=-1;
                if (turn == hc) {
                    int sd=1; double u_ms=0.0;
                    mv = puct->search_puct(uf.board, turn, 0, ms, &sd, &u_ms);
                    hsims+=sd; hmv+=1; hms_sum+=u_ms; hms_max=std::max(hms_max, u_ms);
                } else {
                    auto sr = rave.search(uf.board, turn, 0, ms, sb);
                    mv = sr.best_move; osims+=sr.sims_done; omv+=1;
                }
                if (mv < 0) break;
                uf.play(mv, turn); turn=static_cast<int8_t>(-turn);
            }
            if (w == hc) wins += 1;
        }
    }
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();
    auto ci = wilson95(wins, tot);
    std::printf("{\"hero\":\"%s\",\"opp\":\"%s\",\"L\":%d,\"ms\":%.1f,\"W\":%d,\"L_cnt\":%d,\"games\":%d,\"win_rate\":%.4f,\"ci95\":[%.4f,%.4f],\"avg_hero_sims\":%.1f,\"avg_opp_sims\":%.1f,\"avg_hero_ms\":%.2f,\"max_hero_ms\":%.2f,\"sec\":%.1f}\n",
                bp.c_str(), sb?"SaveBridge-RAVE":"Vanilla-RAVE", L, ms, wins, tot-wins, tot, static_cast<double>(wins)/tot,
                ci.first, ci.second, static_cast<double>(hsims)/std::max(1LL,hmv), static_cast<double>(osims)/std::max(1LL,omv),
                hms_sum/std::max(1LL,hmv), hms_max, sec);
    return 0;
}

}  // namespace hex_v12

int main(int argc, char** argv) {
    if (argc < 2) return 1;
    std::string cmd = argv[1];
    if (cmd == "parity" && argc >= 4) return hex_v12::cmd_parity(argv[2], argv[3]);
    if (cmd == "bench" && argc >= 3) {
        int L = (argc>3)?std::atoi(argv[3]):9, ne=(argc>4)?std::atoi(argv[4]):1000, wp=(argc>5)?std::atoi(argv[5]):1;
        return hex_v12::cmd_bench(argv[2], L, ne, wp);
    }
    if (cmd == "match_rave" && argc >= 7) {
        hex_v12::ModelV12 M; if (!M.load(argv[2])) return 1;
        bool sb = (std::string(argv[3]) == "savebridge");
        double ms = std::atof(argv[4]); int ng = std::atoi(argv[5]);
        int L = (argc>6)?std::atoi(argv[6]):9, nt = (argc>7)?std::atoi(argv[7]):8;
        if (L == 9) return hex_v12::cmd_match_rave<9>(M, argv[2], sb, ms, ng, nt);
        if (L == 11) return hex_v12::cmd_match_rave<11>(M, argv[2], sb, ms, ng, nt);
    }
    return 1;
}
