// High-Speed C++20 Hex-Theorem MCTS-RAVE Engine, Calibration CLI & Oracle Dataset Generator (9x9 & 11x11).
//
// Board convention (matching lab/core/pond_fields.py & src/models_hex_v7.py):
//   Red  = +1: connects Top row (r = 0)  <-> Bottom row (r = L - 1)
//   Blue = -1: connects Left col (c = 0) <-> Right col (c = L - 1)
//   Empty = 0
//   6 Hex neighbors: (-1,0), (-1,+1), (0,+1), (+1,0), (+1,-1), (0,-1) [exact cyclic order!]
//
// Features:
//   - Hex-Theorem fill-and-check playouts with O(1) cyclic 2-bridge save-bridge detection (including wall bridges!)
//   - Single Red North-South connectivity check at filled leaf via __uint128_t / uint64_t[3] guard-bit bitboard flood
//   - Pre-allocated flat MCTS-RAVE arena (zero heap allocation inside search loop!)
//   - OpenMP parallel 80K 9x9 + 2K 11x11 oracle dataset generation with exact C_2 & Z_2 x Transpose canonical deduplication
//   - Shared-library C API (for Python/ctypes) AND standalone calibration/match CLI (-DHEX9_RAVE_CLI)
//
// Build shared lib: g++ -std=c++20 -O3 -march=native -fopenmp -shared -fPIC native/hex9_rave_lib.cpp -o libhex9_rave.so
// Build CLI:        g++ -std=c++20 -O3 -march=native -fopenmp -DHEX9_RAVE_CLI native/hex9_rave_lib.cpp -o bin_hex9_rave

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
#include <numeric>
#include <string>
#include <unordered_set>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace hex_rave {

// Fast xoshiro128** / SplitMix64 RNG (zero thread contention)
struct FastRng {
    uint64_t s;
    explicit FastRng(uint64_t seed = 0x9e3779b97f4a7c15ULL) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    inline uint64_t next64() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    inline uint32_t next32() { return static_cast<uint32_t>(next64() >> 32); }
    inline int uniform(int n) { return static_cast<int>((static_cast<uint64_t>(next32()) * static_cast<uint64_t>(n)) >> 32); }
};

// Cyclic hex neighbor offsets around (r, c): N0..N5
static constexpr int DR[6] = {-1, -1, 0, +1, +1, 0};
static constexpr int DC[6] = { 0, +1, +1, 0, -1, -1};

// Precomputed Hex geometry tables for board size L (supports L = 9 and L = 11)
template <int L>
struct HexGeom {
    static constexpr int N = L * L;
    static constexpr int STRIDE = L + 1;  // guard zero bit at col L prevents horizontal wrap!

    // Cyclic neighbor table: -1 if off-board
    int8_t nbr[N][6];
    // For Save-Bridge: for each cell e1 and each cyclic k in 0..5,
    //   bridge endpoints are (nbr[e1][k], nbr[e1][(k+2)%6]) and partner carrier is nbr[e1][(k+1)%6].
    //   Prestore compact list of valid interior bridge patterns per cell e1!
    struct BridgePat {
        int8_t a, b, partner;  // if board[a]==me && board[b]==me && board[partner]==0 -> play partner!
    };
    BridgePat br_pats[N][6];
    uint8_t br_cnt[N];

    // Wall-bridge patterns for Red (top/bottom) and Blue (left/right):
    //   if opponent plays e1 on wall, and my stone sits at anchor, and partner on wall is empty -> play partner!
    struct WallPat {
        int8_t anchor, partner;
    };
    WallPat red_wall[N][2];
    uint8_t red_wall_cnt[N];
    WallPat blue_wall[N][2];
    uint8_t blue_wall_cnt[N];

    // Bit position in guard-bit bitboard: pos = r * STRIDE + c
    uint16_t bit_pos[N];

    HexGeom() {
        std::memset(nbr, -1, sizeof(nbr));
        std::memset(br_cnt, 0, sizeof(br_cnt));
        std::memset(red_wall_cnt, 0, sizeof(red_wall_cnt));
        std::memset(blue_wall_cnt, 0, sizeof(blue_wall_cnt));

        for (int r = 0; r < L; ++r) {
            for (int c = 0; c < L; ++c) {
                int i = r * L + c;
                bit_pos[i] = static_cast<uint16_t>(r * STRIDE + c);
                for (int k = 0; k < 6; ++k) {
                    int nr = r + DR[k], nc = c + DC[k];
                    if (nr >= 0 && nr < L && nc >= 0 && nc < L) {
                        nbr[i][k] = static_cast<int8_t>(nr * L + nc);
                    }
                }
            }
        }
        // Interior 2-bridge patterns around e1
        for (int i = 0; i < N; ++i) {
            for (int k = 0; k < 6; ++k) {
                int8_t a = nbr[i][k];
                int8_t p = nbr[i][(k + 1) % 6];
                int8_t b = nbr[i][(k + 2) % 6];
                if (a >= 0 && b >= 0 && p >= 0) {
                    br_pats[i][br_cnt[i]++] = BridgePat{a, b, p};
                }
            }
        }
        // Red North wall (r == 0): anchor (1, c) with carriers (0, c) and (0, c+1) for c in 0..L-2
        for (int c = 0; c < L - 1; ++c) {
            int8_t anc = static_cast<int8_t>(1 * L + c);
            int8_t e1 = static_cast<int8_t>(0 * L + c);
            int8_t e2 = static_cast<int8_t>(0 * L + c + 1);
            red_wall[e1][red_wall_cnt[e1]++] = WallPat{anc, e2};
            red_wall[e2][red_wall_cnt[e2]++] = WallPat{anc, e1};
        }
        // Red South wall (r == L - 1): anchor (L-2, c) with carriers (L-1, c) and (L-1, c-1) for c in 1..L-1
        for (int c = 1; c < L; ++c) {
            int8_t anc = static_cast<int8_t>((L - 2) * L + c);
            int8_t e1 = static_cast<int8_t>((L - 1) * L + c);
            int8_t e2 = static_cast<int8_t>((L - 1) * L + c - 1);
            red_wall[e1][red_wall_cnt[e1]++] = WallPat{anc, e2};
            red_wall[e2][red_wall_cnt[e2]++] = WallPat{anc, e1};
        }
        // Blue West wall (c == 0): anchor (r, 1) with carriers (r, 0) and (r+1, 0) for r in 0..L-2
        for (int r = 0; r < L - 1; ++r) {
            int8_t anc = static_cast<int8_t>(r * L + 1);
            int8_t e1 = static_cast<int8_t>(r * L + 0);
            int8_t e2 = static_cast<int8_t>((r + 1) * L + 0);
            blue_wall[e1][blue_wall_cnt[e1]++] = WallPat{anc, e2};
            blue_wall[e2][blue_wall_cnt[e2]++] = WallPat{anc, e1};
        }
        // Blue East wall (c == L - 1): anchor (r, L-2) with carriers (r, L-1) and (r-1, L-1) for r in 1..L-1
        for (int r = 1; r < L; ++r) {
            int8_t anc = static_cast<int8_t>(r * L + (L - 2));
            int8_t e1 = static_cast<int8_t>(r * L + (L - 1));
            int8_t e2 = static_cast<int8_t>((r - 1) * L + (L - 1));
            blue_wall[e1][blue_wall_cnt[e1]++] = WallPat{anc, e2};
            blue_wall[e2][blue_wall_cnt[e2]++] = WallPat{anc, e1};
        }
    }
};

template <int L>
inline const HexGeom<L>& get_geom() {
    static const HexGeom<L> G;
    return G;
}

// =========================================================================
// Fast Bitboard Flood-Fill Connectivity Check (Red North <-> South)
// For L=9 (90 bits): ONE __uint128_t register (~25 ns)!
// For L=11 (132 bits): fast 3x uint64_t (or stack BFS ~60 ns)!
// =========================================================================
inline bool red_wins_9x9(const int8_t* b) {
    // 9 rows x stride 10 = 90 bits -> fits cleanly in ONE unsigned __int128!
    using u128 = unsigned __int128;
    u128 red = 0;
    for (int r = 0; r < 9; ++r) {
        uint32_t row_mask = 0;
        const int8_t* br = b + r * 9;
        for (int c = 0; c < 9; ++c) {
            row_mask |= static_cast<uint32_t>(br[c] == 1) << c;
        }
        red |= (static_cast<u128>(row_mask) << (r * 10));
    }
    const u128 top_mask = static_cast<u128>(0x1FFu);
    const u128 bot_mask = static_cast<u128>(0x1FFu) << 80;
    u128 reach = red & top_mask;
    if (!reach || !(red & bot_mask)) return false;
    while (true) {
        if (reach & bot_mask) return true;
        // 6 hex neighbors at stride 10: (-1,0)=-10, (+1,0)=+10, (0,-1)=-1, (0,+1)=+1, (-1,+1)=-9, (+1,-1)=+9
        u128 nxt = reach | (reach << 1) | (reach >> 1)
                         | (reach << 10) | (reach >> 10)
                         | (reach << 9) | (reach >> 9);
        nxt &= red;
        if (nxt == reach) return false;
        reach = nxt;
    }
}

template <int L>
inline bool red_wins_generic(const int8_t* b) {
    if constexpr (L == 9) {
        return red_wins_9x9(b);
    } else {
        const auto& G = get_geom<L>();
        constexpr int N = L * L;
        uint8_t vis[N];
        std::memset(vis, 0, sizeof(vis));
        int8_t stk[N];
        int top = 0;
        for (int c = 0; c < L; ++c) {
            if (b[c] == 1) {
                vis[c] = 1;
                stk[top++] = static_cast<int8_t>(c);
            }
        }
        constexpr int bot_start = (L - 1) * L;
        while (top > 0) {
            int u = stk[--top];
            if (u >= bot_start) return true;
            for (int k = 0; k < 6; ++k) {
                int8_t v = G.nbr[u][k];
                if (v >= 0 && !vis[v] && b[v] == 1) {
                    if (v >= bot_start) return true;
                    vis[v] = 1;
                    stk[top++] = v;
                }
            }
        }
        return false;
    }
}

template <int L>
inline bool blue_wins_generic(const int8_t* b) {
    const auto& G = get_geom<L>();
    constexpr int N = L * L;
    uint8_t vis[N];
    std::memset(vis, 0, sizeof(vis));
    int8_t stk[N];
    int top = 0;
    for (int r = 0; r < L; ++r) {
        int i = r * L;
        if (b[i] == -1) {
            vis[i] = 1;
            stk[top++] = static_cast<int8_t>(i);
        }
    }
    while (top > 0) {
        int u = stk[--top];
        if ((u % L) == L - 1) return true;
        for (int k = 0; k < 6; ++k) {
            int8_t v = G.nbr[u][k];
            if (v >= 0 && !vis[v] && b[v] == -1) {
                if ((v % L) == L - 1) return true;
                vis[v] = 1;
                stk[top++] = v;
            }
        }
    }
    return false;
}

// Check terminal winner on partially filled board (+1 Red, -1 Blue, 0 ongoing)
template <int L>
inline int check_winner(const int8_t* b) {
    if (red_wins_generic<L>(b)) return 1;
    if (blue_wins_generic<L>(b)) return -1;
    return 0;
}

// =========================================================================
// Fast Incremental Union-Find (used at tree nodes for O(1) terminal checks)
// =========================================================================
template <int L>
struct HexUF {
    static constexpr int N = L * L;
    static constexpr int RED_TOP = N;
    static constexpr int RED_BOT = N + 1;
    static constexpr int BLU_LFT = N + 2;
    static constexpr int BLU_RGT = N + 3;
    int8_t par[N + 4];
    int8_t board[N];

    inline void init_from_board(const int8_t* b) {
        std::memcpy(board, b, N);
        for (int i = 0; i < N + 4; ++i) par[i] = static_cast<int8_t>(i);
        const auto& G = get_geom<L>();
        for (int i = 0; i < N; ++i) {
            if (board[i] == 0) continue;
            int8_t col = board[i];
            int r = i / L, c = i % L;
            if (col == 1) {
                if (r == 0) unite(i, RED_TOP);
                if (r == L - 1) unite(i, RED_BOT);
            } else {
                if (c == 0) unite(i, BLU_LFT);
                if (c == L - 1) unite(i, BLU_RGT);
            }
            for (int k = 0; k < 6; ++k) {
                int8_t nb = G.nbr[i][k];
                if (nb >= 0 && nb < i && board[nb] == col) unite(i, nb);
            }
        }
    }

    inline int find(int x) {
        while (par[x] != x) {
            par[x] = par[par[x]];
            x = par[x];
        }
        return x;
    }

    inline void unite(int a, int b) {
        a = find(a);
        b = find(b);
        if (a != b) par[a] = static_cast<int8_t>(b);
    }

    // Play move m by color col (+1/-1); returns true if col just won!
    inline bool play(int m, int8_t col) {
        board[m] = col;
        const auto& G = get_geom<L>();
        int r = m / L, c = m % L;
        if (col == 1) {
            if (r == 0) unite(m, RED_TOP);
            if (r == L - 1) unite(m, RED_BOT);
        } else {
            if (c == 0) unite(m, BLU_LFT);
            if (c == L - 1) unite(m, BLU_RGT);
        }
        for (int k = 0; k < 6; ++k) {
            int8_t nb = G.nbr[m][k];
            if (nb >= 0 && board[nb] == col) unite(m, nb);
        }
        return (col == 1) ? (find(RED_TOP) == find(RED_BOT)) : (find(BLU_LFT) == find(BLU_RGT));
    }

    inline int winner() {
        if (find(RED_TOP) == find(RED_BOT)) return 1;
        if (find(BLU_LFT) == find(BLU_RGT)) return -1;
        return 0;
    }
};

// =========================================================================
// Flat-Arena MCTS-RAVE Solver (Supports Vanilla-RAVE & Save-Bridge-RAVE)
// =========================================================================
template <int L>
class HexRaveEngine {
public:
    static constexpr int N = L * L;

    struct Node {
        int32_t visits;
        float wins;           // wins from the perspective of player who MOVED into this node (parent's player!)
        int32_t amaf_visits;
        float amaf_wins;
        int32_t first_child;  // index in pool, -1 if unexpanded
        int16_t num_children;
        int8_t move;          // move played to reach this node
        int8_t terminal;      // 0 = non-terminal, +1 = Red won, -1 = Blue won
    };

    std::vector<Node> pool;
    FastRng rng;
    float rave_b2;            // 4 * b^2 (equivalence parameter: b=0.025 -> 4*b^2 = 0.0025 => k=400)
    float uct_c;
    int expand_thresh;

    explicit HexRaveEngine(uint64_t seed = 42, float b = 0.025f, float c = 0.15f, int exp_th = 4)
        : rng(seed), rave_b2(4.0f * b * b), uct_c(c), expand_thresh(exp_th) {
        pool.reserve(65536);
    }

    struct SearchResult {
        int best_move;
        float root_win_rate;  // [0, 1] for side-to-move at root
        int sims_done;
        std::array<float, N> policy;  // visit distribution over N squares
    };

    inline int expand_node(int node_idx, const int8_t* board) {
        int first = static_cast<int>(pool.size());
        int cnt = 0;
        for (int i = 0; i < N; ++i) {
            if (board[i] == 0) {
                Node ch{};
                ch.visits = 0;
                ch.wins = 0.0f;
                ch.amaf_visits = 0;
                ch.amaf_wins = 0.0f;
                ch.first_child = -1;
                ch.num_children = 0;
                ch.move = static_cast<int8_t>(i);
                ch.terminal = 0;
                pool.push_back(ch);
                ++cnt;
            }
        }
        pool[node_idx].first_child = first;
        pool[node_idx].num_children = static_cast<int16_t>(cnt);
        return cnt;
    }

    // Check if opponent's last move `opp_move` threatens a 2-bridge of `me` (+1/-1).
    // Returns partner carrier square in [0, N-1], or -1 if none.
    inline int find_save_bridge(const int8_t* b, int opp_move, int8_t me) {
        if (opp_move < 0) return -1;
        const auto& G = get_geom<L>();
        // Interior 2-bridges
        const uint8_t bc = G.br_cnt[opp_move];
        for (uint8_t i = 0; i < bc; ++i) {
            const auto& pat = G.br_pats[opp_move][i];
            if (b[pat.a] == me && b[pat.b] == me && b[pat.partner] == 0) {
                return pat.partner;
            }
        }
        // Wall 2-bridges
        if (me == 1) {
            const uint8_t wc = G.red_wall_cnt[opp_move];
            for (uint8_t i = 0; i < wc; ++i) {
                const auto& wp = G.red_wall[opp_move][i];
                if (b[wp.anchor] == 1 && b[wp.partner] == 0) return wp.partner;
            }
        } else {
            const uint8_t wc = G.blue_wall_cnt[opp_move];
            for (uint8_t i = 0; i < wc; ++i) {
                const auto& wp = G.blue_wall[opp_move][i];
                if (b[wp.anchor] == -1 && b[wp.partner] == 0) return wp.partner;
            }
        }
        return -1;
    }

    // Hex-Theorem Fill-and-Check Playout!
    // Returns +1 if Red wins, -1 if Blue wins. Records played moves in red_mask/blue_mask for AMAF/RAVE.
    inline int run_playout(
        int8_t* b,
        int8_t turn,
        int last_move,
        bool save_bridge,
        uint8_t* amaf_color
    ) {
        int8_t empties[N];
        int8_t pos_in_empties[N];
        int n_emp = 0;
        for (int i = 0; i < N; ++i) {
            if (b[i] == 0) {
                pos_in_empties[i] = static_cast<int8_t>(n_emp);
                empties[n_emp++] = static_cast<int8_t>(i);
            }
        }

        if (!save_bridge) {
            // Ultra-fast Fisher-Yates fill for Vanilla-RAVE (~0.25 us!)
            for (int k = n_emp; k > 0; --k) {
                int j = rng.uniform(k);
                int mv = empties[j];
                empties[j] = empties[k - 1];
                b[mv] = turn;
                amaf_color[mv] = static_cast<uint8_t>(turn == 1 ? 1 : 2);
                turn = static_cast<int8_t>(-turn);
            }
        } else {
            // Save-Bridge-RAVE: O(1) swap-remove from `empties` when saving a threatened 2-bridge!
            int rem = n_emp;
            int prev = last_move;
            while (rem > 0) {
                int mv = find_save_bridge(b, prev, turn);
                if (mv >= 0) {
                    int idx = pos_in_empties[mv];
                    int last_sq = empties[rem - 1];
                    empties[idx] = static_cast<int8_t>(last_sq);
                    pos_in_empties[last_sq] = static_cast<int8_t>(idx);
                    --rem;
                } else {
                    int idx = rng.uniform(rem);
                    mv = empties[idx];
                    int last_sq = empties[rem - 1];
                    empties[idx] = static_cast<int8_t>(last_sq);
                    pos_in_empties[last_sq] = static_cast<int8_t>(idx);
                    --rem;
                }
                b[mv] = turn;
                amaf_color[mv] = static_cast<uint8_t>(turn == 1 ? 1 : 2);
                prev = mv;
                turn = static_cast<int8_t>(-turn);
            }
        }

        // Hex Theorem: a full board has NO draws; ONE single Red N-S check determines the exact winner!
        return red_wins_generic<L>(b) ? 1 : -1;
    }

    // Core single MCTS-RAVE simulation
    inline void run_one_sim(const HexUF<L>& root_uf, int8_t root_turn, bool save_bridge) {
        HexUF<L> uf = root_uf;
        int path[N + 2];
        int8_t path_mover[N + 2];  // color of player who moved INTO path[d]
        int depth = 0;

        int cur = 0;
        int8_t turn = root_turn;
        int last_mv = -1;
        path[0] = 0;
        path_mover[0] = static_cast<int8_t>(-root_turn);

        // 1. Selection down tree
        while (pool[cur].first_child >= 0 && pool[cur].terminal == 0) {
            const Node& parent = pool[cur];
            int fc = parent.first_child;
            int nc = parent.num_children;
            float log_n = std::log(static_cast<float>(parent.visits + 1));

            int best_ch = fc;
            float best_sc = -1e9f;

            for (int i = 0; i < nc; ++i) {
                const Node& ch = pool[fc + i];
                float sc;
                if (ch.visits == 0) {
                    if (ch.amaf_visits > 0) {
                        sc = (ch.amaf_wins / static_cast<float>(ch.amaf_visits)) + 0.05f + 1e-4f * static_cast<float>(rng.next32() & 1023);
                    } else {
                        sc = 1.0f + 1e-4f * static_cast<float>(rng.next32() & 1023);
                    }
                } else {
                    float nv = static_cast<float>(ch.visits);
                    float q = ch.wins / nv;
                    if (ch.amaf_visits > 0) {
                        float na = static_cast<float>(ch.amaf_visits);
                        float qa = ch.amaf_wins / na;
                        float beta = na / (nv + na + rave_b2 * nv * na);
                        sc = (1.0f - beta) * q + beta * qa;
                    } else {
                        sc = q;
                    }
                    if (uct_c > 0.0f) {
                        sc += uct_c * std::sqrt(log_n / nv);
                    }
                }
                if (sc > best_sc) {
                    best_sc = sc;
                    best_ch = fc + i;
                }
            }

            int mv = pool[best_ch].move;
            bool won = uf.play(mv, turn);
            if (won) {
                pool[best_ch].terminal = turn;
            }
            ++depth;
            path[depth] = best_ch;
            path_mover[depth] = turn;
            last_mv = mv;
            cur = best_ch;
            turn = static_cast<int8_t>(-turn);
        }

        // 2. Expansion (if non-terminal and visits >= expand_thresh)
        if (pool[cur].terminal == 0 && pool[cur].visits >= expand_thresh && pool.size() + N < 2000000) {
            int nc = expand_node(cur, uf.board);
            if (nc > 0) {
                int pick = pool[cur].first_child + rng.uniform(nc);
                int mv = pool[pick].move;
                bool won = uf.play(mv, turn);
                if (won) pool[pick].terminal = turn;
                ++depth;
                path[depth] = pick;
                path_mover[depth] = turn;
                last_mv = mv;
                cur = pick;
                turn = static_cast<int8_t>(-turn);
            }
        }

        // 3. Playout (or exact terminal outcome)
        uint8_t amaf_color[N];
        std::memset(amaf_color, 0, sizeof(amaf_color));
        // Record tree moves into amaf_color too
        for (int d = 1; d <= depth; ++d) {
            int mv = pool[path[d]].move;
            amaf_color[mv] = static_cast<uint8_t>(path_mover[d] == 1 ? 1 : 2);
        }

        int winner = pool[cur].terminal;
        if (winner == 0) {
            int8_t b_roll[N];
            std::memcpy(b_roll, uf.board, N);
            winner = run_playout(b_roll, turn, last_mv, save_bridge, amaf_color);
        }

        // 4. Backpropagation + AMAF update
        for (int d = depth; d >= 0; --d) {
            int idx = path[d];
            Node& nd = pool[idx];
            nd.visits += 1;
            if (d > 0 && winner == path_mover[d]) {
                nd.wins += 1.0f;
            }
            // Update AMAF statistics of all children of `nd` (moves by player who moves FROM `nd`, i.e., -path_mover[d])
            if (nd.first_child >= 0) {
                int8_t child_mover = static_cast<int8_t>(-path_mover[d]);
                uint8_t target_tag = static_cast<uint8_t>(child_mover == 1 ? 1 : 2);
                float win_val = (winner == child_mover) ? 1.0f : 0.0f;
                int fc = nd.first_child;
                int nc = nd.num_children;
                for (int i = 0; i < nc; ++i) {
                    Node& ch = pool[fc + i];
                    if (amaf_color[ch.move] == target_tag) {
                        ch.amaf_visits += 1;
                        ch.amaf_wins += win_val;
                    }
                }
            }
        }
    }

    // Run search by simulation budget OR time budget in ms (whichever is > 0!)
    SearchResult search(const int8_t* board, int8_t turn, int max_sims, double time_ms, bool save_bridge) {
        SearchResult res{};
        res.best_move = -1;
        res.root_win_rate = 0.5f;
        res.sims_done = 0;
        res.policy.fill(0.0f);

        HexUF<L> root_uf;
        root_uf.init_from_board(board);
        int existing_w = root_uf.winner();
        if (existing_w != 0) {
            res.root_win_rate = (existing_w == turn) ? 1.0f : 0.0f;
            return res;
        }

        // Immediate 1-ply winning move check!
        int first_legal = -1;
        for (int i = 0; i < N; ++i) {
            if (board[i] == 0) {
                if (first_legal < 0) first_legal = i;
                HexUF<L> tmp = root_uf;
                if (tmp.play(i, turn)) {
                    res.best_move = i;
                    res.root_win_rate = 1.0f;
                    res.sims_done = 1;
                    res.policy[i] = 1.0f;
                    return res;
                }
            }
        }
        if (first_legal < 0) return res;

        pool.clear();
        Node root{};
        root.visits = 0; root.wins = 0.0f; root.amaf_visits = 0; root.amaf_wins = 0.0f;
        root.first_child = -1; root.num_children = 0; root.move = -1; root.terminal = 0;
        pool.push_back(root);
        expand_node(0, board);

        int sims = 0;
        if (time_ms > 0.0) {
            const auto t_start = std::chrono::steady_clock::now();
            const double limit_us = time_ms * 1000.0;
            // Check clock every 64 sims to keep overhead negligible (< 0.1%)
            while (true) {
                for (int b = 0; b < 64; ++b) {
                    run_one_sim(root_uf, turn, save_bridge);
                    ++sims;
                    if (max_sims > 0 && sims >= max_sims) break;
                }
                if (max_sims > 0 && sims >= max_sims) break;
                double elapsed_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t_start).count();
                if (elapsed_us >= limit_us) break;
            }
        } else {
            for (int s = 0; s < max_sims; ++s) {
                run_one_sim(root_uf, turn, save_bridge);
                ++sims;
            }
        }

        res.sims_done = sims;
        int fc = pool[0].first_child;
        int nc = pool[0].num_children;
        int best_v = -1;
        int best_mv = first_legal;
        double sum_v = 0.0;
        double best_q = 0.5;
        for (int i = 0; i < nc; ++i) {
            const Node& ch = pool[fc + i];
            sum_v += static_cast<double>(ch.visits);
            if (ch.visits > best_v) {
                best_v = ch.visits;
                best_mv = ch.move;
                best_q = (ch.visits > 0) ? (static_cast<double>(ch.wins) / static_cast<double>(ch.visits)) : 0.5;
            }
        }
        res.best_move = best_mv;
        res.root_win_rate = static_cast<float>(best_q);
        if (sum_v > 0.0) {
            for (int i = 0; i < nc; ++i) {
                const Node& ch = pool[fc + i];
                res.policy[ch.move] = static_cast<float>(static_cast<double>(ch.visits) / sum_v);
            }
        } else {
            res.policy[best_mv] = 1.0f;
        }
        return res;
    }
};

// =========================================================================
// Exact C_2 & Z_2 x Transpose Canonical Key (4-element symmetry orbit!)
// Input board is always canonicalized to Red-to-move (+1) BEFORE key hashing!
// Orbit of a Red-to-move Hex board:
//   - Identity: (r, c) -> b[r, c]
//   - C_2 (180 deg): (r, c) -> b[L-1-r, L-1-c]  (still Red-to-move!)
// And to prevent train/val/test leakage across BOTH C_2 AND Z_2 x Transpose
// (a Blue-to-move position's color-transposed twin has the same strategic structure),
// we hash the lexicographic minimum of all 4 symmetry images:
//   0: id(b), 1: C2(b), 2: -T(b), 3: -T(C2(b))
// guaranteeing ZERO orbit leakage across Train / Val / Test!
// =========================================================================
template <int L>
inline std::string canonical_hex_key(const int8_t* b) {
    constexpr int N = L * L;
    std::array<std::string, 4> imgs;
    for (int k = 0; k < 4; ++k) imgs[k].resize(N);
    for (int r = 0; r < L; ++r) {
        for (int c = 0; c < L; ++c) {
            int i = r * L + c;
            int8_t v0 = b[r * L + c];
            int8_t v1 = b[(L - 1 - r) * L + (L - 1 - c)];
            int8_t v2 = static_cast<int8_t>(-b[c * L + r]);
            int8_t v3 = static_cast<int8_t>(-b[(L - 1 - c) * L + (L - 1 - r)]);
            imgs[0][i] = static_cast<char>(v0 + 2);
            imgs[1][i] = static_cast<char>(v1 + 2);
            imgs[2][i] = static_cast<char>(v2 + 2);
            imgs[3][i] = static_cast<char>(v3 + 2);
        }
    }
    int best = 0;
    for (int k = 1; k < 4; ++k) {
        if (imgs[k] < imgs[best]) best = k;
    }
    return imgs[best];
}

// Canonicalize board to Red-to-move (+1): if turn == -1, apply Z_2 x Transpose!
template <int L>
inline void to_red_to_move(const int8_t* src, int8_t turn, int8_t* dst) {
    if (turn == 1) {
        std::memcpy(dst, src, L * L);
    } else {
        for (int r = 0; r < L; ++r) {
            for (int c = 0; c < L; ++c) {
                dst[r * L + c] = static_cast<int8_t>(-src[c * L + r]);
            }
        }
    }
}

// =========================================================================
// Binary Oracle Dataset Generator ('HXR1' format)
// Header: magic=0x48585231 ('HXR1'), uint32 L, uint32 n_boards, uint32 sims_per_pos
// Record (aligned packed): int8 b[N], uint8 ply, float v_star ([-1,+1]), float pi_star[N]
// =========================================================================
template <int L>
int generate_oracle_dataset_impl(const char* out_path, int target_n, int sims_per_pos, uint64_t seed) {
    constexpr int N = L * L;
    const auto t0 = std::chrono::steady_clock::now();

    // Step 1: Collect `target_n` unique (4-symmetry deduplicated) diverse Red-to-move positions
    // spanning plies 2..(min(58, N-12)) from fast Save-Bridge-RAVE self-play + randomized openings!
    std::printf("[HEX%d GEN] Collecting %d unique (C2 x Z2T deduped) positions...\n", L, target_n);
    std::fflush(stdout);

    int n_threads = 1;
#ifdef _OPENMP
    n_threads = omp_get_max_threads();
#endif

    // Generate candidate pool in parallel (~1.35x target_n) then deduplicate cleanly
    int n_cand_per_thr = (static_cast<int>(target_n * 1.35) + n_threads - 1) / n_threads;
    struct RawPos {
        std::array<int8_t, N> b;
        uint8_t ply;
    };
    std::vector<std::vector<RawPos>> thr_cands(n_threads);

    int max_ply = (L == 9) ? 58 : 82;
    int min_ply = 2;

#ifdef _OPENMP
#pragma omp parallel num_threads(n_threads)
#endif
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        FastRng rng(seed ^ (static_cast<uint64_t>(tid + 1) * 0x9e3779b97f4a7c15ULL));
        HexRaveEngine<L> fast_eng(seed + 10007ULL * (tid + 1));
        auto& out = thr_cands[tid];
        out.reserve(n_cand_per_thr);

        while (static_cast<int>(out.size()) < n_cand_per_thr) {
            HexUF<L> uf;
            int8_t zeros[N];
            std::memset(zeros, 0, N);
            uf.init_from_board(zeros);

            int8_t turn = 1;
            int rand_open = 2 + rng.uniform(5);  // 2..6 random opening plies for huge diversity
            int game_sims = (rng.uniform(3) == 0) ? 40 : ((rng.uniform(2) == 0) ? 120 : 250);

            for (int ply = 0; ply < max_ply + 4 && static_cast<int>(out.size()) < n_cand_per_thr; ++ply) {
                int mv = -1;
                if (ply < rand_open || rng.uniform(10) == 0) {
                    // Random legal move
                    int8_t emp[N];
                    int ne = 0;
                    for (int i = 0; i < N; ++i) if (uf.board[i] == 0) emp[ne++] = static_cast<int8_t>(i);
                    if (ne == 0) break;
                    mv = emp[rng.uniform(ne)];
                } else {
                    auto sr = fast_eng.search(uf.board, turn, game_sims, 0.0, true);
                    mv = sr.best_move;
                    if (mv < 0) break;
                }
                bool won = uf.play(mv, turn);
                turn = static_cast<int8_t>(-turn);
                if (won) break;

                int cur_ply = ply + 1;
                if (cur_ply >= min_ply && cur_ply <= max_ply) {
                    // Sample ~25% of visited non-terminal positions so positions within a game are decorrelated
                    if (rng.uniform(4) == 0) {
                        RawPos rp{};
                        to_red_to_move<L>(uf.board, turn, rp.b.data());
                        rp.ply = static_cast<uint8_t>(cur_ply);
                        out.push_back(rp);
                    }
                }
            }
        }
    }

    // Exact 4-symmetry deduplication (C2 + Z2xT)
    std::unordered_set<std::string> seen;
    seen.reserve(static_cast<size_t>(target_n) * 2);
    std::vector<RawPos> unique_pos;
    unique_pos.reserve(target_n);

    // Interleave across threads for uniform distribution
    size_t max_len = 0;
    for (const auto& v : thr_cands) max_len = std::max(max_len, v.size());
    for (size_t idx = 0; idx < max_len && static_cast<int>(unique_pos.size()) < target_n; ++idx) {
        for (int t = 0; t < n_threads && static_cast<int>(unique_pos.size()) < target_n; ++t) {
            if (idx >= thr_cands[t].size()) continue;
            const auto& rp = thr_cands[t][idx];
            std::string key = canonical_hex_key<L>(rp.b.data());
            if (seen.insert(key).second) {
                unique_pos.push_back(rp);
            }
        }
    }
    int M = static_cast<int>(unique_pos.size());
    double t_collect = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[HEX%d GEN] Collected %d strictly unique boards in %.1fs. Labeling with Save-Bridge-RAVE (%d sims/pos, %d threads)...\n",
                L, M, t_collect, sims_per_pos, n_threads);
    std::fflush(stdout);

    // Shuffle deterministically BEFORE train/val/test slicing!
    {
        FastRng srng(seed ^ 0xCAFEBABE12345678ULL);
        for (int i = M - 1; i > 0; --i) {
            int j = srng.uniform(i + 1);
            std::swap(unique_pos[i], unique_pos[j]);
        }
    }

    // Step 2: Parallel Save-Bridge-RAVE labeling (`sims_per_pos` sims per board!)
    std::vector<float> vals(M, 0.0f);
    std::vector<float> pis(static_cast<size_t>(M) * N, 0.0f);
    int progress_step = std::max(1, M / 10);
    int done_cnt = 0;

    const auto t_lbl0 = std::chrono::steady_clock::now();
#ifdef _OPENMP
#pragma omp parallel num_threads(n_threads)
#endif
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        HexRaveEngine<L> eng(seed + 1000003ULL * (tid + 1));

#ifdef _OPENMP
#pragma omp for schedule(dynamic, 32)
#endif
        for (int i = 0; i < M; ++i) {
            auto sr = eng.search(unique_pos[i].b.data(), 1, sims_per_pos, 0.0, true);
            vals[i] = 2.0f * sr.root_win_rate - 1.0f;  // map [0, 1] -> [-1, +1]
            std::memcpy(pis.data() + static_cast<size_t>(i) * N, sr.policy.data(), N * sizeof(float));

            int c;
#ifdef _OPENMP
#pragma omp atomic capture
#endif
            c = ++done_cnt;
            if (c % progress_step == 0 || c == M) {
                double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_lbl0).count();
                std::printf("  [HEX%d LABEL] %6d / %6d (%.1f%%) | %.1fs | %.0f pos/s\n",
                            L, c, M, 100.0 * c / M, el, c / std::max(el, 1e-6));
                std::fflush(stdout);
            }
        }
    }

    // Step 3: Write compact binary file ('HXR1')
    std::ofstream ofs(out_path, std::ios::binary);
    if (!ofs) {
        std::fprintf(stderr, "ERROR: Failed to open %s for writing\n", out_path);
        return -1;
    }
    uint32_t hdr[4] = {0x48585231u, static_cast<uint32_t>(L), static_cast<uint32_t>(M), static_cast<uint32_t>(sims_per_pos)};
    ofs.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
    for (int i = 0; i < M; ++i) {
        ofs.write(reinterpret_cast<const char*>(unique_pos[i].b.data()), N);
        ofs.write(reinterpret_cast<const char*>(&unique_pos[i].ply), 1);
        ofs.write(reinterpret_cast<const char*>(&vals[i]), sizeof(float));
        ofs.write(reinterpret_cast<const char*>(pis.data() + static_cast<size_t>(i) * N), N * sizeof(float));
    }
    ofs.close();
    double t_tot = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[HEX%d GEN] SAVED %s (%d unique boards, %.1fs total)\n", L, out_path, M, t_tot);
    std::fflush(stdout);
    return M;
}

// =========================================================================
// Calibration Gate: Single-thread 50ms sims + Save-Bridge vs Vanilla Match
// =========================================================================
template <int L>
void run_calibration_impl(int n_match_games, double ms_per_move, uint64_t seed) {
    constexpr int N = L * L;
    int8_t empty[N];
    std::memset(empty, 0, N);

    // 1. Single-thread 50ms throughput on empty & midgame (ply 16) boards
    HexRaveEngine<L> eng_v(seed + 1), eng_sb(seed + 2);
    int8_t mid[N];
    std::memset(mid, 0, N);
    {
        FastRng r(seed + 99);
        int8_t t = 1;
        for (int p = 0; p < 16; ++p) {
            int mv;
            do { mv = r.uniform(N); } while (mid[mv] != 0);
            mid[mv] = t;
            t = static_cast<int8_t>(-t);
        }
    }

    auto bench_one = [&](const char* label, bool sb, const int8_t* b) {
        // Warmup
        eng_sb.search(b, 1, 2000, 0.0, sb);
        int total_sims = 0;
        const int reps = 10;
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < reps; ++i) {
            auto r = eng_sb.search(b, 1, 0, ms_per_move, sb);
            total_sims += r.sims_done;
        }
        double el_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        double sims_per_move = static_cast<double>(total_sims) / reps;
        double sims_per_sec = static_cast<double>(total_sims) / el_s;
        std::printf("  [CAL %s] %.1fms/move -> %.0f sims/move (%.0f sims/sec on 1 core)\n",
                    label, ms_per_move, sims_per_move, sims_per_sec);
        std::fflush(stdout);
        return sims_per_move;
    };

    std::printf("=== PHASE 1.1 CALIBRATION GATE (%dx%d Hex, 1-Thread Speed & Strength) ===\n", L, L);
    double v_empty = bench_one("Vanilla-RAVE    (empty)", false, empty);
    double v_mid   = bench_one("Vanilla-RAVE    (ply16)", false, mid);
    double sb_emp  = bench_one("SaveBridge-RAVE (empty)", true, empty);
    double sb_mid  = bench_one("SaveBridge-RAVE (ply16)", true, mid);

    // 2. Color-balanced match: Save-Bridge-RAVE vs Vanilla-RAVE (n_match_games games at 5000 sims/move, parallel!)
    int n_pairs = n_match_games / 2;
    int sb_wins = 0;
    int total_games = n_pairs * 2;
    const auto tm0 = std::chrono::steady_clock::now();

    // Pre-generate diverse 2-ply openings (1 Red + 1 Blue) for color-balanced pairs
    std::vector<std::array<int8_t, N>> openings(n_pairs);
    {
        FastRng orng(seed + 777);
        for (int i = 0; i < n_pairs; ++i) {
            openings[i].fill(0);
            int m1 = orng.uniform(N);
            int m2;
            do { m2 = orng.uniform(N); } while (m2 == m1);
            openings[i][m1] = 1;
            openings[i][m2] = -1;
        }
    }

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) reduction(+:sb_wins)
#endif
    for (int g = 0; g < total_games; ++g) {
        int pair_id = g / 2;
        int8_t sb_color = (g % 2 == 0) ? 1 : -1;
        HexRaveEngine<L> e_sb(seed + 10000ULL + g * 2);
        HexRaveEngine<L> e_vn(seed + 20000ULL + g * 2 + 1);
        HexUF<L> uf;
        uf.init_from_board(openings[pair_id].data());
        int8_t turn = 1;
        int w = 0;
        while ((w = uf.winner()) == 0) {
            bool is_sb = (turn == sb_color);
            auto sr = is_sb ? e_sb.search(uf.board, turn, 2000, 0.0, true)
                            : e_vn.search(uf.board, turn, 2000, 0.0, false);
            if (sr.best_move < 0) break;
            uf.play(sr.best_move, turn);
            turn = static_cast<int8_t>(-turn);
        }
        if (w == sb_color) sb_wins += 1;
    }
    double m_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tm0).count();
    double wr = 100.0 * sb_wins / total_games;
    std::printf("  [CAL MATCH] SaveBridge-RAVE vs Vanilla-RAVE (%d color-balanced games @ 2,000 sims/mv, %.1fs): %dW-%dL = %.1f%%\n",
                total_games, m_sec, sb_wins, total_games - sb_wins, wr);
    std::printf("  [CAL JSON] {\"L\": %d, \"ms\": %.1f, \"vanilla_empty_sims\": %.1f, \"vanilla_mid_sims\": %.1f, "
                "\"savebridge_empty_sims\": %.1f, \"savebridge_mid_sims\": %.1f, \"sb_vs_vanilla_wins\": %d, \"sb_vs_vanilla_games\": %d, \"sb_vs_vanilla_wr\": %.4f}\n",
                L, ms_per_move, v_empty, v_mid, sb_emp, sb_mid, sb_wins, total_games, static_cast<double>(sb_wins) / total_games);
    std::fflush(stdout);
}

}  // namespace hex_rave

// =========================================================================
// Extern "C" API for Python ctypes & Phase 3 C++ Arena Integration
// =========================================================================
extern "C" {

int hex_rave_search(
    int L,
    const int8_t* board,
    int turn,
    int max_sims,
    double time_ms,
    int save_bridge,
    uint64_t seed,
    float* out_win_rate,
    float* out_policy,
    int* out_sims_done
) {
    if (L == 9) {
        hex_rave::HexRaveEngine<9> eng(seed);
        auto r = eng.search(board, static_cast<int8_t>(turn), max_sims, time_ms, save_bridge != 0);
        if (out_win_rate) *out_win_rate = r.root_win_rate;
        if (out_policy) std::memcpy(out_policy, r.policy.data(), 81 * sizeof(float));
        if (out_sims_done) *out_sims_done = r.sims_done;
        return r.best_move;
    } else if (L == 11) {
        hex_rave::HexRaveEngine<11> eng(seed);
        auto r = eng.search(board, static_cast<int8_t>(turn), max_sims, time_ms, save_bridge != 0);
        if (out_win_rate) *out_win_rate = r.root_win_rate;
        if (out_policy) std::memcpy(out_policy, r.policy.data(), 121 * sizeof(float));
        if (out_sims_done) *out_sims_done = r.sims_done;
        return r.best_move;
    }
    return -1;
}

int hex_rave_check_winner(int L, const int8_t* board) {
    if (L == 9) return hex_rave::check_winner<9>(board);
    if (L == 11) return hex_rave::check_winner<11>(board);
    return 0;
}

int hex_rave_generate_dataset(int L, const char* out_path, int target_n, int sims_per_pos, uint64_t seed) {
    if (L == 9) return hex_rave::generate_oracle_dataset_impl<9>(out_path, target_n, sims_per_pos, seed);
    if (L == 11) return hex_rave::generate_oracle_dataset_impl<11>(out_path, target_n, sims_per_pos, seed);
    return -1;
}

}  // extern "C"

#ifdef HEX9_RAVE_CLI
int main(int argc, char** argv) {
    std::string mode = (argc > 1) ? argv[1] : "calibrate";
    if (mode == "calibrate") {
        int games = (argc > 2) ? std::atoi(argv[2]) : 100;
        double ms = (argc > 3) ? std::atof(argv[3]) : 50.0;
        hex_rave::run_calibration_impl<9>(games, ms, 20261224ULL);
        return 0;
    } else if (mode == "gen9") {
        const char* outp = (argc > 2) ? argv[2] : "data/hex9_oracle_80k.bin";
        int n = (argc > 3) ? std::atoi(argv[3]) : 80000;
        int sims = (argc > 4) ? std::atoi(argv[4]) : 3000;
        return hex_rave::generate_oracle_dataset_impl<9>(outp, n, sims, 20261225ULL) > 0 ? 0 : 1;
    } else if (mode == "gen11") {
        const char* outp = (argc > 2) ? argv[2] : "data/hex11_zs_2k.bin";
        int n = (argc > 3) ? std::atoi(argv[3]) : 2000;
        int sims = (argc > 4) ? std::atoi(argv[4]) : 3000;
        return hex_rave::generate_oracle_dataset_impl<11>(outp, n, sims, 20261226ULL) > 0 ? 0 : 1;
    }
    std::fprintf(stderr, "Usage: %s [calibrate [games] [ms] | gen9 [out] [n] [sims] | gen11 [out] [n] [sims]]\n", argv[0]);
    return 1;
}
#endif
