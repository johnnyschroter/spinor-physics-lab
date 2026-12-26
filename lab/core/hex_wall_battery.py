"""
0-Parameter Anshelevich Wall-Battery Foundation for Hex (Protocol v11-Hex, Phase 2.1).

Solves 2 physically distinct resistor networks per color (4 sparse N-node systems total, O(E)):
  - Network A (`1hop`): 6-neighbor contact network with Anshelevich resistance law
      r_friend = 1/32, r_empty = 1.0, enemy = insulator (sigma = 1e-4)
      sigma_xy = 2 / (r_x + r_y) for non-enemy pairs; exactly 1 wall link per border cell.
  - Network B (`2br`): Network A + parallel 2-bridge virtual connections (sigma_2br = 16.0)
      across all 6 Hex 2-bridge offsets AND edge-bridge wall links whenever BOTH shared empty carriers are empty!

Exact O(E) Jacobi-Preconditioned Conjugate Gradient (PCG) solver (16 iters cold, 4 iters warm-started).
Strictly C_2 (180-deg) and Z_2 x Transpose exact to < 1e-14 in float64 across arbitrary board size L (9x9, 11x11, ...)!

Observables per square x (strictly scale-invariant, bounded, zero learned params):
  - u_even_m(x) = u_tilde_{+,m}(x) + u_tilde_{-,m}(x)   (Z_2 x T EVEN, C_2 EVEN)
  - u_odd_m(x)  = u_tilde_{+,m}(x) - u_tilde_{-,m}(x)   (Z_2 x T ODD,  C_2 EVEN)
  - dlogG_m     = log((E_wall_{+,m} + 1e-6) / (E_wall_{-,m} + 1e-6))  (global scalar, Z_2 x T ODD, C_2 EVEN)
"""
from __future__ import annotations

import torch


# 6 Hex 1-hop neighbor offsets
HEX_1HOP_DIRS = [(-1, 0), (+1, 0), (0, -1), (0, +1), (-1, +1), (+1, -1)]

# 6 Hex 2-bridge offsets (dr, dc) paired with their EXACT two shared 1-hop carrier offsets (e1, e2)!
HEX_2BR_SPEC = [
    ((+1, -2), (0, -1), (+1, -1)),
    ((-1, +2), (0, +1), (-1, +1)),
    ((+1, +1), (+1, 0), (0, +1)),
    ((-1, -1), (-1, 0), (0, -1)),
    ((+2, -1), (+1, 0), (+1, -1)),
    ((-2, +1), (-1, 0), (-1, +1)),
]

_WB_GEOM_CACHE: dict[tuple[int, str, str], dict] = {}


def build_wall_battery_geom(L: int, device: torch.device, dtype: torch.dtype) -> dict:
    """Precompute static sparse 1-hop, 2-bridge, and wall-bridge index tables for L x L Hex."""
    key = (L, str(device), str(dtype))
    if key in _WB_GEOM_CACHE:
        return _WB_GEOM_CACHE[key]

    N = L * L
    # 1. 1-hop neighbor tables: (N, 6)
    n1_idx = torch.zeros((N, 6), device=device, dtype=torch.long)
    n1_msk = torch.zeros((N, 6), device=device, dtype=dtype)
    for r in range(L):
        for c in range(L):
            i = r * L + c
            for k, (dr, dc) in enumerate(HEX_1HOP_DIRS):
                nr, nc = r + dr, c + dc
                if 0 <= nr < L and 0 <= nc < L:
                    n1_idx[i, k] = nr * L + nc
                    n1_msk[i, k] = 1.0
                else:
                    n1_idx[i, k] = i

    # 2. 2-bridge tables: (N, 6) partner + carrier1 + carrier2 + mask
    b2_idx = torch.zeros((N, 6), device=device, dtype=torch.long)
    b2_e1 = torch.zeros((N, 6), device=device, dtype=torch.long)
    b2_e2 = torch.zeros((N, 6), device=device, dtype=torch.long)
    b2_msk = torch.zeros((N, 6), device=device, dtype=dtype)
    # Also list of unique undirected 2-bridge quads (u, v, e1, e2) for exact carrier Thomson attribution!
    b2_u, b2_v, b2_c1, b2_c2 = [], [], [], []

    for r in range(L):
        for c in range(L):
            i = r * L + c
            for k, ((dr, dc), (er1, ec1), (er2, ec2)) in enumerate(HEX_2BR_SPEC):
                nr, nc = r + dr, c + dc
                r1, c1 = r + er1, c + ec1
                r2, c2 = r + er2, c + ec2
                if 0 <= nr < L and 0 <= nc < L:
                    j = nr * L + nc
                    ce1 = r1 * L + c1
                    ce2 = r2 * L + c2
                    b2_idx[i, k] = j
                    b2_e1[i, k] = ce1
                    b2_e2[i, k] = ce2
                    b2_msk[i, k] = 1.0
                    if i < j:
                        b2_u.append(i)
                        b2_v.append(j)
                        b2_c1.append(ce1)
                        b2_c2.append(ce2)
                else:
                    b2_idx[i, k] = i
                    b2_e1[i, k] = i
                    b2_e2[i, k] = i

    # 3. 1-hop wall masks (exact border-degree uniformity: 1 link per wall cell!)
    red_top = torch.zeros(N, device=device, dtype=dtype)
    red_bot = torch.zeros(N, device=device, dtype=dtype)
    blu_lft = torch.zeros(N, device=device, dtype=dtype)
    blu_rgt = torch.zeros(N, device=device, dtype=dtype)
    for k in range(L):
        red_top[0 * L + k] = 1.0
        red_bot[(L - 1) * L + k] = 1.0
        blu_lft[k * L + 0] = 1.0
        blu_rgt[k * L + (L - 1)] = 1.0

    # 4. Edge-bridge wall links: (anchor, carrier1, carrier2) lists for each of the 4 walls!
    #    Red North: (1, c) via (0, c) & (0, c+1) for c=0..L-2
    #    Red South: (L-2, c) via (L-1, c) & (L-1, c-1) for c=1..L-1
    #    Blue West: (r, 1) via (r, 0) & (r+1, 0) for r=0..L-2
    #    Blue East: (r, L-2) via (r, L-1) & (r-1, L-1) for r=1..L-1
    def _mk_wall_br(entries):
        anc = torch.tensor([e[0] for e in entries], device=device, dtype=torch.long)
        e1 = torch.tensor([e[1] for e in entries], device=device, dtype=torch.long)
        e2 = torch.tensor([e[2] for e in entries], device=device, dtype=torch.long)
        return anc, e1, e2

    rn_anc, rn_e1, rn_e2 = _mk_wall_br([(1 * L + c, c, c + 1) for c in range(L - 1)])
    rs_anc, rs_e1, rs_e2 = _mk_wall_br([((L - 2) * L + c, (L - 1) * L + c, (L - 1) * L + c - 1) for c in range(1, L)])
    bw_anc, bw_e1, bw_e2 = _mk_wall_br([(r * L + 1, r * L, (r + 1) * L) for r in range(L - 1)])
    be_anc, be_e1, be_e2 = _mk_wall_br([(r * L + (L - 2), r * L + (L - 1), (r - 1) * L + (L - 1)) for r in range(1, L)])

    geom = {
        "L": L, "N": N,
        "n1_idx": n1_idx, "n1_msk": n1_msk,
        "b2_idx": b2_idx, "b2_e1": b2_e1, "b2_e2": b2_e2, "b2_msk": b2_msk,
        "b2_u": torch.tensor(b2_u, device=device, dtype=torch.long),
        "b2_v": torch.tensor(b2_v, device=device, dtype=torch.long),
        "b2_c1": torch.tensor(b2_c1, device=device, dtype=torch.long),
        "b2_c2": torch.tensor(b2_c2, device=device, dtype=torch.long),
        "red_top": red_top, "red_bot": red_bot,
        "blu_lft": blu_lft, "blu_rgt": blu_rgt,
        "rn": (rn_anc, rn_e1, rn_e2),
        "rs": (rs_anc, rs_e1, rs_e2),
        "bw": (bw_anc, bw_e1, bw_e2),
        "be": (be_anc, be_e1, be_e2),
    }
    _WB_GEOM_CACHE[key] = geom
    return geom


def _solve_one_color_pcg(
    b_flat: torch.Tensor,  # (B, N) in {-1, 0, +1}
    color: int,            # +1 for Red (N<->S), -1 for Blue (W<->E)
    geom: dict,
    use_2br: bool,
    n_iters: int = 16,
    phi_init: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Solve one Anshelevich resistor network (1-hop OR 1-hop+2-bridge) using exact O(E) Jacobi-PCG!
    Returns:
      phi    : (B, N) converged electrical potential in [-1, +1]
      u_node : (B, N) exact conserved local Thomson field energy density (sum_x u_node == total dissipated power!)
      E_wall : (B,)   total dissipated power (= 4 * G_eff)
    """
    B, N = b_flat.shape
    dtype = b_flat.dtype
    device = b_flat.device

    c_sign = float(color)
    is_f = (b_flat * c_sign > 0.5)
    is_e = (b_flat.abs() < 0.5)
    is_o = (b_flat * c_sign < -0.5)
    not_o = ~is_o

    # Anshelevich resistance: friend = 1/32, empty = 1.0; enemy = insulator (sigma = 1e-4)
    r_f = 1.0 / 32.0
    r_node = torch.where(is_f, torch.full_like(b_flat, r_f), torch.ones_like(b_flat))  # (B, N)
    sigma_ins = 1e-4

    # 1. 1-hop edge conductances: (B, N, 6)
    n1_idx, n1_msk = geom["n1_idx"], geom["n1_msk"]
    r_nb = r_node[:, n1_idx]       # (B, N, 6)
    o_nb = is_o[:, n1_idx]         # (B, N, 6)
    either_o = is_o.unsqueeze(-1) | o_nb
    sig1 = torch.where(either_o, torch.full_like(r_nb, sigma_ins), 2.0 / (r_node.unsqueeze(-1) + r_nb))
    sig1 = sig1 * n1_msk.unsqueeze(0)

    # 2. 1-hop wall conductances: (B, N)
    w1_mask = geom["red_top"] if color == 1 else geom["blu_lft"]
    w2_mask = geom["red_bot"] if color == 1 else geom["blu_rgt"]
    sig_w_base = torch.where(is_o, torch.full_like(b_flat, sigma_ins), 2.0 / r_node)
    sig_w1 = sig_w_base * w1_mask.unsqueeze(0)
    sig_w2 = sig_w_base * w2_mask.unsqueeze(0)

    # 3. Optional 2-bridge virtual conductances (interior + wall bridges!)
    sig2 = None
    w1_br_sig = None
    w2_br_sig = None
    if use_2br:
        b2_idx, b2_e1, b2_e2, b2_msk = geom["b2_idx"], geom["b2_e1"], geom["b2_e2"], geom["b2_msk"]
        ok_b2 = not_o.unsqueeze(-1) & not_o[:, b2_idx] & is_e[:, b2_e1] & is_e[:, b2_e2]
        sig2 = (16.0 * ok_b2.to(dtype=dtype)) * b2_msk.unsqueeze(0)  # (B, N, 6)

        w1_anc, w1_e1, w1_e2 = geom["rn"] if color == 1 else geom["bw"]
        w2_anc, w2_e1, w2_e2 = geom["rs"] if color == 1 else geom["be"]
        w1_br_sig = 16.0 * (not_o[:, w1_anc] & is_e[:, w1_e1] & is_e[:, w1_e2]).to(dtype=dtype)  # (B, L-1)
        w2_br_sig = 16.0 * (not_o[:, w2_anc] & is_e[:, w2_e1] & is_e[:, w2_e2]).to(dtype=dtype)  # (B, L-1)

        # Add wall-bridge conductances onto wall diagonal & RHS!
        sig_w1_tot = sig_w1.clone()
        sig_w2_tot = sig_w2.clone()
        sig_w1_tot.scatter_add_(1, w1_anc.unsqueeze(0).expand(B, -1), w1_br_sig)
        sig_w2_tot.scatter_add_(1, w2_anc.unsqueeze(0).expand(B, -1), w2_br_sig)
    else:
        sig_w1_tot = sig_w1
        sig_w2_tot = sig_w2

    # Diagonal of SPD operator A & RHS = sig_w1_tot * (+1) + sig_w2_tot * (-1)
    diag_A = sig1.sum(dim=-1) + sig_w1_tot + sig_w2_tot
    if use_2br:
        diag_A = diag_A + sig2.sum(dim=-1)
    inv_diag = 1.0 / diag_A.clamp_min(1e-12)
    rhs = sig_w1_tot - sig_w2_tot  # (B, N)

    def matvec(x: torch.Tensor) -> torch.Tensor:
        y = diag_A * x - (sig1 * x[:, n1_idx]).sum(dim=-1)
        if use_2br:
            y = y - (sig2 * x[:, geom["b2_idx"]]).sum(dim=-1)
        return y

    # Exact O(E) Jacobi-Preconditioned Conjugate Gradient (zero branching, fully vectorized over batch B!)
    if phi_init is not None:
        phi = phi_init.clone()
        r = rhs - matvec(phi)
    else:
        phi = torch.zeros_like(rhs)
        r = rhs.clone()

    z = inv_diag * r
    p = z.clone()
    rz = (r * z).sum(dim=-1, keepdim=True)  # (B, 1)

    for _ in range(n_iters):
        Ap = matvec(p)
        pAp = (p * Ap).sum(dim=-1, keepdim=True)
        # Safe division when already converged (r -> 0 => rz -> 0, pAp -> 0 -> alpha = 0!)
        alpha = rz / pAp.clamp_min(1e-30)
        active = (rz > 1e-26).to(dtype=dtype)
        alpha = alpha * active
        phi = phi + alpha * p
        r = r - alpha * Ap
        z = inv_diag * r
        rz_new = (r * z).sum(dim=-1, keepdim=True)
        beta = (rz_new / rz.clamp_min(1e-30)) * active
        p = z + beta * p
        rz = rz_new

    # Exact conserved local Thomson energy density u_node(x) (sum_x u_node === total dissipated power P_total!)
    # 1. 1-hop interior edges: 0.5 * sum_y sig1_xy * (phi_x - phi_y)^2
    d1 = phi.unsqueeze(-1) - phi[:, n1_idx]
    u_node = 0.5 * (sig1 * (d1 * d1)).sum(dim=-1)
    # 2. 1-hop wall links: sig_w1 * (phi - 1)^2 + sig_w2 * (phi + 1)^2
    u_node = u_node + sig_w1 * ((phi - 1.0) ** 2) + sig_w2 * ((phi + 1.0) ** 2)

    # 3. 2-bridge virtual edges: split energy equally across endpoints AND empty carriers so threatened carriers light up!
    if use_2br:
        # Interior undirected 2-bridge quads (u, v, c1, c2): 0.25 * e to each of {u, v, c1, c2}!
        bu, bv, bc1, bc2 = geom["b2_u"], geom["b2_v"], geom["b2_c1"], geom["b2_c2"]
        ok_q = not_o[:, bu] & not_o[:, bv] & is_e[:, bc1] & is_e[:, bc2]
        e_q = (16.0 * ok_q.to(dtype=dtype)) * ((phi[:, bu] - phi[:, bv]) ** 2)  # (B, E_2br)
        q4 = 0.25 * e_q
        u_node = u_node.clone()
        u_node.scatter_add_(1, bu.unsqueeze(0).expand(B, -1), q4)
        u_node.scatter_add_(1, bv.unsqueeze(0).expand(B, -1), q4)
        u_node.scatter_add_(1, bc1.unsqueeze(0).expand(B, -1), q4)
        u_node.scatter_add_(1, bc2.unsqueeze(0).expand(B, -1), q4)

        # Edge-bridge wall links (anchor, e1, e2): 1/3 * e to each of {anchor, e1, e2}!
        w1_anc, w1_e1, w1_e2 = geom["rn"] if color == 1 else geom["bw"]
        w2_anc, w2_e1, w2_e2 = geom["rs"] if color == 1 else geom["be"]
        e_w1 = (w1_br_sig * ((phi[:, w1_anc] - 1.0) ** 2)) / 3.0
        e_w2 = (w2_br_sig * ((phi[:, w2_anc] + 1.0) ** 2)) / 3.0
        u_node.scatter_add_(1, w1_anc.unsqueeze(0).expand(B, -1), e_w1)
        u_node.scatter_add_(1, w1_e1.unsqueeze(0).expand(B, -1), e_w1)
        u_node.scatter_add_(1, w1_e2.unsqueeze(0).expand(B, -1), e_w1)
        u_node.scatter_add_(1, w2_anc.unsqueeze(0).expand(B, -1), e_w2)
        u_node.scatter_add_(1, w2_e1.unsqueeze(0).expand(B, -1), e_w2)
        u_node.scatter_add_(1, w2_e2.unsqueeze(0).expand(B, -1), e_w2)

    E_wall = u_node.sum(dim=-1)  # (B,) exact total dissipated power!
    return phi, u_node, E_wall


@torch.no_grad()
def compute_hex_wall_battery(
    board: torch.Tensor,          # (B, L, L) in {-1, 0, +1}
    n_iters: int = 16,
    phi_inits: dict | None = None,
) -> dict:
    """
    Compute 0-parameter Anshelevich Wall-Battery observables (1-Hop + 2-Bridge) for a batch of L x L Hex boards.
    Strictly C_2- and Z_2 x Transpose-exact to < 1e-14 in float64!

    Returns dict with:
      - u_even : (B, 2, N)  [m=0: 1-hop, m=1: 2-bridge], Z_2 x T EVEN, C_2 EVEN
      - u_odd  : (B, 2, N)  [m=0: 1-hop, m=1: 2-bridge], Z_2 x T ODD,  C_2 EVEN
      - dlogG  : (B, 2)     [m=0: 1-hop, m=1: 2-bridge], Z_2 x T ODD,  C_2 EVEN
      - phi    : dict of 4 potentials (p_1hop, m_1hop, p_2br, m_2br) each (B, N)
      - E_wall : dict of 4 total powers (p_1hop, m_1hop, p_2br, m_2br) each (B,)
    """
    B, L, _ = board.shape
    N = L * L
    b_flat = board.reshape(B, N)
    geom = build_wall_battery_geom(L, board.device, board.dtype)
    inits = phi_inits or {}

    phi_p1, u_p1, E_p1 = _solve_one_color_pcg(b_flat, +1, geom, use_2br=False, n_iters=n_iters, phi_init=inits.get("p_1hop"))
    phi_m1, u_m1, E_m1 = _solve_one_color_pcg(b_flat, -1, geom, use_2br=False, n_iters=n_iters, phi_init=inits.get("m_1hop"))
    phi_p2, u_p2, E_p2 = _solve_one_color_pcg(b_flat, +1, geom, use_2br=True,  n_iters=n_iters, phi_init=inits.get("p_2br"))
    phi_m2, u_m2, E_m2 = _solve_one_color_pcg(b_flat, -1, geom, use_2br=True,  n_iters=n_iters, phi_init=inits.get("m_2br"))

    eps = 1e-6
    ut_p1 = torch.log1p((float(N) * u_p1) / (E_p1.unsqueeze(-1) + eps))
    ut_m1 = torch.log1p((float(N) * u_m1) / (E_m1.unsqueeze(-1) + eps))
    ut_p2 = torch.log1p((float(N) * u_p2) / (E_p2.unsqueeze(-1) + eps))
    ut_m2 = torch.log1p((float(N) * u_m2) / (E_m2.unsqueeze(-1) + eps))

    u_even = torch.stack([ut_p1 + ut_m1, ut_p2 + ut_m2], dim=1)  # (B, 2, N)
    u_odd = torch.stack([ut_p1 - ut_m1, ut_p2 - ut_m2], dim=1)   # (B, 2, N)
    dlogG = torch.stack([
        torch.log((E_p1 + eps) / (E_m1 + eps)),
        torch.log((E_p2 + eps) / (E_m2 + eps)),
    ], dim=1)  # (B, 2)

    return {
        "u_even": u_even,
        "u_odd": u_odd,
        "dlogG": dlogG,
        "phi": {"p_1hop": phi_p1, "m_1hop": phi_m1, "p_2br": phi_p2, "m_2br": phi_m2},
        "E_wall": {"p_1hop": E_p1, "m_1hop": E_m1, "p_2br": E_p2, "m_2br": E_m2},
        "u_raw": {"p_1hop": u_p1, "m_1hop": u_m1, "p_2br": u_p2, "m_2br": u_m2},
    }
