# The Constitutional Physics Firewall (`CONSTITUTION.md`)

> **Core Principle:** We build **differentiable physical simulators with learnable physical constants**, not neural networks decorated with physics metaphors. Every architectural claim in this lab is gated by strict `float64` / `complex128` machine-precision invariants (`< 1e-12`, TF32 disabled) verified **both pre-training and post-training** at exact runtime step sizes (`dt`, `spin_iters`, `n_pond_substeps`) with **zero overrides**.

---

## The 4 Constitutional Physics Laws

### Law 1 — Zero Disguised Machine Learning Inside Dynamics
No standard deep-learning heuristics may exist inside the physical state evolution rollout (`t = 0 → K`):
- **Forbidden inside dynamics:** `ReLU`, `GELU`, `SiLU`, `tanh`, `sigmoid`, `softmax`, `LayerNorm`, `RMSNorm`, `BatchNorm`, `Conv1d`/`Conv2d` token/spatial mixers, dense MLPs (`W_2 σ(W_1 x + b_1) + b_2`), and arbitrary dynamic biases.
- **Permitted strictly at the final Boltzmann measurement boundary $\mathcal{F}_{\text{out}}$:** Physical observables at tick $K$ (magnetization, interaction energy, pond fields, or Born–Gibbs spinor overlaps) map to scalar value predictions (`tanh`) or class probabilities (`softmax`).
- **Norm stability comes from geometry, never normalization layers:** Spinors live on exact unit manifolds ($\mathbf{m} \in S^2$ or $\psi \in S^3 \subset \mathbb{C}^2$), and Cayley / unitary propagators preserve $\|\psi\| \equiv 1$ algebraically to `~1e-16`.
- **Gating comes from physics, never sigmoids:** Write/overwrite gates in sequence memory are Born optical overlap probabilities ($\beta \in [0, 1]$ or reflection-bounded $\beta \in [0, 2]$) computed from pre-normalized complex spinor rays.

### Law 2 — Exact Group Covariance & Zero Gauge-Trivial Biases
Every interaction term inside the Hamiltonian / free energy $E_{\text{tot}}$ must respect the exact geometric symmetry group of the system:
- **2D Othello ($D_4 \times \mathbb{Z}_2$):** Exact equivariance under all 8 dihedral board symmetries ($90^\circ$ rotations + reflections) and exact antisymmetry/equivariance under color swap (`±1` flip).
- **2D Hex ($C_2 \times (\mathbb{Z}_2 \times \text{Transpose})$):** Exact invariance under $180^\circ$ rotation and exact color-swap + board-transpose symmetry on both value and move policy.
- **1D Spinor Sequences ($SU(2)$ Global Covariance & $U(1)$ Gauge Equivariance):** Rotating all input spinors by any global $U \in SU(2)$ rotates every intermediate spinor cavity state by $U$ and leaves Born–Gibbs output logits identically invariant. Channel mixing uses strictly $SU(2)$-covariant complex scalars ($C_{ab} \in \mathbb{C}$, acting as $C_{ab} I_2$).
- **Zero hidden bias in self-exchange:** Intra-node symmetric exchange $J = J^\top$ strictly enforces $\operatorname{diag}(J) \equiv 0$ so $J_{aa}\|\mathbf{m}_a\|^2 = J_{aa}$ can never smuggle a gauge-trivial bias shift into energy or readout terms.
- **Zero scalar distortion in matrix optimizers:** Orthogonalizing optimizers (`HybridMuonAdamW` and `HybridComplexMP2SAdamW`) must place **zero** 1D physical scalars, angles, decay rates, or biases (`theta`, `omega`, `eta`, `alpha`, `gamma`, `lam_in`, `w_phi`, `c_gn`, `beta_temp`) into matrix-orthogonalized parameter groups. Complex 2D coupling pairs `(W_re, W_im)` are paired into a single Complex-Hermitian `MP-2S` slot to preserve exact $U(1)$ phase equivariance.

### Law 3 — Exact Variational Consistency & Newton's 3rd Law
Every force driving state evolution must be the exact analytical derivative of **one single total energy functional $E_{\text{tot}}$**:
- **2D Spin–Pond–Bond systems:**
  - Spin field: $\mathbf{H}_a(x) = -\frac{1}{g(x)\,w_a}\frac{\partial E_{\text{tot}}}{\partial \mathbf{m}_a(x)}$
  - Pond force: $\frac{\partial E_{\text{tot}}}{\partial \Psi_p} = w_{\text{spec}, p}(M_{\text{eff}}\Psi_p - \mathbf{s}_p)$
  - Edge-bond force (when enabled): $\frac{\partial E_{\text{tot}}}{\partial b_e} = -\frac{1}{2}u_e + \chi_B(b_e - 1)$
  - Including full variational backreaction from Meissner screening, circularly polarized Cavity–Magnon coupling, live 2-bridge vacancy carriers $w_e^{\text{vac}}(\mathbf{m})$, and reciprocal `Micro ↔ Macro` coupling $E_{12}$.
- **1D `S³` Quantum Spinor systems (`v14`):**
  - Analytical Wirtinger force $F_a = -\frac{\partial E_{\text{tot}}}{\partial \psi_a^*}$ (including direct-spinor Bragg, Heisenberg, co-rotating chiral DMI, and 4-fermion Gross–Neveu $E_{\text{GN}}$) must match PyTorch `float64` autograd (`-0.5 * grad`) to `< 1e-12`.
- **Zero-cheat thermal noise:** Any training-time Brown Fluctuation–Dissipation Theorem (FDT) thermal noise $\sigma_{\text{th}}$ must `.detach()` kinetic coefficients ($\alpha, \gamma, c_p, c_d, w_a$) so backpropagation cannot cheat by collapsing damping $\alpha \to 0$ to mute noise.

### Law 4 — Exact Runtime Discrete Lyapunov Descent, Causality & Spinor Topology
All dynamical guarantees are tested at **exact runtime hyperparameters** (`dt`, `spin_iters`, `n_pond_substeps`, $T = 0$) with **no test-time step-size shrinking or iteration inflation**:
- **Strict discrete Lyapunov descent:** $\Delta E_{\text{tot}} \le 10^{-12}$ (strictly $< 0$ on non-stationary states) across every spin substep, every individual pond Jacobi substep, every bond proximal step, and every full tick.
- **Exact unit-manifold conservation:** $\max \big|\|\mathbf{m}(K=20)\|_2 - 1\big| < 10^{-12}$ on $S^2$ and $\max \big|\|\psi\|_2 - 1\big| < 10^{-12}$ on $S^3$.
- **Exact `720°` Spinor Topology:** Both $\exp(-i\pi\,\hat{\mathbf{n}}\cdot\boldsymbol{\sigma}) = -I_2$ and $S^3$ Larmor precession ($\alpha = 0$) must map $\psi \mapsto -\psi$ under a $360^\circ$ Bloch rotation (`< 1e-12`), returning to $+\psi$ only after $720^\circ$.
- **Exact Causality & Parallel Scan Parity:** Mutating any future token $t \ge t_{\text{cut}}$ produces literally `0.0` change at $t < t_{\text{cut}}$. Every $O(\log T)$ Blelloch scan and chunked Block-Doubling WY reflection scan must match its exact $O(T)$ sequential reference to `< 1e-12` in `float64`/`complex128` (including extreme stress tests at $\alpha = 25.0$ and $\eta = 1.2$ with zero `NaN`/`Inf`).

---

## Mandatory `float64` `1e-12` Gate Specification (`python verify.py`)

Running `python verify.py` executes all seven verification suites from scratch on CPU in strict `torch.float64` / `complex128` (`~12s` total):

| Suite | Module Tested | Gates Verified | Threshold |
| :--- | :--- | :--- | :--- |
| **1. `v15` Unified `SU(2)` Core** | `SU2UnifiedModelV15`, `SyncFreeBatchedComplexMP2SAdamW`, `LawBSU2RotorV15` (`lab/core/gates_v15.py`) | (1) Direct-spinor antipodal escape & 500-state runtime Lyapunov (`0` viols); (2) Global `SU(2)` covariance & Law-B rotor equivariance; (3) Wirtinger `E_GN + E_Compton` + `T=512` scalar Blelloch; (4) Parallel WY (`T=256`), `SL(2,ℂ)` (`T=2048`), `16×16` Fermionic (`T=128`), `SO(5)×SU(2)` fiber; (5) Zero-Gap Temporal RG causality (`0.0` across all `t mod 4`) & Nyquist `Π_4` UV suppression; (6) `v15-SeedCrystal` 3-probe algebraic check (`100×` echo, belief reversal, unknown `g_sil == 0`); (7) Sync-Free Batched Complex `MP-2S` `U(1)` + batch parity + high-`κ` Hermitian `eigh` guard (`κ = 2e4`); (10) Law-B `0.0` birth shock + Monotone `S³` Bessel `I_2/I_1` ODE parity. | `< 1e-12` (`0.0` causality & birth shock) |
| **2. `v15` Hex `8`-Löwdin V-Cycle & `S³`** | `HexVCycleS3StageV15` Arm A & active Arm B (`lab/core/gates_v15.py`) | (8) `8`-Löwdin `κ = 1.000 ± 1e-8`, Tent V-Cycle isometry, analytical force autograd parity, exact `C_2` & `Z_2 × Transpose` on `L=9` & zero-shot `L=11` (Arm A + active Arm B), Law-B Hex rotor `0.0` birth shock; (9) Symplectic `S³` `0/500` adversarial `ΔH ≤ 0` + `fp32` reversible replay `grad_cos ≥ 0.99999` at `K=16, 32`. | `< 1e-12` (`≥ 0.99999` replay cos) |
| **3. `v14-LM` Core** | `SU2SequenceModelV14` (`lab/core/gates_v14.py`) | (1) Direct-spinor antipodal escape `Re⟨Φ̂\|ψ*⟩ ≥ 0.999999`; (2) Global `SU(2)` covariance & Born–Gibbs logit invariance; (3) Wirtinger autograd parity (`F_GN + F_tot`) + 500-state adversarial runtime Lyapunov (`0` violations) & norm; (4) `2×2` Block-Doubling WY (`β ∈ [0,2]`, `T=128, 256`) & Log-Rescaled `SL(2,ℂ)` Blelloch (`T=2048` + `η=1.2` `NaN=False`); (5) Causality (`0.0`), zero stale-overwrite ghost (`0.0`), zero Muon scalar violations; (6) Exact `720°` `SU(2)` & `S³` Larmor flip. | `< 1e-12` (`0.0` causality & ghost) |
| **4. Complex `MP-2S` (`v14`)** | `HybridComplexMP2SAdamW` (`lab/core/optim_mp2s.py`) | (1) Exact `U(1)` gauge equivariance `‖Opt(e^{iφ}G) − e^{iφ}Opt(G)‖_∞` across cold start + periodic refreshes; (2) Strict descent alignment `Re⟨M_nes, U_mp⟩_F > 0`; (3) Two-stage Newton–Schulz `P4 @ P4^H` vs `torch.linalg.eigh(L^{-1/2})`. | `< 1e-12` (`< 1e-11` spectral) |
| **5. `v13-Seq` + `SO(5)`** | `SU2SequenceModelV13`, `PeierlsGaugeModel(group="so5")` (`lab/core/gates_v13.py`) | All 11 gates: Peierls `U(2)` unitarity (`< 1e-14`) + signed-`η` & `r=0` backward `NaN=False`, left-ordered Blelloch (`T=128`), global `SU(2)` covariance (`< 1e-13`), pre-normalized `Sym²` & Born ray homogeneity at `‖w‖=0.05` (`< 1e-14`), Read-Before-Write retrieval (`cos > 0.5`), WY `α=25` stress test, Born bounds `[0,1]`, 1-step `720°` Larmor, 500-state `U(2)` Lyapunov, causality (`0.0`), and `SO(5)` `‖RᵀR − I‖` & `|det(R) − 1|` (`< 1e-14`). | `< 1e-12` to `< 1e-14` |
| **6. `v12/v12.5` Hex PDE** | `HexPureV12Single` (`LivingGlia` + `EdgeMelt`) & `HexReciprocalMicroMacroV12` (`lab/core/gates_v12.py`) | Verified on **both `L=9` and zero-shot `L=11`**: `diag(J_self) == 0.0`, exact `grad_m`, `grad_Psi`, `grad_b`, block-wise runtime Lyapunov (`ΔE_spin`, `ΔE_pond_substep`, `ΔE_b`, `ΔE_tot ≤ 1e-12`), `K=20` norm drift, exact `C_2` & `Z_2 × Transpose` invariance, and joint `Micro ↔ Macro` variational gradients & Lyapunov (`grad_j1`, `grad_j2`, `ΔE_joint ≤ 1e-12`). | `< 1e-12` |
| **7. `v8.5` Othello PDE** | `PurePhysicsBoardV85` (`complex_wave`, `lab/core/gates.py`) | Verified on **both `L=6` and zero-shot `L=8`**: `diag(J_self) == 0.0`, exact `grad_m` & `grad_A`, runtime discrete Lyapunov (`ΔE_field`, `ΔE_spin`, `ΔE_tot ≤ 1e-12`), `K=20` norm drift, and exact `D_4` + `Z_2` equivariance. | `< 1e-12` |

---

## Experimental & Audit Discipline

1. **Fair Controls Mandatory:** Every CNN and Transformer control uses the same modern optimizers (`Muon` or `MP-2S + WSD`), matched byte budgets (sliding-window KV caches matched to our constant state bytes), and Equal-FLOP Looped Transformer controls (`K_loop = 6`) whenever our physics model runs multi-tick rollouts.
2. **Fair `NoPrecess` Ablations:** Setting precession $\gamma \equiv 0$ must keep a matched learnable kinetic scale $\omega_0 = \sqrt{\omega_{\text{raw}}^2 + 1}$ inside the damping coefficient $c_d = \frac{\alpha\omega_0}{1+\alpha^2}$ so `NoPrecess` never suffers a hidden `2×` damping-ceiling handicap.
3. **Control-Arm Autograd Verification:** Every multi-stage control arm (e.g., `OneWay_NoDetach` in `v12.5`) must pass an explicit `min_grad_norm > 0` check across all active Stage-1 parameter tensors so accidental `.detach()` bugs can never fabricate fake ablation wins.
4. **Honest Post-Training Gate Reporting:** If a trained checkpoint fails *any* post-training gate (for example, quartic Gross–Neveu $E_{\text{GN}}$ discrete-`dt` overshoot or slow antipodal saddle escape on `v14A` arms), that failure is recorded verbatim in the JSON receipts and reported openly in [`LAB_CHRONICLE.md`](./LAB_CHRONICLE.md).
