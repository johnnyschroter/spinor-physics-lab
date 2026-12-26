# Mathematical Architecture Specification (`ARCHITECTURE.md`)

This document specifies the exact equations implemented across our verified pure-physics engines:
1. **The `v14-LM` & `v15` 1D Covariant `SU(2)` Sequence Engines** (`lab/core/su2_waveguide_v14.py`, `lab/core/su2_unified_v15.py`, `lab/core/optim_mp2s.py`, `lab/core/optim_mp2s_v15.py`) — pure-real internal `(re, im)` algebra (zero `torch.complex` in hot kernels, 100% TorchInductor-fusable, `< 1e-14` bit-exact in `float64`).
2. **The `v12 / v12.5` 2D Spinor–Pond Hex PDE Engine & `v15` `8`-Löwdin V-Cycle Symplectic `S³` Engine** (`lab/core/hex_v12_pure.py`, `lab/core/hex_wall_battery.py`, `lab/core/hex_vcycle_s3_v15.py`, `native/hex9_v12_w8a8.cpp`, `native/hex9_v15_worldtube_mcts.cpp`).

Every operator below satisfies the `1e-12` `float64` Constitutional Firewall verified by `python verify.py`. Theoretical lineage — including the complex demodulated wave envelope, London/Meissner screening, norm-locked spinor dynamics, bra–ket holographic memory, and the `MP-2S + WSD` optimizer — builds directly on **Korobochka** (`@cirnosad`), archived in [`references/Korobochka_2025_Relativistic_Soliton_Mechanics.pdf`](./references/Korobochka_2025_Relativistic_Soliton_Mechanics.pdf) ([DOI: 10.5281/zenodo.18109461](https://doi.org/10.5281/zenodo.18109461)) and [`evaccorp/MarsMV4`](https://github.com/evaccorp/MarsMV4).

---

## Part I — Protocol `v14-LM`: Pure Covariant `SU(2)` Sequence Engine

### 1. Input Manifold & Covariant Lift
Each input token / UTF-8 byte $x_t \in \{0, \dots, V-1\}$ maps to $C_{\text{emb}}$ unit 2-spinors $\psi_{t, a}^{\text{emb}} \in S^3 \subset \mathbb{C}^2$ ($\|\psi_{t, a}^{\text{emb}}\|_2 = 1$). When $C_{\text{emb}} \ne C$, an $SU(2)$-covariant complex scalar mixing matrix $E_{\text{lift}} \in \mathbb{C}^{C \times C_{\text{emb}}}$ lifts the spinors without breaking global $SU(2)$ rotations:

$$\tilde{\psi}_{t, a} = \sum_{b=1}^{C_{\text{emb}}} (E_{\text{lift}})_{ab}\,\psi_{t, b}^{\text{emb}}, \qquad \psi_{t, a}^{\text{in}} = \frac{\tilde{\psi}_{t, a}}{\sqrt{\|\tilde{\psi}_{t, a}\|^2 + \epsilon^2}} \in S^3$$

Every subsequent channel mixing operator across the entire stack acts strictly via complex scalars $W_{ab} I_2$, guaranteeing exact global $SU(2)$ equivariance $\mathcal{F}(U\psi) = U\mathcal{F}(\psi)$ for all $U \in SU(2)$.

---

### 2. Unscrambled 3-Tap Shift + Lagged Log-Rescaled `SL(2, ℂ)` Waveguide
Implemented in `UnscrambledSL2CWaveguideV14`:

1. **Causal 3-Tap Block-Partitioned Covariant Shift:**
   Channels $C$ are partitioned into $(b_0, b_1, b_2) = (\lfloor C/2\rfloor, \lfloor C/4\rfloor, C - b_0 - b_1)$ fed causally from lags $0, 1, 2$ via covariant complex matrices $W^{(0)}, W^{(1)}, W^{(2)}$, then re-normalized onto $S^3$:
   $$\psi_{t}^{\text{tap}} = \operatorname{norm}_{S^3}\!\Big(\big[\,W^{(0)}\psi_t^{\text{in}} \;\Vert\; W^{(1)}\psi_{t-1}^{\text{in}} \;\Vert\; W^{(2)}\psi_{t-2}^{\text{in}}\,\big]\Big)$$
   This gives exact lag-2 local trigram resolution with zero `Conv1d` or `RMSNorm`.

2. **Lagged Passive `SL(2, ℂ)` Polarizing Carrier:**
   Using the **causal lagged** Bloch vector $\mathbf{m}_{t}^{\text{lag}} = (\psi_{t-1}^{\text{tap}})^\dagger\boldsymbol{\sigma}\psi_{t-1}^{\text{tap}}$ (with $\mathbf{m}_0^{\text{lag}} = \mathbf{0}$, $r = \|\mathbf{m}_t^{\text{lag}}\|_2 \le 1$), each channel $a$ forms a passive $SL(2, \mathbb{C})$ transport link combining $U(1)$ phase $\omega_a$, $SU(2)$ spin precession $\omega_{\text{spin}, a}$, and non-unitary Lorentz boost polarization $\eta_a \in [-0.35, +0.35]$:

   $$W_{t, a} = e^{i\omega_a}\,e^{-|\eta_a|\,r}\,\exp\!\Big((-i\omega_{\text{spin}, a} + \eta_a)\,(\mathbf{m}_{t, a}^{\text{lag}}\cdot\boldsymbol{\sigma})\Big)$$

   - **Unconditional spectral passivity:** Singular values are $\sigma_1(W_{t, a}) \equiv 1$ and $\sigma_2(W_{t, a}) = e^{-2|\eta_a|r} \in (0, 1]$, retaining full Lorentz polarization selectivity while guaranteeing $\|\cos(\theta_a)W_{t, a}\|_2 \le 1$ for all $T \to \infty$ (zero $e^{|\eta|T}$ blow-up!).
   - **Smooth $C^\infty$ evaluation at $r = 0$ and $u = 0$:** Uses $e^{-|u_r|}\cosh(u_r) = \frac{1}{2}(1 + e^{-2|u_r|})$ and exact quartic Taylor series for $e^{-|u_r|}\sinh(u)/u$ when $|u|^2 < 10^{-8}$, preventing `0/0` `NaN`s in forward and backward passes.

3. **Log-Frobenius Rescaled Left-Ordered `O(log T)` Blelloch Scan:**
   The 1-stage beam-splitter recurrence
   $$\psi_{t, a}^{\text{carry}} = (\cos\theta_a\,W_{t, a})\,\psi_{t-1, a}^{\text{carry}} - \sin\theta_a\,\psi_{t, a}^{\text{tap}}, \qquad \psi_{t, a}^{(0)} = \operatorname{norm}_{S^3}\!\Big(\cos\theta_a\,\psi_{t, a}^{\text{tap}} + \sin\theta_a\,W_{t, a}\,\psi_{t-1, a}^{\text{carry}}\Big)$$
   is solved in $O(\log T)$ parallel depth via `parallel_2x2_affine_scan_log_rescaled_ri`, maintaining unit-Frobenius normalized $2\times 2$ transition matrices and unit-norm carry spinors alongside log-scales $(\ell_A, \ell_b)$ (`8.01e-16` parity vs sequential at $T = 2048$; `0` `NaN`s even at adversarial $\eta = 1.2$).

---

### 3. Decoupled Memory: `W = 32` Holomorphic Cubic Kerr + `1H` Test-16 Reflection `M_slow`
Implemented in `DecoupledKerrAndReflectionMemoryV14` acting on the $C_{\text{pub}} = C - C_{\text{priv}}$ public channels:

1. **Short-Range `W = 32` Holomorphic Cubic Kerr Field (Zero Softmax, Fixed Ring Buffer):**
   Covariant local keys/queries/values $(k^{\text{loc}}, q^{\text{loc}}, v^{\text{loc}}) \in \mathbb{C}^{2 m_{\text{loc}}}$ are ray-normalized ($\hat{k}^{\text{loc}}, \hat{q}^{\text{loc}}$) and interfere across a causal sliding ring buffer of width $W = 32$ via an $SU(2)$-invariant cubic optical Kerr nonlinearity with complex loxodromic decay:
   $$\langle \hat{k}_{t-d}^{\text{loc}} \mid \hat{q}_{t}^{\text{loc}} \rangle \;\mapsto\; \mathcal{K}_3(z) = z\,|z|^2, \qquad \Phi_{t, h}^{\text{loc}} = \sum_{d=1}^{W} e^{(-\alpha_{\text{loc}, h} + i\omega_{\text{loc}, h})\,d}\;\mathcal{K}_3\!\big(\langle \hat{k}_{t-d}^{\text{loc}} \mid \hat{q}_t^{\text{loc}} \rangle\big)\,v_{t-d, h}^{\text{loc}}$$
   This gives sharp, phase-sensitive local syntax interference in constant $O(W)$ state bytes without softmax.

2. **Long-Range `1H` Test-16 Reflection-Overwrite Memory `M_slow` ($\beta \in [0, 2]$):**
   - **Pre-Normalized Parameter-Free Holomorphic `Sym²` Keys:** From covariant ray-normalized $\hat{k}_{t, h}, \hat{q}_{t, h} \in \mathbb{C}^{2 m_k}$, form $\mathcal{K}_{t, h} = \operatorname{Sym}^2(\hat{k}_{t, h}) \in \mathbb{C}^{m_k(2m_k + 1)}$ with $\sqrt{2}$ off-diagonal scaling so $\langle \mathcal{K}_s \mid \mathcal{Q}_t \rangle \equiv (\langle \hat{k}_s \mid \hat{q}_t \rangle)^2$ to `1e-16` (`9.31e-17` verified).
   - **Zero-Sigmoid Two-Photon Reflection Born Gate (`Test 16`, $\beta \in [0, 2]$):**
     From ray-normalized gate spinors $(\hat{w}_{t, h}, \hat{u}_{t, h}) \in \mathbb{C}^{2 m_g}$:
     $$p_2 = \big|\langle \hat{w}_{t, h} \mid \hat{u}_{t, h} \rangle\big|^4 \in [0, 1], \qquad \beta_{t, h} = 2\,p_2 \in [0, 2], \qquad \beta_{t, h}^{\text{write}} = \min(\beta_{t, h},\; 2 - \beta_{t, h}) \in [0, 1]$$
     - At $\beta \in [0, 1]$: partial-to-complete projective overwrite ($\beta = 1$ yields **exact `0.0` stale-value ghost** on overwrite!).
     - At $\beta \in (1, 2]$: **Householder reflection** $(I - \beta |\mathcal{K}\rangle\langle\mathcal{K}|)$ with exact singular value $|\,1 - \beta\,| \le 1$ — strictly contractive/unitary ($\sigma_{\max} \le 1$), enabling sign-flip parity and belief inversion while $\beta^{\text{write}} = 2 - \beta$ smoothly shuts off fresh injection at pure reflection ($\beta = 2$)!
   - **Strict Read-Before-Write & Proper-Time DC Forgetting:**
     $$\Phi_{t, h}^{\text{slow}} = \hat{M}_{t-1, h}\,|\mathcal{Q}_{t, h}\rangle, \qquad \Lambda_{t, h} = \exp(-\alpha_{\text{slow}, h}\,\beta_{t, h}^{\text{write}})$$
     $$\hat{M}_{t, h} = \Lambda_{t, h}\,\hat{M}_{t-1, h}\big(I - \beta_{t, h}\,|\mathcal{K}_{t, h}\rangle\langle\mathcal{K}_{t, h}|\big) + \beta_{t, h}^{\text{write}}\,|\mathcal{V}_{t, h}\rangle\langle\mathcal{K}_{t, h}|$$
   - **Zero-`solve_triangular` `2×2` Block-Doubling WY Parallel Scan:**
     Within each chunk of size $B_c \in \{32, 64\}$, the unit lower-triangular WY coupling matrix $T_{\text{wy}} = I + \operatorname{tril}_{-1}(\beta\,\Delta L \odot K K^H)$ is inverted algebraically in $\log_2(B_c)$ stages via recursive `2×2` block-triangular doubling (`invert_unit_lower_tri_block_doubling_ri`), completely avoiding `solve_triangular` and `torch.complex` while matching sequential recurrence to `8.48e-15` across the full $\beta \in [0, 2]$ domain.

   The total Bragg field entering Compartment 1 is $\Phi_t = g_{\text{slow}} C_O^{\text{slow}} \Phi_t^{\text{slow}} + g_{\text{loc}} C_O^{\text{loc}} \Phi_t^{\text{loc}}$.

---

### 4. Direct-Spinor Attractor, 4-Fermion Gross–Neveu `E_GN`, & Zero-Trig Rational `U(2)` Cayley
Implemented in `S3CayleyAttractorV14`, every cavity evolves $C$ unit spinors $\psi_a \in S^3$ ($C_{\text{pub}}$ public + $C_{\text{priv}}$ private microtubule channels) over $K = 3$ ticks strictly downhill on ONE real, global-$SU(2)$-invariant energy functional:

$$E_{\text{tot}}[\psi] = \underbrace{-\sum_{a=1}^{C}\lambda_a^{\text{in}}\operatorname{Re}\langle \psi_a^{(0)} \mid \psi_a \rangle}_{\text{Direct-Spinor Zeeman Battery}} \;\underbrace{-\sum_{a=1}^{C_{\text{pub}}} w_{\phi, a}\operatorname{Re}\langle \Phi_a \mid \psi_a \rangle}_{\text{Direct-Spinor Bragg (kills } v13\text{ bisector!)}} \;-\;\frac{1}{2}\sum_{a \ne b} J_{ab}(\mathbf{m}_a\cdot\mathbf{m}_b) \;-\;\frac{1}{4}\sum_{a \ne b} D_{ab}(\mathbf{m}_{0, a} + \mathbf{m}_{0, b})\cdot(\mathbf{m}_a \times \mathbf{m}_b) \;+\; E_{\text{GN}}[\psi]$$

1. **Why Direct-Spinor Bragg (`v14`) Replaced Rank-2 Hermitian `H_Bragg` (`v13`):**
   In `v13`, coupling via $\psi^\dagger(\Phi\psi_0^\dagger + \psi_0\Phi^\dagger)\psi$ placed the energy minimum halfway along the **bisector** between $\psi_0$ and $\Phi$, preventing $\psi$ from reaching $\Phi$ when $\psi_0 \perp \Phi$ (`0.000` antipodal escape). Coupling directly via $-w_{\phi, a}\operatorname{Re}\langle\Phi_a \mid \psi_a\rangle$ makes $\psi_a^* = \hat{\Phi}_a$ the exact unique global minimum (`Re⟨Φ̂|ψ*⟩ = 1.000000` from antipodal start!).

2. **4-Fermion Gross–Neveu Quartic Interaction $E_{\text{GN}}$ (Replaces Dense FFNs!):**
   Using $R_{\text{GN}}$ learned complex covariant projection pairs $(P_r, Q_r) \in \mathbb{C}^{C}$ (row-norm projected $\le 1.5$) and strictly positive couplings $c_{\text{gn}, r} = \operatorname{softplus}(\text{raw}_r) > 0$:
   $$u_r = \sum_{a=1}^{C} P_{ra}\,\psi_a \in \mathbb{C}^2, \qquad v_r = \sum_{a=1}^{C} Q_{ra}\,\psi_a \in \mathbb{C}^2, \qquad E_{\text{GN}}[\psi] = -\frac{1}{2}\sum_{r=1}^{R_{\text{GN}}} c_{\text{gn}, r}\,\big|\langle u_r \mid v_r \rangle\big|^2$$
   - Because $\langle U u_r \mid U v_r \rangle \equiv \langle u_r \mid v_r \rangle$ for any $U \in SU(2)$, $E_{\text{GN}}$ is **100% globally $SU(2)$-invariant**, purely quartic in $\psi$, has zero biases or activations, and provides exact Wirtinger force:
     $$F_{\text{GN}, a} = -\frac{\partial E_{\text{GN}}}{\partial \psi_a^*} = \frac{1}{2}\sum_{r=1}^{R_{\text{GN}}} c_{\text{gn}, r}\Big(\langle u_r \mid v_r \rangle^*\,P_{ra}^*\,v_r \;+\; \langle u_r \mid v_r \rangle\,Q_{ra}^*\,u_r\Big)$$
   - Verified against `float64` autograd to **`4.48e-16`**.

3. **Zero-Trig Rational `U(2)` Cayley Midpoint Integrator:**
   Given the total Wirtinger force $F_a = -\partial E_{\text{tot}} / \partial \psi_a^*$ at the chordal midpoint $\psi_{\text{mid}, a}$, form the horizontal force $F_{\text{hor}} = F - \langle\psi_{\text{mid}} \mid F\rangle\psi_{\text{mid}}$ and two Hermitian $2\times 2$ generators:
   - Precession generator $\Omega_p = F_{\text{hor}}\psi_{\text{mid}}^\dagger + \psi_{\text{mid}}F_{\text{hor}}^\dagger$ (moves orthogonal to $F$, conserving $E_{\text{tot}}$)
   - Damping generator $\Omega_d = i\big(F\psi_{\text{mid}}^\dagger - \psi_{\text{mid}}F^\dagger\big) + \operatorname{Im}\langle\psi_{\text{mid}}\mid F\rangle\,I_2$ (moves strictly downhill in $E_{\text{tot}}$)
   Combine $H = \frac{\Delta t}{2}(c_p\,\Omega_p + c_d\,\Omega_d)$ with textbook Gilbert prefactors $c_p = \frac{\gamma}{2(1+\alpha^2)}$, $c_d = \frac{\alpha\sqrt{\gamma^2 + 1}}{2(1+\alpha^2)}$, and advance via the closed-form $2\times 2$ Cramer's-rule Cayley map:
   $$\psi_a^{(k+1)} = 2\,(I_2 + i H_a)^{-1}\psi_a^{(k)} - \psi_a^{(k)}$$
   - **Zero `sin`, zero `cos`, zero `exp`, zero `sqrt`**, exact $\|\psi_a^{(k+1)}\|_2 \equiv \|\psi_a^{(k)}\|_2 = 1$ to `1e-16`, and exact $720^\circ$ Larmor sign-flip (`1.57e-16`).

4. **Weight-Tied `SU(2)`-Invariant Born–Gibbs Readout:**
   Project final spinors back via $E_{\text{lift}}^\dagger$, normalize onto $S^3$, and score class prototypes $\phi_v \in (S^3)^{C_{\text{emb}}}$:
   $$\text{logit}_v = \frac{\beta_{\text{temp}}}{C_{\text{emb}}}\sum_{a=1}^{C_{\text{emb}}} w_{\text{out}, a}\,\operatorname{Re}\langle \phi_{v, a} \mid \psi_{t, a}^{\text{out}} \rangle + b_v$$

---

### 5. Complex-Hermitian `MP-2S(p=1/4, rms_graft)` + `WSD` Optimizer
Implemented in `lab/core/optim_mp2s.py` (`HybridComplexMP2SAdamW`), adapting Korobochka's `MP-2S` spectral preconditioner to covariant complex spinor couplings:
- **Paired Complex-Hermitian Slots:** Matching 2D complex matrices `(W_re, W_im)` form a single complex matrix $G = G_{\text{re}} + i G_{\text{im}} \in \mathbb{C}^{m\times n}$ with scale-normalized Hermitian covariance EMAs $L_t = \frac{m}{\|G\|_F^2} G G^H$ and $R_t = \frac{n}{\|G\|_F^2} G^H G$, ensuring **exact $U(1)$ gauge equivariance** `‖Opt(e^{iφ}G) − e^{iφ}Opt(G)‖_∞ = 2.79e-17`.
- **Two-Stage Warm-Started Newton–Schulz ($p = 1/4$):** Maintains $P_{4, L} = \hat{L}^{-1/4} O_L$ and $P_{4, R} = \hat{R}^{-1/4} O_R$ in `complex128` / `float64` (refreshed every 5 steps, `2.89e-15` spectral parity vs `eigh`), applies quintic polar orthogonalization `NS_5` to the whitened Nesterov gradient $\tilde{M} = P_{4, L}^H M_{\text{nes}} P_{4, R}$, unwhitens $U_{\text{mp}} = P_{4, L} U_{\text{pol}} P_{4, R}^H$, and applies exact Frobenius RMS grafting.
- **Strict Parameter Routing:** All 1D physical scalars/angles/rates, embeddings, and readout vectors remain in `AdamW1D` (`0` scalar violations).
- **WSD (`1 − √q`) Schedule:** 5% linear warmup $\to$ 75% constant plateau $\to$ 20% `1 − √q` cooling quench (`min_scale = 0.05`).

---

## Part II — Protocol `v12 / v12.5`: 2D Pure-Physics Hex PDE Engine

Implemented in `lab/core/hex_v12_pure.py`, `lab/core/hex_wall_battery.py`, and `native/hex9_v12_w8a8.cpp`:

### 1. Unified Joint Free Energy on Arbitrary $L \times L$ Hex Lattices
Every board square $x \in \{1, \dots, L^2\}$ holds $C$ unit 3D spin arrows $\mathbf{m}_a(x) \in S^2$ ($C_{\text{pub}}$ public + $C_{\text{priv}}$ private microtubule channels) coupled to $P$ circularly polarized complex scalar wave ponds $(\Psi_p^+, \Psi_p^-) \in \mathbb{C}^N$ and optional Compartment-3 scalar edge bonds $b_e(t) \in [0, 1]$ across all $E_1$ 1-hop edges and $E_2$ 2-bridge quads ($412$ edges on $9\times 9$):

$$E_{\text{tot}}[\mathbf{m}, \Psi, b] = E_{\text{in}} + E_{\text{wb}} + E_{\text{intra}}(J, D, K) + E_{\text{spatial}}(\text{1-hop}, \text{2-bridge}) + E_{\text{pond}}(\Psi^\pm) + E_{\text{bond}}(b_e)$$

- **0-Param Anshelevich Wall-Battery (`hex_wall_battery.py`):** 16-iter PCG solves sparse 1-hop + 2-bridge elliptic wall potentials $(V_R, V_B)$ injected purely inside the Zeeman battery $E_{\text{wb}}$ (zero logit bypass!).
- **Exact $S^2$ Meissner Partition of Unity:**
  $$\rho_\pm(x) = \frac{1}{2}(1 - m_x^2)(1 \pm m_z), \qquad \rho_{\text{emp}}(x) = m_x^2, \qquad \rho_+ + \rho_- + \rho_{\text{emp}} \equiv 1$$
  Friendly stone chains become superconducting conduits while enemy stones ($\mu_{\text{opp}}\rho_\mp$) and empty vacuum ($\mu_{\text{emp}}\rho_{\text{emp}}$) screen rival wave fields.
- **Circularly Polarized Scalar Cavity–Magnon Pond:** $3\times$ smaller and faster than a $\mathbb{C}^3$ vector pond, coupling $\operatorname{Re}(\Psi^\pm) \leftrightarrow H_z$ and $\operatorname{Im}(\Psi^\pm) \leftrightarrow H_y$ with exact $Z_2 \times \text{Transpose}$ symmetry, integrated via `4` sequential 1-sweep incremental Jacobi substeps of the 1st-order complex demodulated wave equation:
  $$(\tau_{d, p} + i\tau_{w, p})\,\partial_t \Psi_p^\pm = -M_p^\pm \Psi_p^\pm + s_p^\pm \qquad (\Delta E_{\text{pond}} \le 0\;\text{unconditionally on every substep!})$$
- **Live Smooth 2-Bridge Vacancy Backreaction:** Each 2-bridge quad $(u, v; c_1, c_2)$ carries smooth vacancy weight $w_e^{\text{vac}}(\mathbf{m}) = \rho_{\text{emp}}(c_1)\rho_{\text{emp}}(c_2)$, generating exact Law-3 variational torque on threatened carrier squares $(c_1, c_2)$ (`grad_m < 6.66e-16`).
- **Rung-5 State-Dependent Living Glia (`use_living_glia=True`):** Local damping $\alpha_a(x, t) > 0$ and precession $\gamma_a(x, t)$ adapt smoothly to local spin coherence $\Phi_{\text{coh}}(x) = \|\bar{\mathbf{m}}(x)\|^2$ and glial intensity $I_{\text{glia}}(x)$, evaluated strictly at $\mathbf{m}_{\text{mid}}$ to preserve exact Lyapunov descent.
- **Two-Scale Micro / Macro (`HexReciprocalMicroMacroV12`):** Supports both parameter-matched `OneWay_NoDetach` (Micro relaxes $K$ ticks, feeds Macro with full end-to-end autograd, zero Macro$\to$Micro physical force) and `Reciprocal_MM` (joint alternating block descent on $E_{\text{joint}} = E_1 + E_2 + E_{12}$).
- **Native C++20 True `W8A8 → INT32` SIMD (`native/hex9_v12_w8a8.cpp`):** Exports compact `2.4–32 KiB` quantized physics binaries integrated with a single-tree PUCT-MCTS engine (`1.05×–1.13×` verified INT8 speedup over FP32 under strict equal-clock budgets).

---

## Part III — Protocol `v15` Architectural Additions (`SU2UnifiedModelV15` & `HexVCycleS3StageV15`)

### 1. Unified `SU(2)` Sequence Engine (`lab/core/su2_unified_v15.py`)
Building on `v14-LM`, `SU2UnifiedModelV15` introduces five pure-physics upgrades while preserving `100%` global `SU(2)` covariance and `0/500` post-training Lyapunov stability:
1. **4-Tap Full-$C$ / Interleaved Covariant Superposition + Passive `SL(2,ℂ)` Waveguide (`Waveguide4TapSL2CV15`):** Extends `v14`'s 3-tap shift to lags $\{0, 1, 2, 3\}$ with interleaved channel visibility across $C_{\text{pub}}$ so every public channel sees all four local lags at matched $2C^2$ parameter count.
2. **`v15-SeedCrystal` `16×16` Fermionic Exclusive Memory `(M_f, G_f)` & Born Silence Firewall:**
   Paired alongside $(H-1)$ chunked-WY bosonic/reflection heads, one compact $16\times 16$ fermionic head enforces two-sided Pauli projection with optional `SU(2)`-commuting holonomy $U_{\text{hol}}$ (solved in $O(\log T)$ parallel depth via two-sided Blelloch scan, `5.80e-16` parity):
   $$P_v = I - b\,|v\rangle\langle v|, \quad P_k = I - b\,|k\rangle\langle k|, \qquad M_t^{(f)} = P_v M_{t-1}^{(f)} P_k + b\,|v\rangle\langle k|, \qquad G_t^{(f)} = P_k G_{t-1}^{(f)} P_k + b\,|k\rangle\langle k|$$
   Readout applies the Born Silence Firewall $g_{\text{sil}}(q) = (\langle q \mid G_{t-1}^{(f)} \mid q\rangle)^2 \in [0, 1]$ (`4.17e-32` on orthogonal unknowns, `1.000` on written keys!) and covariant relativistic field saturation $\tilde{\Phi} = \Phi / \sqrt{1 + \|\Phi\|_2^2 / 4}$ (`100×` echo drift `1.000`, stale reversal ghost `1.55e-16`).
3. **Zero-Gap 2-Level Causal Temporal RG (`W_0 = 16, B = 1` + `W_1 = 16, B = 4` + Nyquist $\Pi_4$) & Flat `W = 32` Control:**
   Pairs fine $B = 1$ Kerr interference with coarse $B = 4$ block-pooled Kerr filtered by an exact FFT Nyquist low-pass projector $\Pi_4$ (`|ω| < π/6`, UV residual `4.97e-16`). *Empirical finding (`Wave 1B`):* flat `W = 32` (`V15B_FlatW32`, `1.8890 bpb`) matched or beat the 2-level RG + Compton stack on 3-epoch `WikiText-2`.
4. **Dynamical Compton Moving Bragg Grating & `656 B` `SO(5) × SU(2)` Gauge-Transport Fiber:**
   Adds a causal $O(\log T)$ scalar Blelloch moving Bragg grating (`E_Compton`, Wirtinger parity `4.44e-16`) plus an optional `656 B` `SO(5) × SU(2)` fiber enabling `99.80%` `S_5` (`L=128`) inside the unified `24.39 KiB` engine.
5. **Continual Growth & Consolidation (`LawBSU2RotorV15` & Monotone `S³` Bessel `I_2/I_1`):**
   - **Law-B Multiplicative `SU(2)` Rotor:** Composes a frozen parent spinor $\psi_p$ with a newborn child spinor $\psi_c$ via $\psi_{\text{out}} = \exp(g_{\text{rot}}\,[\psi_c \psi_p^\dagger - \psi_p \psi_c^\dagger])\psi_p$ initialized at $g_{\text{rot}} = 0$ — guaranteeing **literally `0.0` birth shock**, exact `SU(2)` covariance (`3.33e-16`), and **`+0.00 pp` continual forgetting**.
   - **Overflow-Free Monotone `S³` Bessel Ratio $A_4(\kappa) = I_2(\kappa)/I_1(\kappa)$:** Exact degree-7 Taylor series for $\kappa < 10^{-2}$ spliced smoothly to scaled Bessel identity `i0e/i1e - 2/κ` for $\kappa \ge 10^{-2}$ (`0` `NaN`s at $\kappa = 0$, ODE autograd parity `2.50e-16`).

### 2. Sync-Free Batched Complex-Hermitian `MP-2S` + High-`κ` Hermitian `eigh` Guard (`lab/core/optim_mp2s_v15.py`)
Eliminates `v14`'s per-step host `.item()` synchronizations by grouping equal-shape `(is_complex, m, n)` slots into contiguous 3D `torch.bmm` tensors (`U(1)` equivariance `3.04e-17`, batch-vs-slot parity `9.77e-15`). To prevent coupled Newton–Schulz divergence on stiff `refresh_every = 10` covariances ($\kappa > 2000$), `update_p4_two_stage_ns_batch` enforces the analytic Frobenius bound $\|P_4\|_F \le 4\sqrt{d}$ (since $\lambda_{\min}(\hat{H}) \ge 0.05 \implies \|H^{-1/4}\|_2 \le 2.115$) and automatically falls back to exact `U(1)`-equivariant Hermitian `torch.linalg.eigh` whenever triggered (`1.20e-13` relative error at $\kappa = 2\times 10^4$, yielding **`0 / 4,050` warnings** on `V15B_FlatW32`).

### 3. `v15` Turn-Free `8`-Löwdin V-Cycle & Symplectic `S³` Hex Engine (`lab/core/hex_vcycle_s3_v15.py`, `native/hex9_v15_worldtube_mcts.cpp`)
- **8 Power-of-2 Löwdin-Orthonormalized Analytical Hex Green's Operators:** `7` $C_2$-even, $Z_2\times T$-even operators (`I, A_1hop, A_2br, A_2line, G_Neum, G_Dir_Sum, G_AFM`) + `1` $Z_2\times T$-odd operator (`G_odd = G_NS − G_WE`) orthogonalized in `float64` to exact condition number $\kappa = 1.000$ (`3.16e-13` error).
- **Isometric Tent Kadanoff V-Cycle (`L ↔ 5 ↔ 3`):** $R_{2\text{D}} = R_{1\text{D}} \otimes R_{1\text{D}}$ with $R_{1\text{D}} R_{1\text{D}}^\top = I$ (`1.78e-15` isometry error), mapping both `9×9` and zero-shot `11×11` with exact $C_2$ & $Z_2\times T$ symmetry (`< 4e-16`).
- **Turn-Decoupled Symplectic `S³` BAOAB Geodesic Leapfrog & `fp32` Reversible Replay:** Evolves $(\psi, \Pi) \in TS^3$ with `bz_turn ≡ 0` inside $E_{\text{spin}}$ (`0/500` adversarial $\Delta H \le 0$ violations) and $O(1)$-VRAM `fp32` tangent-reprojected reversible replay (`grad_cos = 1.000000` at $K = 16, 32$), enabling Parent $\to$ Child **Worldtube inheritance** (`K_root = 12`, `K_child = 3` in C++20 AVX2 at **`598.2 b/s`** and `2.28×` more MCTS simulations). *Empirical finding (`Wave 2A`):* 1st-order gyroscopic `γ(m×H)` beat pure-inertial BAOAB by `−28.4%` MSE (`0.08154` vs `0.11385`), and static linear `O_k` hit an `0.08–0.11` MSE wall vs `v12.5`'s spin-blocked PCG (`0.01014`).
