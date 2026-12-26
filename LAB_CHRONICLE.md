# Complete Chronological Research Chronicle (`Protocol v1 → v15` + Offline `v16` Pre-Flight)

> **100% Receipt-Backed Policy:** Every metric below was read programmatically from the verified JSON logs in [`./results/`](./results/) (with `Protocol v16` Audit #4 explicitly labeled as offline CPU `float64` pre-flight proofs — NOT yet GPU-trained). Prior anchors, regressions, null results, post-gate caveats, and audit-caught bugs are preserved verbatim alongside every breakthrough.
>
> **Theoretical Lineage & Credit:** This entire experimental sequence (`v1 → v15`) builds directly on the foundational physics and spinor-computing insights of **Korobochka (`@cirnosad`)** — see his archived paper [`references/Korobochka_2025_Relativistic_Soliton_Mechanics.pdf`](./references/Korobochka_2025_Relativistic_Soliton_Mechanics.pdf) ([DOI: 10.5281/zenodo.18109461](https://doi.org/10.5281/zenodo.18109461)), [`evaccorp/MarsMV4`](https://github.com/evaccorp/MarsMV4), and [`references/README.md`](./references/README.md).

---

## Navigation
- [Protocols `v1 → v5` — Othello "Detective Mode", Wave Atlas & Pre-Reset Era](#protocols-v1--v5--othello-detective-mode-wave-atlas--pre-reset-era)
- [Protocols `v6 → v8.5` — Pure-Physics Reset, Hex Transfer, ComplexWave & Worldtube](#protocols-v6--v85--pure-physics-reset-hex-transfer-complexwave--worldtube)
- [Protocols `v9 → v10` — Leaving the Grid: Lie Gauge Scans & Householder Bragg Memory](#protocols-v9--v10--leaving-the-grid-lie-gauge-scans--householder-bragg-memory)
- [Protocol `v11-Hex` — Beating Korobochka's `9×9` Hex Equal-Clock Reference Curve](#protocol-v11-hex--beating-korobochkas-99-hex-equal-clock-reference-curve)
- [Protocol `v12` — Living Glia, True `W8A8 → INT32`, 3-Seed WFR Falsification & Forensic Audit](#protocol-v12--living-glia-true-w8a8--int32-3-seed-wfr-falsification--forensic-audit)
- [Protocol `v12.5` — Forensic Closure (`OneWay_NoDetach` vs `Reciprocal_MM` & `V11_2` Isolation)](#protocol-v125--forensic-closure-oneway_nodetach-vs-reciprocal_mm--v11_2-isolation)
- [Protocol `v13-Seq` — `100%` `SO(5)` Closure, Purified `SU(2)` Waveguide & First Byte-Level English LM](#protocol-v13-seq--100-so5-closure-purified-su2-waveguide--first-byte-level-english-lm)
- [Protocol `v14-LM` — Direct-Spinor `S³` Cayley, Gross–Neveu `E_GN`, `99.85%` MQAR 8K & `1.941 bpb` English](#protocol-v14-lm--direct-spinor-s-cayley-grossneveu-e_gn-9985-mqar-8k--1941-bpb-english)
- [Protocol `v15` — Unified `SU(2)` Seed-Crystal Engine, `1.889 bpb` English, `0.00 pp` Continual Learning & Hex Worldtube](#protocol-v15--unified-su2-seed-crystal-engine-1889-bpb-english-000-pp-continual-learning--hex-worldtube-4242-runs--3200-c20-mcts-games)
- [Offline `float64` Verified Roadmap (`Protocol v16` Pre-Flight — NOT Yet GPU-Trained)](#offline-float64-verified-roadmap-protocol-v16-pre-flight--not-yet-gpu-trained)
- [Honest Falsifications & Bugs Caught by Independent Audits](#honest-falsifications--bugs-caught-by-independent-audits)

---

## Protocols `v1 → v5` — Othello "Detective Mode", Wave Atlas & Pre-Reset Era

**Receipts:** [`results/e0_e1_results.json`](./results/e0_e1_results.json), [`results/e2_results.json`](./results/e2_results.json), [`results/v2_results.json`](./results/v2_results.json), [`results/v3_results.json`](./results/v3_results.json), [`results/v4_results.json`](./results/v4_results.json), [`results/v5_results/e11_results.json`](./results/v5_results/e11_results.json).

- **Hypothesis:** Can compact spinor-LLG dynamics on $S^2$ spontaneously discover board geometry on $6\times 6$ Othello and transfer zero-shot to unseen $8\times 8$ boards using an order of magnitude fewer parameters than CNN baselines?
- **Verified Outcomes (`v1`):**
  - Baseline `B0_small` (`3,266p`): `6×6` MSE `0.09465`, Top-1 `41.00%`; `B0_32k` (`29,762p`): `6×6` MSE `0.08351`, Top-1 `46.04%`.
  - Detective `A1_LLG__B3` (`3,128p`) cut `6×6` MSE nearly in half to **`0.04934`** (Top-1 `55.91%`), beating overdamped `A1_damp__B3` (`0.05397`) and spontaneously learning Othello's Corner $\to$ C-square / X-square / standing-edge geometry.
  - Zero-shot `6×6 → 8×8`: analytical `A1_LLG__B2_Dirichlet` (`2,114p`) achieved **`0.08088`** `8×8` MSE (`K=3`).

![Figure 1 — Detective B3 Emergent Spatial Couplings](./results/figures/fig1_b3_detective_xray.png)
![Figure 2 — Protocol v3 B5 Layer-1 Wave Atlas](./results/figures/fig2_b5_layer1_atlas.png)
![Figure 3 — Spectral SVD Analysis of Emergent Othello Kernels](./results/figures/fig3_spectroscopy_svd.png)
![Figure 4 — Zero-Shot 8x8 Wave Filmstrip](./results/figures/fig4_8x8_wave_filmstrip.png)

- **Verified Outcomes (`v2 → v5`):**
  - `v2` (`E4b_B4_Mixed_Lyap_MK_3g`, `2,113p`): Mixed Dirichlet+Neumann + Multi-$K$ reached `0.08241` zero-shot `8×8` MSE.
  - `v3` (`V3_3_Waveguide`, `2,319p`): `6×6` MSE `0.05629`, `8×8` MSE `0.09219`; `V3_2_Crossbar` (`2,355p`): `8×8` MSE `0.08803`.
  - `v4` (`V4_4_BipolarCrossbar`, `2,411p`): `6×6` MSE **`0.05254`**, zero-shot `8×8` MSE **`0.07590`**.
  - `v5` (`V5_2_ResHelm` / `V5_3_B7_FullWave`, `2,411p`): `6×6` MSE **`0.05118` / `0.05151`**, `8×8` MSE `0.08172` / `0.08337` vs `V5_4_B7_NoPrecess` (`2,389p`), which collapsed on `8×8` to **`0.11684`**!
  - **Self-Audit Verdict:** Even with strong zero-shot numbers, `v1–v5` still carried neural `tanh`/bias terms inside dynamics. We ordered a total **Pure-Physics Reset** (`CONSTITUTION.md` Law 1) starting in `v6`.

![Figure 5 — Protocol v5 B7 Full-Wave Atlas](./results/figures/fig5_b7_true_wave_atlas.png)
![Figure 6 — Clean Spectral Decomposition](./results/figures/fig6_clean_spectroscopy.png)

---

## Protocols `v6 → v8.5` — Pure-Physics Reset, Hex Transfer, ComplexWave & Worldtube

**Receipts:** [`results/v6_results/v6_results.json`](./results/v6_results/v6_results.json), [`results/v7_results/stage1_results.json`](./results/v7_results/stage1_results.json), [`results/v7_results/stage2_hex_results.json`](./results/v7_results/stage2_hex_results.json), [`results/v8_results/v8_othello_results.json`](./results/v8_results/v8_othello_results.json), [`results/v8_results/v8_hex_results.json`](./results/v8_results/v8_hex_results.json), [`results/v85_results.json`](./results/v85_results.json), [`results/v85_hex_supplement.json`](./results/v85_hex_supplement.json).

- **Protocol `v6` (Pure-Physics Reset):** Stripped every dynamic activation and bias, shrinking models to **`428–522` parameters** (`14/14` pre-gates PASS). `V6_5_Microtubule_PubPriv` (`466p`) achieved `6×6` MSE `0.06313` and `8×8` MSE `0.11391`, beating `B0_32k` (`29,762p`) `62.0%` (`122W/4D/74L`) and `B7_2.4k` `55.25%` (`104W/13D/83L`) at `6×6 0-ply`!

![Figure 7 — Protocol v6 Pure-Physics Space-Time Waves](./results/figures/fig7_v6_pure_physics_waves.png)

- **Protocol `v7` (Othello + First Cross-Game Hex Transfer):**
  - Othello Stage 1: Switching 2D couplings to `Muon` (`V7_2c_DomainBlind_Glia_C16_Muon`, `826p`) dropped domain-blind `6×6` MSE from `0.06517` (`AdamW`) to `0.05993`; `V7_3_GliaMicro_WG_C16` (`830p`) reached `6×6` MSE `0.05036` and `8×8` MSE `0.07526`.
  - Hex Stage 2 (`E19b` exact `5×5 → 7×7`): Uniform wave ponds tunneled through enemy blockers (`HexPhys_Pure_Glia` `810p`: `5×5` `0.4803`, `7×7` `0.7996`), exposing the need for spin-conducting permeability / Meissner screening.

![Figure 8 — Protocol v7 Othello Pure-Physics Victory](./results/figures/fig8_v7_othello_victory.png)
![Figure 9 — Protocol v7 First Cross-Game Hex Topology Waves](./results/figures/fig9_v7_hex_topology_waves.png)

- **Protocol `v8` (Persistent Input Battery + Spin-Conducting Pond + Audit):**
  - Keeping the board plugged in via $E_{\text{in}}$ + spin-conducting permeability dropped `5×5` Hex MSE from `0.4803` to `0.2885` (`HexPhys_V8_SpinCond`, `850p`) and zero-shot `7×7` MSE from `0.7996` to **`0.5475`** (`HexPhys_V8_Thermal`, beating `27.8K` `HexCNN_30k_V8`'s `0.6430`), while an independent code audit caught 5 real math bugs (empty–empty short-circuit, un-detached thermal noise, `diag(J) ≠ 0`, `λ₄‖A‖⁴` local quartic failure, and AdamW-only CNN baselines).

![Figure 10 — Protocol v8 Battery Attractor and Othello](./results/figures/fig10_v8_battery_attractor_and_othello.png)
![Figure 11 — Protocol v8 Hex Superconductor Waves](./results/figures/fig11_v8_hex_superconductor_waves.png)

- **Protocol `v8.5` (Paper-Grade 2D Physics vs Fair `Muon + Dropout` `30K` CNN Controls):**

| Verified `v8.5` Result (`v85_results.json` & `v85_hex_supplement.json`) | Params | Exact Verified Metric |
| :--- | ---: | :--- |
| **`Oth_V85_3_ComplexWave`** (100% Domain-Blind, `0` WG) | **`914`** | `8×8` ZS MSE **`0.08165`** (vs `29,867p` `D4CNN_30k_Muon` `0.13393`); beat `D4CNN_30k_Muon` **`65.0%`** (`127W/6D/67L` `0-ply`) & **`60.5%`** (`119W/4D/77L` `1-ply`) on `8×8`! |
| **Probe A2: Persistent Worldtube Warm-Start** (`A(0) ← β A_prev*`) | `914` | On `8×8` vs `AB_Depth2`: **`32.75%`** (`K=8, β=0, 675.3 b/s`) $\to$ **`44.75%`** (`K=3, β=1.0, 1469.2 b/s`) — **`+12.0` pts at `2.18×` throughput** with zero retraining! *(Honest note: on `7×7` Hex with cold-trained checkpoints, warm-start regressed `36.0% → 17.5–26.0%`.)* |
| **`HexE19b_V85_1_MeissnerPair`** (`Z₂`-conjugate superconductor) | **`822`** | Beat `34×` larger `HexCNN_30k_Muon` (`28,511p`) on zero-shot `7×7` Value MSE (**`0.5244`** vs `0.5412` at `K=8`)! |
| **`HexE19b_V85_3_ComplexWave`** (Trained ONLY on `5×5`) | **`874`** | `7×7` `1-ply`: beat `HexAB_D2` **`62.5%`**, nearly tied `34×` larger `HexCNN_30k_Muon` (**`48.5%`**)! |
| **Probe B (`O(1)` Schwinger Adjoint)** | — | Mid-wave (`K_eq=12`, `fp_res=0.1542`): `rel_grad_err = 0.80537`, `cos = 0.70903` (proving EqProp requires settled attractors, not fixed-`K` transients!). |

![Figure 12 — Protocol v8.5 Verified Paper Physics, ComplexWave & Worldtube](./results/figures/fig12_v85_paper_physics.png)

---

## Protocols `v9 → v10` — Leaving the Grid: Lie Gauge Scans & Householder Bragg Memory

**Receipts:** [`results/v9_seq_results.json`](./results/v9_seq_results.json), [`results/v9/probe_9c_topology.json`](./results/v9/probe_9c_topology.json), [`results/v10/v10_results.json`](./results/v10/v10_results.json), [`results/v10/wave0_tail.json`](./results/v10/wave0_tail.json).

- **Protocol `v9` (First Off-Grid Sequence Failure + Topological Memory Probe 9C):**
  - Diagonal additive memory failed all three sequence benchmarks (`S_5`, `Luma/Neri`, `MQAR`), exposing three missing physical laws: non-Abelian parallel transport, erasable memory, and sharpened key interference.
  - **Probe 9C (`probe_9c_topology.json`):** Complex Ginzburg–Landau topological winding charge $Q_{\text{top}} \in \{-2, -1, 0, +1, +2\}$ retained **`100.0%`** exact discrete memory across **`10,000` noisy steps** at $\sigma \in \{0.02, 0.05, 0.08, 0.12\}$ vs `20.0–21.5%` linear chance, and achieved `100.0%` differentiable write + `1,000`-step hold via `wavefunction_mse_weak_link`!

![Figure 13 — Protocol v9 Off-Grid Spinors & Topological Memory](./results/figures/fig13_v9_offgrid_spinors.png)

- **Protocol `v10` (Exact `O(log T)` Lie Gauge Ladder + Householder Delta-Rule Bragg Memory):**
  - **`10A` Order-120 Binary Icosahedral Group `2I` (`L = 12 → 128`):** **`B10A_2I_Gauge_SU2`** (`15,768p`) achieved **`100.00%`** exact length extrapolation across `L = 12, 16, 32, 64, 128`, whereas Muon Looped Transformers (`20,200p`) collapsed to `1.00%` (`RoPE`) and `0.70%` (`ALiBi`) by `L = 32`!
  - **`10A` Order-120 Symmetric Group `S_5` (`L = 12 → 128`):** `Gauge_SU2` (`1.45%`) and `DiracSU4` (`0.40%` at `L=128`) failed because odd permutations have $\det = -1$; `DiracU4` reached `100.0%` (`L=12`) and `87.0%` (`L=32`) before $U(1)$ trace drift collapsed `L=128` to `0.0%` — motivating `SO(5)` in `v13`!
  - **`10B1` `Luma/Neri` Relational Swap (`T = 64`):** `B10B_LN_Real_Delta` (`20,636p`, `24 KiB` state) hit **`60.00%`** Prefix-Swap and **`93.85%`** Suffix-Only vs `48,968p` `Trans_RoPE_Muon` (`45.70%` / `81.70%`) and `Trans_ALiBi_Muon` (`17.05%` / `57.30%`).
  - **`10B2` `MQAR 512 → 8,192` (`≤ 48 KiB` matched state):** `Additive_1DShift` (`50,220p`) hit **`90.55%`** (`512`) and **`61.96%`** (`8K`, `96.10%` `Local8K`); `Real_Delta` (`33,940p`) hit **`29.65%`** `Long8K` — **`25×`** higher than matched-byte `RoPE` (`1.08%`) and `ALiBi` (`1.17%`)! *(Honest note: `v10` `Kerr_Delta` and `Boltzmann_Delta` collapsed to `1.7–2.1%` due to spinning phase `ω ≠ 0` scrambling content memory!)*

![Figure 14 — Protocol v10 Exact Peierls Gauge Ladder & Delta-Rule Bragg Memory](./results/figures/fig14_v10_gauge_and_delta_bragg.png)

---

## Protocol `v11-Hex` — Beating Korobochka's `9×9` Hex Equal-Clock Reference Curve

**Receipts:** [`results/v11_hex/v11_hex_results.json`](./results/v11_hex/v11_hex_results.json), [`results/v11_hex/phase1_calibration.json`](./results/v11_hex/phase1_calibration.json).

- **Hypothesis:** Can sparse $O(E)$ complex demodulated waves + a 0-param Anshelevich 1-hop/2-bridge Wall-Battery + C++20 PUCT-MCTS beat Korobochka's published `9×9` Hex real-time equal-clock curve (`hex9_p5_v2`, `32.20 KiB` INT8: `78.1% / 65.6% / 68.8%` @ `5 / 20 / 50 ms`)?
- **Verified Outcomes (`200` color-balanced games per cell vs calibrated `19.9K`-sim `Vanilla-RAVE` & `11.5K`-sim `SaveBridge-RAVE`):**

| Model (`v11-Hex`) | Params | INT8 Size | `9×9` MSE | `11×11` ZS MSE | Equal-Clock vs `Vanilla-RAVE` (`5 / 20 / 50 ms`) | Equal-Clock vs `SaveBridge-RAVE` (`5 / 20 / 50 ms`) |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: |
| Korobochka `hex9_p5_v2` *(published ref)* | — | `32.20 KiB` | — | — | `78.1% / 65.6% / 68.8%` | — |
| **`V11_3_MicroMacro_32KB`** | `30,764` | **`32.01 KiB`** | **`0.00845`** | **`0.02347`** | **`84.0% / 82.0% / 75.5%`** | `65.0% / 50.5% / 43.5%` |
| **`V11_2_SparseCW_WallBatt_2KB`** | `2,058` | **`2.43 KiB`** | `0.01557` | `0.03034` | **`76.5% / 84.0% / 80.0%`** | `61.5% / 55.0% / 37.5%` |
| `V11_3_NoPrecess` (`γ ≡ 0` ablation) | `30,620` | `32.01 KiB` | `0.01581` | `0.02745` | *Lost **`71.5%`** (`0-ply`) & **`66.0%`** (`50-sim`) to `V11_3`!* | — |
| `V11_4_HexCNN_32k_Muon` *(no WB)* | `31,200` | — | `0.05916` | `0.07671` | *Lost **`97.5%`** (`195–5`) at `9×9 1-ply` to `V11_3`!* | — |

- **Equal-Sim & Zero-Search Highlights:** `V11_3_int8` beat `SaveBridge-RAVE` **`99.5%`** (`50v50`), **`97.5%`** (`200v200`), **`100.0%` (`200W–0L`) zero-shot on `11×11`** (`50v50`), and **`54.5%`** (`109–91`) at literal **`0-ply` zero search vs `2,000` sims**! INT8 vs FP32 parity on `V11_3` was lossless (`49.0%`, `98–102`).

![Figure 15 — Protocol v11-Hex Equal-Clock Climb vs Korobochka Reference](./results/figures/fig15_v11_hex9_korobochka_climb.png)

---

## Protocol `v12` — Living Glia, True `W8A8 → INT32`, 3-Seed WFR Falsification & Forensic Audit

**Receipts:** [`results/v12/v12_results.json`](./results/v12/v12_results.json), [`results/v12/wave1_12a_summary.json`](./results/v12/wave1_12a_summary.json), [`results/v12/wave2_12b_summary.json`](./results/v12/wave2_12b_summary.json).

- **12A — Clean 3-Seed Falsification of Static-Dataset Discrete WFR Gain-Split Mitosis:**
  - Exact 14-VJP `H_WFR` Cross-Hessian Mitosis passed the `1e-14` birth identity and strict negative curvature theorem `9/9` times — yet **lost decisively** to fixed width `C = 32` at equal FLOPs (`V12A_Grow_WFR_Cryst` `9×9` MSE **`0.01909 ± 0.00058`** vs `V12A_Fixed_EqualFLOP` **`0.01549 ± 0.00042`**, `44.5%` H2H) and tied `V12A_Grow_Random` (`0.01892 ± 0.00024`).
- **12B — True `W8A8 → INT32` Speedup & `2.95 KiB` Living Glia:**
  - `native/hex9_v12_w8a8.cpp` turned `v11`'s `W8A32` overhead into a real **`1.05×–1.13×`** INT8 speedup (`V12B_1_LivingGlia` `492.2` vs `466.8 b/s` 1T; `V12A_Fixed` `430.5` vs `382.0 b/s` 1T).
  - **`2.95 KiB` `V12B_1_LivingGlia`** (`2,312p` — `11×` smaller than `32.2 KiB`) beat Korobochka's reference across all three clocks (**`80.5% / 80.0% / 78.5%`** vs `26.6K`-sim `Vanilla-RAVE`) and beat `SaveBridge-RAVE` **`57.0%`** at `5 ms` (`1.9` vs `1,713` sims; losing at `20 / 50 ms`: `40.0% / 38.0%`).
- **Fair Wall-Battery CNN Control (`V12_HexCNN_32k_WithWB_Muon`, `31,330p`, 3 seeds):**
  - Giving the `31K` CNN the exact same 0-param Wall-Battery inputs let it edge single-stage physics at `9×9 0-ply` (`55%–45%`), yet it still suffered **`3.4×–4.2×` worse global scalar value MSE (`0.05158 ± 0.00026`)** and lost **`82%–89%`** at `9×9 1-ply`!
- **Forensic Audit Catch:** An independent audit caught an accidental `.detach()` in `OneWay_MicroMacro` (`12B_4`), zeroing Stage-1 gradients and invalidating the apparent `Reciprocal_MicroMacro` (`0.01237`) vs `OneWay` (`0.01716`) win — triggering `Protocol v12.5`!

![Figure 16 — Protocol v12 WFR Falsification, Living Glia & True W8A8 SIMD](./results/figures/fig16_v12_living_growing_brain.png)

---

## Protocol `v12.5` — Forensic Closure (`OneWay_NoDetach` vs `Reciprocal_MM` & `V11_2` Isolation)

**Receipts:** [`results/v125/v125_results.json`](./results/v125/v125_results.json).

- **12.5A (`3` Paired Seeds, Mandatory `25/25` Stage-1 `min_grad_norm > 0` Gate + `100%` Post-Gates PASS):**

| Arm (`v12.5A`, `8,612` params, 3 seeds) | `9×9` MSE | `9×9` Top-1 | `11×11` ZS MSE | `11×11` ZS Top-1 | H2H vs `31K` WB-CNN (`9×9` `0p / 1p`) | H2H vs `31K` WB-CNN (`11×11` `0p / 1p`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`V125_OneWay_NoDetach`** | **`0.01014 ± 0.00031`** | **`58.02%`** | **`0.02254 ± 0.00177`** | **`51.30%`** | `50.17%` / **`92.17%`** (`553/600`) | `51.17%` / **`93.50%`** (`187/200`) |
| `V125_Reciprocal_MM` | `0.01175 ± 0.00016` | `57.32%` | `0.02480 ± 0.00221` | `50.42%` | `50.33%` / `89.83%` (`539/600`) | `47.17%` / **`94.50%`** (`189/200`) |

- **Verdict (`12.5A`):** Once `.detach()` was fixed, **`V125_OneWay_NoDetach` cleanly beat `V125_Reciprocal_MM`** on both `9×9` MSE (`0.01014` vs `0.01175`), `11×11` ZS MSE (`0.02254` vs `0.02480`), and `11×11 1-ply` H2H (`Recip vs OneWay`: `43.67%`, `262/600`), while crushing the fair `31,330p` Wall-Battery CNN **`92.17%`** (`9×9 1-ply`) and **`93.50%`** (`11×11 1-ply`) and even edging it at `0-ply` (`50.17%` / `51.17%`)!
- **Verdict (`12.5B`, `3` Seeds on True `V11_2` Anchor):** All four `2K`-param arms clustered tightly (`V125_Anchor_V11_2` `0.01467 ± 0.00050`, `ScalarPond_Static2Br` `0.01474 ± 0.00043`, `C3Pond_Live2Br` `0.01513 ± 0.00055`, **`V125_V11_2_LivingGlia`** `2,154p` **`0.01453 ± 0.00067`**) — proving the `ℂ³ → ℂ` scalar pond pays virtually zero MSE penalty while cutting pond cost `3×`, and Living Glia gives a mild `~1%` MSE edge within 1σ.

![Figure 16b — Protocol v12.5 Forensic Closure](./results/figures/fig16b_v125_forensic_closure.png)

---

## Protocol `v13-Seq` — `100%` `SO(5)` Closure, Purified `SU(2)` Waveguide & First Byte-Level English LM

**Receipts:** [`results/v13_seq/v13_seq_results.json`](./results/v13_seq/v13_seq_results.json), [`results/v13_seq/wave1_summary.json`](./results/v13_seq/wave1_summary.json), [`results/v13_seq/bench_13c.done.json`](./results/v13_seq/bench_13c.done.json).

- **`13A` Exact `S_5` Group Closure (`B13A_S5_Gauge_SO5`, `25,080p`):** Embedding $S_5 \hookrightarrow V_4 \oplus \operatorname{sgn} \subset SO(5)$ achieved **`100.00%`** exact length extrapolation at **`L = 12, 16, 32, 64, 128`** in `12.3s` (`ortho_err = 5.55e-15`, `det_err = 8.66e-15`)!
- **`13B` Purified `SU(2)` Sequence Engine (`100%` `10/10` Post-Gates PASS on Every Arm):**
  - `Luma/Neri` (`8,316p`, `41.25 KiB`): `ProperTime_DC` jumped **`+32.55` pts** over `CoordDC` (`50.85%` vs `18.30%` Prefix-Swap; `82.90%` vs `58.25%` Suffix); `BoltzLocal_Control` (`8,320p`) hit **`78.65%`** Prefix-Swap and **`98.85%`** Suffix!
  - **Honest Failure (`13B` `MQAR`):** Every `v13` pure `SU(2)` arm **collapsed on `MQAR`** (`1.39%–2.25%` at `T=512–8K`; `NoLarmor_Fair` `9.81%`, `BoltzLocal` `9.69%`)! Diagnosis: `v13`'s Rank-2 Hermitian Bragg operator $\Phi\psi_0^\dagger + \psi_0\Phi^\dagger$ trapped states halfway at the bisector between $\psi_0$ and $\Phi$, AND its 2-stage Peierls ring scrambled raw key identity!
- **`13C` Pulsed-NMR `720°` Phase Timing (`bench_13c.done.json`, `3,114p`):** `Restored_720_Larmor` beat `NoLarmor_Fair` and `v9`'s amputated `F_hor` on both `T=24` (`63.15%` vs `56.95%` vs `53.85%`) and zero-shot `T=48` (`54.50%` vs `51.85%` vs `44.70%` exact; `89.2%` vs `85.45%` vs `74.8%` payload).
- **`13` Wave 2 — First Real Natural-Language Test (`WikiText-2` Raw UTF-8 Bytes, `3` Seeds, `1` Epoch = `11.06 MB`):**
  - `V13_LM_SU2_Pure` (`414,088p`, `92.02%` pure `SU(2)` physics, `312 KiB` state): `2.6747 ± 0.0093 bpb` (`T=256`), `2.6982 ± 0.0090 bpb` (`T=2048`) — massively beating `V13_LM_SU2_NoPrecess_Fair` (`3.6660 ± 0.1186 bpb`, **`+0.968 bpb` collapse without precession!**) and beating `GPT_RoPE_1Pass/Loop6` at `T=2048` (`4.869 / 4.782 bpb`, which blew up out-of-context!), **but trailing `GPT_ALiBi_Loop6` (`1.9906 ± 0.0072 bpb`) by `+0.708 bpb`** — directly motivating the `v14-LM` surgical fixes!

![Figure 17 — Protocol v13-Seq Pure SU(2), SO(5) & First Byte-Level English LM](./results/figures/fig17_v13_pure_su2_and_language.png)

---

## Protocol `v14-LM` — Direct-Spinor `S³` Cayley, Gross–Neveu `E_GN`, `99.85%` MQAR 8K & `1.941 bpb` English

**Receipts:** [`results/v14_lm/v14_lm_results.json`](./results/v14_lm/v14_lm_results.json), [`results/v14_lm/B14A_MQ_V14A_Full_ComplexMP2S_WSD__s42.done.json`](./results/v14_lm/B14A_MQ_V14A_Full_ComplexMP2S_WSD__s42.done.json), [`results/v14_lm/V14B_SU2_Full_ComplexMP2S_WSD__s42.done.json`](./results/v14_lm/V14B_SU2_Full_ComplexMP2S_WSD__s42.done.json), [`results/v14_lm/V14B_GPT_ALiBi_Loop6_MP2S_WSD__s42.done.json`](./results/v14_lm/V14B_GPT_ALiBi_Loop6_MP2S_WSD__s42.done.json), [`results/v14_lm/wave2b_seed_crystal_baseline.json`](./results/v14_lm/wave2b_seed_crystal_baseline.json).

- **Hypothesis:** Replacing `v13`'s bisector Bragg operator with Direct-Spinor Bragg + Zero-Trig Rational `U(2)` Cayley, adding `SU(2)`-invariant 4-fermion Gross–Neveu $E_{\text{GN}}$, decoupling `W = 32` Holomorphic Cubic Kerr from `1H` Test-16 Reflection `M_slow` ($\beta \in [0, 2]$), unscrambling the waveguide via 3-tap shift + Lagged Log-Rescaled `SL(2,ℂ)`, and upgrading to Complex-Hermitian `MP-2S + WSD` will simultaneously solve `MQAR 8K` and close the English `bpb` gap by `> 0.7 bpb`.

### Wave 1 (`14A`) — `MQAR 512 → 8,192` Breakthrough (AND Honest `Luma/Neri` + `S_5` Diagnostics)

| Model (`v14A` `MQAR`, Matched Constant State) | Params | State | `T=512` | `T=2,048` | `T=8,192` | `Long8K (>64)` | `Local8K (≤64)` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`V14A_Full_ComplexMP2S_WSD`** (`s42`) | `20,553` | **`20.25 KiB`** | **`99.98%`** | **`99.98%`** | **`99.85%`** | **`99.80%`** | **`99.90%`** |
| `V14A_Full` (Muon, 3 seeds: `s42 / s43 / s44`) | `20,553` | `20.25 KiB` | `99.72% ± 0.18%` | `99.27% ± 0.76%` | `94.37% ± 8.62%` *(84.4 / 99.6 / 99.1%)* | `92.69% ± 10.81%` | — |
| `V14A_NoGN` (Muon, `s42`) | `19,513` | `20.25 KiB` | `99.88%` | `99.85%` | `99.80%` | `99.61%` | `100.00%` |
| `V14A_NoLocalKerr` (Muon, `s42`) | `19,775` | `12.25 KiB` | `99.85%` | `99.76%` | `99.22%` | `98.63%` | `99.81%` |
| `V14A_Beta01_Only` (Muon, `s42`) | `20,553` | `20.25 KiB` | `99.49%` | `99.22%` | `98.34%` | `97.46%` | `99.22%` |
| *Prior anchor: `v13` `SU2_Pure` (`41.25 KiB`)* | *`18,932`* | *`41.25 KiB`* | *`1.39%`* | *`1.56%`* | *`2.25%`* | *`2.15%`* | *`2.34%`* |
| *Prior anchor: `v10` `Trans_ALiBi_Muon`* | *`56,944`* | *`48.0 KiB`* | *`51.42%`* | — | *`50.63%`* | *`1.17%`* | *`99.90%`* |

- **Honest `14A` Regressions & Post-Gate Caveats:**
  - `V14A_Full` (`9,937p`) regressed on `Luma/Neri` (`16.60% ± 0.52%` Prefix-Swap, `59.57% ± 0.64%` Suffix) vs `v13`'s `ProperTime_DC` (`50.85%`) and `BoltzLocal` (`78.65%`), and did not solve `S_5` (`0.8%–1.1%`, confirming `SO(5)` is required for odd-determinant permutations).
  - While `100%` of `v14A` arms passed all `6/6` `float64` pre-gates, post-training Gate `1_antipodal_target` failed its 400-tick escape timeout on trained `V14A` checkpoints (`alpha` trained small on some channels), and `ComplexMP2S_WSD` / `S5` / `NoLocalKerr` triggered discrete-`dt=0.14` quartic `E_GN` Lyapunov overshoots on adversarial states (`3_wirtinger_and_lyapunov` passed `0/500` on all 3 Muon `V14A_Full` MQAR & LN seeds!).

### Wave 2 (`14B`) — Raw UTF-8 English `WikiText-2` (`3` Epochs = `33.18 MB`, `V = 256`)

| Model (`v14B` `WikiText-2` Raw Bytes) | Params | Physics % | State | `T=256` bpb | `T=1024` bpb | `T=2048` bpb | Matched `176 KiB` `T=2048` | `W8A8 Δbpb` (`2048`) | `Q4_0 Δbpb` (`2048`) | `Q4_0` Abs `bpb` (`2048`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`V14B_SU2_Full_ComplexMP2S_WSD`** (`s42`) | `463,785` | **`89.34%`** | **`176.0 KiB`** | **`1.9649`** | **`1.9442`** | **`1.9407`** | **`1.9407`** | **`+0.0011`** | **`+0.1928`** | **`2.0851`** |
| `V14B_GPT_ALiBi_Loop6_MP2S_WSD` (`s42`) | `467,200` | `0.0%` | `3,072 KiB` | `1.8848` | `1.8576` | `1.8530` | `1.8604` | `+0.0035` | `+0.7984` | `2.6036` |
| `V14B_SU2_Full` (Muon, 3 seeds) | `463,785` | `89.34%` | `176.0 KiB` | `1.9826` | `1.9613` | `1.9577` | `1.9577` | `+0.0010` | `+0.1736` | `2.0702` *(s42)* |
| `V14B_GPT_ALiBi_Loop6` (Muon, 3 seeds) | `467,200` | `0.0%` | `3,072 KiB` | `1.8920` | `1.8663` | `1.8619` | `1.8676` | `+0.0014` | `+0.2064` | `2.0191` *(s42)* |
| `V14B_SU2_NoGN` (Muon, `s42`, `6/6` post-pass) | `415,305` | `88.09%` | `176.0 KiB` | `2.0082` | `1.9859` | `1.9822` | `1.9822` | `+0.0007` | `+0.2055` | — |
| `V14B_SU2_NoLocalKerr` (Muon, `s42`) | `410,501` | `87.95%` | `112.0 KiB` | `1.9964` | `1.9748` | `1.9712` | `1.9712` | `+0.0009` | `+0.1843` | — |
| `V14B_SU2_NoPrecess_Fair` (Muon, `s42`, `6/6` post-pass) | `463,785` | `89.34%` | `176.0 KiB` | `1.9800` | `1.9595` | `1.9560` | `1.9560` | `+0.0013` | `+0.1678` | `2.0695` |

- **Key Verified Findings (`v14B`):**
  1. **`-0.758 bpb` Leap Over `v13`:** From `2.6982 bpb` (`v13`) down to **`1.9407 bpb`** (`1.941 bpb`) at `T=2048` in `176.0 KiB` constant state (`17.5×` smaller than GPT's `3,072 KiB` KV cache) — narrowing the gap to full-precision `GPT_ALiBi_Loop6` from `+0.708 bpb` down to `+0.088 bpb` (`+0.080 bpb` at matched `176 KiB` state)!
  2. **`4.14×` `Q4_0` Robustness & Outright 4-Bit Victory Under `MP-2S + WSD`:** Under `MP-2S + WSD`, `GPT_ALiBi_Loop6` suffered massive `Q4_0` outlier fragility (`+0.7984 Δbpb` $\to$ `2.6036 bpb`), whereas `V14B_SU2_Full_ComplexMP2S_WSD` degraded **`4.14×` less** (`+0.1928 Δbpb` $\to$ **`2.0851 bpb`**), **beating `GPT_ALiBi_Loop6_MP2S_WSD` outright by `-0.5185 bpb` in 4-bit quantization** (and `3.18×` less `W8A8 Δbpb`: `+0.0011` vs `+0.0035`)! *(Honest anchor: under standard Muon without MP-2S, `GPT_ALiBi_Loop6` degraded `+0.2080` to `2.0191` vs `SU2_Full` `+0.1712` to `2.0702`.)*
  3. **Clean Causal Ablations:** Removing Gross–Neveu (`NoGN`) hurt English by `+0.0265 bpb` (`1.9822` vs `1.9557`); removing `W=32` Local Kerr (`NoLocalKerr`) hurt by `+0.0155 bpb` (`1.9712` vs `1.9557`); **`V14B_SU2_Full__s42` passed `6/6` post-training `float64` gates `100%`** (`wirtinger_grad_err`, `0/500` Lyapunov, `SU(2)` covariance, scan parity, causality, `720°` Larmor). Interestingly, once `E_GN` + Local Kerr were present on `WikiText-2`, `NoPrecess_Fair` tied `Full` (`1.9560` vs `1.9557`), contrasting sharply with `v13` where `NoPrecess` crashed `+0.97 bpb`.
  4. **Wave 2b "Seed Crystal" Diagnostics (`wave2b_seed_crystal_baseline.json`):** Probed `V14A_Full` on 3 adversarial memory tests: (i) **Belief Reversal:** `85.16%` long-gap overwrite recovery (`4.69%` stale error), but `0.5226` residual cosine ghost in `Φ_slow`; (ii) **100× Echo Stability:** `100×` repeated writes drifted `‖M‖` `1.63×–3.55×` and dropped bystander recall from `100.0%` to `83.4%`; (iii) **Unknown-Key Silence:** unknown queries still yielded `1.23 bits` entropy (vs `6.0` max) and `1.45×` `Φ_slow` norm — directly defining the targets for `Protocol v15`!

![Figure 18 — Protocol v14-LM Gross-Neveu, MQAR 8K & Raw-Byte English](./results/figures/fig18_v14_gross_neveu_and_english.png)

---

## Protocol `v15` — Unified `SU(2)` Seed-Crystal Engine, `1.889 bpb` English, `0.00 pp` Continual Learning & Hex Worldtube (`42/42` Runs + `3,200` C++20 MCTS Games)

**Receipts:** [`results/v15/v15_seq_lm_cont_results.json`](./results/v15/v15_seq_lm_cont_results.json), [`results/v15/v15_hex_grow_mcts_results.json`](./results/v15/v15_hex_grow_mcts_results.json), [`results/v15/wave2c_mcts_arena.json`](./results/v15/wave2c_mcts_arena.json).

- **Hypothesis:** (Track 1) Unify `v14`'s `SU(2)` engine with a `16×16` Fermionic Exclusive head `(M_f, G_f)` + Born Silence Firewall `g_sil`, `656 B` `SO(5)×SU(2)` fiber, 4-tap covariant waveguide, 2-Level Causal Temporal RG (`W_0 = 16, B = 1` + `W_1 = 16, B = 4` + Nyquist $\Pi_4$), dynamical Compton Bragg grating, Sync-Free Batched Complex-Hermitian `MP-2S`, and `Law-B` / Monotone `S³` Bessel continual consolidation to cure `v14` Wave 2b's 3 Seed-Crystal gaps, unify `S_5` + `MQAR`, push raw-byte English past `1.90 bpb`, and achieve zero-replay continual retention. (Track 2) Replace external Hex Wall-Battery PCG with `8` analytical Löwdin-orthonormalized Green's operators ($\kappa = 1.000$) + Isometric Tent V-Cycle + turn-free Symplectic `S³` BAOAB reversible replay for `O(1)`-VRAM growth and C++20 AVX2 Parent $\to$ Child Worldtube MCTS.
- **Constitutional Audit Score:** **`10/10` pre-training `float64` `< 1e-12` gates PASS** across all architectures; **`41/42` runs clean post-training** (`24/25` full post-training gate suites PASS + `17/17` continual/growth runs clean; ONLY `V15A_2I` failed post-Gate 1!).

### Track 1 — `Wave 1A`: Unified `24.39 KiB` `SU(2)` Engine & `v15-SeedCrystal` 3-Probe A/B

| Benchmark / Arm (`Wave 1A`, `24.39 KiB` State) | Params | Post-Gates | Verified Result | Honest Takeaway |
| :--- | ---: | :---: | :--- | :--- |
| **`S_5` (`V15A_Unified`, `s42`, `656 B` `SO(5)×SU(2)` fiber)** | `28,099` | **PASS** | **`100.0%` (`L12`) → `99.95%` (`L64`) → `99.80%` (`L128`)** | Breakthrough unification! Up from `v14`'s `1.1%` inside one `24.39 KiB` `SU(2)` stack. |
| **`MQAR` (`V15A_Unified`, `s44`)** | `31,083` | **PASS** | **`99.93%` (`T512`) → `99.80%` (`T2K`) → `96.04%` (`T8K`)** · `Long8K = 92.27%` | `V15A_NoFermionic` (`29,527p`, `22.02 KiB`): `99.32% / 98.93% / 97.22% / 95.69%`; `v14A ComplexMP2S` (`20.25 KiB`) remains `99.85% T8K` anchor. |
| **`Luma/Neri` (`V15A_Unified`, 3 seeds)** | `17,555` | **PASS** | `PrefixSwap = 17.55% ± 0.22%`, `SuffixOnly = 58.48% ± 0.81%` | **Honest flat ceiling** (`NoCompton 17.65%`, `NoFermionic 16.50%`) vs `v13 BoltzLocal` (`78.65%`); local non-Boltzmann Kerr cannot solve dynamic prefix swap. |
| **`2I` (`V15A_Unified`, `s42`)** | `27,715` | **FAIL** *(sole failure)* | `93.8%` (`L12`) → `49.75%` (`L64`) → `44.15%` (`L128`) | Locked at `SO(3)` `~50%` sign ceiling; triggered Gate 1 (`17/500` adversarial `max_dE = 13.11`, `8` model `max_dE = 9.83`). |

- **`v15-SeedCrystal` 3-Probe A/B (`V14A_Full` → `V15A_NoFermionic` → `V15A_Unified`):**
  1. **Belief Reversal (Long-Gap Overwrite Recovery):** `85.16%` → `89.06%` → **`96.09%`** (`stale_v1_err` cut `~2.8–3×` from `10.94%` on `NoFermionic` to **`3.91%`**; `v14` had `4.69%` stale + `10.16%` other error).
  2. **`100×` Echo Stability (Bystander Recall & Norm Drift):** `83.40%` → `86.23%` → **`91.11%`**; `‖M_f‖` drift tamed from `3.55×` (`v14`) down to **`1.79×` (L0) / `1.44×` (L1)**.
  3. **Unknown-Key Silence Firewall (`g_sil`):** Layer-0 `g_sil_unknown = 0.0407` vs `g_sil_known = 0.0689` (**`−40.9%` ≈ `−41%` suppression**; L0 `phi_silence_ratio` dropped to `0.8602` vs `1.1556` on `NoFermionic` and `1.4469` on `v14`).

### Track 1 — `Wave 1B`: Raw UTF-8 English `WikiText-2` (`V = 256`, `3` Epochs = `4,050` Steps, All Post-Gates PASS)

| Model (`Wave 1B`, `s42`) | Params (`Phys %`) | State | `EP1` `T2K` *(Unconf.)* | `Step 2359` `val256` *(All 4 Live)* | `Step 3033` `val256` *(3 Live)* | `EP3` `T1K` / `T2K` bpb | `W8A8 Δ` (`2K`) | `Q4_0` `2K` (`Δ` / Quant / Full+Δ) | `W4A4` `2K` (`Δ` / Quant / Full+Δ) | Training Status (`MP-2S` Guard) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- | :--- |
| **`V15B_FlatW32`** | `445,569` (**`88.9%`**) | **`184.44 KiB`** | `2.1527` | `2.0943` | `2.0623` | **`1.8828 / 1.8890`** | **`+0.0013`** | **`+0.1840`** / **`2.0635`** / **`2.0730`** | **`+0.2038`** / **`2.0833`** / **`2.0928`** | **Post-patch `eigh` guard: `0 / 4,050` warnings!** |
| `V15B_ArmA_PureBorn` | `445,605` (`88.9%`) | `184.44 KiB` | `2.1574` | `2.0949` | `2.0727` | `1.9804 / 1.9920`* | `+0.0012` | `+0.1957` / `2.1732` / `2.1877` | `+0.2149` / `2.1924` / `2.2069` | *Pre-patch NS freeze @ `step 3592` (`459` skips)* |
| `V15B_ArmB_S3Boundary` | `519,333` (`76.3%`) | `184.44 KiB` | **`2.1369`** | **`2.0782`** | **`2.0583`** | `2.0226 / 2.0312`* | **`+0.0000`** | `+0.1569` / `2.1780` / `2.1881` | `+0.1702` / `2.1913` / `2.2014` | *Pre-patch NS freeze @ `step 3232` (`819` skips)* |
| `V15B_NoCompton` | `445,221` (`88.9%`) | `183.69 KiB` | `2.1472` | `2.0896` | *frozen* | `2.0551 / 2.0664`* | `+0.0011` | `+0.1643` / `2.2181` / `2.2307` | `+0.1761` / `2.2299` / `2.2425` | *Pre-patch NS freeze @ `step 2401` (`1,650` skips)* |
| *`v14B` Anchor: `GPT_ALiBi_Loop6 MP2S`* | *`467,200` (`0.0%`)* | *`3,072 KiB` (`176 KiB` m.)* | — | — | — | *`1.8576 / 1.8530` (`1.8604` m.)* | *`+0.0035`* | *`+0.7984` / `2.6036` / `2.6588`* | — | *Matched-state FP32 = `1.8604`* |

- **Key Verified Findings (`Wave 1B`):**
  1. **`−0.809 bpb` Cumulative Pure-Physics Gain (`v13 → v15`):** `V15B_FlatW32` (`88.9%` pure covariant `SU(2)`, `0` MLP/Norm/RoPE/Softmax, `S_act = 2.006 / 2.000`) dropped from `2.6982` (`v13`) $\to$ `1.9407` (`v14`) $\to$ **`1.8828 T1K / 1.8890 T2K bpb`** (`bins`: `0–255 = 1.9150`, `256–1023 = 1.8826`, `1024–2047 = 1.8873`), closing within **`0.029 bpb`** of matched-state `GPT_ALiBi_Loop6 MP2S` (`1.8604`) in FP32 while crushing it by **`−0.586 bpb` in 4-bit `Q4_0`** (`2.073 vs 2.659` full+Δ; `2.0635 vs 2.6036` quant slice; **`4.34×` lower `Q4_0` degradation**) and hitting **`W8A8 Δ = +0.0013`** (`V15B_ArmB_S3Boundary = +0.0000` exact!).
  2. **Pre-Patch `MP-2S` High-`κ` Drift & Exact Unconfounded Ablations:** On `ArmA / ArmB / NoCompton` (launched before the `‖P4‖_F ≤ 4√d` + Hermitian `eigh` fallback patch), coupled Newton–Schulz at `refresh_every = 10` drifted on stiff high-`κ` covariances and tripped the non-finite gradient skipper at steps `3592 / 3232 / 2401`, freezing their late-WSD updates. Preserving the exact **unconfounded pre-freeze checkpoints** (`EP1`, `step 2359`, `step 3033`, `step 3370`: `FlatW32 2.0130` vs `ArmA 2.0187`) proves cleanly that **neither dynamical Compton nor `W_1` Temporal RG added gain over simpler `FlatW32` on 3-epoch `WikiText-2`**, and the `‖P4‖_F ≤ 4√d` + `eigh` guard (`1.20e-13` at $\kappa = 2\times 10^4$) permanently eliminated the freeze (**`0 / 4,050` warnings** on `FlatW32`).

### Track 1 — `Wave 1C`: Continual Learning (`3` Seeds, **`0` Replay Buffer**)

| Continual Arm (`Task A → B → C`, `0` Replay Buffer) | Params | After `A` (`A` Acc) | After `B` (`A` Acc — Mid-Seq) | After `C` (`A` Acc) | `Task A` Forgetting ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Cont_Naive_MP2S` | `17,555` | `60.87% ± 27.60%` | `2.20% ± 2.84%` *(s43: `5.4%`)* | `48.17% ± 26.86%` | `12.70% ± 3.75%` |
| **`Cont_Monotone_S3Bessel_Sleep`** *(Zero-Data FDT Sleep)* | `17,555` | `49.77% ± 32.07%` | **`12.27% ± 17.38%`** (**`5.6×`**; s43: **`32.2%` = `6.0×`**) | `38.77% ± 27.99%` | `11.00% ± 5.20%` |
| **`Cont_LawB_FrozenGrowth`** *(Law-B `SU(2)` Rotor)* | `17,571` | `53.57% ± 41.36%` | **`53.57% ± 41.36%`** *(s43: **`99.8%`**)* | **`53.57% ± 41.36%`** *(s43: **`99.8%`**)* | **`+0.00 pp` (`0.00% ± 0.00%`, `3/3` seeds!)** |

![Figure 19 — Protocol v15 Unified SU(2) Sequence, Raw-Byte English & Continual Learning](./results/figures/fig19_v15_unified_seq_lm_cont.png)

### Track 2 — `Waves 2A–2C`: Hex `8`-Löwdin V-Cycle, Symplectic `S³`, Law-B Growth & C++20 AVX2 Worldtube MCTS

- **`Wave 2A` (`12/12` Post-Gates PASS) — Gyroscopic `γ(m×H)` Beats Pure-Inertial BAOAB, Static `O_k` Hits `0.08–0.11` MSE Wall:**

| `Wave 2A` Arm (`3` Seeds Each) | Params / INT8 | `9×9` MSE ↓ | `9×9` Top-1 ↑ | `11×11` ZS MSE | `K`-Sweep `9×9` (`K=6 / 12 / 24 / 32`) | Worldtube (`Cold12 / Warm3 / Cold3`) |
| :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| **`V15H_NoSymplectic_1stOrder`** *(Gyroscopic `γ(m×H)`)* | `4,184p` / `4.09 KiB` | **`0.08154 ± 0.00175`** (**`−28.4%`**) | **`44.52%`** | `0.18887` | `0.1046 / 0.0815 / 0.3417 / 0.6531` | **`0.0765 / 0.0833 / 0.2969`** |
| `V15H_ArmB_BoundaryFiLM` *(Symplectic `S³`)* | `8,396p` / `8.20 KiB` | `0.10682 ± 0.00322` | `42.55%` | **`0.17093`** | `0.1610 / 0.1068 / 0.7522 / 1.0923` | `0.0972 / 0.1031 / 0.4210` |
| `V15H_ArmA_PureLinear` *(Symplectic `S³`)* | `4,160p` / `4.06 KiB` | `0.11385 ± 0.00237` | `39.78%` | `0.18261` | `0.1937 / 0.1139 / 0.9276 / 1.1986` | `0.1071 / 0.1165 / 0.3504` |
| `V15H_FixedK12_NoWarm` *(No Rand-`K` / No Warm)* | `4,160p` / `4.06 KiB` | `0.09705 ± 0.00200` | `43.70%` | `0.18551` | `0.4716 / 0.0971 / 0.9114 / 0.9785` | `0.0910 / 0.3270 / 0.4440` |

  - **Clean Falsifications in `Wave 2A`:** (1) Static linear `8`-Löwdin Green's operators `O_k` hit an `0.08–0.11` MSE floor vs `v12.5`'s spin-blocked Wall-Battery PCG (`0.01014`) because static `O_k` matrices tunnel right through enemy blocker stones! (2) Pure-inertial BAOAB overshot badly at `K = 24 / 32` (`0.93–1.20` MSE) and lost by `+28.4%` MSE to 1st-order gyroscopic `γ(m×H)`. (3) Training without randomized-`K` and warm-start (`FixedK12_NoWarm`) collapsed warm-start `K = 3` (`0.3270` vs `0.1165` on `ArmA`).
- **`Wave 2B` — 3-Stage Frozen-Cache Law-B Growth (`O(1)` VRAM Confirmed, Static Depth Falsified):**
  - `Grow_Stage1_Solo` (`4,160p`, 3s): `0.11793 ± 0.00174` (`977.0 MB` VRAM).
  - `Grow_3Stage_FrozenCache_LawB` (`11,856p`, 2s, exact `0.0` birth shock): `0.11042 ± 0.00185` (`s42`: `0.10911`, **`971.7 MB`** constant `O(1)` VRAM!) — **tied** `Grow_Ablation_InputOnly` (`0.10935`, `989.9 MB`) and trailed `Grow_Control_JointE2E_3Stage` (**`0.07247 ± 0.00093`**, `1,133.2 MB`, `3×` FLOPs). Confirms frozen Law-B growth is strictly for **`0.00 pp` continual retention**, not replacing joint depth on static i.i.d. datasets.
- **`Wave 2C` — Native C++20 AVX2 Worldtube MCTS (`3,200` Equal-Clock Games):**
  - **Engine Speedup Proven:** `Warm K = 3` hit **`598.2 b/s`** (`ArmB`, vs `255.5 b/s` `K = 12`; `ArmA`: `592.6` vs `255.7 b/s`) and delivered **`2.28×` more C++ simulations** at `50 ms` (`ArmB_WT: 23.9` sims vs `ArmB_Cold: 10.5` sims).
  - **Honest Playing Strength:** Capped by the static-`O_k` `0.104` MSE wall — `ArmB_WT` scored `54.0% / 46.0% / 38.5%` vs `Vanilla-RAVE` and `38.5% / 15.0% / 6.5%` vs `SaveBridge-RAVE` (`5 / 20 / 50 ms`, `9×9`), and `33.0%` vs `Vanilla-RAVE` / `18.0%` vs `SaveBridge-RAVE` on zero-shot `11×11` (`20 ms`). Combining `v15`'s Worldtube MCTS architecture with `v12.5`'s spin-blocked PCG (`0.01014` MSE) is the clear next step for Hex strength.

![Figure 20 — Protocol v15 Hex 8-Lowdin V-Cycle, Growth & Worldtube MCTS](./results/figures/fig20_v15_hex_vcycle_grow_mcts.png)

---

## Offline `float64` Verified Roadmap (`Protocol v16` Pre-Flight — NOT Yet GPU-Trained)

> **Strict Label:** Every result in this section comes from **Carbon Offline `float64` Audit #4** — executed `100%` offline on CPU in `torch.float64` / `torch.complex128` (`0` GPU training runs yet). These pre-flight proofs determine what enters `Protocol v16` and what is killed before spending GPU compute.

| Probe | Mechanism Audited | Pre-Flight Verdict | Verified Offline `float64` Finding |
| :--- | :--- | :---: | :--- |
| **`16.1A`** | `60%` Fog-of-War `9×9` Hex Active Glancing (`B=8` glances, `0` retraining on `v12.5`) | **PATCH** | Killed unweighted `χ_FDT` (`10.9%` Top-1) & `r_+` (`10.9%`) due to the **Deep-Fog Dead-Corner Trap** (unpinned `λ_in = 0` corners fluctuate most). **`0`-param Rayleigh–Thomson bottleneck energy `u_even(x)`** hit **`26.56%` Oracle Top-1 / `32.81%` Self Top-1 / `0.16319` Self MSE** (**`+10.94 pp`** over `Center-First` `15.62%` / `0.2541` Self MSE, `9.38%` Random)! |
| **`16.1B`** | Zero-Shot Pure-Physics Hex Abduction (`-∂(E_tot + E_clamp)/∂s_0`, `0` retraining) | **KILL** | **Caught a `92.67%` Monotone-Red Mirage!** Linear `-V_hat` scored `92.7%` when all 3 hidden stones were Red only because Hex is monotone (`∂V/∂s_0 ≥ 0`). On an un-cheatable **Balanced 3-Class (`1 Red, 1 Empty, 1 Blue = 33.3%`)** test, `-V_hat` collapsed to **`37.67%`** (`90% R / 17% E / 6% B`), continuous relaxation collapsed to `42.33%` (`84%` Empty self-energy bias), and discrete `27`-state `E_tot` reached only **`49.0%`**. |
| **`16.1C`** | Active-Query `Luma/Neri` (`1 - g_sil(q)` on `16×16` `G_f`, `30` noisy fillers) | **KEEP + PATCH** | **`100.0%` (`400/400`)** missing-entity query precision & **`7.5% → 100.0%` QA rescue** (vs `25.5%` random queries) **iff entity projections are tied (`CQ_f ≡ CK_f`)**; untied `CQ_f ≠ CK_f` collapses precision to `26.5%`. |
| **`16.2`** | `ADM Equilibrium Valve` Adaptive Halting (`Hex` + saved `V14B` English LM) | **PATCH** | Caught **inverted** `|ΔE_k|/(|E_k|+1)` on Hex (`r = −0.674`, **`AUROC = 0.1069`**, `12.0` ticks Easy vs `5.6` Hard!). Fixed via **`max_x r_+(x, k)` on 2D Hex (`AUROC = 0.8425`)** and **Born–Gibbs `‖P_k − P_{k-1}‖_1` on 1D LM (`AUROC = 0.8187`, `2.48×` larger on hard bytes)**, paired with mandatory **`Randomized-K` training** (fixed-`K=3` `V14B` degrades `2.70 → 7.32 bpb` at `K=10`). |
| **`16.3`** | Zero-Replay Online Wake/Sleep (`5` Days × `4` Facts = `20` > `16×16` Rank, `0` Buffer) | **KEEP + 2 PATCHES** | `Fast M_f` alone = `0.0%` Day-1 / `51.0%` tot; `No-Bessel` = `0.0% / 24.0%`; `Isotropic Bessel` = `95.0% / 22.0%` (frozen!). **Power-sharpened `(G_d^{(f)})^2 z` dreams (`12×–148.6×` filler noise suppression) + Directional Key-Metric `S³` Bessel `K_cort` (`2 KiB`)** hit **`90.0%` Day-1 / `82.0%` tot** (**`100.0%` `20/20`** with odd-degree Cubic-`SU(2)` slow cortex!). Proved **Even-Degree `Sym²` Dream Cancellation No-Go Theorem** ($\mathbb{E}[v_{\text{dream}}\otimes\operatorname{Sym}^2(q)^*] \equiv 0$). |
| **`16.4`** | Compact Unitary Dirac `S⁷` (`SU(4)`) Cavity vs. Iso-Byte Pauli `S³` | **KILL** *(1D/Cavity)* | Clean `6/6` `1e-14–1e-16` math (`0/8,000` Lyapunov viols, `9.28e-14` `10,000`-step unnormalized drift), **but iso-byte/iso-param Pauli `S³` swept `4–0`**: Dual-Regime (`0.409 vs 0.439`), Causal Scattering (`0.430 vs 0.452`), Micro-MQAR (`37.0% vs 29.0%`), Micro-LN (`25.7% vs 22.6%`). Bispinors cut exchange pairs `4×` (`28 vs 120`), raise crest factor `2.00× → 2.83×`, and duplicate our Weyl `θ_a` mass coin. |

---

## Honest Falsifications & Bugs Caught by Independent Audits

Science progresses as much by killing appealing ideas and catching our own bugs as by positive wins. Every item below was caught by our `float64` `1e-12` gates, controlled ablations, or hostile independent code audits:

| # | Falsified Idea or Caught Bug | Protocol | Exact Root Cause | Verified Outcome / Resolution |
|---:| :--- | :---: | :--- | :--- |
| **1** | **Local quartic "soliton" `λ₄‖A‖⁴`** | `v8` | Defocusing local saturation violates Derrick's theorem, adds polychromatic distortion, and triples solves. | Removed; replaced by Eq. 155 complex demodulated wave pond. |
| **2** | **Unplugged input board at `t=0`** | `v7` | Setting `m(0)=s_0` without persistent $E_{\text{in}}$ washed out the board by `K=20`. | Always anchor via persistent Zeeman battery $E_{\text{in}}$. |
| **3** | **Uniform wave pond on Hex** | `v7` | Uniform Laplacian tunneled straight through enemy blocker stones (`0.7996` `7×7` MSE). | Added $S^2$ Meissner `ρ_±` screening (`0.5244` `7×7` MSE in `v8.5`). |
| **4** | **Empty–Empty `+1` short-circuit** | `v8` | `m_i · m_j = (+x)·(+x) = +1` made empty space a superconductor! | Multiplied by matter density $\rho_{\text{mat}} = 1 - m_x^2 \equiv 0$ on empty squares. |
| **5** | **Un-detached Brown FDT thermal noise** | `v8` | Autograd saw $\sigma_{\text{th}}(\alpha)$ and collapsed $\alpha \to 0.037$ to mute training noise! | `.detach()` kinetic coefficients inside $\sigma_{\text{th}}$ + exact $1/(c_p^2+c_d^2)$. |
| **6** | **Non-zero `diag(J_self)`** | `v8` | $J_{aa}\|\mathbf{m}_a\|^2 = J_{aa}$ smuggled gauge-trivial bias shifts into `m·H`. | Strictly enforce $\operatorname{diag}(J) \equiv 0$ in `float64` gates. |
| **7** | **Undamped parallel 4-sweep Jacobi** | `v11` | Violated discrete Lyapunov ($\Delta E = +5\times 10^{-3}$). | Replaced with 4 sequential 1-sweep incremental substeps ($\Delta E < 0$ to `1e-16`). |
| **8** | **Wrong Lie group for `S_5` (`SU(2)` / `SU(4)` / `U(4)`)** | `v9–v10` | Odd `S_5` permutations have $\det = -1$ (unreachable in `SU(4)`), and `U(4)` drifted via $U(1)$ trace phase. | Embedded $S_5 \hookrightarrow V_4 \oplus \operatorname{sgn} \subset SO(5)$ $\implies$ **`100.00%`** at `L=128` (`v13A`) & `99.80%` unified (`v15`). |
| **9** | **Spinning phase `ω ≠ 0` in `M_slow`** | `v10` | Unknown filler gaps / write counts scrambled content retrieval (`1.7%` MQAR). | Pinned $\omega_{\text{slow}} \equiv 0$ (`ProperTime_DC`: $\exp(-\alpha\beta)$). |
| **10** | **`U_a U_a† ≡ I_2` beam-splitter cancellation** | `v13` pre | Wrapping input with `U†` and output with `U` canceled `U` to `2.29e-16` (`0` gradient!). | Placed state-covariant link $W_{t, a}$ directly on the carry link. |
| **11** | **Duplicate `η` in `sinc` + right-ordered Blelloch** | `v13` pre | Exploded norm to `2.93e+14` and gave `0.895` non-Abelian scan error! | Signed-safe `x = η r`, left-ordered `Ac[:, step:] @ Ac[:, :-step]` (`4.97e-16`). |
| **12** | **Read-After-Write `M_t |Q_t⟩`** | `v13` pre | Querying after Householder erasure self-erased memory (`cos = -0.996`!). | Enforced strict Read-Before-Write `M_{t-1}|Q_t⟩` (`cos = +1.000`). |
| **13** | **Static-dataset discrete WFR Mitosis (`12A`)** | `v12` | Clean 3-seed falsification: lost to Equal-FLOP fixed width (`0.01909` vs `0.01549` MSE, `44.5%` H2H). | Fixed width wins on static single-task runs; reserve mitosis for continual growth. |
| **14** | **`.detach()` bug in `12B_4` `OneWay_MicroMacro`** | `v12` | Zeroed gradients on `23/25` Stage-1 tensors, creating a fake `-27.9%` `RecipMM` win! | Fixed in `v12.5A` with mandatory `min_grad_norm > 0` gate $\implies$ **`OneWay_NoDetach` won (`0.01014` vs `0.01175`)**! |
| **15** | **Fixed-`K` Stopwatch Trap** | `v12 / v15` | Fixed-`K` BPTT catches transient waves (`v12` Top-1 `59% → 0.39%` at `K=32`; `v14B` `2.70 → 7.32 bpb` at `K=10`; `v15` `FixedK12_NoWarm` `wt_warm3 = 0.3270`). | Train with `Randomized-K` + warm-start + fixed-point torque contraction `λ_fp r_+(K)`. |
| **16** | **Rank-2 Hermitian Bragg bisector trap** | `v13` | `Φ ψ_0† + ψ_0 Φ†` trapped spinors halfway between `ψ_0` and `Φ`, collapsing `v13` MQAR to `1.4–2.3%`! | Replaced with Direct-Spinor Bragg (`v14`) $\implies$ **`99.85%` MQAR 8K**! |
| **17** | **Quartic `E_GN` discrete-`dt` overshoot & `Luma/Neri` flat ceiling** | `v14–v15` | Large `E_GN` couplings caused `5–16` `ΔE > 0` ticks in `v14A`; non-Boltzmann local Kerr locked `Luma/Neri` at `16.6–17.55%` (`v13 BoltzLocal = 78.65%`). | `v15` contraction caps achieved `0/500` on `41/42` runs (only `2I` failed Gate 1); `Luma/Neri` needs tied `CQ_f ≡ CK_f` / Boltzmann local readout. |
| **18** | **Wave 2b Seed-Crystal Gaps (`v14`)** | `v14` | `V14A_Full` retained `0.52` stale ghost, `3.55×` `‖M‖` echo drift (`83.4%` bystander), `1.45×` unknown norm. | Cured in `v15` via `16×16` `(M_f, G_f)` $\implies$ **`96.09%`** reversal, **`91.11%`** `100×` echo, **`−41%`** L0 unknown `g_sil`. |
| **19** | **Pre-patch `MP-2S` high-`κ` coupled-NS drift** | `v15` | At `refresh_every = 10`, coupled NS drifted on high-`κ` covariances and froze `ArmA / ArmB / NoCompton` at steps `3592 / 3232 / 2401`. | Permanently fixed via `‖P4‖_F ≤ 4√d` + Hermitian `eigh` fallback (`1.20e-13` @ `κ = 2e4`) $\implies$ **`0 / 4,050` warnings** on `FlatW32` (`1.8890 bpb`). |
| **20** | **Compton & `W_1` Temporal RG on 3-ep `WikiText-2`** | `v15` | Neither dynamical Compton nor `W_1` coarse RG beat simpler `FlatW32` across unconfounded `EP1 / step 2359 / step 3033 / step 3370` checkpoints. | Keep `FlatW32` (`1.8828 T1K / 1.8890 T2K`) as the clean baseline; re-test multi-scale RG only at much longer horizons. |
| **21** | **Static `8`-Löwdin `O_k` Hex tunneling & pure-inertial BAOAB overshoot** | `v15` | Static linear Green's matrices `O_k` tunnel through enemy blockers (`0.08–0.11` MSE vs `v12.5` PCG `0.01014`), and inertial BAOAB overshot at `K=24/32` (`0.93–1.20`) losing to gyroscopic `γ(m×H)` (`−28.4%`). | Keep `v12.5` spin-blocked PCG + 1st-order gyroscopic LLG as the Hex accuracy core; port Worldtube MCTS onto it. |
| **22** | **Frozen-Cache Law-B growth on static i.i.d. Hex (`Wave 2B`)** | `v15` | `3-Stage Frozen-Cache` (`0.11042`, `s42: 0.10911`) tied `InputOnly` (`0.10935`) and trailed `JointE2E` (`0.07247`). | Frozen Law-B is strictly for **`+0.00 pp` continual retention** (`Wave 1C`), not replacing joint depth on static i.i.d. data. |
| **23** | **Zero-Shot Hex Abduction `92.67%` mirage & inverted `|ΔE|/E` halting** | `v16` pre | Monotone Red-only test hid `37.67%` balanced 3-class collapse; `|ΔE_k|/(|E_k|+1)` inverted on Hex (`AUROC = 0.107`). | Killed zero-shot abduction; locked `max_x r_+(x,k)` (`0.843`) & `‖P_k−P_{k-1}‖_1` (`0.819`) + `u_even(x)` fog eye (`+10.94 pp`). |
| **24** | **Compact Dirac `S⁷` (`SU(4)`) `0–4` vs Iso-Byte Pauli `S³` & `Sym²` Dream Cancellation** | `v16` pre | Grouping `C` spinors into `C/2` bispinors cut exchange pairs `4×` & raised crest factor `2.00→2.83×`; even-degree `Sym²(-q) = +Sym²(q)` zeros out odd-parity dreams ($\mathbb{E} \equiv 0$). | Killed 1D/cavity Dirac `S⁷`; locked odd-degree Cubic-`SU(2)` slow cortex + `(G_d^{(f)})^2 z` dreams (`100.0%` `20/20` offline). |
