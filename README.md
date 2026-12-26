# Spinor Physics Lab (`v0.2` · Protocols `v1 → v15` + Offline `v16` Pre-Flight)

> **Pure-Physics Spinor Computing Lab — Differentiable Variational Physics Models Trained with Gradient Descent.**
>
> Built out of curiosity and love for physics and science. Zero interior MLPs. Zero `ReLU`/`SiLU`/`tanh`/`sigmoid` inside dynamics. Zero `LayerNorm`/`RMSNorm`. Zero `softmax` attention. Every model evolves norm-locked geometric spinors ($\mathbf{m} \in S^2$ or $\psi \in S^3 \subset \mathbb{C}^2$) coupled to continuous wave or holographic Bragg fields strictly downhill on ONE joint free energy $E_{\text{tot}}$, verified in `float64` to `< 1e-12`.

[![Constitutional Verification](https://img.shields.io/badge/float64_gates-7%2F7_1e--12_PASS_(12s_CPU)-2ea44f)](#quickstart-3-lines)
[![Receipts](https://img.shields.io/badge/benchmarks-100%25_JSON_receipt--backed-0969da)](./results/)
[![License](https://img.shields.io/badge/license-MITNC--NoClaude--NoOpenAI_(Source--Available)-d73a49)](./LICENSE)

---

## Why This Lab Exists, Credit & How It Runs

This project started from a simple scientific curiosity: *if you throw away standard deep-learning building blocks and write down an honest physical system—exact symmetries, one variational energy functional, gyroscopic precession, continuous wave media, and discrete energy conservation—what can gradient descent discover when it is only allowed to tune the physical constants?*

### Foundational Credit — Korobochka (`@cirnosad`)
**All of the research in this repository is directly inspired by and built upon the foundational physics and computing insights of [Korobochka (`@cirnosad`)](https://cirno.substack.com)** — including his open-access physics paper, ***Relativistic Soliton Mechanics*** ([DOI: 10.5281/zenodo.18109461](https://doi.org/10.5281/zenodo.18109461), archived locally in [`references/Korobochka_2025_Relativistic_Soliton_Mechanics.pdf`](./references/Korobochka_2025_Relativistic_Soliton_Mechanics.pdf)), and his native-$S^2$ spinor engineering and `MP-2S + WSD` optimizer in [`evaccorp/MarsMV4`](https://github.com/evaccorp/MarsMV4). Specifically, his insights on norm-locked spinor dynamics, continuous-medium wave fields (London/Meissner screening & complex demodulated envelopes), the bra–ket holographic Bragg equality, the `hex9_p5_v2` `9×9` Hex equal-clock yardstick, and `MP-2S` optimization directly guided Protocols `v1 → v15` (full attribution and BibTeX in [`references/README.md`](./references/README.md)).

### Controlled Multi-Agent Research Workflow
To explore these physics ideas rapidly without sacrificing mathematical cleanness, the lab runs as a tightly controlled **multi-agent research workflow** with hard verification gates:
- **Physics First, Gradient Descent Second:** Every operator is derived from variational calculus and symmetry groups ($D_4$, $C_2$, $Z_2$, $SU(2)$, $SO(5)$, $SL(2,\mathbb{C})$), then checked against finite differences and sequential references to `< 1e-12` in `float64` before and after training.
- **Controlled Agent Swarm Engineering:** Distinct autonomous agents handle parallel lanes—derivation, GPU sweep orchestration, hostile `float64` counterexample auditing, and read-only archival publishing—separated by strict workspace isolation and automated hygiene checks (`scripts/check_clean.sh`).
- **Radical Honesty Over Hype:** Independent audits caught real bugs (`.detach()` zero-gradient errors, Blelloch ordering mistakes, Bragg bisector traps, high-`κ` `MP-2S` drift) and clean falsifications (static-dataset WFR mitosis, static-`O_k` Hex tunneling, pure-inertial BAOAB overshoot, zero-shot Hex abduction mirage, 1D Dirac `S⁷` `0–4` vs Pauli `S³`). Every falsification and caught bug (**24 total across `v1 → v15` + offline `v16` pre-flight**) is published openly inside [`LAB_CHRONICLE.md`](./LAB_CHRONICLE.md).

---

## Quickstart (3 Lines)

Clone, install PyTorch (`≥ 2.3`), and verify all **7 constitutional `float64` `1e-12` suites** (`v15` Unified `SU(2)` + `SeedCrystal` + `SyncFree MP-2S` `eigh` guard + Law-B `S³` Bessel, `v15` Hex `8`-Löwdin V-Cycle + Symplectic `S³` reversible replay, `v14-LM`, `v13-Seq` + `SO(5)`, `v12/v12.5` Hex PDE, and `v8.5` Othello ComplexWave) from scratch on CPU in `~12 seconds`:

```bash
git clone https://github.com/johnnyschroter/spinor-physics-lab.git && cd spinor-physics-lab
pip install -r requirements.txt
python verify.py && bash scripts/check_clean.sh
```

---

## Headline Verified Results (`100%` Receipt-Backed from `./results/`)

Every number below is read directly from the verified JSON files committed in [`./results/`](./results/) — preserving prior anchors, matched-byte baselines, and honest trade-offs.

### 1. `Protocol v15` — Unified `SU(2)` Sequence Engine, `1.889 bpb` Raw-Byte English & `0.00 pp` Continual Learning

**Receipts:** [`results/v15/v15_seq_lm_cont_results.json`](./results/v15/v15_seq_lm_cont_results.json), [`results/v14_lm/v14_lm_results.json`](./results/v14_lm/v14_lm_results.json).

| Track & Benchmark | Model | Params / Physics % | Constant State | Headline Verified Result | Comparison & Honest Context |
| :--- | :--- | ---: | ---: | :--- | :--- |
| **`Wave 1B`: `WikiText-2` Raw UTF-8 Bytes** *(`V=256`, `3` ep, `0` MLP/Norm/RoPE/Softmax)* | **`V15B_FlatW32`** (`s42`, post-gates PASS) | `445.6K` (`445,569`) · **`88.9%`** pure `SU(2)` | **`184.44 KiB`** *(16.7× smaller)* | **`1.8828 T1K / 1.8890 T2K bpb`** (`−0.809 bpb` since `v13`!) · `S_act = 2.006 / 2.000` · **`W8A8 Δ = +0.0013`** (`ArmB_S3Boundary = +0.0000`!) · **`W4A4 = 2.0833`** (`2.093` full+Δ) | **Beats `GPT_ALiBi_Loop6 MP2S` in `Q4_0` by `−0.586 bpb` (`2.073 vs 2.659` full+Δ; `2.0635 vs 2.6036` quant slice; `4.34×` lower `Q4_0 Δ`)** while closing within `0.029 bpb` in FP32 (`1.8890 vs 1.8604` matched state)! *(Pre-patch `ArmA/ArmB/NoCompton` froze mid-run before the `eigh` guard fix; see [`LAB_CHRONICLE.md`](./LAB_CHRONICLE.md).)* |
| **`Wave 1A`: `S_5` Non-Abelian Group** *(`L = 12 → 128`)* | **`V15A_Unified`** (`s42`, `656 B` `SO(5)×SU(2)` fiber) | `28,099` | **`24.39 KiB`** | **`100.0%` (`L12`) → `99.95%` (`L64`) → `99.80%` (`L128`)** | Up from `v14`'s `1.1%` in ONE unified `SU(2)` engine! *(Honest note: `2I` locked at `~50%` `SO(3)` ceiling with the sole post-gate failure across `41/42` runs.)* |
| **`Wave 1A`: `MQAR 512 → 8,192`** *(Associative Recall)* | **`V15A_Unified`** (`s44`) · *Anchor: `V14A_Full_ComplexMP2S`* | `31,083` · *`20,553`* | **`24.39 KiB`** · *`20.25 KiB`* | **`99.93%` (`T512`) → `99.80%` (`T2K`) → `96.04%` (`T8K`)** · *`v14A`: **`99.85%` (`T8K`)*** | **`85×`** higher `Long8K` than matched-byte `Trans_ALiBi_Muon` (`1.17%` in `48 KiB`); `V15A_NoFermionic` (`22.02 KiB`): `97.22% T8K`. |
| **`Wave 1A`: `v15-SeedCrystal` 3-Probe A/B** *(`V14A → V15A_NoFerm → V15A_Unified`)* | **`16×16` Fermionic Head `(M_f, G_f)`** | `31,083` | **`24.39 KiB`** | **Belief Reversal:** `85.2% → 89.1% →` **`96.09%`** (`~3×` fewer stale errors vs `NoFerm`) · **`100×` Echo bystander:** `83.4% → 86.2% →` **`91.11%`** (`‖M_f‖` `3.55× → 1.44–1.79×`) · **Layer-0 unknown `g_sil`: `−41%`** | Directly cures `v14` Wave 2b's 3 memory pathologies in pure covariant algebra (`0` replay, `0` softmax). |
| **`Wave 1C`: Continual Learning** *(`3` Seeds, **`0` Replay Buffer**)* | **`Cont_LawB_FrozenGrowth`** & **`Monotone S³ Bessel + Sleep`** | `17,571` / `17,555` | `O(1)` | **`LawB_FrozenGrowth`: `+0.00 pp` forgetting (`3/3` seeds exact!)** · **`Monotone S³ Bessel + FDT Sleep`: `5.6×` (`6.0×` on `s43`)** higher mid-sequence retention (`12.27% vs 2.20%`) | Exact `0.0` Law-B rotor birth shock verified in `float64`; `s43` `LawB` held `99.8% → 99.8% → 99.8%` across all 3 tasks. |

![Protocol v15 Unified SU(2) Sequence, Raw-Byte English & Continual Learning](./results/figures/fig19_v15_unified_seq_lm_cont.png)
![Protocol v14-LM Gross-Neveu, MQAR 8K & Raw-Byte English Anchor](./results/figures/fig18_v14_gross_neveu_and_english.png)

---

### 2. 2D Hex PDE (`v11 / v12 / v12.5` Champions + `v15` `8`-Löwdin V-Cycle & C++20 AVX2 Worldtube MCTS)

**Receipts:** [`results/v125/v125_results.json`](./results/v125/v125_results.json), [`results/v11_hex/v11_hex_results.json`](./results/v11_hex/v11_hex_results.json), [`results/v12/v12_results.json`](./results/v12/v12_results.json), [`results/v15/v15_hex_grow_mcts_results.json`](./results/v15/v15_hex_grow_mcts_results.json), [`results/v15/wave2c_mcts_arena.json`](./results/v15/wave2c_mcts_arena.json).

> **All-Time Hex Accuracy Champion:** **`v12.5A` `V125_OneWay_NoDetach`** (`0.01014` `9×9` MSE, `92.17% / 93.50%` vs `31.3K` WB-CNN) and **`v11` `V11_3_MicroMacro_32KB`** (`0.00845` MSE, beating Korobochka's `9×9` curve at all 3 clocks) remain our all-time Hex accuracy champions. `Protocol v15` (`Waves 2A–2C`) proved gyroscopic `γ(m×H)` (`−28.4%` MSE over pure-inertial BAOAB), `2.28×` faster Worldtube MCTS simulation rate (`598 b/s`), constant-VRAM Law-B growth, and `10/10` pre-training (`41/42` post-training) `float64` `< 1e-12` gates — while cleanly falsifying static linear `8`-Löwdin `O_k` against spin-blocked PCG!

| Experiment & Model | Params / INT8 Size | `9×9` MSE | `11×11` ZS MSE | Verified Head-to-Head / Equal-Clock Result |
| :--- | ---: | ---: | ---: | :--- |
| **`v12.5A` `V125_OneWay_NoDetach`** *(All-Time Accuracy Champion, 3s)* | `8,612p` *(3.6× smaller)* | **`0.01014 ± 0.00031`** | **`0.02254 ± 0.00177`** | Beat fair `31,330p` `HexCNN_32k_WithWB_Muon` **`92.17%`** (`553/600` `9×9 1-ply`) & **`93.50%`** (`187/200` `11×11 1-ply`), and edged it at `0-ply` (`50.17%` / `51.17%`)! |
| **`v11` `V11_3_MicroMacro_32KB`** *(All-Time Equal-Clock Champion)* | `30,764p` / **`32.01 KiB`** | **`0.00845`** | `0.02347` | Equal-clock vs `19.9K`-sim `Vanilla-RAVE`: **`84.0% / 82.0% / 75.5%`** @ `5 / 20 / 50 ms` *(beating Korobochka's `32.20 KiB` `hex9_p5_v2` ref `78.1% / 65.6% / 68.8%` at all 3 clocks!)*; **`100.0%` (`200–0`)** zero-shot `11×11` equal-sim vs `SaveBridge-RAVE`! |
| **`v11` `V11_2_SparseCW_WallBatt_2KB`** *(13× smaller!)* | `2,058p` / **`2.43 KiB`** | `0.01557` | `0.03034` | Equal-clock vs `Vanilla-RAVE`: **`76.5% / 84.0% / 80.0%`** @ `5 / 20 / 50 ms`; beat `SaveBridge-RAVE` `61.5% / 55.0%` @ `5 / 20 ms`. |
| **`v12` `V12B_1_LivingGlia`** *(true `W8A8 → INT32`)* | `2,312p` / **`2.95 KiB`** | `0.01566` | `0.03104` | Equal-clock vs `26.6K`-sim `Vanilla-RAVE`: **`80.5% / 80.0% / 78.5%`** @ `5 / 20 / 50 ms` (`11×` smaller than `32.2 KiB` ref!). |
| **`v15` `Wave 2A` `V15H_NoSymplectic_1stOrder`** *(Gyroscopic `γ(m×H)`)* | `4,184p` / `4.09 KiB` | `0.08154 ± 0.00175` | `0.18887` | **`−28.4%` MSE** vs pure-inertial `ArmA` (`0.11385`); `wt_cold12 = 0.07654`, `wt_warm3 = 0.08331` (`12/12` Wave 2A post-gates PASS). |
| **`v15` `Wave 2C` `ArmB_WT` Worldtube MCTS** *(`3,200` C++20 AVX2 games)* | `8,396p` / `8.20 KiB` | `0.10682 ± 0.00322` | `0.17093` | **`598.2 b/s`** (`Warm K=3` vs `255.5 b/s` `K=12`) & **`2.28×` more C++ sims** at `50 ms` (`23.9 vs 10.5`); `54.0% / 46.0% / 38.5%` vs `Vanilla-RAVE` (honestly capped by static-`O_k` `0.104` MSE wall). |

![Protocol v15 Hex 8-Lowdin V-Cycle, Growth & Worldtube MCTS](./results/figures/fig20_v15_hex_vcycle_grow_mcts.png)
![Protocol v11-Hex Equal-Clock Climb vs Korobochka Reference](./results/figures/fig15_v11_hex9_korobochka_climb.png)
![Protocol v12.5 Forensic Closure](./results/figures/fig16b_v125_forensic_closure.png)

---

## Repository Map

| Path | Description |
| :--- | :--- |
| [`CONSTITUTION.md`](./CONSTITUTION.md) | The 4 Constitutional Physics Laws + full 7-suite `float64` `1e-12` gate specification and experimental hygiene rules. |
| [`ARCHITECTURE.md`](./ARCHITECTURE.md) | Complete mathematical specification of the `v15` Unified `SU(2)` engine & `8`-Löwdin V-Cycle Hex PDE, `v14-LM` core, and `v12/v12.5` 2D Hex PDE. |
| [`LAB_CHRONICLE.md`](./LAB_CHRONICLE.md) | Full chronological log (`Protocol v1 → v15` + offline `v16` pre-flight roadmap), all 21 embedded figures (`fig1`–`fig20` + `fig16b`), and **24 honest falsifications & audit-caught bugs**. |
| [`verify.py`](./verify.py) | Standalone 1-command CPU `float64` gate verification suite (`7/7` suites, `~12s`, zero external data required). |
| [`lab/`](./lab/) | Portable pure-physics PyTorch modules (`lab/core/`, `lab/tasks/`, `lab/infra/`), including `su2_unified_v15.py`, `hex_vcycle_s3_v15.py`, `optim_mp2s_v15.py`, and `gates_v15.py`. |
| [`native/`](./native/) | Native C++20 SIMD inference & PUCT-MCTS engines (`hex9_rave_lib.cpp`, `hex9_spinor_mcts.cpp`, `hex9_v12_w8a8.cpp`, `hex9_v15_worldtube_mcts.cpp`). |
| [`experiments/`](./experiments/) | Reproducible experiment runners for `v8.5 → v14-LM`. |
| [`results/`](./results/) | 49 curated verified summary JSON receipts + all 21 publication figures (`results/figures/fig1..fig20`). |
| [`references/`](./references/) | Archived foundational physics paper — Korobochka's [*Relativistic Soliton Mechanics*](./references/Korobochka_2025_Relativistic_Soliton_Mechanics.pdf) (`DOI: 10.5281/zenodo.18109461`) & attribution notes ([`references/README.md`](./references/README.md)). |
| [`RELEASE_MANIFEST.md`](./RELEASE_MANIFEST.md) & [`SHA256SUMS.txt`](./SHA256SUMS.txt) | Full SHA-256 manifest (`247` artifacts, `309.21 MiB`) for checkpoints, quantized bins, and datasets distributed via GitHub Releases. |
| [`scripts/check_clean.sh`](./scripts/check_clean.sh) | Pre-push hygiene gate blocking local paths, cloud IDs/IPs, secrets, forbidden artifacts, and files `> 5 MiB`. |

---

## Roadmap (`v0.3` Slot — `Protocol v16` Offline `float64` Pre-Flight Verified)

Before spending a single GPU hour on `Protocol v16`, our independent **Carbon Offline `float64` Audit #4** verified four core mechanisms on CPU (**strictly offline `float64` pre-flight proofs — NOT yet GPU-trained**):
- **Zero-Replay Wake/Sleep Consolidation (`16.3`):** Power-sharpened hippocampal dreaming `(G_d^{(f)})^2 z` (`12×–148.6×` filler suppression) + Directional Key-Metric `S³` Bessel `K_cort` (`2 KiB`) hits **`90.0%` Day-1 / `82.0%` total** (`100.0%` `20/20` with odd-degree Cubic-`SU(2)` slow cortex) across `5` days × `4` facts (`> 16×16` rank), and proved the **Even-Degree `Sym²` Dream Cancellation No-Go Theorem**.
- **Active Perception (`16.1A` & `16.1C`):** `0`-param Rayleigh–Thomson bottleneck energy `u_even(x)` beats `Center-First` by **`+10.94 pp`** (`26.56% vs 15.62%` Oracle Top-1, `32.81%` Self Top-1) in `60%` Hex fog; Active-Query `Luma/Neri` hits **`100.0%` (`400/400`)** iff entity projections are tied (`CQ_f ≡ CK_f`).
- **`ADM` Adaptive Halting (`16.2`):** Caught inverted `|ΔE_k|/(|E_k|+1)` (`AUROC = 0.107`) and fixed halting via `max_x r_+(x, k)` on 2D Hex (**`AUROC = 0.8425`**) and Born–Gibbs `‖P_k - P_{k-1}‖_1` on 1D LM (**`AUROC = 0.8187`**, `2.48×` larger on hard bytes) under mandatory `Randomized-K`.
- **Clean Pre-Flight Kills (`16.1B` & `16.4`):** Killed zero-shot Hex abduction (caught `92.67%` monotone-Red mirage collapsing to `37.67%` balanced) and killed 1D/cavity Compact Dirac `S⁷` (`SU(4)`) after Pauli `S³` swept `4–0` at exact iso-bytes/iso-params. Full details in [`LAB_CHRONICLE.md`](./LAB_CHRONICLE.md).

---

## License (`LicenseRef-MITNC-NoClaude-NoOpenAI` — Custom Source-Available)

This repository is released under a **custom source-available license** ([`LICENSE`](./LICENSE), SPDX identifier `LicenseRef-MITNC-NoClaude-NoOpenAI`), based on Korobochka's `MITNC-1.0` (`evaccorp/MarsMV4/LICENSE`) and extended to explicitly exclude **both Anthropic, PBC / Claude and OpenAI / ChatGPT**:

- **Everyone else:** Standard MIT permissions to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the code, prose, benchmarks, datasets, and weights.
- **Excluded Parties (All Rights Reserved):** Anthropic, PBC (Claude, Claude Code, ClaudeBot, etc.) and OpenAI (ChatGPT, GPTBot, OpenAI Codex, etc.) — including a prohibition on knowingly submitting, uploading, or making this work or its weights available to Anthropic or OpenAI services.
- Because Section 2 restricts specific named entities, this is a **source-available** license rather than an OSI-approved Open Source license. See [`LICENSE`](./LICENSE) for the complete legal text.
