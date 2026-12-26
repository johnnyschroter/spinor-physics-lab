# Spinor Physics Lab (`v0.1` · Protocols `v1 → v14`)

> **Pure-Physics Spinor Computing Lab — Differentiable Variational Physics Models Trained with Gradient Descent.**
>
> Built out of curiosity and love for physics and science. Zero interior MLPs. Zero `ReLU`/`SiLU`/`tanh`/`sigmoid` inside dynamics. Zero `LayerNorm`/`RMSNorm`. Zero `softmax` attention. Every model evolves norm-locked geometric spinors ($\mathbf{m} \in S^2$ or $\psi \in S^3 \subset \mathbb{C}^2$) coupled to continuous wave or holographic Bragg fields strictly downhill on ONE joint free energy $E_{\text{tot}}$, verified in `float64` to `< 1e-12`.

[![Constitutional Verification](https://img.shields.io/badge/float64_gates-1e--12_PASS_(4s_CPU)-2ea44f)](#quickstart-3-lines)
[![Receipts](https://img.shields.io/badge/benchmarks-100%25_JSON_receipt--backed-0969da)](./results/)
[![License](https://img.shields.io/badge/license-MITNC--NoClaude--NoOpenAI_(Source--Available)-d73a49)](./LICENSE)

---

## Why This Lab Exists, Credit & How It Runs

This project started from a simple scientific curiosity: *if you throw away standard deep-learning building blocks and write down an honest physical system—exact symmetries, one variational energy functional, gyroscopic precession, continuous wave media, and discrete energy conservation—what can gradient descent discover when it is only allowed to tune the physical constants?*

### Foundational Credit — Korobochka (`@cirnosad`)
**All of the research in this repository is directly inspired by and built upon the foundational physics and computing insights of [Korobochka (`@cirnosad`)](https://cirno.substack.com)** — including his open-access physics paper, ***Relativistic Soliton Mechanics*** ([DOI: 10.5281/zenodo.18109461](https://doi.org/10.5281/zenodo.18109461), archived locally in [`references/Korobochka_2025_Relativistic_Soliton_Mechanics.pdf`](./references/Korobochka_2025_Relativistic_Soliton_Mechanics.pdf)), and his native-$S^2$ spinor engineering and `MP-2S + WSD` optimizer in [`evaccorp/MarsMV4`](https://github.com/evaccorp/MarsMV4). Specifically, his insights on norm-locked spinor dynamics, continuous-medium wave fields (London/Meissner screening & complex demodulated envelopes), the bra–ket holographic Bragg equality, the `hex9_p5_v2` `9×9` Hex equal-clock yardstick, and `MP-2S` optimization directly guided Protocols `v1 → v14` (full attribution and BibTeX in [`references/README.md`](./references/README.md)).

### Controlled Multi-Agent Research Workflow
To explore these physics ideas rapidly without sacrificing mathematical cleanness, the lab runs as a tightly controlled **multi-agent research workflow** with hard verification gates:
- **Physics First, Gradient Descent Second:** Every operator is derived from variational calculus and symmetry groups ($D_4$, $C_2$, $Z_2$, $SU(2)$, $SO(5)$, $SL(2,\mathbb{C})$), then checked against finite differences and sequential references to `< 1e-12` in `float64` before and after training.
- **Controlled Agent Swarm Engineering:** Distinct autonomous agents handle parallel lanes—derivation, GPU sweep orchestration, hostile `float64` counterexample auditing, and read-only archival publishing—separated by strict workspace isolation and automated hygiene checks (`scripts/check_clean.sh`).
- **Radical Honesty Over Hype:** Independent audits caught real bugs (`.detach()` zero-gradient errors, Blelloch ordering mistakes, Bragg bisector traps) and clean 3-seed falsifications (static-dataset WFR mitosis). All **18 falsifications and caught bugs** are published in full inside [`LAB_CHRONICLE.md`](./LAB_CHRONICLE.md).

---

## Quickstart (3 Lines)

Clone, install PyTorch (`≥ 2.3`), and verify every `float64` `1e-12` physics law from scratch on CPU in `~4 seconds`:

```bash
git clone https://github.com/johnnyschroter/spinor-physics-lab.git && cd spinor-physics-lab
pip install -r requirements.txt
python verify.py && bash scripts/check_clean.sh
```

`verify.py` verifies all 5 constitutional suites (`v14-LM` `S³` Cayley + Gross–Neveu + `SL(2,ℂ)` + `β ∈ [0,2]` Block-Doubling WY, Complex-Hermitian `MP-2S`, `v13-Seq` + `SO(5)` 11 gates, `v12/v12.5` 2D Hex PDE on `9×9` & `11×11`, and `v8.5` 2D Othello ComplexWave on `6×6` & `8×8`) at exact runtime step sizes (`dt`, `spin_iters`, `n_pond_substeps`) with TF32 disabled.

---

## Headline Verified Results (`100%` Receipt-Backed from `./results/`)

Every number below is read directly from the verified JSON files committed in [`./results/`](./results/) — including full-precision anchors, matched-byte baselines, and honest trade-offs.

### 1. `v14-LM` Sequences: `99.85%` `MQAR 8K` in `20.25 KiB` & `1.941 bpb` Raw-Byte English (`4.14×` `Q4_0` Win)

**Receipts:** [`B14A_MQ_V14A_Full_ComplexMP2S_WSD__s42.done.json`](./results/v14_lm/B14A_MQ_V14A_Full_ComplexMP2S_WSD__s42.done.json), [`V14B_SU2_Full_ComplexMP2S_WSD__s42.done.json`](./results/v14_lm/V14B_SU2_Full_ComplexMP2S_WSD__s42.done.json), [`V14B_GPT_ALiBi_Loop6_MP2S_WSD__s42.done.json`](./results/v14_lm/V14B_GPT_ALiBi_Loop6_MP2S_WSD__s42.done.json), [`v14_lm_results.json`](./results/v14_lm/v14_lm_results.json).

| Benchmark | Model | Params | Constant State | Headline Verified Result | Comparison vs. Matched Baseline |
| :--- | :--- | ---: | ---: | :--- | :--- |
| **`MQAR 512 → 8,192`** *(Associative Recall)* | **`V14A_Full_ComplexMP2S_WSD`** (`s42`) | `20,553` | **`20.25 KiB`** | **`99.98%`** (`512`) · **`99.98%`** (`2K`) · **`99.85%`** (`8K`) · **`99.80%`** `Long8K` | **`85×`** higher `Long8K` than matched-byte `Trans_ALiBi_Muon` (`1.17%` in `48 KiB`); Muon 3-seed `V14A_Full` mean: `94.37% ± 8.62%` (`8K`). |
| **`WikiText-2` Raw UTF-8 Bytes** *(`T=2048`, `V=256`, `3` ep)* | **`V14B_SU2_Full_ComplexMP2S_WSD`** (`s42`, **`89.34%`** pure `SU(2)` physics) | `463,785` | **`176.0 KiB`** *(17.5× smaller)* | **`1.9407 bpb`** (`1.941 bpb`) · `W8A8 Δ = +0.0011` · **`Q4_0 Δ = +0.1928`** (**`2.0851 bpb`**) | **`4.14×` lower `Q4_0` degradation** (`+0.1928` vs `+0.7984`) and **`-0.5185 bpb` outright `Q4_0` win** (`2.0851` vs `2.6036`) over `GPT_ALiBi_Loop6_MP2S_WSD` (`1.8530` FP32 / `1.8604` matched `176 KiB`). |
| **Non-Abelian Groups** *(`L = 12 → 128`)* | **`Gauge_SU2`** (`v10`, `2I`) & **`Gauge_SO5`** (`v13A`, `S_5`) | `15.8K` / `25.1K` | `O(1)` | **`100.00%`** exact extrapolation at `L = 12, 16, 32, 64, 128` on **both** order-120 `2I` and `S_5`! | `RoPE`/`ALiBi` Looped Transformers collapse to **`< 1.0%`** by `L = 32`. |

> **Honest Context (`v14B` Baseline Muon vs. `MP-2S + WSD`):** On FP32 `WikiText-2`, `GPT_ALiBi_Loop6` still leads by `0.080–0.096 bpb` (`1.8604` matched-`176 KiB` vs `1.9407`), and under plain Muon (without `MP-2S`), `GPT_ALiBi_Loop6` (`2.0191` `Q4_0`, `+0.2080 Δ`) avoids the `MP-2S` outlier spike while `SU2_Full` stays tighter (`+0.1712 Δ`, `2.0702` `Q4_0`, passing `6/6` post-gates `100%`). See [`LAB_CHRONICLE.md`](./LAB_CHRONICLE.md) for all ablations (`NoGN`, `NoLocalKerr`, `NoPrecess_Fair`, and Wave 2b Seed-Crystal diagnostics).

![Protocol v14-LM Gross-Neveu, MQAR 8K & Raw-Byte English](./results/figures/fig18_v14_gross_neveu_and_english.png)

---

### 2. `v12.5` & `v11 / v12` 2D Hex PDE: Crushing `31K` WB-CNN (`92–93%`) & Beating Korobochka's `9×9` Curve

**Receipts:** [`results/v125/v125_results.json`](./results/v125/v125_results.json), [`results/v11_hex/v11_hex_results.json`](./results/v11_hex/v11_hex_results.json), [`results/v12/v12_results.json`](./results/v12/v12_results.json).

| Experiment & Model | Params / INT8 Size | `9×9` MSE | `11×11` ZS MSE | Verified Head-to-Head / Equal-Clock Result |
| :--- | ---: | ---: | ---: | :--- |
| **`v12.5A` `V125_OneWay_NoDetach`** *(3 seeds, `100%` post-gates)* | `8,612p` *(3.6× smaller)* | **`0.01014 ± 0.00031`** | **`0.02254 ± 0.00177`** | Beat fair `31,330p` `HexCNN_32k_WithWB_Muon` **`92.17%`** (`553/600` `9×9 1-ply`) & **`93.50%`** (`187/200` `11×11 1-ply`), and edged it at `0-ply` (`50.17%` / `51.17%`)! |
| **`v11` `V11_3_MicroMacro_32KB`** *(lossless INT8)* | `30,764p` / **`32.01 KiB`** | **`0.00845`** | `0.02347` | Equal-clock vs `19.9K`-sim `Vanilla-RAVE`: **`84.0% / 82.0% / 75.5%`** @ `5 / 20 / 50 ms` *(beating Korobochka's `32.20 KiB` `hex9_p5_v2` ref `78.1% / 65.6% / 68.8%` at all 3 clocks!)*; **`100.0%` (`200–0`)** zero-shot `11×11` equal-sim (`50v50`) vs `SaveBridge-RAVE`! |
| **`v11` `V11_2_SparseCW_WallBatt_2KB`** *(13× smaller!)* | `2,058p` / **`2.43 KiB`** | `0.01557` | `0.03034` | Equal-clock vs `Vanilla-RAVE`: **`76.5% / 84.0% / 80.0%`** @ `5 / 20 / 50 ms`; beat `SaveBridge-RAVE` `61.5% / 55.0%` @ `5 / 20 ms` (`37.5%` @ `50 ms`). |
| **`v12` `V12B_1_LivingGlia`** *(true `W8A8 → INT32`)* | `2,312p` / **`2.95 KiB`** | `0.01566` | `0.03104` | Equal-clock vs `26.6K`-sim `Vanilla-RAVE`: **`80.5% / 80.0% / 78.5%`** @ `5 / 20 / 50 ms` (`11×` smaller than `32.2 KiB` ref!); `57.0%` vs `SaveBridge-RAVE` @ `5 ms` (`40.0% / 38.0%` @ `20 / 50 ms`). |

![Protocol v11-Hex Equal-Clock Climb vs Korobochka Reference](./results/figures/fig15_v11_hex9_korobochka_climb.png)
![Protocol v12.5 Forensic Closure](./results/figures/fig16b_v125_forensic_closure.png)

---

## Repository Map

| Path | Description |
| :--- | :--- |
| [`CONSTITUTION.md`](./CONSTITUTION.md) | The 4 Constitutional Physics Laws + full `float64` `1e-12` gate specification and experimental hygiene rules. |
| [`ARCHITECTURE.md`](./ARCHITECTURE.md) | Complete mathematical specification of the `v14` `SU(2)` sequence engine (`S³` Rational Cayley, Gross–Neveu `E_GN`, `SL(2,ℂ)` waveguide, `W=32` Holomorphic Kerr, `β ∈ [0,2]` Block-Doubling WY, Complex `MP-2S + WSD`) and `v12/v12.5` 2D Hex PDE. |
| [`LAB_CHRONICLE.md`](./LAB_CHRONICLE.md) | Full chronological log (`Protocol v1 → v14` + `v15` slot), all 19 embedded figures (`fig1`–`fig18` + `fig16b`), and **18 honest falsifications & audit-caught bugs**. |
| [`verify.py`](./verify.py) | Standalone 1-command CPU `float64` gate verification suite (`~5s`, zero external data required). |
| [`lab/`](./lab/) | Portable pure-physics PyTorch modules (`lab/core/`, `lab/tasks/`, `lab/infra/`). |
| [`native/`](./native/) | Native C++20 SIMD inference & PUCT-MCTS engines (`hex9_rave_lib.cpp`, `hex9_spinor_mcts.cpp`, `hex9_v12_w8a8.cpp`). |
| [`experiments/`](./experiments/) | Reproducible experiment runners for `v8.5 → v14-LM`. |
| [`results/`](./results/) | 46 curated verified summary JSON receipts + all 19 publication figures (`results/figures/fig1..fig18`). |
| [`references/`](./references/) | Archived foundational physics paper — Korobochka's [*Relativistic Soliton Mechanics*](./references/Korobochka_2025_Relativistic_Soliton_Mechanics.pdf) (`DOI: 10.5281/zenodo.18109461`) & attribution notes ([`references/README.md`](./references/README.md)). |
| [`RELEASE_MANIFEST.md`](./RELEASE_MANIFEST.md) & [`SHA256SUMS.txt`](./SHA256SUMS.txt) | Full SHA-256 manifest (`207` artifacts, `286.20 MiB`) for checkpoints and datasets distributed via GitHub Releases. |
| [`scripts/check_clean.sh`](./scripts/check_clean.sh) | Pre-push hygiene gate blocking local paths, cloud IDs/IPs, secrets, forbidden artifacts, and files `> 5 MiB`. |

---

## Roadmap (`v0.2` Slot — Protocol `v15`)

Live GPU runs for **`Protocol v15`** (unified `SU(2)` memory targeting Wave 2b's belief-reversal ghost, `100×` echo stability, and unknown-key silence + continual learning without catastrophic forgetting + multi-scale `S³` V-Cycle / Symplectic Hex PDE) are currently completing in our active cluster workspace and will land in **`v0.2`** once every `float64` `1e-12` post-training gate is verified.

---

## License (`LicenseRef-MITNC-NoClaude-NoOpenAI` — Custom Source-Available)

This repository is released under a **custom source-available license** ([`LICENSE`](./LICENSE), SPDX identifier `LicenseRef-MITNC-NoClaude-NoOpenAI`), based on Korobochka's `MITNC-1.0` (`evaccorp/MarsMV4/LICENSE`) and extended to explicitly exclude **both Anthropic, PBC / Claude and OpenAI / ChatGPT**:

- **Everyone else:** Standard MIT permissions to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the code, prose, benchmarks, datasets, and weights.
- **Excluded Parties (All Rights Reserved):** Anthropic, PBC (Claude, Claude Code, ClaudeBot, etc.) and OpenAI (ChatGPT, GPTBot, OpenAI Codex, etc.) — including a prohibition on knowingly submitting, uploading, or making this work or its weights available to Anthropic or OpenAI services.
- Because Section 2 restricts specific named entities, this is a **source-available** license rather than an OSI-approved Open Source license. See [`LICENSE`](./LICENSE) for the complete legal text.
