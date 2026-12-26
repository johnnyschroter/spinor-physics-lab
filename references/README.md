# Reference Physics Paper & Attribution (`references/`)

## Primary Foundational Reference

- **File:** [`Korobochka_2025_Relativistic_Soliton_Mechanics.pdf`](./Korobochka_2025_Relativistic_Soliton_Mechanics.pdf) *(2.32 MiB, 104 pages)*
- **SHA-256:** `d28c5aaf0192283abae95780c69661d81620e322920ae2266ee18513dc9a8b2b`
- **Title:** *Relativistic Soliton Mechanics: The derivation of the Schrödinger equation, the Planck relation, the de Broglie relation, the Klein–Gordon equation and the London equation, with quantum mechanics emerging in the form of the unique low-energy limit of nonlinear electromagnetism under Lorentz invariance* (Draft)
- **Author:** **Korobochka** (`@cirnosad` · https://cirno.substack.com · https://github.com/evaccorp/MarsMV4)
- **Publication Date:** December 31, 2025
- **Official Zenodo Record & DOI:** https://doi.org/10.5281/zenodo.18109461 (https://zenodo.org/records/18109461)

> **Authorship & Rights Notice:** This open-access working paper is archived here solely for scientific reference and self-contained reproducibility. All authorship, intellectual credit, and rights to *Relativistic Soliton Mechanics* belong solely to **Korobochka**.

### How Korobochka's Insights Directly Shaped This Lab

Every major architectural direction in `spinor-physics-lab` (`Protocols v1 → v14`) grew directly out of studying Korobochka's physics derivations, engineering principles, and published benchmarks:

1. **Rejecting Flat Deep-Learning Priors for Variational Field Physics:** Replacing flat $\mathbb{R}^D$ vectors and heuristic stacked layers with norm-locked spinor manifolds ($S^2$, $S^3$), continuous wave media, and single-energy variational dynamics.
2. **Equations from *Relativistic Soliton Mechanics* (`v8 → v12.5`):**
   - **Demodulated 1st-Order Complex Schrödinger Wave Envelope** (factoring out the fast carrier, giving unconditional discrete Lyapunov descent $\Delta E_{\text{pond}} \le 0$ on 2D Othello and Hex wave ponds).
   - **London / Meissner Superconducting Screening** (blocking rival wave tunneling through opponent stones via exact $S^2$ partition-of-unity screening $\rho_\pm, \rho_{\text{emp}}$).
   - **Nonlocal Gradient Stiffening & Soliton Stability Analysis** (used both in our `v8.5` nonlocal probe and to diagnose why local quartic saturation failed in `v8`).
3. **Bra–Ket Holographic Bragg Equality & Compact Spinor Sequence Memory (`v9 → v14`):** Reformulating pairwise attention as an $O(T)$ constant-state holographic Bragg operator coupled directly to $S^3$ spinor relaxation.
4. **External `9×9` Hex Equal-Clock Yardstick (`v11 → v12`):** Benchmarking our sparse C++20 SIMD engines directly against Korobochka's published `32.20 KiB` INT8 `hex9_p5_v2` reference curve (`78.1% / 65.6% / 68.8%` @ `5 / 20 / 50 ms`).
5. **Optimization & License Lineage (`v14`):** Adapting Korobochka's `MP-2S(p=1/4, rms_graft) + WSD (1 - sqrt(q))` preconditioner (`evaccorp/MarsMV4`) to Complex-Hermitian `U(1)`-equivariant spinor couplings (`lab/core/optim_mp2s.py`), and basing our `LICENSE` on Korobochka's `MITNC-1.0` (`evaccorp/MarsMV4/LICENSE`).

### BibTeX Citation

```bibtex
@misc{korobochka2025relativistic,
  author       = {Korobochka},
  title        = {Relativistic Soliton Mechanics},
  month        = dec,
  year         = 2025,
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.18109461},
  url          = {https://doi.org/10.5281/zenodo.18109461}
}
```
