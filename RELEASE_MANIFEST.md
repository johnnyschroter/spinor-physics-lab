# Release Artifact Manifest (`v0.2` — Protocols `v1 → v15`)

To keep the git history lightweight and fast to clone (zero files `> 5 MiB`, no `.pt`/`.bin` binaries in git), trained model checkpoints, exported C++20 SIMD binaries, and benchmark datasets are distributed as **GitHub Release assets** and verified against [`SHA256SUMS.txt`](./SHA256SUMS.txt).

## Release Summary

- **Checkpoints & Quantized Bins (`v8.5 → v15`):** `231` files, `118.04 MiB` total
- **Datasets & Caches (`Othello`, `Hex`, `2I/S5`, `Luma/Neri`, `MQAR`):** `16` files, `191.17 MiB` total
- **Combined Verified Payload:** `247` files, `309.21 MiB` total
- **Protocol `v16` Slot:** Offline `float64` pre-flight proofs are verified in [`LAB_CHRONICLE.md`](./LAB_CHRONICLE.md); GPU-trained `v16` checkpoints will land in `v0.3`.

## Directory Rollup

| Asset Group | Files | Total Size | Release Archive Target |
| :--- | ---: | ---: | :--- |
| `checkpoints/v10/` | 26 | 3.43 MiB | `spinor-physics-lab-v0.2-checkpoints-v10.tar.gz` |
| `checkpoints/v11_hex/` | 21 | 1.14 MiB | `spinor-physics-lab-v0.2-checkpoints-v11_hex.tar.gz` |
| `checkpoints/v12/` | 39 | 1.34 MiB | `spinor-physics-lab-v0.2-checkpoints-v12.tar.gz` |
| `checkpoints/v125/` | 18 | 921.01 KiB | `spinor-physics-lab-v0.2-checkpoints-v125.tar.gz` |
| `checkpoints/v13_seq/` | 32 | 40.43 MiB | `spinor-physics-lab-v0.2-checkpoints-v13_seq.tar.gz` |
| `checkpoints/v14_lm/` | 35 | 47.11 MiB | `spinor-physics-lab-v0.2-checkpoints-v14_lm.tar.gz` |
| `checkpoints/v15/` | 40 | 23.01 MiB | `spinor-physics-lab-v0.2-checkpoints-v15.tar.gz` |
| `checkpoints/v85/` | 19 | 595.13 KiB | `spinor-physics-lab-v0.2-checkpoints-v85.tar.gz` |
| `checkpoints/v9/` | 1 | 108.97 KiB | `spinor-physics-lab-v0.2-checkpoints-v9.tar.gz` |
| `data/` | 12 | 50.83 MiB | `spinor-physics-lab-v0.2-data.tar.gz` |
| `data/v10_cache/` | 2 | 28.57 MiB | `spinor-physics-lab-v0.2-data-v10_cache.tar.gz` |
| `data/v9_cache/` | 2 | 111.77 MiB | `spinor-physics-lab-v0.2-data-v9_cache.tar.gz` |

## Highlight Checkpoints & Quantized Bins (`v11`, `v12`, `v12.5`, `v14-LM`, `v15`)

| Artifact Path | Size | SHA-256 (first 16 hex) |
| :--- | ---: | :--- |
| `checkpoints/v11_hex/V11_2_SparseCW_WallBatt_2KB_int8.bin` | 2.43 KiB | `2baeeb760ac87e4c...` |
| `checkpoints/v11_hex/V11_3_MicroMacro_32KB_int8.bin` | 32.01 KiB | `d0ea349508565b2e...` |
| `checkpoints/v12/V12B_1_LivingGlia_int8.bin` | 2.95 KiB | `8b08ffd0b8558935...` |
| `checkpoints/v125/V125_OneWay_NoDetach__s42_best.pt` | 97.11 KiB | `1d785d12feea4aaa...` |
| `checkpoints/v125/V125_Reciprocal_MM__s42_best.pt` | 96.96 KiB | `7cc6c7612c63392a...` |
| `checkpoints/v14_lm/B14A_MQ_V14A_Full_ComplexMP2S_WSD__s42_best.pt` | 118.50 KiB | `d5f5ee60c9c62651...` |
| `checkpoints/v14_lm/V14B_SU2_Full_ComplexMP2S_WSD__s42_best.pt` | 2.31 MiB | `524caa0cb80c4791...` |
| `checkpoints/v14_lm/V14B_SU2_Full__s42_best.pt` | 2.31 MiB | `7c0efbf972470bda...` |
| `checkpoints/v14_lm/V14B_GPT_ALiBi_Loop6_MP2S_WSD__s42_best.pt` | 1.79 MiB | `c5899b060dfeeacd...` |
| `checkpoints/v15/V15A_S5_V15A_Unified__s42_best.pt` | 159.82 KiB | `9335f7ed92f217d3...` |
| `checkpoints/v15/V15A_MQ_V15A_Unified__s44_best.pt` | 171.51 KiB | `c947db3761a52f2e...` |
| `checkpoints/v15/V15B_FlatW32__s42_best.pt` | 2.26 MiB | `3c8b1d475827ce61...` |
| `checkpoints/v15/V15B_ArmA_PureBorn__s42_best.pt` | 2.27 MiB | `6c1f1fbf0a55e3da...` |
| `checkpoints/v15/V15B_ArmB_S3Boundary__s42_best.pt` | 2.55 MiB | `21268d92bf5d5598...` |
| `checkpoints/v15/V15H_V15H_NoSymplectic_1stOrder__s42_best.pt` | 31.14 KiB | `e65b14126d12982a...` |
| `checkpoints/v15/V15H_V15H_ArmB_BoundaryFiLM__s42_best.pt` | 49.27 KiB | `0b8da55a89553b48...` |
| `checkpoints/v15/bins/v15_arma.bin` | 745.41 KiB | `42c074dc24be0325...` |
| `checkpoints/v15/bins/v15_armb.bin` | 750.31 KiB | `54c16255a750415a...` |

## Verification & Re-Assembly

After downloading the `v0.2` release tarballs into the repository root:

```bash
# Extract release assets
for f in spinor-physics-lab-v0.2-*.tar.gz; do tar -xzf "$f"; done

# Verify every checkpoint and dataset against SHA256SUMS.txt
shasum -a 256 -c SHA256SUMS.txt   # macOS
# sha256sum -c SHA256SUMS.txt     # Linux
```

## Complete Checksum Index

All `247` SHA-256 digests are listed verbatim in [`SHA256SUMS.txt`](./SHA256SUMS.txt).
