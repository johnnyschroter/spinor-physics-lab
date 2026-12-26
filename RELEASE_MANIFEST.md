# Release Artifact Manifest (`v0.1` — Protocols `v1 → v14`)

To keep the git history lightweight and fast to clone (zero files `> 5 MiB`, no `.pt`/`.bin` binaries in git), trained model checkpoints and benchmark datasets are distributed as **GitHub Release assets** and verified against [`SHA256SUMS.txt`](./SHA256SUMS.txt).

## Release Summary

- **Checkpoints (`v8.5 → v14-LM`):** `191` files, `95.03 MiB` total
- **Datasets & Caches (`Othello`, `Hex`, `2I/S5`, `Luma/Neri`, `MQAR`):** `16` files, `191.17 MiB` total
- **Combined Verified Payload:** `207` files, `286.20 MiB` total
- **Protocol `v15` Slot:** Reserved for `v0.2` once live GPU runs complete and pass all `float64` `1e-12` post-training gates.

## Directory Rollup

| Asset Group | Files | Total Size | Release Archive Target |
| :--- | ---: | ---: | :--- |
| `checkpoints/v10/` | 26 | 3.43 MiB | `spinor-physics-lab-v0.1-checkpoints-v10.tar.gz` |
| `checkpoints/v11_hex/` | 21 | 1.14 MiB | `spinor-physics-lab-v0.1-checkpoints-v11_hex.tar.gz` |
| `checkpoints/v12/` | 39 | 1.34 MiB | `spinor-physics-lab-v0.1-checkpoints-v12.tar.gz` |
| `checkpoints/v125/` | 18 | 921.01 KiB | `spinor-physics-lab-v0.1-checkpoints-v125.tar.gz` |
| `checkpoints/v13_seq/` | 32 | 40.43 MiB | `spinor-physics-lab-v0.1-checkpoints-v13_seq.tar.gz` |
| `checkpoints/v14_lm/` | 35 | 47.11 MiB | `spinor-physics-lab-v0.1-checkpoints-v14_lm.tar.gz` |
| `checkpoints/v85/` | 19 | 595.13 KiB | `spinor-physics-lab-v0.1-checkpoints-v85.tar.gz` |
| `checkpoints/v9/` | 1 | 108.97 KiB | `spinor-physics-lab-v0.1-checkpoints-v9.tar.gz` |
| `data/` | 12 | 50.83 MiB | `spinor-physics-lab-v0.1-data.tar.gz` |
| `data/v10_cache/` | 2 | 28.57 MiB | `spinor-physics-lab-v0.1-data-v10_cache.tar.gz` |
| `data/v9_cache/` | 2 | 111.77 MiB | `spinor-physics-lab-v0.1-data-v9_cache.tar.gz` |

## Highlight Checkpoints (`v11`, `v12`, `v12.5`, `v14-LM`)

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

## Verification & Re-Assembly

After downloading the `v0.1` release tarballs into the repository root:

```bash
# Extract release assets
for f in spinor-physics-lab-v0.1-*.tar.gz; do tar -xzf "$f"; done

# Verify every checkpoint and dataset against SHA256SUMS.txt
shasum -a 256 -c SHA256SUMS.txt   # macOS
# sha256sum -c SHA256SUMS.txt     # Linux
```

## Complete Checksum Index

All `207` SHA-256 digests are listed verbatim in [`SHA256SUMS.txt`](./SHA256SUMS.txt).
