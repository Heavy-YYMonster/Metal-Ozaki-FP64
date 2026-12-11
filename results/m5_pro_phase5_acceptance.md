# Metal-Ozaki-FP64 Phase 5 Report — Apple M5 Pro (Full Suite)

> Commit IDs in this archive refer to the private development history; the public release corresponding to the arXiv v1 manuscript is tagged `paper-v1`.

## Hardware & Protocol Fingerprint

- **CPU / SoC**: `Apple M5 Pro` (`ncpu=18`, RAM `64.0 GiB`)
- **GPU**: `Apple M5 Pro` (`gpu_core_count=20`, `apple10=1`, `active_tile=[128, 64, 4]`, `max_safe_k_block=65536`)
- **OS / Toolchain**: macOS `27.3` (`26C5047e`), SDK `27.2`, `Apple LLVM 21.0.0 (clang-2100.4.1.1)`
- **Source / Binary**: git `phase5-snapshot`, `libozaki_metal.dylib` SHA256 `56eaca469bb21522...`
- **Protocol**: `quick=False`, `batches=2` (ABBA), `samples=3`, `warmups=1`, `energy_seconds=60.0`, `sections=spectrum,solver,energy`

## Gate Summary

| Check | Class | Status | Measured | Threshold | Notes |
| --- | --- | --- | ---: | --- | --- |
| `spectrum_numerics` | `gate` | `passed` | 0 | 0 quantized/residue/range/crt_wrap/phase3 mismatches & uniform/hpl FP64 crossover <= 16 |  |
| `solver_numerics` | `gate` | `passed` | 0.005142411757137465 | info==0, hpl_backward_err <= 16.0 |  |
| `energy_telemetry` | `diagnostic` | `diagnostic` | 8/8 with SoC power, 8/8 with SMC | dual-domain mactop telemetry (SoC package + SMC) |  |

## Section 1 — Precision-Throughput Pareto Spectrum (`spectrum`)

### Shape `4096^3` (`status=measured`)

| Distribution | Native FP64 `err_elem` | `s*` FAST (FP64) | `s*` ACCU (FP64) | `s*` FAST (<=1 ULP) | `s*` ACCU (<=1 ULP) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `uniform` (U[-1, 1)) | 1.276e-16 | 14 | 14 | 15 | 15 |
| `hpl` (HPL (phi=0.5)) | 1.909e-16 | 15 | 14 | 16 | 16 |
| `wide_phi1` (Wide (phi=1.0)) | 2.849e-16 | 15 | 15 | 17 | 17 |
| `wide_phi2` (Wide (phi=2.0)) | 3.845e-15 | 16 | 16 | 17 | 17 |
| `wide_phi4` (Wide (phi=4.0)) | 2.946e-15 | 20 | 20 | 20 | 20 |
| `cancel` (Cancel (1e-12)) | 1.762e-18 | 14 | 14 | 16 | 16 |

| Dist | Mode | `s` | Median ms | TFLOPS | `err_elem` | `max_ulp` | Quant Max ULP | Meets FP64 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `uniform` | `FAST` | 12 | 45.817 | 3.000 | 4.241e-14 | 114972 | 0 | `False` |
| `uniform` | `FAST` | 13 | 50.220 | 2.737 | 2.216e-15 | 8793 | 0 | `False` |
| `uniform` | `FAST` | 14 | 36.575 | 3.758 | 1.208e-16 | 999 | 0 | `True` |
| `uniform` | `FAST` | 15 | 57.367 | 2.396 | 2.461e-18 | 0 | 0 | `True` |
| `uniform` | `FAST` | 16 | 41.337 | 3.325 | 2.461e-18 | 0 | 0 | `True` |
| `uniform` | `FAST` | 17 | 64.275 | 2.138 | 2.461e-18 | 0 | 0 | `True` |
| `uniform` | `FAST` | 18 | 70.398 | 1.952 | 2.461e-18 | 0 | 0 | `True` |
| `uniform` | `FAST` | 20 | 80.515 | 1.707 | 2.461e-18 | 0 | 0 | `True` |
| `uniform` | `FAST` | 22 | 107.903 | 1.274 | 2.461e-18 | 0 | 0 | `True` |
| `uniform` | `FAST` | 24 | 117.640 | 1.168 | 2.461e-18 | 0 | 0 | `True` |
| `uniform` | `ACCU` | 12 | 140.213 | 0.980 | 3.414e-14 | 82788 | 0 | `False` |
| `uniform` | `ACCU` | 13 | 145.337 | 0.946 | 1.614e-15 | 1950 | 0 | `False` |
| `uniform` | `ACCU` | 14 | 130.382 | 1.054 | 1.208e-16 | 999 | 0 | `True` |
| `uniform` | `ACCU` | 15 | 150.059 | 0.916 | 2.461e-18 | 0 | 0 | `True` |
| `uniform` | `ACCU` | 16 | 134.022 | 1.025 | 2.461e-18 | 0 | 0 | `True` |
| `uniform` | `ACCU` | 17 | 157.133 | 0.875 | 2.461e-18 | 0 | 0 | `True` |
| `uniform` | `ACCU` | 18 | 161.790 | 0.849 | 2.461e-18 | 0 | 0 | `True` |
| `uniform` | `ACCU` | 20 | 172.482 | 0.797 | 2.461e-18 | 0 | 0 | `True` |
| `uniform` | `ACCU` | 22 | 197.052 | 0.697 | 2.461e-18 | 0 | 0 | `True` |
| `uniform` | `ACCU` | 24 | 209.719 | 0.655 | 2.461e-18 | 0 | 0 | `True` |
| `hpl` | `FAST` | 12 | 46.309 | 2.968 | 3.702e-14 | 214736 | 0 | `False` |
| `hpl` | `FAST` | 13 | 50.519 | 2.721 | 2.661e-15 | 60665 | 0 | `False` |
| `hpl` | `FAST` | 14 | 36.882 | 3.726 | 2.774e-16 | 1645 | 0 | `False` |
| `hpl` | `FAST` | 15 | 57.650 | 2.384 | 1.054e-17 | 208 | 0 | `True` |
| `hpl` | `FAST` | 16 | 41.665 | 3.299 | 4.763e-18 | 1 | 0 | `True` |
| `hpl` | `FAST` | 17 | 64.733 | 2.123 | 4.763e-18 | 0 | 0 | `True` |
| `hpl` | `FAST` | 18 | 83.820 | 1.640 | 4.763e-18 | 0 | 0 | `True` |
| `hpl` | `FAST` | 20 | 80.011 | 1.718 | 4.763e-18 | 0 | 0 | `True` |
| `hpl` | `FAST` | 22 | 104.746 | 1.312 | 4.763e-18 | 0 | 0 | `True` |
| `hpl` | `FAST` | 24 | 117.049 | 1.174 | 4.763e-18 | 0 | 0 | `True` |
| `hpl` | `ACCU` | 12 | 139.445 | 0.986 | 3.845e-14 | 208858 | 0 | `False` |
| `hpl` | `ACCU` | 13 | 143.864 | 0.955 | 2.661e-15 | 60665 | 0 | `False` |
| `hpl` | `ACCU` | 14 | 130.227 | 1.055 | 1.318e-16 | 4474 | 0 | `True` |
| `hpl` | `ACCU` | 15 | 150.516 | 0.913 | 1.990e-17 | 66 | 0 | `True` |
| `hpl` | `ACCU` | 16 | 134.656 | 1.021 | 4.763e-18 | 1 | 0 | `True` |
| `hpl` | `ACCU` | 17 | 158.054 | 0.870 | 4.763e-18 | 0 | 0 | `True` |
| `hpl` | `ACCU` | 18 | 167.261 | 0.822 | 4.763e-18 | 0 | 0 | `True` |
| `hpl` | `ACCU` | 20 | 172.988 | 0.794 | 4.763e-18 | 0 | 0 | `True` |
| `hpl` | `ACCU` | 22 | 197.638 | 0.695 | 4.763e-18 | 0 | 0 | `True` |
| `hpl` | `ACCU` | 24 | 209.627 | 0.656 | 4.763e-18 | 0 | 0 | `True` |
| `wide_phi1` | `FAST` | 12 | 46.273 | 2.970 | 8.112e-14 | 104946 | 0 | `False` |
| `wide_phi1` | `FAST` | 13 | 55.374 | 2.482 | 7.287e-15 | 25136 | 0 | `False` |
| `wide_phi1` | `FAST` | 14 | 36.901 | 3.725 | 6.091e-16 | 1345 | 0 | `False` |
| `wide_phi1` | `FAST` | 15 | 57.666 | 2.383 | 3.271e-17 | 64 | 0 | `True` |
| `wide_phi1` | `FAST` | 16 | 41.530 | 3.309 | 8.495e-18 | 2 | 0 | `True` |
| `wide_phi1` | `FAST` | 17 | 70.271 | 1.956 | 8.495e-18 | 1 | 0 | `True` |
| `wide_phi1` | `FAST` | 18 | 84.944 | 1.618 | 8.495e-18 | 0 | 0 | `True` |
| `wide_phi1` | `FAST` | 20 | 80.226 | 1.713 | 8.495e-18 | 0 | 0 | `True` |
| `wide_phi1` | `FAST` | 22 | 104.694 | 1.313 | 8.495e-18 | 0 | 0 | `True` |
| `wide_phi1` | `FAST` | 24 | 117.503 | 1.170 | 8.495e-18 | 0 | 0 | `True` |
| `wide_phi1` | `ACCU` | 12 | 142.202 | 0.967 | 9.776e-14 | 55237 | 0 | `False` |
| `wide_phi1` | `ACCU` | 13 | 145.568 | 0.944 | 7.430e-15 | 23059 | 0 | `False` |
| `wide_phi1` | `ACCU` | 14 | 131.762 | 1.043 | 3.805e-16 | 1374 | 0 | `False` |
| `wide_phi1` | `ACCU` | 15 | 152.637 | 0.900 | 1.508e-17 | 30 | 0 | `True` |
| `wide_phi1` | `ACCU` | 16 | 136.740 | 1.005 | 8.495e-18 | 2 | 0 | `True` |
| `wide_phi1` | `ACCU` | 17 | 159.906 | 0.859 | 8.495e-18 | 1 | 0 | `True` |
| `wide_phi1` | `ACCU` | 18 | 168.954 | 0.813 | 8.495e-18 | 0 | 0 | `True` |
| `wide_phi1` | `ACCU` | 20 | 175.748 | 0.782 | 8.495e-18 | 0 | 0 | `True` |
| `wide_phi1` | `ACCU` | 22 | 199.194 | 0.690 | 8.495e-18 | 0 | 0 | `True` |
| `wide_phi1` | `ACCU` | 24 | 211.672 | 0.649 | 8.495e-18 | 0 | 0 | `True` |
| `wide_phi2` | `FAST` | 12 | 46.352 | 2.965 | 3.572e-12 | 536723 | 0 | `False` |
| `wide_phi2` | `FAST` | 13 | 50.770 | 2.707 | 1.061e-13 | 12618 | 0 | `False` |
| `wide_phi2` | `FAST` | 14 | 36.614 | 3.754 | 1.913e-14 | 1145 | 0 | `False` |
| `wide_phi2` | `FAST` | 15 | 57.561 | 2.388 | 1.119e-15 | 51 | 0 | `False` |
| `wide_phi2` | `FAST` | 16 | 42.099 | 3.265 | 6.846e-17 | 7 | 0 | `True` |
| `wide_phi2` | `FAST` | 17 | 65.106 | 2.111 | 3.299e-17 | 1 | 0 | `True` |
| `wide_phi2` | `FAST` | 18 | 83.372 | 1.649 | 3.299e-17 | 0 | 0 | `True` |
| `wide_phi2` | `FAST` | 20 | 82.300 | 1.670 | 3.299e-17 | 0 | 0 | `True` |
| `wide_phi2` | `FAST` | 22 | 100.060 | 1.374 | 3.299e-17 | 0 | 0 | `True` |
| `wide_phi2` | `FAST` | 24 | 117.763 | 1.167 | 3.299e-17 | 0 | 0 | `True` |
| `wide_phi2` | `ACCU` | 12 | 142.200 | 0.967 | 1.928e-12 | 131355 | 0 | `False` |
| `wide_phi2` | `ACCU` | 13 | 146.304 | 0.939 | 1.072e-13 | 9623 | 0 | `False` |
| `wide_phi2` | `ACCU` | 14 | 132.438 | 1.038 | 1.331e-14 | 1772 | 0 | `False` |
| `wide_phi2` | `ACCU` | 15 | 152.739 | 0.900 | 8.055e-16 | 90 | 0 | `False` |
| `wide_phi2` | `ACCU` | 16 | 137.616 | 0.999 | 6.846e-17 | 5 | 0 | `True` |
| `wide_phi2` | `ACCU` | 17 | 160.655 | 0.855 | 3.299e-17 | 1 | 0 | `True` |
| `wide_phi2` | `ACCU` | 18 | 168.664 | 0.815 | 3.299e-17 | 1 | 0 | `True` |
| `wide_phi2` | `ACCU` | 20 | 177.173 | 0.776 | 3.299e-17 | 0 | 0 | `True` |
| `wide_phi2` | `ACCU` | 22 | 195.964 | 0.701 | 3.299e-17 | 0 | 0 | `True` |
| `wide_phi2` | `ACCU` | 24 | 212.566 | 0.647 | 3.299e-17 | 0 | 0 | `True` |
| `wide_phi4` | `FAST` | 12 | 46.608 | 2.949 | 6.714e-09 | 1522785027 | 0 | `False` |
| `wide_phi4` | `FAST` | 13 | 50.934 | 2.698 | 7.520e-10 | 168634978 | 0 | `False` |
| `wide_phi4` | `FAST` | 14 | 37.089 | 3.706 | 2.247e-11 | 2962821 | 0 | `False` |
| `wide_phi4` | `FAST` | 15 | 58.071 | 2.367 | 5.288e-12 | 88534 | 0 | `False` |
| `wide_phi4` | `FAST` | 16 | 41.796 | 3.288 | 1.569e-13 | 75354 | 0 | `False` |
| `wide_phi4` | `FAST` | 17 | 65.465 | 2.099 | 9.616e-15 | 2164 | 0 | `False` |
| `wide_phi4` | `FAST` | 18 | 70.924 | 1.938 | 1.102e-15 | 105 | 0 | `False` |
| `wide_phi4` | `FAST` | 20 | 95.289 | 1.442 | 8.769e-17 | 0 | 0 | `True` |
| `wide_phi4` | `FAST` | 22 | 95.407 | 1.441 | 8.769e-17 | 0 | 0 | `True` |
| `wide_phi4` | `FAST` | 24 | 114.025 | 1.205 | 8.769e-17 | 0 | 0 | `True` |
| `wide_phi4` | `ACCU` | 12 | 142.173 | 0.967 | 7.694e-09 | 1590627417 | 0 | `False` |
| `wide_phi4` | `ACCU` | 13 | 146.755 | 0.937 | 7.470e-10 | 168634978 | 0 | `False` |
| `wide_phi4` | `ACCU` | 14 | 132.418 | 1.038 | 8.416e-12 | 2962821 | 0 | `False` |
| `wide_phi4` | `ACCU` | 15 | 152.752 | 0.900 | 3.699e-12 | 225207 | 0 | `False` |
| `wide_phi4` | `ACCU` | 16 | 137.461 | 1.000 | 3.433e-13 | 80318 | 0 | `False` |
| `wide_phi4` | `ACCU` | 17 | 161.198 | 0.853 | 1.452e-14 | 3003 | 0 | `False` |
| `wide_phi4` | `ACCU` | 18 | 166.921 | 0.823 | 1.041e-15 | 105 | 0 | `False` |
| `wide_phi4` | `ACCU` | 20 | 179.410 | 0.766 | 8.769e-17 | 0 | 0 | `True` |
| `wide_phi4` | `ACCU` | 22 | 191.188 | 0.719 | 8.769e-17 | 0 | 0 | `True` |
| `wide_phi4` | `ACCU` | 24 | 208.876 | 0.658 | 8.769e-17 | 0 | 0 | `True` |
| `cancel` | `FAST` | 12 | 46.876 | 2.932 | 7.800e-15 | 8883146899146374631 | 0 | `False` |
| `cancel` | `FAST` | 13 | 52.219 | 2.632 | 7.074e-16 | 3900559042171088 | 0 | `False` |
| `cancel` | `FAST` | 14 | 36.701 | 3.745 | 6.791e-17 | 383792915804301 | 0 | `True` |
| `cancel` | `FAST` | 15 | 58.875 | 2.334 | 4.374e-18 | 49180349803863 | 0 | `True` |
| `cancel` | `FAST` | 16 | 41.591 | 3.305 | 2.303e-30 | 0 | 0 | `True` |
| `cancel` | `FAST` | 17 | 66.224 | 2.075 | 2.303e-30 | 0 | 0 | `True` |
| `cancel` | `FAST` | 18 | 70.267 | 1.956 | 2.303e-30 | 0 | 0 | `True` |
| `cancel` | `FAST` | 20 | 81.130 | 1.694 | 2.303e-30 | 0 | 0 | `True` |
| `cancel` | `FAST` | 22 | 104.105 | 1.320 | 2.303e-30 | 0 | 0 | `True` |
| `cancel` | `FAST` | 24 | 117.908 | 1.166 | 2.303e-30 | 0 | 0 | `True` |
| `cancel` | `ACCU` | 12 | 142.037 | 0.968 | 7.800e-15 | 8883146899146374631 | 0 | `False` |
| `cancel` | `ACCU` | 13 | 147.388 | 0.932 | 5.811e-16 | 3900559042171088 | 0 | `False` |
| `cancel` | `ACCU` | 14 | 132.250 | 1.039 | 5.035e-17 | 182900789992917 | 0 | `True` |
| `cancel` | `ACCU` | 15 | 154.552 | 0.889 | 2.749e-18 | 62842155216737 | 0 | `True` |
| `cancel` | `ACCU` | 16 | 137.289 | 1.001 | 2.303e-30 | 0 | 0 | `True` |
| `cancel` | `ACCU` | 17 | 161.465 | 0.851 | 2.303e-30 | 0 | 0 | `True` |
| `cancel` | `ACCU` | 18 | 165.232 | 0.832 | 2.303e-30 | 0 | 0 | `True` |
| `cancel` | `ACCU` | 20 | 176.143 | 0.780 | 2.303e-30 | 0 | 0 | `True` |
| `cancel` | `ACCU` | 22 | 198.969 | 0.691 | 2.303e-30 | 0 | 0 | `True` |
| `cancel` | `ACCU` | 24 | 213.021 | 0.645 | 2.303e-30 | 0 | 0 | `True` |

### Shape `8192^3` (`status=measured`)

| Distribution | Native FP64 `err_elem` | `s*` FAST (FP64) | `s*` ACCU (FP64) | `s*` FAST (<=1 ULP) | `s*` ACCU (<=1 ULP) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `uniform` (U[-1, 1)) | 1.280e-16 | 14 | 14 | 16 | 16 |
| `hpl` (HPL (phi=0.5)) | 2.704e-16 | 14 | 14 | 18 | 16 |
| `wide_phi1` (Wide (phi=1.0)) | 4.285e-16 | 16 | 16 | 18 | 18 |
| `wide_phi2` (Wide (phi=2.0)) | 4.873e-15 | 16 | 16 | 18 | 18 |
| `wide_phi4` (Wide (phi=4.0)) | 9.561e-15 | 20 | 20 | 20 | 20 |
| `cancel` (Cancel (1e-12)) | 1.144e-18 | 14 | 14 | 16 | 16 |

| Dist | Mode | `s` | Median ms | TFLOPS | `err_elem` | `max_ulp` | Quant Max ULP | Meets FP64 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `uniform` | `FAST` | 12 | 295.693 | 3.718 | 3.037e-14 | 2831953 | 0 | `False` |
| `uniform` | `FAST` | 14 | 275.651 | 3.989 | 1.827e-16 | 5567 | 0 | `True` |
| `uniform` | `FAST` | 16 | 313.425 | 3.508 | 3.076e-18 | 0 | 0 | `True` |
| `uniform` | `FAST` | 18 | 441.168 | 2.492 | 3.076e-18 | 0 | 0 | `True` |
| `uniform` | `FAST` | 20 | 503.961 | 2.182 | 3.076e-18 | 0 | 0 | `True` |
| `uniform` | `ACCU` | 12 | 697.311 | 1.577 | 3.037e-14 | 2831953 | 0 | `False` |
| `uniform` | `ACCU` | 14 | 676.115 | 1.626 | 1.442e-16 | 3949 | 0 | `True` |
| `uniform` | `ACCU` | 16 | 713.339 | 1.541 | 3.076e-18 | 0 | 0 | `True` |
| `uniform` | `ACCU` | 18 | 841.236 | 1.307 | 3.076e-18 | 0 | 0 | `True` |
| `uniform` | `ACCU` | 20 | 902.394 | 1.218 | 3.076e-18 | 0 | 0 | `True` |
| `hpl` | `FAST` | 12 | 296.084 | 3.714 | 4.978e-14 | 519868 | 0 | `False` |
| `hpl` | `FAST` | 14 | 276.282 | 3.980 | 2.156e-16 | 1765 | 0 | `True` |
| `hpl` | `FAST` | 16 | 313.445 | 3.508 | 3.859e-18 | 4 | 0 | `True` |
| `hpl` | `FAST` | 18 | 457.057 | 2.406 | 3.859e-18 | 0 | 0 | `True` |
| `hpl` | `FAST` | 20 | 501.539 | 2.192 | 3.859e-18 | 0 | 0 | `True` |
| `hpl` | `ACCU` | 12 | 702.357 | 1.565 | 4.603e-14 | 405499 | 0 | `False` |
| `hpl` | `ACCU` | 14 | 677.431 | 1.623 | 1.528e-16 | 1138 | 0 | `True` |
| `hpl` | `ACCU` | 16 | 713.738 | 1.540 | 3.859e-18 | 1 | 0 | `True` |
| `hpl` | `ACCU` | 18 | 860.945 | 1.277 | 3.859e-18 | 0 | 0 | `True` |
| `hpl` | `ACCU` | 20 | 905.090 | 1.215 | 3.859e-18 | 0 | 0 | `True` |
| `wide_phi1` | `FAST` | 12 | 295.646 | 3.719 | 9.049e-14 | 318807 | 0 | `False` |
| `wide_phi1` | `FAST` | 14 | 276.085 | 3.983 | 3.571e-16 | 937 | 0 | `False` |
| `wide_phi1` | `FAST` | 16 | 313.111 | 3.512 | 5.849e-18 | 4 | 0 | `True` |
| `wide_phi1` | `FAST` | 18 | 459.250 | 2.394 | 5.849e-18 | 0 | 0 | `True` |
| `wide_phi1` | `FAST` | 20 | 501.637 | 2.192 | 5.849e-18 | 0 | 0 | `True` |
| `wide_phi1` | `ACCU` | 12 | 698.400 | 1.574 | 7.455e-14 | 158643 | 0 | `False` |
| `wide_phi1` | `ACCU` | 14 | 675.450 | 1.628 | 3.571e-16 | 937 | 0 | `False` |
| `wide_phi1` | `ACCU` | 16 | 712.402 | 1.543 | 5.849e-18 | 2 | 0 | `True` |
| `wide_phi1` | `ACCU` | 18 | 861.664 | 1.276 | 5.849e-18 | 0 | 0 | `True` |
| `wide_phi1` | `ACCU` | 20 | 903.720 | 1.217 | 5.849e-18 | 0 | 0 | `True` |
| `wide_phi2` | `FAST` | 12 | 299.995 | 3.665 | 1.386e-12 | 2330809 | 0 | `False` |
| `wide_phi2` | `FAST` | 14 | 275.909 | 3.985 | 5.168e-15 | 9474 | 0 | `False` |
| `wide_phi2` | `FAST` | 16 | 333.746 | 3.294 | 3.944e-17 | 48 | 0 | `True` |
| `wide_phi2` | `FAST` | 18 | 487.671 | 2.255 | 3.500e-17 | 0 | 0 | `True` |
| `wide_phi2` | `FAST` | 20 | 512.658 | 2.145 | 3.500e-17 | 0 | 0 | `True` |
| `wide_phi2` | `ACCU` | 12 | 697.992 | 1.575 | 1.386e-12 | 795161 | 0 | `False` |
| `wide_phi2` | `ACCU` | 14 | 674.905 | 1.629 | 7.519e-15 | 4145 | 0 | `False` |
| `wide_phi2` | `ACCU` | 16 | 712.883 | 1.542 | 4.774e-17 | 26 | 0 | `True` |
| `wide_phi2` | `ACCU` | 18 | 856.082 | 1.284 | 3.500e-17 | 1 | 0 | `True` |
| `wide_phi2` | `ACCU` | 20 | 912.708 | 1.205 | 3.500e-17 | 0 | 0 | `True` |
| `wide_phi4` | `FAST` | 12 | 296.856 | 3.704 | 2.736e-08 | 2444342669 | 0 | `False` |
| `wide_phi4` | `FAST` | 14 | 279.026 | 3.941 | 1.184e-10 | 10580970 | 0 | `False` |
| `wide_phi4` | `FAST` | 16 | 339.843 | 3.235 | 6.126e-13 | 64867 | 0 | `False` |
| `wide_phi4` | `FAST` | 18 | 451.271 | 2.436 | 5.129e-15 | 458 | 0 | `False` |
| `wide_phi4` | `FAST` | 20 | 521.511 | 2.108 | 7.509e-17 | 1 | 0 | `True` |
| `wide_phi4` | `ACCU` | 12 | 699.905 | 1.571 | 2.736e-08 | 2444342669 | 0 | `False` |
| `wide_phi4` | `ACCU` | 14 | 675.170 | 1.628 | 1.184e-10 | 18656774 | 0 | `False` |
| `wide_phi4` | `ACCU` | 16 | 714.438 | 1.539 | 1.010e-12 | 214792 | 0 | `False` |
| `wide_phi4` | `ACCU` | 18 | 847.003 | 1.298 | 5.129e-15 | 458 | 0 | `False` |
| `wide_phi4` | `ACCU` | 20 | 919.258 | 1.196 | 7.509e-17 | 1 | 0 | `True` |
| `cancel` | `FAST` | 12 | 298.561 | 3.683 | 1.458e-14 | 8894289819018557682 | 0 | `False` |
| `cancel` | `FAST` | 14 | 280.483 | 3.920 | 4.295e-17 | 495315361456081 | 0 | `True` |
| `cancel` | `FAST` | 16 | 322.380 | 3.411 | 1.227e-30 | 0 | 0 | `True` |
| `cancel` | `FAST` | 18 | 452.911 | 2.428 | 1.227e-30 | 0 | 0 | `True` |
| `cancel` | `FAST` | 20 | 515.452 | 2.133 | 1.227e-30 | 0 | 0 | `True` |
| `cancel` | `ACCU` | 12 | 702.582 | 1.565 | 1.247e-14 | 8887003676131726319 | 0 | `False` |
| `cancel` | `ACCU` | 14 | 676.626 | 1.625 | 4.295e-17 | 495315361456081 | 0 | `True` |
| `cancel` | `ACCU` | 16 | 714.971 | 1.538 | 1.227e-30 | 0 | 0 | `True` |
| `cancel` | `ACCU` | 18 | 847.700 | 1.297 | 1.227e-30 | 0 | 0 | `True` |
| `cancel` | `ACCU` | 20 | 908.615 | 1.210 | 1.227e-30 | 0 | 0 | `True` |


## Section 2 — Large-N Hybrid Solver Scaling (`solver`)

`s=16`, `gpu_dsyrk_supported=True`, `measured_sizes=[1024, 2048, 4096, 8192, 16384]`, `skipped_sizes=[]`.

### Hybrid LU (`dgetrf` + `dgetrs`)

| `N` | Config | `nb` | Total ms | GFLOPS | `info` | NoCopy | HPL Bwd Err | `factor_res` |
| ---: | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| 1024 | `lu_lookahead_openblas` | 256 | 7.630 | 93.8 | 0 | `True` | 0.0032 | 4.021e-18 |
| 1024 | `lu_lookahead_accel` | 256 | 8.466 | 84.6 | 0 | `True` | 0.0033 | 4.009e-18 |
| 1024 | `lu_native_openblas` | 256 | 4.124 | 173.6 | 0 | `False` | 0.0029 | 3.679e-18 |
| 1024 | `lu_native_accelerate` | 256 | 6.031 | 118.7 | 0 | `False` | 0.0051 | 3.675e-18 |
| 2048 | `lu_lookahead_openblas` | 512 | 25.050 | 228.6 | 0 | `True` | 0.0029 | 3.744e-18 |
| 2048 | `lu_lookahead_accel` | 512 | 31.207 | 183.5 | 0 | `True` | 0.0029 | 3.739e-18 |
| 2048 | `lu_native_openblas` | 512 | 24.102 | 237.6 | 0 | `False` | 0.0030 | 3.174e-18 |
| 2048 | `lu_native_accelerate` | 512 | 27.658 | 207.1 | 0 | `False` | 0.0027 | 3.172e-18 |
| 4096 | `lu_lookahead_openblas` | 512 | 93.993 | 487.4 | 0 | `True` | 0.0026 | 3.639e-18 |
| 4096 | `lu_lookahead_accel` | 512 | 102.267 | 448.0 | 0 | `True` | 0.0030 | 3.638e-18 |
| 4096 | `lu_native_openblas` | 512 | 149.098 | 307.3 | 0 | `False` | 0.0024 | 2.711e-18 |
| 4096 | `lu_native_accelerate` | 512 | 133.281 | 343.7 | 0 | `False` | 0.0028 | 2.710e-18 |
| 8192 | `lu_lookahead_openblas` | 512 | 434.868 | 842.8 | 0 | `True` | 0.0024 | 3.542e-18 |
| 8192 | `lu_lookahead_accel` | 512 | 388.895 | 942.4 | 0 | `True` | 0.0026 | 3.542e-18 |
| 8192 | `lu_native_openblas` | 512 | 955.572 | 383.5 | 0 | `False` | 0.0026 | 2.313e-18 |
| 8192 | `lu_native_accelerate` | 512 | 877.053 | 417.9 | 0 | `False` | 0.0028 | 2.314e-18 |
| 16384 | `lu_lookahead_openblas` | 512 | 2481.449 | 1181.6 | 0 | `True` | 0.0025 | 3.449e-18 |
| 16384 | `lu_lookahead_accel` | 512 | 2091.067 | 1402.2 | 0 | `True` | 0.0025 | 3.449e-18 |
| 16384 | `lu_native_openblas` | 512 | 7199.755 | 407.2 | 0 | `False` | 0.0024 | 1.988e-18 |
| 16384 | `lu_native_accelerate` | 512 | 6404.902 | 457.8 | 0 | `False` | 0.0024 | 1.988e-18 |

### Hybrid Cholesky (`dpotrf` + `dpotrs`)

| `N` | Config | `nb` | Total ms | GFLOPS | `info` | NoCopy | HPL Bwd Err | `factor_res` |
| ---: | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| 1024 | `chol_gpu_dsyrk_openblas` | 256 | 4.520 | 79.2 | 0 | `True` | 0.0017 | 2.006e-19 |
| 1024 | `chol_gpu_dsyrk_accel` | 256 | 3.676 | 97.4 | 0 | `True` | 0.0016 | 5.244e-19 |
| 1024 | `chol_blocked_syrk_openblas` | 256 | 5.184 | 69.0 | 0 | `True` | 0.0016 | 2.162e-19 |
| 1024 | `chol_blocked_syrk_accel` | 256 | 5.753 | 62.2 | 0 | `True` | 0.0018 | 1.010e-18 |
| 1024 | `chol_native_openblas` | 256 | 2.011 | 177.9 | 0 | `False` | 0.0017 | 2.515e-19 |
| 1024 | `chol_native_accelerate` | 256 | 1.328 | 269.5 | 0 | `False` | 0.0017 | 1.015e-18 |
| 2048 | `chol_gpu_dsyrk_openblas` | 512 | 14.903 | 192.1 | 0 | `True` | 0.0012 | 1.144e-19 |
| 2048 | `chol_gpu_dsyrk_accel` | 512 | 13.208 | 216.8 | 0 | `True` | 0.0013 | 3.769e-19 |
| 2048 | `chol_blocked_syrk_openblas` | 512 | 15.729 | 182.0 | 0 | `True` | 0.0012 | 1.307e-19 |
| 2048 | `chol_blocked_syrk_accel` | 512 | 14.047 | 203.8 | 0 | `True` | 0.0018 | 7.206e-19 |
| 2048 | `chol_native_openblas` | 512 | 11.337 | 252.6 | 0 | `False` | 0.0012 | 1.590e-19 |
| 2048 | `chol_native_accelerate` | 512 | 11.090 | 258.2 | 0 | `False` | 0.0017 | 7.269e-19 |
| 4096 | `chol_gpu_dsyrk_openblas` | 512 | 51.389 | 445.7 | 0 | `True` | 0.0005 | 6.188e-20 |
| 4096 | `chol_gpu_dsyrk_accel` | 512 | 44.705 | 512.4 | 0 | `True` | 0.0005 | 1.923e-19 |
| 4096 | `chol_blocked_syrk_openblas` | 512 | 70.034 | 327.1 | 0 | `True` | 0.0005 | 7.021e-20 |
| 4096 | `chol_blocked_syrk_accel` | 512 | 60.435 | 379.0 | 0 | `True` | 0.0007 | 5.165e-19 |
| 4096 | `chol_native_openblas` | 512 | 71.354 | 321.0 | 0 | `False` | 0.0005 | 1.079e-19 |
| 4096 | `chol_native_accelerate` | 512 | 49.725 | 460.7 | 0 | `False` | 0.0007 | 5.240e-19 |
| 8192 | `chol_gpu_dsyrk_openblas` | 512 | 220.086 | 832.6 | 0 | `True` | 0.0003 | 3.400e-20 |
| 8192 | `chol_gpu_dsyrk_accel` | 512 | 194.986 | 939.8 | 0 | `True` | 0.0003 | 9.678e-20 |
| 8192 | `chol_blocked_syrk_openblas` | 512 | 289.681 | 632.6 | 0 | `True` | 0.0003 | 3.797e-20 |
| 8192 | `chol_blocked_syrk_accel` | 512 | 258.474 | 709.0 | 0 | `True` | 0.0003 | 3.655e-19 |
| 8192 | `chol_native_openblas` | 512 | 495.450 | 369.9 | 0 | `False` | 0.0002 | 7.414e-20 |
| 8192 | `chol_native_accelerate` | 512 | 377.546 | 485.4 | 0 | `False` | 0.0003 | 3.713e-19 |
| 16384 | `chol_gpu_dsyrk_openblas` | 512 | 1180.275 | 1242.1 | 0 | `True` | 0.0002 | 1.985e-20 |
| 16384 | `chol_gpu_dsyrk_accel` | 512 | 1121.645 | 1307.0 | 0 | `True` | 0.0002 | 4.966e-20 |
| 16384 | `chol_blocked_syrk_openblas` | 512 | 1416.405 | 1035.0 | 0 | `True` | 0.0001 | 2.157e-20 |
| 16384 | `chol_blocked_syrk_accel` | 512 | 1307.268 | 1121.4 | 0 | `True` | 0.0002 | 2.593e-19 |
| 16384 | `chol_native_openblas` | 512 | 3763.654 | 389.5 | 0 | `False` | 0.0001 | 5.186e-20 |
| 16384 | `chol_native_accelerate` | 512 | 2977.534 | 492.4 | 0 | `False` | 0.0002 | 2.634e-19 |

## Section 3 — Dual-Domain `mactop` Energy Comparison (`energy`)

| Shape | Workload | Window GFLOPS | SoC Pkg W | SoC GFLOPS/W | SMC W (Confirmed) | SMC GFLOPS/W | Confirmed Ratio | GPU/CPU/DRAM W | Thermal |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `4096^3` | `metal_s14` | 3510.4 | 49.34 | 71.15 | 95.99 | 36.57 | 100.0% | `35.5/5.3/8.5` | `nominal -> nominal` |
| `4096^3` | `metal_s16` | 3139.4 | 51.02 | 61.53 | 98.85 | 31.76 | 100.0% | `37.8/4.7/8.5` | `nominal -> nominal` |
| `4096^3` | `cpu_accelerate` | 602.3 | 27.57 | 21.84 | 36.75 | 16.39 | 100.0% | `0.2/26.6/0.8` | `nominal -> nominal` |
| `4096^3` | `cpu_openblas` | 482.9 | 18.72 | 25.80 | 26.78 | 18.04 | 100.0% | `0.2/17.7/0.8` | `nominal -> nominal` |
| `8192^3` | `metal_s14` | 3794.6 | 48.82 | 77.73 | 97.48 | 38.93 | 100.0% | `36.0/4.2/8.6` | `nominal -> nominal` |
| `8192^3` | `metal_s16` | 3409.2 | 50.19 | 67.92 | 101.54 | 33.57 | 100.0% | `38.6/2.7/8.9` | `nominal -> nominal` |
| `8192^3` | `cpu_accelerate` | 522.7 | 25.76 | 20.29 | 33.29 | 15.70 | 95.5% | `0.2/24.8/0.8` | `nominal -> nominal` |
| `8192^3` | `cpu_openblas` | 471.7 | 18.58 | 25.39 | 25.37 | 18.59 | 100.0% | `0.2/17.7/0.7` | `nominal -> nominal` |

## Publication Figures

- `pareto_spectrum`: `results/figures/m5_pro_pareto_spectrum.svg`
- `solver_scaling`: `results/figures/m5_pro_solver_scaling.svg`
- `energy_efficiency`: `results/figures/m5_pro_energy_efficiency.svg`
