<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# mHC & Residual — Overlap

- [lagged_mhc_coefficients_and_aux_stream.md](lagged_mhc_coefficients_and_aux_stream.md) — Lagged mHC Split-Boundary Coefficients on `aux_stream`
- [pdl_early_trigger_on_residual_norm.md](pdl_early_trigger_on_residual_norm.md) — PDL Pre-Wait & Early Trigger on Residual / AttnRes Boundaries

## Axis Adoption & Dimension Summary

Counts show **`Targets (Models)`** across `M` regimes and the technique's primary governing dimensions.

| Optimization | Adopted / Eligible | Governing Dimensions | `M=1..8` | `M=9..32` | `M=33..64` | `M=65..512` | `M>512` |
|---|---|---|---|---|---|---|---|
| [Lagged mHC Coeffs on `aux_stream`](lagged_mhc_coefficients_and_aux_stream.md) | **4/9** | `M`, `mHC Residual`, `Stream Overlap` | 4 (2) | 4 (2) | 2 (1) | 0 | 0 |
| [PDL Early Trigger on Residual/AttnRes](pdl_early_trigger_on_residual_norm.md) | **17/49** | `M`, `Arch` | 16 (6) | 15 (5) | 7 (4) | 3 (2) | 1 (1) |
