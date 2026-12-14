<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# mHC & Residual — Memory Access Pattern Optimization

- [four_stream_hc_layout_and_mailbox_attn_res.md](four_stream_hc_layout_and_mailbox_attn_res.md) — 4-Stream `[T, 4, H]` HC Layout, 7-CTA Slicing & Mailbox AttnRes

## Axis Adoption & Dimension Summary

Counts show **`Targets (Models)`** across `M` regimes and the technique's primary governing dimensions.

| Optimization | Adopted / Eligible | Governing Dimensions | `M=1..8` | `M=9..32` | `M=33..64` | `M=65..512` | `M>512` |
|---|---|---|---|---|---|---|---|
| [4-Stream `[T,4,H]` / 7-CTA Mailbox AttnRes](four_stream_hc_layout_and_mailbox_attn_res.md) | **11/23** | `M`, `Stream Count (4 / Snapshots)`, `H` | 11 (5) | 10 (4) | 9 (3) | 9 (3) | 8 (3) |
