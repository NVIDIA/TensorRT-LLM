<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Speculative & Sampling — Overlap

- [tail_fork_device_counter_and_capture_fork.md](tail_fork_device_counter_and_capture_fork.md) — `dspark_tailfork`, Device-Counter Release, Off-PDL Capture Fork & Dual-Stream Draft FMHA

## Axis Adoption & Dimension Summary

Counts show **`Targets (Models)`** across `M` regimes and the technique's primary governing dimensions.

| Optimization | Adopted / Eligible | Governing Dimensions | `M=1..8` | `M=9..32` | `M=33..64` | `M=65..512` | `M>512` |
|---|---|---|---|---|---|---|---|
| [`dspark_tailfork` & Off-PDL Capture Fork](tail_fork_device_counter_and_capture_fork.md) | **9/45** | `M` (`B <= 2`), `Stream Overlap`, `Arch` | 9 (1) | 6 (1) | 6 (1) | 6 (1) | 6 (1) |
