<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Top-K & Sparse Indexer — Overlap

- [async_candidate_publish_and_schedule_overlap.md](async_candidate_publish_and_schedule_overlap.md) — Async `publish_stream` Candidates & Off-Path Schedule Construction
- [pdl_early_trigger_and_qb_sm_cosharing.md](pdl_early_trigger_and_qb_sm_cosharing.md) — PDL `early_trigger` & `q_b` SM Co-Sharing

## Axis Adoption & Dimension Summary

Counts show **`Targets (Models)`** across `M` regimes and the technique's primary governing dimensions.

| Optimization | Adopted / Eligible | Governing Dimensions | `M=1..8` | `M=9..32` | `M=33..64` | `M=65..512` | `M>512` |
|---|---|---|---|---|---|---|---|
| [Async `publish_stream` & Schedule Overlap](async_candidate_publish_and_schedule_overlap.md) | **11/37** | `M`, `Stream Overlap`, `Arch` | 11 (3) | 11 (3) | 10 (2) | 10 (2) | 5 (2) |
| [PDL `early_trigger` & `q_b` SM Co-Sharing](pdl_early_trigger_and_qb_sm_cosharing.md) | **7/35** | `M` (`<= 8..48`), `SM Sharing`, `Arch` | 7 (2) | 0 | 0 | 0 | 0 |
