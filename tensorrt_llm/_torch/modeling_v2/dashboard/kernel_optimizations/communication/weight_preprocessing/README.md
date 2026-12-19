<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Communication — Weight & Parameter Preprocessing

- [static_ipc_arenas_engram_tables_and_slot_maps.md](static_ipc_arenas_engram_tables_and_slot_maps.md) — Static IPC/Multicast Arenas, Engram Prime-Hash Tables & Slot Maps

## Axis Adoption & Dimension Summary

Counts show **`Targets (Models)`** across `M` regimes and the technique's primary governing dimensions.

| Optimization | Adopted / Eligible | Governing Dimensions | `M=1..8` | `M=9..32` | `M=33..64` | `M=65..512` | `M>512` |
|---|---|---|---|---|---|---|---|
| [Static IPC Arenas & Engram Slot Tables](static_ipc_arenas_engram_tables_and_slot_maps.md) | **27/47** | `Multi-Rank Setup`, `Static Init` (`M`-invariant) | *(all M)* | *(all M)* | *(all M)* | *(all M)* | *(all M)* |
