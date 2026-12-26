<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Communication Kernel Optimizations

Unifies AllReduce, AllGather, ReduceScatter, Pure IPC collectives, Sequence-Parallel exchanges, MoE AllToAll, Helix CP AllToAll, and Engram peer-memory exchanges across Modeling V2.

- [standard_ops.md](standard_ops.md) — Existing `catalog/` / engine ops, proposed standalone `OpWrapper` candidates, and model-specific exclusions
- [`algorithm_and_instruction_selection/`](algorithm_and_instruction_selection/README.md)
- [`overlap/`](overlap/README.md)
- [`memory_access_pattern/`](memory_access_pattern/README.md)
- [`memory_access_elimination/`](memory_access_elimination/README.md)
- [`weight_preprocessing/`](weight_preprocessing/README.md)

## Cross-Optimization `M`-Spectrum Adoption Matrix

Counts below list **`Targets (Models)`** observed using each technique across token-row (`M`) regimes (out of **49** total Targets / **13** Model families).

| Optimization Technique | Adopted / Eligible | `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|---|---|
| [Adaptive One/Two-Shot Lamport & Multimem](algorithm_and_instruction_selection/adaptive_oneshot_twoshot_lamport_and_multimem.md) | **24/37** | 23 (6) | 23 (6) | 13 (4) | 7 (3) | 7 (4) |
| [Pure IPC & One-Sided NVLink / Helix A2A](algorithm_and_instruction_selection/pure_ipc_and_one_sided_nvlink_exchange.md) | **11/47** | 9 (4) | 9 (4) | 8 (3) | 4 (2) | 4 (2) |
| [Intra-Cluster `st.async` DSMEM Mailbox](algorithm_and_instruction_selection/cluster_st_async_dsmem_exchange.md) | **13/48** | 12 (3) | 11 (3) | 6 (2) | 1 (1) | 0 |
| [Producer `AR_PUSH` & PDL Release Policies](overlap/producer_ar_push_and_pdl_release_policies.md) | **23/37** | 23 (6) | 19 (5) | 10 (2) | 5 (2) | 4 (1) |
| [Async Engram & MegaMoE/Helix A2A Overlap](overlap/async_engram_and_a2a_compute_overlap.md) | **10/22** | 10 (5) | 10 (5) | 10 (5) | 6 (4) | 1 (1) |
| [128-Row SP IPC Scale Alignment](memory_access_pattern/ipc_128row_scale_alignment_and_mailboxes.md) | **3/28** | 0 | 0 | 0 | 0 | 3 (1) |
| [Ping-Pong Lamport & Paired Mailboxes](memory_access_pattern/ipc_128row_scale_alignment_and_mailboxes.md) | **8/47** | 8 (3) | 8 (3) | 4 (2) | 3 (2) | 1 (1) |
| [Fused Vocab AllGather+Cast (`bf16->fp32`)](memory_access_pattern/fused_vocab_allgather_cast_and_lastdim_gather.md) | **14/47** | 14 (4) | 14 (4) | 7 (3) | 0 | 0 |
| [Fused AR + Residual + Norm/mHC/AttnRes (+ Quant)](memory_access_elimination/allreduce_residual_norm_quant_and_mhc_boundaries.md) | **36/47** | 35 (9) | 35 (9) | 20 (8) | 13 (7) | 13 (7) |
| [Fused A2A Combine & Helix LSE Tail](memory_access_elimination/fused_a2a_combine_and_helix_lse_tail.md) | **11/22** | 11 (5) | 11 (5) | 7 (5) | 6 (4) | 1 (1) |
| [Static IPC Arenas & Engram Slot Tables](weight_preprocessing/static_ipc_arenas_engram_tables_and_slot_maps.md) | **27/47** | *(all M)* | *(all M)* | *(all M)* | *(all M)* | *(all M)* |

## Execution Slots & Composability Map

| Execution Slot / Role | Mutually Exclusive Alternatives (Pick 1 per Collective Boundary) | Composable Modifiers (Stackable Across Slots) |
|---|---|---|
| **TP AllReduce / SP Ring** | `One-Shot Lamport / Multimem AR` (`M <= 32..3072`) \| `Two-Shot ReduceScatter+AllGather` (large `M`) \| `Pure-IPC SP Ring` (`Tp2ctxIpcWorkspace`) \| stock `catalog/comm/allreduce` | `Producer AR_PUSH`, `"output_safe"` PDL Release, `Ping-Pong Lamport Mailboxes`, `128-Row SP IPC Scale Alignment`, `Fused AR+Residual+Norm/mHC/AttnRes (+ Quant)` |
| **EP / CP / Peer Exchange** | `MEGAMOE_CUTEDSL` / `Fused A2A Combine` \| `One-Sided NVLink Group Exchange` \| `Helix Tail LSE Merge` \| `NVLinkOneSided` / `HelixAllToAllNative` | `Async Engram / A2A Compute Overlap`, `Static IPC Arenas & Slot Maps` |
| **Intra-Cluster & Vocab Gather** | `Fused Vocab AllGather+Cast` (`bf16->fp32`) \| `Vocab-Sharded Verify` (skips gather); `st.async DSMEM Mailbox` \| `barrier.cluster` / HBM reduce | `Ping-Pong Mailboxes`, `mbarrier.test_wait` cluster acquire |

## Observed End-to-End Composition Chains

| Workload Regime | Representative Target | Composed Communication Stack |
|---|---|---|
| **Low-`M` TP Decode (`M <= 32`)** | `kimi_k31/sm_107__tep8`, `minimax_m3_1/tp4` | `Producer AR_PUSH` (`"output_safe"` PDL) → `Ping-Pong Lamport Mailbox` → `Fused AR+Residual+Norm/AttnRes+MXFP8` |
| **SP Prefill (`M = 4097..16384`)** | `minimax_m3_1/tp2ctx` | `128-Row SP IPC Alignment` + `Pure-IPC Tp2ctxIpcWorkspace` + `ctxBoundaryNormQuant` |
| **EP / Engram Decode (`M <= 2048`)** | `deepseek_v41/dep` | `Static IPC Arenas & Engram Slot Maps` + `Async Engram aux_stream Overlap` + `MEGAMOE_CUTEDSL` (`Fused A2A Combine`) |

## `communication/` Dimension Notes

- **Token Rows (`M`)** govern `One-Shot Lamport` / `AR_PUSH` (`O(M * TP)`) vs. `Two-Shot` / `SP IPC Ring` (`M > 64..4096`).
- **Parallelism Role (`Attn-TP>1` vs `DEP/ADP` vs `Helix-CP`)** cleanly separates TP AllReduce/Vocab-AllGather from EP/Helix/Engram peer-memory exchanges.
