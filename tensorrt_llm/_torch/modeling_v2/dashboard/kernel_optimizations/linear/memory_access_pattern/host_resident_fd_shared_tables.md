<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Host-Resident Zero-Copy `memfd` + `SCM_RIGHTS` Tables

Keeps giant read-only lookup/embedding tables in pinned host memory (`_host_resident_empty`) and shares a single physical `memfd` across same-node ranks via `AF_UNIX` `SCM_RIGHTS` (verified by `SO_PEERCRED`), preventing host RAM replication while serving zero-copy GPU reads.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `qwen4_exp` | `qwen3_8_flash_next_fp8__sm_10x__default` | All tokens reading large chunk tables across single-node or multi-node `dep8` | `chunk_broker.py` |
| `qwen4_exp` | `qwen3_8_flash_next_nvfp4__sm_10x__default` | All tokens reading large chunk tables | `chunk_broker.py` |
| `deepseek_v41` | `flash_nvfp4__sm_103__dep`, `dep2`, `tep8_moe_tp4_ep2` | Host-resident Engram table lookups (`engram_table/`), decode `<= 2048` / context `132 CTAs` | `ops/engram/engram_table/table.py` (`ShardedFp8MultiHeadEmbedding`) |
