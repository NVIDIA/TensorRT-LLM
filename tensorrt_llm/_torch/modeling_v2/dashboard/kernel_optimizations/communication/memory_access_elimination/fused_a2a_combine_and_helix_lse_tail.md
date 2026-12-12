<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Fused A2A Combine, Helix LSE Tail & Paired Peer Gather

Eliminates separate dispatch/combine barriers or attention reduction passes by folding EP combine into MoE FC2 epilogues, fusing Helix split-KV fold + V-proj + A2A + LSE merge, or pairing dual-shard peer gathers.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `kimi_k31` | `kimi_k31_pro_mxfp4__sm_103__dep`, `kimi_k31_pro_nvfp4__sm_107__dep16`, `helix8` | `dep`: `M <= 256`; `helix8`: all CP generation tokens | `ep_moe_fused.py`, `w4a8_ep_moe_fused.py`, `rubin_dflash2_helix_combine.py` |
| `kimi_k3_vl` | `helix8_moeep8`, `helix8_moetp2ep4`, `helix16`, `dep16` | Helix CP generation steps; `dep16` MegaMoE steps | `helix_a2a_fused.py`, `k3_helix_tail.py`, `k3_helix_tail_ull.py`, `MEGAMOE_CUTEDSL` |
| `deepseek_v41` | `flash_nvfp4__sm_103__dep`, `tep8_moe_tp4_ep2` | `dep`: `M <= 8192` MegaMoE combine; `tep8`: dual-shard Engram gather | `cute_dsl_megamoe_nvfp4.py`, `engram_ll_allgather_pair.py` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_107__high_throughput` | MegaMoE DEP4/DEP16 generation (`M <= 192`+ buckets) | `MEGAMOE_CUTEDSL` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__dep` | MegaMoE DEP4/8/16 generation (`M <= _SM107_GENPHASE_MAX_TOKENS_PER_RANK`) | `RubinInferenceGenphaseMegaMoE` |
