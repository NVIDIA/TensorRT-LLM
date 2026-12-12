<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Warp-Specialized KDA, Producer Phases & SM Co-Scheduling

Overlaps heterogeneous work inside a single attention kernel or co-schedules concurrent CTAs on the same SMs via warp specialization.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `kimi_k3_vl` | `kimi_k3_nvfp4__sm_107__helix16_moetp16ep1` | Decode `B <= 8` (`q = 1`) and verify `q > 1` KDA steps | `kda/ull/kernel.py`: cluster-split KDA recurrence where a 5th warp computes `F_B` and multicasts alongside recurrence warps |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp8`, `minimax_m3_nvfp4__sm_107__tp8` | Decode `M <= 8` (`TP2_ROWS=8`) | `m3_layer/phase_producer.py` / `producer_tp8.py` (Q/K/idxQ/idxK norm+RoPE+append executed as a specialized phase inside `m3_layer`) |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_107__low_latency` | Full-context sparse decode `M <= 22` (`LATENT_MAX_TOKENS`) | `_full_context_topk.py` (streams `K=2048` Top-K on subset of SMs concurrently with MLA `q_b`) |
