<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# AllToAll & Cross-Rank Exchange — Memory Access Elimination

- **Combine Fused into MoE FC2 Epilogue (`ep_moe_fused.py` / MegaMoE)**:
  - `kimi_k31/sm_103__dep` (`ep_moe_fused.py`, `w4a8_ep_moe_fused.py`) and all `MEGAMOE_CUTEDSL` targets (`deepseek_v41/dep`, `kimi_k31/dep16`, `kimi_k3_vl/dep16`, `glm_moe_dsa/ht`, `minimax_m3_1/dep`): write routed FC2 outputs directly across NVLink combine destinations instead of staging local BF16 unfinalized buffers first.
- **Fused Helix Split-KV Fold + V Up-Projection + A2A + LSE Combine**:
  - `kimi_k3_vl` (`helix_a2a_fused.py`, `k3_helix_tail.py`, `k3_helix_tail_ull.py`) & `kimi_k31/helix8` (`rubin_dflash2_helix_combine.py`): fuse local attention partial reduction with peer exchange and LSE merge in one kernel.
- **Dual-Shard Single-Launch AllGather (`engram_ll_allgather_pair.py`)**:
  - `deepseek_v41/tep8`: halves collective launch & barrier overhead when exchanging paired Engram tensors.
- **Quantized In-Bucket Dispatch Staging**:
  - `kimi_k31/dep16` (`rubin_megamoe_quantize.py`, `rubin_megamoe_in_bucket.py`) & `deepseek_v41/dep` (`megamoe_stage_inputs.py`): quantizes activations straight into symmetric dispatch buckets.
