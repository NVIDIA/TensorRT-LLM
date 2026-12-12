<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# AllToAll & Cross-Rank Exchange — Memory Access Pattern Optimization

- **Contiguous Bucket Symmetric Heaps**:
  - `deepseek_v41/dep` (`megamoe_workspace.py`, `megamoe_stage_inputs.py`), `kimi_k31/dep16` (`rubin_megamoe.py`), `glm_moe_dsa/ht` (`constants.py`): organize symmetric NVLink buffers by token-bucket slots so peer DMA/stores write contiguous rank-major regions.
- **Paired Equal-Shape Row Buffers (`engram_ll_allgather_pair.py`)**:
  - `deepseek_v41/tep8`: packs two `[rows, width]` shards into contiguous peer exchange payloads to amortize barrier latency and maximize NVLink transaction size.
- **DFlash2 Helix Context Page Ownership Layout**:
  - `kimi_k31/helix8` (`helix_draft_shard.py`, `rubin_dflash2_window_plan.py`) & `kimi_k3_vl` (`helix_paged_latent.py`): aligns CP-owned draft context blocks so each rank reads contiguous local pages before LSE exchange.
