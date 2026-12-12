<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Fused Vocab AllGather+Cast (`bf16 -> fp32`) & Last-Dim Gathers

Gathers sharded `[M, V/TP]` BF16 logits directly into coalesced `[M, V]` FP32 full-vocabulary buffers over multicast NVLink workspaces, or gathers dense feature/index rows along the last dimension.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `minimax_m3` | `m3_*` (`sm_103`/`107` TP) & `m3_1_flash_*` (`tp2`, `tp4`, `tp8`) | Vocab-sharded verify/sampling steps (`M <= 48`) | `allgather_cast_kernel.py` (`bf16 -> fp32` multicast gather+cast), `allgather_bf16_kernel.py` |
| `kimi_k31` | `kimi_k31_pro_mxfp4__sm_103__tep`, `dep`, `nvfp4` (`tep8`, `helix8`) | `M <= 32` / ADP vocab-parallel LM heads (`lamport_allgather` / `vocab_gather`) | `lamport_vocab_gather.py`, `lamport_allgather.py`, `adp_vocab_parallel_head.py` |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tep4` | Small-M TP4 last-dim gathers (`M <= 64`) | `tp4_allgather_lamport.py` |
| `qwen4_exp` | `qwen3_8_flash_next_fp8__sm_10x__default` | Decode QSA split index gather `1 <= M <= _INDEX_SPLIT_LAMPORT_ROWS` (`requests >= _INDEX_SPLIT_MIN_REQUESTS`) | `lamport_allgather__index_split.py` |
