<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Lossless 12-Bit LM Head Packing

Compresses BF16 `lm_head` / draft-head shards into lossless 12-bit fragments (`1.5 bytes/elem`) at load time, cutting weight-streaming HBM bandwidth by 25% on decode verify GEMVs.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `minimax_m3` | `m3_1_flash_*` (`tp2`, `tp4`), `m3_*` (`sm_103`/`107` `tp4`, `tp8`) | Verify steps `1 <= M <= 8` (`TARGET_HEAD_MAX_ROWS=8` when `TARGET_HEAD_CODED`) | `ops/gemm/m3_target_head.py`, `ops/spec/draft_head_reference.py` |
