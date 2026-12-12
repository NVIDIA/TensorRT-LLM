<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Query-Group Union Sparse MLA (MTP / Verify)

Computes sparse MLA decode across the union of Top-K selections of a request's verification query rows (`1 + draft_len`), amortizing KV page loads across speculative verify tokens.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tep4` | Verify steps `M <= 64` with `MTP 1/2/3/4/5/6` (`H=16, topk=2048`) | `self_attn_fmha_sparse_mla_union_h16_qk576_v512_topk2048_fp8_bf16.py` / `cute_dsl_sparse_mla_decode_union.py` |
| `glm5_next` | `glm_5_3_flash_nvfp4__sm_10x__tp4` | Verify steps `dt <= 8`, cluster decode `T <= 12` (`kAttnClusterMaxTokens=12`), tiled decode `B * ceil(dt/qt) >= 64` (`ATTN_TILED_MIN=64`) | `csrc/kernels/fmla_union.cu` + `sparse_mla_fmla.cu` + `sparse_mla_umma.cu` |
