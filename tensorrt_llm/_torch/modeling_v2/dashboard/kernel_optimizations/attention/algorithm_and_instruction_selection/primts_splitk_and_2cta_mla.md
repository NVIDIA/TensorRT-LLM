<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# PrimTS 2-CTA & Split-KV MLA Decode

Replaces generic single-CTA FMHA with Blackwell 2-CTA (`cta_group::2`) or PrimTS static-tile split-KV decode kernels for low-batch latency and long KV contexts.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `kimi_k31` | `kimi_k31_pro_mxfp4__sm_103__tep` | `num_heads=96` (D576, `top_k=2048`), decode/verify low-M generation batches | `mla_decode_2cta_kernel.py` + `mla_decode_2cta_scheduler.py` (`cta_group::2` PrimTS) |
| `minimax_m3` | `minimax_m3_nvfp4__sm_107__tp2` | Dense layers `1..48` decode tokens (`fullctx`), Drafter full-ctx decode | `m3_fullctx_decode.py` / `ops/attention/fullctx.py` PrimTS split-KV (`m3_drafter_attn`) |
| `minimax_m3` | `minimax_m3_nvfp4__sm_107__tp4` | Dense layers `1..48` decode tokens, Drafter full-ctx decode | `m3_fullctx_decode.py` PrimTS split-KV |
| `minimax_m3` | `minimax_m3_nvfp4__sm_107__tp8` | Dense layers `1..48` decode tokens, Drafter full-ctx decode | `m3_fullctx_decode.py` PrimTS split-KV |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp2` | Dense layers `0..2`, `M<=48` (or `<=8`), `kv_len <= FULLCTX_DECODE_MAX_KV_LEN` | `m3_fullctx_decode.py` PrimTS split-KV + `m3_drafter_attn` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp4` | Dense layers `0..2`, `M<=48`, `kv_len <= FULLCTX_DECODE_MAX_KV_LEN` | `m3_fullctx_decode.py` PrimTS split-KV + `m3_drafter_attn` |
| `minimax_m3` | `minimax_m3_1_flash_nvfp4__sm_107__tp8` | Dense layers `0..2`, `M<=32` (`<=8` default), `kv_len <= 2^21` | `m3_fullctx_decode.py` PrimTS split-KV + `m3_drafter_attn` |
| `glm5_next` | `glm_5_3_flash_nvfp4__sm_10x__tp4` | `T * nsplit <= 2 * SMs` (4x SMs for query-tiled decode) | `csrc/kernels/mla_ts.cu` C++ TS split-KV MLA decode |
