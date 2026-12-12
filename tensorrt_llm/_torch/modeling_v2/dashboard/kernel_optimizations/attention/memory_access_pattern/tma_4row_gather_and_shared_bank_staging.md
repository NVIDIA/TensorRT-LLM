<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Blackwell 4-Row TMA Gather & Bank-Conflict-Free Staging

Stages sparse KV rows using Blackwell 4-row TMA gathers or bank-conflict-free shared-memory staging buffers before attention tensor-core loops.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `kimi_k31` | `kimi_k31_pro_mxfp4__sm_103__tep` | `num_heads=96`, `top_k=2048` sparse MLA decode steps | `mla_decode_helpers_gather.py` (4-row TMA gather in PrimTS MLA decode) |
| `deepseek_v41` | `flash_nvfp4__sm_103__dep2` | Context prefill chunks (`num_contexts > 0`) | `csa2_shared_stage.py` (`stage_shared_rows` bank-aligned FP8 staging) |
| `deepseek_v41` | `flash_nvfp4__sm_103__tep8_moe_tp4_ep2` | Context prefill chunks (`num_contexts > 0`) | `csa2_shared_stage.py` (`stage_shared_rows`) |
