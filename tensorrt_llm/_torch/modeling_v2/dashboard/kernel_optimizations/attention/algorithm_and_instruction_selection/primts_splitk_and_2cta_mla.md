<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# PrimTS 2-CTA & Split-KV MLA Decode

Replaces generic single-CTA FMHA with Blackwell 2-CTA (`cta_group::2`) or PrimTS static-tile split-KV decode kernels for low-batch latency and long KV contexts.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Uses 2-CTA `cta_group::2` or persistent TS split-K (`T * nsplit <= 2*SMs`) so long-context decode (`kv_len` up to `2^21`) saturates SMs at low `M`. (*Tracked dimensions*: `M`, `SeqLen (KV Split)`, `Heads/Rank`, `Arch`)
- **Eligibility Condition**: Blackwell/Rubin attention decode targets (`!sm120` & `has_decode`).
- **Eligible (Architecture / Config Conditions)**: **12/13** Models (**44/49** Targets)
  - *Eligible breakdown*: `beam` (1), `deepseek_v3` (1), `deepseek_v41` (2), `glm5_next` (4), `glm_moe_dsa` (4), `gpt_oss` (1), `inkling2` (1), `kimi_k31` (7), `kimi_k3_vl` (6), `minimax_m3` (9), `mistral_large4` (6), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **3/13** Models (**8/49** Targets) — **25.0%** of eligible models / **18.2%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 8 (3) | 8 (3) | 5 (1) | 0 | 0 |

- **Stratified by Architecture**: `SM100`: **1/12** | `SM103`: **2/21** | `SM107`: **6/23** | `SM120`: **0/0**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Standard TRTLLM-Gen / FlashMLA / 16-CTA sparse decode kernels (**36**)
- **Observed Hardware Constraints & Measured Caveats**:
  - `minimax_m3_1/tp4`: runs on dense layers `0..2` (`M <= 48`, `kv_len <= FULLCTX_DECODE_MAX_KV_LEN`); `tp8` caps `M <= 32` (`kv_len <= 2^21`).

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Persistent Split-KV Concurrency Up to `kv_len = 2^21`**: Splitting KV cache blocks dynamically (`T * nsplit <= 2 * SMs`) and sharing operands via `cta_group::2` keeps SMs busy during long-context low-`M` decode.
- **Limitations, Resource Costs & Prerequisites**:
  - **Split-KV LSE Reduction Workspace**: High `nsplit` factors require an intermediate partial-LSE reduction pass and workspace allocation, losing efficiency once `M` rises past `32..48`.
- **Composable With**: `Compressed KV / Q8KV4`, `Absorbed MLA Repacking`, `PDL Early Trigger`
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive` (same decode attention call): `16-CTA Clustered Sparse Decode`, `Query-Group Union Sparse MLA`, stock `TRTLLM-Gen` / `FlashMLA`.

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
