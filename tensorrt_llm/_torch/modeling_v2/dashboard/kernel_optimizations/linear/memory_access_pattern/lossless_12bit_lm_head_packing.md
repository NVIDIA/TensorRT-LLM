<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Lossless 12-Bit LM Head Packing

Compresses BF16 `lm_head` / draft-head shards into lossless 12-bit fragments (`1.5 bytes/elem`) at load time, cutting weight-streaming HBM bandwidth by 25% on decode verify GEMVs.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Trades bit-unpack ALU instructions for 25% HBM weight-streaming savings (`1.5 B/elem`) specifically on massive vocabulary `N` (`>= 12288`) at tiny `M <= 8`. (*Tracked dimensions*: `M`, `N` (Vocab Width), `Arch`)
- **Eligibility Condition**: Targets with BF16 `lm_head` / draft-head low-M decode/verify streaming (`has_decode`).
- **Eligible (Architecture / Config Conditions)**: **12/13** Models (**44/49** Targets)
  - *Eligible breakdown*: `beam` (1), `deepseek_v3` (1), `deepseek_v41` (2), `glm5_next` (4), `glm_moe_dsa` (4), `gpt_oss` (1), `inkling2` (1), `kimi_k31` (7), `kimi_k3_vl` (6), `minimax_m3` (9), `mistral_large4` (6), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **1/13** Models (**6/49** Targets) — **8.3%** of eligible models / **13.6%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 6 (1) | 0 | 0 | 0 | 0 |

**Observed Adoption by `N` (Output Width) Regime** (`Targets (Models)`):

| `Narrow-N (<= 512)` | `Standard-N (513..8192)` | `Wide-N (>= 12288)` |
|---|---|---|
| 0 | 0 | 6 (1) |

- **Stratified by Architecture**: `SM100`: **0/12** | `SM103`: **2/21** | `SM107`: **4/23** | `SM120`: **0/0**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Remaining decode targets (38): stream uncompressed BF16 `lm_head` via `low_m_gemm` / `cuBLAS` / `k3_decode_gemv`, or quantize draft head to MXFP8/NVFP4 (**38**)
- **Observed Hardware Constraints & Measured Caveats**:
  - `m3_target_head.py`: strictly gated to `M <= 8` (`TARGET_HEAD_MAX_ROWS=8`) and only activates when the load-time round-trip lossless bit check passes.

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **25% Weight-Streaming HBM Bandwidth Reduction**: Packing BF16 (`16-bit`) vocabulary weights into lossless `12-bit` fragments (`1.5 B/elem`) directly speeds up memory-bound `lm_head` GEMVs (`M <= 8`) across large vocab `N`.
- **Limitations, Resource Costs & Prerequisites**:
  - **Bit-Unpack ALU Tax & Checkpoint Precondition**: Unpacking `12-bit` words into BF16 consumes extra CUDA-core/bit instructions (losing out once `M > 8`), and activates only if load-time lossless round-trip verification passes.
- **Composable With**: `Low-M Decode GEMV` (`M <= 8`), `Vocab-Sharded Verify` (`m3_target_head.py`), `Multi-Layout Recipes`
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive` (same `lm_head` tensor): `Quantized Draft-Head Replicas` (`MXFP8` / `NVFP4`), standard `BF16 low_m_gemm / cuBLAS` (`M > 8`).

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `minimax_m3` | `m3_1_flash_*` (`tp2`, `tp4`), `m3_*` (`sm_103`/`107` `tp4`, `tp8`) | Verify steps `1 <= M <= 8` (`TARGET_HEAD_MAX_ROWS=8` when `TARGET_HEAD_CODED`) | `ops/gemm/m3_target_head.py`, `ops/spec/draft_head_reference.py` |
