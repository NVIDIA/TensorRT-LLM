<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Load-Time 12-Bit Coding, Multi-Layout NVFP4 Recipes & Scale Swizzling

Pre-packs `lm_head` into 12-bit fragments, builds per-kernel NVFP4/FP8 weight replicas (`W4A16` vs `W4A4`), swizzles block scales, or concatenates multi-projection matrices at weight load.

## Eligibility & Adoption Statistics

### Item 1: Lossless 12-Bit `lm_head` Coding

- **Governing Hardware Principle & Dimensions**: Compresses massive vocab `N` (`>= 12288`) BF16 weights by 25% at load time for low-`M <= 8` verify streaming. (*Tracked dimensions*: `M`, `N` (Vocab Width), `Arch`)
- **Eligibility Condition**: Decode targets whose `lm_head` stays in BF16 (excludes pure context targets without decode sampling).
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
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Keep uncompressed BF16 or FP8/NVFP4 `lm_head` (**38**)

### Item 2: Multi-Layout NVFP4 Weight Recipes & Scale Swizzling / Projection Packing

- **Governing Hardware Principle & Dimensions**: Builds kernel-specific NVFP4/MXFP4 weight layouts (`CUDA-core` / `Marlin` / `W4A4` across `M` ladder) or pre-packs `N`-concatenated projections at load time. (*Tracked dimensions*: `M`-Ladder Weight Format, `N`-Packing, `Arch`)
- **Eligibility Condition**: Targets using quantized NVFP4/MXFP4/FP8 linear weights or co-located attention/indexer projections.
- **Eligible (Architecture / Config Conditions)**: **13/13** Models (**49/49** Targets)
  - *Eligible breakdown*: `beam` (1), `deepseek_v3` (1), `deepseek_v41` (3), `glm5_next` (4), `glm_moe_dsa` (4), `gpt_oss` (1), `inkling2` (1), `kimi_k31` (7), `kimi_k3_vl` (7), `minimax_m3` (11), `mistral_large4` (6), `qwen3_5` (1), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **4/13** Models (**7/49** Targets) — **30.8%** of eligible models / **14.3%** of eligible targets

- **Stratified by Load-Time Mechanism**: `Multi-Format M-Ladder (GEMV/Marlin/W4A4)`: **1/1** (`qwen3_5`) | `Host memfd`: **2/2** (`qwen4_exp`) | `Projection N-Packing`: **3/4** (`glm_moe_dsa`)
- **Stratified by Architecture**: `SM100`: **3/12** | `SM103`: **5/22** | `SM107`: **3/26** | `SM120`: **1/1**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: Single-layout weight loading (note `128x4` weight swizzling itself is tracked separately across 47/49 targets) (**42**)
- **Observed Hardware Constraints & Measured Caveats**:
  - `qwen3_5`: `_nvfp4_recipes.py` prepares separate CUDA-core GEMV, Marlin W4A16, and SM120 W4A4 weight layouts at load time for different `M` tiers.

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Tailored Per-Kernel Optimal Layouts**: Pre-building kernel-specific weight fragments (`12-bit`, `CUDA-core`, `Marlin`, `SM120 W4A4`, concatenated projections) removes all runtime weight layout conversion overhead.
- **Limitations, Resource Costs & Prerequisites**:
  - **Increased Host/GPU Weight Memory & Load Time**: Multi-recipe weight copies (`_nvfp4_recipes.py`) increase static VRAM usage; `12-bit` round-trip checks and packing extend model load latency.
- **Composable With**: `12-bit lm_head` composes with `Low-M Decode GEMV` & `Vocab-Sharded Verify`; `NVFP4 Recipes` enable switching cleanly across `W4A16 GEMV -> Marlin -> W4A4`
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive` (same tensor): `12-bit` vs. `MXFP8/NVFP4` replicas; `Resource-Budget Contention`: storing multi-layout recipes increases VRAM usage.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `minimax_m3` | `m3_1_flash_*` (`tp2`, `tp4`), `m3_*` (`sm_103`/`107` TP) | `M <= 8` (`TARGET_HEAD_MAX_ROWS=8`) when round-trip check passes | `ops/gemm/m3_target_head.py` (12-bit lossless fragment encoder in `load_weights`) |
| `qwen3_5` | `qwen3_8_27b_nvfp4__sm_120__tp1` | `M <= 3` (`gemv`) vs `<= 64` (`marlin`) vs `> 64` (`W4A4`) | `_nvfp4_recipes.py` (prepares Marlin/CUDA-core/SM120 W4A4 weight formats at load time) |
| `gpt_oss` | `gpt_oss_120b__sm_10x__default` | All quantized linear projections | `csrc/swizzleBlockScales.cu` (swizzles MXFP4/FP8 scales at load time) |
| `glm_moe_dsa` | `glm_5_2_nvfp4__sm_103__tep4`, `tp8`, `sm_107__ll` | All MLA/indexer projection rows | `weights.py` concatenates `qkva + indexer` and `q_b + wq_b` weights |
| `qwen4_exp` | `qwen3_8_flash_next_fp8__sm_10x__default`, `nvfp4__sm_10x__default` | Host lookup tables across all shapes | `chunk_broker.py` allocates & shares pinned `memfd` weights once at load |
