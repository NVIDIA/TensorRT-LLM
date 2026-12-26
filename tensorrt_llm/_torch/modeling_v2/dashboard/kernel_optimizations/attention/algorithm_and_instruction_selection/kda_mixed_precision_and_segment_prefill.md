<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Mixed-Precision Triangular Inversion, Segment-Parallel KDA & SM120 XQA

Applies specialized recurrent/attention algorithms: mixed FP32/BF16 64x64 `akk_inverse` and segment-parallel KDA prefill, cached-replay GDN verification on warp tensor cores, SSMax log-position scaling, and SM120 XQA decode.

## Eligibility & Adoption Statistics

- **Governing Hardware Principle & Dimensions**: Splits long-sequence KDA prefill into segment-parallel chunks when `heads/rank` are few, runs 64x64 triangular inversion, or selects SM120 XQA when `shared_prefix >= 8`. (*Tracked dimensions*: `M` / `SeqLen`, `Attn Family (KDA/GDN/GQA)`, `Heads/Rank`, `Arch`)
- **Eligibility Condition**: Hybrid KDA/GDN or SSMax/GQA targets (`kda` or `gdn` or `mistral_large4`).
- **Eligible (Architecture / Config Conditions)**: **6/13** Models (**27/49** Targets)
  - *Eligible breakdown*: `glm5_next` (4), `kimi_k31` (7), `kimi_k3_vl` (7), `mistral_large4` (6), `qwen3_5` (1), `qwen4_exp` (2)
- **Adopted (Actually Used)**: **5/13** Models (**18/49** Targets) — **83.3%** of eligible models / **66.7%** of eligible targets

**Observed Adoption by `M` Regime** (`Targets (Models)`):

| `M = 1..8` | `M = 9..32` | `M = 33..64` | `M = 65..512` | `M > 512` |
|---|---|---|---|---|
| 16 (4) | 16 (4) | 16 (4) | 18 (5) | 18 (5) |

- **Stratified by Architecture**: `SM100`: **6/10** | `SM103`: **9/11** | `SM107`: **10/15** | `SM120`: **1/1**
- **Observed Alternative Paths (Non-Adopted Eligible Targets)**: `glm5_next` (4) & `kimi_k3_vl` SM107 (5): use engine `fla.ops.kda` / ULL `kda/ull` defaults (**9**)
- **Observed Hardware Constraints & Measured Caveats**:
  - `qwen3_5`: `_XQA_SHARED_PREFIX_MIN_BATCH = 8`; `qwen4_exp/nvfp4`: QSA rowtile triggers at `M >= 2048` (`> 256` NVFP4).

## Performance Gain Hypothesis & Resource Trade-offs

- **Performance Gain Hypothesis**:
  - **Matches Arithmetic Precision & Head Parallelism**: Segment-parallel KDA fills SMs when `heads/rank` are few on long sequences; 64×64 lower-triangular inversion and log-position scaling (`ssmax`) optimize accuracy/throughput; SM120 XQA accelerates `shared_prefix >= 8`.
- **Limitations, Resource Costs & Prerequisites**:
  - **Segment Sync Overhead & Narrow Applicability**: Segment-parallel splits add inter-CTA state merge overhead on short sequences (`kimi_k31/tep` only), and XQA prefix fusion helps only when `shared_prefix >= 8`.
- **Composable With**: `Fused Conv1d + KDA/GDN + Norm`, `Token-Major Gated RMSNorm`, `Multi-Stream KDA Forks`, `Folded MLA/KDA Weights`
- **Slot-Exclusive / Resource-Contention Conflicts**: `Slot-Exclusive` (same KDA/GDN step): default `fla.ops.kda` / `kda_decode` without segment split; `XQA` vs. standard `TRTLLM` GQA when `shared_prefix < 8`.

## Target Adoption & Active Shape Ranges

| Family | Target | Active Shape / Row Range | Implementation & Notes |
|---|---|---|---|
| `kimi_k3_vl` | `kimi_k3_mxfp4__sm_100__tp16_moetp16ep1` | KDA prefill chunks (64x64 lower-tri inversion) & persistent K4 | `akk_inverse.py`, `fused_k123.py`, `k4_persistent.py` |
| `kimi_k3_vl` | `kimi_k3_mxfp4__sm_100__tp16_moetp4ep4` | KDA prefill chunks & K4 varlen | `akk_inverse.py`, `fused_k123.py`, `k4_persistent.py` |
| `kimi_k31` | `kimi_k31_pro_mxfp4__sm_103__tep` | Long single-sequence KDA prefill over few heads per rank | `kda_prefill_segments.py` segment-parallel KDA chain |
| `kimi_k31` | All 7 `kimi_k31` targets | Indexer without positional rotation (`index_rope_dim=0`) | Enforced in `kimi_k31/routing.py` (`dsa_config`) |
| `qwen4_exp` | `qwen3_8_flash_next_fp8__sm_10x__default` | GDN cached-replay verify `batch >= CACHED_REPLAY_PARTITION_MIN_BATCH_SIZE`, HT geometry `(8, 24)` (`>=16` reqs), prefill `qsa` row-tile `M >= 2048` | `gdn_cached_replay_cute__verify.py` (warp TC CuTe DSL), `qsa_rowtile` |
| `qwen4_exp` | `qwen3_8_flash_next_nvfp4__sm_10x__default` | GDN cached-replay verify `>= min_batch`, QSA rowtile `M >= 2048` (NVFP4 `> 256`) | `gdn_cached_replay_cute__verify.py`, `qsa_rowtile` |
| `qwen3_5` | `qwen3_8_27b_nvfp4__sm_120__tp1` | Full-attention decode `shared_prefix >= 8` (`_XQA_SHARED_PREFIX_MIN_BATCH=8`), prefill chunked GDN (`_FMHA_Q_TILE=64`, `_ROW_SLICE_MIN_ROWS=2048`) | `csrc/xqaDecodeSm120.cu` + `_fi_gdn_prefill.py` |
| `mistral_large4` | All 6 `mistral_large4` targets | All context & decode query tokens (log-position scaling) | `ssmax_scaling.py` / `ssmax_scaling_fused_q.py` (`q * (s*log(pos+1)+b)`) |
