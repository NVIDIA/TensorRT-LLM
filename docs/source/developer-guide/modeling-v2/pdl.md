<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Programmatic Dependent Launch (PDL)

## Introduction

Allows a consumer kernel to launch early—preloading static weights or issuing non-binding L2 prefetches before `griddepcontrol.wait()`—and synchronize on `griddepcontrol.launch_dependents()` from the producer only when reading dynamic producer outputs.

## Usage in Modeling V2

```python
# 1. Target constant + routing check (kimi_k3_vl/ops/common/sm107_launch.py)
USE_PDL: Final[bool] = True  # routing.py declines target if TRTLLM_ENABLE_PDL != "1"

# 2. CuTe DSL kernel structure (qwen4_exp/ops/gemm/bf16_gemv_pdl.py)
@cute.kernel
def kernel(self, mA, mW, mOut, ...):
    # Safe before wait(): load static weights / issue non-binding L2 prefetch
    cute.copy(load_w, w_tile, w_reg)
    if const_expr(self.pdl):
        cute.arch.griddepcontrol_launch_dependents()
        cute.arch.griddepcontrol_wait()
    # Read dynamic activation written by producer and store result
    cute.copy(load_a, a_tile, a_reg)
    ...

self.kernel(...).launch(grid=..., block=..., stream=stream, use_pdl=self.pdl)
```

## Reference

PDL is concentrated in **Decode / low-M paths** (where launch and weight-streaming latency dominate) and is also enabled on selected **Prefill / phase-shared kernels**:

- **Decode GEMVs & small-M projections**: `qwen4_exp` (`bf16_gemv_pdl.py` for `<=4` decode rows, `fp8_gemv.py`, `nvfp4_gemv.py`, `low_m_bf16_mm.py`, `mid_rows_mm.py` for 17–256 decode rows); `glm5_next` (`glm_5_3_flash_fp8__sm_10x__tp4/ops/gemm/low_m_bf16_gemm.py` for `M <= 32`); `kimi_k3_vl` (`k3_decode_gemv`, `k3_ctm_gemv`, `k3_fp8w_lowm`); `minimax_m3` (`m3_mx_gemv_kernel.py`, `m3_lowm_splitk.py`); `mistral_large4` (`_fused_fp8_quant_gemv.py`).
- **Decode sparse attention, indexer & collectives**: `qwen4_exp` (`qsa_paged_sparse_gqa_decode.py`, `qsa_paged_sparse_gqa_nvfp4_decode.py`, `_verify.py`, `qwen4_exp_attn_decode_prologue.py`); `deepseek_v41` (`csa2_indexer_decode.py`, `csa2_indexer_split_row.py`); `mistral_large4` (`_ds_mla_sparse_decode_kernel.py`, `_radix_topk_decode.py`, `_lamport.py`); `glm5_next` (`sparse_mla_decode.py`, `mhc_ar_boundary.py` for `<=8` decode rows, `decode_moe.py`); `minimax_m3` (`minimax_m3_1_flash_nvfp4__sm_107__dep/idx_pdl.py`, pure-decode early trigger after producer wait + 6-page pre-wait L2 prefetch).
- **Prefill & phase-shared ops**: `kimi_k3_vl` SM107 targets enforce `USE_PDL = True` (`ops/common/sm107_launch.py`) in both the context target (`kimi_k3_nvfp4__sm_107__tp1`) and generation targets (`dep16`, `helix8`) for `rms_norm_gated` and MoE kernels; `qwen4_exp` (`qsa_rowtile_attention_cute.py`), `mistral_large4` (`cute_dsl_allreduce_add_rmsnorm.py`, `cute_dsl_indexer_q_side_fused.py`, `fp8_quantize_1x128_packed_ue8m0.py`), and `glm5_next` (`rms_norm_gated_token_major.py`) also launch with PDL.

## Pitfalls & Notes

- Never read dynamic producer outputs (activations, updated KV cache) before `griddepcontrol.wait()`.
- Inside CUDA graphs, `memcpy` nodes (e.g. `cudaMemcpy2DAsync`) and external `wait_event` nodes strip the PDL edge from the next kernel; move such nodes off the chain (`m31_capture_fork.py`) or guard launch ordering (`spec_step_fold.py` `STORE_WAIT_BEFORE`).
- Treat PDL as a target constant checked once in `routing.py` rather than polling environment variables during `forward`.
