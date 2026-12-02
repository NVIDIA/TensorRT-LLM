<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# DeepSeek-V4.1-Flash-1017 / sm_120 / tp4, moe_tp2 x moe_ep2

DeepSeek-V4.1-Flash-1017, as DeepSeek ships it (MXFP4 routed experts, FP8 everything else, FP8
Engram tables in pinned host memory), on four RTX PRO 6000 (SM120): attention TP4, routed experts in
two expert-parallel groups each sharded two ways. This is the model the optimization run served at
its final main (landings 1-90): c1/c2/c4 TPOT about 4.94 / 6.06 / 7.3 ms on the 32k-cached-prefix,
2k-unique, 256-output workload, from 26.5 / 29.9 / 37.0 ms on the base.

## Serving

```yaml
modeling_v2: require
tensor_parallel_size: 4
moe_tensor_parallel_size: 2
moe_expert_parallel_size: 2
allreduce_strategy: LOWPRECISION
enable_tokenization_cache: true
enable_attention_dp: false
enable_chunked_prefill: true
max_batch_size: 8
max_num_tokens: 8192
max_seq_len: 36864
cuda_graph_config: {batch_sizes: [1, 2, 4, 8], enable_padding: true}
kv_cache_config: {enable_block_reuse: true, free_gpu_memory_fraction: 0.5, tokens_per_block: 128}
trust_remote_code: true
```

For c8 / c32 / c128 (the cz-inference-engine ports, `PORTING_CZIE.md`), serve the same block with the larger
batch and graph sizes; everything else is unchanged:

```yaml
modeling_v2: require
tensor_parallel_size: 4
moe_tensor_parallel_size: 2
moe_expert_parallel_size: 2
allreduce_strategy: LOWPRECISION
enable_tokenization_cache: true
enable_attention_dp: false
enable_chunked_prefill: true
max_batch_size: 128
max_num_tokens: 8192
max_seq_len: 36864
cuda_graph_config: {batch_sizes: [1, 2, 4, 8, 16, 32, 64, 128], enable_padding: true}
kv_cache_config: {enable_block_reuse: true, free_gpu_memory_fraction: 0.5, tokens_per_block: 128}
trust_remote_code: true
```

The ported decode paths serve 9..128 rows (batch 1..8 keeps the c1/c2/c4 kernels) and are warmed at the
configured graph sizes before capture. `PORTING_CZIE.md` maps what came from czie, where it is wired, its
numerics class, its memory cost (the routed-MoE ports read TensorRT-LLM's own expert weights and swizzled scales
in place: no copy) and its GPU verification: GSM8K 1276 / 1319, TPOT c1..c128 4.88 / 5.97 / 7.28 / 10.02 /
14.07 / 22.37 / 35.25 / 63.84 ms on four RTX PRO 6000.

No environment variables are needed. Importing the target sets the shared-kernel opt-ins it was
measured with (`__init__.py`, see `NATIVE_OPS.md`); an explicit setting in the environment wins.

FlashInfer: stock FlashInfer v0.7.2 (`d84335d8`). The optimization run changed some FlashInfer
kernels; the ones this target needs are adapted in-tree, trimmed to what it runs, each with
FlashInfer's Apache-2.0 notice and an "Adapted from FlashInfer <path> at d84335d8" header:

| In-tree | Adapted from (FlashInfer) | Change |
|---|---|---|
| `_torch/moe/fused_moe/cutlass/sm12x_mxfp8_mxfp4/` | `fused_moe/cute_dsl/blackwell_sm12x/` route, fc1_act_q1, fc2_finalize (op entry), `_moe_utils/sm12x_blockscaled_layout.py` (SF config) | fused fc1+fc2 decode kernel, device-side split-K fc1, route that remaps global expert ids and zero-fills the outputs; every GEMM reads TensorRT-LLM's 128x4-swizzled expert scales in place (`sf128x4*`, no re-laid copy) |
| `csrc/cake_sparse_mla_dsv41_mixed_*`, `csrc/cakeSparseMlaDsv41Mixed*`, `attention/cake_decode_plan.py` | `csrc/cake_dsv4/sm_120a/cake_sparse_mla_dsv41_mixed_*`, `mla/_sparse_mla_sm120/cake_dsv41_mixed.py` | the 16-head bodies the target runs, fp32 split partials + fp32 merge, PDL entry triggers, as a torch op |

The same changes are proposed upstream (github.com/nvchenghaoz/flashinfer, branches
`chenghao/sm12x-moe-fc12-fused` and `chenghao/sparse-mla-sm120-dsv41`); once FlashInfer releases them,
these copies go and the target calls FlashInfer. The run's other FlashInfer changes are upstream-only:
the FA2 prefill K/V alias (`chenghao/fa2-prefill-kv-alias`), the batched BF16 sparse-prefill gather
(in the sparse-MLA branch) and the b12x GEMM proxy fence and row-paired quantization
(`chenghao/b12x-dense-gemm-sm120`); this target runs FlashInfer's own versions of those kernels.

## Layout

| Path | From the run's tree | What it holds |
|---|---|---|
| `modeling.py` | `_torch/models/modeling_deepseekv41.py` | V4.1 layers, Engram, the target class |
| `_v4.py` | `_torch/models/modeling_deepseekv4.py` | the DeepSeek-V4 base: MoE, fused router, shared expert, loaders |
| `weights.py` | (new) | the loading entry point; the loaders stay next to their modules |
| `tail_moe_graph.py` | `_torch/models/_dsv41_tail_moe_graph.py` | CUDA graphs for the tail layers' prefill MoE |
| `attention/csa2_module.py` | `attention/backends/sparse/csa2/module.py` | the CSA2 attention module the model builds |
| `attention/low_m_gemm.py`, `lowm_wo.py`, `csa2_weights.py` | `csa2/low_m_gemm.py`, `b12x_wo.py` (low-M path only), `weights.py` | SM120 decode projections (QKV, WO) |
| `attention/prefill_wo_quant.py`, `sparse_output.py` | `deepseek_v4/prefill_wo_quant.py`, `deepseek_v4/module.py` | SM120 prefill output projection |
| `ops/mhc/*` | `_torch/modules/mhc/*` | mHC kernels: lagged split, final collapse, prefill all-reduce pipeline |
| `ops/fp8_shared_decode.py`, `ops/small_n_gemv.py` | `_torch/modules/` | shared-expert decode chain, small-N GEMV |
| `native.py`, `fake_ops.py`, `csrc/` | `cpp/` | target C++ ops (`NATIVE_OPS.md`) |
| `attention/cake_decode_plan.py` | FlashInfer `cake_dsv41_mixed.py` (planner) | Cake decode split planner for the target's widths |
| `ops/{comm,moe,linear,indexer,engram,prefetch,common}/`, `ops/mhc/czie_*` | cz-inference-engine 04989526 | c8 / c32 / c128 ports (`PORTING_CZIE.md`) |

The built-in `modeling_deepseekv4.py`, `modeling_deepseekv41.py` and `modules/mhc/` are upstream
again: `modeling_v2: off` builds the stock model.

## Environment

During the optimization run every change carried an environment kill switch or tuning knob whose
default was the served behaviour. They are gone: each path is hard-coded at the value the run served
with, and the alternatives those switches selected (and their debug, verify and sleep hooks) are
removed. What still reads the environment:

- the six shared-kernel opt-ins listed in `NATIVE_OPS.md`, which `__init__.py` sets with
  `os.environ.setdefault` (they keep other models on the upstream kernels);
- names TensorRT-LLM itself defines: `TRTLLM_ENABLE_PDL`, `FORCE_DETERMINISTIC`,
  `TRTLLM_MHC_ENABLE_FUSED_HC`, `TRTLLM_V41_MHC_DEFER`, `TRTLLM_DISAGG_ROLE`;
- `TLLM_NCCL_PCIE_DEFAULTS=0` (`distributed/nccl_tuning.py`), the opt-out of the PCIe NCCL defaults,
  and `TLLM_PREFIX_TOKEN_CACHE_SHARED_DIR`, which `trtllm-serve` uses to hand the shared prefix token
  cache directory to its frontend processes;
