<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Attention Developer Guide

## Scope

This guide covers the TRT-LLM PyTorch attention stack:

- `tensorrt_llm/_torch/attention/attention.py`
- `tensorrt_llm/_torch/attention/mla.py`
- `tensorrt_llm/_torch/attention/qk_norm_attention.py`
- `tensorrt_llm/_torch/attention/cross_attention.py`
- `tensorrt_llm/_torch/attention/rotary_embedding.py`
- `tensorrt_llm/_torch/attention/kernels/`
- `tensorrt_llm/_torch/attention/backends/`
- `tensorrt_llm/_torch/attention/backends/sparse/`

Use it when modifying the current implementation or adding a new model's
attention behavior. It covers standard `Attention`, Multi-head Latent
Attention (MLA), dense backends, and sparse backends.

For user-visible sparse attention capabilities and configuration, see the
[Sparse Attention feature guide](../../../docs/source/features/sparse-attention.md).
For the framework hooks and steps for adding a sparse algorithm, see the
[Sparse Attention Development Guide](../../../docs/source/developer-guide/sparse-attention-development-guide.md).

## Glossary

| Acronym | Meaning |
|---|---|
| MLA | Multi-head Latent Attention |
| DSA | DeepSeek Sparse Attention |
| MHA | Multi-Head Attention |
| MQA | Multi-Query Attention |
| GQA | Grouped-Query Attention |
| RoPE | Rotary Position Embedding |
| mRoPE | Multimodal Rotary Position Embedding |
| TP | Tensor Parallelism |
| CP | Context Parallelism |
| KV | Key/Value |

## How to Read the Stack

Attention in TRT-LLM is split across four layers:

1. module wrapper (`Attention` or `MLA`)
2. backend class selected by `config.attn_backend`
3. metadata subtype and runtime buffers
4. key/value (KV) cache manager and decode-time cache semantics

Keep these four questions separate:

1. What math happens at the module layer around the backend call?
2. Which backend family can execute the core attention path?
3. Which metadata subtype and runtime contract does that backend require?
4. What KV-cache ownership and decode-time semantics does the path assume?

The same module math can still require a different backend, metadata subtype,
KV-cache manager, or a fallback from `TRTLLM` to `VANILLA`. Attention work is
not only score computation. It also includes how the backend reads, writes,
appends, and reuses KV cache, especially during decode.

## 1. Module Layer Reference

### 1.1 `Attention`: the module wrapper around the backend

`Attention` is not just the backend call. It owns the logic around the backend:

- QKV projection and output projection
- tensor parallelism (TP) / context parallelism (CP) reshaping and mapping setup
- fused or split QKV handling
- optional unfused Rotary Position Embedding (RoPE)
- optional output gating
- optional LoRA injection
- collecting masks, sinks, output buffers, and other per-forward options into
  `AttentionForwardArgs`
- passing Q/K/V, metadata, and `AttentionForwardArgs` into the backend

At a high level:

```text
hidden_states
  -> qkv_proj
  -> optional LoRA
  -> optional gate split
  -> optional unfused RoPE
  -> fused/split QKV conversion
  -> backend.forward(...)
  -> optional output gate
  -> o_proj
```

Important extension points in `Attention`:

- `apply_rope()`
- `apply_qk_norm()`
- `convert_qkv()`

If a source model needs extra Q/K processing, gating, scaling, or projection
layout logic, the first question is whether it can stay at this module layer
without changing the outer runtime contract.

### 1.2 `MLA`: a separate module on top of the same backend system

`MLA` (Multi-head Latent Attention) is a separate module in `mla.py`.
Like `Attention`, it keeps module-level projection logic in the module,
delegates core execution to a backend object, and depends on metadata and
KV-cache contract. At a high level, it owns:

- low-rank Q decomposition
- low-rank KV decomposition
- absorbed MLA path
- MLA-specific RoPE and latent-cache flow
- integration points for sparse attention paths

`MLA` has two projection layouts: non-lite (`is_lite == False`) and lite
(`is_lite == True`). In lite mode there is no separate Q low-rank compression
stage. `is_lite` changes the projection structure, not just a small code path.

Dense and sparse MLA variants use the same `MLA` module. `MLA.forward_impl()`
selects the dense implementation or the sparse facade in
`attention/backends/sparse/hooks.py`. Each algorithm registers a typed adapter
from its `module.py`; MLA-specific dispatch is intentionally not part of the
generic `AttentionBackend` interface.

`MLASparseHooks` and `AttentionSparseHooks` define separate typed module
contracts. Concrete adapters override only the lifecycle methods their
algorithm needs; default adapter methods preserve the dense behavior for
optional paths. MLA adapters declare whether absorption modules, a dense MHA
fallback, and the default output projection are needed. Shared `MLA` reads
these capabilities before constructing optional modules, then passes only the
owning module to the adapter initialization method.

`Attention` and `MLA` resolve and cache their typed adapter during module
initialization. Each module owns a separate adapter instance. Later lifecycle
methods use that cached contract instead of redispatching from `sparse_params`.
Dense modules and algorithms without module-layer overrides receive no adapter.

`Attention` invokes its adapter at initialization, `forward_impl()`, and output
projection. Its initialization method runs before rotary embedding and backend
construction so an algorithm can configure module-level choices that affect
both. The separate adapter types make the `Attention` and `MLA` signatures
statically checkable without runtime signature inspection.

Ordinary sparse variants use `attention_output_hidden_size` and the shared
output allocation. DeepSeek-V4's fused epilogue instead uses the optional
output-preparation hook to create one token-major O-LoRA-sized output tensor.
Its context- and generation-phase helpers allocate the private FP8 attention
and scale buffers, run both O-LoRA projections, and write the final hidden
states into the leading columns of that tensor. The shared MLA custom-op
contract exposes exactly one mutable output tensor; `_create_outputs()` keeps
that tensor in a single-entry list through forward and output projection.
Phase-specific scratch buffers remain inside the DeepSeek-V4 algorithm module
and do not widen the generic hook facade.

Sparse prediction inputs stay out of shared MLA APIs. Algorithm modules wrap
their module-to-backend inputs in a `SparseBackendForwardArgs` subclass and
pass it through the registered `AttentionForwardArgs.sparse_backend_args`
field. For example, DSA owns `DSABackendForwardArgs`, whose indexer
intermediates are consumed by `DSATrtllmAttention.sparse_attn_predict`.
Shared sparse carriers, including `SparseBackendForwardArgs.topk_indices`,
`SparseBackendForwardArgs.block_sparse_inputs`, and the
backend-to-FMHA/`AttentionOp` `SparseRuntimeParams`, live in
`attention/backends/sparse/params.py`. The latter is carried by
`AttentionForwardArgs.sparse_runtime_params` and nests optional general
block-sparse inputs in `SparseRuntimeParams.block_sparse_inputs`.

For MLA-related tasks, first check whether the work fits the current
projection structure, can stay on an existing backend and metadata family, and
can preserve the current model-specific shared-KV / paged-KV contract. If it
can, the task usually stays within the existing MLA stack. If it depends on
sparse helper-level control flow, read `mla.py`,
`attention/backends/sparse/hooks.py`, and the relevant algorithm's `module.py`
directly.

## 2. Backend Layer Reference

### 2.1 Backend selection

`config.attn_backend` selects the base backend family. If
`ModelConfig.sparse_attention_config` is set, the backend class is selected
from that user-facing config's algorithm. The attention module separately
lowers the config to `SparseParams` and passes those params to the constructed
backend instance. MLA parameters can further affect backend construction.

Base backend families:

| Backend name | Class | Metadata subtype | Notes |
|---|---|---|---|
| `TRTLLM` | `TrtllmAttention` | `TrtllmAttentionMetadata` | Standard backend path |
| `VANILLA` | `VanillaAttention` | `VanillaAttentionMetadata` | Torch fallback path |
| `FLASHINFER` | `FlashInferAttention` | `FlashInferAttentionMetadata` | FlashInfer planning/runtime path |

### 2.2 Sparse backend families

Sparse attention is not selected by a separate top-level module. User-facing
`SparseAttentionConfig` objects live in LLM / VisualGen args and `ModelConfig`.
`config.attn_backend` still selects the base backend family; the sparse
algorithm refines that choice through `attention/backends/sparse/registry.py`.
Attention modules lower the user config into backend-owned `SparseParams`.
KV-cache managers stay model-scope and consume the user-facing config directly,
while sparse metadata consumes a separately lowered `SparseMetadataParams`.

Framework-level algorithms either use the hook-based `TrtllmAttention` /
`AttentionOp` path or own prediction and computation in a dedicated backend.
The hook-based path carries module inputs through `SparseBackendForwardArgs`
and backend outputs through `SparseRuntimeParams`. `VanillaAttention` does not
use that contract; RocketKV's Vanilla implementation uses per-request Python
hooks. Kernel-level sparsity such as Skip Softmax has no external predictor.
See the
[Sparse Attention Development Guide](../../../docs/source/developer-guide/sparse-attention-development-guide.md)
for algorithm-specific hooks, index layouts, and cache managers.

Sparse registrations are defined in `attention/backends/sparse/registry.py`. Check
that file for the current config/backend combinations. Consult the
[feature guide](../../../docs/source/features/sparse-attention.md#supported-sparse-attentions)
for the supported attention shapes; do not infer support from algorithm
registration alone.

| Algorithm | Sparse backend | Metadata | Cache manager |
|---|---|---|---|
| `csa2` | `CSA2TrtllmAttention`, with hardware-selected PrimTS/Flash helpers | `CSA2TrtllmMetadata` | `CSA2CacheManager` (V2) |

CSA2 implements DeepSeek-V4.1 compressed sparse MLA. Its module adapter owns
compression and shared KV/index sources; per-phase query tiles feed selected
rows to attention. SM100, SM103 and SM107 default to PrimTS sparse MLA reading
the persistent FP8 SWA / NVFP4 MAIN records directly;
`TRTLLM_CSA2_COMPUTE_BACKEND=trtllm` selects native compute for A/B testing or
rollback without changing the public backend configuration. PrimTS plans and
their serialized scratch arenas belong to CSA2 metadata and must be warmed before
CUDA Graph capture. See the [CSA2 implementation guide](backends/sparse/csa2/README.md)
for SM90, SM100-family and SM120/121 routing (candidate-consumer layers need
SM100-family GPUs), provider overrides, persistent cache formats, and replay.

Block-sparse FMHA is a kernel-library contract rather than a sparse algorithm.
Algorithms lower their live routing state to an algorithm-neutral
`BlockSparseForwardInputs`, nested at
`SparseRuntimeParams.block_sparse_inputs`: block geometry plus either canonical
BSR routes or an exact packed bitmask. Optional K/V summaries enable proxy
routes, and optional token-validity bits mask ragged KV tails. Plans contain
only static format, proxy, geometry, and capacity choices; every run receives
the live routes, summaries, validity bits, page tables, and sequence lengths.

Both `k_summary` and `v_summary` are arithmetic means over the tokens present
in each KV block, excluding padding in a partial final block. The kernel
weights each proxy by its represented token count; do not pass V sums or
pre-weight the summaries.

The contiguous block-sparse path also consumes the SageAttention recipe in
`AttentionForwardArgs`. Prediction sees the original Q/K/V. The attention core
then quantizes the Q/K/V of a block-sparse call before FMHA selection, with
TensorRT-LLM's Sage quantization kernel (`attention/kernels/sage_quant.py`),
and passes the result in `AttentionForwardArgs.sage_quantized`. Q/K get
per-block scales and V per-sequence channel scales; the summaries of proxy
routes get one scale per K mean and reuse the original V channel scales and K
mean. `PrimsTSBlockSparseFmha` serves Sage only with these inputs and passes
all scales to PrimTS; the attention op ignores them and quantizes dense
SageAttention inside its kernels. The recipe and quantized dtypes are part of
the plan key. Paged block-sparse attention rejects Sage. With
`sage_attn_smooth_v`, V and its summaries also subtract the per-sequence V
mean, which PrimTS adds back to the output. The attention op cannot, so the
core also quantizes dense contiguous calls with V smoothing, and
`PrimsTSBlockSparseFmha` serves dense calls with core-quantized inputs through
a dense plan. V smoothing is the `supports_sage_smooth_v` capability, which
only `PrimsTSBlockSparseFmha` declares, so selection never hands such a call to
a library that would drop the mean; a call it cannot serve fails with an error
that names the library.

`PrimsTSBlockSparseFmha` keeps its planned wrappers in the attention metadata
(`TrtllmAttentionMetadata.fmha_plan_caches`), like the FlashInfer wrappers and
the MSA plans. Every layer that runs with one metadata object plans each static
profile once and reuses its graph-stable route workspace, so the sharing
granularity is the metadata: one per batch in the LLM path, where each
CUDA-graph batch size gets its own copy, and one per component and sequence
shape in VisualGen, whose layers share a shape-keyed metadata cache. Layers
that share a metadata object execute serially, so they never run a planned
wrapper concurrently.

`TrtllmAttention.block_sparse_attn_predict(q, k, v, metadata, forward_args)`
is the backend hook that produces this payload; `prepare_sparse_runtime_params`
calls it even when the backend has no `SparseParams`. The default hands through
`SparseBackendForwardArgs.block_sparse_inputs`, which lets an attention module
predict routes before the core forward and pass the complete payload in
`AttentionForwardArgs.sparse_backend_args`. Algorithms that predict inside the
backend override the hook and return `None` for dense phases.

The core library owns this general planning, validation, and execution
contract. Algorithm integrations own the surrounding lifecycle: prediction
policy, effective Q/K/V preparation before the core forward, plus any
algorithm-specific post-processing afterward. They route their payload through
these hooks instead of adding algorithm-specific FMHA libraries.

### 2.3 Backend contract

All backends implement the `AttentionBackend` interface.

The core contract is:

- `forward(q, k, v, metadata, forward_args=..., **kwargs)`
- `Metadata` subtype
- `AttentionForwardArgs` for per-forward optional arguments such as masks,
  output buffers, scales, RoPE/mRoPE inputs, MLA buffers, and sparse inputs
- coarse capability hooks:
  - `support_fused_rope()`
  - `support_fused_qkv()`
  - `support_mla()`
  - `support_fp4_kv_cache()`
- Request-time capability hook `supports_variable_window(metadata)` (default `False`)
- `runtime_workspace_bytes_per_token(model_config, mapping)` — the memory-accounting
  contract (default `0`); see below
- `runtime_workspace_is_chunked_prefill_bounded(model_config)` — whether
  chunked prefill limits that workspace to the current KV chunk (default
  `True`)
- `runtime_workspace_min_tokens(model_config, mapping, *, max_num_tokens,
  runtime_features)` — backend staging floor in per-token workspace units
  (default `0`); the estimator credits staging covered by its profiling peak.
  Dense chunked FP8 context MLA declares its complete partition/query buffer here;
  sparse gather implementations retain their own layouts and default to zero.
- `runtime_workspace_profiled_tokens(model_config, *, profiled_prompt_len,
  max_num_tokens, max_batch_size)` — staging tokens actually exercised by the
  fresh-prefill profiling route (default `0`). A zero prompt length means no
  profiling forward ran. The backend owns this declaration alongside the floor:
  FP8 DSA above its short-MHA threshold uses sparse absorption, so that profile
  receives no dense K/V staging credit. The estimator does not duplicate backend
  routing rules when subtracting credit from the staging floor.
- `runtime_workspace_fixed_bytes(model_config, mapping, **capacities)` — retained
  workspace sized by serving capacity rather than admitted attended-KV length
  (default `0`)

`**kwargs` is only a temporary compatibility path. It is merged into
`AttentionForwardArgs`, rejects unknown fields, and must not be mixed with
an explicit `forward_args`.

FlashInfer overrides `supports_variable_window(metadata)` as a request-time
probe for its Triton prefill fallback. The inclusive per-query KV bounds use
`AttentionForwardArgs.variable_window_token_starts/ends`; they replace prefill
causal/window masking, while generation retains its normal sliding window.
Gemma3 uses this path for sufficiently long image contexts and shares its bound
construction with Gemma4. Eligibility is checked again by the backend, including
mutable KV quantization settings.

Text-only warmup does not exercise variable-window Triton prefill. If its JIT
cache entry is absent, the first eligible image request compiles the variant
synchronously. This path does not
currently register an explicit startup precompile. Window sizes are encoded in
the bounds, so local/global bounds share a kernel specialization when the other
kernel parameters match.

Those capability hooks are coarse checks. They do not prove that every
required operator or sparse path already exists.

**Workspace memory-accounting contract.** The KV-cache estimator profiles peak
memory against an empty cache and hands the rest to the KV pool, so a workspace
sized by a runtime quantity the profiling forward never drives to its serving
maximum is under-reserved and can OOM mid-forward. The estimator resolves the
backend class through `resolve_attention_backend_cls(model_config)` before it
falls back to `get_attention_backend(model_config.attn_backend)`. It checks
`modeling_v2_target.get_attention_backend_cls` first, then the registered model
class. Models whose layers instantiate a specialized backend without
`model_config.sparse_attention_config` override `get_attention_backend_cls`, and
VLM wrappers forward it to their text decoder. If a backend stages such a
buffer, declare its per-token cost via
`runtime_workspace_bytes_per_token(model_config, mapping)` (default `0`): the
estimator reserves it from the KV budget and the scheduler caps the driving sum.
Keep the declared cost identical to the runtime allocation's when possible, or
use a documented conservative upper bound. Runtime OOM KV-cache borrowing
(`resize_tensor_with_oom_kv_borrow`) is only a last-resort fallback that logs
the under-declared site and permanently lowers that rank's KV quota; declare
capacity-bounded workspaces up front through this contract rather than relying
on runtime borrowing. The current instances are the fp8
context-MLA K/V dequant workspace and
the NVFP4 DSA and DeepSeek-V4 context gather workspaces. They are sized by
summed attended KV length (`total_kv_len`), which cached prefixes can decouple
from `max_num_tokens` (`TrtllmAttention.runtime_workspace_bytes_per_token`).
NVFP4 sparse MLA reads the complete attended prefix even with chunked prefill,
so it also returns `False` from
`runtime_workspace_is_chunked_prefill_bounded`.

CSA2 also gathers the complete compressed prefix during index prefill, even
with chunked prefill: on the native SM100 path 69 bytes per gathered key (E2M1
data, scale word, validity) for each query piece a request splits into, and a
conservative 512 bytes per key on the decoded fallback. Its native
index descriptor/radix arena follows maximum batch, draft width and sequence
length, so it declares a separate fixed reserve for an eager arena and, when
enabled, a shared CUDA graph arena. The estimator conservatively reserves the
full arena capacity alongside the profiled peak: a decode arena may first be
allocated after peak prefill, so its final retained bytes cannot safely be
subtracted from that earlier peak. The fixed reserve also covers one prefill
indexer group's FP32 logits, whose width follows the attended prefix; the MQA
logits element budget and the step's query rows bound them.
The attended-KV admission cap applies to the prefix gather, independently of
the fixed graph arena. The attention-DP minimum-KV-split workspace in
`fmha/gqa_decode.py` needs no declaration. Graph warmup sizes it for the
largest generation CUDA graph batch before KV cache sizing.
For larger eager batches, the selected kernel determines the KV split.
Projection and native kernel workspaces still need representative peak-memory profiling.

### 2.4 Capability reference

Check each backend's capability hooks (`support_fused_rope()`,
`support_fused_qkv()`, `support_mla()`) directly in the code. `TrtllmAttention`
currently supports all three; other backends may not. These capabilities can
change over time.

Sparse subclasses inherit the base backend family and then add sparse-specific
metadata and cache behavior.

### 2.5 AttentionLayerConfig

FMHA libraries previously required a `TrtllmAttention` instance to read layer settings.
This tied kernel selection to one attention implementation.
[`FmhaManager`](backends/fmha/manager.py) and its libraries now accept an
[`AttentionLayerConfig`](backends/layer_config.py) directly.
The goal is to let models keep their own attention implementation and reuse TensorRT-LLM's FMHA libraries.

**What belongs in the config**

Store a setting in `AttentionLayerConfig` when it describes one layer and stays constant across forward calls.
A forward pass should leave both the fields and the contents of their tensors unchanged.

- Put common layer settings such as `layer_idx` and `head_dim` directly on the config.
- Put feature-specific settings in an `AttentionLayerConfigExtension`.
  For example, [`DeepSeekV4LayerConfig`](backends/sparse/deepseek_v4/layer_config.py) holds the layer's `compress_ratio`.
- Use metadata for values shared across layers, including fixed limits and batch inputs prepared before each step.
- Use `AttentionForwardArgs` for inputs to one layer call and values the backend computes during that call.

**Next step**

Extend `AttentionLayerConfig` to attention backends beyond `TrtllmAttention` and its subclasses.
Each backend can reuse the common fields and define an `AttentionLayerConfigExtension` for its own settings.

Some FMHA readers still use the config for values that change during forward.
Update each field's producer and its FMHA readers together.

- Keep fixed RoPE settings in the config.
  Pass the active RoPE tensors and their current position limit through `AttentionForwardArgs`.
- Update native FMHA to read the per-call `skip_softmax_stat` buffer from `AttentionForwardArgs`.
- Keep `layer_idx` in the config.
  Resolve `local_layer_idx` from the KV cache mapping in metadata during FMHA selection.

The target is to reuse one unchanged layer config for prefill and decode across batches.
FMHA should never need to read private state from the model's attention implementation.

## 3. Runtime Contract Reference

### 3.1 Metadata families

In v1, backend metadata types inherit from `AttentionMetadata`. The base contract
includes sequence-length and request-level state, KV-cache manager and
parameters, runtime feature flags, and optional CUDA-graph buffer management.
A backend may declare graph variants (`GraphVariant`), further dimensions its
decode CUDA graphs are keyed by, by overriding
`AttentionBackend.decode_graph_variants`; the graph runner hands the value a
graph serves to the graph's metadata through `set_decode_graph_variant`, which
raises for a variant the metadata does not serve. Only the FP4 MLA decode
declares any (the KV regime its 2x | 4x | two-stream dispatcher decides on,
and the packed split decision), through `TrtllmAttention`.
Sparse metadata subtypes consume only `SparseMetadataParams`, not
backend-owned `SparseParams`.

Runner-created graph metadata can carry `forward_scratch_buffers`. These buffers
are valid within one forward and shared by one runner's CUDA graphs, not across
runners or concurrent forwards. Warmup must register enough capacity; capture
probes capacity without growing the pool. `CUDAGraphRunner.clear()` releases it.
Unlike `cuda_graph_buffers`, which may use a process-wide pool, this storage must
not hold persistent plans or caches. Triton FP4 MLA and the opt-in 4x decoder
share per-forward partials through this pool; the 2x CuTe DSL partials and all
persistent decode plans remain metadata-local.

**`TrtllmAttentionMetadata`** is the main metadata family. It adds paged-KV
block information, TRTLLM runtime state, chunked-prefill/speculative-decode/Helix
state, and MLA-specific state. If a source attention needs paged KV, chunked
prefill, FlashMLA, speculative decoding, or Helix-aware execution, the fit
question is mostly a `TrtllmAttentionMetadata` fit question. Note that on
metadata initialized as CUDA-graph metadata, `workspace` and
`locality_domain_workspaces` are eager-only and set to `None` (CSA2 query tiles
are an exception: they alias `workspace` to `cuda_graph_workspace` before
capture and retain both while `is_cuda_graph` is true); kernels and diagnostics
should read `effective_workspace` (and `locality_domain_cuda_graph_workspaces`
when `is_cuda_graph` is true).

**`VanillaAttentionMetadata`** is lighter — base metadata plus simple
cache-index information. Use it when the `Attention` module boundary fits but
the fused TRTLLM path is too restrictive.

**`FlashInferAttentionMetadata`** adds a planning-oriented contract with
workspace, page-table KV metadata, and prefill/decode wrapper state.

**Sparse metadata** families extend the base backend metadata with
sparse-specific runtime state (indexer buffers, routing state, side-cache
state).

`SparseRuntimeParams` is the backend-to-`AttentionOp` carrier only on the
`TrtllmAttention` path. Its fields are algorithm-specific, not a generic
sparse-attention ABI; `VanillaAttention` uses its own per-request contract.

#### 3.1.1 Ragged verification rows

DSA and DeepSeek-V4 keep request-major metadata for preparation, the indexer,
KV ownership and overlap correction. Python `num_seqs` remains the request
count. For ragged generation only, `presented_token_major()` temporarily
presents one attention row per query token to the MLA RoPE/KV-append call and
to FMHA selection plus dispatch. The native ops derive their sequence count
from those runtime views; each generation row has query length one.

The presentation swaps `kv_lens_cuda_runtime`, `kv_lens_runtime`,
`prompt_lens_cpu_runtime`, `prompt_lens_cuda_runtime`,
`host_request_types_runtime` and `kv_cache_block_offsets`. It also supplies
the static row-capacity ceiling as `max_num_requests` for workspace sizing.
All views and that capacity are restored on exit, including exceptional exit;
`seq_lens` and request identities are not replaced.

Preparation initializes both the indexer's per-row causal KV extents and the
attention row extents on device, so prepare-to-forward callers can consume
them immediately. `on_update_kv_lens()` refreshes those same buffers in place
after device-side overlap correction. Device-selected windows must install
their request map and KV corrections before that refresh/replay. Context
attention rows start at zero; generation attention rows start at
`num_contexts`, while generation tokens start at `num_ctx_tokens`.

The module-level MLA prefix hook matches that presentation too. Ragged
generation uses fixed-address, opt-in prefix buffers over generation rows
(one query token per row), excluding the context prefix. KV prefixes scan
the presented causal device extents, without extra reserved KV tokens.
Prepare/update invalidation rebuilds them after overlap correction; uniform
and context prefix preparation keep their existing paths.

Uniform indexer scheduling uses the runtime query width, not the persistent
draft-cap allocation width. Ragged generation is not supported with FlashMLA:
its tile schedule uses a request-major scalar query width, so the backend
rejects that combination before scheduling or dispatch.

#### 3.1.2 Attention metadata v2

Set `TRTLLM_ATTENTION_METADATA_VERSION=v2` before engine construction to use
the [v2 metadata package](metadata/). The default is `v1`.
[The engine builder](../pyexecutor/engine/metadata.py) selects one metadata
class per feature and returns `TrtllmCoreMetadata` to the decoder.

- Put engine settings in `MetadataConfig` and step inputs in `BatchInputs`.
  Declare dependencies in the feature class's `requires` tuple.
  [The registry](metadata/base.py) constructs dependencies first.
  Each step, `prepare_all(inputs)` calls each feature's `prepare(inputs)`
  in dependency order.
- Give each public field one owner. The registry routes reads and writes
  by field name to that owner. Use `get_metadata(FeatureClass)` to access
  an attached instance. It returns `None` for an absent feature.
- Declare draft dependencies on each [draft subclass](metadata/draft/).
  The worker calls the `_all` dispatchers for the draft loop and each step.
  They call the `begin_*` hooks in dependency order and the `end_*` hooks
  in reverse order.

The builder supports dense TRTLLM attention, MLA, DeepSeek-V4, CSA2 and
MiniMax-M3. Supported draft modes include one-model MTP-Eagle and Eagle3,
DFlash, DSpark and suffix automata. The builder raises
`UnsupportedMetadataConfiguration` for unsupported combinations, including
CSA2 with MTP-Eagle, tree drafting, ragged verification, beam search and Helix.
Multi-query speculative attention requires an SM100-family GPU.

### 3.2 KV-cache and decode-time semantics

The main question is not just "does the backend read K and V?" but:

- who owns the cache
- what cache layout the backend assumes
- how new tokens are appended
- whether decode updates happen in place
- how pages or blocks are indexed
- whether cached KV can be revisited during context
- whether sparse state must be maintained alongside KV

A backend may support the score computation you want, but still be the wrong
fit because it assumes a different KV-cache layout or a different decode-time
update pattern.

CSA2 uses model-native cache ownership and the following policies when block
reuse is enabled (Encoder SWA is `PRIVATE` when reuse is disabled):

| Storage | Ownership and format | Reuse policy |
|---|---|---|
| GLOBAL main/index | KV-source layers; 288-byte main and 68-byte index records sharing physical pages | `REQUIRED` |
| Encoder SWA | Per layer; 512-byte unit-scale E4M3 for explicit `fp8`, otherwise legacy 528-byte MXFP8 (`fp8_ds_mla`, `auto`, `bfloat16`) | `REQUIRED`, or `OPTIONAL` with Encoder replay |
| Decoder SWA | Per layer; same row format | `PRIVATE` for eligible bounded replay; ordinary lifecycle for full prefill |
| Embedded DSpark draft KV | One BF16 key buffer per draft stage in the target manager | `PRIVATE` with decoder bounded replay, `REQUIRED` otherwise |
| Ratio-two compressor state | Source owners; FP32 partial-group values/scores | Managed with the owner's page lifecycle |

`CSA2TrtllmMetadata.prepare()` publishes owner tables, compression inputs,
visibility and SWA read/write slots. Live accepted-length updates refresh
captured buffers in place. Graph clones share reserved index arenas and query
tiles; eager shape eviction must preserve every graph-owned allocation.

With block reuse off and `max_num_tokens <= 4096`, CSA2 eager and graph
metadata can use the manager's SWA tables as `kv_cache_block_offsets` of
shape `[local_layers, sequences, 1, blocks]` if all layers and rows fit.
The largest configured decode graph bounds shared page tables, up to the
request limit. Without a graph limit, the request limit applies.
Shared token buffers, staging pools and scratch use this bound times the
verification width, capped by the token budget. Larger shapes use separate storage.
Serialize access to the manager and prepare each bucket immediately before its own replay.

Context workers seed the draft pages from captured target hidden states, and
generation uses the draft page table. Native transfer carries these pages
unless remote-tail generation rebuilds the draft KV locally.

#### 3.2.1 Common paged-KV model

When KV cache is enabled, all current `_torch` backends use paged KV cache.
`VanillaAttention` also has a separate no-KV-cache path for models that do not
use cache. `KVCacheManager.get_buffers()` exposes a per-layer view of the
primary pool:

- For standard dense attention, `kv_factor = 2` (separate K and V planes).
- For MLA-style cache, `kv_factor = 1` (one model-specific shared-KV tensor per
  token in the primary pool).

The main differences across backends:

| Backend | Cache write | Cache read |
|---|---|---|
| `TRTLLM` | Backend-managed (C++ ops) | Block-table + pool pointers |
| `VANILLA` | Python-side | Python-side slicing |
| `FLASHINFER` | Python-side (explicit append) | Page-table metadata |

#### 3.2.2 `TRTLLM` internal FMHA libraries

Each `TrtllmAttention` owns a `FmhaManager` that constructs the layer's FMHA
libraries, performs phase-aware selection, and caches request-dependent
selections. Existing callers can omit `fmha_libs` to keep using the ordered
`DEFAULT_FMHA_LIBS` in `fmha/registry.py`.

For a shared library that callers can opt into, decorate the class with
`@fmha_lib("name")` and import its module in `fmha/__init__.py`. This makes the
name available to `fmha_libs` and `TLLM_FMHA_LIBS`. Choose a unique name
in the process-wide registry. Registration alone leaves the default
candidates unchanged. Add the name to `DEFAULT_FMHA_LIBS` only
when layers using the defaults should consider the library automatically.
Validate its availability, request support, and position in the default
order as part of that change.

For a Modeling V2 target that customizes TRTLLM attention, keep a model-only
implementation in its family or target and pass the unregistered `Fmha`
subclass directly in `fmha_libs`. List every candidate the model intends to
use in order, including any shared libraries needed as fallbacks after
preferred libraries. Maintain that list in the model so that changes to
`DEFAULT_FMHA_LIBS` do not carry over to explicit lists. If a model-owned
library needs selection by name through `TLLM_FMHA_LIBS`, register it
without adding it to the defaults and import its module before the
environment variable is parsed. The name is visible process-wide after
import. Keep its availability and support checks aligned with the model's
requirements.

Use `fmha_libs` for new Modeling V2 targets that customize FMHA selection.
`prepended_fmha_lib_classes` remains available to existing targets during
migration. The legacy hook will be removed after those targets move to
`fmha_libs`.

Pass `fmha_libs` to `create_attention()` or `TrtllmAttention` to supply the
layer's complete ordered base list. Its entries are names registered with
`@fmha_lib("name")` or FMHA classes that accept an `AttentionLayerConfig` in their
constructor. `None` selects the defaults, while `[]` selects an empty base
list. The resolver places legacy `prepended_fmha_lib_classes` before the
resolved base candidates and keeps the first occurrence of each class.
For dense FP4 MLA, an explicit list must include a library that can serve the
FP8 context path. The temporary FP8 attention view uses the same list and
checks availability for its own KV cache type.

`update_quant_config()` replaces the manager with the same layer configuration,
constructing fresh library instances and starting with an empty selection cache.
`TrtllmAttention` prepares the per-forward state and executes the library that
the manager selects.

Decoder startup no longer calls `Fmha.can_prewarm()` or `Fmha.prewarm()`.
For model-specific decode kernels, implement
`prewarm_decode_kernels(max_num_tokens: int, verify_batches: bool) -> int`
on the model module. Return the number of kernels that the module compiled.

**Generating native FMHA layer parameters**

`FmhaParams.attn` holds the layer's `AttentionLayerConfig` from `backends/layer_config.py`.
During configuration, CMake runs `scripts/generate_fmha_params.py` to generate
the fields of `AttentionLayerParams` and the nanobind code that reads them.
The script scans the Python source without importing TensorRT-LLM.

- Keep settings that only Python backends use in an `AttentionLayerConfigExtension`.
  For example, Python can read `self.attn.compress_ratio` from the DeepSeek-V4 extension.
  The generator cannot discover fields that `__getattr__` resolves at runtime.
- For a value that C++ needs, declare a typed field or property on `AttentionLayerConfig`.
  Give the property a name that differs from the extension field.
  Define a default for layers without the extension. The native reader loads every generated field on each call.
- The generator scans the C++ files in `TRTLLM_FMHA_PARAMS_USAGE_SOURCES` for `attn.<name>` reads.
  It emits the selected fields in Python declaration order.
  It maps `int` to `std::int64_t`, `bool` to `bool`, and `float` to `double`.
  For example, the return type of `kv_lora_rank` is `int | None`, which generates `std::optional<std::int64_t>`.

Set `BUILD_DIR` to an existing CMake build directory.
Run this check from the repository root to detect stale generated files.

```bash
python3 scripts/generate_fmha_params.py --check --out-dir "$BUILD_DIR/tensorrt_llm/generated/tensorrt_llm/thop"
```

After a schema change, rerun CMake to regenerate the includes.
Inspect `attention_layer_params_fields.inc` and `fmha_params_update.inc` for changes to the fields and their readers.

The native attention op exposes each of its kernel libraries as its own FMHA
library: `TrtllmGenFmha`, `FlashMlaFmha`, `XqaFmha`, `FmhaV2Fmha`, `MmhaFmha`
and `UnfusedFmha` (`fmha/trtllm_gen.py` and siblings), each a `NativeFmha`
(`fmha/native.py`). A native library serves the attention variants and phases
whose `run_*` / `run_mla_*` methods it overrides (`PhasedFmha.serves`), and
calls only its own entry points: `op_is_supported`, its
`thop.<library>_is_supported(params, is_gen)`, and its
`thop.<library>_run_context` / `thop.<library>_run_generation`. `FmhaManager` selects among them like any other library; one
registry order serves MHA and MLA, because FMHA-v2 serves no MHA generation and
XQA no context phase. `FallbackFmha` wraps them as one library that runs each
phase on the first native library that serves it, in the op's original
per-variant priority, for direct callers such as `FallbackFmha.attention`.
`NATIVE_FMHA_LIBS` lists the wrapper and the libraries, and every `run_*` stays
eager under `torch.compile`. `XqaFmha` judges its generation
support at `max_seq_len`, and with beam search at the longest history inside the
cyclic window, so the choice holds for every KV history length that shares a
selection cache key. For an MHA generation call the XQA entry points also cover
MMHA: `thop.xqa_is_supported` accepts a call that XQA or MMHA serves, and
`thop.xqa_run_generation` runs MMHA when XQA has no expected perf gain for the
call's batch and KV history, or declines it (beam search past the cyclic window).
The native
carrier behind the entry points is per host thread and never visible to
Python. Generated nanobind readers
(`scripts/generate_fmha_params.py`) copy the fields C++ reads from `attn`,
`meta` and `fwd` into the native struct, build an `AttentionConfig` key, and
resolve the op from a per-thread C++ cache keyed by that configuration; the op
is built outside CUDA graph capture on first use, and the first call of each
phase creates the kernel runners of every library the op lists. `*_is_supported`
prepares the call in the op without launching or growing the workspace.
Workspace sizing, growth and the multi-CTA counter live in C++; generation
reserves the largest requirement among the op's libraries, so a CUDA graph
replay can switch library without growth. After each
launch the holder drops
every tensor reference so cached parameters never pin a layer's activations.
Streams are not part of the key so CUDA graph capture reuses runners
initialized during warmup.

The native op checks a call's inputs in the static `MHA::checkParams()` or
`MLA::checkParams()`, which every `thop.<library>_is_supported` runs before it
builds the op for the call's key; Python adds no checks of its own. `MHA`
accepts separate Q/K/V only for cross attention or SageAttention, and `MLA`
declines custom masks. Both then call `TrtllmAttention::checkFeatureParams()`,
which declines raw FP8 E4M3 query input and runs the static `checkParams()`
every `AttentionFeature` declares: `CustomMaskFeature` declines custom masks,
`PagedKVCacheFeature` requires self-attention to update the KV cache unless
a Q-only call reads existing K/V. `SpecDecodingFeature` declines a helix
verify group whose KV straddles CP ranks. `SparseMlaFeature` declines DSA
and DeepSeek-V4 sparse MLA with an `fp8_ds_mla` KV cache or on SM120f.

A Q-only MHA call supplies a two-dimensional Q tensor of width
`num_heads * head_dim` and a complete paged cache. It supplies no K/V
inputs and disables fused QKV and cache updates.
`FallbackFmha` requires a context-only batch with paged-context FMHA.
The `trtllm_gen` library also supports Q-only generation and mixed batches
for layers that share cached K/V. The remaining feature and kernel checks still apply.

##### 3.2.2.1 Selection order (`TLLM_FMHA_LIBS`)

`TLLM_FMHA_LIBS` accepts an exact list of registered names in selection order
or a list of `+name` and `-name` entries. An exact list replaces the base
candidates, including any anonymous classes supplied through `fmha_libs`.
In a signed list, `+name` moves or adds the class to the front of the base
candidates in the order written, and `-name` removes it from those candidates.
The last operation for a name determines whether it is included.
These overrides apply only to the base candidates. Legacy
`prepended_fmha_lib_classes` remain first in either mode.
Set `use_fmha_libs_env=False` to skip the candidate-list overrides for a layer.
Managers register the classes they instantiate in a process-wide set that
retains entries across manager rebuilds. Shared planning and statistics use
this set, including classes
selected through an explicit layer list. The `fallback` alias expands to
the six native libraries in their default relative order in both
`fmha_libs` and `TLLM_FMHA_LIBS`. Each operation on the alias applies to all
six members.

The default candidate list places dense PrimTS ahead of CuTe DSL MLA. Its
default performance policy considers only supported MLA generation on SM107.

On SM100 and SM103, MLA decode requires an explicit `TLLM_FMHA_LIBS` opt-in
because compiling decode kernels for a new configuration can take minutes on a
cold cache. Use `TLLM_FMHA_LIBS=+prims_ts` to prioritize it and consider other
supported requests, or `TLLM_FMHA_LIBS=-prims_ts` to remove it.
Generic block-sparse PrimTS remains enabled
by default because a dense fallback cannot preserve its routing semantics.
The PrimTS sparse MLA library (`prims_ts_sparse_mla`) is also enabled by default.
It serves DeepSeek-V4 generation on SM100, ahead of the TRTLLM-Gen libraries,
unless `TLLM_FMHA_LIBS=-prims_ts_sparse_mla` removes it. With sparse KV cache
offload, it reads the compress-ratio-4 layers' compressed rows from the sparse
cache arena (§3.2.5).

##### 3.2.2.2 Library contract

Each FMHA library exposes `is_available()`
for module/static environment checks and `is_supported()` for per-forward
request checks. Create a new `AttentionForwardArgs` for each backend call.
Its default factory creates a separate `SparseRuntimeParams` for that call.
If you supply `sparse_runtime_params`, give each call its own instance.
The backend can update both objects in place, even if the call fails.
Copy any reusable template before the call, including its sparse parameters.
Read fields back only when the backend writes them on the original arguments.
For DeepSeek V4, use the returned output.

The sparse hooks return predictions. `prepare_sparse_runtime_params` writes
them to `sparse_runtime_params`, which holds flat `AttentionOp` parameters and
optional `BlockSparseForwardInputs` in `block_sparse_inputs`.
The tensors can still share storage with metadata. For example, RocketKV
returns offsets that view a reusable buffer. Clone the offsets before the
next step if you need to keep them.

`Fmha.is_supported()` rejects a request that carries routes for every library
that does not declare `supports_block_sparse_inputs`, so no dense kernel can
silently drop the routing semantics. Likewise a generation call whose
QK-norm / RoPE / KV-append prologue the attention module deferred
(`AttentionForwardArgs.kv_append.fold`, query = raw QKV projection) reaches only
libraries that declare `supports_deferred_prologue`.

Two per-forward arguments and one layer field let a library return less than
a full BF16 `output`; callers that set them must read the result accordingly:

- `output_gate`: a library that multiplies `sigmoid(gate)` into the output sets
  `output_gate_applied`; otherwise the caller applies the gate.
- `gated_out_scale` / `output_fp8` (offered only with `output_gate`): a library
  that applies the gate may write the gated output as E4M3 at o_proj's static
  input scale into `output_fp8` and leave `output` unwritten. The caller then
  feeds `output_fp8` to o_proj; `output` holds stale data.
- `context_last_rows_only` (an `AttentionLayerConfig` field the model sets, e.g. the
  Qwen3.5 MTP layer): in a context-only step with paged context FMHA, the native
  context attention computes only each request's last output row, against the
  full KV, and writes zeros to the other rows; every row's K / V is still
  appended. Mixed steps run the full call.

`context_fmha_head_dim_per_stage_kv > 0` selects the staged trtllm-gen kernel
for the layer's FP8 paged causal context attention with a BF16 output, and only
when that kernel is precompiled: otherwise the native context runs the kernel it
selects without the stage, so no step compiles with NVRTC.
`trtllm::fmha_paged_context_fp8` runs the same staged kernels standalone and
returns `False` without launching when the selected config has no cubin.

`Fmha` owns both entry points. Libraries declare shared capabilities through
class attributes, such as `supports_skip_correction`, `supports_block_sparse_inputs`,
`supports_fp4_mla` and `supports_deferred_prologue`, and override only
`_is_available()` and `_is_supported()` for implementation-specific checks.
`is_available()` rejects unsupported static capabilities before calling
`_is_available()`. `is_supported()` provides the same boundary for shared
request capability checks and delegates all inputs, including `phase`, to
`_is_supported()`. Both hooks default to `True` when no additional restriction
is needed. Parent-hook delegation must use `super()._is_available()` or
`super()._is_supported()` to avoid re-entering the public wrapper.

Availability requirements must be finalized before manager construction and
remain invariant for its lifetime. Request-varying capability requirements
must be represented in `FmhaManager._make_cache_key`, because a cache hit
reuses the selected library without rechecking support.
Override `Fmha.request_selection_key(q, k, v, metadata, forward_args)` for
request properties that the shared key and per-step plan do not cover.
The manager collects keys only from candidate libraries that override the hook.
Return immutable host values. Do not retain tensors or synchronize the device.
Keep the key next to the support checks. Separate requests that can select
different fallback libraries, even if your library declines both.
For example, `flash_attn4_context` keys context-only calls on the QKV layout,
window, and optional operands. Statistics and output gating use distinct keys.

For a configuration a library would serve *incorrectly* rather than not at
all -- a failure inside the library's own kernels that selection cannot see
or route around -- `_is_supported` raises an actionable error instead of
returning False. A False would let selection fall through to the generic
no-library error (or, for a library that is not last in the registry, hand
the request to a library that masks the broken configuration), while the
raise names the cause and the remedy at dispatch. `Fp4MlaFmha` raises this
way for FP4 MLA configurations only it can serve. `UnfusedFmha` declines a
paged-context call so custom library orders can still reach a later fused
library, and `TrtllmAttention.forward` raises an actionable error when no fused
paged-context kernel serves the call instead of corrupting the cached prefix.

##### 3.2.2.3 Mixed batches and phased libraries

For mixed non-MLA batches, the manager checks each active phase
independently with `is_supported(..., phase=...)`; a phased library accepts only
phases backed by its corresponding `run_*()` entry point.

A phased generation library may serve the generation rows of a mixed batch
while a phased library that supports the whole batch (a native library such
as `trtllm_gen`) serves its context phase. The generation library opts in with
`pairs_with_whole_batch_context`; the manager then pairs the two in a
`CombinedFmha`. In a batch with both phases, the manager selects such a library
for the generation phase only on the steps `serves_mixed_generation_rows(metadata)`
accepts, and keys its selection cache on that choice. On other steps a library
that supports the whole batch, or another library serving the generation phase,
takes the generation rows; the paired library keeps them only when none does. A
library that serves only
generation rows with the same number of query tokens sets
`requires_uniform_generation_rows`; the manager then keys selection on
`generation_rows_uniform`.

Use `PhasedFmha` for libraries that implement one or more phase-specific entry
points. Use `Fmha` directly for libraries that already own the full request
shape.

##### 3.2.2.4 Per-step hooks

A library whose support depends on host work done once per step overrides the
class hooks of `Fmha` instead of adding calls to the backend or the executor:

- `plan_step(metadata)` runs from `TrtllmAttentionMetadata.prepare()` for every
  class initialized by a manager in the process that overrides it, including
  anonymous classes supplied through `fmha_libs`. Planning runs
  ahead of every forward of the step, so under CUDA graphs it precedes both
  capture and replay. Device tables it refreshes keep fixed addresses. Plan state
  that lives across steps belongs in `metadata.fmha_plan_caches`; per-step device
  tensors that several layers of one forward share (page tables) belong in
  `metadata.fmha_step_caches`, which `prepare()` empties. An enabled planning
  library disables `prepare_steady_decode_step` and `prepare_steady_gen_step`.
- `selection_cache_key(metadata)` returns the plan state `is_supported` reads;
  the manager adds it to the selection cache key of the layers that have the
  library.
- `step_stats(kv_cache_manager)`, `reset_step_stats(kv_cache_manager)` and
  `step_stats_field` let a library keep cumulative per-step counters: the
  executor resets them after warm-up and reports them in the iteration-stats
  record under `step_stats_field` (e.g. `sharedPrefixAttnStats`).

##### 3.2.2.5 `FallbackFmha`

`FallbackFmha` hands the Python `FmhaParams` to `thop.run_context` or
`thop.run_generation`; the native carrier behind them is per host thread and
never visible to Python. Generated nanobind readers
(`scripts/generate_fmha_params.py`) copy the fields C++ reads from `attn`,
`meta` and `fwd` into the native struct, build an `AttentionConfig` key, and
resolve the op from a per-thread C++ cache keyed by that configuration; the op
is built outside CUDA graph capture on first use and its kernel runners are
created lazily per phase. Workspace sizing, growth and the multi-CTA counter
live in C++; `prepare_workspace()` sizes nothing. After each launch the holder drops
every tensor reference so cached parameters never pin a layer's activations.
Streams are not part of the key so CUDA graph capture reuses runners
initialized during warmup.

`FallbackFmha._is_supported()` follows the native input checks described above,
including read-only Q-only MHA context calls over an existing paged cache.
Separate Q/K/V remain limited to MLA, cross attention, or SageAttention.
Raw FP8 E4M3 query input and custom masks are rejected.

##### 3.2.2.6 Package layout

The FMHA package is split by role:

- `fmha/interface.py` defines the `Fmha` runtime contract.
- `fmha/manager.py` owns per-attention library construction, selection, and
  selection caching.
- `fmha/phased.py` defines `PhasedFmha`, shared phase splitting, and the
  context/generation and MHA/MLA entry points.
  Each phase's `FmhaParams` carries packed QKV in `qkv_input` or separate Q
  in `query_input`, with the other field set to `None`. Separate K/V remain
  in `key_input`/`value_input`, and `output` holds the phase's output view.
  MLA uses `query_input` with `is_fused_qkv=False`.
- `fmha/combined.py` composes different context and generation implementations
  for non-MLA mixed batches.
- `fmha/fp4_mla.py` implements FP4 MLA (§3.2.2.7).
- `fmha/triton_custom_mask.py` implements the Triton custom-mask context phase.
  Custom-mask data applies to context requests; for mixed batches,
  `TrtllmAttention` can pair it with a later causal-generation provider through
  `CombinedFmha`.
- `fmha/cute_dsl_mla.py` implements the CuTe DSL MLA decode FMHA library.
  With an FP8 KV cache it passes `bmm1_scale` / `bmm2_scale` to the
  kernel as device tensors (element 0 of each), so the scales need no host
  read and stay valid under CUDA graph replay. The kernel is compiled with a
  16-byte `assumed_align` for the page table and the KV lengths; slices of
  `kv_cache_block_offsets` or `sequence_lengths` that start past the context
  requests or in a non-first pool can break it, so such slices are copied
  (`_aligned_kernel_input`) while aligned ones launch in place. It serves
  mixed context/generation batches, and skips its batch-size performance
  gate, only on the FP4 MLA 128-token KV pages when no other MLA
  generation library reads them (`_page_size_exclusive_to_cute_dsl`): the
  `trtllm_gen` ships TRTLLM-Gen MLA generation cubins for 32-token pages only
  and serves 128-token pages only when the KV cache manager lists them in
  `trtllm_gen_extra_tokens_per_block`. Earlier candidates, including PrimTS,
  have already declined the request when default selection reaches CuTe DSL
  MLA. Every other page size keeps the default routing.
- `fmha/prims_ts_sparse_mla.py` runs DeepSeek-V4 generation on the vendored
  PrimTS two-source sparse MLA kernel (SM100 only; SM103 stays on TRTLLM-Gen);
  it is in the default library set and `TLLM_FMHA_LIBS=-prims_ts_sparse_mla`
  removes it. For compress-ratio-4 layers under KV-cache offload, its extra
  source is the layer's sparse cache arena (§3.2.5).
- `fmha/prims_ts_dsa_sparse_mla.py` runs DSA generation on the vendored PrimTS
  D576 sparse MLA kernel (SM100/SM103, and SM107 with the Rubin helpers of the
  CuTe DSL), which reads the NVFP4 KV records of the
  `fp8rope` layout in place. Its `prims_ts_reads_nvfp4_mla_records()` is the
  one decision behind both gather skips:
  `DSATrtllmAttention.sparse_attn_predict` skips the NVFP4-to-FP8 gather and
  DSA metadata leaves out the gather's FP8 rows. Where it does not hold (Helix,
  beam search, a layer without the library, e.g. with skip-correction), the
  layer gathers and TRTLLM-Gen serves generation. It is in the default library
  set and `TLLM_FMHA_LIBS=-prims_ts_dsa_sparse_mla` removes it.
  The cache manager settles the layout of an NVFP4 DSA cache and publishes it
  as `mla_kv_cache_layout`. `TRTLLM_NVFP4_MLA_KV_CACHE_LAYOUT` defaults to
  `auto`: `DSACacheManagerV2` stores `fp8rope` records where generation reads
  them in place. For aggregated serving, `auto` selects `residual` for the
  target model's cache if the target declares `prefers_nvfp4_mla_residual_layout = True`.
  It keeps the `residual` layout, as `DSACacheManager` always
  does, when the cache cannot hold records (a latent other than 512 + 64, a
  mixed-precision KV cache, or KV-cache offload, whose arena reads NVFP4
  latents with a block-scale pool) and when
  `get_nvfp4_mla_record_reader_unsupported_reason()` names a reason known
  before the layers exist: the library is disabled, the GPU or the CuTe DSL
  toolchain cannot run it, or the mapping uses Helix. `fp8rope` stores records
  whether or not they are read in place and raises for a cache that cannot
  hold them; `residual` selects that layout everywhere. Records carry no
  global scale: the native cache ops take the
  layer's NVFP4 scale for the `residual` layout only, so a layer needs no
  knowledge of the layout.
- `fmha/prims_ts_block_sparse.py` adapts generic block-sparse requests to the
  vendored PrimTS contiguous and paged wrappers. Paged generation passes a
  live, zero-copy 2D K-page-table view with its TRT-LLM padded row stride; it
  does not stage page tables through CSR metadata.
- `fmha/prims_ts.py` adapts TRT-LLM inputs and paged-cache metadata to the
  vendored PrimTS kernels. Before changing the managed source under
  `backends/prims_ts`, read the
  [vendored-source lifecycle](../../../3rdparty/vendor-sources.md). Land
  upstream-worthy changes in FlashInfer and update the vendor lock; keep only
  TRT-LLM-specific adaptations in the persistent patch.
- `fmha/msa_prefill.py` integrates the packaged SM100/SM103 block-sparse GQA
  implementation for the context phase, and `fmha/msa_decode.py` runs the
  MiniMax-M3 decode kernels for the generation phase.
- `fmha/flashinfer_sparse_mla.py` implements the FlashInfer SM120/SM121 sparse
  MLA FMHA library.
- `fmha/gqa_decode.py` serves the layers built with a `GqaDecodeSetup`:
  `gqa_decode` is native trtllm-gen that also consumes the module's FP8 KV
  append and deferred prologue, and `gqa_kv_replica_fused`, `gqa_kv_replica`,
  `gqa_split_kv` and `gqa_segmented` take the generation calls their
  `_is_supported` declares with dedicated kernels (`fmha/gqa_*.py`). Their
  size conditions are evaluated at the upper bound of the selection-cache
  cell (`generation_selection_cell`).
- `fmha/trtllm_gen_prepared_decode.py` exposes GQA and MLA generation for
  queries with RoPE applied and K/V already cached. Set `is_prepared_query`
  and pass `query_input` as `[tokens, heads, head_dim]`. Native trtllm-gen
  skips preprocessing and reads the head count, including folded draft tokens,
  from the query. For FP8 queries, pass the activation dtype separately when
  the output is quantized. The page table in `meta.kv_cache_block_offsets`
  can be a phase-local 3D table or the usual 4D table indexed by pool.
  For compact base-2 LSE, set `fwd.softmax_stats_is_lse` and supply a contiguous
  CUDA float32 `fwd.softmax_stats_tensor` of shape `[tokens, heads]`.
  Segmented and KV-replica decodes reserve native workspace and counters
  for up to `max_num_segment_rows` rows before preprocessing.
- The native op's libraries live one per module (`fmha/trtllm_gen.py`,
  `flash_mla.py`, `xqa.py`, `fmha_v2.py`, `mmha.py`, `unfused.py`);
  `NativeFmha` in `fmha/native.py` holds the checks they share, and
  `fmha/fallback.py` holds the wrapper over them.
  The main trtllm-gen cubin table carries dense paged-KV kernels for 32-token
  pages (and the stage-KV cubin table carries 64-token staged context kernels).
  For any other page size or missing dense variant, the trtllm-gen runner
  generates the context and generation kernels with NVRTC
  (`TllmGenFmhaKernel::shouldUseNvrtc()`), including over an NVFP4 KV cache
  (which keeps its precompiled 32-token-page cubins where present).
- `fmha/registry.py` owns `TLLM_FMHA_LIBS` parsing and library ordering.

##### 3.2.2.7 FP4 MLA

`fmha/fp4_mla.py` implements FP4 MLA using FP8 context attention with FP4 cache
updates and FP4 no-dequant decode. It uses KV Cache Manager V2; batch state,
cache storage, and kernels live in `fp4_mla/`. The absorption weights follow
`kv_b_proj`: BF16, or FP8 with 128x128 block scales as in Kimi K3 checkpoints.
The only context parallelism FP4 MLA accepts is Helix on generation ranks: each
rank keeps rank-local cache positions, while RoPE and the BF16 HP ring use the
global position (`helix_position_offsets`).

Chunked prefill (`MLA.forward_context_with_chunked_prefill_fp4`) appends the
chunk to the FP4 cache, gathers each cached prefix partition back from it, and
attends every partition through `Fp4MlaFmha.forward_context_partition`;
non-final chunks must cover whole 16-token FP4 tiles, which the scheduler keeps
by rounding them to the 128-token chunk unit. A prefix reused from the block
cache is attended the same way, with or without chunked prefill; without it,
each partition holds up to `max_num_tokens` cached tokens, the size of the FP8
context scratch. The cached-KV path (`forward_context_with_cached_kv`) rejects
FP4 MLA layers. Reuse must also resume on a full FP4 tile. Hybrid
linear-attention models resume on a recurrent-state snapshot that the FP4 MLA
layout aligns to a cache block, and keep block reuse tied to chunked prefill.
The dense manager claims whole cache blocks only, without the reuse-match
backoff of one-model drafts, and keeps its HP ring request-private
(`ReusePolicy.PRIVATE`), so the ring never cuts a match short. With reuse on, a
context step repacks the packed V of every page it reads, reused pages
included, and a dense manager's generation steps write packed V directly, since
they append to pages their request allocated.

Disaggregated serving (Python NIXL transceiver only) transfers the K, K-scale,
and BF16 HP-tail roles; before its first forward, the generation worker rebuilds
the derived V-scale and packed-V sidecars from the imported cache
(`rebuild_disagg_imported_cache`). A disaggregated context worker
(`TRTLLM_DISAGG_ROLE=context`, which `trtllm-serve --server_role CONTEXT` and
the disaggregated launcher publish) keeps a single-copy cache without those
sidecars (`fp4_mla_context_only_cache`), so it sizes and allocates only K, K
scales, and the HP ring, runs context attention only, and skips generation
warmup shapes. A one-model MTP drafter on such a worker must draft a single
token (`max_draft_len: 1`), because its later draft steps are generation steps;
the generation worker fills in the drafts it lacks.

The hybrid linear-attention model Kimi K3 keeps its MLA latent cache in
`KimiK3HybridCacheManager`, which selects `Fp4MlaV2CacheLayoutPolicy` through the
hybrid manager's `_configure_attention_cache_layout` hook;
`MambaHybridCacheManagerV2` composes the policy with the recurrent-state
lifecycle and forwards the attention-layout operations to it: the policy owns
the MLA layers' roles, HP-ring virtual layers and snapshot-point alignment, and
the hybrid manager keeps the SSM, convolution, and KDA replay state. The layout
itself is an `Fp4MlaCacheLayout` object that the manager holds as
`fp4_mla_layout`. A manager class that takes the layout lists `Fp4MlaLayoutHooks`
ahead of `KVCacheManagerV2` in its bases, or `configure_manager` raises
`NotImplementedError`. New FP4 MLA state and operations belong on the layout: an
operation the hybrid manager calls gets a forwarder on the policy, and a V2
manager hook the layout takes over gets a forwarder in `Fp4MlaLayoutHooks` and an
entry in its `LAYOUT_HOOKS`. No other
hybrid linear-attention family has an FP4 MLA layout, so
`get_kv_cache_manager_cls` rejects one with an NVFP4 MLA cache. For disaggregated
serving the hybrid manager owns the transfer
declarations and merges the policy's MLA roles into them: K and K scales map to
`NHD` and the HP ring to `REPLICATED` per role, so SSM state keeps the `INDEXED`
`Role.ALL` fallback and convolution state stays `SECTIONED`; V scales, packed V,
and the KDA replay buffers are not transferred; MLA latent and HP-ring layers
take the policy's `2 * L` / `2 * L + 1` transfer IDs and recurrent layers
`2 * L`.

With an NVFP4 KV cache, Kimi K3 keeps the last two MLA layers of the global
`linear_attn_config.full_attn_layers` schedule in an FP8 KV cache. The model,
the cache allocation, and the memory estimator share this policy
(`kimi_k3_cache_policy.py`) and pass it the same `Mapping`; KDA state is
unaffected. The FP4 MLA layout needs at least one NVFP4 MLA layer on every
pipeline stage that owns MLA layers, so the default leaves a stage whose MLA
layers are all in that tail with its earlier one (or its only one) in NVFP4.
`TLLM_KIMI_K3_FP8_KV_LAYERS` replaces the default with a comma-separated list of
zero-based global MLA layer IDs, rejected if it selects every MLA layer of a
stage, and an empty value keeps every MLA layer in NVFP4. The FP8 layers use
their own non-evicting lifecycle with the FP4 MLA page size, and
`fmha/cute_dsl_mla.py` serves their generation phase, including in mixed
batches.

##### 3.2.2.8 Opt-in vision and generation libraries

These three libraries are off by default.

- `flash_attn4_context` (`fmha/flash_attn4_context.py`) runs eager, full BF16 vision
  attention on SM103 without a KV cache. It requires 16 query heads and 16 KV heads
  per encoder rank, each with head dimension 72.
  Set `TLLM_FMHA_LIBS=+flash_attn4_context` to prioritize it.
  See [BF16 FlashAttention-4 for vision context](../../../docs/source/features/attention.md#bf16-flashattention-4-for-vision-context).

`TLLM_FMHA_LIBS=+sampling_shared_prefix` enables shared-prefix
attention on every supported GPU. On SM90 and SM100, add `+flash_attn4_generation` to run the
remaining decode batches through FlashAttention-4 as well
(`TLLM_FMHA_LIBS=+sampling_shared_prefix,+flash_attn4_generation`).
SM103 also supports both libraries. For one-model EAGLE-3 on SM103, compare
decode latency with and without `+flash_attn4_generation` on your workload. See
[Shared-Prefix Attention for n-Sample Requests](../../../docs/source/features/sampling-shared-prefix-attention.md).

- `flash_attn4_generation` (`fmha/flash_attn4_generation.py`): FlashAttention-4
  decode and linear speculative verification, with the kernels in
  `fmha/flash_attn4_kernels.py`.
- `sampling_shared_prefix` (`fmha/sampling_shared_prefix.py`): plans each step (`plan_step`)
  by grouping rows that share leading KV pages, and attends each group's shared pages once.
  `_kernel_backend` picks the kernels from the GPU, head size and data type:
  `fmha/shared_prefix_fa4.py` (FlashAttention-4, SM90, SM100 and SM103) where they run, otherwise
  `fmha/shared_prefix_triton.py` (Triton paged attention for GPUs with bf16 tensor cores,
  validated on SM120; split-KV for the shared prefix and none for a sample's own tokens). Only the Triton kernels
  plan the one-model EAGLE-3 draft layer (`_plan_draft_buffers`, from the draft KV cache
  manager's own block table).

#### 3.2.3 MLA cached-context semantics

MLA cached state is not regular dense K and V. Dense MLA and DSA store a
low-rank latent representation rather than separate K and V planes.
DeepSeek-V4 instead combines model-specific sliding-window and compressed
full-head representations across multiple pools. Backend ops handle appending,
RoPE application, and loading the appropriate cached state for attention use.

MLA fit cannot be judged from attention math alone. The module and backend must
agree on the shared-KV representation, paged-KV read/write paths, auxiliary
pools, and cached/chunked-context behavior. Read `mla.py` and the relevant
backend code for the current implementation details.

`TRTLLM_MLA_ROPE_HADAMARD=1` stores the rotated RoPE part of the MLA keys and
queries in a mixed basis (`mla_rope_hadamard.py`). The MLA RoPE kernels in
`cpp/tensorrt_llm/kernels/mlaKernels.cu` that rotate both Q and K of a 512 + 64
latent apply the mixing, and the other MLA RoPE kernels there reject the switch.
`MLA` rejects it when a backend of the layer does not answer
`supports_mla_rope_mixing()` (only `TrtllmAttention` does, for that latent), for
the `fp8_ds_mla` cache and for dense FP4 MLA. The switch is read once per
process, in C++; Python asks for that value (`mla_rope_hadamard_enabled()`). A
new path of the built-in implementations that applies the MLA RoPE with its own
kernels must apply the same mixing or call `reject_mla_rope_hadamard()`. A
Modeling V2 ModelCore decides for itself whether it follows the switch, and has
to keep one basis across the prefill, decode and fallback kernels that share its
KV cache: the route of a ModelCore whose own RoPE kernels do not mix raises
`NoTarget` while the switch is on (as in
`tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/routing.py`).

fp8 context-MLA also stages a K/V dequant workspace sized by summed attended KV
length; it is declared through the workspace memory-accounting contract (§2.3).

#### 3.2.4 Sparse side-cache semantics

Sparse backends may add side caches for indexing, routing, or compressed
history. Check their allocation, request lifecycle, block reuse, chunked
prefill, disaggregated transfer, CUDA Graph, and speculative-decoding contracts.
See `attention/backends/sparse/` and the
[Sparse Attention Development Guide](../../../docs/source/developer-guide/sparse-attention-development-guide.md)
for details.

#### 3.2.5 Sparse KV cache offload

With `enable_kv_cache_offload`, DSA layers and DeepSeek-V4 compress-ratio-4
layers keep their sparse latent history, and MiniMax-M3 sparse layers their main
K/V and NVFP4 block scales, in host-backed KVCacheManagerV2 pools.
Each request reads it through a fixed-size GPU cache in the sparse cell arena,
whose layout is described in
[`SPARSE_ATTENTION_DESIGN.md`](../../../cpp/tensorrt_llm/batch_manager/kv_cache_manager_v2/SPARSE_ATTENTION_DESIGN.md).
Offload serves single-beam generation-only batches on the SM100 family. The
attention metadata carries the per-step state as `sparse_offload_state`
(`attention/backends/sparse/offload.py`). It is `None` when offload is off.

Each offloaded layer runs three steps in a generation step:

1. **Write.** The new latent row goes to the request's reserved arena row, not
   to the paged cache. DSA passes an `MlaLatentWriteTarget`
   (`backends/trtllm.py`) to `mla_rope_generation`. Pool 0 starts at the
   arena. Each of a request's Q query tokens has a one-token page. Its block
   offset names its reserved arena row and its write slot selects the page
   within the request. Padding takes slot -1. An NVFP4 latent's pointers also
   name the scale arena. The DeepSeek-V4 compressor writes compressed rows
   through the state's write indices. Attention raises unless
   `sparse_offload_state.write_layer` is the current layer.
2. **Fetch.** `fetch_sparse_indices` makes the selected history resident in
   the arena using one row of Q × K selections per request. Shared ordinals
   resolve once. The fetched rows, merged with the in-flight write rows, replace the global KV-pool indices that the predictor would
   otherwise hand to attention.
3. **Attend.** `sparse_runtime_params.aux_kv_cache_pool_ptr` names the arena
   base of the layer's data buffer, so the sparse MLA kernel reads arena rows
   instead of paged-pool rows. An NVFP4 latent is first dequantized by
   `nvfp4_mla_kv_cache_gather_direct` into an FP8 scratch, and
   `aux_kv_cache_pool_ptr` names that scratch instead. The TRTLLM-Gen sparse
   MLA kernels can read up to one 128-row KV tile past the last indexed row,
   so the scratch ends in `NVFP4_SCRATCH_TAIL_ROWS` zeroed rows and every
   arena pool ends in a matching zeroed tail.

MiniMax-M3 selects blocks per KV head and caches whole 128-token blocks,
including the growing one, so its MSA backend runs the same three steps on
blocks:

1. **Write.** `prepare_write_slots` turns the layer's write indices into token
   slots in the arena, and the cache writers or the fused FP8 producer store
   the new K/V there. Index keys stay paged, so the producer takes separate
   slot maps for the two caches. The growing block's host prefix is restored
   into its cell before the first write.
2. **Fetch.** `merge_head_selections` deduplicates the heads' selections into
   one selection per request, and `build_sparse_block_table` publishes each
   selected block's arena cell at the block's ordinal, so each head still reads
   its own selection through an ordinary block table.
3. **Attend.** The Triton sparse decode reads the arena view that
   `MiniMaxM3KVCacheManagerV2.get_sparse_arena_buffers` returns, through that
   table. `get_buffers` and `get_block_scale_buffers` return None for an
   offloaded layer, as page-indexed consumers expect of host-backed layers.
   The table gives CUDA-graph padding queries cell 0 for the blocks their
   selection names, so the decode, which does not mask -1 entries, stays in
   the arena.

For an offloaded layer, the KV-cache manager's block tables and pool pointers
do not describe where the history is. The arena-row indices are relative to
the base of the layer's data arena, and a library must read through that base.
`TrtllmGenFmha` (through `thop.trtllm_gen_run_generation`) uses
`aux_kv_cache_pool_ptr`. `prims_ts_sparse_mla` passes the DeepSeek-V4
manager's cached view, `get_sparse_compress_buffers(layer_idx)[0]`, as its
extra pool. A library must branch on the offload state in both its
per-forward check and its launch, as `prims_ts_sparse_mla` does:

```python
def _reads_sparse_arena(self, metadata) -> bool:
    return (
        int(self.attn.compress_ratio) == 4
        and getattr(metadata, "sparse_offload_state", None) is not None
    )
```

Read the attribute with `getattr`: only the DSA, DeepSeek-V4 and MiniMax-M3
MSA metadata define it. Scope the check to the layers that actually offload. For
DeepSeek-V4, that is compress ratio 4 only; its other layers keep their
compress pool. A library that reads offloaded layers must also mask -1 holes
inside the live prefix, which offload produces, and over-read by no more than
the arena tail. A library that cannot meet these requirements must decline
offloaded layers in its per-forward check.

#### 3.2.6 Paged-context FMHA requires a fused kernel

`TrtllmAttentionMetadata` enables `use_paged_context_fmha` whenever chunked
prefill, KV block reuse or speculative draft tokens are configured. Those
features all require the context phase to attend to KV that is already in the
cache, and only the fused context FMHA kernel can do that.

A configuration with no compiled fused context kernel leaves `TrtllmGenFmha`
and `FmhaV2Fmha` unsupported, so the context phase is selected onto
`UnfusedFmha` instead. That path builds K and V from the current
chunk alone: the cached prefix is dropped from attention and then overwritten
by the chunk's write-back, which turns a missing kernel into a plausible wrong
answer rather than an error.

`UnfusedFmha::isSupported()` declines a non-cross paged-context request with a
warning, so no library serves the call and `TrtllmAttention.forward` raises
when the first context call is selected (normally during warmup), not at op
construction. The selection uses the exact Q/KV/output precision, mask type and
page size.

The error names the configured features and the device's SM. It covers three
causes, and the distinction matters when triaging:

- Relative position embedding (T5-style self attention). Neither fused context
  library builds a runner for it, so no build carries a fused kernel for it. This is an unsupported feature
  combination: disable chunked prefill, KV block reuse and speculative
  decoding for the model; no architecture list can supply the kernel.
- The kernel set genuinely has no kernel for that combination (precision,
  head size, page size, mask).
- The build's `--cuda_architectures` does not name the SM of the device it is
  running on. `cuda_configuration.cmake` stamps `-DEXCLUDE_SM_<arch>` for every
  architecture the list omits, and that macro compiles the matching block of
  the trtllm-gen cubin table out, so such a build carries no kernels for that
  SM at all. Check the architecture list first.

Cross attention is exempt from this self-attention check. Its unfused path
builds K and V from the encoder output (`params.cross_kv`) rather than from a
cached prefix, so it is correct whenever the encoder output is supplied, which
is the case on the first decoder context step and on every generation step.
The exception is the later chunks of a chunked decoder prefill: the executor
marks the encoder output consumed after the first chunk, the cross layer then
passes no K/V, and the op must read the cross KV cache instead. Only the fused
kernel can do that, so `UnfusedFmha::isSupported()` declines a cross-attention
call without `cross_kv`.

`thop.fused_context_fmha_kernel_exists(head_size, kv_cache_dtype,
tokens_per_block, output_dtype)` reports whether this build contains a fused
context FMHA kernel for an ordinary dense causal paged-context configuration
with equal Q/KV head counts. Q is probed at the KV precision, except for an
NVFP4 KV cache, which `AttentionOp` reads with an FP8 Q kernel
(`hasFp4KvCache()` requires `mFP8ContextFMHA`); only the trtllm-gen kernel
set carries E2M1-KV context kernels, and the probe reports absent for NVFP4
KV wherever the op would select FMHA-v2 instead (outside the SM100
family, or head size 72) rather than trip that runner's Q/KV precision
assertion. It is a diagnostic aid: the output dtype is an explicit
argument because the runtime chooses it independently of the KV cache dtype,
and the probe fixes the mask, layout and head ratio, so its answer does not by
itself describe the configuration a given model will run. The context preparation check
above is the authoritative check.

## 4. Evaluating New Attention

### 4.1 First-pass fit

When evaluating a new attention path, compare it against the same four layers
used throughout this guide:

1. **Module layer**: can `Attention` or `MLA` express the required math with
   module-side changes only?
2. **Backend layer**: can the current `TRTLLM` backend family handle the
   required execution shape?
3. **Runtime contract**: can the state fit in an existing metadata family?
4. **KV-cache semantics**: can the cache behavior stay within the current
   paged-KV and cache-manager model?

If yes to all four, start with the `TRTLLM` backend. Treat the first mismatch
as the current blocker.

### 4.2 What to check

- **Module layer**
  Q/K/V layout, fused or split QKV, MQA/GQA structure, Q/K normalization,
  extra scaling, output gating, and pre-backend or post-backend transforms.

- **Backend layer**
  Which backend family can run the source behavior, and whether it needs fused
  RoPE, fused QKV, MLA, sparse, or chunked-context support. Do not use backend
  name alone as proof of support.

- **Positional embedding and masking**
  Whether RoPE is applied outside or fused, whether the path needs mRoPE, and
  whether masking fits the current causal, full, sliding-window, or custom
  paths.

- **Runtime contract**
  Which metadata subtype is needed, what runtime state must be carried, and
  whether the path depends on CUDA-graph assumptions.

- **KV-cache semantics**
  How K/V are appended, what layout is assumed, how cached state is indexed and
  reused, whether chunked prefill or speculative decoding matters, and whether
  sparse side caches are required.

- **Workspace memory accounting**
  Whether the backend stages a workspace sized by a runtime quantity the KV-cache
  profiler does not max out (e.g. `total_kv_len` under reuse) — if so, declare it
  via `runtime_workspace_bytes_per_token` (§2.3).

### 4.3 Default bring-up order

Start with `TRTLLM` when the new attention fits or only needs limited changes.
Use `VANILLA` for quick bring-up or experiments when the module boundary fits
but the fused path is too costly to change initially.

Working rules:

- Stay on `Attention` or `MLA` plus an existing backend family when possible.
- Extend the `TRTLLM` backend path before adding a new backend.
- Extend the sparse hook facade and the algorithm's `module.py` for
  sparse MLA module-side behavior.
- Follow an existing sparse family pattern before adding a new sparse
  abstraction.
- Treat cache-manager mismatch as a real blocker.

## 5. Key File Map

| File | Role |
|------|------|
| `tensorrt_llm/_torch/attention/attention.py` | Standard attention module logic and shared Helix CP helpers |
| `tensorrt_llm/_torch/attention/mla.py` | MLA module logic, MLA custom ops, and MLA-specific dispatch |
| `tensorrt_llm/_torch/attention/qk_norm_attention.py` | QK-norm attention module logic and fused QK-norm/RoPE/gate dispatch |
| `tensorrt_llm/_torch/attention/cross_attention.py` | Encoder-decoder cross-attention module logic and cross-KV cache reuse |
| `tensorrt_llm/_torch/attention/rotary_embedding.py` | Unfused RoPE and mRoPE modules shared across the attention stack |
| `tensorrt_llm/_torch/attention/kernels/` | Attention-owned fused kernels; callers own enablement checks and decide what to do when a kernel does not apply |
| `tensorrt_llm/_torch/attention/backends/interface.py` | Backend contract, base metadata, capability hooks |
| `tensorrt_llm/_torch/attention/backends/utils.py` | Backend and sparse-backend selection |
| `tensorrt_llm/_torch/attention/backends/trtllm.py` | TRTLLM backend execution and metadata |
| `tensorrt_llm/_torch/attention/backends/fmha/manager.py` | Per-instance FMHA library construction, selection, and caching |
| `tensorrt_llm/_torch/attention/backends/fmha/` | Internal TRTLLM FMHA libraries |
| `tensorrt_llm/_torch/attention/backends/vanilla.py` | Torch fallback backend and metadata |
| `tensorrt_llm/_torch/attention/backends/flashinfer.py` | FlashInfer backend and metadata |
| `tensorrt_llm/_torch/attention/backends/sparse/params.py` | Lowered sparse parameters and module/backend runtime carriers |
| `tensorrt_llm/_torch/attention/backends/sparse/registry.py` | Sparse backend, metadata, and cache-manager registration |
| `tensorrt_llm/_torch/attention/backends/sparse/hooks.py` | Sparse module hooks and backend prediction orchestration |
| `tensorrt_llm/_torch/attention/backends/sparse/<algorithm>/module.py` | Algorithm-specific module-hook implementations |
| `tensorrt_llm/_torch/attention/backends/sparse/` | Sparse prediction backends, metadata, cache managers, and kernels |

## 6. Testing Notes

- Test lite and non-lite MLA separately when changing projection logic.
- Test eager and compiled paths separately when changing DSA MLA dispatch.
- Test fresh context, cached context, chunked context, and generation
  separately.
- Any dispatch change touching `forward_context()` needs chunked-context tests.

JIT kernels (PrimTS and other CuTe DSL kernels, FlashInfer, Triton) compile cold
in every CI run, so a kernel test's cost is the number of distinct kernels it
builds, not its problem size. One PrimTS specialization takes from a few seconds
to over a minute to compile; running it takes milliseconds.

- Count compiles, not cases. A new head count, head dim, page size, dtype, query
  layout, or a plan that selects a different tile or split policy is a new
  compile. Changing only tensor values, scales, or lengths under the same plan
  is nearly free.
- Parametrize over configurations that dispatch can reach, such as the gate in
  `supports_dsv4_epilogue_fusion`, and reuse geometries across tests in a file
  so they share compiled kernels.
- In a test of one kernel or backend, compare against the Vanilla golden or a
  PyTorch reference. Adding another JIT backend as a second comparison also
  builds that backend's kernels; cross-backend consistency is checked in
  `test_attention_backends.py`.
- Test planning, caching, and dispatch logic with fakes rather than real
  compiles.
- Measure the cold and warm cost before adding a test: starting from an empty
  `<dir>`, run
  `TRTLLM_CACHE_DIR=<dir> TRTLLM_CUTE_DSL_CACHE_DIR=<dir>/cute_dsl_kernels pytest --durations=0 <file>`
  twice. The first run is cold, the second warm. `TRTLLM_CACHE_DIR` does not
  set `TRTLLM_CUTE_DSL_CACHE_DIR`, and it only fills in cache variables that are
  unset, so unset `FLASHINFER_WORKSPACE_BASE`, `TRITON_CACHE_DIR` and
  `CUTE_DSL_CACHE_DIR` first; see
  [Unified Cache for Compiled Artifacts](../../../docs/source/llm-api/index.md#unified-cache-for-compiled-artifacts).

Keep reusable sparse computation in the root `test_sparse_mla_forward.py`,
`test_sparse_mqa_gqa.py`, and `test_sparse_mha.py` modules. Shared framework
tests live in `test_sparse_attention.py`; selector and cache tests belong in
algorithm subdirectories such as `dsa/`, `msa/`, and `rocketkv/`.

Key test files:

- `tests/unittest/_torch/attention/test_attention.py`
- `tests/unittest/_torch/attention/test_attention_mla.py`
- `tests/unittest/_torch/attention/test_vanilla_attention.py`
- `tests/unittest/_torch/attention/test_flashinfer_attention.py`
- `tests/unittest/_torch/attention/kernels/`
- `tests/unittest/_torch/attention/multi_gpu/`
- `tests/unittest/_torch/attention/sparse/`

## 7. Anti-Patterns

- Do not treat attention work as "math only".
- Do not treat backend choice as independent from metadata choice.
- Do not treat KV-cache semantics as a small implementation detail.
- Do not bypass MLA's context dispatcher for chunked or cached-KV cases.
- Do not duplicate RoPE handling before checking the fused path.
