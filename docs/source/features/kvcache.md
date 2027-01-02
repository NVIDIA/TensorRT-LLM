<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# KV Cache System

The KV cache stores previously computed key-value pairs for reuse during generation in order to avoid redundant calculations. The TensorRT LLM KV cache system also supports reuse across requests and uses a suite of tools like offloading and prioritized eviction to increase reuse. It supports variable attention window sizes and Multi-Head Attention (MHA) optimization techniques such as MQA and GQA.

## The Basics

The KV cache is a pool of blocks that can hold KV state for a fixed number of tokens. Multiple layers are packed within a single block, which requires all the layers to have the same number of heads and the same attention window size. A separate pool is created for each combination of attention window size and number of heads to support variable attention window size and optimization techniques like GQA.

The number of tokens that can be stored in a single block can be set by user when the model engine is created. It must be a power of two greater than 1. Blocks are assigned to requests as needed. Blocks are stored in a search structure as they are filled by requests, this allows later requests to reuse KV state if they have a matching prefix.

If more than one pool is created, available memory is divided among the pools. The fraction to assign to each pool is determined during initialization and is static. This is not optimal and we are working on providing a better solution.

## Reuse Across Requests

Blocks containing KV state computed for previous requests are stored in a radix search tree as soon as they are filled. A search is performed when a new request is added, and matched blocks are reused instead of calculated. Blocks that are reused can be shared among multiple requests, so reuse saves memory as well as computations.

Blocks remain reusable until they are evicted from the search tree. Eviction happens when a new (blank) block is needed. The core eviction scheme is prioritized LRU. All blocks are assigned a priority between 0 and 100 (100 being most important). All blocks of the lowest priority must be evicted before any blocks of the next priority can be evicted. If all blocks have the same priority, the least recently used block is evicted.

When a block is evicted from primary memory, its KV state is copied to a block in secondary memory. The secondary memory block remains in the search tree, so the block remains reusable until it is evicted from secondary memory. Eviction from secondary memory happens when a new block in secondary memory is needed to offload a primary block. The eviction scheme is the same for primary and secondary blocks.

One caveat in the current code is that only leaf blocks can be evicted (leaves are blocks with no descendants in the radix tree). This design works well for full attention layers, but not for limited attention layers. This will be fixed in a future version.

### Retention Policy

Blocks are assigned priority in line with the [retention policy](https://nvidia.github.io/TensorRT-LLM/llm-api/reference.html#tensorrt_llm.llmapi.KvCacheRetentionConfig) of the request. Blocks with lower priority scores will be freed preferentially to blocks with higher priority. The retention policy is a list of [TokenRangeRetentionConfig](https://nvidia.github.io/TensorRT-LLM/llm-api/reference.html#tensorrt_llm.llmapi.KvCacheRetentionConfig.TokenRangeRetentionConfig) objects, each specifying priority for a given range of tokens, such as "assign priority X to tokens 10 through 61". You can also assign a duration in milliseconds for this to remain in effect. Priority reverts to the default of 35 after a period of ```duration_ms``` has elapsed from the first time the block was made available for reuse. TokenRangeRetentionConfig only applies to input (prompt) tokens. The property ```decode_retention_priority``` specifies what priority to assign to blocks with generated (decoded) tokens and ```decode_duration_ms``` specifies how long this should remain in effect. Priority reverts to the default after expiration. Any property that expects a duration can be set to None. This indicates that particular part of the retention policy never expires.

Not in use: ```transfer_mode``` is a debug option and should not be used.

See [this example](../examples/kvcacheretentionconfig.md) for an example of how to change block priorities of specific requests by altering their retention policy.

### Speculative Decoding

Reuse across requests is supported by all speculative decoding models. Please see [speculative decoding](speculative-decoding.md) for more details.

## Limited Attention Window Size

TensorRT LLM takes advantage of layers with limited attention window size in order to reduce computations and memory usage. Blocks that leave the attention window are freed and placed on the radix search tree so they can be reused.

## MQA / GQA

TensorRT LLM takes advantage of grouped query attention in order to save memory. KV cache will create blocks with only enough space to store state for the discrete query head groups. For MHA, there is one group per head, for MQA there is a single group for all the heads. GQA strikes a balance between these two.

## Controlling KV Cache Behavior

Many of the features in the KV cache system are optional or have user defined properties that alter how they work. Users can control KV cache features through class [KVCacheConfig](https://nvidia.github.io/TensorRT-LLM/llm-api/reference.html#tensorrt_llm.llmapi.KvCacheConfig). The remainder of this section describes how to change the most important behaviors of the KV cache system.

See [this example](../examples/kvcacheconfig.md) for an example of how to use KvCacheConfig to control KV cache behavior.

### Datatype

Perhaps the most important property is ```dtype``` which specifies what data type is held in KV cache. The default 'auto' specifies that data type should be inferred from model config.

### How Much Memory is Allocated to KV Cache

Property ```free_gpu_memory_fraction``` is a ratio > 0 and < 1 that specifies how much of free GPU memory should be allocated to KV cache. The default is 90% (ratio of 0.9). If ```max_tokens``` is also set, KV cache will determine how much memory is needed to hold ```max_tokens``` and will allocate the lesser of ```max_tokens``` and ```free_gpu_memory_fraction```.

#### Runtime OOM Borrowing (V2)

With KV cache manager V2, if a runtime buffer or attention workspace allocation hits `torch.OutOfMemoryError` during serving, an eligible rank can shrink its GPU KV cache tier in place and raise its PyTorch per-process CUDA memory cap by the released bytes so the allocation retry can succeed:

- **Lasting quota reduction**: The smaller GPU KV quota and raised PyTorch cap are kept for subsequent steps so grown buffers/workspaces are not starved on the next step. Each reduction logs a `WARNING` with the allocation site, the reclaimed bytes, and the new GPU quota against the pre-borrow baseline. Shrinking enforces a floor that keeps room for at least one `max_seq_len` request.
- **Tail-only, non-relocating reclaim**: Borrowing frees only unused tail slots and reusable cached blocks at the end of each pool above the highest live request page, never blocks held by running requests. On a busy server whose pools have active pages near the tail, a borrow can free 0 bytes (logged as a rate-limited `WARNING`) and let the OOM propagate as usual.
- **Priority and host offload**: Reusable blocks in the reclaimed tail are discarded regardless of retention priority (`KvCacheRetentionConfig`) and without offloading to the host tier (unlike normal capacity eviction, which evicts lowest priority first and migrates to host).
- **Eligibility and kill switch**: Borrowing applies only to base `KVCacheManagerV2` (and subclasses that opt in via `supports_oom_gpu_borrow = True`) on independently scheduled ranks (single rank or attention-DP). It is disabled for disaggregated serving, external KV connectors, cross-process KV sharing, sparse KV offload, prototype KV pool rebalance (`enable_kv_pool_rebalance=True`), beam search (`max_beam_width > 1`), draft/estimation managers, sleeping managers, and lockstep TP/PP/CP groups without attention-DP. Set `TLLM_ENABLE_OOM_KV_BORROW=0` (or `off`, `false`, `no`) to disable runtime OOM borrowing and keep fail-fast behavior.

### Enable/Disable Cross Request Reuse

Block reuse across requests is enabled by default, but can be disabled by setting ```enable_block_reuse``` to False.

`scheduler_config.enable_prefix_aware_scheduling` controls only scheduler-side use of prefix-reuse estimates. When it is
`True` (the default), schedulers can use estimated reusable KV tokens to defer duplicate first-chunk context requests and
to reduce token-budget accounting for requests that are expected to reuse cached prefix blocks. When it is `False`,
these scheduler estimates are disabled and reusable-token estimates remain zero, but actual KV block reuse is still
controlled by `kv_cache_config.enable_block_reuse`.

For example, this keeps runtime KV block reuse enabled while disabling prefix-aware scheduler admission and token-budget
credit:

```yaml
kv_cache_config:
  enable_block_reuse: true
scheduler_config:
  enable_prefix_aware_scheduling: false
```

### Selecting the KV Cache Manager

```{warning}
KV cache manager V1 (`use_kv_cache_manager_v2: false`, or `auto` when it resolves to V1) is deprecated as of TensorRT-LLM 1.4 (2026-11) and will be removed after the 3-month migration period. Use KV cache manager V2, the default, for supported features. V2 supports sleep with the restrictions listed in [Sleep and wakeup with V2](#sleep-and-wakeup-with-v2).
```

TensorRT LLM ships two KV cache manager implementations. `use_kv_cache_manager_v2`
selects between them and defaults to `true`, which selects the V2 manager. Set it
to `false` to select the V1 C++ manager for models that support it. Set it to
`auto` to adopt the model's own preference instead; `auto` falls back to the V1
C++ manager for models that do not declare one. With `auto`, disaggregated
serving keeps a V2 preference only with the Python NIXL transceiver
(`transceiver_runtime: PYTHON`, `backend: NIXL`) and otherwise falls back to V1.

Models whose preference selects the V2 manager when the setting is `auto`:

| Model | Reason |
| --- | --- |
| Hybrid Mamba (NemotronH and its multimodal models, Qwen3-Next) | Attention KV and Mamba state pools must be sized together |
| DeepSeek-V4 | Sparse attention attaches auxiliary per-layer buffers |
| GPT-OSS | Sliding window on every other layer (VSWA), so the sliding-window and full-attention pools are sized independently |
| Gemma3 / Gemma4 (text and multimodal) | Alternating sliding-window and full-attention layers (VSWA); same independent pool sizing |
| Llama / Llama4 | Uniform KV pool layout; chunked attention does not partition the pools |

Separately, Gemma4 hybrid attention models are routed to V2 unconditionally:
their layers have different head sizes, which V1's unified pool cannot
represent, so `use_kv_cache_manager_v2` does not apply to them. Sparse attention
algorithms select their KV cache manager per algorithm:

| Algorithm | KV cache manager |
| --- | --- |
| DeepSeek-V4, MiniMax-M3, CSA2 | The algorithm's V2 manager, whatever the setting |
| QSA | The algorithm's V2 hybrid manager; the setting must select V2 |
| DSA | Follows the setting (`DSACacheManagerV2` or `DSACacheManager`) |
| RocketKV | Follows the setting (`RocketKVCacheManagerV2` or `RocketKVCacheManager`) |
| Skip Softmax Attention | The manager a dense model would get |

Skip Softmax Attention changes only the attention kernel and keeps the dense KV
cache layout, so `use_kv_cache_manager_v2` applies to it as to a dense model,
and a Gemma4 hybrid attention model with Skip Softmax still uses V2. With the
default `true`, Skip Softmax therefore runs on V2, and the V2 requirements apply:
disaggregated serving needs the Python transceiver with NIXL (set
`use_kv_cache_manager_v2: false` to keep the C++ transceiver), a KV cache
connector that serves prefixes needs block reuse, and `reorder_policy_config`
has no effect.

For a model whose `layer_types` mixes sliding-window and full-attention layers
and that publishes a single `sliding_window` (GPT-OSS, Gemma3), the V2 manager
derives one attention window per layer from `layer_types` when
`max_attention_window` is not set: sliding layers get `sliding_window`, full
layers get `max_seq_len`, and the two window sizes form two layer groups whose
pools are sized independently. The derived list is logged at startup. Set
`max_attention_window` explicitly to override the derivation; a single entry
restores one full-context pool for every layer. With derived windows,
`pool_ratio` must carry one entry per layer group (two for such a model). If a
configured `pool_ratio` does not match the derived group count, the manager
logs a warning and keeps the single-window default, so existing configurations
continue to run.

The C++ implementation of V2 supports beam search for dense-attention models,
including context-first disaggregated serving with the Python transceiver
(`cache_transceiver_config.transceiver_runtime: PYTHON`, `backend: NIXL`).
Select V2 on both workers and configure their `max_beam_width` for the requested
beam width. The transceiver transfers the shared prompt KV once; the generation
worker expands the beams after the transfer completes. Block reuse remains
supported. The Python implementation selected by
`TLLM_KV_CACHE_MANAGER_V2_BACKEND=python` is separate from the Python transceiver
and does not support beam search. Hybrid Mamba, sparse attention other than
Skip Softmax Attention, KV connectors, and pipelined KV transfer remain
unsupported with V2 beam search. With `max_beam_width > 1`, Skip Softmax decode
runs the dense MMHA kernel on either manager, so only the prefill threshold
applies.

For the native V2 cold-storage representation and codec extension contract, see
[KVCacheManagerV2 Cold-Page Codec Design](../developer-guide/kv-cache-cold-page-codec.md).

### Capacity Scheduling Policy with KV Cache Manager V2

The V2 scheduler runs `MAX_UTILIZATION` unless
`scheduler_config.capacity_scheduler_policy` sets `GUARANTEED_NO_EVICT`
explicitly. The field's declared default is also `GUARANTEED_NO_EVICT`, but the
V2 scheduler has always run that default as `MAX_UTILIZATION`. Honouring it
would move every V2 deployment that never chose the policy to
reservation-based admission, with fewer requests running at once, so an unset
field keeps `MAX_UTILIZATION`.

With `GUARANTEED_NO_EVICT`, a request is admitted only while every admitted
request can still finish on the GPU: its prompt, its output up to
`max_new_tokens`, and speculative padding. Admitted requests are then never
suspended or preempted for pages. A request that does not fit waits. Requests
that arrived after it wait behind it even when they would fit, so that smaller
requests cannot starve it, whatever the `context_scheduling_policy`; requests
that arrived before it are not held back. A request that can never fit fails
alone, and the LLM API raises `RequestError` for it. On arrival the error names
the blocks it needs, for example `KV_CACHE_MANAGER requires 300 KV cache blocks
to complete the request, which exceeds its capacity of 256 blocks
(prompt_len=..., max_new_tokens=..., beam_width=1).` A request that passed
that check but no longer fits once CUDA graph padding caches hold part of the
pool fails at admission with `Request <id> needs 300 KV cache blocks to
complete (...), but at most 256 are idle beside the CUDA graph padding and
attention DP dummy caches; ...`. Admission leaves the GPU headroom above
`kv_cache_config.max_util_for_resume` free. Cache tiers below GPU still take
reusable pages of finished requests. On a disaggregated generation server the
policy supersedes the completion reservation enabled by
`TRTLLM_DISAGG_GEN_COMPLETION_RESERVATION` or the model's opt-in, and logs a
warning when both apply.

The V2 scheduler logs a warning and runs `MAX_UTILIZATION` instead when the
deployment has any of the following:

* `max_beam_width` above 1, or pipeline parallelism.
* Windowed layers, including the windowed pools of mixed-precision KV and some
  sparse attention layouts, or recurrent (Mamba) layers.
* A separate draft KV cache or a cross-attention KV cache.
* `enable_kv_pool_rebalance`.

#### Choosing Between the Policies

`GUARANTEED_NO_EVICT` trades concurrency for predictability. Every admitted
request runs to completion without being suspended or recomputed, but each one
holds room for its full `max_new_tokens`, so fewer requests run at once when
outputs end well before that limit. `MAX_UTILIZATION` admits more requests and
suspends or recomputes some of them when the pool fills.

To compare the two, run both policies on the same request trace and KV cache
budget, with an arrival rate, output caps and early stopping that match
production. First check the startup log for a fallback to `MAX_UTILIZATION`.
Then compare output tokens per second and p95 time to first token, alongside
the decode batch size and the number of paused requests.

### Mixed-Precision KV Cache (Prototype)

The V2 manager can store the full KV history of every full-attention layer in
NVFP4 while keeping the first `mixed_precision_first_n` and the most recent
`mixed_precision_last_n` tokens of each sequence in the regular KV dtype.
Select it through `dtype`:

```yaml
kv_cache_config:
  use_kv_cache_manager_v2: true
  dtype: mixed_nvfp4_bfloat16   # or mixed_nvfp4_fp8, mixed_nvfp4_float16
  mixed_precision_first_n: 256
  mixed_precision_last_n: 256
  pool_ratio: [0.75, 0.25]      # optional, see below
```

The first part of the dtype names the history storage (NVFP4 values with one
FP8 scale per 16 elements); the second part is the dtype attention computes
in and the first/last tokens are stored in. Like `dtype: fp8`, it overrides the
checkpoint's KV quantization: `fp8` selects FP8 KV, `float16` and `bfloat16`
select the unquantized model dtype. The first/last tokens are kept in
whole cache pages, and at least one of `mixed_precision_first_n` and
`mixed_precision_last_n` must be positive.

Each mixed-precision layer keeps two pools: the mixed-precision low pool holds
the NVFP4 history and the mixed-precision high pool holds the first/last tokens.
The mixed-precision high pools form one extra layer group after the model's own,
so a `pool_ratio` must carry one more entry than the model has layer groups, with
the mixed-precision high group last; leave it unset to size all groups automatically. Sliding-window
layers and layers whose KV is shared with another layer stay native.

Before a mixed-precision layer runs, the attention metadata gathers the two
pools into a staging copy in the attention dtype and writes the new tokens
back afterwards, so attention kernels are unchanged. The staging copy is
allocated once per rank from the attention buffer pool and sized as
`max_num_sequences x ceil(max_seq_len / page) x largest local layer page`,
with KV heads already sharded across tensor-parallel ranks; its size is
logged at startup and the KV budget profiling run accounts for it. Each
forward converts up to the longest sequence in the batch for every
mixed-precision layer (the full span inside CUDA graphs), which is the
feature's per-step cost.

With block reuse, the high-precision copy of a cached prefix's last N tokens
can be evicted while its NVFP4 history is still cached. `mixed_precision_reuse`
sets what reuse does then. `default` reuses the prefix down to its last block
boundary and reads those tokens from the NVFP4 history, at NVFP4 precision,
until they leave the window. `recompute` reuses the prefix up to before them and
recomputes them in high precision. `strict` stops reuse where the high-precision
copy is complete; it is the only mode without first-N tokens. In disaggregated
serving, a context server recomputes them in `default` mode too, since it sends
them to the generation server as high-precision KV. The cold-page first/last-N window of
[cold-page quantization](kv-cache-compression.md) reads them from its history
pages, at the runtime KV type.

The prototype requires `use_kv_cache_manager_v2: true` with the TRTLLM or
FlashInfer attention backend. It supports the standard V2 manager (dense
models), the hybrid Mamba manager (Qwen3.5, Kimi-K3) and the sparse MLA
backends (DSA, DeepSeek-V4), and the speculative decoding modes below. Beam
search, cold-page compression, KV connectors and context parallelism are not
supported.

| Speculative decoding | Status | KV cache of the drafter layers |
|---|---|---|
| MTP (one-model) | Supported | Mixed-precision high and low pools, like the model's own layers |
| EAGLE3 (one-model) and other drafters with their own architecture | Supported | Plain cache: the mixed-precision high dtype on dense backends, NVFP4 (the mixed-precision low dtype) on DSA and DeepSeek-V4 |
| Dynamic-tree drafting | Not supported | Rejected at startup |

### SWA Endpoint Retention

To prefer cached sliding-window attention (SWA) blocks near a prompt's endpoint
under cache pressure, opt in with the prototype
`kv_cache_config.block_reuse_config.swa_endpoint_rewind_tokens` option:

```yaml
kv_cache_config:
  enable_block_reuse: true
  use_kv_cache_manager_v2: true
  block_reuse_config:
    policy: all_reusable
    swa_endpoint_rewind_tokens: 1024
```

For newly created pages, positive values assign priority `70` to sink blocks
and SWA blocks overlapping the final `window_size + swa_endpoint_rewind_tokens`
tokens of the reusable prompt prefix, excluding the final prompt token that is
recomputed. Other SWA pages receive priority `0`; full-attention and other
life cycles retain the default priority `35`. Blocks remain reusable until
evicted. Within each eviction pool, lower priorities are evicted first, with
LRU ordering among pages of equal priority.

The endpoint is fixed for each request. Existing reused pages retain their
assigned priorities: advancing the conversation does not automatically promote
or demote them, and decoding does not advance the callback's endpoint.
This preference does not guarantee residency or change attention windows or
prefix matching. It excludes dummy and draft requests. The default, `0`, disables
the entire endpoint-priority callback, including its preference for the final window.
This option requires V2, block reuse, and the `all_reusable` policy.

### Branch Snapshots

Sliding-window attention (SWA) layers can reuse a cached prefix only up to a
point where V2 kept the SWA window. The `per_request` and `per_conversation`
policies keep this window only at the prompt end. SWA scratch reuse keeps it
only at each context chunk end. So when a request shares a prefix with an
earlier request and then diverges, it cannot reuse up to the fork. The prototype
`kv_cache_config.block_reuse_config.enable_branch_snapshot` option makes V2 also
keep the SWA window at the fork:

```yaml
kv_cache_config:
  enable_block_reuse: true
  use_kv_cache_manager_v2: true
  block_reuse_config:
    policy: per_conversation
    enable_branch_snapshot: true
```

The fork is aligned down to a block boundary and becomes a context chunk
boundary, so the executor uses the `FORCE_CHUNK` chunking policy. The option
requires V2 and block reuse. It has no effect on models without SWA layers or on
SWA layers with joint target/draft KV cache reuse.

### Mamba Snapshot Boundaries

Hybrid Mamba models must retain the recurrent Mamba state together with the
attention KV prefix. Snapshot policy is grouped under
`kv_cache_config.mamba_state_config`. `periodic_snapshot_interval` controls
periodic boundaries. They are disabled by default; set the interval to a
positive value to enable them. The deprecated
`kv_cache_config.mamba_state_cache_interval` alias remains accepted for
compatibility and is copied to the nested field during validation. New code and
configuration files should use the nested field. The prototype
`additional_snapshot_offsets_from_start` and
`additional_snapshot_offsets_from_end` options add fixed boundaries. Start
offsets count tokens from the beginning of the prompt. End offsets count
backward from the prompt end, and an end offset of `0` selects the final
prompt boundary. The `per_conversation` block reuse policy disables periodic
Mamba snapshots, so configure one or more explicit stable boundaries (usually
an end offset of `0`) when using it with a hybrid Mamba model. For example:

```yaml
kv_cache_config:
  enable_block_reuse: true
  use_kv_cache_manager_v2: true
  avg_seq_len: 2048
  block_reuse_config:
    policy: per_conversation
    max_num_turns: 2
  mamba_state_config:
    periodic_snapshot_interval: 0
    additional_snapshot_offsets_from_start: [128]
    additional_snapshot_offsets_from_end: [0, 32]
```

This retains snapshots after the first 128 tokens, at the end of the prompt,
and before the final 32 prompt tokens. Positions outside a particular prompt
are ignored. Set `avg_seq_len` to the workload's average total sequence length
so V2 can size the attention KV and Mamba state pools in the right proportion.
`pool_ratio` contains one positive, normalized cache-tier quota weight per
layer group in layer-group ID order.
If neither `avg_seq_len` nor an explicit `pool_ratio` is configured, hybrid
Mamba models warn and fall back to half of `max_seq_len`, which can produce a
suboptimal pool split. Exact explicit boundaries currently require
`MambaHybridCacheManagerV2` and `max_beam_width=1`. Hybrid
Mamba models select V2 by default (see
[Selecting the KV Cache Manager](#selecting-the-kv-cache-manager)); set
`use_kv_cache_manager_v2` to `false` to select the V1 C++
compatibility manager. In disaggregated serving, V2 Mamba requires the Python
NIXL transceiver (`transceiver_runtime: PYTHON`); V1 routes support periodic
snapshots only.

For hybrid Mamba models, `block_reuse_config.enable_branch_snapshot` also
snapshots the recurrent state at the fork. The deprecated
`mamba_state_config.enable_branch_snapshot` alias turns on the same option.

### KV Cache Salting for Secure Reuse

KV cache salting provides a security mechanism to control which requests can reuse cached KV states. When a `cache_salt` parameter is provided with a request, the KV cache system will only allow reuse of cached blocks given the same cache salt value. This prevents potential security issues such as prompt theft attacks, where malicious users might try to infer information from cached states of other users' requests.

To use cache salting, specify the `cache_salt` parameter as a string when creating requests. Only requests with matching cache salt values can share cached KV blocks. The salt value can be a user ID, tenant ID, or hash string. V2 uses the complete UTF-8 string in its reuse scope; an empty string is distinct from an omitted salt.

V2 stored events report the scope's string in `cache_salt`. For ordinary requests this is the supplied value. CSA2 with encoder replay enabled adds its encoder-replay namespace to the scope, so its events report that effective namespace. The integer salt conversion used by `v1_block_key` events is confined to event hashing and matches the router; it does not affect V2 reuse identity.

This isolation is enforced entirely by the block-key hash: the salt is mixed into the hashed input and prefix matching is decided by digest equality alone (blocks are not re-compared token-by-token). The block-key hash is therefore required to be a cryptographic hash with strong collision resistance and a 256-bit digest (SHA-256 provides ~128-bit collision resistance, which is ample here); substituting a non-cryptographic hash would allow crafted collisions to bypass salt isolation and must not be done.

### Multimodal UUID Support for Cache Identification

The KV cache and encoder cache use the same identity for each media item. When the server loads an encoded video, the identity uses the digest of the video bytes (`raw_bytes_hash`) and the sampling metadata, so re-encoding the video changes it. An image that TensorRT LLM decodes for an HTTP chat or Responses request or for an OpenEngine request, or that the Python API decodes from bytes, a URL or a file, is identified the same way, by the digest of its encoded bytes and its decoded format, so re-encoding the image changes it. An image returned by `load_image`, `async_load_image` or a Python prompt builder is an object that the caller can edit, so it is identified by its decoded pixels, and the same file has another identity there. The SMG gRPC service and the `image_url` input of the Triton `llmapi` backend also identify an image by its decoded pixels. Sending the same file by path or inline with the same decoder and processor settings produces the same identity.

With item hashing enabled, HTTP chat, Responses and OpenEngine requests identify encoded audio by its received bytes. The Python API does the same for audio it decodes from bytes, a URL or a file. The decoded sample type does not affect this identity. The same sound encoded as WAV and FLAC gives two different items.

When you submit an extracted audio track separately, its hash uses the samples and sample rate. The combined video hash also includes the attached samples and sample rate. The public helpers `load_audio`, `async_load_audio` and Python prompt builders return editable samples. These use the caller-supplied sample rule below.

For decoded media supplied by the caller, preprocessing hashes the image, audio samples or video frames at submission. A `VideoData` that carries `raw_bytes_hash`, such as one returned by `load_video` or the Python prompt builders, is hashed by that digest and its sampling metadata instead of its frames, so editing its frames does not change the item digest. Editing image pixels, or the frames of a video without `raw_bytes_hash`, changes the digest.

For aggregated and prefill requests with item digests, admission checks the handoff values and token runs. It rejects conflicting values and runs that are out of order or extend past the prompt. These checks apply with `kv_cache_config.enable_block_reuse` on or off. Admission compares token runs with the embedding mask only when the media payload includes that mask. A generation-only request uses its own media, attached embeddings or prepared item hashes. Prompt token IDs alone supply no media identity.

You can optionally supply a UUID string for each item through `multi_modal_uuids`. Both caches compute the item digest from its content, its processing settings and any UUID you supply. For attached embeddings, the content includes the tensor bytes and item metadata such as an image grid. If the processing settings cannot be serialized, the item gets a random digest and shares no cache entries.

**Usage Example:**

```python
from tensorrt_llm.inputs import TextPrompt

# Provide custom UUIDs for your images
prompt = TextPrompt(
    prompt="Describe these images.",
    multi_modal_data={"image": [image1, image2]},
    multi_modal_uuids={"image": ["image-uuid-001", "image-uuid-002"]}
)
```

**Key Features:**

- Changing the content or processing settings produces a different item digest even when the UUID stays the same.
- **User Isolation**: Same content with different UUIDs produces different cache entries, enabling per-user or per-session cache isolation.
- A `cache_salt` scopes multimodal encoder cache entries as well as KV blocks.
- **Stable Event Identifiers**: `get_kv_cache_events()` returns the original UUID in V1's `hash` field. V2 returns the item digest in `hash`. A worker that received the caller's UUID also includes it in `uuid`.
- Use `None` for an individual item or omit `multi_modal_uuids` altogether to key those items by content and processing settings alone.
- **Cross-Modality Support**: Different modalities (images, videos) can each have their own UUIDs.

**UUID Format:**

- Can be any string (e.g., "image-123", "user-session-img-a", database keys)
- The worker processing the original media preserves its UUID strings for KV cache events

V2 derives `mm_keys` directly from the cached token sequence. Each entry identifies a continuous multimodal segment within that block: `hash` is the item's digest, optional `uuid` is the externally supplied identity, and `start_offset` is the segment's first token offset within the item. An item spanning multiple blocks retains the same digest and UUID with increasing offsets. Text may separate segments of the same item. Items are processed in prompt order; one item cannot resume after another item has started. The item digest is distinct from `block_hash`, which also depends on the preceding token sequence. Clients that require the externally supplied identity must read `uuid`; truncating or otherwise deriving an identity from `hash` does not recover the UUID.

For multimodal blocks, the optional `BlockStored.trtllm_image_routing` extension
provides the routing format version and token-ID offset. The extension can accompany
video and audio keys as well as image keys; the OpenEngine capability flag advertises
only the currently validated image-routing support. See the
[OpenEngine image routing contract](source:tensorrt_llm/grpc/openengine/README.md#image-routing-metadata)
for capability requirements and consumer handling.


### DeepSeek v4.1 SWA Cache Dtype

DeepSeek v4.1 CSA2 selects persistent sliding-window attention (SWA) storage from
`KvCacheConfig.dtype`. With explicit `fp8`, each 512-dimensional SWA row contains
512 E4M3 bytes at one process-wide power-of-two scale (unit by default;
`TRTLLM_CSA2_SWA_FP8_AMAX` sets it) and no scale footer. With
`fp8_ds_mla`, SWA retains the MXFP8 layout: 512 E4M3 payload bytes and 16 UE8M0
scale bytes (one per 32 channels). Omitted / `auto` and `bfloat16` retain that
legacy 528-byte SWA layout. The dtype also selects the default attention provider;
see [DeepSeek-V4.1 CSA2](sparse-attention.md#deepseek-v41-csa2).

This choice does not change the NVFP4 MAIN cache or INDEX layout. Attention
compute/staging precision and MXFP8 projection quantization are independent of
the persistent SWA encoding. Disaggregated context and generation instances must
use matching SWA layouts; transfers do not convert between them, and a peer whose
layout differs is rejected when it registers. With `fp8`, they must also share the
storage scale: a peer with another `TRTLLM_CSA2_SWA_FP8_AMAX` exponent is rejected too.

### Enable Offloading to Host Memory

Before a block is evicted from GPU memory, it can optionally be offloaded to host (CPU) memory. The block remains reusable until it is evicted from host memory. When an offloaded block is reused, it is first copied back into GPU memory. Offloading is controlled with property ```host_cache_size``` which specifies how much host memory (in bytes) should be allocated for offloading. The default is 0.

When offloading is enabled, `KvCacheConfig.cold_tier_offload_min_priority` controls which unreferenced blocks can be offloaded. Blocks below the threshold are discarded from GPU memory; blocks at or above it can move to a cold tier. The default threshold is 30. The old name, `secondary_offload_min_priority`, remains accepted as a deprecated alias.

With the V2 KV cache manager, `host_cache_bind_to_gpu_numa_node: true` (prototype) allocates the host tier only on the GPU's host NUMA node, reclaiming page cache there instead of spilling to another node. When the binding cannot be honored, startup fails instead of falling back, for example when a GPU reports no host NUMA node or a node cannot hold the host tiers of all the ranks bound to it.

The V2 KV cache manager also automatically enables internal block-granular deferred decode resize on eligible GPU-only configurations (`KVCacheManagerV2` and opted-in subclasses such as `CSA2CacheManager`, non-draft, `max_beam_width == 1`, `tokens_per_block > 1`, `enable_block_reuse: false`, no cache tier below GPU, `enable_kv_pool_rebalance: false`, `enable_swa_scratch_reuse: false`, and without KV sharing, helix CP, connectors, sparse offload, history-managing KV compression, or fresh-page fill), rounding decode capacity growth to block boundaries and deferring per-step history synchronization until the next block growth or exact per-lifecycle SWA stale-block boundary.

In addition, V2 provides opt-in (default-off, prototype) `KvCacheConfig` options for remote donation selection and disaggregated admission preallocation:

- `remote_cache_config.donor.ranks` (default `None`, prototype): restricts remote KV cache donation to the listed per-server MPI ranks (`mapping.rank`), skips donation on unlisted ranks, and adjusts automatic host-tier sizing to subtract only donating co-located ranks. When using `remote_cache_config.level.expected.num_donors`, set it to the count of donating ranks across all servers so capacity rendezvous does not wait on skipped ranks.
- `disagg_gen_prealloc_tokens` (default `0`, prototype): preallocates extra tokens on disaggregated generation admission, consumes that credit across early decode steps (returning speculative `rewind_len` back to credit rather than shrinking preallocated blocks), falls back to the base target under tight GPU memory, and reclaims unused preallocated blocks on demand if another active or resuming request needs GPU pages or resume headroom. It is ignored with a one-time warning on generation workers when `enable_block_reuse: true` (the default), `pipeline_parallel_size > 1`, draft managers, helix CP, sparse KV offload, SWA scratch reuse, history-managing KV cache compression such as TriAttention, or a custom `prepare_disagg_gen_init` admission gate such as Kimi K3.1's decode headroom gate is active.

Here is an [example](../../../examples/llm-api/llm_kv_cache_offloading.py) to show how to enable host offloading.

### Offloading to Disk (KV Cache Manager V2)

KV cache manager V2 can add a disk tier below host memory. Blocks evicted from host memory are written to
files in `disk_cache_path` and stay reusable until they are evicted from disk; reusing one copies it back
through host memory. The disk tier is enabled with `disk_cache_size` (bytes, per rank) and
`disk_cache_path`, and requires `use_kv_cache_manager_v2: true`. A disk tier without a host tier is
allowed, but the options below that involve the host tier then have no effect.
`disk_prefetch_num_reqs` starts copying the disk-resident prefix blocks of that many queued context
requests to host memory ahead of time (0 disables it; it requires block reuse).

Four prototype options reduce the cost of disk I/O. The first three are off by default:

| Option | Effect |
|---|---|
| `disk_io_threads` | Runs disk reads and writes on this many worker threads instead of in a CUDA host callback, so several transfers proceed at once and a restore does not wait behind an eviction write. Reads are served first, then eviction writes, then background (write-through) writes; a write that has waited too long is served ahead of that order. Range 0-256. |
| `disk_keep_copy_after_restore` | When a block is restored from disk, its disk copy is kept. If the block is evicted to disk again, it takes that copy back instead of being written again. |
| `disk_write_through` | When a block is evicted from GPU to host memory, it is also copied to disk in the background, so its later host-to-disk eviction writes nothing. These copies use free disk space only: on a full disk the copy is skipped and the block is written when it is evicted, as without this option. If the block is evicted to disk while its copy is still being written, the eviction takes the copy and waits for that write, which then runs ahead of other background writes, instead of writing the block again. Requires `disk_io_threads` > 0 and a host tier (`host_cache_size` > 0); without a host tier it is turned off with a warning. |
| `disk_protected_copy_fraction` | Share of the disk tier, 0.0-1.0 (default 1.0), that the copies kept by the two options above may hold ahead of blocks whose only copy is on disk. See below. |

`disk_keep_copy_after_restore` and `disk_write_through` are independent; either can be used alone. They act
only on blocks that are fully computed and reusable, so they have no effect when block reuse is disabled.
A disk copy kept by either option is a duplicate of a block that lives in a hotter tier. It saves a disk
write, but it takes disk space that could hold a block whose only copy is on disk, so the two compete
when the disk tier is full. `disk_protected_copy_fraction` sets the balance:

- Copies within the share (`disk_protected_copy_fraction` x the disk tier's blocks) come first. When the
  disk tier is full, it drops the least recently used blocks whose only copy is on disk, and releases
  these copies (oldest first) only when that is not enough.
- Copies beyond the share are released first, before any of those blocks, and write-through makes no
  copy beyond it.

The default of 1.0 protects every copy, which saves the most writes and suits deployments limited by disk
write bandwidth. A lower value keeps more distinct blocks on disk, which suits deployments whose reuse is
limited by disk capacity. 0.0 keeps copies only while there is free disk space.

Disk-tier storage statistics report the copies apart from evictable blocks (`retained_copies`, and
`secondaryRetainedCopyNumBlocks` in the per-iteration KV cache statistics), and count them as available,
since the tier releases them when it needs the room.

The worker pool is shared by the whole process: the first KV cache manager that sets a nonzero
`disk_io_threads` starts it, and later values, including 0, do not change it (a warning is logged when a
value is ignored).

Setting any of these options to a non-default value without `disk_cache_size` > 0, or with KV cache manager
V1, is rejected, and `disk_write_through` without `disk_io_threads` > 0 is rejected.

```yaml
kv_cache_config:
  use_kv_cache_manager_v2: true
  enable_block_reuse: true
  host_cache_size: 171798691840   # 160 GiB
  disk_cache_size: 1099511627776  # 1 TiB
  disk_cache_path: /raid/kv_cache
  disk_io_threads: 16
  disk_keep_copy_after_restore: true
  disk_write_through: true
```

KV cache compression can reduce the storage and transfer cost of offloaded
Pages, or reduce the amount of KV retained by an algorithm. Compression is
configured separately from `KvCacheConfig`; see
[KV Cache Compression](kv-cache-compression.md) for the available methods and
their activation points.

### Remote Cache Level in Donated Host Memory (Prototype)

KV cache manager V2 can add a cache level below the host tier whose pages live in
host memory that other ranks of the same job donate. In disaggregated serving,
generation ranks typically donate host memory they do not use, and context ranks
use it to keep more reusable prefixes. `kv_cache_config.remote_cache_config`
configures it; it requires `use_kv_cache_manager_v2: true`.

Each rank takes one or both of two roles:

- **Donor** (`donor`): at startup, before the KV cache estimation, the rank
  allocates and registers `donor.size` bytes of host memory in whole 1 GiB
  chunks (a remainder below one chunk is not donated; the rank logs the size it
  donates) and publishes it in the rendezvous directory. The memory stays donated
  for the lifetime of the process. The donor does no work after publishing; the
  claiming ranks move pages themselves.
- **Claimant** (`level`): the rank gets a remote cache level of `level.size`
  bytes, and claims whole chunks of the donors' memory for it.

For example, with eight generation ranks that donate 100 GiB each:

```yaml
kv_cache_config:
  use_kv_cache_manager_v2: true
  remote_cache_config:
    directory: /shared/kv_rendezvous/${SLURM_JOB_ID}
    donor:
      size: 107374182400
```

and four context ranks with a 96 GiB remote level each below their host tier:

```yaml
kv_cache_config:
  use_kv_cache_manager_v2: true
  host_cache_size: 137438953472
  remote_cache_config:
    directory: /shared/kv_rendezvous/${SLURM_JOB_ID}
    level:
      size: 103079215104
      expected:
        num_donors: 8                     # donating ranks the job starts
        claim_size: 412316860416          # level.size summed over all claimants
```

`transport` selects how pages move (below); it defaults to `{kind: nixl}`. The
Slurm launcher in `examples/disaggregated/slurm/benchmark` fills in `directory`
(when unset) and `level.expected` from the job's layout.

**Rendezvous directory.** `directory` must be on a file system that every rank of
the job sees; environment variables in it are expanded, and one that is not set
is an error (every run without it would share one directory). Use a new
directory for each job. Donor files hold NIXL memory registration keys or fabric
handles, so the directory and its missing parents are created with mode 0700,
every file in it is 0600, and a rank refuses a directory that another user owns,
that group or others can write, or that is a symlink (also when the path ends in
`/`). When it claims, a claimant opens the directory once, checks it, and reads
every donor file through that handle, only from files the job's user owns. The
capacity check that runs before the claim (with `level.expected.num_donors` set)
does not: it checks the directory by path, then lists it and reads the donor
`.meta` and `.failed` files by path every 2 s, with no owner, file-type or size
check, so a non-regular file planted in the directory (for example a FIFO) can
block it. Put the directory where only users you trust can rename or replace it
or write into it: a user who can write one of its parent directories can move it
aside before a rank opens it.

**Transport.** `transport: {kind: nixl}` (the default) moves pages with one-sided
NIXL RDMA; its `ucx_devices` selects the UCX devices of the agents.
`transport: {kind: fabric}` donates CUDA fabric memory, which claimants in the
same multi-node NVLink domain copy over NVLink. A fabric donation fills the GPU's
host NUMA node first, then the other nodes, keeping `donor_reserve_size` bytes
free on each node, and is published short when it does not fit; with
`compact_host_memory: true` a node that refuses a chunk first gets
reclaim-and-compact passes (one donor per node at a time), otherwise that is left
to the job prolog. Every rank that shares a directory must use the same
transport.

With the default lossless codec, TensorRT LLM copies KV pages directly between
the GPU or host tier and mapped fabric memory. TensorRT LLM batches independent
copies on the migration stream. It submits individual copies on legacy streams
or if CUDA reports an unsupported operation or an invalid batch.

Custom codecs use a pinned host staging buffer for encoding and decoding.
Transfers between different fabric clients use this buffer to isolate read and
write failures. The `staging_buffer_size` setting applies only when the manager
allocates a staging buffer.

NIXL transfers also use the staging buffer. In synchronous mode, the scheduling
thread waits for each NIXL batch for up to `transfer_timeout_s`.
This wait adds to the eviction time under host memory pressure.

**Sizing.** The donors' published memory must cover the claims. A claimant splits
`level.size` across layer groups (by the hot tier's split, or `level.pool_ratio`)
and rounds each up to whole chunks, so it can claim slightly more than
`level.size`.
Donated memory is host memory in addition to `host_cache_size`; include it in the
host-memory budget of every donating node. Donors publish while their own servers
start, so a claimant waits for them: up to `level.donor_wait_timeout_s` (default
900 seconds) for each chunk claim. With `level.expected`, it first waits, within
the same bound, until
those donors have reported, and fails at once when they cannot cover the job's
claims instead of after a claim wait.

**Disk tier and pool rebalance.** The remote level takes the disk level's place:
`level` cannot be combined with `disk_cache_size`. It cannot be combined with
`enable_kv_pool_rebalance` either.

**Failure behavior.**

- At startup, a donor that cannot start publishes a failure marker that claimants
  count as reported. A claimant that cannot claim its chunks fails KV cache
  manager construction, so its server does not start; with `level.expected`, the
  error names the failed and short donors.
- At runtime, a NIXL transfer that fails or exceeds `transfer_timeout_s` (default
  30 seconds), for example because its donor died, retires the remote level for
  the rest of the process. Its pages leave the reuse tree, nothing more is written
  to it, and the tiers above it keep serving. A NIXL request that NIXL reports as
  failed is taken to have ended its access to the staging buffer, which is then
  reused; one still in progress at the timeout keeps its staging out of use.
- Donors send no heartbeat: a claimant treats a donor as live while its `.ready`
  file exists, and notices that the donor went away only at its next transfer to
  or from that donor's chunks. Every exit of a donor process takes its donated
  memory with it. A graceful shutdown or scale-down withdraws its files and
  deregisters the memory; a process killed by `SIGKILL` or `MPI_Abort` (such as a
  lock-step rank stopped as described below) leaves its files in place. With NIXL,
  the claimants' next transfer to the exited donor's chunks fails and retires
  their level, and a claimant that starts later can still claim chunks from a
  killed donor's leftover files and fails at its first transfer to them. With
  `kind: fabric`, a claimant passes over a donor whose chunks it cannot
  import, and what a copy from an already mapped chunk of an exited donor does is
  up to the CUDA driver.
- A request whose KV cache pages were on a retired level does not fail if its
  pages can be recomputed. If it has not computed anything yet (including a
  disaggregated generation request being admitted), it is matched against the
  cache again. If it has started, it computes its context again when the
  executor supports recompute pause; otherwise it fails with an error.
- This per-request recovery applies where each rank schedules its own requests:
  a single rank, or attention data parallelism. Ranks that schedule the same
  requests in lock step (tensor parallelism without attention data parallelism,
  context parallelism, pipeline parallelism) cannot recover a failure only some
  of them saw: a rank whose remote level retires stops its executor with
  `RemoteMemError`, whether or not a request lost pages, and the server fails.
  A donor process that exits or restarts therefore stops every lock-step
  claimant holding chunks from it, and, where those ranks donate too, their own
  lock-step claimants in turn; claimants with per-request recovery keep serving
  from the tiers above. Share a rendezvous directory only among workers that start
  and stop together (no independent restarts or scale-down of donating workers),
  or give the claimants a single-rank or attention-data-parallel layout.
- A transfer that never completes keeps its staging buffers and chunk claims
  until the process exits.

### Sleep and Wakeup with V2

`SleepConfig` retains the selected V2 manager; it does not automatically fall back
to V1. Unsupported KV sleep configurations fail explicitly. See
[V2 compatibility](sleep-wakeup.md#v2-compatibility) and the
[Ray failure contract](sleep-wakeup.md#python-api) before enabling KV release.

V2 `CPU` or `PINNED` preservation requires a nonzero HOST or DISK cache tier below
all GPU cache levels. A configuration with no such tier is rejected before memory
dispatch; use KV `NONE`/`MEMSET` to discard contents instead. Configuring a cold
tier does not reserve capacity or replace the native post-drain capacity check.

Sleep places held GPU pages before reusable pages, using the same capacity plan
as native preflight. It protects existing held cold pages while reusable pages
compete for the remaining HOST/DISK capacity. Normal inference eviction is unchanged.
To back up the full GPU cache in HOST, give the host tier a quota at least as large as the combined GPU cache quota
for each KV manager on each rank, including draft managers, by setting
`kv_cache_config.host_cache_size`; speculative decoding splits this budget between
the target and draft managers. Automatic host sizing uses the minimum across ranks
and may choose a smaller quota because of available host memory or pinned-memory
limits. A smaller host tier logs a warning before release: reusable pages may then
be dropped, and the release fails if live pages of retained internal requests do
not fit in the configured tiers. Weights-only release and KV `NONE`/`MEMSET`
release do not use this native host-tier backup capacity; ordinary host-tier sizing and
sparse-attention requirements still apply.

The `kv_cache` entry in `sleep_config.restore_modes` controls the native KV pool
policy. Torch buffers have a separate backup policy, described below the table.

| Mode | Sleep | Wakeup |
| --- | --- | --- |
| `CPU`, `PINNED` | Suspend internal requests and evict GPU pages through the configured host and optional disk tiers. Reusable pages may be dropped under capacity pressure. | Restore GPU pool capacity and resume internal requests. Reusable pages return to GPU on demand. |
| `NONE` | Discard KV contents and reusable prefixes and release GPU and HOST pool backing. Torch buffers still use host backup, as described below. | Restore pool capacities and initialize fresh backing before the executor recreates its internal caches. User KV is not restored. |
| `MEMSET` | Discard KV contents and reusable prefixes as for `NONE`. | Zero the restored GPU pools and materialized host pages before the executor recreates its internal caches. |

Torch GPU buffers allocated during V2 manager construction are separate from the
native KV pools. These buffers include metadata and scratch storage, such as Mamba
in-forward staging rows when enabled. With `NONE` or `MEMSET`, these buffers use
`CPU` preservation instead: sleep copies their contents to host memory, and wakeup
restores them at the same GPU virtual addresses. With `CPU` or `PINNED`, they retain
the selected runtime restore mode. These host backups are additional to the
`kv_cache_config.host_cache_size` quota and add copy cost on each sleep/wake cycle.
Thus, discarding native KV contents does not eliminate all host backup or copy costs.

V2 uses its existing pinned host tier for both `CPU` and `PINNED`; these modes
provide the same KV-cache policy and do not promise to retain every reusable
prefix. Other memory tags retain their runtime restore-mode behavior. Live pages
held by native callers cannot be dropped; an inability to place those pages in
the configured tiers fails the sleep operation. In preservation modes, capacity
preflight excludes GPU pages held only by the executor padding and diagnostic
guard caches scheduled for retirement. It also counts HOST or DISK slots freed
by those caches as available. Pages with any other holder still count.

Fresh GPU backing is zeroed in every V2 mode before preserved pages are restored.
This prevents masked attention tails and internal replay counters from reading
uninitialized data. Other memory tags keep their selected restore-mode behavior.

Sleep drains user requests and retires GPU readers before changing memory.
The executor releases its padding and diagnostic guard caches before native pool
release. Wakeup, or recovery from a failed release, recreates these caches through
normal initialization before acknowledging completion. Required padding variants
and guard reservations must all succeed; reconstruction failure keeps admission
closed. Cache identities need not survive, but captured graphs and their stable
storage interfaces must. Slot IDs may change; CUDA graphs consume the
updated indices through stable metadata buffers. GPU pool virtual addresses
remain reserved throughout sleep. Both hot and cold GPU pools release their
physical backing and recover their capacities on wakeup. Encoded cold pages retain
their representation when moved from GPU to host. Discard modes also release HOST
pool backing without migrating its contents to disk; independent disk staging
buffers are retained. HOST virtual addresses remain reserved, and HOST backing
is restored before cache pages.

The current native implementation can retain `Batch` rows, sparse arena leases,
and graph-visible addresses. Object retention is an internal implementation
detail, not a sleep/wake compatibility guarantee. Preserving sleep also saves
the bounded sparse GPU arena to temporary host memory, including units not yet
written back to host pages. This memory is
additional to the configured cold host-tier quota and is freed after wakeup.
Discard sleep resets arena residency instead. Wakeup restores pool and arena
backing, resumes members, and republishes their indices before execution.
Batch mutation and sparse fetch are not permitted while memory is released.

V2 KV sleep is rejected with a cache transceiver or a KV-moving
connector because sleep/wake does not rebuild their memory registrations. This
connector restriction also applies to host-staged transfers until connector
sleep/wake compatibility is qualified. Capacity-only connectors move no KV and
do not prevent sleep. These restrictions do not affect weights-only release.
An attached KV cache lender also prevents KV sleep because its retained leases,
staging copies, and backend access have no sleep/wake lifecycle.
MiniMax-M3 rejects KV sleep with sparse KV offload or optional index-V buffers.
The index-V buffers are indexed by KV slot outside the native pools and are not
remapped when restored pages change slots. Fused KDA MTP replay on Kimi K3 and
GLM5-Next also rejects KV sleep; this restriction does not apply to ordinary
KDA replay. These configurations can still release weights without releasing KV.
Mixed V1/V2 target and draft managers reject KV sleep before draining, but allow
weights-only release. Mixed-precision KV with `SleepConfig` remains unsupported
until its pool restoration is qualified.

### Partial Reuse

Partial reuse of a block can happen when some but not all tokens are matched. It is enabled by default. Set `enable_partial_reuse=False` to stop matching part of a cached block.

KV cache manager V2 (the default; see [Selecting the KV Cache Manager](#selecting-the-kv-cache-manager)) ignores `copy_on_partial_reuse`. Before extending a reused partial tail page, V2 copies it into a new page owned by the request, even for an unreferenced leaf that V1 could reuse directly. The cached page stays in the reuse tree, so multiple requests can partially reuse it.

With one-model speculative decoding, V2's draft-lookahead backoff can still shorten a block-aligned reuse match (by `max_draft_len` for vanilla MTP, or one token for the EAGLE3 and MTP-Eagle one-model modes), leaving a partial tail page that is copied even when `enable_partial_reuse=False`.

KV cache manager V1 can reuse an unreferenced leaf directly, even with `copy_on_partial_reuse=True`. When direct reuse is not possible, enabling this property allows a new block to be allocated and the matched tokens to be copied into it. With `copy_on_partial_reuse=False`, partial matching is restricted to unreferenced leaves. If two requests in one batch partially match the same unreferenced leaf, V1 copies the matched tokens for the earlier request even with `copy_on_partial_reuse=False`.

### Attention Window Size

Property ```max_attention_window``` specifies the maximum attention window size for each layer in the model as a list of integer values. If the length of this list is less than number of layers, the list is repeated as many times as necessary. For instance, if the model has only full attention layers and maximum sequence length is 4096, you can specify this as ```max_attention_window = [4096]```. If the first layer is full attention, the second layer is limited attention with window size 256 and then this repeats for the remaining layers, you specify this as ```max_attention_window = [4096,256]```. This means first layer is full attention, second layer is limited attention, third layer is full attention, fourth layer is limited attention and so on.

In the PyTorch backend, Phi-3 checkpoints with a 4k context use a 2047-token sliding window in every layer. A larger `max_attention_window` does not widen the model's window. The executor rejects a value below `min(2047, max_seq_len)` in any layer at startup.

### Generation Recompute-Pause Waiting (V2)

When a generation request cannot allocate KV pages, `KVCacheV2Scheduler` first
tries ordinary suspension where it can reclaim GPU pages. If that is not enough
and another generation request has already been scheduled in the same pass, the
blocked request can wait for pages rather than discard a started victim's KV and
re-prefill it. Earlier in-flight pipeline micro-batches do not count as scheduled
generation work in this pass. The first blocked generation request of a pass can
still recompute-pause a victim when needed. Context-path preemption is unchanged.

`TLLM_V2_RECOMPUTE_PAUSE_MAX_WAIT_ITERS` controls this wait:

- **Unset:** at each allocation failure, wait without a limit when the pool
  that ran out of pages has a currently usable cache tier below GPU
  and attention DP is disabled. Attention-DP pools use immediate recompute-pause
  to avoid withholding reclaim that would restore the decode batch. In a GPU-only
  pool, do not wait: suspension cannot reclaim GPU pages there.
  This includes `host_cache_size=0` with no disk or usable remote tier,
  GPU-only aggregated Helix, and connectors
  whose page-address registration requires a GPU-only pool. Target and draft
  pools are checked separately; a retired remote-only tier no longer permits
  waiting by default.
- **Negative integer:** explicitly wait without a limit, including in attention-DP
  and GPU-only pools. This can reduce the decode batch when suspended requests
  retain their pages, so use it only after measuring the workload.
- **`0`:** do not wait; use the previous recompute-pause behavior immediately.
  Unlike `TLLM_V2_CTX_DEMOTE_MAX_ITERS`, zero does not mean unbounded here.
- **Positive integer `k`:** allow `k` consecutive passes as the first blocked
  generation request before trying to recompute-pause a victim. There is one
  waiter slot, not a per-request deadline: another blocked request taking the
  slot or a pass in which the waiter does not qualify restarts the count.
  Scheduling the waiter or giving up its KV, including
  a preemption deferred for connector saves, ends that wait.

The setting is parsed once when the scheduler is constructed. Empty or
non-integer values raise an error naming the variable. The startup log reports
`auto` when unset or the explicit bound (`unbounded` for negative values), and debug logs report each
wait and its count. Disabling recompute pause also disables this wait.

Waiting or suspending KV does not release a resident LoRA adapter. Its pages
remain reserved before context admission, without consuming forward-pass token
or request budgets; contexts using the same adapter can share that reservation.

Waiting trades less re-prefill work for potentially smaller decode batches.
Attention-DP/MTP workloads can prefer earlier recompute-pause even with a host
tier; attention DP therefore defaults to `0`, restoring the previous behavior.
A small positive bound is an intermediate option. Measure throughput and
scheduled generation requests per iteration for the target workload rather than
assuming that less re-prefill is
always faster. Aggregated Helix without a lower tier skips ordinary suspension
and relies on recompute-pause for reclaiming pages; it therefore defaults to `0`
as well. A disaggregated generation server cannot replay its prefill and keeps
its existing no-recompute behavior.

### Debugging Aids

Two opt-in environment variables help when a result looks like it came from KV
pages the request does not own -- a stale page handed over by a previous owner,
or a page-table slot the attention mask was supposed to cover. Both are off
unless set, and when unset nothing about allocation, page contents or reported
block counts changes. Both are diagnostic only: they cost extra work and are
not meant for production serving. They apply to `KVCacheManagerV2`.

Each accepts the same fill value: `1`, `on`, `true` or `zero` for zeros, `nan`
for NaN (any uncovered read then fails immediately and visibly rather than
producing a plausible number), or any number for that constant.

> **Packed NVFP4 (e2m1) limitation.** A packed sub-byte pool cannot store an
> arbitrary sentinel: every non-zero fill value collapses to the byte pattern
> `0x7f`. For most packed formats `0x7f` is non-finite, so a `nan`/`inf`
> sentinel still poisons the page. Packed NVFP4 (e2m1) has no NaN/Inf encoding,
> so `0x7f` decodes to `+6.0` (the largest finite magnitude) instead. On such a
> pool the sentinel lands as `6.0` -- still a recognisable out-of-band pattern,
> but not one that an `isnan`/`isinf` check will flag. Only zero fills carry
> over exactly for packed e2m1.

- `TRTLLM_KV_GUARD_PAGE` reserves one page that no request can be given, fills
  it with the chosen pattern, and publishes its per-layer index. Attention
  backends that have to keep masked-out page-table entries in range park them
  on this page instead of on page 0, which is a live page belonging to whatever
  request holds it. The mask still decides the result; what changes is that a
  masking bug reads a recognisable pattern instead of a stranger's keys and
  values. Costs one page and one index-mapper slot.
- `TRTLLM_KV_FRESH_PAGE_FILL` writes the pattern into pages as a request is
  given them, so a read past what the request itself wrote returns the pattern
  rather than the previous owner's data. Pages covering the reused/committed
  prefix are never overwritten. Costs one fill per layer per new allocation
  plus a device synchronization.

Both announce themselves once at warning level when they take effect, so a log
shows whether the switch actually did anything.

### KV Cache Events

KV cache events let an external KV-cache-aware router (for example NVIDIA Dynamo) route a
request to the engine that already holds its prefix. The buffered path reports block **stored**,
**removed**, **created** and **updated** operations. The streaming path exposes the narrower
router-facing contract described below.

#### Buffered path (default)

Set ```event_buffer_max_size``` to a positive integer and ```enable_block_reuse``` to True.
Events are buffered per rank, gathered onto rank 0 under attention data parallelism, and
exposed through `LLM.get_kv_cache_events()` / `LLM.get_kv_cache_events_async()`, or over the
`/kv_cache_events` endpoint of `trtllm-serve`.

Reset does not flush buffered events; they are published at a subsequent iteration boundary.

#### Streaming path (prototype)

Configured with ```kv_cache_config.kv_events_config```. Streaming is intended to reduce event
publishing overhead under attention data parallelism: each emitting rank publishes its own
events over a ZeroMQ `PUB` socket, removing the rank-0 gather and the consumer pull through the
LLM API. Each emitting rank drains its local native event source, converts the events to wire
structs and attempts to enqueue a batch at iteration boundaries and when a prefix-cache reset
completes. A background thread performs msgpack encoding and socket I/O.

```python
from tensorrt_llm.llmapi import KvCacheConfig, KVEventsConfig

kv_cache_config = KvCacheConfig(
    enable_block_reuse=True,
    kv_events_config=KVEventsConfig(
        enable_kv_cache_events=True,
        endpoint="tcp://*:5557",
        replay_endpoint="tcp://*:5657",
    ),
)
```

**Limitations.** Pipeline and context parallelism are unsupported. Buffered polling returns
no events while streaming is enabled. Draft models and KV-cache-size estimation do not publish
events. Use buffered mode for cache-tier, priority, and other lifecycle updates.

A successful prefix-cache reset emits ordered `AllBlocksCleared` after preceding stored or
removed events. A populated reset also emits `BlockRemoved` for previously published resident
blocks before `AllBlocksCleared`; consumers should accept both even though the reset marker
already invalidates the whole index. Each rank attempts to enqueue its reset events without
waiting for another inference iteration, including while inference is idle or paused, and
without a cross-rank event gather. Publishing happens asynchronously. A successfully
published marker is retained in bounded replay history and does not change the engine
lifetime ID.
Orderly engine shutdown also clears the reuse tree and queues a final `AllBlocksCleared`
before publisher teardown.
The best-effort delivery guarantees below apply to reset and shutdown events too.

Streaming exposes only the full-block residency information external routers need, using the
attention lifecycle with the largest window. Conversion to `BlockStored`, `BlockRemoved`, and
`AllBlocksCleared` is centralized at iteration and reset publication boundaries, keeping
internal lifecycle details contained and avoiding Python callbacks from native cache operations.

**Multimodal and prompt-embedding payloads.** `token_ids` can contain integers and hexadecimal
digest strings; integer-only consumers are incompatible. A digest string stands for a multimodal
item position or, with the V2 manager, a [prompt embedding](prompt-embeds.md) position, keyed
by that row and its placeholder id. Each `mm_keys[i]` describes the multimodal segments
in `block_hashes[i]`, using the `hash`, `start_offset`, and optional `uuid` fields defined
above. As in buffered V2 events, `hash` remains the item digest; `uuid` preserves the
externally supplied identity without changing block hashes. An absent UUID is omitted
from the wire payload. This payload support does not establish end-to-end
multimodal-aware routing compatibility; consumers must support the same identity and
normalization contract.

**Endpoint convention.** Every attention-DP rank binds `base_port + rank` using its
**global** rank, so `N` ranks occupy `[base_port, base_port + N - 1]` cluster-wide and
each rank's port is distinct — on a multi-node deployment, rank 8 binds `base_port + 8`
whichever node it runs on. Co-located engines — for example disaggregated prefill and
decode on one host — must use base ports at least `N` apart.

```replay_endpoint``` follows the same convention. Because only ranks co-located on one
host actually contend for a port, and a host holds a contiguous run of ranks, its base
port must be at least *ranks-per-host* away from ```endpoint```'s rather than `N` away.
Overlapping ranges are rejected at startup. For `ipc://` and `inproc://` endpoints, which
have no port, each rank appends a `_dp<rank>` suffix instead.

**Wire format.** Each batch is sent as three ZeroMQ frames: the subscription ```topic```,
an 8-byte big-endian sequence number, and a msgpack payload
`[timestamp, [events], data_parallel_rank]`. Each event is a map tagged with a `type` key:
`BlockStored`, `BlockRemoved`, or `AllBlocksCleared`. Stored and removed events carry int64
block hashes derived from the V2 radix block keys. `AllBlocksCleared` has no additional
fields. This is the format documented for custom router backends; it differs from vLLM's
positional-array encoding of the individual events, though the batch envelope is positional
in both.

**Delivery guarantees.** Delivery is best effort, and batch loss is observable. Every accepted
batch reserves a sequence number up front, so a batch dropped by a full publisher queue
(```max_queue_size```) or by a failed send leaves a hole in the sequence. Subscribers must
treat any gap as lost KV-cache state and resynchronize rather than assuming continuity. A
producer-side safety-cap drop is reported in the producer's logs and counters but does not
create a sequence gap. If the last batch is dropped while the engine remains idle, a
subscriber cannot detect its sequence gap until a later batch arrives. The
[Dynamo TensorRT-LLM sidecar](https://github.com/ai-dynamo/dynamo/blob/e5a2ef3fcc2cc6e12a9185e39c98141a983eaeab/lib/llm/src/kv_router/publisher/zmq_listener.rs#L183-L208)
currently logs source sequence gaps without automatically resynchronizing, so a lost reset
marker can leave its routing index stale even after later events arrive.

**Replay.** If ```replay_endpoint``` is set, the publisher also binds a `ROUTER` socket. A
subscriber sends an empty delimiter frame plus an 8-byte big-endian start sequence, and
receives each retained batch as `[delimiter, topic, seq, payload]`, terminated by a sentinel
with an empty payload. Only the last ```buffer_steps``` batches are retained, so a replay
can legitimately start above the requested sequence — that too is a gap.

### Disaggregated completion reservation

`kv_cache_config.enable_disagg_completion_reservation: true` reserves logical
capacity for each admitted request to finish without allocating all pages early.
It requires KV cache manager V2, `host_cache_size: 0`, no disk tier, beam width 1,
one pipeline stage, and full attention on every layer. Context-only requests
reserve prompt completion; full and generation-only requests also reserve decode
growth. Later admissions wait behind a request deferred for capacity. See
[Completion headroom on disaggregated servers](kv-cache-connector.md#completion-headroom-on-disaggregated-servers)
for connector declarations and eligibility diagnostics.

### Deprecated Properties

Property ```use_uvm``` has been deprecated and will be removed in a future release.

Property ```sink_token_length``` is deprecated and silently ignored on the PyTorch backend.
The PyTorch attention kernels do not support StreamingLLM, so any non-``None`` value is
dropped before reaching the executor.
