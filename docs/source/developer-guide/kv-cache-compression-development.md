<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# KV Cache Compression Development Guide

This guide is for contributors adding a KV cache compression method to the
TensorRT-LLM PyTorch backend. It describes the common compression-manager
lifecycle, the two extension models, and the ownership boundary with
`KVCacheManagerV2` (KVCM V2).

For user-facing configuration and method selection, see
[KV Cache Compression](../features/kv-cache-compression.md). For the C++ hot/cold
storage ABI, page-index lifetime, staging, and migration transaction, see the
[KVCM V2 Cold-Page Codec Design](kv-cache-cold-page-codec.md).

- [Architecture](#architecture)
- [Configuration and construction](#configuration-and-construction)
- [Iteration-driven methods](#iteration-driven-methods)
- [Attention query capture](kv-cache-query-capture.md)
- [Storage-bound methods](#storage-bound-methods)
- [Ownership and failure boundaries](#ownership-and-failure-boundaries)
- [Calibration and offline artifacts](#calibration-and-offline-artifacts)
- [Adding a compression method](#adding-a-compression-method)
- [Validation](#validation)

## Architecture

KV cache compression works through `KVCacheManagerV2` (KVCM V2). A compression
method defines when compression runs and which method-specific transformation
it applies. All KV-cache interactions go through KVCM V2, which remains the
authority for Pages, Slots, cache levels, allocation, migration, reuse,
completion ordering, and mapping publication.

```text
KvCacheCompressionConfig
        |
        v
factory and compatibility checks
        |
        v
KVCacheCompressionManager
        |
        +-- iteration-driven method
        |     lifecycle hook -> method-specific compression action
        |
        `-- storage-bound method
              codec provider -> native codec adapter -> KVCM migration
```

The framework provides two integration paths. A manager selects either or both
paths through class attributes.

| Integration path | Manager attribute | Execution point | Example |
|---|---|---|---|
| Iteration-driven | `uses_iteration_lifecycle = True` | PyExecutor resource-manager callbacks around model iterations | TriAttention periodic token eviction |
| Storage-bound | `provides_cold_page_codec = True` | KVCM hot/cold migration | NVFP4 and TurboQuant cold-page quantization |

An iteration-driven method runs compression logic at request or model-iteration
lifecycle boundaries. A storage-bound method runs when KVCM moves Pages across
a representation boundary.

Keep the two mechanisms separate. Do not add migration policy to an iteration
hook, and do not make a cold-page provider allocate or publish KVCM Pages.

## Configuration and construction

Public method configurations inherit from `KvCacheCompressionConfig` in
`tensorrt_llm/llmapi/llm_args.py`. The `algorithm` field selects a concrete
configuration and manager. Method-specific options remain on the concrete
configuration rather than the common base.

`create_kv_cache_compression_manager()` in
`tensorrt_llm/_torch/pyexecutor/_util.py` validates the selected configuration
and creates the concrete manager before model execution or storage migration.

To support construction and compatibility checks, compression configurations
expose the following contract.

| Member | Type | Purpose |
|---|---|---|
| `changes_physical_kv_length` | Class attribute | Tells KVCM whether compression manages physical-history reconciliation |
| `supports_block_reuse()` | Method | Reports whether block reuse remains valid |
| `supports_speculative_decoding()` | Method | Reports whether the current configuration supports speculative decoding; method-specific mode checks still apply |

`changes_physical_kv_length` does not conflict with
`supports_block_reuse()`. They describe independent properties. A method can
change or compact only the generation/decode suffix while preserving the
reusable prompt-prefix blocks and their identity. Such a method can set
`changes_physical_kv_length = True` and still return `True` from
`supports_block_reuse()`. A method should report block reuse as unsupported
only when it cannot preserve the reusable prefix or its mapping contract.

Compatibility methods are admission predicates, not runtime fallbacks. A method
may still impose narrower mode, backend, or model-layout checks in the common
compatibility validator or its construction path.

The factory runs before KVCM construction because a storage-bound manager must
be available as a codec provider while KVCM builds its cold layout. The two
integration paths are wired differently:

- An iteration-driven manager is registered for lifecycle callbacks. If it
  needs access to KVCM, `bind_kv_cache_managers()` binds it after KVCM
  construction.
- A storage-bound manager provides a `NativeColdPageCodec` during KVCM
  construction and is not registered for iteration callbacks.

## Iteration-driven methods

KV cache compression can run at stable boundaries in the inference lifecycle.
During a prefill or decode forward pass, Attention consumes a stable view of the
KV cache. Once that stage completes and before the next one begins, the
framework can update the physical KV state used by subsequent execution.

After the final prefill chunk, a method can compress the completed context cache
before generation begins, reducing the KV footprint carried into decode.
Between decode iterations, a method can periodically compress newly accumulated
KV state to control cache growth during long generation.

Compression methods that operate at these lifecycle boundaries are
iteration-driven. For example, TriAttention periodically evicts selected decode
KV between generation iterations.

```text
request initialization
  -> prepare method state

prefill / chunked prefill
  -> observe each completed local chunk before positions advance
  -> final context chunk completes
  -> optional context-final compression

each decode iteration
  -> iteration begins
  -> model forward and KVCM update
  -> optional compression before the next iteration

request completes or aborts
  -> release method state
```

`KVCacheCompressionManager` exposes six semantic hooks at these lifecycle
points. Algorithms override only the hooks they need.

### Lifecycle hooks

| Hook | Exact trigger | Appropriate work |
|---|---|---|
| `on_request_init(request)` | Before a request's first prefill chunk | Initialize request-local compression state |
| `on_context_chunk_end(requests)` | After each local prefill forward, including the last chunk | Accumulate per-request statistics from the current chunk |
| `on_context_step_end(requests)` | After the final prefill chunk, for requests that still own resources | Compress the live context before generation |
| `on_generation_step_begin(scheduled_batch)` | Before each scheduled forward iteration | Prepare an iteration-level compression action, when needed |
| `on_generation_step_end(scheduled_batch)` | After each scheduled forward iteration and KV-cache update | Compress the updated KV state before the next iteration, when needed |
| `on_request_finish(request)` | When a request completes or aborts | Release request-local compression state |

The chunk hook is optional. PyExecutor calls it after the caller stream joins a successful
forward and before the next scheduling pass. An intermediate pipeline stage can complete
without local logits. Warmup, dummy rows and cancelled forwards do not produce observations.

Use this hook only to read inputs. Handle missing observations in the method.
Track coverage by request and position if the algorithm requires a complete prompt.
A replay can repeat a position. Release cancels the pending final-prefill callback
for that execution, even if the same request has already restarted. Unexpected hook
exceptions propagate to the execution loop like other resource callback failures.

Register the same manager on every participating rank. All ranks confirm binding once per
resource setup, even if only some stages exchange data during inference. Profiling borrows
an injected manager. The executor decides when teardown is safe.
After a partial bind, wait for the plugin's own work before releasing its buffers.
Reserve `shutdown()` for final cleanup, including a failed startup.

These lifecycle points reuse PyExecutor's existing request cycle. When
iteration-driven compression is enabled, the framework registers the
compression manager and invokes the corresponding hooks. Developers only need
to subclass `KVCacheCompressionManager` and implement the hooks their method
uses; the framework handles registration and callback wiring.

### Fixed buffers

Start with `super().bind_kv_cache_managers(target, draft)`.
The base manager creates a fresh `self.kvcc_buffers` for each binding.
Before binding and after unbinding, `self.kvcc_buffers` is `None`.
Declare storage by name. Each binding owns one device allocation and, if needed, one persistent host allocation.
If the policy declares [query capture](kv-cache-query-capture.md), the base manager reserves Q and its index tables in this layout.
The policy only declares its own additional views.

```python
buffers = self.kvcc_buffers
buffers.reserve("scores", (capacity, width), torch.float32)
buffers.reserve("indices", (capacity,), host=True)
buffers.constant("layer_ids", layer_ids, torch.int32)
buffers.allocate(device)
self.scores = buffers["scores"]
self.indices = buffers["indices"]
self.layer_ids = buffers["layer_ids"]
```

Use `reserve` for scratch space. Use `constant` for known values.
Keep CPU inputs readable until `allocate()` returns.
If another stream produced a GPU input, make the current stream wait for that producer.
Call `allocate()` once after all declarations.
It uploads CPU constants together and releases the temporary host storage.
GPU copies run on the current CUDA stream and may finish after `allocate()` returns.
Keep each GPU input alive and unchanged until its copy completes.
If another stream will reuse the input, make it wait for the copy stream first.
Before another stream uses a view, ensure that it waits for allocation and initialization.
Use `wait_stream()` or `wait_event()` if the executor has not already ordered the streams.

Initialize scratch rows before the first kernel that reads them.
Use the bound views for kernel compilation and graph capture.
Do not resize them.
The allocator groups views by alignment within the host, device constant and scratch regions.
Use the default dtype alignment unless a kernel requires a stricter address.
For example, TriAttention requests `alignment=128` for TMA descriptors.
The allocator accepts powers of two up to 128 bytes.
It checks the base address of each allocation before publishing any views.
`buffers.device_bytes` counts the requested device storage. `buffers.host_bytes` counts the persistent host storage.
Both include alignment gaps.
Empty views consume no bytes or padding.

In `unbind_kv_cache_managers()`, wait for outstanding work that uses the buffers.
Release the policy's tensor views.
Call `super().unbind_kv_cache_managers()`.

TriAttention reserves score, selection and move buffers for one round at bind time.
Each worker targets 64 MiB of FP32 scores and reserves at least one row.
A row can exceed the target. Larger batches reuse the same storage in consecutive rounds.
Each target, draft or retry codec has a separate buffer lifetime.
KVCM owns the KV pages. Do not reserve them here.

### Token eviction

Declare verified layouts and deployments in `EvictionCapabilities` and list supported speculative modes.
Declare only the stages that exchange inputs or scores in `cross_rank_stages` for the current mapping.
KVCC rejects a cross-rank stage when no ranks share requests.
Each method chooses its communication group, round size and kernel parallelism before reserving buffers.
Participants must process the same requests and enter collectives in the same order.
A method that shortens KV based on local observations must agree on those decisions
across ranks that share the request. Independent attention-DP workers can handle different requests.

Dense compaction sizes each page-table snapshot from its target or draft KVCM.
Use the snapshot's strides to locate a request in each pool. A scoring round can be smaller than the table.

After KV writes, call `collect_eviction_requests` with next-step reservations.
The policy decides when to evict in `should_evict`. On the ordered stream, call
`prepare_inputs`, select increasing absolute positions and compact. Preserve committed
history. Call `self.commit_eviction` after each successful move to update lengths and release unused pages.

TriAttention requires head-major dense KV and rejects the Vanilla backend on both target and draft models.
It selects page shards for each active request count using the local layer count, KV heads and GPU SM count.
Scoring and normalization use the same shard count, including for a single request in TP union.
It preserves sliding windows. PP needs per-layer decisions.
Replicated KV heads require union scoring. MLA compaction is unimplemented.
KVCC checks the worker’s actual role before callback registration. Connectors that track
only appended pages cannot safely follow shrinking and regrowth. This release excludes
Mooncake Store with methods that shorten KV, including capacity-only roles.

## Storage-bound methods

Cold-page compression is a storage-bound method that encodes KV Pages into a
compressed format during offloading and decodes them during onboarding. Each
method defines a compressed layout for the target cold tier, such as Host
memory or Disk. The compression and transfer kernels can also be fused or
co-optimized.

Quantization is one concrete compression approach: quantization runs during
offloading and dequantization runs during onboarding. Other compression
approaches use the same storage-bound flow by defining their compressed layout
and encode/decode operations.

```text
GPU hot Page
  -> offloading: encode
  -> Host or Disk cold Page
  -> onboarding: decode
  -> GPU hot Page
```

### Cold-page compression APIs

KVCM manages Page allocation and migration. A storage-bound compression method
defines its compressed format and implements the relevant APIs below.

| API | Purpose |
|---|---|
| `create_cold_page_codec()` | Create the cold-page codec |
| `build_codec_state()` | Define the format state and the layers it handles |
| `build_lifecycle_metadata()` | Build all launch tables in one allocation per codec |
| `encode_cold_pages()` | Encode a batch of KV Pages into the cold-page representation |
| `decode_cold_pages()` | Decode a batch of cold Pages back into the hot KV representation |
| `cold_page_format_version` | Version of the encoded page format, required with a cold-page codec. Bump this version when a change to the codec would cause existing pages to decode incorrectly with the same settings; changing a setting such as the TurboQuant seed already changes the Mooncake lookup key, so it does not need a version bump |
| `cold_page_fingerprint_settings()` | Effective settings that decide the encoded bytes, digested with `cold_page_format_version` into `cold_page_encoding_fingerprint()` for stores outside KVCM; the default is every config field |

### Migrating a cold-page codec

Replace `build_lifecycle_metadata(codec_state, lifecycle)` with
`build_lifecycle_metadata(buffers, codec_state, lifecycles)`.
Declare the launch tables for all lifecycles in the supplied `KVCCBuffers`.
Call `buffers.allocate()` once. Return one metadata entry per lifecycle in input order.
Custom codec states must provide writable `buffers` and `lifecycle_metadata` fields.
Initialize them to `None` and `()`, respectively.
KVCM configures each codec once. Discard the codec if configuration fails.
An empty configuration allocates no storage.

### Connector integration

The codec KVCM retains also serves KV connectors that store pages outside it.
KVCM exposes it through `encode_cold_pages` and `decode_cold_pages` on its native
handle, and `build_kv_cache_layout_v2` hands it to the connector as
`KvCacheLayout.page_codec` while no Host, Disk or remote tier of KVCM runs it;
the `mooncake-store` connector then keeps its pool in the method's encoding. A
new method therefore needs no connector change. Set `cold_page_format_version`,
and extend `cold_page_fingerprint_settings()` when the encoding depends on
anything besides the config fields (calibration loaded at startup, flags
adjusted for the model), keeping the result the same on every rank, so that
servers with different encodings never share a stored page. A codec without
`cold_page_format_version` cannot be fingerprinted, so the connector stores raw
pages for it and logs a warning.

## Ownership and failure boundaries

| Component | Owns | Does not own |
|---|---|---|
| [`KvCacheCompressionConfig`](https://github.com/NVIDIA/TensorRT-LLM/blob/main/tensorrt_llm/llmapi/llm_args.py#L3783) and [`create_kv_cache_compression_manager()`](https://github.com/NVIDIA/TensorRT-LLM/blob/main/tensorrt_llm/_torch/pyexecutor/_util.py#L2830) | Method selection and supported-combination admission | Pages, kernels, or request mappings |
| [`KVCacheCompressionManager`](https://github.com/NVIDIA/TensorRT-LLM/blob/main/tensorrt_llm/_torch/pyexecutor/resource_manager.py#L2775) | Algorithm cadence, request state, decisions, format metadata, and algorithm launches | KVCM allocation policy or Attention runtime state |
| [`NativeColdPageCodec`](https://github.com/NVIDIA/TensorRT-LLM/blob/main/cpp/tensorrt_llm/batch_manager/kv_cache_compression/nativeColdPageCodec.h#L61) | KVCM-layout resolution, provider routing, fallback routing, and Python/native lifetime bridge | Format-specific quantization policy |
| [`KVCacheManagerV2`](https://github.com/NVIDIA/TensorRT-LLM/blob/main/tensorrt_llm/_torch/pyexecutor/kv_cache/kv_cache_manager_v2.py#L936) | Pages, Slots, pools, mappings, migration streams, events, publication, release, rollback, and cold storage | Algorithm scores or quantization decisions |
| [`AttentionBackend`](https://github.com/NVIDIA/TensorRT-LLM/blob/main/tensorrt_llm/_torch/attention/backends/interface.py#L1008) | Consumption of the published active GPU representation | Cold storage and migration |

Before physical mutation, a method may reject, defer, or perform a legal no-op.
After it submits work or moves bytes, it must follow the framework's completion
and failure contract; it must not silently fall back while leaving visible state
partially updated.

## Calibration and offline artifacts

Some compression methods require calibration or other offline artifacts.
TensorRT-LLM is an inference platform, so a compression method must not perform
model calibration, corpus collection, parameter fitting, or calibration-file
generation in the inference critical path. Users should produce any required
artifacts before serving with the method's upstream tooling,
[NVIDIA ModelOpt](https://nvidia.github.io/Model-Optimizer/), or another
documented offline workflow.

The runtime may accept an artifact path in the method configuration, then load
and validate that artifact during manager or model initialization. Once request
execution begins, lifecycle hooks and cold-page `encode()`/`decode()` calls must
consume ready-to-use immutable state. They must not launch a calibration
workflow from prefill, generation, Page migration, or request teardown.

Fail fast during initialization when a required artifact is missing,
incompatible with the model, or malformed. Loading optional checkpoint metadata
is also an initialization concern. Dynamic quantities that are mathematically
part of each compression operation, such as per-block scales computed while
encoding a Page, are runtime transform state rather than model calibration.

A bounded, one-time choice made from the first values a codec encodes is also
runtime transform state, as for TurboQuant's fractional bit widths, which pick
the high-bit channels of each KV head from at most its first 1024 encoded rows.
Such a choice must be made within one encode call, be ordered against encodes
on other migration streams, never change once a Page has been encoded with it,
and be stored with every Page that depends on it, so that decoding needs
nothing else. TurboQuant keeps the choice for the life of the KVCM: it is not
made again after `reset_reuse_state()`. A method that needs more than this, such
as statistics gathered over many requests, must load an artifact at
initialization instead.

## Adding a compression method

### 1. Define the configuration and telemetry

1. Add a `KvCacheCompressionConfig` subclass in `llm_args.py`.
2. Choose a unique `algorithm` value and keep method-specific fields on the
   concrete class.
3. Declare physical-length, block-reuse, and speculative-decoding capabilities.
4. Add the class to `KvCacheCompressionConfigType`.
5. If the method requires calibration, expose only the path or identifier of a
   precomputed artifact. Document the external offline workflow; do not add
   calibration execution to TensorRT-LLM.
6. Add the algorithm value to the existing compression-algorithm telemetry
   allowlist. Opt in only safe, low-cardinality method fields; model paths,
   calibration paths, and other user data must remain excluded.
7. Run `python3 scripts/generate_llm_args_golden_manifest.py`, review the
   generated schema change, and run the telemetry manifest tests. Public
   configuration is not complete until the manifest is updated deliberately.

### 2. Register Python admission and construction

1. Extend `validate_kv_cache_compression_compatibility()` with only the
   method's real unsupported combinations.
2. Add a factory branch in `create_kv_cache_compression_manager()`.
3. Keep optional heavy algorithm imports local to the selected factory branch.
4. Fail before construction for an explicitly requested unsupported method or
   combination.

The KV cache compression framework owns a method's configuration dispatch,
compatibility policy, manager construction, lifecycle integration, and
algorithm policy. Keep that method-specific Python logic in `llm_args.py`,
`_util.py`, and the method's package under
`tensorrt_llm/_torch/kv_cache_compression/`, together with only the native
launchers or bindings it needs. Use the existing executor and KVCM V2
interfaces; do not add method-specific branches to the runtime or KVCM C++.
Change those shared components only when extending an algorithm-neutral
framework contract.

### 3A. Implement an iteration-driven method

1. Subclass `KVCacheCompressionManager`; retain the default
   `uses_iteration_lifecycle = True`.
2. If needed, bind stable KVCM geometry in `bind_kv_cache_managers()`.
3. Override only the required semantic hooks.
4. Keep selection policy separate from generic movement or compaction.
5. Publish completion before resizing or releasing KVCM-owned capacity.

### 3B. Implement a storage-bound method

1. Set `provides_cold_page_codec = True`. Set
   `uses_iteration_lifecycle = False` when the method does not use iteration
   hooks.
2. Implement the relevant APIs from
   [Cold-page compression APIs](#cold-page-compression-apis).
3. Define the method's format state, supported layers, compressed layout, and
   batched encode/decode operations through those APIs.

The framework connects storage-bound compression to KVCM V2 through the
existing interfaces. A new compression format implements its provider APIs and
algorithm launcher.

#### Which numbers of a K or V vector become NVFP4

The hot KV cache stores, for every token and KV head, one K vector and one V
vector of `head_dim` numbers; the kernel calls each vector a row and places rows
`raw_row_stride_elements` numbers apart. For each row the kernel turns one
contiguous piece into NVFP4 (4-bit values plus one scale per 16 numbers) and
copies everything before and after that piece unchanged. A compressed buffer
records the piece as `quantized_range_start` and `quantized_range_elements`.

- `skip_rope_quantization: false` (default): the piece is the whole vector. DeepSeek-V4
  compressed rows use single NVFP4 for NoPE and, by default, 2FP4 for the trailing 64 RoPE
  values. Set `nvfp4_residual_dim: 0` for single NVFP4 throughout; the default
  `64` selects 2FP4 for the 64 RoPE values. Other widths are rejected.
- `skip_rope_quantization: true`: the piece is the NoPE part of the K vector, so the
  RoPE numbers are copied unchanged into the cold page, right after that buffer's
  scales. The codec finds the RoPE part in the model config: the last
  `qk_rope_head_dim` numbers of the single 576-number vector an MLA layer stores
  per token (its only buffer is the key), the first
  `head_dim * partial_rotary_factor` numbers of a GQA head that rotates only its
  leading numbers (Qwen3.5), or the last 64 of the 512 numbers of a DeepSeek-V4
  compressed entry. V vectors carry
  no position and always become NVFP4 in full.

The codec refuses what the kernel cannot express: a K vector that is entirely
RoPE (nothing left to quantize), RoPE in the middle of the vector (two pieces),
or a piece whose start or length is not a multiple of 16 numbers (the scale
group). The switch only takes effect for the model types in
`_SKIP_ROPE_QUANTIZATION_MODEL_TYPES`, whose RoPE layout the codec knows; other
models log a warning and quantize whole vectors. To add a model, first verify
its physical cache layout: a key-only buffer is assumed to be an MLA latent
with trailing RoPE; separate key and value buffers are assumed to be
partial-rotary GQA with leading RoPE. Adding a `model_type` alone is not enough
for interleaved rotated dimensions or an MLA cache that also exposes a value
buffer; implement an explicit placement rule and test it before adding that
model to the supported-model list. RoPE widths come from rotary-width fields or partial
rotary factors, never from theta or `rotary_emb_base`.

Draft-model cold pages ignore both RoPE options and use single NVFP4.

#### TurboQuant cold pages

TurboQuant (`quant: turboquant`) is a second format on the same provider
contract. `TurboQuantColdPageQuantizationCompression` shares the cold-page base
class with the NVFP4 provider, including its row geometry, RoPE placement
rules, buffer and layer layouts, and codec state, and differs in what it stores
for each quantized piece and in where it receives Page indices.

- Which numbers are quantized: each buffer layout records the piece as
  `quantized_range_start` and `quantized_range_elements`, as for NVFP4. With
  `skip_rope_quantization: false` the piece is the whole K or V vector,
  including widths that are not a power of two, such as the 576-number MLA
  latent. With `true` the RoPE part is located by the same rules and the same
  `_SKIP_ROPE_QUANTIZATION_MODEL_TYPES` as for NVFP4 and copied unchanged. The
  codec refuses a piece that does not start and end on a multiple of 16 numbers,
  whose width is not a multiple of 64 with fractional bit widths, that has 1024
  numbers or more, that is wider than 512 numbers with a rest after its
  256-number instances that is not a power of two (integer bit widths), or that
  splits into more than four power-of-two pieces. The factory also rejects
  fractional bit widths for a token-major KV cache (`attn_backend: VANILLA`, and
  MiniMax-M3's triton implementation over an FP8 cache), because they code the
  rows of each KV head of a Page together.
- DeepSeek-V4 compressed (CSA) rows follow `skip_rope_quantization` as for
  NVFP4: the whole 512-number row is quantized, or with `true` the 448 NoPE
  numbers, and the 64 RoPE numbers are copied unchanged. The indexer cache is
  always copied unchanged; `nvfp4_residual_dim` has no TurboQuant counterpart
  and is rejected. An HCA cache co-located with the CSA cache in one
  lifecycle is stored unchanged by the provider; the other DeepSeek-V4
  lifecycles keep the lossless fallback.
- Draft KVCMs ignore `skip_rope_quantization` and quantize whole vectors, as
  for NVFP4. Each KVCM owns its codec state.
  The provider shares rotation matrices across codecs for each device and vector width.
  Each codec shares read-only centroid tables across its lifecycles by vector width.
  Each lifecycle group owns its writable split masks and selection flags.
- Each vector carries one BF16 scale per TurboQuant instance: one with 2, 3, or
  4 bits (three for the 576-value latent), and two (one per channel group: a
  quarter of the channels, then the rest) with fractional bits. Fractional bits
  also store one channel mask per Page, layer, buffer, and KV head. The scales
  are computed while encoding, from the Page itself, and each KV head's channel
  split is chosen once from the first values encoded (see below): the format
  needs no calibration artifact or checkpoint metadata.
- The provider reports `ColdPageIndexLocation.DEVICE`, so KVCM stages each
  batch's Page-index pairs in device memory and the kernels read them on the
  supplied stream; the NVFP4 provider uses `HOST`.
- `validate_kv_cache_compression_compatibility()` requires compute capability
  8.0 or newer, because the kernels are Triton and use `tl.dot`.
  `create_kv_cache_compression_manager()` rejects an active NVFP4 KV cache,
  where the NVFP4 format instead skips cold-page quantization and lets KVCM
  migrate NVFP4 KV losslessly.

The cold page of a lifecycle is the concatenation, in layer and buffer order, of
one 16-byte aligned section per hot buffer. A buffer stored unchanged takes its
raw bytes. A quantized buffer with `R` rows (KV heads times tokens of the Page)
holds these regions, each padded to 16 bytes:

| Region | Contents |
|---|---|
| Code planes | Codes of `b` bits split into 4-, 2- and 1-bit planes (3 bits = 2 + 1). Each plane is chunk-major, `[chunks of C coordinates][R rows][C * w / 8 bytes]`, so every tile of rows writes and reads contiguous bytes. Fractional bit widths have one set of planes per channel group. |
| Scalars | BF16 per row: the least-squares scale of every instance; fractional bits store one scale per group. |
| Channel masks | Fractional bits only: one `N`-bit mask of the high-bit channels per KV head. |
| Raw elements | The elements of each row outside the quantized range (RoPE), unchanged. |

Rows whose width is not a power of two (448 = 256 + 128 + 64) are loaded as
power-of-two pieces and rotated by one full `N x N` matrix: one TurboQuant
instance per vector. For integer bit widths, rows wider than 512 (the
576-value MLA latent) hold several instances (256 + 256 + 64), because decoding
accumulates every output value of an instance in tensor memory (512 fp32
columns, shared with the staged operand); each instance decodes in its own
launch over its own chunks of the code planes. Fractional bit widths instead
keep their two channel groups — the high-bit quarter and the rest (144 + 432
for a 576-value row) — as their two instances. A single 512-value instance
accumulates its output columns in two halves of 256 on SM100-family GPUs, so that
128-row tiles fit tensor memory; its codes are read once, kept in registers as
32-bit words, and unpacked again for the second half.

Fractional bit widths have their own entry kernels
(`_tq_encode_fractional_kernel`, `_tq_decode_fractional_kernel`), which run one
program per KV head of a Page; every KV head of a buffer keeps one channel
split. A separate kernel (`_tq_split_kernel`, one program per buffer and KV
head) runs before the encodes of the first calls. For a head whose split is not
chosen yet, it sums the energy of every channel over the head's rows in the
call that are among the first 1024 rows encoded in the lifecycle, however the
migrations are batched (each row scaled by the power of two that puts its
largest magnitude in [1, 2), so that every row weighs about the same and the
fp32 sums stay in range; rows holding a NaN or an Inf do not vote; the codec
is not told how many rows of a partial Page hold tokens, so its other rows,
whatever the slot held before, vote too). If any of
those rows holds a non-zero value, it selects the `N / 4` channels with the
largest energy with `tl.topk` (ties going to the lowest-numbered) as the
high-bit group, as in the paper's KV cache experiments (32 of 128 channels),
and marks the head's split chosen; a chosen split never changes. So every Page
holding values of a head is encoded with one split, and a decoded Page is
encoded again with the split its codes came from; a split chosen again from
decoded values would move channels near the margin between the groups and add
error on every offload. The provider runs the split kernel until 1024 rows of
every KV head have been encoded; a head that holds only zeros by then keeps the
initial split, the lowest-numbered quarter of the channels. KVCacheManagerV2
runs migrations on many streams, so the provider records a CUDA event after
each call that runs the split kernel, and fractional-bit encodes on any stream
wait for it until the last such call has completed: no encode reads a split
that another call is still choosing. Every encode stores the head's split, read
once, as the Page's channel mask, from which decoding reads it. Each group is
then one TurboQuant instance over its channels in channel order: the kernels
load a group's channels by index (and decoding stores them by index), so both
groups use fixed rotations, the diagonal blocks of one block-diagonal matrix.
The rows are coded 32 at a time, whatever the number of tokens per Page, by
programs of one to four warps, so that many heads share an SM. The codes of a
group are rotated and stored in chunks of `C` coordinates, the largest power of
two that divides both group widths, at most 32 (64 for rows of 512 values or
more): 16 for rows of 64, 192, 448, or 576 values. That keeps the operands of
these small tiles in registers; with fewer warps, ptxas 13.x falls back to 32
registers for rows wider than 448, which decode with four.

All buffers of a
lifecycle with the same geometry and dtype share one kernel launch, driven by
a device table of hot base addresses, Slot strides and cold offsets; buffers
stored unchanged share one copy launch. Kernels are compiled in `configure()`
and launched without the JIT dispatcher, directly on the KVCM stream.

### 4. Add method-specific kernels

Keep the manager responsible for policy and the kernel responsible for a
batched transform. Put Python launchers with the method implementation. Triton
and CuTe DSL kernels can live in the method package; a CUDA implementation can
live under `cpp/tensorrt_llm/kernels/` with the smallest required binding.

For a storage-bound method, the launcher must consume the resolved lifecycle
metadata, Page-index batch, cold base pointer, and CUDA stream provided through
the existing codec adapter. Adding a CUDA kernel or binding does not require
changing the KVCM storage or migration code. Preserve non-contiguous Pages,
partial Pages, batching, supplied-stream execution, pointer lifetime, and the
asynchronous failure contract.

Prefer an existing production primitive when its numerical and layout contract
matches. Keep backend-specific imports local, provide an actionable unsupported
architecture error, and test the launcher separately before wiring it into a
manager lifecycle.

### 5. Preserve reuse and serving compatibility where possible

KV-cache block reuse and disaggregated serving are important compression use
cases. Preserve and test them when the algorithm's semantics permit it; they
are not unconditional requirements for every method. Declare
`supports_block_reuse()` truthfully, validate context/generation ownership and
transfer behavior for disaggregated serving, and avoid silently disabling
either feature. If a combination cannot be supported, reject it during
compatibility validation and document the limitation.

### 6. Document the method

Add a concise method section to the user-facing feature page and a complete,
runnable example under `examples/kv_cache_compression/`. Document the method's
measured accuracy or output-quality impact, tested model and workload scope,
performance evidence, and known unsupported combinations. Keep algorithm
details out of the KVCM storage-ABI document.

## Validation

Validation is an evidence workflow, not only a collection of unit tests. A new
method is not ready when its kernels merely run or its configuration parses.
Complete the following stages in order, then preserve the validated behavior
with automated regression tests.

```text
Accuracy and output quality
  -> real end-to-end activation and compatibility
  -> end-to-end performance
  -> automated regression gates
```

### 1. Establish the accuracy and output-quality contract

Choose the uncompressed or full-KV path as the reference before measuring
performance. Define the method's acceptance criterion and evaluate the real
end-to-end model path on representative models, cache layouts, context lengths,
and workloads. Lossy compression is allowed, but its impact must be measured;
do not assume that a numerically small tensor error implies unchanged model
output.

Record enough information to reproduce the comparison:

- exact model checkpoint, backend, runtime KV dtype, and compression settings;
- calibration artifact and generation workflow, when the method requires one;
- dataset or traffic trace, prompt/chat template, context and output lengths,
  sampling parameters, and repeat protocol;
- reference and compressed scores, absolute and relative deltas, and run-to-run
  variation; and
- compression pressure or frequency, including repeated lossy transforms when
  they can occur in production.

Lossless behavior is preferred when the method can provide it, but it is not a
universal requirement. The acceptable trade-off is method- and
workload-specific. Publish the measured quality impact, tested scope, and known
limitations in the user-facing method documentation so users do not have to
infer them from unit tests.

### 2. Prove real end-to-end behavior and compatibility

Run supported models through the production executor, model engine, KVCM, and
native kernels. Prove that compression actually activated; a successfully
parsed configuration is not activation evidence. Use counters, traces, or
other route evidence to show that the intended lifecycle hook or hot/cold codec
ran and that the compressed state was later consumed correctly.

Exercise the combinations the method claims to support, including:

- prefill and generation lifecycles, request completion and abort;
- non-contiguous and partial Pages, suspend/resume, rewind, and repeated
  compression where applicable;
- block reuse, including reuse of a previously compressed or restored prefix;
- disaggregated serving, including context/generation ownership and KV
  transfer boundaries;
- target and independent draft caches for supported speculative modes; and
- every supported model layout, runtime KV dtype, and cold-tier route,
  including secondary GPU, Host, or Disk as applicable.

Block reuse and disaggregated serving are high-value compression scenarios.
Preserve and validate them whenever the method's semantics permit it. If a
combination is unsupported, reject it before execution and document the
limitation instead of silently disabling the feature. A kernel round-trip test
alone does not establish end-to-end compatibility.

### 3. Measure end-to-end performance

Measure performance only after the accuracy and functional gates pass. Start
with an uninstrumented A/B comparison against the uncompressed path in which
only the compression setting changes. Hold the model, workload, sampling
contract, parallel topology, cache quotas, and serving duration constant. When
capacity is the expected benefit, state whether the comparison holds physical
bytes or logical Page capacity constant.

Report the metrics affected by the method, such as TTFT, inter-token latency,
request and token throughput, cache hit rate, retained KV capacity, migration
bytes, and Host/Disk traffic. Use repeated runs and report variation rather
than selecting one favorable sample. A transform or migration microbenchmark
is useful for kernel development, but it is not evidence of end-to-end benefit.

After the unprofiled result is established, profile the same workload to
separate kernel-work sum, GPU-busy critical path, exposed CPU submission, and
application wall time. Preserve the raw profiler artifacts and distinguish
work that overlaps model execution from latency exposed to the request.

### 4. Turn validated behavior into regression gates

Automated tests should protect the contracts established above. Keep focused
CPU tests fast, add native and kernel tests for data-path contracts, and retain
small end-to-end smoke gates for activation and integration. These tests catch
regressions; they do not replace the documented accuracy and performance
validation.

#### Common framework tests

- configuration parsing, serialization, and factory dispatch;
- telemetry allowlisting, privacy exclusions, and golden-manifest parity;
- admission of supported combinations and early rejection of unsupported ones;
- target-only and independent target/draft construction;
- resource-manager ordering and exact lifecycle-hook cadence;
- block-reuse and disaggregated-serving paths when the method declares them
  supported;
- request completion and abort cleanup; and
- proof that compression activated rather than merely parsing a configuration.

#### Iteration-driven tests

- stable-prefix and protected-tail boundaries;
- repeated compression, Page reuse, rewind, suspend/resume, and overlap;
- byte-correct movement or compaction against a CPU oracle;
- completion ordering before published lengths and KVCM resize; and
- aligned end-to-end accuracy and performance checks.

#### Storage-bound tests

- independent codec state for every KVCM construction;
- hot-layout resolution, provider/fallback lifecycle routing, and rejection of
  mixed ownership;
- fixed cold-page geometry and byte-exact preservation of buffers or spans
  declared lossless;
- encode/decode round-trip accuracy for every supported runtime dtype;
- non-contiguous, partial, and large multi-Page batches;
- non-default stream behavior and pointer lifetime;
- Host and Disk offload/onboard paths, including failure rollback; and
- activation evidence that hot/cold conversion invoked the intended codec.
