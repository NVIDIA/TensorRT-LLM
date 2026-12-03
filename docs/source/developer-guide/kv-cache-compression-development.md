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
| Storage-bound | `provides_cold_page_codec = True` | KVCM hot/cold migration | NVFP4 cold-page quantization |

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
  -> final context chunk completes
  -> optional context-final compression

each decode iteration
  -> iteration begins
  -> model forward and KVCM update
  -> optional compression before the next iteration

request completes or aborts
  -> release method state
```

`KVCacheCompressionManager` exposes five semantic hooks at these lifecycle
points. Algorithms override only the hooks they need.

### Lifecycle hooks

| Hook | Exact trigger | Appropriate work |
|---|---|---|
| `on_request_init(request)` | Before a request's first prefill chunk | Initialize request-local compression state |
| `on_context_step_end(requests)` | After a request's final prefill chunk | Compress the completed context before generation, when needed |
| `on_generation_step_begin(scheduled_batch)` | Before each scheduled forward iteration | Prepare an iteration-level compression action, when needed |
| `on_generation_step_end(scheduled_batch)` | After each scheduled forward iteration and KV-cache update | Compress the updated KV state before the next iteration, when needed |
| `on_request_finish(request)` | When a request completes or aborts | Release request-local compression state |

All five hooks default to no-op. For example, an algorithm that can derive all
round inputs at generation end does not need a generation-begin snapshot.

These lifecycle points reuse PyExecutor's existing request cycle. When
iteration-driven compression is enabled, the framework registers the
compression manager and invokes the corresponding hooks. Developers only need
to subclass `KVCacheCompressionManager` and implement the hooks their method
uses; the framework handles registration and callback wiring.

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
| `build_lifecycle_metadata()` | Define and validate the cold-page layout |
| `encode_cold_pages()` | Encode a batch of KV Pages into the cold-page representation |
| `decode_cold_pages()` | Decode a batch of cold Pages back into the hot KV representation |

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

### 3C. Implement a level method

A level method decides which committed blocks sit in which cache level of KVCM
V2. A cache level is one hardware at one precision: `gpu.hi` (new tokens are
written here), `gpu.lo` (low precision, read in place), `host.hi`, `host.lo`,
`disk.hi`, `disk.lo`. Mixed precision "first N / last N" (`first_last_n`), the
hot / cold method (`least_recently_selected`) and the minimal example `age_out`
are level methods. A level method uses both paths above: it is handed to KVCM
as the cold-page codec provider before any pool exists, which is where KVCM
reads the levels and transition-matrix cells the method declares, and it is
registered for the iteration lifecycle.

The user names the method in `kv_cache_compression_config` and may give the
shares of the cache levels in `kv_cache_config.level_mix`; nothing else. Which
levels are built and which cells of the transition matrix exist is declared by
the method's class, and naming a method never changes a configuration object.

1. Add a `KvLevelMethodConfig` subclass in `llm_args.py` (steps of section 1).
   The base class answers the three capabilities once: the physical KV length
   never changes, block reuse and speculative decoding are supported.
2. Add one factory branch in `create_kv_cache_compression_manager()`, next to
   the other level methods (before the HELIX check; what a level layout
   supports is decided when KVCM is built).
3. Subclass `KvLevelPolicy` in
   `tensorrt_llm/_torch/kv_cache_compression/<name>/<name>.py`. Declare
   `requires_levels` and `requires_transfers` (the matrix cells the method
   defines) and, if it has one, its own default shares
   (`default_lo_fraction`); override the decision points it needs, and act
   only through `self.kv`: page information (`blocks`, `block_counters`,
   `levels`), the general `transfer` to a level, and the retention hints for
   the engine's own memory-pressure path. A method that declares no
   low-precision level (it only observes, or gives retention hints) runs on
   the cache tiers the Host and Disk settings give, as without a method.
4. Do not edit KVCM, the level-mix runtime, or
   `kv_cache_compression/level_policy/` for a new method.

The executor's resource cycle delivers the five lifecycle hooks as for every
compression manager, plus `on_step_end` / `on_blocks_committed` (every pass,
after the commits: the moment blocks may move), `on_request_last_step` (a
request that finished, while its KV cache is still open: the executor frees a
finished request before the step end of the pass it ended in, so this is the
request's last decision point; its default body is `on_step_end` for that one
request, so a method that decides in `on_step_end` overrides nothing) and
`on_level_pressure` (polled after the fact). KVCM tells the method what
happens inside the scheduler's
pass: admission, resume, suspension, and the closing of a KV cache. These,
and `on_level_pressure`, are notes: the level API refuses a move in them.

Rules: a request is admitted when it fits `gpu.hi` by itself; memory pressure
is the engine's own and never calls or waits for a method; every move is best
effort. The codec is the model family's by default; a method supplies its own
by returning a codec from `create_cold_page_codec` (KVCM asks the method) or
by setting `self.codec_provider`, and either way the codec callbacks live on a
separate provider object that references neither the method nor KVCM. The
complete author's guide, with the hook table (the order of a request's hooks
and what each receives) and the `LevelApi` members, is the module docstring of
`tensorrt_llm/_torch/kv_cache_compression/level_method.py`;
`kv_cache_compression/age_out/age_out.py` is the smallest complete example.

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
