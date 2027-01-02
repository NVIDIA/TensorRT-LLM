# LLM API Introduction

The LLM API is a high-level Python API designed to streamline LLM inference workflows.

It supports a broad range of use cases, from single-GPU setups to multi-GPU and multi-node deployments, with built-in support for various parallelism strategies and advanced features. The LLM API integrates seamlessly with the broader inference ecosystem, including NVIDIA [Dynamo](https://github.com/ai-dynamo/dynamo).

While the LLM API simplifies inference workflows with a high-level interface, it is also designed with flexibility in mind. Under the hood, it uses a PyTorch-native and modular backend, making it easy to customize, extend, or experiment with the runtime.


## Quick Start Example
A simple inference example with TinyLlama using the LLM API:

```{literalinclude} ../../../examples/llm-api/quickstart_example.py
    :language: python
    :linenos:
```

For more advanced usage including distributed inference, multimodal, and speculative decoding, please refer to this [README](source:examples/llm-api/README.md).

## Model Input

The `LLM()` constructor accepts either a Hugging Face model ID or a local model path as input.

### 1. Using a Model from the Hugging Face Hub

To load a model directly from the [Hugging Face Model Hub](https://huggingface.co/), simply pass its model ID (i.e., repository name) to the LLM constructor. The model will be automatically downloaded:

```python
llm = LLM(model="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
```

You can also use [quantized checkpoints](https://huggingface.co/collections/nvidia/model-optimizer-66aa84f7966b3150262481a4) (FP4, FP8, etc) of popular models provided by NVIDIA in the same way.

### 2. Using a Local Hugging Face Model

To use a model from local storage, first download it manually:

```console
git lfs install
git clone https://huggingface.co/meta-llama/Meta-Llama-3.1-8B
```

Then, load the model by specifying a local directory path:

```python
llm = LLM(model=<local_path_to_model>)
```

> **Note:** Some models require accepting specific [license agreements](https://ai.meta.com/resources/models-and-libraries/llama-downloads/). Make sure you have agreed to the terms and authenticated with Hugging Face before downloading.

## Startup Metrics

For the PyTorch backend, the beta `LLM.startup_metrics` property reports executor construction,
model-engine warmup, and weight-loading timings from worker rank 0. Values are wall-clock seconds.
The property returns an empty dictionary when the backend does not provide startup metrics.

```python
llm = LLM(model="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
print(llm.startup_metrics)
```

A typical result has the following structure (values are illustrative):

```json
{
  "initial_model_engine": {
    "sampling_warmup_seconds": 0.342,
    "attention_warmup_seconds": 2.911,
    "general_warmup_seconds": 0.387,
    "autotuner_warmup_seconds": 0.041,
    "mamba_hybrid_warmup_seconds": 0.000,
    "ctx_cuda_graph_warmup_seconds": 0.480,
    "ctx_cuda_graph_capture_seconds": 0.320,
    "post_ctx_cuda_graph_capture_warmup_seconds": 0.110,
    "gen_cuda_graph_warmup_seconds": 0.566,
    "gen_cuda_graph_capture_seconds": 0.950,
    "dg_paged_mqa_warmup_seconds": 0.000,
    "cute_dsl_radix_topk_warmup_seconds": 0.000,
    "memory_pool_prepopulation_seconds": 0.094,
    "kv_cache_cleanup_seconds": 0.194,
    "total_warmup_seconds": 5.485
  },
  "final_model_engine": {
    "sampling_warmup_seconds": 0.291,
    "attention_warmup_seconds": 0.057,
    "general_warmup_seconds": 0.492,
    "autotuner_warmup_seconds": 0.046,
    "mamba_hybrid_warmup_seconds": 0.000,
    "gen_cuda_graph_warmup_seconds": 0.599,
    "gen_cuda_graph_capture_seconds": 0.991,
    "dg_paged_mqa_warmup_seconds": 0.000,
    "cute_dsl_radix_topk_warmup_seconds": 0.000,
    "memory_pool_prepopulation_seconds": 0.097,
    "kv_cache_cleanup_seconds": 1.657,
    "total_warmup_seconds": 4.230
  },
  "py_executor": {
    "config_and_checkpoint_loader_initialization_seconds": 0.004,
    "model_engine_creation_seconds": 1.554,
    "sampler_creation_seconds": 1.195,
    "initial_kv_cache_creation_seconds": 0.025,
    "speculative_decoding_resource_manager_creation_seconds": 0.000,
    "speculative_drafter_creation_seconds": 0.000,
    "initial_py_executor_creation_seconds_for_kv_cache_estimation": 5.766,
    "kv_cache_capacity_configuration_seconds": 0.075,
    "final_kv_cache_creation_seconds": 0.057,
    "final_py_executor_creation_seconds": 4.459,
    "worker_start_seconds": 0.000,
    "total_py_executor_creation_seconds": 13.373
  },
  "model_loader": {
    "checkpoint_preparation_seconds": 0.719,
    "weight_population_seconds": 0.272,
    "checkpoint_finalization_seconds": 0.031,
    "post_load_processing_seconds": 0.004,
    "total_model_loading_seconds": 1.545
  }
}
```

Some of the timing metrics may not appear or may show as a very small value if the corresponding codepath is not executed, e.g.
if the prefill CUDA graphs are not enabled, its related metrics "...ctx_cuda_graph..." will not appear.

The `py_executor` property contains the timed scopes in `create_py_executor()`, which creates the [PyExecutor](../developer-guide/overview.md).

| PyExecutor metric | Scope |
|-----------------|-------|
| `config_and_checkpoint_loader_initialization_seconds` | Initialize the model config and checkpoint loader. |
| `model_engine_creation_seconds` | Construct the main model engine, which includes loading model weights. |
| `guided_decoder_creation_seconds` | Construct guided-decoding resources. |
| `sampler_creation_seconds` | Construct the sampler. |
| `initial_kv_cache_creation_seconds` | Construct the temporary KV cache used to estimate final capacity. |
| `speculative_decoding_resource_manager_creation_seconds` | Construct the speculative-decoding resource manager. |
| `speculative_drafter_creation_seconds` | Construct the speculative drafter. |
| `initial_py_executor_creation_seconds_for_kv_cache_estimation` | Construct the temporary PyExecutor for KV cache capacity estimation, which includes the initial model engine warmup. |
| `kv_cache_capacity_configuration_seconds` | Profile an eligible multimodal encoder before temporary executor allocation, then determine final KV cache capacity from the temporary executor and available memory. Includes both profiling phases when the encoder probe runs. |
| `final_kv_cache_creation_seconds` | Construct the final KV cache retained for serving. |
| `final_py_executor_creation_seconds` | Using the final KV cache, construct the final PyExecutor retained for serving, which includes the final model engine warmup. |
| `worker_start_seconds` | Start the final PyExecutor worker. |
| `total_py_executor_creation_seconds` | Total time for the `create_py_executor()` call, including all applicable scopes above. |

The two model-engine properties contain times for various `ModelEngine` warmup stages.
`initial_model_engine` measures the timings for the initial model engine creation as part of the
`py_executor.initial_py_executor_creation_seconds_for_kv_cache_estimation` timing.
Likewise, `final_model_engine` measures the timings for the final model engine creation as part of
the `py_executor.final_py_executor_creation_seconds` timing.

Each model-engine property contains the warmup scopes below. Which scopes appear depends on the model
and configuration; for example, encoder-decoder and context-parallel configurations can skip some
stages.

| Model-engine metric | Scope |
|---------------------|-------|
| `sampling_warmup_seconds` | Warm up sampling kernels and run `torch.compile()` on sampling operators. |
| `attention_warmup_seconds` | Warm up the attention backend and kernels. |
| `general_warmup_seconds` | Prepare and warm up general input shapes and release temporary workspaces. |
| `autotuner_warmup_seconds` | Run kernel autotuning warmup. |
| `mamba_hybrid_warmup_seconds` | Warm up Mamba hybrid kernels, when applicable. |
| `gen_cuda_graph_warmup_seconds` | Run the warmup-only pass for generation and mixed encoder-decoder CUDA graphs, including LoRA autotuning and pipeline-parallel cache synchronization and cleanup. |
| `gen_cuda_graph_capture_seconds` | Capture generation and mixed encoder-decoder CUDA graphs for serving. |
| `ctx_cuda_graph_warmup_seconds` | Warm up prefill forwards before CUDA graph capture. |
| `ctx_cuda_graph_capture_seconds` | Capture prefill CUDA graphs. |
| `post_ctx_cuda_graph_capture_warmup_seconds` | Warm up prefill logits buffers with many requests after CUDA graph capture. |
| `dg_paged_mqa_warmup_seconds` | Warm up DeepGEMM paged-MQA metadata, when applicable. |
| `cute_dsl_radix_topk_warmup_seconds` | Warm up the CuTe DSL radix top-k kernel, when applicable. |
| `memory_pool_prepopulation_seconds` | Prepare maximum-shape requests and pre-populate the memory pool. |
| `kv_cache_cleanup_seconds` | Check and clear invalid KV cache values produced during warmup. |
| `total_warmup_seconds` | Complete model-engine warmup, including KV cache cleanup. |

The `model_loader` property contains timings for loading the main LLM weights, including
`checkpoint_finalization_seconds` for checkpoint-session synchronization and cleanup after weight population.
If a draft model is used, additional fields `draft_checkpoint_preparation_seconds`,
`draft_weight_population_seconds`, and `draft_checkpoint_finalization_seconds` will appear.
A `draft_model_loader` property appears when a user-provided drafter exposes a `draft_model_engine`.
The `py_executor.model_engine_creation_seconds` timing includes the total `model_loader` timing.

| Metric | Description |
|--------|-------------|
| `checkpoint_preparation_seconds` | Time spent warming up, parsing and preparing checkpoint tensors for the model. Checkpoint format `MX` can populate model storage directly during this phase. |
| `weight_population_seconds` | Time spent copying prepared checkpoint tensors into model parameters on GPUs. It can be absent with checkpoint format `MX`, which populates the weights during the checkpoint preparation phase. |
| `checkpoint_finalization_seconds` | Time spent finalizing the checkpoint session after weight population. This includes loader-specific synchronization and cleanup. |
| `draft_checkpoint_preparation_seconds` | Checkpoint preparation time for draft weights loaded as part of the model loader. |
| `draft_weight_population_seconds` | Weight population time for draft weights loaded as part of the model loader. |
| `draft_checkpoint_finalization_seconds` | Checkpoint finalization time for draft weights loaded as part of the model loader. |
| `post_load_processing_seconds` | Time spent in format-specific hooks and model finalization, including post-load weight transformation, quantization, memory cleanup and other work. |
| `total_model_loading_seconds` | Overall model loading interval, from loading and validating the checkpoint configuration to the end of post-load processing. It includes the named phases above. |

For the prototype checkpoint I/O policy `model_streamer`, the weights are streamed from storage to GPU directly via [Model Streamer](https://github.com/dsx-ai-factory/model-streamer). We use `weight_population_seconds` to cover the total streaming time and set `checkpoint_preparation_seconds` and `checkpoint_finalization_seconds` to 0.

`trtllm-serve` exposes the same rank-0 payload in the `startup_metrics` field of the
`GET /server_info` response:

```console
curl http://localhost:8000/server_info
```

```json
{
  "startup_metrics": {
    "model_loader": {
      "total_model_loading_seconds": 1.545,
      ...
    }
  }
}
```

### Capturing Generation CUDA Graphs in One Pass (Prototype)

By default the model engine captures its generation CUDA graphs in two passes: the warmup-only pass
runs every graph shape once, so that shared buffers such as the attention workspace reach their
largest size before any graph bakes in their addresses, and the capture pass then warms up and
captures each shape. Setting `TLLM_CUDA_GRAPH_SKIP_WARMUP_PASS=1` on every rank lets the final model
engine skip the warmup-only pass:

- Each shape still runs one eager warmup forward right before its capture. These forwards keep the
  warmup MoE communication timeouts, each capture uses the serving ones, and the ranks line up
  before each graph's first replay.
- After the last capture, every rank checks that no captured graph's top-level attention or
  speculative-decoding metadata tensor was reallocated, and the ranks agree on the result. If one
  was on any rank, every rank discards the graphs and captures them again with both passes, so a
  fallback costs one extra capture pass and logs a warning.
- The check does not see other buffers, such as module buffers or tensors nested in the metadata.
  Such a buffer that a smaller shape regrows after a larger shape's capture goes unnoticed, so
  compare a model's outputs with and without the switch before relying on it.
- The switch is ignored, with a warning, for LoRA CUDA graphs, FlashInfer MXFP8 decode GEMMs that
  need autotuning, `TLLM_CUDA_GRAPH_GEMM_TUNING=1` on a single rank, encoder-decoder models, DWDP
  and pipeline parallelism, and when not every rank sets it. The KV cache estimation executor
  always uses both passes, so the KV cache size does not depend on the switch.
- With the switch, the final model engine's `gen_cuda_graph_capture_seconds` includes each shape's
  eager warmup forward and, after a fallback, the discarded pass; `gen_cuda_graph_warmup_seconds`
  then covers only a fallback's warmup-only pass.

### Skipping the Capture Pass's Eager Forwards (Prototype)

Setting `TLLM_CUDA_GRAPH_SKIP_CAPTURE_PASS_EAGER_FWD=1` keeps both passes but drops the eager
forward that the capture pass runs right before each shape's capture, in the KV cache estimation
executor and the final one alike, since the warmup-only pass already ran every shape. A capture
still runs one when that pass did not run the kernels the capture will: when it ran in the
autotuner's tuning mode (LoRA CUDA graphs), or when the ranks' agreement at its end still changed
some of the tactics it tuned. It also runs one on every rank when a rank of the forward group runs
without the switch, when only some of the ranks tune FlashInfer MXFP8 decode GEMMs (the optional
FlashInfer op is missing on the others), or when the ranks cannot agree on skipping it (DWDP).

- The switch is an alternative to `TLLM_CUDA_GRAPH_SKIP_WARMUP_PASS=1`: the model engine raises an
  error at construction when both are set.
- A component that rebuilds its state in the eager forward rather than when the batch is prepared
  would capture stale state without that forward, so compare a model's outputs with and without the
  switch before relying on it.

## Unified Cache for Compiled Artifacts

Set `TRTLLM_CACHE_DIR` before importing TensorRT-LLM to place its compiled
artifact caches under a single root. TensorRT-LLM supplies the following
defaults. Except for the isolation behavior described below, an individually
configured environment variable takes precedence.

| Environment variable | Default cache path | Default under `TRTLLM_CACHE_DIR` |
|----------------------|--------------------|------------------------------------|
| `TLLM_AUTOTUNER_CACHE_PATH` | Disabled | `autotuner/cache.json` |
| `TORCHINDUCTOR_CACHE_DIR` | `/tmp/torchinductor_$USER` | `inductor` |
| `TRITON_CACHE_DIR` | `$HOME/.triton/cache` | `triton` |
| `TORCH_EXTENSIONS_DIR` | `$HOME/.cache/torch_extensions` | `torch_extensions` |
| `FLASHINFER_WORKSPACE_BASE` | `$HOME/.cache/tensorrt_llm/flashinfer/rank-N` in MPI workers (see below), `$HOME/.cache/flashinfer` otherwise | `flashinfer/rank-N` in MPI workers, `flashinfer` otherwise |
| `CUTE_DSL_CACHE_DIR` | `/tmp/$USER/cutlass_python_cache` | `cute_dsl` |
| `DG_JIT_CACHE_DIR` | `$HOME/.deep_gemm` | `deep_gemm` |
| `TLLM_JIT_SHARE_DIR` | Not set: `/tmp/tllm-jit-<uid>/<launch>` for a launch of several processes per node (see below) | Not set (one directory per launch, see below) |
| `TRTLLM_DG_CACHE_DIR` | Disabled | `trtllm_deep_gemm` |
| `TRTLLM_GEN_JIT_CACHE_DIR` | `$HOME/.cache/trtllm-gen` | `trtllm_gen` |
| `CUDA_CACHE_PATH` | `$HOME/.nv/ComputeCache` | `cuda` |

The TRTLLM-Gen FMHA JIT cache reuses NVRTC-compiled kernels across processes by
default. Set `TRTLLM_TG_JIT_CACHE_ENABLE=0` before launch to disable it. The key
includes the Gen build signature, CUDA and CUTLASS version headers, and the NVRTC
version. In-place edits of headers can leave the key unchanged and cause stale
cache hits. Entries contain executable GPU code, so only trusted accounts may
modify them or redirect the cache path through its parent directories or
symlinks. Cross-account reuse requires granting read access. Cache cleanup is
manual. Stop processes using the cache, then delete the effective cache
directory or delete a single signature subdirectory.

**Important note**: while some of the caches controlled by `TRTLLM_CACHE_DIR`
are enabled and persisted by default (e.g., `FLASHINFER_WORKSPACE_BASE`),
others are disabled or with a path defaulting to `/tmp` (e.g., `CUTE_DSL_CACHE_DIR`
or `TLLM_AUTOTUNER_CACHE_PATH`). These caches are not validated for sharing
across model instances or long-term persistence, which may lead to errors 
and other unintended behavior. As such, we recommend using distinct 
`TRTLLM_CACHE_DIR` caches for different models, and invalidating them anytime 
a component in the software stack changes.

TensorRT-LLM can also keep the results of `cute.compile`, which the CuTe DSL does not cache,
so that later processes and ranks load the CuTe DSL kernels they need instead of compiling
them again. Set `TRTLLM_CUTE_DSL_CACHE_DIR` to a directory before importing TensorRT-LLM to
turn this on. `TRTLLM_CACHE_DIR` does not set it, because the cache hooks CuTe DSL internals
and its directory only grows: nothing prunes it, and kernels whose generated names carry a
per-process value add an entry on every launch. An entry is keyed on everything the compile
reads: the traced kernel, the compile pipeline and options, the CuTe DSL build, the target
architecture and the call's TVM-FFI signature, so a changed kernel or toolchain compiles anew.
Entries run as compiled code, so only trusted users may write to the directory.

Use a file system that supports `flock` across all processes that share `TRTLLM_CUTE_DSL_CACHE_DIR`.
Each new lock file uses mode `0600` and sits beside its entry as `.<filename>.lock`.
After five seconds of lock contention, the process uses a local result and skips that cache write.

MLIR reads do not require a lock. After a miss, a process locks the entry and checks again before it compiles.
If another account owns the lock file or the file system lacks `flock`, multiple processes can compile
the same entry. Each process can still replace the single MLIR file atomically.

One lock protects both files of each exported kernel (`.json` and `.o`).
Without that lock, the process skips both loading and exporting the pair.
When you copy a cache to read-only storage, include the hidden `.<name>.o.lock` files.
You can also create empty, readable lock files before you mount the copy read-only.

Use separate cache directories for versions that follow different locking rules.
If you use `fork` without `exec`, start long-lived child processes before any thread uses the cache.
Otherwise, an inherited descriptor can keep the lock until the child exits.
Keep the lock files in place while processes use the cache.
After all processes stop, you can delete abandoned `.tmp.<pid>.<hex>`, `*.part.o` and `*.part` files.

`TRTLLM_CACHE_DIR` supplies paths for component caches.
It does not enable this separate CuTe DSL cache or provide shared eviction.
Each cache creates its directory when needed. TensorRT LLM forwards the configured values
to dynamically spawned MPI workers.

Set `TRTLLM_LOCAL_CACHE_DIR=<path>` before importing TensorRT-LLM to isolate
`TRITON_CACHE_DIR` and `TORCHINDUCTOR_CACHE_DIR` per worker on node-local disk.
Each worker claims an exclusive `flock`-protected `worker-<N>/{triton,inductor}`
slot under `<path>` (or `<path>/trtllm_local_cache_<uid>` when `<path>` is a
sticky directory such as `/tmp`). Slots are reused across launches once earlier
workers exit, and compiler subprocesses inherit the resolved paths. Explicit
`TRITON_CACHE_DIR` and `TORCHINDUCTOR_CACHE_DIR` settings take precedence; when
`TRTLLM_CACHE_DIR` is also set, the other unified caches continue to resolve
under `TRTLLM_CACHE_DIR`. When you set `TRTLLM_KERNEL_CACHE_DIR`, these two
caches use its directories, and TensorRT-LLM claims no slot for them.
The local root must be owned by the user, not group-
or world-writable (`0700`, created automatically when absent or under a sticky
directory), on an executable mount, and under trusted ancestors; otherwise
TensorRT-LLM warns and falls back to the default or `TRTLLM_CACHE_DIR` paths.
Spawned MPI pool and Ray workers drop the parent's auto-managed paths so each
worker claims its own local slot while preserving explicit overrides.
When you also set `TRTLLM_CACHE_DIR` without setting `TRITON_CACHE_DIR`, each
importing process seeds its local slot from `<TRTLLM_CACHE_DIR>/triton`.
Seeding copies valid entries older than 60 s (Triton metadata, UTF-8 IR text,
and ELF binaries) into the slot and promotes them into `<local_root>/.seed/`.
Later `worker-<N>/triton` slots hard-link provenance-matched files from
`.seed/` and write only their own group manifests. Seeding enforces a
cooperative 300 s limit, keeps 512 MiB free, and stops on disk-full errors. Seeding stops admitting new entries once unique Triton bytes across `.seed/`
and all `worker-*/triton` slots (including prior compilations and staging
files) reach 1 GiB. This limit gates seed admissions only, not new Triton
compilations, so size local disk for both seeded and compiled caches. Reserve
at least 1.5 GiB locally for seeded files and free headroom, plus space for
each slot's newly compiled caches. Set `TRTLLM_MPI_IDENTITY_TIMEOUT` above the
seed time plus worker startup when running `MpiPoolSession(wait_shutdown=True)`
with a large shared cache. At startup, each importing process records existing
completion markers (`__grp__*.json` or standalone binaries) and publishes only
new or marker-replaced entries every 60 s. This suppresses unchanged leftovers
and child-only edits, while an external marker replacement can still publish a
reused key. At clean Python exit, it runs one best-effort pass without the 5 s
limit and waits up to 5 s. Forced kills such as `SIGKILL` or `ray.kill()` skip
that exit pass and rely on the 60 s passes. Publishing uses atomic renames in
random key order, stops on target-wide read-only or permission errors, and
replaces empty shared key directories older than 60 s. Published manifests
store the configured absolute `<TRTLLM_CACHE_DIR>/triton` path, so keep that
alias pointing to the same backing store while publishers run. Direct readers
without `TRTLLM_LOCAL_CACHE_DIR` must resolve that exact path or common
symlink. Each writer cleans its own `.trtllm.*` temp directory; remove
abandoned shared temp directories during maintenance after all writers stop.
Seeded entries, including native `.so` modules and cubins, run as code in each
process, so only trusted accounts may write to `<TRTLLM_CACHE_DIR>/triton`.
Seeded files stay in `.seed/` and `worker-<N>/triton` until you delete them. To
disable shared Triton seeding and publishing, unset `TRTLLM_CACHE_DIR` or set
`TRITON_CACHE_DIR` explicitly. Unsetting `TRTLLM_CACHE_DIR` disables its other
cache defaults, and setting `TRITON_CACHE_DIR` disables the local Triton slot.

Configuring `TRTLLM_DG_CACHE_DIR`, either directly or through
`TRTLLM_CACHE_DIR` or `TRTLLM_KERNEL_CACHE_DIR`, also defaults
`TRTLLM_DG_JIT_DUMP_CUBIN` to `1` so its
NVRTC-generated cubins are persisted. An explicitly configured dump setting
still takes precedence. See the
[DeepGEMM environment variables](source:examples/models/core/deepseek_v3/README.md#deepgemm)
for details.

Set `TLLM_JIT_SHARE_DIR` to a directory that every process of a launch can see
(on a multi-node launch, a shared file system; use a fresh directory per
launch) to build each DeepGEMM and CuTe DSL kernel that warmup tunes once
across the processes: the first process to claim a kernel builds it, and the
others load the result. Unless `DG_JIT_CACHE_DIR` is set, it also places
DeepGEMM's disk cache in `<TLLM_JIT_SHARE_DIR>/deep_gemm`, ahead of the
`TRTLLM_CACHE_DIR` default. Every process runs the kernels it finds there, so
the directory must belong to you and other users must not be able to write to
it (group members who can write to it must be trusted); otherwise TensorRT-LLM
ignores the setting with a warning. A process waits for another process's build
at most `TLLM_JIT_SHARE_WAIT_S` seconds (default 60) and then builds the kernel
itself, as it does whenever the directory cannot be used.
`TLLM_JIT_SHARE_LOG=1` records each kernel in `<TLLM_JIT_SHARE_DIR>/log`.

Without `TLLM_JIT_SHARE_DIR`, the processes of a launch that run on one node share their
builds this way by default, through `/tmp/tllm-jit-<uid>/<launch>` on the node's local disk.
This applies to a launch of several processes per node that its launcher names: a PMIx
namespace, a Slurm job step, a torchrun run (`--rdzv_id` or `--standalone`), or a DWDP
rendezvous. That directory leaves DeepGEMM's disk cache where it is, and launch directories
whose processes have all exited are removed after six hours.
`TLLM_JIT_SHARE_DEFAULT=0` turns the default directory off. Where it cannot be used (another
user can write to `/tmp/tllm-jit-<uid>`, or no launcher names the launch), each process builds
its kernels itself and logs why once.

During the memory-profiling warmup, ops that opt in build their JIT kernels ahead, in
parallel, on worker processes of each rank (KernelBuilder). The workers start only while the
rank's GPU keeps 8 GiB free, and stop when the warmup ends.
`TLLM_KERNEL_BUILDER_WORKERS` caps the workers of a rank (default: its share of the CPUs, up
to 8). A worker that does not reply to a build within `TLLM_KERNEL_BUILDER_BUILD_TIMEOUT_S`
seconds (default 900; `0` waits without a limit) is stopped, and that kernel builds where it is
first used. `TLLM_KERNEL_BUILDER=0` starts no worker and turns the default sharing directory off:
every kernel then builds where it is first used.

Note that, when `TRTLLM_CACHE_DIR` is set, the FlashInfer workspace isolation
mechanism described below still applies. This will prevent race conditions
during cache read/writes, at the cost of limiting cache sharing. To disable
workspace isolation, either set `TRTLLM_FLASHINFER_WORKSPACE_PER_PROCESS=0`,
or set `FLASHINFER_WORKSPACE_BASE` to a different path from the one assigned
under `TRTLLM_CACHE_DIR`.

Ray workers treat `DG_JIT_CACHE_DIR` equal to
`<TRTLLM_CACHE_DIR>/deep_gemm` as unified-cache-managed and isolate it by rank
and GPU, even when that value was set explicitly. Other explicit values are
preserved. Set `TRTLLM_DEEP_GEMM_CACHE_PER_PROCESS=0` to preserve and share the
unified path.

### Reusable Kernel Cache

Set `TRTLLM_KERNEL_CACHE_DIR` before importing TensorRT-LLM to keep the JIT
kernels that TensorRT-LLM processes build in one directory, which later
processes, including those of other TensorRT-LLM versions, reuse. It holds only
the caches whose keys cover what a kernel was built from:

| Environment variable | Path under `TRTLLM_KERNEL_CACHE_DIR` |
|----------------------|--------------------------------------|
| `TRTLLM_CUTE_DSL_CACHE_DIR` | `trtllm_cute_dsl` |
| `TRITON_CACHE_DIR` | `triton` |
| `TORCHINDUCTOR_CACHE_DIR` | `inductor` |
| `FLASHINFER_WORKSPACE_BASE` | `flashinfer`, and `flashinfer/rank-N` in `trtllm-llmapi-launch` ranks and MPI workers |
| `CUDA_CACHE_PATH` | `cuda` |
| `TRTLLM_GEN_JIT_CACHE_DIR` | `trtllm_gen/<digest>` |
| `DG_JIT_CACHE_DIR` | `deep_gemm/<digest>`, and `deep_gemm/<digest>-nvcc-<NVCC digest>` with NVCC variables or another toolkit |
| `TRTLLM_DG_CACHE_DIR` | `trtllm_deep_gemm/<digest>`, and `trtllm_deep_gemm/<digest>-nvcc-<NVCC digest>` with NVCC variables or another toolkit |
| `MINFER_FMHA_CACHE_DIR` | `minfer_fmha/<digest>`, and `minfer_fmha/<digest>-nvcc-<NVCC digest>` with NVCC variables or another toolkit |
| `PYTORCH_KERNEL_CACHE_PATH` | `torch_kernels` |

`TRTLLM_DG_CACHE_DIR` holds the DeepGEMM kernels of the TensorRT-LLM library
for SM90, and `MINFER_FMHA_CACHE_DIR` the JIT builds of the MiniMax-M3 sparse
attention. `PYTORCH_KERNEL_CACHE_PATH` holds the NVRTC kernels of PyTorch.
TensorRT-LLM makes its directory, as PyTorch caches them only in a directory
that exists. The keys of the TRTLLM-Gen, DeepGEMM and MiniMax-M3 caches do not
cover all of their sources, so `<digest>` names these sources in the installed
wheel, from the SHA-256 values in its `RECORD`. Without a `RECORD`, as after a
source or editable install, these caches are left out. Two caches are also left
out when a variable is set that changes their builds, but that no key names:
`TRTLLM_DG_NVCC_COMPILER` for `TRTLLM_DG_CACHE_DIR`, and `CUTLASS_ROOT` or
`CUTLASS_PATH` for `MINFER_FMHA_CACHE_DIR`. FlashInfer, DeepGEMM and the
MiniMax-M3 builds compile with NVCC, which also reads `NVCC_PREPEND_FLAGS`,
`NVCC_APPEND_FLAGS` and `NVCC_CCBIN`. With one of these NVCC variables set, the
DeepGEMM and MiniMax-M3 directories also name a digest of them
(`<NVCC digest>`). The `fmha_sm100` builds of MiniMax-M3, and the DeepGEMM of
the TensorRT-LLM library with `TRTLLM_DG_JIT_USE_NVCC=1`, run the NVCC of
`CUDA_HOME`, or else the one on `PATH`. An NVCC that is not in `/usr/local/cuda`
also gives such a digest, of its toolkit and of the `version.json` of the
toolkit. When the toolkit has no `version.json`, the digest names the NVCC file
instead. The `prefill_bf16x` builds of
MiniMax-M3 key their toolchain themselves. TensorRT-LLM also defines
`TRTLLM_FLASHINFER_INPUTS` in `FLASHINFER_EXTRA_CFLAGS` and
`FLASHINFER_EXTRA_CUDAFLAGS`, as a digest of the NVCC variables and of the
installed FlashInfer and TVM FFI files. Ninja then rebuilds a FlashInfer build
that other NVCC variables or other installed files made.

Each of these caches uses the first directory that applies:

1. The value of its variable, when you set it.
2. Its directory in `TRTLLM_KERNEL_CACHE_DIR`.
3. For Triton and Inductor, a per-worker directory of `TRTLLM_LOCAL_CACHE_DIR`.
4. For `DG_JIT_CACHE_DIR`, the `deep_gemm` directory of a `TLLM_JIT_SHARE_DIR`
   that you set.
5. Its directory in `TRTLLM_CACHE_DIR`.
6. The default directory of the library.

A value that TensorRT-LLM gave a variable in a parent process, in the steps 2
to 5, follows the `TRTLLM_KERNEL_CACHE_DIR` of the process.
`TRTLLM_KERNEL_CACHE_MANAGED` lists the values of step 2.
`TRTLLM_KERNEL_CACHE_EXPLICIT` lists the values of step 1 that the environment
overrides of an MPI pool gave. A FlashInfer
workspace `rank-N` that `trtllm-llmapi-launch` or an MPI pool locked for the
process stays. An empty value counts as unset. `TRTLLM_CACHE_DIR` still
supplies the other caches, such as the AutoTuner's, whose results apply only to
the setup that tuned them. The `tensorrt_llm.kernel_cache.CacheLayout` class
gives these directories to each process, and also to `load`, `store`, MPI pools
and `trtllm-llmapi-launch`.

The `tensorrt_llm.kernel_cache` commands share the directory between jobs
through a store directory:

```bash
python3 -m tensorrt_llm.kernel_cache load --store /path/to/store --dir /tmp/kernel_cache
export TRTLLM_KERNEL_CACHE_DIR=/tmp/kernel_cache
# ... run TensorRT-LLM ...
python3 -m tensorrt_llm.kernel_cache store --store /path/to/store --dir /tmp/kernel_cache \
    --name 42-my-run --scope my-job --node-index 0
```

The store keeps one pool of kernels for all the jobs that use it, whatever they
run and on whichever node, as the units that one build makes, such as a Triton
kernel's directory. `load` copies every unit that suits the node, checking the
SHA-256 of each file, and prints `warm:<name>`, where `<name>` is the newest run
that added units; with none, it leaves the directory empty and prints `cold`.
`load` and `store` leave out a cache whose processes use a directory outside
`--dir`, in the order above.
When `load` copies FlashInfer builds, it sets the mtime of the installed files
of FlashInfer and TVM FFI that match their `RECORD` to 2000-01-01, so that
Ninja does not build the copies again. After that
change, each process that imports TensorRT-LLM examines its FlashInfer
workspace, also without `TRTLLM_KERNEL_CACHE_DIR`. Each build there that is
older than the `RECORD` of FlashInfer or TVM FFI gets an mtime before
2000-01-01. Ninja then builds it again. A directory that `load` made after the
install, for the same files of FlashInfer and TVM FFI, keeps its builds. They
are the copies of that load, or newer builds. The nearest directory that `load`
made decides. Other workspaces and the installed files keep their mtimes.
`store` adds the units that the pool lacks, each file once by its SHA-256, and
lists which units of the pool the job read, apart from the records that `load`
reads. It does not add again a unit that the job loaded and that a prune or a
quarantine removed since, and it does not add a unit when it cannot tell whether
`load` copied its files. A library can move the mtime of a file that it only
reads, as DeepGEMM does; `store` then compares the unit's contents with those
that `load` copied. It stores no units of a cache when it cannot list a
directory of that cache. It adds a build of `MINFER_FMHA_CACHE_DIR` only when
the `.ninja_log` of the build shows that Ninja finished each output that exists.
Processes use such a build without Ninja. Of the files that `load` found missing or damaged,
`store` writes again those that the job built with the same contents, and
removes the other damaged ones; it removes nothing else. Run `store` once every
process that uses the directory has exited, since a process that still runs can
leave a file half written.
`prune` removes the units that no job added or read
in the last 10 days (`--keep-days`), for every GPU and library version, at most
once an hour. `store` finds the reads by the access times of the files in
`--dir`. Where reads do not change them, as with `noatime`, `prune` removes each
unit 10 days after a job added it.
It also removes the units whose files are missing, which a later
`store` can add again, and quarantined records after 10 days. Nothing else
removes units, so run `prune` after `store`,
for example at the end of each job that stores. Jobs can load, store and prune at
the same time without locks: files appear whole by link or rename and never
change. `prune` removes a file only after no record named it for a day, so a load
that started before the prune still finds it. It also puts back a file that a
`store` names while the prune removes it. Units are kept apart by GPU
architecture and Python ABI, and each cache's units also by what its own keys
leave out. These are the CUDA version, the GPU driver for the CUDA cache, and the
versions of the JIT libraries that build them (PyTorch, Triton, FlashInfer, TVM
FFI and the CuTe DSL). For FlashInfer and TVM FFI, they are also the files that
the `RECORD` of each installed wheel lists, as two builds of one version can
differ. `quarantine --name <run>` keeps later loads from using the units that the
jobs of a run added, for any GPU and version, for instance after a failure that
they may have caused. Give every job the same `--dir`, since some caches record absolute
paths. Put it in a file system that is private to the job, such as the `/tmp` of
a container for each job. `load` replaces a directory that an earlier `load`
made, also while another job on the host uses it.
The pool contains executable GPU code: `load` refuses files that another
user owns or can write to, and only trusted users may write to the store.
`python3 -I <path of tensorrt_llm/kernel_cache.py>` runs the same commands
without importing TensorRT-LLM.

### Launcher process ownership

The rank-0 `trtllm-llmapi-launch` shell starts a small Python guard for the MPI
communication server, task, and shutdown helper. Each guard owns a separate
process group and monitors the shell, so killing only the shell with `SIGKILL`
under plain `mpirun` still triggers cleanup of those groups. Startup registration
finishes before a command can run. Guards also clean remaining group members
when the command exits, then return its original exit status.

Cleanup sends `SIGTERM`, followed by `SIGKILL` after
`TLLM_LLMAPI_LAUNCH_TERM_GRACE_SECONDS` (default 5 seconds). This covers descendants
that remain in their inherited process group. A command that deliberately
creates a separate session or process group must manage those processes itself;
killing a guard independently also requires the job's scheduler/container to
reclaim its workload.

### Remote MPI shutdown timeouts

Configure these settings together when using `trtllm-llmapi-launch`:

| Setting | Default | Scope |
| --- | --- | --- |
| `TLLM_MGMN_SHUTDOWN_GRACE_SECONDS` | 60 seconds | Server budget for draining a failed batch or stopping the MPI world. Final session and shared-executor teardown use the remaining budget. |
| `TLLM_LLMAPI_LAUNCH_STOP_TIMEOUT` | 120 seconds | Launcher wait for the stop helper and server after the task exits. Also used separately for guard registration and for the task to exit naturally after a server failure. |
| `TLLM_LLMAPI_LAUNCH_TERM_GRACE_SECONDS` | 5 seconds | Additional cleanup grace between TERM and KILL for owned process groups. |

The server shutdown grace starts when it receives the stop request; an earlier
worker-failure deadline can shorten the remaining grace. The launcher also waits
for the stop helper's Python startup and `pyzmq` import before that request
can be sent. If the standalone helper is unavailable, the fallback imports
`tensorrt_llm` instead. Set the launcher stop timeout above the server grace by enough to
cover measured cold startup/import time, connection/send and queue cleanup, and
scheduling margin. The defaults leave 60 seconds of allowance; raising only the
server grace does not raise the launcher timeout.

For example, a 120-second server grace with a 180-second launcher timeout leaves
60 seconds for this overhead. This is an illustrative allowance: increase it if
cold or loaded nodes need more time.

If task-first shutdown exhausts the launcher budget, the launcher terminates
owned groups and returns 124 when the task succeeded; an existing nonzero task
status takes precedence. After a server-first failure, the launcher instead
preserves a naturally completed task's nonzero status, otherwise the server's
failure status. TERM-to-KILL cleanup is a separate phase. Launcher waits count
100 ms sleeps, so polling and scheduling overhead add time; these settings are
not a strict end-to-end wall-clock limit.

The launcher returns exit code 2 for invalid
`TLLM_LLMAPI_LAUNCH_STOP_TIMEOUT` or
`TLLM_LLMAPI_LAUNCH_TERM_GRACE_SECONDS` values; both require a positive integer
of at most six digits. A process-guard registration timeout also returns 124.
If registration of the stop helper fails after the task has exited, an existing
nonzero task status still takes precedence.

### Remote MPI batch ordering

The remote MPI server dispatches the next batch only after every future in the
previous batch has completed. Each batch runs exactly once on every rank, but
the task wrapper has no trailing barrier: an individual rank can finish or report
an error while its peers are still running. Cross-batch ordering is enforced by
the server; directly invoking the wrapper does not provide a collective
completion barrier.

### Disaggregated MPI leader failures

The disaggregated MPI leader uses the same remote MPI server. An asynchronous
worker failure is fatal to that server: it reports the worker error, stops
accepting new work, and keeps the error channel available until a stop request
or the original failure deadline. Final teardown can abort the MPI communicator
if its remaining grace expires. This does not restart the failed service.

The leader launches its proxy through an autonomous process guard. Normal leader
cleanup signals the guard; if the leader exits through `MPI_Abort` or is killed,
the guard detects parent death and cleans the proxy's inherited process group.
It allows 5 seconds between `SIGTERM` and `SIGKILL`. Descendants that create their
own session or process group still require separate ownership, as described
above. The Bash launcher's `TLLM_LLMAPI_LAUNCH_*` settings do not configure this
Python launcher.

### FlashInfer JIT workspaces for MPI workers

`trtllm-llmapi-launch` ranks and dynamically spawned `MpiPoolSession` workers,
single-rank and single-GPU ones included, isolate FlashInfer JIT workspaces by
default. Each process claims a locked,
persistent cache slot under `~/.cache/tensorrt_llm/flashinfer` that holds its
generated sources, compiled modules and downloaded FlashInfer artifacts, so
concurrent MPI processes never write to each other's compiler inputs while JIT
artifacts stay warm across launches. Set
`TRTLLM_FLASHINFER_WORKSPACE_PER_PROCESS=0` before invoking the launcher or
creating the LLM instance to disable this behavior.

Workspaces outside these slots, such as FlashInfer's default
`~/.cache/flashinfer`, are not reused. By default, each new slot downloads
and compiles FlashInfer artifacts again. On a host without network access,
pre-populate `FLASHINFER_CUBIN_DIR` and set `FLASHINFER_NO_DOWNLOAD=1`,
or set `TRTLLM_FLASHINFER_WORKSPACE_PER_PROCESS=0` to keep using the shared
workspace.

Downloaded TRTLLM-Gen FMHA kernel cubins are the exception: FlashInfer only
loads them and never compiles them, so ranks with persistent slots share them
through a `cubins` directory next to the slots. A rank looks a kernel cubin up
in its own slot, then in the shared directory, and downloads it only when
neither has it, publishing the download to the shared directory with an atomic
rename. Every cubin read from the shared directory is checked against its
SHA-256. Headers and other compiler inputs are never shared. Set
`TRTLLM_FLASHINFER_SHARED_CUBINS=0` to keep these cubins per-rank as well.

Persistent slots are not pruned automatically, so their count can grow with
peak job concurrency. When no TensorRT-LLM processes are using the cache, the
slots may be deleted safely; subsequent launches rebuild the removed JIT
artifacts.

If persistent workspace setup is unavailable, each process falls back to a
process-unique temporary workspace that is removed, artifacts included, when
the process exits.

An explicitly configured `FLASHINFER_WORKSPACE_BASE` takes precedence in both
launch modes: the processes share it. The same rules apply to the ranks of
`trtllm-llmapi-launch` and to the workers of an MPI pool
(`tensorrt_llm.kernel_cache.CacheLayout`). A workspace that TensorRT-LLM set in
a parent process is not explicit. Such a workspace is a value that the kernel
cache set, `$TRTLLM_CACHE_DIR/flashinfer`, or a slot of an outer launcher or
pool. Each process then locks a slot under the `flashinfer` directory of
`TRTLLM_KERNEL_CACHE_DIR`. Without `TRTLLM_KERNEL_CACHE_DIR`, the slots are in
the workspace that the kernel cache set, under `$TRTLLM_CACHE_DIR/flashinfer`,
or else under `~/.cache/tensorrt_llm/flashinfer`. Without slots
(`TRTLLM_FLASHINFER_WORKSPACE_PER_PROCESS=0`), the kernel cache of each process
sets `FLASHINFER_WORKSPACE_BASE` to the `flashinfer` directory of
`TRTLLM_KERNEL_CACHE_DIR`. Without `TRTLLM_KERNEL_CACHE_DIR`, the processes
share the workspace of the environment, or else `$TRTLLM_CACHE_DIR/flashinfer`.
A cache variable in the environment overrides of an MPI pool is explicit, also
when it has a value that TensorRT-LLM gives. An explicitly configured `FLASHINFER_CUBIN_DIR` is propagated
unchanged to every rank and is the way to share downloaded artifacts between
ranks; populate it before the multi-rank launch, either by installing the
`flashinfer-cubin` package matching `flashinfer-python` or with a single-rank
warm-up run, and set `FLASHINFER_NO_DOWNLOAD=1` so a missing artifact fails
instead of being downloaded concurrently into the shared directory.

#### Reusing compiled objects across slots

Set `TRTLLM_FLASHINFER_CCACHE=1` before importing TensorRT-LLM, then warm up
FlashInfer if needed. Reuse requires ccache 4.8 or later on an absolute `PATH`
entry and a writable cache. Each slot still links its own library.

Setting `CCACHE_DISABLE` or `FLASHINFER_NVCC_LAUNCHER` disables automatic reuse.
TensorRT-LLM also skips reuse for debug builds, line info, unknown flags or
nonempty `NVCC_PREPEND_FLAGS`, `NVCC_APPEND_FLAGS` or `NVCC_CCBIN`.

The object cache is `$TRTLLM_CACHE_DIR/flashinfer_ccache` (default
`~/.cache/tensorrt_llm/flashinfer_ccache`). Restrict write access to trusted
users for the cache, its parent directories and any configured remote storage.

For read-only access, use an explicit ccache launcher with `CCACHE_READONLY=1`
and a writable `CCACHE_TEMPDIR`. Have a trusted writer warm each module with
the same compiler, flags, namespace and backend.

For a clean build, start a new process with `TRTLLM_FLASHINFER_CCACHE=0`,
an empty `FLASHINFER_WORKSPACE_BASE` directory, no launcher and no prebuilt module.

## Tips and Troubleshooting

The following tips typically assist new LLM API users who are familiar with other APIs that are part of TensorRT-LLM:

### RuntimeError: only rank 0 can start multi-node session, got 1

  There is no need to add an `mpirun` prefix for launching single node multi-GPU inference with the LLM API.

  For example, you can run `python llm_inference_distributed.py` to perform multi-GPU on a single node.

### Hang issue on Slurm Node

  If you experience a hang or other issue on a node managed with Slurm, add prefix `mpirun -n 1 --oversubscribe --allow-run-as-root` to your launch script.

  For example, try `mpirun -n 1 --oversubscribe --allow-run-as-root python llm_inference_distributed.py`.

### MPI_ABORT was invoked on rank 1 in communicator MPI_COMM_WORLD with errorcode 1.

  Because the LLM API relies on the `mpi4py` library, put the LLM class in a function and protect the main entrypoint to the program under the `__main__` namespace to avoid a [recursive spawn](https://mpi4py.readthedocs.io/en/stable/mpi4py.futures.html#mpipoolexecutor) process in `mpi4py`.

  This limitation is applicable for multi-GPU inference only.

### Cannot quit after generation

  The LLM instance manages threads and processes, which may prevent its reference count from reaching zero. To address this issue, there are two common solutions:
  1. Wrap the LLM instance in a function, as demonstrated in the quickstart guide. This will reduce the reference count and trigger the shutdown process.
  2. Use LLM as a context manager, with the following code: `with LLM(...) as llm: ...`, the shutdown method will be invoked automatically once it goes out of the `with`-statement block.

### Remote MPI shutdown

After the task exits, `trtllm-llmapi-launch` sends the authenticated stop request
with a standalone helper. The helper imports `pyzmq`, but does not import
TensorRT-LLM or initialize MPI. It waits for an authenticated acknowledgment and
retries on a fresh connection if the server has not accepted the request. Each
of up to 300 attempts waits one second for the acknowledgment; socket close
discards unsent messages without waiting. The acknowledgment confirms receipt,
not completion of worker shutdown. The launcher supervises the helper and server
using the shutdown budgets described above, including helper startup. Its
120-second default stop timeout can end the helper before all 300 attempts run.

The launcher resolves symlinks before locating the helper beside the launcher
file. If resolution fails or the helper is missing or unreadable, it logs a
warning and uses
`python3 -m tensorrt_llm.llmapi.mgmn_leader_node --action stop`. This fallback
imports TensorRT-LLM and can take longer to start. A failure after the helper
starts is reported directly and does not trigger the fallback.

After a task-first exit, a nonzero task status takes precedence over stop or
server failures. The helper returns `1` if its attempts finish without an ACK;
the launcher reports that failure and cleans up its owned processes. It skips
the stop helper if the server has already exited. Server-first failures and
shutdown timeouts retain the supervisor behavior described above. The module
stop command uses the same acknowledged protocol and unacknowledged exit code.

### Single node hanging when using `docker run --net=host`

The root cause may be related to `mpi4py`. There is a [workaround](https://github.com/mpi4py/mpi4py/discussions/491#discussioncomment-12660609) suggesting a change from `--net=host` to `--ipc=host`, or setting the following environment variables:

```bash
export OMPI_MCA_btl_tcp_if_include=lo
export OMPI_MCA_oob_tcp_if_include=lo
```

Another option to improve compatibility with `mpi4py` is to launch the task using:

```bash
mpirun -n 1 --oversubscribe --allow-run-as-root python my_llm_task.py
```

This command can help avoid related runtime issues.

### Multi-node hanging in OpenMPI TCP broadcast on multi-NIC hosts

When launching multi-node MPI jobs with OpenMPI `--mca pml ob1 --mca btl self,tcp` on hosts that expose multiple IP interfaces (such as secondary RoCE or InfiniBand interfaces shared with RDMA traffic), OpenMPI establishes TCP connections across all active IP interfaces by default and stripes large rendezvous `MPI_Bcast` payloads (above `btl_tcp_eager_limit`, 64 KiB by default, e.g., large multimodal or long-context request broadcasts in `safe_broadcast`) across every interface. An MTU mismatch, asymmetric routing (`rp_filter=1`), or congestion on any secondary interface can stall large broadcasts while small eager messages continue to pass.

Pin both OpenMPI TCP data-plane and out-of-band control traffic (PRRTE in Open MPI 5.x, ORTE in Open MPI 4.x) to the node's management or pod interface (avoid hardcoding an interface name across clusters with different NIC naming):

```bash
mpirun ... \
  --mca pml ob1 \
  --mca btl self,tcp \
  --mca btl_tcp_if_include <mgmt_interface> \
  --mca oob_tcp_if_include <mgmt_interface>
```

Equivalently, export the matching MCA environment variables before `mpirun` starts:

```bash
export OMPI_MCA_btl_tcp_if_include=<mgmt_interface>
# Open MPI 5.x (PRRTE):
export PRTE_MCA_oob_tcp_if_include=<mgmt_interface>
# Open MPI 4.x (ORTE):
export OMPI_MCA_oob_tcp_if_include=<mgmt_interface>
```
