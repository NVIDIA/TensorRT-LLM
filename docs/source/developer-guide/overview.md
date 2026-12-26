# Architecture Overview

The `LLM` class is a core entry point for the TensorRT LLM, providing a simplified `generate()` API for efficient large language model inference. This abstraction aims to streamline the user experience, as demonstrated with TinyLlama:

```python
from tensorrt_llm import LLM

# Initialize the LLM with a specified model
llm = LLM(model="TinyLlama/TinyLlama-1.1B-Chat-v1.0")

# Generate text using the model
output = llm.generate("Hello, my name is")
```

The `LLM` class automatically manages essential pre and post-processing steps, including tokenization (encoding input prompts into numerical representations) and detokenization (decoding model outputs back into human-readable text).

Internally, the `LLM` class orchestrates the creation of a dedicated `PyExecutor(Worker)` process on each rank.

![TensorRT LLM Architecture Overview](../media/TRTLLM_Architecture_Overview.png)

This `PyExecutor` operates in a continuous background loop, designed for the efficient, asynchronous processing of inference requests.

The `PyExecutor`'s functionality is built upon several key components:

- `Scheduler`: Responsible for determining which active requests are ready for execution at each processing step.

- `KVCacheManager`: Manages the allocation, deallocation, and maintenance of the Key-Value (KV) Cache. This is a critical optimization for Transformer models, significantly enhancing performance during autoregressive text generation by storing previously computed attention keys and values.

- `ModelEngine`: Handles the loading and highly efficient execution of the language model on the GPU hardware.

- `Sampler`: Takes the raw outputs (logits) from the ModelEngine and applies appropriate sampling strategies (e.g., greedy, top-k, top-p, beam search) to generate the final output tokens.

During each iteration of its background loop, the `PyExecutor` performs the following sequence of operations:

- Request Fetching: Retrieves new inference requests from an internal request queue, if available.

- Scheduling: Interacts with the `Scheduler` to identify and prioritize requests that are ready to be processed in the current step.

- Resource Preparation: Coordinates with the `KVCacheManager` to ensure that the necessary Key-Value (KV) Cache resources are allocated for the selected requests.

- Model Execution: Invokes the `ModelEngine` to perform a forward pass on the scheduled requests, predicting the next output tokens.

- Output Handling: Updates the partial outputs for ongoing requests and finalizes the results for any requests that have reached completion, returning them to the user.


## Multimodal Requests

Multimodal input preparation and execution share `MultimodalParams`. The executor
owns request cache references; encoder and LLM forwards use separate execution views.
See the [multimodal developer guide](multimodal.md) for the data contracts,
process boundaries, and encoder/prefill handoff.

## Runtime Optimizations

TensorRT LLM enhances inference throughput and reduces latency by integrating a suite of runtime optimizations, including CUDA Graph, [Overlap Scheduler](../features/overlap-scheduler.md), [Speculative decoding](../features/speculative-decoding.md), etc.

### CUDA Graph

CUDA Graphs drastically reduce the CPU-side overhead associated with launching GPU kernels, which is particularly impactful in PyTorch-based inference where Python's host-side code can be a bottleneck. By capturing a sequence of CUDA operations as a single graph, the entire sequence can be launched with one API call, minimizing CPU-GPU synchronization and driver overhead.

To maximize the "hit rate" of these cached graphs, TensorRT LLM employs CUDA Graph padding. If an incoming batch's size doesn't match a captured graph, it's padded to the nearest larger, supported size for which a graph exists. While this incurs minor overhead from computing "wasted" tokens, it's often a better trade-off than falling back to slower eager mode execution. This optimization has a significant impact, demonstrating up to a 22% end-to-end throughput increase on certain models and hardware.

### Overlap Scheduler

The Overlap Scheduler maximizes GPU utilization by hiding CPU-bound latency behind GPU computation.

The key strategy is to launch the GPU's work for the next step (n+1) immediately, without waiting for the CPU to finish processing the results of the current step (n). This allows the CPU to handle tasks like checking stop criteria or updating responses for one batch while the GPU is already executing the model for the subsequent batch.

This concurrent execution pipeline is illustrated in the `PyExecutor`'s logic:

```python
# Schedule and launch GPU work for the current step (n)
scheduled_batch, _, _ = self._schedule()
batch_outputs = self._forward_step(scheduled_batch, previous_tensors_device)
sample_state = self._sample_async(scheduled_batch, batch_outputs)

# While the GPU is busy, process the CPU-bound results from the previous step (n-1)
if self.previous_batch is not None:
    self._process_previous_batch()
```

This approach effectively reduces GPU idle time and improves overall hardware occupancy. While it introduces one extra decoding step into the pipeline, the resulting throughput gain is a significant trade-off. For this reason, the Overlap Scheduler is enabled by default in TensorRT LLM.

## Visual Generation

For diffusion-based visual generation (image/video), TensorRT-LLM provides a separate `VisualGen` API and `DiffusionExecutor` with its own pipeline architecture. See the [Visual Generation](../models/visual-generation.md) feature documentation.

## Module-Level Logging

TensorRT-LLM log messages include a fixed-width module tag that identifies which subsystem produced the message:

```text
[TRT-LLM] [I] [runtime ] Loading model weights...
[TRT-LLM] [W] [_torch  ] FlashAttention not available, falling back to default
[TRT-LLM] [I] [serve   ] Server listening on port 8000
```

### Module Abbreviation Table

Module names longer than 8 characters are abbreviated to fit the fixed-width tag:

| Module Name | Display Tag |
|-------------|-------------|
| `_torch` | `_torch  ` |
| `batch_manager` | `batchmgr` |
| `common` | `common  ` |
| `cutlass_extensions` | `cutl_ext` |
| `deep_ep` | `deep_ep ` |
| `deep_gemm` | `deepgemm` |
| `executor` | `executor` |
| `flash_mla` | `flashmla` |
| `kernels` | `kernels ` |
| `layers` | `layers  ` |
| `runtime` | `runtime ` |
| `serve` | `serve   ` |
| `quantization` | `quantize` |
| `scaffolding` | `scaffold` |
| `auto_parallel` | `autoprll` |
| `visual_gen` | `vis_gen ` |

### Per-Module Log Level Filtering

Use `TLLM_LOG_LEVEL_BY_MODULE` to set different log levels per module, overriding the global `TLLM_LOG_LEVEL`:

```bash
# Format: "level:module1,module2;level:module3"
export TLLM_LOG_LEVEL=warning
export TLLM_LOG_LEVEL_BY_MODULE="debug:_torch,runtime;info:serve"
```

This example sets the global level to `warning` but enables `debug` output for `_torch` and `runtime` modules, and `info` for `serve`. Valid levels: `trace`, `debug`, `verbose`, `info`, `warning`, `error`, `internal_error`.

## Multi-Rank Crash Handling

When one rank's executor loop dies in a multi-rank job, the peer ranks have
nothing to fail on: they sit in a collective waiting for a rank that will never
arrive. Left alone they hold every GPU in the job until an external wall-clock
kill.

To avoid that, a rank whose executor loop crashes tears the whole job down
(`MPI_Abort`, falling back to self-`SIGKILL`) after a short grace period. The
grace exists so cleaner paths can win the race: if the crash is reported to a
client first — the caller gets the real traceback — the kill stands down, so a
symmetric crash still ends in N tracebacks rather than a bare exit 137.

**This is on by default for multi-rank runs.** Single-rank runs are unaffected;
there are no peers to strand.

| Variable | Default | Meaning |
|---|---|---|
| `TLLM_RANK_CRASH_HARD_KILL_GRACE` | `10` | Seconds to wait before killing the job. `0` kills immediately. Any negative value (e.g. `-1`) **disables** the kill entirely — peers then fall back to the hang detector. Unparsable and non-finite values (`nan`, `inf`) fall back to the default. |
| `TRTLLM_NCCL_COMM_INIT_TIMEOUT_SEC` | `120` | Per-rank polling budget, in seconds, for the pipeline-parallel NCCL communicator initialization probe. Positive integers override the budget; when unset or `<= 0`, the default applies. This is not a deadline for the whole model startup. |

The NCCL probe timeout is separate from executor crash handling. Waiting for peer
ranks can consume the probe's budget. Expiry on one rank does not coordinate
cleanup on the other ranks, which may remain blocked. Stop and restart the entire
distributed job before retrying. The budget also does not bound the subsequent
blocking communicator initialization.

```bash
# Opt out of worker-side crash hard-kills (does not disable the IPC parent's
# 60 s shutdown_abort() grace period during initialization below).
export TLLM_RANK_CRASH_HARD_KILL_GRACE=-1
```

Use the escape hatch when you would rather have peer ranks reach their own
timeouts — for example when attaching a debugger to a surviving rank, or when a
harness collects per-rank state that a job-wide abort would destroy.

Set `TLLM_HANG_DIAGNOSTICS=1` to enable additional PyExecutor diagnostics. It
is disabled by default and remains silent unless initialization or execution
hangs, then dumps worker stacks and the latest available executor state.

### Owned IPC Pool Initialization Failure Teardown

When `LLM` or `MultimodalEncoder` (including through `trtllm-serve`,
`trtllm-bench`, and `trtllm-eval`) constructs an owned, spawned IPC worker pool
(`GenerationExecutorProxy` on the default MPI orchestrator, including multi-GPU
pools and single-GPU separate-worker paths, for example under `mpirun -n 1`), a
worker failure during executor-worker startup runs
`MpiSession.shutdown_abort()` (60 s grace period) before marking the pool dead:

- **Scope:** Applies only to owned, spawned IPC worker pools during
  executor-worker startup. It does **not** apply to `AsyncLLM` (which selects
  the Ray orchestrator), `orchestrator_type="rpc"`
  (`GenerationExecutorRpcProxy`), `trtllm-llmapi-launch`, caller-supplied
  sessions (`_mpi_session=...`), or the single-GPU in-process worker. A
  failure on the pool before executor-worker startup (such as model download
  through `submit_sync`) still waits with no time limit.
- **Trigger and limits:** The 60 s grace period covers the entire
  `MpiPoolSession.shutdown()` call. For default (`wait_shutdown=False`) pools,
  `shutdown()` returns once active tasks finish and the pool disconnects, so if
  all peers disconnect and disarm the completion future under `_abort_lock`
  before the watchdog acquires `_abort_lock` (or `release_exit_joins()` marks
  the session abandoned first), `abort()` is skipped, `LLM(...)` raises the
  initialization exception normally, and a worker that stalls while exiting
  after disconnect is not signaled. Conversely, once the watchdog acquires
  `_abort_lock` after timeout with the future still pending and the session not
  abandoned, it runs local termination and `MPI_Abort(1)` even if disconnect
  completes concurrently. For `wait_shutdown=True` pools, the bounded 30 s
  post-disconnect exit poll runs inside `shutdown()`, so `abort()` fires if
  disconnect plus that exit poll exceed the 60 s grace period and the watchdog
  wins `_abort_lock` (for example, a 50 s disconnect followed by >10 s waiting
  for process exit triggers `abort()`, whereas a fast disconnect followed by a
  30 s exit stall finishes within 60 s).
- **Result on timeout:** `MpiPoolSession.abort()` attempts best-effort
  `SIGKILL` through positively verified Linux pidfd handles to local workers on
  the same host and PID namespace, then calls `MPI_Abort(1)` on the parent
  communicator. Because `MPI_Abort(1)` terminates the calling process, a
  `try`/`except` block around `LLM(...)` will not catch the exception when a
  worker remains blocked past the grace period; workers that cannot be verified
  locally can remain alive.
- **Interrupts and settings:** An interrupt of the 60 s wait on the main thread
  (for example Ctrl-C / `KeyboardInterrupt`) disarms the completion future
  under `_abort_lock` so `MPI_Abort(1)` does not run if disarm wins
  `_abort_lock` before the watchdog enters `abort()` (if the watchdog wins
  `_abort_lock` first, `abort()` still runs and the caller is not guaranteed to
  regain control). When disarmed in time, the
  caller gets that exception and the log has the initialization error. The
  parent process does not stop the workers after an interrupt; a worker that is
  still blocked can continue to run and hold its GPU memory until you or the
  MPI launcher stops it. On Python 3.13 and later, the process can also wait at
  exit for the pool's manager thread until a second Ctrl-C. Under the default
  Open MPI `mpirun` launch, terminal Ctrl-C normally asks the launcher to
  terminate the job rather than raising `KeyboardInterrupt` in the Python rank.
  No environment variable changes or disables the 60 s
  `shutdown_abort()` grace period (`TLLM_RANK_CRASH_HARD_KILL_GRACE` controls
  the worker-side crash watchdog, not the IPC parent's `shutdown_abort()`).

## DeepGEMM Barrier Timeout

The DeepGEMM MegaMoE kernels synchronize expert-parallel ranks with in-kernel
barriers that self-abort after a fixed wall-clock budget, defaulting to 60
seconds. When the budget is exceeded the kernel prints a diagnostic and trips a
device-side assert, which poisons the CUDA context — so the first Python-level
traceback usually points at whatever unrelated kernel ran next, not at the
barrier:

```text
DeepGEMM grid sync timeout (60s): sm=114, thread=0, grid_sync_idx=0, ...
DeepGEMM NVLink barrier timeout (60s): rank=5, counter=1381, signal=8, target=16, ...
```

Read `signal` against `target`: `signal=8, target=16` means only 8 of the 16
ranks ever arrived at the barrier.

| Variable | Default | Meaning |
|---|---|---|
| `DG_JIT_BARRIER_TIMEOUT_SECONDS` | `60` | Wall-clock budget, in seconds, for DeepGEMM's in-kernel grid-sync and NVLink barriers. Values `<= 0` are ignored and the built-in default applies. |

```bash
# Give a large expert-parallel group more headroom before the barrier self-aborts.
export DG_JIT_BARRIER_TIMEOUT_SECONDS=300
```

The value is baked into the kernels at JIT compile time and participates in the
JIT cache key, so changing it recompiles the affected kernels rather than
silently reusing a cached binary.

TensorRT-LLM overrides this default at runtime, without recompiling. While the
engine warms up, the barriers use `TRTLLM_MOE_COMM_WARMUP_TIMEOUT_SEC` (default
1800 seconds), because one-time per-rank work such as kernel JIT compilation can
delay a healthy rank by minutes. While serving, they use
`TRTLLM_MOE_COMM_TIMEOUT_SEC` when it is set, so `DG_JIT_BARRIER_TIMEOUT_SECONDS`
only sets the serving budget when `TRTLLM_MOE_COMM_TIMEOUT_SEC` is unset. Both
variables apply to every MoE communication kernel; see "Communication timeouts"
in `tensorrt_llm/_torch/moe/fused_moe/MOE_DEVELOPER_GUIDE.md`.

This is primarily a diagnostic knob: raising it distinguishes a slow-but-healthy
rendezvous (all ranks eventually arrive and the run proceeds) from a genuine
hang or a rank-count mismatch (the same `signal`/`target` split reappears at the
larger budget). Prefer fixing the underlying imbalance over permanently raising
the budget, since a longer timeout also delays detection of real hangs.

## Engine Protobuf Wire Mode

The executor proxy and rank-0 worker can exchange requests and responses over
their ZeroMQ IPC queues using HMAC-authenticated `trtllm.engine.v1` protobuf
frames instead of Python pickle. This path is opt-in (`off` by default) while
rollout validation is in progress.

| Variable | Default | Meaning |
|---|---|---|
| `TLLM_ENGINE_PROTO_MODE` | `off` | Selects the engine wire mode: `off` / `0` uses the legacy pickle transport; `auto` / `1` sends `trtllm.engine.v1` protobuf frames whenever the contract carries all fields and falls back to pickle otherwise; `strict` forbids pickle fallback and fails unsupported requests/responses explicitly. |
| `TLLM_ENGINE_PROTO_STATS_PATH` | *(unset)* | Optional path to a JSONL file. When set, each process appends one line of per-process wire counters (`proto_frames_sent`, `proto_frames_recv`, `control_frames_sent`, `control_frames_recv`, `pickle_fallbacks`, `pid`, `mode`) on exit. |
