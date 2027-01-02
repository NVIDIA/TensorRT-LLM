<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# GPU Memory Monitor (Prototype)

When a run fails with an out-of-memory error, the error says how much could
not be allocated, not where the rest of the GPU went. The memory monitor
answers that question. It reports, for each worker process, how the GPU memory
the process holds splits by purpose -- KV cache, model weights, runtime
buffers, CUDA graphs, communication buffers, library overhead -- with the
parts adding up exactly to what the process holds, and how each part has
changed since warmup.

The report is meant to be read without knowing which allocator holds what: the
summary at the top names memory by what it is for. A section below it breaks
the same memory down by allocator for whoever needs to dig further.

```{warning}
The memory monitor is a prototype and its report format may change.
```

## Modes

`memory_monitor_config.mode` in the LLM arguments, or the
`TLLM_MEM_MONITOR` environment variable, selects one of three modes:

| Value | Mode | What it does |
|---|---|---|
| unset or `oom` | out-of-memory reports (default) | A report for an out-of-memory error the executor's own error handling sees -- a failed request, a crashed executor loop, a failed wakeup -- and a matching PyTorch allocator failure escaping executor startup. The executor samples startup steps for its own failure diagnostics, and PyTorch allocator failures capture a snapshot by default. |
| `1` (or `full`) | full | Also records startup and reports when it finishes, compares later reports with that point, installs process-wide hooks so that errors from background threads and logged errors are reported too (see [Hooks](#hooks-installed-by-the-monitor)), and enables periodic reports and, with a runtime-control key, `GET /memory_report`. |
| `0` (or `off`) | off | No reports are produced on their own. |

```yaml
# trtllm-serve <model> --config config.yaml
memory_monitor_config:
  mode: full
  report_dir: /home/alice/memory-reports  # a directory of your own
```

```python
from tensorrt_llm import LLM
from tensorrt_llm.llmapi import MemoryMonitorConfig

llm = LLM(model=..., memory_monitor_config=MemoryMonitorConfig(mode="full"))
```

Each field of `memory_monitor_config` has an environment variable, listed
below. A variable set to a non-blank value overrides the field, so a run can
be diagnosed without changing its configuration; a blank or whitespace-only
variable (`docker -e VAR=`, `export VAR=${VAR:-}`) counts as unset. The
variables are read once, where the LLM arguments are built, and travel to
every rank inside `memory_monitor_config`, so all ranks use the same
settings. Overriding a field the configuration set explicitly logs one
warning. Messages name the variable when a value came from the environment,
and `memory_monitor_config.<field>` otherwise:

```bash
TLLM_MEM_MONITOR=1 trtllm-serve <model> ...
```

Out-of-memory errors are reported whether they fail in PyTorch or in native
code such as NCCL, cuBLAS or TensorRT-LLM's own C++ pools. Component rows require a matching PyTorch fault-time snapshot. In the default
mode the error must reach the executor's own error handling (a request that
fails, an executor loop that crashes, or a wakeup that cannot restore memory)
or be a matching PyTorch allocator failure escaping executor startup.
Full mode also reports an error raised on a background thread or logged at
ERROR level through TensorRT-LLM's Python logger, and keeps post-unwinding
startup failure diagnostics when a startup failure is unmatched. A failure that
native code only logs itself is not reported; see [Limitations](#limitations).
Runtime allocations recovered by KV cache V2 OOM borrowing log a `WARNING`
naming the allocation site and the reduced GPU KV quota against the pre-borrow
baseline rather than publishing an `out_of_memory` report (so they do not
consume `oom_report_interval_s`); if the post-borrow retry still OOMs, the
original fault's captured allocation and snapshot are preserved for the fatal
report.

A failure that says it is a host-memory failure (`cudaHostRegister`,
`cuMemHostAlloc`, pinned memory, the KV cache manager's `HostOOMError`) is
never reported as a GPU out-of-memory error. A failure that does not say
which memory ran out -- CUDA's generic `out of memory`, NCCL's
`unhandled cuda error`, the KV cache manager's `CuOOMError` -- counts as one
only when the device is nearly full.

During PyTorch executor creation, `oom` and `full` modes sample GPU memory at
the boundaries of each creation step via NVML (`off` mode skips NVML and uses
device-wide free memory only). The executor's startup out-of-memory error lists
completed steps with their net change in GPU memory for this process (NVML). If
either process reading is unavailable (for example in `off` mode or in a
container without `--pid=host`; see [Limitations](#limitations)), that step shows
the change in device-wide usage, which includes other processes. The failed step
shows device memory available on entry and, when available, process growth up to
exception handling. Temporary allocations can be freed before either boundary is
sampled.

In the default `oom` mode, a captured OOM report shows GPU memory usage by
component. Full mode also records startup, so it can break down usage by
startup step and compare it with warmup. With `TLLM_MEM_MONITOR=1` each worker process also
reports:

* once startup has finished, including warmup and CUDA graph capture;
* every `TLLM_MEM_MONITOR_INTERVAL` seconds, if set.

Out-of-memory reports go to the log at ERROR level, so they are visible at
TensorRT-LLM's default log level. Startup and periodic reports go at INFO
level, and a failed startup at WARNING: set `TLLM_LOG_LEVEL=info` to see
them, on every rank -- the LLM API raises the level for rank 0 only.

| `memory_monitor_config` field | Config values | Environment variable | Environment values |
|---|---|---|---|
| `mode` | `off`, `oom` (default), `full`; YAML's unquoted `off`/`on` and `0`/`1` are read as `off`/`full` | `TLLM_MEM_MONITOR` | `0`, `off`, `false`, `no`; `oom`; `1`, `full`, `on`, `true`, `yes`. An unrecognised value is reported once and the default is used. |
| `ranks` | list of ranks that report, each below the job's world size; default all ranks | `TLLM_MEM_MONITOR_RANKS` | ranks and ranges, e.g. `0,4` or `0-3,8`, from 0 to 65535; a filter that selects none of the job's ranks is reported and ignored |
| `oom_report_interval_s` | minimum seconds between fault-time reports, 0 to 604800, default 60; missing-snapshot notices are throttled separately | `TLLM_MEM_MONITOR_OOM_INTERVAL` | seconds, 0 to 604800 |
| `report_dir` | directory that also receives each startup, periodic and out-of-memory report as its own file, in every mode except `off`; reports asked for with `LLM.get_memory_report()` or `GET /memory_report` are returned, not written; see [Report files](#report-files) | `TLLM_MEM_MONITOR_DIR` | directory path |
| `periodic_report_interval_s` | full mode only: report every this many seconds while serving, to watch memory that grows slowly; 1 to 604800 | `TLLM_MEM_MONITOR_INTERVAL` | seconds, 0 to 604800; `0` turns periodic reports off, and a value between 0 and 1 uses 1 |
| `record_stacks` | full mode only: `true` continues recording the allocating Python stack of every live PyTorch block while serving (in full mode, live startup allocations already carry Python stacks when the monitor owns startup history recording), so that serving-time growth in "PyTorch, unattributed" is broken down by the code that allocated it. Needs PyTorch's native allocator. Slows PyTorch allocations while serving; turn it on to reproduce a problem, not in production. | `TLLM_MEM_MONITOR_STACKS` | `1`/`0` |
| *(env only)* | fault-time PyTorch OOM snapshot capture (default on in `oom` and `full` modes) | `TLLM_MEM_MONITOR_OOM_SNAPSHOT` | `0`/`off`/`false`/`no` disables capture; `1`/`on`/`true`/`yes` or blank uses the default (enabled) |

`periodic_report_interval_s` and `record_stacks` act only in full mode;
setting them in another mode, or `record_stacks` on an allocator that drops
allocation metadata, logs a warning. A rank filter from the environment that
names ranks outside the job drops them, and one that selects none of them is
reported and ignored, before startup is recorded.

The monitor follows one executor per process, the first one alive. Another
LLM in the same process runs without it -- no reports, no startup record and
no change to the settings, with one warning saying so -- until the monitored
one shuts down.

### Report files

With `report_dir` set, the directory is created readable by its owner only
(mode 0700) and each report file likewise (0600). Each report goes to its own
file, named by rank, process, UTC time and tag. Startup and periodic reports
are single JSON records, logged on one line and saved as JSON Lines
(`.jsonl`, one record per file). OOM reports, including a startup failure
classified as OOM, are logged and saved as readable text (`.log`). Each process keeps the
newest 100 periodic reports it wrote and deletes older ones; files from
earlier processes are left alone. Logs from
several ranks interleave and are often cut short when a job dies; the files
survive. A directory that cannot be written is reported once, and reports are
then only logged. Use a directory of your own, for example
`TLLM_MEM_MONITOR_DIR=$HOME/memory-reports`.

### Hooks installed by the monitor

When snapshots are enabled in the default `oom` mode, the PyTorch OOM observer
is the only hook the monitor attaches. In full mode, arming the monitor
installs three hooks:

* a `threading.excepthook` that reports a thread dying of an out-of-memory
  error and then calls the previously installed hook;
* a filter on TensorRT-LLM's Python logger (`logging.getLogger("TRT-LLM")`) that passes ERROR
  messages to the monitor and filters nothing out. A report for a logged
  error is built on its own short-lived thread, so the thread that logged it
  continues at once;
* a torch out-of-memory observer
  (`torch._C._cuda_attach_out_of_memory_observer`) that records the failed
  allocation, so that the headline can name it.

The first two are removed when the monitored executor shuts down; torch
cannot detach an observer, so it stays attached and is made inert.

## Asking for a report

`LLM.get_memory_report()` (also on `AsyncLLM` and `VisualGen`) returns one JSON-compatible dictionary per rank,
rank 0 first, in every mode. Under the default MPI executor the other ranks
send their reports only in full mode; otherwise their entries say that they
were not gathered. VisualGen gathers every worker rank in every mode.

```python
from tensorrt_llm import LLM

with LLM(model="Qwen/Qwen2-0.5B-Instruct") as llm:
    llm.generate(["Hello"])
    for report in llm.get_memory_report():
        if report["status"] == "ok":
            print(report["rank"], report["groups"].get("kv_cache"))
        else:
            print(report["rank"], report["reason"])
```

The HTTP response contains the same records in its `reports` array. A successful
record includes the rank, PID, CUDA device, sampling start time (`timestamp_ns`, integer
nanoseconds since the Unix epoch), byte counts by group, allocator readings,
component entries and checks. To preserve the exact timestamp, use a JSON
parser that supports 64-bit integers.
Group identifiers such as `kv_cache` and `weights` are independent of the display
labels. All numeric memory measurements are in bytes, including pool sizes,
startup plan and step readings, and signed changes.
A non-OOM `startup_failed` JSON record includes the failed step in `failed_stage`
when available, with `free_after` set to null. Startup OOM reports use text
(`.log` on disk). On-demand and periodic records always set `failed_stage` to null.
`startup_steps` is null when steps were not collected and an empty list when
collection found no steps. `residual_is_negative` flags an accounting disagreement.
`residual_is_upper_bound` identifies an upper-bound residual.
Missing measurements are null or absent; zero is a measured value.
When NVML cannot measure this process, `process_used_bytes` is null and
`accounted_bytes_is_upper_bound` identifies the device-wide fallback.
An unavailable rank has `status: "unavailable"` and a `reason`. Consumers that
previously parsed a text report should read these fields directly.

For example, a TP=2 server in full mode could return the following records.
This excerpt shows two groups per rank with illustrative byte counts.

```json
{
  "reports": [
    {
      "rank": 0,
      "status": "ok",
      "groups": {
        "weights": 17179869184,
        "kv_cache": 32212254720
      }
    },
    {
      "rank": 1,
      "status": "ok",
      "groups": {
        "weights": 17179869184,
        "kv_cache": 32212254720
      }
    }
  ]
}
```

Outside full mode, the report has no startup-step
breakdown and no comparison with warmup, but every row is still there.

A `trtllm-serve` in full mode with `TRTLLM_RUNTIME_CONTROL_API_KEY` set
also answers at `GET /memory_report`, with `{"reports": [...]}`. Sleep mode is
not needed:

```bash
export TRTLLM_RUNTIME_CONTROL_API_KEY='replace-with-a-long-random-secret'
TLLM_MEM_MONITOR=1 trtllm-serve <model>
```

The route also needs `memory_monitor_config.mode: full` (or
`TLLM_MEM_MONITOR=1`; VisualGen servers read only `TLLM_MEM_MONITOR=1`) and a
single serving frontend. Requests must be signed
with that key like the runtime-control routes; see
[Control-plane HTTP endpoints](sleep-wakeup.md#control-plane-http-endpoints)
for the headers and the signature. A report shows process IDs, other
processes' GPU usage and, with `TLLM_MEM_MONITOR_STACKS=1`, source paths,
and each request makes every rank build a report. Without the key, or with
more than one serving frontend (`num_serve_frontends`), the route is not
served and the server logs why.

### Which processes report

Reports come from the processes that run a model:

* **LLM API and `trtllm-serve` (PyTorch backend):** each executor rank.
  Out-of-memory reports in `oom` and `full` mode; in full mode also the
  startup report, periodic reports, and on-demand reports through
  `LLM.get_memory_report()` and `GET /memory_report`.
* **VisualGen (`VisualGen`, `trtllm-serve --visual_gen_args`):** each
  diffusion worker. Out-of-memory reports for failed requests in `oom` and
  `full` mode; on-demand reports through `VisualGen.get_memory_report()` in
  every mode (each worker keeps one background ZMQ listener thread connected to
  the coordinator's report port, including in `oom` and `off` mode; and
  `GET /memory_report` in full mode with `TLLM_MEM_MONITOR=1` and
  `TRTLLM_RUNTIME_CONTROL_API_KEY` set); in full mode also a startup report,
  with the pipeline load and warmup as the `model` step, and periodic reports.
  Configure it with the `TLLM_MEM_MONITOR*` environment variables;
  `memory_monitor_config` is an LLM API setting.

Reports are logged by the process that builds them and, with `report_dir`
(`TLLM_MEM_MONITOR_DIR`), also written there.

## Reading a report

An out-of-memory report with `TLLM_MEM_MONITOR=1`, from rank 1 of a
Llama-3.1-8B-Instruct run at TP=2, where a logits processor kept 4 GiB per
step:

```text
=== TensorRT-LLM GPU memory monitor: out_of_memory ===
  OUT OF MEMORY: PyTorch could not allocate 73.41 GiB on device 1 (device free 72.13 GiB; PyTorch may use up to 91.93 GiB; PyTorch held 19.74 GiB live, 19.77 GiB reserved). Error: [TRT-LLM] [E] [_torch][RANK 1] Encountered an error in forward function: CUDA out of memory. Tried to allocate 73.41 GiB. GPU 1 has a total capacity of 178.39 GiB of which 72.13 GiB is free. Including
  pid=858 rank=1 device=1
  PyTorch allocator snapshot at OOM (device 1): ...
  This process uses 106.08 GiB of 178.39 GiB (other processes 0.18 GiB, free 72.13 GiB).

                                      size   share   since warmup
  KV cache                       83.03 GiB   78.3%      +0.00 GiB   allocated up front; free blocks stay resident
  PyTorch, unattributed          12.00 GiB   11.3%     +12.00 GiB   in use by PyTorch, owner not identified; typically activations
  Model weights                   7.48 GiB    7.1%      +0.00 GiB   parameters and buffers of the loaded model(s)
  Communication buffers           2.01 GiB    1.9%      +0.00 GiB   multi-GPU communication buffers
                                of which (GiB): NCCL communicators 0.94, NCCLWindowAllocator 0.56, custom allreduce workspace 0.50
  CUDA and library overhead       1.28 GiB    1.2%      +0.06 GiB   CUDA context, cuBLAS, NCCL internals and other driver memory
                                of which (GiB): before the first startup step 0.60, Additional executor resources (temporary for KV cache size estimation) 0.38, Model 0.10, Sampler 0.07, Model resources created during usage 0.06, +1 more
  Runtime buffers                 0.23 GiB    0.2%      +0.00 GiB   buffers owned by named runtime components
                                of which (GiB): Additional executor resources 0.10, Model 0.06, Additional executor resources (temporary for KV cache size estimation) 0.03, Model resources created during usage 0.03
  CUDA graphs                     0.05 GiB    0.1%      +0.00 GiB   held by captured CUDA graphs for replay; not reusable
                                of which (GiB): in use by graphs 0.03, free in graph pools 0.02
  PyTorch cache (free)            0.01 GiB    0.0%      -0.72 GiB   held by the PyTorch allocator but not in use; reusable

  Startup plan: peak outside the KV cache 11.68 GiB + KV cache 83.03 GiB = 94.71 GiB; device now 106.25 GiB, excluding 0.01 GiB of free PyTorch cache (+11.55).
    of which the profiled forward pass allocated 0.67 GiB in PyTorch.
  Usage exceeds the startup plan by 11.55 GiB: the workload needs more than profiling measured, or another process grew.

  Conclusion: since warmup, PyTorch, unattributed grew the most (+12.00 GiB).
  Suggestion: PyTorch memory with no known owner grew 12.00 GiB after warmup, 11.33 GiB more than the profiled forward pass allocated (0.67 GiB), so something may be holding on to memory (a cache, a callback, a leak); rerun with TLLM_MEM_MONITOR_STACKS=1 to name the code that allocated it; to reduce activation memory, reduce max_num_tokens.
```

Below the summary, a section breaks the same memory down by allocator and
pool, followed by consistency checks between independent readings.

* **The total** is this process's own GPU memory, as the driver reports it.
  Memory held by other processes on the same GPU is shown separately; when
  they hold more than this process, the conclusion says so.
* **The rows** add up exactly to the total. Large rows list what they are made
  of (`of which`).
  * *KV cache* is the device memory of the KV cache pools. With sparse KV
    cache offload, pools whose pages are pinned host memory mapped into the
    device are listed separately as host-backed and are not counted in the
    total.
  * *Model weights* follows the loaded model, including weights that were
    replaced or moved after loading.
  * *Runtime buffers* are named by the startup step that allocated them, or at
    report time as `reusable memory buffers` (cached `Buffers` pools),
    `dsa_mqa_logits` (private DSA compressed MQA-logits `MemPool` segments), and
    `attention workspace` (attention-backend workspaces, including eager and
    CUDA-graph workspaces, locality-domain workspaces, FlashInfer XQA caches,
    CSA2 tile/family/arena/indexer/scratch workspaces, QSA PrimTS workspace,
    graph references, and route offsets, FMHA plan and shared-prefix caches,
    beam shared-prefix, GQA split-KV/replica, and mixed-precision overlay
    caches). Report-time claims supersede frozen
    startup labels (and work in default `oom` mode as well as `full` mode) so
    reusable pools and workspaces grown or replaced after startup stay
    explicitly named; blocks physically inside a private CUDA graph pool remain
    under *CUDA graphs*.
  * *Communication buffers* name NCCL communicators, NCCL window buffers,
    NIXL transfer-agent bounce buffers (arena + ExecPool device scratch),
    in-process NIXL encoder staging buffers (when `NixlEncoderCache` runs in
    the monitored process, e.g. under `TLLM_WORKER_USE_SINGLE_PROCESS=1`),
    CUDA IPC buffers (such as the custom allreduce workspace and the TP peer
    buffers of the low-latency all-gather and sharded sampling), NVLS and
    multicast workspaces (including the fused GEMM+allreduce and fused
    residual-RMSNorm slot workspaces), symmetric-memory buffers (allreduce
    workspaces, all-gather workspaces, and MegaMoE symmetric staging/profiling
    buffers), MNNVL buffers, DeepEP buffers,
    userbuffers (the torch.compile allreduce buffers, at their registered,
    multicast-rounded size) and Ulysses all-to-all slots.
  * *CUDA and library overhead* is what no component accounts for: the CUDA
    context, cuBLAS, NCCL internals and code loaded on demand. It is split by
    when it appeared -- before startup, in each startup step, or since.
* **since warmup** compares with the report taken when startup finished. The
  row that grew is usually the one to look at. The warmup report is taken at
  rest, while an out-of-memory report is taken inside a forward pass, so
  growth in *PyTorch, unattributed* up to what the profiled forward pass
  allocated is that step's activations; when reusable buffers or attention
  workspaces regrow after warmup and move out of *PyTorch, unattributed* into
  *Runtime buffers*, the OOM summary deducts that claimed growth (excluding any
  separately budgeted FP8 context-MLA staging reserve) from the profiled
  activation allowance before flagging remaining growth as held memory, which
  `TLLM_MEM_MONITOR_STACKS=1` attributes to code.
* **Startup plan** compares the memory in use with what KV cache sizing
  planned for when the engine started: the peak it profiled outside the KV
  cache, workspace reserves included, plus the KV cache pools. It appears
  while the process is awake and only when sizing profiled a forward pass.
* **KV sizing budget** appears under the startup plan. It shows how each rank
  credits back the temporary sizing pools, deducts the pre-fraction reserves
  and applies the configured free-memory fraction. It then lists the drafter,
  indexer and context-MLA deductions and any limits applied during sizing.
  The reported `max_gpu_total_bytes` is the upper bound passed to the KV cache
  manager. V2 can reduce its quota for sparse offload, for `max_tokens`, or
  when synchronizing token capacity across ranks. The KV cache row shows
  actual pool usage.
* **Suggestion** appears for an out-of-memory error, or a startup that failed
  because it ran out of device memory, and names the setting that controls
  the largest consumer. A startup that fails for another reason, such as a
  missing checkpoint key, gets none.
* **The headline** names the failed PyTorch allocation only when the error is
  that failure, the same size on the same device; any other error is headed
  by its own first line.

While parts of the runtime are released with `LLM.release()`, the rows show
only memory that is resident, and one line lists what is released and returns
on resume.

During monitored executor startup (both LLM `PyExecutor` and VisualGen workers),
an allocator failure on the construction thread also retains a fault-time snapshot
and names the failed allocation's Python call site in every enabled mode (including
default `oom` mode). The report is emitted only when the failure matches the
exception escaping startup; a successful sizing or warmup retry discards its
snapshot when startup completes. For a repeated failure of the same
`(device, rounded size)` within 30 seconds during startup, the cached snapshot is
reused and labelled with its age while updating the newest failure's own counters
and failing Python call site.

In `full` mode, the startup tagging window retains up to 1,000,000 allocate/free
events without per-event stacks (`context="state", stacks="python"`) while
attaching Python allocation stacks to currently live startup blocks from before
model loading through warmup, provided the native allocator is active and no
external caller has already started allocator history recording (an existing
recording is left in place untouched, so startup blocks will lack Python stacks
if it was started without them). The `record_stacks` setting controls whether
stack recording continues during serving; post-warmup growth suggestions rank
sites by growth above the warmup baseline so live startup blocks are not blamed
for serving-time growth.

Both default and full monitoring capture the PyTorch allocator on failure
during monitored startup and serving. Set `TLLM_MEM_MONITOR_OOM_SNAPSHOT=0` before
startup to disable this capture. A matching OOM report includes the failed device's live
and reserved bytes, largest live block, up to eight allocation sites by
live bytes (each with its largest live block), and for startup OOMs the separate
failed allocation site. Live startup blocks carry Python stacks in full mode;
enable `TLLM_MEM_MONITOR_STACKS=1` in full mode to also identify serving-time
allocation sites (blocks without frames are grouped together). The same allocator snapshot
feeds weight attribution and the PyTorch pool breakdown. The observer also
samples device/process usage, registered KV pools and native buffer ledgers
before returning to the failing allocation. The component and driver reads
are sequential; other threads and processes can still change memory during
collection. The resulting report is frozen before exception unwinding and
published only if the failure reaches error handling.

The snapshot runs synchronously for allocator failures, including failures
the application catches and recovers from. It temporarily uses host memory
and can delay exception delivery. The eight-site limit bounds the output;
collection still scans the allocator snapshot. While serving, fault-time
captures are skipped while a published captured report's `oom_report_interval_s`
cooldown would still reject them, and otherwise bounded to at most eight
captures per 30 seconds; the observer retains up to eight recent device and
size pairs for 30 seconds: an error receives a snapshot only when its reported
device and rounded size identify one failure, repeated indistinguishable
failures withhold attribution for that key until the original 30-second entry
expires, and exceeding capacity pauses matching until evicted evidence expires.
Once eight captures have fallen within 30 seconds, a subsequent escaping OOM
can still be matched by size and device: serving OOMs fall back to the
post-failure breakdown, and matched startup OOMs without a snapshot log the
matched headline (allocation size, device, counters and failing call site) at
ERROR level while full mode still emits its startup failure breakdown. If there
is no matching snapshot (including non-PyTorch OOMs and disabled capture),
serving OOMs fall back to a post-failure breakdown labelled as taken after the
failure, while unmatched startup OOMs produce no monitor report in default mode
(full mode keeps its startup failure breakdown).

## Limitations

* **Startup fault-time attribution covers PyTorch allocator failures on the
  construction thread.** Unmatched startup OOMs (including non-PyTorch OOMs,
  worker-thread OOMs, or disabled capture) produce no monitor report in default
  mode; full mode retains its post-unwinding startup failure breakdown. If
  another thread hits a same-size PyTorch OOM while the construction thread
  unwinds, the startup snapshot is withheld to avoid misattribution. Recovered
  failures produce no OOM report. With a large
  `TLLM_RANK_CRASH_HARD_KILL_GRACE` (about 60 s or more), the symmetric-crash
  probe can outlast the 30 s startup match window. The executor's own startup
  out-of-memory `RuntimeError` still lists completed steps in every mode (using
  per-process NVML deltas in `oom`/`full` modes and device-wide deltas in `off`
  mode).
* **The process total needs NVML to see this process.** In a container
  without the host PID namespace (for example `docker run` without
  `--pid=host`) NVML lists host PIDs, and the report falls back to the whole
  device's usage, marked as an upper bound. Other processes' memory on the
  same GPU then shows up in *CUDA and library overhead*.
* **No comparison with warmup in the default mode.** For a matching capture, *since warmup*, the startup plan and the split of the
  overhead row by startup step need `TLLM_MEM_MONITOR=1`.
* **NCCL communicator memory is measured, not read from NCCL.** The row is
  the drop in the device's free memory across `ncclCommInitRank`, so memory
  another process allocates on the same GPU during that call is counted too.
  It also assumes NCCL connects its buffers at initialisation
  (`NCCL_RUNTIME_CONNECT=0`); buffers NCCL connects later, including those of
  communicators `torch.distributed` connects after its first collective, land
  in *CUDA and library overhead*.
* **Some buffers have no row of their own.** NIXL encoder staging buffers
  allocated in a separate OpenEngine gRPC server process do not appear in a
  spawned worker's report (only in-process `NixlEncoderCache` buffers, such as
  under `TLLM_WORKER_USE_SINGLE_PROCESS=1`, are visible to the worker). The
  CUTLASS MoE scratch is PyTorch memory allocated inside a C++ op, so it shows
  as *PyTorch, unattributed*, or under its allocating code with allocation
  stacks on.
* **Allocation stacks need PyTorch's native allocator.** With
  `PYTORCH_ALLOC_CONF=backend:cudaMallocAsync` or a pluggable allocator,
  `TLLM_MEM_MONITOR_STACKS=1` records nothing.
* **One executor per process.** The monitor follows the first executor alive
  in a process. An executor created while it runs is not monitored (a
  warning says so): it gets no out-of-memory reports, startup record or
  report of its own, and its memory shows in the monitored executor's report
  as other memory of this process. Its own `get_memory_report()` says why it
  has no report.

## Cost

In the default `oom` mode, only a failed PyTorch allocation triggers the OOM
observer. VisualGen also binds one coordinator report port (on `0.0.0.0:*`
under `torchrun`/`srun`) and runs one idle ZMQ listener thread per worker in
every mode (including `off`) so `VisualGen.get_memory_report()` can query every
rank at any time. At the end of startup, the monitor classifies the process's
memory pools once. This walks the Python heap (about 100 ms per million objects)
so later reports can reuse the classification. With `TLLM_MEM_MONITOR=1`,
allocation history and live-block Python stacks are recorded during startup
only and stop after warmup; this adds Python stack capture overhead to startup
PyTorch allocations. On B200 (PyTorch 2.14, Llama-3.1-8B-Instruct-FP8 at TP=1,
3 interleaved runs each), full-mode startup wall time was median 63.5 s
(`executor_creation` 33.5 s) with stack-free `context=None` versus median
64.2 s (`executor_creation` 33.5 s) with `context="state", stacks="python"`
(within run-to-run variance). Neither mode adds work to the serving executor loop.
Building one report took 10 to 32 ms on H100 serving Llama-3.1-8B at TP=2
(measured before startup live-block stack recording); `LLM.get_memory_report()`
in full mode took 113 to 264 ms, since rank 0 also gathers the other ranks'
reports. On B200 (PyTorch 2.14, 2,000 live tensors), one synchronous fault-time
OOM capture averaged 4.6 ms with negligible RSS growth in default `oom` mode;
during full-mode startup with an active event ring, one fault-time capture took
84 to 94 ms (~76 MiB peak RSS delta) at ~84k trace events and ~856 ms (~640 MiB
peak RSS delta) at a full 1,000,000-event ring. `TLLM_MEM_MONITOR_STACKS=1`
continues recording Python stacks while serving and slows every serving PyTorch
allocation while it is on.
