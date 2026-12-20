<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Runtime Memory Checkpointing (Prototype)

TensorRT-LLM can temporarily release selected GPU allocations while keeping an
LLM runtime process alive. This enables a different GPU workload to run while
the inference runtime is parked.

Release can preserve allocation contents in host memory or temporary local
direct-I/O files and free their GPU physical memory. Resume allocates GPU physical memory again, maps it at the
same virtual addresses, and restores the saved contents. The virtual addresses
remain reserved while the runtime is parked. This is an in-process memory
checkpoint. Its backups belong to the live runtime and cannot restore it
after process termination or in another process.

```{warning}
Sleep and wakeup are prototype APIs and are subject to change.
```

## Python API

Enable runtime memory checkpointing with `SleepConfig`. Both synchronous
`LLM` and asynchronous `AsyncLLM` expose `release()`, `resume()`, and
`get_memory_status()`.

```python
from tensorrt_llm import LLM
from tensorrt_llm.llmapi import ExecutorMemoryType, SleepConfig

llm = LLM(
    model="Qwen/Qwen3-8B",
    sleep_config=SleepConfig(),
)
llm.release()
try:
    # The selected GPU physical memory is available to another workload.
    ...
finally:
    llm.resume()
```

With no tags, `release()` selects every usable `ExecutorMemoryType` and
`resume()` reactivates every tag still parked using its configured restore
mode. Reactivation does not always restore the previous contents: `NONE`
discards them, while `MEMSET` maps and zeroes new memory. You can release or
reactivate a specific subset:

```python
tags = [
    ExecutorMemoryType.MODEL_ENGINE_MAIN,
    ExecutorMemoryType.MODEL_WEIGHTS_MAIN,
]
llm.release(tags)
llm.resume([ExecutorMemoryType.MODEL_WEIGHTS_MAIN])

status = llm.get_memory_status()
assert status.state == "parked"
assert status.parked_tags == [ExecutorMemoryType.MODEL_ENGINE_MAIN]

llm.resume()  # Reactivate the remaining parked tag and reopen request admission.
```

Tags can be enum members or their string values. TensorRT-LLM normalizes them,
removes duplicates while retaining their first-seen order, and rejects an
explicitly empty list. The two `_no_capture_init_*` enum values are
initialization-only markers and cannot be selected.

The asynchronous API has the same arguments and results:

```python
from tensorrt_llm import AsyncLLM
from tensorrt_llm.llmapi import SleepConfig

async with AsyncLLM(model="Qwen/Qwen3-8B",
                    sleep_config=SleepConfig()) as llm:
    await llm.release()
    status = await llm.get_memory_status()
    await llm.resume()
```

For Ray workers, use `LLM.release(tags)` or `await AsyncLLM.release(tags)`
instead of `collective_rpc("sleep", ...)` or
`collective_rpc_async("sleep", ...)`. The generic RPC calls now raise
`ValueError` because they bypass group-wide sleep configuration validation.
`release()` coordinates the operation across all workers; it does not support
selecting individual ranks.

The MPI executor still supports blocking, all-rank
`collective_rpc("sleep", args=(["kv_cache"],))` and the corresponding wakeup RPC.
These calls reach the same worker drain and memory-transition protocol as
`LLM.release()` and `LLM.resume()`. Existing MPI callers need not migrate for this
change. New integrations should use the public release/resume APIs to work with
both MPI and Ray. When a cache transceiver is attached, release only weights or other supported tags and leave KV pools resident.

Ray wakeup also requires whole-group completion. Use `LLM.resume(tags)` or
`await AsyncLLM.resume(tags)`. A blocking, all-worker `collective_rpc("wakeup")`
uses the same group gate; rank-selected and non-blocking wakeup calls are rejected.
Outside a memory transition, other RPCs retain their normal rank-selection and
non-blocking behavior. During a transition, only `get_memory_status` is allowed.
It reports the driver's group gate (`parking` or `waking`) and the last confirmed
parked tags without waiting for actors. This is not a per-rank completion report.
After the transition, status queries read the workers again.
Private worker methods and recursive `call_worker_method` dispatch are rejected
so they cannot bypass the group gate.

Ray rejects request submission while a memory operation is in progress.
Before validation, Ray waits for earlier calls on each serial worker actor to
complete. This queue wait has no deadline and does not consume the validation
deadline. A slow non-blocking weight update does not by itself terminate the group.
Cancellation during this queue wait, before memory-operation dispatch, leaves
the worker group running. Resuming already-active tags does not drain requests.
Configuration validation and recovery-status checks have a 300-second deadline.
On Ray, sleep and wakeup execution have no fixed completion deadline: request
draining and reconstruction of large HOST tiers can take longer. Admission stays
closed until all workers complete. A stalled drain or reconstruction requires
operator action; elapsed time alone does not terminate a healthy worker group.
MPI allows a peer to take longer than 30 seconds to rebuild native V2 KV backing.
Outside managed standby, disk I/O acknowledgements allow 30 seconds plus
one local I/O duration per peer to account for a shared device. Transport
registration includes its own reconstruction budget. Other acknowledgements,
including the final MNNVL COMMIT after reconstruction, retain their 30-second deadline. PREPARE,
ABORT, and shutdown acknowledgement waits also remain bounded.
Sleep and wakeup validate every worker before dispatching the memory operation.
Invalid wakeup arguments or a disabled sleep feature return a validation error
without changing memory or terminating the worker group.
Timeouts, actor loss, execution cancellation, and multi-rank execution failure keep
admission closed and request termination of every actor without automatic restart.
After other single-worker execution errors, the driver checks the worker's memory
status with the same deadline while admission stays closed. A consistent `running`
or `parked` reply restores the corresponding driver admission state; a failed,
transitional, invalid, or unavailable status closes admission permanently.
When admission is permanently closed, `get_memory_status()` reports `failed`;
health checks fail and pending generation results receive an engine-dead error.
Create a new worker group to resume service.
Actor termination is asynchronous and is not proof of remote KV-transfer fencing.
Group-wide post-drain capacity validation and automatic rollback are not supported.
`CPU` and `PINNED` KV release reject a configuration with no nonzero HOST or DISK
tier below all GPU levels before memory-operation dispatch. This validation error
does not terminate the worker group. A valid tier layout does not guarantee enough
capacity. For example, a `CPU` or `PINNED` KV release can fail when retained pages
do not fit in the configured cold tiers. In a multi-rank Ray group, this failure requires a new worker
group even if the failing rank has not changed memory. Other ranks may already
have released memory, and the driver does not establish a safe group-wide abort.
Configuration preflight does not reserve capacity or replace post-drain checks.

`release()` first closes request admission and drains work already in flight.
Generation remains rejected until all parked tags have been restored. The
synchronous MPI/local and asynchronous Ray paths use the same admission states:

| State | Meaning |
| --- | --- |
| `running` | Requests are admitted and no tags are parked |
| `parking` | Admission is closed and release is in progress |
| `parked` | At least one tag remains released |
| `waking` | A restore is in progress |
| `failed` | A memory operation might have partially mutated runtime state |

Distributed status replies must agree. A disagreement is reported as a runtime
failure instead of choosing one worker's view.

Retries are idempotent. Releasing tags that are already parked or resuming tags
that are already active succeeds without repeating a memory operation.
Releasing additional tags while already parked is rejected; resume the runtime
first. New operations are also rejected during transitional and failed states.

## Memory tags

| `ExecutorMemoryType` | Tag value | Contents |
| --- | --- | --- |
| `MODEL_WEIGHTS_MAIN` | `model_weights` | Main-model parameters |
| `MODEL_ENGINE_MAIN` | `model` | Other main-model engine allocations |
| `MODEL_WEIGHTS_DRAFT` | `draft_model_weights` | Draft-model parameters |
| `MODEL_ENGINE_DRAFT` | `draft_model` | Other draft-model engine allocations |
| `KV_CACHE` | `kv_cache` | KV-cache allocations, including native V2 pools; see [V2 Compatibility](#v2-compatibility). |
| `SAMPLER` | `sampler` | Sampling resources |
| `DRAFTER` | `drafter` | Drafting resources |
| `GUIDED_DECODER` | `guided_decoder` | Guided-decoding resources |
| `SPEC_RESOURCES` | `spec_resource_manager` | Speculative-decoding resources |
| `MODEL_EXTRA` | `model_extra` | Additional model resources |
| `EXTRA_RESOURCES` | `executor_extra` | Additional executor resources |

The enum also has `_no_capture_init_kv_cache` and
`_no_capture_init_extra_resources`. These mark initialization stages whose
allocations are intentionally not captured in sleep-enabled pools, so they are
not useful sleep targets.

Selecting `model` does not imply `model_weights`. Select both to release model
parameters and the other main-model engine allocations.

The `SPEC_RESOURCES` tag also covers decoder metadata created on the first
forward. Persistent metadata is backed up. Rejection-sampling buffers are
zeroed on wake without a backup because sleep drains all requests first.

### V2 Compatibility

Enabling `SleepConfig` no longer automatically changes a selected V2 manager to
V1. Unsupported V2 KV sleep configurations fail explicitly instead. This changes
behavior for configurations that previously used the automatic V1 fallback.
There is no new automatic fallback for sleep.

Cache transceivers and KV-moving connectors, including host-staged connectors,
prevent V2 KV release. MiniMax-M3 also rejects KV release when
sparse KV offload is enabled or when it has optional index-V buffers. Kimi K3
and GLM5-Next reject KV release when their manager selects fused KDA MTP replay,
not ordinary KDA replay. These checks apply to all restore modes. Exclude
`KV_CACHE` when releasing other supported tags, such as model weights. A release
with no explicit tags includes KV cache and is therefore rejected for these
configurations.

The C++ NIXL and Mooncake transceivers keep their staging buffers resident.
Releasing `executor_extra` does not reclaim those buffers because connected
peers retain their memory registrations until the transceiver shuts down.

Capacity-only connectors do not prevent V2 KV release. These restrictions apply
to the sleep operation, not to V2 serving without KV sleep.
Mixed V1/V2 target and draft managers also reject KV sleep before draining;
weights-only release remains available. Mixed-precision KV with `SleepConfig`
remains rejected during configuration validation until that combination is qualified.

### Allocation Ownership

Release affects allocations captured by the TensorRT-LLM virtual-memory allocator
and registered with a requested tag, plus native KV-cache manager V2 pools under
the `KV_CACHE` tag.

In Modeling V1, multi-GPU MegaMoE (CuTe DSL and DeepGEMM) allocates symmetric
communication buffers outside the tagged pools. These buffers stay on the GPU
even when you call `release()` without tags. For CuTe DSL, keep the default
non-KV restore modes to preserve local synchronization counters.

On SM107, the Modeling V2 MegaMoE paths for GLM-5.2 high-throughput, Kimi K3
DEP16, and MiniMax-M3.1-Flash DEP decline `sleep_config` during routing.
`modeling_v2="auto"` falls back to the built-in model when available;
`modeling_v2="require"` reports the incompatibility. The executor also
checks live workspaces before serving. Their local barrier counters must stay
in phase with peer signals, and these paths have no protocol to checkpoint
both together. The check applies even if you plan to release only `kv_cache`.
The separate [resident checkpoint lifecycle](checkpoint-lifecycle.md) does
not support these models.

Keep `MEGAMOE_UGPU_LAYOUT` unset or set it to `none` when using `sleep_config`.
The model loader rejects other values because localized expert weights would
remain outside the tagged pool.

The executor releases its padding and diagnostic guard caches
before native KV release and recreates them after the final parked tag is restored,
or after a recovered release. Partial KV wake does not recreate padding while
other tagged speculative buffers remain unavailable.
Recreation uses the normal model initialization path, not the old cache identity.
Captured graphs and their stable backing interfaces remain intact. Every prior
padding variant and guard reservation must be rebuilt before the rank reports
completion; failure keeps admission closed. This does not enable live user-request
preservation. Cache/Batch object retention is an internal implementation detail,
not a sleep/wake compatibility guarantee. For `CPU` and `PINNED`, capacity
preflight accounts for pages that retiring padding and guard caches will free.
Pages shared with a retained cache or another holder still count.
`NONE` and `MEMSET` discard KV contents and reusable prefixes
and release HOST pool backing; `CPU` and
`PINNED` place held pages in the configured HOST/DISK tiers first, then offload
reusable pages into the remaining capacity. Existing held cold pages are not
displaced by reusable pages. Reusable pages may be dropped under capacity pressure.
This held-first policy applies only to sleep, not normal inference eviction.
These modes require a nonzero HOST or DISK tier below all GPU levels. KV release in `CPU` or
`PINNED` mode warns when the host tier below all GPU levels is smaller than their
combined GPU quota. Weights-only release and KV discard modes do not use native
KV host-tier backup capacity. Tagged Torch buffers can still require separate
host backups, including in KV discard modes. See
[V2 sleep and wakeup](kvcache.md#sleep-and-wakeup-with-v2).

V2 flushes streaming KV events after native release, including a failed release.
Event delivery remains best effort. Dropped batches are counted and logged; they
do not replace the memory-operation result or prevent rollback of earlier managers.
A completed sleep is not proof that an external router received the invalidation.
When discard clears native reuse state, it also clears dependent route and
conversation metadata. Preserve-mode eviction can also drop reusable pages.
A recovered release invalidates dependent metadata if its native reuse epoch
changed. This check is conservative: entering preserve-mode eviction advances
the epoch even if no page is ultimately dropped.
An MPI rank-0 abort after a reuse epoch change stops the group because peers
can have different reusable prefixes. An earlier abort preserves the
pipeline-rebalance drain countdown and can release the prepared peer barriers
if no peer has started to commit. Once ranks enter a collective MNNVL detach,
a subsequent KV release failure stops the group. This applies to checkpointable
MoE all-to-all workspaces and, in managed standby, all-reduce workspaces.

Ordinary `LLM.release()` and `LLM.resume()` leave native MNNVL all-reduce
workspaces resident, including those using single-node POSIX FD handles.
Their Torch control flags follow the configured restore mode of the tag that
allocated them. Use a preserving mode for that tag.

After a successful tagged release, the CUDA virtual-memory manager logs
`retained_host_backup_bytes` for each tag. This is the retained CPU/PINNED backup
size for tagged allocations, including allocator slabs, not just live tensor
payload. Repeated release reports the retained total without copying again.
It excludes native KV tiers, sparse-arena backups, other host allocations, and
checkpoint overhead; it does not measure checkpoint size.

The V2 construction scope preserves tagged Torch buffers even with `NONE` or
`MEMSET`. Native KV/SSM pools follow the selected mode, but Torch metadata and
scratch buffers do not. In particular, enabled in-forward Mamba snapshot staging
can be large: its 512 MiB sizing target is not a hard cap when one row exceeds
that size. Do not assume that discard leaves only small host metadata.

### V2 Wake Latency

Discard removes native GPU and HOST pool backing, including host registrations.
Wake restores their saved capacities and waits for HOST backing to be populated
and registered before reporting success. Refill failure is a wake failure, not
a latent serving error. The native manager retains saved capacities on failure;
a failed host-fill latch requires a new manager. Python serving controls fail
closed after a wake failure and require a new worker group.

Fresh GPU pools are zeroed in every mode before preserved pages are copied back.
This initializes masked attention tails and internal replay counters without
discarding preserved live pages.

Preserving sleep retains native host-tier backing, so wake does not recreate
that entire tier. Neither mode has a constant-latency guarantee. Measure release,
wake, first-request latency and host residency across repeated cycles when
varying `host_cache_size`. Large-tier refill and GPU zeroing costs remain
performance-validation work; no latency target has been established here.
Process restore and transport re-registration are separate capabilities.

## Restore modes

`SleepConfig.restore_modes` controls how each tagged allocation is restored:

| Mode | Sleep behavior | Wakeup behavior |
| --- | --- | --- |
| `CPU` | Copy to pageable host RAM, then release GPU physical memory | Copy the host backup to new GPU memory |
| `PINNED` | Copy to pinned host RAM, then release GPU physical memory | Copy the pinned backup to new GPU memory |
| `DISK` | Save contents to local disk and release GPU physical memory | Read the backup into new GPU memory |
| `NONE` | Release GPU physical memory without preserving contents | Map new memory without restoring old contents |
| `MEMSET` | Release GPU physical memory without a host copy | Map and zero new GPU memory |

For `DISK`, set `sleep_config.disk_backup_dir` to an absolute path on local storage on each worker.
Use a writable filesystem that supports direct I/O and has enough space for the backups.
TensorRT-LLM does not check whether the filesystem is local.
KV cache does not support this restore mode. If a backup write or restore read fails, the worker reports the error and retires the affected allocation. Restart the worker and reload the model from its original checkpoint.
Each process probes direct reads, writes and preallocation when it first opens
a backup directory. Allocations share one anonymous file per directory. Each
reserves an aligned range at allocation time, even before the first sleep.
Standby reports `host_backup_bytes` and `disk_backup_bytes` for the tags
selected in the most recent successful managed sleep, summed across ranks.
The disk count includes padding on valid backups. Neither count estimates
total storage reserved by the process. A directory that runs
out of space after the probe can still cause a CUDA out-of-memory error during
model loading. Retired ranges can be reused. The file closes when its last
allocator or backup is released.

The Python allocation `scope(..., disk_backup_dir=...)` inherits the parent
directory when omitted. Select an absolute directory explicitly for a
top-level DISK scope. The C++ four-argument `pushVirtualMemoryAllocator`
overload takes the absolute directory explicitly. The three-argument overload
does not configure DISK backing. Only allocations with mode `DISK` open
the directory. Inside `NONE` or `MEMSET` scopes, `preserve_contents()`
keeps metadata in host memory even if another tag uses disk backing.

For example, preserve model weights in pinned host memory and discard the KV
cache:

```python
sleep_config = SleepConfig(
    restore_modes={
        ExecutorMemoryType.MODEL_WEIGHTS_MAIN: "PINNED",
        ExecutorMemoryType.KV_CACHE: "NONE",
    }
)
```

The KV-cache restore mode defaults to `NONE`. Other unlisted tags default to
`PINNED` when the runtime prefers pinned backup memory, and otherwise to `CPU`.
Model weights are therefore preserved in host RAM by default. Host memory must
have enough capacity for all allocations using `CPU` or `PINNED`.

Enabling `sleep_config` changes model loading because TensorRT-LLM must create
tagged CUDA virtual-memory pools and route allocations through them. Enable it
only for instances that will use sleep and wakeup.

## GPU Memory Service weights

Weights loaded with `load_format="gms"` are managed by GPU Memory Service
(GMS), not by the TensorRT-LLM sleep virtual-memory allocator. They have no
`model_weights` or `draft_model_weights` sleep tag.

When a sleep request contains a weight tag:

- Ordinary virtual-memory-managed weights follow their restore mode, and their
  GPU physical memory is released.
- GMS-managed weights are skipped. They remain in the shared GMS GPU memory
  pool and are not copied to host RAM by TensorRT-LLM sleep.
- Other requested, non-GMS allocations remain eligible for release.

GPU-memory usage might therefore not fall by the full model-weight size with
GMS loading. GMS mappings and sessions have a separate lifecycle.

## Failure and lifecycle behavior

- Invalid or explicitly empty tag lists raise `ValueError`.
- Release and resume require `sleep_config`.
- Calls synchronize CUDA work before changing mappings and before returning.
- Distributed operations coordinate all ranks. An error after ranks begin
  changing memory can put the worker in a terminal failed state because a
  partially changed distributed state cannot be safely reconciled.
- A host-memory backup is usable only by the same live runtime process.
- Put `resume()` in a `finally` block if the LLM must remain usable when the
  caller's intervening work fails.

## Control-plane HTTP endpoints

`trtllm-serve` can expose authenticated runtime-control routes for the
PyTorch HTTP text-generation server. The feature is opt-in and requires the
secret to come from the environment:

```bash
export TRTLLM_RUNTIME_CONTROL_API_KEY='replace-with-a-long-random-secret'
trtllm-serve Qwen/Qwen3-8B --enable_sleep_mode
```

If the YAML configuration has no `sleep_config`, the command creates a default
`SleepConfig`. An explicitly configured `sleep_config` is preserved. Sleep
mode is rejected for gRPC.

The enabled routes are:

```text
POST /release_memory
POST /resume_memory
GET  /memory_status
```

The [GPU memory monitor's](memory-monitor.md#asking-for-a-report)
`GET /memory_report` uses the same request signing but not sleep mode. It is
served only when the monitor runs in full mode (`memory_monitor_config.mode:
full` or `TLLM_MEM_MONITOR=1`), the key is set, and the server has a single
frontend (`num_serve_frontends: 1`); otherwise the route does not exist and
requests get 404. See [Asking for a report](memory-monitor.md#asking-for-a-report).

The POST body is optional. An omitted body or `{}` selects the defaults
described in the Python API. To select specific resources, send
`{"tags":["model","model_weights"]}`.

Every request must include these headers:

- `x-trtllm-runtime-control-auth: sha256=<hex digest>`
- `x-trtllm-runtime-control-timestamp: <Unix seconds>`
- `x-trtllm-runtime-control-nonce: <32 lowercase hexadecimal characters>`

The digest is HMAC-SHA256 over this byte sequence:

```text
b"trtllm-runtime-control-v1\n"
+ uppercase_method_ascii + b"\n"
+ registered_route_path_utf8 + b"\n"
+ decimal_timestamp_ascii + b"\n"
+ lowercase_hex_nonce_ascii + b"\n"
+ exact_transmitted_body
```

The route path has one leading slash, no trailing slash, and excludes any
deployment root path and query string. Sign an empty byte string for a GET or a
body-less POST.

The server accepts timestamps up to five minutes old or five minutes in the
future and accepts each nonce only once. It retains accepted nonces through
their complete validity period. If the bounded replay cache fills with live
entries, authentication fails closed until an entry expires. A retried control
request therefore needs a new timestamp, nonce, and signature.

### Managed MPI standby

Set `env_overrides: {TRTLLM_STANDBY_ROLE: active}` in the engine configuration
to start with admission open. Use `standby` to start resident with admission
closed. Exporting the role in the parent shell does not enable standby.
Enable authenticated runtime control endpoints on the HTTP server.
`TRTLLM_STANDBY_LAUNCH_ID` optionally identifies the launch in status.
Managed standby requires a PyTorch MPI worker group, sleep mode, and one
HTTP frontend. Ray and gRPC do not support these routes.

Use signed `GET /standby/status` to read the instance ID, phase, parked tags,
and admission state. The response includes `schema_version: 1`. Send signed `POST /standby/{action}` requests with
`expected_instance_id`, a positive `group_revision`, `operation_id`, and
a `command_id` unique within the operation. Sign the actual path, such as
`/standby/drain`, and the exact transmitted JSON bytes. Sign GET requests
with an empty body. The body can include `schema_version: 1`; omitted
versions are interpreted as version 1.

1. `bind` acquires an unbound instance using a newer revision.
2. `drain` closes admission and waits for accepted work to retire.
   `cancel_drain` can restore the prior phase before memory mutation.
3. `sleep` parks a drained instance. Optional `tags` select the resources.
4. `wake` restores parked tags. Omitted `tags` restore all parked resources.
5. `activate` opens admission only after all tags are resident and the
   transport is ready. Wake alone keeps admission closed. Activation starts a
   new cancellation boundary, so a subsequent drain can be cancelled.
6. `finish` releases ownership once the instance is in a permitted stable phase.

Drain, sleep, and wake accept `timeout_seconds` (greater than zero and at
most 3600, default 60). This budget starts when the frontend receives the
command. Status and other commands have a 60-second RPC timeout.
An expired RPC returns HTTP 504. Check status before retrying. Include the slowest rank's disk I/O, KV
reconstruction, registration and readiness checks in the budget.
Managed sleep and wake have a hard deadline, including completion and rank
acknowledgements. Expiry before memory mutation is recoverable. Once mutation
starts, a watchdog terminates the worker group on expiry, including during
disk I/O and native KV reconstruction. The status endpoint can disappear.
Activation requires a fresh vote confirming that all ranks can transfer KV.
During agent recovery, status reports `transport_ready: false` and activation
keeps admission closed.

The worker validates each command before execution. An exact retry in the
same operation returns its existing status or cached result. After 128 commands
including the bind, the worker rejects new work under this operation. Exact retries and
the steps needed to exit remain available. Cancel a pending or completed drain,
activate a ready worker if needed, then finish and bind a newer revision.
Use a new signature and nonce for
every HTTP retry. Stale fencing IDs, different parameters under an existing
command ID, and out-of-order actions return HTTP 409. Failed worker commands
return HTTP 500 with the status snapshot and `error.message`. The signed
status endpoint remains readable while the failed worker is alive. Check status after a
failed or timed-out transition before deciding whether cancellation or a
new command is permitted.

For public streams, rank 0 acknowledges admission on the result stream so
the frontend can send headers and keepalives before the first token. If no
reply arrives within 5 seconds, the frontend cancels the submission and
returns HTTP 503 with `Standby could not confirm admission
in time.` An explicit admission closure has a different message. A detected
worker failure returns HTTP 500.

The context endpoint returned by `/server_info` stays valid during weights-only sleep and wake.

Managed standby requires fabric handles to park MNNVL all-reduce workspaces.
Each workspace follows the allocation tag of its control flags, including
workspaces retained by CUDA graphs. For example, if warmup grew the workspace
under `executor_extra`, waking only `model` leaves that workspace parked until
`executor_extra` is restored. Untagged flags stay resident, so their workspace
follows the model engine tag.

For managed MNNVL operations, all ranks approve entry before COMMIT launches
the native collectives. Once COMMIT is dispatched, each approved rank follows
the same collective sequence. A deadline watchdog fail-stops the worker group
if native execution blocks or the operation cannot finish in time.

Request admission stays closed after wake until the controller activates the
instance. With a cache transceiver attached, leave KV memory resident.

This Python example signs and sends matching bytes:

```python
import hashlib
import hmac
import json
import os
import secrets
import time

import requests

key = os.environ["TRTLLM_RUNTIME_CONTROL_API_KEY"].encode()


def auth(method: str, path: str, body: bytes) -> dict[str, str]:
    timestamp = str(int(time.time()))
    nonce = secrets.token_hex(16)
    payload = (
        b"trtllm-runtime-control-v1\n"
        + method.upper().encode("ascii")
        + b"\n"
        + path.encode()
        + b"\n"
        + timestamp.encode("ascii")
        + b"\n"
        + nonce.encode("ascii")
        + b"\n"
        + body
    )
    digest = hmac.new(key, payload, hashlib.sha256).hexdigest()
    return {
        "x-trtllm-runtime-control-auth": f"sha256={digest}",
        "x-trtllm-runtime-control-timestamp": timestamp,
        "x-trtllm-runtime-control-nonce": nonce,
    }


body = json.dumps(
    {"tags": ["model", "model_weights"]},
    separators=(",", ":"),
).encode()
response = requests.post(
    "http://localhost:8000/release_memory",
    data=body,
    headers={
        "content-type": "application/json",
        **auth("POST", "/release_memory", body),
    },
)
response.raise_for_status()

status = requests.get(
    "http://localhost:8000/memory_status",
    headers=auth("GET", "/memory_status", b""),
)
print(status.json())

resume_body = json.dumps({"tags": ["model_weights"]},
                         separators=(",", ":")).encode()
requests.post(
    "http://localhost:8000/resume_memory",
    data=resume_body,
    headers={
        "content-type": "application/json",
        **auth("POST", "/resume_memory", resume_body),
    },
).raise_for_status()
```

A status response has this shape:

```json
{
  "state": "parked",
  "parked_tags": ["model"]
}
```

The `parked_tags` list is sorted lexicographically by tag value.

Successful POST requests return `{"status":"success"}`. Invalid tags return
HTTP 400, conflicting transitions return 409, authentication failures return
401, and unexpected worker failures return 500.

Treat the control key as an administrative secret and expose these routes only
to a trusted control plane. Coordinate traffic draining before release when
clients can race with the operation, and wait for `running` before resuming
normal traffic. Host memory must remain available until restore completes.

The older `enable_rl_control_endpoints`, `x-trtllm-rl-control-auth`, and
`/update_weights` surface remains as a deprecated compatibility path for
custom `AsyncLLM` integrations. It cannot be enabled together with generic
runtime control, and `--enable_sleep_mode` never exposes `/update_weights`.

## Implementation overview

At model creation, eligible allocations enter tagged CUDA virtual-memory pools.
Sleep selects allocations by tag, optionally copies contents to CPU or pinned
storage, unmaps them, and calls `cuMemRelease` on their CUDA physical allocation
handles. Wakeup calls `cuMemCreate`, remaps new handles at the reserved virtual
addresses, and restores or initializes contents according to `SleepConfig`.

Native V2 KV pools use the cache manager's own storage lifecycle. Preserving
modes move retained pages through its cache tiers; destructive modes discard KV
contents and reusable prefixes. Wakeup restores pool capacity and initializes
execution state before inference resumes. The executor recreates its internal
caches through normal initialization; their identities need not survive sleep.
GPU pool virtual addresses and metadata buffer addresses stay stable; page and
scratch slot IDs may change. KV and SSM indices are refreshed before graph replay
so kernels address the restored pages.

KV sleep with multiple locality domains is rejected before memory changes.
Disable locality domains or exclude the KV cache tag. Ordinary inference with
locality domains is unaffected.

Stable virtual addresses do not preserve external memory registrations. Unmapping
GPU or HOST backing can invalidate registrations and exported placement metadata.
A host-staging lender can remain attached. Before release, finish all leases
and arrival marks, deregister held regions, and drain copies and fetches.
The manager checks for outstanding access during preflight and again before
release. A failed copy with unconfirmed completion prevents release.
Staging stays resident and new leases use the restored page indices.

The native preservation planner can use a healthy REMOTE tier, but never counts
capacity on a failed remote level. The serving CPU/PINNED configuration still
requires a nonzero HOST or DISK tier below all GPU tiers. A remote failure during
an actual transfer can still fail release; preflight is not a health guarantee.

Principal implementation locations are:

- Synchronous API: `tensorrt_llm/llmapi/llm.py`
- Asynchronous API: `tensorrt_llm/llmapi/async_llm.py`
- Serving and authentication: `tensorrt_llm/serve/openai_server.py` and
  `tensorrt_llm/serve/runtime_control_auth.py`
- Workers: `tensorrt_llm/executor/base_worker.py` and
  `tensorrt_llm/executor/ray/gpu_worker.py`
- Allocation tagging: `tensorrt_llm/_torch/pyexecutor/py_executor_creator.py`
  and `tensorrt_llm/_torch/models/checkpoints/memory_init.py`
- Python VMM wrapper: `tensorrt_llm/_torch/virtual_memory.py`
- Native V2 KV pools: `cpp/tensorrt_llm/batch_manager/kv_cache_manager_v2/`
- CUDA VMM: `cpp/tensorrt_llm/runtime/virtualMemory.cpp` and
  `cpp/include/tensorrt_llm/runtime/virtualMemory.h`
- GMS adapter: `tensorrt_llm/_torch/memory/gpu_memory_backend.py`
