<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Persistent forward experiments

This experimental path replaces a running worker's **complete core forward**.
It retains the worker processes, model instances and checkpoint weights. It is
not a live migration between parallel layouts. Existing requests finish before
replacement; benchmark the candidate only after `install` returns READY.

## Start a host

The host must select its trusted adapter **before workers start**. For an ordinary
decoder without request state across steps (e.g. a conventional dense decoder with
attention KV, V1 or V2):

```bash
export TLLM_FORWARD_HOT_RELOAD_ADAPTER=default
export TLLM_FORWARD_HOT_RELOAD_STATELESS=1
export TLLM_FORWARD_HOT_RELOAD_TIMEOUT_S=300
```

There is one built-in adapter, selected by `default`. Its only state rule: once
startup warmup has finished it looks for forward-state owners on the core (see [Request state](#request-state)), so
owners must be constructed by the end of startup warmup. If it finds some, it resets
them at every install. If it finds none, it requires `STATELESS=1`, the host's
assertion that the core keeps no request state across steps; otherwise startup
fails. Do not set it to cover look-back rings, recurrent state or other
per-request state that has no owner reset hook.

The built-in adapter supports the existing `model_engine.model.model` core path,
eager execution and ordinary decode CUDA graphs. Each optional feature is accepted
on its own precondition, independent of whether the core has owners: PD (a
transceiver with the idle contract, see [Coordinated PD experiments](#coordinated-pd-experiments)),
speculation drafted inside the target, the prefix-cache keep opt-in, and
recurrent-state KV managers that implement the reset hook. It rejects compile,
prefill graphs, PP, context parallelism, LoRA, KV connectors, separate draft engines, reserved KV guard pages (set when the diagnostic `TRTLLM_KV_GUARD_PAGE`
is enabled) and extra resource managers. This is an
execution-contract restriction, not a model-name whitelist. Custom adapters can
support additional configurations, except PP, context parallelism and multi-rank
Ray, which are refused for every adapter. Both KV cache managers work with the built-in
adapter: V2 (`kv_cache_config.use_kv_cache_manager_v2`, default `True`) and V1.

Use MPI/IPC workers; multi-rank Ray is not supported by this control transport.
Every rank must receive the same startup adapter settings and factory dependencies.
Use the default ZMQ DEALER transport for an external client, not the optional
single-peer `TLLM_LLMAPI_ZMQ_PAIR` mode.

In the persistent Python experiment driver, after constructing its LLM and starting
the worker, export its existing authenticated RPC connection:

```python
# Add examples/forward_hot_reload to the driver's Python module search path.
from client import export_connection

# llm = LLM(...) with the experiment's normal model and engine arguments.
# Run an initial small generation if the driver starts workers lazily.
export_connection(llm, "/tmp/forward-experiment-connection.json")
# Keep this process and llm alive; continue using the normal benchmark/generate API.
```

The connection file is created exclusively with mode 0600 and contains worker
credentials. It is for a trusted experiment agent on the same host/IPC namespace.
Existing workers without the startup opt-in must be restarted once to enable it.
Do not submit generation work concurrently from another driver during experiments.

## Submit from another process

Run the client in the matching TRT-LLM Python environment:

```bash
python examples/forward_hot_reload/client.py install \
  --connection /tmp/forward-experiment-connection.json \
  --candidate examples/forward_hot_reload/identity_candidate.py \
  --operation-id trial-001

python examples/forward_hot_reload/client.py status \
  --connection /tmp/forward-experiment-connection.json

python examples/forward_hot_reload/client.py restore \
  --connection /tmp/forward-experiment-connection.json \
  --operation-id restore-001
```

The client reads source bytes once and sends their SHA-256 alongside them. Workers
load those exact bytes in fresh module namespaces. READY install responses include
the version and rank results. Status is a nonblocking snapshot from rank zero;
it is not a fresh distributed health probe. `TLLM_FORWARD_HOT_RELOAD_TIMEOUT_S`
bounds the drain and, once every rank has reached the safe point, the install
again; on expiry rank zero fences the group (request admission stays closed).
On timeout, inspect status and treat FAILED as requiring group restart; a client
timeout does not cancel GPU work. Since the drain and the install each get the
timeout, set the client RPC timeout above 2 × `TLLM_FORWARD_HOT_RELOAD_TIMEOUT_S`
(the example clients default to 900 s, above 2 × the default 300 s).
If you raise `TLLM_FORWARD_HOT_RELOAD_TIMEOUT_S`, raise the clients' `--timeout`
(`client.py` / `pd_client.py` CLI), or both `reload_pd(timeout_s=...)` and
`rpc_endpoint(..., timeout_s=...)` when calling `pd_client` from Python, above
2 × the new value.
The worker retains the 128 most recently accessed operation results. Reusing an
older consumed operation ID is rejected rather than executing it again; query
status and choose a new ID for a new experiment. Small ID/hash tombstones grow
with experiment count, while source payloads and evicted responses are released.

The same driver can use `llm._collective_rpc("forward_hot_reload_install", kwargs=...)`
instead. These are internal experimental APIs, not new public `LLM` methods or
serving YAML fields. Note that `llm._collective_rpc` does not accept a response
timeout and waits synchronously on the MPI RPC client if a live worker never
replies; prefer the example CLI (`client.py --timeout ...`) when you need a
bounded response wait (a client timeout bounds waiting only and does not cancel
work already sent to the worker).

## Write a candidate

```python
def forward(core, *args, **kwargs):
    # Use already-loaded core weights and the original input/output contract.
    # Implement new prefill/decode/layer computation here.
    return type(core).forward(core, *args, **kwargs)
```

The identity example delegates to the original class method. It is only a smoke
test, not an optimization, and assumes no pre-existing instance forward override.
Calling `core.forward` here would recursively call the candidate itself.

Allocate candidate scratch space in the optional `prepare(core)` hook.
Store it in module globals or another candidate-owned object.
The runtime clears the retired module's globals after cleanup and before the next
candidate's `prepare(core)`. Remove external callbacks in `cleanup(core)`.
Do not call retired candidate functions.
Do not overwrite permanent weights or model state.

Do not run GPU collectives or change the model at import time.
Use the optional `cleanup(core)` hook to release local resources.
Keep both hooks local to each rank. Worker shutdown does not coordinate cleanup
across ranks. All ranks agree at `pre_warmup` after preparation and state reset,
before collective warmup and graph capture.
Import required installed kernel packages normally;
the first version transports one Python source file, not arbitrary dependency trees.
It does not unload/replace already-registered native operators. Content-addressed
JIT kernels can be used when their lifetime obeys the graph/resource contract.

All workers execute the same staged operation:

```text
drain → validate/load → rank agreement → [KV keep-cache plan] → retire old graphs
      → cleanup old candidate → bind new forward → prepare → reset
      → pre_warmup consensus → warmup/capture → reset captured state
      → rank agreement → publish READY → published/acked receipt → resume admission
```

Preparation rejection preserves the active version. Once installation starts, any
failure conservatively fences the worker group; this version does not attempt to
recover unknown mutated CUDA state. The external experiment supervisor must restart
failed workers. `restore` uses the same retirement/reset/capture sequence, preserving
the original class-vs-instance method binding.
If one rank fails inside installation while peers enter a GPU collective, the
RPC timeout closes admission but cannot interrupt that collective. An external
watchdog must terminate the entire worker group in this case.
Normal executor teardown also closes the reload runtime: it retires graphs,
cleans up and unregisters any active candidate, and detaches the original core
without recapturing. A runtime that failed during installation retains potentially
live resources and requires process termination rather than pretending shutdown
safely released them; a fence that finds the runtime READY or PREPARING still
releases on close.

## Support a differently wrapped model

Set `TLLM_FORWARD_HOT_RELOAD_ADAPTER=my_host_adapter:create_adapter`. The installed
factory receives the `PyExecutor`, and returns an object implementing:

| Member | Required behavior |
| --- | --- |
| `core` | Stable eager model object whose complete `forward` is replaced |
| `check_supported()` | Reject unsupported wrappers, modes and state contracts before mutation; no collectives |
| `retire_graphs()` | Retire all graphs that transitively invoke this core, including outer/private graphs |
| `reset_state()` | Invalidate previous request/prefix/recurrent state, preserving graph-referenced addresses |
| `warmup_and_capture()` | Exercise the new forward and recapture all relevant graphs in coordinated order |

Optional members: `reset_captured_state()` (reset only warmup-mutated state after
capture, when a captured graph keeps a padding-dummy KV cache open),
`begin_install(kv_compatible=...)` and `install_report()` (KV keep-cache planning,
see below) and `note_install_step(step)` (install timing).

The host supplies this adapter; submitted candidates cannot choose their own safety
adapter. A model with request state across steps (look-back rings, per-step tables,
speculative windows) must account for it in addition to KV. Model routing and
weight loading remain unchanged. Forward scheduling means computation/communication
inside the core; the executor's request scheduler remains outside this interface.

## Verification

Standalone CPU tests load the hot-reload sources without TRT-LLM native libraries
(the state, KV keep-cache and CUDA tests also need PyTorch):

```bash
python -m pytest --noconftest -q \
  tests/unittest/_torch/test_forward_hot_reload.py \
  tests/unittest/_torch/test_forward_hot_reload_control.py \
  tests/unittest/_torch/test_forward_hot_reload_client.py \
  tests/unittest/_torch/test_forward_hot_reload_pd.py \
  tests/unittest/_torch/test_forward_hot_reload_state.py \
  tests/unittest/_torch/test_forward_hot_reload_kv_keep_cache.py \
  tests/unittest/grpc/openengine/test_reload_connection.py
```

They are registered in the CPU CI list (`l0_cpu.yml`), and `test_forward_hot_reload_cuda.py` is registered in `l0_h100.yml`:

```bash
python tests/unittest/_torch/test_forward_hot_reload_cuda.py
```

The CUDA test uses a small torch core and actual CUDA graph replay: changed outputs,
baseline restoration, unchanged weight addresses and close with an active
candidate, plus an in-place DSpark worker reset that a captured graph reads. It
skips without CUDA. It does not substitute for real checkpoint accuracy, real
MPI/NCCL or performance validation.

`gpu_check.py` runs the same swap on a real engine (default KV cache manager,
prefix reuse and decode CUDA graphs on). It installs an identity candidate
(outputs unchanged), a zero candidate (outputs change) and restores (outputs
back), then exits 0 on PASS. A small model has no forward-state owner, so it
needs `STATELESS=1`:

```bash
TLLM_FORWARD_HOT_RELOAD_ADAPTER=default TLLM_FORWARD_HOT_RELOAD_STATELESS=1 \
  python examples/forward_hot_reload/gpu_check.py --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --tp 2
```

## Request state

For a core that keeps request state across steps, start the host as above but
without `TLLM_FORWARD_HOT_RELOAD_STATELESS=1`: it is not needed when the core has
owners. Keep the model's
existing KV-cache manager and configuration (KV-v2 is accepted by this adapter).

The adapter does not match model names, and a model does not declare anything for
hot reload. Request state is reset by the objects that own it
(`_torch/pyexecutor/forward_hot_reload_state.py`):

- **Forward-state owners.** A component that keeps per-request state across steps
  implements `reset_forward_hot_reload_state()` (typically by subclassing
  `ResettableForwardState`, which also registers it) and must be constructed by
  the end of startup warmup. At every reset the adapter
  walks the core's modules, its `tensorrt_llm` and candidate-defined objects and
  their containers (not the engine's `ModelConfig`) and resets every owner it finds. A model family whose state lives
  as plain module attributes registers a provider
  (`register_forward_state_provider`) that returns an owner for such objects. The
  adapter refuses a core with no owner unless the host sets
  `TLLM_FORWARD_HOT_RELOAD_STATELESS=1`.
- **Resource managers** that hold recurrent state must implement the same hook;
  otherwise the adapter refuses them before mutation.
- **Speculation**: one-engine speculation whose drafter is embedded in the target is
  accepted when the spec worker implements the hook, with or without core owners
  (DSpark's `DSv4DSparkWorker` clears its rolling windows, slot maps and confidence
  rows in place). Separate
  draft engines, draft KV pools and other spec resource managers stay rejected.
- Resets run in place, under `torch.inference_mode()`, with device synchronization
  before and after, including the reset **after** graph capture (which keeps the new
  padding dummies' KV open and does not clear the prefix cache again).
- Graphs a model captures privately are retired through the engine's existing
  `clear_blocks_cuda_graph` module hook before the forward changes.

Compile, pipeline and context parallelism, separate draft engines, LoRA, KV connectors and
reserved diagnostic KV guard pages remain rejected. The operation replaces the text
core's forward; it does not replace vision encoders, outer `prepare_request_inputs`
hooks, parallel layout, state layout, weight shapes or PD transfer format.
Candidates must preserve those contracts. No weight or pool reallocation is needed.

## Keeping the prefix cache (opt-in)

By default every install clears prefix reuse and the engine's warmup zero-fills
every KV pool. A host may opt in to keeping the prefix cache:

```bash
export TLLM_FORWARD_HOT_RELOAD_KEEP_PREFIX_CACHE=1
```

A candidate keeps the prefix cache only if its module declares that its cached
K/V values for any prefix are interchangeable with the baseline forward in both
directions (baseline-populated prefixes consumed after `install`, and
candidate-populated prefixes consumed after `restore` — not merely matching
layout and dtype):

```python
FORWARD_HOT_RELOAD_KV_COMPATIBLE = True   # exactly True; anything else resets
```

The forward being replaced must be compatible too: restoring baseline from a
candidate that declared compatibility keeps the cache, while installing a
compatible candidate over an undeclared one resets it. All ranks agree on the decision (any rank's blocker resets everywhere). It
also requires `KVCacheManagerV2` without draft KV, locality domains,
mixed-precision high-pool layers, SWA scratch reuse, host-backed sparse pools, KV
lending or recurrent-state pools. When kept, warmup token-length estimation
(`get_num_available_tokens`) clamps to the minimum truly free GPU slot count
across ranks so long-context warmup never sweeps cached prefixes; when free
slots are exhausted, a bounded cold-LRU fallback budget allows only the few
coldest blocks needed for minimal warmup, CUDA graph capture, and remote-tail
idle rows while preserving the rest of the prefix cache. The full-pool scrub is
skipped, and exactly the pages that retired and new padding dummies used are
zeroed in every buffer of their layer group. At least one validation forward is
required during warmup before reopening admission. `status()["kv_cache"]` reports
`prefix_cache` (`planned` while the install runs, then `kept`, `reset` or
`failed`), the reason, zeroed pages, refused dummies and GPU-cached pages lost.
`planned` under a FAILED status means the install failed before the keep scope
ended.

## Install latency

- Each install logs a phase profile (`Forward hot reload profile [...]`): drain wait,
  prepare, retire graphs, previous-candidate cleanup, bind, candidate prepare,
  resets, warmup/capture, KV zero-fill and every rank exchange.
- A candidate's code filename names its source hash, not the load, so CuTe DSL
  kernels it traces hit `TRTLLM_CUTE_DSL_CACHE_DIR` on a later install of the same
  source.

## OpenEngine

An OpenEngine server started with `TLLM_FORWARD_HOT_RELOAD_ADAPTER` and
`TLLM_EXPERIMENTAL_OPENENGINE_RELOAD_CONNECTION_DIR=<absolute new dir>` (loopback
serving only) publishes the worker's IPC address and key there as
`connection.json` (mode 0600) for an owner-local driver, and removes it on
shutdown. `client.py` and `pd_client.py` accept that file.

## Coordinated PD experiments

Use one coordinator for **all** worker groups that can participate in the
experiment. A normal single-endpoint install/restore on a PD worker is rejected.
PD workers use the built-in adapter like any other worker (with owners, or with
`TLLM_FORWARD_HOT_RELOAD_STATELESS=1` for a core without request state).
The V2 transceiver must implement the hot-reload idle query; legacy transceivers
without that contract are rejected at startup. Transfer sessions, request owners,
peer-handshake waiters, deferred receives and pending executor transfer responses
must drain before mutation. Transfer registrations remain resident.

The frontend admission owner must stop accepting requests and wait for every
already-admitted end-to-end P→D request to finish **before** the coordinator closes
worker gates. Merely stopping new prefill requests is insufficient: an old prefill
might still submit its decode half. An external router is not automatically
paused by the worker RPCs.

For a single persistent benchmark driver, use the included admission owner:

```python
from contextlib import ExitStack
from pathlib import Path
from pd_client import ExperimentIngress, reload_pd, rpc_endpoint

ingress = ExperimentIngress(timeout_s=300)
with ExitStack() as stack:
    endpoints = {
        "prefill": stack.enter_context(rpc_endpoint("/tmp/prefill-connection.json")),
        "decode": stack.enter_context(rpc_endpoint("/tmp/decode-connection.json")),
    }

    # Every request issued by this driver must hold this context until the final
    # decode result arrives, including any asynchronous generator/future completion.
    with ingress.request():
        result = run_complete_pd_request(...)

    result = reload_pd(endpoints, ingress, {
        "prefill": Path("candidate_prefill.py").read_bytes(),
        "decode": Path("candidate_decode.py").read_bytes(),
    })
    # result["state"] == "READY": all groups installed and ingress resumed.

    reload_pd(endpoints, ingress, candidates=None)  # coordinated baseline restore
```

Different P/D layouts may need different candidate files. The coordinator checks
each endpoint's expected hash and every rank's version, under one transaction ID.
It does not prove that different candidate programs are numerically equivalent.
Benchmark and check accuracy after a successful install.

For an external agent, `pd_client.py` also offers a CLI. Supply an actual frontend
owner factory whose `quiesce()` closes admission and drains complete requests,
and whose `resume()` reopens it. Creating a new in-process `ExperimentIngress`
inside that external agent does **not** control a driver running elsewhere.

```bash
python examples/forward_hot_reload/pd_client.py install \
  --group prefill=/tmp/prefill-connection.json \
  --group decode=/tmp/decode-connection.json \
  --candidate prefill=candidate_prefill.py \
  --candidate decode=candidate_decode.py \
  --ingress experiment_frontend:connect_admission_owner
```

`rpc_endpoint` keeps one RPC client per endpoint between calls (a new client costs
about 0.4 s inside the ingress pause); a call made while another is running, such
as a fence during an install, gets its own client.

The coordinator calls `hold → install/restore → release` on each worker group.
Held installations do not reopen admission. A release requires the matching
transaction ID and installed version. A lost coordinator leaves workers held;
there is no automatic lease expiry that could expose different versions. On
an error or ambiguous RPC outcome, the coordinator attempts to fence every
endpoint that acknowledged this transaction's hold (never a group another
transaction holds) and leaves ingress closed. Any group whose hold timed out
or hit a transport error without a definitive worker refusal is checked for
ownership and, unless status confirms this transaction for fencing, reported
under `unresolved holds` because its worker can still become `HELD` for the
failed transaction later and then needs a scoped fence. Inspect status and restart
failed groups; do not blindly retry the entire transaction or manually reopen
the frontend.

## Reading the implementation

1. `client.py` / `pd_client.py`: external RPC submission; the external agent
   never receives the actual `BaseWorker` Python object.
2. `executor/base_worker.py::forward_hot_reload_install`: RPC method on the real
   worker, calling `WorkerReloadControl.submit` locally.
3. `_torch/pyexecutor/forward_hot_reload.py::WorkerReloadControl.submit`:
   closes admission, queues a drain sentinel, waits on a `threading.Condition`
   with separate drain and safe-point install deadlines.
4. `PyExecutor._handle_control_request`: the original inference thread consumes
   that sentinel after drain and synchronization, then calls `execute_safe_point`.
5. `RankReloadProtocol.run`: command/ownership agreement, candidate prepare,
   `pre_warmup` consensus (before collective warmup/capture), install and ready
   exchanges across ranks.
6. `_torch/_experimental/forward_hot_reload.py::ForwardHotReload.install`:
   graph retirement, old cleanup, `MethodType` binding, candidate prepare, reset,
   `before_warmup` (`pre_warmup` consensus), warmup/capture, reset. The adapter
   connects these operations to state owners.
7. `execute_safe_point` publishes transaction ownership on all ranks, validates
   every rank's `published` status, gathers terminal `acked` receipts on rank 0,
   records the result and signals the waiting RPC thread. `submit` either keeps
   HELD or reopens admission, then returns the RPC response.

The RPC server has an asyncio receive/dispatch thread and runs synchronous methods
in an executor thread pool. Each rank's `PyExecutor.worker_thread` performs actual
model execution and hot replacement. Response and PD transport threads are
additional workers; their number is deployment-dependent. A CUDA stream is an
execution ordering mechanism, not a Python thread.
