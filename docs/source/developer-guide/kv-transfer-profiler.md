<!-- Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License. -->

# Correlated KV transfer profiler events

Set `TLLM_PROFILE_CUSTOM_REGIONS` before starting the process.
The value `kv` replaces the default selection. Use
`workflow,mpi,nccl,nanobind,kv` to keep the defaults and add KV events.

Start a PyTorch profiler session on each thread that emits events.
Attach an `ExecutionTraceObserver` to retain `kv.*` fields in the execution
trace. Shape recording is optional. The observer alone cannot enable custom
scopes. The built-in profiling windows export marker names and CPU durations
to Chrome traces without the `kv.*` fields. See the
[shared metadata contract](profiler-metadata.md) for process-start selection,
supported metadata types, `TRTLLM1` framing, and observational error behavior.

Select `kv` before importing TRT-LLM. Otherwise, the decorators return the
original transceiver methods. When selected, the hooks follow PyTorch capture
windows without changing the process configuration.

The factory returns the original Python/NIXL or C++ transceiver. It attaches
a transfer profiler only when the process selects the KV region. Configuration
validation, backend resolution, Mamba restrictions and runtime selection still
happen first.

| Event | Meaning |
| --- | --- |
| `trtllm::kv_transfer_submit` | CPU scope around the first asynchronous send or receive admission. |
| `trtllm::kv_transfer_sync` | CPU scope around a blocking receive call. |
| `trtllm::kv_transfer_complete` | Correlated observation of a completed transfer. |
| `trtllm::kv_transfer_failed` | Correlated observation of failure or authoritative admission rejection. |
| `trtllm::kv_transfer_cancelled` | Correlated observation of safe cancellation. |

Submit scopes measure CPU admission, not asynchronous fabric duration. The
zero-work terminal markers indicate when a caller observes retirement; the
gap from submit to terminal can include scheduling and polling delays. It is
not a GPU-kernel interval or precise network-transfer timer.

If a sibling already owns a Python receive, the synchronous call returns
without waiting and the profiler emits no second scope. A retry after the
receive drains gets its own scope.

## Identity and metadata

Each locally tracked transfer uses `kv.*` fields: `kv.request_id`, `kv.transfer_id`, `kv.role`
(`context` or `generation`), `kv.direction` (`send` or `recv`), resolved
`kv.backend`, instance `kv.rank`, and `kv.prompt_tokens`. `kv.aliases` records separate
`request`, `transfer`, and `status` numeric domains: identical numbers in
different domains do not imply the same observation.

`kv.transfer_id` is the positive caller-supplied disaggregated request ID when
present, otherwise the peer context request ID, otherwise the local request ID.
For a direct single-sequence GEN receive with explicit zero and a context source,
the native receive and trace use that context source; zero remains on the original
request for admission. Other zero-ID paths retain their own native session key.
`kv.request_id_scope` is `run` for a positive caller-supplied disaggregated ID,
including one equal to `ctx_request_id`, and `process` for zero, unset, or an ID
allocated by the local executor for a CTX send. The latter stays process-scoped
even though the send task uses its allocated number as `disagg_request_id`.
Only join events across workers when they belong to the same run and use a
run-scoped ID; equal process-scoped numbers from different workers can name
different transfers. Python V2 also reports the local
instance UUID in `kv.instance`. The C++ binding does not expose this UUID.

The default `status_request_id` returns `req.request_id`, which the C++
runtime uses. Python V2 overrides it to return its disaggregated handle.
A peer context ID cannot replace a local status ID. Correlate events by
identity, role, direction, rank and event order. Request reuse starts a new
observation.

Terminal event names distinguish `complete`, `failed`, and `cancelled`.
The payload has no separate outcome field.

A successful receive completion includes `kv.transfer_bytes` when the
runtime exposes the rank-local KV byte count. Zero is a valid size.
Sum these counts across receiving ranks. Submit, send, failed and cancelled
events omit the field.

The profiler caches the common metadata when an active scope first needs it.
`kv.prompt_tokens` records `req.prompt_len` at that time. With Helix context
parallelism, each generation rank counts only its local prompt slice.
KV admission diagnostics use the request total from `total_input_len_cp`
when available.

The profiler ignores submissions outside an active window. Opening
a window cannot create a submit event for an earlier admission. Later
chunks of an open V2 send produce no new submit marker. Candidates that
share an asynchronous V2 receive share one event pair, even while rank
information is pending. Both events use the first candidate's metadata,
even if a sibling retires the receive.
Changing the environment does not reconfigure a running process.

## Ownership, cancellation and limits

The transceiver records submissions and reports the results of status polls,
cancellations, synchronous reaping and shutdown. The profiler adds no polls,
waits, collectives or release decisions. It preserves the identity of the
transceiver, its methods and its capabilities.

Python sends notify an optional observer at safe retirement, including
cancellations omitted from status lists or folded into bridge errors.
The profiler keeps pending failure evidence on the tracked send and holds
retired outcomes until the next successful poll, cancellation or shutdown.
The runtime allocates no profiler tables. Diagnostics and trace events use
the same retirement decision. An earlier committed failure or deadline
takes precedence over a later cancellation.

For Python receives, `cancel_request` can emit the terminal marker when
direct or group cancellation completes. Group cancellation requires
agreement across ranks. Polling can also report the transport outcome
through `cancelled_requests`.
On the default profile, a peer cancellation without failure evidence
produces `cancelled`. The coordinator can still fail the request if the
client did not cancel it. The coordinator counts transport errors separately.
A model failure before receive admission creates neither a transfer event nor
a backend error count.

When `TRTLLM_DISAGG_ENABLE_INFLIGHT_CANCEL` is enabled and the runtime
advertises in-flight cancellation support, the profiler waits for terminal
status after an accepted cancellation.
A C++ error status produces `cancelled` for an accepted send cancellation
or a requested receive cancellation. A peer can accept a receive cancellation
even when the local rank refuses it. Explicit failures and timeouts take
precedence over cancellation. A completed transfer still produces `complete`.
The C++ send status cannot distinguish a peer-only cancellation from a
failure when the local rank refused cancellation. The profiler reports
`failed` in that case. In the default C++ mode, a successful
`cancel_request` emits the terminal marker immediately.

A refused cancellation emits no terminal by itself.
Duplicate submissions still reach the backend but do not duplicate an
existing observation. The profiler removes each direction's terminal
record independently. Stale status IDs cannot trigger a second marker.

Admission exceptions are not automatically safe-release evidence. Python's
authoritative ownership predicate keeps partially admitted observations
pending until retirement. If C++ admission remains unknown after an
exception, the profiler holds only a weak request observation. Its expiry
removes profiling bookkeeping without emitting a terminal or releasing
C++ resources. Non-weak-referenceable unknown requests lose observation
immediately. A distinct request reusing the same direction/status ID also
discards the older uncertain observation: numeric outcomes cannot distinguish
those generations. This does not release resources or emit a terminal marker.
These cases may therefore have a submit marker without a
terminal. The original exception always remains the caller's outcome.

If shutdown raises, the profiler retains pending observations for retry.
After successful shutdown, it preserves known send outcomes. When V2 confirms
release, the profiler reports pending send failures as `failed` and other
unsettled transfers as `cancelled`. The C++ runtime cannot confirm release
at shutdown, so the profiler drops pending observations without a marker.
Shutdown markers require an active profiler on the calling thread. The
executor does not start one for shutdown.

Profiling costs include admitted-transfer bookkeeping, status lookup, callbacks, and
active encoding. These CPU markers do not promise per-replay Python events
under CUDA graphs, native transport coverage, or cross-process clock
synchronization. Actual Python/C++ transfer and multi-rank validation are
separate from CPU contract tests.
