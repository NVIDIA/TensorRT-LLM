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

Select `kv` in `TLLM_PROFILE_CUSTOM_REGIONS` before starting a process, and
start a PyTorch profiler session on the emitting thread with an execution-trace
observer and shape recording. An observer alone does not enable custom scopes;
the metadata fields appear in the execution trace, not the Chrome export. KV profiling
does not start a profiler or change runtime profiling endpoints. See the
[shared metadata contract](profiler-metadata.md) for process-start selection,
supported metadata types, `TRTLLM1` framing, and observational error behavior.

The current KV transceiver factory wraps its selected Python/NIXL or C++
runtime only when KV profiling is selected. Configuration validation, backend
resolution, Mamba restrictions, and runtime selection still happen first.
When KV is disabled, the factory returns the original transceiver unchanged.

| Event | Meaning |
| --- | --- |
| `trtllm::kv_transfer_submit` | CPU scope around the first asynchronous send or receive admission. |
| `trtllm::kv_transfer_sync` | CPU scope around a blocking receive call. |
| `trtllm::kv_transfer_complete` | Correlated observation of a completed transfer. |
| `trtllm::kv_transfer_failed` | Correlated observation of failure or authoritative admission rejection. |
| `trtllm::kv_transfer_cancelled` | Correlated observation of safe cancellation or successful transceiver shutdown. |

Submit scopes measure CPU admission, not asynchronous fabric duration. The
zero-work terminal markers indicate when a caller observes retirement; the
gap from submit to terminal can include scheduling and polling delays. It is
not a GPU-kernel interval or precise network-transfer timer. A blocking
receive scope includes waiting, followed by its observed terminal marker.

## Identity and metadata

Each locally tracked transfer uses `kv.*` fields: `kv.request_id`, `kv.transfer_id`, `kv.role`
(`context` or `generation`), `kv.direction` (`send` or `recv`), resolved
`kv.backend`, instance `kv.rank`, and `kv.prompt_tokens`. `kv.aliases` records separate
`request`, `transfer`, and `status` numeric domains: identical numbers in
different domains do not imply the same observation.

`kv.transfer_id` is the disaggregated request ID when present, otherwise the
peer context request ID, otherwise the local request ID. Zero is valid.
The status ID follows the existing owner: Python uses its disaggregated
local handle; C++ uses the native request ID. A peer context ID is not a
replacement local status ID. Correlate terminal and submit payloads using
the identity fields together with role, direction, rank and event order;
request reuse begins a new local observation.

Terminal event names distinguish `complete`, `failed`, and `cancelled`;
there is no separate outcome field in the payload.
The transceiver owns its status-ID domain through `status_request_id`;
new backends supply that method rather than inheriting a type-based guess.

Metadata is encoded lazily only for an active scope, then cached for that
observation's terminal. Prompt length reflects the first active metadata
extraction, not necessarily factory construction or submission when the
profiler was inactive. Submissions made without an active profiler are not admitted to correlation
bookkeeping. A later profiling window therefore does not invent submit events
for transfers admitted before that window.
Changing the environment does not reconfigure a running process.

## Ownership, cancellation and limits

The adapter delegates all status calls exactly once with their original
arguments, even with no tracked requests. It adds no polling, waits,
collectives, cancellation attempts, or resource-release decisions. It
preserves named status results, backend exceptions, capability properties,
reuse, diagnostics, and shutdown behavior.

Python sends expose precise opt-in terminal outcomes at their existing safe
retirement boundary, including cancellations omitted from ordinary status
lists or folded into bridge errors. This bounded table contains no request
references and is removed as observations retire. A retired boolean alone
does not identify an outcome. Python receive cancellation comes from the
named `cancelled_requests` list. C++ receives report through request-state
mutation with empty status lists; timeout-related native failures reported
as `DISAGG_TRANS_ERROR` are recorded as failed, not guessed cancellations.

`cancel_request(False)` is retryable and emits no terminal. For the native
backend, True accepts cancellation but does not prove completion: terminal
metadata waits for the existing final status observation. Python retirement
uses its authoritative safe-release outcome.
Duplicate submissions still reach the backend but do not duplicate an
existing observation. Terminal records are removed independently by
direction; stale status IDs cannot re-emit a retired marker.

Admission exceptions are not automatically safe-release evidence. Python's
authoritative ownership predicate keeps partially admitted observations
pending until retirement. Native admission can be unknown; after an
exception the adapter holds only a weak request observation. Its expiry
removes profiling bookkeeping without emitting a terminal or releasing
native resources. Non-weak-referenceable unknown requests lose observation
immediately. A distinct request reusing the same direction/status ID also
discards the older uncertain observation: numeric outcomes cannot distinguish
those generations. This does not release resources or emit a terminal marker.
These cases may therefore have a submit marker without a
terminal. The original exception always remains the caller's outcome.
Refused or raising shutdown retains pending observations for retry;
successful shutdown emits cancellation and clears them.

Profiling costs include admitted-transfer bookkeeping, status lookup, callbacks, and
active encoding. These CPU markers do not promise per-replay Python events
under CUDA graphs, native transport coverage, or cross-process clock
synchronization. Actual Python/C++ transfer and multi-rank validation are
separate from CPU contract tests.

## Native CPU/GPU cache offload and onboard

With `kv` selected, PyTorch-enabled native builds emit `trtllm::kv_cache_offload`
(GPU to host) and `trtllm::kv_cache_onboard` (host to GPU) at the existing copy
submission boundaries. V1 emits one scope per direct GPU/host pool copy.
Copies involving a managed-memory primary pool (`useUvm=true`) are
excluded. V2 emits one scope per direct batch between the hot GPU level and a
host tier. Transfers between a cold GPU tier and a host tier are excluded.
These scopes work independently of the NCCL and nanobind profiling build
options. The native shared library owns the cached selector and scope
implementation. Non-PyTorch builds omit these probes.

The `TRTLLM1` payload identifies `kv.operation`, `kv.source_tier`,
`kv.destination_tier`, `kv.manager_version` (`v1` or `v2`), `kv.copy_count`,
`kv.bytes_per_copy`, and aggregate `kv.payload_bytes`. Legacy pitched copies
report row payload times layer count, excluding allocation pitches. Partial
copies report the copied tokens; packed, scaled, and layer-first full-copy paths
report the entire copied block even when a partial count was requested. Legacy
metadata also includes local source/destination block IDs and pool block indices,
pool index, requested/copied token counts, tokens per block, and layer count.
These are local descriptors, not stable generation identities.

V2 byte counts describe the device-backed hot-pool payload, excluding
host-backed sparse pools. They do not measure a custom codec's encoded size or
physical transfer volume.

`kv.cuda_stream_id` is the numeric CUDA stream ID, never a raw handle or address.
An active observer records it when the stream is outside CUDA graph capture,
the runtime has no pending error, and the driver can supply the ID. Other KV
metadata remains available when the stream ID is omitted. Chrome/CUPTI stream
indices can differ from this ID. Integer fields that cannot be represented
accurately as signed int64 are omitted. Observational aggregate overflow does
not change submission.
The native boundary has no reliable request/rank identity, so none is invented.

These CPU scopes measure enqueue work, not asynchronous completion. Correlate
them with the profiler's ordinary CUDA runtime, memcpy, and kernel events;
profiling adds no GPU event or synchronization. Disk transfers (including host
staging), device reuse, host-to-host copies, and empty/zero-byte work are not
labeled CPU/GPU offload. No metadata or stream query is performed for inactive
observers or observers that do not request inputs. Copy calls, streams, ready/
finish events, eviction, and fallback behavior are unchanged.
The disabled V1 path still performs cheap fixed copy-eligibility and payload
size checks, without allocating metadata or querying CUDA streams.
