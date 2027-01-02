<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Disaggregated Serving

- [Motivation](#motivation)
- [KV Cache Exchange](#kv-cache-exchange)
  - [Multi-backend Support](#multi-backend-support)
  - [Overlap Optimization](#overlap-optimization)
  - [Cache Layout Transformation](#cache-layout-transformation)
  - [Unique Global Request ID](#unique-global-request-id)
- [Usage](#usage)
  - [Dynamo](#dynamo)
  - [trtllm-serve](#trtllm-serve)
  - [Multiple Instances](#multiple-instances)
  - [Coordinator and Worker Fleet](#coordinator-and-worker-fleet)
  - [DeepSeek-V4.1 host Engram sharing](#deepseek-v41-host-engram-sharing)
- [Environment Variables](#environment-variables)
- [Troubleshooting and FAQ](#troubleshooting-and-faq)

For the internals of the component that actually moves the KV blocks, see
[Introduction to KV Cache Transmission](../developer-guide/kv-transfer.md).

For placing sub-agents with their parent while retaining independent conversation
histories, see [Sub-agent Routing](subagent-routing.md).

## Motivation

LLM inference has two stages: context (prefill) and generation (decode) phases. The context phase computes KV cache for prompt tokens whereas the generation phase generates tokens one by one using cached values. These phases have different compute characteristics.

There are two ways of serving LLM inference requests:

* Aggregated LLM serving (sometimes called in-flight batching or IFB in this tech blog), in which the context and generation phases are run on the same GPU.
* Disaggregated LLM serving, in which the context and generation phases are run on different GPUs.

<div align="center">
<figure>
  <img src="https://github.com/NVIDIA/TensorRT-LLM/raw/main/docs/source/blogs/media/tech_blog5_Picture1.png" width="640" height="auto">
</figure>
</div>
<p align="center"><sub><em>Figure 1. The execution timeline of aggregated LLM serving</em></sub></p>

In aggregated LLM serving, both the context and generation phases share the same GPU resources and parallelism strategy. This can lead to interference where context processing delays token generation, increasing token-to-token latency (TPOT) and reducing interactivity. This is illustrated in Figure 1 which shows the execution timeline for aggregated LLM serving. Aggregated LLM serving also forces a single GPU type and parallelism configuration for both phases, even though their compute needs differ. As a result, optimizing for one metric such as time-to-first-token (TTFT), often comes at the expense of another metric such as TPOT.

<div align="center">
<figure>
  <img src="https://github.com/NVIDIA/TensorRT-LLM/raw/main/docs/source/blogs/media/tech_blog5_Picture2.png" width="580" height="auto">
</figure>
</div>
<p align="center"><sub><em>Figure 2. The execution timeline of dis-aggregated LLM serving</em></sub></p>

Disaggregated serving resolves these challenges by decoupling the two phases, allowing each to run on separate GPU pools and using different parallelism strategies. This separation removes the interference between context and generation phases, as shown in Figure 2, and enables independent optimization of TTFT and TPOT. Although disaggregation incurs overhead for transferring the KV cache blocks from context to generation GPUs, the advantages can be substantial—particularly for workloads with long input sequences and moderate output lengths where interference is most severe.

You can also refer to [this paper](https://arxiv.org/pdf/2506.05508) for more details about the rationale and design considerations of disaggregated serving.

## KV Cache Exchange

### Multi-backend Support

In TensorRT-LLM, the KV cache exchange is modularly decoupled from the KV cache manager and the underlying communication libraries, as shown in Figure 3. The KV cache exchange module is responsible for efficient transmission and reception of the cache, promptly releasing cache space, and performing cache layout conversions during the exchange process. Use `backend: NIXL`. It transfers over RDMA / NVLink, and a dynamic scaling mechanism—specifically, dynamic node joining and leaving—is being built on top of it. This allows customers to adjust the load based on traffic demands or switch roles between context and generation dynamically.

<div align="center">
<figure>
  <img src="https://github.com/NVIDIA/TensorRT-LLM/raw/main/docs/source/blogs/media/tech_blog5_Picture6.png" width="890" height="auto">
</figure>
</div>
<p align="center"><sub><em>Figure 3. KV cache exchange architecture</em></sub></p>

### Overlap Optimization

To optimize the overall performance of disaggregated serving, TensorRT LLM overlaps the KV cache transmission with computation for multiple independent requests. While one request is sending or receiving its KV cache blocks, other requests can proceed with computation, as illustrated in Figure 4. Furthermore, if context and generation instances are using multiple GPUs per instance, KV cache transmission between different sets of GPUs can occur in parallel.

<div align="center">
<figure>
  <img src="https://github.com/NVIDIA/TensorRT-LLM/raw/main/docs/source/blogs/media/tech_blog5_Picture7.png" width="800" height="auto">
</figure>
</div>
<p align="center"><sub><em>Figure 4. KV cache exchange timing diagram</em></sub></p>

### Cache Layout Transformation

To minimize KV cache transmission latency, TensorRT LLM currently uses direct transmission between device memories for cache transfer. The KV cache transmission supports using different parallel strategies for the context and generation phases. In such cases, careful orchestration of KV cache block mapping is required. Figure 5 illustrates this using the example of context phase with TP2 and generation phase with PP2.

<div align="center">
<figure>
  <img src="https://github.com/NVIDIA/TensorRT-LLM/raw/main/docs/source/blogs/media/tech_blog5_Picture8.png" width="680" height="auto">
</figure>
</div>
<p align="center"><sub><em>Figure 5. KV cache layout conversion</em></sub></p>

The optimizations required for KV cache transmission vary depending on whether it's single-node multi-GPU, multi-node multi-GPU, or different GPU models. To accommodate this, TensorRT LLM provides a set of environment variables for selection in different environments. Please refer to the following section for details [Environment Variables](#environment-variables).

### Unique Global Request ID

The context and generation phases of one request must share a single request ID: the ctx↔gen KV-cache transfer is keyed by it, so a collision (two in-flight requests with the same ID) corrupts the transfer. This shared ID is carried on `DisaggregatedParams.disagg_request_id`.

The disaggregated server generates this ID itself as a **snowflake** — a self-contained 64-bit positive integer that is unique without any cross-process coordination. The bit layout is:

```
[ 0 (1 bit) | timestamp_ms (39 bits) | node_id (8 bits) | process_id (6 bits) | counter (10 bits) ]
```

- `node_id` (0–255) identifies the node (defaults to a hash of the MAC address; overridable via `node_id` in the disaggregated config).
- `process_id` (0–63) identifies the orchestrator process on that node. In a [coordinator + worker fleet](#coordinator-and-worker-fleet) each fleet worker receives a distinct value, so co-located workers never emit the same ID in the same millisecond. It is set from the `TRTLLM_DISAGG_WORKER_PROCESS_ID` environment variable (assigned automatically per worker by the launcher).
- The `(node_id, process_id)` pair therefore makes the ID unique across all orchestrator processes without a shared counter or an extra network round trip — each worker mints its own IDs locally.

Global disaggregated IDs occupy the range `[1 << 40, 2**63)`; worker-local and warm-up request IDs occupy the disjoint range `[0, 1 << 40)`, so the two never collide. If a client supplies its own positive `disagg_request_id`, that value is used verbatim and must be globally unique; when unset, the server mints a snowflake ID as above.

If a request to a worker fails, the disaggregated server handles it as follows:

- **Context requests** are retried under a new ID, up to `max_retries` times (up to 5 for a connection reset or server disconnect). A streaming request that a worker answers with an error status is not retried.
- **Generation requests** are re-sent, with the same ID, only if they cannot have reached the generation server (connection refused, or reset while being written). Any later failure fails the request, because the generation server may already hold the one-shot KV-cache handoff.
- **Streams** that fail before the first chunk get an HTTP error status for chat and completions, and an `error` event for Responses and Anthropic Messages.

Set `TRTLLM_DISAGG_NO_RETRY=1` to disable retries. A context request whose frontend-affinity port refuses the connection still moves once to the shared port.

## Usage

### Dynamo

The first approach involves the use of [Dynamo](https://github.com/ai-dynamo/dynamo), a data center-scale inference server developed specifically for LLM workloads. Dynamo introduces several advanced features not present in the other methods, including decoupled pre- and post-processing workers, which are particularly beneficial under high concurrency conditions. The disaggregated LLM inference workflow with Dynamo is illustrated in Figure 7.

<div align="center">
<figure>
  <img src="https://github.com/NVIDIA/TensorRT-LLM/raw/main/docs/source/blogs/media/tech_blog5_Picture4.png" width="800" height="auto">
</figure>
</div>
<p align="center"><sub><em>Figure 7. Dynamo integration with disaggregated service</em></sub></p>

In the Dynamo workflow, requests are initially processed by pre- and post-processing workers, which then query a smart router to determine the optimal decode worker to route the requests to. Depending on the availability of KV cache blocks, the decoder worker may bypass the prefill stage or forward the request to the prefill worker. Once the prefill worker is done processing the prompt, the KV cache blocks can be sent from the prefill worker to the decoder worker, using the metadata referred to as ctx_params in the figure above.

Dynamo also includes built-in support for Kubernetes deployment, monitoring, and metrics collection. The development team is actively working on enabling dynamic instance scaling, further enhancing its suitability for production environments.

For more information on how to use Dynamo with TensorRT-LLM, please refer to [this documentation](https://docs.nvidia.com/dynamo/backends/tensor-rt-llm).

### trtllm-serve

The second approach to evaluate disaggregated LLM inference with TensorRT LLM involves launching a separate OpenAI-compatible server per context and generation instance using `trtllm-serve`. An additional server, referred to as the "disaggregated" server, is also launched with `trtllm-serve` and acts as an orchestrator which receives client requests and dispatches them to the appropriate context and generation servers via OpenAI REST API. Figure 6 below illustrates the disaggregated serving workflow when using this approach. When a context instance is done generating the KV blocks associated with the prompt, it returns a response to the disaggregated server. This response includes the prompt tokens, the first generated token and metadata associated with the context request and context instance. This metadata is referred to as context parameters (`ctx_params` in Figure 6). These parameters are then used by the generation instances to establish communication with the context instance and retrieve the KV cache blocks associated with the request.

```{eval-rst}
.. include:: ../_includes/note_sections.rst
   :start-after: .. start-note-config-flag-alias
   :end-before: .. end-note-config-flag-alias
```

<div align="center">
<figure>
  <img src="https://github.com/NVIDIA/TensorRT-LLM/raw/main/docs/source/blogs/media/tech_blog5_Picture3.png" width="800" height="auto">
</figure>
</div>
<p align="center"><sub><em>Figure 6. `trtllm-serve` integration with disaggregated service</em></sub></p>


To run TRT-LLM in disaggregated mode, you must first launch context (prefill) and generation (decode) servers using `trtllm-serve`.

We use the `cache_transceiver_config` configuration to set up disaggregated serving, which includes the following parameters:

```yaml
cache_transceiver_config:
  backend: NIXL
  max_tokens_in_buffer: <int>
  kv_transfer_timeout_ms: <int>
  kv_cache_bounce_size_mb: <int>
  nixl_progress_thread_delay_us: <int>
  nixl_num_workers: <int>
  enable_nixl_numa_affinity: <bool>
```

`backend` selects the communication library used to transfer the KV cache. Set it to `NIXL`, which transfers over RDMA / NVLink. The field has no default — if it is left unset, the worker still starts, but it brings up no cache transceiver and rejects the disaggregated requests it is then routed. Set the same value on the context and the generation worker.

`max_tokens_in_buffer` is best left unset. It bounds how many KV transfers a generation worker admits concurrently, and the built-in default is derived from the model's maximum sequence length, so a small hand-written value only throttles the transfer path.

`kv_transfer_timeout_ms` bounds the KV transfer wait. The default is `60000`. In ownership-enabled configurations, expiry cancels logical work but does not itself authorize releasing memory that a transfer may still access.

Native multimodal encoder outputs can be published and consumed independently of
serving protocols. The current path is validated for single-rank Qwen3-VL
image encoding. `tensorrt_llm._torch.disaggregation.encoder_output` defines the
input context, encoded-media reference, and local output ownership helpers.
`NixlEncoderCache` in `encoder_nixl` transfers outputs across hosts using NIXL;
the caller supplies the peer-transfer callback. Consumers validate the original
input and model identity before preparing native `MultimodalParams`.
A claimed output is single-use. Unclaimed outputs can be released idempotently;
uncertain transfers quarantine their buffers until process exit; normal close
does not reclaim them.
Receive quotas bound in-flight and quarantined transfers, not tensors retained
by successfully admitted generation requests.

Single-rank context workers keep polling pending native sends during shutdown.
Ordinary idle workers retain their configured polling interval.
With the C++ transceiver, setting `kv_transfer_timeout_ms: null` removes the
transfer deadline; an orphaned send can then keep shutdown waiting indefinitely.
The sender-future polling interval does not impose an overall deadline. Use a
finite transfer timeout when a bounded transfer wait is required.

```{warning}
The C++ cache transceiver (`transceiver_runtime: CPP`, or `null`) is deprecated as of TensorRT-LLM 1.4 (2026-11) and will be removed after the 3-month migration period. Use the Python transceiver, the default, with `backend: NIXL` and KV cache manager V2 on both the context and the generation worker.

Experimental in-flight cancellation (`TRTLLM_DISAGG_ENABLE_INFLIGHT_CANCEL=1`) still requires a supported C++ transceiver configuration. Keep that configuration while the feature is required, or disable the flag when migrating to Python. The existing startup validation remains in effect.
```

The Python transceiver (`transceiver_runtime: PYTHON`, `KvCacheTransceiverV2`) requires `use_kv_cache_manager_v2: true` in `kv_cache_config` and the NIXL backend. Using it with KV cache manager V1 raises an error during initialization. To use KV cache manager V1, set `use_kv_cache_manager_v2: false` and select `transceiver_runtime: CPP` for a model that supports V1.

`kv_cache_bounce_size_mb` (default `0`) sets the size, in MiB, of the KV-cache bounce buffer; `0` turns it off. Without the buffer, each KV fragment is a separate descriptor in the NIXL write. With it, the sender gathers an eligible write's fragments into the buffer and sends them in chunks, and the receiver scatters them into its KV cache. This helps when a write consists of many small fragments, which is typical when context and generation split attention heads differently (for example, context TP != generation TP, or attention DP).

- The buffer lives in the C++ NIXL agent: one buffer per rank, shared by send and receive. It uses fabric (MNNVL) memory where available and `cudaMalloc` otherwise. Use a power of two such as `256`, `512` or `1024`; for other values only the largest power of two that fits is used.
- It requires the Python transceiver with the C++ NIXL agent. On a build without bounce support (libzmq), a positive value fails at worker startup. The C++ transceiver and the pure-Python NIXL agent ignore it with a warning.
- Set it on both the context and the generation workers. If either side has `0`, the pair uses standard NIXL.

By default, only writes with at least 1024 descriptors averaging at most 16 KiB use the bounce buffer, so head-matched layouts (MLA, symmetric TP) stay on standard NIXL. To change this, set `agent_bounce_params`: lower `min_descriptor_count` (`0` means no minimum) or raise `max_average_descriptor_size` (for example `4MB`). Setting `max_average_descriptor_size: 0` stops this worker from sending through the bounce buffer; it still allocates the buffer and still receives bounced writes from peers. To turn the feature off entirely, set `kv_cache_bounce_size_mb: 0`.

The two sides must also agree on `request_timeout_ms` (an `agent_bounce_params` key) and on the effective chunk size, `min(max_chunk_size, buffer size rounded down to a power of two)`. With the default `max_chunk_size` (32 MiB), the chunk sizes can only differ when a buffer is smaller than 32 MiB. If either value differs, or the two sides run releases with different bounce protocols, the worker logs a WARNING when it first loads the peer's metadata, and then uses standard NIXL for that peer without further messages.

A worker scatters bounced data only into the GPU memory it registered for KV cache transfer. A bounce message that asks a worker to receive data must carry the worker's receive token. The token is a random value the worker publishes in its transfer-agent metadata, next to the NIXL metadata that already lets a peer write that memory. Every reply must carry the random token of the request it answers. The tokens need no configuration.

Security notes:

- Set `internal_request_auth_key` when untrusted parties can connect to the workers. The rank-0 worker of each instance serves its transfer-agent metadata, receive token included, to every peer that passes the rank-info exchange, which without the key is anyone who can connect to it.
- Nothing is encrypted, so neither the key nor the tokens protect against a party that can observe the traffic.
- A holder of a worker's receive token can claim a request id at that worker before another sender uses it, so that sender's request is dropped as a duplicate and fails. While the worker has not registered a sender's current metadata (generation workers usually never load it), the holder can also intercept or forge the replies addressed to that sender.

`agent_bounce_buffer_enable` is deprecated and ignored. Remove it from existing configs.

#### NIXL transfer agent tuning (Python transceiver)

The following `cache_transceiver_config` fields configure the C++ NIXL bindings agent (`TRTLLM_USE_PY_NIXL_KVCACHE=0`) used by the Python (v2) transceiver (`transceiver_runtime: PYTHON`). They are ignored with a warning when explicitly set on the deprecated C++ transceiver or pure-Python NIXL agent.

- `nixl_progress_thread_delay_us` (default `null`, range `0..2147483647`): sets the event-wait timeout (in microseconds) for the disaggregated transceiver's NIXL progress thread. When `null` (default), it resolves to `2000` us on UCX and `0` us on LIBFABRIC. On UCX, a positive delay arms UCX worker event fds and waits in `poll()` for `ceil(delay_us / 1000)` ms — armed worker events wake immediately and active status checks progress UCX directly without waiting for the progress thread, eliminating idle CPU spin-polling. On LIBFABRIC, the progress thread sleeps for the full duration after each idle pass, so `null` keeps `0` us on LIBFABRIC/EFA and an explicit positive value logs a warning. Set to `0` for zero-timeout spin-polling; scoped per agent so remote-cache NIXL agents in the same process keep `0` us polling.
- `nixl_num_workers` (default `null`, range `1..256`): sets the number of **shared** UCX workers for the C++ NIXL transfer agent (added on top of dedicated `TRTLLM_NIXL_NUM_THREADS` workers when `num_threads > 0` so shared workers are never clamped to 1). Ignored with a one-time warning on non-UCX backends such as LIBFABRIC. When `null`, it falls back to `TRTLLM_NIXL_NUM_WORKERS` (raw total UCX worker count) if set, otherwise the backend default (`1` shared worker). An explicit positive integer overrides `TRTLLM_NIXL_NUM_WORKERS`.
- `enable_nixl_numa_affinity` (default `false`): opt-in NUMA pinning for `nixlAgent` and backend initialization to the host NUMA node local to the rank's GPU, intersected with the calling thread's existing CPU affinity mask (fail-closed if disjoint). Only takes effect when worker-level NUMA affinity is opted out (`TLLM_NUMA_AWARE_WORKER_AFFINITY=0`); when worker-level affinity is active (unset or `1`), the worker affinity policy already governs thread placement and setting this flag to `true` logs a one-time warning and has no effect.

#### KV transfer lifecycle enforcement (PACT)

Set `TRTLLM_ENABLE_KV_TRANSFER_LIFECYCLE_ENFORCEMENT=1` on every CTX and GEN executor rank to request PACT protection. It is off by default; `TRTLLM_DISAGG_NO_RETRY=1` alone does not enable it. Explicit enablement rejects unsupported local configurations during startup rather than silently running without protection.

For context-first, protection applies to requests with an explicit context-first scheduling style and a non-negative integer `disagg_request_id` when **all** of these conditions hold on both endpoints:

- Full-context BF16 MHA/GQA K/V in KV cache manager V2, ordinary HND page views, symmetric TP1 or TP2, attention-DP disabled, PP1 and CP1.
- `transceiver_runtime: PYTHON`, `backend: NIXL`, the C++ agent binding (`TRTLLM_USE_PY_NIXL_KVCACHE=0`), and `TRTLLM_NIXL_KVCACHE_BACKEND=UCX`.
- Direct asynchronous transfer with a finite timeout: no Python/agent bounce buffer, pipelined or layerwise transfer, or disabled transfer overlap.
- `TRTLLM_DISAGG_NO_RETRY=1` on the coordinator and every worker; no rerouting/replay of a published pairing ID.
- MPI executor workers with a matching rank/world mapping and `MPI_THREAD_MULTIPLE`, so the existing fatal policy can stop the executor.

Use identical images and effective BF16 configuration on all participants. Before any rank publishes transfer metadata, every executor rank must agree on the selected protection profile. Rank zero then logs an initialization WARNING that enforcement is enabled and fail-stop can affect the entire MPI launcher job. Each rank also logs `Context-first BF16 KV ownership ENABLED` on its first protected request.

Protected context-first transfers require both endpoints to advertise activation and compatible geometry before destination publication or source submission. Incompatible peers fail the request without publishing its destination; the generation worker caches this rejection until restart. This is not dtype or version negotiation. Mixed-version protected transfers remain unsupported, and an explicitly protected transfer never falls back to unprotected operation. Without opt-in, legacy behavior is unchanged; omitted scheduling style and unsupported request paths do not gain protection from this flag.

The same flag can select the existing no-retry FP4 MLA generation-first bridge within its existing supported profile. `TRTLLM_ENABLE_FP4_MLA_KV_OWNERSHIP_BRIDGE=1` remains a compatibility opt-in when the new flag is unset or `1`; combining it with the new flag set to `0` is a startup error. The FP4 bridge still requires matching configuration and enablement on all CTX/GEN participants as a deployment invariant; the new context-first peer check does not add FP4 peer negotiation.

The sender and receiver retain resources until access is proven safe. An unresolved failure, cancellation or timeout starts the existing non-resettable quiescence grace (also `kv_transfer_timeout_ms`); expiry retains those resources and fail-stops the executor, potentially the entire shared MPI launcher job. This does not provide automatic replacement or generalized in-flight cancellation delivery.

For the protected native context-first HTTP path, configure the same `internal_request_auth_key` on the coordinator, serving frontends, and CTX workers, and keep their UTC clocks synchronized. Before it accepts a CTX endpoint, each signing process sends an authenticated, read-only probe; this does not reserve a request ID, allocate KV, or dispatch GEN. Each actual reservation is still authenticated and checked against the worker's clock. A frontend signs an expiry 60 seconds ahead; when the worker receives it, that expiry must be in the future and no more than 120 seconds away. This UTC window protects **admission**; it is not the transfer timeout or the physical-quiescence grace period. A cancellation receipt means admission was closed or cancellation was queued, not that the worker has already released KV.

If a metadata poll fails or the etcd autoscaling watch reports a disconnect, the coordinator stops placing new protected CTX requests. For an etcd watch, reconnecting is not enough: the coordinator must read the current registrations and verify each worker again before routing to it, even if its address and registration did not change. Fleet frontends that use local round-robin routing can still select a cached CTX address until their next coordinator refresh. The receiving worker still checks each reservation. Requests already accepted keep their original owners for cancellation and retirement.

On the classic executor IPC path, `TLLM_ENGINE_PROTO_MODE=auto` sends a CTX request that carries a cancellation token through the existing pickle transport. The protobuf frame cannot carry the token. A `strict` proxy therefore does not advertise protected CTX cancellation and rejects a token-bearing request before sending it. Requests without a token keep their existing transport selection.

Configure the final worker URL when sending internally signed HTTP requests. The frontend does not follow redirects for these requests, including signed GEN handoffs when lifecycle enforcement is off. An unexpected redirect returns `502` to the client. Unsigned worker requests retain their existing redirect behavior.

#### Basic serving example

The following example illustrates general serving setup, not the ownership-enabled profile above. You could launch two context servers and one generation server as follows:

```bash

# Generate context_config.yml
echo -e "disable_overlap_scheduler: True\ncache_transceiver_config:\n  backend: NIXL" > context_config.yml

# Start Context servers
CUDA_VISIBLE_DEVICES=0 trtllm-serve TinyLlama/TinyLlama-1.1B-Chat-v1.0 --host localhost --port 8001 --backend pytorch --config ./context_config.yml &> log_ctx_0 &
CUDA_VISIBLE_DEVICES=1 trtllm-serve TinyLlama/TinyLlama-1.1B-Chat-v1.0 --host localhost --port 8002 --backend pytorch --config ./context_config.yml &> log_ctx_1 &

# Generate gen_config.yml
echo -e "cache_transceiver_config:\n  backend: NIXL" > gen_config.yml

# Start Generation servers
CUDA_VISIBLE_DEVICES=2 trtllm-serve TinyLlama/TinyLlama-1.1B-Chat-v1.0 --host localhost --port 8003 --backend pytorch --config ./gen_config.yml &> log_gen_0 &
```

Both workers must carry the same `cache_transceiver_config`; confirm each one brought the transceiver up with `grep "Using KvCacheTransceiverV2" log_ctx_0 log_gen_0`.

Once the context and generation servers are launched, you can launch the disaggregated
server, which will accept requests from clients and do the orchestration between context
and generation servers. The disaggregated server can be launched with:

```
trtllm-serve disaggregated -c disagg_config.yaml
```
where `disagg_config.yaml` contains information about the context and generation servers. For the current example,
it would look like:
```
hostname: localhost
port: 8000
backend: pytorch
context_servers:
  num_instances: 2
  urls:
      - "localhost:8001"
      - "localhost:8002"
generation_servers:
  num_instances: 1
  urls:
      - "localhost:8003"
```

When routing requests to the context servers, the disaggregated server will mark the requests as "context-only" to skip the generation phase. Similarly,
when routing requests to the generation servers, the disaggregated server will mark the requests as "generation-only" to skip the context phase.

The config also accepts an optional field that tunes the HTTP listeners:

- `server_keep_alive_timeout` (int, default `10`) — HTTP keep-alive timeout in seconds, applied to the client-facing listener and to the coordinator's listener when it runs in-process (see [Coordinator and Worker Fleet](#coordinator-and-worker-fleet)). Raise it (for example, `3600`) when clients hold large idle connection pools and hit `Connection reset by peer` on a reused connection: the server closing an idle connection first leaves the client with a half-closed socket that fails on the next request.

Clients can then send requests to the disaggregated server at `localhost:8000`, which is an OpenAI-compatible endpoint. For example, you can send requests to the disaggregated server using curl:
```
curl http://localhost:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        "prompt": "NVIDIA is a great company because",
        "max_tokens": 16,
        "temperature": 0
    }' -w "\n"
```

#### Responses API

The disaggregated server also serves `/v1/responses`, with both `context_first` and `generation_first` scheduling, and `/v1/models`, which it answers from a context worker. A streamed response carries the generation worker's events unchanged. Unlike a single `trtllm-serve` instance, the disaggregated server keeps no response history:

- A request with `previous_response_id` is rejected with a 400, because a stored response lives in one worker's memory and a later request may reach another worker. Send the earlier turns in `input` instead.
- `store` is ignored: nothing is persisted, and the server logs a warning once when a client asks for it.

Two limitations apply to `/v1/responses` on every server, disaggregated or not:

- A `tool_choice` other than `auto` or `none` on non-Harmony models is accepted but not enforced. The server logs a warning once.
- `parallel_tool_calls: false` ends generation after the first tool call only when the tool parser declares the text that ends one call, as the DeepSeek DSML parsers (`deepseek_v32`, `deepseek_v4`, `deepseek_v41`) do. With other tool parsers, and on Harmony models, it is accepted but not enforced, and the server logs a warning once.

#### Launching disaggregated servers on SLURM clusters

Please refer to [Disaggregated Inference Benchmark Scripts](source:examples/disaggregated/slurm).

### Multiple Instances

To increase maximum concurrency without more GPU nodes, you can deploy multiple disaggregated server instances across different nodes, while each instance manages the same context/generation servers. This is helpful when one disaggregated server becomes a performance bottleneck or runs out of ephemeral ports.

Example (two-node deployment):

- **Node A**
  - Context servers: `node-a:8001`
  - Generation servers: `node-b:8002`
  - Disaggregated orchestrator endpoint: `node-a:8000`
- **Node B**
  - Context servers: `node-a:8001`
  - Generation servers: `node-b:8002`
  - Disaggregated orchestrator endpoint: `node-b:8000`
- **Client entrypoint**
  - Send requests or use a load balancer forwarding to `node-a:8000` and `node-b:8000`

### Coordinator and Worker Fleet

A single disaggregated server process is itself a single-threaded orchestrator and can become a throughput bottleneck (it terminates every client connection, runs routing, and proxies the ctx→gen hop). To scale the orchestrator on one node without standing up multiple independent instances, `trtllm-serve disaggregated` can run a **fleet** of stateless disaggregated-server worker processes behind a shared **coordinator**.

The two roles split as follows:

- **Coordinator** — a single process that owns all cluster state: the ctx/gen routers, worker readiness, and (for the KV-cache-aware router) the single ZMQ event-ingest endpoint. It exposes an internal coordination API (`/select`, `/finish`, `/renew`, `/cluster_info`, `/health`, `/version`, and `/output_length` for [output-length prediction](#generation-admission-by-predicted-output-length)) on `hostname:port - 1` (plus an owner-only Unix socket for a co-located fleet). Set `internal_request_auth_key` to require signed requests on both listeners (see [Example: external coordinator](#example-external-coordinator)); without it, the API has no authentication, so keep the coordinator port reachable only from fleet workers (any caller reaching `/select` or `/output_length` can reserve/release servers or skew output-length predictions). A fleet's public `/cluster_info` exposes only `is_ready`. The coordinator writes per-request access log lines (for `/select`, `/finish`, `/renew`, `/health`, and its other routes on both its Unix-socket and TCP listeners) only when debug logging is enabled for the `serve` module in the process running the coordinator: set `TLLM_LOG_LEVEL_BY_MODULE=debug:serve` there, or start that process with `--log_level debug` (`TLLM_LOG_LEVEL`, when set, takes precedence over `--log_level`, and a `TLLM_LOG_LEVEL_BY_MODULE` entry for `serve` takes precedence over both; when `disagg_coordinator_url` is set, apply this to the external coordinator process).
- **Fleet workers** — Each worker runs a disaggregated server and shares the public port through `SO_REUSEPORT`. The kernel distributes connections across workers. Each worker computes routing keys locally and delegates shared placement decisions to the coordinator over HTTP. Each worker also gets a distinct `process_id` for the [global request ID](#unique-global-request-id).

This is controlled by two fields in the disaggregated config:

- `num_workers` (int, default `1`) — number of disaggregated-server worker processes to run on the public port.
- `disagg_coordinator_url` (str, optional) — URL of an already-running coordinator. When set, this process starts **no** coordinator and its fleet delegates to that external one.

The three resulting topologies:

| `num_workers` | `disagg_coordinator_url` | Behavior |
|---------------|--------------------------|----------|
| `1` | unset | Single self-contained server with an in-process coordinator (the default; unchanged from earlier examples). |
| `> 1` | unset | An **implicit** coordinator starts in this process (on `port - 1`) and a fleet of `num_workers` delegating servers runs on the public port. |
| any | set | **No** coordinator starts here; a fleet of `num_workers` delegating servers points at the external `disagg_coordinator_url`. |

```{note}
The coordinator handles `load_balancing`, `kv_cache_aware`, and `conversation` placement across workers. Each worker handles `round_robin` locally.

By default, every `load_balancing` placement goes through the coordinator.
To skip generation reservations for context-first requests, set `TRTLLM_DISAGG_LOCAL_GENERATION=1` on the implicit fleet launcher.
This requires the launcher's private Unix socket and one static, unweighted generation server.
Discovery, seat limits, output length prediction, and requests that exclude the server keep delegated placement.
TCP fleets, external coordinators, direct router calls, and generation-first requests also keep delegated placement.

Local dispatch skips `/select`, `/renew`, and `/finish`, so these requests do not appear in coordinator reservation counts.
A missing grant on refresh stops new local dispatches. Drain the old workers before retiring a generation server so that in-flight requests can finish.
```

#### Generation admission by predicted output length

With `output_length_prediction: {}` (predictor `ridge`, the default) or `{predictor: ridge_gbm}` at the top level of the disaggregated config, the coordinator learns reply lengths online and the orchestrator sets the `priority` of every completion and chat completion generation request from the predicted length (shorter first; `max_tokens` is never read). `/v1/responses` requests have no `priority` field and are not predicted: with pooled dispatch (below) they wait for a seat at the prior's priority, any `priority` the client sends with them is ignored, and generation servers give them the default priority. A reply with `n` sequences is learned as the length of one sequence. Replies without a conversation ID train the global models (median, ridge, trees) but have no per-conversation history (see the conversation-ID note below). A streamed request's generation leg always asks for usage, which is how its length is learned; if the client did not ask for it, the final usage chunk is dropped from its stream, and a stream that ends without that chunk is not learned. In a fleet, a generation router placed by the coordinator gets the prediction inside `/select`, without an extra round trip; other fleets ask the coordinator's `/output_length`, which also takes the finished replies' lengths in batches and rejects lengths that are not numbers of tokens in [0, 2^24]. A request the coordinator fails to predict gets the prior's priority, and so does a request that conditional disaggregation serves without a context phase. Prediction needs `schedule_style: context_first` (the prompt length comes from the context phase); the server refuses to start with `generation_first`. `ridge_gbm` adds a gradient-boosted tree ensemble, fitted in a separate process with scikit-learn, which is not a TensorRT-LLM dependency: the server checks at startup that it can fit and export the trees, and refuses to start otherwise. Generation servers order their waiting queue by the priority with `scheduler_config: {waiting_queue_policy: priority, waiting_queue_max_wait_s: 60}`; the cap lets a request that waited that long go first.

This priority queue and main's GEN admission by original arrival (`TLLM_GEN_ADMISSION_TTFT_PERCENTILE` > 0, see [generation slot preemption](#generation-slot-preemption-prototype)) are alternatives. With `waiting_queue_max_wait_s` set, a generation server that also has `TLLM_GEN_ADMISSION_TTFT_PERCENTILE` > 0 refuses to start; without the cap, the admission by arrival replaces the priority queue and the predicted priorities are ignored (a warning says so). GEN slot preemption needs the admission by arrival in its auto mode (`0 < TLLM_GEN_ADMISSION_TTFT_PERCENTILE < 99`), so it is not available with the priority queue. Use the priority queue with output-length prediction to run short predicted replies first; use the admission by arrival, optionally with preemption, to order by arrival at the orchestrator toward a TTFT percentile.

`generation_servers.router: {type: load_balancing, max_requests_per_server: 64, max_queue_wait_s: 60}` additionally holds generation requests in the orchestrator until a server has a free seat (fewer than `max_requests_per_server` active requests), in the same order, with the cap also counted from the arrival at the orchestrator. Set `max_requests_per_server` to the number of requests a generation server runs at once: its `max_batch_size` × `pipeline_parallel_size`, times `tensor_parallel_size` with `enable_attention_dp` (a seat counts requests per server URL, and an attention-DP server spreads them over its ranks). If the generation server uses KV prefetch, add its prefetch slots to this limit. For attention DP, add the slots for all ranks. For example, a batch of four with four prefetch slots on one non-attention-DP server needs a limit of at least eight. Otherwise the router can hold the requests that the server could prefetch. A smaller value leaves decode batch slots unused; with attention DP, `max_batch_size` alone caps the server at one rank's share. `max_queue_wait_s` requires `max_requests_per_server`. A request held there longer than the context servers' `cache_transceiver_config.kv_transfer_timeout_ms`, less a 5% margin, fails with HTTP 503. A context server with the C++ transceiver (`transceiver_runtime: CPP`) counts that timeout from its KV send, a little before the request joins the queue, and has dropped the transfer by then (the margin covers that gap); the Python transceiver (the default) holds a send that its generation peer has not asked for up to three timeouts from the send, so there the bound is conservative (with `schedule_style: generation_first` the context server waits as long for the generation side); keep `max_queue_wait_s` at or below it. The orchestrator takes the smallest value the context servers report in `/server_info` (their own `--config`), and waits without a bound when they report `null` (no timeout); until a context server reports the key, it uses `context_servers.cache_transceiver_config.kv_transfer_timeout_ms` from the disaggregated config (`null` included), default 60000, and logs a warning. A seat is released when its request finishes. In a fleet, the worker sends that release to the coordinator in the background and retries it, with backoff of up to 5 s, until the coordinator accepts it: a full release queue or an unreachable coordinator delays it but does not drop it. The coordinator reclaims a seat by itself only after 6 hours (or `TRTLLM_DISAGG_COORDINATOR_RESERVATION_TIMEOUT`, if longer; that variable cannot shorten it, since a shorter expiry would hand on the seat of a generation still streaming). A seat waits for that expiry only when its release never arrives: the orchestrator worker died or was stopped before sending it (on shutdown a worker waits 5 s for pending releases), or the coordinator rejected it as malformed. A worker that gets no reply to a `/select` sends that release too, and a `/select` still waiting for a seat when its worker's connection closes leaves the queue. The Slurm benchmark launcher (`examples/disaggregated/slurm/benchmark/submit.py`) copies its `router_config` to both roles without the generation-only keys for the context servers, and copies the context workers' `kv_transfer_timeout_ms` (`null` included) into `context_servers`.

`generation_servers.router.queue_order` picks which waiting request gets a freed seat:

- `priority` (the default): the order above. You can also set it explicitly, on either router.
- `shortest_previous_turn`: the request whose conversation's previous turn held a seat for the shortest time goes first, ties in arrival order. In agentic traffic, a short tool-call turn then does not wait behind long ones.

```yaml
generation_servers:
  router:
    type: load_balancing
    max_requests_per_server: 64
    max_queue_wait_s: 30
    queue_order: shortest_previous_turn
```

With `shortest_previous_turn`:

- **Conversation.** The request's `conversation_params.conversation_id`, from the body or a session header. With `subagent_affinity_scope: both`, sub-agents share their parent's conversation. An ID generated for a single request sizes no conversation.
- **Turn length.** The time the request held a seat, from placement to finish, streaming included. A slow client therefore makes its conversation look longer. When one conversation has several requests at once, the last to finish sets the length.
- **Which turns count.** A turn counts when its reply ends normally, a token limit included. For chat and completions, that is the end of the stream, `data: [DONE]`, or a JSON reply. For `/v1/responses`, it is status `completed` or `incomplete`. Failed, cancelled and cut-off turns, and streams with an error event, keep the previous length.
- **New conversations.** A request without a previous turn keeps its arrival position: no request that arrived later goes ahead of it.
- **Wait cap.** `max_queue_wait_s` is required: requests that waited that long go first, in arrival order. They still wait for a free seat, so keep the cap at or below half of the context servers' KV transfer timeout (30 s for the default 60000 ms). The orchestrator warns about a larger cap.
- **Limits.** It requires `max_requests_per_server`, and cannot be combined with `output_length_prediction`, since it ignores the request priority. The orchestrator keeps the lengths of the 100000 most recent conversations and does not size IDs longer than 256 characters. A custom router plugin gets `queue_order` as written.
- **Fleets.** Give the coordinator and every worker the same `generation_servers.router` settings and release. To turn it on in a running fleet, update the workers first, then the coordinator. Until then, a worker's requests keep their arrival position, and the coordinator warns once.
- **Untrusted clients.** A client that reuses another conversation's ID changes that conversation's length. When untrusted clients reach the server, a gateway in front of it should set or validate the ID.

With prediction on, the client's conversation ID sets the generation priority. The orchestrator replaces any `priority` the client sent with the predicted one. The prediction comes from the earlier replies of the conversation named by the request's `conversation_params.conversation_id`, either sent in the body or taken from the session header (see [request headers](subagent-routing.md#request-headers)). A request without a conversation ID, or the first request of a conversation, is predicted from its prompt length and the replies of all conversations. A client that reuses another conversation's ID therefore takes that conversation's predicted priority, and its replies change that conversation's later predictions. Treat the conversation ID as untrusted input: when untrusted clients reach the server, a gateway in front of it should set or validate the ID.

#### Example: implicit coordinator + 4-worker fleet

Extend the `disagg_config.yaml` from the [trtllm-serve](#trtllm-serve) example with `num_workers` and a router type:

```yaml
hostname: localhost
port: 8000
backend: pytorch
# Run 4 stateless disaggregated-server workers on port 8000, with an implicit
# coordinator started in-process on port 7999 (port - 1).
num_workers: 4
context_servers:
  num_instances: 2
  urls:
      - "localhost:8001"
      - "localhost:8002"
  router:
    type: kv_cache_aware
generation_servers:
  num_instances: 1
  urls:
      - "localhost:8003"
  router:
    type: kv_cache_aware
```

Launch it exactly as before — the coordinator and fleet are started for you:

```bash
trtllm-serve disaggregated -c disagg_config.yaml
```

Clients still send requests to the public endpoint (`localhost:8000`); the fleet transparently delegates routing to the coordinator.

#### Example: external coordinator

To point a fleet at a coordinator already running elsewhere (for example, one shared across nodes), set `disagg_coordinator_url` and omit the coordinator from this process:

```yaml
hostname: localhost
port: 8000
backend: pytorch
num_workers: 4
disagg_coordinator_url: "http://coordinator-host:7999"
# Optional: set the same shared secret on the coordinator, fleets, and workers
# registering in the coordinator's HTTP cluster storage to require signed requests.
internal_request_auth_key: "<shared secret>"
context_servers:
  num_instances: 2
  urls:
      - "localhost:8001"
      - "localhost:8002"
  router:
    type: kv_cache_aware
generation_servers:
  num_instances: 1
  urls:
      - "localhost:8003"
  router:
    type: kv_cache_aware
```

**Authenticating coordinator requests (optional):**

`internal_request_auth_key` is optional — omitting it leaves coordinator requests unauthenticated, as in earlier releases. When set to the same non-empty secret on the coordinator, its fleets, and any workers registering in the coordinator's HTTP cluster storage:

- **How it works:** clients sign every coordinator request with HMAC-SHA256 (derived from `internal_request_auth_key`; the key itself is never sent). The coordinator rejects unsigned, mismatched, replayed, or stale (>60 s) requests on both UDS and TCP, so keep node clocks synchronized (e.g., NTP) and use a distinct key per deployment. Replay windows are kept in memory per coordinator process, so a request recorded within 60 s before a coordinator restart can be accepted once more after restart.
- **Fail-fast startup:** a fleet worker, or a context/generation worker registering directly at the coordinator port, exits immediately at startup if the coordinator rejects its key or does not enforce the key while the client has one.
- **Scope and network boundary:** signing authenticates requests but does not encrypt traffic. On a fleet's public port, relayed HTTP cluster storage routes are public (the fleet does not verify incoming worker signatures and re-signs forwarded requests with its own key, so direct-port fail-fast mismatch checks apply only when registering at the coordinator port). Restrict the coordinator port to fleet nodes on untrusted networks, and use etcd with TLS and `record_auth_key` on shared nodes.
- **Upgrades and health probes:** upgrade the coordinator, fleets, and registering workers together when enabling the key, and point health probes at the fleet's public `/health` (which requires no signature). When `internal_request_auth_key` is set, a fleet's public `/cluster_info` returns only `{"is_ready": ...}` (omitting internal worker topology such as `server_lists`); when unset, `/cluster_info` preserves its full response.

```{note}
A fleet worker fails fast if its coordinator is unreachable: on startup it probes `/cluster_info` with bounded retry (up to `--server_start_timeout` seconds) and exits with an error rather than coming up and returning `Cluster is not ready` for every request. Authentication mismatches exit immediately without waiting for the timeout.
```

### DeepSeek-V4.1 host Engram sharing

The PyTorch DeepSeek-V4.1 model can share host Engram tables across nodes in
one multi-node NVLink (MNNVL) domain. This feature is off by default.
Generation workers load the weights and scales into host NUMA memory.
Context GPUs read those bytes directly through a read-only CUDA mapping.
An import avoids a second pinned host table. Context workers still read the checkpoint for verification.
With sharing enabled, `modeling_v2: auto` selects the built-in DeepSeek-V4.1 model.
Use `modeling_v2: "off"` to select it explicitly. The `require` mode rejects sharing before loading weights.

Use the same immutable checkpoint on both workers. Both workers must run as the same user.
The GPUs must support host NUMA virtual memory management.
Grant both workers access to the same IMEX channel.
Keep node-local table sharing enabled. Leave `TRTLLM_ENGRAM_DISABLE_NODE_SHARE` unset.
Shared tables do not support in-place refit.

Create a new private directory on a shared filesystem for each launch.
Set its mode to `0700` before either worker starts.
Use a literal absolute path without symbolic links or environment variables.
Treat handle files as credentials. Restrict directory access to trusted workers.
Serving infers the direction from the server role. An explicit role must match the server role.
Outside serving, set `role: gen_export` or `role: ctx_import` in `fabric_sharing`.

For generation TP4 and context TP2, add this block to the generation worker's
`--config` file.

```yaml
engram_config:
  fabric_sharing:
    directory: /shared/run-42/engram
    num_export_shards: 2
```

Use the same directory in the context worker's `--config` file.

```yaml
engram_config:
  fabric_sharing:
    directory: /shared/run-42/engram
    discovery_timeout_s: 60
```

- Set `num_export_shards` on generation workers to the context table parallelism.
  Context workers derive the count from their own Engram exchange group.
  A combined disaggregated configuration can use one top-level `engram_config` block.
  The launcher ignores workers with `num_instances: 0` when it resolves roles and shard counts.
  For a generation-only launch, set `num_export_shards` explicitly.
  With both workers active and no context attention DP, the launcher can infer the shard count from the context TP size.
  With context attention DP, specify the generation shard count. The launcher rejects known layout conflicts before loading weights.
  With attention DP, table parallelism is the Engram exchange group size.
  The context table parallelism must divide the generation table parallelism. Place each group of consecutive generation ranks on one node.
  The ranks share one allocation through POSIX file descriptors.
- For attention DP, each Engram exchange group supplies one replica.
  Context workers discover all matching replicas in the directory.
  For example, 24 heads and generation DEP16 give two groups of eight ranks.
  Each owner publishes a separate mode `0600` file after it fills the table.
  Instances on the same node can share one owner. Its record disappears when the owner exits normally.
  An abrupt exit can leave a stale record.
- Start generation workers first. A context worker waits up to `discovery_timeout_s` seconds
  for each Engram table (0 to 3600, default 60). The waits are sequential.
  The two Flash tables can therefore wait up to 120 seconds with the default.
  Zero checks once. This limit applies to polling. Filesystem calls, CUDA calls,
  verification and local loading can take additional time.
  On NFS, prefer the default close-to-open consistency. With `nocto`, allow extra time
  for directory caching in `discovery_timeout_s`. Check the mount's `acdirmax` value (default 60 seconds).
  Use a mount with close-to-open consistency if the total exceeds 3600 seconds.
- The context worker orders available records by its hostname and the record name.
  If only one publisher is ready, all readers can select it. The worker compares every weight
  and scale byte with its checkpoint in bounded chunks. It tries other available records
  after an invalid handle, a failed import or a mismatch. It tries each record once
  and continues polling for new records until it verifies a table or reaches the deadline.
  This includes replacement records from a restarted generation worker.
- A grouped allocation can fail before the generation worker publishes a handle.
  The owner tells the entire group to load per-rank tables. Only the local allocation can trigger
  the existing page-cache eviction policy. Set `TRTLLM_ENGRAM_EVICT_PAGE_CACHE=0`
  to disable that policy. If no usable record is available by the deadline,
  the context worker logs a warning and loads locally. Reserve host memory for this case.

A generation group can span NUMA nodes. Some generation GPUs then read the other
NUMA node's memory on every decode step. Context lookups also consume fabric bandwidth.
Measure decode latency and prefill latency with your workload before enabling sharing in production.

**Failure and restart.** Local fallback is available only during loading.
Context workers keep reading their imported tables. A generation worker exit,
a node failure or an IMEX restart can invalidate a mapping. Affected context workers
can stop and lose all in-flight requests. Drain and stop context workers first.
Restart the generation workers before restarting the affected context workers.
Remove the launch directory after all workers exit.
To disable sharing, omit `fabric_sharing` from `engram_config` on both sides and restart.

### DeepSeek-V4.1 DSpark context KV

For ordinary native KV transfer, enable the same DSpark configuration on both
context and generation workers, with KV cache manager V2 and the Python/NIXL
transceiver:

```yaml
context_servers:
  speculative_config: &dspark
    decoding_type: DSpark
    max_draft_len: 5
  cache_transceiver_config: &transceiver
    backend: NIXL
    transceiver_runtime: PYTHON
generation_servers:
  speculative_config: *dspark
  cache_transceiver_config: *transceiver
```

The context worker computes draft KV, and generation reads those pages directly
from the target's KV cache manager after transfer. With decoder bounded replay,
the pages are request-private and context rebuilds the retained draft window
after a prefix hit. With decoder bounded replay disabled, the draft pages
can participate in prefix reuse.

Launch context ranks with `--server_role context`, or set
`TRTLLM_DISAGG_ROLE=context` before creating a context worker in Python or when
launching the ranks separately. Without an MoE load balancer
(`moe_config.load_balancer`), context workers omit the draft head and MoE weights.
Context workers skip DSpark confidence scheduling. Generation workers can enable
it with a cost table calibrated for their topology and CUDA graph sizes.

With `bounded_replay_on_generation: false` (the default), a generation-only
DSpark configuration leaves the prompt's draft KV unset. Native transfer rejects
the mismatched layout at handoff. To migrate, enable the same DSpark configuration
on both roles or disable it on both, and run the same TensorRT-LLM release on every
worker. After correcting the context configuration, a new request revalidates
the native handshake once the generation worker's cached rejection expires.

### DeepSeek-V4.1 context decoder weights

Set `bounded_replay_on_generation: true` at the top level of the
disaggregated serving YAML. The orchestrator passes it to both workers;
`trtllm-serve serve ... --server_role context` then omits decoder weights on the
context worker. The flag defaults to `false` and does not require conditional
disaggregation. Python API deployments must set `TRTLLM_DISAGG_ROLE=context`
before creating the model. Generation workers retain the complete model.

The context worker keeps the encoder prefix and the boundary layer's GLOBAL
KV/index projections. It skips the boundary query/output/MoE weights, subsequent
decoder layers, final normalization and language-model head. Pruning happens
before GPU weight materialization; the standard HF loader reads only retained
checkpoint tensors. Logical layer numbering remains unchanged. The context
cache allocator also omits the decoder's unused SWA buffers, while retaining
encoder SWA and all GLOBAL KV, index and compressor-state buffers. The
generation worker retains its complete cache layout; transfer matches the
retained buffers by their model-layer identities.
For prompts shorter than the replay window, generation replays the entire prompt.

Both runtime capacity accounting and the static cache estimator use the same
validated boundary as the model. Weight savings already enter the KV budget
through measured post-load memory usage and are not added a second time.

This experimental path uses the same approximate bounded-replay semantics as
remote-tail replay. It requires text-only context requests, a KV transceiver,
beam width one, block reuse disabled, and non-pipelined transfer. Context logits
and speculative decoding on the context worker are unsupported. Saved weight
memory is available to KV cache or larger batches/token budgets, subject to the
remaining runtime memory requirements.

Remote-tail handoffs disable HTTP retries on the generation hop in context-first
serving, and on both hops in generation-first serving. Retrying one side cannot
safely replay or cancel the paired transfer. Context-first context requests and
requests that bypass the handoff retain the configured retry policy. With
remote-tail replay disabled, ordinary disaggregated requests retain their
configured retry policy, including the transient TCP retry budget.

### Video fast seek

`trtllm-serve` decodes a video in order unless the server sets
`--media_io_kwargs '{"video": {"enable_fast_seek": true}}'`. For some streams a
seek returns other pixels than an in-order decode, so a server keys the KV
cache and the encoder outputs it computes from frames decoded through fast seek
apart from those of an in-order decode.

Enable fast seek only for trusted inputs: a crafted file can make each seek
decode most of the file again.

With `schedule_style: generation_first`, the generation server decodes the
video itself and stores the KV it receives from the context server under its
own key. The context and generation servers of such a deployment must decode
videos alike:

- the same `enable_fast_seek`,
- the same `OPENCV_FFMPEG_CAPTURE_OPTIONS` (a server where it is not empty
  never seeks),
- one OpenCV build (a seek needs the FFmpeg backend and `CAP_PROP_PTS`).

Otherwise a repeated request for a video can reuse KV that a context server
computed from other frames. To change the setting, restart the context servers
first and the generation servers last: a generation server that ran while the
two roles differed can keep that KV until it restarts. Until then, a request
for a video can be answered from either decode.

Matching settings do not cover an error on one server. A server that cannot
read a video's index, or whose seek fails, decodes that video in order while
the other server can still seek, and a repeated request for that video can
then reuse KV from the other decode. The handoff does not compare how the two
servers decoded a video. Leave `enable_fast_seek` off in a `generation_first`
deployment that cannot accept this.

OpenEngine servers apply `--media_io_kwargs`.
For every schedule style, set the same video options, including
`enable_fast_seek`, on the context and generation servers.
Upgrade both roles together because earlier releases ignore
`--media_io_kwargs` on the OpenEngine route.

OpenEngine rejects nonempty processor options in `extra["mm_processor_kwargs"]` on prefill, including text-only requests.
Decode with `kv.session` ignores these options even if it reloads the media.

The SMG gRPC route decodes images without options and does not load video or audio.
It logs a startup warning and ignores nonempty `--media_io_kwargs` settings.
Servers that `trtllm-serve disaggregated_mpi_worker` launches ignore `--media_io_kwargs`.
Keep `enable_fast_seek` off on every server of a deployment that includes them.

### Generation slot preemption (prototype)

GEN slot preemption pauses a resident decode request when all batch slots are
occupied and a waiter risks missing its TTFT target. Configure exactly one bound
(neither: disabled):

```yaml
scheduler_config:
  gen_preemption:
    tpot_budget: 0.10          # up to +10% mean TPOT from pauses
    # target_output_tps: 35.0  # alternative: output-rate floor for ~80% of requests
```

Preemption requires the auto GEN admission policy
(`0 < TLLM_GEN_ADMISSION_TTFT_PERCENTILE < 99`) and the V2 KV scheduler.
Pipeline parallelism and attention DP are rejected. Startup checks these
prerequisites before reserving paused-request headroom.

Pauses free batch slots while retaining KV, recurrent, and drafter state. Cache
sizing must cover active plus paused requests: SWA and NVFP4-MLA HP-ring
reservations include the paused cap; full-attention demand depends on sequence
lengths. Paused requests are excluded from KV eviction. Disaggregated GEN cannot
recompute context locally, and Helix CP raises on decode allocation failure.
Reduce concurrency or increase the KV budget when both slots and pages are full.

Pool headroom belongs to each executor. Configuring preemption on a context
worker also reserves headroom. `target_output_tps` has simulation coverage only;
GPU validation is limited to `tpot_budget`.

### Deferred KV cache release on generation servers (prototype)

On a generation server, releasing a finished request's KV cache is host work on
the executor's critical path. With

```yaml
kv_cache_config:
  use_kv_cache_manager_v2: true
  defer_generation_only_release: true
```

the overlap executor releases the KV cache of finished generation-only requests
after the next forward is enqueued, so that the release overlaps GPU work. The
request itself finishes as before; its pages return one iteration later:

- When the next iteration's scheduler runs out of KV cache pages, it releases
  the pending caches before it suspends or recompute-pauses a running request.
  Until then, new requests are admitted as if those pages were still in use.
- KV cache events for the released pages are published one iteration later, or
  in the same iteration when the server goes idle.
- An idle server, an iteration that skips its forward, and a KV pool rebalance
  release the pending caches before they continue.

The option requires KV cache manager V2 and the overlap scheduler
(`disable_overlap_scheduler: false`) without pipeline parallelism; other
configurations are rejected at startup. It affects only generation-only
requests, so it has no effect on context servers or aggregated serving (startup
logs a warning when the server has no cache transceiver).

### Bounding the graceful stop of a server

A server can still have request handlers running when it is told to stop, for
example when a benchmark client leaves while its last requests are in flight. By
default the OpenAI HTTP server waits for every one of them. The prototype setting
`serve_graceful_shutdown_timeout_s: N` bounds that wait: after a shutdown signal,
the server waits at most `N` seconds for running request handlers (uvicorn's
`timeout_graceful_shutdown`), then cancels them and shuts down as usual. It
applies to the LLM, embedding and multimodal-encoder servers of `trtllm-serve`,
in every frontend process; the disaggregated router keeps its own
`--request_timeout` for the requests it forwards. It is off by default.
[Bounding the Graceful Stop](../commands/trtllm-serve/trtllm-serve.rst#bounding-the-graceful-stop)
in the `trtllm-serve` reference describes it for every server.

```yaml
serve_graceful_shutdown_timeout_s: 30
```

### Generation server options

Two prototype options of a generation server's configuration:

* `scheduler_config.max_gen_init_admissions_per_pass` bounds how many
  disaggregated generation requests a rank admits, allocating their KV cache, per
  scheduling pass of the KV cache manager V2 scheduler; the others are admitted
  in later passes, in order. A bound trades the start latency of a burst of
  requests for shorter passes, which every attention-DP rank waits for. Unset,
  the default, admits all that fit; KV cache manager V1 ignores it with a warning.
* `gen_prompt_tail_tokens: N` (at least 256) sends a context-first
  generation-only request to the generation workers with only its last `N`
  prompt ids and the number of ids left out, since its KV cache comes from the
  context server. Remote-tail, generation-first and multimodal requests keep
  their full prompt, as do requests that read it (penalties, prompt logprobs,
  logits processors, beams or several sequences, among others). The option is
  rejected together with KV cache block reuse, KV cache events, a KV cache
  connector, routed-expert capture, context parallelism, the SA, NGram or AUTO
  drafters, KV cache manager V1, or a cache transceiver runtime other than
  `PYTHON`. For Helix context parallelism, see
  `TLLM_DISAGG_GEN_SKIP_PROMPT_TOKENS` in [Environment Variables](#environment-variables).

### Offloaded generation frontends and direct per-ADP postproc push (opt-in)

Setting `offload_generation_frontend: true` (default `false`) in the top-level disaggregated config relocates attached generation HTTP frontends (`frontend_id >= 1`) and `PostprocWorker` processes onto the coordinator node, letting each attention-DP (ADP) rank push attached-frontend responses directly over TCP instead of gathering through Rank 0. Requests from the launcher frontend (`frontend_id == 0`) continue to route back to Rank 0's response channel.

The snippet below shows the **additions to a working MPI disaggregated deployment YAML**, including the multi-rank attention-DP settings (`tensor_parallel_size > 1`, `enable_attention_dp: true`, `pipeline_parallel_size: 1`, `context_parallel_size: 1`) required for per-ADP direct push:

```yaml
# Additions to a working MPI disaggregated YAML (with context_servers configured):
internal_request_auth_key: "<shared-cluster-secret>"
offload_generation_frontend: true
offload_generation_frontend_bind_interface: "eth0"  # optional; must exist and be reachable on both coordinator and GEN launchers
offload_generation_frontend_port: 18677             # optional coordinator loopback port
generation_servers:
  num_instances: 1
  urls: ["gen-node-0:8003"]
  tensor_parallel_size: 8
  pipeline_parallel_size: 1
  context_parallel_size: 1
  enable_attention_dp: true
  num_serve_frontends: 8
  num_postprocess_workers: 8
```

Requirements, security boundary, and operational notes:

* **Config & launch prerequisites**: Exactly one static `generation_servers` instance with `num_serve_frontends > 1`, `num_postprocess_workers > 0`, `TLLM_ENGINE_PROTO_MODE=off`, and an input processor that runs without a GPU (`DefaultInputProcessor` or `runs_without_gpu=True`). When `enable_attention_dp` is true, unset `TRTLLM_PROXY_BATCH_REQUESTS` or set it to `0` because direct postproc lanes are incompatible with `TRTLLM_PROXY_BATCH_REQUESTS=1`. Incompatible with `--metadata_server_config_file`, dynamic `disagg_cluster` discovery, external `disagg_coordinator_url`, `ray`/`rpc` orchestrators, `serve_frontend_affinity_port_stride`, and raw multimodal media on `generation_first` or GEN-local prefill requests (use `context_first` disaggregation with portable CTX handoffs). Generation workers may be launched either via `trtllm-serve disaggregated_mpi_worker -c <disagg_config.yaml>` or via standalone `trtllm-serve MODEL --config <gen_config.yaml>` by setting `offload_generation_frontend_disagg_config: <disagg_config.yaml>` (and optional `offload_generation_frontend_instance_idx`) in `<gen_config.yaml>` on the shared filesystem.
* **Coordinator asset access and path fallback**. The coordinator needs the model metadata, tokenizer files, and any modules used by `post_processor_hook`. If the GEN model path is local to GEN, specify a matching `generation_servers.model` that the coordinator can read. A tokenizer path alone cannot replace the model path. If the tokenizer uses a separate local path, also set `generation_servers.tokenizer` to its equivalent. For different paths with MPI, put separate GEN and coordinator YAML files in the same shared directory. Set the same unique `TRTLLM_DISAGG_DEPLOYMENT_ID` on both launchers.
* **Authentication & secret-free rendezvous manifests**: Requires `internal_request_auth_key`. Each launch generates a fresh `session_nonce` and derives domain-separated HMAC-SHA256 keys in memory for every channel (`manifest:attach`, `manifest:direct_ppw`, `manifest:ppw_ready`, `frontend_request`, `frontend`, `rpc`, `direct_ppw`, `ppw_meta`, `ppw_feedin:<i>`). Rendezvous manifests live in a validated non-symlink `0700` deployment-scoped directory beside the disagg YAML, contain **no secret keys**, and do not use a manifest age limit: instead, admission verifies the HMAC-SHA256 signature (`manifest_mac`), optional shared `TRTLLM_DISAGG_DEPLOYMENT_ID`, TCP reachability of the advertised request endpoint (`probe_tcp_endpoint`), and an authenticated rank-0 RPC session probe verifying `session_nonce` and minting a monotonic attach epoch. Because the shared disagg YAML itself holds `internal_request_auth_key`, restrict permissions (for example `0600` on the YAML file and `0700` on its parent directory when both launchers run as the same UID).
* **Feed-in transport**. Both launchers require the same offload protocol version and a libzmq build with CURVE support. GEN pins the postprocessing worker identity for each feed-in channel and attach epoch. Each worker pins the GEN identity on every connection. Generation readiness requires both the signed readiness manifest for that epoch and live feed-in connections. Upgrade both sides together.
* **Threat model & zero-pickle direct push**: The per-ADP direct TCP push channel and intra-GEN Rank-0 retirement/fallback channel use HMAC-SHA256 + `msgpack` frames and never invoke `pickle.loads`. Request ingress, stats RPC, and legacy fallback channels use `ZeroMqQueue` HMAC-SHA256 authentication over pickle. HMAC-SHA256 provides authentication/integrity, not encryption; deploy only on a trusted private cluster network and protect `internal_request_auth_key`.
* **Network binding & ports**: Offload TCP sockets never bind `0.0.0.0:*`; every endpoint binds exclusively to the IPv4 address resolved from `offload_generation_frontend_bind_interface` (which must name a reachable interface present on both the coordinator and GEN launchers) or the node's non-loopback hostname IPv4 when omitted, on ephemeral ports. Coordinator-local attached frontends bind `127.0.0.1:offload_generation_frontend_port` and serve internal coordinator generation traffic only (standalone stateful batch APIs such as `/v1/batches` are not routed across offloaded GEN frontends).
* **Shared filesystem**: Generation launcher and coordinator nodes must share the directory containing the disaggregated YAML config.
* **Process ownership.** The coordinator starts the attached HTTP frontends and their postprocessing workers. The GEN launcher owns the engine. Do not configure an external gRPC engine endpoint, supervised attach, `TRTLLM_SHM_POSTPROC_RELAY`, or `executor_runtime_config.packed_postproc` on that launcher. The relay and packed format require local postprocessing workers.
* **Request admission and cancellation.** A frontend registers metadata with its postprocessor before forwarding a request to GEN. Each postprocessor lane admits up to 256 unsettled registrations per frontend. Saturation returns HTTP 503. Cancellation before GEN accepts the request withdraws any published registration. After acceptance, cancellation follows the request to GEN. If withdrawal goes unacknowledged for ten seconds, that lane pauses admission and retries until its outstanding withdrawals are acknowledged. Other lanes continue serving. Unsettled withdrawals at shutdown fail the frontend.
* **Reconnection.** A GEN request connection reset fails outstanding requests. The frontend withdraws postprocessing registrations even if a local write succeeded, and queues cancellation for work GEN may have received. Clients must retry failed requests. The frontend resumes admission after reconnecting and passing the readiness check. The non-direct remote request sender fails stalled writes after ten seconds. An idle PPW feed-in reconnect must pass a new round-trip check before serving traffic. GEN retires terminal responses on this channel only after the PPW acknowledges the batch. A disconnect with outstanding batches or a missing receipt after five seconds fails the session. After a partial disconnect, the launcher continues to check each PPW lane even when idle. Requests on a silent lane fail with HTTP 503 after the grace period.
* **Output delivery.** Each PPW numbers launcher output batches and heartbeats in one sequence. If a number is missing, the launcher fails pending requests on that lane before it publishes later output. A managed postprocessor buffers at most 64 blocked batches or 64 MiB per frontend in addition to the socket queues. A full buffer, a ten-second stall, or an attached receiver disconnect causes the supervisor to stop the affected frontend. The remaining frontends can continue. Failure to notify the supervisor or a blocked remote launcher output fails the session. Ordinary postprocessing retains its existing IPC queues.
* **Retirement.** Each direct response carries a per-request sequence number. A gap fails the request so a truncated stream cannot report success. The postprocessor acknowledges terminal frames after taking responsibility for their delivery. Nonzero ranks also wait for Rank 0 to confirm retirement of the client IDs. When a nonzero rank handles a launcher request, Rank 0 acknowledges the terminal frame after forwarding the response. These receipts cover internal delivery only. An expired acknowledgement or a postprocessor replacement with outstanding terminal frames fails the sender. Deploy matching versions of GEN and the coordinator together.
* **Batching & sender memory accounting**: With per-ADP direct push enabled, a fetch that starts idle returns the items received during its bounded poll without starting a `batch_wait_timeout_ms` fill window, even when its first request arrives during that poll. Each rank's `DirectPostprocSender` `max_queue_bytes` is a per-sender estimate for its waiting deque (not a total process-memory cap): when the waiting deque is empty, it admits one oversized batch even while an earlier batch is being encoded or sent.

## Environment Variables

TRT-LLM uses some environment variables to control the behavior of disaggregated service.

* `TLLM_DISAGG_GEN_SKIP_PROMPT_TOKENS` defaults to `0` (off). Set it to `1` to skip unused
  prompt IDs when a disaggregated Helix generation worker broadcasts requests across ranks.
  The frontend still sends the full prompt to rank zero.
  The worker requires KV cache manager V2, the Python transceiver, disabled block reuse, and no KV cache connector.
  The target and any separate drafter or draft model must opt in through `RuntimeHooks.supports_disagg_gen_skip_prompt_tokens`.
  The worker keeps the full prompt when a feature needs the IDs, such as watermarking or repetition penalties.

* `TLLM_DISAGG_GEN_SKIP_PROMPT_MIN_BYTES` sets the minimum prompt size for this optimization.
  Each prompt ID occupies four bytes. The default is `4096` bytes (1,024 IDs).
  Set it to `0` to include all eligible nonempty prompts.

* `TRTLLM_ENABLE_KV_TRANSFER_LIFECYCLE_ENFORCEMENT`: Set to `1` to request [PACT protection](#kv-transfer-lifecycle-enforcement-pact) for a supported Python/NIXL profile. Unset or `0` leaves context-first protection off; the existing FP4 bridge opt-in remains supported as described above. This setting is fixed at executor startup and does not release outstanding ownership claims.

* `TRTLLM_DISAGG_GEN_PREFETCH_REQUESTS` sets how many additional generation-only requests can receive KV while the batch decodes. Set it to `0` to disable prefetch. Leave it unset for the model default.
  * DeepSeek-V4 and V4.1 reuse existing overlap slots. They no longer allocate dedicated slots for this setting. By default they prefetch four requests only on GPU-only workers with attention TP8, MoE EP2, attention DP off and `max_batch_size: 4`. A host or other lower cache tier disables this default.
  * A positive value opts in other DeepSeek configurations, including attention DP. The limit per rank is the smaller of four and the batch size. Attention DP reserves one batch slot for padding before applying this limit.
  * DeepSeek prefetch requires KV cache V2, overlap scheduling with headroom, asynchronous Python transfers, single-beam decoding, PP1 and CP1. First-token priority, benchmark fill, GEN preemption and `TRTLLM_DISABLE_KV_CACHE_TRANSFER_OVERLAP=1` disable it. Rank zero warns when a generation worker reduces an explicit count.
  * MiniMax-M3.1 keeps its dedicated prefetch slot on eligible workers without attention DP. The legacy switch `TRTLLM_M31_DISABLE_KVPREFETCH_N1=1` disables both prefetch policies.
* `TRTLLM_DISABLE_KV_CACHE_TRANSFER_OVERLAP`: If set to `1`, the generation worker will not overlap KV cache transfer with model inference. The default value is `0`.

* `TLLM_DISAGG_CTX_ONLY_SKIP_GEN_SYNC` defaults to `0`. Only `1` enables it.
  Dedicated context workers can skip generation admission, receive and cancellation collectives.
  The executor rejects each generation-only request before scheduling. Other requests continue.
  Use identical settings on every rank. Set `TRTLLM_DISAGG_ROLE=context` on each executor rank.
  This role also activates other context-worker behavior. For MPI workers, set both variables in the worker configuration.

  ```yaml
  context_servers:
    env_overrides:
      TRTLLM_DISAGG_ROLE: context
      TLLM_DISAGG_CTX_ONLY_SKIP_GEN_SYNC: "1"
  ```

  If you already use top-level `env_overrides`, move the shared settings into both server sections.
  Leave this switch off for workers that serve both request types.

Two optional settings let context workers overlap host work with GPU execution.
Both default to off. Set them consistently across ranks. Use `1` to enable a setting or `0` to disable it.
The worker must have the context role, a cache transceiver, KV cache manager V2, and pipeline parallel size 1.
Attention DP, external KV connectors, and pipelined KV transfer use the default schedule.
Chunked prefill is supported. Workers check switch agreement at startup.
Inconsistent choices disable the optimization. Invalid boolean values cause a startup error.

* `TLLM_EARLY_HOST_WORK` applies when `disable_overlap_scheduler: true`.
  The worker commits context KV before waiting for sampling. It also queues incoming requests without waiting for a full batch.
  A positive batch wait timeout disables early intake. Cancellation and control messages stay in order for the next scheduling pass.
* `TLLM_OVERLAP_CTX_FINISH_FIRST` applies when `disable_overlap_scheduler: false`.
  The worker finishes the previous context batch before it launches the next one.
  Both batches must contain only context requests and must have disjoint logical request IDs.
  Pending cancellations and multistep decode use the default order.

* `TLLM_BENCHMARK_REQ_QUEUES_SIZE`: Gen-only benchmark fill gate on the generation worker. `0`
  (default) disables it; a scalar `C` holds decoding once, until `C` requests are admitted and their
  KV transfers are complete. The first decode batch can still be partial. A schedule `C1,C2,...`
  runs one stage per entry, and `C/N` sets a fill target `C` with a request budget `N`
  (`0 < C <= N`, default `N = C`); unlike scalar `8`, `8/8` is a one-stage schedule with a budget.
  Fill targets are clamped to the executor's admission capacity. Each stage gates its initial fill
  once and advances after its budget is admitted and all requests have drained, so the client must
  send exactly the declared requests in order; a request that fails before reaching the generation
  worker shifts later stages, and a stage left short of its fill target ends the worker after
  `TRTLLM_BENCHMARK_DISAGG_FILL_STALL_SEC`. A schedule requires `n=1` requests and one generation
  worker without pipeline parallelism; attention DP and context parallelism are untested. Stage
  transitions are logged as `[BENCH-STAGE]`. Under Slurm, set it inside the container (`env
  TLLM_BENCHMARK_REQ_QUEUES_SIZE=64,128 ...`); `srun --export` splits comma-separated values.

* `TRTLLM_NIXL_KVCACHE_BACKEND`: Selects the transport NIXL itself uses. Valid values are `UCX` (default) and `LIBFABRIC`; an unsupported value logs a warning and falls back to `UCX`. `LIBFABRIC` additionally requires a NIXL build carrying the libfabric plugin — see the [disaggregated serving examples](source:examples/disaggregated/README.md).

* `TRTLLM_GPU_KEEPALIVE`: If set to `1`, a generation worker that is waiting at the benchmark fill gate (`TLLM_BENCHMARK_REQ_QUEUES_SIZE`) keeps a resident warp on every SM in ~100 ms chunks instead of idling through the wait, so GPU-activity metrics do not read idle while the context tier fills it. The work is drained when the gate opens and never overlaps a forward pass. The default value is `0`.

* `TRTLLM_SHM_POSTPROC_RELAY`: Opt-in Rank-0 shared-memory relay subprocess for local postprocess workers in the MPI/IPC `worker_main` path (`1 <= num_postprocess_workers <= 64`, Linux only). Accepts `1`/`true`/`on`/`yes` and `0`/`false`/`off`/`no` (raises `ValueError` for unrecognized values on the MPI/IPC `worker_main` path); defaults to `0` (off), keeping `FusedIpcQueue` unchanged with no extra subprocess or `/dev/shm` usage. Ignored with a warning (including unrecognized values) on RPC/Ray workers, and inactive with a warning when `TLLM_ENGINE_PROTO_MODE` is not `off` (frontend postprocessing).
  * **Container `/dev/shm` sizing**: The ring plus a 4 KiB header is preallocated in `/dev/shm` via `posix_fallocate`. The relay child unlinks the name immediately after attaching (with Rank 0 also unlinking after the startup handshake as a fallback), leaving only a brief startup window before child attach where killing the entire job can leave a named segment behind on persistent `/dev/shm`. Because the default 64 MiB ring plus header exceeds Docker's and Kubernetes' default 64 MiB `/dev/shm`, run with `--ipc=host` or `--shm-size` with headroom (for example `--shm-size=128m`); otherwise initialization logs a warning and falls back to `FusedIpcQueue`.
  * **Frame size and timeout limits**: Only with the relay enabled, a single serialized response larger than `capacity - 56` bytes fails that request with an `ErrorResponse` (increase `TRTLLM_SHM_POSTPROC_RELAY_CAPACITY_MB` if large logprobs or payloads hit this limit). Ring pushes use a fixed 5 s timeout (not configurable); a push timeout is fatal, failing all in-flight requests and recording a sticky fatal error on the executor (the worker exits when the next request arrives, and health remains green until then).
  * **Fault isolation scope**: Each postprocess worker runs in its own single-worker pool so a crashed or exited worker, or a transport-level send stall/disconnect after the worker's first accepted delivery, isolates only that lane and routes new requests to the remaining healthy lanes (if all lanes fault, the executor stops). A `PostprocWorker` that remains alive with a blocked Python loop is not detected because its receive socket uses an unbounded libzmq receive queue (`HWM=0`, matching `FusedIpcQueue`), and final responses already handed to a worker beyond the 256-entry per-lane recovery window before a crash may receive no `ErrorResponse` (also matching `FusedIpcQueue`).

* `TRTLLM_SHM_POSTPROC_RELAY_CAPACITY_MB`: Size in MiB of the POSIX `/dev/shm` ring when `TRTLLM_SHM_POSTPROC_RELAY=1` is enabled. Defaults to `64` (valid integer range `1`–`2048`).

There are some other useful environment variables that may help when encountering failures or performance issues.

* `NCCL_GRAPH_MIXING_SUPPORT`: Controls NCCL support for overlapping CUDA-graph-captured NCCL
  launches with parallel graph launches or uncaptured NCCL calls on the same communicator.
  Unset or `1` (default) allows graph mixing on common TensorRT-LLM NCCL communicators because
  serving workloads can capture multiple CUDA graphs and mix captured graphs with eager
  collectives. Setting `0` disables graph mixing and can reduce captured-graph NCCL launch
  overhead, but is safe only when no uncaptured NCCL call or parallel graph launch on an
  unserialized stream can overlap an outstanding graph launch (generation-only serving does not
  by itself guarantee nonoverlapping launches). For more details, see the
  [NCCL_GRAPH_MIXING_SUPPORT documentation](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html#nccl-graph-mixing-support).

* `UCX_MAX_RNDV_RAILS`: With the default value 2, UCX attempts to use two InfiniBand (IB) NIC devices per GPU for Rendezvous (RNDV) transfers. When both the context and generation instances enable tensor- and expert-parallel (TEP), multiple TP ranks may transfer KV cache concurrently. Because each TP rank can use up to two NIC devices, some NIC devices can be shared across GPUs, causing contention and reduced throughput. Setting UCX_MAX_RNDV_RAILS=1 can reduce contention in this case.

### Opt-in transfer lifecycle diagnostics

For a targeted native Python-transceiver/Scheduler V2 debugging run, set
`TRTLLM_DISAGG_TRANSFER_DIAGNOSTICS=1` before starting the workers. Diagnostics
are disabled by default; leave them disabled for throughput comparisons.
Existing `RequestPerfMetrics` and native `perf_logger` remain the sources for
aggregate request latency, transfer bytes, and bandwidth.

Generate one fresh UUID for the launch and set
`TRTLLM_DISAGG_TRANSFER_DIAGNOSTICS_RUN_ID` to that same value on all CTX and
GEN workers. Preserve each worker's stdout, which contains JSON records prefixed
with `[DISAGG_TRANSFER_DIAG]`. From a source checkout, produce a timing report:

```bash
python scripts/disagg_transfer_diagnostics.py ctx-worker.log gen-worker.log -o timing.json
```

The events record actual admission, receiver readiness, queue/submission,
completion, cancellation, and resource-release boundaries, including unfinished
requests. Explicit disaggregated request IDs support cross-worker correlation;
fallback IDs stay process-local. Durations never subtract clocks from different
processes. Submission-to-completion measures backend residence, not necessarily
on-wire service. CTX handoff-to-release starts at the final chunk's handoff and
excludes earlier prefill KV retention. Executor timeouts and native blocking-wait
deadlines are separate observations; neither proves that memory is reusable.
Transceiver settlement records confirm session retirement, not physical resource
drain; diagnostics do not add lifecycle polling to establish that stronger claim.
KV-capacity deferral is recorded only on the first failed preparation per local
request. `kv_deferral_count` counts failed KV preparation attempts, not every
scheduler pass. Successful KV preparation is tentative: `outcome=admitted` is
recorded only after transfer-window selection, PP/CP reconciliation, and executor
resource preparation succeed. This admission boundary precedes receive
publication, which can still wait for destination readiness.
Rollback records are emitted once per request and reason. Final admission carries
the cumulative `transfer_window_rollback_count`, `pp_reconciliation_rollback_count`,
and `cp_reconciliation_rollback_count`,
along with `kv_deferral_count`; tentative successes do not reset these counts.
Requests cancelled before admission have no completed admission-wait interval.

Buffering is bounded; output is asynchronous and best-effort. Overflow, broken stdout, or
process exit can lose records. The report exposes malformed, unmatched, and
ambiguous evidence; it is not an end-to-end health or completeness verdict.
Unsupported profiles are unassessed. Enabled collection can perturb timings;
disabled mode avoids diagnostic recording and I/O, but is not a claim of
measured zero overhead. Diagnostics do not change admission or timeout policy.

## Troubleshooting and FAQ

### General FAQs

*Q. What are the limitations of disaggregated serving in TRT-LLM?*

A. Currently, only decoder-only models are supported. Also the KV cache at each layer of the model is required to be homogeneous, with the same data type and the same number of attention heads. The context and generation instances may use different parallelism, that is, TP and PP can differ. TensorRT LLM handles the heterogeneity of the KV cache. Both phases of a request must use the same `schedule_style`. The Python transceiver refuses either mismatched pairing. An unset `schedule_style` counts as `context_first`. On a refusal it writes no KV and fails the transfer and the generation request.

*Q. Can a TRT-LLM server instance handle both context-only requests and generation-only requests?*

A. Yes, but it's not recommended. TRT-LLM does not implement optimal scheduling for the case where the instance handles mixed context-only requests and generation-only requests. It's better to run context-only requests and generation-only requests on sets of servers.

*Q. Does disaggregated serving in TRT-LLM support multi-gpu and multi-node?*

A. Yes, it's recommended that different server instances use different GPUs. We support running context and generation servers on the same node or different nodes. The `CUDA_VISIBLE_DEVICES` env variable can be used to control which GPUs are used by each instance.

### Debugging FAQs

*Q. How to handle error `Disaggregated serving is not enabled, please check the configuration?`*

A. `cache_transceiver_config.backend` has no default, so leaving it unset disables the transceiver on that worker. Set it in the worker's `--config` file, on both the context and the generation worker:

```yaml
cache_transceiver_config:
  backend: NIXL
```

*Q. How do I confirm that a worker actually brought up the cache transceiver?*

A. Each worker logs the outcome at INFO level, which `trtllm-serve` enables by default:

```bash
grep -E "Using KvCacheTransceiverV2|cache_transceiver is disabled" log_ctx_0 log_gen_0
```

Check the context and the generation worker separately, and configure the two together. There is no general negotiation of transfer settings across workers; the opt-in PACT path adds the specific activation and geometry checks described above.

*Q. Does TRT-LLM support using GPU direct RDMA for inter-node KV Cache transfer?*

A. Yes, TRT-LLM supports using GPU direct RDMA for inter-node KV cache transfer.

*Q. How do I debug a suspected hang from overlapping NCCL graph operations?*

A. Common NCCL communicators allow graph mixing by default (`NCCL_GRAPH_MIXING_SUPPORT` unset or
`1`). If `NCCL_GRAPH_MIXING_SUPPORT=0` is set in your environment, unset it or set
`NCCL_GRAPH_MIXING_SUPPORT=1` to check whether disabling graph mixing caused the hang
(generation-only serving does not by itself guarantee nonoverlapping graph and non-graph
launches).

*Q. What causes the substantial bandwidth fluctuations in kvCache transfers, especially during the first few requests following service initialization?*

A. The communication for kvCache transfer between executors are established dynamically. The connection establishment process incurs significant overhead, which explains the apparently lower kvCache transfer bandwidth observed during the initial requests after service startup. This lower bandwidth reflects the inclusion of connection establishment overhead. When conducting benchmarks, it is recommended to perform a warm-up phase to ensure accurate performance measurements.

*Q. When my servers are running on different NVLink domains, some servers hang or have a lower performance. How to fix that?*

A. NVLink domain can be found with `nvidia-smi -q` in the `Fabric.ClusterUUID` field. Compare that field and not `Fabric.CliqueId`, which sits next to it in the same output: `CliqueId` identifies a clique within a domain and can be equal on nodes whose `ClusterUUID`s differ, so comparing it reports two separate domains as one and skips the settings below. A few UCX environment variables can be adjusted when your servers have different NVLink domains:

* `UCX_CUDA_IPC_ENABLE_MNNVL`: Set to `n`. This also can reduce UCX timeout error messages like `UCX  ERROR   cuMemImportFromShareableHandle failed: invalid resource handle`, although these errors don't necessarily cause your trtllm-serve to fail.

* `UCX_NET_DEVICES`: Check if this is set correctly, or unset this variable to allow UCX to use all possible devices.

* `UCX_RNDV_SCHEME`: Set to `get_zcopy` or `put_zcopy` on GB200 for better performance. The default value is `auto`.

*Q. My context and generation servers fail during executor initialization with `Assertion failed: status == NIXL_SUCCESS`. What is wrong?*

A. Look further up the log for these lines:

```
W ucx_utils.cpp  N NVIDIA GPU(s) were detected, but UCX CUDA support was not found! GPU memory is not supported.
E ucx_utils.cpp  VRAM memory is detected as host by UCX. UCX is likely not configured with CUDA/ROCm support. VRAM registration cannot proceed.
E nixl_agent.cpp registerMem: registration failed for the specified or all potential backends
```

This means UCX has no CUDA transport available, so the NIXL agent cannot register the KV cache in device memory. The usual cause is a `UCX_TLS` value that excludes the CUDA transports — for example `UCX_TLS=tcp`. Check it with `env | grep UCX` inside the container: some images set their own `UCX_TLS` and `UCX_NET_DEVICES` defaults from the entrypoint or profile, and those override anything passed through `srun --export`. Re-export the values inside the container command, after the profile has run, so they win:

```bash
export UCX_TLS=cuda_ipc,cuda_copy,sm,self,tcp
export UCX_NET_DEVICES=eth0
```

These values let UCX reach other nodes over TCP only. On InfiniBand or RoCE clusters, also add the RDMA transport to `UCX_TLS` (for example `rc`; `ucx_info -d` inside the container lists the transports the node offers) and the RDMA devices to `UCX_NET_DEVICES`, or inter-node KV transfers fall back to TCP.

Set `UCX_NET_DEVICES` to named devices rather than `all`. See the next entry for why.

`examples/disaggregated/slurm/cache_transceiver_test/` sweeps these variables and reports the transport UCX actually selected, which is the quickest way to find a working combination on a new cluster.

*Q. My servers fail during executor initialization with `Failed to create NIXL backend: UCX`. What is wrong?*

A. Look for a UCX bind error just above it:

```
E sock.c        bind(fd=N addr=fdcd:...:ee4%0:0) failed: Cannot assign requested address
E ucp_worker.c  uct_iface_open(tcp/<iface>) failed: Input/output error
RuntimeError: Failed to create NIXL backend: UCX
```

UCX could not open one of the interfaces it was told to use, and creating the UCX worker failed. NIXL treats that as fatal, so the worker dies. The same bind error is often present and harmless in aggregated serving logs, where nothing depends on that UCX worker.

The usual cause is `UCX_NET_DEVICES=all`, or leaving it unset so UCX defaults to all devices. A node can expose interfaces that are not usable from inside the container — for example virtual-function or bridge interfaces carrying only an IPv6 link-local address, which cannot be bound. List them with `ip -o addr` or `ls /sys/class/net` inside the container and set `UCX_NET_DEVICES` to the bindable interfaces you need (commonly `eth0`). On InfiniBand or RoCE nodes, also list the RDMA devices (for example `mlx5_0:1`): `UCX_NET_DEVICES` filters every transport, the RDMA ones included.

Note this is the opposite of the advice for the different-NVLink-domain case above, which suggests unsetting `UCX_NET_DEVICES`. Prefer a named interface, and only widen the selection if a transfer needs a device that is excluded.

Do not try to fix this by dropping `tcp` from `UCX_TLS`, even when the context and generation servers are on the same node and the KV transfer itself only needs `cuda_ipc`. The NIXL agent handshake requires a network transport, so a CUDA-only value such as `cuda_ipc,cuda_copy,sm,self` fails the same way.

*Q. My servers fail during executor initialization with `Assertion failed: status == NIXL_SUCCESS` and NIXL reports that the UCX backend does not exist. What is wrong?*

A. This assertion fires on the result of `getPluginParams`, before any backend is created, so by default it prints no reason. Re-run with `NIXL_LOG_LEVEL=DEBUG` to see why the plugin did not load:

```
nixl_plugin_manager.cpp Failed to load plugin from <path>/libplugin_UCX.so:
                        /usr/local/ucx/lib/libucp.so.0: file too short
nixl_plugin_manager.cpp Failed to load plugin 'UCX' from any directory
nixl_agent.cpp          getPluginParams: backend 'UCX' not found
```

Here the container's UCX shared libraries were unreadable — in one case truncated to zero bytes on a single node, while the same image was intact elsewhere — so `dlopen` of the NIXL UCX plugin failed. Without the debug log this is indistinguishable from a NIXL build that has no UCX support at all.

Check the libraries before concluding the backend is missing:

```bash
ls -lL /usr/local/ucx/lib/libucp.so.0
python3 -c "import importlib.util, pathlib; print(pathlib.Path(importlib.util.find_spec('tensorrt_llm').origin).parent / 'libs' / 'ucx')"
```

TensorRT-LLM ships its own complete UCX under `tensorrt_llm/libs/ucx`. If the system copy is damaged, prepend the bundled directory so the plugin resolves against a good copy. The command finds the package without importing it, because importing `tensorrt_llm` prints a version banner to stdout, which the command substitution would capture:

```bash
export LD_LIBRARY_PATH=$(python3 -c "import importlib.util, pathlib; print(pathlib.Path(importlib.util.find_spec('tensorrt_llm').origin).parent / 'libs' / 'ucx')"):$LD_LIBRARY_PATH
```

Because a node can be broken in isolation, a NIXL failure that appears on only one of several otherwise identical nodes is worth checking here first, before spending a full weight load on an environment change.


### Native NIXL agent recovery

Agent recovery is automatic for the Python transceiver with C++ NIXL over UCX,
bounce buffers disabled, and ownership enforcement disabled. Multi-rank recovery uses
the MPI executor containment path; other launchers retain their existing path.
It requires bindings that
expose `TransferStatus.release`; older bindings log
`NIXL agent recovery requires rebuilt request-release bindings` and retain the
legacy path. Released terminal peer errors other than `NIXL_ERR_REMOTE_DISCONNECT` remain request
scoped; an unretirable native handle fences the local agent and starts recovery.
When a released transfer fails with `NIXL_ERR_REMOTE_DISCONNECT`, the sender keeps
recovery peer-local: once active transfers to that peer drain, it defers the peer to
invalidate and reload its retained descriptor with capped exponential backoff
(`1 s` to `60 s`) and single-flight probing (at most one probe write in flight per
disconnected rank and per generation instance). With more than one sender thread
(`TRTLLM_KV_TRANSFER_NUM_THREADS` > 1), while a disconnected generation rank's probe
write is in flight, writes to that rank, or to another disconnected rank of the same
generation instance, that run on another sender thread fail at once with
`is probing after disconnect`; healthy sibling ranks continue unaffected. With one
sender thread, nothing is refused for probing, because writes run one at a time.

From a generation instance's second disconnect or post-disconnect reload failure
onward, the sender also holds further probes for disconnected ranks of that instance
for `9 × wait_s` (uncapped; up to `9 × kv_transfer_timeout_ms` after a probe that
times out, e.g. 9 minutes at the 60 s default). Disconnect counts, deferrals, and
active instance holds are preserved across local-agent rebuilds—the rebuild skips
replaying disconnected ranks until their backoff and hold pass—and clear once a probe
write succeeds or when every disconnected rank of the instance registers a new
descriptor. While a generation rank is unreachable over RDMA, each probe is a real KV
or AUX write that blocks one of the context rank's sender threads
(`TRTLLM_KV_TRANSFER_NUM_THREADS`, default 1) until it fails. With several such
generation instances, probes take about a tenth of a sender thread per instance once
their holds apply, and more right after the outage starts. Sends queued behind them,
including sends to healthy generation instances, fail once they pass
`kv_transfer_timeout_ms`. A probe that outlasts `kv_transfer_timeout_ms` also fences
and rebuilds the local agent, which fails the context rank's in-flight sends.

If replaying or loading a peer's metadata fails, healthy peers remain available. The
sender retains the failed descriptor and retries it on a later request (at most once
per second per peer outside disconnect backoff), without requiring the receiver to
send a new registration message. After three counted load failures for one peer, the
sender rebuilds its local agent and replays every eligible retained descriptor,
because a failed load can leave state that blocks later loads of the same peer on
that agent. For a disconnected rank, a failed reload counts toward that three-failure
threshold only if the rank has sent a message (`REGISTER_RANK_INFO` or `REQUEST_DATA`)
since its disconnect or its previous failed reload; unheard reload failures stay
peer-local under disconnect backoff without resetting the count, so the counted
failures need not be consecutive.

The fence closes new send and receive admission. Pending GEN admissions remain
queued and return speculative allocations while the agent recovers. New CTX
prefills also wait; the existing idle poll keeps admission state progressing. Existing
transfer outcome exchanges propagate failed request IDs and agent availability
across the ranks sharing a request. Failure cancellation uses the existing
session cancellation protocol; request resources remain held until every
participating rank reports physical retirement. Internal failures remain errors,
including when a user cancellation arrives during retirement.

An interrupted `IN_PROGRESS` handle is not retired by destroying its agent.
Recovery polls it to a terminal native result before teardown. If the configured
KV transfer timeout expires, the existing retirement fatal handler retains the
unresolved memory roots and terminates the executor. Multi-rank MPI recovery requires
an MPI executor communicator with `MPI_THREAD_MULTIPLE`; startup validates this
on every rank and warns that MPI/launcher termination can affect other executors
sharing the job.

The recovery loop checks the deadline between teardown, construction and memory
registration stages and does not publish a replacement that completed late.
These checks do not interrupt a blocked native call; there is no additional
watchdog thread.

Scheduler admission failure consensus is batched every 64 scheduling passes for
model-parallel replicas, adding at most 63 passes after local stall detection.
Rank-local attention-DP requests do not add a TP vote. Requests whose transfers
still hold memory remain visible to the scheduler's capacity-stall hold probe.
Each stall window selects one newest eligible KV holder (or one newest pending
context if none holds KV), including starved contexts. After three agreed
failure rounds without a successful model forward on a real request, the executor escalates
through its existing event-loop failure containment instead of rejecting new
requests indefinitely. A successful real-request forward resets that round count;
rejected candidates, empty batches, padding dummies and warmup do not.
