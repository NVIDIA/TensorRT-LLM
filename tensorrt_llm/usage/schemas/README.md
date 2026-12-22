# TRT-LLM Telemetry Schema Reference

Schema version: **0.8** | Client ID: `616561816355034` | Protocol: GXT Event Protocol v1.6

## Overview

TRT-LLM collects anonymous, session-level deployment telemetry to understand
how the library is used in production (GPU types, parallelism configs, model
architectures). No PII, model weights, prompts, outputs, model paths, tokenizer
paths, or raw free-form configuration strings are collected. The only state kept
across sessions is a local count of consecutive failed starts of the same launch;
see [Startup state](#startup-state).

**Opt-out** (any one of these disables telemetry):
- `TRTLLM_NO_USAGE_STATS=1`
- `TELEMETRY_DISABLED=true`
- `DO_NOT_TRACK=1`
- Create file `~/.config/trtllm/do_not_track`
- `TelemetryConfig(disabled=True)` in code

**Auto-disabled** in CI/test environments (detects `CI`, `GITHUB_ACTIONS`,
`JENKINS_URL`, `GITLAB_CI`, `PYTEST_CURRENT_TEST`, etc.). Override with
`TRTLLM_USAGE_FORCE_ENABLED=1` for staging deployments.

## GXT Envelope

Every payload is wrapped in a GXT v1.6 envelope. Dashboard builders will see
these top-level fields in Kibana alongside the event parameters.

| Field | Type | Description |
|-------|------|-------------|
| `clientId` | string | Always `"616561816355034"`. Identifies TRT-LLM in the GXT system. |
| `clientType` | string | Always `"Native"`. |
| `clientVer` | string | TRT-LLM version, e.g. `"1.3.0rc9"`. |
| `eventProtocol` | string | Always `"1.6"`. |
| `eventSchemaVer` | string | Schema version, currently `"0.8"`. |
| `eventSysVer` | string | Always `"trtllm-telemetry/1.0"`. |
| `sessionId` | string | Unique hex UUID per telemetry session. Use this to correlate initial, heartbeat, and terminal events. |
| `sentTs` | string | ISO 8601 UTC timestamp of when the payload was sent. |

Privacy/identity fields (`osVersion`, `geoInfo`, `deviceGUID`, etc.) are
hardcoded to `"undefined"` — TRT-LLM is a server-side SDK with no browser or
login context.

## Events

### `trtllm_initial_report`

Normally sent after the first successful LLM initialization with system information
and serving configuration. If startup fails, it can instead be sent alongside the
exit report with as much information as is available (**partial context**).
These partial reports are marked with
`llmApiConfigMetaJson.report_context == "pre_initialization_exit"` and do not
indicate successful initialization.

For dashboards, the top-level event parameter `llmInstancesCreated >= 1`
confirms successful LLM initialization; partial reports have `llmInstancesCreated == 0`.
Do not count initial reports alone as successful deployments. Treat a missing
counter in older records as unknown, not zero.

#### System fields

| Field | Type | Description | Example |
|-------|------|-------------|---------|
| `trtllmVersion` | ShortString | TRT-LLM package version. | `"1.3.0rc9"` |
| `platform` | LongString | OS platform string. | `"Linux-5.15.0-88-generic-x86_64"` |
| `pythonVersion` | ShortString | Python version. | `"3.12.3"` |
| `cpuArchitecture` | ShortString | CPU architecture. | `"x86_64"`, `"aarch64"` |
| `cpuCount` | PositiveInt | Number of logical CPUs (from `os.cpu_count()`). | `128` |

#### GPU fields

| Field | Type | Description | Example |
|-------|------|-------------|---------|
| `gpuCount` | PositiveInt | Number of GPUs **visible to the process** (`torch.cuda.device_count()`). Reflects `CUDA_VISIBLE_DEVICES`, not total system GPUs. | `8` |
| `gpuName` | LongString | Name of GPU 0. | `"NVIDIA H100 80GB HBM3"` |
| `gpuMemoryMB` | PositiveInt | Total memory of GPU 0 in MB. | `81559` |
| `cudaVersion` | ShortString | CUDA toolkit version. | `"12.4"` |

#### Parallelism fields

In partial reports, `0` for `tensorParallelSize`, `pipelineParallelSize`, or
`contextParallelSize` means unknown (not captured), not a real parallelism degree;
exclude these sentinel values from parallelism averages and distributions.

| Field | Type | Description | Example |
|-------|------|-------------|---------|
| `tensorParallelSize` | PositiveInt | Tensor parallelism degree. | `8` |
| `pipelineParallelSize` | PositiveInt | Pipeline parallelism degree. | `1` |
| `contextParallelSize` | PositiveInt | Context parallelism degree. | `1` |
| `moeExpertParallelSize` | PositiveInt | MoE expert parallelism. **`0` = auto/unset** (runtime decides). Positive value = explicitly configured. | `0`, `8` |
| `moeTensorParallelSize` | PositiveInt | MoE tensor parallelism. **`0` = auto/unset** (runtime decides). Positive value = explicitly configured. | `0`, `2` |

#### Model & config fields

| Field | Type | Description | Example |
|-------|------|-------------|---------|
| `architectureClassName` | LongString | Public model architecture identifier when it appears in the checked-in allowlist; otherwise empty. The identifier may come from a public model checkpoint or a documented TensorRT-LLM runtime architecture. | `"LlamaForCausalLM"`, `"Qwen3ForTextEmbedding"`, `""` |
| `architectureClassHash` | LongString | Pseudonymous, deterministic SHA-256 grouping key for a non-empty architecture outside the public allowlist; otherwise empty. | `"sha256:76873a...ccd04"`, `""` |
| `backend` | ShortString | Execution backend. | `"pytorch"` |
| `dtype` | ShortString | Model data type. | `"float16"`, `"bfloat16"`, `"auto"` |
| `quantizationAlgo` | ShortString | Quantization algorithm. Empty string if none. | `""`, `"fp8"`, `"w4a16_awq"` |
| `kvCacheDtype` | ShortString | KV cache data type. Empty string if default. | `""`, `"fp8"`, `"auto"` |

#### Serving context fields

| Field | Type | Description | Example |
|-------|------|-------------|---------|
| `ingressPoint` | ShortString | How TRT-LLM was invoked. See [Ingress point values](#ingress-point-values). | `"cli_serve"` |
| `featuresJson` | string | Legacy JSON-serialized summary of feature flags. See [featuresJson keys](#featuresjson-keys). | `'{"lora":false,...}'` |
| `llmApiConfigJson` | string | JSON-serialized sanitized, type-driven effective LLM API configuration. See [LLM API config capture](#llm-api-config-capture). | `'{"tensor_parallel_size":2,...}'` |
| `llmApiConfigMetaJson` | string | JSON-serialized metadata for LLM API configuration capture. | `'{"capture_succeeded":true,...}'` |
| `disaggRole` | ShortString | Disaggregated serving role. Empty if not disaggregated. | `""`, `"context"`, `"generation"`, `"coordinator"`, `"server_coordinator"`, `"ctx0"`, `"gen0"` |
| `deploymentId` | ShortString | Shared disaggregated deployment UUID, normalized to lowercase hex. Empty if unset or invalid. | `""`, `"7cd46f928e324879b82a7cabd3c0ecde"` |

##### Architecture privacy policy

`architectureClassName` and `architectureClassHash` are mutually exclusive.
Plaintext is reported only for an exact match in
`tensorrt_llm/usage/architecture_allowlist.py`. Other valid names are omitted and
represented by `sha256:` plus SHA-256 of
`"trtllm-architecture-class-v1\0<UTF-8 name>"`, allowing repeated unknown names to
be grouped without transmitting them.

This hash provides pseudonymization, not confidentiality. Architecture names are
often predictable, and the domain separator is public, so a telemetry recipient
can hash candidate names offline and identify a match. The fixed domain also
makes the same unknown architecture globally correlatable across deployments.
The intended guarantee is only that the raw name is not transmitted while stable
grouping remains possible; the hash must not be treated as anonymous or secret.

Extraction uses the first `architectures` value from the pretrained
configuration. Encode-only models use the effective runtime configuration after
model overrides are applied, falling back to the checkpoint configuration if
the runtime metadata is unavailable. Generation models use the checkpoint
configuration; architecture overrides applied in their worker process are not
currently reflected in telemetry. If the list is absent or empty, the config
class name is used. An invalid or empty first entry leaves both fields empty.
The conservative allowlist is maintained manually. An identifier may be
included when it is publicly documented by the upstream model provider or in
TensorRT-LLM's supported-models table; custom names remain excluded until
reviewed.

#### Aggregate LLM lifecycle counters

These process-local snapshots are present on the initial report, every
heartbeat, and the terminal report. Cumulative counters saturate at uint32 max;
`activeLlmInstances` is a gauge.

| Field | Type | Description |
|-------|------|-------------|
| `llmInitializationAttempts` | PositiveInt | Number of entries into `LLM.__init__`. |
| `llmInstancesCreated` | PositiveInt | Number of LLM objects initialized successfully. |
| `activeLlmInstances` | PositiveInt | Successfully initialized objects not yet shut down. |
| `maxConcurrentLlmInstances` | PositiveInt | Maximum active objects observed in the process session. |
| `llmInitializationFailures` | PositiveInt | Initialization attempts that raised a handled Python exception. |

#### Startup state fields

Present on the initial report and the terminal report; see
[Startup state](#startup-state).

| Field | Type | Description |
|-------|------|-------------|
| `priorStartupFailures` | PositiveInt | Consecutive failed starts of the same launch before this session, as a bucket lower bound: `0`, `1`, `2`, `3`, `10`, `30`, `100`, `300`, or `1000`. |
| `startupStateStatus` | enum | `persisted` if the local count was read, `new` if it was missing or corrupt, `unavailable` if it could not be read or written in time, or `""` if it was not consulted. |

A partial initial report carries the values of its failed start. Count
successful starts only from initial reports with `llmInstancesCreated >= 1`.

### `trtllm_heartbeat`

Sent periodically (default: every 600s) to track session duration until process
exit, a terminal report, or telemetry opt-out, with no heartbeat-count limit.

| Field | Type | Description | Example |
|-------|------|-------------|---------|
| `seq` | PositiveInt | Zero-based heartbeat sequence number, saturating at uint32 max. | `0`, `1`, `42` |
| `ingressPoint` | ShortString | Invocation boundary for the process session. | `"cli_serve"` |
| `disaggRole` | ShortString | Disaggregated role: `context`, `generation`, `coordinator`, `server_coordinator`, or compatible legacy values such as `ctx0`/`gen0`. | `"context"` |
| `deploymentId` | ShortString | Optional shared disaggregated deployment UUID. | `"7cd46f928e324879b82a7cabd3c0ecde"` |

Every heartbeat also contains the five aggregate LLM lifecycle counters above.

### `trtllm_exit_report`

Sent at most once when TRT-LLM or a surviving observer can classify the session
outcome. Missing terminal events remain unknown; they are not confirmed crashes.

| Field | Type | Description |
|-------|------|-------------|
| `exitCodeKnown` | boolean | Whether an authoritative process-style exit code is available. |
| `exitCode` | PositiveInt | Exit code, or `0` when unknown. |
| `signalNumber` | PositiveInt | Signal number, or `0` when not applicable or unknown. |
| `terminationKind` | enum | `clean`, `exception`, `signal`, `worker_failure`, `timeout`, or `unknown`. |
| `lifecyclePhase` | enum | Last known phase reached before termination: `cli_parsing`, `config_validation`, `model_initialization`, `serving`, or `unknown`. |
| `component` | enum | `llm`, `server`, `engine_worker`, `disagg_worker`, or `unknown`. |
| `reportingSource` | enum | `self`, `supervisor`, or `executor_proxy`. |
| `ingressPoint` | ShortString | Entry point copied onto the terminal event so terminal-only early failures remain attributable. |
| `disaggRole` | ShortString | Disaggregated role (`context`, `generation`, `coordinator`, `server_coordinator`, or compatible legacy `ctx0`/`gen0`), or empty when unavailable/not applicable. |
| `deploymentId` | ShortString | Optional shared disaggregated deployment UUID. |
| `errorCategory` | enum | Category of the startup failure that ended the session, or `""` if the session did not fail during startup. See [Error category values](#error-category-values). |
| `priorStartupFailures` | PositiveInt | See [Startup state fields](#startup-state-fields). |
| `startupStateStatus` | enum | See [Startup state fields](#startup-state-fields). |

Every terminal report also contains the five aggregate LLM lifecycle counters
above. Delivery is best-effort and waits no more than 0.5 seconds; the local
terminal lock permits at most one delivery attempt per process session.

When a surviving parent observes a subprocess return code such as `-9`, it is
normalized to shell-style `exitCode=137` with `signalNumber=9`.

Terminal fields are deliberately bounded and categorical. Exception messages,
stack traces, commands, paths, model identifiers, and configuration text are
not collected. `errorCategory` is computed locally from the exception; only the
category value is sent.

V1 signal coverage is boundary-specific. The generic CLI boundary observes
Ctrl+C/SIGINT, while Uvicorn serving and explicitly instrumented disaggregated
boundaries observe both SIGINT and SIGTERM. A default SIGTERM delivered to
another CLI, such as `trtllm-bench` or `trtllm-eval`, may terminate the process
before it can send a terminal report.

#### Error category values

`errorCategory` uses the categories of `tensorrt_llm/_errors.py`. TRT-LLM raise
sites declare them; other errors are classified by exception type, error code,
and a fixed list of message phrases.

| Value | Meaning | Examples |
|-------|---------|----------|
| `config_input` | The user's input or setup is wrong. | Invalid CLI option, config file, or key; model path not found; no Hugging Face token or license not accepted |
| `resource` | A required resource is missing or exhausted. | No usable GPU, fewer GPUs than ranks, GPU out of memory, port in use, disk full |
| `unsupported` | The product does not support the request. | Unregistered model architecture, GPU too old for the quantization format |
| `model_load` | The model files are broken or incompatible. | Missing or mismatched weights, corrupted checkpoint |
| `runtime_init` | Bringing up the runtime failed during startup. | Worker process exited during startup, MPI or NCCL initialization, kernel compilation |
| `other` | Not attributable to the categories above. | Errors without a declared category, including internal errors; unrecognized third-party errors; exceptions from user code |

The category is set only when the session ends during startup (before any LLM
instance was created and before serving) with an exception, or when an LLM API
process exits after a failed `LLM()`. It is `""` for clean exits, signals,
timeouts, failures after startup, and child failures observed by a supervisor,
because the child reports its own. Executor workers classify their own failure
and pass the result to the reporting process. VisualGen sessions do not set it;
a `trtllm-serve` VisualGen launch that fails before the command has determined
that it serves VisualGen, such as on a CLI usage error, is reported like an LLM
launch.

#### Startup state

The reporting process keeps a local count of consecutive failed starts of the
same launch, so that dashboards can recognize restart loops without any
identifier. Each report carries the count it found, as a bucket.

- **Launch**: a local hash of the TensorRT-LLM version, command line,
  `CUDA_VISIBLE_DEVICES`, `NVIDIA_VISIBLE_DEVICES`, launcher rank, and
  TensorRT-LLM process-role variables. Instances that differ in any of these keep
  separate counts, and an upgrade starts a new count; copies of the same launch on
  hosts that share the state directory share one count. None of these values is
  sent.
- **File**: `startup-<hash>.json` under `TRTLLM_USAGE_STATE_DIR`, else
  `$XDG_CACHE_HOME/tensorrt_llm/usage/`, else `~/.cache/tensorrt_llm/usage/`,
  holding only `{"v": 1, "streak": <count>, "last_failure": <unix seconds>}`.
  The directory is created with mode 0700 and the file with mode 0600; writes
  replace the file atomically. Files not updated for 30 days are removed when a
  new one is created.
- **Rules**: a failed start (an exception or worker failure during startup, or
  an LLM API exit after a failed `LLM()`) adds one; creating an LLM instance or
  reaching serving resets the count to 0; other outcomes, such as signals, leave
  it unchanged. A count whose last failure is more than 24 hours old is reported
  as 0. Successful CLI probes such as `--help` do not touch the file.
- **When**: only in the process that sends telemetry, after the opt-out
  decision, and at most once per process: on success in the background reporter,
  otherwise when the terminal report is built. Either way the file I/O runs on a
  helper thread, and the report waits for it at most 0.1 seconds (on the exit
  path, out of its 0.5-second bound); if it has not finished, the report is sent
  with `priorStartupFailures` `0` and `startupStateStatus` `unavailable`. It is
  never read or written when telemetry is disabled; after a late opt-out in the
  same process, no new read or write starts. VisualGen sessions do not consult
  it (`""`).
- **Limits**: starts killed without any report (for example by SIGKILL) are not
  counted. Restarts that lose the file, such as container restarts without a
  persistent home directory, report `new`; Kubernetes users can point
  `TRTLLM_USAGE_STATE_DIR` at an `emptyDir` volume. Processes that never create
  an LLM or reach serving, such as `disaggregated_mpi_worker` leaders, rely on
  the 24-hour expiry.

Records from clients before schema 0.8 have none of these fields. Treat them as
not collected, separate from `""`, `other`, and `0`.

## Type Reference

| Type | JSON type | Constraints |
|------|-----------|-------------|
| ShortString | string | 0–128 characters |
| LongString | string | 0–256 characters |
| PositiveInt | integer | 0–4,294,967,295 |

## Ingress Point Values

The `ingressPoint` field identifies which TRT-LLM entry point started the session.

| Value | Meaning |
|-------|---------|
| `"cli_serve"` | Started via `trtllm-serve` CLI |
| `"cli_bench"` | Started via `trtllm-bench` CLI |
| `"cli_eval"` | Started via evaluation CLI |
| `"llm_class"` | Started via `LLM()` Python API directly |
| `"disaggregated"` | Started as a disaggregated coordinator or fleet worker |
| `"unknown"` | Entry point not identified |

## `featuresJson` Keys

The `featuresJson` field is a JSON-serialized dict. All keys are always present
with safe defaults. This list may evolve as features are added.

TODO: Deduplicate `featuresJson` with `llmApiConfigJson` after derived-only
flags such as LoRA/speculative decoding have explicit safe config fields.

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `lora` | bool | `false` | LoRA adapter enabled (`enable_lora=True` or `lora_config` provided). |
| `speculative_decoding` | bool | `false` | Speculative decoding enabled (`speculative_config` is not None). Covers MTP, EAGLE, Medusa, etc. |
| `prefix_caching` | bool | `false` | KV cache block reuse / prefix caching enabled. |
| `cuda_graphs` | bool | `false` | CUDA graphs enabled for reduced launch overhead. |
| `chunked_context` | bool | `false` | Chunked prefill enabled (`enable_chunked_prefill=True`). |
| `data_parallel_size` | int | `1` | Data parallel degree. `1` = no data parallelism. Derived from `tp_size` when attention DP is enabled. |

## LLM API Config Capture

The `llmApiConfigJson` field is a JSON-serialized dict containing a type-driven
subset of the validated, effective LLM API configuration. Capture is
automatic for `bool`, `int`, finite `float`, `Literal`, `Enum`, supported unions,
and homogeneous sequences. Unsafe scalar `str`, `Any`, and `object` branches
require `TelemetryField.categorical(...)`; paths, mappings, callables, and
unsupported structures always fail closed. Use `telemetry=False` to exclude a
field.

Captured values must be safe primitives. Raw strings are excluded unless the
field is a `Literal[...]`/`Enum` or matches explicit `allowed_values`. Paths,
tokenizer locations, dicts, objects, callables, raw `Any` values, non-finite
floats (`nan`/`inf`), and unsafe or heterogeneous sequences are excluded.
Union branches are compiled and sanitized independently: explicit
`allowed_values` opt in only otherwise unsafe scalar branches and do not filter
safe numeric, boolean, `Literal`, or `Enum` branches in the same union.
Captured sequences are capped at a fixed length and any clipping is reported in
`llmApiConfigMetaJson`. Exclusion is fail-closed: the value is omitted instead
of being serialized, and `llmApiConfigMetaJson` reports whether any resolved field
was excluded as unsafe.

The table below gives common dashboard examples. The committed manifest is the
canonical list of `TorchLlmArgs` capturable paths, merged policies, and
categorical domains. `llmApiConfigMetaJson` identifies that manifest by digest.
The docs build renders the full table under **Developer Guide > Telemetry**.

| Key | Description |
|-----|-------------|
| `tensor_parallel_size` | Tensor parallelism degree from the effective LLM args. |
| `pipeline_parallel_size` | Pipeline parallelism degree from the effective LLM args. |
| `context_parallel_size` | Context parallelism degree from the effective LLM args. |
| `moe_expert_parallel_size` | MoE expert parallelism degree (None/unset when runtime decides). |
| `moe_tensor_parallel_size` | MoE tensor parallelism degree (None/unset when runtime decides). |
| `moe_cluster_parallel_size` | MoE cluster parallelism degree (None/unset when runtime decides). |
| `backend` | Execution backend. Captured as the `Literal["pytorch"]` value on the PyTorch args. |
| `dtype` | Model dtype, captured through an explicit allowlist. |
| `load_format` | Weight load format, captured as a low-cardinality enum/string value. |
| `kv_cache_config.dtype` | KV cache dtype, captured through an explicit allowlist. |
| `kv_cache_config.enable_block_reuse` | Whether KV cache block reuse/prefix caching is enabled. |
| `cuda_graph_config.batch_sizes` | CUDA graph batch sizes when configured. |
| `scheduler_config.capacity_scheduler_policy` | Scheduler capacity policy. |
| `scheduler_config.enable_prefix_aware_scheduling` | Whether scheduler admission and token budgeting use KV prefix-reuse estimates. |
| `torch_compile_config.enable_inductor` | Whether Torch Inductor compilation is enabled. |
| `moe_config.backend` | MoE backend selection (`AUTO`, `CUTLASS`, `TRTLLM`, ...), an annotation-derived categorical. |
| `speculative_config.decoding_type` | Speculative decoding mode discriminator (e.g. `User_Provided`); other arms expose their own numeric/boolean knobs under `speculative_config.*`. |
| `speculative_config.spec_dec_variant` | Integer version of the algorithm within its `decoding_type` family (e.g. DFlash `1` vs. `2`); group by `decoding_type` first. `null` means the draft checkpoint was not read yet, e.g. a startup failure before a Hugging Face drafter finished downloading. |
| `sparse_attention_config.algorithm` | Sparse attention algorithm discriminator; arm-specific knobs appear under `sparse_attention_config.*`. |
| `reasoning_parser` | Telemetry converts parser names to lowercase and reports only allowlisted names and `auto`. It reports `null` when no parser is set. For any other name, telemetry omits the field and sets `unsafe_excluded` to `true` in `llmApiConfigMetaJson`. Registering a parser does not add its name to the allowlist. |

`llmApiConfigMetaJson` describes the capture process itself. It includes
contract/version fields, schema and manifest digests, source args class, field
counts (`capturable_field_count`, `captured_field_count`, `excluded_field_count`), capture
success, unsafe-exclusion status, a `sequence_truncated` flag set when any captured
sequence was clipped to the length cap, and a `payload_truncated` flag set when the
total serialized config exceeded the size budget and fields were dropped. The metadata
is intended to make dashboards robust when the safe capture manifest changes
over time.

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `TRTLLM_NO_USAGE_STATS` | unset | Set to `1` to disable telemetry. |
| `TELEMETRY_DISABLED` | unset | Set to `true` to disable telemetry. |
| `DO_NOT_TRACK` | unset | Set to `1` to disable telemetry. |
| `TRTLLM_USAGE_STATS_SERVER` | `https://events.gfe.nvidia.com/v1.1/events/json` | Override the GXT endpoint URL. Use for staging. |
| `TRTLLM_USAGE_HEARTBEAT_INTERVAL` | `600` | Heartbeat interval in seconds. |
| `TRTLLM_USAGE_FORCE_ENABLED` | `0` | Set to `1` to force-enable telemetry in CI/test environments. |
| `TRTLLM_USAGE_STATE_DIR` | `~/.cache/tensorrt_llm/usage` | Directory of the local consecutive startup failure count. See [Startup state](#startup-state). |
| `TRTLLM_DISAGG_ROLE` | unset | Disaggregated serving role (`context`, `generation`, `coordinator`, `server_coordinator`, or compatible legacy values such as `ctx0`/`gen0`). |
| `TRTLLM_DISAGG_DEPLOYMENT_ID` | unset | Shared deployment UUID across disaggregated workers. Invalid values are reported as an empty ID. |

The disaggregated launcher generates a random deployment UUID and shares it
through the environment. Custom launchers can also supply a shared UUID via
`TRTLLM_DISAGG_DEPLOYMENT_ID`. Telemetry validates it with `uuid.UUID` and emits
32 lowercase hexadecimal characters, or an empty string if invalid. This checks
format, not who generated the UUID or whether it contains encoded identifying data.

## For Developers: Adding a New Field

Checklist for adding a telemetry field:

1. **`tensorrt_llm/usage/schema.py`** — Add field to `TrtllmInitialReport` (or `TrtllmHeartbeat`) Pydantic model with alias.
2. **`tensorrt_llm/usage/schemas/trtllm_usage_event_schema.json`** — Add to `properties` and `required` array.
3. **`tensorrt_llm/usage/usage_lib.py`** — Populate the field in `_background_reporter()` and add extraction logic in `_extract_trtllm_config()` or `_collect_gpu_info()` as appropriate.
4. **`tests/unittest/usage/test_schema.py`** — Update test fixtures and expected field sets.
5. **`tests/unittest/usage/test_collectors.py`** — Add extraction test.
6. **`tests/unittest/usage/test_e2e_capture.py`** — Update e2e payload assertions if needed.
7. **SMS schema upload** — Upload the updated JSON schema to the NvTelemetry Schema Management Service and toggle "on stage" / "on prod".
8. **Update this README** — Add the field to the appropriate table above.

Checklist for adding an LLM API config capture field inside `llmApiConfigJson`:

1. **Add the field with its natural type.** If it is categorical
   (`Literal`/`Enum`/`bool`) or numeric (`int`/`float`) — or a safe collection of
   those — it is captured automatically; no marker is needed.
2. **Bounded bare-string fields opt in via an allowlist.** If a free-form
   `str`/`Any` field should be captured, mark it
   `telemetry=TelemetryField.categorical(<allowed_values>)`, mirroring its real
   recognized domain. **Prefer tightening the type (e.g. `str` -> `Literal`) over
   an allowlist** when the API contract allows it; the allowlist is the fallback
   when the annotation cannot be narrowed without a breaking validation change.
3. **Type-safe but sensitive? Opt out with `telemetry=False`.** This honored
   exclusion sentinel keeps a categorical/numeric field out of capture.
4. **Do not capture unsafe data.** No model/tokenizer/file paths, prompts,
   outputs, secrets/tokens/URLs/hostnames, free-form user strings, raw
   dict/object payloads, or callables. Paths, mappings, callables, arbitrary
   non-scalars, heterogeneous sequences, and non-finite floats always fail
   closed. A `str`/`Any`/`object` scalar branch is emitted only when it exactly
   matches the field's finite `allowed_values`.
5. **`tests/unittest/usage/test_llmapi_config_capture.py`** — Add behavior
   coverage: assert the value is captured, and for a categorical bare-string
   field assert that an out-of-allowlist value is redacted (dropped) while an
   in-allowlist value is captured.
6. **Regenerate the manifest golden**:
   `python3 scripts/generate_llm_args_golden_manifest.py`
   Review the golden diff — **it is the privacy review.** A newly captured field
   requires sign-off from the GitHub telemetry/privacy CODEOWNER (`.github/CODEOWNERS`).
7. **`docs/source/developer-guide/telemetry.md` is generated** from the committed
   golden at docs-build time; do not hand-edit it.
8. **Update this README** — Add a common-key row above when the field is
   important enough for dashboard users to know by name.

### LLM API capture versions

The dashboard can read payloads from field policies v1 through v4 in the same
index. Field coverage can differ across versions. For example, v4 added
support for fields inside lists of configuration models.

Before aggregating `captured_field_count` or individual configuration values,
group payloads by `capture_version`, `field_policy_version`, and `args_class`
from `llmApiConfigMetaJson`. Older payloads may use `policy_version` for
`field_policy_version`. To compare field or allowlist coverage, also group by
`capture_manifest_digest` when available.

#### When to update versions in `llmapi_config.py`

- Increment `CAPTURE_VERSION` when the overall capture method changes.
  One example is a switch from explicit opt-in to automatic selection by type.
- Increment `FIELD_POLICY_VERSION` when the rules for selecting or sanitizing
  a class of fields change. For example, v3 changed how the collector
  sanitizes each branch of a union.
- Keep both versions unchanged when only the allowed values of an existing
  field change. Regenerate and review the golden manifest. The manifest
  digest reflects the updated allowlist.

### Conventions

- Use **camelCase** aliases for JSON wire format (Pydantic `alias=`).
- Use **snake_case** for Python field names.
- String fields: use `ShortString` (128 chars) or `LongString` (256 chars).
- Integer fields: use `PositiveInt` (0–4B). Use `0` for "auto/unset" semantics.
- All fields must be **required** in the JSON schema (no optional fields).
- Empty string `""` is the sentinel for "not applicable" string fields.
- The telemetry code is **fail-silent in two layers.** The LLM API config
  collector catches only the expected sanitizer/walk error family
  (`AttributeError`, `TypeError`, `ValueError`, `KeyError`) and emits an empty
  config plus `capture_succeeded=false`; unexpected exceptions are left to
  propagate so genuine collector bugs are not masked. They are then caught by
  the outer daemon-thread reporter guard in `usage_lib.py`, which keeps the
  reporting thread from ever taking down the host process.
- No PII. No model weights. No prompts. No outputs. No model/tokenizer paths.
