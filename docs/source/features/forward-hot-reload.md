<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Forward Hot Reload (Experimental)

Forward hot reload allows an opted-in PyTorch executor to replace
`model_engine.model.model.forward` in place across all ranks at a coordinated,
drained safe point without restarting worker processes or reloading weights.

## Trust Model and Scope

Forward hot reload executes trusted Python source supplied by an authorized
host or experiment controller. It is **not** a sandbox and must not be exposed
to untrusted callers.

- Disabled by default; enabled only by host startup environment variables.
- Supports single-rank and multi-rank MPI PyTorch executors (TP / attention-DP).
- Refuses unsupported configurations at startup: pipeline parallelism (`pp_size != 1`),
  context parallelism (`cp_size != 1`), multi-rank Ray, LoRA, `torch.compile`,
  KV cache connector, separate draft engine, and KV managers with reserved guard pages.
- Failure after mutating model or graph state fences the worker group (`FAILED`,
  admission closed) with no implicit rollback; recovery requires restarting the worker group.

## Startup Configuration

All ranks must agree on the startup variables below (checked collectively during
executor startup; `GenerationExecutorProxy` / `GenerationExecutorRpcProxy`
propagate them through `llm_args.env_overrides`):

| Variable | Description |
|---|---|
| `TLLM_FORWARD_HOT_RELOAD_ADAPTER` | Set to `default` (built-in `DecoderAdapter`) or `module:factory`. Unset disables hot reload. |
| `TLLM_FORWARD_HOT_RELOAD_STATELESS` | Set to `1` only when the model has no forward-state owners (e.g., standard stateless models such as TinyLlama). |
| `TLLM_FORWARD_HOT_RELOAD_TIMEOUT_S` | Per-phase timeout in seconds (default `300`; drain and install each get `timeout_s`). |
| `TLLM_FORWARD_HOT_RELOAD_KEEP_PREFIX_CACHE` | Set to `1` to preserve reusable KV prefix pages across installs of candidates declaring top-level `FORWARD_HOT_RELOAD_KV_COMPATIBLE = True` on `KVCacheManagerV2` (guaranteeing cached prefix K/V values are interchangeable with baseline in both directions: after `install` and after `restore`). |

OpenEngine-server-only variable (not part of rank-agreed `STARTUP_ENV`):

| Variable | Description |
|---|---|
| `TLLM_EXPERIMENTAL_OPENENGINE_RELOAD_CONNECTION_DIR` | Optional absolute path for OpenEngine to publish a `0700`/`0600` local IPC `connection.json` (requires loopback host and an explicit adapter). |

## Adapter, State Ownership, and Candidate Contract

- **Forward-state owners**: components holding per-request state across steps
  implement `reset_forward_hot_reload_state()` (typically via
  `ResettableForwardState`, which supports arbitrary including non-hashable
  dataclass owners) and are discovered by walking the model core. Models with
  no owners require `TLLM_FORWARD_HOT_RELOAD_STATELESS=1`.
- **Candidate hooks**: a candidate file defines `forward(core, *args, **kwargs)`
  (signature-validated against the baseline before installation) and optional
  rank-local `prepare(core)` and `cleanup(core)` hooks. Neither top-level import
  nor `prepare`/`cleanup` may enter inference collectives; all-rank consensus
  (`pre_warmup`) runs after local `prepare`/`reset` and before collective
  `warmup_and_capture`.
- **Lifecycle**:
  `drain -> prepare/validate -> rank consensus -> retire graphs -> cleanup -> bind -> prepare -> reset -> pre_warmup consensus -> warmup/capture -> captured-reset -> ready/published/acked -> resume admission`.
- **Shutdown**: normal executor teardown closes the reload runtime before
  releasing CUDA graphs and resource managers; failed installs retain potentially
  live resources until process termination.

## Examples and Verification

See `examples/forward_hot_reload/README.md` for CLI usage (`client.py`,
`pd_client.py`) and end-to-end GPU verification:

```bash
TLLM_FORWARD_HOT_RELOAD_ADAPTER=default TLLM_FORWARD_HOT_RELOAD_STATELESS=1 \
  python examples/forward_hot_reload/gpu_check.py \
  --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --tp 2
```
