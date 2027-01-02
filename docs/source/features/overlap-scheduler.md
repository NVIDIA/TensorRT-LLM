<!--
SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->
# Overlap Scheduler

To maximize GPU utilization, the scheduler overlaps CPU tasks (e.g., checking sampling stop criteria, updating responses, scheduling the next batch) with GPU computation.

## How It Works

At step *n*, the system launches GPU computation for step *n+1* without waiting for CPU tasks (e.g., stop criteria checks) from step *n* to complete. This allows:

- CPU work (step *n*) and GPU computation (step *n+1*) to run concurrently.
- Better GPU occupancy by reducing idle time.

![Overlap Scheduler Pipeline](../media/overlap_scheduler_pipeline.png)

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

Single-rank deployments without a cache transceiver, KV connector, or attention DP use one exception on back-to-back prefills.
When a completed context-only previous batch can emit first tokens and the next batch schedules prefills, the executor retires it before the next forward.
This delivers first tokens earlier, at the cost of running that step's CPU post-processing ahead of the next forward instead of overlapping it.
Multi-rank, attention-DP, and disaggregated setups keep the overlapped order.

## Tradeoff

The optimization introduces one extra decoding step but significantly improves throughput.

## Usage

Enabled by default. To disable, set `disable_overlap_scheduler=True` in the configuration.

### Client I/O During GPU Waits

Set `enable_client_io_during_gpu_wait: true` to publish responses and parse new
requests while the executor waits on the GPU. Either operation can take one
extra iteration. This prototype requires the overlap scheduler and a pipeline
parallel size of 1. It defaults to off.

The executor publishes early first tokens before sampling and flushes pending
responses before a control action. A positive
`executor_runtime_config.rank0_io_gate_ms` replaces the intake wait but keeps
response staging active.

### Executor runtime options

Each option defaults to off. Omit `executor_runtime_config` to keep the
default behavior. The following example uses the MPI worker, attention data
parallelism (DP) and worker-side IPC postprocessing. Use the default
`TLLM_ENGINE_PROTO_MODE=off` for this example.

```yaml
tensor_parallel_size: 4
enable_attention_dp: true
num_postprocess_workers: 4
stream_interval: 20
executor_runtime_config:
  stagger_stream_interval: true
  stage_responses: true
  rank0_io_gate_ms: 12
  packed_postproc: true
```

- `stagger_stream_interval` offsets periodic streaming updates by request ID
  when `stream_interval` exceeds 1. It changes chunk boundaries and preserves
  the first-content and final emission rules.
- `stage_responses` publishes ordinary responses at the next GPU wait. This
  can add one iteration. It leaves request parsing unchanged. Early first
  tokens bypass staging. This option requires overlap and pipeline parallel
  size 1.
- `rank0_io_gate_ms` lets the rank-zero MPI worker defer authenticated intake
  and response delivery during forward and sampling launches. Set a limit
  from 1 to 30 milliseconds per window. Zero disables the gate. This option
  requires overlap and pipeline parallel size 1. The gate can delay delivery
  even after the executor publishes a first token.
- `packed_postproc` lets attention DP peers send eligible stream updates in
  batches to IPC postprocessing workers. It requires worker-side postprocessing
  with `num_postprocess_workers` above zero. The `auto` and `strict` protocol
  modes move postprocessing to the frontend and bypass this path.

The MPI intake gate and packed delivery do not apply to Ray, RPC or
single-process workers. Check time to first token and inter-token latency
before enabling these options for production traffic.

## References

- [NanoFlow: Towards Optimal Large Language Model Serving Throughput](https://arxiv.org/abs/2408.12757)
- https://lmsys.org/blog/2024-12-04-sglang-v0-4/#zero-overhead-batch-scheduler
