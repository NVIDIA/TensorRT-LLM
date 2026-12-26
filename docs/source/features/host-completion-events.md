<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Host Waits on GPU Work

Some threads of the PyTorch backend wait on the host for GPU work to finish.
The executor waits for a step's sampled tokens, and helper threads wait for a
copy or a connector's save. The executor also checks short ordering fences. A
default CUDA event makes `Event.synchronize()` spin its CPU thread until the work
completes, and `Stream.synchronize()` spins the same way. A blocking event
(`cudaEventBlockingSync`) puts the thread to sleep in the driver instead, so
the CPU core is free while the GPU works.

Only the host wait changes. Recording, `query()`, `Stream.wait_event()` and
event timing behave the same, and the GPU runs the same work.

## Kinds of wait

Each host wait that this setting covers (see Scope below) is created with the
kind of wait it serves:

| Kind | What the host waits for | Examples |
|---|---|---|
| `result` | A step's results on the host. The wait usually spans the forward pass. | Sampled tokens copied to the host. |
| `background` | Work handed to a helper thread, off the executor loop. | A KV-cache connector's save or load handoff; the sampler's asynchronous copy worker. |
| `fence` | A short ordering fence that has usually completed by the time it is checked. | The input-copy fence; a timing event read after the step. |

## `TLLM_HOST_COMPLETION_EVENTS`

The value selects which kinds of wait sleep. Each process reads it once, so set
it in every rank's environment through the launcher. A process keeps the value it
reads first. A later LLM instance's `env_overrides` does not change it, so start
one job per mode to compare them.

| Value | Which waits sleep |
|---|---|
| `auto` (default) | `result` and `background` waits. `fence` waits spin, because a driver wake can take longer than a short spin. The executor's `result` waits also spin where its thread runs on cores of its own (see below). |
| `0` | None of the waits this setting covers. Their events are CUDA's default events, and their stream waits call `Stream.synchronize()`, as without this feature. |

`0` turns the feature off, and the default is `auto`. Any other value raises a
`ValueError` that names the accepted values. Each rank checks the value when it
creates its executor, before the executor's communicator runs its first
collective. So a bad value set on every rank stops them all at the same point. A
rank that alone has a bad value stops there too. Its peers then wait in their
next collective until the job is stopped, as with any other error on one rank
during setup.

### Executor threads on cores of their own

Under `auto`, the executor's `result` waits spin where its thread runs on cores
of its own: no other thread of the process may run on the executor thread's
CPUs or on their SMT siblings. A sleeping wait there would free no CPU time for
the process, and spinning keeps the driver's wake out of each step. Each thread
chooses when it waits: `result` events are created blocking, the executor
thread spins on them, and any other thread that waits on one, such as an encoder
launch thread, sleeps.

The executor thread records whether it runs on cores of its own each time it
enters its loop, after the model's hooks have run. Whoever pinned it does not
matter: a pin that `TRTLLM_EXECUTOR_THREAD_PIN_CORES` or a model's
`RuntimeHooks.executor_thread_pin_cores` asks for, or one that the model's own
hooks make before the loop. The record is that thread's alone, so each engine in
a process records its own executor thread. The check runs once per loop entry
and costs nothing per step. It reads this process's threads only, and only
once, so it cannot see a thread created after loop entry.

## Scope

The setting covers the host waits that the PyTorch backend creates through
`tensorrt_llm/_torch/host_completion.py`. They cover the executor loop and the
parts it runs: the sampler, guided decoding, CUDA graphs, encoders, the KV cache
and its connectors. Other host waits do not change with the setting:

- Some already sleep in every mode: adaptive EPLB's copy-timing events, the
  fabric writer's KV copies, and the NIXL bounce scatter's waits, which
  `TRTLLM_NIXL_BOUNCE_SCATTER_BLOCKING_SYNC` sets.
- The others spin in every mode, such as host waits in model code and waits at
  setup and shutdown.

## Trade-off

A sleeping thread wakes a little later than a spinning one when the GPU work
completes. So a wait that sleeps can add a little latency to each step, in
exchange for the CPU time it saves. `auto` keeps the shortest waits (`fence`)
spinning for this reason. To compare the two on a deployment, run once with `0`
and once with `auto`. Then compare the CPU time with the time per output token.

The `enable_low_latency_host_dispatch` option is separate. It spins a CPU core
in CUDA's host-task dispatch, so that host functions start sooner. It does not
change the waits this setting covers. The guided decoder waits for those host
functions in a `result` wait, which sleeps under `auto`. To keep that wait
spinning too, set `TLLM_HOST_COMPLETION_EVENTS=0`.
