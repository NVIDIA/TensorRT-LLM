<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Host Waits on GPU Work

Some threads of the PyTorch backend wait on the host for GPU work to finish:
the executor waits for a step's sampled tokens, helper threads wait for a copy
or a connector's save, and the executor checks short ordering fences. A default
CUDA event makes `Event.synchronize()` spin its CPU thread until the work
completes, and `Stream.synchronize()` spins the same way. A blocking event
(`cudaEventBlockingSync`) puts the thread to sleep in the driver instead, so
the CPU core is free while the GPU works.

Only the host wait changes. Recording, `query()`, `Stream.wait_event()` and
event timing behave the same, and the GPU runs the same work.

## Kinds of wait

Each event that a host thread waits on is created with the kind of wait it
serves:

| Kind | What the host waits for | Examples |
|---|---|---|
| `result` | A step's results on the host. The wait usually spans the forward pass. | Sampled tokens copied to the host. |
| `background` | Work handed to a helper thread, off the executor loop. | A KV-cache connector's save or load handoff; the sampler's asynchronous copy worker. |
| `fence` | A short ordering fence that has usually completed by the time it is checked. | The input-copy fence; a timing event read after the step. |

## `TLLM_HOST_COMPLETION_EVENTS`

The value selects which kinds of wait sleep. Each process reads it once, so set
it in every rank's environment through the launcher.

| Value | Which waits sleep |
|---|---|
| `auto` (default) | `result` and `background` waits. `fence` waits spin, because a driver wake can take longer than a short spin. The executor's `result` waits also spin where its thread runs on cores of its own (`TRTLLM_EXECUTOR_THREAD_PIN_CORES`, or a model's pin). No other thread may use those cores, so a sleeping wait there frees no CPU time. |
| `default` | None. Every event is CUDA's default event, and stream waits call `Stream.synchronize()`, as without this feature. |

`default` turns the feature off. It is named after CUDA's default event; the
default setting is `auto`. Any other value raises a `ValueError` that names the
accepted values. Each rank checks the value when it sets up its communicator,
before that communicator's first collective, so a bad value set on every rank
stops them all at the same point. A rank that alone has a bad value stops there
too, and its peers wait in their next collective until the job is stopped, as
with any other error on one rank during setup.

## Trade-off

A sleeping thread wakes a little later than a spinning one when the GPU work
completes, so a wait that sleeps can add a little latency to each step in
exchange for the CPU time it saves. `auto` keeps the shortest waits (`fence`)
spinning for this reason. To compare the two on a deployment, run once with
`default` and once with `auto`, and compare the CPU time with the time per
output token.
