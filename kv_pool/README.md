<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# kv_pool: one global KV pool, one copy per block

**Status:** prototype.

`kv_pool` is a self-contained KV block pool for disaggregated serving. Every KV block exists once in the deployment:
in the GPU KV memory of some rank or in the host memory of some node. A request in flight uses that one copy in
place, so the GPU KV memory counts as cache capacity instead of holding second copies.

It is an alternative to a write-through KV store, where every full block on a GPU is also kept in the host pool. It
does not import `tensorrt_llm`, and it can be tested without a model.

## Principles

Performance is the first priority. In order:

1. **One copy per block.**
2. **Nothing in the pool blocks the engine.** Every call that moves bytes is asynchronous.
3. **Decode comes first.** A slower arrival of the prefix costs time to first token; a disturbed gen GPU costs
   speed between tokens, which is worse.
4. **Every path is a setting.** Which link a flow uses, and which GPUs send, can be changed without code.

## Why

With a write-through store, every full block on a GPU is also in the host pool, and nothing removes a pool block
because a GPU holds it, so the GPU KV memory adds no cache capacity. With one copy per block, the capacity is host
memory plus GPU KV memory, before free-space margins.

## Scope

- **Benchmark-oriented.** There is no fault tolerance: a lost process is a restarted run, a lost block is a cache
  miss.
- **GPU and host memory only.** No SSD tier.
- **Straight to one copy.** No intermediate version with a static scratch area or with copies of in-flight KV.
- **The gen publishes generated-token KV.**
- **The user starts nothing:** the pool is a few settings in the TensorRT-LLM yaml (host memory per server, and the
  path of the file where the one master publishes its address), and TensorRT-LLM starts the master itself.

## Layout

| Path | What it holds |
|---|---|
| [client/](client/README.md) | The API a ctx or gen rank calls; the only part the engine sees |
| [master/](master/README.md) | The one process that knows where every block is and decides every move |
| [arena/](arena/README.md) | Memory: the host arena of a node, the GPU arena a rank lends, slot allocation |
| [mover/](mover/README.md) | Moving block bytes between two slots, by the fastest path for that pair |
| [policy/](policy/README.md) | Placement, demotion and eviction rules |
| [rank/](rank/) | What a rank keeps, lets go, lends and parks |
| [tests/](tests/README.md) | Tests that run without a model |
