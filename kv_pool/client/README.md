<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# client

The API that a ctx or gen rank calls. It is the only part of the pool the engine sees.

## Responsibility

- `attach`, `lookup`, `acquire`, `reserve`, `publish`, `release` (see `api.py`).
- One message to the master per call, carrying all blocks of the request.
- A lease object per request and rank, with the slots and the count of blocks that have arrived.
- The mover thread of this rank (see [../mover/README.md](../mover/README.md)).

## Rules

- No call blocks the engine's main loop, except `reserve` when the GPU is full.
- The client never decides placement. It carries out what the master answers.
- No import from `tensorrt_llm`.

## First steps

1. The lease and the call signatures, against a master that runs in the same process.
2. The same over a socket.
