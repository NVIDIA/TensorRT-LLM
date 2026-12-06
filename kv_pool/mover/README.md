<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# mover

Moves the bytes of a block from one slot to another, by the fastest path for that pair.

## Responsibility

- One implementation per pair: `nixl.py` moves block bytes between ranks over the engine's transfer agent (NIXL);
  `shm.py` is the reference mover over memory-mapped files that the tests use.
- Runs inside each rank, for that rank's GPU arena: pull a block in, push a block out.
- Batches: one request brings about 2,200 blocks; they move as a few large transfers, not block by block.
- Reports completion per block to the client, so the lease can count arrivals.
- Optional checksum per block for the debug mode.

## Rules

- A move never starts without the master's answer, and the master is told when it ends.
- The source slot is freed only after the destination holds the bytes.

## First steps

1. Same-node GPU to host and back, byte-exact.
2. Cross-node GPU to host through the bounce buffer.
3. Throughput per pair.
