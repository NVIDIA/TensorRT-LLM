<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# master

The one process that knows where every block is and decides every move.

## State

| Table | Per entry |
|---|---|
| Blocks | key, parent key, copies (arena and slot each), pins per rank, last use |
| Slots, per arena | free, reserved by a lease, or holding a block |
| Leases | rank, pinned blocks, reserved slots |
| Moves in flight | block, source, destination |

About 7 million blocks in a 920-user deployment with NVFP4 KV.

## Responsibility

- Answer `lookup` with the length of the leading run of present blocks.
- For `acquire`: choose pin in place, move or copy for each block, choose the slots, and record the moves.
- For `reserve`: hand out free slots, and start demotion when a GPU arena is below its mark.
- For `publish` and `release`: update copies and pins, and free second copies.
- Run the placement policy (see [../policy/README.md](../policy/README.md)).
- Keep the pool's invariants at every step: a block nobody pins has exactly one copy; a pinned block has one copy on
  each GPU that pins it; a pinned copy never moves and is never dropped; a slot holds at most one block; presence is
  prefix-closed (block `i` of a chain is never kept after block `i-1` is dropped).

## Rules

- One thread owns the tables. Calls are handled one at a time, each as a batch.
- It never touches block bytes.

## Code

- `core.py`: the tables and the calls. One thread owns a `Master`; it returns transfer tasks and is told when
  they are done.
- Tested by `../tests/test_master.py`.
- Next: the process around it (one message per call and request, tasks sent to the ranks).
