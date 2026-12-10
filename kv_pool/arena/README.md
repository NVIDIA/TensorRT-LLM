<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# arena

Memory that holds blocks, as arrays of fixed-size slots.

## Two kinds

| Arena | Allocated by | Slot count in a 920-user deployment, NVFP4 KV |
|---|---|---|
| GPU arena of a rank | The engine. The rank lends it at `attach`. | About 41,000 per ctx GPU, about 94,000 per gen GPU |
| Host arena of a node | The node agent | About 548,000 per ctx node (1,024 GiB) |

## Responsibility

- The node agent: allocate the host arena within the node's memory limit and its NUMA split, make it mappable by the
  ranks of the node and reachable for network transfers, register it with the master.
- The GPU side: describe the lent memory to the master (slot size, slot count, how a slot maps to addresses).
- Slot numbering. The master hands out slot numbers; the arena turns a number into addresses.

## Rules

- The pool never allocates GPU memory.
- A slot has one size per arena. One deployment uses one KV format.
