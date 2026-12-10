<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# policy

The rules the master applies when it has a choice. They are plain functions over the master's tables, so a replay
and the real master can run the same code.

## Decisions

| Decision | Starting rule |
|---|---|
| Which block leaves a GPU that is below its free mark | Least recently used, unpinned, last block of its chain first |
| Where it goes | A free host slot: another node first, the one with the most free slots (own node first is a setting) |
| What keeps host slots free | The oldest host blocks are parked in the spare room of GPUs (ctx GPUs by default) |
| Which block is dropped | None while a slot is free anywhere in the pool; then the oldest block at rest in the whole pool, a chain from its end |
| Free-slot marks per GPU | A setting |
