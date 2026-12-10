<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# tests

Tests that run without a model.

| File | Stage |
|---|---|
| `test_master.py` | The master under random call sequences, with real bytes and table checks |
| `test_pool_threads.py` | Over sockets: master server, one client per rank, mover threads, concurrent users |
| `test_keys.py`, `test_keep.py` | The keys of a chain; what a rank keeps, lets go, lends and parks |
| `test_mirror.py` | The master for ranks whose page manager picks the slots: homes, leases, pushes, park orders |
| `test_pool_moves.py` | Random runs of 8 stand-in ranks with real contents: reads, pushes, parks, drops, injected faults |
| `test_one_pool.py` | One pool, step by step: parking, reading parked blocks, dropping the oldest, no room |
| `test_launch.py` | A real master process: who starts it, and a park order over sockets |
| `engine/adapter_park_sim.py` | The engine's adapter and its threads against a real master, with stand-ins for torch, the page manager and the transfer agent; no GPU |
| `engine/park_probe.py` | One GPU: a parked keeper on the real page manager, the copy into it and inside the GPU |

All but `engine/park_probe.py` run as `python -m kv_pool.tests.<name>` and need numpy. The other probes under `engine/`
(`keeper_probe.py`, `mover_probe.py`, `pool_mover_probe.py`) need GPUs and, for the movers, two nodes.
