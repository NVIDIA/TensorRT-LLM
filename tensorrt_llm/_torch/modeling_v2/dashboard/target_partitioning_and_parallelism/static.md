<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Target Partitioning & Parallelism Statistics

Ranked by $\text{Score} = \frac{\text{Models}}{13} + \frac{\text{Targets}}{49}$.

| Rank | Optimization | Model Coverage | Target Coverage | Score | Details |
|---:|---|---|---|---:|---|
| 1 | Specialized ModelCore partitioning | 10/13 (76.9%) | 41/49 (83.7%) | 1.606 | [specialized_modelcore_partitioning.md](specialized_modelcore_partitioning.md) |
| 2 | Level-2 step dispatch (`PrefillTarget` / `DecodeTarget`) | 11/13 (84.6%) | 36/49 (73.5%) | 1.581 | [level2_step_dispatch.md](level2_step_dispatch.md) |
| 3 | `default` adaptive ModelCore | 5/13 (38.5%) | 8/49 (16.3%) | 0.548 | [default_adaptive_modelcore.md](default_adaptive_modelcore.md) |
| 4 | Helix Context Parallelism | 2/13 (15.4%) | 6/49 (12.2%) | 0.276 | [helix_context_parallelism.md](helix_context_parallelism.md) |
| 5 | Pure IPC collectives without `torch.distributed` | 1/13 (7.7%) | 2/49 (4.1%) | 0.118 | [pure_ipc_collectives.md](pure_ipc_collectives.md) |
| 6 | DWDP (context-server expert prefetch) | 1/13 (7.7%) | 1/49 (2.0%) | 0.097 | [dwdp.md](dwdp.md) |
| 7 | Peer-memory one-sided exchange (`EngramAdpExchange`) | 1/13 (7.7%) | 1/49 (2.0%) | 0.097 | [peer_memory_exchange.md](peer_memory_exchange.md) |
