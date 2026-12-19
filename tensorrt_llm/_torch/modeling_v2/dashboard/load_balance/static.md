<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Load Balance Statistics

Ranked by $\text{Score} = \frac{\text{Models}}{13} + \frac{\text{Targets}}{49}$.

| Rank | Optimization | Model Coverage | Target Coverage | Score | Details |
|---:|---|---|---|---:|---|
| 1 | DP LoadBalance (`kv_balanced_admission_planner`) | 2/13 (15.4%) | 8/49 (16.3%) | 0.317 | [dp_load_balance.md](dp_load_balance.md) |
| 2 | EP LoadBalance (Static / Online EPLB) | 2/13 (15.4%) | 2/49 (4.1%) | 0.195 | [ep_load_balance.md](ep_load_balance.md) |
