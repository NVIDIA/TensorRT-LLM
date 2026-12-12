# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Shared moduleperf runner primitives."""

from .aggregate import aggregate_per_rank_iterations, per_iteration_rank_max
from .mpi import MpiLayout, mpi_allgather, mpi_rank, mpi_world_size
from .timing import time_callable
from .worker import PlanEntry, execute_plan, run_candidate, timing_config_from_case

__all__ = [
    "MpiLayout",
    "PlanEntry",
    "aggregate_per_rank_iterations",
    "execute_plan",
    "mpi_allgather",
    "mpi_rank",
    "mpi_world_size",
    "per_iteration_rank_max",
    "run_candidate",
    "time_callable",
    "timing_config_from_case",
]
