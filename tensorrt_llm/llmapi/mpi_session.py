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
"""Compatibility shim for ``tensorrt_llm.llmapi.mpi_session``.

Will be removed in the future; import from ``tensorrt_llm.executor.mpi_session``.

DO NOT ADD ANYTHING TO THIS FILE.
"""

import warnings

from tensorrt_llm.executor.mpi_session import (
    MpiCommSession,
    MPINodeState,
    MpiPoolSession,
    MpiSession,
    RemoteMpiCommSessionClient,
    RemoteMpiCommSessionServer,
    RemoteTask,
    RemoteWorkerDeath,
    external_mpi_comm_available,
    find_free_ipc_addr,
    find_free_port,
    get_mpi_world_size,
    need_spawn_mpi_workers,
    set_mpi_session_cpp,
    split_mpi_env,
    validate_session_world_size,
)

warnings.warn(
    "tensorrt_llm.llmapi.mpi_session has moved to "
    "tensorrt_llm.executor.mpi_session and will be removed in the future.",
    FutureWarning,
    stacklevel=2,
)

__all__ = [
    "MPINodeState",
    "external_mpi_comm_available",
    "need_spawn_mpi_workers",
    "set_mpi_session_cpp",
    "validate_session_world_size",
    "MpiSession",
    "MpiPoolSession",
    "MpiCommSession",
    "RemoteTask",
    "RemoteWorkerDeath",
    "RemoteMpiCommSessionClient",
    "RemoteMpiCommSessionServer",
    "find_free_port",
    "find_free_ipc_addr",
    "get_mpi_world_size",
    "split_mpi_env",
]
