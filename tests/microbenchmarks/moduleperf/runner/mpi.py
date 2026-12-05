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

"""Single-node rank layout, launch helpers, and small collective wrappers.

The interface carries node counts explicitly so multi-node support can be added
without changing callers.  P0 intentionally implements only one node with a
world size of one through four.
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

_RANK_ENV_KEYS = (
    "OMPI_COMM_WORLD_RANK",
    "PMI_RANK",
    "SLURM_PROCID",
    "RANK",
)
_SIZE_ENV_KEYS = (
    "OMPI_COMM_WORLD_SIZE",
    "PMI_SIZE",
    "SLURM_NTASKS",
    "WORLD_SIZE",
)
_LOCAL_RANK_ENV_KEYS = (
    "OMPI_COMM_WORLD_LOCAL_RANK",
    "MPI_LOCALRANKID",
    "SLURM_LOCALID",
    "LOCAL_RANK",
)


@dataclass(frozen=True)
class MpiLayout:
    """Requested rank layout.

    ``nodes`` is part of the contract from day one, but P0 accepts only
    ``nodes == 1`` and ``world_size`` in the inclusive range 1..4.
    """

    world_size: int
    nodes: int = 1
    ranks_per_node: Optional[int] = None

    def validate(self) -> "MpiLayout":
        if self.nodes != 1:
            raise NotImplementedError("moduleperf P0 implements single-node execution only")
        if self.world_size < 1 or self.world_size > 4:
            raise ValueError("moduleperf P0 world_size must be in [1, 4]")
        ranks_per_node = self.ranks_per_node or self.world_size
        if ranks_per_node != self.world_size:
            raise ValueError("single-node layout requires ranks_per_node == world_size")
        return self


@dataclass(frozen=True)
class RankInfo:
    rank: int
    world_size: int
    local_rank: int
    source: str


def _read_int_env(env: Mapping[str, str], keys: Sequence[str]) -> tuple[Optional[int], str]:
    for key in keys:
        value = env.get(key)
        if value is None or value == "":
            continue
        try:
            return int(value), key
        except ValueError:
            raise ValueError(f"environment variable {key} must be an integer, got {value!r}")
    return None, ""


def detect_rank_info(env: Optional[Mapping[str, str]] = None) -> RankInfo:
    """Detect rank information from mpirun, SLURM, PMI, or torchrun environment."""
    source_env = dict(os.environ if env is None else env)
    rank, rank_key = _read_int_env(source_env, _RANK_ENV_KEYS)
    size, size_key = _read_int_env(source_env, _SIZE_ENV_KEYS)
    local_rank, _local_key = _read_int_env(source_env, _LOCAL_RANK_ENV_KEYS)
    if rank is None and size is None:
        return RankInfo(rank=0, world_size=1, local_rank=0, source="inprocess")
    if rank is None or size is None:
        raise ValueError("external launcher set only one of rank/world-size environment")
    if size <= 0 or rank < 0 or rank >= size:
        raise ValueError(f"invalid external rank layout rank={rank}, world_size={size}")
    if local_rank is None:
        local_rank = rank
    return RankInfo(
        rank=rank,
        world_size=size,
        local_rank=local_rank,
        source=f"{rank_key}/{size_key}",
    )


def external_launcher_active(env: Optional[Mapping[str, str]] = None) -> bool:
    """Return True when rank/size launcher variables are present."""
    info = detect_rank_info(env)
    return info.world_size > 1 or info.source != "inprocess"


def mpi_rank() -> int:
    """Current rank, or zero for an in-process single-rank run."""
    return detect_rank_info().rank


def mpi_world_size() -> int:
    """Current world size, or one for an in-process single-rank run."""
    return detect_rank_info().world_size


def local_mpi_rank() -> int:
    """Current node-local rank, or zero for an in-process single-rank run."""
    return detect_rank_info().local_rank


def initialize_device_from_local_rank(
    env: Optional[Mapping[str, str]] = None,
    *,
    torch_module: Optional[Any] = None,
    allow_cpu: bool = False,
) -> str:
    """Select the CUDA device owned by this node-local rank.

    The device index is never left as the ambiguous default ``cuda``: every
    launched rank validates local-rank oversubscription, calls
    ``torch.cuda.set_device()``, and receives a concrete ``cuda:<index>``
    string for context creation, environment probing, and timing.
    ``allow_cpu`` is a single-rank CPU-only validation fallback; multi-rank
    execution always requires visible CUDA devices so affinity cannot be wrong.
    """
    info = detect_rank_info(env)
    if info.local_rank < 0:
        raise RuntimeError(f"local rank must be >= 0, got {info.local_rank}")
    torch = torch_module
    if torch is None:
        try:
            import torch as imported_torch
        except ImportError as exc:
            if allow_cpu and info.world_size == 1:
                return "cpu"
            raise RuntimeError("moduleperf CUDA execution requires torch") from exc
        torch = imported_torch
    cuda = torch.cuda
    if not cuda.is_available():
        if allow_cpu and info.world_size == 1:
            return "cpu"
        raise RuntimeError("CUDA is required for moduleperf execution")
    device_count = int(cuda.device_count())
    if info.local_rank >= device_count:
        raise RuntimeError(
            "Detected GPU oversubscription: "
            f"local_rank={info.local_rank} >= cuda_device_count={device_count}"
        )
    device_index = info.local_rank
    cuda.set_device(device_index)
    return f"cuda:{device_index}"


def mpi_allgather(value: Any) -> list[Any]:
    """Gather a picklable value from all ranks.

    Multi-rank P0 execution is mpirun-based and uses mpi4py for control-plane
    object gathering.  The function is intentionally small and independent of
    tensor payloads; CUDA/NCCL communication remains adapter/module business.
    """
    info = detect_rank_info()
    if info.world_size == 1:
        return [value]
    try:
        from mpi4py import MPI
    except ImportError as exc:
        raise RuntimeError("multi-rank moduleperf execution requires mpi4py under mpirun") from exc
    if MPI.COMM_WORLD.Get_size() != info.world_size:
        raise RuntimeError(
            "mpi4py world size does not match launcher world size; "
            "use mpirun rather than torchrun for moduleperf P0"
        )
    return list(MPI.COMM_WORLD.allgather(value))


def mpi_bcast(value: Any, *, root: int = 0) -> Any:
    """Broadcast a picklable value from ``root``; a no-op for world size one."""
    info = detect_rank_info()
    if info.world_size == 1:
        return value
    try:
        from mpi4py import MPI
    except ImportError as exc:
        raise RuntimeError(
            "multi-rank moduleperf execution requires mpi4py under an MPI-compatible launcher"
        ) from exc
    if MPI.COMM_WORLD.Get_size() != info.world_size:
        raise RuntimeError(
            "mpi4py world size does not match launcher world size; "
            "use mpirun or an MPI-compatible srun for moduleperf P0"
        )
    return MPI.COMM_WORLD.bcast(value, root=root)


def mpi_barrier() -> None:
    """Barrier across ranks; a no-op for world size one."""
    if detect_rank_info().world_size == 1:
        return
    try:
        from mpi4py import MPI
    except ImportError as exc:
        raise RuntimeError("moduleperf multi-rank barrier requires mpi4py") from exc
    MPI.COMM_WORLD.Barrier()


def build_mpirun_command(
    world_size: int,
    argv: Sequence[str],
    *,
    executable: str = "mpirun",
    allow_run_as_root: bool = True,
    oversubscribe: bool = False,
    bind_to_none: bool = False,
) -> list[str]:
    """Build a single-node mpirun command without executing it."""
    layout = MpiLayout(world_size=world_size).validate()
    if not argv:
        raise ValueError("argv must not be empty")
    command = [executable]
    if allow_run_as_root:
        command.append("--allow-run-as-root")
    if oversubscribe:
        command.append("--oversubscribe")
    if bind_to_none:
        command.extend(["--bind-to", "none"])
    command.extend(["-np", str(layout.world_size)])
    command.extend(str(part) for part in argv)
    return command


def build_torchrun_command(
    world_size: int,
    argv: Sequence[str],
    *,
    executable: str = "torchrun",
    master_addr: str = "127.0.0.1",
    master_port: int = 29500,
) -> list[str]:
    """Build a torchrun command for interface compatibility.

    P0 collective gathering is mpi4py/mpirun-based, so this helper is exported
    for launchers and tests but is not selected by the CLI's automatic path.
    """
    layout = MpiLayout(world_size=world_size).validate()
    return [
        executable,
        "--standalone",
        "--nnodes",
        "1",
        "--nproc-per-node",
        str(layout.world_size),
        "--master-addr",
        master_addr,
        "--master-port",
        str(master_port),
        *(str(part) for part in argv),
    ]


def launcher_available(executable: str = "mpirun") -> bool:
    """Return whether a launcher executable is present on PATH."""
    return shutil.which(executable) is not None


__all__ = [
    "MpiLayout",
    "RankInfo",
    "build_mpirun_command",
    "build_torchrun_command",
    "detect_rank_info",
    "external_launcher_active",
    "initialize_device_from_local_rank",
    "launcher_available",
    "local_mpi_rank",
    "mpi_allgather",
    "mpi_barrier",
    "mpi_bcast",
    "mpi_rank",
    "mpi_world_size",
]
