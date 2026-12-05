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

"""Rank layout, launch helpers, and small collective wrappers.

Layouts cover single-node and evenly populated multi-node torchrun groups up to
``MAX_WORLD_SIZE``.  Control-plane object collectives use mpi4py under an MPI
launcher and torch.distributed under torchrun.
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

MAX_WORLD_SIZE = 32
MPIRUN_MAX_RANKS_PER_NODE = 4

# torchrun is the innermost launcher when its variables coexist with inherited
# SLURM allocation variables, so RANK/WORLD_SIZE/LOCAL_RANK take precedence.
_RANK_ENV_KEYS = (
    "RANK",
    "OMPI_COMM_WORLD_RANK",
    "PMI_RANK",
    "SLURM_PROCID",
)
_SIZE_ENV_KEYS = (
    "WORLD_SIZE",
    "OMPI_COMM_WORLD_SIZE",
    "PMI_SIZE",
    "SLURM_NTASKS",
)
_LOCAL_RANK_ENV_KEYS = (
    "LOCAL_RANK",
    "OMPI_COMM_WORLD_LOCAL_RANK",
    "MPI_LOCALRANKID",
    "SLURM_LOCALID",
)


@dataclass(frozen=True)
class MpiLayout:
    """Requested rank layout.

    Static torchrun rendezvous requires the same number of ranks on every
    node.  Validation therefore requires ``nodes * ranks_per_node`` to equal
    ``world_size`` exactly.
    """

    world_size: int
    nodes: int = 1
    ranks_per_node: Optional[int] = None

    def validate(self) -> "MpiLayout":
        if self.world_size < 1 or self.world_size > MAX_WORLD_SIZE:
            raise ValueError(f"moduleperf world_size must be in [1, {MAX_WORLD_SIZE}]")
        if self.nodes < 1:
            raise ValueError(f"nodes must be positive, got {self.nodes}")
        if self.nodes > self.world_size:
            raise ValueError(
                f"nodes ({self.nodes}) must not exceed world_size ({self.world_size})"
            )
        ranks_per_node = self.ranks_per_node
        if ranks_per_node is None:
            if self.world_size % self.nodes != 0:
                raise ValueError(
                    "world_size must divide evenly across nodes when ranks_per_node "
                    f"is not explicit; got world_size={self.world_size}, nodes={self.nodes}"
                )
            ranks_per_node = self.world_size // self.nodes
        if ranks_per_node < 1:
            raise ValueError(f"ranks_per_node must be positive, got {ranks_per_node}")
        if self.nodes * ranks_per_node != self.world_size:
            raise ValueError(
                "torchrun static rendezvous requires nodes * ranks_per_node == "
                f"world_size; got {self.nodes} * {ranks_per_node} != {self.world_size}"
            )
        return MpiLayout(
            world_size=self.world_size,
            nodes=self.nodes,
            ranks_per_node=ranks_per_node,
        )


def node_count_for_world_size(world_size: int, gpus_per_node: int) -> int:
    """Return the ceiling node count for a world size and node GPU capacity."""
    if world_size < 1:
        raise ValueError(f"world_size must be positive, got {world_size}")
    if gpus_per_node < 1:
        raise ValueError(f"gpus_per_node must be positive, got {gpus_per_node}")
    return (int(world_size) + int(gpus_per_node) - 1) // int(gpus_per_node)


def uniform_layout_for_world_size(world_size: int, gpus_per_node: int) -> MpiLayout:
    """Return the validated uniform torchrun layout for a node GPU capacity."""
    nodes = node_count_for_world_size(world_size, gpus_per_node)
    return MpiLayout(
        world_size=int(world_size),
        nodes=nodes,
        ranks_per_node=min(int(world_size), int(gpus_per_node)),
    ).validate()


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
    """Detect rank information from torchrun, mpirun, SLURM, or PMI environment."""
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


def torchrun_launcher_active(env: Optional[Mapping[str, str]] = None) -> bool:
    """Return True when torchrun's rank variables are authoritative."""
    return detect_rank_info(env).source == "RANK/WORLD_SIZE"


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


def configure_torchrun_environment() -> RankInfo:
    """Mark a torchrun worker as torch.distributed-orchestrated for TRT-LLM."""
    info = detect_rank_info()
    if torchrun_launcher_active() and info.world_size > 1:
        os.environ["TLLM_DISABLE_MPI"] = "1"
    return info


def ensure_torch_distributed() -> bool:
    """Initialize torch.distributed for a multi-rank torchrun worker.

    The composite CUDA/CPU backend lets NCCL-owning modules use the default
    group while the harness's small object collectives stay on the CPU gloo
    backend.  The function is a no-op outside torchrun and validates an
    already initialized group's rank geometry.
    """
    info = configure_torchrun_environment()
    if not torchrun_launcher_active() or info.world_size == 1:
        return False
    try:
        import torch
        import torch.distributed as dist
    except ImportError as exc:
        raise RuntimeError("torchrun moduleperf execution requires torch.distributed") from exc
    if not dist.is_available():
        raise RuntimeError("torchrun moduleperf execution requires torch.distributed")
    if dist.is_initialized():
        if dist.get_rank() != info.rank or dist.get_world_size() != info.world_size:
            raise RuntimeError(
                "torch.distributed rank geometry does not match torchrun: "
                f"dist rank/world={dist.get_rank()}/{dist.get_world_size()}, "
                f"torchrun rank/world={info.rank}/{info.world_size}"
            )
        return True
    missing = [key for key in ("MASTER_ADDR", "MASTER_PORT") if not os.environ.get(key)]
    if missing:
        raise RuntimeError(
            "torchrun control-plane initialization requires environment variables: "
            + ", ".join(missing)
        )
    backend = "cuda:nccl,cpu:gloo" if torch.cuda.is_available() else "gloo"
    dist.init_process_group(
        backend=backend,
        init_method="env://",
        rank=info.rank,
        world_size=info.world_size,
    )
    return True


def _torch_distributed_for_collectives() -> Any:
    ensure_torch_distributed()
    import torch.distributed as dist

    return dist


def mpi_allgather(value: Any) -> list[Any]:
    """Gather a picklable value from all ranks.

    MPI-launched groups use mpi4py.  torchrun groups use torch.distributed
    object collectives because their workers are not MPI processes.
    """
    info = detect_rank_info()
    if info.world_size == 1:
        return [value]
    if torchrun_launcher_active():
        dist = _torch_distributed_for_collectives()
        gathered = [None for _ in range(info.world_size)]
        dist.all_gather_object(gathered, value)
        return list(gathered)
    try:
        from mpi4py import MPI
    except ImportError as exc:
        raise RuntimeError("multi-rank moduleperf execution requires mpi4py under mpirun") from exc
    if MPI.COMM_WORLD.Get_size() != info.world_size:
        raise RuntimeError("mpi4py world size does not match launcher world size")
    return list(MPI.COMM_WORLD.allgather(value))


def mpi_bcast(value: Any, *, root: int = 0) -> Any:
    """Broadcast a picklable value from ``root``; a no-op for world size one."""
    info = detect_rank_info()
    if info.world_size == 1:
        return value
    if torchrun_launcher_active():
        dist = _torch_distributed_for_collectives()
        values = [value if info.rank == root else None]
        dist.broadcast_object_list(values, src=root)
        return values[0]
    try:
        from mpi4py import MPI
    except ImportError as exc:
        raise RuntimeError(
            "multi-rank moduleperf execution requires mpi4py under an MPI-compatible launcher"
        ) from exc
    if MPI.COMM_WORLD.Get_size() != info.world_size:
        raise RuntimeError("mpi4py world size does not match launcher world size")
    return MPI.COMM_WORLD.bcast(value, root=root)


def mpi_barrier() -> None:
    """Barrier across ranks; a no-op for world size one."""
    if detect_rank_info().world_size == 1:
        return
    if torchrun_launcher_active():
        _torch_distributed_for_collectives().barrier()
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
    if layout.world_size > MPIRUN_MAX_RANKS_PER_NODE:
        raise ValueError(
            "the moduleperf mpirun helper is limited to "
            f"{MPIRUN_MAX_RANKS_PER_NODE} single-node ranks; use external torchrun "
            "for larger or multi-node layouts"
        )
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
    nodes: int = 1,
    ranks_per_node: Optional[int] = None,
    node_rank: int = 0,
    master_addr: str = "127.0.0.1",
    master_port: int = 29500,
) -> list[str]:
    """Build a torchrun command for a validated uniform rank layout."""
    layout = MpiLayout(
        world_size=world_size,
        nodes=nodes,
        ranks_per_node=ranks_per_node,
    ).validate()
    if node_rank < 0 or node_rank >= layout.nodes:
        raise ValueError(f"node_rank must be in [0, {layout.nodes}), got {node_rank}")
    if not argv:
        raise ValueError("argv must not be empty")
    return [
        executable,
        "--nnodes",
        str(layout.nodes),
        "--nproc-per-node",
        str(layout.ranks_per_node),
        "--node-rank",
        str(node_rank),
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
    "MAX_WORLD_SIZE",
    "MPIRUN_MAX_RANKS_PER_NODE",
    "MpiLayout",
    "RankInfo",
    "build_mpirun_command",
    "build_torchrun_command",
    "configure_torchrun_environment",
    "detect_rank_info",
    "ensure_torch_distributed",
    "external_launcher_active",
    "initialize_device_from_local_rank",
    "launcher_available",
    "local_mpi_rank",
    "mpi_allgather",
    "mpi_barrier",
    "mpi_bcast",
    "mpi_rank",
    "mpi_world_size",
    "node_count_for_world_size",
    "torchrun_launcher_active",
    "uniform_layout_for_world_size",
]
