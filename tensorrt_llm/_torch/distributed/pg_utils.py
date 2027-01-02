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

import warnings
from typing import Any

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh

__all__ = [
    "device_mesh_backend_options", "flatten_device_mesh",
    "nccl_process_group_options", "new_process_group", "split"
]


def _uses_nccl2(backend: str) -> bool:
    """Resolve backend registration before checking the active CUDA creator."""
    if not dist.is_nccl_available():
        return False
    cuda_backend = dist.BackendConfig(backend).get_device_backend_map().get(
        "cuda")
    if cuda_backend is None:
        return False
    dist.BackendConfig(cuda_backend)
    plugin = dist.Backend._plugins.get(cuda_backend.upper())
    creators = tuple(
        creator for name in ("_create_nccl2_process_group",
                             "_create_nccl_lazy_process_group")
        if (creator := getattr(dist.distributed_c10d, name, None)) is not None)
    return plugin is not None and any(plugin.creator_fn is creator
                                      for creator in creators)


def nccl_process_group_options(backend: str = "nccl") -> Any:
    """Create NCCL2 options with the parent's communicator initialization policy.

    DeviceMesh also uses the options timeout when it creates child groups.

    Args:
        backend: PyTorch backend specification whose CUDA creator is inspected.

    Returns:
        Fresh NCCL2 options, or None for other registered CUDA creators.
        When supported, an unbound parent selects lazy initialization.
        A bound CUDA parent supplies its own lazy initialization policy.
    """
    if not _uses_nccl2(backend):
        return None
    warnings.warn(
        "PyTorch NCCL2 is selected. Some PyTorch 2.15 builds report coalesced "
        "work complete before it finishes, which can produce incorrect collective "
        "results. Validate a build containing pytorch/pytorch#201791 before using "
        "NCCL2. To use legacy NCCL, set TORCH_DIST_USE_NCCL2=0 before creating "
        "process groups and do not request an nccl2 or nccl-lazy backend.",
        RuntimeWarning,
        stacklevel=1,
    )
    options: Any = dist.ProcessGroupNCCL.Options()
    if hasattr(options, "lazy_init"):
        options.lazy_init = True
        if dist.is_initialized():
            parent = dist.group.WORLD
            device = parent.bound_device_id
            if device is not None and device.type == "cuda":
                options.lazy_init = getattr(
                    parent._get_backend(device).options, "lazy_init", True)
    options._timeout = dist.distributed_c10d._get_default_timeout(backend)
    return options


def new_process_group(
    ranks: list[int] | None = None,
    backend: str | None = None,
    *,
    pg_options: Any = None,
    **kwargs: Any,
) -> dist.ProcessGroup | int:
    """Create a subgroup with the default group's CUDA binding and startup policy.

    Args:
        ranks: Global ranks in the subgroup, or None for all ranks.
        backend: Backend specification, or None to use the default group's backend.
        pg_options: Caller options, forwarded without replacing their policy.
        **kwargs: Other torch.distributed.new_group arguments. Implicit NCCL2
            groups without an inherited binding use the current CUDA device.
            The worker must select that device before this call.

    Returns:
        The process group, or PyTorch's nonmember sentinel on excluded ranks.
    """
    options = (nccl_process_group_options(
        backend if backend is not None else dist.get_backend())
               if kwargs.get("device_id") is None else None)
    if options is not None:
        if pg_options is None:
            pg_options = options
            if kwargs.get("timeout") is not None:
                pg_options._timeout = kwargs["timeout"]
        if (dist.is_initialized() and dist.group.WORLD.bound_device_id is None
                and torch.cuda.is_available()):
            kwargs["device_id"] = torch.device("cuda",
                                               torch.cuda.current_device())
    if ranks is not None:
        kwargs["ranks"] = ranks
    if backend is not None:
        kwargs["backend"] = backend
    if pg_options is not None:
        kwargs["pg_options"] = pg_options
    return dist.new_group(**kwargs)


def device_mesh_backend_options(mesh_shape: tuple[int, ...]) -> dict[str, Any]:
    """Select device/backend overrides for deferred NCCL2 mesh groups.

    A lazy WORLD cannot split before its first operation. An explicit backend
    configuration keeps DeviceMesh on its new-group path instead of matching
    the parent's backend name and selecting split_group.

    Args:
        mesh_shape: Size of each mesh dimension.

    Returns:
        Per-dimension backend overrides for lazy NCCL2 groups. Returns an empty
        dictionary before WORLD initialization, for other backends, or when
        the parent supports eager splitting.
    """
    if not dist.is_initialized():
        return {}
    backend = dist.get_backend()
    options = nccl_process_group_options(backend)
    if options is None:
        return {}
    parent = dist.group.WORLD
    device = parent.bound_device_id
    if not getattr(options, "lazy_init", False) and device is not None:
        if parent._get_backend(device).supports_splitting:
            return {}
    backend_spec = dist.get_backend_config()
    world_size = dist.get_world_size()
    overrides = {
        dimension: (backend_spec, nccl_process_group_options(backend))
        for dimension, size in enumerate(mesh_shape) if size != world_size
    }
    return {"backend_override": overrides} if overrides else {}


def flatten_device_mesh(mesh: DeviceMesh,
                        mesh_dim_name: str | None = None) -> DeviceMesh:
    """Flatten a mesh with the same communicator initialization policy.

    Args:
        mesh: PyTorch mesh whose dimensions are flattened.
        mesh_dim_name: Name of the resulting dimension, or PyTorch's default.

    Returns:
        The flattened PyTorch device mesh.
    """
    arguments = device_mesh_backend_options((mesh.size(), ))
    if arguments:
        arguments["backend_override"] = arguments["backend_override"][0]
    return mesh._flatten(mesh_dim_name=mesh_dim_name, **arguments)


def split(color: int, key: int,
          pg_boxed: torch.ScriptObject) -> torch.ScriptObject:
    """Create a subgroup ProcessGroup.

    This gathers (color, key) from all ranks, selects members with matching color,
    sorts them by key to determine rank ordering, and creates a new ProcessGroup
    for those ranks using new_process_group, inheriting backend from
    the global ProcessGroup.
    """
    if not dist.is_initialized():
        raise RuntimeError("torch.distributed is not initialized")
    try:
        pg = torch.distributed.ProcessGroup.unbox(pg_boxed)
    except Exception as e:
        raise ValueError(f"Error unboxing ProcessGroup: {e}") from e

    group_size = dist.get_world_size(group=pg)
    # gather (color, key, global_rank) within the provided pg
    payload = (int(color), int(key), int(dist.get_rank(group=pg)))
    gathered = [None] * group_size
    dist.all_gather_object(gathered, payload, group=pg)

    members = []
    for c, k, global_rank in gathered:
        if c == color:
            members.append((int(k), int(global_rank)))

    members.sort()
    ranks = [r for _, r in members]
    if not ranks:
        raise ValueError(f"Split by color {color} produced empty subgroup")
    if (current_rank := dist.get_rank()) not in ranks:
        raise ValueError(
            f"Current rank {current_rank} not in color {color} subgroup")

    # Create subgroup under the provided pg; ranks are global ranks
    sub_pg = new_process_group(ranks=ranks, use_local_synchronization=True)
    if isinstance(sub_pg, int):
        raise RuntimeError(
            f"Rank {current_rank} could not join the subgroup for color {color}"
        )
    # Return TorchScript boxed ProcessGroup so C++ can unwrap it
    return sub_pg.boxed()
