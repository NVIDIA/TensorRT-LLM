# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import Any

import torch
import torch.distributed as dist

__all__ = [
    "device_mesh_backend_options", "flatten_device_mesh",
    "nccl_process_group_options", "new_process_group", "split"
]


def _uses_nccl2(backend: str) -> bool:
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
    """Create fresh NCCL options while retaining the parent's initialization policy."""
    if not _uses_nccl2(backend):
        return None
    options: Any = dist.ProcessGroupNCCL.Options()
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
    """Create a subgroup with the default group's CUDA binding and startup policy."""
    options = (nccl_process_group_options(
        backend if backend is not None else dist.get_backend())
               if kwargs.get("device_id") is None else None)
    if options is not None:
        if pg_options is None:
            pg_options = options
            if kwargs.get("timeout") is not None:
                pg_options._timeout = kwargs["timeout"]
        if (kwargs.get("device_id") is None and dist.is_initialized()
                and dist.group.WORLD.bound_device_id is None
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
    """Retain deferred communicator creation without DeviceMesh's eager split path."""
    if not dist.is_initialized():
        return {}
    backend = dist.get_backend()
    options = nccl_process_group_options(backend)
    if options is None:
        return {}
    parent = dist.group.WORLD
    device = parent.bound_device_id
    if not options.lazy_init and device is not None:
        if parent._get_backend(device).supports_splitting:
            return {}
    backend_map = dist.BackendConfig(backend).get_device_backend_map()
    backend_spec = ",".join(f"{device_type}:{name}"
                            for device_type, name in backend_map.items())
    world_size = dist.get_world_size()
    overrides = {
        dimension: (backend_spec, nccl_process_group_options(backend))
        for dimension, size in enumerate(mesh_shape) if size != world_size
    }
    return {"backend_override": overrides} if overrides else {}


def flatten_device_mesh(mesh: Any, mesh_dim_name: str | None = None) -> Any:
    """Flatten a mesh with the same communicator initialization policy."""
    arguments = device_mesh_backend_options((mesh.size(), ))
    if arguments:
        arguments["backend_override"] = arguments["backend_override"][0]
    return mesh._flatten(mesh_dim_name=mesh_dim_name, **arguments)


def split(color: int, key: int,
          pg_boxed: torch.ScriptObject) -> torch.ScriptObject:
    """Create a subgroup ProcessGroup.

    This gathers (color, key) from all ranks, selects members with matching color,
    sorts them by key to determine rank ordering, and creates a new ProcessGroup
    for those ranks using torch.distributed.new_group, inheriting backend from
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
    # Return TorchScript boxed ProcessGroup so C++ can unwrap it
    return sub_pg.boxed()
