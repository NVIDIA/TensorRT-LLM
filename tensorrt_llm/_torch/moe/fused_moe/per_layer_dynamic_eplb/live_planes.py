# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bind a MoE backend's per-expert tensors to its per-layer dynamic EPLB arena.

A backend keeps each expert-indexed operand of its kernel (weights, block scales, per-expert
scalars) as one ``[H, ...]`` tensor. ``bind_live_weight_planes`` moves them onto the layer's
``H + S`` arena, where the HALO-Q copy fills the ``S`` helper rows. Helper rows start as copies
of resident rows, so a read before the first plan (autotuning) sees valid weights.
"""

import math
from typing import Any, Optional, Sequence, Tuple

import torch

__all__ = ["bind_live_weight_planes", "live_weight_bundle"]

# Shaped planes: 256B plane base, 16B per-slot stride (SAMI 1D cp.async.bulk).
# Scalar planes: element sizes of a multiple of 4 bytes (native TMA alignment).
_PLANE_BASE_ALIGNMENT = 256
_SHAPED_SLOT_ALIGNMENT = 16
_SCALAR_MIN_ALIGNMENT = 4
_BUNDLE_ALIGNMENT = 512


def _align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def live_weight_bundle(
    planes: Sequence[Tuple[str, torch.Tensor]], *, hidden: int, intermediate: int
) -> Any:
    """Describe the ``[H, ...]`` per-expert tensors ``planes`` as one arena bundle.

    A plane's per-slot layout is its tensor's trailing shape, dense. Every EP rank passes the
    same planes in the same order.
    """
    from ...kernels.megamoe_scheduler.sami.geometry import BundleLayout, Plane, PlaneViewLayout

    names = [name for name, _ in planes]
    if not names or len(set(names)) != len(names):
        raise ValueError(f"live-weight planes need unique names; got {names}")
    built, cursor, resident = [], 0, None
    for name, tensor in planes:
        if not isinstance(tensor, torch.Tensor) or tensor.dim() < 1 or not tensor.is_contiguous():
            raise ValueError(f"live-weight plane {name!r} must be a contiguous [slots, ...] tensor")
        if resident is None:
            resident = int(tensor.shape[0])
        elif int(tensor.shape[0]) != resident:
            raise ValueError(
                f"live-weight plane {name!r} has {tensor.shape[0]} rows; expected {resident}"
            )
        shape = tuple(int(extent) for extent in tensor.shape[1:])
        element_size = int(tensor.element_size())
        if shape:
            plane_alignment, slot_alignment = _PLANE_BASE_ALIGNMENT, _SHAPED_SLOT_ALIGNMENT
        elif element_size % _SCALAR_MIN_ALIGNMENT:
            raise ValueError(
                f"scalar live-weight plane {name!r} has {element_size}-byte elements; native TMA "
                f"needs a multiple of {_SCALAR_MIN_ALIGNMENT}"
            )
        else:
            plane_alignment = slot_alignment = element_size
        view = PlaneViewLayout(
            shape=shape,
            stride=tuple(math.prod(shape[i + 1 :]) for i in range(len(shape))),
            dtype=str(tensor.dtype).removeprefix("torch."),
            element_size=element_size,
            pointer_alignment=slot_alignment,
        )
        if shape and view.nbytes % _SHAPED_SLOT_ALIGNMENT:
            raise ValueError(
                f"live-weight plane {name!r} spans {view.nbytes} bytes per slot; the kernels need "
                f"a multiple of {_SHAPED_SLOT_ALIGNMENT}"
            )
        cursor = _align_up(cursor, plane_alignment)
        built.append(Plane(name, cursor, view.nbytes, plane_alignment, storage=view, kernel=view))
        cursor += view.nbytes
    return BundleLayout(
        hidden=int(hidden),
        intermediate=int(intermediate),
        planes=tuple(built),
        total_bytes=sum(plane.nbytes for plane in built),
        stride_bytes=_align_up(cursor, _BUNDLE_ALIGNMENT),
        alignment=_BUNDLE_ALIGNMENT,
    )


def bind_live_weight_planes(
    module: torch.nn.Module,
    plane_names: Sequence[str],
    *,
    hidden: int,
    intermediate: int,
    ep_process_group: Optional[Any] = None,
) -> Any:
    """Move ``module``'s Parameters ``plane_names`` onto its layer's ``H + S`` arena; return the arena.

    Collective over the EP group: every rank binds the same layers in the same order. ``module``
    carries ``layer_load_balancer`` (the layer handle), ``mapping``, ``layer_idx`` and
    ``expert_size_per_partition`` (``H``). Each Parameter keeps its object and gets an
    ``[H + S, ...]`` arena view as its data, whose first ``H`` rows equal its old data. Views, data
    pointers and operands taken from a plane before the bind keep reading the old rows: bind
    first, then build them.
    """
    layer = module.layer_load_balancer
    resident = int(module.expert_size_per_partition)
    if resident != int(layer.resident_experts_per_rank):
        raise ValueError(
            f"backend holds {resident} resident experts per rank; the EPLB layer expects "
            f"{layer.resident_experts_per_rank}"
        )
    planes = [(name, getattr(module, name)) for name in plane_names]
    for name, tensor in planes:
        # Only a Parameter that owns its storage moves with every holder of it; a plain tensor, or
        # one sharing storage with others, would leave them reading the old rows.
        if not isinstance(tensor, torch.nn.Parameter):
            raise ValueError(f"live-weight plane {name!r} must be a Parameter")
        if tensor.untyped_storage().nbytes() != tensor.numel() * tensor.element_size():
            raise ValueError(f"live-weight plane {name!r} must own its whole storage")
    bundle = live_weight_bundle(planes, hidden=hidden, intermediate=intermediate)
    # The layer's planner builds its buffers and copy stream on mapping.local_rank: so does the arena.
    device = torch.device("cuda", int(module.mapping.local_rank))
    if (
        any(tensor.device != device for _, tensor in planes)
        or int(planes[0][1].shape[0]) != resident
    ):
        raise ValueError(
            f"live-weight planes must be [{resident}, ...] tensors on {device}; got "
            f"{[(name, tuple(tensor.shape), str(tensor.device)) for name, tensor in planes]}"
        )
    arena = layer.allocate_arena(
        bundle=bundle,
        ep_process_group=ep_process_group,
        mapping=module.mapping,
        device=device.index,
        layer_idx=module.layer_idx,
    )
    with torch.no_grad():
        for (name, source), alias in zip(planes, arena.tekit_alias_views, strict=True):
            if alias.shape[1:] != source.shape[1:] or alias.dtype != source.dtype:
                raise RuntimeError(f"arena view of {name!r} does not match its tensor")
            alias[:resident].copy_(source)
            for helper in range(int(arena.helper_slots)):
                alias[resident + helper].copy_(source[helper % resident])
    # The old data is released below, after the copies have read it.
    torch.cuda.current_stream(device).synchronize()
    for (_, param), alias in zip(planes, arena.tekit_alias_views, strict=True):
        param.data = alias
    return arena
