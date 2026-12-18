# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The built-in sharded pool / unpool projections at TP16, which the built-in constructor refuses.

With ``MUSESPARK_OPEN_SHARDED_PROJECTIONS=1`` the built-in text model computes the MoE pool
(8192 -> 4096) and unpool (4096 -> 8192) projections of calls of at most 8 rows as one column
slice per rank of its TP8 or TP4 group (``MuseSparkOpenMoE._replicated_projection``) and gathers
the slices with ``musespark_open_projection_gather.ProjectionGatherWorkspace``: one workspace for
the pool and one for the unpool, shared by every layer's MoE. Its constructor raises at any other
group size, and so does the gather workspace, although neither is written for 4 or 8 ranks: the
slice is ``weight.shape[0] // tp_size`` rows of the weight and the gather kernel loops over its
``WORLD`` peers, publishing each rank's slice to every peer and reading them back in rank order.

``install`` sets up that state on a built TP16 model (four four-GPU nodes of one NVLink domain;
``MUSESPARK_OPEN_SHARDED_PROJECTIONS`` unset, since the constructor raises at TP16 otherwise): two
16-rank gather workspaces (``Tp16ProjectionGatherWorkspace``, the built-in class with its
constructor's statements at 16 ranks), every layer's MoE given both, as the built-in constructor
does at TP8. The built-in MoE then runs its sharded projections at TP16 (256 pool and 512 unpool
columns per rank), and the fast paths written against them (``projection_gathers``, the dense
GEMM plan's pool / unpool sites, the MoE prologue) find what they read at TP8. The gather moves
bits only: the gathered rows are the slices' values whatever the group size.

Call it after the built-in constructor and before the composition's preconditions are checked
(``dispatch.compose``: ``the sharded pool/unpool projections`` reads these attributes). Collective
over the TP group: every rank agrees on ``refusal`` before any allocation.
"""

from __future__ import annotations

from typing import Optional

import torch

from tensorrt_llm._mnnvl_utils import MnnvlMemory
from tensorrt_llm._torch.distributed.communicator import Distributed
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping

#: The group size this module sets the sharded projections up for.
TP = 16
#: The expert (pooled) width the built-in sharded projections are written for.
EXPERT_HIDDEN = 4096

try:
    from tensorrt_llm._torch.models import musespark_open_projection_gather as _builtin
except ImportError:  # the image has no sharded projections
    _builtin = None


def _workspace_class():
    """``Tp16ProjectionGatherWorkspace``, defined on first use (the built-in module is optional)."""
    global Tp16ProjectionGatherWorkspace
    if Tp16ProjectionGatherWorkspace is not None:
        return Tp16ProjectionGatherWorkspace

    class _Tp16ProjectionGatherWorkspace(_builtin.ProjectionGatherWorkspace):
        """The built-in gather workspace of a 16-rank group.

        Its constructor's statements, at ``TP`` ranks instead of the built-in's 4 or 8; ``gather``
        and the kernel are the built-in's own. Collective over the group.
        """

        def __init__(self, mapping: Mapping) -> None:
            if mapping.tp_size != TP or mapping.enable_attention_dp or mapping.cp_size != 1:
                raise ValueError(f"Projection gather requires TP{TP} without attention DP or CP")
            if not all(Distributed.get(mapping).tp_allgather(MnnvlMemory.supports_mnnvl())):
                raise ValueError("Projection gather requires NVLink on every TP rank")
            MnnvlMemory.initialize()
            self.mapping = mapping
            self.world = mapping.tp_size
            self.device = torch.cuda.current_device()
            self.programs = _builtin._PROGRAMS
            self.slot_words = _builtin._MAX_TOKENS * (_builtin._MAX_COLUMNS // self.world) // 2
            self.data_owner = _builtin._ProjectionMnnvlMemory(
                mapping, 2 * self.world * self.slot_words * _builtin._PAYLOAD_WORD_BYTES
            )
            record = type(self.data_owner).allocated_map[self.data_owner.ptr]
            if record.comm_size != self.world or record.comm_rank != mapping.tp_rank:
                raise RuntimeError("Projection gather allocation does not match TP group")
            self.data = self.data_owner.as_torch_strided_tensor(torch.int64)
            self.data[mapping.tp_rank].zero_()
            self.counters = torch.zeros(self.programs, dtype=torch.uint64, device="cuda")
            torch.cuda.synchronize()
            Distributed.get(mapping).tp_allgather(True)

    Tp16ProjectionGatherWorkspace = _Tp16ProjectionGatherWorkspace
    return Tp16ProjectionGatherWorkspace


#: The class ``_workspace_class`` defines (None until first use).
Tp16ProjectionGatherWorkspace = None


def tp16_gather_workspace(mapping: Mapping):
    """A 16-rank built-in projection gather workspace (collective), e.g. the sharded drafter fc's."""
    if _builtin is None:
        raise ValueError("the image has no built-in projection gather")
    return _workspace_class()(mapping)


def installed(model) -> bool:
    """Whether every layer's MoE already holds a pool and an unpool gather workspace."""
    return all(
        getattr(layer.feed_forward, "_pool_gather_workspace", None) is not None
        and getattr(layer.feed_forward, "_unpool_gather_workspace", None) is not None
        for layer in model.layers
    )


def refusal(model) -> Optional[str]:
    """Why ``install`` cannot set up this model's sharded projections, or None. Changes nothing.

    The built-in constructor's conditions for its TP8 sharded projections, at TP16 over four
    four-GPU nodes: experts over the whole group, four GPUs per node, CP = PP = 1, no attention
    DP, BF16 activations, the built-in fused kernels on this device, expert width 4096 and no
    external MoE communication on every layer.
    """
    if _builtin is None:
        return "the image has no built-in projection gather (musespark_open_projection_gather)"
    from tensorrt_llm._torch.models import modeling_musespark_open as builtin_model

    mapping = model.layers[0].mapping
    nodes = len({rank // mapping.gpus_per_node for rank in mapping.tp_group})
    reasons = []
    if mapping.tp_size != TP or mapping.gpus_per_node != 4 or nodes != 4:
        reasons.append(
            f"TP{mapping.tp_size} over {nodes} node(s) of {mapping.gpus_per_node} GPUs "
            f"(TP{TP} over four 4-GPU nodes)"
        )
    if mapping.moe_ep_size != mapping.tp_size:
        reasons.append(f"MoE EP {mapping.moe_ep_size} != TP {mapping.tp_size}")
    if mapping.enable_attention_dp or mapping.cp_size != 1 or mapping.pp_size != 1:
        reasons.append("attention DP, CP or PP")
    if getattr(model, "dtype", torch.bfloat16) != torch.bfloat16:
        reasons.append(f"activations in {getattr(model, 'dtype', None)}, not BF16")
    if not torch.cuda.is_available() or not builtin_model.fused_kernels_supported(
        torch.cuda.get_device_capability()
    ):
        reasons.append("the built-in fused kernels do not run on this device")
    if not all(
        getattr(layer.feed_forward, "expert_hidden_size", None) == EXPERT_HIDDEN
        and getattr(getattr(layer.feed_forward, "experts", None), "comm", None) is None
        for layer in model.layers
    ):
        reasons.append(
            f"a layer's experts are not {EXPERT_HIDDEN} wide or run an external MoE communication"
        )
    return "; ".join(reasons) if reasons else None


def install(model) -> bool:
    """Give every layer's MoE a pool and an unpool TP16 gather workspace (collective).

    Returns False when they were already installed (a constructor run again), True otherwise.

    Raises:
        ValueError: on every rank alike, if ``refusal`` names a reason on some rank.
    """
    mapping = model.layers[0].mapping
    local = refusal(model)
    everyone = Distributed.get(mapping).tp_allgather((local, installed(model)), small_payload=True)
    reasons = sorted({why for why, _ in everyone if why is not None})
    if reasons:
        raise ValueError(
            f"[musespark_open] TP{TP} sharded projections cannot be set up: " + "; ".join(reasons)
        )
    if all(done for _, done in everyone):
        return False
    if any(done for _, done in everyone):
        raise ValueError(
            f"[musespark_open] TP{TP} sharded projections are set up on some TP ranks only"
        )
    cls = _workspace_class()
    # Pool runs on the preparation stream and unpool on the main stream: separate workspaces,
    # as the built-in constructor builds them.
    pool_workspace = cls(mapping)
    unpool_workspace = cls(mapping)
    for layer in model.layers:
        layer.feed_forward._pool_gather_workspace = pool_workspace
        layer.feed_forward._unpool_gather_workspace = unpool_workspace
    logger.info(
        f"[musespark_open] TP{TP} sharded projections set up for M<=8 (pool {EXPERT_HIDDEN // TP}, "
        f"unpool {8192 // TP} columns per rank; the built-in gather at {TP} ranks)"
    )
    return True
