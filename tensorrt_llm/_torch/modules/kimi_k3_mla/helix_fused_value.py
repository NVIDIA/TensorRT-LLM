# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Helix group's workspace of the fused value exchange of Kimi K3 MLA generation steps.

``kernels/blackwell/k31_helix_value.py`` exchanges a generation step's latent partials, combines
them, up-projects them and applies the output gate in one kernel per rank. This module decides
where it applies and creates the group's receive buffers (an MNNVL workspace every rank maps).

Opt-in: ``TRTLLM_K31_HELIX_FUSED_VALUE_MAX_M`` rows (0, the default, keeps the generic path and
loads nothing of the kernel). Every rank of the group must see the same value, like every other
setting of the group.

``TRTLLM_K31_HELIX_FUSED_VALUE_DEDICATED_PUSHERS=1`` (off by default) gives a rank's launch
push-only CTAs for the whole push (``K31HelixValueKernel``'s ``dedicated_pushers``): a merging CTA
loads its V weight and forms its gate's sigmoid beside the push instead of ahead of its share of
it, so the peers get the rows they wait for earlier. The values are the same bit for bit.
"""

import os
import weakref

import torch

from tensorrt_llm.logger import logger

_SWITCH = "TRTLLM_K31_HELIX_FUSED_VALUE_MAX_M"
_DEDICATED_PUSHERS = "TRTLLM_K31_HELIX_FUSED_VALUE_DEDICATED_PUSHERS"

# The workspaces of this process's models: (weak reference to a model's Helix mapping, its
# workspaces by head shapes; ``None`` where the group's setup failed).
_WORKSPACES: list = []


def _workspaces_of(mapping) -> dict:
    """The workspaces of the model that holds ``mapping``, by head shapes. A model is the mapping
    object its layers share, not the mapping's values: a second model with an equal mapping has
    its own workspaces, and a model's workspaces go with it."""
    _WORKSPACES[:] = [entry for entry in _WORKSPACES if entry[0]() is not None]
    for held, workspaces in _WORKSPACES:
        if held() is mapping:
            return workspaces
    workspaces: dict = {}
    _WORKSPACES.append((weakref.ref(mapping), workspaces))
    return workspaces


def _switch_rows() -> int:
    value = os.environ.get(_SWITCH, "0")
    try:
        rows = int(value)
    except ValueError:
        raise ValueError(f"{_SWITCH} must be a row count, got {value!r}") from None
    if rows < 0:
        raise ValueError(f"{_SWITCH} must be >= 0, got {rows}")
    return rows


def _dedicated_pushers() -> bool:
    return os.environ.get(_DEDICATED_PUSHERS, "0") == "1"


def helix_fused_value_rows(mapping) -> int:
    """Rows up to which a generation step of ``mapping`` uses the fused exchange; 0 where it does
    not apply: the switch on, Helix with every head on every rank (TP 1) and a power-of-two CP
    group, the MNNVL all-to-all, no attention DP, and a GPU the kernel is built for."""
    rows = _switch_rows()
    if rows == 0 or not mapping.has_cp_helix():
        return 0
    world = mapping.cp_size
    if (
        mapping.tp_size != 1
        or world & (world - 1)
        or mapping.enable_attention_dp
        or mapping.cp_config.get("use_nccl_for_alltoall", True)
        or not torch.cuda.is_available()
    ):
        return 0
    try:
        from tensorrt_llm._torch.kernels.blackwell import k31_helix_value as hv
    except ImportError as e:
        logger.warning(f"{_SWITCH} is set, but the kernel cannot be loaded ({e!r}): generic path.")
        return 0
    if not hv._is_supported_device(torch.cuda.current_device()):
        return 0
    return min(rows, hv.MAX_ROWS)


def get_helix_fused_value(mapping, rows: int, heads: int, latent: int, value: int):
    """The CP group's workspace (``K31HelixValue``) of a model, for steps of up to ``rows`` rows;
    collective on first use, so every rank calls it in the same step, outside CUDA graph capture.
    Every rank returns with its kernels compiled and its buffer armed, or every rank returns
    ``None`` and the group keeps the generic path: a rank that cannot serve the group says so
    before any buffer is created, and one whose setup fails says so before any peer pushes.

    ``mapping``: the model's Helix mapping (TP 1), the object every layer of the model holds; the
    workspace spans its CP group. Its layout depends on the head shapes only, so the ranks cannot
    disagree on it. A workspace serves the layers of one model: the layers of another model in
    the process come with another mapping object and get a workspace of their own, so the slots
    of two models' exchanges never mix (``K31HelixValue.next_slot``)."""
    workspaces = _workspaces_of(mapping)
    key = (heads, latent, value)
    if key in workspaces:
        return workspaces[key]
    from tensorrt_llm._torch.distributed.ops import (
        _get_mnnvl_workspace_comm,
        _make_mnnvl_mcast_buffer,
        _mnnvl_workspace_all_succeeded,
    )
    from tensorrt_llm._torch.kernels.blackwell import k31_helix_value as hv

    assert mapping.tp_size == 1, "the exchange spans a CP group whose ranks hold every head"
    # The workspace helpers span a mapping's TP group; the repurposed mapping's TP group is the
    # CP group.
    group = mapping.repurpose_helix_cp_to_tp()
    world = group.tp_size
    comm = _get_mnnvl_workspace_comm(group)
    device = torch.device("cuda", torch.cuda.current_device())
    problem = None
    if not hv.can_run(device, world, heads, latent, value) or group.tp_rank != mapping.cp_rank:
        problem = "the kernel does not serve this group or these head widths"
    elif rows > min(hv.MAX_ROWS, hv.rows_per_launch(device, world, heads)):
        problem = (
            f"a launch serves at most {min(hv.MAX_ROWS, hv.rows_per_launch(device, world, heads))} "
            f"rows on this GPU, {rows} asked (lower {_SWITCH})"
        )
    workspace = None
    # Every rank can serve the group, or no rank goes on to create the buffers.
    if _mnnvl_workspace_all_succeeded(comm, problem is None):
        granularity = 1 << 21
        size = hv.K31HelixValue.bytes_needed(hv.MAX_ROWS, heads, world)
        size = -(-size // granularity) * granularity
        use_fabric_handle = (
            group.is_multi_node() or os.environ.get("TRTLLM_FORCE_MNNVL_AR", "0") == "1"
        )
        try:
            handle = _make_mnnvl_mcast_buffer(comm, size, group, use_fabric_handle)
            buffers = [handle.get_uc_buffer(r, (size,), torch.uint8, 0) for r in range(world)]
            # Compiles the kernels: a rank that compiled one in its first step would hold its
            # peers, whose merges already wait for its pushes, for the length of the compilation.
            workspace = hv.K31HelixValue(
                buffers,
                group.tp_rank,
                hv.MAX_ROWS,
                heads,
                dedicated_pushers=_dedicated_pushers(),
            )
            workspace.arm()
            torch.cuda.synchronize()
            workspace.handle = handle
            workspace.comm = comm
        except Exception as e:  # converged below, so that no rank is left waiting
            workspace, problem = None, repr(e)
        # Every rank has armed its buffer and compiled its kernels before any peer pushes into
        # it; a rank that could not is known to all of them here.
        if not _mnnvl_workspace_all_succeeded(comm, workspace is not None):
            workspace = None
    if workspace is None:
        where = f"this rank ({problem})" if problem is not None else "another rank"
        logger.warning(
            f"Helix fused value exchange off: cp {world}, rank {group.tp_rank}, {heads} heads: "
            f"the setup failed on {where}. {_SWITCH} is ignored from here on and the generic "
            f"path serves every step."
        )
    else:
        # Once per model and rank.
        logger.info(
            f"Helix fused value exchange on: cp {world}, rank {group.tp_rank}, {heads} heads, "
            f"<= {rows} rows{', dedicated pushers' if workspace.dedicated_pushers else ''}."
        )
    workspaces[key] = workspace
    return workspace
