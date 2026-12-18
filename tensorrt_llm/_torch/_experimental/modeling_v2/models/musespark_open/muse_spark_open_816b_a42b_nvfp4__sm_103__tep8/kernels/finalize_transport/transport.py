# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fast path ``finalize_transport``: the fused finalize + all-reduce on the hop transport.

Where the op is called: the built-in MoE's forward hands its unfinalized
expert rows to ``self._finalize_ar_workspace.finalize(gemm2_output, indices,
routing_weights, norm_weight, eps, num_tokens)``, the ``FinalizeIpcWorkspace``
the built-in text model builds -- at TP8 over two nodes when
``MUSESPARK_OPEN_FUSED_FINALIZE_AR_MNNVL=1`` (fabric), at TP4 on one node
always (IPC) -- and gives every layer. Every path that reaches the
finalize -- decode and prefill, the built-in expert call and the replicated experts'
stacked one -- goes through that attribute.

So ``install`` builds one ``FinalizeTransportWorkspace`` in front of the model's
built-in workspace (collective: a multicast fabric allocation and the kernel's
compilation on every rank) and puts it in every layer's attribute. Its
``finalize`` has the built-in signature: calls of 1..16 tokens (at TP8,
1..``TP8_MAX_TOKENS`` of that module, flat finalize) run
``ops/moe/finalize_allreduce_transport``, bit for bit the built-in kernel's
result; larger calls run the built-in kernel. With ``wide_finalize_transport``
(``install(model, wide=True)``, TP4 only) the workspace also builds a second
one laid out for 32 tokens, so the calls of 17..32 tokens (decode steps of
three or four requests at K = 7) run the same kernel there, bit for bit the
built-in TP4 kernel too, and only larger calls run the built-in kernel. No
module is re-classed, so the fast paths that re-class the MoE
(``projection_gathers``) or patch its experts (``replicated_experts``)
compose with it in any order.

At TP16 (four four-GPU nodes) the built-in model builds no fused workspace and
runs the unfused finalize + all-reduce. ``install`` then builds a standalone
TP16 workspace (``FinalizeTransportWorkspace(None, ...)``, every call of
1..128 tokens on this transport, the TP8 summation orders) and puts it in the
model's attribute as well as every layer's, which turns the built-in MoE's fused
call on (``standalone_refusal`` lists the deployment facts it needs: the facts
the built-in checks for its TP8 fabric workspace, at 16 ranks over four nodes).
"""

from __future__ import annotations

from typing import Optional

from tensorrt_llm._torch.distributed.communicator import Distributed
from tensorrt_llm._torch.models.modeling_musespark_open import MuseSparkOpenModel

from ...ops.moe import finalize_allreduce_transport as _fin

#: The attribute the built-in MoE reads its fused finalize workspace from.
ATTRIBUTE = "_finalize_ar_workspace"

#: The fast path that installs the workspace, and the transport it builds.
FEATURES = {"finalize_transport": _fin.DEFAULT}


#: The TP size whose fused finalize this path builds itself (the built-in builds none).
STANDALONE_TP = 16


def standalone_refusal(model: MuseSparkOpenModel) -> Optional[str]:
    """Why a standalone TP16 workspace cannot be built for this model, or None. Changes nothing.

    The facts the built-in checks before it builds its TP8 fabric workspace, at TP16 over
    four four-GPU nodes: experts over the whole TP group, no attention DP, CP = PP = 1, BF16
    activations, expert width 4096 and top-8 on every layer, the built-in fused kernels on
    this device and the fusion's switch (``MUSESPARK_OPEN_FUSED_FINALIZE_AR``) on.
    """
    import torch

    from tensorrt_llm._torch.models import modeling_musespark_open as builtin

    mapping = model.layers[0].mapping
    reasons = []
    nodes = len({rank // mapping.gpus_per_node for rank in mapping.tp_group})
    if mapping.tp_size != STANDALONE_TP or mapping.gpus_per_node != 4 or nodes != 4:
        reasons.append(
            f"TP{mapping.tp_size} over {nodes} node(s) of {mapping.gpus_per_node} GPUs "
            f"(the standalone workspace serves TP{STANDALONE_TP} over four 4-GPU nodes)"
        )
    if mapping.moe_ep_size != mapping.tp_size:
        reasons.append(f"MoE EP {mapping.moe_ep_size} != TP {mapping.tp_size}")
    if mapping.enable_attention_dp or mapping.cp_size != 1 or mapping.pp_size != 1:
        reasons.append("attention DP, CP or PP")
    if getattr(model, "dtype", torch.bfloat16) != torch.bfloat16:
        reasons.append(f"activations in {getattr(model, 'dtype', None)}, not BF16")
    if not all(
        getattr(layer.feed_forward, "expert_hidden_size", None) == _fin.HIDDEN
        and getattr(layer.feed_forward, "top_k", None) == _fin.TOP_K
        for layer in model.layers
    ):
        reasons.append(f"a layer's experts are not {_fin.HIDDEN} wide with top-{_fin.TOP_K}")
    if not builtin._fused_finalize_ar_enabled():
        reasons.append("MUSESPARK_OPEN_FUSED_FINALIZE_AR is off")
    if not torch.cuda.is_available() or not builtin.fused_kernels_supported(
        torch.cuda.get_device_capability()
    ):
        reasons.append("the built-in fused kernels do not run on this device")
    if not _fin.HAS_CUTE_DSL:
        reasons.append("the CuTe DSL or the built-in finalize module is unavailable")
    return "; ".join(reasons) if reasons else None


def refusal(model: MuseSparkOpenModel, wide: bool = False) -> Optional[str]:
    """Why ``install`` cannot replace this model's fused finalize, or None. Changes nothing.

    ``wide`` asks for the 17..32-token calls as well, which only a TP4 group has. At TP16
    (``STANDALONE_TP``) the model has no fused workspace and ``standalone_refusal`` decides.
    """
    legacy = getattr(model, ATTRIBUTE, None)
    if getattr(model.layers[0].mapping, "tp_size", None) == STANDALONE_TP:
        if wide:
            return f"the 32-token layout serves TP4, got TP{STANDALONE_TP}"
        if legacy is not None:
            return f"the model already runs a fused finalize workspace at TP{STANDALONE_TP}"
        return standalone_refusal(model)
    if legacy is None:
        return (
            "the model runs no fused finalize all-reduce (it needs "
            "MUSESPARK_OPEN_FUSED_FINALIZE_AR_MNNVL=1 at TP8 over two four-GPU nodes, or "
            "TP4 on one four-GPU node)"
        )
    others = [
        layer.layer_idx
        for layer in model.layers
        if getattr(layer.feed_forward, ATTRIBUTE, None) is not legacy
    ]
    if others:
        return f"layers {others} do not call the model's fused finalize workspace"
    if not _fin.HAS_CUTE_DSL:
        return "the CuTe DSL or the built-in finalize module is unavailable"
    if wide:
        tp_size = getattr(model.layers[0].mapping, "tp_size", None)
        if tp_size not in _fin.LAYOUT_RANK_COUNTS[_fin.WIDE_MAX_TOKENS]:
            return f"the {_fin.WIDE_MAX_TOKENS}-token layout serves TP4, got TP{tp_size}"
    return None


def agreed_refusal(model: MuseSparkOpenModel, wide: bool = False) -> Optional[str]:
    """Why ``install`` refuses, as every TP rank agrees, or None (collective over the TP group).

    Each rank's ``refusal`` is gathered, so that a reason only some ranks see
    (ranks running different images or environments) makes every rank refuse
    before the workspace's collective construction. Changes nothing.
    """
    reason = refusal(model, wide)
    local = None if reason is None else f"[musespark_open] finalize_transport cannot run: {reason}"
    everyone = Distributed.get(model.layers[0].mapping).tp_allgather(local, small_payload=True)
    refused = [(rank, why) for rank, why in enumerate(everyone) if why is not None]
    if not refused:
        return None
    reasons = sorted({why for _, why in refused})
    if len(refused) == len(everyone) and len(reasons) == 1:
        return reasons[0]
    ranks = [rank for rank, _ in refused]
    return f"{'; '.join(reasons)} (on TP ranks {ranks} of {len(everyone)})"


def install(model: MuseSparkOpenModel, wide: bool = False):
    """Put a ``FinalizeTransportWorkspace`` in every layer's finalize attribute (collective).

    With ``wide`` the workspace also serves the calls of 17..32 tokens on its
    second, 32-token workspace (``FinalizeTransportWorkspace.serve_wide_calls``).

    Raises:
        ValueError: if ``refusal`` names a reason on some rank (on every rank
            alike, from ``agreed_refusal``, before the workspace is built).
        RuntimeError: if the workspace could not be built on some rank (on every
            rank).
    """
    reason = agreed_refusal(model, wide)
    if reason is not None:
        raise ValueError(reason)
    legacy = getattr(model, ATTRIBUTE)
    transport = FEATURES["finalize_transport"]
    if legacy is None:
        # TP16: the standalone workspace, which the built-in MoE then calls as its fused one.
        workspace = _fin.FinalizeTransportWorkspace(None, model.layers[0].mapping, transport)
        setattr(model, ATTRIBUTE, workspace)
    else:
        workspace = _fin.FinalizeTransportWorkspace(legacy, legacy._mapping, transport)
    if wide:
        workspace.serve_wide_calls(legacy._mapping)
    for layer in model.layers:
        setattr(layer.feed_forward, ATTRIBUTE, workspace)
    # The installed layout's token range (flat finalize: TP8_MAX_TOKENS on a TP8 workspace).
    _fin.log_once_enabled(len(model.layers), transport, wide, workspace.max_tokens)
    return workspace
