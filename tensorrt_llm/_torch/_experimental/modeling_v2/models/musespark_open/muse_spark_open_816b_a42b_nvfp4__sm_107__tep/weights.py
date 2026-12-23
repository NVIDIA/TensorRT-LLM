# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The weights this target expects: the Muse Spark Open NVFP4 checkpoint as the built-in model loads it.

The target's module tree is the built-in model's, so the built-in loader maps
every checkpoint tensor -- the open-format renames, the stacked NVFP4 experts and
their scales, the head-interleaved query and output-gate projection, and the
perception towers when they are built. The drafter's weights come from the
``speculative_model`` checkpoint through the built-in draft loader, not from here.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any, Dict, Optional, Tuple

from tensorrt_llm._torch.models.modeling_musespark_open import MuseSparkOpenModel
from tensorrt_llm._torch.models.modeling_musespark_open_omni import (
    MuseSparkOpenOmniForConditionalGeneration,
)

from . import dispatch as _tp_agreement

if TYPE_CHECKING:
    from . import dispatch as _dispatch
    from .modeling import ModelingV2MuseSparkOpen816bA42bNvfp4Sm107Tep


def load(
    model: "ModelingV2MuseSparkOpen816bA42bNvfp4Sm107Tep",
    weights: Any,
    weight_mapper: Optional[Any] = None,
) -> Dict[str, int]:
    """Load the checkpoint ``weights`` into ``model`` with the built-in loader.

    Returns the built-in loader's key-accounting summary.
    """
    return MuseSparkOpenOmniForConditionalGeneration.load_weights(model, weights, weight_mapper)


def install_loaded_features(
    text_model: MuseSparkOpenModel,
    mapping,
    plan: "_dispatch.Plan",
    compute_capability: Optional[Tuple[int, int]] = None,
) -> None:
    """Install the plan's expert paths on a text model whose weights are final.

    ``replicated_experts``: ``ring_buddy.install`` (collective over the TP
    group), balanced. Imports ``ring_buddy`` only when an expert path is planned;
    without one this installs no expert path. With ``persistent_experts`` the install
    routes the NVFP4 layers' stacked calls to the persistent expert kernel
    (``persistent=True``; the keyword is passed only then), with
    ``three_window_placement`` it stacks a third ring window on those
    layers (``windows=3``, likewise passed only then), and with
    ``bf16_routed_experts`` the BF16 layers' stacked calls take unpacked
    routing (``bf16_unpacked=True``; likewise passed only then).

    Without ``replicated_experts``, ``persistent_experts`` and ``bf16_routed_experts``
    are installed on the owner-only window (``_install_owner_window``: no
    replication, every expert on its owner), at tp 4 or tp 8; with
    ``half_window_experts`` (tp 4) the NVFP4 layers also stack the ring predecessor's
    upper half, which the prologue's routed kernel places onto (``half=True``); with
    ``batch_half_window_experts`` its flow also places the 33..64-row decode calls
    (``half_max_rows``), whose 96-expert tactic is pinned at 40..64 rows
    (``decode_expert_tactics.pin_half_batch_steps``).

    Then ``hot_replicas`` (``hot_replicas.install``: hooks only, at tp 4; the copies are
    gathered on the first forward of a deployment that serves 33..512-row decode steps),
    then ``expert_tactic_pin`` (``expert_tactic_pin.install``: a host-side check around every
    NVFP4 layer's expert forward that pins the 512..1023-row calls' tactic after the tuning
    pass; agreed over the TP group), then, with ``prefill_cutedsl_experts`` on Rubin (sm107) at tp 4
    (``prefill_cutedsl_experts.serves`` of ``compute_capability``, the device's; None
    installs it nowhere), ``prefill_cutedsl_experts`` (``prefill_cutedsl_experts.install``: the
    4096..8192-row expert calls of the NVFP4 layers on the Rubin CuTe DSL GEMMs),
    then ``early_expert_ids`` (``early_ids.install``, on the layers just installed),
    then ``pool_into_route`` (``DirectPool.install_sites``, whose routed kernel
    variants carry the placement and the early expert ids), each collective over the
    TP group, then ``next_qkv_prefetch``'s wrapper around every hooked layer's
    expert forward (``prefetch.wrap_expert_forwards``, outermost, so it sees
    whichever expert call the paths above installed), and last, with the lossy
    ``context_fp8_dense`` lever, ``context_fp8_dense.install`` (FP8 copies of the dense
    projections for the large context calls, at the lever's parameters, with
    ``context_fp8_attn_gather``'s gather; collective), and after it, with the lossy
    ``decode_qkv_mxfp8`` lever, ``decode_qkv_mxfp8.install`` (the published decode steps'
    QKV projections on those copies; collective).
    """
    split = _shared_ep_bf16_ring(text_model, plan)
    if split is not None:
        # shared_ep with MUSESPARK_OPEN_TEP8_SHARED_EP_BF16_RING=1: the owner-only window on the NVFP4 layers
        # (their decode runs on the shared stack), the ring window on the BF16 layers
        _install_owner_window(split[0], mapping, plan)
        _install_ring_buddy(split[1], mapping, plan)
        # MUSESPARK_OPEN_TEP8_SHARED_EP_BF16_RING_WIDE (default off): the wide row cap on the BF16 split only
        _shared_ep_bf16_ring_wide(split[1])
    elif os.environ.get("MUSESPARK_OPEN_TEP8_SHARED_EP_BF16_RING_WIDE", "").strip():
        raise ValueError(
            "[musespark_open] MUSESPARK_OPEN_TEP8_SHARED_EP_BF16_RING_WIDE needs the shared-EP BF16 ring split "
            "(MUSESPARK_OPEN_TEP8_SHARED_EP_BF16_RING=1 or 2, shared EP on, an owner-window path)"
        )
    elif plan.enabled("replicated_experts"):
        _install_ring_buddy(text_model, mapping, plan)
    elif plan.enabled("persistent_experts") or plan.enabled("bf16_routed_experts"):
        _install_owner_window(text_model, mapping, plan)
    if plan.enabled("hot_replicas"):
        from .kernels.replicated_experts import hot_replicas as _hot_replicas

        # After the owner-window install, whose expert and routing hooks it wraps.
        _hot_replicas.install(text_model, mapping, pin_l061=plan.enabled("l061_tile32_pin"))
    if plan.enabled("expert_tactic_pin"):
        from .kernels.expert_tactic_pin import pin as _expert_tactic_pin

        # After the expert paths above, whose expert forwards it wraps with a host-side cache
        # check only. Its refusals (device capability, no NVFP4 window) are agreed over the TP
        # group.
        tactic = (
            plan.param("expert_tactic_pin", "TILE_N"),
            plan.param("expert_tactic_pin", "CONFIG"),
        )
        _tp_agreement.agreed_install(
            mapping, lambda: _expert_tactic_pin.install(text_model, tactic, compute_capability)
        )
    if plan.enabled("row_owner_moe"):
        from .kernels.row_owner_moe import island as _row_owner_moe

        # The island's weight-dependent refusals (NVFP4 TRTLLM experts on every island layer,
        # the fused pre-expert quantization's global scale), agreed over the TP group.
        owner_island = getattr(text_model, "_row_owner_moe", None)
        if owner_island is None:
            raise ValueError(
                "[musespark_open] row_owner_moe is planned but the model shell built no island"
            )
        _tp_agreement.agreed_install(
            mapping, lambda: _row_owner_moe.check_loaded(text_model, owner_island.max_rows)
        )
        # The receive buffers the shell's meta-device construction left on ``meta``.
        _tp_agreement.agreed_install(
            mapping, owner_island.materialize, refusals=(RuntimeError, ValueError)
        )
    if plan.enabled("early_route_tables"):
        from .kernels.early_route_tables import route as _early_route_tables

        # After the expert paths above: it hooks the layers' routing, MoE preparation and op
        # backend, not their expert forwards. Its refusals (no table or prerouted op in this
        # build, no NVFP4 64-expert window) are agreed over the TP group.
        min_rows = plan.param("early_route_tables", "MIN_ROWS")
        max_rows = plan.param("early_route_tables", "MAX_ROWS")
        _tp_agreement.agreed_install(
            mapping, lambda: _early_route_tables.install(text_model, min_rows, max_rows)
        )
    if plan.enabled("prefill_cutedsl_experts"):
        from .kernels.prefill_cutedsl_experts import install as _prefill_cutedsl

        serves = compute_capability is not None and _prefill_cutedsl.serves(
            compute_capability, mapping.tp_size
        )
        if serves:
            # After the expert paths above, whose expert forwards it wraps for the large
            # prefill calls only.
            _prefill_cutedsl.install(text_model, mapping)
        plan.installed(
            "prefill_cutedsl_experts",
            serves,
            f"written for sm107 at tp 4, not {compute_capability} at tp {mapping.tp_size}",
        )
    if plan.enabled("early_expert_ids"):
        _install_early_expert_ids(text_model, mapping)
    if plan.enabled("pool_into_route"):
        pool_direct = getattr(text_model, "_pool_direct", None)
        if pool_direct is None:
            raise ValueError(
                "[musespark_open] pool_into_route is planned but the model shell built no direct pool "
                "transport"
            )
        pool_direct.install_sites(text_model, mapping)
    if plan.enabled("next_qkv_prefetch"):
        from .kernels.next_qkv_prefetch import prefetch as _qkv_prefetch

        _qkv_prefetch.wrap_expert_forwards(text_model)
    if plan.enabled("context_fp8_dense"):
        from .kernels.context_fp8_dense import install as _context_fp8_dense

        # Lossy, on only by its knob; the dense projections' BF16 weights are untouched.
        gather = plan.enabled("context_fp8_attn_gather")
        names = _context_fp8_dense.install(
            text_model,
            mapping,
            compute_capability,
            min_rows=plan.param("context_fp8_dense", "MIN_ROWS"),
            projections=plan.param("context_fp8_dense", "PROJECTIONS"),
            gather=gather,
        )
        plan.installed("context_fp8_dense", bool(names), "no projection got an MXFP8 copy")
        if gather:
            plan.installed(
                "context_fp8_attn_gather",
                "qkv" in names,
                "the QKV projection keeps BF16 here, so its input is gathered in BF16",
            )
    if plan.enabled("decode_qkv_mxfp8"):
        from .kernels.decode_qkv_mxfp8 import install as _decode_qkv_mxfp8

        # Lossy, on only by its knob; after context_fp8_dense, whose QKV copies it reads.
        # Its refusals are agreed over the TP group and raise: the knob asked for it.
        _decode_qkv_mxfp8.install(text_model, mapping, compute_capability)
    if os.environ.get("MUSESPARK_OPEN_TEP8_SHARED_EP_GROUPS", "").strip() not in ("", "0", "1"):
        from .kernels.shared_ep import install as _shared_ep

        # Off by default; last, so its MoE class sits in front of every expert path above. Collective over the
        # shared expert-parallel domain (every rank of every group).
        _shared_ep.install(text_model, mapping)
    if os.environ.get("MUSESPARK_OPEN_ROUTE_REPLAY", "").strip():
        from .kernels.shared_ep import replay as _route_replay

        # Off by default: replayed real routing for performance A/B runs (either arm; changes outputs).
        _route_replay.install(mapping)
    if os.environ.get("MUSESPARK_OPEN_TEP8_SHARED_EP_STATS", "").strip():
        from .kernels.shared_ep import stats as _shared_ep_stats

        # Off by default: per-rank placement counts for A/B runs (either arm).
        _shared_ep_stats.install(mapping)


def _shared_ep_bf16_ring(text_model, plan: "_dispatch.Plan"):
    """With shared_ep and ``MUSESPARK_OPEN_TEP8_SHARED_EP_BF16_RING=1`` (default off; ``replicated_experts``
    dropped, an owner-window path planned): (NVFP4 layers, other MoE layers) as two layer views, else None.

    ``=2`` (default off): the same split with ``replicated_experts`` kept on, so the BF16 layers keep the TP8 ring
    and the levers built on it (``three_window_placement``, ``tep8_ring_buddy_wide`` / ``_pdl``,
    ``tep8_tile_placement`` with its BF16 costs), as a 2xTEP8 deployment runs them; the NVFP4 layers stay on the
    owner-only window their shared stacks are gathered from. Layer-fused paths that would run an NVFP4 layer's MoE
    outside the shared class are refused."""
    mode = os.environ.get("MUSESPARK_OPEN_TEP8_SHARED_EP_BF16_RING", "").strip()
    if (
        mode not in ("1", "2")
        or os.environ.get("MUSESPARK_OPEN_TEP8_SHARED_EP_GROUPS", "").strip() in ("", "0", "1")
        or plan.enabled("replicated_experts") != (mode == "2")
        or not (plan.enabled("persistent_experts") or plan.enabled("bf16_routed_experts"))
    ):
        return None
    if mode == "2":
        fused = [
            name for name in ("megakernel", "row_owner_moe", "hot_replicas") if plan.enabled(name)
        ]
        if fused:
            raise ValueError(
                "[musespark_open] shared_ep: MUSESPARK_OPEN_TEP8_SHARED_EP_BF16_RING=2 runs every NVFP4 decode MoE "
                f"on the shared class; turn off {', '.join(fused)}"
            )
    import types

    from .kernels.replicated_experts.ring_buddy import expert_format

    nvfp4, other = [], []
    for layer in text_model.layers:
        try:
            fmt = expert_format(layer.feed_forward)
        except (AttributeError, TypeError):  # not an expert leaf: the ring install skips it
            fmt = None
        (nvfp4 if fmt == "nvfp4" else other).append(layer)
    return types.SimpleNamespace(layers=nvfp4), types.SimpleNamespace(layers=other)


def _shared_ep_bf16_ring_wide(view) -> None:
    """``MUSESPARK_OPEN_TEP8_SHARED_EP_BF16_RING_WIDE=<rows>`` (default off): the BF16 split's balanced TEP8
    ring-buddy layers (``view``, just installed by ``_install_ring_buddy``) serve decode calls of up to ``rows`` rows on
    the balanced two-window stack instead of the stock call above ``ring_buddy.MAX_ROWS`` (16): the row cap the
    ``tep8_ring_buddy_wide`` lever sets through ``ring_buddy.configure(tep8_max_rows=...)``, which ``_State`` reads
    once at construction into ``max_rows``; the stacked call and the routing patch read ``state.max_rows`` per call.
    The lever's other effects do not reach a BF16 call (they act on table-writing placements only, and a BF16 call
    writes no tables). Only the BF16 states get the cap; NVFP4 states are never touched."""
    raw = os.environ.get("MUSESPARK_OPEN_TEP8_SHARED_EP_BF16_RING_WIDE", "").strip()
    if not raw:
        return
    from tensorrt_llm.logger import logger

    from .kernels.replicated_experts import ring_buddy as _ring_buddy

    rows = int(raw)
    if not 0 < rows <= _ring_buddy.TEP8_PREROUTED_MAX_ROWS:
        raise ValueError(
            f"[musespark_open] MUSESPARK_OPEN_TEP8_SHARED_EP_BF16_RING_WIDE={rows} is outside "
            f"1..{_ring_buddy.TEP8_PREROUTED_MAX_ROWS} (ring_buddy_assign's one program)"
        )
    widened, kept = [], []
    for layer in view.layers:
        state = getattr(getattr(layer, "feed_forward", None), "_replicated_experts", None)
        if state is None:
            continue
        if state.kind != "bf16":
            raise ValueError(
                f"[musespark_open] BF16_RING_WIDE: the BF16 split holds a {state.kind} ring-buddy layer; refusing"
            )
        idx = getattr(layer, "layer_idx", len(widened) + len(kept))
        if state.half or state.block != 32:
            kept.append(idx)  # the cap applies to non-half TEP8 (32-expert block) states only
            continue
        state.max_rows = rows
        widened.append(idx)
    if not widened:
        raise ValueError(
            "[musespark_open] BF16_RING_WIDE: no balanced TEP8 BF16 ring-buddy layer to widen"
        )
    logger.info(
        f"[musespark_open] shared_ep BF16_RING_WIDE: BF16 layers {widened} place decode calls of up to {rows} rows "
        f"on the balanced two-window stack; kept {kept}"
    )


def persistent_rows_for(
    persistent: bool, wide: bool, pex_tile8: bool, compact_max_rows: int, wide_max_rows: int
) -> Optional[int]:
    """The ``persistent_rows`` the expert install passes ``ring_buddy.install`` (None: its default, 8).

    ``persistent_experts`` with its per-slot compacted build serves every call up to ``compact_max_rows``
    (17..64 rows on ``persistent_experts_compact16``), except where the tile-8 pex band
    (``MUSESPARK_OPEN_TEP8_PEX_EXPERTS``, 9..64 rows, with P-A'1K's in-kernel finalize when armed) serves the
    17..64-row calls: those calls need the prerouted meta that only a non-persistent call builds, so with pex on
    the persistent kernel keeps its 1..8-row band (and the wide build's 9..16 rows under
    ``wide_persistent_experts``), as before compact16. Otherwise ``wide_persistent_experts`` passes
    ``wide_max_rows``.
    """
    if persistent and not pex_tile8:
        return compact_max_rows
    if wide:
        return wide_max_rows
    return None


def _persistent_rows(plan: "_dispatch.Plan") -> Optional[int]:
    """``persistent_rows_for`` on this plan and process (``pex_experts.MODE`` is read at import), for the
    ``replicated_experts`` (TEP8 ring-buddy) install, where the tile-8 pex band runs."""
    persistent = plan.enabled("persistent_experts")
    wide = plan.enabled("wide_persistent_experts")
    if not (persistent or wide):
        return None
    from .ops.moe import persistent_experts as _persistent
    from .ops.moe import pex_experts as _pex

    return persistent_rows_for(
        persistent, wide, bool(_pex.MODE), _persistent.COMPACT_MAX_ROWS, _persistent.WIDE_MAX_ROWS
    )


def _install_ring_buddy(text_model, mapping, plan: "_dispatch.Plan") -> None:
    """``install_loaded_features``'s ``replicated_experts`` install."""
    from .kernels.replicated_experts import ring_buddy as _ring_buddy

    extra = {"persistent": True} if plan.enabled("persistent_experts") else {}
    rows = _persistent_rows(plan)
    if rows is not None:
        extra["persistent_rows"] = rows
    if plan.enabled("three_window_placement"):
        extra["windows"] = 3
    if plan.enabled("bf16_routed_experts"):
        extra["bf16_unpacked"] = True
    _ring_buddy.install(
        text_model,
        mapping,
        balance=True,
        static_from=_ring_buddy.BLOCK,
        **extra,
    )


def _install_owner_window(text_model, mapping, plan: "_dispatch.Plan") -> None:
    """``persistent_experts`` / ``bf16_routed_experts`` without ``replicated_experts``.

    ``ring_buddy.install(windows=1)``: every MoE layer's stacked calls run over the
    rank's own expert block (64 experts at tp 4, 32 at tp 8) with owner-only ids;
    nothing is replicated. Collective over the TP group (its refusals are agreed).

    Raises:
        ValueError: at a tensor-parallel size other than 4 or 8, or for any
            refusal of the install (on every rank alike).
    """
    tp = int(getattr(mapping, "tp_size", 0) or 0)
    if tp == 4:
        # One tray: the owner-only window is the served expert path (a second ring
        # window would cost about 113 GiB per rank).
        pass
    elif tp == 8:
        # The tp 8 composition serves replicated_experts; this window serves plans
        # that leave it out.
        pass
    else:
        raise ValueError(
            "[musespark_open] persistent_experts / bf16_routed_experts on the owner-only expert window "
            f"are written for tp 4 and tp 8, not tp {tp}"
        )
    from .kernels.replicated_experts import ring_buddy as _ring_buddy

    extra = {"persistent": True} if plan.enabled("persistent_experts") else {}
    if plan.enabled("persistent_experts"):
        # The persistent kernel's per-slot compacted build serves every call up to its row limit.
        from .ops.moe import persistent_experts as _persistent

        extra["persistent_rows"] = _persistent.COMPACT_MAX_ROWS
    elif plan.enabled("wide_persistent_experts"):
        from .ops.moe import persistent_experts as _persistent

        extra["persistent_rows"] = _persistent.WIDE_MAX_ROWS
    if plan.enabled("bf16_routed_experts"):
        extra["bf16_unpacked"] = True
    if plan.enabled("half_window_experts"):
        extra["half"] = True
        if plan.enabled("batch_half_window_experts"):
            from .ops.moe import decode_expert_tactics as _decode_tactics

            # batch_half_window_experts: the half flow places the 33..64-row calls too.
            extra["half_max_rows"] = _ring_buddy.HALF_BATCH_MAX_ROWS
            _decode_tactics.pin_half_batch_steps()
    _ring_buddy.install(text_model, mapping, balance=False, windows=1, **extra)


def _install_early_expert_ids(text_model, mapping) -> None:
    """``early_expert_ids``: the persistent expert kernel's early start, on the layers the
    expert install just patched (needs their stacks and the persistent kernel's workspace)."""
    from .kernels.early_expert_ids import early_ids as _early_experts

    def install_early_ids():
        if _early_experts.install(text_model) == 0:
            raise ValueError(
                "[musespark_open] early_expert_ids installed the early expert ids on no layer "
                "(see its warning above)"
            )

    # Agreed over the TP group (replicated_embedding's collectives follow): a
    # refusal, none installed (no layer runs the prologue's routed kernel into the
    # persistent expert kernel with PDL on), or a failed compile of the persistent
    # kernel's early-ids variant.
    _tp_agreement.agreed_install(mapping, install_early_ids, (ValueError, RuntimeError))


def install_embedding_features(
    text_model: MuseSparkOpenModel, mapping, plan: "_dispatch.Plan"
) -> None:
    """Install ``replicated_embedding`` on a text model whose weights are final.

    ``replicated_embedding.install`` is collective over the TP group. Imports
    ``replicated_embedding`` only when it is planned; otherwise this does nothing.
    """
    if plan.enabled("replicated_embedding"):
        from .kernels.replicated_embedding import embedding as _replicated_embedding

        _replicated_embedding.install(
            text_model, mapping, context_rows=plan.enabled("context_embedding_replicated")
        )
    if plan.enabled("model_boundary"):
        # After replicated_embedding, whose table it gathers from. Collective (agreed refusal).
        from .kernels.boundary_early_release import triggers as _pdl_triggers
        from .kernels.model_boundary import boundary as _model_boundary

        asked = bool(int(plan.param("hop_entry_trigger", "INPUT_BOUNDARY") or 0))
        entry = asked and plan.enabled("hop_entry_trigger")
        if asked and not entry:
            from tensorrt_llm.logger import logger

            logger.error(
                "[musespark_open] MUSESPARK_OPEN_LEVER_HOP_ENTRY_TRIGGER__INPUT_BOUNDARY is set, "
                "but hop_entry_trigger is off: the input boundary keeps its exit trigger"
            )
        _model_boundary.install(
            text_model, _pdl_triggers.capture_layers(text_model), mapping, entry_trigger=entry
        )
