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
    from .modeling import ModelingV2MuseSparkOpen816bA42bNvfp4Sm103Tep8


def load(
    model: "ModelingV2MuseSparkOpen816bA42bNvfp4Sm103Tep8",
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
    upper half, which the prologue's routed kernel places onto (``half=True``).

    Then ``hot_replicas`` (``hot_replicas.install``: hooks only, at tp 4; the copies are
    gathered on the first forward of a deployment that serves 33..512-row decode steps),
    then, with ``prefill_cutedsl_experts`` on Rubin (sm107) at tp 4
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
    ``context_fp8_attn_gather``'s gather; collective).
    """
    split = _shared_ep_bf16_ring(text_model, plan)
    if split is not None:
        # shared EP (knob): owner-only window on the NVFP4 layers (their decode runs on the shared stack), the
        # balanced ring window on the BF16 layers, as TEP8 serves them
        _install_owner_window(split[0], mapping, plan)
        _install_ring_buddy(split[1], mapping, plan)
    elif plan.enabled("replicated_experts"):
        _install_ring_buddy(text_model, mapping, plan)
    elif plan.enabled("persistent_experts") or plan.enabled("bf16_routed_experts"):
        _install_owner_window(text_model, mapping, plan)
    if os.environ.get("MUSESPARK_OPEN_TEP8_ONLINE_REPLICAS", "").strip() == "1":
        # Opt-in: online expert replicas in place of the ring buddy (replicated_experts must be off);
        # after the owner-window install, whose hooks it wraps and whose stacks it re-points.
        from .kernels.replicated_experts import online_replicas as _online_replicas

        _online_replicas.install(text_model, mapping, plan)
    if plan.enabled("hot_replicas"):
        from .kernels.replicated_experts import hot_replicas as _hot_replicas

        # After the owner-window install, whose expert and routing hooks it wraps.
        _hot_replicas.install(text_model, mapping)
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
    if os.environ.get("MUSESPARK_OPEN_TEP8_SHARED_EP_GROUPS", "").strip() not in ("", "0", "1"):
        from .kernels.shared_ep import install as _shared_ep

        # Off by default; last, so its MoE class sits in front of every expert path above.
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
    """With shared EP and ``MUSESPARK_OPEN_TEP8_SHARED_EP_BF16_RING=1`` (default off; ``replicated_experts``
    dropped, an owner-window path planned): (NVFP4 layers, other MoE layers) as two layer views, else None."""
    if (
        os.environ.get("MUSESPARK_OPEN_TEP8_SHARED_EP_BF16_RING", "").strip() != "1"
        or os.environ.get("MUSESPARK_OPEN_TEP8_SHARED_EP_GROUPS", "").strip() in ("", "0", "1")
        or plan.enabled("replicated_experts")
        or not (plan.enabled("persistent_experts") or plan.enabled("bf16_routed_experts"))
    ):
        return None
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


def _install_ring_buddy(text_model, mapping, plan: "_dispatch.Plan") -> None:
    """``install_loaded_features``'s ``replicated_experts`` install."""
    from .kernels.replicated_experts import ring_buddy as _ring_buddy

    extra = {"persistent": True} if plan.enabled("persistent_experts") else {}
    if plan.enabled("wide_persistent_experts"):
        # As _install_owner_window does: the persistent kernel's wide build serves the 9..16-row calls
        # over the ring-buddy stack's 64-expert window (the image passes it only there).
        from .ops.moe import persistent_experts as _persistent

        extra["persistent_rows"] = _persistent.WIDE_MAX_ROWS
    if plan.enabled("three_window_placement"):
        # Three ring windows at tp 8, four at tp 16 (``ring_buddy.MULTI_WINDOWS``).
        extra["windows"] = _ring_buddy.multi_windows(mapping) or 3
    if plan.enabled("bf16_routed_experts"):
        extra["bf16_unpacked"] = True
    batch_rows = _tep8_persistent_batch_rows(mapping, plan.enabled("persistent_experts"))
    if batch_rows:
        extra["persistent_rows"] = batch_rows
        extra["persistent_batch"] = True
    _ring_buddy.install(
        text_model,
        mapping,
        balance=True,
        static_from=_ring_buddy.BLOCK,
        **extra,
    )


#: TP8 only, default off: the largest stacked NVFP4 expert call (9..32 rows: decode steps of
#: two to four requests at K = 7) that the persistent expert kernel serves on its batch builds
#: (``ops/moe/persistent_experts.BATCH_NTOKS``) over the ring-buddy stack's 64-expert window,
#: instead of TRTLLM-gen's (prerouted) call. Unset or empty: TRTLLM-gen serves every stacked
#: call above 8 rows, as before. Each served expert row is bitwise TRTLLM-gen's.
PERSISTENT_BATCH_ROWS_ENV = "MUSESPARK_OPEN_TEP8_PERSISTENT_EXPERTS_MAX_ROWS"


def _tep8_persistent_batch_rows(mapping, persistent: bool) -> int:
    """``PERSISTENT_BATCH_ROWS_ENV``'s row bound for this install, or 0 (off).

    Read here, at the ring-buddy install, on every rank alike (the role's env). It takes
    effect at tp 8 with ``persistent_experts`` planned; elsewhere it warns and does nothing.
    Calls above the ring-buddy cap (``MUSESPARK_OPEN_TEP8_RING_BUDDY_MAX_ROWS``) never reach
    the stacked path, so the batch builds serve 9..min(bound, cap).

    Raises:
        ValueError: a value that is not an integer in ``9 .. BATCH_MAX_ROWS``.
    """
    raw = os.environ.get(PERSISTENT_BATCH_ROWS_ENV, "").strip()
    if not raw:
        return 0
    from tensorrt_llm.logger import logger

    from .ops.moe import persistent_experts as _persistent

    try:
        rows = int(raw)
    except ValueError:
        rows = -1
    if not _persistent.MAX_ROWS < rows <= _persistent.BATCH_MAX_ROWS:
        raise ValueError(
            f"[musespark_open] {PERSISTENT_BATCH_ROWS_ENV}={raw!r}: the persistent expert "
            f"kernel's batch builds serve stacked calls of {_persistent.MAX_ROWS + 1}.."
            f"{_persistent.BATCH_MAX_ROWS} rows; give the largest such call"
        )
    tp = getattr(mapping, "tp_size", None)
    if tp != 8 or not persistent:
        logger.warning(
            f"[musespark_open] {PERSISTENT_BATCH_ROWS_ENV}={raw} has no effect here: it serves "
            f"tep8 with persistent_experts planned (got tp {tp}, persistent_experts {persistent})"
        )
        return 0
    builds = sorted(
        {n for n in _persistent.BATCH_NTOKS if n < rows} | {_persistent.batch_ntok(rows)}
    )
    logger.info(
        f"[musespark_open] persistent_experts: {PERSISTENT_BATCH_ROWS_ENV}={raw}: the NVFP4 "
        f"layers' stacked calls of {_persistent.MAX_ROWS + 1}..{rows} rows on the 64-expert "
        f"ring-buddy window run the persistent expert kernel's batch builds "
        f"({', '.join(f'{n} columns' for n in builds)}) instead of TRTLLM-gen"
    )
    return rows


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
    if plan.enabled("wide_persistent_experts"):
        from .ops.moe import persistent_experts as _persistent

        extra["persistent_rows"] = _persistent.WIDE_MAX_ROWS
    if plan.enabled("bf16_routed_experts"):
        extra["bf16_unpacked"] = True
    if plan.enabled("half_window_experts"):
        extra["half"] = True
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

        _replicated_embedding.install(text_model, mapping)
    if plan.enabled("model_boundary"):
        # After replicated_embedding, whose table it gathers from. Collective (agreed refusal).
        from .kernels.boundary_early_release import triggers as _pdl_triggers
        from .kernels.model_boundary import boundary as _model_boundary

        _model_boundary.install(text_model, _pdl_triggers.capture_layers(text_model), mapping)
