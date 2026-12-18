# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The construct-hook installs of a composition, on the built-in text model.

``adopt_model`` runs the installers of ``CONSTRUCT_INSTALLERS`` whose fast path the plan
carries, in that tuple's order, before the core is re-classed. The order is fixed: the
attention paths on every layer (the prep, the norm-gate bands, then on the global layers the
split-KV decode path, the die-local path that wraps it, and the context route), then the MoE
paths on the NVFP4 layers (the flat chain first, then the steps it hands to the router, top-8,
quant, overlap and finalize ops), then the dense projections' ``Linear`` re-class
(``dense_gemm_table``). ``adopt_head`` then runs ``HEAD_INSTALLERS`` on the causal LM (the
logits-processor re-class, ``fused_softcap``). The communication re-class of every layer's
``experts.comm`` (``a2a_decode`` / ``a2a_context_combine``) and the vocab-parallel head are
load-hook paths (``weights.LOAD_INSTALLERS``): they need the loaded weights and real device
memory. No installer creates a stream or an event: ``router_pool_overlap`` uses the built-in
module's own side stream. Each installer checks every layer before it adopts any, so a refusal
leaves the model untouched, and agrees its refusal over the eight ranks
(``dispatch.agreed_install``).

The attention fast paths re-class every layer's built-in ``MuseSparkOpenAttention`` as
``attention.Dep8Attention`` and set one attribute per path on the layers it applies to; the
op modules are imported here, inside the installers, so the target imports without a GPU.
"""

from __future__ import annotations

from typing import Any, Callable, Optional, Tuple

import torch

from tensorrt_llm._torch.models.modeling_musespark_open import MuseSparkOpenModel
from tensorrt_llm.logger import logger

from . import dispatch as _dispatch
from .decoder import install_dwdp_joins
from .dwdp_moe import install_dwdp_moe
from .dwdp_routing import install_dwdp_routing


def _mapping(model: MuseSparkOpenModel) -> Any:
    """The model's mapping, whose TP group is all eight ranks under attention DP (the group
    every install refusal is agreed over); None for a stand-in without one."""
    mapping = getattr(getattr(model, "model_config", None), "mapping", None)
    if mapping is None and len(getattr(model, "layers", ())):
        mapping = getattr(model.layers[0], "mapping", None)
    return mapping


def _attentions(model: MuseSparkOpenModel) -> list:
    return [layer.self_attn for layer in model.layers]


def install_preattn_prep(
    model: MuseSparkOpenModel, plan: "_dispatch.Plan", compute_capability=None
) -> Any:
    """``preattn_prep``: every layer's pre-attention prep runs as the catalog ``preattn_prep``.

    Every layer is checked before any is re-classed, and the refusal is agreed over the
    eight ranks. Returns the op.

    Raises:
        ValueError: if a layer's prep is not the chain the op reproduces, or the built-in
            prep does not run the kernels it reproduces (agreed over the TP group).
    """
    from tensorrt_llm._torch._experimental.modeling_v2.catalog.attention.preattn_prep import (
        preattn_prep,
    )
    from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl

    from .attention import Dep8Attention, builtin_prep_kernel_mismatch

    attentions = _attentions(model)

    def install():
        mismatch = builtin_prep_kernel_mismatch()
        if mismatch is not None:
            raise ValueError(
                f"{_dispatch.TAG} dep8 preattn_prep reproduces flashinfer's CuTe-DSL RMSNorm and "
                f"cos/sin-cache RoPE, which the built-in prep does not run here: {mismatch}"
            )
        refusals = [
            f"layer {a.layer_idx}: {why}"
            for a in attentions
            if (why := Dep8Attention.prep_refusal(a)) is not None
        ]
        if refusals:
            raise ValueError(
                f"{_dispatch.TAG} dep8 preattn_prep cannot replace the prep of "
                + "; ".join(refusals)
            )
        pdl = bool(get_env_enable_pdl())
        for attention in attentions:
            Dep8Attention.adopt(attention)
            attention._d8_prep = preattn_prep
            attention._d8_pdl = pdl
        return preattn_prep

    op = _dispatch.agreed_install(_mapping(model), install)
    logger.info(
        f"{_dispatch.TAG} dep8 preattn_prep installed: the pre-attention prep of all "
        f"{len(attentions)} layers runs as the catalog preattn_prep (one launch, bitwise the "
        "built-in unfused prep) on projections of 1 to "
        f"{_attention_module().PREP_MAX_ROWS} rows"
    )
    return op


def install_attention_norm_gate(
    model: MuseSparkOpenModel, plan: "_dispatch.Plan", compute_capability=None
) -> Any:
    """``attention_norm_gate``: every layer's output norm + gate runs as ``norm_gate_retiled``
    (1..128 rows) or ``rmsnorm_gate`` (above), the built-in model's two bands, bitwise.

    Every layer is checked before any is re-classed; the refusal is agreed over the TP group.
    Returns the two ops.

    Raises:
        ValueError: if a layer's output gate is not the one the ops reproduce.
    """
    from .attention import Dep8Attention
    from .ops.attention.norm_gate_retiled import norm_gate_retiled
    from .ops.attention.rmsnorm_gate import rmsnorm_gate

    attentions = _attentions(model)

    def install():
        refusals = [
            f"layer {a.layer_idx}: {why}"
            for a in attentions
            if (why := Dep8Attention.norm_gate_refusal(a)) is not None
        ]
        if refusals:
            raise ValueError(
                f"{_dispatch.TAG} dep8 attention_norm_gate cannot replace the output gate of "
                + "; ".join(refusals)
            )
        for attention in attentions:
            Dep8Attention.adopt(attention)
            attention._d8_norm_gate = (norm_gate_retiled, rmsnorm_gate)
        return norm_gate_retiled, rmsnorm_gate

    ops = _dispatch.agreed_install(_mapping(model), install)
    logger.info(
        f"{_dispatch.TAG} dep8 attention_norm_gate installed: the output norm + gate of all "
        f"{len(attentions)} layers runs as norm_gate_retiled at 1..{_attention_module().NORM_GATE_SPLIT}"
        " rows and as rmsnorm_gate above (bitwise the built-in bands)"
    )
    return ops


def install_global_decode_splitkv(
    model: MuseSparkOpenModel, plan: "_dispatch.Plan", compute_capability=None
) -> Any:
    """``global_decode_splitkv``: the global (NoPE) layers' pure decode steps run the K/V append
    and the split-KV CuTe decode kernel (``kernels/global_decode_splitkv``).

    Installed on the global layers only; every one is checked before any is re-classed and
    the refusal is agreed over the TP group. Returns the global layers' indices.

    Raises:
        ValueError: if the model has no global layer or one cannot be served.
    """
    from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl

    from .attention import Dep8Attention
    from .kernels.global_decode_splitkv import decode as _decode
    from .ops.attention.decode_append_q8 import decode_append_q8
    from .ops.attention.global_decode_splitkv import P_LOG2_SCALE, global_decode_splitkv

    attentions = [a for a in _attentions(model) if not a.is_sliding]

    def install():
        if not attentions:
            raise ValueError(
                f"{_dispatch.TAG} dep8 global_decode_splitkv: the model has no global layer"
            )
        refusals = [
            f"layer {a.layer_idx}: {why}"
            for a in attentions
            if (why := Dep8Attention.type_refusal(a) or _decode.decode_refusal(a)) is not None
        ]
        if refusals:
            raise ValueError(
                f"{_dispatch.TAG} dep8 global_decode_splitkv cannot serve " + "; ".join(refusals)
            )
        pdl = bool(get_env_enable_pdl())
        for attention in attentions:
            Dep8Attention.adopt(attention)
            attention._d8_decode = _decode.LayerDecode(
                attention, decode_append_q8, global_decode_splitkv, pdl
            )
        return tuple(a.layer_idx for a in attentions)

    indices = _dispatch.agreed_install(_mapping(model), install)
    logger.info(
        f"{_dispatch.TAG} dep8 global_decode_splitkv installed: the pure decode steps of the "
        f"{len(indices)} global layers {list(indices)} run the K/V append and the split-KV CuTe "
        f"decode kernel (kv splits per batch size from SPLITS_BY_BATCH, fp8-P scale 2^{int(P_LOG2_SCALE)})"
    )
    return indices


def install_global_verify_split_kv(
    model: MuseSparkOpenModel,
    plan: "_dispatch.Plan",
    compute_capability=None,
    min_requests: Optional[int] = None,
) -> Any:
    """``global_verify_split_kv`` (a gen lever, ``gen_levers``: installed only when
    ``MUSESPARK_OPEN_DEP8_GEN_LEVERS`` names it, never from ``CONSTRUCT_INSTALLERS``): the global
    layers' pure decode (DFlash verify) steps run the built-in
    attention with its trtllm-gen decode FMHA call replaced by ``multi_request_split_kv``
    (``kernels/global_verify_split_kv``).

    Installed on the global layers only; every one is checked before any is adopted and the refusal is
    agreed over the TP group. Compiles the kernel builds the verify steps launch (E4M3 Q, device scales,
    both request builds) before any capture. Returns the global layers' indices.

    Raises:
        ValueError: if the model has no global layer, one cannot be served, or the decode FMHA call is
            not reachable.
    """
    from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl

    from .attention import Dep8Attention
    from .kernels.global_verify_split_kv import attention as _verify

    attentions = [a for a in _attentions(model) if not a.is_sliding]

    def install():
        if not attentions:
            raise ValueError(
                f"{_dispatch.TAG} dep8 global_verify_split_kv: the model has no global layer"
            )
        reachable = _verify.decode_reachable()
        refusals = [] if reachable is None else [reachable]
        refusals += [
            f"layer {a.layer_idx}: {why}"
            for a in attentions
            if (why := Dep8Attention.type_refusal(a) or _verify.layer_refusal(a)) is not None
        ]
        if refusals:
            raise ValueError(
                f"{_dispatch.TAG} dep8 global_verify_split_kv cannot serve " + "; ".join(refusals)
            )
        _verify.precompile_builds(bool(get_env_enable_pdl()))
        for attention in attentions:
            Dep8Attention.adopt(attention)
            attention._d8_verify = (
                _verify.LayerVerify()
                if min_requests is None
                else _verify.LayerVerify(min_requests=min_requests)
            )
        _verify.CENSUS.arm_exit_line()
        return tuple(a.layer_idx for a in attentions)

    indices = _dispatch.agreed_install(_mapping(model), install)
    logger.info(
        f"{_dispatch.TAG} dep8 global_verify_split_kv installed: the pure decode steps of "
        f"{_verify.MIN_REQUESTS if min_requests is None else max(2, int(min_requests))} or more "
        f"requests of the {len(indices)} global layers {list(indices)} run the built-in attention "
        "with its trtllm-gen decode FMHA replaced by multi_request_split_kv (16 KV heads, E4M3 Q + device "
        "scales, P scale-up 2^7)"
    )
    return indices


def install_swa_tc_decode(
    model: MuseSparkOpenModel,
    plan: "_dispatch.Plan",
    compute_capability=None,
    max_requests: Optional[int] = None,
) -> Any:
    """``swa_tc_decode`` (a gen lever, ``gen_levers``: installed only when ``MUSESPARK_OPEN_DEP8_GEN_LEVERS`` names
    it, never from ``CONSTRUCT_INSTALLERS``): the sliding-window layers' pure decode (DFlash verify) steps of
    ``MIN_REQUESTS`` .. ``max_requests`` (default ``MAX_REQUESTS``) requests run the built-in attention with its
    trtllm-gen decode FMHA call replaced by the tcgen05 kernel ``kernels/swa_tc_decode`` (``global_verify_split_kv``'s
    stand-in, the layer's ``_d8_verify``).

    Installed on the sliding-window layers only; every one is checked before any is adopted and the refusal is agreed
    over the TP group. Compiles the kernel before any capture. Returns the sliding-window layers' indices.

    Raises:
        ValueError: if the model has no sliding-window layer, one cannot be served, the GPU is not GB300 (sm_103),
            the decode FMHA call is not reachable, or ``max_requests`` is outside ``MIN_REQUESTS`` ..
            ``MAX_REQUESTS_LIMIT``.
    """
    from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl

    from .attention import Dep8Attention
    from .kernels.global_verify_split_kv import attention as _verify
    from .kernels.swa_tc_decode import attention as _swa

    attentions = [a for a in _attentions(model) if a.is_sliding]
    most = _swa.MAX_REQUESTS if max_requests is None else int(max_requests)
    if not _swa.MIN_REQUESTS <= most <= _swa.MAX_REQUESTS_LIMIT:
        raise ValueError(
            f"{_dispatch.TAG} dep8 swa_tc_decode: max_requests {most} outside "
            f"{_swa.MIN_REQUESTS}..{_swa.MAX_REQUESTS_LIMIT}"
        )

    def install():
        if not attentions:
            raise ValueError(
                f"{_dispatch.TAG} dep8 swa_tc_decode: the model has no sliding-window layer"
            )
        refusals = [
            why for why in (_verify.decode_reachable(), _swa.device_refusal()) if why is not None
        ]
        refusals += [
            f"layer {a.layer_idx}: {why}"
            for a in attentions
            if (why := Dep8Attention.type_refusal(a) or _swa.layer_refusal(a)) is not None
        ]
        if refusals:
            raise ValueError(
                f"{_dispatch.TAG} dep8 swa_tc_decode cannot serve " + "; ".join(refusals)
            )
        _swa.precompile_builds(bool(get_env_enable_pdl()))
        for attention in attentions:
            Dep8Attention.adopt(attention)
            attention._d8_verify = _swa.LayerSwaDecode(max_requests=most)
        _swa.CENSUS.arm_exit_line()
        return tuple(a.layer_idx for a in attentions)

    indices = _dispatch.agreed_install(_mapping(model), install)
    logger.info(
        f"{_dispatch.TAG} dep8 swa_tc_decode installed: the pure decode steps of {_swa.MIN_REQUESTS}..{most} "
        f"requests of the {len(indices)} sliding-window layers {list(indices)} run the built-in attention with its "
        "trtllm-gen decode FMHA replaced by SwaTcDecodeKernel (tcgen05, one CTA per request and KV-head pair, two per "
        "SM; E4M3 P after a 2^8 scale-up; accuracy-gated)"
    )
    return indices


def install_global_decode_dielocal(
    model: MuseSparkOpenModel, plan: "_dispatch.Plan", compute_capability=None
) -> Any:
    """``global_decode_dielocal``: each global layer's decode path becomes the die-local one, holding
    the layer's split-KV path (installed first: ``depends_on``) as its fallback.

    Builds and loads the kernel's JIT library and checks that both served kernels (``k2::k_attnK``
    without and with the L2 prefetch) are the measured builds (96 registers, no local memory) before
    any layer changes; the refusal is agreed over the TP group. Reads this GPU's board part number and
    chooses the prefetch distance (``board.board_choice``: 2 on class-A boards, 0 on class-B and
    unknown ones; a local choice, the output bits do not depend on it), which every layer's path and
    its boot self-test use. Then registers the path's engagement counter (``decode.ENGAGEMENT``) as a
    step observer of the co-located KV cache managers (``kv_slot_colocate.manager.STEP_OBSERVERS``).
    Returns the library's and the choice's description (logged per rank in the install line).

    Raises:
        ValueError: if a global layer has no split-KV path, or the library fails to build, load or
            match the measured kernel (agreed over the TP group).
    """
    from .kernels.global_decode_dielocal import board as _board
    from .kernels.global_decode_dielocal import decode as _dielocal
    from .kernels.global_decode_splitkv import decode as _splitkv
    from .kernels.kv_slot_colocate import manager as _colocate
    from .ops.attention._dielocal import library as _library
    from .ops.attention.decode_append_q8 import decode_append_q8
    from .ops.attention.global_decode_dielocal import global_decode_dielocal

    attentions = [a for a in _attentions(model) if not a.is_sliding]

    def install():
        missing = [
            a.layer_idx
            for a in attentions
            if not isinstance(getattr(a, "_d8_decode", None), _splitkv.LayerDecode)
        ]
        if not attentions or missing:
            raise ValueError(
                f"{_dispatch.TAG} dep8 global_decode_dielocal: global layers without the split-KV path: {missing}"
            )
        try:
            lib = _library.library()
        except Exception as error:  # a build or load failure on this rank, agreed below
            raise ValueError(
                f"{_dispatch.TAG} dep8 global_decode_dielocal: the library did not load: {error!r}"
            )
        wrong = _library.check_kernel(lib)
        if wrong is not None:
            raise ValueError(f"{_dispatch.TAG} dep8 global_decode_dielocal: {wrong}")
        choice = _board.board_choice()
        which, name = _library.KERNELS[choice.prefetch]
        for attention in attentions:
            attention._d8_decode = _dielocal.LayerDecodeDielocal(
                attention,
                attention._d8_decode,
                decode_append_q8,
                global_decode_dielocal,
                lib,
                prefetch=choice.prefetch,
            )
        regs, local, static, *_ = lib.kernel_info(which)
        return (
            f"library {lib.path.rsplit('/', 1)[-1]} (sources {lib.digest}), {name} {regs} registers, {local} B local, "
            f"{static} B static + {lib.dyn_smem} B dynamic shared memory; this GPU: {choice.describe()}"
        )

    described = _dispatch.agreed_install(_mapping(model), install)
    _dielocal.ENGAGEMENT.attach(_colocate.STEP_OBSERVERS)
    batches = sorted(_dielocal.ENGAGED_BATCHES)
    logger.info(
        f"{_dispatch.TAG} dep8 global_decode_dielocal installed: the pure decode steps of the "
        f"{len(attentions)} global layers {[a.layer_idx for a in attentions]} at batch {batches[0]}..{batches[-1]} "
        "run decode_append_q8 (BF16 queries) and the die-local kernel k_attnK (merge in its epilogue, one kernel "
        f"node per layer) on a co-located pool with valid die tables, else global_decode_splitkv; {described}"
    )
    return described


def install_context_gen_fmha(
    model: MuseSparkOpenModel, plan: "_dispatch.Plan", compute_capability=None
) -> Any:
    """``context_gen_fmha``: the global (NoPE) layers' pure context steps on a long prefix run the
    trtllm-gen generation kernel where the cost model predicts a gain (``kernels/context_gen_fmha``).

    Installed on the global layers only; every one is checked before any is re-classed, the
    route's engine entries are checked and flashinfer's trtllm-gen FMHA module is built and
    loaded here (not at the first routed call), and the refusal is agreed over the TP group.
    Returns the global layers' indices.

    Raises:
        ValueError: if the model has no global layer, one cannot be served, or the image
            lacks an entry of the route or cannot build its module.
    """
    from .attention import Dep8Attention
    from .kernels.context_gen_fmha import library as _library
    from .kernels.context_gen_fmha import route as _route
    from .ops.attention.context_gen_fmha import context_gen_fmha

    attentions = [a for a in _attentions(model) if not a.is_sliding]

    def install():
        if not attentions:
            raise ValueError(
                f"{_dispatch.TAG} dep8 context_gen_fmha: the model has no global layer"
            )
        refusals = [
            f"layer {a.layer_idx}: {why}"
            for a in attentions
            if (why := Dep8Attention.type_refusal(a) or _route.context_refusal(a)) is not None
        ]
        if refusals:
            raise ValueError(
                f"{_dispatch.TAG} dep8 context_gen_fmha cannot serve " + "; ".join(refusals)
            )
        missing = _route.engine_entries_missing()
        if missing is not None:
            raise ValueError(f"{_dispatch.TAG} dep8 context_gen_fmha: {missing}")
        try:
            _library.warm_module()
        except Exception as error:  # a JIT build or cubin-index failure, on this rank
            raise ValueError(
                f"{_dispatch.TAG} dep8 context_gen_fmha: flashinfer's trtllm-gen FMHA module "
                f"does not build here ({error!r})"
            ) from error
        kernel = _library.GenRouteKernel(context_gen_fmha)
        for attention in attentions:
            Dep8Attention.adopt(attention)
            attention._d8_ctx_fmha = _route.LayerContextFmha(attention, kernel)
        return tuple(a.layer_idx for a in attentions)

    indices = _dispatch.agreed_install(_mapping(model), install)
    logger.info(
        f"{_dispatch.TAG} dep8 context_gen_fmha installed: the pure context steps of the "
        f"{len(indices)} global layers {list(indices)} run the trtllm-gen generation kernel where "
        f"the cost model predicts a gain of at least {_route_module().MIN_GAIN} (a prefix of at "
        "least 4 x the chunk), the built-in context kernel otherwise"
    )
    return indices


def install_context_fuse_fmha(
    model: MuseSparkOpenModel, plan: "_dispatch.Plan", compute_capability=None
) -> Any:
    """``context_fuse_fmha``: each global layer's context route (``context_gen_fmha``, installed first:
    ``depends_on``) is re-classed so that the owned FUSE kernel is its first choice where FUSE's cost
    model predicts a gain (``kernels/context_fuse_fmha``).

    Builds and loads the kernel's JIT library (the device's served MMA K, ``route.CONSTANTS``), checks that
    the loaded kernel is the measured build (161 registers, no local memory, the served dynamic shared
    memory), and runs the fold and the kernel once on a tiny synthetic layer (``kernel.warm_up``) before
    any layer changes; the refusal is agreed over the TP group. Returns the library's description.

    Raises:
        ValueError: if a global layer has no context route of ``context_gen_fmha`` or another head
            geometry, or the library fails to build, load, match the measured kernel or run (agreed
            over the TP group).
    """
    import torch

    from .kernels.context_fuse_fmha import kernel as _kernel
    from .kernels.context_fuse_fmha import route as _route
    from .kernels.context_gen_fmha import route as _gen_route
    from .ops.attention._fuse_fmha import library as _library
    from .ops.attention.context_fuse_fmha import context_fuse_fmha

    attentions = [a for a in _attentions(model) if not a.is_sliding]

    def install():
        missing = [
            a.layer_idx
            for a in attentions
            if type(getattr(a, "_d8_ctx_fmha", None)) is not _gen_route.LayerContextFmha
        ]
        if not attentions or missing:
            raise ValueError(
                f"{_dispatch.TAG} dep8 context_fuse_fmha: global layers without the context route: {missing}"
            )
        refusals = [
            f"layer {a.layer_idx}: {why}" for a in attentions if (why := _route.fuse_refusal(a))
        ]
        if refusals:
            raise ValueError(
                f"{_dispatch.TAG} dep8 context_fuse_fmha cannot serve " + "; ".join(refusals)
            )
        major, minor = torch.cuda.get_device_capability()
        sm = 10 * major + minor
        try:
            lib = _library.library(_route.constants(sm).served_mma_k)
        except Exception as error:  # a build or load failure on this rank, agreed below
            raise ValueError(
                f"{_dispatch.TAG} dep8 context_fuse_fmha: the library did not load: {error!r}"
            )
        wrong = _library.check_kernel(lib)
        if wrong is not None:
            raise ValueError(f"{_dispatch.TAG} dep8 context_fuse_fmha: {wrong}")
        try:
            _kernel.warm_up(context_fuse_fmha, lib.mma_k)
        except Exception as error:  # a launch failure on this rank, agreed below
            raise ValueError(
                f"{_dispatch.TAG} dep8 context_fuse_fmha: the warm-up call failed: {error!r}"
            )
        sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
        fuse = _kernel.FuseKernel(context_fuse_fmha, lib.mma_k, sms, sm)
        first = min(a.layer_idx for a in attentions)
        for attention in attentions:
            _route.LayerContextFmhaFuse.adopt(
                attention._d8_ctx_fmha, fuse, reporter=attention.layer_idx == first
            )
        regs, local, static, dyn, *_ = lib.kernel_info()
        return (
            f"library {lib.path.rsplit('/', 1)[-1]} (sources {lib.digest}), MMA K {lib.mma_k}, {regs} registers, "
            f"{local} B local, {static} B static + {dyn} B dynamic shared memory, {sms} SMs, routing margin "
            f"{_route.constants(sm).min_gain}"
        )

    described = _dispatch.agreed_install(_mapping(model), install)
    logger.info(
        f"{_dispatch.TAG} dep8 context_fuse_fmha installed: on the pure context steps of the {len(attentions)} "
        f"global layers {[a.layer_idx for a in attentions]} the owned FUSE kernel runs where its cost model "
        f"predicts a gain of at least the routing margin over the context route's other choices, "
        f"the context route's own choice otherwise; {described}"
    )
    return described


def install_swa_persist(
    model: MuseSparkOpenModel, plan: "_dispatch.Plan", compute_capability=None
) -> Any:
    """``swa_persist``: the sliding-window layers' pure decode steps run as one ``k_swaf`` launch per
    layer (``kernels/swa_persist``), the S1 path (``preattn_prep``, the built-in attention op,
    ``attention_norm_gate``; installed first: ``depends_on``) on every other call.

    Every sliding-window layer is checked before any changes; then the kernel's JIT library is built
    and loaded, its compiled kernel checked against the served launch (one CTA per SM) and its shared
    memory limit set, and the device's workspace allocated -- all on this rank, the refusal agreed
    over the TP group. Returns the library's description.

    Raises:
        ValueError: if the model has no sliding-window layer, a layer cannot be served, or the library
            fails to build, load or fit the launch (agreed over the TP group).
    """
    from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl

    from .kernels.swa_persist import layer as _swaf
    from .ops.attention._swa_persist import library as _library
    from .ops.attention.swa_persist import swa_persist

    attentions = [a for a in _attentions(model) if getattr(a, "is_sliding", False)]

    def install():
        if not attentions:
            raise ValueError(
                f"{_dispatch.TAG} dep8 swa_persist: the model has no sliding-window layer"
            )
        refusals = [
            f"layer {a.layer_idx}: {why}"
            for a in attentions
            if (why := _swaf.layer_refusal(a)) is not None
        ]
        if refusals:
            raise ValueError(
                f"{_dispatch.TAG} dep8 swa_persist cannot serve " + "; ".join(refusals)
            )
        try:
            lib = _library.library()
            wrong = _library.check_kernel(lib)
            if wrong is None:
                lib.prepare(_library.PRODUCER_WARPS, _library.RING)
        except Exception as error:  # a build, load or attribute failure on this rank, agreed below
            raise ValueError(
                f"{_dispatch.TAG} dep8 swa_persist: the library did not load: {error!r}"
            )
        if wrong is not None:
            raise ValueError(f"{_dispatch.TAG} dep8 swa_persist: {wrong}")
        workspace = _swaf.workspace_for(torch.device("cuda", torch.cuda.current_device()))
        pdl = bool(get_env_enable_pdl())
        for attention in attentions:
            attention._d8_swaf = _swaf.LayerSwaf(attention, swa_persist, pdl, workspace)
        return _library.describe(lib)

    described = _dispatch.agreed_install(_mapping(model), install)
    _swaf.ENGAGEMENT.attach_exit_line()
    logger.info(
        f"{_dispatch.TAG} dep8 swa_persist installed: the pure decode steps of the {len(attentions)} "
        f"sliding-window layers {[a.layer_idx for a in attentions]} at 1..{_swaf.MAX_BATCH} requests run one "
        "k_swaf launch each (prep, K/V append, window attention, norm-gate) outside breakable prefill graphs, "
        f"else the S1 path; {described}"
    )
    return described


def _nvfp4_moes(model: MuseSparkOpenModel) -> list:
    """``(layer index, MoE)`` of every decoder layer whose experts the checkpoint quantizes."""
    from .kernels.flat_moe import bf16_expert_layer

    quant_config = getattr(getattr(model, "model_config", None), "quant_config", None)
    return [
        (index, layer.feed_forward)
        for index, layer in enumerate(model.layers)
        if not bf16_expert_layer(index, quant_config)
    ]


def install_flat_moe(
    model: MuseSparkOpenModel, plan: "_dispatch.Plan", compute_capability=None
) -> Any:
    """``flat_moe``: every NVFP4 layer's MoE block runs as the explicit chain of ``moe.Dep8MoE``.

    The BF16-expert layers keep the built-in call. Every NVFP4 layer is checked before any is
    re-classed and the refusal is agreed over the TP group. Returns the layers' indices.

    Raises:
        ValueError: if the model has no NVFP4 MoE layer or a layer is not the one the chain
            reproduces (``kernels.flat_moe.refusal``).
    """
    from .kernels import flat_moe as _flat_moe
    from .moe import Dep8MoE

    moes = _nvfp4_moes(model)

    def install():
        if not moes:
            raise ValueError(f"{_dispatch.TAG} dep8 flat_moe: the model has no NVFP4 MoE layer")
        refusals = [
            f"layer {index}: {why}"
            for index, moe in moes
            if (why := _flat_moe.refusal(moe)) is not None
        ]
        if refusals:
            raise ValueError(f"{_dispatch.TAG} dep8 flat_moe cannot serve " + "; ".join(refusals))
        for _, moe in moes:
            Dep8MoE.adopt(moe)
        return tuple(index for index, _ in moes)

    indices = _dispatch.agreed_install(_mapping(model), install)
    others = [index for index in range(len(model.layers)) if index not in indices]
    logger.info(
        f"{_dispatch.TAG} dep8 flat_moe installed: the MoE block of the {len(indices)} NVFP4 layers "
        f"{indices[0]}..{indices[-1]} runs as one call chain on the built-in modules (moe.Dep8MoE); "
        f"the BF16-expert layers {others} keep the built-in call"
    )
    return indices


def _flat_moes(model: MuseSparkOpenModel, path: str) -> list:
    """The layers ``flat_moe`` re-classed, for a MoE fast path that builds on it.

    Raises:
        ValueError: if ``flat_moe`` re-classed no layer (a plan closed under ``depends_on``
            installs it first).
    """
    from .moe import Dep8MoE

    found = [(index, moe) for index, moe in _nvfp4_moes(model) if isinstance(moe, Dep8MoE)]
    if not found:
        raise ValueError(f"{_dispatch.TAG} dep8 {path}: no layer runs the flat MoE chain")
    return found


def install_router_bf16x3(
    model: MuseSparkOpenModel, plan: "_dispatch.Plan", compute_capability=None
) -> Any:
    """``router_bf16x3``: the flat chain's router runs ``router_bf16x3`` at 3..32 rows and
    ``router_bf16x3_large`` above the GPU's band start (128 rows; 32 on sm103,
    ``router_bf16x3_large.MIN_ROWS_EXCLUSIVE_BY_SM``).

    Raises:
        ValueError: if a layer's router is not the FP32 ``[256, 8192]`` linear the ops take.
    """
    from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl

    from .ops.moe import router_bf16x3_large as _large
    from .ops.moe.router_bf16x3 import router_bf16x3
    from .ops.moe.router_bf16x3_large import router_bf16x3_large

    moes = _flat_moes(model, "router_bf16x3")
    large_above = _large.min_rows_exclusive(_large.device_sm())

    def install():
        refusals = [
            f"layer {index}: router {moe.router.in_features} -> {moe.router.out_features} {moe.router.dtype}"
            for index, moe in moes
            if (moe.router.in_features, moe.router.out_features, moe.router.dtype)
            != (8192, 256, torch.float32)
        ]
        if refusals:
            raise ValueError(
                f"{_dispatch.TAG} dep8 router_bf16x3 cannot serve " + "; ".join(refusals)
            )
        pdl = bool(get_env_enable_pdl())
        for _, moe in moes:
            moe._d8_router_ops = (router_bf16x3, router_bf16x3_large)
            moe._d8_router_large_above = large_above
            moe._d8_pdl = pdl
        return router_bf16x3, router_bf16x3_large

    ops = _dispatch.agreed_install(_mapping(model), install)
    logger.info(
        f"{_dispatch.TAG} dep8 router_bf16x3 installed: the router of the {len(moes)} flat MoE layers "
        "runs router_bf16x3 at 3..32 rows and router_bf16x3_large (CuTe BF16x3, split-K >= 4) "
        f"above {large_above} rows (sm{_large.device_sm()}); the built-in router elsewhere"
    )
    return ops


def install_fast_route(
    model: MuseSparkOpenModel, plan: "_dispatch.Plan", compute_capability=None
) -> Any:
    """``fast_route``: the flat chain's top-8 at 1..128 rows runs ``fast_route``, which writes the
    BF16 routing scales the leaf takes.

    Raises:
        ValueError: if a layer's routing is not the top-8 of 256 with FP32 weights the op
            reproduces, or its leaf takes routing scales other than BF16.
    """
    from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl

    from .ops.moe.fast_route import fast_route

    moes = _flat_moes(model, "fast_route")

    def refusal(moe) -> Optional[str]:
        routing = moe.experts.routing_method
        if (routing.top_k, routing.num_experts) != (8, 256):
            return f"top-{routing.top_k} of {routing.num_experts}"
        if routing.output_dtype != torch.float32:
            return f"routing weights in {routing.output_dtype}"
        scales = moe.experts.backend.input_requirement.routing_scales_dtype
        if scales != torch.bfloat16:
            return f"the leaf takes {scales} routing scales"
        return None

    def install():
        refusals = [
            f"layer {index}: {why}" for index, moe in moes if (why := refusal(moe)) is not None
        ]
        if refusals:
            raise ValueError(f"{_dispatch.TAG} dep8 fast_route cannot serve " + "; ".join(refusals))
        pdl = bool(get_env_enable_pdl())
        for _, moe in moes:
            moe._d8_fast_route = fast_route
            moe._d8_pdl = pdl
        return fast_route

    op = _dispatch.agreed_install(_mapping(model), install)
    logger.info(
        f"{_dispatch.TAG} dep8 fast_route installed: the top-8 of the {len(moes)} flat MoE layers runs "
        "fast_route at 1..128 rows (one launch, BF16 scales, bitwise the built-in routing + cast); "
        "the built-in routing above"
    )
    return op


def install_preexpert_quant(
    model: MuseSparkOpenModel, plan: "_dispatch.Plan", compute_capability=None
) -> Any:
    """``preexpert_quant``: the flat chain's pre-expert norm and the leaf's NVFP4 quant run as one
    kernel (``preexpert_quant``) on every step without a zero-token rank.

    Raises:
        ValueError: if a layer's norm is not the weight-offset RMSNorm over 4096 the kernel
            folds, or its experts' input quantization is not the plain NVFP4 one.
    """
    from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
    from tensorrt_llm._torch.moe.fused_moe.moe_op_backend import TRTLLMOpBackend

    from .ops.moe.preexpert_quant import HIDDEN, preexpert_quant

    moes = _flat_moes(model, "preexpert_quant")

    def refusal(moe) -> Optional[str]:
        norm = moe.pre_expert_norm
        backend = moe.experts.backend
        if not getattr(norm, "use_gemma", False) or tuple(norm.weight.shape) != (HIDDEN,):
            return "the pre-expert norm is not the weight-offset (1 + w) RMSNorm over 4096"
        if not isinstance(getattr(backend, "op_backend", None), TRTLLMOpBackend):
            return f"the leaf's op backend is {type(getattr(backend, 'op_backend', None)).__name__}"
        if getattr(backend, "scaling_vector_size", 16) != 16:
            return f"NVFP4 block size {backend.scaling_vector_size}"
        return None

    def install():
        refusals = [
            f"layer {index}: {why}" for index, moe in moes if (why := refusal(moe)) is not None
        ]
        if refusals:
            raise ValueError(
                f"{_dispatch.TAG} dep8 preexpert_quant cannot serve " + "; ".join(refusals)
            )
        pdl = bool(get_env_enable_pdl())
        for _, moe in moes:
            moe._d8_quant = preexpert_quant
            moe._d8_quant_gain = None
            moe._d8_pdl = pdl
        return preexpert_quant

    op = _dispatch.agreed_install(_mapping(model), install)
    logger.info(
        f"{_dispatch.TAG} dep8 preexpert_quant installed: the pre-expert norm + NVFP4 quant of the "
        f"{len(moes)} flat MoE layers runs as one kernel (gain loaded before the PDL wait) on every "
        "step without a zero-token rank; such a step keeps the BF16 norm and the leaf's quant"
    )
    return op


def install_router_pool_overlap(
    model: MuseSparkOpenModel, plan: "_dispatch.Plan", compute_capability=None
) -> Any:
    """``router_pool_overlap``: at 1..128 local rows the flat chain runs pool + quant on the
    current stream and router + top-8 on the layer's side stream (the built-in prepare stream,
    created with the model, never inside a capture).

    Raises:
        ValueError: if a layer was built without the side stream.
    """
    moes = _flat_moes(model, "router_pool_overlap")

    def install():
        refusals = [
            f"layer {index}: no side stream (built without aux_stream)"
            for index, moe in moes
            if getattr(moe, "_prepare_stream", None) is None
        ]
        if refusals:
            raise ValueError(
                f"{_dispatch.TAG} dep8 router_pool_overlap cannot serve " + "; ".join(refusals)
            )
        for _, moe in moes:
            moe._d8_overlap = moe._prepare_stream
        return len({id(moe._prepare_stream) for _, moe in moes})

    streams = _dispatch.agreed_install(_mapping(model), install)
    logger.info(
        f"{_dispatch.TAG} dep8 router_pool_overlap installed: at 1..128 local rows the {len(moes)} flat "
        f"MoE layers run pool + quant on the current stream and router + top-8 on {streams} side "
        "stream(s), joined before the dispatch"
    )
    return streams


def install_finalize_in_workspace(
    model: MuseSparkOpenModel, plan: "_dispatch.Plan", compute_capability=None
) -> Any:
    """``finalize_in_workspace``: the flat chain's finalize runs ``finalize_bf16`` and, when the
    round allows it, writes the combine's payload in place in the one-sided workspace; on the
    BF16-expert layers, which keep the built-in MoE call, the scheduler's registered finalize is
    ``moe.WorkspaceFinalize``, which does the same through the built-in scheduler.

    Every layer is checked before any changes; the refusal is agreed over the TP group.

    Raises:
        ValueError: if a layer's finalize is not the top-8, 4096-wide weight-first norm the op
            reproduces, or its communication combines at low precision; on a BF16-expert layer
            also if its communication is not the one-sided NVLink one, its scheduler's finalize is
            not the module's own, its activations are not BF16 or its experts are TP-split.
    """
    from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
    from tensorrt_llm._torch.models.modeling_musespark_open import MuseSparkOpenMoE
    from tensorrt_llm._torch.moe.fused_moe.communication.nvlink_one_sided import NVLinkOneSided

    from .kernels.flat_moe import bf16_expert_layer
    from .moe import WorkspaceFinalize
    from .ops.moe.finalize_bf16 import HIDDEN, TOP_K, finalize_bf16

    moes = _flat_moes(model, "finalize_in_workspace")
    quant_config = getattr(getattr(model, "model_config", None), "quant_config", None)
    bf16_moes = [
        (index, layer.feed_forward)
        for index, layer in enumerate(model.layers)
        if bf16_expert_layer(index, quant_config)
    ]

    def refusal(moe) -> Optional[str]:
        if (moe.top_k, moe.expert_hidden_size) != (TOP_K, HIDDEN):
            return f"top-{moe.top_k} over {moe.expert_hidden_size}"
        if getattr(moe.experts.comm, "use_low_precision_combine", False):
            return "the communication combines at low precision"
        return None

    def bf16_refusal(moe) -> Optional[str]:
        experts = getattr(moe, "experts", None)
        if type(moe) is not MuseSparkOpenMoE or experts is None:
            return f"its MoE is {type(moe).__name__}, not the built-in MuseSparkOpenMoE"
        if not isinstance(getattr(experts, "comm", None), NVLinkOneSided):
            return "its MoE does not communicate through NVLinkOneSided"
        hook = getattr(experts, "unfinalized_combine_fn", None)
        if not isinstance(hook, WorkspaceFinalize) and not (
            getattr(hook, "__self__", None) is moe
            and getattr(hook, "__func__", None) is MuseSparkOpenMoE.finalize
        ):
            return "the scheduler's finalize hook is not the module's own finalize"
        if getattr(experts, "dtype", None) != torch.bfloat16:
            return f"its activations are {getattr(experts, 'dtype', None)}, not BF16"
        if moe.mapping.moe_tp_size != 1:
            return f"its experts are split over moe_tp_size {moe.mapping.moe_tp_size}"
        return refusal(moe)

    def install():
        refusals = [
            f"layer {index}: {why}" for index, moe in moes if (why := refusal(moe)) is not None
        ]
        refusals += [
            f"layer {index}: {why}"
            for index, moe in bf16_moes
            if (why := bf16_refusal(moe)) is not None
        ]
        if refusals:
            raise ValueError(
                f"{_dispatch.TAG} dep8 finalize_in_workspace cannot serve " + "; ".join(refusals)
            )
        pdl = bool(get_env_enable_pdl())
        for _, moe in moes:
            moe._d8_finalize = finalize_bf16
            moe._d8_pdl = pdl
        for _, moe in bf16_moes:
            if not isinstance(moe.experts.unfinalized_combine_fn, WorkspaceFinalize):
                moe.experts.unfinalized_combine_fn = WorkspaceFinalize(moe, finalize_bf16, pdl)
        return finalize_bf16

    op = _dispatch.agreed_install(_mapping(model), install)
    logger.info(
        f"{_dispatch.TAG} dep8 finalize_in_workspace installed: the finalize of the {len(moes)} flat MoE "
        "layers stores BF16 once (tile / sparse kernels as the built-in, the sparse band hoisted at "
        "160..512 rows) into the one-sided combine workspace when the round allows it; the BF16-expert "
        f"layers {[index for index, _ in bf16_moes]} the same through the built-in scheduler's finalize hook "
        f"(finalize_in_workspace fallback counter armed on layers {[index for index, _ in bf16_moes]}"
        + (
            "; the built-in finalize's kernels warmed at start-up, TLLM_MUSESPARK_FINALIZE_WARMUP"
            if bf16_moes
            and all(
                getattr(moe.experts.unfinalized_combine_fn, "warm", False) for _, moe in bf16_moes
            )
            else ""
        )
        + ")"
    )
    return op


def install_dense_gemm_table(
    model: MuseSparkOpenModel, plan: "_dispatch.Plan", compute_capability=None
) -> Any:
    """``dense_gemm_table``: every layer's qkv+gate, attention output, pooler and unpooler ``Linear``
    runs its 1..32-row calls on the kernel ``DENSE_GEMM_TABLE`` names (``kernels/dense_gemm_table``).

    Every projection is checked before any is re-classed; the refusal is agreed over the TP
    group. Returns the census of the text model's ``Linear`` modules outside the table that the
    built-in low-M dispatch can still reach (logged).

    Raises:
        ValueError: if a projection is not the built-in BF16 ``Linear`` of the table's shape.
    """
    from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl

    from .kernels.dense_gemm_table import linear as _linear
    from .kernels.dense_gemm_table import table as _table

    def install():
        return _linear.install(model, bool(get_env_enable_pdl()))

    count = _dispatch.agreed_install(_mapping(model), install)
    found = _linear.census(model)
    logger.info(
        f"{_dispatch.TAG} dep8 dense_gemm_table installed: {count} projections ({len(model.layers)} layers x "
        f"qkv, o_proj, pool, unpool) run their 1..{_table.MAX_ROWS}-row calls on named kernels, the same on "
        f"every rank ({_table.describe()}); text-model Linears the built-in low-M dispatch can still "
        f"reach: {_linear.describe_census(found)}"
    )
    return found


def _attention_module():
    from . import attention

    return attention


def _route_module():
    from .kernels.context_gen_fmha import route

    return route


#: ``(fast path, install(text_model, plan, compute_capability))`` for every fast path the
#: ``construct`` hook installs, in install order. An installer's return value is what its own
#: install log line and tests describe; ``adopt_model`` does not keep it.
CONSTRUCT_INSTALLERS: Tuple[
    Tuple[str, Callable[[MuseSparkOpenModel, "_dispatch.Plan", Optional[Tuple[int, int]]], Any]],
    ...,
] = (
    ("preattn_prep", install_preattn_prep),
    ("attention_norm_gate", install_attention_norm_gate),
    ("global_decode_splitkv", install_global_decode_splitkv),
    ("swa_persist", install_swa_persist),
    ("global_decode_dielocal", install_global_decode_dielocal),
    ("context_gen_fmha", install_context_gen_fmha),
    ("context_fuse_fmha", install_context_fuse_fmha),
    ("flat_moe", install_flat_moe),
    ("router_bf16x3", install_router_bf16x3),
    ("fast_route", install_fast_route),
    ("preexpert_quant", install_preexpert_quant),
    ("router_pool_overlap", install_router_pool_overlap),
    ("finalize_in_workspace", install_finalize_in_workspace),
    ("dense_gemm_table", install_dense_gemm_table),
    ("dwdp_joins", install_dwdp_joins),
    ("dwdp_routing", install_dwdp_routing),
    ("dwdp_moe", install_dwdp_moe),
)


def install_fused_softcap(lm: Any, plan: "_dispatch.Plan", compute_capability=None) -> Any:
    """``fused_softcap``: the causal LM's logits processor runs its epilogue as ``ops/head/softcap``.

    ``lm`` is the built-in causal LM that owns ``logits_processor`` (the shell's ``llm``). The
    refusal is agreed over the TP group. Returns the op.

    Raises:
        TypeError: if the processor is not the built-in ``MuseSparkOpenLogitsProcessor``.
    """
    from .head import Dep8LogitsProcessor
    from .ops.head.softcap import softcap

    processor = getattr(lm, "logits_processor", None)

    def install():
        Dep8LogitsProcessor.adopt(processor)
        processor._d8_softcap = softcap
        return softcap

    op = _dispatch.agreed_install(_mapping(lm.model), install)
    logger.info(
        f"{_dispatch.TAG} dep8 fused_softcap installed: the logits epilogue (FP32 cast, metap multiplier "
        f"{processor.logit_multiplier}, tanh soft cap {processor.soft_cap}) runs as one kernel"
    )
    return op


#: ``(fast path, install(causal_lm, plan, compute_capability))`` for the construct-hook
#: fast paths that install on the causal LM's head side (its ``logits_processor``) rather than on
#: the text model, in install order; ``adopt_head`` runs them after ``adopt_model``.
HEAD_INSTALLERS: Tuple[
    Tuple[str, Callable[[Any, "_dispatch.Plan", Optional[Tuple[int, int]]], Any]], ...
] = (("fused_softcap", install_fused_softcap),)


def adopt_head(
    lm: Any, plan: "_dispatch.Plan", compute_capability: Optional[Tuple[int, int]] = None
) -> None:
    """Install ``plan``'s head-side construct fast paths on the causal LM, in install order."""
    for name, install in HEAD_INSTALLERS:
        if plan.enabled(name):
            install(lm, plan, compute_capability)


def adopt_model(
    model: MuseSparkOpenModel,
    plan: "_dispatch.Plan",
    compute_capability: Optional[Tuple[int, int]] = None,
) -> None:
    """Install ``plan``'s construct-hook fast paths on the built-in text model, in install order.

    Raises:
        TypeError: if ``model`` is not exactly the built-in ``MuseSparkOpenModel``.
        ValueError: if the plan carries a construct-hook fast path without an installer,
            or a fast path of the plan cannot run on this model.
    """
    if type(model) is not MuseSparkOpenModel:
        raise TypeError(
            f"{_dispatch.TAG} dep8 installs on the built-in MuseSparkOpenModel, got "
            f"{type(model).__name__}"
        )
    missing = _dispatch.uninstallable(
        plan.paths, "construct", CONSTRUCT_INSTALLERS + HEAD_INSTALLERS
    )
    if missing:
        raise ValueError(f"{_dispatch.TAG} dep8: no construct installer for {missing}")
    for name, install in CONSTRUCT_INSTALLERS:
        if plan.enabled(name):
            install(model, plan, compute_capability)
