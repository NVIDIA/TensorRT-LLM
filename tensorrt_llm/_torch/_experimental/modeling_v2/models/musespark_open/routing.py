# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E501
"""Where a MuseSparkOpenOmniForCausalLM config lands. Read this file and you know.

``route`` is one forward-reading decision on three facts: the GPU, the model
and the parallel layout. Two layouts have a target: TEP (``_tep``), and, on sm107,
four pipeline stages of one rank each (``_pp_ctx``), which serves a context server.
On sm103 two more have one: attention data-parallel over 8, 4, 16 or 32 ranks with the
experts EP over the same ranks (``_dep`` over ``_DEP_SIZES``: the ``..._sm_107__dep8`` target),
and the TP1 context instance of a DWDP group (``_dwdp``). When the facts fit none,
``route`` raises ``NoTarget`` stating every fact it read. In ``auto`` the engine then uses
the built-in MuseSparkOpen implementation; in ``require`` it raises that error.

A third layout has an opt-in target on sm107: attention data-parallel over 4, 8 or 16
ranks with the experts expert-parallel over the same ranks (``_dep``), routed to
``muse_spark_open_816b_a42b_nvfp4__sm_107__dep`` only when ``DEP_TARGET_ENV`` is ``1``.
The variable is the one routing fact that is not the GPU, the model or the layout: without
it a DEP layout gets ``NoTarget`` (the built-in model) exactly as before the target
existed. That target serves a generation server's decode steps; it reads the TEP target's
ops through its own seam (its ``_tep.py``).

The checkpoint publishes ``MuseSparkForConditionalGeneration`` with
``model_type: muse_spark``; the config loader translates that layout into the
flat ``MuseSparkOpenConfig`` and writes ``MuseSparkOpenOmniForCausalLM`` as its
architecture, so ``_router_index`` keys on that name and every criterion below is
read off the flat config.

There is one TEP target per GPU architecture: ``muse_spark_open_816b_a42b_nvfp4__sm_103__tep``
on sm103 and ``muse_spark_open_816b_a42b_nvfp4__sm_107__tep`` on sm107. They share no
code. Each claims every tensor-parallel size of its layout. The DEP target
``muse_spark_open_816b_a42b_nvfp4__sm_107__dep8`` (one target, its compositions per size and per
architecture) claims attention DP over ``_DEP_SIZES`` ranks on sm103. Which fast paths a
deployment runs is the target's own decision at construction
(``dispatch.compose``): the composition of its tensor-parallel size when the GPU
topology and the speculative decoding mode are the ones the compositions are
written for (or, on a context server of the sm107 target, when there is no
speculative decoding: ``dispatch.drafterless_context``), and the built-in forward
through the target otherwise. So
``route`` decides on neither the speculative-decoding config nor the GPUs per node
(launcher state: the visible devices, or the tensor-parallel size under Ray),
and a deployment a target serves without fast paths still lands there. The
same holds for the pipeline target ``muse_spark_open_816b_a42b_nvfp4__sm_107__pp``:
which server role it runs (it has fast paths for a context server, either without
speculative decoding or with a DFlash drafter on the paged TRTLLM attention backend,
whose prompt context the stages write and never draft from) and how the layers are
split over the stages are its own construction-time decisions. It runs the sm107 TEP target's ops through one
seam (its ``_tep.py``).

When it returns the sm107 target, ``route`` applies that target's forced-acceptance
policy to the speculative config (``rs_common.apply_forced_policy_to_spec_config``:
under ``TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS`` rejection sampling is off at
TP8, where the ``rejection_sampler`` fast path is built, unless that lever is
turned off; ``rs_common.policy_applies``). It is the engine's own config object,
and this is the one point the target sees it before the model loader deep-copies
the model config for the model. Elsewhere, and on sm103, the config is left as it is.

The quantization is not a criterion either: the open-format translation drops
the inline ``quantization_config`` (``hf_quant_config.json`` is the one copy the
engine reads, into ``ModelConfig.quant_config``), and ``route`` sees only the
pretrained config. An NVFP4 checkpoint is one of the preconditions the target
checks when it is built.
"""

from __future__ import annotations

import os
from typing import Any, Optional, Tuple

from ..._router_index import NoTarget

# The GPU architectures routed here, one target each: GB300 (sm103) and Vera Rubin
# (sm107). The sm107 target's compositions need the built-in fused kernels opted in
# (its ``dispatch.SM107_FUSED_KERNELS``).
_SM103 = (10, 3)
_SM107 = (10, 7)
#: The attention-DP sizes the DEP target claims: eight ranks (``modeling.TARGET_PATHS``), four ranks
#: (``modeling.TARGET_PATHS_DEP4``), sixteen ranks (``modeling.TARGET_PATHS_DEP16``) and thirty-two ranks
#: (``modeling.TARGET_PATHS_DEP32``).
_DEP_SIZES = (8, 4, 16, 32)

# The checkpoint's config shape, read off the flat config; see the gpt_oss routing
# module for what shape-sniffing does and does not pin. The attention fields fix
# the attention operands, the MoE fields the expert operands, and the last two the
# layer pattern: every fourth layer, counted from the last, is a full-attention
# NoPE layer, and every other layer is a 2048-token sliding-window RoPE layer.
_SHAPE_FIELDS = (
    "num_hidden_layers",
    "hidden_size",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
    "num_experts",
    "moe_topk",
    "expert_hidden_size",
    "intermediate_size",
    "vocab_size",
    "sliding_window",
    "every_n_layers_nope",
)
_SHAPE = (62, 8192, 128, 16, 64, 256, 8, 4096, 4096, 202048, 2048, 4)


def _tep(m: Any) -> bool:
    """Attention heads tensor-parallel and experts expert-parallel over the same ranks,
    with one expert slice per rank and no attention data parallelism.

    The split decides which weights each rank loads and into which shapes, so it
    selects a target rather than a runtime branch. Any tensor-parallel size.
    """
    return (
        m.world_size == m.tp_size
        and m.moe_ep_size == m.tp_size
        and m.moe_tp_size == 1
        and m.pp_size == 1
        and m.cp_size == 1
        and not m.enable_attention_dp
    )


#: GB300 TEP8 F11 (``muse_spark_open_816b_a42b_nvfp4__sm_103__tep8``): opt-in. Unset, sm103 TEP serves the
#: ``muse_spark_open_816b_a42b_nvfp4__sm_103__tep`` target as before.
_SM103_TEP8_F11_ENV = "MUSESPARK_OPEN_SM103_TEP8_F11"


#: sm103 TEP16 through the F11 target, opt-in on top of the F11 switch (off by default).
_SM103_TEP16_ENV = "MUSESPARK_OPEN_SM103_TEP16"


def _sm103_tep8_f11(m: Any) -> bool:
    """sm103 TEP8 under ``MUSESPARK_OPEN_SM103_TEP8_F11=1``: the GB300 F11 target, its
    ``MUSESPARK_OPEN_SM103_TEP8_*`` / ``MUSESPARK_OPEN_TEP8_*`` switches read as the target reads them.
    Also sm103 TEP16 under ``MUSESPARK_OPEN_SM103_TEP16=1`` (its composition is ``TARGET_PATHS[(103, 16)]``)."""
    import os

    if os.environ.get(_SM103_TEP8_F11_ENV, "") != "1":
        return False
    tp = int(m.tp_size)
    return tp == 8 or (tp == 16 and os.environ.get(_SM103_TEP16_ENV, "") == "1")


def apply_deployment_defaults(
    pretrained_config: Any, mapping: Any, compute_capability: Tuple[int, int], facts: Any
) -> None:
    """Before ``route``: the kernel switches this deployment runs unless its environment sets them
    (``deployment_defaults``). For the configurations ``route`` serves: on sm103 TEP, the DWDP context
    server and the attention-DP generation server; on sm107 TEP and the four-stage PP context server."""
    shape = tuple(getattr(pretrained_config, name, None) for name in _SHAPE_FIELDS)
    if shape != _SHAPE:
        return
    cc = tuple(compute_capability)
    if (cc == _SM103 and (_tep(mapping) or _dwdp(mapping) or _dep(mapping, _DEP_SIZES))) or (
        cc == _SM107 and (_tep(mapping) or _pp_ctx(mapping))
    ):
        from . import deployment_defaults

        deployment_defaults.apply(compute_capability, mapping, facts)
    # A named packaged expert cubin set (MUSESPARK_OPEN_EXPERT_CUBINS): after the defaults, which may name one
    # (the sm107 release points do), and still before ``route`` imports the target.
    from . import expert_cubins

    expert_cubins.apply()


def _pp_ctx(m: Any) -> bool:
    """Four pipeline stages of one rank each: every stage runs all attention heads and
    all experts of its layers, with no tensor, expert, context or attention data
    parallelism.

    As with ``_tep``, the split decides which weights each rank loads and into which
    shapes, so it selects a target. Four stages only: the stage target is written for
    the four GPUs of one node.
    """
    return (
        m.world_size == m.pp_size == 4
        and m.tp_size == 1
        and m.moe_ep_size == 1
        and m.moe_tp_size == 1
        and m.cp_size == 1
        and not m.enable_attention_dp
    )


#: The environment variable that opts a DEP layout into the DEP target (``_dep_routed``).
DEP_TARGET_ENV = "MUSESPARK_OPEN_DEP_TARGET"

#: The attention-DP / expert-parallel sizes the DEP target is written for: one node of four
#: GPUs, or two or four nodes of one NVLink domain.
_DEP_RANKS = (4, 8, 16)


def _dep(m: Any, sizes: Tuple[int, ...] = _DEP_RANKS) -> bool:
    """Attention data-parallel over 4, 8 or 16 ranks (every rank runs all heads on its own
    requests) with the experts expert-parallel over the same ranks, one expert slot window
    per rank. The sm103 DEP target passes its own ``sizes`` (``_DEP_SIZES``).

    As with ``_tep``, the split decides which weights each rank loads and into which shapes
    (every rank holds the whole attention and its window of expert slots), so it selects a
    target. ``_tep`` and ``_pp_ctx`` require no attention data parallelism, so no mapping
    satisfies two of the three.
    """
    return (
        m.world_size == m.tp_size
        and m.tp_size in sizes
        and m.moe_ep_size == m.tp_size
        and m.moe_tp_size == 1
        and m.pp_size == 1
        and m.cp_size == 1
        and bool(m.enable_attention_dp)
    )


def _dep_routed() -> bool:
    """Whether ``DEP_TARGET_ENV`` is exactly ``1``: the DEP target is opt-in.

    Unset (or any other value), a DEP layout gets ``NoTarget`` and the built-in model, as it
    did before the target existed.
    """
    return os.environ.get(DEP_TARGET_ENV, "").strip() == "1"


def _dwdp(m: Any) -> bool:
    """One TP1 context instance of a DWDP group: all heads and, after the DWDP pull, all experts on one GPU.

    The same per-rank attention as attention DP, with no expert parallelism: DWDP pulls the peers' experts
    instead of dispatching tokens. It selects the DWDP target (``muse_spark_open_816b_a42b_nvfp4__sm_103__dwdp``), checked before
    ``_tep``, which a TP1 mapping also satisfies.
    """
    return (
        m.world_size == 1
        and m.tp_size == 1
        and m.moe_ep_size == 1
        and m.moe_tp_size == 1
        and m.pp_size == 1
        and m.cp_size == 1
        and not m.enable_attention_dp
        and int(getattr(m, "dwdp_size", 1) or 1) > 1
    )


def route(
    pretrained_config: Any,
    mapping: Any,
    compute_capability: Tuple[int, int],
    spec_config: Optional[Any],
) -> type:
    """Return the target class for this deployment, or raise ``NoTarget`` saying why none fits.

    ``spec_config`` does not take part in the decision (see the module docstring);
    when the sm107 target is returned, its forced-acceptance policy is applied to it
    (at TP8 only).
    Each target is imported where it is returned, so declining costs no import of
    modeling code.

    Raises:
        NoTarget: the deployment is no target's.
    """
    # A config without one of these fields is another assembly: it reads as None
    # and the shape does not match.
    shape = tuple(getattr(pretrained_config, name, None) for name in _SHAPE_FIELDS)

    capability = tuple(compute_capability)
    model = capability in (_SM103, _SM107) and shape == _SHAPE

    # Muse-Spark-Open-816B-A42B on sm107 as four pipeline stages of one rank.
    if model and capability == _SM107 and _pp_ctx(mapping):
        # One line, and at this depth, on purpose (see the TEP imports below).
        # fmt: off
        # isort: off
        from .muse_spark_open_816b_a42b_nvfp4__sm_107__pp.modeling import ModelingV2MuseSparkOpen816bA42bNvfp4Sm107Pp
        # isort: on
        # fmt: on
        return ModelingV2MuseSparkOpen816bA42bNvfp4Sm107Pp

    # Muse-Spark-Open-816B-A42B on sm107, attention data-parallel and the experts
    # expert-parallel over the same 4, 8 or 16 ranks, when DEP_TARGET_ENV opts in. The
    # forced-acceptance policy is not applied: the target serves the built-in sampler.
    if model and capability == _SM107 and _dep(mapping) and _dep_routed():
        return _dep_target()

    # Muse-Spark-Open-816B-A42B on sm103 or sm107, tensor-parallel attention and
    # expert-parallel MoE over the same ranks.
    # Muse-Spark-Open-816B-A42B on sm103, data-parallel attention over eight, four, sixteen or
    # thirty-two ranks and expert-parallel MoE over the same ranks (disjoint from _tep: attention DP).
    if model and capability == _SM103 and _dep(mapping, _DEP_SIZES):
        # fmt: off
        # isort: off
        from .muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.modeling import ModelingV2MuseSparkOpen816bA42bNvfp4Sm107Dep8
        # isort: on
        # fmt: on
        return ModelingV2MuseSparkOpen816bA42bNvfp4Sm107Dep8

    # A DWDP TP1 context instance on sm103: the DWDP target.
    if model and capability == _SM103 and _dwdp(mapping):
        # fmt: off
        # isort: off
        from .muse_spark_open_816b_a42b_nvfp4__sm_103__dwdp.modeling import ModelingV2MuseSparkOpen816bA42bNvfp4Sm103Dwdp
        # isort: on
        # fmt: on
        return ModelingV2MuseSparkOpen816bA42bNvfp4Sm103Dwdp

    served = model and _tep(mapping)
    if not served:
        raise NoTarget(
            f"compute capability {compute_capability}, "
            f"config shape {shape}, parallel ws={mapping.world_size} tp={mapping.tp_size} "
            f"pp={mapping.pp_size} cp={mapping.cp_size} moe_ep={mapping.moe_ep_size} "
            f"moe_tp={mapping.moe_tp_size} attention_dp={mapping.enable_attention_dp}; the "
            "musespark_open targets are Muse-Spark-Open-816B-A42B on sm103 and on sm107, "
            "attention tensor-parallel and the experts expert-parallel over the same ranks at "
            "any size (moe_tp 1, pp 1, cp 1, no attention DP), on sm107 four pipeline "
            "stages of one rank each (world 4 = pp 4, tp 1, moe_ep 1, moe_tp 1, cp 1, no "
            "attention DP), and on sm103 attention DP over 8, 4, 16 or 32 ranks (the experts EP "
            "over the same ranks, moe_tp 1, pp 1, cp 1) or a DWDP TP1 context instance"
        )

    # One line per target, and at this depth, on purpose: the claims suite reads the
    # routed targets off `from .<target>.modeling import <Class>` lines, so the imports
    # cannot be wrapped to fit the line limit.
    if capability == _SM103:
        if _sm103_tep8_f11(mapping):
            # fmt: off
            # isort: off
            from .muse_spark_open_816b_a42b_nvfp4__sm_103__tep8.modeling import ModelingV2MuseSparkOpen816bA42bNvfp4Sm103Tep8
            # isort: on
            # fmt: on
            return ModelingV2MuseSparkOpen816bA42bNvfp4Sm103Tep8

        # fmt: off
        # isort: off
        from .muse_spark_open_816b_a42b_nvfp4__sm_103__tep.modeling import ModelingV2MuseSparkOpen816bA42bNvfp4Sm103Tep
        # isort: on
        # fmt: on
        return ModelingV2MuseSparkOpen816bA42bNvfp4Sm103Tep

    # fmt: off
    # isort: off
    from .muse_spark_open_816b_a42b_nvfp4__sm_107__tep.modeling import ModelingV2MuseSparkOpen816bA42bNvfp4Sm107Tep
    # isort: on
    # fmt: on
    from .muse_spark_open_816b_a42b_nvfp4__sm_107__tep.kernels.rs_sampler import rs_common

    major, minor = compute_capability
    rs_common.apply_forced_policy_to_spec_config(
        spec_config, 10 * int(major) + int(minor), mapping.tp_size
    )
    return ModelingV2MuseSparkOpen816bA42bNvfp4Sm107Tep


def _dep_target():
    """The DEP target's class, for ``route``.

    Its own function, so the one-line import (the claims suite reads the routed targets off
    ``from .<target>.modeling import <Class>`` lines; see the TEP imports in ``route``) sits at
    the depth that fits the line limit.
    """
    # fmt: off
    # isort: off
    from .muse_spark_open_816b_a42b_nvfp4__sm_107__dep.modeling import ModelingV2MuseSparkOpen816bA42bNvfp4Sm107Dep
    # isort: on
    # fmt: on

    return ModelingV2MuseSparkOpen816bA42bNvfp4Sm107Dep
