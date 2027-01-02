# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Mixed-precision text-generation target for Hopper (SM90)."""

from __future__ import annotations

import math
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import fields
from functools import partial
from typing import Any, ClassVar

import torch

from tensorrt_llm.logger import logger

from ..decoder import ShortcutSm90ForCausalLM, Sm90ShortcutDecoder, bind_projection
from ..ops.attention.index_scores_sm90 import index_scores_sm90
from ..ops.attention.index_topk_rows_sm90 import index_topk_rows_sm90
from ..ops.gemm.fp8 import fp8_projection_sm90
from ..ops.gemm.nvfp4_marlin import (
    _TC_MAX_SLOTS,
    _WGMMA_MIN_TOKENS,
    Nvfp4MarlinTcMoeWorkspace,
    Nvfp4MarlinWgmmaMoeConfig,
    has_marlin_nvfp4,
    make_tc_workspace,
    precompile_tc_experts,
    precompile_wgmma_experts,
)
from ..ops.gemm.nvfp4_sm90_fp8_small_m import (
    fp8_small_m_configs,
    fp8_small_m_max_rows,
    fp8_small_m_projection,
    precompile_fp8_small_m,
)
from ..ops.gemm.nvfp4_sm90_large_m import large_m_workspace_elements, warm_up_large_m
from ..ops.gemm.nvfp4_sm90_tc_dense import precompile_tc_dense, tc_dense_configs, tc_dense_supports
from ..ops.moe.nvfp4_sm90_clamped_relu2 import nvfp4_sm90_clamped_relu2, warm_up_clamped_relu2
from ..ops.ssm.causal_conv_verify import MAX_CHANNELS as VERIFY_MAX_CHANNELS
from ..ops.ssm.causal_conv_verify import MAX_REQUESTS as VERIFY_MAX_REQUESTS
from ..ops.ssm.causal_conv_verify import MAX_STEPS as VERIFY_MAX_STEPS
from ..ops.ssm.causal_conv_verify import causal_conv_verify
from ..ops.ssm.gdp_chunk_prefill import MAX_HEADS as CHUNK_MAX_HEADS
from ..ops.ssm.gdp_chunk_prefill import MAX_ROWS, MAX_SEQUENCES, MIN_LOG_GATE, gdp_chunk_prefill
from ..ops.ssm.gdp_pack import MAX_HEADS as PACK_MAX_HEADS
from ..ops.ssm.gdp_pack import MAX_TOKENS as PACK_MAX_TOKENS
from ..ops.ssm.gdp_pack import gdp_pack
from .ops import (
    Fp8SmallMProjection,
    Nvfp4MarlinExpertBank,
    Nvfp4MarlinLargeMProjection,
    Nvfp4TcDenseLargeMProjection,
    Nvfp4TcDenseProjection,
    grouped_nvfp4_marlin_experts,
    grouped_nvfp4_w4a16_experts,
)
from .weights import Projection, load, marlin_projection_names, plan_weights

_MARLIN_LOG_KEY = "nemotron_shortcut_nvfp4_sm90_marlin"
_SMALL_M_LOG_KEY = "nemotron_shortcut_nvfp4_sm90_small_m"
_OPTION_LOG_KEY = "nemotron_shortcut_nvfp4_sm90_option"
#: Prefix of the buffer names of the TC expert workspace fields.
_TC_BUFFER_PREFIX = "marlin_tc_"
# The opt-in load-time switches. Only a decoder with `load_time_switches` applies them, at
# construction (`Nvfp4Sm90Decoder._switch_on`). Another decoder reads a set switch only to log
# that the switch has no effect.
_MARLIN_SWITCH = "TRTLLM_SHORTCUT_SM90_NVFP4_MARLIN"
_FP8_SMALL_M_SWITCH = "TRTLLM_SHORTCUT_SM90_FP8_SMALL_M"
_TC_DENSE_SWITCH = "TRTLLM_SHORTCUT_SM90_NVFP4_TC_DENSE"
_WGMMA_MOE_SWITCH = "TRTLLM_SHORTCUT_SM90_NVFP4_WGMMA_MOE"
_INDEX_SCORES_SWITCH = "TRTLLM_SHORTCUT_SM90_NVFP4_INDEX_SCORES"
_RELU2_SWITCH = "TRTLLM_SHORTCUT_SM90_NVFP4_RELU2"
_LARGE_M_SWITCH = "TRTLLM_SHORTCUT_SM90_NVFP4_LARGE_M_DENSE"
#: (N, K) of the dense NVFP4 parts of a TP4 deployment whose steps with few tokens run the
#: small-M TC kernel, and the most tokens of such a step. Single-GPU timings compare the kernel
#: with Marlin W4A16 at 1, 5, 20, 40 and 60 tokens; the MLP shape has no timing above 8 tokens.
#: The comment of each shape gives the timed points near its limit. Each limit is a selected
#: value, not a measured crossover.
_TC_DENSE_MAX_ROWS: dict[tuple[int, int], int] = {
    (7720, 5632): 32,  # GDP in-projection: faster at 20 tokens, equal at 40, slower at 60
    (5632, 640): 64,  # GDP out-projection: faster at 60, not timed above 60
    (1792, 5632): 64,  # shared-expert up projection: faster at 60, not timed above 60
    (5632, 1792): 40,  # shared-expert down projection: faster at 40, slower at 60
    (5632, 5632): 8,  # MLP up and down projections: not timed above 8 tokens
}
#: Fewest tokens of a step whose dense Marlin part of a shape outside
#: `_LARGE_M_MIN_ROWS_BY_SHAPE` runs the large-M dequant path.
_LARGE_M_MIN_ROWS = 1024
#: (N, K) of the dense NVFP4 parts of the attention-DP and TP4 deployments, and the fewest tokens
#: of a step that runs the large-M dequant path for them. Single-H100 timings of this op, with
#: its 64 MiB workspace and chunks, against Marlin W4A16 at 256, 512, 1024 and 4096 tokens give
#: the time ratio; the limit is the smallest timed count from which the ratio stays at or below
#: 0.9 at every larger timed count. Below 512 tokens the dequant path is slower for every shape.
#: For a limit of 4096 no count between 1024 and 4096 was timed, so the ratio may already be at
#: or below 0.9 at fewer tokens.
_LARGE_M_MIN_ROWS_BY_SHAPE: dict[tuple[int, int], int] = {
    (30880, 5632): 1024,  # attention-DP GDP in-projection: 1.03 at 512, 0.83 at 1024, 0.52 at 4096
    (5632, 2560): 1024,  # attention-DP GDP out-projection: 1.05 at 512, 0.68 at 1024
    (22528, 5632): 1024,  # attention-DP MLP up projection: 1.11 at 512, 0.88 at 1024
    (5632, 22528): 4096,  # attention-DP MLP down projection: 0.94 at 1024, 0.60 at 4096
    (7168, 5632): 1024,  # attention-DP shared-expert up projection: 1.15 at 512, 0.84 at 1024
    (5632, 7168): 1024,  # attention-DP shared-expert down projection: 1.05 at 512, 0.83 at 1024
    (7720, 5632): 512,  # TP4 GDP in-projection: 1.37 at 256, 0.83 at 512, 0.63 at 1024
    (5632, 640): 4096,  # TP4 GDP out-projection: 1.42 at 1024, 0.44 at 4096
    (5632, 5632): 1024,  # TP4 MLP up and down projections: 0.96 at 512, 0.81 at 1024
    (1792, 5632): 1024,  # TP4 shared-expert up projection: 1.24 at 512, 0.88 at 1024
    (5632, 1792): 1024,  # TP4 shared-expert down projection: 1.31 at 512, 0.87 at 1024
}
#: Most bytes of the one BF16 workspace of the large-M dequant path. A weight that does not fit
#: decodes in chunks of rows.
_LARGE_M_WORKSPACE_BYTES = 64 << 20
#: The matrices whose dense Marlin parts can take the large-M dequant path. They all run on the
#: main stream. The router and the latent projections of the routed experts can run on the
#: family's MoE stream beside the mixer and the shared experts, so they never share the one
#: workspace.
_LARGE_M_SITES = frozenset({"gdp_in", "gdp_out", "up", "down", "shared_up", "shared_down"})
#: The most tokens of a step with attention data parallelism for which the Marlin layout
#: applies: the `max_num_tokens` of the attention DP4 deployment with whole-model evidence for
#: Marlin. The Marlin expert op allocates its activation buffers for all token-slot pairs of the
#: step after the attention-DP allgather. It does not keep the family bound on activation rows
#: (`act_rows`).
_ADP_MARLIN_MAX_TOKENS = 4096
#: (Householder updates per token, key width, value width) of the GDP heads that `gdp_pack` and
#: `gdp_chunk_prefill` take: the `_CHECKPOINT` geometry of the two ops.
_GDP_CHECKPOINT = (3, 128, 64)
#: The smallest and the largest top-k of `index_topk_rows_sm90`, its `_MIN_TOPK` and `_MAX_TOPK`.
#: The op takes a top-k that is a power of two in this range.
_INDEX_TOPK_RANGE = (32, 4096)


def _marlin_requested() -> bool:
    # TRTLLM_SHORTCUT_SM90_NVFP4_MARLIN=1 selects the fused Marlin W4A16 kernels for the
    # NVFP4 projections and expert banks. Marlin is an optional Hopper performance path:
    # the default path dequantizes linear NVFP4 weights to BF16 and multiplies with
    # cuBLAS. The switch is off by default ("0"). Set it to "1" for a deployment after
    # that deployment passes its accuracy and performance checks with Marlin.
    return os.getenv(_MARLIN_SWITCH, "0") == "1"


def _marlin_available() -> bool:
    """Return whether this process can run the Marlin kernels; log the reason if not."""
    if os.getenv("FORCE_DETERMINISTIC", "0") == "1":
        logger.warning_once(
            "NVFP4 SM90: FORCE_DETERMINISTIC=1 keeps the batch-invariant linear W4A16 path; "
            "TRTLLM_SHORTCUT_SM90_NVFP4_MARLIN=1 has no effect",
            key=_MARLIN_LOG_KEY + "_deterministic",
        )
        return False
    if not torch.cuda.is_available():
        reason = "CUDA is not available"
    elif (capability := torch.cuda.get_device_capability()) != (9, 0):
        reason = f"the GPU has compute capability {capability}, not (9, 0)"
    elif not has_marlin_nvfp4():
        reason = "this build does not register the Marlin NVFP4 ops"
    else:
        return True
    logger.warning_once(
        f"NVFP4 SM90: TRTLLM_SHORTCUT_SM90_NVFP4_MARLIN=1 is ignored because {reason}; "
        "using linear W4A16",
        key=_MARLIN_LOG_KEY + "_unavailable",
    )
    return False


def _marlin_fits_the_steps(model_config: Any) -> bool:
    """Return whether the Marlin layout applies to the steps of a deployment; log the reason if not.

    With attention data parallelism, it applies only for a known `max_num_tokens` of at most
    `_ADP_MARLIN_MAX_TOKENS`. The family constructor reads `max_num_tokens` in the same way.
    """
    if not model_config.mapping.enable_attention_dp:
        return True
    tokens = getattr(model_config, "max_num_tokens", None)
    if tokens is not None and 0 < int(tokens) <= _ADP_MARLIN_MAX_TOKENS:
        return True
    logger.warning_once(
        f"NVFP4 SM90: {_MARLIN_SWITCH}=1 has no effect with attention data parallelism and "
        f"max_num_tokens={tokens}; using linear W4A16. The Marlin expert op allocates its "
        "activation buffers for all token-slot pairs after the attention-DP allgather, without "
        "the family bound on activation rows. Attention data parallelism takes Marlin up to "
        f"max_num_tokens={_ADP_MARLIN_MAX_TOKENS}",
        key=_MARLIN_LOG_KEY + "_adp_tokens",
    )
    return False


def _fp8_small_m_requested() -> bool:
    # TRTLLM_SHORTCUT_SM90_FP8_SMALL_M=1 runs the calibrated FP8 projections (attention Q/K/V,
    # O and index, MoE latent, output head) of steps with few tokens in one CuTe DSL kernel
    # each, in place of the activation quantization and the cuBLAS GEMM of each weight. Both
    # quantize the activations with the calibrated input scale. The switch is off by default
    # ("0"). Set it to "1" for a deployment after that deployment passes its accuracy and
    # performance checks with it.
    return os.getenv(_FP8_SMALL_M_SWITCH, "0") == "1"


def _tc_dense_requested() -> bool:
    # TRTLLM_SHORTCUT_SM90_NVFP4_TC_DENSE=1 runs the dense NVFP4 parts of the shapes in
    # _TC_DENSE_MAX_ROWS, for steps with few tokens, in a CuTe DSL kernel on the linear NVFP4
    # layout. With TRTLLM_SHORTCUT_SM90_NVFP4_MARLIN=1 those parts keep a linear copy beside
    # the Marlin layout, and the load logs the extra bytes. It has no effect with attention
    # data parallelism. The switch is off by default ("0"). Set it to "1" for a TP
    # deployment after that deployment passes its accuracy and performance checks with it.
    return os.getenv(_TC_DENSE_SWITCH, "0") == "1"


def _wgmma_moe_requested() -> bool:
    # TRTLLM_SHORTCUT_SM90_NVFP4_WGMMA_MOE=1 runs the routed experts of steps with at least 256
    # tokens, counted after the attention-DP allgather, in the WGMMA kernels of
    # kernels/nvfp4_marlin_sm90/wgmma_moe.py. They read the Marlin expert banks, so the switch
    # adds no weights. It takes effect only with TRTLLM_SHORTCUT_SM90_NVFP4_MARLIN=1 and
    # without moe_disable_finalize_fusion. The switch is off by default ("0"). Set it to "1"
    # for a deployment after that deployment passes its accuracy and performance checks with
    # it.
    return os.getenv(_WGMMA_MOE_SWITCH, "0") == "1"


def _index_scores_requested() -> bool:
    # TRTLLM_SHORTCUT_SM90_NVFP4_INDEX_SCORES=1 scores the BF16 index keys, of the attention
    # layers and the MTP layer, with the SM90 kernels of `index_scores_sm90` in place of
    # `index_scores`. A score sums its products in another order, so near ties of the top-k
    # selection can resolve differently. NVFP4 index keys keep `index_scores_nvfp4`. Set the same
    # value on every rank. The switch is off by default ("0"). Set it to "1" for a deployment
    # after that deployment passes its accuracy and performance checks with it.
    return os.getenv(_INDEX_SCORES_SWITCH, "0") == "1"


def _large_m_requested() -> bool:
    # TRTLLM_SHORTCUT_SM90_NVFP4_LARGE_M_DENSE=1 runs the dense Marlin NVFP4 parts of the GDP
    # in- and out-projections, the dense MLP blocks and the shared experts, for steps with many
    # tokens (from the limit of `_LARGE_M_MIN_ROWS_BY_SHAPE`), as a Triton decode of the Marlin
    # weight to BF16 and a cuBLAS GEMM, in place of the Marlin W4A16 GEMM. It reads the loaded
    # Marlin weights and adds one workspace of at most 64 MiB per rank, allocated at load. It
    # rounds each decoded weight to BF16, so its results are not bitwise those of Marlin. It takes
    # effect only with TRTLLM_SHORTCUT_SM90_NVFP4_MARLIN=1. Set the same value on every rank. The
    # switch is off by default ("0"). Set it to "1" for a deployment after that deployment
    # passes its accuracy and performance checks with it.
    return os.getenv(_LARGE_M_SWITCH, "0") == "1"


def _large_m_plan(
    projections: Mapping[str, Sequence[Projection]], marlin_names: frozenset[str]
) -> dict[str, int]:
    """Return {part name: fewest tokens} of the dense Marlin parts that take the large-M path.

    Only the parts of the matrices in `_LARGE_M_SITES` take it, each with the limit of its
    shape in `_LARGE_M_MIN_ROWS_BY_SHAPE`, else `_LARGE_M_MIN_ROWS`.
    """
    plan = {}
    for name, parts in projections.items():
        if name.split("_", 1)[-1] not in _LARGE_M_SITES:
            continue
        for part in parts:
            if part.is_bank or part.name not in marlin_names:
                continue
            plan[part.name] = _LARGE_M_MIN_ROWS_BY_SHAPE.get(tuple(part.shape), _LARGE_M_MIN_ROWS)
    return plan


def _shape_limits(
    projections: Mapping[str, Sequence[Projection]], plan: Mapping[str, int]
) -> dict[tuple[int, ...], int]:
    """Return {(N, K): fewest tokens} of the parts in a large-M plan."""
    return {
        tuple(part.shape): plan[part.name]
        for parts in projections.values()
        for part in parts
        if part.name in plan
    }


def _relu2_requested() -> bool:
    # TRTLLM_SHORTCUT_SM90_NVFP4_RELU2=1 runs the clamped squared ReLU of the dense MLP blocks
    # and of the shared experts, the MTP layer's too, in one SM90 kernel in place of the family
    # activation, with the bits of the PyTorch expression `moe.soft_clamped_relu2`. The switch is
    # off by default ("0") until the bitwise test of the kernel passes on the GPU build of the
    # deployment. Set it to "1" for a deployment after that deployment passes its accuracy and
    # performance checks with it.
    return os.getenv(_RELU2_SWITCH, "0") == "1"


def _deterministic_refuses(switch: str, kept: str) -> bool:
    """Return whether FORCE_DETERMINISTIC=1 refuses `switch`; log the family path it keeps."""
    if os.getenv("FORCE_DETERMINISTIC", "0") != "1":
        return False
    logger.warning_once(
        f"NVFP4 SM90: FORCE_DETERMINISTIC=1 keeps {kept}; {switch}=1 has no effect",
        key=_OPTION_LOG_KEY + switch + "_deterministic",
    )
    return True


def _small_m_available(switch: str) -> bool:
    """Return whether this process can run the small-M kernels; log the reason if not."""
    if os.getenv("FORCE_DETERMINISTIC", "0") == "1":
        logger.warning_once(
            f"NVFP4 SM90: FORCE_DETERMINISTIC=1 keeps the fixed-row projections; {switch}=1 "
            "has no effect",
            key=_SMALL_M_LOG_KEY + switch + "_deterministic",
        )
        return False
    if not torch.cuda.is_available():
        reason = "CUDA is not available"
    elif (capability := torch.cuda.get_device_capability()) != (9, 0):
        reason = f"the GPU has compute capability {capability}, not (9, 0)"
    else:
        return True
    logger.warning_once(
        f"NVFP4 SM90: {switch}=1 is ignored because {reason}",
        key=_SMALL_M_LOG_KEY + switch + "_unavailable",
    )
    return False


def _tc_dense_plan(
    projections: Mapping[str, Sequence[Projection]], *, attention_dp: bool
) -> dict[str, int]:
    """Return {part name: most tokens} of the dense NVFP4 parts that run the small-M TC kernel.

    Only the shapes of `_TC_DENSE_MAX_ROWS` take it. With attention data parallelism each
    rank runs the dense projections on its own rows with the whole weight, so no part does.
    """
    if attention_dp:
        logger.warning_once(
            f"NVFP4 SM90: {_TC_DENSE_SWITCH}=1 has no effect with attention data parallelism",
            key=_SMALL_M_LOG_KEY + "_adp",
        )
        return {}
    plan = {}
    for parts in projections.values():
        for part in parts:
            if part.algorithm != "NVFP4" or part.is_bank:
                continue
            max_rows = _TC_DENSE_MAX_ROWS.get(tuple(part.shape), 0)
            if max_rows and tc_dense_supports(*part.shape):
                plan[part.name] = max_rows
    return plan


def _linear_copy_bytes(
    projections: Mapping[str, Sequence[Projection]], copies: frozenset[str]
) -> int:
    """Return the bytes of the linear copies that the Marlin parts in ``copies`` keep."""
    return sum(
        part.linear_bytes()
        for parts in projections.values()
        for part in parts
        if part.name in copies
    )


def _marlin_layout_names(
    projections: Mapping[str, Sequence[Projection]], clamp: float
) -> frozenset[str]:
    """Return the parts that take the Marlin layout when the deployment selects Marlin.

    The Marlin and TC expert activations agree with `moe.clamped_relu2` only for a finite
    clamp above zero. For another clamp, the expert banks keep the linear layout. The dense
    parts do not use the clamp, so they can take the Marlin layout.
    """
    banks = math.isfinite(clamp) and clamp > 0
    if not banks:
        logger.warning_once(
            f"NVFP4 SM90: activation_clamp_value={clamp} is not finite and above zero, so the "
            "expert banks use linear W4A16; the dense NVFP4 projections use Marlin",
            key=_MARLIN_LOG_KEY + "_clamp",
        )
    return marlin_projection_names(projections, banks=banks)


def _marlin_bank_slots(
    projections: Mapping[str, Sequence[Projection]], marlin_names: frozenset[str]
) -> frozenset[int]:
    """Return the expert slots per rank of the Marlin expert banks, ``[slots, inter, latent]``."""
    return frozenset(
        part.shape[0]
        for name, parts in projections.items()
        if name.endswith("experts_up")
        for part in parts
        if part.is_bank and part.name in marlin_names
    )


def _marlin_max_inter(
    projections: Mapping[str, Sequence[Projection]], marlin_names: frozenset[str]
) -> int:
    """Return the largest ``inter`` of the Marlin expert banks, or 0 without Marlin banks.

    An up bank has the shape ``[experts, inter, latent]``.
    """
    return max(
        (
            part.shape[-2]
            for name, parts in projections.items()
            if name.endswith("experts_up")
            for part in parts
            if part.is_bank and part.name in marlin_names
        ),
        default=0,
    )


class Nvfp4Sm90Decoder(Sm90ShortcutDecoder):
    # SM90 family bindings. Each takes effect where the family code reads it. Each gives the
    # bits of the family default. The class binds the GDP prefill layout for every deployment
    # of this ModelCore. The constructor binds the index top-k order and the MTP verify
    # convolution only where the deployment stays in the domain of the op
    # (`_select_index_topk`, `_select_verify_conv`). This class keeps the family GDP prefill
    # recurrence and applies no load-time switch; it reads a set switch only to log that it has
    # no effect. `Nvfp4Sm90Tp4Adp4Decoder` binds the chunked recurrence and applies the switches.
    #: The SM90 copy kernel lays out the GDP prefill substeps, bit for bit as `pack_substeps`.
    gdp_prefill_pack = gdp_pack
    #: Whether the constructor applies the opt-in load-time switches, such as
    #: TRTLLM_SHORTCUT_SM90_NVFP4_MARLIN. Only `Nvfp4Sm90Tp4Adp4Decoder` applies them: its
    #: layouts have whole-model accuracy evidence for this ModelCore. This class keeps the
    #: family MLP, MoE and output head and the linear W4A16 layout. It logs a warning once for
    #: each switch that is set.
    load_time_switches: ClassVar[bool] = False

    def __init__(self, model_config: Any) -> None:
        self.quant_config = model_config.quant_config
        self.nvfp4_kv = self.quant_config.quant_mode.has_fp4_kv_cache()
        self.weight_manifest, self.logical_shapes, self.projections = plan_weights(model_config)
        self.use_marlin = (
            self._switch_on(_MARLIN_SWITCH, _marlin_requested)
            and _marlin_available()
            and _marlin_fits_the_steps(model_config)
        )
        # ShortcutDecoder.clamp, which the expert ops get, comes from the same config value.
        self.marlin_names = (
            _marlin_layout_names(
                self.projections, float(model_config.pretrained_config.activation_clamp_value)
            )
            if self.use_marlin
            else frozenset()
        )
        fp8_small_m = self._switch_on(_FP8_SMALL_M_SWITCH, _fp8_small_m_requested)
        self.fp8_small_m = fp8_small_m and _small_m_available(_FP8_SMALL_M_SWITCH)
        tc_dense = self._switch_on(_TC_DENSE_SWITCH, _tc_dense_requested)
        self.tc_dense_plan = (
            _tc_dense_plan(self.projections, attention_dp=model_config.mapping.enable_attention_dp)
            if tc_dense and _small_m_available(_TC_DENSE_SWITCH)
            else {}
        )
        # The TC kernel reads only the linear layout, so a Marlin part that runs it keeps a
        # linear copy. A linear part needs none.
        self.tc_dense_copies = frozenset(
            name for name in self.tc_dense_plan if name in self.marlin_names
        )
        #: (N, K, most tokens) of the projections that run a small-M kernel. The views add
        #: them, the CausalLM adds its output head, and build_layer_views compiles their
        #: kernel variants.
        self.fp8_small_m_shapes: set[tuple[int, int, int]] = set()
        self.tc_dense_shapes: set[tuple[int, int, int]] = set()
        if self.tc_dense_plan:
            extra = _linear_copy_bytes(self.projections, self.tc_dense_copies)
            logger.info(
                f"NVFP4 SM90: {len(self.tc_dense_plan)} dense NVFP4 parts run the small-M TC "
                f"kernel for few tokens; {len(self.tc_dense_copies)} of them keep a linear copy "
                f"beside the Marlin layout: {extra / 2**30:.3f} GiB more weights on this rank"
            )
        #: {part name: fewest tokens} of the dense Marlin parts that run the large-M path.
        self.large_m_plan = self._select_large_m()
        # The family constructor reads index_scores_op and index_topk_op when it builds the index
        # state.
        self._select_index_scores()
        self._select_index_topk(model_config.pretrained_config.index_topk)
        super().__init__(model_config)
        if self.large_m_plan:
            # One workspace for every part of the plan: the parts run one after another on the
            # main stream. It is a buffer, so that memory init gives it CUDA storage before the
            # KV cache is sized. Its contents need no start value.
            device = next(iter(self.w.values())).device
            shapes = {
                tuple(part.shape)
                for parts in self.projections.values()
                for part in parts
                if part.name in self.large_m_plan
            }
            elements = large_m_workspace_elements(shapes, _LARGE_M_WORKSPACE_BYTES)
            workspace = torch.empty(elements, dtype=torch.bfloat16, device=device)
            self.register_buffer("large_m_workspace", workspace, persistent=False)
            logger.info(
                f"NVFP4 SM90: {len(self.large_m_plan)} dense Marlin parts run the large-M dequant "
                f"path; its workspace takes {elements * 2 / 2**20:.1f} MiB on this rank"
            )
        else:
            self.large_m_workspace = None
        marlin_banks = any(
            part.is_bank and part.name in self.marlin_names
            for parts in self.projections.values()
            for part in parts
        )
        # moe_disable_finalize_fusion keeps the expert op on the Marlin path on each step.
        # Both paths sum the top-k slots in the same fixed order. The TC kernels decode a
        # subnormal block scale exactly and Marlin decodes it to zero, so without the TC
        # workspace every token count gets the Marlin decode.
        self.marlin_tc = marlin_banks and not model_config.moe_disable_finalize_fusion
        if marlin_banks:
            # Lock buffer of the Marlin MoE GEMMs: 4 entries per SM, shared by every layer
            # because the routed experts of the layers run one after another, also when the
            # family's MoE stream runs them between a fork and a join. Only the routed expert
            # op reads it, so the mixer and the shared experts on the main stream do not.
            device = next(iter(self.w.values())).device
            workspace = torch.zeros(self.num_sms * 4, dtype=torch.int32, device=device)
            self.register_buffer("marlin_workspace", workspace, persistent=False)
        else:
            self.marlin_workspace = None
        if self.marlin_tc:
            # Buffers of the TC expert kernels, which the expert op runs for few tokens; one
            # workspace for every layer, as above. Each field is a buffer, so that memory
            # init gives it CUDA storage. Marlin banks have inter and latent multiples of
            # 128, which the TC kernels also need.
            max_inter = _marlin_max_inter(self.projections, self.marlin_names)
            tc_workspace = make_tc_workspace(_TC_MAX_SLOTS, max_inter, self.marlin_workspace.device)
            for field in fields(tc_workspace):
                self.register_buffer(
                    _TC_BUFFER_PREFIX + field.name,
                    getattr(tc_workspace, field.name),
                    persistent=False,
                )
        elif marlin_banks:
            logger.warning_once(
                "NVFP4 SM90: moe_disable_finalize_fusion keeps the Marlin expert GEMMs on each "
                "step, also on the steps with few tokens that the TC expert kernels would run",
                key=_MARLIN_LOG_KEY + "_tc",
            )
        # The WGMMA expert kernels run the steps with many tokens on the same Marlin banks.
        # Like the TC kernels, they need finalize fusion.
        wgmma_requested = self._switch_on(_WGMMA_MOE_SWITCH, _wgmma_moe_requested)
        self.marlin_wgmma = (
            Nvfp4MarlinWgmmaMoeConfig(ep_size=self.moe_ep_size, num_sms=self.num_sms)
            if wgmma_requested and self.marlin_tc
            else None
        )
        if self.marlin_wgmma is not None:
            logger.info_once(
                f"NVFP4 SM90: the routed experts of steps with at least {_WGMMA_MIN_TOKENS} "
                "tokens run the WGMMA expert kernels on the Marlin banks; no weights are added",
                key=_MARLIN_LOG_KEY + "_wgmma_on",
            )
        elif wgmma_requested:
            logger.warning_once(
                f"NVFP4 SM90: {_WGMMA_MOE_SWITCH}=1 has no effect without the Marlin expert "
                "banks or with moe_disable_finalize_fusion",
                key=_MARLIN_LOG_KEY + "_wgmma_off",
            )
        # build_layer_views sets the TC workspace from the buffers. Without them it stays
        # None, and the expert op runs no TC kernel.
        self.marlin_tc_workspace: Nvfp4MarlinTcMoeWorkspace | None = None
        # They read the step geometry and the step limits that the family constructor sets.
        self.relu2_kernel = self._select_relu2()
        self._select_verify_conv()

    def _switch_on(self, switch: str, requested: Callable[[], bool]) -> bool:
        """Return whether the load-time `switch`, which `requested` reads, applies to this decoder.

        A decoder with `load_time_switches` applies each switch that is set. Another decoder
        applies none. It reads a set switch only to log once that the switch has no effect.
        """
        if not requested():
            return False
        if self.load_time_switches:
            return True
        logger.warning_once(
            f"NVFP4 SM90: {switch}=1 has no effect: the switch takes effect only in the attention "
            "TP4 (MoE TP4) and attention DP4 (MoE EP4) deployments that "
            "ShortcutNvfp4Sm90Tp4Adp4ForCausalLM serves",
            key=_OPTION_LOG_KEY + switch + "_layout",
        )
        return False

    def _select_large_m(self) -> dict[str, int]:
        """Return the large-M plan when its switch selects it, else an empty plan."""
        if not self._switch_on(_LARGE_M_SWITCH, _large_m_requested):
            return {}
        if not self.use_marlin:
            logger.warning_once(
                f"NVFP4 SM90: {_LARGE_M_SWITCH}=1 has no effect without the Marlin layout "
                "(TRTLLM_SHORTCUT_SM90_NVFP4_MARLIN=1 on an SM90 build with the Marlin ops)",
                key=_OPTION_LOG_KEY + _LARGE_M_SWITCH + "_no_marlin",
            )
            return {}
        plan = _large_m_plan(self.projections, self.marlin_names)
        logger.info_once(
            f"NVFP4 SM90: {_LARGE_M_SWITCH}=1: the steps with many tokens run the dense Marlin "
            "parts as a BF16 decode and cuBLAS, which round other than Marlin; fewest tokens by "
            f"(N, K): {sorted(set(_shape_limits(self.projections, plan).items()))}",
            key=_OPTION_LOG_KEY + _LARGE_M_SWITCH + "_on",
        )
        return plan

    def _select_relu2(self) -> bool:
        """Bind the one-kernel MLP activation on this decoder when its switch selects it."""
        if not self._switch_on(_RELU2_SWITCH, _relu2_requested):
            return False
        if _deterministic_refuses(_RELU2_SWITCH, "the family MLP activation"):
            return False
        if self.dtype != torch.bfloat16:
            logger.warning_once(
                f"NVFP4 SM90: {_RELU2_SWITCH}=1 has no effect: the activations are "
                f"{self.dtype}, not BF16",
                key=_OPTION_LOG_KEY + _RELU2_SWITCH + "_dtype",
            )
            return False
        self._mlp = self._relu2_mlp
        logger.info_once(
            f"NVFP4 SM90: {_RELU2_SWITCH}=1 runs the clamped squared ReLU of the dense MLP blocks "
            "and the shared experts in one kernel, bit for bit as the default",
            key=_OPTION_LOG_KEY + _RELU2_SWITCH + "_on",
        )
        return True

    def _relu2_mlp(
        self,
        x: torch.Tensor,
        up: Any,
        down: Any,
        tp_reduce: Callable[[torch.Tensor], torch.Tensor],
        layer: int | None = None,
        lora_params: Any = None,
        *,
        x_q: Any = None,
        plan_down: Any = None,
    ) -> torch.Tensor:
        """`_mlp` with the clamped squared ReLU in one kernel, bit for bit.

        This decoder builds no quant plans (`ShortcutDecoder._quant_plan`), so the family passes
        `x_q=None` and `plan_down=None`, and the down projection reads the BF16 activation.
        """
        del plan_down
        h = nvfp4_sm90_clamped_relu2(
            self._adapted_mm(x, up, "up", layer, lora_params, quantized=x_q), self.clamp
        )
        return tp_reduce(self._adapted_mm(h, down, "down", layer, lora_params))

    def _select_index_scores(self) -> None:
        """Bind the SM90 index scores op on this decoder when its switch selects it.

        Without the switch, or under FORCE_DETERMINISTIC=1, the decoder keeps the family's op.
        The op is an op instance, so the family constructor reads it off the decoder as the op
        itself.
        """
        if not self._switch_on(_INDEX_SCORES_SWITCH, _index_scores_requested):
            return
        if _deterministic_refuses(_INDEX_SCORES_SWITCH, "the family index scores op"):
            return
        self.index_scores_op = index_scores_sm90
        logger.info_once(
            f"NVFP4 SM90: {_INDEX_SCORES_SWITCH}=1 scores the BF16 index keys with the SM90 "
            "kernels, which sum each score in another order than the default",
            key=_OPTION_LOG_KEY + _INDEX_SCORES_SWITCH + "_on",
        )

    def _select_index_topk(self, topk: int | None) -> None:
        """Bind the SM90 index top-k op on this decoder for a checkpoint top-k in its domain.

        `index_topk_rows_sm90` takes a top-k that is a power of two in `_INDEX_TOPK_RANGE`. For
        another top-k, the decoder keeps the family's op. Without a top-k, no index state exists.
        The op is an op instance, so the family constructor reads it off the decoder as the op
        itself.
        """
        low, high = _INDEX_TOPK_RANGE
        if topk is not None and low <= topk <= high and topk & (topk - 1) == 0:
            self.index_topk_op = index_topk_rows_sm90

    def _select_verify_conv(self) -> None:
        """Bind the SM90 MTP verify convolution on this decoder in the domain of the op.

        A verify step holds at most `max_batch_size` requests of `max_draft_len + 1` tokens, and
        each rank convolves `gdp_conv` channels. `causal_conv_verify` takes at most
        `VERIFY_MAX_REQUESTS` requests of at most `VERIFY_MAX_STEPS` tokens of at most
        `VERIFY_MAX_CHANNELS` channels. Outside that domain, or without a known
        `max_batch_size`, the decoder keeps the family's per-position convolution. The GDP mixer
        reads the op off the decoder on each verify step.
        """
        requests, steps = self._max_batch_size, self._max_draft_len + 1
        if (
            requests is not None
            and requests <= VERIFY_MAX_REQUESTS
            and steps <= VERIFY_MAX_STEPS
            and self.gdp_conv <= VERIFY_MAX_CHANNELS
        ):
            self.gdp_verify_conv = causal_conv_verify

    def _declare_matrix(
        self,
        weights: dict[str, torch.nn.Parameter],
        name: str,
        shape: tuple[int, ...],
        P: Callable[..., torch.nn.Parameter],
    ) -> None:
        if shape != self.logical_shapes[name]:
            raise ValueError(f"{name}: declared shape {shape} differs from the weight plan")
        parts = self.projections.get(name)
        if not parts:
            super()._declare_matrix(weights, name, shape, P)
            return
        for part in parts:
            part.declare(weights, P, marlin=part.name in self.marlin_names)
            if part.name in self.tc_dense_copies:
                part.linear_copy().declare(weights, P)

    def _matrix_view(self, name: str) -> Any:
        if name not in self.projections:
            return super()._matrix_view(name)
        parts = self.projections[name]
        dense = len(self.logical_shapes[name]) == 2
        if dense and self.fp8_small_m:
            fp8_view = self._fp8_small_m_view(parts)
            if fp8_view is not None:
                return bind_projection(fp8_view)
        views = [self._part_view(part) for part in parts]
        view = views[0] if len(views) == 1 else views
        return bind_projection(view) if dense else view

    def _part_view(self, part: Projection) -> Any:
        """The view of one part; a part of the TC plan also runs the small-M TC kernel."""
        marlin = part.name in self.marlin_names
        view = part.view(self.w, marlin=marlin)
        max_rows = self.tc_dense_plan.get(part.name, 0)
        large_m = self.large_m_plan.get(part.name, 0)
        if not max_rows:
            if large_m:
                return Nvfp4MarlinLargeMProjection(
                    **{f.name: getattr(view, f.name) for f in fields(view)},
                    min_rows=large_m,
                    workspace=self.large_m_workspace,
                )
            return view
        self.tc_dense_shapes.add((*part.shape, max_rows))
        if not marlin:
            return Nvfp4TcDenseProjection(
                view.weight, view.block_scales, view.weight_scale_2, max_rows
            )
        linear = part.linear_copy().view(self.w)
        tc = Nvfp4TcDenseProjection(
            linear.weight,
            linear.block_scales,
            linear.weight_scale_2,
            max_rows,
            view.weight,
            view.scale,
            view.global_scale,
            view.size_n_pad,
            view.size_k_pad,
        )
        if not large_m:
            return tc
        return Nvfp4TcDenseLargeMProjection(
            **{f.name: getattr(tc, f.name) for f in fields(tc)},
            large_m_rows=large_m,
            large_m_workspace=self.large_m_workspace,
        )

    def _fp8_small_m_view(self, parts: Sequence[Projection]) -> Fp8SmallMProjection | None:
        """One view of the FP8 parts of a matrix, as Q, K and V, for the small-M kernel.

        None for a matrix with a part in another format or with shapes the kernel does not
        take; that matrix keeps a view for each part.
        """
        if not parts or any(part.algorithm != "FP8" for part in parts):
            return None
        rows = [part.shape[0] for part in parts]
        k = parts[0].shape[1]
        max_rows = fp8_small_m_max_rows(rows, k)
        if max_rows == 0:
            return None
        self.fp8_small_m_shapes.add((sum(rows), k, max_rows))
        views = [part.view(self.w) for part in parts]
        return Fp8SmallMProjection(
            tuple(view.weight for view in views),
            tuple(view.input_scale for view in views),
            tuple(view.weight_scale for view in views),
            max_rows,
        )

    def _declare_attention(
        self,
        w: dict[str, torch.nn.Parameter],
        prefix: str,
        P: Callable[..., torch.nn.Parameter],
    ) -> None:
        super()._declare_attention(w, prefix, P)
        if self.nvfp4_kv:
            w[prefix + "kv_scales"] = P(3, dtype=torch.float32)
            w[prefix + "inv_kv_scales"] = P(3, dtype=torch.float32)

    def _attention_views(self, prefix: str) -> dict[str, Any]:
        views = super()._attention_views(prefix)
        if self.nvfp4_kv:
            views["kv_scales"] = self.w[prefix + "kv_scales"]
            views["inv_kv_scales"] = self.w[prefix + "inv_kv_scales"]
        return views

    def _moe_views(self, prefix: str) -> dict:
        views = super()._moe_views(prefix)
        if isinstance(views["experts_up"], Nvfp4MarlinExpertBank):
            # marlin_names is empty under FORCE_DETERMINISTIC=1, so a Marlin bank never
            # meets the batch-invariant expert op of Sm90ShortcutDecoder._moe_views.
            assert not self.batch_invariant
            assert isinstance(views["experts_down"], Nvfp4MarlinExpertBank)
            views["expert_op"] = partial(
                grouped_nvfp4_marlin_experts,
                workspace=self.marlin_workspace,
                tc_workspace=self.marlin_tc_workspace,
                wgmma=self.marlin_wgmma,
            )
        return views

    def build_layer_views(self) -> None:
        if self.marlin_tc:
            # Memory init replaces each buffer with a new CUDA tensor, so the TC workspace
            # takes its fields from the buffers here, after the load. _moe_views binds it.
            self.marlin_tc_workspace = Nvfp4MarlinTcMoeWorkspace(
                **{
                    field.name: getattr(self, _TC_BUFFER_PREFIX + field.name)
                    for field in fields(Nvfp4MarlinTcMoeWorkspace)
                }
            )
        super().build_layer_views()
        # Meta initialization gives the workspace uninitialized CUDA storage, and the
        # Marlin MoE GEMMs need zeroed locks. They leave the locks zeroed after each call.
        # This runs after the weights load and before CUDA graph capture.
        if self.marlin_workspace is not None:
            self.marlin_workspace.zero_()
        if self.marlin_tc:
            # The TC workspace needs no start value. The TC kernels compile here, so no step
            # compiles them.
            precompile_tc_experts(self.marlin_workspace.device)
        if self.marlin_wgmma is not None:
            # The WGMMA kernels and the routing kernels for the slot count of the banks compile
            # here, so no step compiles them.
            precompile_wgmma_experts(
                self.marlin_workspace.device,
                _marlin_bank_slots(self.projections, self.marlin_names),
            )
        # The views have added the shapes of the small-M kernels, and the CausalLM its output
        # head. Their kernel variants compile here, before CUDA graph capture.
        device = next(iter(self.w.values())).device
        if self.tc_dense_shapes:
            precompile_tc_dense(
                device,
                {
                    cfg
                    for n, k, rows in self.tc_dense_shapes
                    for cfg in tc_dense_configs(n, k, rows)
                },
            )
        if self.fp8_small_m_shapes:
            precompile_fp8_small_m(
                device,
                {
                    cfg
                    for n, k, rows in self.fp8_small_m_shapes
                    for cfg in fp8_small_m_configs(n, k, rows)
                },
            )
            logger.info_once(
                "NVFP4 SM90: the small-M FP8 kernel runs the FP8 projections of (N, K, most "
                f"tokens) {sorted(self.fp8_small_m_shapes)}",
                key=_SMALL_M_LOG_KEY + "_fp8_shapes",
            )
        if device.type != "cuda":
            return
        if self.relu2_kernel:
            # The intermediate widths of the dense MLP blocks and of the shared experts.
            warm_up_clamped_relu2((self.inter, self.shared_inter), device)
        if self.large_m_plan:
            # Each part decodes its chunks once, which compiles the kernel variants that its
            # steps launch, so no step compiles one. This runs before CUDA graph capture.
            w = self.w
            for parts in self.projections.values():
                for part in parts:
                    if part.name in self.large_m_plan:
                        warm_up_large_m(
                            w[part.name],
                            w[part.name + "_weight_scale"],
                            w[part.name + "_weight_scale_2"],
                            *part.shape,
                            self.large_m_workspace,
                        )

    _grouped_experts = staticmethod(grouped_nvfp4_w4a16_experts)


class Nvfp4Sm90Tp4Adp4Decoder(Nvfp4Sm90Decoder):
    """`Nvfp4Sm90Decoder` with the SM90 chunked GDP prefill recurrence and the load-time switches.

    `ShortcutNvfp4Sm90Tp4Adp4ForCausalLM` builds this decoder for the deployments that its
    `serves` accepts.
    """

    #: The SM90 op runs the recurrence of a GDP prefill step of more than `RECURRENT_ROWS`
    #: substep rows in chunked form, which rounds differently from `gdp_recurrent`; shorter
    #: steps run `gdp_recurrent`. FORCE_DETERMINISTIC=1 disables the chunked recurrence: the
    #: family constructor restores the family prefill dispatch.
    #: It reads FP32 recurrent state, the only state dtype that routing admits on SM90.
    gdp_prefill_recurrence = gdp_chunk_prefill
    #: The layouts of this decoder have whole-model accuracy evidence for this ModelCore, so
    #: the constructor applies the load-time switches. Each switch stays off by default.
    load_time_switches = True


class ShortcutNvfp4Sm90ForCausalLM(ShortcutSm90ForCausalLM):
    decoder_cls = Nvfp4Sm90Decoder
    weight_loader = staticmethod(load)

    def __init__(self, model_config: Any) -> None:
        super().__init__(model_config)
        if getattr(self, "lm_head", None) is not None:
            head = self.lm_head
            # With attention data parallelism every rank holds the whole output head; its
            # steps keep the cuBLAS projection.
            n, k = head.weight.shape
            max_rows = (
                fp8_small_m_max_rows((n,), k)
                if self.model.fp8_small_m and not model_config.mapping.enable_attention_dp
                else 0
            )
            if max_rows:
                # Steps with few tokens, the draft steps of MTP for example, run the small-M
                # kernel with the calibrated input scale; build_layer_views compiles it.
                self.model.fp8_small_m_shapes.add((n, k, max_rows))
                self._bind_lm_head_linear(
                    lambda x: fp8_small_m_projection(
                        x, (head.weight,), (head.input_scale,), (head.weight_scale,), max_rows
                    )
                )
                return
            # Route calibrated FP8 lm_head through Hopper full-FP32 accumulation
            # (use_fast_accum=False) and fixed-row bucketing when batch_invariant=True,
            # reading weight/scales off head dynamically for MetaInitMode compatibility.
            self._bind_lm_head_linear(
                lambda x: fp8_projection_sm90(x, head.weight, head.input_scale, head.weight_scale)
            )


class ShortcutNvfp4Sm90Tp4Adp4ForCausalLM(ShortcutNvfp4Sm90ForCausalLM):
    """The NVFP4 Hopper (SM90) model with `Nvfp4Sm90Tp4Adp4Decoder`, for attention TP4 with MoE
    TP4 and for attention DP4 with MoE EP4.

    The chunked prefill recurrence of that decoder does not give the bits of the family
    recurrence. The load-time switches that it applies select other kernels and layouts. Only
    `layouts` have whole-model accuracy evidence for this code, so this class serves only them.
    Routing returns this class, or its multimodal composite, for the deployments that `serves`
    accepts. The other deployments of this ModelCore run `ShortcutNvfp4Sm90ForCausalLM`, which
    keeps the family recurrence and applies no load-time switch. It reads a set switch only to
    log that the switch has no effect.
    """

    decoder_cls = Nvfp4Sm90Tp4Adp4Decoder

    #: (world size, attention DP, MoE TP, MoE EP) of the layouts that this class serves.
    layouts: ClassVar[frozenset[tuple[int, bool, int, int]]] = frozenset(
        {(4, False, 4, 1), (4, True, 1, 4)}
    )

    @classmethod
    def serves(cls, model_config: Any, llm_args: Any) -> bool:
        """Whether this class serves a deployment that routing sends to this ModelCore.

        The class serves one pipeline stage in one of `layouts`, without LoRA adapters and
        without an encoder tower. A multimodal checkpoint with `disable_mm_encoder=True` has no
        encoder tower. Each prefill step also stays in the domains of `gdp_pack` and
        `gdp_chunk_prefill`. The GDP heads have the geometry `_GDP_CHECKPOINT`. A rank holds
        `gdp_num_heads` divided by the attention TP size, or all heads with attention data
        parallelism: at least one, and at most `PACK_MAX_HEADS` and `CHUNK_MAX_HEADS`. The
        scheduler puts at most `max_num_tokens` tokens and `max_batch_size` sequences in a step.
        A step then has at most `PACK_MAX_TOKENS` tokens, at most `MAX_ROWS` substep rows,
        `gdp_num_householder` for each token, and at most `MAX_SEQUENCES` sequences. The gate
        clamp keeps each log gate at `MIN_LOG_GATE` or above.
        """
        mapping = model_config.mapping
        cfg = model_config.pretrained_config
        layout = (
            mapping.world_size,
            mapping.enable_attention_dp,
            mapping.moe_tp_size,
            mapping.moe_ep_size,
        )
        media = bool(getattr(cfg, "media_config", None))
        tokens = getattr(llm_args, "max_num_tokens", None)
        sequences = getattr(llm_args, "max_batch_size", None)
        clamp = cfg.gdp_g_clamp_value
        heads = cfg.gdp_num_heads // (1 if mapping.enable_attention_dp else mapping.tp_size)
        geometry = (cfg.gdp_num_householder, cfg.gdp_key_head_dim, cfg.gdp_head_dim)
        return (
            layout in cls.layouts
            and mapping.pp_size == 1
            and model_config.lora_config is None
            and (not media or llm_args.disable_mm_encoder)
            and geometry == _GDP_CHECKPOINT
            and 1 <= heads <= min(PACK_MAX_HEADS, CHUNK_MAX_HEADS)
            and tokens is not None
            and tokens <= PACK_MAX_TOKENS
            and tokens * cfg.gdp_num_householder <= MAX_ROWS
            and sequences is not None
            and sequences <= MAX_SEQUENCES
            and clamp is not None
            and 0 < clamp <= -MIN_LOG_GATE
        )
