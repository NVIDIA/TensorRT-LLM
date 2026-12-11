# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``dep_cute_experts``: a DEP rank's decode expert call on the Rubin CuTe DSL grouped GEMMs.

Step 5 of ``moe.py``'s sequence (the experts over the rank's slot window on the received rows,
unfinalized) runs the TEP target's ``PrefillCuteDslExperts`` op at tile 128 instead of the
built-in TRTLLM-gen expert op: ``moe_sort`` at tile 128, the gather + grouped GEMM + SwiGLU +
NVFP4 quantization kernel (FC1, TRTLLM-gen's gated layout and epilogue arithmetic), then the
grouped GEMM (FC2) storing one BF16 row per permuted row. It returns the built-in op's
``(gemm2_output, expanded_idx_to_permuted_idx)`` contract, so the built-in finalize reads it
unchanged; slots outside the window (other ranks' slots and the dispatch's ``-1`` padding)
get no permuted row, as in the built-in op.

The op reads the layer's TRTLLM-gen weight tensors (shuffled rows, 128x4 swizzled block
scales, the per-expert FC1 / FC2 alphas) as views on every call, so no second weight copy
exists. The routing weights go in as the FP32 tensor the transport carried: the op only sorts
them with the slots (the finalize applies the weights), so they need no BF16 rounding.

Numerics: the FC1 codes and block scales and the FC2 rows are the built-in op's bits (the two
paths use the same arithmetic; ``test_dep_cute_experts.py`` checks the expert rows and the
built-in finalize output bitwise), so the lever is bit-identical to the built-in decode step.

Tactics: one row bucket (``TACTICS``). The kernels compile per tactic, not per row count
(their shapes are runtime arguments), so one ``prepare`` call outside any capture compiles
everything a captured graph launches. The cached FC1 / FC2 scales are dropped after it and
rebuilt by the first call (the engine runs every graph's batch eagerly once before capturing
it); a captured call whose scales are not current raises instead of capturing their build.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch

from . import _tep

#: The SM version this lever is written for: Rubin (sm107).
SERVED_SM = 107

#: Routing tile and the kernels' M tile.
TILE = 128

#: (FC1, FC2) per smallest row count, largest first, at ``TILE``: one bucket.
#: FC1 = (mma_tiler, mma_inst_shape, cluster_shape_mn, raster_along_m, a_path);
#: FC2 = (mma_tiler, mma_inst_shape, cluster_shape_mn, raster_along_m).
TACTICS: Tuple[Tuple[int, tuple, tuple], ...] = (
    (
        0,
        ((128, 256, 256), (128, 256, 128), (1, 1), False, "cpasync"),
        ((128, 256, 256), (128, 256, 128), (1, 1), False),
    ),
)

#: Rows of the compile call ``prepare`` makes (any count compiles the same kernels).
PREPARE_ROWS = 128

#: The leaf attributes a SwiGLU NVFP4 leaf without extras leaves unset.
_UNSET_EXTRAS = ("act_alpha", "act_beta", "act_clamp", "fc31_act_scale")

#: The scale tensors the op reads.
_SCALES = ("fc31_alpha", "fc31_scale_c", "fc2_alpha", "fc2_input_scale")

#: ``dep_cute_pdl``: the FC1 kernel signals its programmatic dependent right after its own
#: grid-dependency wait, and the FC2 kernel launches with PDL (its TMA and epilogue warps wait
#: on FC1 before they read A or write C) after an L2 prefetch of its first tile's first
#: ``PDL_PREFETCH_K_TILES`` weight k-tiles. FC2's prologue and first weight reads then overlap
#: FC1's last, under-filled wave. Launch options only: the rows are the same bits.
PDL_PREFETCH_K_TILES = 4
PDL_FC1_OPTIONS = {"early_launch_dependents": True}
PDL_FC2_OPTIONS = {"use_pdl": True, "pdl_prefetch_k_tiles": PDL_PREFETCH_K_TILES}

#: ``dep_cute_handoff`` (on ``dep_cute_pdl``): the FC1 kernel publishes every stored output tile
#: on its M tile's ready counter (release, gpu scope) and the FC2 kernel's TMA warp acquires the
#: counter of each tile's M tile before it loads A / SFA, instead of one grid-dependency wait for
#: the whole FC1 grid; the last FC2 tile of an M tile resets its counters. FC2 tiles of finished M
#: tiles then run on the SMs FC1's last wave leaves. The loads, MMAs and stores are unchanged.
HANDOFF_FC1_OPTIONS = dict(PDL_FC1_OPTIONS, mtile_handoff=True)
HANDOFF_FC2_OPTIONS = dict(PDL_FC2_OPTIONS, mtile_handoff=True)


def op_module():
    """The TEP target's op module (``ops.moe.prefill_cutedsl_experts``)."""
    return _tep.module("ops.moe.prefill_cutedsl_experts")


def _backend(moe):
    experts = moe.experts
    return getattr(experts, "backend", experts)


def refusal(moe) -> Optional[str]:
    """Why this layer's experts cannot run the op, or None if they can.

    The BF16 layers (0 and 61) and any leaf that is not the native TRTLLM-gen NVFP4 SwiGLU
    leaf over a static slot window keep the built-in expert call.
    """
    from tensorrt_llm._torch.moe.fused_moe.moe_op_backend import TRTLLMOpBackend
    from tensorrt_llm._torch.utils import ActivationType

    from . import moe as _moe

    backend = _backend(moe)
    if not _moe.nvfp4_experts(moe.experts):
        return "the experts are not NVFP4"
    if not isinstance(getattr(backend, "op_backend", None), TRTLLMOpBackend):
        return "the experts are not the native TRTLLM-gen NVFP4 leaf"
    if not _moe.static_placement(moe.experts):
        return "the expert placement is not static"
    for name in ("num_slots", "slot_start", "expert_size_per_partition"):
        if getattr(backend, name, None) is None:
            return f"the leaf has no {name}"
    if getattr(backend, "bias", False):
        return "the experts carry biases"
    for name in _UNSET_EXTRAS:
        if getattr(backend, name, None) is not None:
            return f"the experts carry {name}"
    if int(backend.activation_type) != int(ActivationType.Swiglu):
        return "the experts are not plain SwiGLU"
    for name in _SCALES:
        if getattr(backend, name, None) is None:
            return f"the leaf has no {name}"
    w31, w2 = backend.w3_w1_weight, backend.w2_weight
    local = int(backend.expert_size_per_partition)
    if w31.shape[0] != local or w2.shape[0] != local:
        return f"the leaf holds {w31.shape[0]} experts, not its {local}-slot window"
    hidden = getattr(backend, "hidden_size", None)
    intermediate = 2 * int(w2.shape[2])  # two e2m1 values per byte
    if (
        (hidden is not None and int(w2.shape[1]) != int(hidden))
        or 2 * int(w31.shape[2]) != int(w2.shape[1])
        or int(w31.shape[1]) != 2 * intermediate
    ):
        return "the expert tensors are padded"
    return None


class DepCuteExperts:
    """One NVFP4 layer's expert op over its leaf's slot window (``moe.run_experts``)."""

    def __init__(self, backend, top_k: int, pdl: bool = False, handoff: bool = False) -> None:
        """``pdl``: ``dep_cute_pdl`` (``PDL_FC1_OPTIONS`` / ``PDL_FC2_OPTIONS``); ``handoff``:
        ``dep_cute_handoff`` (``HANDOFF_FC1_OPTIONS`` / ``HANDOFF_FC2_OPTIONS``, needs ``pdl``)."""
        if handoff and not pdl:
            raise ValueError("[musespark_open dep] dep_cute_handoff builds on dep_cute_pdl")
        fc1_options = HANDOFF_FC1_OPTIONS if handoff else PDL_FC1_OPTIONS if pdl else None
        fc2_options = HANDOFF_FC2_OPTIONS if handoff else PDL_FC2_OPTIONS if pdl else None
        self.op = op_module().PrefillCuteDslExperts(
            backend,
            num_experts=int(backend.num_slots),
            top_k=int(top_k),
            local_expert_offset=int(backend.slot_start),
            tile=TILE,
            fc1_options=fc1_options,
            fc2_options=fc2_options,
        )

    def __call__(
        self, x: torch.Tensor, x_sf: torch.Tensor, slots: torch.Tensor, weights: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """``(gemm2_output, expanded_idx_to_permuted_idx)`` of the received rows.

        Raises:
            RuntimeError: inside a CUDA-graph capture when the cached scales are not current
                (their build would be captured, not run).
        """
        if torch.cuda.is_current_stream_capturing() and not self.op.scales_current():
            raise RuntimeError(
                "[musespark_open dep] dep_cute_experts: captured before an eager call built the "
                "expert scales"
            )
        rows = int(x.shape[0])
        tactics = op_module().tactics_for(rows, TACTICS)
        return self.op(x, x_sf, slots, weights, tactics=tactics)

    def prepare(self) -> None:
        """Compile the kernels (outside any capture), then drop the scales built from the leaf
        as it is now; the first call builds them again."""
        self.op.prepare(PREPARE_ROWS, TACTICS)
        self.op.reset_scales()


def build(
    text_model,
    compute_capability: Optional[Tuple[int, int]],
    pdl: bool = False,
    handoff: bool = False,
):
    """``(ops, skipped)``: ``(layer index, MoE, op)`` per eligible layer, compiled; ``skipped``
    maps the other layers to their reason. Changes no module. ``pdl`` / ``handoff``: the
    ``dep_cute_pdl`` / ``dep_cute_handoff`` options of every op (``DepCuteExperts``).

    Raises:
        ValueError: on another architecture, or a model without an eligible layer.
        RuntimeError: when the kernels do not compile.
    """
    if compute_capability is None or (
        10 * int(compute_capability[0]) + int(compute_capability[1]) != SERVED_SM
    ):
        raise ValueError(
            f"[musespark_open dep] dep_cute_experts: written for sm{SERVED_SM}, not "
            f"{compute_capability}"
        )
    ops: List[Tuple[int, object, DepCuteExperts]] = []
    skipped: Dict[int, str] = {}
    for layer in text_model.layers:
        moe = layer.feed_forward
        reason = refusal(moe)
        if reason is not None:
            skipped[layer.layer_idx] = reason
            continue
        ops.append(
            (
                layer.layer_idx,
                moe,
                DepCuteExperts(_backend(moe), moe.top_k, pdl=pdl, handoff=handoff),
            )
        )
    if not ops:
        raise ValueError(
            "[musespark_open dep] dep_cute_experts found no eligible NVFP4 layer: "
            f"{sorted(set(skipped.values()))}"
        )
    try:
        # One compile serves every layer: the kernel cache is keyed by tactic and tile.
        ops[0][2].prepare()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    except Exception as error:  # noqa: BLE001 - the compile's failure must reach the agreement
        raise RuntimeError(
            f"[musespark_open dep] dep_cute_experts could not compile: {error!r}"
        ) from error
    return ops, skipped


def install(ops) -> List[int]:
    """Give every layer of ``ops`` its op (``moe.run_experts`` calls it); returns the layers."""
    for _, moe, op in ops:
        moe._dep_cute_experts = op
    return [idx for idx, _, _ in ops]
