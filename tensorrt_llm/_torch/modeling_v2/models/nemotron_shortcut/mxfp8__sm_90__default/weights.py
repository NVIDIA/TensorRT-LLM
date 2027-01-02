# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Load rank-local E4M3 and UE8M0 tensor windows for Hopper (SM90) execution.

With a decoder that declares the W8A8 recipe (``Mxfp8Sm90Decoder.w8a8_recipe``), the load
converts the GDP input and shared-expert MXFP8 projections to power-of-two rowwise E4M3 and the
routed experts to power-of-two 128 x 128 block E4M3, and the W8A8 ops run them (``W8A8_ENV``).
Every other MXFP8 projection, and every projection of other decoders, keeps its linear E4M3
weights and UE8M0 scales and runs as W8A16.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch.nn import functional as F

from tensorrt_llm.logger import logger

from ..manifest import (
    WeightLayout,
    block_columns,
    build_manifest,
    check_checkpoint_keys,
    copy_checked,
    expert_ids,
    load_unquantized,
    output_head_entry,
)
from .w8a8 import ROW_ALIGN, fp8_block128_from_mxfp8, fp8_rowwise_from_mxfp8

#: Load-time switch of the W8A8 recipe, read when routing plans the weights and when the decoder
#: is built, never by a forward step. On a decoder that declares the recipe
#: (``Mxfp8Sm90Decoder.w8a8_recipe``) it defaults to on: the load stores the GDP input and
#: shared-expert MXFP8 projections as power-of-two rowwise E4M3 and the routed experts as
#: power-of-two 128 x 128 block E4M3, and the W8A8 ops quantize the activations to E4M3 at run
#: time. The conversion keeps every E4M3 value that the larger shared exponent leaves in the
#: normal range, and rounds the others to the subnormal grid (``CONVERSION_WARN_RATIO``).
#: Together with the FP8 activations this changes the results within the accuracy evidence of
#: the deployments of that decoder, and it is several times faster than W8A16 at small batches.
#: "0" keeps W8A16 there, for example to compare the two recipes or to rule the recipe out in an
#: accuracy regression. Other decoders, and FORCE_DETERMINISTIC=1 (whose fixed launch shapes the
#: W8A8 kernels do not keep), run W8A16 and refuse "1".
W8A8_ENV = "TRTLLM_SHORTCUT_SM90_MXFP8_W8A8"

#: Two-dimensional MXFP8 projections that the W8A8 recipe stores rowwise.
_ROWWISE_SUFFIXES = ("_gdp_in", "_shared_up", "_shared_down")
#: Side of the square weight blocks of W8A8 experts.
BLOCK = 128
#: Expert slots converted at a time; bounds the FP32 conversion workspace.
_CONVERT_SLOTS = 32

_UE8M0_NAN = 255
#: Largest relative change ||W' - W|| / ||W|| of the W8A8 conversion without a warning at load.
#: It bounds the change of each tensor and of each 128 x 128 block of it. The bound is far above
#: the change that the conversion makes on the model's checkpoint. A larger change means a block
#: whose shared exponent leaves many of its elements below the E4M3 normal range. The load keeps
#: the converted values and names the tensor, so that the deployment can check its accuracy.
CONVERSION_WARN_RATIO = 1e-4


@dataclass(frozen=True)
class WeightFormats:
    """Names of the matrices that the W8A8 recipe converts at load.

    The rest keep their format: MXFP8 runs as W8A16, BF16 stays BF16.
    """

    rowwise: frozenset[str] = frozenset()
    block128: frozenset[str] = frozenset()


def layout_of(mapping: Any) -> tuple[int, bool, int, int]:
    """The (world size, attention DP, MoE TP, MoE EP) layout of a deployment."""
    return (
        mapping.world_size,
        bool(mapping.enable_attention_dp),
        mapping.moe_tp_size,
        mapping.moe_ep_size,
    )


def w8a8_requested(declared: bool) -> bool:
    """Return whether the deployment runs the W8A8 recipe; reject unsupported values.

    Args:
        declared: Whether the decoder of the deployment declares the recipe
            (``Mxfp8Sm90Decoder.w8a8_recipe``).
    """
    value = os.getenv(W8A8_ENV)
    if value not in (None, "0", "1"):
        raise ValueError(f"{W8A8_ENV}={value!r}; expected 0 (W8A16) or 1 (W8A8)")
    deterministic = os.getenv("FORCE_DETERMINISTIC", "0") == "1"
    if value is None:
        return declared and not deterministic
    if value == "0":
        return False
    if deterministic:
        raise ValueError(f"{W8A8_ENV}=1 does not support FORCE_DETERMINISTIC=1")
    if not declared:
        raise ValueError(
            f"{W8A8_ENV}=1 runs only on the deployments with W8A8 accuracy evidence, which "
            "ShortcutMxfp8Sm90Tp4ForCausalLM.serves accepts"
        )
    return True


def plan_formats(
    logical_shapes: Mapping[str, tuple[int, ...]],
    mxfp8_shapes: Mapping[str, tuple[int, int]],
    declared: bool,
) -> WeightFormats:
    """Choose the stored format of each matrix from the recipe and its local shape.

    Args:
        logical_shapes: The rank-local shape of each matrix.
        mxfp8_shapes: The rank-local (N, K) of each MXFP8 matrix.
        declared: Whether the decoder declares the W8A8 recipe (``w8a8_requested``).
    """
    if not w8a8_requested(declared):
        return WeightFormats()
    rowwise = frozenset(
        name
        for name, (_, cols) in mxfp8_shapes.items()
        if len(logical_shapes[name]) == 2
        and name.endswith(_ROWWISE_SUFFIXES)
        and cols % ROW_ALIGN == 0
    )
    # The up and down banks of a layer share one expert op, so they convert together.
    block128: set[str] = set()
    for up in mxfp8_shapes:
        if not up.endswith("_experts_up"):
            continue
        pair = (up, up.removesuffix("up") + "down")
        if all(
            rows % BLOCK == 0 and cols % BLOCK == 0 for rows, cols in map(mxfp8_shapes.get, pair)
        ):
            block128.update(pair)
    return WeightFormats(rowwise, frozenset(block128))


def plan_weights(model_config: Any, declared: bool) -> tuple[dict, dict, dict]:
    """Validate the deployment's MXFP8 projections using parameter-free geometry.

    Args:
        model_config: The model config of the deployment.
        declared: Whether the decoder declares the W8A8 recipe (``w8a8_requested``).
    """
    layout = WeightLayout.from_config(model_config)
    manifest, shapes = build_manifest(layout), layout.matrix_shapes()
    config = model_config.quant_config
    if (model_config.quant_config_dict or {}).get("lm_head") is not None and not (
        config.is_module_excluded_from_quantization("lm_head")
    ):
        raise ValueError("The MXFP8 text decoder requires a BF16 output head")
    quantized_shapes = {}
    for name, shape in shapes.items():
        sources = {key for key, *_ in manifest[name]}
        quantized = {
            key
            for key in sources
            if not config.is_module_excluded_from_quantization(key.removesuffix(".weight"))
        }
        if not quantized:
            if len(shape) == 3 and not name.startswith("mtp_"):
                raise ValueError(f"The MXFP8 decoder requires quantized routed experts: {name}")
            continue
        if len(sources) != 1 or name.endswith("_router"):
            raise ValueError(f"Unsupported MXFP8 text projection: {sorted(quantized)}")
        rows, cols = shape[-2:]
        if cols % 32:
            raise ValueError(f"{name}: the local K dimension must contain complete MXFP8 blocks")
        quantized_shapes[name] = rows, cols
    for name in shapes:
        if not name.endswith("experts_up"):
            continue
        down_name = name.removesuffix("up") + "down"
        if (name in quantized_shapes) != (down_name in quantized_shapes):
            raise ValueError(f"{name} and {down_name} must use the same format")
    # Routing calls this plan, so an unsupported recipe declines the deployment before loading.
    plan_formats(shapes, quantized_shapes, declared)
    rowwise_w8a16_small_m(declared)
    return manifest, shapes, quantized_shapes


#: Load-time switch of the W8A16 path of the rowwise E4M3 projections, read when routing plans
#: the weights and when the decoder is built, never by a forward step. It defaults to the W8A8
#: recipe (``W8A8_ENV``): with the recipe, calls of up to ``w8a8.W8A16_MAX_ROWS`` rows run the
#: W8A16 CuTe DSL kernels of ``w8a8.Fp8RowwiseW8A16Sm90``. The BF16 activations are not
#: quantized, the products accumulate in FP32 and the row scale multiplies each sum. More rows,
#: and shapes those kernels do not take, run the W8A8 kernels. Each view compiles its kernels when
#: it is built, before warmup and CUDA graph capture. Small batches take the W8A16 kernels because
#: they are faster there and keep the BF16 activations. "0" runs every call on the W8A8 kernels,
#: for example to compare the two paths. "1" requires the W8A8 recipe. FORCE_DETERMINISTIC=1
#: refuses "1": the kernel and the order of its sums follow the row count.
ROWWISE_W8A16_SMALL_M_ENV = "TRTLLM_SHORTCUT_SM90_MXFP8_ROWWISE_W8A16_SMALLM"


def rowwise_w8a16_small_m(declared: bool) -> bool:
    """Return whether the deployment runs small rowwise calls as W8A16; reject the rest.

    Args:
        declared: Whether the decoder declares the W8A8 recipe (``w8a8_requested``).
    """
    value = os.getenv(ROWWISE_W8A16_SMALL_M_ENV)
    if value not in (None, "0", "1"):
        raise ValueError(
            f"{ROWWISE_W8A16_SMALL_M_ENV}={value!r}; expected 0 (W8A8 rowwise projections at "
            "every row count) or 1 (W8A16 up to 16 rows)"
        )
    if value is None:
        return w8a8_requested(declared)
    if value == "0":
        return False
    if os.getenv("FORCE_DETERMINISTIC", "0") == "1":
        raise ValueError(f"{ROWWISE_W8A16_SMALL_M_ENV}=1 does not support FORCE_DETERMINISTIC=1")
    if not w8a8_requested(declared):
        raise ValueError(f"{ROWWISE_W8A16_SMALL_M_ENV}=1 requires the W8A8 recipe ({W8A8_ENV})")
    return True


def _mxfp8_values(weight: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """FP64 values of linear MXFP8 ``[..., N, K]`` E4M3 and ``[..., N, K // 32]`` UE8M0."""
    exponents = scales.to(torch.int32).repeat_interleave(32, -1)
    factor = torch.exp2((exponents - 127).double())
    return weight.double() * torch.where(exponents == _UE8M0_NAN, float("nan"), factor)


@dataclass
class _ConversionError:
    """Squared sums of W' - W and of W over one converted tensor, and its worst 128 x 128 block.

    W is the MXFP8 weight and W' the converted one, both exact in FP64. Rows are taken 128 at a
    time to bound the FP64 workspace.
    """

    error: float = 0.0
    norm: float = 0.0
    worst_block: float = 0.0
    finite: bool = True

    def add_rowwise(
        self, weight: torch.Tensor, scales: torch.Tensor, q: torch.Tensor, row_scales: torch.Tensor
    ) -> None:
        """Add [N, K] MXFP8 rows converted to [N, K] E4M3 ``q`` with [N] FP32 ``row_scales``."""
        for start in range(0, weight.shape[0], BLOCK):
            rows = slice(start, start + BLOCK)
            converted = q[rows].double() * row_scales[rows, None].double()
            self._add(_mxfp8_values(weight[rows], scales[rows]), converted)

    def add_block128(
        self,
        weight: torch.Tensor,
        scales: torch.Tensor,
        q: torch.Tensor,
        block_scales: torch.Tensor,
    ) -> None:
        """Add [..., N, K] MXFP8 slots converted to E4M3 ``q`` with 128 x 128 ``block_scales``."""
        for start in range(0, weight.shape[-2], BLOCK):
            rows = slice(start, start + BLOCK)
            factor = block_scales[..., start // BLOCK, :].double().repeat_interleave(BLOCK, -1)
            converted = q[..., rows, :].double() * factor[..., None, :]
            self._add(_mxfp8_values(weight[..., rows, :], scales[..., rows, :]), converted)

    def _add(self, original: torch.Tensor, converted: torch.Tensor) -> None:
        pad = -original.shape[-1] % BLOCK
        blocks = (*original.shape[:-1], (original.shape[-1] + pad) // BLOCK, BLOCK)
        error = F.pad(converted - original, (0, pad)).square().reshape(blocks).sum((-3, -1))
        norm = F.pad(original, (0, pad)).square().reshape(blocks).sum((-3, -1))
        self.finite &= bool(torch.isfinite(error).all() and torch.isfinite(norm).all())
        self.error += float(error.sum())
        self.norm += float(norm.sum())
        # A block of zeros stays zero; it neither warns nor counts.
        ratio = torch.where(norm > 0, (error / norm.clamp_min(1e-300)).sqrt(), 0.0)
        self.worst_block = max(self.worst_block, float(ratio.nan_to_num(0.0).max()))

    def warn_if_lossy(self, entries: Sequence[Any]) -> None:
        tensor = (self.error / self.norm) ** 0.5 if self.norm > 0 else 0.0
        if self.finite and max(tensor, self.worst_block) <= CONVERSION_WARN_RATIO:
            return
        names = ", ".join(sorted({key for key, *_ in entries}))
        logger.warning(
            f"W8A8 conversion of {names} changes the tensor by {tensor:.3g} of its norm and a "
            f"128 x 128 block by up to {self.worst_block:.3g} of its norm (warning above "
            f"{CONVERSION_WARN_RATIO:g}; non-finite values: {not self.finite}). Small elements "
            "of such blocks fall below the E4M3 range of their shared exponent; check the "
            "deployment's accuracy."
        )


def _load_projection(
    weights: Mapping[str, Any],
    entries: Sequence[Any],
    target: torch.Tensor,
    scales: torch.Tensor,
    shape: tuple[int, int],
) -> None:
    rows, cols = shape
    if target.ndim == 3:
        ((key, (experts, *axes), _, _),) = entries
        windows = [(key, tuple(axes), None, None)]
        local_experts = expert_ids(experts)
    else:
        windows = entries
        local_experts = (None,)
    for local, expert in enumerate(local_experts):
        matrix = target if expert is None else target[local]
        dest_scales = scales if expert is None else scales[local]
        prefix = () if expert is None else (expert,)
        for key, window, dest, _ in windows:
            source_rows = window or (slice(None),)
            dest_rows = dest[0] if dest is not None else slice(0, rows)
            copy_checked(matrix[dest_rows, :cols], weights[key][prefix + source_rows], key)
            scale_key = key + "_scale"
            copy_checked(
                dest_scales[dest_rows, : cols // 32],
                weights[scale_key][prefix + block_columns(source_rows, 32)],
                scale_key,
            )


def _load_rowwise(
    weights: Mapping[str, Any],
    entries: Sequence[Any],
    target: torch.Tensor,
    row_scales: torch.Tensor,
    shape: tuple[int, int],
) -> None:
    rows, cols = shape
    weight = torch.empty((rows, cols), dtype=torch.float8_e4m3fn, device=target.device)
    scales = torch.empty((rows, cols // 32), dtype=torch.uint8, device=target.device)
    _load_projection(weights, entries, weight, scales, shape)
    q, converted = fp8_rowwise_from_mxfp8(weight, scales, target.shape[0])
    target.copy_(q)
    row_scales.copy_(converted)
    check = _ConversionError()
    check.add_rowwise(weight, scales, q[:rows], converted[0, :rows])
    check.warn_if_lossy(entries)


def _load_block128(
    weights: Mapping[str, Any],
    entries: Sequence[Any],
    target: torch.Tensor,
    block_scales: torch.Tensor,
    shape: tuple[int, int],
) -> None:
    rows, cols = shape
    ((key, (experts, *axes), dest, transform),) = entries
    slots = list(expert_ids(experts))
    check = _ConversionError()
    for first in range(0, len(slots), _CONVERT_SLOTS):
        chunk = slots[first : first + _CONVERT_SLOTS]
        weight = torch.empty(
            (len(chunk), rows, cols), dtype=torch.float8_e4m3fn, device=target.device
        )
        scales = torch.empty(
            (len(chunk), rows, cols // 32), dtype=torch.uint8, device=target.device
        )
        _load_projection(weights, [(key, (chunk, *axes), dest, transform)], weight, scales, shape)
        q, converted = fp8_block128_from_mxfp8(weight, scales)
        target[first : first + len(chunk)].copy_(q)
        block_scales[first : first + len(chunk)].copy_(converted)
        check.add_block128(weight, scales, q, converted)
    check.warn_if_lossy(entries)


@torch.no_grad()
def load(model: Any, weights: Mapping[str, Any]) -> None:
    core = model.model
    manifest = core.weight_manifest
    formats = core.formats
    head = model.lm_head.weight
    # MV2-EXCEPTION(routing): a homogeneous checkpoint's head quantization is resolved
    # from its tensor header; verify the concrete head dtype when loading its weights.
    if head.dtype != torch.bfloat16:
        raise ValueError("The MXFP8 text decoder requires a BF16 output head")
    head_entry = output_head_entry(core, head)
    needed = {"lm_head.weight"}
    for name, entries in manifest.items():
        for key, *_ in entries:
            needed.add(key)
            if name in core.mxfp8_shapes:
                needed.add(key + "_scale")
    check_checkpoint_keys(weights, needed, mtp_enabled=core.mtp_enabled)
    for name, entries in manifest.items():
        if name in formats.rowwise:
            loader = _load_rowwise
        elif name in formats.block128:
            loader = _load_block128
        elif name in core.mxfp8_shapes:
            loader = _load_projection
        else:
            load_unquantized(core.w[name], entries, weights)
            continue
        loader(weights, entries, core.w[name], core.w[name + "_scale"], core.mxfp8_shapes[name])
    load_unquantized(head, head_entry, weights)
    if head.is_cuda:
        torch.cuda.current_stream(head.device).synchronize()
