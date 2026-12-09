# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Load logical E4M3 and UE8M0 tensor windows before interleaving rank-local scales."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch

from ..expert_placement import reject_online_reload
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


def plan_weights(model_config: Any) -> tuple[dict, dict, dict]:
    """Validate the deployment's quantized projections using parameter-free geometry."""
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
    return manifest, shapes, quantized_shapes


def _prepare_mxfp8_weight(
    weights: Mapping[str, Any],
    key: str,
    axes: tuple[Any, ...],
    expert: int,
    shape: tuple[int, int],
    padded_shape: tuple[int, int],
    device: torch.device,
) -> torch.Tensor:
    rows, cols = shape
    matrix = torch.zeros(padded_shape, dtype=torch.float8_e4m3fn, device=device)
    copy_checked(matrix[:rows, :cols], weights[key][(expert, *axes)], key)
    return matrix


def _prepare_mxfp8_scale(
    weights: Mapping[str, Any],
    key: str,
    axes: tuple[Any, ...],
    expert: int,
    shape: tuple[int, int],
    padded_shape: tuple[int, int],
    device: torch.device,
) -> torch.Tensor:
    rows, cols = shape
    padded_n, padded_k = padded_shape
    linear_scales = torch.zeros((padded_n, padded_k // 32), dtype=torch.uint8, device=device)
    scale_key = key + "_scale"
    copy_checked(
        linear_scales[:rows, : cols // 32],
        weights[scale_key][(expert, *block_columns(axes, 32))],
        scale_key,
    )
    # MV2-EXCEPTION(op): keep load-only scale packing beside its sharding windows;
    # test_projection_windows_select_corresponding_scale_blocks certifies the shared
    # permutation byte for byte against the plain-Torch swizzle.
    return torch.ops.trtllm.block_scale_interleave(linear_scales).reshape(-1)


def _load_projection(
    weights: Mapping[str, Any],
    entries: Sequence[Any],
    target: torch.Tensor,
    scales: torch.Tensor,
    shape: tuple[int, int],
) -> None:
    rows, cols = shape
    padded_n, padded_k = target.shape[-2:]
    if target.ndim == 3:
        # Stream one local expert at a time from the fused on-disk bank.
        ((key, (experts, *axes), _, _),) = entries
        axes_tuple = tuple(axes)
        target[..., rows:, :].zero_()
        target[..., :, cols:].zero_()
        for local, expert in enumerate(expert_ids(experts)):
            copy_checked(target[local, :rows, :cols], weights[key][(expert, *axes_tuple)], key)
            scales[local].copy_(
                _prepare_mxfp8_scale(
                    weights,
                    key,
                    axes_tuple,
                    expert,
                    shape,
                    (padded_n, padded_k),
                    scales.device,
                )
            )
        return
    target[..., rows:, :].zero_()
    target[..., :, cols:].zero_()
    linear_scales = torch.zeros((padded_n, padded_k // 32), dtype=torch.uint8, device=target.device)
    for key, window, dest, _ in entries:
        source_rows = window or (slice(None),)
        dest_rows = dest[0] if dest is not None else slice(0, rows)
        copy_checked(target[dest_rows, :cols], weights[key][source_rows], key)
        scale_key = key + "_scale"
        copy_checked(
            linear_scales[dest_rows, : cols // 32],
            weights[scale_key][block_columns(source_rows, 32)],
            scale_key,
        )
    # MV2-EXCEPTION(op): keep load-only scale packing beside its sharding windows;
    # test_projection_windows_select_corresponding_scale_blocks certifies the shared
    # permutation byte for byte against the plain-Torch swizzle.
    scales.copy_(torch.ops.trtllm.block_scale_interleave(linear_scales).reshape(-1))


def _share_experts(core: Any, manifest: Mapping[str, Any], weights: Mapping[str, Any]) -> None:
    """Share this rank's host copies of routed experts in slot layout for online EPLB."""
    for prefix, eplb in core.expert_placements.items():
        if not eplb.online:
            continue
        slot_weights = core.slot_weights(prefix)
        sources = {}
        for plane in ("up", "down"):
            param_name = f"{prefix}experts_{plane}"
            ((key, (_, *axes), _, _),) = manifest[param_name]
            sources[plane] = (param_name, key, tuple(axes))

        def expert_weight(
            name: str,
            expert: int,
            sources: dict[str, tuple[str, str, tuple[Any, ...]]] = sources,
            slot_weights: dict[str, torch.nn.Parameter] = slot_weights,
        ) -> torch.Tensor:
            if name.endswith("_scale"):
                plane = name.removesuffix("_scale")
                param_name, key, axes = sources[plane]
                padded = tuple(slot_weights[plane].shape[-2:])
                return _prepare_mxfp8_scale(
                    weights,
                    key,
                    axes,
                    expert,
                    core.mxfp8_shapes[param_name],
                    padded,
                    slot_weights[name].device,
                )
            param_name, key, axes = sources[name]
            if param_name not in core.mxfp8_shapes:
                return weights[key][(expert, *axes)]
            padded = tuple(slot_weights[name].shape[-2:])
            return _prepare_mxfp8_weight(
                weights,
                key,
                axes,
                expert,
                core.mxfp8_shapes[param_name],
                padded,
                torch.device("cpu"),
            )

        eplb.share_experts(slot_weights, expert_weight)
        core.eplb_host_copies.add(prefix)


@torch.no_grad()
def load(model: Any, weights: Mapping[str, Any]) -> None:
    core = model.model
    reject_online_reload(core)
    manifest = core.weight_manifest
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
        if name in core.mxfp8_shapes:
            _load_projection(
                weights, entries, core.w[name], core.w[name + "_scale"], core.mxfp8_shapes[name]
            )
        else:
            load_unquantized(core.w[name], entries, weights)
    _share_experts(core, manifest, weights)
    load_unquantized(head, head_entry, weights)
    if head.is_cuda:
        torch.cuda.current_stream(head.device).synchronize()
