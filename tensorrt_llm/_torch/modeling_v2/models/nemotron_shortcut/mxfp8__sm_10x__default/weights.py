# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Load logical E4M3 and UE8M0 tensor windows before interleaving rank-local scales."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch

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


def _load_projection(
    weights: Mapping[str, Any],
    entries: Sequence[Any],
    target: torch.Tensor,
    scales: torch.Tensor,
    shape: tuple[int, int],
) -> None:
    rows, cols = shape
    padded_n, padded_k = target.shape[-2:]
    target[..., rows:, :].zero_()
    target[..., :, cols:].zero_()
    linear_scales = torch.zeros((padded_n, padded_k // 32), dtype=torch.uint8, device=target.device)
    if target.ndim == 3:
        # Stream one local expert at a time from the fused on-disk bank.
        ((key, (experts, *axes), _, _),) = entries
        windows = [(key, tuple(axes), None, None)]
        local_experts = expert_ids(experts)
    else:
        windows = entries
        local_experts = (None,)
    for local, expert in enumerate(local_experts):
        matrix = target if expert is None else target[local]
        prefix = () if expert is None else (expert,)
        for key, window, dest, _ in windows:
            source_rows = window or (slice(None),)
            dest_rows = dest[0] if dest is not None else slice(0, rows)
            copy_checked(matrix[dest_rows, :cols], weights[key][prefix + source_rows], key)
            scale_key = key + "_scale"
            copy_checked(
                linear_scales[dest_rows, : cols // 32],
                weights[scale_key][prefix + block_columns(source_rows, 32)],
                scale_key,
            )
        dest_scales = scales if expert is None else scales[local]
        # MV2-EXCEPTION(op): keep load-only scale packing beside its sharding windows;
        # test_projection_windows_select_corresponding_scale_blocks certifies the shared
        # permutation byte for byte against the plain-Torch swizzle.
        dest_scales.copy_(torch.ops.trtllm.block_scale_interleave(linear_scales).reshape(-1))


@torch.no_grad()
def load(model: Any, weights: Mapping[str, Any]) -> None:
    core = model.model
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
    load_unquantized(head, head_entry, weights)
    if head.is_cuda:
        torch.cuda.current_stream(head.device).synchronize()
