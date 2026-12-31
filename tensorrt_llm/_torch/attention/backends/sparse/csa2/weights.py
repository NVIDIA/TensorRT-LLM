# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CSA2 checkpoint validation and exact native FP8/TP weight preparation."""

import torch
from torch import nn

from tensorrt_llm._utils import get_sm_version, is_sm_100f
from tensorrt_llm.quantization.utils import fp8_utils

_NATIVE_LINEARS = frozenset(("wq_a", "wq_b", "wkv", "index_wq_b", "o_b_proj"))


def bind_tp_attention_weights(tp: nn.Module, full: nn.Module) -> None:
    """Bind a fresh TP attention to resident full-head weights before warmup.

    The two modules keep separate backends and collectives. Q-B, sinks and
    grouped O-A use leading-axis views. O-B needs a contiguous K shard,
    including the corresponding columns of its CUTLASS scale tiles.
    """
    size, rank = tp.mapping.tp_size, tp.mapping.tp_rank
    if (
        size < 2
        or not 0 <= rank < size
        or full.mapping.tp_size != 1
        or tp.layout != full.layout
        or tp.layer != full.layer
        or tp.projection_quantization != full.projection_quantization
        or tp.num_heads_tp * size != full.num_heads_tp
        or tp.n_local_groups * size != full.n_local_groups
        or tp.o_b_proj.all_reduce is None
    ):
        raise ValueError("Expected matching full-head and TP CSA2 layers")
    source = dict(full.named_parameters())
    target = dict(tp.named_parameters())
    if source.keys() != target.keys():
        raise ValueError("CSA2 projection parameter sets differ")

    def shard(tensor, axis=0):
        if tensor.shape[axis] % size:
            raise ValueError("CSA2 weight cannot be evenly sharded")
        width = tensor.shape[axis] // size
        return tensor.narrow(axis, rank * width, width).contiguous()

    native = full.projection_quantization == "mxfp8"
    if native:
        for linear in (full.wq_b, full.o_b_proj, tp.wq_b, tp.o_b_proj):
            if not linear.quant_method.use_cutlass or linear.weight_scale.ndim != 1:
                raise ValueError("Expected packed CUTLASS MXFP8 scales")
        if tp.wq_b.weight.shape[0] % 128 or tp.o_b_proj.weight.shape[1] % 128:
            raise ValueError("CSA2 TP shards must end on complete 128x4 scale tiles")
        if full.o_a_proj_scale is None or full.o_a_proj_scale.shape[0] != full.n_local_groups:
            raise ValueError("Missing per-group CSA2 O-A scales")

    prepared = {}
    for name, parameter in target.items():
        value = source[name]
        if name in ("attn_sink", "wq_b.weight", "wq_b.weight_scale", "o_a_proj"):
            value = shard(value)
        elif name == "o_b_proj.weight":
            value = shard(value, 1)
        elif name == "o_b_proj.weight_scale":
            # 128 output rows x four UE8M0 columns cover 128 input features.
            columns = full.o_b_proj.weight.shape[1] // 128
            value = shard(value.view(-1, columns, 512), 1).flatten()
        if (
            value.shape != parameter.shape
            or value.dtype != parameter.dtype
            or value.device != parameter.device
            or not value.is_contiguous()
        ):
            raise ValueError(f"Incompatible resident CSA2 weight {name}")
        prepared[name] = value

    for name, value in prepared.items():
        owner, _, leaf = name.rpartition(".")
        setattr(tp.get_submodule(owner), leaf, nn.Parameter(value, requires_grad=False))
    for name in ("_fused_qkv_weight", "_fused_qkv_scale"):
        setattr(tp, name, getattr(full, name))
    tp._o_a_fp8_block128 = full._o_a_fp8_block128
    for name in ("o_a_proj_scale", "_o_a_mxfp8_scale"):
        value = getattr(full, name)
        setattr(tp, name, None if value is None else shard(value))


def expand_mxfp8_scales(scales: torch.Tensor, shape: tuple[int, int], block: int) -> torch.Tensor:
    """Expand square HF scale blocks into exact per-row UE8M0 1x32 scales.

    This transforms scale metadata only; checkpoint E4M3 weight bytes never
    undergo dequantization, resmoothing, or requantization.
    """
    if block not in (32, 128) or shape[1] % 32:
        raise ValueError("Native CSA2 FP8 requires square 32/128 blocks and K divisible by 32")
    expected = tuple((dim + block - 1) // block for dim in shape)
    if tuple(scales.shape) != expected:
        raise ValueError(f"CSA2 FP8 scale geometry {tuple(scales.shape)} != {expected}")
    values = torch.exp2(scales.float() - 127) if scales.dtype == torch.uint8 else scales.float()
    if not bool((torch.isfinite(values) & (values > 0)).all()):
        raise ValueError("CSA2 MXFP8 scales must be finite positive powers of two")
    exponents = torch.log2(values)
    if not bool(
        ((exponents == exponents.round()) & (exponents >= -127) & (exponents <= 127)).all()
    ):
        raise ValueError("CSA2 MXFP8 cannot exactly represent non-UE8M0 checkpoint scales")
    encoded = (exponents + 127).to(torch.uint8)
    return (
        encoded.repeat_interleave(block, 0)[: shape[0]]
        .repeat_interleave(block // 32, 1)[:, : shape[1] // 32]
        .contiguous()
    )


def _checkpoint_scales(weights, key, tensor, blocks):
    scales = weights[key.removesuffix("weight") + "weight_scale_inv"]
    block = next(
        (b for b in blocks if tuple(scales.shape) == tuple((d + b - 1) // b for d in tensor.shape)),
        None,
    )
    if block is None:
        raise ValueError(f"CSA2 checkpoint has unsupported FP8 scale geometry for {key}")
    return scales, block


def load_attention_weights(
    module: nn.Module,
    weights: dict[str, torch.Tensor],
    prefix: str,
    num_groups: int,
    o_lora_rank: int,
    tp_size: int,
    tp_rank: int,
) -> None:
    """Prepare every value/scale before modifying any module parameter."""
    if tp_size <= 0 or not 0 <= tp_rank < tp_size or num_groups % tp_size:
        raise ValueError("Invalid CSA2 output-group tensor parallel mapping")
    aliases = {
        "o_a_proj": "wo_a.weight",
        "o_b_proj.weight": "wo_b.weight",
        "index_wq_b.weight": "indexer.wq_b.weight",
        "index_weights_proj.weight": "indexer.weights_proj.weight",
        "index_wk.weight": "indexer.wk.weight",
        "index_k_norm.weight": "indexer.k_norm.weight",
    }
    native = getattr(module, "projection_quantization", "bf16") == "mxfp8"
    prepared = {}
    native_scales = {}
    grouped_scales = None
    grouped_block128 = False
    for name, parameter in module.named_parameters():
        owner_name, _, leaf = name.rpartition(".")
        if native and owner_name in _NATIVE_LINEARS and leaf == "weight_scale":
            continue
        key = prefix + aliases.get(name, name)
        tensor = weights[key]
        expected_shape = tuple(parameter.shape)
        if name == "o_a_proj":
            expected_shape = (num_groups * o_lora_rank, parameter.shape[2])
        elif name in ("wq_b.weight", "attn_sink"):
            expected_shape = (parameter.shape[0] * tp_size, *parameter.shape[1:])
        elif name == "o_b_proj.weight":
            expected_shape = (parameter.shape[0], parameter.shape[1] * tp_size)
        if tuple(tensor.shape) != expected_shape:
            raise ValueError(
                f"CSA2 checkpoint shape mismatch for {key}: {tensor.shape} != {expected_shape}"
            )
        native_weight = native and (
            name == "o_a_proj" or owner_name in _NATIVE_LINEARS and leaf == "weight"
        )
        row_scales = None
        if native_weight and tensor.dtype != torch.float8_e4m3fn:
            raise ValueError(f"CSA2 native projection requires E4M3 checkpoint weight {key}")
        if tensor.dtype == torch.float8_e4m3fn:
            scales, block = _checkpoint_scales(weights, key, tensor, (32, 128))
            if native_weight:
                if name == "o_a_proj" and block == 128:
                    if o_lora_rank % 128 or tensor.shape[1] % 128:
                        raise ValueError(
                            "CSA2 fused grouped FP8 requires 128-aligned group dimensions"
                        )
                    values = (
                        torch.exp2(scales.float() - 127)
                        if scales.dtype == torch.uint8
                        else scales.float()
                    )
                    if not bool((torch.isfinite(values) & (values > 0)).all()):
                        raise ValueError("CSA2 grouped FP8 scales must be finite and positive")
                    grouped_scales = values.reshape(num_groups, o_lora_rank // 128, -1)
                    groups_local = num_groups // tp_size
                    grouped_scales = (
                        grouped_scales.narrow(0, tp_rank * groups_local, groups_local)
                        .to(parameter.device)
                        .contiguous()
                    )
                    grouped_block128 = True
                else:
                    row_scales = expand_mxfp8_scales(scales, tuple(tensor.shape), block)
            else:
                values = (
                    torch.exp2(scales.float() - 127)
                    if scales.dtype == torch.uint8
                    else scales.float()
                )
                tensor = (
                    tensor.float()
                    * values.repeat_interleave(block, 0).repeat_interleave(block, 1)[
                        : tensor.shape[0], : tensor.shape[1]
                    ]
                )
        if name == "o_a_proj":
            groups_local = num_groups // tp_size
            tensor = tensor.reshape(num_groups, *parameter.shape[1:]).narrow(
                0, tp_rank * groups_local, groups_local
            )
            if row_scales is not None:
                row_scales = row_scales.reshape(num_groups, o_lora_rank, -1).narrow(
                    0, tp_rank * groups_local, groups_local
                )
                grouped_scales = torch.stack(
                    [
                        torch.ops.trtllm.block_scale_interleave(
                            scale.to(parameter.device).contiguous()
                        )
                        for scale in row_scales
                    ]
                )
        elif name in ("wq_b.weight", "attn_sink"):
            tensor = tensor.narrow(0, tp_rank * parameter.shape[0], parameter.shape[0])
            if row_scales is not None:
                row_scales = row_scales.narrow(0, tp_rank * parameter.shape[0], parameter.shape[0])
        elif name == "o_b_proj.weight":
            tensor = tensor.narrow(1, tp_rank * parameter.shape[1], parameter.shape[1])
            if row_scales is not None:
                if parameter.shape[1] % 32:
                    raise ValueError(
                        "CSA2 native row-parallel weight shards must align to 32 columns"
                    )
                row_scales = row_scales.narrow(
                    1, tp_rank * (parameter.shape[1] // 32), parameter.shape[1] // 32
                )
        if tensor.shape != parameter.shape:
            raise ValueError(
                f"CSA2 checkpoint shape mismatch for {key}: {tensor.shape} != {parameter.shape}"
            )
        prepared[name] = tensor.to(device=parameter.device, dtype=parameter.dtype)
        if row_scales is not None and name != "o_a_proj":
            linear = module.get_submodule(owner_name)
            if not linear.quant_method.use_cutlass:
                raise RuntimeError(
                    "CSA2 native projections cannot use the dequantized MXFP8 fallback"
                )
            value = torch.ops.trtllm.block_scale_interleave(
                row_scales.to(parameter.device).contiguous()
            )
            if value.numel() != linear.weight_scale.numel():
                raise ValueError(
                    "CSA2 native weight-scale allocation does not match checkpoint geometry"
                )
            native_scales[owner_name] = value.reshape_as(linear.weight_scale)
    if native:
        existing_scale = getattr(module, "o_a_proj_scale", None)
        if existing_scale is not None:
            existing_block128 = getattr(module, "_o_a_fp8_block128", None)
            if existing_block128 is not None and existing_block128 != grouped_block128:
                raise ValueError(
                    "CSA2 reload cannot change o_a_proj scale layout between block-32 and block-128"
                )
            if grouped_block128 and get_sm_version() == 120:
                o_a_shape = module.o_a_proj.shape
                expected_pre = (o_a_shape[0], o_a_shape[1] // 128, o_a_shape[2] // 128)
                if tuple(grouped_scales.shape) != expected_pre:
                    raise ValueError(
                        f"CSA2 reload o_a_proj scale shape mismatch: {tuple(grouped_scales.shape)} != {expected_pre}"
                    )
            elif (
                tuple(grouped_scales.shape) != tuple(existing_scale.shape)
                or grouped_scales.dtype != existing_scale.dtype
            ):
                raise ValueError(
                    f"CSA2 reload o_a_proj scale mismatch: "
                    f"{tuple(grouped_scales.shape)}/{grouped_scales.dtype} != "
                    f"{tuple(existing_scale.shape)}/{existing_scale.dtype}"
                )
            if (
                grouped_block128
                and is_sm_100f()
                and getattr(module, "_o_a_mxfp8_scale", None) is not None
            ):
                from .projection import mxfp8_weight_scale

                if mxfp8_weight_scale(grouped_scales) is None:
                    raise ValueError(
                        "CSA2 reload cannot replace MXFP8-eligible o_a_proj_scale with "
                        "non-power-of-two block-128 scales"
                    )
    with torch.no_grad():
        for name, parameter in module.named_parameters():
            if name in prepared:
                parameter.copy_(prepared[name])
        for name, scales in native_scales.items():
            module.get_submodule(name).weight_scale.copy_(scales)
        if native:
            if grouped_block128 and get_sm_version() == 120:
                # The SM120 FP8 block-scaling BMM reads packed UE8M0 scales.
                weight, grouped_scales = fp8_utils.resmooth_to_fp8_e8m0(
                    module.o_a_proj, grouped_scales
                )
                module.o_a_proj.copy_(weight)
                grouped_scales = fp8_utils.transform_sf_into_required_layout(
                    grouped_scales,
                    mn=weight.shape[1],
                    k=weight.shape[2],
                    recipe=(1, 128, 128),
                    num_groups=weight.shape[0],
                    is_sfa=False,
                )
            existing_scale = getattr(module, "o_a_proj_scale", None)
            if (
                existing_scale is not None
                and existing_scale.shape == grouped_scales.shape
                and existing_scale.dtype == grouped_scales.dtype
                and existing_scale.device == grouped_scales.device
            ):
                existing_scale.copy_(grouped_scales)
            else:
                module.o_a_proj_scale = grouped_scales
            module._o_a_fp8_block128 = grouped_block128
