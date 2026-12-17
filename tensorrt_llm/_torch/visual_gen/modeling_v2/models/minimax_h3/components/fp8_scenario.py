# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Static-FP8 block execution with instance-owned weights and attention workspaces."""

import torch

from ..kernels import fp8_u1_gate_up_swiglu as gate_up_swiglu
from ..kernels import fp8_u1_projection_residual as projection_residual
from ..kernels.fused_adaln import h3_gate_res_norm_mod, h3_norm_mod
from ..ops import fp8_u1 as ops
from ..ops.cudnn_fp8_attention import H3CudnnFp8Runner
from ..ops.fp8_qkv import Fp8QkvWorkspace, fp8_qkv
from ..ops.fp8_u1_conversion import prepare
from ..ops.fp8_u4_output_exchange import (
    exchange_bf16_output,
    exchange_fp8_output,
    static_fp8_output_scale,
)
from ..ops.fp8_u4_qkv_exchange import U4QkvWorkspace, qk_norm_rope_pack_qkv
from ..ops.ulysses_packed_fp8 import ulysses_packed_fp8_all_to_all
from .fp8_u4_block_ops import Fp8UlyssesMlpMixin, initialize_block_ops

FP8_SCENARIOS = ("fp8_sm107_u1", "fp8_sm103_107_u4")


def _main_linears(block):
    return block.attn.qkv_proj, block.attn.to_out[0], block.ff.gate_up_proj, block.ff.down_proj


def _check_linear(linear, shape):
    if (
        tuple(linear.weight.shape) != shape
        or not linear.weight.is_contiguous()
        or linear.bias is not None
        or linear.tp_size != 1
        or linear.dtype != torch.bfloat16
    ):
        raise ValueError("Static FP8 H3 requires original contiguous BF16-output projections")
    if linear.has_any_quant:
        if (
            not linear.has_fp8_qdq
            or not linear.has_static_input_scale
            or linear.force_dynamic_quantization
            or linear.weight.dtype != torch.float8_e4m3fn
        ):
            raise ValueError("Static FP8 H3 requires loaded per-tensor FP8 scales")
        for scale in (linear.input_scale, linear.weight_scale):
            if (
                scale is None
                or scale.dtype != torch.float32
                or scale.numel() != 1
                or not scale.is_contiguous()
                or scale.device != linear.weight.device
                or not bool((torch.isfinite(scale) & (scale > 0)).all())
            ):
                raise ValueError("Static FP8 H3 scales must be finite positive FP32 scalars")
    elif linear.weight.dtype != torch.bfloat16:
        raise ValueError("Excluded H3 block projections must remain BF16")


@torch.no_grad()
def initialize_fp8_transformer(transformer, scenario: str) -> None:
    """Validate loaded weights, prepare kernels and bind private per-block runtime state."""
    if scenario not in FP8_SCENARIOS:
        raise ValueError(f"Unknown FP8 scenario {scenario!r}")
    if getattr(transformer, "_fp8_initialized", False):
        return
    blocks = transformer.transformer_blocks
    device = transformer.proj_out.weight.device
    u1 = scenario == "fp8_sm107_u1"
    if len(blocks) != 50 or transformer.sharder.size != (1 if u1 else 4):
        raise ValueError("Static FP8 H3 requires 50 blocks and the admitted Ulysses size")
    shapes = ((21504, 5376), (5376, 7168), (28672, 5376), (5376, 14336))
    fused = []
    for block in blocks:
        for linear, shape in zip(_main_linears(block), shapes, strict=True):
            _check_linear(linear, shape)
        if not block._fused_adaln or block.adaln_proj.linear.dtype != torch.bfloat16:
            raise ValueError("Static FP8 H3 requires BF16 AdaLN")
        flags = [linear.has_fp8_qdq for linear in _main_linears(block)]
        if u1 and any(flags) and not all(flags):
            raise ValueError("FP8 U1 requires whole-block FP8 or BF16 exclusions")
        if u1 and all(flags):
            fused.append(block)
    if u1 and not fused:
        raise ValueError("FP8 U1 requires at least one fused block")
    # Validate the entire model before preparing derived state. Checkpoint weights stay intact.
    if u1:
        with torch.cuda.device(device):
            settings = gate_up_swiglu._CFG
            required = 3 * 128 * settings["mma_tile_k"] * settings["num_ab_stage"] + 4096
            if projection_residual.block_shared_memory_bytes(device.index) < required:
                raise RuntimeError("FP8 GateUp shared-memory capacity is unavailable")
            scales = torch.cat([b.attn.to_out[0].input_scale.reshape(1) for b in fused])
            factors = prepare(scales)
            gate_up_swiglu._get_compiled(device.index)
            for width, gate in (
                (7168, projection_residual.ATTENTION_OUTPUT_GATE),
                (14336, projection_residual.DOWN_GATE),
            ):
                projection_residual.compile_kernel(
                    device.index, 5376, width, gate, torch.bfloat16, torch.int64
                )
            for index, block in enumerate(fused):
                block.register_buffer(
                    "_fp8_packed_gate_up",
                    gate_up_swiglu.pack_weight(block.ff.gate_up_proj.weight),
                    persistent=False,
                )
                for name, linear in (
                    ("qkv", block.attn.qkv_proj),
                    ("gate_up", block.ff.gate_up_proj),
                ):
                    inverse = linear.input_scale.detach().cpu().reciprocal().to(device).reshape(1)
                    block.register_buffer(f"_fp8_{name}_reciprocal", inverse, persistent=False)
                block.register_buffer(
                    "_fp8_output_quant_factor", factors[index : index + 1], persistent=False
                )
    for index, block in enumerate(blocks):
        attention = block.attn
        attention._fp8_layer_idx = index
        block._fp8_fused = u1 and all(linear.has_fp8_qdq for linear in _main_linears(block))
        block._u4_ffn_precision = None
        attention._fp8_runner = H3CudnnFp8Runner(num_heads=56 if u1 else 14, head_dim=128)
        attention._fp8_workspace = Fp8QkvWorkspace(128, device) if u1 else U4QkvWorkspace()
        scale = static_fp8_output_scale(attention.to_out[0])
        attention._fp8_output_scale = scale
    if not u1:
        initialize_block_ops(transformer)
    transformer._fp8_initialized = True


@torch.compiler.disable
def _attention(block, hidden_states, rotary_emb, key_padding_mask, valid_seq_len):
    """Execute dense/prefix cuDNN attention, including the two U4 exchanges."""
    attention = block.attn
    u1 = block._h3_scenario == "fp8_sm107_u1"
    rows = hidden_states.shape[1]
    total = rows if u1 else rows * 4
    if key_padding_mask is not None:
        if key_padding_mask.shape != (1, total):
            raise ValueError("FP8 H3 requires a batch-one global prefix mask")
        valid = int(key_padding_mask.sum().item())
        expected = torch.arange(total, device=key_padding_mask.device)[None, :] < valid
        if not torch.equal(key_padding_mask.bool(), expected):
            raise ValueError("FP8 H3 cannot discard interior padding")
    else:
        valid = total if valid_seq_len is None else valid_seq_len
    if not 0 <= valid <= total:
        raise ValueError("FP8 H3 valid sequence length is outside its packed layout")
    if u1 and hidden_states.dtype == torch.float8_e4m3fn:
        linear = attention.qkv_proj
        qkv = ops.qkv_gemm(
            hidden_states.reshape(-1, 5376), linear.weight, linear.input_scale, linear.weight_scale
        ).reshape(1, rows, 21504)
    else:
        qkv = attention.qkv_proj(hidden_states)
    cos, sin = rotary_emb
    if u1:
        valid_tensor = torch.tensor([valid], dtype=torch.int32, device=qkv.device)
        q, k, v, scales = fp8_qkv(
            qkv,
            attention.norm_q.weight,
            attention.norm_k.weight,
            cos,
            sin,
            attention._fp8_workspace.static_descale,
            attention.norm_q.variance_epsilon,
            56,
            128,
            layer_idx=attention._fp8_layer_idx,
            valid_len=valid_tensor,
            workspace=attention._fp8_workspace,
        )
        q, k, v = (x.reshape(1, rows, 56, 128) for x in (q, k, v))
    else:
        group = attention.attn.group
        rank = torch.distributed.get_rank(group)
        local_valid = max(0, min(rows, valid - rank * rows))
        send, scales = qk_norm_rope_pack_qkv(
            qkv.contiguous(),
            attention.norm_q.weight,
            attention.norm_k.weight,
            cos,
            sin,
            attention.norm_q.variance_epsilon,
            local_valid,
            group,
            workspace=attention._fp8_workspace,
        )
        q, k, v = ulysses_packed_fp8_all_to_all(send, group)
    raw = attention._fp8_runner.run_prequantized(
        q, k, v, scales, valid_lengths=(valid,), discard_padded_queries=True
    )
    if u1:
        return raw.flatten(2)
    if attention._fp8_output_scale is not None:
        return exchange_fp8_output(raw, attention._fp8_output_scale, group)
    return exchange_bf16_output(raw, group)


def forward_fp8_block(
    block,
    hidden_states,
    temb,
    adaln_indices,
    rotary_emb,
    key_padding_mask,
    timestep,
    valid_seq_len,
    *,
    precomputed_mod=None,
):
    """Complete one BF16 [1,S,5376] residual block using the request's AdaLN table."""
    del timestep
    if hidden_states.ndim != 3 or hidden_states.shape[0] != 1 or hidden_states.shape[2] != 5376:
        raise ValueError("Static FP8 H3 needs a batch-one packed hidden state of width 5376")
    if hidden_states.dtype != torch.bfloat16:
        raise ValueError("Static FP8 H3 requires BF16 residuals")
    mod = precomputed_mod if precomputed_mod is not None else block.adaln_proj.table(temb)
    # Native residual kernels require aligned int64 indices, including odd Ulysses shards.
    indices = adaln_indices.to(torch.int64).contiguous()
    if block._fp8_fused:
        codes = ops.norm(
            hidden_states,
            block.norm1.weight,
            mod,
            indices,
            block._fp8_qkv_reciprocal,
            block.norm1.variance_epsilon,
        )
        raw = _attention(block, codes, rotary_emb, key_padding_mask, valid_seq_len)
        output = block.attn.to_out[0]
        hidden_states, codes = ops.attention_projection(
            raw,
            output.weight,
            output.input_scale.reshape(1),
            output.weight_scale.reshape(1),
            hidden_states,
            block.norm2.weight,
            mod,
            indices,
            block._fp8_gate_up_reciprocal,
            block._fp8_output_quant_factor,
            block.norm2.variance_epsilon,
        )
        gate, down = block.ff.gate_up_proj, block.ff.down_proj
        activated = ops.gate_up(
            codes.reshape(-1, 5376),
            block._fp8_packed_gate_up,
            gate.input_scale.reshape(1),
            gate.weight_scale.reshape(1),
            down.input_scale.reshape(1),
        )
        return ops.down(
            activated,
            down.weight,
            down.input_scale.reshape(1),
            down.weight_scale.reshape(1),
            hidden_states,
            mod,
            indices,
        )
    normalized = h3_norm_mod(
        hidden_states, block.norm1.weight, mod, indices, block.norm1.variance_epsilon, 1, 0
    )
    raw = _attention(block, normalized, rotary_emb, key_padding_mask, valid_seq_len)
    projected = block.attn.to_out[0](raw)
    residual, normalized = h3_gate_res_norm_mod(
        hidden_states,
        projected,
        block.norm2.weight,
        mod,
        indices,
        block.norm2.variance_epsilon,
        2,
        4,
        3,
    )
    return Fp8UlyssesMlpMixin._forward_mlp_residual(block, residual, normalized, mod, indices)


def cleanup_fp8_transformer(transformer) -> None:
    """Release per-instance scratch after requests and graph users have stopped."""
    for block in transformer.transformer_blocks:
        attention = getattr(block, "_orig_mod", block).attn
        workspace = getattr(attention, "_fp8_workspace", None)
        if workspace is not None:
            workspace.cleanup()
        attention._fp8_workspace = None
    transformer._fp8_initialized = False
