# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""NVFP4 routed experts with clamped, pre-FC2 weighted activations."""

import torch
from torch.nn import functional as F

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.catalog.gemm.nvfp4_gemm import nvfp4_gemm
from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize
from tensorrt_llm._torch.utils import ActivationType

from ...moe import soft_clamped_relu2
from ..gemm.block_scaled import nvfp4_roundtrip

_F32_MIN_NORMAL = float.fromhex("0x1p-126")
_F32_MAX_RECIP_NORMAL = float.fromhex("0x1p126")


def _assert_valid_expert_ids(expert_ids: torch.Tensor, num_slots: int) -> None:
    """Validate expert IDs: real slots [0, num_slots) are unique per row; sentinels may repeat."""
    if expert_ids.shape[0] == 0:
        return
    is_sentinel = (expert_ids == -1) | (expert_ids == num_slots)
    assert bool((is_sentinel | ((expert_ids >= 0) & (expert_ids < num_slots))).all())
    if expert_ids.shape[1] > 1:
        sorted_ids = expert_ids.sort(dim=1).values
        dup_real = (
            (sorted_ids[:, 1:] == sorted_ids[:, :-1])
            & (sorted_ids[:, 1:] != -1)
            & (sorted_ids[:, 1:] != num_slots)
        )
        assert not bool(dup_real.any())


def _assert_valid_moe_common(
    expert_ids: torch.Tensor,
    scores: torch.Tensor,
    up_weight: torch.Tensor,
    up_scales: torch.Tensor,
    up_alpha: torch.Tensor,
    down_weight: torch.Tensor,
    down_scales: torch.Tensor,
    down_inv_input_scale: torch.Tensor,
    down_alpha: torch.Tensor,
    out_features: int,
    num_slots: int,
    ep_rank: int,
    clamp: float,
) -> None:
    """Validate shapes, dtypes, contiguity, and routing IDs shared by NVFP4 MoE ops."""
    assert expert_ids.dtype == torch.int32 and expert_ids.ndim == 2
    assert scores.dtype == torch.float32 and scores.shape == expert_ids.shape
    assert all(
        t.is_contiguous()
        for t in (
            expert_ids,
            scores,
            up_weight,
            up_scales,
            up_alpha,
            down_weight,
            down_scales,
            down_inv_input_scale,
            down_alpha,
        )
    )
    assert all(t.dtype == torch.uint8 for t in (up_weight, up_scales, down_weight, down_scales))
    assert all(t.dtype == torch.float32 for t in (up_alpha, down_inv_input_scale, down_alpha))
    assert down_inv_input_scale.numel() == 1
    assert up_weight.ndim == down_weight.ndim == 3
    assert up_weight.shape[0] == down_weight.shape[0] == up_alpha.numel() == down_alpha.numel()
    assert up_weight.shape[0] > 0 and 0 <= ep_rank
    assert (ep_rank + 1) * up_weight.shape[0] <= num_slots <= 1024
    assert 0 < expert_ids.shape[1] <= min(num_slots, 22)
    _assert_valid_expert_ids(expert_ids, num_slots)
    assert up_weight.shape[1] % 128 == down_weight.shape[1] % 128 == 0
    assert up_weight.shape[2] * 2 % 256 == 0
    assert down_weight.shape[2] * 2 % 64 == 0
    assert down_weight.shape[2] * 2 == up_weight.shape[1]
    assert up_scales.numel() == up_weight.numel() // 8
    assert down_scales.numel() == down_weight.numel() // 8
    assert 0 < out_features <= down_weight.shape[1]
    assert _F32_MIN_NORMAL <= clamp <= _F32_MAX_RECIP_NORMAL


def _run_nvfp4_grouped_moe(
    x_q: torch.Tensor,
    x_sf: torch.Tensor,
    expert_ids: torch.Tensor,
    scores: torch.Tensor,
    up_weight: torch.Tensor,
    up_scales: torch.Tensor,
    up_alpha: torch.Tensor,
    down_weight: torch.Tensor,
    down_scales: torch.Tensor,
    down_inv_input_scale: torch.Tensor,
    down_alpha: torch.Tensor,
    out_features: int,
    num_slots: int,
    ep_rank: int,
    clamp: float,
    batch_invariant: bool,
) -> torch.Tensor:
    """Execute Blackwell fused NVFP4 FC1+Relu2 and FC2 grouped GEMM on pre-quantized tokens."""
    ntokens, topk = expert_ids.shape
    num_local = up_weight.shape[0]
    scores = scores.contiguous()
    tile_group, tile_limit, e2p, p2e, _, num_tiles = torch.ops.trtllm.moe_sort(
        token_selected_experts=expert_ids.contiguous(),
        token_final_scales=scores,
        num_experts=num_slots,
        top_k=topk,
        local_expert_offset=ep_rank * num_local,
        local_num_experts=num_local,
        tile_tokens_dim=128,
    )
    fc1_args = dict(
        input=x_q.contiguous().view(torch.float4_e2m1fn_x2),
        weight=up_weight.view(torch.float4_e2m1fn_x2),
        input_scale=x_sf.contiguous().view(torch.uint8).view(ntokens, -1),
        weight_scale=up_scales.view(num_local, up_weight.shape[1], -1),
        alpha=up_alpha,
        tile_idx_to_group_idx=tile_group,
        tile_idx_to_mn_limit=tile_limit,
        permuted_idx_to_expanded_idx=p2e,
        num_non_exiting_tiles=num_tiles,
        global_sf=down_inv_input_scale,
        num_experts=num_slots,
        top_k=topk,
        num_local_experts=num_local,
        local_expert_offset=ep_rank * num_local,
        tile_size=128,
        activation_type=int(ActivationType.Relu2),
        relu2_clamp=clamp,
        token_final_scales=scores,
    )
    fc2_args = dict(
        weight=down_weight.view(torch.float4_e2m1fn_x2),
        weight_scale=down_scales.view(num_local, down_weight.shape[1], -1),
        alpha=down_alpha,
        tile_idx_to_group_idx=tile_group,
        num_non_exiting_tiles=num_tiles,
        num_experts=num_slots,
        top_k=topk,
        num_local_experts=num_local,
        local_expert_offset=ep_rank * num_local,
        tile_size=128,
    )
    if batch_invariant:
        fc1, fc1_sf = torch.ops.trtllm.cute_dsl_nvfp4_gather_grouped_gemm_act_fusion_blackwell(
            **fc1_args
        )
        fc2_args["input"] = fc1
        fc2_args["input_scale"] = fc1_sf
        fc2_out = torch.ops.trtllm.cute_dsl_nvfp4_grouped_gemm_blackwell(
            **fc2_args, output_dtype=torch.bfloat16
        )
        out = fc2_out.new_zeros((ntokens, down_weight.shape[1]), dtype=torch.float32)
        for slot in range(topk):
            idx = e2p[:, slot]
            out += torch.where((idx >= 0).unsqueeze(-1), fc2_out[idx.clamp_min(0)].float(), 0.0)
    else:
        out = torch.empty((ntokens, down_weight.shape[1]), dtype=torch.float32, device=x_q.device)
        fc1, fc1_sf = torch.ops.trtllm.cute_dsl_nvfp4_gather_grouped_gemm_act_fusion_zero_blackwell(
            **fc1_args, zero_out=out
        )
        fc2_args["input"] = fc1
        fc2_args["input_scale"] = fc1_sf
        torch.ops.trtllm.cute_dsl_nvfp4_grouped_gemm_finalize_inplace_blackwell(
            **fc2_args,
            output=out,
            tile_idx_to_mn_limit=tile_limit,
            permuted_idx_to_expanded_idx=p2e,
            token_final_scales=_ones_scales(scores),
            output_dtype=torch.float32,
            round_to_bf16_before_reduce=True,
        )
    return out[:, :out_features]


#: e2m1 code -> magnitude. code = (exponent << 1) | mantissa, bit 3 is the sign.
_E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)

_ONES_CACHE: dict[torch.device, list[torch.Tensor]] = {}


def _ones_scales(scores: torch.Tensor) -> torch.Tensor:
    """Return a cached all-ones float32 tensor with the shape of ``scores``."""
    need = scores.numel()
    dev = scores.device
    buffers = _ONES_CACHE.get(dev)
    buf = buffers[-1] if buffers else None
    if buf is None or buf.numel() < need:
        if dev.type == "cuda" and torch.cuda.is_current_stream_capturing():
            return torch.ones_like(scores)
        size = max(need, buf.numel() * 2 if buf is not None else 65536)
        buf = torch.ones(size, dtype=torch.float32, device=dev)
        if dev.type == "cuda":
            ready = torch.cuda.Event()
            ready.record(torch.cuda.current_stream(dev))
            ready.synchronize()
        _ONES_CACHE.setdefault(dev, []).append(buf)
    return buf[:need].view_as(scores)


def _dequantize_linear_nvfp4(packed: torch.Tensor, x_sf: torch.Tensor) -> torch.Tensor:
    """[R, K/2] packed e2m1 plus linear row-major scale bytes -> [R, K] fp32."""
    rows, half = packed.shape
    k = half * 2
    packed_u8 = packed.view(torch.uint8)
    codes = torch.empty(rows, k, dtype=torch.uint8, device=packed.device)
    codes[:, 0::2] = packed_u8 & 0xF
    codes[:, 1::2] = packed_u8 >> 4
    table = torch.tensor(_E2M1_VALUES, dtype=torch.float32, device=packed.device)
    value = table[(codes & 7).long()]
    value = torch.where((codes & 8).bool(), -value, value)
    scale = x_sf.view(torch.uint8).view(torch.float8_e4m3fn).float().reshape(rows, -1)
    return value * scale.repeat_interleave(16, dim=-1)


class Nvfp4FusedMoe(OpWrapper):
    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = (
        Cell(
            why="single-token decode",
            spec=dict(
                tokens=1,
                local_experts=4,
                hidden=256,
                inter=256,
                topk=2,
                ep_rank=0,
                num_slots=4,
                batch_invariant=False,
            ),
        ),
        Cell(
            why="cross-tile routing with an empty expert",
            spec=dict(
                tokens=131,
                local_experts=4,
                hidden=256,
                inter=256,
                topk=2,
                ep_rank=0,
                num_slots=4,
                batch_invariant=False,
            ),
        ),
        Cell(
            why="nonzero expert-parallel offset",
            spec=dict(
                tokens=64,
                local_experts=4,
                hidden=256,
                inter=256,
                topk=2,
                ep_rank=1,
                num_slots=8,
                batch_invariant=False,
            ),
        ),
        Cell(
            why="deterministic slot-order reduction",
            spec=dict(
                tokens=37,
                local_experts=4,
                hidden=256,
                inter=256,
                topk=2,
                ep_rank=0,
                num_slots=4,
                batch_invariant=True,
            ),
        ),
    )

    def __call__(
        self,
        x: torch.Tensor | None,
        expert_ids: torch.Tensor,
        scores: torch.Tensor,
        up_weight: torch.Tensor,
        up_scales: torch.Tensor,
        up_inv_input_scale: torch.Tensor,
        up_alpha: torch.Tensor,
        down_weight: torch.Tensor,
        down_scales: torch.Tensor,
        down_inv_input_scale: torch.Tensor,
        down_alpha: torch.Tensor,
        out_features: int,
        num_slots: int,
        ep_rank: int,
        clamp: float,
        batch_invariant: bool = False,
        x_fp4: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Run fused NVFP4 routed experts and return FP32 token outputs.

        When ``x_fp4`` is provided, pass ``(packed, x_sf)`` with linear
        row-major E4M3 scales (``is_sf_swizzled_layout=False``), not swizzled
        scales.
        """
        if expert_ids.shape[0] == 0:
            return scores.new_empty((0, out_features), dtype=torch.float32)
        if x_fp4 is not None:
            packed, x_sf = x_fp4
        else:
            assert x is not None
            if x.shape[-1] < up_weight.shape[-1] * 2:
                x = F.pad(x, (0, up_weight.shape[-1] * 2 - x.shape[-1]))
            packed, x_sf = fp4_quantize(x.contiguous(), up_inv_input_scale, 16, False, False)
        return _run_nvfp4_grouped_moe(
            packed,
            x_sf,
            expert_ids,
            scores,
            up_weight,
            up_scales,
            up_alpha,
            down_weight,
            down_scales,
            down_inv_input_scale,
            down_alpha,
            out_features,
            num_slots,
            ep_rank,
            clamp,
            batch_invariant,
        )

    def reference(
        self,
        x: torch.Tensor | None,
        expert_ids,
        scores,
        up_weight,
        up_scales,
        up_inv_input_scale,
        up_alpha,
        down_weight,
        down_scales,
        down_inv_input_scale,
        down_alpha,
        out_features,
        num_slots,
        ep_rank,
        clamp,
        batch_invariant=False,
        x_fp4: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        ntokens, topk = expert_ids.shape
        if ntokens == 0:
            return scores.new_empty((0, out_features), dtype=torch.float32)
        num_local = up_weight.shape[0]
        if x_fp4 is not None:
            packed, x_sf = x_fp4
            quant_x = _dequantize_linear_nvfp4(packed, x_sf)
            device = packed.device
            act_dtype = torch.bfloat16
        else:
            x = F.pad(x, (0, up_weight.shape[-1] * 2 - x.shape[-1]))
            quant_x = nvfp4_roundtrip(x, up_inv_input_scale)
            device = x.device
            act_dtype = x.dtype
        slots = torch.zeros((ntokens, topk, down_weight.shape[1]), dtype=act_dtype, device=device)
        for expert in range(num_local):
            token, slot = (expert_ids == ep_rank * num_local + expert).nonzero(as_tuple=True)
            if token.numel() == 0:
                continue
            up = nvfp4_gemm._dequantize(up_weight[expert], up_scales[expert])
            hidden = ((quant_x[token] @ up.T) * up_alpha[expert]).to(act_dtype)
            hidden = (soft_clamped_relu2(hidden, clamp).float() * scores[token, slot, None]).to(
                act_dtype
            )
            quant_hidden = nvfp4_roundtrip(hidden, down_inv_input_scale)
            down = nvfp4_gemm._dequantize(down_weight[expert], down_scales[expert])
            slots[token, slot] = ((quant_hidden @ down.T) * down_alpha[expert]).to(act_dtype)
        return slots.float().sum(dim=1)[:, :out_features]

    def is_valid(
        self,
        x: torch.Tensor | None,
        expert_ids,
        scores,
        up_weight,
        up_scales,
        up_inv_input_scale,
        up_alpha,
        down_weight,
        down_scales,
        down_inv_input_scale,
        down_alpha,
        out_features,
        num_slots,
        ep_rank,
        clamp,
        batch_invariant=False,
        x_fp4: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> None:
        if x_fp4 is None:
            assert x is not None
            assert x.dtype == torch.bfloat16 and x.ndim == 2
            assert expert_ids.shape[0] == x.shape[0]
            assert x.is_contiguous()
            assert x.shape[1] <= up_weight.shape[2] * 2
        else:
            assert len(x_fp4) == 2
            packed, x_sf = x_fp4
            assert packed.ndim == 2
            assert packed.shape == (expert_ids.shape[0], up_weight.shape[2])
            assert packed.dtype in (torch.uint8, torch.float4_e2m1fn_x2)
            assert packed.is_contiguous()
            assert x_sf.dtype in (torch.uint8, torch.float8_e4m3fn)
            assert x_sf.is_contiguous()
            assert x_sf.numel() == expert_ids.shape[0] * (up_weight.shape[2] // 8)
        assert up_inv_input_scale.is_contiguous()
        assert up_inv_input_scale.dtype == torch.float32 and up_inv_input_scale.numel() == 1
        _assert_valid_moe_common(
            expert_ids,
            scores,
            up_weight,
            up_scales,
            up_alpha,
            down_weight,
            down_scales,
            down_inv_input_scale,
            down_alpha,
            out_features,
            num_slots,
            ep_rank,
            clamp,
        )


nvfp4_fused_moe = Nvfp4FusedMoe()
