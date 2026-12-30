# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Clamped Step-5 CUTLASS experts for BF16 and prequantized NVFP4 inputs."""

from __future__ import annotations

from typing import List, Optional

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul

#: NVFP4 block size: one e4m3 scale per 16 elements along K.
SF_VEC_SIZE = 16
#: Largest e2m1 magnitude and largest finite e4m3 magnitude.
E2M1_MAX = 6.0
E4M3_MAX = 448.0
#: The 16 e2m1 code points in code order: sign bit 3, exponent bits 2:1,
#: mantissa bit 0.
_E2M1_VALUES = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)


def _step5(
    quant: str,
    experts_local: int,
    inter: int,
    ep_size: int,
    tp_size: int,
    tp_rank: int,
    ep_rank: int,
    num_tokens: int,
) -> dict:
    """One rank's share of a Step-5-Preview routed-expert layer: hidden 4096, top-8
    over 352 experts of intermediate 1536, the post-SiLU clamp at 7.0 on every
    expert. `quant` is `nvfp4` (layers 3-87, W4A4 over a pre-quantized input with
    swizzled block scales) or `bf16` (layers 88-90).
    """
    return dict(
        quant=quant,
        hidden=4096,
        topk=8,
        experts_local=experts_local,
        inter=inter,
        ep_size=ep_size,
        tp_size=tp_size,
        tp_rank=tp_rank,
        ep_rank=ep_rank,
        num_tokens=num_tokens,
        swiglu_limit=7.0,
        clamp_after_silu=True,
    )


def _step5_cells() -> tuple[Cell, ...]:
    """The Step-5 sites: each rank's share at tp4 (all 352 experts, I 384, moe tp4),
    tep4/dep4 (88 experts at 1536, ep4) and the disagg dep2 member (176 at 1536,
    ep2), at a decode row count, a gathered decode row count and the 8192-row
    prefill batch, in both expert precisions; then `_step5_unfused_cells`.
    """
    shares = (
        # (quant, label, experts_local, inter, ep_size, tp_size, tp_rank, ep_rank, token counts)
        ("nvfp4", "tp4 352xI384", 352, 384, 1, 4, 1, 0, (1, 128, 8192)),
        ("nvfp4", "ep4 r0 88xI1536", 88, 1536, 4, 1, 0, 0, (1, 128, 8192)),
        ("nvfp4", "ep4 r3 88xI1536", 88, 1536, 4, 1, 0, 3, (4, 512, 37)),
        ("nvfp4", "ep2 r1 176xI1536", 176, 1536, 2, 1, 0, 1, (2, 256, 8192)),
        ("bf16", "tp4 352xI384", 352, 384, 1, 4, 1, 0, (1, 128, 8192)),
        ("bf16", "ep4 r2 88xI1536", 88, 1536, 4, 1, 0, 2, (1, 512, 8192)),
        ("bf16", "ep2 r1 176xI1536", 176, 1536, 2, 1, 0, 1, (2, 256, 8192)),
    )
    purpose = {
        1: "a single decode row",
        2: "dep2's gathered decode rows (2 ranks x 1)",
        4: "dep4's gathered decode rows (4 ranks x 1)",
        37: "a row count that is a multiple of nothing",
        128: "the largest CUDA-graph decode batch",
        256: "dep2's gathered decode rows (2 ranks x 128)",
        512: "dep4's gathered decode rows (4 ranks x 128)",
        8192: "the prefill chunk the target splits at",
    }
    cells = []
    for quant, label, e_local, inter, ep, tp, tp_rank, ep_rank, counts in shares:
        for t in counts:
            cells.append(
                Cell(
                    why=f"step5 {quant} {label} T={t}: {purpose[t]}",
                    spec=_step5(quant, e_local, inter, ep, tp, tp_rank, ep_rank, t),
                )
            )
    return tuple(cells) + _step5_unfused_cells()


def _step5_unfused_cells() -> tuple[Cell, ...]:
    """The Step-5 sites again with `use_fused_finalize=False`, the call the target
    makes under FORCE_DETERMINISTIC=1: the disagg dep2 share (176 at 1536, ep2),
    both dep4/tep4 expert windows (88 at 1536, ep4) and the tp4 share (352 at 384,
    moe tp4), at decode, gathered-decode and prefill-chunk row counts.
    """
    shares = (
        # (quant, label, experts_local, inter, ep_size, tp_size, tp_rank, ep_rank, token counts)
        ("nvfp4", "ep2 r1 176xI1536", 176, 1536, 2, 1, 0, 1, (2, 256, 8192)),
        ("bf16", "ep2 r1 176xI1536", 176, 1536, 2, 1, 0, 1, (2, 8192)),
        ("nvfp4", "ep4 r3 88xI1536", 88, 1536, 4, 1, 0, 3, (4, 512)),
        ("nvfp4", "ep4 r0 88xI1536", 88, 1536, 4, 1, 0, 0, (8192,)),
        ("nvfp4", "tp4 352xI384", 352, 384, 1, 4, 1, 0, (128,)),
        ("bf16", "ep4 r2 88xI1536", 88, 1536, 4, 1, 0, 2, (37,)),
        ("bf16", "tp4 352xI384", 352, 384, 1, 4, 1, 0, (1,)),
    )
    purpose = {
        1: "a single decode row",
        2: "dep2's gathered decode rows",
        4: "dep4's gathered decode rows",
        37: "a row count that is a multiple of nothing",
        128: "the largest CUDA-graph decode batch",
        256: "dep2's gathered decode rows at batch 128",
        512: "dep4's gathered decode rows at batch 128",
        8192: "the prefill chunk the target splits at",
    }
    cells = []
    for quant, label, e_local, inter, ep, tp, tp_rank, ep_rank, counts in shares:
        for t in counts:
            cells.append(
                Cell(
                    why=f"step5 unfused {quant} {label} T={t}: {purpose[t]}, "
                    "the finalize kernel summing in fixed order",
                    spec=dict(
                        _step5(quant, e_local, inter, ep, tp, tp_rank, ep_rank, t),
                        use_fused_finalize=False,
                    ),
                )
            )
    return tuple(cells)


def _e2m1_rne(a: torch.Tensor) -> torch.Tensor:
    """Round to nearest even on the e2m1 grid, saturating at +-6.

    The grid step is 0.5 below 2, 1 below 4 and 2 above -- the binade step of
    e2m1's three exponents, the subnormal binade sharing the first normal one's.
    `torch.round` is banker's rounding, which is the format's ties-to-even-code
    rule: 0.25 -> 0, 0.75 -> 1, 1.25 -> 1, 1.75 -> 2, 2.5 -> 2, 3.5 -> 4,
    5.0 -> 4.
    """
    step = torch.where(a.abs() < 2.0, 0.5, torch.where(a.abs() < 4.0, 1.0, 2.0))
    return torch.sign(a) * torch.clamp(torch.round(a.abs() / step) * step, max=E2M1_MAX)


def _unpack_e2m1(packed: torch.Tensor) -> torch.Tensor:
    """`[..., K/2]` bytes (any dtype viewed as uint8) -> `[..., K]` fp32 e2m1 values,
    element 2i in the low nibble.
    """
    b = packed.contiguous().view(torch.uint8)
    codes = torch.stack([b & 0x0F, b >> 4], dim=-1).reshape(*b.shape[:-1], 2 * b.shape[-1])
    table = torch.tensor(_E2M1_VALUES, dtype=torch.float32, device=packed.device)
    return table[codes.long()]


def _unswizzle_sf(swizzled: torch.Tensor, groups: int, rows: int, cols: int) -> torch.Tensor:
    """Undo the 128x4 block-scale swizzle: `[groups, rows, cols]` fp32 scales.

    Each group (one expert, or the whole activation) is padded to a multiple of
    128 rows and 4 columns and stored contiguously. Within it the flat offset
    of scale `(m, c)` is `(m//128)*512*(C//4) + (c//4)*512 + (m%32)*16 +
    ((m%128)//32)*4 + (c%4)`, which is the dim order (m//128, c//4, m%32,
    (m%128)//32, c%4) read back here.
    """
    rows_p = (rows + 127) // 128 * 128
    cols_p = (cols + 3) // 4 * 4
    b = swizzled.contiguous().view(torch.uint8).reshape(-1)[: groups * rows_p * cols_p]
    v = b.reshape(groups, rows_p // 128, cols_p // 4, 32, 4, 4).permute(0, 1, 4, 3, 2, 5)
    sf = v.reshape(groups, rows_p, cols_p)[:, :rows, :cols].contiguous()
    return sf.view(torch.float8_e4m3fn).float()


def _requantize_nvfp4(a: torch.Tensor, global_scale: torch.Tensor) -> torch.Tensor:
    """The FC1 epilogue's NVFP4 quantize, returned as the value FC2's MMA reads.

    Per 16 consecutive columns of the bf16-rounded activation: `vecmax =
    max|a|`, `sf = e4m3(g * (vecmax * (1/6)))`, the scale `1 / (sf * (1/g))`,
    and the data rounded to e2m1 -- returned as `data * sf`, which is `g`
    times the reconstruction of `a`. The scale is clamped to 448 first because
    torch's fp32 -> e4m3 cast emits NaN past it where the kernel saturates.
    """
    rows, cols = a.shape
    blocks = a.reshape(rows, cols // SF_VEC_SIZE, SF_VEC_SIZE)
    vecmax = blocks.abs().amax(dim=-1, keepdim=True)
    sf = (
        (global_scale * (vecmax * torch.tensor(1.0 / E2M1_MAX, device=a.device)))
        .clamp(max=E4M3_MAX)
        .to(torch.float8_e4m3fn)
        .float()
    )
    out_scale = torch.where(sf == 0, torch.zeros_like(sf), 1.0 / (sf * (1.0 / global_scale)))
    return (_e2m1_rne(blocks * out_scale) * sf).reshape(rows, cols)


class FusedMoe(OpWrapper):
    """Compute a rank's local SwiGLU expert sum with CUTLASS.

    BF16 operands are unquantized. NVFP4 weights use packed bytes and swizzled
    scale factors. Each input token carries global expert IDs and routing weights.
    The unfused finalize path sums in fixed slot order for deterministic inference.
    """

    ARCHS = frozenset({Arch.SM_103})
    CELLS = _step5_cells() + (
        Cell("masked and repeated slots, input integrity and dtype", dict(check="routing")),
        Cell("BF16 clamp before and after SiLU", dict(check="clamp", quant="bf16")),
        Cell("NVFP4 clamp before and after SiLU", dict(check="clamp", quant="nvfp4")),
    )

    def __call__(
        self,
        input: torch.Tensor,
        token_selected_experts: torch.Tensor,
        token_final_scales: Optional[torch.Tensor],
        fc1_expert_weights: torch.Tensor,
        fc1_expert_biases: Optional[torch.Tensor],
        fc2_expert_weights: torch.Tensor,
        fc2_expert_biases: Optional[torch.Tensor],
        output_dtype: torch.dtype,
        quant_scales: List[torch.Tensor],
        input_sf: Optional[torch.Tensor] = None,
        swizzled_input_sf: bool = True,
        swiglu_alpha: Optional[torch.Tensor] = None,
        swiglu_beta: Optional[torch.Tensor] = None,
        swiglu_limit: Optional[torch.Tensor] = None,
        tp_size: int = 1,
        tp_rank: int = 0,
        ep_size: int = 1,
        ep_rank: int = 0,
        cluster_size: int = 1,
        cluster_rank: int = 0,
        use_fused_finalize: bool = True,
        activation_type: int = 5,  # ActivationType.Swiglu
        swiglu_clamp_after_silu: bool = False,
    ) -> List[torch.Tensor]:
        """Return this rank's partial sum over the routed expert slots."""
        return torch.ops.trtllm.fused_moe(
            input,
            token_selected_experts,
            token_final_scales,
            fc1_expert_weights,
            fc1_expert_biases,
            fc2_expert_weights,
            fc2_expert_biases,
            output_dtype,
            quant_scales,
            input_sf=input_sf,
            swizzled_input_sf=swizzled_input_sf,
            swiglu_alpha=swiglu_alpha,
            swiglu_beta=swiglu_beta,
            swiglu_limit=swiglu_limit,
            tp_size=tp_size,
            tp_rank=tp_rank,
            ep_size=ep_size,
            ep_rank=ep_rank,
            cluster_size=cluster_size,
            cluster_rank=cluster_rank,
            use_fused_finalize=use_fused_finalize,
            activation_type=activation_type,
            swiglu_clamp_after_silu=swiglu_clamp_after_silu,
        )

    def is_valid(
        self,
        input: torch.Tensor,
        token_selected_experts: torch.Tensor,
        token_final_scales: Optional[torch.Tensor],
        fc1_expert_weights: torch.Tensor,
        fc1_expert_biases: Optional[torch.Tensor],
        fc2_expert_weights: torch.Tensor,
        fc2_expert_biases: Optional[torch.Tensor],
        output_dtype: torch.dtype,
        *unused_args: object,
        **unused_kwargs: object,
    ) -> None:
        """Check layouts and reject unsafe expert mappings.

        On the unquantized high-precision path the store is done in the
        activation dtype while the output buffer is allocated with
        output_dtype, so a mismatch silently reinterprets the written bits.
        """
        assert (
            token_selected_experts.dtype == torch.int32 and token_selected_experts.is_contiguous()
        )
        assert input.is_contiguous() and fc1_expert_weights.is_contiguous()
        assert fc2_expert_weights.is_contiguous()
        assert token_final_scales is None or token_final_scales.is_contiguous()
        if input.shape[0] > 256:
            # The large-row expert map assumes one slot per local expert and token.
            ordered = token_selected_experts.sort(dim=-1).values
            assert not ((ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] >= 0)).any()
        unquantized = input.dtype in (torch.bfloat16, torch.float16)
        if unquantized and fc1_expert_weights.dtype == input.dtype:
            assert output_dtype == input.dtype, (
                f"output_dtype ({output_dtype}) must equal input.dtype ({input.dtype}) "
                "on the unquantized path; a mismatch is written as raw activation-dtype "
                "bits into an output_dtype buffer and silently gives wrong values"
            )

    def reference(
        self,
        input: torch.Tensor,
        token_selected_experts: torch.Tensor,
        token_final_scales: Optional[torch.Tensor],
        fc1_expert_weights: torch.Tensor,
        fc1_expert_biases: Optional[torch.Tensor] = None,
        fc2_expert_weights: torch.Tensor = None,
        fc2_expert_biases: Optional[torch.Tensor] = None,
        output_dtype: torch.dtype = torch.bfloat16,
        quant_scales: Optional[List[torch.Tensor]] = None,
        input_sf: Optional[torch.Tensor] = None,
        swizzled_input_sf: bool = True,
        swiglu_alpha: Optional[torch.Tensor] = None,
        swiglu_beta: Optional[torch.Tensor] = None,
        swiglu_limit: Optional[torch.Tensor] = None,
        *unused_args: object,
        ep_size: int = 1,
        ep_rank: int = 0,
        swiglu_clamp_after_silu: bool = False,
        **unused_kwargs: object,
    ) -> torch.Tensor:
        """What the op computes, in plain torch, fp32 through both GEMMs.

        The reference uses the operands that affect the numerical result. `swiglu_alpha` / `swiglu_beta` and the
        biases are named only to be refused: no cell supplies them.

        `fc1_expert_weights[e]` is `[up | gate]` stacked on dim 0. Ids are
        global; this rank owns `[ep_rank * E_local, (ep_rank + 1) * E_local)`
        and everything outside contributes nothing, which is how expert
        parallelism tiles the routing space.

        The op stores the FC1 GEMM output and the activation in its 16-bit
        type (the input dtype, or `output_dtype` on the NVFP4 path), and so
        does this -- measured: leaving the FC1 rounding out moves the bf16
        cells from 0.67 to 1.05 RMS ulp and the NVFP4 ones to 2.8-7.4.

        The NVFP4 path is read from the packed operands themselves: the e2m1
        codes, the swizzled e4m3 block scales and the global scales in
        `quant_scales`, so the layout is part of what is checked. The
        activation is then requantized to NVFP4 under `fc2_act_global` exactly
        as the op\'s activation epilogue does; that requantization is the one
        lossy stage between the GEMMs. `fc1_act_global` is not read: it scales
        a bf16 input the op quantizes itself, and the certified input arrives
        quantized (measured bitwise inert there).
        """
        assert swiglu_alpha is None and swiglu_beta is None, "no cell drives alpha / beta"
        assert fc1_expert_biases is None and fc2_expert_biases is None, "no cell drives biases"
        nvfp4 = fc1_expert_weights.dtype == torch.int64
        num_tokens = input.shape[0]
        num_local = fc1_expert_weights.shape[0]
        hidden = fc2_expert_weights.shape[1]
        dev = input.device
        if nvfp4:
            assert input.dtype == torch.uint8 and input_sf is not None and swizzled_input_sf
            two_inter = fc1_expert_weights.shape[1]
            inter = two_inter // 2
            x_sf = _unswizzle_sf(input_sf, 1, num_tokens, hidden // SF_VEC_SIZE)[0]
            x = _unpack_e2m1(input) * x_sf.repeat_interleave(SF_VEC_SIZE, dim=1)
            fc1_sf = _unswizzle_sf(quant_scales[1], num_local, two_inter, hidden // SF_VEC_SIZE)
            fc2_sf = _unswizzle_sf(quant_scales[4], num_local, hidden, inter // SF_VEC_SIZE)
            fc1_global, fc2_act_global, fc2_global = (
                quant_scales[2].float(),
                quant_scales[3].float(),
                quant_scales[5].float(),
            )
            stage_dtype = output_dtype
        else:
            x = input.float()
            stage_dtype = input.dtype
        out = torch.zeros(num_tokens, hidden, dtype=torch.float32, device=dev)
        with true_fp32_matmul():
            for local_e in range(num_local):
                mask = token_selected_experts == ep_rank * num_local + local_e
                tok, slot = mask.nonzero(as_tuple=True)
                if tok.numel() == 0:
                    continue
                if nvfp4:
                    w1 = _unpack_e2m1(fc1_expert_weights[local_e]) * fc1_sf[
                        local_e
                    ].repeat_interleave(SF_VEC_SIZE, dim=1)
                    h = (x[tok] @ w1.t()) * fc1_global[local_e]
                else:
                    h = x[tok] @ fc1_expert_weights[local_e].float().t()
                # the op stores the FC1 GEMM output in its 16-bit type
                h = h.to(stage_dtype).float()
                h_up, h_gate = h.chunk(2, dim=1)
                if swiglu_limit is None:
                    act = h_gate * torch.sigmoid(h_gate) * h_up
                else:
                    limit = swiglu_limit[local_e].float()
                    up = torch.minimum(torch.maximum(h_up, -limit), limit)
                    if swiglu_clamp_after_silu:
                        gate = torch.minimum(h_gate * torch.sigmoid(h_gate), limit)
                    else:
                        g = torch.minimum(h_gate, limit)
                        gate = g * torch.sigmoid(g)
                    act = gate * up
                # the op materializes the FC1 activation in its 16-bit type
                act = act.to(stage_dtype).float()
                if nvfp4:
                    g2 = fc2_act_global if fc2_act_global.dim() == 0 else fc2_act_global[local_e]
                    w2 = _unpack_e2m1(fc2_expert_weights[local_e]) * fc2_sf[
                        local_e
                    ].repeat_interleave(SF_VEC_SIZE, dim=1)
                    y = (_requantize_nvfp4(act, g2) @ w2.t()) * fc2_global[local_e]
                else:
                    y = act @ fc2_expert_weights[local_e].float().t()
                weight = (
                    torch.ones(tok.numel(), device=dev)
                    if token_final_scales is None
                    else token_final_scales[tok, slot].float()
                )
                out.index_add_(0, tok, y * weight.unsqueeze(1))
        return out.to(output_dtype)


fused_moe = FusedMoe()
