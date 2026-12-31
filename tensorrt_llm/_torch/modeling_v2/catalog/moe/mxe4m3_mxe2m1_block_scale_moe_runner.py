# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MXFP4-weight / MXFP8-activation mixture-of-experts layer: routing (or given
top-k) + grouped FC1 GEMM + gated activation (clamped SwiGlu or SiTU) + MXFP8
requantization + grouped FC2 GEMM + routing-weighted combine, in one trtllm-gen
call."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.weight_layout.moe.registry import build_moe_weight_layout
from tensorrt_llm._torch.modeling_v2.weight_layout.moe.spec import MoEWeightLayout

from .._op import Arch, Cell, OpWrapper


@dataclass(frozen=True, eq=False, slots=True)
class TrtllmGenMxfp4MoEWeights:
    """Typed weight bundle for TRTLLM-Gen MXFP4 x MXFP8 MoE experts (``trtllm_gen_mxfp4``)."""

    fc1_weight: torch.Tensor
    fc1_weight_scale: torch.Tensor
    fc2_weight: torch.Tensor
    fc2_weight_scale: torch.Tensor
    hidden_size: int
    intermediate_size_per_partition: int
    fc1_bias: torch.Tensor | None = None
    fc2_bias: torch.Tensor | None = None
    fc1_alpha: torch.Tensor | None = None
    fc1_beta: torch.Tensor | None = None
    fc1_clamp_limit: torch.Tensor | None = None
    layout: MoEWeightLayout | None = None
    local_num_experts: int = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "local_num_experts", int(self.fc1_weight.shape[0]))


#: routing_method_type values for which the kernel never reads routing_bias:
#: 0 Default, 1 Renormalize, 4 RenormalizeNaive, 6 SigmoidRenorm. Observed on
#: this machine: a +-1e3 bias leaves the result bitwise unchanged.
_ROUTING_BIAS_IGNORED = (0, 1, 4, 6)

#: routing_method_type the gpt-oss target passes, and `act_type` for SwiGlu.
ROUTING_METHOD_RENORMALIZE = 1
ACT_TYPE_SWIGLU = 0
#: routing_method_type the Kimi K3 targets pass with their own top-k (DeepSeek-V3:
#: the kernel reads only the routing arguments), and `act_type` for SiTU.
ROUTING_METHOD_DEEPSEEK_V3 = 2
ACT_TYPE_SITU = 3

#: The clamped gated activation's fixed constants: `(up + beta) * gate *
#: sigmoid(alpha * gate)` after `gate.clamp(max=limit)`, `up.clamp(+-limit)`.
#: gpt-oss carries these two in its HF reference rather than its checkpoint --
#: every expert on every layer uses the same alpha and beta -- which is why
#: `glu_vectors` below builds them from a count rather than taking them as
#: arguments: there is nothing a caller could supply that varies.
GLU_ALPHA = 1.702
GLU_BETA = 1.0

#: MX block size: one e8m0 scale per 32 elements along K.
SF_VEC_SIZE = 32

#: Largest finite e4m3 magnitude.
E4M3_MAX = 448.0

#: The 16 e2m1 code points in code order.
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

#: One expert stack's `(codes, e8m0 exponents, bias)`.
Operand = Tuple[torch.Tensor, torch.Tensor, torch.Tensor]

#: The FC1 epilogue's block-scale recipe is set per architecture, and the
#: difference is bit-exact rather than a tolerance: trtllm-gen ships one cubin
#: per architecture. Measured on each with an identity down-projection reading
#: the intermediate out element by element.
#:
#:   OCP scale        e8m0 = floor(log2(amax)) - 8
#:   round-up scale   e8m0 = ceil(log2(amax / 448))
#:
#: sm_100 (GB200, B200) and sm_103 (GB300, B300) both measure the round-up
#: scale, the one ``torch.ops.trtllm.mxfp8_quantize`` has always used, so the
#: MoE epilogue and the standalone quantizer agree. The OCP form stays named so
#: that a future cubin switching to it fails the probe instead of passing.
OCP_SCALE, ROUND_UP_SCALE = "ocp", "round_up"
SCALE_RECIPE_BY_SM = {(10, 0): ROUND_UP_SCALE, (10, 3): ROUND_UP_SCALE}


def scale_recipe() -> str:
    """The block-scale recipe this device's FC1 epilogue uses.

    Refuses an architecture nobody measured rather than guessing one of the
    two: the difference is bit-exact, so a wrong guess is a reference that
    disagrees with a correct kernel by ~10 ulp RMS and reads as a kernel bug.
    """
    sm = torch.cuda.get_device_capability()
    recipe = SCALE_RECIPE_BY_SM.get(sm)
    assert recipe is not None, (
        f"the FC1 epilogue's requantization recipe is not certified on sm_{sm[0]}{sm[1]}; "
        "run the identity-down-projection probe and record it before trusting this entry"
    )
    return recipe


def _block_scale(amax: torch.Tensor, recipe: str) -> torch.Tensor:
    """The per-32-column e8m0 scale, under the named recipe."""
    if recipe == OCP_SCALE:
        exp = torch.floor(torch.log2(amax)) - 8.0
    else:
        exp = torch.ceil(torch.log2(amax / E4M3_MAX))
    exp = torch.where(amax == 0, torch.full_like(amax, -127.0), exp)
    return torch.exp2(exp.clamp(-127.0, 127.0))


def quantize_mxfp8(act: torch.Tensor, recipe: Optional[str] = None) -> torch.Tensor:
    """The MXFP8 requantization the FC1 epilogue applies to its own output.

    Per 32 consecutive intermediate columns: this architecture's block scale,
    then round to nearest even into e4m3 saturating at +-448. Returns the
    dequantized fp32 value FC2 actually consumes, which is what a reference has
    to model -- skipping it lands ~10 ulp RMS away from a correct kernel.
    """
    rows, cols = act.shape
    blocks = act.reshape(rows, cols // SF_VEC_SIZE, SF_VEC_SIZE)
    amax = blocks.abs().amax(dim=-1, keepdim=True)
    scale = _block_scale(amax, recipe or scale_recipe())
    q = (blocks / scale).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn).float()
    return (q * scale).reshape(rows, cols)


def dequantize_mxfp4(codes: torch.Tensor, exponents: torch.Tensor) -> torch.Tensor:
    """One expert's `[N, K]` fp32 weight from its e2m1 codes and e8m0 exponents."""
    table = torch.tensor(_E2M1_VALUES, dtype=torch.float32, device=codes.device)
    scale = torch.exp2(exponents.float() - 127.0).repeat_interleave(SF_VEC_SIZE, dim=1)
    return table[codes.long()] * scale


def glu_vectors(
    num_experts: int, clamp_limit: float, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """gpt-oss's clamped-GLU epilogue vectors: `(gemm1_alpha, gemm1_beta,
    gemm1_clamp_limit)`, one fp32 value per local expert.

    `gemm1_alpha` and `gemm1_beta` are this op's own fixture: a fixed pair the
    checkpoint never carries, built here from `GLU_ALPHA`/`GLU_BETA` rather
    than taken as tensors a caller assembled. `clamp_limit` does come from the
    checkpoint -- gpt-oss's `swiglu_limit` -- but every local expert shares the
    one value, and broadcasting it into the per-expert vector `__call__` wants
    is this op's business, not a caller's. A target builds the three once and
    passes them on every call.
    """
    return (
        torch.full((num_experts,), GLU_ALPHA, dtype=torch.float32, device=device),
        torch.full((num_experts,), GLU_BETA, dtype=torch.float32, device=device),
        torch.full((num_experts,), float(clamp_limit), dtype=torch.float32, device=device),
    )


class Mxe4m3Mxe2m1BlockScaleMoeRunner(OpWrapper):
    """One MXFP4-weight MoE layer over MXFP8 (e4m3 + UE8M0) activations, with
    gpt-oss's clamped gated activation (`act_type` 0) or Kimi K3's SiTU
    (`act_type` 3).

    Unlike its NVFP4 sibling this op will route for you: given `routing_logits`
    it computes top-k itself, and given `topk_ids` / `topk_weights` it takes the
    caller's. The gpt-oss target passes logits and lets the kernel route.

    `valid_hidden_size` and `valid_intermediate_size` are the *unpadded* widths.
    Both GEMMs want their rows aligned -- 128 on each, and 512 more on FC1's K
    axis -- so the operands are padded and these two say how much of the result
    is real. The returned rows are `valid_hidden_size` wide.

    Returns a fresh `[num_tokens, valid_hidden_size]` bf16 tensor, or an empty
    `[0]` tensor when `output` was given.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})

    # gpt-oss-120b's expert geometry: 128 experts, H = I = 2880, top-4, and the
    # clamped SwiGlu constants the checkpoint carries (alpha 1.702, beta 1.0,
    # clamp limit 7.0). The default target at tp1 holds every expert whole; on
    # more ranks it holds an expert window (moe_ep) and an intermediate slice
    # (moe_tp), which is what its cells in this entry's test cover. `intermediate` is
    # the slice's real width and `intermediate_pad` the width every rank
    # declares (see the default target's weights.py).
    GPT_OSS = dict(hidden=2880, intermediate=2880, num_experts=128, top_k=4)

    # Kimi K3's routed experts: 896 experts, top-16, the latent hidden 3584, SiTU
    # with the checkpoint's caps (gate 4.0, linear 25.0), no biases, no clamp, and
    # the top-16 computed by the caller. Its targets hold an expert window and an
    # intermediate slice per rank; those cells are in this entry's test.
    KIMI_K3 = dict(hidden=3584, num_experts=896, top_k=16, act="situ", caps=(4.0, 25.0))

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="one token -- the decode row count, where the routing has a single row to place",
            spec=dict(
                tokens=1,
                routed_by_kernel=True,
                local_expert_offset=0,
                local_num_experts=128,
                **GPT_OSS,
            ),
        ),
        Cell(
            why="pre-routed with an expert window: the caller owns top-k and this rank owns 32 ids",
            spec=dict(
                tokens=64,
                routed_by_kernel=False,
                local_expert_offset=32,
                local_num_experts=32,
                **GPT_OSS,
            ),
        ),
        Cell(
            why="SiTU (act_type 3): pre-routed top-16 of 896, an expert window of 224, soft caps per expert",
            spec=dict(
                tokens=8,
                routed_by_kernel=False,
                local_expert_offset=448,
                local_num_experts=224,
                intermediate=768,
                **KIMI_K3,
            ),
        ),
    )

    note = """
    Two activations. `act_type` 0 (SwiGlu) with the clamp: `gemm1_alpha`,
    `gemm1_beta` and `gemm1_clamp_limit` are per-local-expert fp32 vectors, and
    gpt-oss sets them to 1.702 / 1.0 / 7.0. Passing `None` for all three is the
    unclamped form, which this entry does not certify against the target.
    `act_type` 3 (SiTU, Kimi K3): `beta * tanh(up / beta) * alpha * tanh(gate /
    alpha) * sigmoid(gate)` with `gemm1_alpha` the gate's soft cap and
    `gemm1_beta` the linear branch's (per local expert, fp32, positive), no
    clamp (`gemm1_clamp_limit` None) and no biases; the SiTU cells are certified
    on sm_100 only. Kimi K3 passes its own top-k with routing_method_type 2.

    The FC1 epilogue's requantization recipe is per architecture and the
    difference is bit-exact, not a tolerance -- see `scale_recipe`. That is the
    reason `ARCHS` is load-bearing on this entry rather than bookkeeping.

    `tune_max_num_tokens` is an autotuner bucket hint and was measured inert; it
    is not a token count.

    The caller owns the weight layout: both GEMMs' weights are pre-shuffled and
    their scales 128x4 swizzled, padded up to the alignments above. Nothing here
    checks it, and the entry's test builds the layout twice -- once in torch,
    once through the trtllm preprocessing ops -- and compares them first.
    """

    @staticmethod
    def weight_layout(
        hidden_size: int,
        intermediate_size: int,
        *,
        with_bias: bool = True,
        num_local_experts: int = 1,
    ) -> MoEWeightLayout:
        """Expected ``MoEWeightLayout`` (``trtllm_gen_mxfp4`` row-shuffled MXFP4 + 128x4 UE8M0 scales)."""
        return build_moe_weight_layout(
            "trtllm_gen_mxfp4",
            hidden_size=hidden_size,
            inter_part=intermediate_size,
            with_bias=with_bias,
            num_experts=num_local_experts,
        )

    def __call__(
        self,
        routing_logits: Optional[torch.Tensor],
        routing_bias: Optional[torch.Tensor],
        hidden_states: torch.Tensor,
        hidden_states_scale: torch.Tensor,
        gemm1_weights: Optional[torch.Tensor],
        gemm1_weights_scale: Optional[torch.Tensor],
        gemm1_bias: Optional[torch.Tensor],
        gemm1_alpha: Optional[torch.Tensor],
        gemm1_beta: Optional[torch.Tensor],
        gemm1_clamp_limit: Optional[torch.Tensor],
        gemm2_weights: Optional[torch.Tensor],
        gemm2_weights_scale: Optional[torch.Tensor],
        gemm2_bias: Optional[torch.Tensor],
        num_experts: int,
        top_k: int,
        n_group: Optional[int],
        topk_group: Optional[int],
        intermediate_size: int,
        valid_hidden_size: Optional[int],
        valid_intermediate_size: Optional[int],
        local_expert_offset: int,
        local_num_experts: int,
        routed_scaling_factor: Optional[float],
        routing_method_type: int,
        act_type: int,
        topk_weights: Optional[torch.Tensor] = None,
        topk_ids: Optional[torch.Tensor] = None,
        output: Optional[torch.Tensor] = None,
        tune_max_num_tokens: int = 8192,
        use_dp: bool = False,
        *,
        weights: Optional[TrtllmGenMxfp4MoEWeights] = None,
    ) -> torch.Tensor:
        """Run the layer. Returns a fresh `[num_tokens, valid_hidden_size]`
        bf16 tensor, or an empty `[0]` tensor when `output` was given."""
        if weights is not None:
            gemm1_weights = weights.fc1_weight
            gemm1_weights_scale = weights.fc1_weight_scale
            if gemm1_bias is None:
                gemm1_bias = weights.fc1_bias
            if gemm1_alpha is None:
                gemm1_alpha = weights.fc1_alpha
            if gemm1_beta is None:
                gemm1_beta = weights.fc1_beta
            if gemm1_clamp_limit is None:
                gemm1_clamp_limit = weights.fc1_clamp_limit
            gemm2_weights = weights.fc2_weight
            gemm2_weights_scale = weights.fc2_weight_scale
            if gemm2_bias is None:
                gemm2_bias = weights.fc2_bias
        assert (
            gemm1_weights is not None
            and gemm1_weights_scale is not None
            and gemm2_weights is not None
            and gemm2_weights_scale is not None
        ), "MXFP4 MoE weight tensors/scales (or TrtllmGenMxfp4MoEWeights bundle) are required"
        return torch.ops.trtllm.mxe4m3_mxe2m1_block_scale_moe_runner(
            routing_logits,
            routing_bias,
            hidden_states,
            hidden_states_scale,
            gemm1_weights,
            gemm1_weights_scale,
            gemm1_bias,
            gemm1_alpha,
            gemm1_beta,
            gemm1_clamp_limit,
            gemm2_weights,
            gemm2_weights_scale,
            gemm2_bias,
            num_experts,
            top_k,
            n_group,
            topk_group,
            intermediate_size,
            valid_hidden_size,
            valid_intermediate_size,
            local_expert_offset,
            local_num_experts,
            routed_scaling_factor,
            routing_method_type,
            act_type,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            output=output,
            tune_max_num_tokens=tune_max_num_tokens,
            use_dp=use_dp,
        )

    def reference(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        up: Operand,
        gate: Operand,
        down: Operand,
        alpha: Optional[torch.Tensor] = None,
        beta: Optional[torch.Tensor] = None,
        clamp_limit: Optional[torch.Tensor] = None,
        local_expert_offset: int = 0,
        local_num_experts: Optional[int] = None,
        act_type: int = ACT_TYPE_SWIGLU,
    ) -> torch.Tensor:
        """The layer, in plain torch over dequantized weights, fp32 throughout.

        The documented exception to mirroring: `__call__` takes the *prepared*
        operands -- packed e2m1 codes, shuffled and padded rows, swizzled
        scales -- and a reference given those would be re-deriving the layout
        rather than the computation. So this takes the per-expert
        `(codes, e8m0 exponents, bias)` triples the layout was built from, at
        their valid (unpadded) widths, plus the routing the call resolved to.

        `topk_ids` carries *global* ids; this rank contributes only for the ids
        its window owns and zero elsewhere, which is what makes an
        expert-parallel split summable.

        `act_type` 0 is gpt-oss's clamped GLU:
        `(up + beta) * gate * sigmoid(alpha * gate)`, with `gate` clamped above
        at `clamp_limit` and `up` clamped to both sides -- an asymmetry, not a
        typo. `act_type` 3 is SiTU: `beta * tanh(up / beta) * (alpha *
        tanh(gate / alpha) * sigmoid(gate))`, `alpha` the gate's soft cap and
        `beta` the linear branch's. Either output is requantized to MXFP8
        before FC2 because the kernel does; skipping that is ~10 ulp RMS away
        from a correct kernel.
        """
        assert act_type in (ACT_TYPE_SWIGLU, ACT_TYPE_SITU), act_type
        if act_type == ACT_TYPE_SITU:
            assert alpha is not None and beta is not None, "SiTU takes both soft caps"
            assert bool((alpha > 0).all()) and bool((beta > 0).all()), (
                "SiTU's soft caps must be positive"
            )
            assert clamp_limit is None, "SiTU takes no clamp limit"
        num_tokens, hidden = hidden_states.shape
        up_c, up_s, up_b = up
        gt_c, gt_s, gt_b = gate
        dn_c, dn_s, dn_b = down
        if local_num_experts is None:
            local_num_experts = up_c.shape[0]
        xf = hidden_states.float()
        out = torch.zeros(num_tokens, hidden, dtype=torch.float32, device=hidden_states.device)
        for local_e in range(local_num_experts):
            tok, slot = (topk_ids == local_expert_offset + local_e).nonzero(as_tuple=True)
            if tok.numel() == 0:
                continue
            xe = xf[tok]
            u = xe @ dequantize_mxfp4(up_c[local_e], up_s[local_e]).t() + up_b[local_e]
            g = xe @ dequantize_mxfp4(gt_c[local_e], gt_s[local_e]).t() + gt_b[local_e]
            if clamp_limit is not None:
                lim = float(clamp_limit[local_e])
                g = g.clamp(max=lim)
                u = u.clamp(-lim, lim)
            a = 1.0 if alpha is None else float(alpha[local_e])
            b = 0.0 if beta is None else float(beta[local_e])
            if act_type == ACT_TYPE_SITU:
                act = quantize_mxfp8(
                    b * torch.tanh(u / b) * (a * torch.tanh(g / a) * torch.sigmoid(g))
                )
            else:
                act = quantize_mxfp8((u + b) * g * torch.sigmoid(a * g))
            y = act @ dequantize_mxfp4(dn_c[local_e], dn_s[local_e]).t() + dn_b[local_e]
            out.index_add_(0, tok, y * topk_weights[tok, slot].float().unsqueeze(1))
        return out

    def is_valid(
        self,
        routing_logits: Optional[torch.Tensor],
        routing_bias: Optional[torch.Tensor],
        hidden_states: torch.Tensor,
        hidden_states_scale: torch.Tensor,
        gemm1_weights: Optional[torch.Tensor],
        gemm1_weights_scale: Optional[torch.Tensor],
        gemm1_bias: Optional[torch.Tensor],
        gemm1_alpha: Optional[torch.Tensor],
        gemm1_beta: Optional[torch.Tensor],
        gemm1_clamp_limit: Optional[torch.Tensor],
        gemm2_weights: Optional[torch.Tensor],
        gemm2_weights_scale: Optional[torch.Tensor],
        gemm2_bias: Optional[torch.Tensor],
        num_experts: int,
        top_k: int,
        n_group: Optional[int],
        topk_group: Optional[int],
        intermediate_size: int,
        valid_hidden_size: Optional[int],
        valid_intermediate_size: Optional[int],
        local_expert_offset: int,
        local_num_experts: int,
        routed_scaling_factor: Optional[float],
        routing_method_type: int,
        act_type: int,
        topk_weights: Optional[torch.Tensor] = None,
        topk_ids: Optional[torch.Tensor] = None,
        output: Optional[torch.Tensor] = None,
        tune_max_num_tokens: int = 8192,
        use_dp: bool = False,
        *,
        weights: Optional[TrtllmGenMxfp4MoEWeights] = None,
    ) -> None:
        del (
            num_experts,
            top_k,
            n_group,
            topk_group,
            valid_hidden_size,
            valid_intermediate_size,
            routed_scaling_factor,
            local_expert_offset,
            tune_max_num_tokens,
            use_dp,
        )
        if weights is not None:
            assert isinstance(weights, TrtllmGenMxfp4MoEWeights)
            gemm1_weights = weights.fc1_weight
            gemm1_weights_scale = weights.fc1_weight_scale
            if gemm1_bias is None:
                gemm1_bias = weights.fc1_bias
            if gemm1_alpha is None:
                gemm1_alpha = weights.fc1_alpha
            if gemm1_beta is None:
                gemm1_beta = weights.fc1_beta
            if gemm1_clamp_limit is None:
                gemm1_clamp_limit = weights.fc1_clamp_limit
            gemm2_weights = weights.fc2_weight
            gemm2_weights_scale = weights.fc2_weight_scale
            if gemm2_bias is None:
                gemm2_bias = weights.fc2_bias
        assert (
            gemm1_weights is not None
            and gemm1_weights_scale is not None
            and gemm2_weights is not None
            and gemm2_weights_scale is not None
        ), "MXFP4 MoE weight tensors/scales (or TrtllmGenMxfp4MoEWeights bundle) are required"
        for name, tensor in (
            ("routing_logits", routing_logits),
            ("routing_bias", routing_bias),
            ("hidden_states", hidden_states),
            ("hidden_states_scale", hidden_states_scale),
            ("gemm1_weights", gemm1_weights),
            ("gemm1_weights_scale", gemm1_weights_scale),
            ("gemm1_bias", gemm1_bias),
            ("gemm1_alpha", gemm1_alpha),
            ("gemm1_beta", gemm1_beta),
            ("gemm1_clamp_limit", gemm1_clamp_limit),
            ("gemm2_weights", gemm2_weights),
            ("gemm2_weights_scale", gemm2_weights_scale),
            ("gemm2_bias", gemm2_bias),
            ("topk_weights", topk_weights),
            ("topk_ids", topk_ids),
            ("output", output),
        ):
            if tensor is not None:
                assert tensor.is_contiguous(), (
                    f"{name} must be contiguous; a strided view is read as if dense "
                    "and silently produces wrong results"
                )
        if weights is not None:
            e = weights.local_num_experts
            assert e == local_num_experts
            h1_pad = weights.fc1_weight.shape[-1] * 2
            h2_pad = weights.fc2_weight.shape[1]
            i_pad = intermediate_size
            with_bias = weights.fc1_bias is not None or weights.fc2_bias is not None
            expected_layout = Mxe4m3Mxe2m1BlockScaleMoeRunner.weight_layout(
                weights.hidden_size,
                weights.intermediate_size_per_partition,
                with_bias=with_bias,
                num_local_experts=e,
            )
            if weights.layout is not None:
                assert isinstance(weights.layout, MoEWeightLayout)
                if weights.layout.fingerprint() != expected_layout.fingerprint():
                    raise AssertionError(
                        "TRTLLM-Gen MXFP4 MoE weight layout mismatch:\n"
                        f"{weights.layout.diff_summary(expected_layout)}"
                    )
            for name, actual, tf, logical_shape in (
                (
                    "fc1_weight",
                    weights.fc1_weight,
                    expected_layout.fc1_weight,
                    (e, 2 * i_pad, h1_pad // 2),
                ),
                (
                    "fc1_weight_scale",
                    weights.fc1_weight_scale,
                    expected_layout.fc1_scale,
                    (e, 2 * i_pad, h1_pad // SF_VEC_SIZE),
                ),
                (
                    "fc2_weight",
                    weights.fc2_weight,
                    expected_layout.fc2_weight,
                    (e, h2_pad, i_pad // 2),
                ),
                (
                    "fc2_weight_scale",
                    weights.fc2_weight_scale,
                    expected_layout.fc2_scale,
                    (e, h2_pad, i_pad // SF_VEC_SIZE),
                ),
            ):
                probe = tf.apply(torch.empty(logical_shape, dtype=tf.input_dtype, device="meta"))
                assert actual.dtype == probe.dtype and tuple(actual.shape) == tuple(probe.shape), (
                    f"{name} must be {probe.dtype} {tuple(probe.shape)}, "
                    f"got {actual.dtype} {tuple(actual.shape)}"
                )
            for name, bias_t, tf, rows in (
                ("fc1_bias", weights.fc1_bias, expected_layout.fc1_bias, 2 * i_pad),
                ("fc2_bias", weights.fc2_bias, expected_layout.fc2_bias, h2_pad),
            ):
                assert (bias_t is not None) == (tf is not None), (
                    f"{name} presence ({bias_t is not None}) disagrees with layout ({tf is not None})"
                )
                if bias_t is not None and tf is not None:
                    assert bias_t.dtype == tf.output_dtype and tuple(bias_t.shape) == (e, rows), (
                        f"{name} must be {tf.output_dtype} ({e}, {rows}), "
                        f"got {bias_t.dtype} {tuple(bias_t.shape)}"
                    )
        # SiTU divides by its soft caps: a missing or non-positive cap gives NaN or a
        # sign flip, and the clamp limit belongs to SwiGlu.
        if act_type == ACT_TYPE_SITU:
            assert gemm1_alpha is not None and gemm1_beta is not None, (
                "SiTU reads both soft caps (gemm1_alpha, gemm1_beta)"
            )
            assert bool((gemm1_alpha > 0).all()) and bool((gemm1_beta > 0).all()), (
                "SiTU's soft caps must be positive"
            )
            assert gemm1_clamp_limit is None, "SiTU takes no clamp limit"
        # Pure-metadata guard: routing_bias is a no-op for every non-grouped
        # routing method, and for any routing method once topk_ids/topk_weights
        # carry the routing. A caller expecting the bias to shift expert selection
        # gets a silently different model.
        if routing_bias is not None:
            assert topk_ids is None, (
                "routing_bias is ignored when topk_ids/topk_weights are given "
                "(routing has already happened); fold it into the router logits"
            )
            assert routing_method_type not in _ROUTING_BIAS_IGNORED, (
                f"routing_bias is silently ignored for routing_method_type="
                f"{routing_method_type}; add it to routing_logits before the call"
            )


mxe4m3_mxe2m1_block_scale_moe_runner = Mxe4m3Mxe2m1BlockScaleMoeRunner()
