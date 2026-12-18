# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""NVFP4-weight / NVFP4-activation mixture-of-experts layer: caller-supplied
top-k + grouped FC1 GEMM + gated activation + NVFP4 requantization + grouped
FC2 GEMM + routing-weighted combine, in one trtllm-gen call."""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch._experimental.modeling_v2.catalog._op import Arch, Cell, OpWrapper

#: NVFP4 block size: one e4m3 scale per 16 elements along K.
SF_VEC_SIZE = 16

#: Largest e2m1 magnitude, and the largest finite e4m3 magnitude. Their product
#: is the global scale a checkpoint's `input_scale` encodes.
E2M1_MAX = 6.0
E4M3_MAX = 448.0

#: `act_type` for SwiGlu, the only activation this entry certifies.
ACT_TYPE_SWIGLU = 0

#: The widest unchunked call a stock engine issues: trtllm's default
#: `max_num_tokens`. A caller whose own token count exceeds it must chunk.
MAX_CERTIFIED_TOKENS = 8192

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

#: One expert stack's `(codes, block scales)`, unshuffled and unswizzled.
Operand = Tuple[torch.Tensor, torch.Tensor]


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


def quantize_nvfp4(x: torch.Tensor, global_scale: float) -> torch.Tensor:
    """NVFP4 quantize-dequantize of `x` under `global_scale`.

    Per 16 consecutive columns: `sf = e4m3(g * blockmax / 6)` and
    `data = e2m1(x * g / sf)`, returning `data * sf` -- the value a downstream
    block-scaled MMA multiplies, which is `g` times the reconstruction of `x`.
    This models the FC1 epilogue, which the entry's test pins bit-exactly.
    """
    rows, cols = x.shape
    blocks = x.reshape(rows, cols // SF_VEC_SIZE, SF_VEC_SIZE)
    sf = (
        (global_scale * blocks.abs().amax(dim=-1, keepdim=True) / E2M1_MAX)
        .clamp(max=E4M3_MAX)
        .to(torch.float8_e4m3fn)
        .float()
    )
    out_scale = torch.where(sf == 0, torch.zeros_like(sf), global_scale / sf)
    return (_e2m1_rne(blocks * out_scale) * sf).reshape(rows, cols)


def dequantize_nvfp4(codes: torch.Tensor, block_scales: torch.Tensor) -> torch.Tensor:
    """One expert's `[N, K]` fp32 weight from its codes and e4m3 block scales."""
    table = torch.tensor(_E2M1_VALUES, dtype=torch.float32, device=codes.device)
    return table[codes.long()] * block_scales.float().repeat_interleave(SF_VEC_SIZE, dim=1)


#: The runner's own choice of configuration: ``run_moe`` given ``[-1, -1]`` takes the tile of
#: the rows' mean expert load and that tile's default listed configuration for the shape
#: (``FP4BlockScaleMoeRunner::run`` in ``cpp/tensorrt_llm/thop/moe/trtllmGen/fp4BlockScaleMoe.cpp``),
#: and raises when the tile has none. It is what the autotuned op runs on a cache miss.
RUNNER_DEFAULT_TACTIC = (-1, -1)

# Muse Spark Open's routed geometry under the dep8 target (attention DP + EP8 on sm_107):
# hidden 4096, intermediate 4096, 256 experts, top-8, this rank's 32 experts at offset
# 32 * rank, called with the dispatched rows (8 x the step's largest per-rank token count,
# so always a multiple of 8) and ``do_finalize=False`` (the model normalizes each expert row
# before the combine).
_MUSE_DEP8 = dict(
    hidden=4096,
    intermediate=4096,
    num_experts=256,
    top_k=8,
    local_num_experts=32,
    do_finalize=False,
    use_dp=True,
    tune_max_num_tokens=8192,
    geometry="muse_dep8",
)
# (tuning bucket, dispatched rows = 8 x bucket, the tactic the dep8 target names for it).
_MUSE_DEP8_BUCKETS = (
    (1, 8, (8, 284)),
    (32, 256, (32, 236)),
    (256, 2048, (128, 20)),
    (1024, 8192, (128, 11)),
    (4096, 32768, (256, 7)),
    (8192, 65536, (256, 5)),
)

#: The Muse dep8 attention-DP rows where the runner's list leaves out the pair the dep8 target
#: names. Under attention DP the call's tuning bucket ``b`` covers the dispatched row counts
#: ``8b .. 16b - 8`` (multiples of 8), and the stock autotuner profiles ``b`` at ``b`` rows, so
#: its cached pair -- the one the dep8 target names -- is a pair the runner lists at ``b`` rows.
#: At the call's own row count the runner lists only the tiles its tile-selection heuristic
#: offers there (``computeSelectedTileN`` in ``cpp/tensorrt_llm/kernels/moe/trtllmGen/runner.h``:
#: the next power of two of the rows' mean expert load, the two tiles above it and the one
#: below), a speed filter rather than a validity check. For these four buckets the named pair's
#: tile drops out of that offer at the upper rows of the bucket. Rows:
#: ``(tuning bucket, pair, first and last dispatched row count the runner does not list it at)``;
#: the span is every multiple of 8 between the two, and the cells certify both ends.
MUSE_DEP8_DP_UNLISTED = (
    (8, (8, 317), 72, 120),
    (16, (8, 145), 128, 248),
    (32, (32, 236), 264, 504),
    (64, (16, 136), 512, 1016),
)


def muse_dep8_dp_admits(
    tactic: Sequence[int],
    rows: int,
    *,
    hidden: int,
    num_experts: int,
    top_k: int,
    intermediate_size: int,
    local_expert_offset: int,
    local_num_experts: int,
    do_finalize: bool,
    act_type: int,
    use_dp: bool,
    pre_routed: bool,
) -> bool:
    """Whether a named pair the runner does not list for ``rows`` is inside the entry's certified
    Muse dep8 attention-DP domain: the dep8 call's geometry (pre-routed, under attention DP,
    unfinalized SwiGlu, hidden and intermediate 4096, a 32-expert window of 256 at a multiple of
    32, top-8), a dispatched row count that is a multiple of the EP size 8, and exactly the pair
    ``MUSE_DEP8_DP_UNLISTED`` names for the span the row count lies in."""
    if not (pre_routed and use_dp and not do_finalize and act_type == ACT_TYPE_SWIGLU):
        return False
    if (hidden, intermediate_size, num_experts, top_k, local_num_experts) != (
        4096,
        4096,
        256,
        8,
        32,
    ):
        return False
    if local_expert_offset % local_num_experts or not 0 <= local_expert_offset < num_experts:
        return False
    if rows % (num_experts // local_num_experts):
        return False
    return any(
        first <= rows <= last and tuple(tactic) == pair
        for _, pair, first, last in MUSE_DEP8_DP_UNLISTED
    )


def _muse_dep8_cells() -> Tuple[Cell, ...]:
    """The sm_107 cells: every tuning bucket's named tactic at both window ends; the four
    attention-DP spans the runner does not list (``MUSE_DEP8_DP_UNLISTED``) at their first and
    last row count, at both window ends; one autotuned (tactic None) call and one call with the
    runner's own choice (``RUNNER_DEFAULT_TACTIC``)."""
    cells = tuple(
        Cell(
            why=f"muse dep8 sm107: {tokens} dispatched rows (tuning bucket {bucket}), window at "
            f"{offset}, unfinalized, named tactic {list(tactic)}",
            spec=dict(tokens=tokens, local_expert_offset=offset, tactic=tactic, **_MUSE_DEP8),
        )
        for bucket, tokens, tactic in _MUSE_DEP8_BUCKETS
        for offset in (0, 224)
    )
    unlisted = tuple(
        Cell(
            why=f"muse dep8 sm107: {tokens} dispatched rows (tuning bucket {bucket}), window at "
            f"{offset}, unfinalized, named tactic {list(tactic)}, which the runner does not list "
            "at this row count (the attention-DP span of MUSE_DEP8_DP_UNLISTED)",
            spec=dict(tokens=tokens, local_expert_offset=offset, tactic=tactic, **_MUSE_DEP8),
        )
        for bucket, tactic, first, last in MUSE_DEP8_DP_UNLISTED
        for tokens in (first, last)
        for offset in (0, 224)
    )
    return (
        cells
        + unlisted
        + (
            Cell(
                why="muse dep8 sm107: 256 dispatched rows, window at 0, unfinalized, tactic left to "
                "the autotuner (tactic=None is the call the entry made before the argument existed)",
                spec=dict(tokens=256, local_expert_offset=0, tactic=None, **_MUSE_DEP8),
            ),
            Cell(
                why="muse dep8 sm107: 512 dispatched rows, window at 224, unfinalized, the runner's own "
                "choice [-1, -1] (what the autotuner returns for a bucket it has no entry for)",
                spec=dict(
                    tokens=512, local_expert_offset=224, tactic=RUNNER_DEFAULT_TACTIC, **_MUSE_DEP8
                ),
            ),
        )
    )


class Fp4BlockScaleMoeRunner(OpWrapper):
    """One NVFP4-weight MoE layer over NVFP4 (e2m1 + e4m3 block-scale)
    activations, entered pre-routed.

    The caller owns top-k: `topk_ids` carries global expert ids and
    `topk_weights` the combine weights, neither renormalized here. This rank
    answers for `[local_expert_offset, local_expert_offset + local_num_experts)`
    and contributes zero for every other id, so an expert-parallel split is N
    calls whose outputs sum -- which is what the deepseek dep4 target does;
    qwen4_exp makes one call over its whole expert stack.

    With `do_finalize=True` the result is a one-element list holding the
    combined `[T, H]` bf16 rows, or an empty tensor when `output` was given.
    With `do_finalize=False` it is three tensors: per-slot expert rows, an
    unwritten scale buffer, and the expanded-index -> permuted-row map.
    """

    ARCHS = frozenset({Arch.SM_103, Arch.SM_107})

    # DeepSeek-R1-0528's routed geometry. The dep4 target gathers four ranks'
    # tokens before the expert call and issues one call per 64-wide window, so
    # the window cells are the shape it runs and the full stack is the
    # single-rank one.
    _R1 = dict(hidden=7168, intermediate=2048, num_experts=256, top_k=8)

    # qwen4_exp's (Qwen3.8-Flash-Next) routed geometry: many small experts, a
    # top_k past 8, an intermediate width of 640, all 512 experts local. Its
    # router renormalizes the top-10 softmax weights to sum to 1 before the
    # call (`routing="renormalized"`, a test axis rather than an op argument;
    # the R1 cells draw uniform [0, 1) weights). Nothing is padded:
    # H % 256, 2I % 128, H/16 % 4 and I/16 % 4 are all zero.
    _QWEN4_EXP = dict(
        hidden=2560,
        intermediate=640,
        num_experts=512,
        top_k=10,
        local_expert_offset=0,
        local_num_experts=512,
        routing="renormalized",
    )

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="dep4's own call: the 64-wide expert window at offset 0, R1 geometry",
            spec=dict(tokens=64, local_expert_offset=0, local_num_experts=64, **_R1),
        ),
        Cell(
            why="a window at a non-zero offset -- the ids this rank must answer for move with it",
            spec=dict(tokens=64, local_expert_offset=192, local_num_experts=64, **_R1),
        ),
        Cell(
            why="the single-rank shape: all 256 experts local, and one token, the decode row count",
            spec=dict(tokens=1, local_expert_offset=0, local_num_experts=256, **_R1),
        ),
        Cell(
            why="qwen4_exp decode: one token over 512 experts, top-10 renormalized, H 2560 / I 640",
            spec=dict(tokens=1, **_QWEN4_EXP),
        ),
        Cell(
            why="qwen4_exp at 4 rows: the last count the pre-routed path's static-block "
            "permutation kernel takes",
            spec=dict(tokens=4, **_QWEN4_EXP),
        ),
        Cell(
            why="qwen4_exp at 5 rows: the first count on the single-cluster permutation "
            "kernel (the dynamic-block one stops at 256 experts)",
            spec=dict(tokens=5, **_QWEN4_EXP),
        ),
        Cell(
            why="qwen4_exp prefill: 8192 rows, the single-cluster kernel's cap and the top "
            "of the certified column",
            spec=dict(tokens=8192, **_QWEN4_EXP),
        ),
    ) + _muse_dep8_cells()

    note = """
    Certified pre-routed only: `routing_logits` is `None` at every cell, so the
    kernel's own routing is not exercised and `routing_method_type`, `n_group`,
    `topk_group` and `routed_scaling_factor` are inert -- they are passed
    because the signature takes them, not because they do anything here.

    That holds at 512 experts / top-10 too, where it would matter if it were
    read: which `(num_experts, top_k)` pairs the routing kernels are compiled
    for is a per-policy tier list, and a pair with no tier is a logged error,
    not a raise. The pre-routed path substitutes its own preprocess/postprocess
    pair before dispatch, and `routing_method_type` 0, 2, 4, 5, 6 were measured
    bitwise identical to 1 there. It picks its permutation kernel by row count
    instead: a static-block kernel up to 4 rows, a dynamic-block one up to 16
    rows only at <= 256 experts, a single-cluster one up to 8192 rows.

    `tactic` names the kernel configuration instead of asking the autotuner:
    `None` is the autotuned custom op, unchanged; a `[tile, config]` pair calls the
    same C++ runner (`FP4BlockScaleMoERunner.run_moe`) with exactly that pair, which
    is what the custom op does when the autotuner's cache holds it. The C++ runner
    launches whatever pair it is given; `is_valid` admits three kinds: the runner's
    own choice `[-1, -1]` (`RUNNER_DEFAULT_TACTIC`), a pair the runner lists for the
    call's row count, and -- the one certified exception -- the Muse dep8 pairs of
    `MUSE_DEP8_DP_UNLISTED` on their attention-DP spans (`muse_dep8_dp_admits`). The
    exception exists because the runner's list at a row count is its tile-selection
    heuristic's offer, while the autotuner profiles an attention-DP bucket b at b rows
    and serves its pick at every dispatched row count of the bucket (8b .. 16b - 8);
    the cells put each excepted pair at both ends of its span, and the entry's test
    also measures each one bitwise equal to the runner's own choice at sampled row
    counts of its span.
    The sm_107 cells are the Muse dep8 geometry over the dispatched-row column
    8..65,536 (8 x the tuning bucket under attention DP, multiples of 8),
    unfinalized, with the tactics that target names; the 65,536-row cell is above
    the 8192 of a stock single-rank call because the dispatched rows of eight ranks
    arrive in one call.

    `act_type` 0 (SwiGlu) only. `gemm1_bias`, `gemm1_alpha`, `gemm1_beta`,
    `gemm1_clamp_limit` and `gemm2_bias` are `None`. `hidden_states_scale` is
    the linear (unswizzled) e4m3 block-scale layout, one scale per 16 elements
    of each row.

    At 512 experts only the whole stack is certified: no expert-parallel window
    of it, `do_finalize=False` or a caller-supplied `output` was measured there.

    `tune_max_num_tokens` is an autotuner bucket hint and was measured inert;
    it is not a token count. `T` is `hidden_states.shape[0]`, and 8192 is the
    top of the certified column. A warm autotuner cache was measured bitwise
    inert against a cold one at the R1 stack, its windows and the 512-expert
    stack; `local_num_experts` separates the tuner's cache entries, so each
    layout warms its own.

    The caller owns the weight layout entirely: FC1 and FC2 weights are
    pre-shuffled and their scales additionally 128x4 swizzled. Nothing here
    checks that, and getting it wrong is 300-3400 bf16 ulp with no error -- the
    entry's test builds the layout twice, once in torch and once through the
    trtllm preprocessing ops, and compares them before either reaches the op.
    """

    def __call__(
        self,
        routing_logits: Optional[torch.Tensor],
        routing_bias: Optional[torch.Tensor],
        hidden_states: torch.Tensor,
        hidden_states_scale: torch.Tensor,
        gemm1_weights: torch.Tensor,
        gemm1_weights_scale: torch.Tensor,
        gemm1_bias: Optional[torch.Tensor],
        gemm1_alpha: Optional[torch.Tensor],
        gemm1_beta: Optional[torch.Tensor],
        gemm1_clamp_limit: Optional[torch.Tensor],
        gemm2_weights: torch.Tensor,
        gemm2_weights_scale: torch.Tensor,
        gemm2_bias: Optional[torch.Tensor],
        output1_scale_scalar: torch.Tensor,
        output1_scale_gate_scalar: torch.Tensor,
        output2_scale_scalar: torch.Tensor,
        num_experts: int,
        top_k: int,
        n_group: Optional[int],
        topk_group: Optional[int],
        intermediate_size: int,
        local_expert_offset: int,
        local_num_experts: int,
        routed_scaling_factor: Optional[float],
        routing_method_type: int,
        do_finalize: bool,
        act_type: int = 0,
        topk_weights: Optional[torch.Tensor] = None,
        topk_ids: Optional[torch.Tensor] = None,
        output: Optional[torch.Tensor] = None,
        tune_max_num_tokens: int = 8192,
        use_dp: bool = False,
        tactic: Optional[Sequence[int]] = None,
    ) -> list[torch.Tensor]:
        if tactic is not None:
            from tensorrt_llm._torch.custom_ops.trtllm_gen_custom_ops import FP4BlockScaleMoERunner

            runner = FP4BlockScaleMoERunner(
                num_experts,
                top_k,
                n_group,
                topk_group,
                intermediate_size,
                local_expert_offset,
                local_num_experts,
                routed_scaling_factor,
                routing_method_type,
                do_finalize,
                act_type,
                tune_max_num_tokens=tune_max_num_tokens,
                use_dp=use_dp,
            )
            result = runner(
                [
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
                    output1_scale_scalar,
                    output1_scale_gate_scalar,
                    output2_scale_scalar,
                    topk_weights,
                    topk_ids,
                ],
                tactic=list(tactic),
                output=output,
            )
            # The custom op's return convention: a caller-supplied output of a finalized
            # call is returned through `output`, not aliased in the result.
            if output is not None and do_finalize:
                return [torch.empty(0, device=output.device, dtype=output.dtype)]
            return result
        return torch.ops.trtllm.fp4_block_scale_moe_runner(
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
            output1_scale_scalar,
            output1_scale_gate_scalar,
            output2_scale_scalar,
            num_experts,
            top_k,
            n_group,
            topk_group,
            intermediate_size,
            local_expert_offset,
            local_num_experts,
            routed_scaling_factor,
            routing_method_type,
            do_finalize,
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
        fc2_global_scale: float,
        local_expert_offset: int = 0,
        local_num_experts: Optional[int] = None,
    ) -> torch.Tensor:
        """The layer, in plain torch over dequantized weights, fp32 throughout.

        The documented exception to mirroring: `__call__` takes the *prepared*
        operands -- packed e2m1 codes, shuffled rows, swizzled scales -- and a
        reference given those would be re-deriving the layout rather than the
        computation. So this takes the per-expert `(codes, scales)` pairs the
        layout was built from, which is where a target's checkpoint starts too,
        plus the routing this call was entered with.

        `up`, `gate` and `down` are each `(codes[E, M, K/2], scales[E, M, K/16])`
        in their unshuffled, unswizzled form. `topk_ids` carries *global* ids;
        this rank contributes only for the ids its window owns, and every other
        slot contributes zero -- which is what makes an expert-parallel split
        summable.

        The FC1 activation is requantized to NVFP4 under `fc2_global_scale`
        before FC2, because the kernel does: the FC1 epilogue emits `g2 * act`
        as NVFP4 and FC2's alpha divides it back out. Skipping that step is a
        reference that disagrees with a correct kernel by ~23 ulp RMS, so it is
        not an optional refinement.
        """
        num_tokens, hidden = hidden_states.shape
        up_c, up_s = up
        gt_c, gt_s = gate
        dn_c, dn_s = down
        local_num_experts = up_c.shape[0] if local_num_experts is None else local_num_experts
        out = torch.zeros(num_tokens, hidden, dtype=torch.float32, device=hidden_states.device)
        for local_e in range(local_num_experts):
            tok, slot = (topk_ids == local_expert_offset + local_e).nonzero(as_tuple=True)
            if tok.numel() == 0:
                continue
            xe = hidden_states[tok]
            u = xe @ dequantize_nvfp4(up_c[local_e], up_s[local_e]).t()
            g = xe @ dequantize_nvfp4(gt_c[local_e], gt_s[local_e]).t()
            act = u * g * torch.sigmoid(g)
            act = quantize_nvfp4(act, fc2_global_scale) / fc2_global_scale
            y = act @ dequantize_nvfp4(dn_c[local_e], dn_s[local_e]).t()
            out.index_add_(0, tok, y * topk_weights[tok, slot].float().unsqueeze(1))
        return out

    def is_valid(
        self,
        routing_logits: Optional[torch.Tensor],
        routing_bias: Optional[torch.Tensor],
        hidden_states: torch.Tensor,
        hidden_states_scale: torch.Tensor,
        gemm1_weights: torch.Tensor,
        gemm1_weights_scale: torch.Tensor,
        gemm1_bias: Optional[torch.Tensor],
        gemm1_alpha: Optional[torch.Tensor],
        gemm1_beta: Optional[torch.Tensor],
        gemm1_clamp_limit: Optional[torch.Tensor],
        gemm2_weights: torch.Tensor,
        gemm2_weights_scale: torch.Tensor,
        gemm2_bias: Optional[torch.Tensor],
        output1_scale_scalar: torch.Tensor,
        output1_scale_gate_scalar: torch.Tensor,
        output2_scale_scalar: torch.Tensor,
        num_experts: int,
        top_k: int,
        n_group: Optional[int],
        topk_group: Optional[int],
        intermediate_size: int,
        local_expert_offset: int,
        local_num_experts: int,
        routed_scaling_factor: Optional[float],
        routing_method_type: int,
        do_finalize: bool,
        act_type: int = 0,
        topk_weights: Optional[torch.Tensor] = None,
        topk_ids: Optional[torch.Tensor] = None,
        output: Optional[torch.Tensor] = None,
        tune_max_num_tokens: int = 8192,
        use_dp: bool = False,
        tactic: Optional[Sequence[int]] = None,
    ) -> None:
        """The ways this op takes an input and answers it wrongly.

        Everything else a caller can get wrong here the op rejects loudly: a
        mismatched `intermediate_size`, a `top_k` outside `(0, num_experts)`, a
        hidden width that disagrees between the two weight operands. Those are
        not restated -- swapping their errors for ours would only make them
        worse.
        """
        # The kernel takes raw data pointers and assumes a dense row-major
        # layout for every tensor. A strided view is accepted without complaint
        # and silently reads -- or writes -- the wrong elements. Observed on
        # this machine for hidden_states, topk_weights and the weight operands.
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
            ("output1_scale_scalar", output1_scale_scalar),
            ("output1_scale_gate_scalar", output1_scale_gate_scalar),
            ("output2_scale_scalar", output2_scale_scalar),
            ("topk_weights", topk_weights),
            ("topk_ids", topk_ids),
            ("output", output),
        ):
            if tensor is not None:
                assert tensor.is_contiguous(), (
                    f"{name} must be contiguous; a strided view is read as if dense "
                    "and silently produces wrong results"
                )

        # With the block-scale layout this entry contracts -- row shuffle plus
        # 128x4 scale swizzle -- a hidden size that is only a multiple of 128
        # makes the kernel read the FC1 weight scales for the wrong blocks.
        # Measured wrong at hidden 384 / 640 / 896: no error, 300-3400 bf16 ulp.
        assert gemm1_weights.shape[-1] * 2 % 256 == 0, (
            "hidden size (gemm1_weights.shape[-1] * 2) must be a multiple of 256; "
            "the prepared block-scale layout is silently misread otherwise"
        )

        # A named tactic must be the runner's own choice, a pair the runner lists for the
        # call's row count, or a pair of the certified Muse dep8 attention-DP domain
        # (`muse_dep8_dp_admits`). Nothing on the way to the kernel refuses any other pair,
        # and nothing measured says another one computes the layer.
        if tactic is not None and tuple(tactic) != RUNNER_DEFAULT_TACTIC:
            from tensorrt_llm._torch.custom_ops.trtllm_gen_custom_ops import FP4BlockScaleMoERunner

            runner = FP4BlockScaleMoERunner(
                num_experts,
                top_k,
                n_group,
                topk_group,
                intermediate_size,
                local_expert_offset,
                local_num_experts,
                routed_scaling_factor,
                routing_method_type,
                do_finalize,
                act_type,
                tune_max_num_tokens=tune_max_num_tokens,
                use_dp=use_dp,
            )
            valid = runner.get_valid_tactics(
                [None, None, hidden_states, hidden_states_scale] + [None] * 14, None
            )
            assert list(tactic) in [list(t) for t in valid] or muse_dep8_dp_admits(
                tactic,
                hidden_states.shape[0],
                hidden=hidden_states.shape[1] * 2,
                num_experts=num_experts,
                top_k=top_k,
                intermediate_size=intermediate_size,
                local_expert_offset=local_expert_offset,
                local_num_experts=local_num_experts,
                do_finalize=do_finalize,
                act_type=act_type,
                use_dp=use_dp,
                pre_routed=routing_logits is None and topk_ids is not None,
            ), (
                f"tactic {list(tactic)} is not a valid configuration of the runner for "
                f"{hidden_states.shape[0]} rows, and not a pair of the certified Muse dep8 "
                "attention-DP domain"
            )


fp4_block_scale_moe_runner = Fp4BlockScaleMoeRunner()
