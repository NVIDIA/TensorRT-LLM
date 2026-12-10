# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V3-style FP8 128x128 block-scale LatentMoE layer for Hy4-Flash: optional ungrouped
sigmoid + correction-bias top-16 routing (scaling 3.998), grouped FC1 GEMM (`[up; gate]` =
`[w3; w1]`), FP8 1x128 requantization, clamped SwiGLU (`limit=10.0`), FP8 1x128 requantization,
grouped FC2 GEMM, and routing-weighted BF16 combine in one trtllm-gen call.

Adapted from `models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/ops/moe/fp8_block_scale_moe_runner.py`
and `models/qwen4_exp/ops/moe/fp8_block_scale_moe_runner.py`, wrapping the custom op
`torch.ops.trtllm.fp8_block_scale_moe_runner` (`trtllm::fp8_block_scale_moe_runner` in
`tensorrt_llm/_torch/custom_ops/trtllm_gen_custom_ops.py` over the compiled-in C++ class
`torch.classes.trtllm.FP8BlockScaleMoERunner` in
`cpp/tensorrt_llm/thop/moe/trtllmGen/fp8BlockScaleMoe.cpp`).

Certified for Hy4-Flash LatentMoE (`num_experts=512`, `top_k=16`, `hidden_size=1536`,
`intermediate_size in {384, 1536}`, `local_num_experts in {64, 128, 256, 512}`,
`gemm1_clamp_limit=10.0`, `routed_scaling_factor=3.998`, `routing_method_type=2`) across both
in-kernel ungrouped DeepSeek-V3 routing (`tp4`, `tep4`, `tep2`, `tep8`) and pre-routed
`topk_ids`/`topk_weights` (`dep4` gathered and `tp4`).
"""

from __future__ import annotations

from typing import Optional

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul

#: Block edge on every scale axis: 1x128 activations, 128x128 weights.
BLOCK = 128

#: Largest finite float8_e4m3fn magnitude.
E4M3_MAX = 448.0

#: The activation kernel's floor on a block amax (`kDsActAmaxEpsilon` in
#: `cpp/tensorrt_llm/kernels/moe/trtllmGen/DevKernel.cu`). Only an all-zero block reaches it.
ACT_AMAX_FLOOR = 1.0e-10

#: `routing_method_type` values (`RoutingMethodType` in
#: `cpp/tensorrt_llm/kernels/moe/trtllmGen/runner.h`).
ROUTING_DEFAULT = 0
ROUTING_RENORMALIZE = 1
ROUTING_DEEPSEEK_V3 = 2
ROUTING_LLAMA4 = 3
ROUTING_RENORMALIZE_NAIVE = 4
ROUTING_MINIMAX2 = 5

#: The routing methods that read `routing_bias`; every other one ignores it.
_BIAS_READING_ROUTING = frozenset({ROUTING_DEEPSEEK_V3, ROUTING_MINIMAX2})


def dequantize_block_weight(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """One expert's `[R, C]` fp32 weight from e4m3 codes and `[R/128, C/128]` fp32 scales."""
    r, c = codes.shape
    blocks = codes.float().reshape(r // BLOCK, BLOCK, c // BLOCK, BLOCK)
    return (blocks * scales.float().reshape(r // BLOCK, 1, c // BLOCK, 1)).reshape(r, c)


def requantize_1x128(x: torch.Tensor) -> torch.Tensor:
    """The 1x128 e4m3 round trip the kernel applies to FC1 output and to the SwiGLU activation.

    Per row and per 128 consecutive columns: `scale = max(amax, 1e-10) / 448`, then
    round-to-nearest-even into e4m3 saturating at +-448 (plain FP32 scale, not UE8M0).
    """
    shape = x.shape
    blocks = x.reshape(*shape[:-1], shape[-1] // BLOCK, BLOCK)
    amax = blocks.abs().amax(dim=-1, keepdim=True).clamp(min=ACT_AMAX_FLOOR)
    # Tensor-by-tensor divisions: torch divides by a Python scalar as a multiply by its
    # rounded reciprocal, which can sit 1 ulp off the true quotient.
    scale = amax / torch.full_like(amax, E4M3_MAX)
    codes = (blocks / scale).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
    return (codes.float() * scale).reshape(shape)


def route_deepseek_v3(
    routing_logits: torch.Tensor,
    routing_bias: torch.Tensor,
    top_k: int,
    routed_scaling_factor: Optional[float],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Ungrouped DeepSeek-V3 routing as the kernel evaluates it: `(ids [T, k] int64,
    weights [T, k] bf16)`.

    Computes `s = sigmoid(logit)` in its tanh form (`0.5 * tanh(0.5 * x) + 0.5`) in fp32,
    selects `top_k` experts by `s + bias`, recovers each chosen expert's unbiased score as
    `(s + bias) - bias`, normalizes by the sum of chosen scores, multiplies by
    `routed_scaling_factor` (1.0 when None), and rounds to bf16 (the dtype `moe_finalize`
    consumes). Ties go to the lower expert index here; the kernel's tie rule is not certified.
    """
    score = 0.5 * torch.tanh(0.5 * routing_logits.float()) + 0.5
    bias = routing_bias.float()
    choice = score + bias
    ids = torch.sort(choice, dim=-1, descending=True, stable=True).indices[:, :top_k]
    picked = choice.gather(1, ids) - bias[ids]
    scale = 1.0 if routed_scaling_factor is None else routed_scaling_factor
    weights = picked * scale / picked.sum(dim=-1, keepdim=True)
    return ids, weights.to(torch.bfloat16)


def _cell_spec(
    *,
    tokens: int,
    inter: int,
    local: int,
    offset: int = 0,
    mode: str = "logits",
    capture: bool = False,
) -> dict:
    """Build one Hy4-Flash LatentMoE cell spec."""
    return dict(
        tokens=tokens,
        hidden=1536,
        inter=inter,
        num_experts=512,
        top_k=16,
        n_group=1,
        topk_group=1,
        routed_scaling_factor=3.998,
        gemm1_clamp_limit=10.0,
        local_expert_offset=offset,
        local_num_experts=local,
        mode=mode,
        capture=capture,
    )


class Fp8BlockScaleMoeRunner(OpWrapper):
    """FP8 128x128 block-scale LatentMoE layer over e4m3 activations (routed in-kernel or
    pre-routed via `topk_ids`/`topk_weights`).

    Routing: when `topk_ids` is None (`routing_method_type == ROUTING_DEEPSEEK_V3`,
    `n_group <= 1`), computes `s = sigmoid(routing_logits)`, picks `top_k` experts by
    `s + routing_bias`, and sets combine weights `s_e * routed_scaling_factor / sum(s_chosen)`
    rounded to bf16 (see `route_deepseek_v3`). When `topk_ids` and `topk_weights` are provided
    (`routing_logits=None`, `routing_bias=None`), those are used directly with no renormalization.

    Expert computation per token `t` and slot `j`, with `A[t]` the fp32 activations
    (`hidden_states[t, k] * hidden_states_scale[k // 128, t]`) and `W_*` the dequantized
    128x128-block weights of local expert `e = id[t, j] - local_expert_offset` (slots outside
    `[0, local_num_experts)` contribute zero):

        up, gate = requant(A[t] @ W1[e].T).split(I)          # FC1 rows are [up ; gate] = [w3 ; w1]
        gate, up = min(gate, L), clamp(up, -L, L)            # L = gemm1_clamp_limit (10.0)
        y        = bf16(requant(silu(gate) * up) @ W2[e].T)
        out[t]  += w[t, j] * y

    accumulated in fp32 and stored bf16, `requant` being `requantize_1x128`. FC1 rows are
    `[up ; gate]` (`[w3 ; w1]`), the opposite of the checkpoint's on-disk `[gate ; up]`
    `experts.gate_up_proj` tensor (the weight loader swaps the two `I`-row halves and their
    `I/128`-row scale halves at load time).

    `hidden_states_scale` is `[H/128, T]` -- K-block-major, exactly what `fp8_quantize_1x128`
    returns on `sm_103`. Pass it unchanged: at `T == H/128 == 12`, a transposed token-major
    scale tensor has identical shape `(12, 12)` and passes every check while answering wrongly.

    Fusion boundary: optional in-kernel routing, token permutation, grouped FC1 GEMM with
    on-the-fly 128x128 weight dequantization and 1x128 e4m3 output requantization, clamped
    SwiGLU with 1x128 e4m3 requantization, grouped FC2 GEMM, and weighted BF16 combine are
    inside. Latent down/up projections (`pre_expert_proj`/`post_expert_proj`), router GEMM,
    input quantization (`fp8_quantize_1x128`), shared expert, and TP/EP/ADP collectives are
    the caller's.

    Returns a fresh `[T, H]` bf16 tensor, or an empty `[0]` bf16 tensor when `output` is given
    (the result is written in-place into `output`).
    """

    ARCHS: frozenset[Arch] = frozenset({Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        # ── tp4: E_local=512, offset=0, I=384, in-kernel DeepSeek-V3 routing ──
        Cell(
            why="tp4 (E=512, I=384) decode 1 token (coop routing kernel), captured",
            spec=_cell_spec(tokens=1, inter=384, local=512, offset=0, mode="logits", capture=True),
        ),
        Cell(
            why="tp4 (E=512, I=384) dflash 1-req 6 tokens (small-token routing), captured",
            spec=_cell_spec(tokens=6, inter=384, local=512, offset=0, mode="logits", capture=True),
        ),
        Cell(
            why="tp4 (E=512, I=384) 12 tokens == H/128 (square scales, cluster routing)",
            spec=_cell_spec(tokens=12, inter=384, local=512, offset=0, mode="logits"),
        ),
        Cell(
            why="tp4 (E=512, I=384) max captured decode 64 tokens (cluster routing), captured",
            spec=_cell_spec(tokens=64, inter=384, local=512, offset=0, mode="logits", capture=True),
        ),
        Cell(
            why="tp4 (E=512, I=384) dflash max verify 384 tokens (multi-kernel), captured",
            spec=_cell_spec(
                tokens=384, inter=384, local=512, offset=0, mode="logits", capture=True
            ),
        ),
        Cell(
            why="tp4 (E=512, I=384) max_seq_len prefill 5120 tokens",
            spec=_cell_spec(tokens=5120, inter=384, local=512, offset=0, mode="logits"),
        ),
        Cell(
            why="tp4 (E=512, I=384) envelope max_num_tokens prefill 8192 tokens",
            spec=_cell_spec(tokens=8192, inter=384, local=512, offset=0, mode="logits"),
        ),
        Cell(
            why="tp4 (E=512, I=384) pre-routed decode 64 tokens, captured",
            spec=_cell_spec(
                tokens=64, inter=384, local=512, offset=0, mode="pre_routed", capture=True
            ),
        ),
        # ── tep4: E_local=128, I=1536, windows 0/128/256/384, in-kernel routing ──
        Cell(
            why="tep4 (E=128@0, I=1536) decode 1 token, captured",
            spec=_cell_spec(tokens=1, inter=1536, local=128, offset=0, mode="logits", capture=True),
        ),
        Cell(
            why="tep4 (E=128@128, I=1536) dflash 1-req 6 tokens, captured",
            spec=_cell_spec(
                tokens=6, inter=1536, local=128, offset=128, mode="logits", capture=True
            ),
        ),
        Cell(
            why="tep4 (E=128@256, I=1536) 12 tokens == H/128 (square scales)",
            spec=_cell_spec(tokens=12, inter=1536, local=128, offset=256, mode="logits"),
        ),
        Cell(
            why="tep4 (E=128@384, I=1536) max captured decode 64 tokens, captured",
            spec=_cell_spec(
                tokens=64, inter=1536, local=128, offset=384, mode="logits", capture=True
            ),
        ),
        Cell(
            why="tep4 (E=128@128, I=1536) dflash max verify 384 tokens, captured",
            spec=_cell_spec(
                tokens=384, inter=1536, local=128, offset=128, mode="logits", capture=True
            ),
        ),
        Cell(
            why="tep4 (E=128@256, I=1536) chunked prefill 512 tokens",
            spec=_cell_spec(tokens=512, inter=1536, local=128, offset=256, mode="logits"),
        ),
        Cell(
            why="tep4 (E=128@384, I=1536) envelope max_num_tokens prefill 8192 tokens",
            spec=_cell_spec(tokens=8192, inter=1536, local=128, offset=384, mode="logits"),
        ),
        # ── tep2 (disagg context): E_local=256, I=1536, windows 0/256, in-kernel routing ──
        Cell(
            why="tep2 (E=256@0, I=1536) decode 1 token, captured",
            spec=_cell_spec(tokens=1, inter=1536, local=256, offset=0, mode="logits", capture=True),
        ),
        Cell(
            why="tep2 (E=256@256, I=1536) max captured decode 64 tokens, captured",
            spec=_cell_spec(
                tokens=64, inter=1536, local=256, offset=256, mode="logits", capture=True
            ),
        ),
        Cell(
            why="tep2 (E=256@0, I=1536) dflash verify 384 tokens",
            spec=_cell_spec(tokens=384, inter=1536, local=256, offset=0, mode="logits"),
        ),
        Cell(
            why="tep2 (E=256@256, I=1536) envelope max_num_tokens prefill 8192 tokens",
            spec=_cell_spec(tokens=8192, inter=1536, local=256, offset=256, mode="logits"),
        ),
        # ── tep8: E_local=64, I=1536, windows 0/192/320/448, in-kernel routing ──
        Cell(
            why="tep8 (E=64@0, I=1536) decode 1 token, captured",
            spec=_cell_spec(tokens=1, inter=1536, local=64, offset=0, mode="logits", capture=True),
        ),
        Cell(
            why="tep8 (E=64@192, I=1536) max captured decode 64 tokens, captured",
            spec=_cell_spec(
                tokens=64, inter=1536, local=64, offset=192, mode="logits", capture=True
            ),
        ),
        Cell(
            why="tep8 (E=64@320, I=1536) dflash max verify 384 tokens, captured",
            spec=_cell_spec(
                tokens=384, inter=1536, local=64, offset=320, mode="logits", capture=True
            ),
        ),
        Cell(
            why="tep8 (E=64@448, I=1536) envelope max_num_tokens prefill 8192 tokens",
            spec=_cell_spec(tokens=8192, inter=1536, local=64, offset=448, mode="logits"),
        ),
        # ── dep4 gathered: E_local=128, I=1536, pre-routed topk_ids/topk_weights ──
        Cell(
            why="dep4 gathered (E=128@0, I=1536) 4x1 decode pre-routed, captured",
            spec=_cell_spec(
                tokens=4, inter=1536, local=128, offset=0, mode="pre_routed", capture=True
            ),
        ),
        Cell(
            why="dep4 gathered (E=128@128, I=1536) 4x64 max decode pre-routed, captured",
            spec=_cell_spec(
                tokens=256, inter=1536, local=128, offset=128, mode="pre_routed", capture=True
            ),
        ),
        Cell(
            why="dep4 gathered (E=128@256, I=1536) 4x384 verify pre-routed",
            spec=_cell_spec(tokens=1536, inter=1536, local=128, offset=256, mode="pre_routed"),
        ),
        Cell(
            why="dep4 gathered (E=128@384, I=1536) 8192 prefill chunk pre-routed",
            spec=_cell_spec(tokens=8192, inter=1536, local=128, offset=384, mode="pre_routed"),
        ),
        Cell(
            why="dep4 gathered (E=128@0, I=1536) worst-case 4x8192=32768 prefill pre-routed",
            spec=_cell_spec(tokens=32768, inter=1536, local=128, offset=0, mode="pre_routed"),
        ),
    )

    note = """
    Metadata consumed: none. Two process-global caches sit behind the call: the AutoTuner's
    profiling cache and the C++ `FP8BlockScaleMoERunner` instance cache. Outside an `autotune()`
    context a cold cache runs a deterministic fallback tactic keyed by `(num_tokens,
    local_num_experts, hidden_size, intermediate_size)`; warming the AutoTuner cache produces
    the same output within the comparison band (verified bitwise equal on both whole-stack `tp4`
    and windowed `tep4` in the test). During CUDA-graph capture the tactic is resolved on the
    host and fixed in the graph, and workspaces allocate from the graph memory pool; replays
    across distinct activation and routing inputs match eager bitwise.

    Source: Python `torch.library.custom_op` (`trtllm::fp8_block_scale_moe_runner` in
    `tensorrt_llm/_torch/custom_ops/trtllm_gen_custom_ops.py`) over the compiled-in C++ class
    `torch.classes.trtllm.FP8BlockScaleMoERunner`
    (`cpp/tensorrt_llm/thop/moe/trtllmGen/fp8BlockScaleMoe.cpp`), launching precompiled
    trtllm-gen batched-GEMM cubins plus compiled-in CUDA routing (`RoutingCustomKernels.cuh`),
    separate clamped-SwiGLU activation, and finalize kernels (`DevKernel.cu`). Nothing is
    JIT-compiled.

    Routing. For ungrouped DeepSeek-V3 (`routing_method_type == 2`, `n_group <= 1`,
    `num_fused_shared_experts == 0`), `runner.cu` dispatches `routingCustom::run` with
    `SigmoidBias` preprocess and `ScaledSumNormalize` postprocess (`Tier<512, 16>`): at
    `num_experts == 512`, `T == 1` selects the cooperative block kernel, `T in 2..8` the
    small-token kernel, `T in 9..256` the single-cluster kernel, and `T > 256` the multi-kernel
    histogram + offsets path. Pre-routed calls (`topk_ids` and `topk_weights` given,
    `routing_logits=None`) enter `runPostTopKPipeline` directly without renormalizing weights.
    Supply distinct expert ids per token on the pre-routed path (repeated ids can be counted
    differently across routing kernels).

    Preconditions enforced loudly by the C++ op (`fp8BlockScaleMoe.cpp`): `hidden_states`
    `[T, H]` `float8_e4m3fn`, `hidden_states_scale` `[H/128, T]` `float32`; plain row-major
    weights (no shuffle/swizzle): `gemm1_weights` `[E_local, 2I, H]` `float8_e4m3fn` (`[up;
    gate]` = `[w3; w1]`), `gemm1_weights_scale` `[E_local, 2I/128, H/128]` `float32`,
    `gemm2_weights` `[E_local, H, I]` `float8_e4m3fn`, `gemm2_weights_scale`
    `[E_local, H/128, I/128]` `float32`; `H % 128 == 0`, `I % 128 == 0`,
    `intermediate_size == gemm1_weights.shape[1] // 2`; `num_experts > top_k`; `routing_logits`
    `[T, num_experts]` and `routing_bias` `[num_experts]` (`float32` or `bfloat16`); or
    `topk_ids` `[T, top_k]` `int32` and `topk_weights` `[T, top_k]` `bfloat16`.

    Silent on the raw op, refused by `is_valid`: any non-contiguous tensor (raw pointer read
    as dense); `act_type != 0` (the Python runner forces SwiGLU); `routing_logits` or
    `routing_bias` alongside `topk_ids` (silently ignored); `routing_bias` with a routing method
    that does not read it; DeepSeek-V3 routing from logits without `routing_bias` (null
    dereference in routing kernels); `local_expert_offset` outside `[0, num_experts)` (returns
    silent zeros at small `T` and reads out of bounds at larger `T`).

    Index boundaries: `expandedIdx = tokenIdx * top_k + k` is `int32` (overflows past
    `2^31 / 16 = 134,217,728` tokens, >4,000x above `dep4` gathered 32,768). In `DevKernel.cu`,
    `permutedIdx * innerDim` and `tokenIdx * hiddenSize` use `int64_t` offsets. At worst-case
    `dep4` gathered `T = 32768`, `max_num_padded_tokens = 32768 * 16 + 512 * 127 = 589,312`,
    giving `gemm1_output` of `589,312 * 3072 = 1.81e9` bytes (< `2^31`), fitting well inside
    int32 element indexing and workspace limits. No fp32 integer index is used (`2^24 + 1` does
    not apply).

    The upstream registered fake in `trtllm_gen_custom_ops.py` returns `[T, 2H]` (assumes
    packed fp4 hidden states): an upstream defect; eager and CUDA-graph execution are unaffected.

    Measured on GB300 (`sm_103`): across all 28 certified cells (`tp4` E=512/I=384, `tep4`
    E=128/I=1536, `tep2` E=256/I=1536, `tep8` E=64/I=1536, `dep4` gathered pre-routed
    E=128/I=1536 up to 32768 tokens), worst deviation against `reference` is 2.89 bf16 ulp
    element-wise, 0.049 bf16 ulp RMS, 0.258 bf16 ulp p99, and 0.999950 minimum row cosine
    similarity (inside the test's 16.0 / 0.75 / 4.0 / 0.9999 gate). All 15 CUDA-graph captured
    cells replay bitwise identically to eager across two distinct steps; side-stream calls and
    warm AutoTuner tactics match default/fallback bitwise; EP window sums (`4x128`, `2x256`,
    `8x64`) and TP4 intermediate split sums (`4x384`) sit within 1.95 ulp max / 0.265 ulp RMS
    of the unsharded 512-expert `I=1536` reference; end-to-end `fp8_quantize_1x128` ->
    `fp8_block_scale_moe_runner` and in-place `output=` pass bitwise.

    Not certified: `T == 0`, `T > 8192` on in-kernel routed paths or `T > 32768` on `dep4`
    gathered, `n_group > 1`, `num_fused_shared_experts > 0`, `bfloat16` logits or bias,
    routing tie-breaking, repeated or out-of-range `topk_ids`, `routing_method_type != 2` on
    logits path, `gemm1_clamp_limit != 10.0` (other than negative-control probes), `output=`
    aliasing beyond the in-place test, multi-rank collective execution, geometries other than
    Hy4-Flash (`H=1536, I in {384, 1536}, E=512, top_k=16`), and architectures other than
    `sm_103`.
    """

    def __call__(
        self,
        routing_logits: Optional[torch.Tensor],
        routing_bias: Optional[torch.Tensor],
        hidden_states: torch.Tensor,
        hidden_states_scale: torch.Tensor,
        gemm1_weights: torch.Tensor,
        gemm1_weights_scale: torch.Tensor,
        gemm2_weights: torch.Tensor,
        gemm2_weights_scale: torch.Tensor,
        num_experts: int,
        top_k: int,
        num_fused_shared_experts: Optional[int],
        n_group: Optional[int],
        topk_group: Optional[int],
        intermediate_size: int,
        local_expert_offset: int,
        local_num_experts: int,
        routed_scaling_factor: Optional[float],
        routing_method_type: int,
        topk_weights: Optional[torch.Tensor] = None,
        topk_ids: Optional[torch.Tensor] = None,
        act_type: int = 0,
        gemm1_clamp_limit: Optional[float] = None,
        output: Optional[torch.Tensor] = None,
        tune_max_num_tokens: int = 8192,
        use_dp: bool = False,
    ) -> torch.Tensor:
        return torch.ops.trtllm.fp8_block_scale_moe_runner(
            routing_logits,
            routing_bias,
            hidden_states,
            hidden_states_scale,
            gemm1_weights,
            gemm1_weights_scale,
            gemm2_weights,
            gemm2_weights_scale,
            num_experts,
            top_k,
            num_fused_shared_experts,
            n_group,
            topk_group,
            intermediate_size,
            local_expert_offset,
            local_num_experts,
            routed_scaling_factor,
            routing_method_type,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            act_type=act_type,
            gemm1_clamp_limit=gemm1_clamp_limit,
            output=output,
            tune_max_num_tokens=tune_max_num_tokens,
            use_dp=use_dp,
        )

    def reference(
        self,
        routing_logits: Optional[torch.Tensor],
        routing_bias: Optional[torch.Tensor],
        hidden_states: torch.Tensor,
        hidden_states_scale: torch.Tensor,
        gemm1_weights: torch.Tensor,
        gemm1_weights_scale: torch.Tensor,
        gemm2_weights: torch.Tensor,
        gemm2_weights_scale: torch.Tensor,
        num_experts: int,
        top_k: int,
        num_fused_shared_experts: Optional[int],
        n_group: Optional[int],
        topk_group: Optional[int],
        intermediate_size: int,
        local_expert_offset: int,
        local_num_experts: int,
        routed_scaling_factor: Optional[float],
        routing_method_type: int,
        topk_weights: Optional[torch.Tensor] = None,
        topk_ids: Optional[torch.Tensor] = None,
        act_type: int = 0,
        gemm1_clamp_limit: Optional[float] = None,
        output: Optional[torch.Tensor] = None,
        tune_max_num_tokens: int = 8192,
        use_dp: bool = False,
    ) -> torch.Tensor:
        """Plain-PyTorch FP32 reference over bit-identical operands, modeling both 1x128 e4m3
        intermediate requantizations, clamped SwiGLU (`[up; gate]`), bf16 FC2 rows, and bf16
        combine weights, with one final bf16 store.

        Routes via `route_deepseek_v3` when `topk_ids` is None, or consumes `(topk_ids,
        topk_weights)` directly when provided. Ignored: `num_experts` (implied by
        `routing_logits.shape[1]` or `topk_ids`), `topk_group`, `act_type`, `output`,
        `tune_max_num_tokens`, `use_dp`. Always returns the `[T, H]` bf16 result even when
        `output` is given.
        """
        assert not num_fused_shared_experts, "the reference does not model fused shared experts"
        if topk_ids is None:
            assert routing_logits is not None and routing_bias is not None
            assert routing_method_type == ROUTING_DEEPSEEK_V3 and (n_group or 1) <= 1, (
                "the reference routes ungrouped DeepSeek-V3 only"
            )
            ids, weights = route_deepseek_v3(
                routing_logits, routing_bias, top_k, routed_scaling_factor
            )
        else:
            assert topk_weights is not None
            ids, weights = topk_ids.long(), topk_weights.to(torch.bfloat16)
        weights = weights.float()

        num_tokens, hidden = hidden_states.shape
        nb = hidden // BLOCK
        act_in = (
            hidden_states.float().reshape(num_tokens, nb, BLOCK)
            * hidden_states_scale.float().t().reshape(num_tokens, nb, 1)
        ).reshape(num_tokens, hidden)
        out = torch.zeros(num_tokens, hidden, dtype=torch.float32, device=hidden_states.device)
        local = ids - local_expert_offset
        live = local[(local >= 0) & (local < local_num_experts)]
        inter = intermediate_size
        with true_fp32_matmul():
            for e in torch.unique(live).tolist():
                tok, slot = (local == e).nonzero(as_tuple=True)
                w1 = dequantize_block_weight(gemm1_weights[e], gemm1_weights_scale[e])
                h1 = requantize_1x128(act_in[tok] @ w1.t())
                up, gate = h1[:, :inter], h1[:, inter:]
                if gemm1_clamp_limit is not None:
                    gate = gate.clamp(max=gemm1_clamp_limit)
                    up = up.clamp(-gemm1_clamp_limit, gemm1_clamp_limit)
                act = requantize_1x128(gate / (1.0 + torch.exp(-gate)) * up)
                w2 = dequantize_block_weight(gemm2_weights[e], gemm2_weights_scale[e])
                y = (act @ w2.t()).to(torch.bfloat16).float()
                out.index_add_(0, tok, y * weights[tok, slot].unsqueeze(1))
        return out.to(torch.bfloat16)

    def is_valid(
        self,
        routing_logits: Optional[torch.Tensor],
        routing_bias: Optional[torch.Tensor],
        hidden_states: torch.Tensor,
        hidden_states_scale: torch.Tensor,
        gemm1_weights: torch.Tensor,
        gemm1_weights_scale: torch.Tensor,
        gemm2_weights: torch.Tensor,
        gemm2_weights_scale: torch.Tensor,
        num_experts: int,
        top_k: int,
        num_fused_shared_experts: Optional[int],
        n_group: Optional[int],
        topk_group: Optional[int],
        intermediate_size: int,
        local_expert_offset: int,
        local_num_experts: int,
        routed_scaling_factor: Optional[float],
        routing_method_type: int,
        topk_weights: Optional[torch.Tensor] = None,
        topk_ids: Optional[torch.Tensor] = None,
        act_type: int = 0,
        gemm1_clamp_limit: Optional[float] = None,
        output: Optional[torch.Tensor] = None,
        tune_max_num_tokens: int = 8192,
        use_dp: bool = False,
    ) -> None:
        """Inputs the raw op accepts silently and answers wrongly, or faults on.

        The transposed activation-scale buffer at `T == H/128 == 12` is one more silent
        hazard that no metadata check can distinguish.
        """
        # The kernels consume raw data pointers: a strided view is read as dense.
        for name, tensor in (
            ("routing_logits", routing_logits),
            ("routing_bias", routing_bias),
            ("hidden_states", hidden_states),
            ("hidden_states_scale", hidden_states_scale),
            ("gemm1_weights", gemm1_weights),
            ("gemm1_weights_scale", gemm1_weights_scale),
            ("gemm2_weights", gemm2_weights),
            ("gemm2_weights_scale", gemm2_weights_scale),
            ("topk_weights", topk_weights),
            ("topk_ids", topk_ids),
            ("output", output),
        ):
            if tensor is not None:
                assert tensor.is_contiguous(), (
                    f"{name} must be contiguous; a strided view is read as if dense "
                    "and silently produces wrong results"
                )
        # The Python runner overwrites the activation type with SwiGLU.
        assert act_type == 0, (
            f"act_type={act_type} is silently ignored -- this op always computes SwiGLU"
        )
        if topk_ids is not None:
            # Once topk_ids carry the routing, logits and bias are silently ignored.
            assert routing_logits is None and routing_bias is None, (
                "routing_logits and routing_bias are ignored when topk_ids/topk_weights are "
                "given (routing has already happened)"
            )
        else:
            # DeepSeek-V3 routing loads routing_bias[e] for every expert with no null check.
            if routing_method_type == ROUTING_DEEPSEEK_V3:
                assert routing_bias is not None, (
                    "DeepSeek-V3 routing from logits reads routing_bias for every expert and "
                    "faults on None; pass zeros for no correction"
                )
            # Only DeepSeek-V3 (2) and MiniMax-2 (5) routing kernels read routing_bias.
            if routing_bias is not None:
                assert routing_method_type in _BIAS_READING_ROUTING, (
                    f"routing_method_type={routing_method_type} ignores routing_bias; only "
                    "DeepSeek-V3 (2) and MiniMax-2 (5) routing read it"
                )
        # `num_experts` is the global routing space, not the local EP window.
        assert 0 <= local_expert_offset < num_experts, (
            f"local_expert_offset={local_expert_offset} is outside the routing space "
            f"[0, num_experts={num_experts}); num_experts is every routed expert "
            "(512 for Hy4-Flash), not the local window's count"
        )


fp8_block_scale_moe_runner = Fp8BlockScaleMoeRunner()
