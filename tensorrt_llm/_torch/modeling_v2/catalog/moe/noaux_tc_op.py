# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Grouped top-k expert routing by biased sigmoid score, via the trtllm op."""

from __future__ import annotations

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper


class NoauxTcOp(OpWrapper):
    """Route each token to `topk` experts by biased sigmoid score.

    Selection uses `sigmoid(router_logits) + bias`; the combine weights are
    gathered from the *unbiased* `sigmoid(router_logits)`, renormalized to sum
    to 1 and scaled by `routed_scaling_factor`. The bias steers which experts
    are chosen and never reaches the weights -- getting that backwards is the
    single easiest way to misread this op.

    Returns `(topk_weights [T, topk] in router_logits.dtype, topk_ids [T, topk]
    int32)`, both newly allocated and contiguous.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})

    # Grouped DeepSeek-R1 routing (256 experts, 8 groups, top-4 groups, top-8,
    # scale 2.5, bf16 logits) and ungrouped 512-expert routing (n_group=1,
    # topk_group=1, topk=16, scale=3.998, fp32 and bf16 logits) across decode,
    # speculative verify, chunked prefill, and full prefill token counts
    # straddling the C++ SmallBatch crossover (tokens <= 256 vs > 256).
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="decode: one token through the full 256-expert router",
            spec=dict(tokens=1, experts=256, n_group=8, topk_group=4, topk=8, scale=2.5),
        ),
        Cell(
            why="prefill chunk: the batch the target routes at once",
            spec=dict(tokens=2048, experts=256, n_group=8, topk_group=4, topk=8, scale=2.5),
        ),
        Cell(
            why="a token count that is not a multiple of any tile",
            spec=dict(tokens=37, experts=256, n_group=8, topk_group=4, topk=8, scale=2.5),
        ),
        Cell(
            why="ungrouped 512e top16 fp32: decode single token (SmallBatch)",
            spec=dict(
                tokens=1,
                experts=512,
                n_group=1,
                topk_group=1,
                topk=16,
                scale=3.998,
                logits_dtype=torch.float32,
            ),
        ),
        Cell(
            why="ungrouped 512e top16 fp32: dflash 1x6 verify block (SmallBatch)",
            spec=dict(
                tokens=6,
                experts=512,
                n_group=1,
                topk_group=1,
                topk=16,
                scale=3.998,
                logits_dtype=torch.float32,
            ),
        ),
        Cell(
            why="ungrouped 512e top16 fp32: non-tile-aligned token count (SmallBatch)",
            spec=dict(
                tokens=37,
                experts=512,
                n_group=1,
                topk_group=1,
                topk=16,
                scale=3.998,
                logits_dtype=torch.float32,
            ),
        ),
        Cell(
            why="ungrouped 512e top16 fp32: max decode batch 64 (SmallBatch)",
            spec=dict(
                tokens=64,
                experts=512,
                n_group=1,
                topk_group=1,
                topk=16,
                scale=3.998,
                logits_dtype=torch.float32,
            ),
        ),
        Cell(
            why="ungrouped 512e top16 fp32: dflash 64x6 verify batch 384 (LargeBatch)",
            spec=dict(
                tokens=384,
                experts=512,
                n_group=1,
                topk_group=1,
                topk=16,
                scale=3.998,
                logits_dtype=torch.float32,
            ),
        ),
        Cell(
            why="ungrouped 512e top16 fp32: chunked prefill 512 tokens (LargeBatch)",
            spec=dict(
                tokens=512,
                experts=512,
                n_group=1,
                topk_group=1,
                topk=16,
                scale=3.998,
                logits_dtype=torch.float32,
            ),
        ),
        Cell(
            why="ungrouped 512e top16 fp32: max_seq_len prefill 5120 tokens (LargeBatch)",
            spec=dict(
                tokens=5120,
                experts=512,
                n_group=1,
                topk_group=1,
                topk=16,
                scale=3.998,
                logits_dtype=torch.float32,
            ),
        ),
        Cell(
            why="ungrouped 512e top16 fp32: max envelope prefill 8192 tokens (LargeBatch)",
            spec=dict(
                tokens=8192,
                experts=512,
                n_group=1,
                topk_group=1,
                topk=16,
                scale=3.998,
                logits_dtype=torch.float32,
            ),
        ),
        Cell(
            why="ungrouped 512e top16 bf16: decode batch 64 (SmallBatch)",
            spec=dict(
                tokens=64,
                experts=512,
                n_group=1,
                topk_group=1,
                topk=16,
                scale=3.998,
                logits_dtype=torch.bfloat16,
            ),
        ),
        Cell(
            why="ungrouped 512e top16 bf16: max envelope prefill 8192 tokens (LargeBatch)",
            spec=dict(
                tokens=8192,
                experts=512,
                n_group=1,
                topk_group=1,
                topk=16,
                scale=3.998,
                logits_dtype=torch.bfloat16,
            ),
        ),
    )

    note = """
    Compiled-in C++ CUDA kernel (`torch.ops.trtllm.noaux_tc_op` registered via
    `TORCH_LIBRARY_FRAGMENT`/`TORCH_LIBRARY_IMPL` in
    `cpp/tensorrt_llm/thop/noAuxTcOp.cpp`, dispatching `tk::invokeNoAuxTc` ->
    `deepseek_v3_topk_kernel` in `cpp/tensorrt_llm/kernels/noAuxTcKernels.cu`).

    The kernel evaluates sigmoid as `0.5 * tanh(x/2) + 0.5`, which saturates to
    exactly 1.0 at x >= ~17 and exactly 0.0 at x <= ~-18.5. `reference` uses the
    same form; the 1/(1+exp(-x)) form disagrees in the tails.

    Ties in the selection score are broken toward the lower expert id, which
    `reference` reproduces with a stable descending sort.

    Ungrouped (`n_group == 1`) dispatches two compiled instantiations by token
    count against `TLLM_NOAUX_TC_SMALL_BATCH_MAX_TOKENS` (default 256):
    `SmallBatch=true` (<= 256 tokens, two-level parallel top-k using
    `redux.sync.max.u32` on SM100+) and `SmallBatch=false` (> 256 tokens,
    single-warp iterated `reduceTopK`). On sm_103 (152-SM GB300) at
    `experts=512, n_group=1, topk_group=1, topk=16, scale=3.998`, both paths
    launch one `deepseek_v3_topk_kernel<..., 512, false, 32, 4, SmallBatch>`
    kernel per call and agree bit-for-bit across the 256/257 boundary. Across
    all fp32 cells (`tokens in {1, 6, 37, 64, 384, 512, 5120, 8192}`), both
    `topk_ids` and `topk_weights` are bit-exact against `reference` (0/131072
    elements differ at 8192 tokens, max weight-sum error 7.153e-7 against
    3.998). Across bf16 cells at `tokens=64` and `tokens=8192`, `topk_ids` is
    bit-exact and `topk_weights` differs by at most 1 bf16 LSB (1/131072
    elements at 8192 tokens, `max_rel=7.692e-3 < eps=7.81e-3`). CUDA graph
    capture/replay at `tokens in {1, 6, 64, 384}` is bitwise equal to eager;
    `tokens=0` returns empty `(0, topk)` outputs with no kernel launch.

    Hard limits & index boundaries: `invokeNoAuxTc` checks loudly that
    `num_experts <= 1024`, `topk <= 32` for `n_group <= 1`, and
    `num_experts <= 256`, `experts_per_group <= 32`, `topk <= 8` for
    `n_group > 1` (multi-group with `experts=512` raises `RuntimeError`).
    Kernel row/element indexing uses `int64_t` (`tokenIdx * numExperts + e`,
    `tokenIdx * topk`) with `gridDim.x = num_tokens` (CUDA limit `2^31 - 1`).
    The `2^31`-element input boundary at `experts=512` sits at `tokens = 4,194,304`
    (512x the 8192-token runtime envelope, where `8192 * 512 = 4,194,304`
    elements is 0.2% of `2^31`).

    Uncertified: `logits_dtype=torch.float16`; non-fp32 `bias` dtypes (`bf16`,
    `fp16`); `experts` outside `{256, 512}` in `CELLS` (896 is covered on
    `sm_100` by `test_kimi_k3_config`); `tokens > 8192` for `experts=512`;
    non-default `TLLM_NOAUX_TC_SMALL_BATCH_MAX_TOKENS` overrides.
    """

    def __call__(
        self,
        router_logits: torch.Tensor,
        bias: torch.Tensor,
        n_group: int,
        topk_group: int,
        topk: int,
        routed_scaling_factor: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.ops.trtllm.noaux_tc_op(
            router_logits, bias, n_group, topk_group, topk, routed_scaling_factor
        )

    def reference(
        self,
        router_logits: torch.Tensor,
        bias: torch.Tensor,
        n_group: int,
        topk_group: int,
        topk: int,
        routed_scaling_factor: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Native torch, in the kernel's own arithmetic.

        Two details are the kernel's rather than the obvious choice, and both
        are load-bearing: sigmoid is the tanh form, and the renormalization is
        evaluated in fp64. An all-fp32 normalization disagrees on a third of the
        elements at `routed_scaling_factor = 2.5`; the fp64 one is bit-exact.
        """
        num_experts = router_logits.shape[-1]
        scores = 0.5 * torch.tanh(0.5 * router_logits.float()) + 0.5
        choice = scores + bias.float()
        if n_group > 1:
            grouped = choice.view(-1, n_group, num_experts // n_group)
            group_score = torch.topk(grouped, k=2, dim=-1).values.sum(-1)
            keep = torch.sort(group_score, dim=-1, descending=True, stable=True).indices[
                :, :topk_group
            ]
            mask = torch.zeros_like(group_score).scatter_(-1, keep, 1.0)
            mask = mask.unsqueeze(-1).expand_as(grouped).reshape(choice.shape)
            choice = torch.where(
                mask.bool(), choice, torch.tensor(float("-inf"), device=choice.device)
            )
        ids = torch.sort(choice, dim=-1, descending=True, stable=True).indices[:, :topk]
        weights = torch.gather(scores, 1, ids)
        total = weights.sum(-1, keepdim=True).double()
        weights = weights.double() / (total + 1e-20) * routed_scaling_factor
        return weights.to(router_logits.dtype), ids.to(torch.int32)

    def is_valid(
        self,
        router_logits: torch.Tensor,
        bias: torch.Tensor,
        n_group: int,
        topk_group: int,
        topk: int,
        routed_scaling_factor: float,
    ) -> None:
        # Three domains the op does not police. All three were observed to
        # return a plausible-looking wrong answer instead of raising: the kernel
        # addresses both tensors from data_ptr() as dense buffers and ignores
        # strides, and topk past the end of a row emits expert ids outside the
        # expert range at non-zero weight.
        assert router_logits.is_contiguous(), (
            "router_logits must be contiguous; a strided view is read as a dense "
            "[num_tokens, num_experts] buffer and silently gives wrong routing"
        )
        assert bias.is_contiguous(), (
            "bias must be contiguous; a strided view is read as a dense "
            "[num_experts] buffer and silently gives wrong routing"
        )
        assert topk <= router_logits.shape[-1], (
            f"topk ({topk}) exceeds num_experts ({router_logits.shape[-1]}); the "
            "kernel reads out of bounds and emits out-of-range expert ids"
        )


noaux_tc_op = NoauxTcOp()
