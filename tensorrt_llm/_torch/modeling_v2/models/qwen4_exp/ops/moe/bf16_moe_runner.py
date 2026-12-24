# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""BF16 MoE layer over a window of whole experts: the trtllm-gen runner's Renormalize routing
(top-k over the raw logits, softmax over those k) or the caller's top-k ids and weights, + grouped
FC1 GEMM + SwiGLU + grouped FC2 GEMM + the routing-weighted combine, in one
`torch.ops.trtllm.bf16_moe_runner` call
(`tensorrt_llm/_torch/custom_ops/trtllm_gen_custom_ops.py`; the compiled-in trtllm-gen BF16 x BF16
cubins of `cpp/tensorrt_llm/thop/moe/trtllmGen/bf16Moe.cpp`).

The runner reads its expert weights in a shuffled BlockMajorK layout. `gemm1_weights_from_checkpoint`
and `gemm2_weights_from_checkpoint` build it from the checkpoint's stacked expert tensors; they are
adapted from `BF16TRTLLMGenFusedMoEMethod` (`tensorrt_llm/_torch/moe/fused_moe/quantization.py`:
`_w3_w1_to_kernel_layout`, `_w2_to_kernel_layout`, `_block_major_k_view`) and use the same row
permutations from `tensorrt_llm/quantization/utils/fp4_utils.py`.
"""

from __future__ import annotations

import functools

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.catalog._op import Cell, OpWrapper, true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.archs import SERVED_ARCHS
from tensorrt_llm.quantization.utils.fp4_utils import (
    get_reorder_rows_for_gated_act_gemm_row_indices,
    get_shuffle_matrix_a_row_indices,
)

#: `RoutingMethodType::Renormalize`: top-k over the raw logits, softmax over the k.
ROUTING_RENORMALIZE = 1
#: `ActType_TrtllmGen.SwiGlu`: `silu(gate) * up`.
ACT_SWIGLU = 0
#: The cubins read each expert as `[K / 64, M, 64]`: 128-byte K blocks of bf16.
BLOCK_K = 64
#: The epilogue tile the row shuffle is built for (32-row shuffle blocks).
EPILOGUE_TILE_M = 128


@functools.lru_cache(maxsize=None)
def _gemm1_rows(rows: int) -> torch.Tensor:
    """Kernel row `j` of an expert's FC1 weight is `[up; gate]` row `_gemm1_rows(2I)[j]`: up and
    gate rows interleaved one by one for the fused SwiGLU epilogue, then shuffled in 32-row blocks."""
    shape_only = torch.empty(rows, 1)
    gated = get_reorder_rows_for_gated_act_gemm_row_indices(shape_only)
    return gated[get_shuffle_matrix_a_row_indices(shape_only, epilogue_tile_m=EPILOGUE_TILE_M)]


@functools.lru_cache(maxsize=None)
def _gemm2_rows(rows: int) -> torch.Tensor:
    """Kernel row `j` of an expert's FC2 weight is checkpoint row `_gemm2_rows(H)[j]`."""
    return get_shuffle_matrix_a_row_indices(torch.empty(rows, 1), epilogue_tile_m=EPILOGUE_TILE_M)


def _block_major_k(weights: torch.Tensor) -> torch.Tensor:
    """`[E, M, K]` -> `[E, K / 64, M, 64]`, contiguous."""
    experts, m, k = weights.shape
    return weights.view(experts, m, k // BLOCK_K, BLOCK_K).permute(0, 2, 1, 3).contiguous()


def _from_block_major_k(weights: torch.Tensor) -> torch.Tensor:
    """`[E, K / 64, M, 64]` -> `[E, M, K]`."""
    experts, k_blocks, m, block = weights.shape
    return weights.permute(0, 2, 1, 3).reshape(experts, m, k_blocks * block)


def gemm1_weights_from_checkpoint(gate_up_proj: torch.Tensor) -> torch.Tensor:
    """The runner's `gemm1_weights` `[E, H / 64, 2I, 64]` from the checkpoint's stacked
    `experts.gate_up_proj` `[E, 2I, H]` (gate rows first, then up rows), on its device. Any
    leading expert count: a loader may convert a layer in slices."""
    gate, up = gate_up_proj.chunk(2, dim=1)
    rows = _gemm1_rows(gate_up_proj.shape[1]).to(gate_up_proj.device)
    return _block_major_k(torch.cat((up, gate), dim=1)[:, rows])


def gemm2_weights_from_checkpoint(down_proj: torch.Tensor) -> torch.Tensor:
    """The runner's `gemm2_weights` `[E, I / 64, H, 64]` from the checkpoint's stacked
    `experts.down_proj` `[E, H, I]`, on its device."""
    rows = _gemm2_rows(down_proj.shape[1]).to(down_proj.device)
    return _block_major_k(down_proj[:, rows])


def gate_up_from_gemm1_weights(gemm1_weights: torch.Tensor) -> torch.Tensor:
    """Inverse of `gemm1_weights_from_checkpoint`: `[E, 2I, H]`, gate rows first."""
    kernel_rows = _from_block_major_k(gemm1_weights)
    rows = _gemm1_rows(kernel_rows.shape[1]).to(kernel_rows.device)
    up_gate = torch.empty_like(kernel_rows)
    up_gate[:, rows] = kernel_rows
    up, gate = up_gate.chunk(2, dim=1)
    return torch.cat((gate, up), dim=1)


def down_from_gemm2_weights(gemm2_weights: torch.Tensor) -> torch.Tensor:
    """Inverse of `gemm2_weights_from_checkpoint`: `[E, H, I]`."""
    kernel_rows = _from_block_major_k(gemm2_weights)
    rows = _gemm2_rows(kernel_rows.shape[1]).to(kernel_rows.device)
    down = torch.empty_like(kernel_rows)
    down[:, rows] = kernel_rows
    return down


def _cell(
    tokens: int,
    window: tuple[int, int] = (0, 256),
    routing: str = "logits",
    tune: int = 8192,
    logits: str = "randn",
    pad_rows: int = 0,
) -> dict:
    """One call of this checkpoint's routed experts (256 experts, top-8, H 2048 / I 512, bf16 router
    logits) over `tokens` rows: the experts `window` = (offset, count) of a rank, routed by the
    runner from the logits (`routing="logits"`) or by the caller (`"topk"`, the last `pad_rows`
    rows with every id -1), at the caller's `tune_max_num_tokens`."""
    return dict(
        tokens=tokens,
        hidden=2048,
        intermediate=512,
        num_experts=256,
        top_k=8,
        logits_dtype=torch.bfloat16,
        window=window,
        routing=routing,
        tune=tune,
        logits=logits,
        pad_rows=pad_rows,
    )


#: A rank's window at each split of the 256 experts (whole at tp1): 128 at tp2 / tep2 / dep2, 64 at
#: tp4 / tep4 / dep4 (`weights.expert_window`).
_HALF_0, _HALF_1 = (0, 128), (128, 128)
_QUARTER_1, _QUARTER_2, _QUARTER_3 = (64, 64), (128, 64), (192, 64)


class Bf16MoeRunner(OpWrapper):
    """One BF16 MoE layer's routed experts over a window of whole experts, finalized.

    Routing: with `routing_logits` `[T, num_experts]` bf16 (the router GEMM's output) the kernel
    picks per token the `top_k` largest logits (ties to the lower expert index) and weights them by
    an fp32 softmax over just those `top_k`, rounded to bf16. With `routing_logits` None the
    caller's `topk_ids` `[T, top_k]` int32 (ids over all `num_experts`, -1 for a slot that picks
    nothing) and `topk_weights` `[T, top_k]` bf16 route instead.

    Only the window's experts `[local_expert_offset, local_expert_offset + local_num_experts)` run;
    `gemm1_weights` `[local, H / 64, 2I, 64]` and `gemm2_weights` `[local, I / 64, H, 64]` hold
    them in the kernel layout (`gemm1_weights_from_checkpoint`, `gemm2_weights_from_checkpoint`).
    A slot whose id is outside the window, or -1, adds nothing, so the windows' outputs over a
    rank group sum to the whole layer's. Each picked expert runs `down @ (silu(gate @ x) *
    (up @ x))` on bf16 operands with fp32 accumulation; the SwiGLU output and the FC2 rows are bf16.

    Returns the combined `[T, H]` bf16 rows: `sum_k w[t, k] * row(t, k)` over the in-window slots
    in fp32 FMAs, rounded once (zero for a token none of whose slots is in the window).

    `tune_max_num_tokens` is the AutoTuner's bound: rows past 8192 take the tactic tuned at that
    many rows when it is larger than 8192, else the 8192-row one. It picks a tactic, never the math.

    Fixed, not arguments: no routing bias, Renormalize routing, no group routing or scaling
    factor, SwiGLU, finalized.
    """

    ARCHS = SERVED_ARCHS

    # The ModelCore's calls. Routing in the call: an attention-TP decode step (tp1, tp2 / tep2,
    # tp4 / tep4) at 1 to 256 rows (one request, MTP-1 / MTP-3 verify, the BF16 example config's
    # 16 requests of MTP-3, 64 requests of MTP-3), at the default bound 8192. Caller's top-k: every
    # prefill chunk, and every attention-DP step over the group's gathered rows, at the bound
    # `moe_max_rows` (8192, or 16384 at attention TP with `max_num_tokens` >= 16384); attention DP
    # joins up to four 8192-row chunks into one call of 32768 rows. Padding rows of a prefill CUDA
    # graph route nowhere (-1). The rows fall on both sides of the routing launch's block-kernel
    # (4 rows) and dynamic-block (16 rows) bounds, on both tile families (8 / 16 / 32 up to 256
    # rows, 64 / 128 from 4096) and on both sides of the AutoTuner's last power-of-two bucket.
    CELLS: tuple[Cell, ...] = (
        Cell(why="tp1 decode of one request", spec=_cell(1)),
        Cell(why="tp1 MTP-3 verify of one request: 4 rows", spec=_cell(4)),
        Cell(why="tp1 MTP-3 verify of 16 requests (example config): 64 rows", spec=_cell(64)),
        Cell(
            why="tp1 coarse 3-level logits: ties decide most picks",
            spec=_cell(64, logits="coarse_ties"),
        ),
        Cell(why="tp1 MTP-3 verify of 64 requests: 256 rows", spec=_cell(256)),
        Cell(why="tp2 decode, rank 1's 128 experts: MTP-1 of one", spec=_cell(2, _HALF_1)),
        Cell(why="tep2 decode, rank 0's 128 experts: 64 rows", spec=_cell(64, _HALF_0)),
        Cell(why="tp4 decode, rank 1's 64 experts: MTP-3 of one", spec=_cell(4, _QUARTER_1)),
        Cell(why="tep4 decode, rank 3's 64 experts: 16 rows", spec=_cell(16, _QUARTER_3)),
        Cell(
            why="tp1 prefill chunk of 37 rows: no tile divides it",
            spec=_cell(37, routing="topk"),
        ),
        Cell(
            why="tp1 prefill graph bucket of 64 rows, the last 13 padding",
            spec=_cell(64, routing="topk", pad_rows=13),
        ),
        Cell(
            why="tp1 prefill of a 1000-token prompt, between the tile families",
            spec=_cell(1000, routing="topk"),
        ),
        Cell(
            why="tp1 prefill chunk at the default max_num_tokens 8192",
            spec=_cell(8192, routing="topk"),
        ),
        Cell(
            why="tp1 prefill at max_num_tokens 32768 (example config): 16384-row calls",
            spec=_cell(16384, routing="topk", tune=16384),
        ),
        Cell(
            why="tp2 sequence-parallel prefill, rank 0's 128 experts: 5120 rows",
            spec=_cell(5120, _HALF_0, routing="topk"),
        ),
        Cell(
            why="tep2 prefill, rank 1's 128 experts, bound 16384",
            spec=_cell(16384, _HALF_1, routing="topk", tune=16384),
        ),
        Cell(
            why="tp4 prefill, rank 2's 64 experts: 8192 rows",
            spec=_cell(8192, _QUARTER_2, routing="topk"),
        ),
        Cell(
            why="dep2 decode, 2 ranks x 16 MTP-3 requests gathered, rank 1's window",
            spec=_cell(128, _HALF_1, routing="topk"),
        ),
        Cell(
            why="dep2 prefill, four 8192-row chunks joined, rank 0's window",
            spec=_cell(32768, _HALF_0, routing="topk"),
        ),
        Cell(
            why="dep4 decode, one request a rank gathered, rank 3's window",
            spec=_cell(4, _QUARTER_3, routing="topk"),
        ),
        Cell(
            why="dep4 prefill, two 8192-row chunks joined, rank 1's window",
            spec=_cell(16384, _QUARTER_1, routing="topk"),
        ),
    )

    note = """
    Source: compiled-in trtllm-gen BF16 x BF16 cubins (`torch.classes.trtllm.Bf16MoERunner`,
    `cpp/tensorrt_llm/thop/moe/trtllmGen/bf16Moe.cpp`), reached through the AutoTuner of
    `torch.ops.trtllm.bf16_moe_runner`; no JIT. Driven on GB300 (sm_103) and Vera Rubin (sm_107).

    Tactics: outside AutoTuner tuning a call runs the runner's default config (tile from the average
    expert load); the engine's warmup tunes each power-of-two row bucket up to 8192 and, when
    `tune_max_num_tokens` is larger, one more bucket at it, which every call past 8192 rows takes
    (the op's `round_rule`). The runner offers the tiles around the one the average expert load
    picks (`computeSelectedTileN`), so the tactics differ between the bucket a call is tuned at and
    its own rows (a 1000-row call may be served a tile-8 tactic tuned at 512 rows, which the runner
    does not offer at 1000); `run` takes any (tile, config) and sizes its workspace by that tile.
    The test runs every cell at the default config and at every tactic offered at its rows or at
    its bucket.

    Measured against `reference` (fp32 SwiGLU MLP per picked expert) over 256-expert calls with
    routing in the call at 1 to 32768 rows: worst 1.98 bf16 ulp of the row scale element-wise
    (32768 rows; 1.79 up to 8192 rows) and 0.74 ulp relative RMS, cosine >= 0.999995, at the
    default and every tactic. A window or the caller's top-k changes which slots add, not the
    per-expert math; the test holds every cell to 4 / 1.5 ulp. The kernel stores the SwiGLU output and each FC2 row in
    bf16, which the reference does not. Routing in the call: picks and slot order are the
    reference's (descending logit, ties to the lower expert index, held by the coarse-logits cell),
    and the bf16 routing weights are bitwise its fp32 softmax over the k.

    Weight layout: `gemm1_weights_from_checkpoint` puts up rows before gate rows, interleaves them
    one by one and shuffles 32-row blocks (epilogue tile 128); `gemm2_weights_from_checkpoint`
    shuffles the down rows; both then split K into 64-wide blocks. Both round-trip the checkpoint
    exactly, and a window's slice converts like the whole.

    `is_valid` checks the silent failure modes the C++ entry does not reject: strided operands,
    both `routing_logits` and `topk_ids` / `topk_weights` given (`bf16Moe.cpp` silently drops
    `routing_logits`), and `local_expert_offset` outside `[0, num_experts)` (silent zeros or
    out-of-bounds reads). The C++ entry rejects malformed dtypes, unshuffled `[E, 2I, H]` stacks,
    and unsupported `(num_experts, top_k)` or `(H, I)`.

    Index sizes: the largest operand is gemm1_weights at 256 x 1024 x 2048 = 5.4e8 elements, 4x
    below 2^31; the permuted FC2 rows at 32768 rows are at most 32768 x 8 + 256 x 128 = 294912
    (`getMaxPermutedPaddedCount` at tile 128), 6.0e8 elements, 3.6x below 2^31 / 2048 rows; the
    expanded slots are 32768 x 8 = 262144.

    Not certified: fp32 router logits (the op takes them), a routing bias, windows other than whole
    halves and quarters of the 256 experts, other (num_experts, top_k) or (H, I), more than 32768
    rows, a `tune_max_num_tokens` other than 8192 and 16384, sm_100 and sm_107.
    """

    def __call__(
        self,
        routing_logits: torch.Tensor | None,
        hidden_states: torch.Tensor,
        gemm1_weights: torch.Tensor,
        gemm2_weights: torch.Tensor,
        num_experts: int,
        top_k: int,
        intermediate_size: int,
        tune_max_num_tokens: int = 8192,
        topk_weights: torch.Tensor | None = None,
        topk_ids: torch.Tensor | None = None,
        local_expert_offset: int = 0,
        local_num_experts: int | None = None,
    ) -> torch.Tensor:
        return torch.ops.trtllm.bf16_moe_runner(
            routing_logits,
            None,
            hidden_states,
            gemm1_weights,
            gemm2_weights,
            num_experts,
            top_k,
            None,
            None,
            intermediate_size,
            local_expert_offset,
            num_experts if local_num_experts is None else local_num_experts,
            None,
            ROUTING_RENORMALIZE,
            True,
            ACT_SWIGLU,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            tune_max_num_tokens=tune_max_num_tokens,
        )[0]

    def reference(
        self,
        routing_logits: torch.Tensor | None,
        hidden_states: torch.Tensor,
        gemm1_weights: torch.Tensor,
        gemm2_weights: torch.Tensor,
        num_experts: int,
        top_k: int,
        intermediate_size: int,
        tune_max_num_tokens: int = 8192,
        topk_weights: torch.Tensor | None = None,
        topk_ids: torch.Tensor | None = None,
        local_expert_offset: int = 0,
        local_num_experts: int | None = None,
    ) -> torch.Tensor:
        """fp32 `[T, H]`: routing as the kernel ranks it (`renormalize_topk`) or the caller's, then
        `sum_k w[t, k] * expert_out(t, k)` over the slots in the window, each picked expert's
        SwiGLU MLP in fp32 from the weights the kernel layout inverts to. `num_experts` is the
        logits' width and `intermediate_size` the weights' `I`; neither is read separately.
        `tune_max_num_tokens` only picks the kernel's tactic and is not read.
        """
        if topk_ids is None:
            ids, topk_weights = renormalize_topk(routing_logits, top_k)
        else:
            ids = topk_ids.long()
        count = gemm1_weights.shape[0] if local_num_experts is None else local_num_experts
        local = ids - local_expert_offset
        in_window = (local >= 0) & (local < count)
        x = hidden_states.float()
        expert_out = torch.zeros(
            (*ids.shape, hidden_states.shape[1]), dtype=torch.float32, device=x.device
        )
        with true_fp32_matmul():
            for expert in local[in_window].unique().tolist():
                tok, slot = ((local == expert) & in_window).nonzero(as_tuple=True)
                gate, up = (
                    gate_up_from_gemm1_weights(gemm1_weights[expert : expert + 1])[0]
                    .float()
                    .chunk(2)
                )
                down = down_from_gemm2_weights(gemm2_weights[expert : expert + 1])[0].float()
                xe = x[tok]
                expert_out[tok, slot] = (
                    torch.nn.functional.silu(xe @ gate.t()) * (xe @ up.t())
                ) @ down.t()
        return (expert_out * topk_weights.float().unsqueeze(-1)).sum(dim=1)

    def is_valid(
        self,
        routing_logits: torch.Tensor | None,
        hidden_states: torch.Tensor,
        gemm1_weights: torch.Tensor,
        gemm2_weights: torch.Tensor,
        num_experts: int,
        top_k: int,
        intermediate_size: int,
        tune_max_num_tokens: int = 8192,
        topk_weights: torch.Tensor | None = None,
        topk_ids: torch.Tensor | None = None,
        local_expert_offset: int = 0,
        local_num_experts: int | None = None,
    ) -> None:
        """Reject inputs `bf16Moe.cpp` accepts while silently answering wrongly."""
        for name, tensor in (
            ("routing_logits", routing_logits),
            ("hidden_states", hidden_states),
            ("gemm1_weights", gemm1_weights),
            ("gemm2_weights", gemm2_weights),
            ("topk_weights", topk_weights),
            ("topk_ids", topk_ids),
        ):
            if tensor is not None:
                assert tensor.is_contiguous(), f"{name} must be contiguous"
        assert (topk_ids is None) == (topk_weights is None), (
            "topk_ids and topk_weights must both be given or both omitted"
        )
        assert (routing_logits is None) != (topk_ids is None), (
            "pass either routing_logits or topk_ids/topk_weights, never both "
            "(bf16Moe.cpp silently ignores routing_logits when topk_ids is given)"
        )
        assert 0 <= local_expert_offset < num_experts, (
            f"local_expert_offset={local_expert_offset} is outside [0, num_experts={num_experts})"
        )


def renormalize_topk(routing_logits: torch.Tensor, top_k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The runner's Renormalize routing in PyTorch: `(ids` int64 `[T, top_k]` by stable descending
    sort of the logits (ties to the lower index), `weights` bf16 `[T, top_k]`, the fp32 softmax over
    the k rounded as the runner writes it`)`."""
    ids = torch.sort(routing_logits, dim=-1, descending=True, stable=True).indices[:, :top_k]
    picked = torch.gather(routing_logits, 1, ids).float()
    return ids, torch.softmax(picked, dim=-1).to(torch.bfloat16)


bf16_moe_runner = Bf16MoeRunner()
