# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""BF16 MoE layer: the trtllm-gen runner's Renormalize routing (top-k over the raw logits,
softmax over those k), or top-k ids and weights routed by the caller, + grouped FC1 GEMM + SwiGLU
+ grouped FC2 GEMM, and with `do_finalize` the routing-weighted combine, in one
`torch.ops.trtllm.bf16_moe_runner` call
(`tensorrt_llm/_torch/custom_ops/trtllm_gen_custom_ops.py`; the compiled-in trtllm-gen BF16 x BF16
cubins of `cpp/tensorrt_llm/thop/moe/trtllmGen/bf16Moe.cpp`).

The runner reads its expert weights in a shuffled BlockMajorK layout. `gemm1_weights_from_checkpoint`
and `gemm2_weights_from_checkpoint` build it from the checkpoint's stacked expert tensors; they are
adapted from `BF16TRTLLMGenFusedMoEMethod` (`tensorrt_llm/_torch/moe/fused_moe/quantization.py`:
`_w3_w1_to_kernel_layout`, `_w2_to_kernel_layout`, `_block_major_k_view`) and use the same row
permutations from `tensorrt_llm/quantization/utils/fp4_utils.py`.

This target's copy of `models/qwen4_exp/qwen4_35b_a3b_bf16__sm_103__tp1/ops/moe/bf16_moe_runner.py`
(the BF16 Qwen4-35B-A3B checkpoint's routed experts when this target serves it), extended with the
caller's top-k (`topk_ids` / `topk_weights` instead of `routing_logits`), an expert window
(`local_expert_offset` / `local_num_experts`, ids outside it and -1 add nothing) and an `output`
buffer, the operands this target's MoE paths pass the FP8 runner.
"""

from __future__ import annotations

import functools

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul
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


def _cell(tokens: int, do_finalize: bool, logits: str = "randn") -> dict:
    """This checkpoint's routed experts: 256 experts, top-8, H 2048 / I 512, bf16 router logits."""
    return dict(
        tokens=tokens,
        hidden=2048,
        intermediate=512,
        num_experts=256,
        top_k=8,
        logits_dtype=torch.bfloat16,
        do_finalize=do_finalize,
        logits=logits,
    )


class Bf16MoeRunner(OpWrapper):
    """One BF16 MoE layer whose routing happens inside the call, over all of its experts.

    `routing_logits` `[T, num_experts]` bf16 is the router GEMM's output. Per token the kernel picks
    the `top_k` largest logits (ties to the lower expert index) and weights them by an fp32 softmax
    over just those `top_k`, rounded to bf16. Each picked expert runs `down @ (silu(gate @ x) *
    (up @ x))` on bf16 operands with fp32 accumulation; the SwiGLU output and the FC2 rows are bf16.

    `gemm1_weights` `[E, H / 64, 2I, 64]` and `gemm2_weights` `[E, I / 64, H, 64]` are in the
    kernel layout (`gemm1_weights_from_checkpoint`, `gemm2_weights_from_checkpoint`).

    Returns, with `do_finalize`, the combined `[T, H]` bf16 rows (`sum_k w[t, k] * row(t, k)` in
    fp32 FMAs, rounded once). Without it, the runner's three un-finalized tensors:

    - `rows` `[P, H]` bf16: the FC2 output in the runner's permuted, padded row order (`P` is the
      padded maximum for `T`, `top_k`, `E` and the tile; rows no slot maps to hold garbage);
    - `topk_weights` `[T, top_k]` bf16: the routing weights in slot order;
    - `topk_rows` `[T, top_k]` int32: slot `(t, k)`'s row in `rows`.

    `tune_max_num_tokens` is the AutoTuner's bound, the engine's `max_num_tokens` as the built-in
    BF16 MoE passes it (`TrtllmTrtllmGenBf16Impl.run_moe`): rows past 8192 then take the tactic
    tuned at that many rows instead of the 8192-row one. It picks a tactic, never the math.

    Fixed, not arguments: no routing bias, Renormalize routing, no group routing or scaling
    factor, SwiGLU, every expert local (offset 0, `local_num_experts = num_experts`).
    """

    ARCHS = frozenset({Arch.SM_103})

    # The call sites' row counts: 1, 2 and 4 (decode, MTP-1 and MTP-3 verify of one request), 16
    # (the release deployment's max_batch_size), 64, 128 and 256 (the largest captured decode
    # batch, its MTP-1 and MTP-3 verify), all left un-finalized for the next hyper-connection site
    # to fold; prefill finalized at 1, 64, 37 (no tile divides it), 5120, 8192 (the gates'
    # max_num_tokens), 16384 and 32768 (the release deployment's max_num_tokens, chunked prefill
    # off). They fall on both sides of the routing launch's block-kernel (4 rows) and dynamic-block
    # (16 rows) bounds, on both tile families (8 / 16 / 32 up to 256 rows, 64 / 128 from 4096) and
    # on both sides of the AutoTuner's last power-of-two bucket (8192). Coarse logits make ties
    # decide most picks.
    CELLS: tuple[Cell, ...] = (
        Cell(why="decode, one token, finalize folded downstream", spec=_cell(1, False)),
        Cell(why="MTP-1 verify of one request: 2 rows, un-finalized", spec=_cell(2, False)),
        Cell(why="MTP-3 verify of one request: 4 rows, un-finalized", spec=_cell(4, False)),
        Cell(why="decode batch of 64 (largest captured), un-finalized", spec=_cell(64, False)),
        Cell(why="MTP-1 verify of 64 requests: 128 rows, un-finalized", spec=_cell(128, False)),
        Cell(why="MTP-3 verify of 64 requests: 256 rows, un-finalized", spec=_cell(256, False)),
        Cell(why="prefill of one token, finalized", spec=_cell(1, True)),
        Cell(why="prefill of 64 rows, finalized", spec=_cell(64, True)),
        Cell(why="prefill of 37 rows: no tile divides it, finalized", spec=_cell(37, True)),
        Cell(why="prefill chunk of 5120 rows, finalized", spec=_cell(5120, True)),
        Cell(why="prefill at max_num_tokens 8192 rows, finalized", spec=_cell(8192, True)),
        Cell(
            why="decode batch of 16 (release max_batch_size), un-finalized",
            spec=_cell(16, False),
        ),
        Cell(
            why="prefill of 16384 rows: past the 8192 tuning bucket, finalized",
            spec=_cell(16384, True),
        ),
        Cell(
            why="prefill at release max_num_tokens 32768 rows, finalized",
            spec=_cell(32768, True),
        ),
        Cell(
            why="coarse 3-level logits: ties decide most picks, un-finalized",
            spec=_cell(64, False, logits="coarse_ties"),
        ),
    )

    note = """
    Source: compiled-in trtllm-gen BF16 x BF16 cubins (`torch.classes.trtllm.Bf16MoERunner`,
    `cpp/tensorrt_llm/thop/moe/trtllmGen/bf16Moe.cpp`), reached through the AutoTuner of
    `torch.ops.trtllm.bf16_moe_runner`; no JIT. Driven on GB300 (sm_103).

    Tactics: outside AutoTuner tuning a call runs the runner's default config (tile from the average
    expert load); the engine's warmup tunes each power-of-two row bucket up to 8192 and, when
    `tune_max_num_tokens` is larger, one more bucket at it, which every call past 8192 rows takes
    (the op's `round_rule`). At this geometry the runner lists 352 valid (tile, config) tactics at
    1..256 rows (tiles 8, 16, 32) and the same 8 at every power of two from 4096 to 65536 rows
    (tiles 64, 128, configs 0..3), so the tactic tuned at 8192 or at 32768 rows is valid at the
    16384 and 32768 rows it serves (the test asserts the lists equal). The test drives every valid
    tactic at 1, 4, 16, 64, 256 (un-finalized), 37, 8192, 16384 and 32768 (finalized) rows, and
    every cell once more through the AutoTuner tuned as the engine's warmup at `max_num_tokens`
    32768 tunes it (`tune_max_num_tokens` 32768).

    The bound is a performance hint only, and measured inert here: tuned at 32768 the 16384- and
    32768-row calls take tactic [128, 2] (834.1 and 1525.4 us on GB300), tuned at 8192 they take
    the 8192-row [128, 3] (832.3 and 1527.0 us); the untuned default config takes 1579.4 us at
    32768 rows.

    Measured against `reference` (fp32 SwiGLU MLP per picked expert): worst 1.98 bf16 ulp of the row
    scale element-wise (the 32768-row cell; 1.79 up to 8192 rows) and 0.74 ulp relative RMS over the
    cells (cosine >= 0.999995; the 99.9th percentile 0.83 ulp at 16384 and 32768 rows), the same at
    the default and the tuned tactic; 1.79 / 0.74 over every tactic. The kernel stores the SwiGLU
    output and each FC2 row in bf16, which the reference does not. Routing: picks and slot order are
    the reference's (descending logit, ties to the lower expert index, held by the coarse-logits
    cell), and the bf16 routing weights are bitwise its fp32 softmax over the k at every cell.
    Un-finalized: `rows[topk_rows]` per slot meets the same band, `topk_rows` are distinct, and
    finalizing the triple as fp32 FMAs in slot order from zero is bitwise the finalized output at
    every finalized cell. A CUDA-graph capture of the 64-row un-finalized call replays correctly on
    new inputs.

    Weight layout: `gemm1_weights_from_checkpoint` puts up rows before gate rows, interleaves them
    one by one and shuffles 32-row blocks (epilogue tile 128); `gemm2_weights_from_checkpoint`
    shuffles the down rows; both then split K into 64-wide blocks. Both round-trip the checkpoint
    exactly. Gate and up swapped, no interleave, or an unshuffled FC2 each miss the band by more
    than 100x in relative RMS.

    No `is_valid`: the op raises on every malformed operand found (dtype, weights not
    `[E, K / 64, M, 64]`, a non-contiguous operand, H or I not a multiple of 128, top_k out of
    range); the checkpoint's `[E, 2I, H]` stack passed as is is refused (the test holds it). The
    Renormalize routing has a tier for every (num_experts <= 2048, top_k <= 32), and a launch that
    finds none fails.

    Index sizes: the largest operand is gemm1_weights at 256 x 1024 x 2048 = 5.4e8 elements, 4x
    below 2^31; the permuted FC2 rows at 32768 rows are at most 32768 x 8 + 256 x 128 = 294912
    (`getMaxPermutedPaddedCount` at tile 128), 6.0e8 elements, 3.6x below 2^31 / 2048 rows; the
    expanded slots are 32768 x 8 = 262144.

    Not certified: fp32 router logits (the op takes them), a routing bias, an expert window
    (local_expert_offset != 0), other (num_experts, top_k) or (H, I), more than 32768 rows,
    a `tune_max_num_tokens` other than 8192 and 32768, the op's caller-supplied `output`,
    un-finalized calls past 256 rows, rows between 256 and 4096 (356 tactics on tiles 8 to 64 at
    512 rows, each tile driven only at other row counts), row counts past 8192 other than 16384
    and 32768 (the tactic they are served is driven at those two), sm_100 and sm_107.
    """

    def __call__(
        self,
        routing_logits: torch.Tensor,
        hidden_states: torch.Tensor,
        gemm1_weights: torch.Tensor,
        gemm2_weights: torch.Tensor,
        num_experts: int,
        top_k: int,
        intermediate_size: int,
        do_finalize: bool,
        tune_max_num_tokens: int = 8192,
        topk_weights: torch.Tensor | None = None,
        topk_ids: torch.Tensor | None = None,
        local_expert_offset: int = 0,
        local_num_experts: int | None = None,
        output: torch.Tensor | None = None,
    ):
        out = torch.ops.trtllm.bf16_moe_runner(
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
            do_finalize,
            ACT_SWIGLU,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            output=output,
            tune_max_num_tokens=tune_max_num_tokens,
        )
        if do_finalize:
            # With `output` the runner writes it in place and returns an empty tensor.
            return out[0] if output is None else output
        rows, topk_weights, topk_rows = out
        return rows, topk_weights, topk_rows

    def reference(
        self,
        routing_logits: torch.Tensor,
        hidden_states: torch.Tensor,
        gemm1_weights: torch.Tensor,
        gemm2_weights: torch.Tensor,
        num_experts: int,
        top_k: int,
        intermediate_size: int,
        do_finalize: bool,
        tune_max_num_tokens: int = 8192,
        topk_weights: torch.Tensor | None = None,
        topk_ids: torch.Tensor | None = None,
        local_expert_offset: int = 0,
        local_num_experts: int | None = None,
        output: torch.Tensor | None = None,
    ):
        """Routing as the kernel ranks it (stable descending sort of the logits, ties to the lower
        index; fp32 softmax over the k, rounded to bf16 as the runner writes it), then each picked
        expert's SwiGLU MLP in fp32 from the weights the kernel layout inverts to.

        With `do_finalize`, fp32 `[T, H]`: `sum_k w[t, k] * expert_out(t, k)`. Without it, the
        un-finalized result in slot order rather than the runner's row order (which depends on the
        tile): `(expert_out` fp32 `[T, top_k, H]`, `topk_weights` bf16 `[T, top_k]`, `topk_ids`
        int32 `[T, top_k])`; `rows[topk_rows]` must answer `expert_out`. `num_experts` is the
        logits' width and `intermediate_size` the weights' `I`; neither is read separately.
        `tune_max_num_tokens` only picks the kernel's tactic and is not read.
        """
        if topk_ids is None:
            ids = torch.sort(routing_logits, dim=-1, descending=True, stable=True).indices[
                :, :top_k
            ]
            picked = torch.gather(routing_logits, 1, ids).float()
            topk_weights = torch.softmax(picked, dim=-1).to(torch.bfloat16)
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
        if do_finalize:
            return (expert_out * topk_weights.float().unsqueeze(-1)).sum(dim=1)
        return expert_out, topk_weights, ids.to(torch.int32)


bf16_moe_runner = Bf16MoeRunner()
