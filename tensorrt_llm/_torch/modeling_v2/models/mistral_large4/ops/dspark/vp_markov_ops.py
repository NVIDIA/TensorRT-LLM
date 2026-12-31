# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Family-level OpWrappers for soft-capped vocab-parallel token selection and RNN-Markov kernels.

Each class wraps one single-launch Triton kernel in
``models/mistral_large4/kernels/_dspark_vp_markov_kernels.py``:

* :data:`local_argmax_softcap` — local shard soft-capped argmax pair reduction;
* :data:`local_sample_softcap` — local shard soft-capped greedy/Gumbel-max pair reduction;
* :data:`rnn_markov_reduce_input` — pair-buffer reduction + ``[state | emb(prev) | hidden]`` assembly;
* :data:`rnn_markov_add_local_argmax` — optional soft-cap + Markov bias add + local argmax pair reduction.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import torch
import triton

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels import (
    _dspark_vp_markov_kernels as _kernels,
)
from tensorrt_llm._torch.speculative.vocab_parallel import _LOCAL_BLOCK_V

_MARKOV_RANK = 512

__all__ = [
    "LocalArgmaxSoftcap",
    "LocalSampleSoftcap",
    "RnnMarkovAddLocalArgmax",
    "RnnMarkovReduceInput",
    "SymmFusedMarkovStep",
    "SymmPairExchangeReduce",
    "local_argmax_softcap",
    "local_sample_softcap",
    "rnn_markov_add_local_argmax",
    "rnn_markov_reduce_input",
    "softcap_params",
    "symm_fused_markov_step",
    "symm_pair_exchange_reduce",
]


def softcap_params(softcap: Optional[float]) -> tuple[bool, float, float]:
    """Return ``(has_softcap, inv_cap, cap)`` matching ``torch.tanh(x / cap) * cap``."""
    if softcap is None or softcap == 0.0:
        return False, 1.0, 1.0
    cap_f = float(softcap)
    inv_cap = float(np.float32(1.0) / np.float32(cap_f))
    return True, inv_cap, cap_f


def _pair_buffer_reference(
    scores_f32: torch.Tensor,
    col_base: int,
    layout,
) -> torch.Tensor:
    """Plain-PyTorch reference matching ``_store_pair``'s per-split ``(val, global_idx)`` buffer."""
    rows, n_cols = scores_f32.shape
    out = torch.zeros_like(layout.buffer)
    for split in range(layout.splits):
        lo = split * layout.chunk
        hi = min(lo + layout.chunk, n_cols)
        slot = layout.slot0 + split
        if lo < hi:
            vals, idx = scores_f32[:, lo:hi].max(dim=1)
            out[:, slot * 2] = vals
            out[:, slot * 2 + 1] = (col_base + lo + idx).to(torch.int32).to(torch.float32)
        else:
            out[:, slot * 2] = float("-inf")
            out[:, slot * 2 + 1] = float(0x7FFFFFFF)
    return out


class LocalArgmaxSoftcap(OpWrapper):
    """Per-split local shard argmax with optional exact ``cap * tanh(x / cap)`` into ``layout.buffer``."""

    ARCHS = frozenset({Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="TP4 shard (51200 cols), 4 rows, softcap=30.0 (with saturation tie)",
            spec=dict(rows=4, tp_size=4, rank=1, vocab=204800, softcap=30.0),
        ),
        Cell(
            why="TP16 shard (12800 cols), 4 rows, softcap=30.0",
            spec=dict(rows=4, tp_size=16, rank=7, vocab=204800, softcap=30.0),
        ),
        Cell(
            why="TP8 shard (25600 cols), 2 rows, softcap=None",
            spec=dict(rows=2, tp_size=8, rank=0, vocab=204800, softcap=None),
        ),
    )

    def __call__(
        self,
        local: torch.Tensor,
        col_base: int,
        layout,
        *,
        softcap: Optional[float] = None,
    ) -> torch.Tensor:
        rows, n_cols = local.shape
        if rows == 0:
            return layout.buffer
        has_softcap, inv_cap, cap = softcap_params(softcap)
        _kernels.local_argmax_softcap_kernel[(rows, layout.splits)](
            local,
            local.stride(0),
            n_cols,
            col_base,
            layout.chunk,
            inv_cap,
            cap,
            layout.buffer,
            layout.buffer.stride(0),
            layout.slot0,
            layout.zero_lo,
            layout.zero_hi,
            HAS_SOFTCAP=has_softcap,
            ZERO_WIDTH=layout.zero_width,
            BLOCK_V=_LOCAL_BLOCK_V,
            num_warps=8,
            enable_fp_fusion=not has_softcap,
        )
        return layout.buffer

    def reference(
        self,
        local: torch.Tensor,
        col_base: int,
        layout,
        *,
        softcap: Optional[float] = None,
    ) -> torch.Tensor:
        vals = local.float()
        if softcap is not None and softcap != 0.0:
            vals = torch.tanh(vals / float(softcap)) * float(softcap)
        return _pair_buffer_reference(vals, col_base, layout)

    def is_valid(
        self,
        local: torch.Tensor,
        col_base: int,
        layout,
        *,
        softcap: Optional[float] = None,
    ) -> None:
        del col_base, softcap
        if local.dim() != 2 or local.stride(-1) != 1:
            raise ValueError(
                f"local_argmax_softcap: local must be 2-D with unit last stride, "
                f"got shape {tuple(local.shape)} strides {tuple(local.stride())}"
            )
        if layout.buffer.shape[0] < local.shape[0]:
            raise ValueError("local_argmax_softcap: layout.buffer has fewer rows than local")


class LocalSampleSoftcap(OpWrapper):
    """Per-split local shard greedy/Gumbel-max token draw with optional exact tanh soft-cap."""

    ARCHS = frozenset({Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="TP4 shard greedy draw (temperature=0.0, softcap=30.0)",
            spec=dict(rows=4, tp_size=4, rank=2, vocab=204800, temperature=0.0, softcap=30.0),
        ),
        Cell(
            why="TP8 shard stochastic Philox Gumbel-max draw (temperature=0.8, softcap=30.0)",
            spec=dict(rows=4, tp_size=8, rank=3, vocab=204800, temperature=0.8, softcap=30.0),
        ),
    )

    def __call__(
        self,
        local: torch.Tensor,
        col_base: int,
        layout,
        temperatures: torch.Tensor,
        seeds: torch.Tensor,
        offsets: torch.Tensor,
        greedy_threshold: float,
        *,
        softcap: Optional[float] = None,
    ) -> torch.Tensor:
        rows, n_cols = local.shape
        if rows == 0:
            return layout.buffer
        has_softcap, inv_cap, cap = softcap_params(softcap)
        _kernels.local_sample_softcap_kernel[(rows, layout.splits)](
            local,
            local.stride(0),
            n_cols,
            col_base,
            layout.chunk,
            temperatures,
            seeds,
            offsets,
            float(greedy_threshold),
            inv_cap,
            cap,
            layout.buffer,
            layout.buffer.stride(0),
            layout.slot0,
            layout.zero_lo,
            layout.zero_hi,
            HAS_SOFTCAP=has_softcap,
            ZERO_WIDTH=layout.zero_width,
            BLOCK_V=_LOCAL_BLOCK_V,
            num_warps=8,
            enable_fp_fusion=not has_softcap,
        )
        return layout.buffer

    def reference(
        self,
        local: torch.Tensor,
        col_base: int,
        layout,
        temperatures: torch.Tensor,
        seeds: torch.Tensor,
        offsets: torch.Tensor,
        greedy_threshold: float,
        *,
        softcap: Optional[float] = None,
    ) -> torch.Tensor:
        """Exact reference for greedy rows (``temperature <= greedy_threshold``)."""
        del temperatures, seeds, offsets, greedy_threshold
        vals = local.float()
        if softcap is not None and softcap != 0.0:
            vals = torch.tanh(vals / float(softcap)) * float(softcap)
        return _pair_buffer_reference(vals, col_base, layout)

    def is_valid(
        self,
        local: torch.Tensor,
        col_base: int,
        layout,
        temperatures: torch.Tensor,
        seeds: torch.Tensor,
        offsets: torch.Tensor,
        greedy_threshold: float,
        *,
        softcap: Optional[float] = None,
    ) -> None:
        del col_base, greedy_threshold, softcap
        if local.dim() != 2 or local.stride(-1) != 1:
            raise ValueError("local_sample_softcap: local must be 2-D with unit last stride")
        rows = local.shape[0]
        if (
            temperatures.shape[0] < rows
            or seeds.shape[0] < rows
            or offsets.shape[0] < rows
            or layout.buffer.shape[0] < rows
        ):
            raise ValueError("local_sample_softcap: per-row buffers shorter than local rows")


class RnnMarkovReduceInput(OpWrapper):
    """Fused pair reduction + RNN-Markov joint input ``[state | emb(prev) | hidden]`` assembly."""

    ARCHS = frozenset({Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="step 0 from anchor (with out-of-vocab -1 sentinel, no state)",
            spec=dict(
                num_reqs=2,
                block_size=3,
                step=0,
                from_anchor=True,
                has_state=False,
                build_input=True,
            ),
        ),
        Cell(
            why="step 1 pair reduction + state + emb + hidden assembly",
            spec=dict(
                num_reqs=4,
                block_size=3,
                step=1,
                from_anchor=False,
                has_state=True,
                build_input=True,
            ),
        ),
        Cell(
            why="final step pair reduction storing last token only (build_input=False)",
            spec=dict(
                num_reqs=4,
                block_size=3,
                step=3,
                from_anchor=False,
                has_state=True,
                build_input=False,
            ),
        ),
    )

    def __call__(
        self,
        pairs: torch.Tensor,
        n_slots: int,
        anchor: torch.Tensor,
        markov_embedding: torch.Tensor,
        state: Optional[torch.Tensor],
        step_hidden: torch.Tensor,
        joint_in: torch.Tensor,
        tokens: torch.Tensor,
        step: int,
        *,
        from_anchor: bool,
        build_input: bool,
    ) -> torch.Tensor:
        num_reqs = tokens.shape[0]
        if num_reqs == 0:
            return joint_in
        vocab, rank = markov_embedding.shape
        hidden_dim = step_hidden.shape[-1]
        hid_block = min(2048, triton.next_power_of_2(hidden_dim))
        block_r = triton.next_power_of_2(rank)
        _kernels.rnn_markov_reduce_input_kernel[(num_reqs,)](
            pairs,
            pairs.stride(0) if step > 0 else 0,
            n_slots,
            anchor,
            markov_embedding,
            vocab,
            state if state is not None else joint_in,
            step_hidden,
            step_hidden.stride(0),
            joint_in,
            tokens,
            tokens.stride(0),
            step,
            RANK=rank,
            HIDDEN=hidden_dim,
            HID_BLOCK=hid_block,
            FROM_ANCHOR=from_anchor,
            HAS_STATE=state is not None,
            BUILD_INPUT=build_input,
            BLOCK_SLOTS=triton.next_power_of_2(n_slots),
            BLOCK_R=block_r,
            num_warps=4,
        )
        return joint_in

    def reference(
        self,
        pairs: torch.Tensor,
        n_slots: int,
        anchor: torch.Tensor,
        markov_embedding: torch.Tensor,
        state: Optional[torch.Tensor],
        step_hidden: torch.Tensor,
        joint_in: torch.Tensor,
        tokens: torch.Tensor,
        step: int,
        *,
        from_anchor: bool,
        build_input: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        num_reqs = tokens.shape[0]
        vocab, rank = markov_embedding.shape
        out_tokens = tokens.clone()
        if from_anchor:
            prev = anchor[:num_reqs].to(torch.int64)
        else:
            p = pairs[:num_reqs, : n_slots * 2].reshape(num_reqs, n_slots, 2)
            vals = p[:, :, 0]
            gidx = p[:, :, 1].to(torch.int32)
            # Match argmax_combine: highest value, lowest global index on ties.
            best_tok = torch.empty(num_reqs, dtype=torch.int64, device=pairs.device)
            for r in range(num_reqs):
                max_v = vals[r].max()
                tied = gidx[r][vals[r] == max_v]
                best_tok[r] = tied.min().to(torch.int64)
            prev = best_tok
            out_tokens[:, step - 1] = prev.to(torch.int32)
        if not build_input:
            return joint_in.clone(), out_tokens
        valid = (prev >= 0) & (prev < vocab)
        emb = markov_embedding[prev.clamp(0, vocab - 1)]
        emb = torch.where(valid[:, None], emb, torch.zeros_like(emb))
        st = torch.zeros_like(emb) if state is None else state
        out_joint = torch.cat((st, emb, step_hidden), dim=-1)
        return out_joint, out_tokens

    def is_valid(
        self,
        pairs: torch.Tensor,
        n_slots: int,
        anchor: torch.Tensor,
        markov_embedding: torch.Tensor,
        state: Optional[torch.Tensor],
        step_hidden: torch.Tensor,
        joint_in: torch.Tensor,
        tokens: torch.Tensor,
        step: int,
        *,
        from_anchor: bool,
        build_input: bool,
    ) -> None:
        del pairs, anchor, state
        if not markov_embedding.is_contiguous():
            raise ValueError("rnn_markov_reduce_input: markov_embedding must be contiguous")
        if n_slots <= 0:
            raise ValueError(f"rnn_markov_reduce_input: n_slots must be positive, got {n_slots}")
        if not from_anchor and step <= 0:
            raise ValueError("rnn_markov_reduce_input: step must be > 0 when from_anchor is False")
        if build_input:
            rank = markov_embedding.shape[1]
            hidden_dim = step_hidden.shape[-1]
            if tuple(joint_in.shape) != (tokens.shape[0], 2 * rank + hidden_dim):
                raise ValueError("rnn_markov_reduce_input: joint_in shape mismatch")


class RnnMarkovAddLocalArgmax(OpWrapper):
    """Fused optional soft-cap + Markov bias add + per-split local argmax pair reduction."""

    ARCHS = frozenset({Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="TP4 shard softcap=30.0 + bias add + local argmax (greedy, no biased_out)",
            spec=dict(
                num_reqs=2, tp_size=4, rank=1, vocab=204800, softcap=30.0, store_biased=False
            ),
        ),
        Cell(
            why="TP8 shard softcap=30.0 + bias add + local argmax + store biased_out",
            spec=dict(num_reqs=2, tp_size=8, rank=3, vocab=204800, softcap=30.0, store_biased=True),
        ),
        Cell(
            why="TP16 shard pre-capped fp32 (softcap=None) + bias add + store biased_out",
            spec=dict(
                num_reqs=4, tp_size=16, rank=0, vocab=204800, softcap=None, store_biased=True
            ),
        ),
    )

    def __call__(
        self,
        step_logits: torch.Tensor,
        local_bias: torch.Tensor,
        col_base: int,
        layout,
        *,
        softcap: Optional[float] = None,
        biased_out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        num_reqs, n_cols = step_logits.shape
        if num_reqs == 0:
            return layout.buffer
        has_softcap, inv_cap, cap = softcap_params(softcap)
        step_biased = step_logits if biased_out is None else biased_out
        _kernels.rnn_markov_add_local_argmax_kernel[(num_reqs, layout.splits)](
            step_logits,
            step_logits.stride(0),
            n_cols,
            col_base,
            layout.chunk,
            local_bias,
            local_bias.stride(0),
            step_biased,
            step_biased.stride(0),
            inv_cap,
            cap,
            layout.buffer,
            layout.buffer.stride(0),
            layout.slot0,
            layout.zero_lo,
            layout.zero_hi,
            HAS_SOFTCAP=has_softcap,
            STORE_BIASED=biased_out is not None,
            ZERO_WIDTH=layout.zero_width,
            BLOCK_V=_LOCAL_BLOCK_V,
            num_warps=8,
            enable_fp_fusion=not has_softcap,
        )
        return layout.buffer

    def reference(
        self,
        step_logits: torch.Tensor,
        local_bias: torch.Tensor,
        col_base: int,
        layout,
        *,
        softcap: Optional[float] = None,
        biased_out: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        base = step_logits.float()
        if softcap is not None and softcap != 0.0:
            base = torch.tanh(base / float(softcap)) * float(softcap)
        summed = base + local_bias.float()
        pairs = _pair_buffer_reference(summed, col_base, layout)
        return pairs, (summed if biased_out is not None else None)

    def is_valid(
        self,
        step_logits: torch.Tensor,
        local_bias: torch.Tensor,
        col_base: int,
        layout,
        *,
        softcap: Optional[float] = None,
        biased_out: Optional[torch.Tensor] = None,
    ) -> None:
        del col_base, softcap
        if step_logits.dim() != 2 or step_logits.stride(-1) != 1:
            raise ValueError(
                "rnn_markov_add_local_argmax: step_logits must be 2-D unit last stride"
            )
        if local_bias.shape != step_logits.shape or local_bias.stride(-1) != 1:
            raise ValueError("rnn_markov_add_local_argmax: local_bias shape/stride mismatch")
        if biased_out is not None and (
            biased_out.shape != step_logits.shape or biased_out.stride(-1) != 1
        ):
            raise ValueError("rnn_markov_add_local_argmax: biased_out shape/stride mismatch")
        if layout.buffer.shape[0] < step_logits.shape[0]:
            raise ValueError("rnn_markov_add_local_argmax: layout.buffer rows shorter than input")


def _gather_rank_pairs(
    exchange, local_pairs: torch.Tensor | Sequence[torch.Tensor]
) -> list[torch.Tensor]:
    """Return every rank's ``local_pairs`` tensor for global multi-rank argmax reduction.

    Callers may pass an explicit sequence of per-rank tensors (useful for deterministic
    single-process reference tests) or a single rank's tensor when a distributed process
    group is initialized.
    """
    if isinstance(local_pairs, (list, tuple)):
        if not local_pairs:
            raise ValueError("local_pairs sequence must be non-empty")
        return list(local_pairs)
    world = int(getattr(exchange, "tp_size", 1)) if exchange is not None else 1
    if world > 1:
        import torch.distributed as dist

        if dist.is_initialized() and dist.get_world_size() >= world:
            local_c = local_pairs.contiguous()
            gathered = [torch.empty_like(local_c) for _ in range(world)]
            dist.all_gather(gathered, local_c)
            return gathered
    return [local_pairs]


def _reduce_global_argmax_pairs(
    pairs_per_rank: Sequence[torch.Tensor], splits: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reduce ``[val, float(token_id)]`` pairs across all ranks matching ``_argmax_combine``.

    Token IDs are stored as numeric FP32 values (decoded via ``to(torch.int32)``, never
    bit-reinterpreted via ``view(torch.int32)``). NaN beats any finite value and equal
    values (or multiple NaNs) resolve to the lowest token index.
    """
    stacked = torch.cat(
        [t[:, : 2 * splits].reshape(t.shape[0], splits, 2) for t in pairs_per_rank],
        dim=1,
    )
    vals = stacked[:, :, 0]
    idxs = stacked[:, :, 1].to(torch.int32).to(torch.int64)
    is_nan = torch.isnan(vals)
    has_nan = is_nan.any(dim=1, keepdim=True)
    finite_max = (
        torch.where(is_nan, torch.full_like(vals, float("-inf")), vals)
        .max(dim=1, keepdim=True)
        .values
    )
    winners = torch.where(has_nan, is_nan, vals == finite_max)
    masked_idxs = torch.where(winners, idxs, torch.iinfo(torch.int64).max)
    best_idx, best_pos = masked_idxs.min(dim=1)
    best_val = vals.gather(1, best_pos.unsqueeze(1)).squeeze(1)
    sentinel_nan = best_val.view(torch.int32) == -1
    canonical_nan = torch.full(
        best_val.shape, 0x7FC00000, dtype=torch.int32, device=best_val.device
    ).view(torch.float32)
    best_val = torch.where(sentinel_nan, canonical_nan, best_val)
    return best_val, best_idx


class SymmPairExchangeReduce(OpWrapper):
    """Stateless OpWrapper for MNNVL symmetric-memory argmax pair exchange over a workspace handle."""

    ARCHS = frozenset({Arch.SM_103, Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="TP4 MNNVL multicast exchange returning reduced pair (mode=0)",
            spec=dict(world=4, rows=4, splits=8, mode=0),
        ),
        Cell(
            why="TP4 MNNVL multicast exchange returning int64 argmax token ids (mode=1)",
            spec=dict(world=4, rows=4, splits=8, mode=1),
        ),
        Cell(
            why="TP4 MNNVL multicast exchange storing int32 argmax into column (mode=2)",
            spec=dict(world=4, rows=4, splits=8, mode=2),
        ),
        Cell(
            why="TP8 MNNVL multicast exchange returning int64 argmax token ids (mode=1)",
            spec=dict(world=8, rows=4, splits=8, mode=1),
        ),
    )

    def __call__(
        self,
        exchange,
        local_pairs: torch.Tensor,
        splits: int,
        out_pairs: torch.Tensor,
        out_tok: torch.Tensor,
        tokens_i32: torch.Tensor,
        col: int,
        mode: int,
    ) -> None:
        import cutlass

        exchange.compiled(
            local_pairs,
            cutlass.Int32(splits),
            out_pairs,
            out_tok,
            tokens_i32,
            cutlass.Int32(col),
            cutlass.Int32(mode),
            exchange.uc_buf,
            exchange.peer_ptrs,
            exchange.state,
            cutlass.Int64(exchange.multicast_base),
        )

    def reference(
        self,
        exchange,
        local_pairs: torch.Tensor | Sequence[torch.Tensor],
        splits: int,
        out_pairs: torch.Tensor,
        out_tok: torch.Tensor,
        tokens_i32: torch.Tensor,
        col: int,
        mode: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pairs_per_rank = _gather_rank_pairs(exchange, local_pairs)
        rows = pairs_per_rank[0].shape[0]
        best_val, best_idx = _reduce_global_argmax_pairs(pairs_per_rank, splits)
        pairs_out = out_pairs.clone()
        tok_out = out_tok.clone()
        tok_i32_out = tokens_i32.clone()
        pairs_out[:rows, 0] = best_val
        pairs_out[:rows, 1] = best_idx.to(torch.int32).to(torch.float32)
        if mode == 1:
            tok_out[:rows] = best_idx
        elif mode == 2:
            tok_i32_out[:rows, col] = best_idx.to(torch.int32)
        return pairs_out, tok_out, tok_i32_out

    def is_valid(
        self,
        exchange,
        local_pairs: torch.Tensor,
        splits: int,
        out_pairs: torch.Tensor,
        out_tok: torch.Tensor,
        tokens_i32: torch.Tensor,
        col: int,
        mode: int,
    ) -> None:
        del exchange
        if local_pairs.dim() != 2 or local_pairs.dtype != torch.float32:
            raise ValueError("symm_pair_exchange_reduce: local_pairs must be 2-D fp32")
        rows = local_pairs.shape[0]
        if splits <= 0 or local_pairs.shape[1] < 2 * splits:
            raise ValueError(
                f"symm_pair_exchange_reduce: invalid splits={splits} for shape {tuple(local_pairs.shape)}"
            )
        if out_pairs.dim() != 2 or out_pairs.shape[0] < rows or out_pairs.shape[1] < 2:
            raise ValueError(
                f"symm_pair_exchange_reduce: out_pairs must be >=({rows}, 2), got {tuple(out_pairs.shape)}"
            )
        if mode not in (0, 1, 2):
            raise ValueError(f"symm_pair_exchange_reduce: mode must be 0, 1, or 2, got {mode}")
        if mode == 1 and (out_tok.dtype != torch.int64 or out_tok.shape[0] < rows):
            raise ValueError(
                f"symm_pair_exchange_reduce: mode=1 requires int64 out_tok of length >={rows}"
            )
        if col < 0:
            raise ValueError(f"symm_pair_exchange_reduce: col must be non-negative, got {col}")
        if mode == 2 and (
            tokens_i32.dtype != torch.int32
            or tokens_i32.dim() != 2
            or tokens_i32.shape[0] < rows
            or col >= tokens_i32.shape[1]
        ):
            raise ValueError(
                f"symm_pair_exchange_reduce: mode=2 requires 2-D int32 tokens_i32 with col={col} in bounds"
            )


class SymmFusedMarkovStep(OpWrapper):
    """Stateless OpWrapper for fused MNNVL pair exchange + Markov embedding/state GEMV + gate."""

    ARCHS = frozenset({Arch.SM_103, Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="DSpark Markov step 0 (anchor token, no exchange, width 512)",
            spec=dict(world=4, rows=4, splits=8, rank=_MARKOV_RANK, do_exchange=False),
        ),
        Cell(
            why="DSpark Markov step N (TP4 MNNVL multicast exchange + GEMV + gate, width 512)",
            spec=dict(world=4, rows=4, splits=8, rank=_MARKOV_RANK, do_exchange=True),
        ),
        Cell(
            why="DSpark Markov step N (TP8 MNNVL multicast exchange + GEMV + gate, width 512)",
            spec=dict(world=8, rows=4, splits=8, rank=_MARKOV_RANK, do_exchange=True),
        ),
    )

    def __call__(
        self,
        exchange,
        *,
        do_exchange: bool,
        local_pairs: torch.Tensor,
        splits: int,
        anchor_tok: torch.Tensor,
        tokens_out: torch.Tensor,
        write_col: int,
        emb_w: torch.Tensor,
        state_in: torch.Tensor,
        w_se: torch.Tensor,
        h_proj: torch.Tensor,
        joint_bias: torch.Tensor,
        state_out: torch.Tensor,
        emitted_out: torch.Tensor,
    ) -> None:
        import cutlass

        fn = exchange.compiled_fused_stepn if do_exchange else exchange.compiled_fused_step0
        assert fn is not None
        fn(
            local_pairs,
            cutlass.Int32(splits),
            anchor_tok,
            tokens_out,
            cutlass.Int32(write_col),
            emb_w,
            cutlass.Int32(emb_w.shape[0]),
            state_in,
            w_se,
            h_proj,
            joint_bias,
            state_out,
            emitted_out,
            exchange.uc_buf,
            exchange.peer_ptrs,
            exchange.state,
            exchange._scratch_tok,
            cutlass.Int64(exchange.multicast_base),
        )

    def reference(
        self,
        exchange,
        *,
        do_exchange: bool,
        local_pairs: torch.Tensor | Sequence[torch.Tensor],
        splits: int,
        anchor_tok: torch.Tensor,
        tokens_out: torch.Tensor,
        write_col: int,
        emb_w: torch.Tensor,
        state_in: torch.Tensor,
        w_se: torch.Tensor,
        h_proj: torch.Tensor,
        joint_bias: torch.Tensor,
        state_out: torch.Tensor,
        emitted_out: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        del emitted_out
        tok_out = tokens_out.clone()
        if do_exchange:
            pairs_per_rank = _gather_rank_pairs(exchange, local_pairs)
            rows = state_out.shape[0]
            pairs_per_rank = [pairs[:rows] for pairs in pairs_per_rank]
            _, tok = _reduce_global_argmax_pairs(pairs_per_rank, splits)
            tok_out[:rows, write_col] = tok.to(torch.int32)
        else:
            tok = anchor_tok.to(torch.int64)
        vocab = emb_w.shape[0]
        valid = (tok >= 0) & (tok < vocab)
        emb = emb_w[tok.clamp(0, vocab - 1)].float()
        emb = torch.where(valid.unsqueeze(-1), emb, torch.zeros_like(emb))
        st = torch.zeros_like(emb) if not do_exchange else state_in.float()
        se = torch.cat((st, emb), dim=-1)
        pre = se @ w_se.float().t() + h_proj.float() + joint_bias.float()
        rank = emb.shape[-1]
        z_g = torch.sigmoid(pre[:, :rank])
        cand = torch.tanh(pre[:, rank : 2 * rank])
        next_state = z_g * st + (1.0 - z_g) * cand
        emitted = torch.tanh(pre[:, 2 * rank :])
        return next_state.to(state_in.dtype), emitted.to(h_proj.dtype), tok_out

    def is_valid(
        self,
        exchange,
        *,
        do_exchange: bool,
        local_pairs: torch.Tensor,
        splits: int,
        anchor_tok: torch.Tensor,
        tokens_out: torch.Tensor,
        write_col: int,
        emb_w: torch.Tensor,
        state_in: torch.Tensor,
        w_se: torch.Tensor,
        h_proj: torch.Tensor,
        joint_bias: torch.Tensor,
        state_out: torch.Tensor,
        emitted_out: torch.Tensor,
    ) -> None:
        del anchor_tok
        fn = exchange.compiled_fused_stepn if do_exchange else exchange.compiled_fused_step0
        if fn is None:
            raise ValueError("symm_fused_markov_step: exchange fused kernel is not compiled")
        if not emb_w.is_contiguous() or emb_w.dim() != 2 or emb_w.shape[1] != _MARKOV_RANK:
            raise ValueError(
                f"symm_fused_markov_step: emb_w must be contiguous (vocab, {_MARKOV_RANK}), "
                f"got {tuple(emb_w.shape)}"
            )
        rows = state_in.shape[0]
        if state_in.shape != (rows, _MARKOV_RANK) or state_out.shape != (rows, _MARKOV_RANK):
            raise ValueError(
                f"symm_fused_markov_step: state_in/state_out must be ({rows}, {_MARKOV_RANK})"
            )
        if emitted_out.shape != (rows, _MARKOV_RANK):
            raise ValueError(
                f"symm_fused_markov_step: emitted_out must be ({rows}, {_MARKOV_RANK})"
            )
        if w_se.shape != (3 * _MARKOV_RANK, 2 * _MARKOV_RANK):
            raise ValueError(
                f"symm_fused_markov_step: w_se must be ({3 * _MARKOV_RANK}, {2 * _MARKOV_RANK}), "
                f"got {tuple(w_se.shape)}"
            )
        if h_proj.shape != (rows, 3 * _MARKOV_RANK) or joint_bias.shape != (3 * _MARKOV_RANK,):
            raise ValueError(
                f"symm_fused_markov_step: h_proj/joint_bias must match width {3 * _MARKOV_RANK}"
            )
        if do_exchange:
            if (
                local_pairs.dim() != 2
                or local_pairs.dtype != torch.float32
                or local_pairs.shape[0] < rows
            ):
                raise ValueError(
                    "symm_fused_markov_step: local_pairs must be 2-D fp32 with >= rows"
                )
            if splits <= 0 or local_pairs.shape[1] < 2 * splits:
                raise ValueError(
                    f"symm_fused_markov_step: invalid splits={splits} for {tuple(local_pairs.shape)}"
                )
            if (
                tokens_out.dtype != torch.int32
                or tokens_out.dim() != 2
                or tokens_out.shape[0] < rows
                or not (0 <= write_col < tokens_out.shape[1])
            ):
                raise ValueError(
                    f"symm_fused_markov_step: tokens_out must be 2-D int32 with write_col={write_col} in bounds"
                )


local_argmax_softcap = LocalArgmaxSoftcap()
local_sample_softcap = LocalSampleSoftcap()
rnn_markov_reduce_input = RnnMarkovReduceInput()
rnn_markov_add_local_argmax = RnnMarkovAddLocalArgmax()
symm_pair_exchange_reduce = SymmPairExchangeReduce()
symm_fused_markov_step = SymmFusedMarkovStep()
