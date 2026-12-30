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

from typing import Optional

import numpy as np
import torch
import triton

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels import (
    _dspark_vp_markov_kernels as _kernels,
)
from tensorrt_llm._torch.speculative.vocab_parallel import _LOCAL_BLOCK_V

__all__ = [
    "LocalArgmaxSoftcap",
    "LocalSampleSoftcap",
    "RnnMarkovAddLocalArgmax",
    "RnnMarkovReduceInput",
    "local_argmax_softcap",
    "local_sample_softcap",
    "rnn_markov_add_local_argmax",
    "rnn_markov_reduce_input",
    "softcap_params",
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


class SymmPairExchangeReduce(OpWrapper):
    """Stateless OpWrapper for MNNVL symmetric-memory argmax pair exchange over a workspace handle."""

    ARCHS = frozenset({Arch.SM_103, Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="TP4/TP8 MNNVL multicast exchange returning reduced pair (mode=0)",
            spec=dict(rows=4, splits=8, mode=0),
        ),
        Cell(
            why="TP4/TP8 MNNVL multicast exchange returning int64 argmax token ids (mode=1)",
            spec=dict(rows=4, splits=8, mode=1),
        ),
        Cell(
            why="TP4/TP8 MNNVL multicast exchange storing int32 argmax into column (mode=2)",
            spec=dict(rows=4, splits=8, mode=2),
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
        local_pairs: torch.Tensor,
        splits: int,
        out_pairs: torch.Tensor,
        out_tok: torch.Tensor,
        tokens_i32: torch.Tensor,
        col: int,
        mode: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        del exchange
        rows = local_pairs.shape[0]
        p = local_pairs[:, : 2 * splits].reshape(rows, splits, 2)
        vals = p[:, :, 0]
        idxs = p[:, :, 1].view(torch.int32).to(torch.int64)
        max_vals = vals.max(dim=1, keepdim=True).values
        masked_idxs = torch.where(vals == max_vals, idxs, torch.iinfo(torch.int64).max)
        best_idx = masked_idxs.min(dim=1).values
        best_val = max_vals.squeeze(1)
        pairs_out = out_pairs.clone()
        tok_out = out_tok.clone()
        tok_i32_out = tokens_i32.clone()
        if mode == 0:
            pairs_out[:, 0] = best_val
            pairs_out[:, 1] = best_idx.to(torch.int32).view(torch.float32)
        elif mode == 1:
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
        del exchange, out_pairs, out_tok, tokens_i32
        if local_pairs.dim() != 2 or local_pairs.dtype != torch.float32:
            raise ValueError("symm_pair_exchange_reduce: local_pairs must be 2-D fp32")
        if splits <= 0 or local_pairs.shape[1] < 2 * splits:
            raise ValueError(
                f"symm_pair_exchange_reduce: invalid splits={splits} for shape {tuple(local_pairs.shape)}"
            )
        if mode not in (0, 1, 2):
            raise ValueError(f"symm_pair_exchange_reduce: mode must be 0, 1, or 2, got {mode}")
        if col < 0:
            raise ValueError(f"symm_pair_exchange_reduce: col must be non-negative, got {col}")


class SymmFusedMarkovStep(OpWrapper):
    """Stateless OpWrapper for fused MNNVL pair exchange + Markov embedding/state GEMV + gate."""

    ARCHS = frozenset({Arch.SM_103, Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="DSpark Markov step 0 (anchor token, no exchange)",
            spec=dict(rows=4, rank=16, do_exchange=False),
        ),
        Cell(
            why="DSpark Markov step N (MNNVL multicast exchange + GEMV + gate)",
            spec=dict(rows=4, rank=16, do_exchange=True),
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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del exchange, tokens_out, write_col, state_out, emitted_out
        if do_exchange:
            rows = local_pairs.shape[0]
            p = local_pairs[:, : 2 * splits].reshape(rows, splits, 2)
            vals = p[:, :, 0]
            idxs = p[:, :, 1].view(torch.int32).to(torch.int64)
            max_vals = vals.max(dim=1, keepdim=True).values
            tok = (
                torch.where(vals == max_vals, idxs, torch.iinfo(torch.int64).max).min(dim=1).values
            )
        else:
            tok = anchor_tok.to(torch.int64)
        emb = emb_w[tok.clamp(0, emb_w.shape[0] - 1)].float()
        st = torch.zeros_like(emb) if not do_exchange else state_in.float()
        se = torch.cat((st, emb), dim=-1)
        pre = se @ w_se.float().t() + h_proj.float() + joint_bias.float()
        rank = emb.shape[-1]
        z_g = torch.sigmoid(pre[:, :rank])
        cand = torch.tanh(pre[:, rank : 2 * rank])
        next_state = (1.0 - z_g) * st + z_g * cand
        emitted = pre[:, 2 * rank :]
        return next_state.to(state_in.dtype), emitted.to(h_proj.dtype)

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
        del local_pairs, anchor_tok, tokens_out, write_col, w_se, h_proj, joint_bias, emitted_out
        fn = exchange.compiled_fused_stepn if do_exchange else exchange.compiled_fused_step0
        if fn is None:
            raise ValueError("symm_fused_markov_step: exchange fused kernel is not compiled")
        if splits <= 0:
            raise ValueError(f"symm_fused_markov_step: splits must be positive, got {splits}")
        if not emb_w.is_contiguous():
            raise ValueError("symm_fused_markov_step: emb_w must be contiguous")
        if state_in.shape != state_out.shape:
            raise ValueError("symm_fused_markov_step: state_in and state_out shapes must match")


local_argmax_softcap = LocalArgmaxSoftcap()
local_sample_softcap = LocalSampleSoftcap()
rnn_markov_reduce_input = RnnMarkovReduceInput()
rnn_markov_add_local_argmax = RnnMarkovAddLocalArgmax()
symm_pair_exchange_reduce = SymmPairExchangeReduce()
symm_fused_markov_step = SymmFusedMarkovStep()
