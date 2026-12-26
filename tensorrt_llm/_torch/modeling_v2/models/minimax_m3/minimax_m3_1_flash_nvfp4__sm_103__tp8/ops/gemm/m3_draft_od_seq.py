# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Decode GEMV of the DSpark drafter's row-parallel projections (o_proj, down_proj) in cuBLAS's summation order, with an
optional push of its rows into the drafter's multicast all-reduce.

`y[M, N] = x[M, K] @ W[N, K]^T` for M <= 8 bf16 rows and K in {1024, 1536}. cuBLAS serves these shapes with
`nvjet_sm103_tst_64x8_64x16_4x1_v_bz_TNT`: no split-K, one fp32 accumulator per output fed by k16 MMA steps in K
order from zero. This ModelCore's `minimax_m31_tp8_draft_od_seq` (`csrc/draftOdSeqSm103.cu`) issues the same steps
(`mma.sync` m16n8k16 bf16 -> fp32, one accumulator, k ascending), so every output is cuBLAS's bit for bit. Inside one
MMA step the 16 k may be permuted (the same way on both operands): lane (g, t) takes k 4t..4t+3 of the step as fragment
k {2t, 2t+1, 2t+8, 2t+9}, which gives 8-byte fragment loads.

One warp (one CTA) per 16 output columns. Its weight rows are bulk-copied into shared memory before the grid dependency
wait (one copy per row), so they stream while the predecessor runs; the activation follows the wait (cp.async, two
halves).

`push` (the drafter's fused all-reduce + norm, `m3_mc_allreduce_b1`): the bf16 rows also go straight into every
rank's exchange slot of the all-reduce that follows (multicast address, the call parity of the all-reduce's CTA
`token * 8 + column slice`, read after the grid wait; -0.0 halves canonicalized as the all-reduce's own push does),
which then runs with `prepushed = 2`. Dependents are released after the pushes.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch

from tensorrt_llm.logger import logger

from ... import native_ops

MAX_ROWS = 8  # capacity: fixed: the MMA's token columns (n8)
KS = (1024, 1536)  # capacity: fixed: compiled K (drafter o_proj / down_proj shards at TP8)


def serves(n: int, k: int, m: int) -> bool:
    """Whether an [m, k] x [n, k]^T call has a compiled kernel."""
    return 1 <= m <= MAX_ROWS and n % 128 == 0 and k in KS


def gemv(
    x: torch.Tensor,
    weight: torch.Tensor,
    use_pdl: bool = True,
    out: Optional[torch.Tensor] = None,
    push: Optional[Tuple[int, torch.Tensor, int, int, int]] = None,
) -> Optional[torch.Tensor]:
    """`x @ weight^T` in cuBLAS's order for bf16 `x` [M <= 8, K] (contiguous) and a bf16 `weight` [N, K]
    (contiguous). `push`: (multicast exchange address, call flags, rank, world, max tokens) of the all-reduce that
    follows. Returns bf16 [M, N], or None when the call is not served.
    """
    if (
        x.dtype != torch.bfloat16
        or x.dim() != 2
        or not x.is_contiguous()
        or x.data_ptr() % 16 != 0
        or weight.dtype != torch.bfloat16
        or weight.dim() != 2
        or not weight.is_contiguous()
        or weight.data_ptr() % 16 != 0
        or weight.shape[1] != x.shape[1]
        or not serves(weight.shape[0], x.shape[1], x.shape[0])
    ):
        return None
    y = (
        out
        if out is not None
        else torch.empty(x.shape[0], weight.shape[0], dtype=torch.bfloat16, device=x.device)
    )
    if push is None:
        native_ops.minimax_m31_tp8_draft_od_seq(x, weight, y, bool(use_pdl), None, 0, 0, 1, 8)
    else:
        ws_mc, flags, rank, world, maxt = push
        native_ops.minimax_m31_tp8_draft_od_seq(
            x, weight, y, bool(use_pdl), flags, int(ws_mc), int(rank), int(world), int(maxt)
        )
    return y


# The rows this process pushed into the next all-reduce and not yet handed to it: (data_ptr, rows, cols) of the GEMV's
# output, set by the routed forward and taken by `take_pushed` (the drafter's all-reduce op), which then runs the
# all-reduce with `prepushed = 2`. Set and taken on the host while the step is issued (eager or captured).
_PUSHED: list = [None]
_TAKEN: set = set()


def _log_once(what: str) -> None:
    if what not in _TAKEN:
        _TAKEN.add(what)
        logger.info(f"[M3 dispatch] {what}")


def take_pushed(partial: torch.Tensor) -> int:
    """The `prepushed` mode for the all-reduce of `partial`: 2 when the GEMV that produced it pushed its rows into
    the exchange, else 0. Raises if pushed rows are pending for another tensor (their slots would go unread).
    """
    pend = _PUSHED[0]
    if pend is None:
        return 0
    _PUSHED[0] = None
    if pend != (partial.data_ptr(), partial.shape[0], partial.shape[-1]):
        raise RuntimeError("the drafter all-reduce after a pushing GEMV got another operand")
    return 2


def _push_target(mapping, rows: int, hidden: int):
    """The push operands of the drafter all-reduce an [rows, hidden] partial goes to, or None when that all-reduce
    would not take a prepushed call (it then loads and pushes the rows itself). Mirrors the checks of
    `m3_mc_allreduce_b1.m3_mc_allreduce_norm_ordered`; the same on every rank.
    """
    from .. import m3_mc_allreduce

    if not 1 <= rows <= min(MAX_ROWS, m3_mc_allreduce.max_rows()):
        return None
    ws = m3_mc_allreduce.get_workspace(mapping, hidden)
    if ws is None:
        return None
    bucket = m3_mc_allreduce._bucket(ws, rows)
    if bucket is None or bucket.hidden != hidden:
        return None
    flags = bucket.flags_for(8)
    if flags is None:
        return None
    return (bucket.mc.data_ptr(), flags, bucket.rank, bucket.world_size, bucket.max_tokens)


def _projections(draft_model):
    for layer in getattr(getattr(draft_model, "model", None), "layers", []) or []:
        for lin in (
            getattr(getattr(layer, "self_attn", None), "o_proj", None),
            getattr(getattr(layer, "mlp", None), "down_proj", None),
        ):
            if lin is not None:
                yield lin


def route(draft_model, mapping, use_pdl: bool, push: bool) -> int:
    """Route each drafter o_proj / down_proj call that leaves its partial sum to the fused all-reduce + norm
    (`all_reduce_params.enable_allreduce` False) with at most 8 bf16 rows to this GEMV (cuBLAS's bits); every other
    call runs the Linear unchanged. `push`: also push the rows into that all-reduce, which `take_pushed` then tells
    to skip its own load and push. Returns how many projections were routed.
    """
    n_routed = 0
    for lin in _projections(draft_model):
        weight = getattr(lin, "weight", None)
        if (
            weight is None
            or getattr(lin, "bias", None) is not None
            or getattr(lin, "_m31_od_seq", None) is not None
            or getattr(lin, "_locality_domain_weight_shards", None) is not None
            or weight.dtype != torch.bfloat16
            or weight.dim() != 2
            or not weight.is_contiguous()
            or not serves(weight.shape[0], weight.shape[1], 1)
        ):
            continue
        w = weight.data
        original = lin.forward
        hidden = weight.shape[0]

        def forward(
            input,
            *,
            all_reduce_params=None,
            lora_params=None,
            layer_idx=None,
            _o=original,
            _w=w,
            _n=hidden,
        ):
            if (
                all_reduce_params is not None
                and not all_reduce_params.enable_allreduce
                and not lora_params
                and isinstance(input, torch.Tensor)
                and input.dim() == 2
                and 1 <= input.shape[0] <= MAX_ROWS
            ):
                tgt = _push_target(mapping, input.shape[0], _n) if push else None
                if tgt is not None and _PUSHED[0] is not None:
                    raise RuntimeError(
                        "a pushing drafter GEMV ran before the previous push was reduced"
                    )
                out = gemv(input, _w, use_pdl, push=tgt)
                if out is not None:
                    if tgt is not None:
                        _PUSHED[0] = (out.data_ptr(), out.shape[0], out.shape[1])
                    _log_once(
                        f"drafter o_proj / down_proj in cuBLAS's order ({input.shape[0]} rows"
                        f"{', pushed into the all-reduce' if tgt is not None else ''})"
                    )
                    return out
            return _o(
                input,
                all_reduce_params=all_reduce_params,
                lora_params=lora_params,
                layer_idx=layer_idx,
            )

        lin._m31_od_seq = w
        lin.forward = forward
        n_routed += 1
    return n_routed


__all__ = ["gemv", "route", "serves", "take_pushed", "MAX_ROWS"]
