# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The parts of a KDA layer's core in a step with context rows that run inside the breakable prefill CUDA graph:
the step's row and request counts are read on the device (``bounds``: context rows, live rows, context requests),
so the launches are fixed by the graph's bucket.

- ``kda_reset_fresh_rows`` zeroes the state rows of the step's fresh context requests, as
  ``reset_recurrent_state_rows`` on the context requests' slots does;
- ``kda_mixed_epilogue`` writes the gated output norm of the context rows (the computation and launch layout of
  ``rms_norm_gated_token_major``) and zeroes the padding rows;
- ``kda_commit_conv_windows`` copies the context requests' conv windows into the verify replay caches, as
  ``copy_kda_replay_conv_window`` does.

Each writes what the op it stands in for writes, bit for bit, wherever the device counts say the rows and requests
are; nothing else.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

#: Elements of a state row, or (channel, tap) pairs of a conv window, one program handles.
_BLOCK = 1024
#: Rows per program and warps of the epilogue: those of ``rms_norm_gated_token_major``'s kernel, whose
#: reduction order the epilogue keeps.
_NORM_ROWS = 4
_NORM_WARPS = 4


def bounds_values(num_ctx_tokens: int, num_rows: int, num_contexts: int) -> list[int]:
    """The ``bounds`` entries the ops read: context rows, live rows (context and generation), context requests."""
    return [num_ctx_tokens, num_rows, num_contexts, 0]


@triton.jit
def _reset_fresh_rows_kernel(
    STATE,
    SLOTS,
    HAS_INIT,
    BOUNDS,
    slot_stride,
    num_slots,
    ROW: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    in_row = offsets < ROW
    num_contexts = tl.load(BOUNDS + 2)
    for request in range(num_contexts):
        slot = tl.load(SLOTS + request).to(tl.int64)
        fresh = tl.load(HAS_INIT + request).to(tl.int32) == 0
        valid = fresh & (slot >= 0) & (slot < num_slots)
        tl.store(STATE + slot * slot_stride + offsets, 0.0, mask=in_row & valid)


@triton.jit
def _mixed_epilogue_kernel(
    X,
    Y,
    W,
    Z,
    BOUNDS,
    stride_x_row,
    stride_y_row,
    stride_z_tok,
    eps,
    N: tl.constexpr,
    ROWS: tl.constexpr,
    HEADS_PER_TOK: tl.constexpr,
):
    """Rows of tokens below ``BOUNDS[0]``: ``rmsnorm(x) * w * sigmoid(z)`` with the operations of
    ``_rms_norm_gated_fwd_multirow_kernel``; rows of tokens from ``BOUNDS[1]``: zero; the rows between: untouched."""
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    norm_rows = tl.load(BOUNDS) * HEADS_PER_TOK
    live_rows = tl.load(BOUNDS + 1) * HEADS_PER_TOK
    first = tl.program_id(0) * ROWS
    if (first >= norm_rows) & (first + ROWS <= live_rows):
        return
    norm = rows < norm_rows
    cols = tl.arange(0, N)
    mask2d = norm[:, None]
    w = tl.load(W + cols).to(tl.float32)
    x_off = rows[:, None].to(tl.int64) * stride_x_row + cols[None, :]
    x = tl.load(X + x_off, mask=mask2d, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=1) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    y = x * rstd[:, None] * w[None, :]
    tok = rows // HEADS_PER_TOK
    head = rows % HEADS_PER_TOK
    z_off = tok[:, None].to(tl.int64) * stride_z_tok + head[:, None] * N + cols[None, :]
    z = tl.load(Z + z_off, mask=mask2d, other=0.0).to(tl.float32)
    y *= tl.sigmoid(z)
    y = tl.where(mask2d, y, 0.0)
    y_off = rows[:, None].to(tl.int64) * stride_y_row + cols[None, :]
    tl.store(Y + y_off, y.to(Y.dtype.element_ty), mask=(norm | (rows >= live_rows))[:, None])


@triton.jit
def _commit_conv_windows_kernel(
    CONV,
    Q_CACHE,
    K_CACHE,
    V_CACHE,
    SLOTS,
    REPLAY,
    BOUNDS,
    conv_stride_slot,
    conv_stride_dim,
    conv_stride_window,
    cache_stride_slot,
    cache_stride_dim,
    cache_stride_window,
    PROJECTION_SIZE: tl.constexpr,
    COMMITTED: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < PROJECTION_SIZE * COMMITTED
    dim = offsets // COMMITTED
    window = offsets % COMMITTED
    section = PROJECTION_SIZE * conv_stride_dim
    num_contexts = tl.load(BOUNDS + 2)
    for request in range(num_contexts):
        slot = tl.load(SLOTS + request).to(tl.int64)
        replay = tl.load(REPLAY + request).to(tl.int64)
        src = CONV + slot * conv_stride_slot + dim * conv_stride_dim + window * conv_stride_window
        dst = replay * cache_stride_slot + dim * cache_stride_dim + window * cache_stride_window
        tl.store(Q_CACHE + dst, tl.load(src, mask=mask), mask=mask)
        tl.store(K_CACHE + dst, tl.load(src + section, mask=mask), mask=mask)
        tl.store(V_CACHE + dst, tl.load(src + 2 * section, mask=mask), mask=mask)


def _read_bounds(bounds: torch.Tensor) -> tuple[int, int, int]:
    c, n, num_contexts = (int(v) for v in bounds[:3].tolist())
    return c, n, num_contexts


class KdaResetFreshRows(OpWrapper):
    """Zero ``state_pool[slots[r]]`` for each context request ``r < bounds[2]`` with ``has_init[r]`` false; one
    launch, fixed by the pool's row size.

    Args:
        state_pool: ``[slots, H, 128, 128]`` V-first pool, each row contiguous, the slot stride free.
        slots: int32 ``[>= B]`` context requests' slots (``B = bounds[2]``); out-of-range slots are skipped.
        has_init: bool ``[>= B]``.
        bounds: int32 ``[>= 3]`` on the device (``bounds_values``).
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="three context requests, two fresh, of a longer slot list: only the counted fresh rows zeroed",
            spec=dict(pool=8, slots=(5, 2, 7, 1), has_init=(False, True, False, False), contexts=3),
        ),
        Cell(
            why="no context request: nothing written",
            spec=dict(pool=4, slots=(1, 2), has_init=(False, False), contexts=0),
        ),
    )
    note = """
    The rows reset_recurrent_state_rows zeroes for the context requests' slots
    and flags, read through the device counts: zeros, nothing else. Slots
    outside [0, slots) are skipped. Graph-capturable; Triton compiles once per
    row size.
    """

    def __call__(
        self,
        state_pool: torch.Tensor,
        slots: torch.Tensor,
        has_init: torch.Tensor,
        bounds: torch.Tensor,
    ) -> None:
        row = state_pool[0].numel()
        with torch.cuda.device(state_pool.device.index):
            _reset_fresh_rows_kernel[(triton.cdiv(row, _BLOCK),)](
                state_pool,
                slots,
                has_init,
                bounds,
                state_pool.stride(0),
                state_pool.shape[0],
                ROW=row,
                BLOCK=_BLOCK,
            )

    def reference(
        self,
        state_pool: torch.Tensor,
        slots: torch.Tensor,
        has_init: torch.Tensor,
        bounds: torch.Tensor,
    ) -> torch.Tensor:
        """``state_pool`` as the call leaves it; mutates nothing."""
        pool = state_pool.clone()
        _, _, num_contexts = _read_bounds(bounds)
        for slot, keep in zip(slots[:num_contexts].tolist(), has_init[:num_contexts].tolist()):
            if not keep and 0 <= slot < pool.shape[0]:
                pool[slot] = 0
        return pool

    def is_valid(
        self,
        state_pool: torch.Tensor,
        slots: torch.Tensor,
        has_init: torch.Tensor,
        bounds: torch.Tensor,
    ) -> None:
        assert state_pool[0].is_contiguous(), "each state row must be contiguous"
        _, _, num_contexts = _read_bounds(bounds)
        assert slots.shape[0] >= num_contexts and has_init.shape[0] >= num_contexts, (
            "slots and has_init must hold every counted context request"
        )


class KdaMixedEpilogue(OpWrapper):
    """The KDA output of a breakable-graph step's rows, completed in the graph: for tokens ``t < bounds[0]`` (the
    context rows) ``out = rmsnorm(x) * weight * sigmoid(z)`` per head, for tokens ``t >= bounds[1]`` (padding)
    zero; the rows between (the generation rows, which the verify wrote) are left alone. One launch over all rows.

    Args:
        x: ``[T * H, N]`` bf16 raw recurrence rows with a unit column stride.
        z: ``[T, H, N]`` gate whose ``(H, N)`` block is dense per token.
        weight: ``[N]`` bf16, the output norm's weight.
        eps: the norm's epsilon.
        bounds: int32 ``[>= 2]`` on the device (``bounds_values``).
        out: ``[T * H, N]`` bf16 rows with a unit column stride, written where described.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="a 256-row bucket: 100 context rows, 40 verify rows, padding",
            spec=dict(tokens=256, heads=16, context=100, live=140),
        ),
        Cell(
            why="context rows only, no padding",
            spec=dict(tokens=128, heads=16, context=128, live=128),
        ),
        Cell(
            why="one context row and one verify window, the rest padding",
            spec=dict(tokens=128, heads=16, context=1, live=5),
        ),
    )
    note = """
    Context rows: the operations, the four-row program layout and the warp count
    of rms_norm_gated_token_major's kernel (sigmoid gate, no fp8 output), so the
    rows equal that op's bit for bit. Padding rows: zeros. Rows in between are not
    written. Graph-capturable; Triton compiles once per width and head count.
    """

    def __call__(
        self,
        x: torch.Tensor,
        z: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        bounds: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        rows, width = x.shape
        with torch.cuda.device(x.device.index):
            _mixed_epilogue_kernel[(triton.cdiv(rows, _NORM_ROWS),)](
                x,
                out,
                weight,
                z,
                bounds,
                x.stride(0),
                out.stride(0),
                z.stride(0),
                eps,
                N=width,
                ROWS=_NORM_ROWS,
                HEADS_PER_TOK=z.shape[1],
                num_warps=_NORM_WARPS,
            )

    def reference(
        self,
        x: torch.Tensor,
        z: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        bounds: torch.Tensor,
        out: torch.Tensor,
    ) -> torch.Tensor:
        """``out`` as the call leaves it; mutates nothing. The norm in fp32, one rounding."""
        c, n, _ = _read_bounds(bounds)
        heads = z.shape[1]
        result = out.clone()
        xf = x[: c * heads].float()
        y = xf / torch.sqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * weight.float()
        y = y * torch.sigmoid(z[:c].float().reshape(c * heads, -1))
        result[: c * heads] = y.to(out.dtype)
        result[n * heads :] = 0
        return result

    def is_valid(
        self,
        x: torch.Tensor,
        z: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        bounds: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        rows, width = x.shape
        assert width & (width - 1) == 0 and width <= 256, (
            "the row width must be a power of two up to 256"
        )
        assert z.shape[0] * z.shape[1] == rows and z.shape[2] == width, (
            "z must be [tokens, heads, N]"
        )
        assert rows % _NORM_ROWS == 0, f"the rows must fill {_NORM_ROWS}-row programs"
        assert x.stride(-1) == 1 and out.stride(-1) == 1, "x's and out's columns must be contiguous"
        assert z.stride(2) == 1 and z.stride(1) == width, (
            "z's (heads, N) block must be dense per token"
        )
        c, n, _ = _read_bounds(bounds)
        assert 0 <= c <= n <= z.shape[0], f"bounds ({c}, {n}) must lie in the {z.shape[0]} tokens"


class KdaCommitConvWindows(OpWrapper):
    """Seed the verify replay conv caches of the context requests ``r < bounds[2]``: the live pool's three-tap
    window of slot ``slots[r]`` (``[q | k | v]`` sections) goes to replay row ``replay_slots[r]`` of the q, k and v
    caches. One launch, fixed by the channel count.

    Args:
        conv_pool: ``[slots, 3D, 3]`` live conv pool.
        q_cache, k_cache, v_cache: ``[replay_slots, D, >= 3]`` replay conv caches sharing one layout.
        slots, replay_slots: int32 ``[>= B]`` context requests' slots and replay slots (``B = bounds[2]``).
        bounds: int32 ``[>= 3]`` on the device (``bounds_values``).
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="two context requests of a longer slot list into a separate replay pool",
            spec=dict(pool=6, replay_pool=5, slots=(4, 1, 0), replay=(2, 0, 4), contexts=2, spec=3),
        ),
        Cell(
            why="replay caches sharing the pool's slots, MTP-4 windows",
            spec=dict(pool=6, replay_pool=6, slots=(3, 5), replay=(3, 5), contexts=2, spec=4),
        ),
    )
    note = """
    Raw copies of the windows copy_kda_replay_conv_window copies for the context
    requests' slots, read through the device count; nothing else is written.
    Graph-capturable; Triton compiles once per channel count and window.
    """

    def __call__(
        self,
        conv_pool: torch.Tensor,
        q_cache: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        slots: torch.Tensor,
        replay_slots: torch.Tensor,
        bounds: torch.Tensor,
    ) -> None:
        projection = conv_pool.shape[1] // 3
        committed = conv_pool.shape[2]
        # The pools are views of the cache manager's storage; launch on their device's context,
        # as the replay window copy of the cache manager does.
        with torch.cuda.device(conv_pool.device.index):
            _commit_conv_windows_kernel[(triton.cdiv(projection * committed, _BLOCK),)](
                conv_pool,
                q_cache,
                k_cache,
                v_cache,
                slots,
                replay_slots,
                bounds,
                conv_pool.stride(0),
                conv_pool.stride(1),
                conv_pool.stride(2),
                q_cache.stride(0),
                q_cache.stride(1),
                q_cache.stride(2),
                PROJECTION_SIZE=projection,
                COMMITTED=committed,
                BLOCK=_BLOCK,
            )

    def reference(
        self,
        conv_pool: torch.Tensor,
        q_cache: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        slots: torch.Tensor,
        replay_slots: torch.Tensor,
        bounds: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``(q_cache, k_cache, v_cache)`` as the call leaves them; mutates nothing."""
        _, _, num_contexts = _read_bounds(bounds)
        projection, committed = conv_pool.shape[1] // 3, conv_pool.shape[2]
        caches = [q_cache.clone(), k_cache.clone(), v_cache.clone()]
        for slot, replay in zip(
            slots[:num_contexts].tolist(), replay_slots[:num_contexts].tolist()
        ):
            for part, cache in enumerate(caches):
                cache[replay, :, :committed] = conv_pool[
                    slot, part * projection : (part + 1) * projection
                ]
        return tuple(caches)

    def is_valid(
        self,
        conv_pool: torch.Tensor,
        q_cache: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        slots: torch.Tensor,
        replay_slots: torch.Tensor,
        bounds: torch.Tensor,
    ) -> None:
        assert conv_pool.ndim == 3 and conv_pool.shape[1] % 3 == 0, (
            "the conv pool must be [slots, 3D, W - 1]"
        )
        assert all(c.stride() == q_cache.stride() for c in (k_cache, v_cache)), (
            "the replay caches must share one layout: the kernel addresses all three with q_cache's strides"
        )
        assert q_cache.shape[2] >= conv_pool.shape[2], (
            "the replay caches must hold the committed window"
        )
        _, _, num_contexts = _read_bounds(bounds)
        assert slots.shape[0] >= num_contexts and replay_slots.shape[0] >= num_contexts


kda_reset_fresh_rows = KdaResetFreshRows()
kda_mixed_epilogue = KdaMixedEpilogue()
kda_commit_conv_windows = KdaCommitConvWindows()
