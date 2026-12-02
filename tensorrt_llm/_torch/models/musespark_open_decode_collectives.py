# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Peer-push reduce-scatter and all-gather for the row-sharded decode step of the Muse Spark Open TEP4 layer.

``musespark_open_decode_sequence_parallel`` runs the decode step of 513..1024 rows with the layer's row-wise work on a quarter of
the rows (rank ``r`` owns rows ``[r * m, (r + 1) * m)``, ``m = rows / 4``). Per layer that needs four collectives:

* the attention input all-gather        ``[m, 8192] bf16``          -> ``[rows, 8192]``
* the output projection reduce-scatter ``[rows, 8192] bf16``       -> ``[m, 8192]``
* the MoE input all-gather              NVFP4 rows + scales + top-8 ids and weights of the shard -> every row
* the MoE output reduce-scatter         ``[rows, 4096] bf16``       -> ``[m, 4096]``

and, once per step, the all-gather of the DFlash capture rows and of the final hidden states.

Transport. One fabric (MNNVL) allocation per rank, the unicast mappings of every peer's copy (as ``ce_gather`` uses them). Each
collective is ONE Triton launch of ``ceil(m / rows) x split`` programs; program ``i`` owns tile ``i`` (``rows`` rows, one of ``split`` column slices of
their width) of every owner's block:

1. it stores its tile of the data into the destination rank's receive area (reduce-scatter: the partial rows the owner sums, into
   the owner's slab slot of this source; all-gather: the shard rows into every rank's receive rows, its own included);
2. a block barrier, then a release store of ``1`` to the flag word ``(tile, source)`` of every peer;
3. it polls (acquire loads, system scope) its own three peer flag words of the tile, then a block barrier;
4. (reduce-scatter) it sums the four sources of its tile in rank order, in FP32 from ``+0``, and rounds once to BF16: what the
   attention-side hop and the MNNVL two-shot compute; the owner's own rows are read from its own partial;
5. it resets the three flag words (relaxed stores).

Why this is race-free. A flag word has one writer (the source rank's program of that tile) and one reader (the destination's program
of that tile); the reader resets it after its poll. A receive slot has one writer and one reader per call. Two calls of one kind are
never adjacent: between two reduce-scatters of one kind (or two gathers) lies a collective of another kind that needs data every
rank pushes only after its earlier kernels completed (the reset included), and a peer can only finish that collective after this
rank pushed, so no peer writes a flag word or a slot of call ``n + 1`` before this rank finished call ``n`` (stream order on every
rank). The two per-step gathers (capture and output) use flag sets of their own. Every program publishes before it polls and the
grid is at most 128 programs (fewer than the SMs of the device), so every program of a call is resident on every rank at once.

Default off. Nothing here is reached unless ``MUSESPARK_OPEN_DECODE_SEQUENCE_PARALLEL`` is set.
The two reduce-scatters are the Lamport launches of ``musespark_open_decode_lamport``; the attention-input all-gather is a Lamport
launch as well (BF16 ``-0`` travels as ``+0``).
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import triton
import triton.language as tl


WORLD = 4
HIDDEN = 8192
EXPERT_HIDDEN = 4096
#: Largest step (rows) the transport is sized for: 128 requests at K = 7.
MAX_ROWS = 1024
MAX_SHARD = MAX_ROWS // WORLD
#: Rows and column slices of one program, per kind of collective. A tile is ``ROWS`` rows by one of ``SPLIT`` slices of the row's width; the grid is
#: ``ceil(m / ROWS) x SPLIT`` programs, dispatched in block order on every rank (the tile of a program is waited on only by the same tile of the peers).
GATHER_ROWS, GATHER_SPLIT = 2, 1
MAX_SPLIT = 4
#: int32 words between the flag words of two tiles: the ``WORLD`` source words of a tile and padding.
TILE_FLAG_WORDS = 8
#: Flag tiles per set: enough for one row and one slice per program at the largest split.
MAX_TILES = MAX_SHARD * MAX_SPLIT
FLAG_SET_BYTES = MAX_TILES * TILE_FLAG_WORDS * 4
#: Flag sets (one per kind of collective; see the module docstring).
SET_MOE_GATHER, SET_CAPTURE, SET_OUTPUT = range(3)
FLAG_SETS = 3
#: Bytes per row of the MoE input: NVFP4 values, their scales, eight int32 expert ids and eight FP32 weights.
FP4_ROW_BYTES = EXPERT_HIDDEN // 2
SCALE_ROW_BYTES = EXPERT_HIDDEN // 16
ID_ROW_BYTES = 8 * 4
MOE_ROW_BYTES = FP4_ROW_BYTES + SCALE_ROW_BYTES + 2 * ID_ROW_BYTES
_ALIGN = 2 << 20
#: ``(threads, rows per block)`` of the Lamport reduce-scatter of the output projection, of the experts and of the Lamport gather.
LAMPORT_ATTN = (512, 1)
LAMPORT_MOE = (512, 1)
LAMPORT_GATHER = (256, 1)
#: The sentinel every word of a Lamport receive area holds while no data is in it.
LAMPORT_SENTINEL = -(2**31)


def _round_up(value: int, multiple: int) -> int:
    return -(-value // multiple) * multiple


@triton.jit
def _flag_base(flag0, flag1, flag2, flag3, r):
    return tl.where(r == 0, flag0, tl.where(r == 1, flag1, tl.where(r == 2, flag2, flag3)))


@triton.jit
def _fence_sys(x):
    return tl.inline_asm_elementwise(
        "fence.acq_rel.sys; mov.u32 $0, $1;", "=r,r", [x], dtype=tl.int32, is_pure=False, pack=1
    )


@triton.jit
def _signal_peers(flag0, flag1, flag2, flag3, i, me, TILE_WORDS: tl.constexpr):
    """Every thread fences its stores at system scope, then after a block barrier one thread stores ``1`` to the flag word
    ``(tile i, source me)`` of each of the three other ranks (the three stores are in flight together)."""
    _fence_sys(tl.zeros([128], tl.int32))
    tl.debug_barrier()
    for d in tl.static_range(1, 4):
        base = _flag_base(flag0, flag1, flag2, flag3, (me + d) % 4).to(tl.pointer_type(tl.int32))
        tl.atomic_xchg(base + (i * TILE_WORDS + me), 1, sem="relaxed", scope="sys")


@triton.jit
def _wait_peers(flag0, flag1, flag2, flag3, i, me, TILE_WORDS: tl.constexpr):
    """Wait (acquire loads, system scope, the three polls in flight together) for the flag words ``(tile i, source s)`` of the three other
    sources, then reset them."""
    mine = _flag_base(flag0, flag1, flag2, flag3, me).to(tl.pointer_type(tl.int32))
    w1 = mine + (i * TILE_WORDS + (me + 1) % 4)
    w2 = mine + (i * TILE_WORDS + (me + 2) % 4)
    w3 = mine + (i * TILE_WORDS + (me + 3) % 4)
    a = tl.atomic_add(w1, 0, sem="acquire", scope="sys")
    b = tl.atomic_add(w2, 0, sem="acquire", scope="sys")
    c = tl.atomic_add(w3, 0, sem="acquire", scope="sys")
    while (a * b * c) == 0:
        a = tl.atomic_add(w1, 0, sem="acquire", scope="sys")
        b = tl.atomic_add(w2, 0, sem="acquire", scope="sys")
        c = tl.atomic_add(w3, 0, sem="acquire", scope="sys")
    tl.atomic_xchg(w1, 0, sem="relaxed", scope="sys")
    tl.atomic_xchg(w2, 0, sem="relaxed", scope="sys")
    tl.atomic_xchg(w3, 0, sem="relaxed", scope="sys")


@triton.jit
def _push_segment(
    src,
    recv0,
    recv1,
    recv2,
    recv3,
    off,
    m,
    me,
    row_tile,
    slice_index,
    W: tl.constexpr,
    R: tl.constexpr,
    CH: tl.constexpr,
    SPLIT: tl.constexpr,
):
    """Tile (``row_tile``, ``slice_index``) of this rank's ``[m, W]`` int64-word segment stored to rows ``me * m + j`` of the same segment of every
    receive area (``off`` words into each)."""
    cols = tl.arange(0, CH)
    WS: tl.constexpr = W // SPLIT
    cbase = slice_index * WS
    for r in tl.static_range(R):
        j = row_tile * R + r
        ok = j < m
        for c0 in tl.static_range(0, WS, CH):
            cmask = ok & ((c0 + cols) < WS)
            v = tl.load(src + j.to(tl.int64) * W + cbase + c0 + cols, mask=cmask, other=0)
            for p in tl.static_range(4):
                if p == 0:
                    precv = recv0
                elif p == 1:
                    precv = recv1
                elif p == 2:
                    precv = recv2
                else:
                    precv = recv3
                dst = precv.to(tl.pointer_type(tl.int64))
                tl.store(
                    dst + off + (me * m + j).to(tl.int64) * W + cbase + c0 + cols, v, mask=cmask
                )


@triton.jit(do_not_specialize=["m", "me", "mr"])
def _gather_kernel(
    src0,
    src1,
    src2,
    src3,  # this rank's shard segments, [m, Wk] int64 words each
    recv0,
    recv1,
    recv2,
    recv3,  # device addresses of the four ranks' receive areas
    flag0,
    flag1,
    flag2,
    flag3,
    m,
    me,
    mr,  # rows of one receive segment (MAX_ROWS)
    W0: tl.constexpr,
    W1: tl.constexpr,
    W2: tl.constexpr,
    W3: tl.constexpr,
    R: tl.constexpr,
    CH: tl.constexpr,
    SPLIT: tl.constexpr,
    TILE_WORDS: tl.constexpr,
):
    """Segment ``k`` of rank ``s``'s shard row ``j`` lands in row ``s * m + j`` of segment ``k`` of every receive area (own included);
    segment ``k`` starts ``mr * (W0 + ... + W_{k-1})`` int64 words into a receive area."""
    row_tile = tl.program_id(0)
    slice_index = tl.program_id(1)
    i = row_tile * SPLIT + slice_index  # the tile: flag index
    if W0 > 0:
        _push_segment(
            src0, recv0, recv1, recv2, recv3, mr * 0, m, me, row_tile, slice_index, W0, R, CH, SPLIT
        )
    if W1 > 0:
        _push_segment(
            src1,
            recv0,
            recv1,
            recv2,
            recv3,
            mr * W0,
            m,
            me,
            row_tile,
            slice_index,
            W1,
            R,
            CH,
            SPLIT,
        )
    if W2 > 0:
        _push_segment(
            src2,
            recv0,
            recv1,
            recv2,
            recv3,
            mr * (W0 + W1),
            m,
            me,
            row_tile,
            slice_index,
            W2,
            R,
            CH,
            SPLIT,
        )
    if W3 > 0:
        _push_segment(
            src3,
            recv0,
            recv1,
            recv2,
            recv3,
            mr * (W0 + W1 + W2),
            m,
            me,
            row_tile,
            slice_index,
            W3,
            R,
            CH,
            SPLIT,
        )
    _signal_peers(flag0, flag1, flag2, flag3, i, me, TILE_WORDS)
    _wait_peers(flag0, flag1, flag2, flag3, i, me, TILE_WORDS)
    tl.debug_barrier()


class DecodeCollectives:
    """The receive areas, flags and launches of the row-sharded decode step's collectives (collective ``build``)."""

    def __init__(self, mapping, capture_columns: int = 0) -> None:
        if mapping.tp_size != WORLD or mapping.is_multi_node():
            raise ValueError("the decode collectives serve one tray of four ranks")
        self.mapping = mapping
        self.rank = mapping.tp_rank
        self.capture_columns = int(capture_columns)
        self.built = False
        self.refused: Optional[str] = None
        self.allocated = 0
        self.calls = 0
        self._lamport_kernels = None

    # -- build ---------------------------------------------------------------------------------------------------------------
    def build(self, comm=None) -> None:
        from tensorrt_llm._torch.distributed.ops import (
            _get_mnnvl_workspace_comm,
            _make_mnnvl_mcast_buffer,
            _mnnvl_workspace_all_succeeded,
        )

        if self.built:
            return
        self.built = True
        comm = comm if comm is not None else _get_mnnvl_workspace_comm(self.mapping)
        refusal = "the first step is captured" if torch.cuda.is_current_stream_capturing() else None
        if not _mnnvl_workspace_all_succeeded(comm, refusal is None):
            self.refused = refusal or "another rank refused"
            return
        error: Optional[BaseException] = None
        try:
            sizes = {
                "flags": _round_up(FLAG_SETS * FLAG_SET_BYTES, 4096),
                "attn_gather": MAX_ROWS * HIDDEN * 2,
                "attn_scatter": WORLD * MAX_SHARD * HIDDEN * 2,
                "moe_gather": MAX_ROWS * MOE_ROW_BYTES,
                "moe_scatter": WORLD * MAX_SHARD * EXPERT_HIDDEN * 2,
                "capture": MAX_ROWS * self.capture_columns * 2,
                "output": MAX_ROWS * HIDDEN * 2,
            }
            offsets, cursor = {}, 0
            for name, size in sizes.items():
                offsets[name] = cursor
                cursor += _round_up(size, 4096)
            total = _round_up(cursor, _ALIGN)
            torch.cuda.synchronize()
            free_before = torch.cuda.mem_get_info()[0]
            self._handle = _make_mnnvl_mcast_buffer(
                comm, total, self.mapping, self.mapping.is_multi_node()
            )
            self._offsets = offsets

            def views(name, shape, dtype):
                # ``get_uc_buffer`` takes its offset in elements of ``dtype``.
                element = torch.empty((), dtype=dtype).element_size()
                return [
                    self._handle.get_uc_buffer(p, shape, dtype, offsets[name] // element)
                    for p in range(WORLD)
                ]

            self._flags = views("flags", (FLAG_SETS * FLAG_SET_BYTES // 4,), torch.int32)
            self._attn_gather = views("attn_gather", (MAX_ROWS, HIDDEN), torch.bfloat16)
            self._attn_scatter = views(
                "attn_scatter", (WORLD * MAX_SHARD * HIDDEN,), torch.bfloat16
            )
            self._moe_gather_raw = views("moe_gather", (MAX_ROWS * MOE_ROW_BYTES,), torch.uint8)
            self._moe_scatter = views(
                "moe_scatter", (WORLD * MAX_SHARD * EXPERT_HIDDEN,), torch.bfloat16
            )
            self._capture = (
                views("capture", (MAX_ROWS, self.capture_columns), torch.bfloat16)
                if self.capture_columns
                else None
            )
            self._output = views("output", (MAX_ROWS, HIDDEN), torch.bfloat16)
            self._flags[self.rank].zero_()
            self._addr = {
                "attn_gather": [t.data_ptr() for t in self._attn_gather],
                "attn_scatter": [t.data_ptr() for t in self._attn_scatter],
                "moe_gather": [t.data_ptr() for t in self._moe_gather_raw],
                "moe_scatter": [t.data_ptr() for t in self._moe_scatter],
                "capture": [t.data_ptr() for t in self._capture] if self._capture else None,
                "output": [t.data_ptr() for t in self._output],
            }
            base = [t.data_ptr() for t in self._flags]
            self._flag_addr = [[b + s * FLAG_SET_BYTES for b in base] for s in range(FLAG_SETS)]
            self._build_lamport()
            torch.cuda.synchronize()
            self.allocated = max(0, free_before - torch.cuda.mem_get_info()[0])
        except Exception as exc:  # noqa: BLE001 - every failure must reach the agreement below
            error = exc
        if not _mnnvl_workspace_all_succeeded(comm, error is None):
            self.refused = f"the buffers could not be allocated: {error!r}"
            return

    def _build_lamport(self) -> None:
        """The Lamport reduce-scatter kernels of this rank, and the sentinel in every word of this rank's two scatter areas (before the
        agreement that ends ``build``, so no peer stores into an area that is not armed yet)."""
        from tensorrt_llm._torch.models import musespark_open_decode_lamport as lamport

        kernels = lamport.DecodeLamportKernels(
            torch.cuda.current_device(),
            self.rank,
            attn=LAMPORT_ATTN,
            moe=LAMPORT_MOE,
            gather=LAMPORT_GATHER,
        )
        areas = [self._attn_scatter, self._moe_scatter, self._attn_gather]
        for area in areas:
            area[self.rank].view(torch.int32).fill_(LAMPORT_SENTINEL)
        self._lamport_kernels = kernels

    @property
    def ready(self) -> bool:
        return self.built and self.refused is None

    def accepts_rows(self, rows: int) -> bool:
        """Whether a step of ``rows`` rows can run on this transport (the Lamport blocks take whole rows of the shard)."""
        shard = rows // WORLD
        if shard % self._lamport_kernels.rows_per_block_gather():
            return False
        return all(
            shard % self._lamport_kernels.rows_per_block(kind) == 0 for kind in ("attn", "moe")
        )

    # -- launches ------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _grid(shard: int, rows: int, split: int) -> Tuple[int, int]:
        return (-(-shard // rows), split)

    def _scatter(self, x: torch.Tensor, area: str, width: int) -> torch.Tensor:
        rows = x.shape[0]
        shard = rows // WORLD
        out = torch.empty((shard, width), dtype=torch.bfloat16, device=x.device)
        slab = self._addr[area]
        kind = "attn" if width == HIDDEN else "moe"
        clear = clear_vectors = 0
        if kind == "attn":
            clear, clear_vectors = self._addr["attn_gather"][self.rank], rows * (HIDDEN // 8)
        self._lamport_kernels.reduce_scatter(
            kind, x, out, tuple(slab), shard, clear=clear, clear_vectors=clear_vectors
        )
        self.calls += 1
        return out

    def attn_scatter(self, partial: torch.Tensor) -> torch.Tensor:
        """``[rows, 8192]`` bf16 partial sums -> this rank's ``[rows / 4, 8192]`` rows of their sum."""
        return self._scatter(partial.contiguous(), "attn_scatter", HIDDEN)

    def moe_scatter(self, partial: torch.Tensor) -> torch.Tensor:
        """``[rows, 4096]`` bf16 partial sums -> this rank's ``[rows / 4, 4096]`` rows of their sum."""
        return self._scatter(partial.contiguous(), "moe_scatter", EXPERT_HIDDEN)

    def _gather(
        self,
        segments: List[torch.Tensor],
        area: str,
        flag_set: int,
        row_words: List[int],
        num_warps: int = 8,
        split: int = 1,
    ) -> None:
        shard = segments[0].shape[0]
        padded = list(segments) + [segments[0]] * (4 - len(segments))
        words = list(row_words) + [0] * (4 - len(row_words))
        _gather_kernel[self._grid(shard, GATHER_ROWS, split)](
            *padded,
            *self._addr[area],
            *self._flag_addr[flag_set],
            shard,
            self.rank,
            MAX_ROWS,
            W0=words[0],
            W1=words[1],
            W2=words[2],
            W3=words[3],
            R=GATHER_ROWS,
            CH=min(max(words) // split, 2048),
            SPLIT=split,
            TILE_WORDS=TILE_FLAG_WORDS,
            num_warps=num_warps,
        )
        self.calls += 1

    def attn_gather(self, shard: torch.Tensor) -> torch.Tensor:
        """This rank's ``[m, 8192]`` bf16 rows -> every rank's ``[4 m, 8192]`` (a view of the receive area, valid until the next call)."""
        rows = shard.shape[0] * WORLD
        self._lamport_kernels.gather_attn(
            shard.contiguous(), tuple(self._addr["attn_gather"]), shard.shape[0]
        )
        self.calls += 1
        return self._attn_gather[self.rank][:rows]

    def moe_gather(
        self, fp4: torch.Tensor, scales: torch.Tensor, selected: torch.Tensor, weights: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """The shard's NVFP4 rows, scales and top-8 ids and weights -> every row, as views of the receive area.

        Returns ``(fp4 [4 m, 2048] u8, scales [4 m, 256] u8, selected [4 m, 8] i32, weights [4 m, 8] f32)``."""
        shard = fp4.shape[0]
        rows = shard * WORLD
        segments = [
            fp4.reshape(shard, -1).contiguous().view(torch.int64),
            scales.reshape(shard, -1).contiguous().view(torch.int64),
            selected.contiguous().view(torch.int64),
            weights.contiguous().view(torch.int64),
        ]
        self._gather(
            segments,
            "moe_gather",
            SET_MOE_GATHER,
            [FP4_ROW_BYTES // 8, SCALE_ROW_BYTES // 8, ID_ROW_BYTES // 8, ID_ROW_BYTES // 8],
            num_warps=4,
        )
        raw = self._moe_gather_raw[self.rank]
        o_fp4 = 0
        o_sc = MAX_ROWS * FP4_ROW_BYTES
        o_id = o_sc + MAX_ROWS * SCALE_ROW_BYTES
        o_wt = o_id + MAX_ROWS * ID_ROW_BYTES
        return (
            raw[o_fp4 : o_fp4 + rows * FP4_ROW_BYTES].view(rows, FP4_ROW_BYTES),
            raw[o_sc : o_sc + rows * SCALE_ROW_BYTES].view(rows, SCALE_ROW_BYTES),
            raw[o_id : o_id + rows * ID_ROW_BYTES].view(torch.int32).view(rows, 8),
            raw[o_wt : o_wt + rows * ID_ROW_BYTES].view(torch.float32).view(rows, 8),
        )

    def capture_gather(self, shard: torch.Tensor) -> torch.Tensor:
        """The shard's ``[m, capture_columns]`` bf16 capture rows -> every row (view of the receive area)."""
        rows = shard.shape[0] * WORLD
        self._gather(
            [shard.contiguous().view(torch.int64)],
            "capture",
            SET_CAPTURE,
            [self.capture_columns // 4],
            split=GATHER_SPLIT,
        )
        return self._capture[self.rank][:rows]

    def output_gather(self, shard: torch.Tensor) -> torch.Tensor:
        """The shard's ``[m, 8192]`` bf16 final hidden states -> every row (view of the receive area)."""
        rows = shard.shape[0] * WORLD
        self._gather(
            [shard.contiguous().view(torch.int64)],
            "output",
            SET_OUTPUT,
            [HIDDEN // 4],
            split=GATHER_SPLIT,
        )
        return self._output[self.rank][:rows]
