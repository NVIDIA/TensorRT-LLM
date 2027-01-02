# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The routed experts of a prefill step on a grouped block-FP8 GEMM with the checkpoint's scales.

The GEMMs are ``grouped_blockwise_fp8_gemm``: the persistent CuTe DSL blockwise kernel with
each 128-row tile mapped to its expert by a device table, FP32 1 x 128 activation and
128 x 128 weight scales as the checkpoint stores them. On these shapes it runs FC1 and FC2
in about two thirds of the TRTLLM-Gen FP8 MoE's time.

The launches, for ``T`` rows and top-8 routing:

* ``topk`` (``route`` or ``route_rows``): sigmoid scores in the TRTLLM-Gen routing kernel's
  form, FP32 correction bias, top-8 (ties to the lower expert index; a NaN score ranks below
  every number), normalization and the routed scaling factor, one program per row.
  ``route_rows`` packs each row's route into ``ROUTE_WORDS`` 32-bit words (the eight expert ids,
  then their eight weights), the form a sequence-parallel step routes its own rows in and
  gathers in place of the router logits. A row at or past a device count of live rows gets
  the expert id ``E`` and no experts: the padding rows of a graph bucket.
* Count the routed pairs by expert, then scan the tile counts to produce both the
  128-aligned segment starts and the expert of each 128-row tile. Tiles past the last
  segment keep -1 and the GEMMs skip them. The buffers hold up to ``8 T + 127 E`` rows,
  rounded up to a tile.
* ``place``: takes each (row, slot) pair's destination row in its expert's segment with an
  atomic increment and records the source row of every destination row (-1 for a pair
  without an expert).
* FC1: ``grouped_blockwise_fp8_gemm_gathered``, which loads each tile's rows from ``x``
  through the source-row table (TMA ``gather4``) instead of a permuted copy. Up to a step size
  (``_gemm_plan``), FC1 and FC2 store only the 32-row slabs of a tile that hold routed pairs.
* ``act``: clamped SwiGLU of the ``[up; gate]`` product, then the 1 x 128 FP8 quantization
  of the intermediate (scale ``amax / 448``).
* FC2: ``grouped_blockwise_fp8_gemm`` on the intermediate, already in segment order.
* ``combine``: each row's weighted sum of its eight slots, added to ``addend`` (the shared
  expert's output) in FP32 and stored as BF16; the slots of a row without experts read a zero
  row with weight 0, so it stores ``addend``.

A row's output depends only on its own route, so a padding row that skips its experts leaves
every other row's output bit for bit as it was. The GEMM tactics and stores depend on the step's
row count (``_gemm_plan``). The Triton kernels take the row count only through the pair count,
which they do not specialize on, so one compilation serves every step.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
import triton.language.extra.libdevice as tldevice

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul

from .fp8_block_scale_moe_runner import dequantize_block_weight
from .grouped_blockwise_gemm import grouped_blockwise_fp8_gemm, grouped_blockwise_fp8_gemm_gathered

_TOPK = 8
_ALIGN = 128
_ACT_ROWS = 4
_COUNT_BLOCK = 2048
_PLACE_BLOCK = 256

#: 32-bit words of a packed route (``route_rows``): the eight expert ids (Int32), then their
#: eight weights (FP32).
ROUTE_WORDS = 2 * _TOPK

#: Grouped GEMM tactics (``grouped_blockwise_gemm``) for steps of up to this many rows; larger
#: steps take the kernels' defaults. Measured on 4x GB300 at the capture buckets with a
#: log-normal expert popularity: FC1 on clusters of four CTAs (36 clusters, 144 SMs) is 2-9%
#: faster than on clusters of eight (120 SMs) up to 8,192 rows and ties above; FC2 on clusters
#: of four is 3-12% faster than clusters of two up to 3,072 rows and 4-10% slower above.
_FC1_SMALL_ROWS = 8192
_FC1_SMALL_TACTIC = (False, (128, 128), (1, 4), False)
_FC2_SMALL_ROWS = 3072
_FC2_SMALL_TACTIC = (False, (128, 128), (1, 4), False)
#: Steps of up to this many rows store only the 32-row slabs of each tile that hold routed pairs
#: (the GEMMs' ``tile_rows``). Measured the same way: FC2 is 33-35 us faster at 512-1,024 rows,
#: 19 us at 2,048, 11-17 us at 3,072-4,096 and 5-10 us at 6,144-12,288 (25 us slower at 16,384),
#: FC1 4-10 us faster up to 4,096 rows and unchanged to slower above.
_FC1_SLAB_ROWS = 4096
_FC2_SLAB_ROWS = 12288


def _gemm_plan(rows: int) -> tuple:
    """``(FC1 tactic, FC1 slab stores, FC2 tactic, FC2 slab stores)`` for a step of ``rows`` rows;
    a None tactic takes the kernel's default."""
    return (
        _FC1_SMALL_TACTIC if rows <= _FC1_SMALL_ROWS else None,
        rows <= _FC1_SLAB_ROWS,
        _FC2_SMALL_TACTIC if rows <= _FC2_SMALL_ROWS else None,
        rows <= _FC2_SLAB_ROWS,
    )


@triton.jit(do_not_specialize=["first_row"])
def _topk_kernel(
    logits_ptr,
    bias_ptr,
    ids_ptr,
    wts_ptr,
    live_ptr,
    first_row,
    scaling,
    E: tl.constexpr,
    EP: tl.constexpr,
    TOPK: tl.constexpr,
    STRIDE: tl.constexpr,
    HAS_LIVE: tl.constexpr,
):
    row = tl.program_id(0)
    # Rows at or past the live count (step row ``first_row + row``) get expert E and weight 0.
    live = first_row + row + 1
    if HAS_LIVE:
        live = tl.load(live_ptr)
    ids_row = ids_ptr + row * STRIDE
    wts_row = wts_ptr + row * STRIDE
    if first_row + row < live:
        e = tl.arange(0, EP)
        valid = e < E
        logit = tl.load(logits_ptr + row * E + e, mask=valid, other=0.0).to(tl.float32)
        # The sigmoid as the TRTLLM-Gen routing kernel of the generation steps computes it
        # (`sigmoid_accurate`), with libdevice's tanhf.
        score = 0.5 * tldevice.tanh(0.5 * logit) + 0.5
        choice = score + tl.load(bias_ptr + e, mask=valid, other=0.0)
        # A NaN choice ranks below every number; `avail` keeps a row of equal choices (all NaN,
        # say) picking TOPK distinct experts, lowest index first.
        choice = tl.where(choice == choice, choice, float("-inf"))
        avail = valid
        total = 0.0
        for i in tl.static_range(TOPK):
            best = tl.max(tl.where(avail, choice, float("-inf")), axis=0)
            idx = tl.min(tl.where(avail & (choice == best), e, EP), axis=0)
            idx = tl.minimum(idx, E - 1)
            w = tl.sum(tl.where(e == idx, score, 0.0), axis=0)
            tl.store(ids_row + i, idx)
            tl.store(wts_row + i, w)
            total += w
            avail = avail & (e != idx)
        for i in tl.static_range(TOPK):
            w = tl.load(wts_row + i)
            tl.store(wts_row + i, w / total * scaling)
    else:
        for i in tl.static_range(TOPK):
            tl.store(ids_row + i, E)
            tl.store(wts_row + i, 0.0)


@triton.jit(do_not_specialize=["pairs"])
def _count_experts_kernel(
    ids_ptr,
    counts_ptr,
    pairs,
    E: tl.constexpr,
    EP: tl.constexpr,
    BLOCK: tl.constexpr,
    TOPK: tl.constexpr,
    STRIDE: tl.constexpr,
):
    pair = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    # Bin E absorbs the last block's padding and the pairs without an expert. Only real experts
    # contribute.
    expert = tl.load(ids_ptr + (pair // TOPK) * STRIDE + pair % TOPK, mask=pair < pairs, other=E)
    counts = tl.histogram(expert, EP)
    e = tl.arange(0, EP)
    tl.atomic_add(counts_ptr + e, counts, mask=(e < E) & (counts > 0), sem="relaxed")


@triton.jit(do_not_specialize=["num_tiles"])
def _expert_tiles_kernel(
    counts_ptr,
    cursor_ptr,
    tile_expert_ptr,
    tile_rows_ptr,
    num_tiles,
    E: tl.constexpr,
    EP: tl.constexpr,
    ALIGN: tl.constexpr,
):
    e = tl.arange(0, EP)
    counts = tl.load(counts_ptr + e, mask=e < E, other=0)
    # The counts are zero again for the next call.
    tl.store(counts_ptr + e, 0, mask=e < E)
    tiles = (counts + ALIGN - 1) // ALIGN
    first = tl.cumsum(tiles, axis=0) - tiles
    tl.store(cursor_ptr + e, first * ALIGN, mask=e < E)
    # Tiles past the last segment get expert -1, which the GEMMs skip.
    for t in range(tl.sum(tiles, axis=0), num_tiles, EP):
        tl.store(tile_expert_ptr + t + e, -1, mask=t + e < num_tiles)
    # Each nonempty segment owns a disjoint range of whole tiles; a tile's rows of routed pairs
    # come first.
    for k in range(tl.max(tiles, axis=0)):
        tl.store(tile_expert_ptr + first + k, e, mask=k < tiles)
        tl.store(tile_rows_ptr + first + k, tl.minimum(counts - k * ALIGN, ALIGN), mask=k < tiles)


def _expert_layout(
    ids: torch.Tensor,
    num_experts: int,
    cap: int,
    pairs: int = -1,
    stride: int = _TOPK,
    counts: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Start row per expert, expert per tile and routed rows per tile for the top-8 ids:
    ``pairs`` of them (all of ``ids`` by default) in rows of ``stride`` words, the first eight of
    each row the ids. An id ``num_experts`` (or more) is a pair without an expert. The routed
    rows of an unused tile (expert -1) are not written.

    ``counts`` is an Int32 ``[num_experts]`` buffer of zeros the call leaves zeros (a new one by
    default)."""
    if counts is None:
        counts = torch.zeros(num_experts, dtype=torch.int32, device=ids.device)
    pairs = ids.numel() if pairs < 0 else pairs
    bins = triton.next_power_of_2(num_experts + 1)
    _count_experts_kernel[(triton.cdiv(pairs, _COUNT_BLOCK),)](
        ids, counts, pairs, num_experts, bins, _COUNT_BLOCK, _TOPK, stride
    )
    cursor = torch.empty_like(counts)
    tile_expert = torch.empty(cap // _ALIGN, dtype=torch.int32, device=ids.device)
    tile_rows = torch.empty_like(tile_expert)
    _expert_tiles_kernel[(1,)](
        counts,
        cursor,
        tile_expert,
        tile_rows,
        cap // _ALIGN,
        num_experts,
        bins,
        _ALIGN,
    )
    return cursor, tile_expert, tile_rows


@triton.jit(do_not_specialize=["pairs"])
def _place_kernel(
    ids_ptr,
    wts_ptr,
    cursor_ptr,
    dest_ptr,
    wts_out_ptr,
    row_index_ptr,
    pairs,
    E: tl.constexpr,
    TOPK: tl.constexpr,
    STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pair = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = pair < pairs
    word = (pair // TOPK) * STRIDE + pair % TOPK
    expert = tl.load(ids_ptr + word, mask=valid, other=0)
    routed = valid & (expert < E)
    # Each pair's row in its expert's segment; the order within a segment is arbitrary. A pair
    # without an expert gets -1.
    dest = tl.atomic_add(cursor_ptr + expert, 1, mask=routed)
    dest = tl.where(routed, dest, -1)
    tl.store(dest_ptr + pair, dest, mask=valid)
    tl.store(wts_out_ptr + pair, tl.load(wts_ptr + word, mask=valid), mask=valid)
    tl.store(row_index_ptr + dest, pair // TOPK, mask=routed)


# `cap` is a multiple of 128 at every call, so its specialization never changes.
@triton.jit(do_not_specialize=["pairs"])
def _act_kernel(
    h_ptr,
    dest_ptr,
    out_ptr,
    out_scale_ptr,
    pairs,
    cap,
    limit,
    INTER: tl.constexpr,
    NB: tl.constexpr,
    ROWS: tl.constexpr,
):
    p = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    dest = tl.load(dest_ptr + p, mask=p < pairs, other=-1).to(tl.int64)
    valid = dest >= 0
    j = tl.arange(0, INTER)
    src = h_ptr + dest[:, None] * (2 * INTER) + j[None, :]
    up = tl.load(src, mask=valid[:, None], other=0.0).to(tl.float32)
    gate = tl.load(src + INTER, mask=valid[:, None], other=0.0).to(tl.float32)
    gate = tl.minimum(gate, limit)
    up = tl.minimum(tl.maximum(up, -limit), limit)
    act = (gate / (1.0 + tl.exp(-gate)) * up).reshape(ROWS, NB, 128)
    scale = tl.maximum(tl.max(tl.abs(act), axis=2), 1e-10) / 448.0
    q = (act / scale[:, :, None]).to(tl.float8e4nv).reshape(ROWS, INTER)
    tl.store(out_ptr + dest[:, None] * INTER + j[None, :], q, mask=valid[:, None])
    blk = tl.arange(0, NB)
    tl.store(out_scale_ptr + blk[None, :] * cap + dest[:, None], scale, mask=valid[:, None])


@triton.jit
def _combine_kernel(
    y_ptr,
    dest_ptr,
    wts_ptr,
    addend_ptr,
    out_ptr,
    H: tl.constexpr,
    TOPK: tl.constexpr,
    BH: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    n = tl.program_id(1) * BH + tl.arange(0, BH)
    acc = tl.load(addend_ptr + row * H + n).to(tl.float32)
    for k in tl.static_range(TOPK):
        dest = tl.load(dest_ptr + row * TOPK + k).to(tl.int64)
        w = tl.load(wts_ptr + row * TOPK + k)
        acc += w * tl.load(y_ptr + dest * H + n).to(tl.float32)
    tl.store(out_ptr + row * H + n, acc.to(tl.bfloat16))


def route(
    logits: torch.Tensor, bias: torch.Tensor, scaling: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """The routing ``prefill_moe`` applies: ``(ids int32 [T, 8], weights FP32 [T, 8])``.

    Per row: ``s = sigmoid(logits)``, computed as ``0.5 * tanh(0.5 * x) + 0.5`` like the
    TRTLLM-Gen routing kernel the generation steps run, the 8 experts of the highest ``s + bias``
    in descending order (ties to the lower expert index, a NaN ranking below every number), and
    each chosen expert's weight ``s_e / sum(s_chosen) * scaling``. A row whose choices are all
    NaN picks experts 0 to 7 with NaN weights.

    Args:
        logits: FP32 ``[T, E]``, contiguous, the router's outputs.
        bias: FP32 ``[E]``, the correction bias.
        scaling: the routed scaling factor.
    """
    rows, num_experts = logits.shape
    ids = torch.empty((rows, _TOPK), dtype=torch.int32, device=logits.device)
    wts = torch.empty((rows, _TOPK), dtype=torch.float32, device=logits.device)
    if rows:
        _topk_kernel[(rows,)](
            logits,
            bias,
            ids,
            wts,
            logits,
            0,
            scaling,
            num_experts,
            triton.next_power_of_2(num_experts),
            _TOPK,
            _TOPK,
            False,
            num_warps=4,
        )
    return ids, wts


def route_rows(
    logits: torch.Tensor,
    bias: torch.Tensor,
    scaling: float,
    live: torch.Tensor | None = None,
    first_row: int = 0,
) -> torch.Tensor:
    """``route`` packed: FP32 ``[T, ROUTE_WORDS]``, each row its eight expert ids (Int32 bits) then
    their eight weights, the same values ``route`` returns.

    With ``live`` (an Int32 device tensor holding the step's live row count) the row ``i`` of
    ``logits`` is step row ``first_row + i``, and a row at or past the count gets expert id ``E``
    (the logits' width) and weight 0 in every slot: no experts. The count is read on the device,
    so a CUDA graph of the call serves every count.
    """
    rows, num_experts = logits.shape
    routes = torch.empty((rows, ROUTE_WORDS), dtype=torch.float32, device=logits.device)
    if rows:
        _topk_kernel[(rows,)](
            logits,
            bias,
            routes.view(torch.int32),
            routes[:, _TOPK:],
            logits if live is None else live,
            first_row,
            scaling,
            num_experts,
            triton.next_power_of_2(num_experts),
            _TOPK,
            ROUTE_WORDS,
            live is not None,
            num_warps=4,
        )
    return routes


def unpack_routes(routes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``route_rows``'s packed routes as ``(ids int32 [T, 8], weights FP32 [T, 8])``."""
    return routes[:, :_TOPK].contiguous().view(torch.int32), routes[:, _TOPK:].contiguous()


def route_reference(
    logits: torch.Tensor, bias: torch.Tensor, scaling: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """``route`` in plain torch (``torch.sigmoid``): a stable descending sort of the choices, NaN
    mapped to -inf."""
    score = torch.sigmoid(logits.float())
    choice = score + bias.float()
    choice = torch.where(torch.isnan(choice), float("-inf"), choice)
    ids = torch.sort(choice, dim=-1, descending=True, stable=True).indices[:, :_TOPK]
    wts = score.gather(1, ids)
    wts = wts / wts.sum(-1, keepdim=True) * scaling
    return ids.to(torch.int32), wts


class PrefillMoeWorkspace:
    """The scratch of :data:`prefill_moe`, allocated once for the largest step seen and sliced after.

    The scratch is about 0.13 MB per routed pair (2.2 GB at 16K tokens). Allocating it per
    layer lets the caching allocator free and re-map device memory in the middle of a
    step, and that synchronizes the device while the collectives of other ranks wait for
    this rank, which can stall every rank. The first prefill (the warmup's
    largest step) sizes the buffers, so the KV-cache budget accounts for them. The model owns one
    and passes it to every call.
    """

    def __init__(self) -> None:
        self.cap = 0
        self.buffers: dict[str, torch.Tensor] = {}

    def get(
        self, cap: int, h: int, inter: int, device: torch.device, num_experts: int
    ) -> dict[str, torch.Tensor]:
        """Dense views of ``cap`` rows: ``row_index`` int32 ``[cap]``, ``h1`` BF16 ``[cap,
        2 * inter]``, ``act`` E4M3 ``[cap, inter]``, ``act_scale`` FP32 ``[inter / 128, cap]``
        (contiguous) and ``y`` BF16 ``[cap, h]``, and ``counts`` Int32 ``[num_experts]``, zeros
        that every call leaves zeros (``_expert_layout``). The row in front of ``y`` (``y[-1]``
        through its pointer) is zero and nothing writes it: the combine reads it for the slots of
        a row without experts, whose destination is -1 and weight 0."""
        counts = self.buffers.get("counts")
        if (
            cap > self.cap
            or self.buffers.get("y") is None
            or self.buffers["y"].device != device
            or counts is None
            or counts.numel() != num_experts
        ):
            self.buffers = {}
            y = torch.empty((cap + 1, h), dtype=torch.bfloat16, device=device)
            y[0].zero_()
            self.buffers = dict(
                counts=torch.zeros(num_experts, dtype=torch.int32, device=device),
                row_index=torch.empty(cap, dtype=torch.int32, device=device),
                h1=torch.empty((cap, 2 * inter), dtype=torch.bfloat16, device=device),
                act=torch.empty((cap, inter), dtype=torch.float8_e4m3fn, device=device),
                act_scale=torch.empty((inter // 128, cap), dtype=torch.float32, device=device),
                y=y,
            )
            self.cap = cap
        b = self.buffers
        # The scales are K-block-major with a row stride of `cap`, the layout the activation
        # kernel writes and the FC2 GEMM reads: a prefix of the buffer, not a column slice.
        scale_blocks = b["act_scale"].shape[0]
        return dict(
            row_index=b["row_index"][:cap],
            h1=b["h1"][:cap],
            act=b["act"][:cap],
            act_scale=b["act_scale"].view(-1)[: scale_blocks * cap].view(scale_blocks, cap),
            y=b["y"][1 : cap + 1],
            counts=b["counts"],
        )


def _experts_reference(
    x: torch.Tensor,
    x_scale: torch.Tensor,
    ids: torch.Tensor,
    wts: torch.Tensor,
    limit: float,
    w31: torch.Tensor,
    s31: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    addend: torch.Tensor,
) -> torch.Tensor:
    """Each expert in FP32 on the dequantized operands with the kernels' BF16 FC1 and FC2
    outputs and 1 x 128 requantized intermediate, weighted and added to ``addend``. An id past
    the experts adds nothing."""

    def quant_1x128(v: torch.Tensor) -> torch.Tensor:
        blocks = v.view(v.shape[0], -1, 128)
        amax = blocks.abs().amax(-1, keepdim=True).clamp(min=1e-10)
        scale = amax / 448.0
        return ((blocks / scale).to(torch.float8_e4m3fn).float() * scale).view_as(v)

    rows = x.shape[0]
    inter = w2.shape[2]
    xf = (x.float().view(rows, -1, 128) * x_scale.float().t()[:, :, None]).view(rows, -1)
    out = addend.float().clone()
    ids = ids.long()
    with true_fp32_matmul():
        for e in ids.unique().tolist():
            if e >= w31.shape[0]:
                continue
            sel, slot = (ids == e).nonzero(as_tuple=True)
            w1 = dequantize_block_weight(w31[e], s31[e])
            h1 = (xf[sel] @ w1.t()).to(torch.bfloat16).float()
            u = h1[:, :inter].clamp(-limit, limit)
            g = h1[:, inter:].clamp(max=limit)
            act = quant_1x128(torch.nn.functional.silu(g) * u)
            y = (act @ dequantize_block_weight(w2[e], s2[e]).t()).to(torch.bfloat16).float()
            out.index_add_(0, sel, wts[sel, slot, None] * y)
    return out.to(torch.bfloat16)


def _check_experts(
    x: torch.Tensor,
    x_scale: torch.Tensor,
    w31: torch.Tensor,
    s31: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    addend: torch.Tensor,
    workspace: PrefillMoeWorkspace,
) -> None:
    """The operand checks both entries share."""
    rows, h = x.shape
    assert x.dtype == torch.float8_e4m3fn and x.is_contiguous()
    assert x_scale.dtype == torch.float32 and x_scale.shape == (h // 128, rows)
    assert x_scale.shape[1] == 1 or x_scale.stride(1) == 1
    num_experts = w31.shape[0]
    inter = w2.shape[2]
    assert w31.shape == (num_experts, 2 * inter, h), f"w31 {tuple(w31.shape)}"
    assert s31.shape == (num_experts, 2 * inter // 128, h // 128), f"s31 {tuple(s31.shape)}"
    assert w2.shape == (num_experts, h, inter), f"w2 {tuple(w2.shape)}"
    assert s2.shape == (num_experts, h // 128, inter // 128), f"s2 {tuple(s2.shape)}"
    for t in (w31, w2):
        assert t.dtype == torch.float8_e4m3fn and t.is_contiguous()
    for t in (s31, s2):
        assert t.dtype == torch.float32 and t.is_contiguous()
    assert addend.dtype == torch.bfloat16 and addend.shape == (rows, h) and addend.is_contiguous()
    assert h % 512 == 0 and inter % 128 == 0
    assert isinstance(workspace, PrefillMoeWorkspace)


def prefill_experts(
    x: torch.Tensor,
    x_scale: torch.Tensor,
    routes: torch.Tensor,
    limit: float,
    w31: torch.Tensor,
    s31: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    workspace: PrefillMoeWorkspace,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``prefill_moe_routed`` up to its combine: ``(y, dest, wts)``, the experts' BF16 outputs by pair (a view of
    ``workspace``, valid until its next call, with a zero row in front), each (row, slot) pair's Int32 row of ``y``
    (-1 for a row without experts) and its FP32 weight (0 there), ``[rows * 8]`` in row-major slot order. The
    combine of a row is ``addend + sum_k wts[8 r + k] * y[dest[8 r + k]]``, as ``_combine_kernel`` computes it."""
    rows, h = x.shape
    num_experts = w31.shape[0]
    inter = w2.shape[2]
    dev = x.device
    ids = routes.view(torch.int32)
    pairs = rows * _TOPK
    cap = triton.cdiv(pairs + num_experts * (_ALIGN - 1), _ALIGN) * _ALIGN
    ws = workspace.get(cap, h, inter, dev, num_experts)
    cursor, tile_expert, tile_rows = _expert_layout(
        ids, num_experts, cap, pairs, ROUTE_WORDS, ws["counts"]
    )
    row_index = ws["row_index"].fill_(-1)
    dest = torch.empty(pairs, dtype=torch.int32, device=dev)
    wts = torch.empty(pairs, dtype=torch.float32, device=dev)
    _place_kernel[(triton.cdiv(pairs, _PLACE_BLOCK),)](
        ids,
        routes[:, _TOPK:],
        cursor,
        dest,
        wts,
        row_index,
        pairs,
        num_experts,
        _TOPK,
        ROUTE_WORDS,
        _PLACE_BLOCK,
        num_warps=4,
    )
    fc1_tactic, fc1_slabs, fc2_tactic, fc2_slabs = _gemm_plan(rows)
    h1 = ws["h1"]
    grouped_blockwise_fp8_gemm_gathered(
        x,
        x_scale,
        row_index,
        w31,
        s31,
        tile_expert,
        h1,
        fc1_tactic,
        tile_rows if fc1_slabs else None,
    )
    act, act_scale = ws["act"], ws["act_scale"]
    _act_kernel[(triton.cdiv(pairs, _ACT_ROWS),)](
        h1, dest, act, act_scale, pairs, cap, limit, inter, inter // 128, _ACT_ROWS, num_warps=4
    )
    y = ws["y"]
    grouped_blockwise_fp8_gemm(
        act, act_scale, w2, s2, tile_expert, y, fc2_tactic, tile_rows if fc2_slabs else None
    )
    return y, dest, wts


class PrefillMoeRouted(OpWrapper):
    """``addend + sum_i w_i * expert_{e_i}(x)`` for every row of a prefill step, from routes made
    before the call (``route_rows``).

    ``x`` is the FP8 ``[T, H]`` row-wise 1 x 128 quantization of the rows with scales
    ``x_scale`` (``[H/128, T]`` FP32, K-block-major as ``fp8_quantize_1x128`` returns them).
    ``routes`` is FP32 ``[T, ROUTE_WORDS]``: per row the eight experts ``e_i`` (Int32 bits) and
    then their weights ``w_i``; a row whose ids are ``E`` (the expert count) has no experts and
    returns ``addend``. ``limit`` is the SwiGLU clamp. ``w31`` / ``s31`` are the routed experts'
    ``[E, 2I, H]`` FP8 ``[up; gate]`` weights and their ``[E, 2I/128, H/128]`` scales, ``w2`` /
    ``s2`` the ``[E, H, I]`` down weights and scales. ``addend`` is BF16 ``[T, H]``.
    ``workspace`` is the caller's :class:`PrefillMoeWorkspace`. Returns BF16 ``[T, H]``.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})

    # GLM-5.3-Flash at moe_tp4: hidden 4096, intermediate 2048 / 4 = 512, 288 experts. The
    # target runs every row of a step with context rows here (the rows gathered from all
    # ranks); in a graph bucket the rows past the step's live rows have no experts.
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="a 4096-row graph bucket of 3,100 live rows: 996 padding rows without experts",
            spec=dict(t=4096, live=3100, e=288, h=4096, i=512),
        ),
        Cell(
            why="a 13K-token prompt: every row of an eager sequence-parallel prefill step",
            spec=dict(t=13312, live=13312, e=288, h=4096, i=512),
        ),
        Cell(why="a 37-row bucket of one live row", spec=dict(t=37, live=1, e=288, h=4096, i=512)),
    )

    note = """
    The FC1 output is BF16 before the SwiGLU and the intermediate is requantized 1 x 128, as in
    the reference here. The rows' tile placement within an expert's segment is arbitrary and
    does not change any row's value.
    """

    def __call__(
        self,
        x: torch.Tensor,
        x_scale: torch.Tensor,
        routes: torch.Tensor,
        limit: float,
        w31: torch.Tensor,
        s31: torch.Tensor,
        w2: torch.Tensor,
        s2: torch.Tensor,
        addend: torch.Tensor,
        workspace: PrefillMoeWorkspace,
    ) -> torch.Tensor:
        y, dest, wts = prefill_experts(x, x_scale, routes, limit, w31, s31, w2, s2, workspace)
        rows, h = x.shape
        out = torch.empty((rows, h), dtype=torch.bfloat16, device=x.device)
        _combine_kernel[(rows, h // 512)](y, dest, wts, addend, out, h, _TOPK, 512, num_warps=4)
        return out

    def reference(
        self,
        x: torch.Tensor,
        x_scale: torch.Tensor,
        routes: torch.Tensor,
        limit: float,
        w31: torch.Tensor,
        s31: torch.Tensor,
        w2: torch.Tensor,
        s2: torch.Tensor,
        addend: torch.Tensor,
        workspace: PrefillMoeWorkspace,
    ) -> torch.Tensor:
        """``unpack_routes``, then ``_experts_reference``. ``workspace`` is not read."""
        ids, wts = unpack_routes(routes)
        return _experts_reference(x, x_scale, ids, wts, limit, w31, s31, w2, s2, addend)

    def is_valid(
        self,
        x: torch.Tensor,
        x_scale: torch.Tensor,
        routes: torch.Tensor,
        limit: float,
        w31: torch.Tensor,
        s31: torch.Tensor,
        w2: torch.Tensor,
        s2: torch.Tensor,
        addend: torch.Tensor,
        workspace: PrefillMoeWorkspace,
    ) -> None:
        rows = x.shape[0]
        assert routes.dtype == torch.float32 and routes.is_contiguous()
        assert routes.shape == (rows, ROUTE_WORDS), f"routes {tuple(routes.shape)}"
        num_experts = w31.shape[0]
        assert num_experts >= _TOPK, f"{num_experts} experts for top-{_TOPK}"
        ids = routes[:, :_TOPK].contiguous().view(torch.int32)
        # An id past the experts indexes the weights, the scales or the counts past their ends.
        assert bool(((ids >= 0) & (ids <= num_experts)).all()), "an expert id out of range"
        _check_experts(x, x_scale, w31, s31, w2, s2, addend, workspace)


prefill_moe_routed = PrefillMoeRouted()


class PrefillMoe(OpWrapper):
    """``prefill_moe_routed`` on the routes ``route_rows`` makes from router logits: every row of a
    prefill step routed and computed on one rank.

    ``logits`` are the router's FP32 ``[T, E]`` outputs, ``bias`` the FP32 ``[E]`` correction
    bias; ``route`` gives the experts ``e_i`` and the weights ``w_i``, ``scaling`` included. The
    other arguments are ``prefill_moe_routed``'s. Returns BF16 ``[T, H]``.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="a 13K-token prompt: every row of a sequence-parallel prefill step",
            spec=dict(t=13312, e=288, h=4096, i=512),
        ),
        Cell(why="a 37-token prompt: an odd row count", spec=dict(t=37, e=288, h=4096, i=512)),
        Cell(why="a one-token prefill step", spec=dict(t=1, e=288, h=4096, i=512)),
    )

    note = """
    Top-8 ties go to the lower expert index. A row of NaN logits routes to experts 0 to 7 with
    NaN weights, so its output is NaN; the other rows are unaffected.
    """

    def __call__(
        self,
        x: torch.Tensor,
        x_scale: torch.Tensor,
        logits: torch.Tensor,
        bias: torch.Tensor,
        scaling: float,
        limit: float,
        w31: torch.Tensor,
        s31: torch.Tensor,
        w2: torch.Tensor,
        s2: torch.Tensor,
        addend: torch.Tensor,
        workspace: PrefillMoeWorkspace,
    ) -> torch.Tensor:
        routes = route_rows(logits, bias, scaling)
        return prefill_moe_routed(x, x_scale, routes, limit, w31, s31, w2, s2, addend, workspace)

    def reference(
        self,
        x: torch.Tensor,
        x_scale: torch.Tensor,
        logits: torch.Tensor,
        bias: torch.Tensor,
        scaling: float,
        limit: float,
        w31: torch.Tensor,
        s31: torch.Tensor,
        w2: torch.Tensor,
        s2: torch.Tensor,
        addend: torch.Tensor,
        workspace: PrefillMoeWorkspace,
    ) -> torch.Tensor:
        """``route_reference``, then ``_experts_reference``. ``workspace`` is not read."""
        ids, wts = route_reference(logits, bias, scaling)
        return _experts_reference(x, x_scale, ids, wts, limit, w31, s31, w2, s2, addend)

    def is_valid(
        self,
        x: torch.Tensor,
        x_scale: torch.Tensor,
        logits: torch.Tensor,
        bias: torch.Tensor,
        scaling: float,
        limit: float,
        w31: torch.Tensor,
        s31: torch.Tensor,
        w2: torch.Tensor,
        s2: torch.Tensor,
        addend: torch.Tensor,
        workspace: PrefillMoeWorkspace,
    ) -> None:
        rows = x.shape[0]
        assert logits.dtype == torch.float32 and logits.is_contiguous() and logits.shape[0] == rows
        num_experts = logits.shape[1]
        # Every expert id is read from the logits' width: an expert count that disagrees indexes
        # the weights, the scales or the bias past their experts.
        assert num_experts >= _TOPK, f"{num_experts} experts for top-{_TOPK}"
        assert bias.dtype == torch.float32 and bias.shape == (num_experts,)
        assert w31.shape[0] == num_experts, f"w31 {tuple(w31.shape)}"
        _check_experts(x, x_scale, w31, s31, w2, s2, addend, workspace)


prefill_moe = PrefillMoe()
