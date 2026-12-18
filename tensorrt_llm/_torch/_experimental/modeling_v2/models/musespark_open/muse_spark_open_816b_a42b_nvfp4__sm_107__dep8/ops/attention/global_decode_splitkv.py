# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Split-KV decode attention of the global (NoPE) layers over the paged FP8 cache, in place.

At 32 requests x ~141.6k KV the trtllm-gen generation FMHA runs one whole-sequence CTA per
(request, KV head): 16 x 32 = 512 CTAs at one CTA per SM on ``SM_COUNT`` SMs, three waves for 2.4
waves of work. This entry runs the CuTe-DSL paged GQA decode kernel copied into
``_gqa_decode_paged`` (flashinfer's, with the fp8-P scale) with the KV split per batch size
from ``SPLITS_BY_BATCH``, reading the KV cache manager V2's pool directly: the layer's half
pages ``[N, G, page, D]``; a request's K pages are its block-offset row, and each K half
page's V half page sits ``kv_offset`` entries later, so the kernel's page table is the
block-offset rows themselves and its V view the K view shifted by ``kv_offset``.

A ``DecodePlan`` binds one batch size to the metadata's device buffers -- the lengths
(``kv_lens_cuda``) and the block-offset rows -- by aliasing, so a CUDA graph captured
with the plan reads every replay's lengths and pages; ``make_plan`` refuses a plan that
would copy them. Plans are built eagerly (never inside a capture) and compiled kernels are
cached per (page, heads, KV heads, head width, reduction, P scale).
"""

from __future__ import annotations

import dataclasses
import functools
from typing import Any, Dict, Optional, Tuple

import torch

from tensorrt_llm._torch._experimental.modeling_v2.catalog._op import Arch, Cell, OpWrapper

#: ``(kv_splits, reduction)`` per decode batch size with 16 KV heads: the fastest
#: deterministic choice at a long uniform KV length, page 32, graph-timed; ``(0, "")`` keeps
#: the trtllm-gen kernel where splitting does not pay. ``"atomic"`` is used only with two
#: splits (two BF16 partials added into a zeroed output commute); ``"kernel"`` reduces in
#: fp32 in a workspace; ``"none"`` is one split. Batch sizes outside the table use two splits
#: once the grid (KV heads x B) exceeds ``SM_COUNT`` SMs, else one.
SPLITS_BY_BATCH: Dict[int, Tuple[int, str]] = {
    1: (12, "kernel"),
    2: (0, ""),
    3: (0, ""),
    4: (0, ""),
    5: (0, ""),
    6: (2, "atomic"),
    7: (5, "kernel"),
    8: (8, "kernel"),
    9: (4, "kernel"),
    10: (0, ""),
    11: (0, ""),
    12: (1, "none"),
    13: (2, "atomic"),
    14: (8, "kernel"),
    15: (6, "kernel"),
    16: (4, "kernel"),
    17: (3, "kernel"),
    18: (5, "kernel"),
    19: (2, "atomic"),
    20: (5, "kernel"),
    21: (5, "kernel"),
    22: (3, "kernel"),
    23: (4, "kernel"),
    24: (1, "none"),
    25: (1, "none"),
    26: (1, "none"),
    27: (5, "kernel"),
    28: (4, "kernel"),
    29: (5, "kernel"),
    30: (3, "kernel"),
    31: (4, "kernel"),
    32: (2, "atomic"),
}
#: The KV-head count the table was measured at (the checkpoint's under attention DP).
TABLE_KV_HEADS = 16
#: SMs of the GPU the out-of-table rule assumes (VR).
SM_COUNT = 212
#: log2 of the fp8-P scale: P * 2**8 before the e4m3 cast keeps probabilities down to about
#: 2**-14 of the row maximum out of e4m3 subnormals (rel-L2 vs an fp64 reference 1.1-1.4 %
#: at B=32, q_std 2.5, against 2.3-2.9 % unscaled).
P_LOG2_SCALE = 8.0
#: Page widths the kernel is written for.
PAGES = (8, 16, 32, 64)


def splits_for(batch: int, kv_heads: int) -> Optional[Tuple[int, str]]:
    """``(kv_splits, reduction)`` for a decode step of ``batch`` requests, or None to keep
    the trtllm-gen kernel. A pure function of the batch size (graph-constant)."""
    if batch <= 0:
        return None
    if kv_heads == TABLE_KV_HEADS and batch in SPLITS_BY_BATCH:
        splits, reduction = SPLITS_BY_BATCH[batch]
    else:
        splits, reduction = (2 if kv_heads * batch > SM_COUNT else 1), ""
    if splits <= 0:
        return None
    if splits == 1:
        return 1, "none"
    if reduction not in ("atomic", "kernel") or (reduction == "atomic" and splits != 2):
        reduction = "atomic" if splits == 2 else "kernel"
    return splits, reduction


def _tile_shape(heads: int, kv_heads: int) -> Tuple[int, int]:
    """(grouped-head tile, prediction tile) of one query token per request, FP8 inputs."""
    npo2 = lambda x: 1 if x <= 1 else 1 << (x - 1).bit_length()  # noqa: E731
    grouped_head_tile = min(32, npo2(heads // kv_heads))
    prediction_tile = min(32 // grouped_head_tile, 1)
    if grouped_head_tile == prediction_tile == 1:
        grouped_head_tile = 2  # the FP8 1 x 1 tile bump of flashinfer's wrapper
    return grouped_head_tile, prediction_tile


@functools.lru_cache(maxsize=None)
def compiled_kernel(
    page: int, heads: int, kv_heads: int, head_dim: int, reduction: str, p_log2_scale: float
) -> Any:
    """The decode kernel compiled for one configuration (FP8 Q/K/V, BF16 output, causal
    mask, no LSE / sinks / skip-softmax threshold), with every tensor shape symbolic.

    The compile arguments are flashinfer's wrapper's for this configuration: the tile
    shape, sequence tile 256, one softmax warpgroup, its fake-tensor layouts (the cache
    views with fully symbolic outer strides), and its TVM-FFI options.
    """
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.typing import Float32, Int32
    from flashinfer.cute_dsl.attention.fusion.mask import CausalMask

    from ._gqa_decode_paged.gqa_decode_paged import GroupedQueryAttentionDecodePaged

    in_dtype, out_dtype, acc = cutlass.Float8E4M3FN, cutlass.BFloat16, cutlass.Float32
    grouped_head_tile, prediction_tile = _tile_shape(heads, kv_heads)
    blk_tile_n = grouped_head_tile * prediction_tile
    fmha = GroupedQueryAttentionDecodePaged(
        page,
        head_dim,
        grouped_head_tile,
        prediction_tile=prediction_tile,
        sequence_tile=256,
        reduction_mode=reduction,
        softmax_warpgroups=2 if blk_tile_n > 8 else 1,
        p_log2_scale=p_log2_scale,
    )
    sym_splits, sym_batch, sym_pages, sym_logical = (cute.sym_int() for _ in range(4))
    sym_prediction = cute.sym_int()
    seqlens = cute.runtime.make_fake_compact_tensor(Int32, (sym_batch,), assumed_align=16)
    table_offsets = cute.runtime.make_fake_compact_tensor(Int32, (sym_batch,), assumed_align=16)
    page_table = cute.runtime.make_fake_compact_tensor(Int32, (sym_logical,), assumed_align=16)
    kv = [
        cute.runtime.make_fake_tensor(
            in_dtype,
            (sym_pages, page, kv_heads, head_dim),
            stride=(cute.sym_int(), cute.sym_int(), cute.sym_int(), 1),
            assumed_align=16,
        )
        for _ in range(2)
    ]
    qo = [
        cute.runtime.make_fake_compact_tensor(
            dtype,
            (sym_batch, sym_prediction, heads, head_dim),
            stride_order=(3, 2, 1, 0),
            assumed_align=16,
        )
        for dtype in (in_dtype, out_dtype)
    ]
    if reduction == "kernel":
        m = cute.runtime.make_fake_compact_tensor(
            acc, (sym_batch, sym_prediction, heads), stride_order=(2, 1, 0), assumed_align=16
        )
        o_partial = cute.runtime.make_fake_compact_tensor(
            acc,
            (sym_splits, sym_batch, sym_prediction, heads, head_dim),
            stride_order=(4, 3, 2, 1, 0),
            assumed_align=16,
        )
        l_partial, m_partial = (
            cute.runtime.make_fake_compact_tensor(
                acc,
                (sym_splits, sym_batch, sym_prediction, heads),
                stride_order=(3, 2, 1, 0),
                assumed_align=16,
            )
            for _ in range(2)
        )
    else:
        m = o_partial = l_partial = m_partial = None
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(
        fmha,
        Int32(1),
        seqlens,
        table_offsets,
        page_table,
        kv[0],
        kv[1],
        qo[0],
        qo[1],
        None,
        m,
        o_partial,
        l_partial,
        m_partial,
        None,
        CausalMask(),
        Float32(1.0),
        Float32(1.0),
        None,
        stream,
        True,
        options="--enable-tvm-ffi --opt-level 3",
    )


@dataclasses.dataclass
class DecodePlan:
    """One decode batch size bound to the metadata's device buffers (by aliasing)."""

    batch: int
    splits: int
    reduction: str
    heads: int
    kv_heads: int
    head_dim: int
    page: int
    p_log2_scale: float
    #: ``kv_lens_cuda[:batch]`` (int32, aliased).
    seq_lens: torch.Tensor
    #: The block-offset rows ``[batch, 2, max_blocks]`` of the layer's pool (aliased).
    block_offsets: torch.Tensor
    #: Where each request's K entries start in ``page_table`` (``2 * max_blocks * b``).
    table_offsets: torch.Tensor
    #: ``block_offsets`` flattened (aliased).
    page_table: torch.Tensor
    kernel: Any
    workspace: Optional[torch.Tensor] = None
    m: Optional[torch.Tensor] = None
    o_partial: Optional[torch.Tensor] = None
    l_partial: Optional[torch.Tensor] = None
    m_partial: Optional[torch.Tensor] = None


def make_plan(
    block_offsets: torch.Tensor,
    seq_lens: torch.Tensor,
    batch: int,
    splits: int,
    reduction: str,
    heads: int,
    kv_heads: int,
    head_dim: int,
    page: int,
    p_log2_scale: float = P_LOG2_SCALE,
) -> DecodePlan:
    """Bind ``batch`` requests' block-offset rows and lengths to a compiled kernel.

    Compiles on first use of a configuration; call it eagerly, never inside a CUDA-graph
    capture.

    Raises:
        ValueError: for inputs the plan would have to copy (non-int32, non-contiguous
            rows), a page width or reduction the kernel does not have, or an atomic
            reduction of other than two splits (not order-free).
    """
    if page not in PAGES:
        raise ValueError(f"global_decode_splitkv: page width {page} is not one of {PAGES}")
    if (
        reduction not in ("none", "atomic", "kernel")
        or (reduction == "none") != (splits == 1)
        or (reduction == "atomic" and splits != 2)
    ):
        # atomic: only two partials into a zeroed output give an order-free sum (0 + a + b)
        raise ValueError(f"global_decode_splitkv: {splits} split(s) with reduction {reduction!r}")
    rows = block_offsets[:batch]
    lens = seq_lens[:batch]
    if (
        rows.dtype != torch.int32
        or lens.dtype != torch.int32
        or rows.dim() != 3
        or rows.shape[1] != 2
        or not rows.is_contiguous()
        or not lens.is_contiguous()
    ):
        raise ValueError(
            "global_decode_splitkv plans alias int32 contiguous [B, 2, max_blocks] block-offset "
            f"rows and int32 lengths; got {rows.dtype} {tuple(rows.shape)} and {lens.dtype}"
        )
    page_table = rows.reshape(-1)
    assert page_table.data_ptr() == rows.data_ptr()
    table_offsets = (
        torch.arange(batch, dtype=torch.int32, device=rows.device) * rows.stride(0)
    ).contiguous()
    plan = DecodePlan(
        batch=batch,
        splits=splits,
        reduction=reduction,
        heads=heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        page=page,
        p_log2_scale=float(p_log2_scale),
        seq_lens=lens,
        block_offsets=rows,
        table_offsets=table_offsets,
        page_table=page_table,
        kernel=compiled_kernel(page, heads, kv_heads, head_dim, reduction, float(p_log2_scale)),
    )
    if reduction == "kernel":
        partial = splits * batch * heads
        floats = partial * head_dim + 2 * partial + batch * heads
        workspace = torch.empty(floats, dtype=torch.float32, device=rows.device)
        start = 0

        def take(*shape):
            nonlocal start
            count = 1
            for size in shape:
                count *= size
            view = workspace[start : start + count].view(*shape)
            start += count
            return view

        plan.workspace = workspace
        plan.o_partial = take(splits, batch, 1, heads, head_dim)
        plan.l_partial = take(splits, batch, 1, heads)
        plan.m_partial = take(splits, batch, 1, heads)
        plan.m = take(batch, 1, heads)
    return plan


class GlobalDecodeSplitKV(OpWrapper):
    """``out[b] = softmax(q_b K_b^T * sm_scale) V_b * o_scale`` over request ``b``'s pages.

    ``q`` is ``[B, H, D]`` e4m3 (one query token per request); ``k_cache`` / ``v_cache``
    are the pool's ``[N, page, G, D]`` e4m3 views (``k_cache[e]`` the K half page of entry
    ``e``, ``v_cache[e]`` its V half page); ``plan`` the batch's ``DecodePlan``; ``out``
    ``[B, H * D]`` BF16, zeroed by the caller when the plan's reduction is ``atomic``
    (``decode_append_q8`` does it). The lengths and pages are read on the device from the
    plan's aliased buffers. Returns ``out``.

    Fusion boundary: the K/V append and the Q quantization (``decode_append_q8``) and the
    output norm-gate are outside.
    """

    ARCHS = frozenset({Arch.SM_107})
    CELLS: tuple[Cell, ...] = tuple(
        Cell(
            why=f"B={batch} ({label}), {'uniform' if uniform else 'varied'} KV up to 141,632",
            spec=dict(batch=batch, uniform=uniform, kv=141632),
        )
        for batch, label in (
            (1, "12 splits, kernel reduction"),
            (6, "2 splits, atomic reduction"),
            (16, "4 splits, kernel reduction"),
            (24, "one split"),
            (27, "5 splits, kernel reduction"),
            (32, "2 splits, atomic reduction: the workload"),
        )
        for uniform in (True, False)
    )

    note = """
    Not bitwise to the trtllm-gen kernel it replaces: another split of the softmax and the
    fp8-P scale (rel-L2 0.5-1.0 % between the two at the production shape; each 0.3-1.4 %
    from an fp64 reference). The test gates the op against the fp64 reference of its own
    inputs and pins the P-scale-0 build bitwise to the image's flashinfer kernel. The two-
    split atomic, kernel and one-split reductions are deterministic (repeat calls are
    bitwise equal): each split's partial is a fixed computation (the kernel copy's page-table
    ring fix removed the race that made it timing-dependent), the two atomic BF16 adds into
    a zeroed output give 0 + a + b = 0 + b + a in either order, the kernel reduction combines
    in split order, and its colmax is an order-free atomic max. Atomic with more splits is
    not order-free; the table never selects it and ``make_plan`` refuses it.

    Called by the dep8 target's ``global_decode_splitkv`` fast path on the 16 global layers'
    pure decode steps of a batch size the table does not keep on trtllm-gen.
    """

    def __call__(
        self,
        plan: DecodePlan,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        out: torch.Tensor,
        sm_scale: float,
        o_scale: float,
        enable_pdl: bool,
    ) -> torch.Tensor:
        from cutlass.cute.typing import Float32

        if plan.m is not None:
            plan.m.fill_(float("-inf"))
        batch, heads, head_dim = plan.batch, plan.heads, plan.head_dim
        plan.kernel(
            plan.splits,
            plan.seq_lens,
            plan.table_offsets,
            plan.page_table,
            k_cache,
            v_cache,
            q.view(batch, 1, heads, head_dim),
            out.view(batch, 1, heads, head_dim),
            None,
            plan.m,
            plan.o_partial,
            plan.l_partial,
            plan.m_partial,
            None,
            _causal(),
            Float32(sm_scale),
            Float32(o_scale),
            None,
            enable_pdl,
        )
        return out

    def reference(
        self,
        plan: DecodePlan,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        out: torch.Tensor,
        sm_scale: float,
        o_scale: float,
        enable_pdl: bool,
    ) -> torch.Tensor:
        """fp64 softmax attention of each request over its pages (the e4m3 cache values and
        the e4m3 queries as given), rounded once to BF16. ``out`` and ``enable_pdl`` are
        ignored; returns a fresh tensor."""
        batch, heads, kv_heads, dim, page = (
            plan.batch,
            plan.heads,
            plan.kv_heads,
            plan.head_dim,
            plan.page,
        )
        group = heads // kv_heads
        result = torch.empty(batch, heads * dim, dtype=torch.bfloat16, device=q.device)
        for b in range(batch):
            length = int(plan.seq_lens[b])
            pages = -(-length // page)
            entries = plan.block_offsets[b, 0, :pages].long()
            k = k_cache[entries].double().reshape(pages * page, kv_heads, dim)[:length]
            v = v_cache[entries].double().reshape(pages * page, kv_heads, dim)[:length]
            qq = q[b].double().reshape(kv_heads, group, dim)
            scores = torch.einsum("hgd,nhd->hgn", qq, k) * sm_scale
            probs = torch.softmax(scores, dim=-1)
            o = torch.einsum("hgn,nhd->hgd", probs, v) * o_scale
            result[b] = o.reshape(heads * dim).to(torch.bfloat16)
        return result

    def is_valid(
        self,
        plan: DecodePlan,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        out: torch.Tensor,
        sm_scale: float,
        o_scale: float,
        enable_pdl: bool,
    ) -> None:
        """A plan built for another batch size reads other rows' lengths and pages; a V view
        that is not the K view's pool reads other bytes; an atomic plan into a non-zero
        output adds to stale values. None raises."""
        if q.shape[0] != plan.batch or out.shape[0] < plan.batch:
            raise ValueError(
                f"global_decode_splitkv: a plan for {plan.batch} requests, called with {q.shape[0]}"
            )
        if k_cache.shape != v_cache.shape or k_cache.stride() != v_cache.stride():
            raise ValueError("global_decode_splitkv: K and V views of different layouts")
        if plan.reduction == "atomic" and bool(out[: plan.batch].ne(0).any()):
            raise ValueError("global_decode_splitkv: an atomic plan needs a zeroed output")


@functools.lru_cache(maxsize=None)
def _causal():
    from flashinfer.cute_dsl.attention.fusion.mask import CausalMask

    return CausalMask()


global_decode_splitkv = GlobalDecodeSplitKV()
