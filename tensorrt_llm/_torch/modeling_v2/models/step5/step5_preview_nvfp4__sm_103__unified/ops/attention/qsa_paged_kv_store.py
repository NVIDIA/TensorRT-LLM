# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""QSA sparse path's paged K/V append: this step's rows into the HND main pool."""

from __future__ import annotations

import torch

# Tier-2 sourcing: a vendored Triton callable reached as ordinary Python. QSA's
# kernel plane has no torch.ops surface.
from tensorrt_llm._torch.attention.backends.sparse.qsa import kernels as _qsa_kernels
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

#: The qwen4_exp checkpoint's main K/V geometry and the engine's QSA metadata.
#: `heads_q` places k and v as head slices of the packed `[T, 24 + 2 + 2, 256]`
#: QKV buffer; `slots` x `width` is `qsa_block_table` (max_num_sequences x
#: max_blocks_per_seq). `pages` is the pool, independent of the batch.
_CKPT = dict(
    hkv=2,
    head_dim=256,
    heads_q=24,
    tokens_per_block=32,
    slots=32,
    width=260,
    row_dtype=torch.bfloat16,
    request_dtype=torch.int32,
    position_dtype=torch.int64,
    hole=None,
    # Heads of further columns after v in each row: 27 is the target's fused input
    # projection row [q | k | v | gate | index | pad] (55 heads of 256).
    row_pad_heads=0,
    # How the rows are laid out: "packed" = k and v are head slices of one
    # `[T, heads_q + 2 * hkv + row_pad_heads, head_dim]` row; "padded" = k and v are
    # each a contiguous `[T, hkv, head_dim]` tensor.
    row_layout="packed",
    # Real head width: dims past it are zero (the 192 -> 256 padding).
    real_dim=256,
    # Scaled rows vary the exponent across heads and tokens.
    scaled_values=False,
    # Pool slot layout: `slot_pages` role pages per slot; the call's K and V are
    # pages 2 * layer and 2 * layer + 1 of each slot.
    slot_pages=2,
    layer=0,
    # Table columns before the ones this step writes: "unique" pages drawn from
    # the pool's permutation, or "shared" random pool pages (a reused prefix).
    prefix="unique",
    # Put the pool's last slot among the pages this step writes.
    include_last_page=False,
)

_DECODE = ((0, 1), (31, 1), (32, 1), (33, 1), (100, 1), (255, 1), (7, 1), (64, 1))

#: 32 requests of one MTP7 verify block each (8 rows), at starts that put some blocks across a
#: page edge and some inside one.
_MTP7_32 = tuple((29 + 61 * i, 8) for i in range(32))

#: Step-5-Preview's sparse (full-attention) layers, per rank: 4 KV heads under
#: attention DP, 1 under attention TP4, 16 query heads per KV head, heads
#: zero-padded from 192 to 256. One slot of the full-attention pool holds the 46
#: K/V pages of the 23 sparse layers (K then V per layer, the Step-5 cache
#: manager's layout); the cells write the last layer's pair (pages 44 and 45).
#: The table is `max_batch_size` 128 rows x `max_blocks_per_seq` 292 (ceil(9217 /
#: 32) rounded up to a multiple of 4); positions reach `max_seq_len - 1` = 9215.
_STEP5 = dict(
    _CKPT,
    head_dim=256,
    real_dim=192,
    slots=128,
    width=292,
    slot_pages=46,
    layer=22,
    scaled_values=True,
    prefix="shared",
    include_last_page=True,
)

#: Pool slots chosen so the last slot's element offset passes 2^31 (1535 x 46 x
#: 4 x 32 x 256 and 6143 x 46 x 32 x 256 elements, about 2.31e9) while the pool
#: stays at 4.3 GiB in BF16.
_DP_POOL, _TP_POOL = 1536, 6144

#: 128 decode requests: page-edge positions, the last position of `max_seq_len`,
#: and positions spread over the rest of it.
_STEP5_DECODE_128 = ((0, 1), (31, 1), (32, 1), (33, 1), (9215, 1)) + tuple(
    (1 + (9213 * i) // 122, 1) for i in range(123)
)


def _spec(segments, pages, **overrides) -> dict:
    """`segments` is `(first position, rows)` per request, in row order."""
    return {**_CKPT, "segments": segments, "pages": pages, **overrides}


def _step5(segments, pages, **overrides) -> dict:
    return {**_STEP5, "segments": segments, "pages": pages, **overrides}


class QsaPagedKvStore(OpWrapper):
    """Scatter every row's K and V into its request's page of the HND pool.

    Wraps `tensorrt_llm._torch.attention.backends.sparse.qsa.kernels.
    triton_qsa_paged_kv_store`: one Triton launch over `(rows, Hkv)`. For row t::

        page = block_table[request_indices[t], logical_positions[t] // tokens_per_block]
        slot = logical_positions[t] % tokens_per_block
        k_cache[page, :, slot, :] = k[t]          v_cache[page, :, slot, :] = v[t]

    `logical_positions` is absolute, so prefill, decode and MTP rows are the
    same call. Keys, values and both cache views are BF16. Each row is
    copied directly into its slot. A row that resolves
    to no slot -- negative request, request past the table, negative position,
    page column past the table, or a table entry that is negative (`-1`,
    unallocated) or past the pool -- is skipped without error. Returns
    `(k_cache, v_cache)`, both written in place.

    Fusion boundary: the scatter only. The K/V projection, norm and RoPE of
    K, the head padding, the QSA index plane, selection and attention are the
    caller's; the index plane is never touched.
    """

    ARCHS = frozenset({Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        # The decode and prefill targets read k/v off the fused projection row; the MTP
        # targets split them off a packed QKV row.
        Cell(
            why="decode: 8 rows off the fused projection row (row stride 14080), "
            "at aligned, mid and page-crossing positions, plus one row on an "
            "unallocated (-1) table entry that is skipped",
            spec=_spec(_DECODE, pages=64, row_pad_heads=27, hole="unallocated_page"),
        ),
        Cell(
            why="prefill 1024 rows off the fused projection row (row stride 14080)",
            spec=_spec(((0, 256),) * 4, pages=160, row_pad_heads=27),
        ),
        # MTP7 verify blocks: 8 rows per request, so one block spans up to two pages.
        Cell(
            why="decode MTP7: 32 requests x 8 rows (256), blocks straddling pages",
            spec=_spec(_MTP7_32, pages=1200, slots=40),
        ),
        # Step-5-Preview sparse layers: 4 KV heads per rank under attention DP, 1
        # under attention TP4, D 256 (192 real), 46-page slots, 292-column table.
        Cell(
            why="Step-5 dp4 decode 1 row at position 9215 (column 287), bf16 pool, "
            "contiguous padded k/v, the pool's last slot",
            spec=_step5(((9215, 1),), pages=_DP_POOL, hkv=4, heads_q=64, row_layout="padded"),
        ),
        Cell(
            why="Step-5 dp4 decode 128 rows (page edges, 9215, spread), bf16 pool, "
            "k/v head slices of a packed 72-head row",
            spec=_step5(_STEP5_DECODE_128, pages=_DP_POOL, hkv=4, heads_q=64),
        ),
        Cell(
            why="Step-5 dp4 prefill 8192 rows of one request from 0, bf16 pool, "
            "contiguous padded k/v",
            spec=_step5(((0, 8192),), pages=_DP_POOL, hkv=4, heads_q=64, row_layout="padded"),
        ),
        Cell(
            why="Step-5 tp4 decode 128 rows, bf16 pool, 1 KV head, k/v head slices "
            "of a packed 18-head row",
            spec=_step5(_STEP5_DECODE_128, pages=_TP_POOL, hkv=1, heads_q=16),
        ),
        Cell(
            why="Step-5 tp4 prefill 8192 rows over 3 requests, a chunk ending at 9215, packed rows",
            spec=_step5(
                ((4103, 5113), (0, 3000), (17, 79)),
                pages=_TP_POOL,
                hkv=1,
                heads_q=16,
            ),
        ),
    )

    note = """
    Metadata consumed: none -- every input is an argument. The target passes
    `qsa_req_idx_per_token` (int32, the row's batch index) and
    `qsa_logical_positions` (int64) sliced to the step's rows,
    `qsa_block_table` unsliced (raw pool page ids, `-1` unallocated), and the
    layer pool's K and V role views of `get_buffers(i, kv_layout="HND")`. In
    the Step-5 target the views are `Step5CacheManager.get_kv_slot_buffers(
    layer, kv_layout="HND")[:, 0]` and `[:, 1]`, indexed by slot ids (the
    table is `kv_cache_block_offsets` divided by the scale of
    `get_block_offset_slot_scale`): a page stride of 46 pages, K and V one
    page apart inside the slot.

    Preconditions:
      - destination slots are unique across the batch: two rows naming one
        (page, slot) both store, unordered. The engine's mapping cannot
        collide.
      - `request_indices` and `logical_positions` are contiguous: the kernel
        gets no stride for them. A strided view is read through its base
        pointer and rows land at other rows' slots, silently (`is_valid`).
    Every other operand is read through its strides; the cells drive k/v as
    head slices of the packed QKV row and of the fused projection row and as
    contiguous `[T, Hkv, 256]` tensors, the pool's K and V role views at
    2-page and 46-page slot strides, and a contiguous table. The callable
    rejects loudly: mismatched or non-3-D/4-D K/V shapes, head geometry,
    `k_cache.shape[2] != tokens_per_block`, non-BF16 rows or pools, a
    non-int32 or non-2-D table, non-integer or wrong-length metadata, CPU
    operands, an empty pool or table. `rows == 0` returns before launching.

    The attention op's context and generation appends write identical
    bytes to each named slot for Step-5's 64/4 and 16/1 heads through the
    46-page slot layout. Its context append also zeroes the V plane after
    the last token of the request's final page. This op leaves those slots
    unchanged.

    Strides and the pool/table extents are Triton constexprs: each distinct
    layout or pool size compiles its own kernel. Refill tests exercise 256
    rows in 32 MTP7 verify blocks and 128 Step-5 decode rows, changing the
    positions or the whole batch while retaining the cache allocation.

    The kernel reads request indices and positions as int32. Page offsets
    use int64 arithmetic. Every Step-5 cell writes the last slot of a pool
    whose element offset exceeds 2^31. Row offsets must fit in int32.
    """

    def __call__(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        request_indices: torch.Tensor,
        logical_positions: torch.Tensor,
        block_table: torch.Tensor,
        tokens_per_block: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if k_cache.dtype != torch.bfloat16 or v_cache.dtype != torch.bfloat16:
            raise ValueError("Step-5 requires BF16 K and V pages")
        if k.dtype != torch.bfloat16 or v.dtype != torch.bfloat16:
            raise ValueError("Step-5 requires BF16 K and V inputs")
        _qsa_kernels.triton_qsa_paged_kv_store(
            k=k,
            v=v,
            k_cache=k_cache,
            v_cache=v_cache,
            request_indices=request_indices,
            logical_positions=logical_positions,
            block_table=block_table,
            tokens_per_block=tokens_per_block,
        )
        return k_cache, v_cache

    def reference(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        request_indices: torch.Tensor,
        logical_positions: torch.Tensor,
        block_table: torch.Tensor,
        tokens_per_block: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Both caches after the scatter, as fresh tensors; the inputs are not touched."""
        if k_cache.dtype != torch.bfloat16 or v_cache.dtype != torch.bfloat16:
            raise ValueError("Step-5 requires BF16 K and V pages")
        if k.dtype != torch.bfloat16 or v.dtype != torch.bfloat16:
            raise ValueError("Step-5 requires BF16 K and V inputs")
        expected_k, expected_v = k_cache.clone(), v_cache.clone()
        requests = request_indices.long()
        positions = logical_positions.long()
        columns = positions.div(tokens_per_block, rounding_mode="floor")
        table_rows, table_width = block_table.shape
        addressable = (
            (requests >= 0) & (requests < table_rows) & (positions >= 0) & (columns < table_width)
        )
        pages = block_table[
            requests.clamp(0, table_rows - 1), columns.clamp(0, table_width - 1)
        ].long()
        addressable &= (pages >= 0) & (pages < k_cache.shape[0])
        page, slot = pages[addressable], (positions % tokens_per_block)[addressable]
        expected_k[page, :, slot, :] = k[addressable]
        expected_v[page, :, slot, :] = v[addressable]
        return expected_k, expected_v

    def is_valid(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        request_indices: torch.Tensor,
        logical_positions: torch.Tensor,
        block_table: torch.Tensor,
        tokens_per_block: int,
    ) -> None:
        # The kernel reads these two as flat unit-stride buffers. Measured: a
        # column of a 2-wide buffer is read through its base pointer and the
        # rows land at other rows' slots, with nothing raised.
        assert request_indices.is_contiguous(), "request_indices must be a contiguous 1-D tensor"
        assert logical_positions.is_contiguous(), (
            "logical_positions must be a contiguous 1-D tensor"
        )


qsa_paged_kv_store = QsaPagedKvStore()
