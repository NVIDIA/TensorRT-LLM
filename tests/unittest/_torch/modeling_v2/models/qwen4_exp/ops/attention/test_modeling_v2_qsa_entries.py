# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU tests for the QSA attention entries the FP8 ModelCores run (`qsa_paged_index_store__stable_jit`,
`qsa_paged_kv_store__stable_jit`, `qsa_paged_sparse_gqa__stable_jit` and their kernels in
`qsa_triton_kernels__stable_jit`, the CuTe decode and prefill kernels, the decode prologue, the
index split plan, the draft-extend rows, the fp8 page widening and the spec-step metadata): every
certified cell against the entry's `reference` over the engine's paged state, plus the stable-JIT
kernels against the shared launchers, captured stores, and the kernels without cells against the
family's."""

import math
import zlib
from types import SimpleNamespace

import cuda.bindings.driver as cuda_drv
import pytest
import torch

from tensorrt_llm._torch.attention.backends.sparse.qsa.kernels import (
    triton_qsa_generation_token_mapping,
)
from tensorrt_llm._torch.modeling_v2.catalog._op import Cell
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention import (  # noqa: E501
    qsa_index_scores_cute__prefill as _isc,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention import (  # noqa: E501
    qsa_index_scores_groups_cute__decode as _igc,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention import (  # noqa: E501
    qsa_sparse_gqa_rowtile__prefill as _module,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention import (  # noqa: E501
    qsa_sparse_gqa_splitk_cute__decode as mod,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention import (  # noqa: E501
    qsa_triton_kernels__stable_jit as _stable,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention.draft_continue_rows__decode import (  # noqa: E501
    draft_continue_select,
    draft_rows_gather,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention.qsa_fp8_pages_to_bf16__prefill import (  # noqa: E501
    qsa_fp8_pages_to_bf16 as _f2b_op,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention.qsa_index_split_plan__decode import (  # noqa: E501
    index_split_plan,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention.qsa_paged_index_scores import (  # noqa: E501
    qsa_paged_index_scores,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention.qsa_paged_index_store__stable_jit import (  # noqa: E501
    qsa_paged_index_store,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention.qsa_paged_kv_store__stable_jit import (  # noqa: E501
    qsa_paged_kv_store,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention.qsa_paged_sparse_gqa__stable_jit import (  # noqa: E501
    qsa_paged_sparse_gqa,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention.qsa_sparse_gqa_grouped_cute__decode import (  # noqa: E501
    qsa_sparse_gqa_grouped_cute as _sgg_op,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention.qsa_sparse_gqa_rowtile__prefill import (  # noqa: E501
    _PLAN_SMEM_LIMIT,
    _plan_smem,
    plan_rows,
    rows_per_group,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention.qsa_sparse_gqa_rowtile__prefill import (  # noqa: E501
    qsa_sparse_gqa_rowtile as _rtl_op,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention.qsa_sparse_gqa_splitk_cute__decode import (  # noqa: E501
    qsa_sparse_gqa_splitk_cute as _sgc_op,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention.qsa_spec_step_metadata__decode import (  # noqa: E501
    qsa_spec_step_metadata,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention.qsa_topk_expand_cluster__decode import (  # noqa: E501
    qsa_topk_expand_cluster as _tkc_op,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention.qsa_topk_expand_cluster__decode import (  # noqa: E501
    supports,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention.qsa_topk_expand_decode import (  # noqa: E501
    qsa_topk_expand_decode as family_op,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention.qsa_topk_rows_cute__prefill import (  # noqa: E501
    qsa_topk_rows as _tkr_op,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention.qsa_topk_rows_cute__prefill import (  # noqa: E501
    supports as _tkr_supports,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention.qwen4_exp_attn_decode_prologue__decode import (  # noqa: E501
    qwen4_exp_attn_decode_prologue as _pro_op,
)

__extra_import_path__ = ["../../../.."]
from _cells import certified_cells  # noqa: E402 — needs the path declared above
from _validating import (  # noqa: E402,F401 — needs the path declared above; fixture by name
    assert_within_ulp,
    certifying,
)

assert torch.cuda.is_available(), "the attention entries require a CUDA device"

DEV = "cuda"
#: The element offset a straddling cell's pages lie on both sides of: a 32-bit offset breaks.
_OFFSET_EDGE = 2**31


def _seed(text: str) -> int:
    """A seed that is the same in every process; `hash()` of a str is not."""
    return zlib.crc32(text.encode())


def _bits(tensor: torch.Tensor) -> torch.Tensor:
    as_int = {1: torch.uint8, 2: torch.int16, 4: torch.int32}[tensor.element_size()]
    return tensor.contiguous().view(as_int)


def _hole(spec, table, allocated_cols):
    """One row that resolves to no slot: its (request, position)."""
    assert spec["hole"] == "unallocated_page", spec["hole"]
    assert int(table[0, allocated_cols[0]]) == -1
    return 0, allocated_cols[0] * spec["tokens_per_block"]


def _index_store_compare(out, ref) -> None:
    """Bitwise over both whole planes, as raw bits: a store is a move with one conversion that
    `reference` performs too, and comparing every slot is the stray-write check."""
    for name, got, want in zip(("index_cache", "position_cache"), out, ref):
        assert got.dtype == want.dtype, (name, got.dtype, want.dtype)
        assert got.shape == want.shape, (name, got.shape, want.shape)
        torch.testing.assert_close(
            _bits(got), _bits(want), rtol=0, atol=0, msg=lambda m, n=name: f"{n}: {m}"
        )


KEY_FILL = -7.0
POS_FILL = -7
ENGINE_MAX_NUM_TOKENS = 16384


def _key_fill_bits() -> int:
    return int(_bits(torch.tensor([KEY_FILL], dtype=torch.bfloat16))[0])


def _shared_page_planes(spec, extras: dict):
    """The NVFP4-KV pool's side planes: a page holds the `layers` index-K pages then the position
    page, so both caches are strided views of one allocation."""
    layers, tpb, hkv, head_dim, axes, pages = (
        spec[k] for k in ("layers", "tokens_per_block", "hkv", "head_dim", "axes", "pages")
    )
    index_bytes = tpb * hkv * head_dim * 2
    page = torch.empty(pages, layers * index_bytes + tpb * axes * 4, dtype=torch.uint8, device=DEV)
    page[:, : layers * index_bytes].view(torch.bfloat16).fill_(KEY_FILL)
    page[:, layers * index_bytes :].view(torch.int32).fill_(POS_FILL)
    index_cache = page[:, (layers - 1) * index_bytes : layers * index_bytes].view(torch.bfloat16)
    index_cache = index_cache.view(pages, tpb, hkv, head_dim)
    position_cache = page[:, layers * index_bytes :].view(torch.int32).view(pages, tpb, axes)
    assert index_cache.stride() == (spec["page_stride"], hkv * head_dim, head_dim, 1)
    assert position_cache.stride() == spec["position_strides"]
    extras["roles"] = page[:, : (layers - 1) * index_bytes]
    return index_cache, position_cache


def _coalesced_planes(spec, extras: dict):
    """The default target's bf16 index pool: the sparse layers' INDEX_KEY buffers coalesced into
    one allocation, the cell's plane a strided view; positions in their own pool."""
    layers, layer, tpb, hkv, head_dim, axes, pages = (
        spec[k] for k in ("layers", "layer", "tokens_per_block", "hkv", "head_dim", "axes", "pages")
    )
    pool = torch.full(
        (pages, layers, tpb, hkv, head_dim), KEY_FILL, dtype=torch.bfloat16, device=DEV
    )
    index_cache = pool[:, layer]
    assert index_cache.stride() == (spec["page_stride"], hkv * head_dim, head_dim, 1)
    position_cache = torch.full((pages, tpb, axes), POS_FILL, dtype=torch.int32, device=DEV)
    extras["coalesced"] = (pool, layer)
    return index_cache, position_cache


def _other_layers_untouched(pool: torch.Tensor, layer: int) -> None:
    fill, bits = _key_fill_bits(), pool.view(torch.int16)
    for start in range(0, pool.shape[0], 16384):
        band = bits[start : start + 16384]
        for other in range(pool.shape[1]):
            if other != layer:
                assert bool((band[:, other] == fill).all()), (
                    f"layer {other}'s index plane moved in pages {start}..{start + band.shape[0]}"
                )


def _index_store_build(spec, seed: int, planes=None):
    """The op's kwargs and extras for one cell, storing into `planes` when given."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    tpb, hkv, head_dim, axes = (spec[k] for k in ("tokens_per_block", "hkv", "head_dim", "axes"))
    slots, width, pages = spec["slots"], spec["width"], spec["pages"]
    segments = spec["segments"]
    requests = [r for r, (_, n) in enumerate(segments) for _ in range(n)]
    positions = [p for start, n in segments for p in range(start, start + n)]
    rows = len(positions)

    table = torch.randint(0, pages, (slots, width), generator=gen, dtype=torch.int32)
    order = torch.randperm(pages, generator=gen).to(torch.int32)
    used, allocated_cols = 0, []
    for r, (start, n) in enumerate(segments):
        cols = (start + n - 1) // tpb + 1
        table[r] = -1
        table[r, :cols] = order[used : used + cols]
        used += cols
        allocated_cols.append(cols)
    assert used <= pages and len(segments) <= slots, "pool or table too small for the batch"
    if spec.get("straddle"):
        # The last row stores into the pool's last page: rows land on both sides of 2^31.
        last_start, last_rows = segments[-1]
        column = (last_start + last_rows - 1) // tpb
        live = table[: len(segments)]
        holder = (live == pages - 1).nonzero()
        if len(holder):
            live[holder[0, 0], holder[0, 1]] = live[len(segments) - 1, column]
        live[len(segments) - 1, column] = pages - 1
    if spec["hole"] is not None:
        request, position = _hole(spec, table, allocated_cols)
        requests.append(request)
        positions.append(position)
        rows += 1
    table = table.to(DEV)

    projection = torch.randn(
        rows, spec["index_heads"] + hkv, head_dim, generator=gen, dtype=torch.float32
    ).to(device=DEV, dtype=spec["key_dtype"])
    token_k = projection[:, spec["index_heads"] :]
    if spec["key_layout"] == "fused_row":
        # The fused projection row in heads of 128; the raw index key is the second to last.
        heads = spec.get("row_width", 14080) // head_dim
        row = torch.randn(rows, heads, head_dim, generator=gen, dtype=torch.float32)
        token_k = row.to(device=DEV, dtype=spec["key_dtype"])[:, heads - 2 : heads - 2 + hkv]
        assert token_k.stride(0) == heads * head_dim

    request_indices = torch.tensor(requests, dtype=spec["request_dtype"], device=DEV)
    logical_positions = torch.tensor(positions, dtype=spec["position_dtype"], device=DEV)
    # Three distinct axes (an image span) in the engine's `[3, max_num_tokens]` buffer.
    coords = logical_positions.to(torch.int32)[:, None] + 7 * torch.arange(
        3, dtype=torch.int32, device=DEV
    )
    buffer = torch.full((3, ENGINE_MAX_NUM_TOKENS), -1, dtype=torch.int32, device=DEV)
    buffer[:, :rows] = coords.t()
    coords = buffer[:, :rows].t()

    extras = {}
    position_cache = None
    if planes is not None:
        index_cache, position_cache = planes
    elif spec["cache_layout"] == "shared_page":
        index_cache, position_cache = _shared_page_planes(spec, extras)
    elif spec["cache_layout"] == "coalesced":
        index_cache, position_cache = _coalesced_planes(spec, extras)
    else:
        index_cache = torch.full((pages, tpb, hkv, head_dim), KEY_FILL, device=DEV)
        index_cache = index_cache.to(torch.bfloat16)
    if position_cache is None:
        position_cache = torch.full((pages, tpb, axes), POS_FILL, dtype=torch.int32, device=DEV)
    args = dict(
        token_k=token_k, position_coordinates=coords, index_cache=index_cache,
        position_cache=position_cache, request_indices=request_indices,
        logical_positions=logical_positions, block_table=table, tokens_per_block=tpb,
    )  # fmt: skip
    return args, extras


def _check_index_store(cell, monkeypatch) -> None:
    args, extras = _index_store_build(cell.spec, seed=_seed(cell.why))
    if cell.spec.get("straddle"):
        assert (cell.spec["pages"] - 1) * args["index_cache"].stride(0) >= _OFFSET_EDGE
    ref = qsa_paged_index_store.reference(**args)
    out = qsa_paged_index_store(**args)
    assert out[0] is args["index_cache"] and out[1] is args["position_cache"]
    _index_store_compare(out, ref)
    if "roles" in extras:
        assert bool((extras["roles"].view(torch.int16) == _key_fill_bits()).all()), (
            "another index-K role of the shared page moved"
        )
    if "coalesced" in extras:
        _other_layers_untouched(*extras["coalesced"])


def _kv_store_compare(out, ref) -> None:
    """Bitwise over both role planes, which together are the whole pool: the stray-write check."""
    for name, got, want in zip(("k_cache", "v_cache"), out, ref):
        assert got.dtype == want.dtype, (name, got.dtype, want.dtype)
        assert got.shape == want.shape, (name, got.shape, want.shape)
        torch.testing.assert_close(
            _bits(got), _bits(want), rtol=0, atol=0, msg=lambda m, n=name: f"{n}: {m}"
        )


FILL = -2.0


def _check(result):
    err, *value = result
    assert err == cuda_drv.CUresult.CUDA_SUCCESS, err
    return value[0] if len(value) == 1 else value


class _ArrayInterface:
    def __init__(self, ptr: int, nbytes: int):
        self.__cuda_array_interface__ = dict(
            shape=(nbytes,), strides=None, typestr="|u1", data=(ptr, False), version=2
        )


class _KvEnginePool:
    """Layer `layer_slot`'s K and V views of the stock manager's QSA pool at `pages` pages. The
    range is reserved whole; memory is mapped only under the K and V planes of `touched` pages
    and page 0 (the tensor's base pointer)."""

    def __init__(self, spec, touched):
        dtype = spec["cache_dtype"]
        elem = torch.empty((), dtype=dtype).element_size()
        hkv, tpb, dim = spec["hkv"], spec["tokens_per_block"], spec["head_dim"]
        self.pages, self.touched = spec["pages"], sorted(set(touched))
        self.role = hkv * tpb * dim
        self.stride = spec["role_pages"] * self.role
        self.own = spec["layer_slot"] * 2 * self.role

        def planes(page):
            """This layer's K and V planes of `page`, in bytes of the range."""
            lo = (page * self.stride + self.own) * elem
            return lo, lo + 2 * self.role * elem

        self.written = [planes(p) for p in self.touched]
        dev = torch.cuda.current_device()
        prop = cuda_drv.CUmemAllocationProp()
        prop.type = cuda_drv.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
        prop.location.type = cuda_drv.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
        prop.location.id = dev
        gran = _check(
            cuda_drv.cuMemGetAllocationGranularity(
                prop,
                cuda_drv.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_RECOMMENDED,
            )
        )
        self.size = -(-self.pages * self.stride * elem // gran) * gran
        self.va = int(_check(cuda_drv.cuMemAddressReserve(self.size, gran, 0, 0)))
        merged = []
        for lo, hi in sorted({planes(0), *self.written}):
            lo, hi = lo // gran * gran, min(-(-hi // gran) * gran, self.size)
            if merged and lo <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], hi)
            else:
                merged.append([lo, hi])
        access = cuda_drv.CUmemAccessDesc()
        access.location.type = cuda_drv.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
        access.location.id = dev
        access.flags = cuda_drv.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
        self.maps, self.spans = [], merged
        for lo, hi in merged:
            handle = _check(cuda_drv.cuMemCreate(hi - lo, prop, 0))
            ptr = cuda_drv.CUdeviceptr(self.va + lo)
            _check(cuda_drv.cuMemMap(ptr, hi - lo, 0, handle, 0))
            self.maps.append((ptr, hi - lo, handle))
            _check(cuda_drv.cuMemSetAccess(ptr, hi - lo, [access], 1))

        self.raw = torch.as_tensor(_ArrayInterface(self.va, self.size), device=DEV)
        pool = self.raw.view(dtype).as_strided(
            (self.pages, 2, hkv, tpb, dim),
            (self.stride, self.role, tpb * dim, dim, 1),
            self.own,
        )
        self.k, self.v = pool[:, 0], pool[:, 1]
        self.index = torch.tensor(self.touched, dtype=torch.long, device=DEV)
        self.fill()

    def fill(self) -> None:
        pattern = _bits(torch.full((2,), FILL, dtype=torch.bfloat16).to(self.k.dtype))
        for lo, hi in self.spans:
            self.raw[lo:hi].view(pattern.dtype).fill_(int(pattern[0]))
        torch.cuda.synchronize()
        self.before = [self.raw[lo:hi].clone() for lo, hi in self.spans]

    def dense(self, table: torch.Tensor):
        """`(k, v, table)`: copies of the touched pages and `table` renumbered into them."""
        remap = torch.full((self.pages,), -1, dtype=torch.int32, device=DEV)
        remap[self.index] = torch.arange(len(self.touched), dtype=torch.int32, device=DEV)
        renamed = torch.where(table >= 0, remap[table.clamp_min(0).long()], -1).to(torch.int32)
        return self.k[self.index].clone(), self.v[self.index].clone(), renamed.contiguous()

    def gathered(self):
        return self.k[self.index], self.v[self.index]

    def assert_rest_unchanged(self) -> None:
        torch.cuda.synchronize()
        for (lo, hi), before in zip(self.spans, self.before):
            keep = torch.ones(hi - lo, dtype=torch.bool, device=DEV)
            for p_lo, p_hi in self.written:
                if p_hi > lo and p_lo < hi:
                    keep[max(p_lo, lo) - lo : min(p_hi, hi) - lo] = False
            assert torch.equal(self.raw[lo:hi][keep], before[keep]), (
                f"bytes [{lo}, {hi}) of the pool changed outside the touched pages' planes"
            )

    def close(self) -> None:
        torch.cuda.synchronize()
        del self.k, self.v, self.raw
        for ptr, size, handle in self.maps:
            _check(cuda_drv.cuMemUnmap(ptr, size))
            _check(cuda_drv.cuMemRelease(handle))
        _check(cuda_drv.cuMemAddressFree(cuda_drv.CUdeviceptr(self.va), self.size))


def _kv_store_build(spec, seed: int):
    """`(op kwargs, pool)`: a contiguous pool, or a `_KvEnginePool` for a `pool="engine"` cell."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    tpb, hkv, head_dim = spec["tokens_per_block"], spec["hkv"], spec["head_dim"]
    slots, width, pages = spec["slots"], spec["width"], spec["pages"]
    engine = spec.get("pool") == "engine"
    segments = spec["segments"]
    requests = [r for r, (_, n) in enumerate(segments) for _ in range(n)]
    positions = [p for start, n in segments for p in range(start, start + n)]

    table = torch.randint(0, pages, (slots, width), generator=gen, dtype=torch.int32)
    order = torch.randperm(pages, generator=gen).to(torch.int32)
    if engine:
        # The first row's page is the pool's last one, whose planes are its highest bytes.
        first = segments[0][0] // tpb
        last = int((order == pages - 1).nonzero()[0])
        order[[first, last]] = order[[last, first]]
    used, allocated_cols = 0, []
    for r, (start, n) in enumerate(segments):
        cols = (start + n - 1) // tpb + 1
        assert cols <= width, f"request {r} ends past the table's {width} columns"
        table[r] = -1
        table[r, :cols] = order[used : used + cols]
        used += cols
        allocated_cols.append(cols)
    assert used <= pages and len(segments) <= slots, "pool or table too small for the batch"
    if spec["hole"] is not None:
        request, position = _hole(spec, table, allocated_cols)
        requests.append(request)
        positions.append(position)

    rows = len(positions)
    assert rows == spec.get("rows", rows), (rows, spec["rows"])
    heads = spec["heads_q"] + 2 * hkv + spec.get("row_pad_heads", 0)
    qkv = torch.randn(rows, heads, head_dim, generator=gen, dtype=torch.float32)
    qkv = qkv.to(device=DEV, dtype=spec["row_dtype"])
    assert qkv.stride(0) == spec.get("row_stride", qkv.stride(0)), qkv.stride(0)
    k = qkv[:, spec["heads_q"] : spec["heads_q"] + hkv]
    v = qkv[:, spec["heads_q"] + hkv : spec["heads_q"] + 2 * hkv]
    touched = [int(table[r, p // tpb]) for r, p in zip(requests, positions)]
    table = table.to(DEV)

    if engine:
        pool = _KvEnginePool(spec, [t for t in touched if t >= 0])
        k_cache, v_cache = pool.k, pool.v
    else:
        pool = torch.full(
            (pages, 2, hkv, tpb, head_dim), FILL, dtype=torch.bfloat16, device=DEV
        ).to(spec["cache_dtype"])
        k_cache, v_cache = pool[:, 0], pool[:, 1]
    args = dict(
        k=k, v=v, k_cache=k_cache, v_cache=v_cache,
        request_indices=torch.tensor(requests, dtype=spec["request_dtype"], device=DEV),
        logical_positions=torch.tensor(positions, dtype=spec["position_dtype"], device=DEV),
        block_table=table, tokens_per_block=tpb,
    )  # fmt: skip
    return args, pool


def _kv_engine_reference(args, pool: _KvEnginePool):
    """The entry's reference over a dense copy of the touched pages."""
    dense_k, dense_v, renamed = pool.dense(args["block_table"])
    return qsa_paged_kv_store.reference(
        **{**args, "k_cache": dense_k, "v_cache": dense_v, "block_table": renamed}
    )


def _check_kv_store(cell, monkeypatch) -> None:
    args, pool = _kv_store_build(cell.spec, seed=_seed(cell.why))
    if not isinstance(pool, _KvEnginePool):
        before = pool.clone()
        ref = qsa_paged_kv_store.reference(**args)
        out = qsa_paged_kv_store(**args)
        assert out[0] is args["k_cache"] and out[1] is args["v_cache"]
        _kv_store_compare(out, ref)
        wrote = not torch.equal(_bits(pool), _bits(before))
        assert wrote == bool(cell.spec["segments"]), "a cell with rows writes, an empty one not"
        return
    try:
        top = max(pool.touched)
        assert top == pool.pages - 1, (top, pool.pages)
        assert top * pool.k.stride(0) >= 2**32, top * pool.k.stride(0)
        before = tuple(t.clone() for t in pool.gathered())
        ref = _kv_engine_reference(args, pool)
        out = qsa_paged_kv_store(**args)
        assert out[0] is args["k_cache"] and out[1] is args["v_cache"]
        got = pool.gathered()
        _kv_store_compare(got, ref)
        pool.assert_rest_unchanged()
        assert any(not torch.equal(_bits(g), _bits(b)) for g, b in zip(got, before)), "no write"
    finally:
        pool.close()


def _gqa_compare(out: torch.Tensor, ref: torch.Tensor) -> None:
    """4 ulp of each (row, head)'s magnitude and 2 ulp of relative RMS in q's dtype, the band of
    every sparse GQA entry here. The kernels round softmax probabilities to the cache dtype
    before P.V, so the error tracks the averaged values rather than the output, and a gated
    output is rounded twice; a page-shifted table or a dropped scale or token falls outside it."""
    assert out.dtype == ref.dtype, (out.dtype, ref.dtype)
    assert out.shape == ref.shape, (out.shape, ref.shape)
    if out.numel() == 0:
        return
    assert_within_ulp(out, ref, element_ulp=4.0, rms_ulp=2.0)


#: NaN's bit pattern per pool dtype, filled through an integer view (not every fill takes e4m3).
_NAN_BITS = {torch.bfloat16: (torch.int16, 0x7FC0), torch.float8_e4m3fn: (torch.uint8, 0x7F)}


def _selected_tokens(positions, seed, compress_ratio, token_topk, shared=False, chunk=None):
    """QSA's expansion layout: a random `min(available, block_topk)`-subset of the complete
    visible groups expanded to their tokens, the incomplete trailing group, then `-1`, front-packed.
    `shared`: every row ranks the groups by one score vector, as real selections overlap."""
    block_topk = token_topk // compress_ratio
    final_topk = token_topk + compress_ratio - 1
    gen = torch.Generator(device=DEV).manual_seed(seed)
    rows = positions.numel()
    visible = positions.long() + 1
    available = visible // compress_ratio
    taken = available.clamp(max=block_topk)
    width = max(block_topk, int(available.max().item()) if rows else 0)
    out = torch.empty(rows, final_topk, dtype=torch.int32, device=DEV)
    column = torch.arange(final_topk, device=DEV)[None, :]
    step = chunk or max(rows, 1)
    for start in range(0, rows, step):
        stop = min(start + step, rows)
        avail, take, vis = available[start:stop], taken[start:stop], visible[start:stop]
        if shared:
            scores = torch.rand(1, width, generator=gen, device=DEV).expand(stop - start, -1)
            gen.manual_seed(seed)
        else:
            scores = torch.rand(stop - start, width, generator=gen, device=DEV)
        group_ids = torch.arange(width, device=DEV)[None, :]
        scores = torch.where(group_ids < avail[:, None], scores, torch.inf)
        chosen = scores.argsort(dim=1)[:, :block_topk]
        group_of_column = (column // compress_ratio).clamp(max=block_topk - 1)
        body = torch.gather(chosen, 1, group_of_column.expand(stop - start, -1))
        body = body * compress_ratio + column % compress_ratio
        in_body = column < (take * compress_ratio)[:, None]
        tail_column = column - (take * compress_ratio)[:, None]
        tail = (avail * compress_ratio)[:, None] + tail_column
        in_tail = ~in_body & (tail_column >= 0) & (tail < vis[:, None])
        out[start:stop] = torch.where(in_body, body, torch.where(in_tail, tail, -1)).to(torch.int32)
    return out


def _straddling_pages(spec, needed: int, edge: int = _OFFSET_EDGE) -> int:
    """Pool size whose last `needed` pages lie on both sides of `edge` elements of the K plane."""
    role_page = spec["kv_heads"] * spec["tokens_per_block"] * spec["head_dim"]
    edge_page = math.ceil((edge - 2 * spec["layer"] * role_page) / (spec["slot_pages"] * role_page))
    return max(edge_page + needed // 2, needed)


def _paged_kv_state(spec, seed, dtype, pool_pages_of, slot_pages=2, layer=0, chunk=None,
                    scratch=False) -> SimpleNamespace:  # fmt: skip
    """The engine's paged K/V: a `[slots, pages]` table over seeded-permuted slots, `-1` past each
    sequence; K and V layer `layer`'s role planes of a NaN `[pool_pages, slot_pages, kv, tpb, D]`
    pool, or with `scratch` two contiguous pools (what `qsa_fp8_pages_to_bf16` writes)."""
    gen = torch.Generator(device=DEV).manual_seed(seed)
    tpb, kv, d = spec["tokens_per_block"], spec["kv_heads"], spec["head_dim"]
    segments = list(spec["segments"])
    positions = torch.cat([torch.arange(s, s + n, device=DEV) for s, n in segments])
    req = torch.cat([torch.full((n,), i, device=DEV) for i, (_, n) in enumerate(segments)])
    slots = spec["slots"]
    assert len(segments) <= slots
    slot_of = torch.randperm(slots, generator=torch.Generator().manual_seed(seed))[: len(segments)]
    mapped = [math.ceil((s + n) / tpb) for s, n in segments]
    assert max(mapped) <= spec["pages"]
    needed = sum(mapped) + 7
    pool_pages = pool_pages_of(needed)
    assert pool_pages >= needed
    first = pool_pages - needed
    page_ids = first + torch.randperm(needed, generator=gen, device=DEV).to(torch.int32)
    table = torch.full((slots, spec["pages"]), -1, dtype=torch.int32, device=DEV)
    cursor = 0
    for slot, count in zip(slot_of.tolist(), mapped):
        table[slot, :count] = page_ids[cursor : cursor + count]
        cursor += count
    if scratch:
        k, v = (torch.randn((pool_pages, kv, tpb, d), generator=gen, device=DEV).to(dtype)
                for _ in range(2))  # fmt: skip
    else:
        bits, nan = _NAN_BITS[dtype]
        pool = torch.full((pool_pages, slot_pages, kv, tpb, d), nan, dtype=bits, device=DEV)
        pool = pool.view(dtype)
        for p0 in range(first, pool_pages, chunk or needed):
            p1 = min(p0 + (chunk or needed), pool_pages)
            fresh = torch.randn(p1 - p0, 2, kv, tpb, d, generator=gen, device=DEV)
            pool[p0:p1, 2 * layer : 2 * layer + 2] = fresh.to(dtype)
        k, v = pool[:, 2 * layer], pool[:, 2 * layer + 1]
    rows = slot_of.to(DEV)[req]
    return SimpleNamespace(gen=gen, positions=positions, rows=rows, table=table, k=k, v=v)


def _assert_straddles(args, edge: int = _OFFSET_EDGE) -> None:
    """The mapped pages put both planes' element offsets on both sides of `edge`."""
    table = args["block_table"]
    pages = table[(table >= 0) & (table < args["k_cache"].shape[0])].long()
    for name in ("k_cache", "v_cache"):
        plane = args[name]
        ends = plane.storage_offset() + pages * plane.stride(0) + plane[0].numel() - 1
        assert bool((ends >= edge).any()), f"{name}: no mapped page lies past {edge}"
        assert bool((ends < edge).any()), f"{name}: every mapped page lies past {edge}"


def _assert_prefill_selection(selected, positions, spec) -> None:
    """The precondition the prefill kernels cannot check: front-packed, and exactly as many
    valid entries as the per-row scan bound the positions give."""
    valid = selected >= 0
    columns = torch.arange(selected.shape[1], device=selected.device)[None, :]
    assert bool((valid == (columns < valid.sum(1)[:, None])).all())
    cr, visible = spec["compress_ratio"], positions.long() + 1
    bound = (visible // cr).clamp(max=spec["token_topk"] // cr) * cr + visible % cr
    assert torch.equal(valid.sum(1), bound)


def _refill(args, seed, selection) -> None:
    """The engine's next step in the call's own buffers: new q, gate, selection and mapped K/V."""
    gen = torch.Generator(device=DEV).manual_seed(seed)
    for name in ("q", "output_gate"):
        if args.get(name) is not None:
            view = args[name]
            view.copy_(torch.randn(view.shape, generator=gen, device=DEV).to(view.dtype))
    args["selected_tokens"].copy_(selection(args))
    pages = args["block_table"][args["block_table"] >= 0].long()
    for name in ("k_cache", "v_cache"):
        plane = args[name]
        bits = _NAN_BITS[plane.dtype][0]
        fresh = torch.randn((pages.numel(), *plane.shape[1:]), generator=gen, device=DEV)
        plane.view(bits)[pages] = fresh.to(plane.dtype).view(bits)


def _captured(fn, refill):
    """`fn()` captured in a CUDA graph, `refill()` run, the graph replayed: the captured output."""
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fn()
    refill()
    graph.replay()
    torch.cuda.synchronize()
    return out


def _replay_in_a_graph(entry, args, refill, first) -> None:
    """Captured once, inputs refilled in place, replayed: within the band of the new inputs'
    reference and bitwise an eager call on them."""
    replayed = _captured(lambda: entry(**args), refill).clone()
    assert not torch.equal(replayed, first), "the replay did not read the refilled inputs"
    _gqa_compare(replayed, entry.reference(**args))
    assert torch.equal(replayed, entry(**args)), "the replay differs from an eager call"


class _LaunchRecorder:
    """Records a kernel's grid and PDL flag, then delegates to the kernel."""

    def __init__(self, inner, name, log):
        self._inner, self._name, self._log = inner, name, log

    def __getitem__(self, grid):
        entry = [self._name, tuple(grid), False]
        self._log.append(entry)
        launch = self._inner[grid]

        def run(*args, **kwargs):
            entry[2] = bool(kwargs.get("launch_pdl", False))
            return launch(*args, **kwargs)

        return run

    def __call__(self, selected_tokens, *args, **kwargs):
        # the row-tile token plan: one CTA a group (its 10th argument); the block plan: its 9th
        grid = (args[8],) if self._name == "_group_plan" else (args[7],)
        self._log.append([self._name, grid, False])
        return self._inner(selected_tokens, *args, **kwargs)

    def warmup(self, *args, **kwargs):
        """A compile-only call (`jit_variants.compile_only`): no launch to record."""
        return self._inner.warmup(*args, **kwargs)


def _record_launches(monkeypatch, module, names) -> list:
    """Which of `module`'s kernels the next calls launch, in order: [name, grid, PDL]."""
    log: list = []
    for name in names:
        monkeypatch.setattr(module, name, _LaunchRecorder(getattr(module, name), name, log))
    return log


_KERNELS = {
    "_qsa_prefill_pair_stable_kernel": "prefill",
    "_qsa_splitk_stable_kernel": "splitk",
    "_qsa_merge_stable_kernel": "merge",
}


def _row_gate(q, spec):
    """The output gate's columns of the fused row `q` is read off: after q, k and v."""
    rows, d = q.shape[0], spec["head_dim"]
    row = q.as_strided((rows, q.stride(0)), (q.stride(0), 1))
    start = (spec["q_heads"] + 2 * spec["kv_heads"]) * d
    return row[:, start : start + spec["q_heads"] * d]


def _sparse_gqa_selection(spec, seed):
    positions = torch.cat([torch.arange(s, s + n, device=DEV) for s, n in spec["segments"]])
    return _selected_tokens(positions, seed, spec["compress_ratio"], spec["token_topk"])


def _sparse_gqa_build(spec, seed):
    """One cell's args: q off the packed or the fused projection row (`row_heads` heads)."""
    st = _paged_kv_state(
        spec, seed, spec["cache_dtype"], lambda needed: spec.get("pool_pages", needed),
        slot_pages=spec.get("slot_pages", 2), layer=spec.get("layer", 0),
    )  # fmt: skip
    rows, d, q_heads = st.positions.numel(), spec["head_dim"], spec["q_heads"]
    fused = spec["q_layout"] == "fused_row"
    row_heads = spec.get("row_heads", 55 if fused else q_heads + 2 * spec["kv_heads"])
    row = torch.randn(rows, row_heads * d, generator=st.gen, device=DEV).to(spec["q_dtype"])
    q = row.view(rows, row_heads, d)[:, :q_heads]
    args = dict(
        q=q, k_cache=st.k, v_cache=st.v, block_table=st.table,
        selected_tokens=_sparse_gqa_selection(spec, seed + 3),
        request_indices=st.rows.to(spec["request_dtype"]),
        tokens_per_block=spec["tokens_per_block"], softmax_scale=d**-0.5,
    )  # fmt: skip
    if spec["prefill_pair"]:
        args.update(query_positions=st.positions, compress_ratio=spec["compress_ratio"])
    if spec.get("gate") == "fused_row":
        assert fused, "the gate is read off the fused row"
        if spec.get("gate_fused", True):
            args.update(output_gate=_row_gate(q, spec))
    return args


def _check_sparse_gqa(cell, monkeypatch) -> None:
    """The cell's branch (its kernels, grid and PDL, recorded), then the band; a launch with no
    merge refuses the gate (the call site applies it after); a `capture` cell is replayed."""
    launches = _record_launches(monkeypatch, _stable, _KERNELS)
    spec, seed = cell.spec, sum(map(ord, cell.why))
    args = _sparse_gqa_build(spec, seed)
    q, rows = args["q"], args["q"].shape[0]
    assert rows == spec.get("rows", rows)
    if "row_heads" in spec:
        assert q.stride(0) == spec["row_heads"] * spec["head_dim"]
        if "output_gate" in args:
            gate = args["output_gate"]
            assert gate.stride(0) == q.stride(0)
            assert gate.untyped_storage().data_ptr() == q.untyped_storage().data_ptr()
    if "rows_per_request" in spec:
        assert {n for _, n in spec["segments"]} == {spec["rows_per_request"]}
    if "offset_edge" in spec:
        _assert_straddles(args, spec["offset_edge"])
    if spec["prefill_pair"]:
        _assert_prefill_selection(args["selected_tokens"], args["query_positions"], spec)
    out = qsa_paged_sparse_gqa(**args)
    assert [_KERNELS[name] for name, _, _ in launches] == list(spec["launches"])
    assert launches[0][1][:2] == (rows, spec["kv_heads"])
    if "splits" in spec:
        assert launches[0][1][2] == spec["splits"], launches
    assert all(pdl == spec.get("pdl", False) for _, _, pdl in launches), launches
    if "output_gate" in args:
        gated = (q, args["k_cache"], args["selected_tokens"], args["output_gate"])
        assert qsa_paged_sparse_gqa.fuses_output_gate(*gated)
    assert out.shape == (rows, spec["q_heads"], spec["head_dim"])
    assert out.dtype == q.dtype and out.is_contiguous()
    assert not bool(out.isnan().any())
    _gqa_compare(out, qsa_paged_sparse_gqa.reference(**args))
    if spec.get("gate") == "fused_row" and not spec.get("gate_fused", True):
        gate = _row_gate(q, spec)
        assert not qsa_paged_sparse_gqa.fuses_output_gate(
            q, args["k_cache"], args["selected_tokens"], gate
        )
        with pytest.raises(ValueError, match="output-gate fusion requires"):
            qsa_paged_sparse_gqa(**args, output_gate=gate)
    if spec.get("capture"):
        eager = [tuple(entry) for entry in launches]
        del launches[:]

        def refill():
            assert [tuple(entry) for entry in launches] == eager, "the capture's launches"
            _refill(args, seed + 1, lambda a: _sparse_gqa_selection(spec, seed + 4))

        _replay_in_a_graph(qsa_paged_sparse_gqa, args, refill, out)


PRO_D, PRO_IH, PRO_ID, PRO_TPB, PRO_CR, PRO_ROT, PRO_WIDTH, PRO_SLOTS = (
    256, 4, 128, 32, 4, 64, 8196, 8
)  # fmt: skip
#: (q heads, KV heads) per rank; fused row `[q | k | v | gate | index q 4 x 128, k | v slot]`.
PRO_GEOMS = {
    "tp4": (6, 1), "tp2": (12, 1), "dep4": (24, 2),
    "qwen4_tp1": (16, 2), "qwen4_tp2": (8, 1), "qwen4_tp4": (4, 1),
}  # fmt: skip
PRO_ROLE_PAGES, PRO_LAYER_SLOT, PRO_INDEX_LAYERS = 24, 11, 12
#: One bf16 step in 2^-8 units of the row scale; the relative RMS bound is empirical.
PRO_ELEMENT_ULP, PRO_RMS_ULP = 2.0, 0.05


def _pro_geometry(geom):
    hq, hk = PRO_GEOMS[geom]
    qkv = (hq + 2 * hk) * PRO_D
    iq_col = qkv + hq * PRO_D
    return hq, hk, qkv, iq_col, iq_col + (PRO_IH + 2) * PRO_ID


def _pro_edge_rows(proj, hq, hk) -> None:
    """Zero, -0.0 and outlier blocks in the k head past the rotary prefix and in the v head."""
    k0, v0 = hq * PRO_D, (hq + hk) * PRO_D
    edges = (
        (0, slice(k0 + 128, k0 + 144), 0.0),
        (1, slice(k0 + 160, k0 + 176), -0.0),
        (2, slice(k0 + 200, k0 + 201), 900.0),
        (0, slice(v0 + 16, v0 + 32), 0.0),
        (1, slice(v0 + 48, v0 + 64), torch.tensor([-0.0] * 8 + [0.0] * 8)),
        (3, slice(v0 + 40, v0 + 41), -900.0),
        (2, slice(v0 + 64, v0 + 80), 1e-30),
    )
    for r, cols, value in edges:
        if r < proj.shape[0]:
            proj[r, cols] = value


def _pro_build(spec, seed):
    g = torch.Generator(device=DEV).manual_seed(seed)
    hq, hk, qkv_width, iq_col, row_width = _pro_geometry(spec["geom"])
    per = spec.get("rows_per_request", 1)
    layout = [(r, p + i) for r, p in enumerate(spec["pos"]) for i in range(per)]
    pos = [p for _, p in layout]
    rows = len(pos)
    last = {}
    for req, p in layout:
        last[req] = max(last.get(req, 0), p)
    slots = max(PRO_SLOTS, len(last) + 3)
    engine = spec.get("engine", False)
    if engine:
        # Enough pages that the last ones start past 2^31 elements; rows go on those.
        page_elems = PRO_ROLE_PAGES * hk * PRO_TPB * PRO_D
        pages = _OFFSET_EDGE // page_elems + 2 + sum(p // PRO_TPB + 1 for p in last.values())
        perm = torch.arange(pages - 1, -1, -1, device=DEV, dtype=torch.int32)
    else:
        pages = sum(p // PRO_TPB + 1 for p in last.values()) + 64
        perm = torch.randperm(pages, generator=g, device=DEV).to(torch.int32)
    block_table = torch.full((slots, PRO_WIDTH), -1, dtype=torch.int32, device=DEV)
    used = 0
    for req, p in last.items():
        n = p // PRO_TPB + 1
        block_table[req, :n] = perm[used : used + n]
        used += n
    request = torch.tensor([req for req, _ in layout], dtype=torch.int32, device=DEV)
    if spec.get("unmapped") is not None:
        request[spec["unmapped"]] = slots + 5
    logical = torch.tensor(pos, dtype=torch.int64, device=DEV)
    ids = torch.stack([logical, logical + 3, logical + 7]).to(torch.int32).contiguous()
    buf = torch.empty(3, 1, rows + 5, dtype=torch.int32, device=DEV)
    buf[:, 0, :rows] = ids
    coords = torch.transpose(buf[:, 0, :rows], 0, 1)
    table_rows = max(pos) + 8
    angles = torch.rand(table_rows, PRO_ROT // 2, generator=g, device=DEV) * 6.28
    cos_sin = torch.cat([torch.cos(angles), torch.sin(angles)], dim=1).contiguous()
    proj = (torch.randn(rows, row_width, generator=g, device=DEV) * 2.0).to(torch.bfloat16)
    if spec.get("edge"):
        _pro_edge_rows(proj, hq, hk)
    out = torch.randn(rows, qkv_width + 64, generator=g, device=DEV).to(torch.bfloat16)
    index_scratch = torch.randn(rows, PRO_IH + 2, PRO_ID, generator=g, device=DEV)
    index_scratch = index_scratch.to(torch.bfloat16)
    weights = [
        (0.3 * torch.randn(n, generator=g, device=DEV)).to(torch.bfloat16)
        for n in (PRO_D, PRO_D, PRO_ID, PRO_ID)
    ]
    kv_dtype = torch.float8_e4m3fn if spec.get("fp8") else torch.bfloat16
    if engine:
        roles = torch.zeros(pages, PRO_ROLE_PAGES, hk, PRO_TPB, PRO_D, dtype=kv_dtype, device=DEV)
        pool = roles[:, 2 * PRO_LAYER_SLOT : 2 * PRO_LAYER_SLOT + 2]
        planes = torch.randn(pages, PRO_INDEX_LAYERS, PRO_TPB, 1, PRO_ID, generator=g, device=DEV)
        index_cache = planes.to(torch.bfloat16)[:, PRO_LAYER_SLOT]
    else:
        pool = torch.randn(pages, 2, hk, PRO_TPB, PRO_D, generator=g, device=DEV).to(kv_dtype)
        index_cache = torch.randn(pages, PRO_TPB, 1, PRO_ID, generator=g, device=DEV)
        index_cache = index_cache.to(torch.bfloat16)
    position_cache = torch.randint(
        0, table_rows, (pages, PRO_TPB, 3), generator=g, device=DEV, dtype=torch.int32
    )
    return dict(
        proj=proj, out=out[:, :qkv_width], index_q=index_scratch[:, :PRO_IH], position_ids=ids,
        coords=coords, cos_sin=cos_sin, q_weight=weights[0], k_weight=weights[1],
        index_q_weight=weights[2], index_k_weight=weights[3], k_cache=pool[:, 0],
        v_cache=pool[:, 1], index_cache=index_cache, position_cache=position_cache,
        request_indices=request, logical_positions=logical, block_table=block_table,
        tokens_per_block=PRO_TPB, compress_ratio=PRO_CR, num_heads_q=hq, num_heads_k=hk, head_dim=PRO_D,
        index_heads=PRO_IH, index_head_dim=PRO_ID, index_q_col=iq_col, rotary_dim=PRO_ROT, eps=1e-6,
        mrope_section1=11, mrope_section2=10, rows_per_request=per,
    )  # fmt: skip


def _pro_clone(args):
    """The arguments over fresh copies of every allocation they view, and the copies keyed by
    the first argument viewing each."""
    out, copies, keys = dict(args), {}, {}
    for name, t in args.items():
        if not isinstance(t, torch.Tensor):
            continue
        key = keys.setdefault(t.untyped_storage().data_ptr(), name)
        if key not in copies:
            storage = torch.empty(0, dtype=torch.uint8, device=t.device).set_(t.untyped_storage())
            copies[key] = storage.clone()
        view = torch.empty(0, dtype=t.dtype, device=t.device)
        view.set_(copies[key].untyped_storage(), t.storage_offset(), t.shape, t.stride())
        out[name] = view
    return out, copies


def _pro_written_slots(args):
    """(row, page, slot) of every row whose page lookup holds, from the host's view."""
    table = args["block_table"].cpu()
    pages = args["k_cache"].shape[0]
    found = []
    for t, (req, p) in enumerate(
        zip(args["request_indices"].tolist(), args["logical_positions"].tolist())
    ):
        column = p // PRO_TPB
        if 0 <= req < table.shape[0] and column < table.shape[1]:
            page = int(table[req, column])
            if 0 <= page < pages:
                found.append((t, page, p % PRO_TPB))
    return found


def _pro_check(got, want) -> None:
    """Band the rotated values (only the rms's reduction order differs), overwrite them in `got`,
    then require every byte bitwise."""
    g, w = got[0], want[0]
    hq, hk = g["num_heads_q"], g["num_heads_k"]
    width = (hq + hk) * PRO_D

    def banded(a, b):
        a, b = a.float().reshape(-1, a.shape[-1]), b.float().reshape(-1, b.shape[-1])
        assert_within_ulp(a.to(torch.bfloat16), b.to(torch.bfloat16), PRO_ELEMENT_ULP, PRO_RMS_ULP)

    banded(g["out"][:, :width], w["out"][:, :width])
    banded(g["index_q"], w["index_q"])
    slots = _pro_written_slots(g)
    k_got = g["out"][:, hq * PRO_D : width].reshape(-1, hk, PRO_D)
    for t, page, slot in slots:
        own = k_got[t].to(g["k_cache"].dtype)
        assert torch.equal(g["k_cache"][page, :, slot].view(torch.uint8), own.view(torch.uint8)), (
            f"row {t}: the K pool's row is not the packed k converted"
        )
        g["k_cache"][page, :, slot] = w["k_cache"][page, :, slot]
    ends = [(t, page, slot) for t, page, slot in slots if (slot + 1) % PRO_CR == 0]
    if ends:
        a = torch.stack([g["index_cache"][page, slot, 0] for _, page, slot in ends])
        b = torch.stack([w["index_cache"][page, slot, 0] for _, page, slot in ends])
        banded(a, b)
        for _, page, slot in ends:
            g["index_cache"][page, slot, 0] = w["index_cache"][page, slot, 0]
    g["out"][:, :width] = w["out"][:, :width]
    g["index_q"].copy_(w["index_q"])
    assert got[1].keys() == want[1].keys()
    for key, copy in got[1].items():
        differ = (copy != want[1][key]).nonzero()
        assert differ.numel() == 0, f"{key}: {differ.shape[0]} bytes differ"


def _check_decode_prologue(cell, monkeypatch) -> None:
    args = _pro_build(cell.spec, seed=_seed(cell.why) % (2**31))
    want = _pro_clone(args)
    _pro_op.reference(**want[0])
    got = _pro_clone(args)
    _pro_op(**got[0])
    torch.cuda.synchronize()
    _pro_check(got, want)


def _plan_operands(
    spec, g
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n, p = spec["requests"], spec["rows_per_request"]
    kind = spec["kind"]
    if kind == "equal":
        windows = torch.full((n,), 25000, dtype=torch.int64)
    else:
        windows = torch.randint(500, 62000, (n,), generator=g)
        if kind == "padded":
            windows[-3:] = 1
    rows = n * p
    visible = windows.repeat_interleave(p) + torch.arange(p).repeat(n) // 2
    return (
        visible.to(torch.int32).to(DEV),
        torch.arange(n, dtype=torch.int32).repeat_interleave(p).to(DEV),
        (visible * 4 + torch.randint(0, 4, (rows,), generator=g)).to(DEV),
        (visible * 4 + 7).to(torch.int32).to(DEV),
        torch.zeros(rows, dtype=torch.int32, device=DEV),
    )


def _check_index_split_plan(cell, monkeypatch) -> None:
    """Bitwise the reference, eager and replayed on new windows; the ranks' summed windows
    balanced and the padding requests spread over them."""
    sp = cell.spec
    n, p, world, rank = sp["requests"], sp["rows_per_request"], sp["world"], sp["rank"]
    g = torch.Generator().manual_seed(_seed(cell.why))

    def check(
        got, vectors: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    ):
        want = index_split_plan.reference(*vectors, n, p, world, rank)
        for a, b in zip(got, want):
            assert a.dtype == b.dtype and torch.equal(a, b)
        perm = got.perm_rows.long()
        share = n // world * p
        win = vectors[0].long()
        sums = [int(win[perm[r * share : (r + 1) * share]].sum()) for r in range(world)]
        assert max(sums) - min(sums) <= int(win.max()) * p, sums
        if sp["kind"] == "padded":
            pads = set(range((n - 3) * p, n * p))
            owners = {int(torch.nonzero(perm == r_).item()) // share for r_ in pads}
            assert len(owners) > 1, "the padding requests land on more than one rank"

    vectors = _plan_operands(sp, g)
    check(index_split_plan(*vectors, n, p, world, rank), vectors)
    visible, req_idx, logical, seq_lens, row_starts = (v.clone() for v in vectors)
    s_vec, fresh = (visible, req_idx, logical, seq_lens, row_starts), _plan_operands(sp, g)
    out = _captured(
        lambda: index_split_plan(*s_vec, n, p, world, rank),
        lambda: [a.copy_(b) for a, b in zip(s_vec, fresh)],
    )
    check(out, fresh)


def _check_draft_continue_select(cell, monkeypatch) -> None:
    """Bitwise `reference` (the rows and the row metadata's `index_select`s), eager and replayed."""
    seqs, p = cell.spec["seqs"], cell.spec["rows_per_request"]
    g = torch.Generator(device=DEV).manual_seed(_seed(cell.why))
    rows = seqs * p + 5

    def operands():
        accepted = torch.randint(1, p + 1, (seqs + 3,), device=DEV, generator=g).to(torch.int32)
        vectors = (
            torch.randint(0, 1 << 20, (rows,), device=DEV, generator=g).to(torch.int32),
            torch.randint(0, 1 << 20, (rows,), device=DEV, generator=g).to(torch.int32),
            torch.randint(0, 1 << 40, (rows,), device=DEV, generator=g),
            torch.randint(0, seqs, (rows,), device=DEV, generator=g).to(torch.int32),
        )
        return accepted, vectors

    def check(got, accepted, vectors):
        want = draft_continue_select.reference(accepted, seqs, p, vectors)
        assert torch.equal(got[0], want[0])
        for a, b in zip(got[1], want[1]):
            assert a.dtype == b.dtype and torch.equal(a, b)

    accepted, vectors = operands()
    check(draft_continue_select(accepted, seqs, p, vectors), accepted, vectors)
    s_acc, s_vec = accepted.clone(), tuple(v.clone() for v in vectors)
    accepted, vectors = operands()
    out = _captured(
        lambda: draft_continue_select(s_acc, seqs, p, s_vec),
        lambda: [a.copy_(b) for a, b in zip((s_acc, *s_vec), (accepted, *vectors))],
    )
    check(out, accepted, vectors)


def _check_draft_rows_gather(cell, monkeypatch) -> None:
    """Bitwise `index_select` of strided and one-column row operands, eager and replayed."""
    rows, widths = cell.spec["rows"], cell.spec["widths"]
    g = torch.Generator(device=DEV).manual_seed(_seed(cell.why))
    src_rows = 3 * rows + 2
    index = torch.randperm(src_rows, device=DEV, generator=g)[:rows].to(torch.int64)
    operands = []
    for k, w in enumerate(widths):
        pad = 64 * (k % 2)  # every other operand a column slice of a wider row
        buf = torch.randn(src_rows, w + pad, device=DEV, generator=g).to(torch.bfloat16)
        operands.append(buf[:, pad : pad + w])
    got = draft_rows_gather(index, tuple(operands))
    want = draft_rows_gather.reference(index, tuple(operands))
    for a, b, t in zip(got, want, operands):
        assert a.is_contiguous() and torch.equal(a, b)
        assert torch.equal(a, torch.index_select(t, 0, index))
    s_idx = index.clone()
    index2 = torch.randperm(src_rows, device=DEV, generator=g)[:rows].to(torch.int64)
    out = _captured(lambda: draft_rows_gather(s_idx, tuple(operands)), lambda: s_idx.copy_(index2))
    for a, t in zip(out, operands):
        assert torch.equal(a, torch.index_select(t, 0, index2))


def _sgc_build(spec, seed):
    st = _paged_kv_state(
        spec, seed, spec["kv"], lambda needed: _straddling_pages(spec, needed),
        slot_pages=spec["slot_pages"], layer=spec["layer"], chunk=4096,
    )  # fmt: skip
    rows, d, hq, kv = st.positions.numel(), spec["head_dim"], spec["q_heads"], spec["kv_heads"]
    qkv = torch.randn(rows, hq + 2 * kv, d, generator=st.gen, device=DEV).to(torch.bfloat16)
    q = qkv[:, :hq]
    cr, topk = spec["compress_ratio"], spec["token_topk"]
    selected = _selected_tokens(st.positions, seed + 3, cr, topk)
    if spec.get("holes"):
        selected[:, 1::3] = -1
    offset = spec.get("row_offset", 0)
    if offset:
        # The generation rows of a mixed step: a row slice of a wider selection buffer.
        wide = torch.full((offset + rows, selected.shape[1]), -1, dtype=torch.int32, device=DEV)
        wide[offset:] = selected
        selected = wide[offset:]
    request_indices = st.rows.to(torch.int32)
    if spec.get("foreign"):
        request_indices[0] = -1
    args = dict(
        q=q, k_cache=st.k, v_cache=st.v, block_table=st.table, selected_tokens=selected,
        request_indices=request_indices, tokens_per_block=spec["tokens_per_block"],
        softmax_scale=d**-0.5,
    )  # fmt: skip
    gate = spec.get("gate")
    if gate == "row":
        # The trunk's fused input projection row `[q | k | v | gate | index q, k]`.
        row = torch.randn(rows, spec["row_heads"] * d, generator=st.gen, device=DEV).to(q.dtype)
        start = (hq + 2 * kv) * d
        args["output_gate"] = row[:, start : start + hq * d]
    elif gate == "interleaved":
        # The draft layer's q projection `[T, Hq, 2 D]`: q then the gate, per head.
        qg = torch.randn(rows, hq, 2 * d, generator=st.gen, device=DEV).to(q.dtype)
        args["output_gate"] = qg[:, :, d:]
    elif gate == "contiguous":
        # A gate gathered out of the projection row (a draft-extend step's continuing rows).
        args["output_gate"] = torch.randn(rows, hq * d, generator=st.gen, device=DEV).to(q.dtype)
    return args


def _rolled_selection(args):
    """The same selection rolled by one column: other tokens, the layout kept."""
    sel = args["selected_tokens"]
    return torch.where(sel >= 0, torch.roll(sel, 1, dims=1).clamp_min(0), sel)


def _check_sparse_gqa_splitk(cell, monkeypatch) -> None:
    spec, seed = cell.spec, sum(map(ord, cell.why))
    args = _sgc_build(spec, seed)
    _assert_straddles(args)
    q, k = args["q"], args["k_cache"]
    rows = q.shape[0]
    assert _sgc_op.serves(q, k, args["selected_tokens"]), "the target sends this call here"
    if "splits" in spec:
        width = args["selected_tokens"].shape[1]
        elem = 1 if spec["kv"] == torch.float8_e4m3fn else 2
        assert mod.plan_splits(rows, spec["kv_heads"], width, elem)[0] == spec["splits"]
    out = _sgc_op(**args)
    assert out.shape == (rows, spec["q_heads"], spec["head_dim"])
    assert out.dtype == torch.bfloat16 and out.is_contiguous()
    assert not bool(out.isnan().any())
    _gqa_compare(out, _sgc_op.reference(**args))
    if spec.get("foreign"):
        assert bool((out[0] == 0).all()), "a row of no request attends nothing"
    if spec.get("capture"):
        _replay_in_a_graph(_sgc_op, args, lambda: _refill(args, seed + 1, _rolled_selection), out)


@pytest.mark.parametrize(
    "spec",
    [
        pytest.param(
            mod._verify(dict(mod._TEP2, slots=128), 128, last=30000, step=150, **mod._TEP2_ROW),
            id="tep2",
        ),
        pytest.param(mod._verify(mod._DEP4, 32, last=60000, step=1700, **mod._DEP4_ROW), id="dep4"),
        pytest.param(mod._verify(mod._TEP4, 4, **mod._TEP4_ROW), id="tep4"),
    ],
)
def test_sparse_gqa_splitk_first_decode_call_compiles_every_plan(spec, monkeypatch) -> None:
    """A geometry's first gated decode call compiles the split pass and both merge flavours of
    every plan its row counts reach (`MAX_ROWS`). A mixed step's ungated generation rows then
    compile nothing at any plan (at tp2/tep2, 164..256 and 324..512 rows take three splits),
    nor do gated calls, and the results stay within the reference band."""
    monkeypatch.setattr(mod, "_COMPILED", {})
    monkeypatch.setattr(mod, "_PLANNED", set())
    args = _sgc_build(spec, seed=4242)
    q, k = args["q"], args["k_cache"]
    cap = mod.MAX_ROWS[(q.shape[1], k.shape[1], k.dtype)]
    assert q.shape[0] == cap, "the build covers every routed row count"
    width = args["selected_tokens"].shape[1]
    elem = 1 if k.dtype == torch.float8_e4m3fn else 2
    sliced = ("q", "selected_tokens", "request_indices", "output_gate")

    def call(rows, gated):
        a = {n: (v[:rows] if n in sliced else v) for n, v in args.items()}
        if not gated:
            del a["output_gate"]
        return a, _sgc_op(**a)

    call(4, True)  # the decode warmup's first call of the geometry
    compiled = set(mod._COMPILED)
    by_plan = {}
    for r in range(1, cap + 1):
        by_plan.setdefault(mod.plan_splits(r, k.shape[1], width, elem), []).append(r)
    assert sorted(by_plan) == mod.reachable_plans(cap, k.shape[1], width, elem)
    pdl = bool(mod.get_env_enable_pdl())
    for splits, _ in by_plan:
        if splits > 1:
            assert ("merge", q.shape[1], splits, False, 3, pdl) in compiled, splits
            assert ("merge", q.shape[1], splits, True, 2, pdl) in compiled, splits
    # Each plan's first and last row count; at tp2/tep2 also the mixed steps' three-split ranges.
    picks = {r for rows in by_plan.values() for r in (rows[0], rows[-1])}
    if cap == 512:
        extra = (164, 256, 324, 512)
        assert {mod.plan_splits(r, 1, width, elem)[0] for r in extra} == {3}
        picks |= set(extra)
    for r in sorted(picks):
        for gated in (False, True):
            a, out = call(r, gated)
            assert set(mod._COMPILED) == compiled, f"{r} rows, gated={gated} compiled"
            if r == by_plan[mod.plan_splits(r, k.shape[1], width, elem)][-1]:
                _gqa_compare(out, _sgc_op.reference(**a))  # each plan's widest call


def _sgg_selection(spec, seed):
    """Rows of a request select from its block scores plus `overlap` x noise (None: independent)."""
    cr, token_topk, spread = spec["compress_ratio"], spec["token_topk"], spec.get("overlap")
    block_topk, final_topk = token_topk // cr, token_topk + cr - 1
    segments = list(spec["segments"])
    positions = torch.cat([torch.arange(s, s + n, device=DEV) for s, n in segments])
    requests = torch.cat([torch.full((n,), i, device=DEV) for i, (_, n) in enumerate(segments)])
    gen = torch.Generator(device=DEV).manual_seed(seed)
    rows = positions.numel()
    visible = positions.long() + 1
    available = visible // cr
    taken = available.clamp(max=block_topk)
    width = max(block_topk, int(available.max().item()))
    if spread is None:
        scores = torch.rand(rows, width, generator=gen, device=DEV)
    else:
        base = torch.rand(int(requests.max()) + 1, width, generator=gen, device=DEV)
        scores = base[requests] + spread * torch.rand(rows, width, generator=gen, device=DEV)
    group_ids = torch.arange(width, device=DEV)[None, :]
    scores = torch.where(group_ids < available[:, None], scores, -torch.inf)
    chosen = scores.topk(block_topk, dim=1).indices.sort(dim=1).values
    column = torch.arange(final_topk, device=DEV)[None, :]
    group_of_column = (column // cr).clamp(max=block_topk - 1).expand(rows, -1)
    body = torch.gather(chosen, 1, group_of_column) * cr + column % cr
    in_body = column < (taken * cr)[:, None]
    tail_column = column - (taken * cr)[:, None]
    tail = (available * cr)[:, None] + tail_column
    in_tail = ~in_body & (tail_column >= 0) & (tail < visible[:, None])
    selected = torch.where(in_body, body, torch.where(in_tail, tail, torch.full_like(body, -1)))
    return selected.to(torch.int32)


def _check_sparse_gqa_grouped(cell, monkeypatch) -> None:
    """Within the band of the reference and of the per-row entry, and deterministic."""
    spec, seed = cell.spec, sum(map(ord, cell.why))
    args = _sgc_build({k: v for k, v in spec.items() if k != "holes"}, seed)
    args["selected_tokens"].copy_(_sgg_selection(spec, seed + 5))
    args["rows_per_request"] = spec["rows_per_request"]
    _assert_straddles(args)
    q, k = args["q"], args["k_cache"]
    rows = q.shape[0]
    assert _sgg_op.serves(q, k, args["selected_tokens"], args["rows_per_request"])
    out = _sgg_op(**args)
    assert out.shape == (rows, spec["q_heads"], spec["head_dim"])
    assert out.dtype == torch.bfloat16 and out.is_contiguous()
    assert not bool(out.isnan().any())
    _gqa_compare(out, _sgg_op.reference(**args))
    _gqa_compare(out, _sgc_op(**{k_: v for k_, v in args.items() if k_ != "rows_per_request"}))
    assert torch.equal(out, _sgg_op(**args)), "two calls on the same inputs differ"
    if spec.get("foreign"):
        assert bool((out[0] == 0).all()), "a row of no request attends nothing"
    if spec.get("capture"):
        refill = lambda: _refill(args, seed + 1, lambda a: _sgg_selection(spec, seed + 8))  # noqa: E731
        _replay_in_a_graph(_sgg_op, args, refill, out)


TKC_K, TKC_CR, TKC_TOKEN_TOPK = 512, 4, 2048


def _tkc_build(spec, seed):
    """One cell's arguments, with garbage past each row's visible blocks that must not be read."""
    g = torch.Generator(device=DEV).manual_seed(seed)
    W = spec["width"]
    if "requests" in spec:
        # A verify step's 1 + draft rows: every row's KV length is the request's last row + 1.
        pos = torch.cat(
            [torch.arange(s, s + c, dtype=torch.int64, device=DEV) for s, c in spec["requests"]]
        )
        seqlen = torch.cat(
            [torch.full((c,), s + c, dtype=torch.int32, device=DEV) for s, c in spec["requests"]]
        )
    else:
        pos = torch.tensor(spec["pos"], dtype=torch.int64, device=DEV)
        seqlen = (pos + 1).to(torch.int32)
    rows = pos.numel()
    assert rows == spec["rows"], (rows, spec["rows"])
    scores = torch.randn(rows, W, generator=g, device=DEV).abs() * 3.0
    if spec.get("relu_sparse"):
        # Fewer positive scores than the budget, so the zero class straddles it.
        scores = torch.relu(torch.randn(rows, W, generator=g, device=DEV) - 2.2)
        scores[:, ::7] = -0.0  # negative zero ties with zero
    if spec.get("relu_sum"):
        # The indexer's form: four heads' ReLUs summed, times a scale (zero in 1 of 16).
        scores = torch.zeros(rows, W, device=DEV)
        for _ in range(4):
            scores += torch.relu(torch.randn(rows, W, generator=g, device=DEV))
        scores *= 0.0884
    if spec.get("equal"):
        # Every score tied: the budget is the highest-index blocks.
        scores = torch.full((rows, W), 0.5, device=DEV)
    if spec.get("lognormal"):
        # bf16-like resolution, so equal scores tie; a zero in every other row.
        scores = torch.exp(1.74 + 0.2 * torch.randn(rows, W, generator=g, device=DEV))
        scores = scores.to(torch.bfloat16).float()
        scores[::2, 5] = 0.0
    ends = ((pos + 1) // TKC_CR).to(torch.int32)
    assert int(ends.max()) <= W, "a window wider than the score table"
    cols = torch.arange(W, device=DEV)
    scores = torch.where(cols[None, :] >= ends[:, None], 1.0e30, scores)
    scores = torch.where(cols[None, :] == ends[:, None] + 3, float("nan"), scores)
    topk = torch.full((rows, TKC_K), -7, dtype=torch.int32, device=DEV)
    return [scores, ends, pos, seqlen, topk, TKC_CR, TKC_TOKEN_TOPK]


def _check_topk_expand_cluster(cell, monkeypatch) -> None:
    args = _tkc_build(cell.spec, seed=_seed(cell.why) % 2**31)
    assert supports(args[0]), "a cell outside the target's routing to this entry"
    want_topk, want_sel = _tkc_op.reference(*args)
    sel = _tkc_op(*args)
    assert sel.dtype == torch.int32 and sel.shape == want_sel.shape
    assert torch.equal(args[4], want_topk), "block list"
    assert torch.equal(sel, want_sel), "token selection"


# Scratch and table are pre-filled with sentinels so a missing or a stray write shows.

F2B_SCRATCH_FILL = 0x7FC1  # a bf16 NaN
F2B_TABLE_FILL = -7


def _f2b_build(spec, seed):
    gen = torch.Generator(device=DEV).manual_seed(seed)
    tpb, kv, d = spec["tokens_per_block"], spec["kv_heads"], spec["head_dim"]
    counts = [math.ceil(n / tpb) for n in spec["kv_lens"]]
    needed = sum(counts) + 7
    pool_pages = (_straddling_pages(spec, needed) if spec["straddle"] else needed) + 5
    role_pages, layer = spec["slot_pages"], spec["layer"]
    # Random e4m3 codes (NaN codes 0x7F / 0xFF excluded), in the layer's two planes only.
    data = torch.zeros((pool_pages, role_pages, kv, tpb, d), dtype=torch.uint8, device=DEV)
    first = pool_pages - needed
    for p0 in range(first, pool_pages, 1024):
        p1 = min(p0 + 1024, pool_pages)
        codes = torch.randint(0, 254, (p1 - p0, 2, kv, tpb, d), generator=gen, device=DEV)
        codes = torch.where(codes >= 0x7F, codes + 1, codes)
        data[p0:p1, 2 * layer : 2 * layer + 2] = codes.to(torch.uint8)
    pool = data.view(torch.float8_e4m3fn)
    width, slots_total = spec["width"], spec["slots"]
    table = torch.full((slots_total, width), -1, dtype=torch.int32, device=DEV)
    slots = torch.randperm(slots_total, generator=torch.Generator().manual_seed(seed))
    slots = slots[: len(counts)]
    page_ids = first + torch.randperm(needed, generator=gen, device=DEV).to(torch.int32)
    cursor = 0
    for slot, count in zip(slots.tolist(), counts):
        table[slot, :count] = page_ids[cursor : cursor + count]
        cursor += count
    if spec["holes"]:
        head = slots[0].item()
        table[head, 1] = -1  # unmapped inside the sequence
        table[head, 2] = pool_pages + 3  # past the pool
    counts_t = torch.tensor(counts, dtype=torch.int64, device=DEV)
    out_shape = (int(counts_t.sum()), kv, tpb, d)

    def scratch():
        fill = torch.full(out_shape, F2B_SCRATCH_FILL, dtype=torch.int16, device=DEV)
        return fill.view(torch.bfloat16)

    return dict(
        k_cache=pool[:, 2 * layer], v_cache=pool[:, 2 * layer + 1], block_table=table,
        slots=slots.to(DEV, torch.int32), counts=counts_t,
        offsets=torch.cumsum(counts_t, 0) - counts_t, table=torch.full_like(table, F2B_TABLE_FILL),
        k_out=scratch(), v_out=scratch(),
    )  # fmt: skip


def _check_fp8_pages_to_bf16(cell, monkeypatch) -> None:
    args = _f2b_build(cell.spec, _seed(cell.why))
    if cell.spec["straddle"]:
        _assert_straddles(args)
    ref = _f2b_op.reference(**{k: v.clone() if torch.is_tensor(v) else v for k, v in args.items()})
    out = _f2b_op(**args)
    for name, got, want in zip(("k_out", "v_out", "table"), out, ref):
        assert got.shape == want.shape and torch.equal(_bits(got), _bits(want)), name
    # Every listed page was written, and only the listed requests' table entries.
    assert not bool(out[0].isnan().any()) and not bool(out[1].isnan().any())
    listed_rows = torch.zeros_like(args["block_table"], dtype=torch.bool)
    for slot, count in zip(args["slots"].tolist(), args["counts"].tolist()):
        listed_rows[slot, :count] = True
    assert bool((out[2][~listed_rows] == F2B_TABLE_FILL).all())


#: The entry's launches with the token plan and with the block plan (where it serves).
_RTL_FUSED = ("_group_plan", "_rowtile_lone_kernel", "_rowtile_attention_cute")
_RTL_BLOCK = ("_block_plan", "_rowtile_lone_kernel", "_rowtile_attention_cute")


def _rtl_build(spec, seed):
    trunk = spec["cache_layout"] == "trunk"
    assert trunk or spec["cache_layout"] == "scratch"
    assert spec["cache_dtype"] == torch.bfloat16 and spec["q_layout"] == "qkv_slice"
    st = _paged_kv_state(
        spec, seed, spec["cache_dtype"],
        lambda needed: _straddling_pages(spec, needed, spec["offset_edge"]) if trunk else needed,
        slot_pages=spec.get("slot_pages", 2), layer=spec.get("layer", 0), chunk=1024,
        scratch=not trunk,
    )  # fmt: skip
    rows, kv, d, q_heads = st.positions.numel(), spec["kv_heads"], spec["head_dim"], spec["q_heads"]
    qkv = torch.randn(rows, q_heads + 2 * kv, d, generator=st.gen, device=DEV).to(spec["q_dtype"])
    selected = _selected_tokens(
        st.positions, seed + 3, spec["compress_ratio"], spec["token_topk"],
        shared=spec.get("shared_scores", False), chunk=1024,
    )  # fmt: skip
    return dict(
        q=qkv[:, :q_heads], k_cache=st.k, v_cache=st.v, block_table=st.table,
        selected_tokens=selected, request_indices=st.rows.to(spec["request_dtype"]),
        tokens_per_block=spec["tokens_per_block"], softmax_scale=d**-0.5,
        query_positions=st.positions.to(spec.get("position_dtype", spec["request_dtype"])),
        compress_ratio=spec["compress_ratio"],
    )  # fmt: skip


def _check_sparse_gqa_rowtile(cell, monkeypatch) -> None:
    """The plan, lone-row and row-tile passes with their grids, then the band of the reference."""
    launches = _record_launches(monkeypatch, _module, dict.fromkeys(_RTL_FUSED + _RTL_BLOCK))
    spec = cell.spec
    args = _rtl_build(spec, seed=sum(map(ord, cell.why)))
    if spec["cache_layout"] == "trunk":
        _assert_straddles(args, spec["offset_edge"])
    rows = args["q"].shape[0]
    _assert_prefill_selection(args["selected_tokens"], args["query_positions"], spec)
    out = _rtl_op(**args)
    group_rows = rows_per_group(spec["q_heads"] // spec["kv_heads"])
    assert group_rows == {12: 10, 6: 20, 8: 16}[spec["q_heads"] // spec["kv_heads"]]
    groups = math.ceil(rows / group_rows)
    blocks = _module.block_plan_serves(spec["compress_ratio"], spec["tokens_per_block"], group_rows)
    assert [name for name, _, _ in launches] == list(_RTL_BLOCK if blocks else _RTL_FUSED)
    assert launches[0][1] == (groups,)
    assert launches[1][1] == (min(rows, 256), spec["kv_heads"])
    # The row-tile pass is persistent: one CTA per SM, never more than (group, KV head) items.
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    assert launches[2][1] == (min(groups * spec["kv_heads"], sms),)
    assert out.shape == (rows, spec["q_heads"], spec["head_dim"])
    assert out.dtype == args["q"].dtype and out.is_contiguous()
    assert not bool(out.isnan().any())
    _gqa_compare(out, _rtl_op.reference(**args))


# MV2-EXCEPTION(unit-test): regression test; this plan did not fit shared memory at a TP4
# share of 4 query heads over a 256k-token page table
@pytest.mark.parametrize(
    "group_size, table_width, rows",
    [
        # Qwen3.8-Flash-Next at tp1 / tp2 (12 query heads a KV head) and tp4 (6): the plan keeps
        # `rows_per_group`.
        (12, 8192, 10),
        (6, 8192, 20),
        # Qwen4-35B-A3B at tp1 / tp2 (8) keeps it too; at tp4 (4), a 256k-token table (8192 pages
        # of 32) would put 32 rows x 1024 packed words in the plan CTA: 28 rows fit.
        (8, 8192, 16),
        (4, 8192, 28),
        (4, 1280, 32),
    ],
)
def test_the_prefill_plan_rows_fit_shared_memory(group_size, table_width, rows) -> None:
    """`plan_rows` keeps `rows_per_group` wherever the plan fits and lowers it, in whole swizzle
    atoms, where a share of few query heads a KV head over a long page table would not."""
    got = plan_rows(group_size, 2048, table_width, 32, 4)
    assert got == rows and got <= rows_per_group(group_size)
    assert got * group_size % 8 == 0
    assert _plan_smem(got, 2048, table_width, 32, 4) <= _PLAN_SMEM_LIMIT


def _check_spec_step_metadata(cell, monkeypatch) -> None:
    """Bitwise the engine's composed launches over a column slice of a wider position buffer,
    eager and replayed on new offsets."""
    n, p = cell.spec["n"], cell.spec["p"]
    rows = n * p
    g = torch.Generator(device=DEV).manual_seed(_seed(cell.why) % 2**31)

    def operands():
        buf = torch.randint(0, 200000, (3, 1, rows + 9), generator=g, device=DEV, dtype=torch.int32)
        pos_off = torch.randint(0, 4, (rows + 5,), generator=g, device=DEV, dtype=torch.int32)
        kv = torch.randint(90000, 100000, (n,), generator=g, device=DEV, dtype=torch.int32)
        kv_off = torch.randint(-3, 1, (n + 2,), generator=g, device=DEV, dtype=torch.int32)
        seq = torch.full((n + 1,), p, device=DEV, dtype=torch.int32)
        mapping = tuple(
            torch.full((rows + 4,), -9, device=DEV, dtype=dt)
            for dt in (torch.int32, torch.int64, torch.int32, torch.int32)
        )
        return buf, buf[:, :, :rows], pos_off, kv, kv_off, seq, mapping

    def copy(ops):
        c = tuple(x.clone() if torch.is_tensor(x) else tuple(y.clone() for y in x) for x in ops)
        return (c[0], c[0][:, :, :rows]) + c[2:]

    def composed(buf, pos, pos_off, kv, kv_off, seq, mapping):
        pos += pos_off[:rows]
        kv += kv_off[:n]
        triton_qsa_generation_token_mapping(
            kv_lens=kv, seq_lens=seq[:n], request_indices=mapping[0], logical_positions=mapping[1],
            sequence_lengths=mapping[2], visible_blocks=mapping[3], num_rows=rows, compress_ratio=4,
        )  # fmt: skip

    a = operands()
    b, c = copy(a), copy(a)
    pos_out = torch.full((3, rows), -9, device=DEV, dtype=torch.int32)
    qsa_spec_step_metadata(a[1], a[2], a[3], a[4], a[5][:n], a[6], 4, pos_out=pos_out)
    composed(*b)
    assert torch.equal(pos_out, b[1].reshape(3, rows)), "the contiguous positions"
    qsa_spec_step_metadata.reference(c[1], c[2], c[3], c[4], c[5][:n], c[6], 4)
    for got, want, ref in zip((a[0], a[3]) + a[6], (b[0], b[3]) + b[6], (c[0], c[3]) + c[6]):
        assert torch.equal(got, want) and torch.equal(got, ref)
    if not cell.spec["capture"]:
        return
    s, fresh = operands(), operands()
    want = copy(fresh)
    _captured(
        lambda: qsa_spec_step_metadata(s[1], s[2], s[3], s[4], s[5][:n], s[6], 4),
        lambda: [dst.copy_(fresh[i]) for i, dst in ((0, s[0]), (2, s[2]), (3, s[3]), (4, s[4]))],
    )
    composed(*want)
    assert torch.equal(s[0], want[0]) and torch.equal(s[3], want[3])
    for got, exp in zip(s[6], want[6]):
        assert torch.equal(got[:rows], exp[:rows])


# ---- The Qwen4 ModelCores' calls, by entry and ModelCore directory -----------------------------
# Both Qwen4 ModelCores run these entries on the same code path (bf16, FP8 or NVFP4 KV), so each
# entry's Qwen4 cells are listed under both keys; a spec both declare runs once.

#: Qwen4's per-rank fused input projection row `[q | k | v | gate | index q 4 x 128, k, slot]`:
#: 9984 wide at tp1 and under attention DP (16 q / 2 kv heads of 256), 5376 at tp2 / tep2 (8 / 1),
#: 3328 at tp4 / tep4 (4 / 1).
_QWEN4_ROW_TP1, _QWEN4_ROW_TP2, _QWEN4_ROW_TP4 = 9984, 5376, 3328

#: One row at position 30975, the last of a request's decode.
_QWEN4_DECODE_1 = ((30975, 1),)
#: MTP3 verify blocks of 4 rows: 16 requests (the largest captured batch), 4 (a tp4 low-latency
#: batch), and 160 short requests (a high-throughput batch); the last block ends at 30975 / 6143.
_QWEN4_VERIFY_16 = tuple((29 + 1931 * i, 4) for i in range(15)) + ((30972, 4),)
_QWEN4_VERIFY_4 = ((29, 4), (10013, 4), (20021, 4), (30972, 4))
_QWEN4_VERIFY_160 = tuple((29 + 37 * i, 4) for i in range(159)) + ((6140, 4),)
#: Context steps: an 8192-row chunk ending at 30719, a 4096-row one, and one request's first
#: 32768 rows (max_num_tokens 32768).
_QWEN4_PREFILL_8192 = ((22528, 8192),)
_QWEN4_PREFILL_4096 = ((26624, 4096),)
_QWEN4_PREFILL_32768 = ((0, 32768),)

#: Index geometry: the 128-wide index key after the 4 index query heads, off the fused row.
_QWEN4_INDEX = dict(
    hkv=1, head_dim=128, index_heads=4, tokens_per_block=32, axes=3, key_dtype=torch.bfloat16,
    request_dtype=torch.int32, position_dtype=torch.int64, key_layout="fused_row", hole=None,
)  # fmt: skip
#: The trunk's bf16 index pool: the 10 attention layers' planes coalesced, the last one driven.
_QWEN4_INDEX_TRUNK = dict(cache_layout="coalesced", layers=10, layer=9, page_stride=10 * 4096)
#: Under FP8 and NVFP4 KV: 10 index-K pages and the position page in one per-slot buffer.
_QWEN4_INDEX_SIDE = dict(
    cache_layout="shared_page", layers=10, page_stride=10 * 4096 + 192,
    position_strides=((10 * 4096 + 192) // 2, 3, 1),
)  # fmt: skip


def _qwen4_index(
    layout: dict, row_width: int, segments, pages: int, slots: int, width: int, **extra
) -> dict:
    return dict(
        _QWEN4_INDEX,
        **layout,
        row_width=row_width,
        segments=segments,
        pages=pages,
        slots=slots,
        width=width,
        **extra,
    )


_QWEN4_INDEX_STORE_CELLS = (
    Cell(
        why="Qwen4 tp1/dep2/dep4 MTP3 verify, 16 requests x 4 rows (64), 9984-wide row, the "
        "trunk's coalesced bf16 index plane (26009 pages)",
        spec=_qwen4_index(_QWEN4_INDEX_TRUNK, _QWEN4_ROW_TP1, _QWEN4_VERIFY_16, 26009, 16, 26012),
    ),
    Cell(
        why="Qwen4 tp1/dep2/dep4 prefill chunk, 8192 rows (16 rows per program), 9984-wide row, "
        "the trunk's coalesced bf16 index plane",
        spec=_qwen4_index(_QWEN4_INDEX_TRUNK, _QWEN4_ROW_TP1, _QWEN4_PREFILL_8192, 26009, 16,
                          26012),
    ),
    Cell(
        why="Qwen4 tp1 draft layer decode, 1 row at position 30975, 9984-wide row, the draft "
        "layer's own index plane (61056 pages)",
        spec=_qwen4_index(dict(cache_layout="plain"), _QWEN4_ROW_TP1, _QWEN4_DECODE_1, 61056, 16,
                          32772),
    ),
    Cell(
        why="Qwen4 tp2/tep2 MTP3 verify, 16 requests x 4 rows, 5376-wide row, the last row on "
        "the coalesced plane's last page past 2^31 elements (54272 pages)",
        spec=_qwen4_index(_QWEN4_INDEX_TRUNK, _QWEN4_ROW_TP2, _QWEN4_VERIFY_16, 54272, 16, 32772,
                          straddle=True),
    ),
    Cell(
        why="Qwen4 tp4/tep4 MTP3 verify, 4 requests x 4 rows (16), 3328-wide row, the last row "
        "on the coalesced plane's last page past 2^31 elements (65024 pages)",
        spec=_qwen4_index(_QWEN4_INDEX_TRUNK, _QWEN4_ROW_TP4, _QWEN4_VERIFY_4, 65024, 4, 32772,
                          straddle=True),
    ),
    Cell(
        why="Qwen4 tp1 NVFP4-KV MTP3 verify, 160 requests x 4 rows (640), 9984-wide row, the "
        "side planes of 10 index-K pages and the position page (32358 pages)",
        spec=_qwen4_index(_QWEN4_INDEX_SIDE, _QWEN4_ROW_TP1, _QWEN4_VERIFY_160, 32358, 160, 8196),
    ),
    Cell(
        why="Qwen4 tp1 FP8-KV prefill chunk, 4096 rows, 9984-wide row, the side planes of 10 "
        "index-K pages and the position page (24268 pages)",
        spec=_qwen4_index(_QWEN4_INDEX_SIDE, _QWEN4_ROW_TP1, _QWEN4_PREFILL_4096, 24268, 16,
                          24272),
    ),
)  # fmt: skip
INDEX_STORE_TARGET_CELLS: dict[str, tuple[Cell, ...]] = {
    "qwen4_exp/qwen4_35b_a3b_fp8__sm_103__default": _QWEN4_INDEX_STORE_CELLS,
    "qwen4_exp/qwen4_35b_a3b_bf16__sm_103__default": _QWEN4_INDEX_STORE_CELLS,
}

#: A rank's trunk pool as the engine lays it out: a page holds the K and V planes of the 10
#: attention layers (20 role pages); the cells drive the last layer's.
_QWEN4_KV = dict(
    head_dim=256, tokens_per_block=32, row_dtype=torch.bfloat16, cache_dtype=torch.bfloat16,
    request_dtype=torch.int32, position_dtype=torch.int64, hole=None, pool="engine",
    role_pages=20, layer_slot=9,
)  # fmt: skip
#: K and V off each layout's fused row: heads after v are the gate and the 3 index heads.
_QWEN4_KV_TP1 = dict(_QWEN4_KV, hkv=2, heads_q=16, row_pad_heads=19, row_stride=_QWEN4_ROW_TP1)
_QWEN4_KV_TP2 = dict(_QWEN4_KV, hkv=1, heads_q=8, row_pad_heads=11, row_stride=_QWEN4_ROW_TP2)
_QWEN4_KV_TP4 = dict(_QWEN4_KV, hkv=1, heads_q=4, row_pad_heads=7, row_stride=_QWEN4_ROW_TP4)


def _qwen4_kv(geometry: dict, segments, pages: int, slots: int, width: int) -> dict:
    return dict(geometry, segments=segments, rows=sum(n for _, n in segments), pages=pages,
                slots=slots, width=width)  # fmt: skip


_QWEN4_KV_STORE_CELLS = (
    Cell(
        why="Qwen4 tp1/dep2/dep4 context, 8192 rows: hkv 2 off the 9984-wide row into a "
        "26009-page bf16 trunk pool",
        spec=_qwen4_kv(_QWEN4_KV_TP1, _QWEN4_PREFILL_8192, 26009, 16, 26012),
    ),
    Cell(
        why="Qwen4 dep2/dep4 context, 55 rows (one short prompt): hkv 2 off the 9984-wide row, "
        "27741-page bf16 trunk pool",
        spec=_qwen4_kv(_QWEN4_KV_TP1, ((0, 55),), 27741, 16, 27744),
    ),
    Cell(
        why="Qwen4 tp1 FP8-KV context, 32768 rows (max_num_tokens): hkv 2 off the 9984-wide row "
        "into a 24268-page e4m3 trunk pool",
        spec=_qwen4_kv(dict(_QWEN4_KV_TP1, cache_dtype=torch.float8_e4m3fn),
                       _QWEN4_PREFILL_32768, 24268, 16, 24272),
    ),
    Cell(
        why="Qwen4 tp2/tep2 context, 8192 rows: hkv 1 off the 5376-wide row, 54272-page bf16 "
        "trunk pool",
        spec=_qwen4_kv(_QWEN4_KV_TP2, _QWEN4_PREFILL_8192, 54272, 16, 32772),
    ),
    Cell(
        why="Qwen4 tp4/tep4 context, 8192 rows: hkv 1 off the 3328-wide row, 65024-page bf16 "
        "trunk pool",
        spec=_qwen4_kv(_QWEN4_KV_TP4, _QWEN4_PREFILL_8192, 65024, 4, 32772),
    ),
    Cell(
        why="Qwen4 tp4/tep4 context, 183 rows (one short prompt): hkv 1 off the 3328-wide row, "
        "90521-page bf16 trunk pool",
        spec=_qwen4_kv(_QWEN4_KV_TP4, ((0, 183),), 90521, 4, 32772),
    ),
)  # fmt: skip
KV_STORE_TARGET_CELLS: dict[str, tuple[Cell, ...]] = {
    "qwen4_exp/qwen4_35b_a3b_fp8__sm_103__default": _QWEN4_KV_STORE_CELLS,
    "qwen4_exp/qwen4_35b_a3b_bf16__sm_103__default": _QWEN4_KV_STORE_CELLS,
}

#: Sparse GQA over the packed QKV rows, a [slots, 32772] table, the trunk layout (20 role pages,
#: the last layer's planes).
_QWEN4_GQA = dict(
    head_dim=256, tokens_per_block=32, compress_ratio=4, token_topk=2048,
    cache_dtype=torch.bfloat16, q_dtype=torch.bfloat16, q_layout="qkv_slice",
    request_dtype=torch.int32, pages=32772, slot_pages=20, layer=9,
)  # fmt: skip
_QWEN4_GQA_TP1 = dict(_QWEN4_GQA, q_heads=16, kv_heads=2, slots=16)
_QWEN4_GQA_TP2 = dict(_QWEN4_GQA, q_heads=8, kv_heads=1, slots=16)
_QWEN4_GQA_TP4 = dict(_QWEN4_GQA, q_heads=4, kv_heads=1, slots=4)


def _qwen4_gqa(segments, geometry: dict, launches, **overrides) -> dict:
    """A cell whose pool puts its requests' pages on both sides of 2^31 elements of the plane."""
    spec = {
        **geometry, "segments": tuple(segments), "launches": launches, "prefill_pair": False,
        "rows": sum(n for _, n in segments), "offset_edge": _OFFSET_EDGE, **overrides,
    }  # fmt: skip
    needed = sum(math.ceil((s + n) / spec["tokens_per_block"]) for s, n in segments) + 7
    return dict(spec, pool_pages=_straddling_pages(spec, needed))


#: A context step: a 512-token prompt and a 256-row chunk at position 29952.
_QWEN4_CONTEXT_768 = ((0, 512), (29952, 256))

_QWEN4_SPARSE_GQA_CELLS = (
    Cell(
        why="Qwen4 tp1/dep2/dep4 decode, 1 row at position 30975: 16 q / 2 kv heads, 64-way "
        "split-K + merge with PDL",
        spec=_qwen4_gqa(_QWEN4_DECODE_1, _QWEN4_GQA_TP1, ("splitk", "merge"), splits=64, pdl=True),
    ),
    Cell(
        why="Qwen4 tp1/dep2/dep4 MTP3 verify, 16 requests x 4 rows (64): 16 q / 2 kv heads, "
        "8-way split-K + merge",
        spec=_qwen4_gqa(_QWEN4_VERIFY_16, _QWEN4_GQA_TP1, ("splitk", "merge"), splits=8,
                        rows_per_request=4),
    ),
    Cell(
        why="Qwen4 tp1/dep2/dep4 context chunk, 256 rows with the prefill pair: 512 programs "
        "keep 4-way split-K + merge, 16 q / 2 kv heads",
        spec=_qwen4_gqa(((30464, 256),), _QWEN4_GQA_TP1, ("splitk", "merge"), splits=4,
                        prefill_pair=True),
    ),
    Cell(
        why="Qwen4 tp1/dep2/dep4 context step, 768 rows with the prefill pair (a 512-token "
        "prompt and a 256-row chunk at 29952) on the prefill kernel, 16 q / 2 kv heads",
        spec=_qwen4_gqa(_QWEN4_CONTEXT_768, _QWEN4_GQA_TP1, ("prefill",), prefill_pair=True),
    ),
    Cell(
        why="Qwen4 dep2/dep4 context, 55 rows with the prefill pair: 8-way split-K + merge, "
        "16 q / 2 kv heads",
        spec=_qwen4_gqa(((0, 55),), _QWEN4_GQA_TP1, ("splitk", "merge"), splits=8,
                        prefill_pair=True),
    ),
    Cell(
        why="Qwen4 tp1 FP8-KV decode, 1 row at position 30975: 16 q / 2 kv heads over an e4m3 "
        "pool, 64-way split-K + merge with PDL",
        spec=_qwen4_gqa(_QWEN4_DECODE_1, dict(_QWEN4_GQA_TP1, cache_dtype=torch.float8_e4m3fn),
                        ("splitk", "merge"), splits=64, pdl=True),
    ),
    Cell(
        why="Qwen4 tp1 FP8-KV context step, 768 rows with the prefill pair over an e4m3 pool on "
        "the prefill kernel, 16 q / 2 kv heads",
        spec=_qwen4_gqa(_QWEN4_CONTEXT_768, dict(_QWEN4_GQA_TP1, cache_dtype=torch.float8_e4m3fn),
                        ("prefill",), prefill_pair=True),
    ),
    Cell(
        why="Qwen4 tp2/tep2 decode, 1 row at position 30975: 8 q / 1 kv heads, 64-way split-K + "
        "merge with PDL",
        spec=_qwen4_gqa(_QWEN4_DECODE_1, _QWEN4_GQA_TP2, ("splitk", "merge"), splits=64, pdl=True),
    ),
    Cell(
        why="Qwen4 tp2/tep2 context step, 768 rows with the prefill pair on the prefill kernel, "
        "8 q / 1 kv heads",
        spec=_qwen4_gqa(_QWEN4_CONTEXT_768, _QWEN4_GQA_TP2, ("prefill",), prefill_pair=True),
    ),
    Cell(
        why="Qwen4 tp4/tep4 decode, 1 row at position 30975: 4 q / 1 kv heads, 64-way split-K + "
        "merge with PDL",
        spec=_qwen4_gqa(_QWEN4_DECODE_1, _QWEN4_GQA_TP4, ("splitk", "merge"), splits=64, pdl=True),
    ),
    Cell(
        why="Qwen4 tp4/tep4 MTP3 verify, 4 requests x 4 rows (16): 4 q / 1 kv heads, 32-way "
        "split-K + merge",
        spec=_qwen4_gqa(_QWEN4_VERIFY_4, _QWEN4_GQA_TP4, ("splitk", "merge"), splits=32,
                        rows_per_request=4),
    ),
    Cell(
        why="Qwen4 tp4/tep4 context step, 768 rows with the prefill pair on the prefill kernel, "
        "4 q / 1 kv heads",
        spec=_qwen4_gqa(_QWEN4_CONTEXT_768, _QWEN4_GQA_TP4, ("prefill",), prefill_pair=True),
    ),
)  # fmt: skip
SPARSE_GQA_TARGET_CELLS: dict[str, tuple[Cell, ...]] = {
    "qwen4_exp/qwen4_35b_a3b_fp8__sm_103__default": _QWEN4_SPARSE_GQA_CELLS,
    "qwen4_exp/qwen4_35b_a3b_bf16__sm_103__default": _QWEN4_SPARSE_GQA_CELLS,
}

_QWEN4_INDEX_SPLIT_PLAN_CELLS = (
    Cell(
        why="Qwen4 tp2/tep2 MTP3 verify step: 16 requests x 4 rows over 2 ranks, rank 1",
        spec=dict(requests=16, rows_per_request=4, world=2, rank=1, kind="served"),
    ),
)
INDEX_SPLIT_PLAN_TARGET_CELLS: dict[str, tuple[Cell, ...]] = {
    "qwen4_exp/qwen4_35b_a3b_fp8__sm_103__default": _QWEN4_INDEX_SPLIT_PLAN_CELLS,
    "qwen4_exp/qwen4_35b_a3b_bf16__sm_103__default": _QWEN4_INDEX_SPLIT_PLAN_CELLS,
}

_QWEN4_DRAFT_CONTINUE_SELECT_CELLS = (
    Cell(
        why="Qwen4 tp1/tp2/tp4 MTP3 draft-extend step, 1 request x 4 rows",
        spec=dict(seqs=1, rows_per_request=4),
    ),
    Cell(
        why="Qwen4 tp1/tp2 MTP3 draft-extend step, 16 requests x 4 rows",
        spec=dict(seqs=16, rows_per_request=4),
    ),
)
DRAFT_CONTINUE_SELECT_TARGET_CELLS: dict[str, tuple[Cell, ...]] = {
    "qwen4_exp/qwen4_35b_a3b_fp8__sm_103__default": _QWEN4_DRAFT_CONTINUE_SELECT_CELLS,
    "qwen4_exp/qwen4_35b_a3b_bf16__sm_103__default": _QWEN4_DRAFT_CONTINUE_SELECT_CELLS,
}

#: The draft-extend gather: residual (4 x 2048), the 4 stream weights, the rank's packed QKV,
#: its gate and the index query (4 x 128); or residual and stream weights alone.
_QWEN4_DRAFT_ROWS_GATHER_CELLS = (
    Cell(
        why="Qwen4 tp1 MTP3 draft-extend, 1 request: residual 8192, weights 4, QKV 5120, gate "
        "4096, index query 512",
        spec=dict(rows=1, widths=(8192, 4, 5120, 4096, 512)),
    ),
    Cell(
        why="Qwen4 tp1 MTP3 draft-extend, 16 requests: residual 8192, weights 4, QKV 5120, gate "
        "4096, index query 512",
        spec=dict(rows=16, widths=(8192, 4, 5120, 4096, 512)),
    ),
    Cell(
        why="Qwen4 tp2/tep2 MTP3 draft-extend, 16 requests: QKV 2560, gate 2048",
        spec=dict(rows=16, widths=(8192, 4, 2560, 2048, 512)),
    ),
    Cell(
        why="Qwen4 tp4/tep4 MTP3 draft-extend, 4 requests: QKV 1536, gate 1024",
        spec=dict(rows=4, widths=(8192, 4, 1536, 1024, 512)),
    ),
    Cell(
        why="Qwen4 tp1/tp2 MTP3 draft-extend, 16 requests: residual 8192 and weights 4 only",
        spec=dict(rows=16, widths=(8192, 4)),
    ),
)
DRAFT_ROWS_GATHER_TARGET_CELLS: dict[str, tuple[Cell, ...]] = {
    "qwen4_exp/qwen4_35b_a3b_fp8__sm_103__default": _QWEN4_DRAFT_ROWS_GATHER_CELLS,
    "qwen4_exp/qwen4_35b_a3b_bf16__sm_103__default": _QWEN4_DRAFT_ROWS_GATHER_CELLS,
}

#: The decode top-k over a 65568-wide score table (max_seq_len 262144).
_QWEN4_TOPK_EXPAND_CLUSTER_CELLS = (
    Cell(
        why="Qwen4 tp1 high-throughput decode, 2 rows at ~31k and ~6k tokens, 65568 wide, "
        "relu-sum",
        spec=dict(rows=2, pos=(30975, 6143), relu_sum=True, width=65568),
    ),
    Cell(
        why="Qwen4 tp1 high-throughput MTP3 verify, 8 requests x 4 rows (32) to ~29k tokens, "
        "65568 wide, relu-sum",
        spec=dict(
            rows=32, requests=tuple((1000 + 3995 * r, 4) for r in range(8)), relu_sum=True,
            width=65568,
        ),
    ),
)  # fmt: skip
TOPK_EXPAND_CLUSTER_TARGET_CELLS: dict[str, tuple[Cell, ...]] = {
    "qwen4_exp/qwen4_35b_a3b_fp8__sm_103__default": _QWEN4_TOPK_EXPAND_CLUSTER_CELLS,
    "qwen4_exp/qwen4_35b_a3b_bf16__sm_103__default": _QWEN4_TOPK_EXPAND_CLUSTER_CELLS,
}

_QWEN4_FP8_PAGES_TO_BF16_CELLS = (
    Cell(
        why="Qwen4 tp1 FP8-KV 32768-row context step: one request's 1024 pages, hkv 2, the "
        "trunk's 20 role pages a slot (layer 9), straddling 2^31 elements",
        spec=dict(
            kv_heads=2, head_dim=256, tokens_per_block=32, width=24272, slots=16, slot_pages=20,
            layer=9, holes=False, straddle=True, kv_lens=(32768,),
        ),
    ),
)  # fmt: skip
FP8_PAGES_TO_BF16_TARGET_CELLS: dict[str, tuple[Cell, ...]] = {
    "qwen4_exp/qwen4_35b_a3b_fp8__sm_103__default": _QWEN4_FP8_PAGES_TO_BF16_CELLS,
    "qwen4_exp/qwen4_35b_a3b_bf16__sm_103__default": _QWEN4_FP8_PAGES_TO_BF16_CELLS,
}

_QWEN4_SPEC_STEP_METADATA_CELLS = (
    Cell(why="Qwen4 MTP3, 1 request x 4 verify rows", spec=dict(n=1, p=4, capture=True)),
    Cell(why="Qwen4 MTP3, 16 requests x 4 verify rows", spec=dict(n=16, p=4, capture=True)),
    Cell(
        why="Qwen4 tp1 high-throughput MTP3, 64 requests x 4 verify rows",
        spec=dict(n=64, p=4, capture=False),
    ),
)
SPEC_STEP_METADATA_TARGET_CELLS: dict[str, tuple[Cell, ...]] = {
    "qwen4_exp/qwen4_35b_a3b_fp8__sm_103__default": _QWEN4_SPEC_STEP_METADATA_CELLS,
    "qwen4_exp/qwen4_35b_a3b_bf16__sm_103__default": _QWEN4_SPEC_STEP_METADATA_CELLS,
}

#: The decode prologue at Qwen4's geometries (`PRO_GEOMS`), plain bf16 or e4m3 pools.
_QWEN4_DECODE_PROLOGUE_CELLS = (
    Cell(
        why="Qwen4 tp1/dep2/dep4 decode, 1 row at position 30975: 16 q / 2 kv heads off the "
        "9984-wide row",
        spec=dict(geom="qwen4_tp1", pos=(30975,)),
    ),
    Cell(
        why="Qwen4 tp2/tep2 decode, 1 row at position 30975: 8 q / 1 kv heads off the 5376-wide "
        "row",
        spec=dict(geom="qwen4_tp2", pos=(30975,)),
    ),
    Cell(
        why="Qwen4 tp4/tep4 decode, 1 row at position 30975: 4 q / 1 kv heads off the 3328-wide "
        "row",
        spec=dict(geom="qwen4_tp4", pos=(30975,)),
    ),
    Cell(
        why="Qwen4 tp1/dep2/dep4 MTP3 verify, 16 requests x 4 rows (64), bf16 pool",
        spec=dict(geom="qwen4_tp1", pos=tuple(p for p, _ in _QWEN4_VERIFY_16), rows_per_request=4),
    ),
    Cell(
        why="Qwen4 tp1 FP8-KV MTP3 verify, 16 requests x 4 rows (64), e4m3 pool",
        spec=dict(geom="qwen4_tp1", pos=tuple(p for p, _ in _QWEN4_VERIFY_16), rows_per_request=4,
                  fp8=True),
    ),
    Cell(
        why="Qwen4 tp2/tep2 MTP3 verify, 16 requests x 4 rows (64), bf16 pool",
        spec=dict(geom="qwen4_tp2", pos=tuple(p for p, _ in _QWEN4_VERIFY_16), rows_per_request=4),
    ),
    Cell(
        why="Qwen4 tp4/tep4 MTP3 verify, 4 requests x 4 rows (16), bf16 pool",
        spec=dict(geom="qwen4_tp4", pos=tuple(p for p, _ in _QWEN4_VERIFY_4), rows_per_request=4),
    ),
)  # fmt: skip
DECODE_PROLOGUE_TARGET_CELLS: dict[str, tuple[Cell, ...]] = {
    "qwen4_exp/qwen4_35b_a3b_fp8__sm_103__default": _QWEN4_DECODE_PROLOGUE_CELLS,
    "qwen4_exp/qwen4_35b_a3b_bf16__sm_103__default": _QWEN4_DECODE_PROLOGUE_CELLS,
}

#: The row-tile context pass with int64 query positions, one request's chunk ranking one score
#: vector; at 8 q heads a KV head a row-tile item serves 16 rows.
_QWEN4_ROWTILE = dict(
    head_dim=256, tokens_per_block=32, compress_ratio=4, token_topk=2048,
    cache_dtype=torch.bfloat16, q_dtype=torch.bfloat16, q_layout="qkv_slice",
    request_dtype=torch.int32, position_dtype=torch.int64, shared_scores=True,
)  # fmt: skip
#: The bf16 trunk (20 role pages, the last layer's planes), pages straddling 2^31 elements.
_QWEN4_ROWTILE_TRUNK = dict(cache_layout="trunk", slot_pages=20, layer=9, offset_edge=2**31)

_QWEN4_ROWTILE_CELLS = (
    Cell(
        why="Qwen4 tp1/dep2/dep4 8192-row context chunk from 22528: 16 q / 2 kv heads, [16, "
        "26012] table, bf16 trunk straddling 2^31",
        spec=dict(_QWEN4_ROWTILE, **_QWEN4_ROWTILE_TRUNK, q_heads=16, kv_heads=2, slots=16,
                  pages=26012, segments=_QWEN4_PREFILL_8192),
    ),
    Cell(
        why="Qwen4 tp2/tep2 8192-row context chunk from 22528: 8 q / 1 kv heads, [16, 32772] "
        "table, bf16 trunk straddling 2^31",
        spec=dict(_QWEN4_ROWTILE, **_QWEN4_ROWTILE_TRUNK, q_heads=8, kv_heads=1, slots=16,
                  pages=32772, segments=_QWEN4_PREFILL_8192),
    ),
    Cell(
        why="Qwen4 tp1 FP8-KV 32768-row context step: 16 q / 2 kv heads over the FP8 pages "
        "widened into a 1024-page bf16 scratch, [16, 24272] table",
        spec=dict(_QWEN4_ROWTILE, cache_layout="scratch", q_heads=16, kv_heads=2, slots=16,
                  pages=24272, segments=_QWEN4_PREFILL_32768),
    ),
    Cell(
        why="Qwen4 tp1 NVFP4-KV 8192-row context chunk from 32000: 16 q / 2 kv heads over the "
        "NVFP4 pages widened into a bf16 scratch, [160, 8196] table",
        spec=dict(_QWEN4_ROWTILE, cache_layout="scratch", q_heads=16, kv_heads=2, slots=160,
                  pages=8196, segments=((32000, 8192),)),
    ),
)  # fmt: skip
ROWTILE_TARGET_CELLS: dict[str, tuple[Cell, ...]] = {
    "qwen4_exp/qwen4_35b_a3b_fp8__sm_103__default": _QWEN4_ROWTILE_CELLS,
    "qwen4_exp/qwen4_35b_a3b_bf16__sm_103__default": _QWEN4_ROWTILE_CELLS,
}

_ENTRIES = (
    (qsa_paged_index_store, certified_cells(qsa_paged_index_store, INDEX_STORE_TARGET_CELLS),
     _check_index_store),
    (qsa_paged_kv_store, certified_cells(qsa_paged_kv_store, KV_STORE_TARGET_CELLS),
     _check_kv_store),
    (qsa_paged_sparse_gqa, certified_cells(qsa_paged_sparse_gqa, SPARSE_GQA_TARGET_CELLS),
     _check_sparse_gqa),
    (_pro_op, certified_cells(_pro_op, DECODE_PROLOGUE_TARGET_CELLS), _check_decode_prologue),
    (index_split_plan, certified_cells(index_split_plan, INDEX_SPLIT_PLAN_TARGET_CELLS),
     _check_index_split_plan),
    (draft_continue_select,
     certified_cells(draft_continue_select, DRAFT_CONTINUE_SELECT_TARGET_CELLS),
     _check_draft_continue_select),
    (draft_rows_gather, certified_cells(draft_rows_gather, DRAFT_ROWS_GATHER_TARGET_CELLS),
     _check_draft_rows_gather),
    (_sgc_op, _sgc_op.CELLS, _check_sparse_gqa_splitk),
    (_sgg_op, _sgg_op.CELLS, _check_sparse_gqa_grouped),
    (_tkc_op, certified_cells(_tkc_op, TOPK_EXPAND_CLUSTER_TARGET_CELLS),
     _check_topk_expand_cluster),
    (_f2b_op, certified_cells(_f2b_op, FP8_PAGES_TO_BF16_TARGET_CELLS), _check_fp8_pages_to_bf16),
    (_rtl_op, certified_cells(_rtl_op, ROWTILE_TARGET_CELLS), _check_sparse_gqa_rowtile),
    (qsa_spec_step_metadata,
     certified_cells(qsa_spec_step_metadata, SPEC_STEP_METADATA_TARGET_CELLS),
     _check_spec_step_metadata),
)  # fmt: skip
CASES = [
    pytest.param(
        entry, cell, check,
        id=f"{type(entry).__name__}: {cell.why[:44]}",
        marks=[pytest.mark.high_cuda_memory] if cell.spec.get("large") else [],
    )
    for entry, cells, check in _ENTRIES
    for cell in cells
]  # fmt: skip


@pytest.mark.parametrize("entry, cell, check", CASES)
def test_certified_cells(entry, cell, check, certifying, monkeypatch) -> None:  # noqa: F811
    """Every (entry, cell) pair against the entry's own `reference`, with `certifying` armed."""
    certifying(entry)
    check(cell, monkeypatch)


def _stable_kv_store_is_shared(cell) -> None:
    args, pool = _kv_store_build(cell.spec, seed=_seed(cell.why))
    if not isinstance(pool, _KvEnginePool):
        shared = _stable.qsa_paged_kv_store.reference(**args)
        _stable.qsa_paged_kv_store(**args)
        _kv_store_compare((args["k_cache"], args["v_cache"]), shared)
        return
    try:
        # The shared launcher stores into dense copies of the touched pages; the copy into the
        # engine's pool, whose pages straddle 2^32 elements.
        dense_k, dense_v, renamed = pool.dense(args["block_table"])
        shared = _stable.qsa_paged_kv_store.reference(
            **{**args, "k_cache": dense_k, "v_cache": dense_v, "block_table": renamed}
        )
        _stable.qsa_paged_kv_store(**args)
        _kv_store_compare(pool.gathered(), shared)
    finally:
        pool.close()


def _stable_sparse_gqa_is_shared(cell) -> None:
    args = _sparse_gqa_build(cell.spec, _seed(cell.why))
    got = _stable.qsa_paged_sparse_gqa(**args)
    want = _stable.qsa_paged_sparse_gqa.reference(**args)
    assert got.dtype == want.dtype and got.shape == want.shape, (got.shape, want.shape)
    assert torch.equal(_bits(got), _bits(want)), "the stable-JIT kernels differ from the shared"


_STABLE_CASES = [
    pytest.param(
        check, cell,
        id=f"{name}: {cell.why[:44]}",
        marks=[pytest.mark.high_cuda_memory] if cell.spec.get("large") else [],
    )
    for name, cells, check in (
        ("kv_store", qsa_paged_kv_store.CELLS, _stable_kv_store_is_shared),
        ("sparse_gqa", qsa_paged_sparse_gqa.CELLS, _stable_sparse_gqa_is_shared),
    )
    for cell in cells
]  # fmt: skip


@pytest.mark.parametrize("check, cell", _STABLE_CASES)
def test_stable_kernels_are_the_shared_launchers(check, cell) -> None:
    """`qsa_triton_kernels__stable_jit`'s kernel copies write bitwise what the shared QSA
    launchers they copy write, at every cell of the entries that launch them."""
    check(cell)


def _replay_index_store(prefix, monkeypatch) -> None:
    """A store captured at the cell's batch, replayed after the next step's metadata is written
    into the captured buffers, stores that step bitwise (the pool is sized to the batch)."""
    cell = next(c.spec for c in qsa_paged_index_store.CELLS if c.why.startswith(prefix))
    spec = dict(cell, pages=24576, straddle=False)
    args, extras = _index_store_build(spec, seed=101)
    index_cache, position_cache = args["index_cache"], args["position_cache"]
    qsa_paged_index_store(**args)  # compiles the launch before the capture
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        qsa_paged_index_store(**args)
    shifted = dict(spec, segments=tuple((max(0, s - 3), n) for s, n in spec["segments"]))
    following, _ = _index_store_build(shifted, seed=202, planes=(index_cache, position_cache))
    before = qsa_paged_index_store.reference(**args)
    names = ("token_k", "position_coordinates", "request_indices", "logical_positions")
    for name in (*names, "block_table"):
        args[name].copy_(following[name])
    index_cache.fill_(KEY_FILL)
    position_cache.fill_(POS_FILL)
    ref = qsa_paged_index_store.reference(**args)
    assert not torch.equal(_bits(ref[0]), _bits(before[0])), "the next step stores nothing new"
    graph.replay()
    torch.cuda.synchronize()
    _index_store_compare((index_cache, position_cache), ref)
    _other_layers_untouched(*extras["coalesced"])


def _replay_kv_store(prefix, monkeypatch) -> None:
    """A step over the engine's pool captured with every position at -1 (nothing read or
    written), replayed after the real positions are written into the same buffer."""
    cell = next(c for c in qsa_paged_kv_store.CELLS if c.why.startswith(prefix))
    args, pool = _kv_store_build(cell.spec, seed=_seed(cell.why))
    try:
        positions = args["logical_positions"]
        saved = positions.clone()
        positions.fill_(-1)
        before = tuple(t.clone() for t in pool.gathered())
        for _ in range(3):  # compile the Triton kernel before capture
            qsa_paged_kv_store(**args)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            qsa_paged_kv_store(**args)
        torch.cuda.synchronize()
        _kv_store_compare(pool.gathered(), before)  # a row at position -1 writes nothing
        positions.copy_(saved)
        ref = _kv_engine_reference(args, pool)
        graph.replay()
        torch.cuda.synchronize()
        _kv_store_compare(pool.gathered(), ref)
        pool.assert_rest_unchanged()
    finally:
        pool.close()


@pytest.mark.parametrize(
    "replay, prefix",
    [
        pytest.param(_replay_index_store, "tp2 decode: 128 requests", id="index tp2-decode"),
        pytest.param(_replay_index_store, "dep4 MTP3 verify", id="index dep4-mtp3"),
        pytest.param(_replay_kv_store, "tp2 decode, 128 rows (max_batch_size)", id="kv tp2-decode"),
        pytest.param(_replay_kv_store, "dep4 MTP3 verify, 128 requests x 4", id="kv dep4-mtp3"),
    ],
)
def test_captured_stores_replay_rewritten_metadata(replay, prefix, monkeypatch) -> None:
    replay(prefix, monkeypatch)


def _index_pool(n_requests, need, seed, pool_pages, slots):
    """A trunk-like index pool's layer-11 plane and a `[slots, 8196]` table of random pages."""
    gen = torch.Generator(device=DEV).manual_seed(seed)
    pages = max(pool_pages, sum(need) + 8)
    pool = torch.randn(pages, 12, 32, 1, 128, generator=gen, device=DEV).to(torch.bfloat16)
    perm = torch.randperm(pages, generator=gen, device=DEV).to(torch.int32)
    table = torch.full((slots, 8196), -1, dtype=torch.int32, device=DEV)
    used = 0
    slot_of = torch.randperm(slots, generator=torch.Generator().manual_seed(seed))[:n_requests]
    for i, k in enumerate(need):
        table[int(slot_of[i]), :k] = perm[used : used + k]
        used += k
    return gen, pool[:, 11], table, slot_of


def _family_index_scores_groups(contexts, monkeypatch) -> None:
    """The CuTe request-group index scores: within fp32 summation-order noise of the family's
    kernel, the same top-512 except at near-ties, deterministic, and replayable."""
    rpr = 3
    gen, cache, table, slot_of = _index_pool(
        len(contexts), [-(-c // 32) for c in contexts], len(contexts) * 7 + 1, 6000, 128
    )
    req = slot_of.to(DEV).to(torch.int32).repeat_interleave(rpr)
    lens = torch.tensor(contexts, device=DEV, dtype=torch.int64).repeat_interleave(rpr)
    pos = lens - rpr + torch.arange(rpr, device=DEV, dtype=torch.int64).repeat(len(contexts))
    q = torch.randn(len(contexts) * rpr, 6, 128, generator=gen, device=DEV)
    q = q.to(torch.bfloat16)[:, :4]
    assert _igc.serves(q, cache, rpr)
    fam = qsa_paged_index_scores(
        q, cache, table, pos, req, 32, 4, only_visible_blocks=True, context_rows=False,
        rows_per_request=rpr,
    )  # fmt: skip
    out = _igc.index_scores_groups(q, cache, table, pos, req, 32, 4, False, rpr)
    vis = (pos + 1) // 4
    inside = torch.arange(out.shape[1], device=DEV)[None, :] < vis[:, None]
    torch.testing.assert_close(out[inside], fam[inside], rtol=1e-5, atol=1e-6)
    neg = torch.full_like(out, -1.0)
    k = min(512, int(vis.min().item())) if int(vis.min().item()) > 0 else 0
    if k:
        a = torch.where(inside, out, neg).topk(k, dim=1)
        b = torch.where(inside, fam, neg).topk(k, dim=1)
        differ = (a.indices.sort(dim=1).values != b.indices.sort(dim=1).values).any(dim=1)
        # a row may differ only where its k-th and (k+1)-th scores are within the noise
        next_value = torch.where(inside, fam, neg).topk(k + 1, dim=1).values[:, -1]
        gap = (b.values[:, -1] - next_value).abs()
        assert bool((~differ | (gap <= 1e-5 * b.values[:, -1].abs())).all())
    out2 = _igc.index_scores_groups(q, cache, table, pos, req, 32, 4, False, rpr)
    assert torch.equal(out2[inside], out[inside]), "two calls on the same inputs differ"
    refill = lambda: q.copy_(torch.randn(q.shape, device=DEV).to(q.dtype))  # noqa: E731
    captured = _captured(
        lambda: _igc.index_scores_groups(q, cache, table, pos, req, 32, 4, False, rpr), refill
    )
    eager = _igc.index_scores_groups(q, cache, table, pos, req, 32, 4, False, rpr)
    assert torch.equal(captured[inside], eager[inside]), "the replay differs from an eager call"


def _family_index_scores_prefill(case, monkeypatch) -> None:
    """The tcgen05 context-row index scores, `case` = (((prefix, rows), ...), position dtype):
    bitwise the family's kernel over every row's visible columns, and replayable."""
    requests, pos_dtype = case
    need = [-(-(p + r) // 32) for p, r in requests]
    gen, cache, table, slot_of = _index_pool(
        len(requests), need, sum(r for _, r in requests), 12000, 64
    )
    req = torch.cat(
        [torch.full((r,), int(slot_of[i]), dtype=torch.int32) for i, (_, r) in enumerate(requests)]
    ).to(DEV)
    pos = torch.cat([torch.arange(p, p + r, dtype=pos_dtype) for p, r in requests]).to(DEV)
    q = torch.randn(pos.numel(), 6, 128, generator=gen, device=DEV).to(torch.bfloat16)[:, :4]
    assert _isc.supports(q, cache, 32, 4)
    assert not _isc.supports(q, cache, 64, 4)
    assert _isc.supports(q, cache, 16, 2)
    fam = qsa_paged_index_scores(
        q, cache, table, pos, req, 32, 4, only_visible_blocks=True, context_rows=True
    )
    out = _isc.qsa_index_scores_prefill(q, cache, table, pos, req, 32, 4)
    vis = ((pos + 1) // 4).long()
    inside = torch.arange(out.shape[1], device=DEV)[None, :] < vis[:, None]
    assert torch.equal(out[inside], fam[inside]), "visible scores differ from the family's"
    refill = lambda: q.copy_(torch.randn(q.shape, device=DEV).to(q.dtype))  # noqa: E731
    captured = _captured(
        lambda: _isc.qsa_index_scores_prefill(q, cache, table, pos, req, 32, 4), refill
    )
    eager = _isc.qsa_index_scores_prefill(q, cache, table, pos, req, 32, 4)
    assert torch.equal(captured[inside], eager[inside]), "the replay differs from an eager call"


def _family_topk_rows(case, monkeypatch) -> None:
    """The prefill row top-k: bitwise the family's `qsa_topk_expand_decode` on a wide table."""
    name, spec = case
    args = _tkc_build(dict(spec, width=65568), seed=_seed(name) % 2**31)
    assert _tkr_supports(args[0], args[4]), "a table outside the row kernel's range"
    family_args = [a.clone() if torch.is_tensor(a) else a for a in args]
    sel = _tkr_op(*args)
    family_sel = family_op(*family_args)
    assert torch.equal(args[4], family_args[4]), "block list"
    assert torch.equal(sel, family_sel), "token selection"


_FAMILY_CASES = [
    *(
        pytest.param(_family_index_scores_groups, contexts, id=f"index scores groups {name}")
        for name, contexts in (
            ("32x50k", tuple([50000] * 32)),
            ("64x20k", tuple([20000] * 64)),
            ("32_spread", tuple(4400 + 6007 * i for i in range(32))),
            ("edges", (3, 4, 5, 515, 516, 517, 2051, 66000, 131071, 262143, 9000, 31)),
            ("8x100k", tuple([100000] * 8)),
            ("20_spread", tuple(70000 + 1500 * i for i in range(20))),
        )
    ),
    *(
        pytest.param(_family_index_scores_prefill, (requests, pos_dtype),
                     id=f"index scores prefill {name}")
        for name, requests, pos_dtype in (
            ("88k_one", ((88064, 1024),), torch.int32),
            ("three_requests", ((88064, 700), (40000, 333), (3, 300)), torch.int32),
            ("windows_from_0", ((0, 1500),), torch.int32),
            ("131k_250k", ((131072, 320), (250000, 64)), torch.int32),
            ("three_requests_int64", ((88064, 700), (40000, 333), (3, 300)), torch.int64),
        )
    ),
    *(
        pytest.param(_family_topk_rows, (name, spec), id=f"topk rows {name}")
        for name, spec in (
            ("chunk_88k_relu_sum", dict(rows=1024, requests=((88064, 1024),), relu_sum=True)),
            ("chunk_131k_relu_sum", dict(rows=512, requests=((131072, 512),), relu_sum=True)),
            ("requests_12_relu_sum", dict(rows=768, requests=tuple((88064 + 97 * j, 64)
                                          for j in range(12)), relu_sum=True)),
            ("chunk_250k_relu_sum", dict(rows=256, requests=((250000, 256),), relu_sum=True)),
            ("zero_class_straddles", dict(rows=256, requests=((70000, 256),), relu_sparse=True)),
            ("every_score_tied", dict(rows=256, requests=((88064, 256),), equal=True)),
            ("lognormal_bf16_ties", dict(rows=512, requests=((60000, 512),), lognormal=True)),
            ("windows_0_to_past_k", dict(rows=2600, requests=((0, 2600),), relu_sum=True)),
        )
    ),
]  # fmt: skip


@pytest.mark.parametrize("check, case", _FAMILY_CASES)
def test_kernels_without_cells_match_the_family(check, case, monkeypatch) -> None:
    check(case, monkeypatch)
