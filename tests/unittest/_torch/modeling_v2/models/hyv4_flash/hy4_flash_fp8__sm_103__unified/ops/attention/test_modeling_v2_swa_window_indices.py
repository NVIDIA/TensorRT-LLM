# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU tests for the Hy4-Flash target-local ``swa_window_indices`` entry.

Every certified cell builds a real ``KVCacheManagerV2`` hybrid sparse+SWA MLA pool (linear
indexing, non-contiguous ``kv_cache_block_offsets[swa_pool, :, 0, :]`` view, non-unit
``index_scales``, ``pool_slots != batch``, evicted prefix blocks) or a circular SWA ring table,
and gates the Triton kernel bit-for-bit against ``swa_window_indices.reference``.

Additional tests verify:
- CUDA-graph capture and in-place-mutated replay across rows 1..8192 (linear and circular);
- edge cases (empty batch ``T = 0``, ``BAD_PAGE_INDEX = -1`` unmapped pages, strided slices);
- every ``is_valid`` guard refusal after demonstrating the unguarded silent wrong answer;
- end-to-end compatibility of materialized ``[T, 512]`` indices with
  ``flashinfer.mla.trtllm_batch_decode_with_kv_cache_mla`` on a real ``KVCacheManagerV2`` SWA pool.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Optional

import pytest
import torch
from flashinfer.mla import trtllm_batch_decode_with_kv_cache_mla
from flashinfer.utils import get_trtllm_gen_multi_ctas_kv_counter_bytes

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell, true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified.ops.attention.swa_window_indices import (  # noqa: E501
    DEFAULT_TOKENS_PER_BLOCK,
    DEFAULT_WINDOW_SIZE,
    MAX_SEQ_LEN,
    swa_window_indices,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm.bindings import DataType
from tensorrt_llm.bindings.internal.batch_manager import CacheType
from tensorrt_llm.llmapi.llm_args import KvCacheConfig
from tensorrt_llm.mapping import Mapping

__extra_import_path__ = ["../../../../.."]  # _validating
_MV2_TEST_ROOT = str(Path(__file__).resolve().parents[5])
if _MV2_TEST_ROOT not in sys.path:
    sys.path.insert(0, _MV2_TEST_ROOT)
from _validating import certifying, validating  # noqa: E402,F401

assert torch.cuda.is_available(), "swa_window_indices tests require a CUDA device"

DEVICE = "cuda"
LATENT_DIM = 576  # kv_lora_rank (512) + qk_rope_head_dim (64)
QK_NOPE_DIM = 192
KV_LORA_RANK = 512
QK_ROPE_DIM = 64


def _make_hybrid_kvcm2(
    max_batch_size: int,
    max_tokens: int = 131072,
    tokens_per_block: int = DEFAULT_TOKENS_PER_BLOCK,
    window_size: int = DEFAULT_WINDOW_SIZE,
    max_seq_len: int = MAX_SEQ_LEN,
) -> tuple[KVCacheManagerV2, int, int]:
    """Create a real hybrid sparse(5120) + SWA(512) MLA KVCacheManagerV2.

    Returns ``(manager, swa_layer_idx, swa_pool_idx)``. Having 2 layers per pool yields
    ``index_scales[swa_pool_idx] == 2`` (non-unit scaled page indices, matching the 30-layer
    SWA pool in Hy4-Flash).
    """
    mgr = KVCacheManagerV2(
        KvCacheConfig(
            max_tokens=max_tokens,
            enable_block_reuse=False,
            max_attention_window=[max_seq_len, max_seq_len, window_size, window_size],
        ),
        CacheType.SELFKONLY,
        num_layers=4,
        num_kv_heads=1,
        head_dim=LATENT_DIM,
        tokens_per_block=tokens_per_block,
        max_seq_len=max_seq_len,
        max_batch_size=max_batch_size,
        mapping=Mapping(world_size=1, tp_size=1, rank=0),
        dtype=DataType.BF16,
    )
    swa_layer_idx = 2
    swa_pool_idx = mgr.layer_to_pool_mapping_dict[swa_layer_idx]
    assert mgr.is_vswa and mgr.num_pools == 2
    assert int(mgr.index_scales[swa_pool_idx]) == 2
    return mgr, swa_layer_idx, swa_pool_idx


def _kvcm2_swa_block_tables(
    mgr: KVCacheManagerV2,
    swa_pool_idx: int,
    req_capacities: list[tuple[int, int]],
    pool_slots: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Allocate ``(cap, hist)`` per request in ``mgr`` and return the device SWA page table view.

    Returns ``(full_block_offsets, swa_block_tables_view)`` where ``swa_block_tables_view`` is the
    non-contiguous ``[pool_slots, max_blocks_per_seq]`` slice
    ``full_block_offsets[swa_pool_idx, :, 0, :]`` (unit inner stride, row stride ``2 * max_blocks``).
    """
    req_ids = list(range(1, len(req_capacities) + 1))
    # Initialize each request at its starting chunk/history capacity, then resize to trigger real
    # SWA eviction of out-of-window blocks where hist > window_size.
    init_lens = [max(1, min(cap, max(hist, 64))) for cap, hist in req_capacities]
    mgr.add_dummy_requests(req_ids, init_lens)
    for rid, (cap, hist) in zip(req_ids, req_capacities):
        kv = mgr.kv_cache_map[rid]
        if hist > 0:
            assert kv.resize(cap, hist)
        elif cap > init_lens[rid - 1]:
            assert kv.resize(cap, 0)

    full_offsets = torch.full(
        (mgr.num_pools, pool_slots, 2, mgr.max_blocks_per_seq),
        -1,
        dtype=torch.int32,
        device=DEVICE,
    )
    mgr.copy_batch_block_offsets(full_offsets, req_ids, 1, 0, len(req_ids))
    # Non-contiguous view matching TrtllmAttentionMetadata.kv_cache_block_offsets[pool, :, 0, :].
    swa_view = full_offsets[swa_pool_idx, :, 0, :]
    assert swa_view.stride(1) == 1 and swa_view.stride(0) == 2 * mgr.max_blocks_per_seq
    return full_offsets, swa_view


def _make_circular_block_tables(
    pool_slots: int,
    cyclic_window_size: int,
    tokens_per_block: int,
    gen: torch.Generator,
    index_scale: int = 30,
) -> torch.Tensor:
    """Build a non-contiguous circular SWA page table ``[pool_slots, ring_blocks]`` with unique
    scaled physical page IDs per slot, mimicking ``kv_cache_block_offsets[pool, :, 0, :]``."""
    ring_blocks = (cyclic_window_size + tokens_per_block - 1) // tokens_per_block
    total_pages = pool_slots * ring_blocks + 32
    perm = torch.randperm(total_pages, generator=gen, device=DEVICE, dtype=torch.int32)
    pages = (perm[: pool_slots * ring_blocks].view(pool_slots, ring_blocks) * index_scale).to(
        torch.int32
    )
    # Place into a [pool_slots, 2, ring_blocks] backing buffer and slice plane 0 so stride(0) != ring_blocks.
    backing = torch.full((pool_slots, 2, ring_blocks), -1, dtype=torch.int32, device=DEVICE)
    backing[:, 0, :] = pages
    return backing[:, 0, :]


def _build_cell_inputs(
    cell: Cell,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    Optional[torch.Tensor],
    dict,
    Optional[KVCacheManagerV2],
]:
    """Build ``(positions, block_tables, request_ids, kwargs, kv_mgr)`` for a certified cell."""
    s = cell.spec
    gen = torch.Generator(device=DEVICE).manual_seed(cell.seed_base())
    tpb = s["tokens_per_block"]
    win = s["window_size"]
    cyc = s["cyclic_window_size"]
    pool_slots = s["pool_slots"]
    mode = s["mode"]
    use_kvcm2 = s["kvcm2"]

    req_capacities: list[tuple[int, int]] = []
    request_ids: Optional[torch.Tensor] = None

    if mode == "decode":
        reqs = s["requests"]
        if isinstance(s["positions"], tuple):
            pos_list = list(s["positions"])
        else:
            # Cover key boundaries: 0, 1, 63, 64, 511, 512, 1024, 5119, random, plus padded -1.
            edges = [0, 1, 63, 64, 65, 510, 511, 512, 513, 575, 576, 1024, 2560, 4608, 5118, 5119]
            pos_list = []
            for i in range(reqs):
                if i < len(edges):
                    pos_list.append(edges[i])
                elif i >= reqs - 4:
                    pos_list.append(-1)  # CUDA-graph padding row
                else:
                    pos_list.append(int(torch.randint(0, MAX_SEQ_LEN, (1,), generator=gen, device=DEVICE)))
        positions = torch.tensor(pos_list, dtype=torch.int32, device=DEVICE)
        # Active rows have cap = pos + 1, hist = pos (triggers SWA eviction for pos >= 512).
        for p in pos_list:
            cap = max(1, p + 1) if p >= 0 else 1
            hist = max(0, p) if p >= 0 else 0
            req_capacities.append((cap, hist))
        request_ids = None  # Implicit 1:1 decode path

    elif mode == "dflash_verify":
        reqs = s["requests"]
        block = s["draft_block"]
        if isinstance(s["anchor_positions"], tuple):
            anchors = list(s["anchor_positions"])
        else:
            edges = [0, 60, 61, 63, 508, 509, 511, 512, 1021, 2048, 4605, 5114]
            anchors = []
            for i in range(reqs):
                if i < len(edges):
                    anchors.append(edges[i])
                else:
                    anchors.append(
                        int(torch.randint(0, MAX_SEQ_LEN - block + 1, (1,), generator=gen, device=DEVICE))
                    )
        pos_rows, rid_rows = [], []
        for i, anchor in enumerate(anchors):
            for k in range(block):
                pos_rows.append(anchor + k)
                rid_rows.append(i)
            req_capacities.append((anchor + block, anchor))
        positions = torch.tensor(pos_rows, dtype=torch.int32, device=DEVICE)
        request_ids = torch.tensor(rid_rows, dtype=torch.int32, device=DEVICE)

    elif mode == "prefill":
        prompts = s["prompts"]
        pos_rows, rid_rows = [], []
        for i, plen in enumerate(prompts):
            pos_rows.extend(range(plen))
            rid_rows.extend([i] * plen)
            req_capacities.append((plen, 0))
        positions = torch.tensor(pos_rows, dtype=torch.int32, device=DEVICE)
        request_ids = torch.tensor(rid_rows, dtype=torch.int32, device=DEVICE)

    elif mode == "chunked_prefill":
        chunks = s["chunks"]
        pos_rows, rid_rows = [], []
        for i, (cached, new_toks) in enumerate(chunks):
            pos_rows.extend(range(cached, cached + new_toks))
            rid_rows.extend([i] * new_toks)
            req_capacities.append((cached + new_toks, cached))
        positions = torch.tensor(pos_rows, dtype=torch.int32, device=DEVICE)
        request_ids = torch.tensor(rid_rows, dtype=torch.int32, device=DEVICE)

    elif mode == "mixed_envelope":
        prompts = s["prompts"]
        dec_reqs = s["decode_requests"]
        pos_rows, rid_rows = [], []
        for i, plen in enumerate(prompts):
            pos_rows.extend(range(plen))
            rid_rows.extend([i] * plen)
            req_capacities.append((plen, 0))
        base_rid = len(prompts)
        for j in range(dec_reqs):
            p = int(torch.randint(0, MAX_SEQ_LEN, (1,), generator=gen, device=DEVICE))
            pos_rows.append(p)
            rid_rows.append(base_rid + j)
            req_capacities.append((p + 1, p))
        positions = torch.tensor(pos_rows, dtype=torch.int32, device=DEVICE)
        request_ids = torch.tensor(rid_rows, dtype=torch.int32, device=DEVICE)

    else:
        raise ValueError(f"Unknown cell mode: {mode}")

    assert pool_slots > len(req_capacities), "every cell exercises pool_slots != batch"

    mgr: Optional[KVCacheManagerV2] = None
    if use_kvcm2:
        # Size max_tokens generously for all active SWA + sparse blocks.
        needed_tokens = sum(max(tpb, ((cap + tpb - 1) // tpb) * tpb) for cap, _ in req_capacities)
        max_tokens = max(65536, needed_tokens * 4)
        mgr, _, swa_pool_idx = _make_hybrid_kvcm2(
            max_batch_size=pool_slots,
            max_tokens=max_tokens,
            tokens_per_block=tpb,
            window_size=win,
            max_seq_len=MAX_SEQ_LEN,
        )
        _, block_tables = _kvcm2_swa_block_tables(mgr, swa_pool_idx, req_capacities, pool_slots)
    else:
        block_tables = _make_circular_block_tables(pool_slots, cyc, tpb, gen)

    kwargs = dict(
        tokens_per_block=tpb,
        window_size=win,
        cyclic_window_size=cyc,
    )
    if s.get("use_out", False):
        kwargs["out"] = torch.empty((positions.shape[0], win), dtype=torch.int32, device=DEVICE)

    return positions, block_tables, request_ids, kwargs, mgr


@pytest.mark.parametrize(
    "cell",
    swa_window_indices.CELLS,
    ids=[c.why[:64] for c in swa_window_indices.CELLS],
)
def test_swa_window_indices_cells(cell, certifying):  # noqa: F811
    """Bit-exact parity with plain-PyTorch reference across all certified cells."""
    certifying(swa_window_indices)
    positions, block_tables, request_ids, kwargs, mgr = _build_cell_inputs(cell)
    try:
        out_arg = kwargs.get("out")
        got = swa_window_indices(positions, block_tables, request_ids, **kwargs)

        ref_kwargs = dict(kwargs)
        if out_arg is not None:
            assert got.data_ptr() == out_arg.data_ptr(), "in-place out buffer must be reused"
            ref_kwargs["out"] = torch.empty_like(out_arg)
        ref = swa_window_indices.reference(positions, block_tables, request_ids, **ref_kwargs)

        win = cell.spec["window_size"]
        assert got.shape == (positions.shape[0], win)
        assert got.dtype == torch.int32
        assert torch.equal(got, ref)

        # Semantic invariants on window padding and slot uniqueness.
        pos_cpu = positions.cpu().tolist()
        got_cpu = got.cpu()
        for idx in (0, len(pos_cpu) // 2, len(pos_cpu) - 1):
            p = pos_cpu[idx]
            row = got_cpu[idx]
            if p < 0:
                assert bool((row == -1).all()), "padded row must be all -1"
            else:
                expected_valid = min(p + 1, win)
                valid_slice = row[:expected_valid]
                pad_slice = row[expected_valid:]
                assert bool((valid_slice >= 0).all()), f"row {idx} pos {p} has unexpected -1"
                if pad_slice.numel() > 0:
                    assert bool((pad_slice == -1).all()), f"row {idx} pos {p} trailing pad != -1"
                assert valid_slice.unique().numel() == expected_valid, (
                    f"row {idx} pos {p} has aliased physical KV slots"
                )
    finally:
        if mgr is not None:
            mgr.shutdown()


@pytest.mark.parametrize(
    "num_rows,cyclic_window_size,use_req_ids",
    [
        (1, 0, False),
        (64, 0, False),
        (384, 0, True),
        (512, 0, True),
        (8192, 0, True),
        (64, 512, False),
        (384, 512, True),
        (8192, 576, True),
    ],
    ids=[
        "linear-T1-decode",
        "linear-T64-decode",
        "linear-T384-dflash",
        "linear-T512-chunked",
        "linear-T8192-envelope",
        "circular512-T64-decode",
        "circular512-T384-dflash",
        "circular576-T8192-envelope",
    ],
)
def test_swa_window_indices_cuda_graph_capture_and_replay(
    num_rows: int, cyclic_window_size: int, use_req_ids: bool
):
    """Capture into a CUDA graph and replay twice with in-place mutated inputs."""
    gen = torch.Generator(device=DEVICE).manual_seed(1000 + num_rows + cyclic_window_size)
    tpb = DEFAULT_TOKENS_PER_BLOCK
    win = DEFAULT_WINDOW_SIZE
    num_seqs = max(num_rows + 8, 96) if not use_req_ids else 96
    max_blocks = (
        (MAX_SEQ_LEN + tpb - 1) // tpb
        if cyclic_window_size == 0
        else (cyclic_window_size + tpb - 1) // tpb
    )

    # Static buffers for CUDA graph capture (non-contiguous block_tables plane-0 view).
    bt_backing = torch.randint(
        0, 4096, (num_seqs, 2, max_blocks), generator=gen, device=DEVICE, dtype=torch.int32
    )
    block_tables = bt_backing[:, 0, :]
    positions = torch.randint(
        0, MAX_SEQ_LEN, (num_rows,), generator=gen, device=DEVICE, dtype=torch.int32
    )
    request_ids = (
        torch.randint(0, num_seqs, (num_rows,), generator=gen, device=DEVICE, dtype=torch.int32)
        if use_req_ids
        else None
    )
    out = torch.empty((num_rows, win), dtype=torch.int32, device=DEVICE)

    # Warmup (compiles Triton kernel before graph capture).
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        swa_window_indices(
            positions,
            block_tables,
            request_ids,
            tokens_per_block=tpb,
            window_size=win,
            cyclic_window_size=cyclic_window_size,
            out=out,
        )
    stream.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        swa_window_indices(
            positions,
            block_tables,
            request_ids,
            tokens_per_block=tpb,
            window_size=win,
            cyclic_window_size=cyclic_window_size,
            out=out,
        )
    stream.synchronize()

    # Two replays with distinct in-place mutated positions, request_ids, and page tables.
    for replay_idx in range(2):
        new_pos = torch.randint(
            0, MAX_SEQ_LEN, (num_rows,), generator=gen, device=DEVICE, dtype=torch.int32
        )
        if num_rows >= 4:
            new_pos[0] = 0
            new_pos[1] = 511
            new_pos[2] = 512
            new_pos[-1] = -1  # Padded row
        positions.copy_(new_pos)
        if request_ids is not None:
            new_req = torch.randint(
                0, num_seqs, (num_rows,), generator=gen, device=DEVICE, dtype=torch.int32
            )
            request_ids.copy_(new_req)
        bt_backing[:, 0, :].copy_(
            torch.randint(
                0,
                4096,
                (num_seqs, max_blocks),
                generator=gen,
                device=DEVICE,
                dtype=torch.int32,
            )
        )
        out.fill_(-999)

        with torch.cuda.stream(stream):
            graph.replay()
        stream.synchronize()

        ref = swa_window_indices.reference(
            positions,
            block_tables,
            request_ids,
            tokens_per_block=tpb,
            window_size=win,
            cyclic_window_size=cyclic_window_size,
        )
        assert torch.equal(out, ref), f"CUDA graph replay {replay_idx} diverged from reference"


def test_swa_window_indices_edge_cases(certifying):  # noqa: F811
    """Empty batch T=0, BAD_PAGE_INDEX (-1) unmapped blocks, and strided 1D inputs."""
    certifying(swa_window_indices)
    # 1. Empty batch T=0.
    empty_pos = torch.empty((0,), dtype=torch.int32, device=DEVICE)
    bt = torch.zeros((4, 80), dtype=torch.int32, device=DEVICE)
    got_empty = swa_window_indices(empty_pos, bt)
    ref_empty = swa_window_indices.reference(empty_pos, bt)
    assert got_empty.shape == (0, DEFAULT_WINDOW_SIZE) and got_empty.dtype == torch.int32
    assert torch.equal(got_empty, ref_empty)

    # 2. Explicit BAD_PAGE_INDEX (-1) entries inside the window + out-of-range request_ids.
    bt_sparse = torch.full((4, 16), -1, dtype=torch.int32, device=DEVICE)
    bt_sparse[0, 1] = 10  # tokens 64..127 mapped, tokens 0..63 unmapped (-1)
    bt_sparse[1, 0] = 20
    bt_sparse[1, 2] = 30  # block 1 unmapped (-1)
    pos_full = torch.tensor([100, 999, 150, 999, 10, 999], dtype=torch.int32, device=DEVICE)
    req_full = torch.tensor([0, 0, 1, 0, -1, 0], dtype=torch.int32, device=DEVICE)
    # Strided 1D views (stride == 2).
    pos_strided = pos_full[::2]
    req_strided = req_full[::2]
    assert pos_strided.stride(0) == 2 and req_strided.stride(0) == 2

    got = swa_window_indices(pos_strided, bt_sparse, req_strided)
    ref = swa_window_indices.reference(pos_strided, bt_sparse, req_strided)
    assert torch.equal(got, ref)
    # Row 0 (pos=100, req=0): tokens 0..63 -> -1, tokens 64..100 -> 10*64 + (0..36).
    assert bool((got[0, :64] == -1).all())
    assert torch.equal(got[0, 64:101], torch.arange(640, 677, dtype=torch.int32, device=DEVICE))
    assert bool((got[0, 101:] == -1).all())
    # Row 2 (req=-1): padded row -> all -1.
    assert bool((got[2] == -1).all())


def test_is_valid_guards_silent_failures():
    """Demonstrate each unguarded silent wrong answer, then verify ``is_valid`` refuses it."""
    tpb = DEFAULT_TOKENS_PER_BLOCK
    win = DEFAULT_WINDOW_SIZE

    # 1. Non-unit inner stride on block_tables (transposed view) silently reads wrong pages.
    pos = torch.tensor([128], dtype=torch.int32, device=DEVICE)
    bt_transposed = torch.arange(32, dtype=torch.int32, device=DEVICE).view(8, 4).t()
    assert bt_transposed.stride(1) != 1
    unguarded = swa_window_indices(pos, bt_transposed, tokens_per_block=tpb, window_size=win)
    ref = swa_window_indices.reference(pos, bt_transposed, tokens_per_block=tpb, window_size=win)
    assert not torch.equal(unguarded, ref), "expected unguarded transposed block_tables to err"
    with pytest.raises(AssertionError, match="unit inner stride"):
        with validating(swa_window_indices):
            swa_window_indices(pos, bt_transposed, tokens_per_block=tpb, window_size=win)

    # 2. Int32 slot overflow: page = 2^31 // 64 silently wraps to -2147483648 in int32.
    overflow_page = (1 << 31) // tpb
    bt_overflow = torch.tensor([[overflow_page]], dtype=torch.int32, device=DEVICE)
    pos_zero = torch.tensor([0], dtype=torch.int32, device=DEVICE)
    unguarded_ovf = swa_window_indices(pos_zero, bt_overflow, tokens_per_block=tpb, window_size=win)
    assert int(unguarded_ovf[0, 0]) < 0, "expected unguarded int32 overflow to wrap negative"
    with pytest.raises(AssertionError, match="overflows int32"):
        with validating(swa_window_indices):
            swa_window_indices(pos_zero, bt_overflow, tokens_per_block=tpb, window_size=win)

    # 3. Circular window smaller than window_size silently aliases slots within one row.
    bt_small_ring = torch.arange(8, dtype=torch.int32, device=DEVICE).view(1, 8)
    pos_511 = torch.tensor([511], dtype=torch.int32, device=DEVICE)
    unguarded_alias = swa_window_indices(
        pos_511, bt_small_ring, tokens_per_block=tpb, window_size=win, cyclic_window_size=256
    )
    assert unguarded_alias[0].unique().numel() == 256, "expected silent intra-window aliasing"
    with pytest.raises(AssertionError, match="aliases distinct positions"):
        with validating(swa_window_indices):
            swa_window_indices(
                pos_511,
                bt_small_ring,
                tokens_per_block=tpb,
                window_size=win,
                cyclic_window_size=256,
            )

    # 4. Linear position past block_tables capacity silently drops tail slots to -1.
    bt_short = torch.arange(4, dtype=torch.int32, device=DEVICE).view(1, 4)  # 256 tokens max
    pos_300 = torch.tensor([300], dtype=torch.int32, device=DEVICE)
    unguarded_trunc = swa_window_indices(pos_300, bt_short, tokens_per_block=tpb, window_size=win)
    assert int(unguarded_trunc[0, 256]) == -1, "expected unguarded position past table to emit -1"
    with pytest.raises(AssertionError, match="exceeds linear block_tables capacity"):
        with validating(swa_window_indices):
            swa_window_indices(pos_300, bt_short, tokens_per_block=tpb, window_size=win)

    # 5. Circular table narrower than ceil(cyclic_window_size / tpb) silently drops wrapped blocks.
    bt_narrow = torch.arange(7, dtype=torch.int32, device=DEVICE).view(1, 7)
    unguarded_narrow = swa_window_indices(
        pos_511, bt_narrow, tokens_per_block=tpb, window_size=win, cyclic_window_size=512
    )
    assert int(unguarded_narrow[0, 448]) == -1, "expected unguarded narrow circular table to emit -1"
    with pytest.raises(AssertionError, match="circular table width"):
        with validating(swa_window_indices):
            swa_window_indices(
                pos_511, bt_narrow, tokens_per_block=tpb, window_size=win, cyclic_window_size=512
            )

    # 6. Implicit 1:1 decode with T > block_tables.shape[0] silently zeroes out trailing rows to -1.
    bt_one = torch.arange(8, dtype=torch.int32, device=DEVICE).view(1, 8)
    pos_two = torch.tensor([5, 6], dtype=torch.int32, device=DEVICE)
    unguarded_oob = swa_window_indices(pos_two, bt_one, tokens_per_block=tpb, window_size=win)
    assert bool((unguarded_oob[1] == -1).all()), "expected unguarded T > num_seqs row to be -1"
    with pytest.raises(AssertionError, match="implicit 1:1 decode"):
        with validating(swa_window_indices):
            swa_window_indices(pos_two, bt_one, tokens_per_block=tpb, window_size=win)

    # 7. Non-integer positions and wrong out dtype/stride are refused.
    pos_float = torch.tensor([5.0], dtype=torch.float32, device=DEVICE)
    with pytest.raises(AssertionError, match="positions must be int32 or int64"):
        with validating(swa_window_indices):
            swa_window_indices(pos_float, bt_one, tokens_per_block=tpb, window_size=win)

    bad_out = torch.empty((1, win), dtype=torch.int64, device=DEVICE)
    with pytest.raises(AssertionError, match="out must be int32"):
        with validating(swa_window_indices):
            swa_window_indices(pos_zero, bt_one, tokens_per_block=tpb, window_size=win, out=bad_out)


def test_swa_window_indices_end_to_end_with_flashinfer_sparse_mla(certifying):  # noqa: F811
    """End-to-end check: ``swa_window_indices`` over a real ``KVCacheManagerV2`` SWA pool feeds
    directly into ``flashinfer.mla.trtllm_batch_decode_with_kv_cache_mla`` (``sparse_mla_top_k=512``)
    and matches exact FP32 causal sliding-window absorbed MLA attention with learnable sinks."""
    certifying(swa_window_indices)
    gen = torch.Generator(device=DEVICE).manual_seed(2026)
    tpb = DEFAULT_TOKENS_PER_BLOCK
    win = DEFAULT_WINDOW_SIZE
    num_heads = 16  # Hy4-Flash SWA local heads at TP4 (64 / 4)

    # 4 requests: short (pos=17), exact window (pos=511), just past window (pos=512),
    # and far past window (pos=1200, where blocks 0..10 are evicted by KVCacheManagerV2!).
    query_positions = [17, 511, 512, 1200]
    req_caps = [(p + 1, p) for p in query_positions]
    pool_slots = 8
    mgr, swa_layer_idx, swa_pool_idx = _make_hybrid_kvcm2(
        max_batch_size=pool_slots,
        max_tokens=32768,
        tokens_per_block=tpb,
        window_size=win,
        max_seq_len=MAX_SEQ_LEN,
    )
    try:
        _, swa_bt = _kvcm2_swa_block_tables(mgr, swa_pool_idx, req_caps, pool_slots)
        kv_buf = mgr.get_buffers(swa_layer_idx)  # [num_scaled_blocks, 1, 64, 1, 576] bf16
        assert kv_buf is not None
        kv_cache_4d = kv_buf.view(-1, 1, tpb, LATENT_DIM)
        kv_flat = kv_cache_4d.view(-1, LATENT_DIM)

        # Fill every active SWA page with deterministic BF16 latents, and fill unmapped/block-0
        # sentinel slots with NaN to prove FlashInfer never reads evicted or -1 slots!
        kv_flat.fill_(float("nan"))
        positions = torch.tensor(query_positions, dtype=torch.int32, device=DEVICE)
        indices = swa_window_indices(positions, swa_bt, tokens_per_block=tpb, window_size=win)
        ref_indices = swa_window_indices.reference(
            positions, swa_bt, tokens_per_block=tpb, window_size=win
        )
        assert torch.equal(indices, ref_indices)

        valid_slots = indices[indices >= 0].unique().long()
        kv_flat[valid_slots] = (
            torch.randn((valid_slots.numel(), LATENT_DIM), generator=gen, device=DEVICE) * 0.25
        ).to(torch.bfloat16)

        query = (
            torch.randn((len(query_positions), num_heads, LATENT_DIM), generator=gen, device=DEVICE)
            * 0.25
        ).to(torch.bfloat16)
        sinks = torch.randn((num_heads,), generator=gen, device=DEVICE, dtype=torch.float32) * 0.5
        bmm1_scale = 1.0 / math.sqrt(QK_NOPE_DIM + QK_ROPE_DIM)

        seq_lens = (positions + 1).clamp(max=win).to(torch.int32)
        workspace = torch.zeros(32 * 1024 * 1024, dtype=torch.uint8, device=DEVICE)
        sm_count = torch.cuda.get_device_properties(DEVICE).multi_processor_count
        counter = torch.zeros(
            get_trtllm_gen_multi_ctas_kv_counter_bytes(len(query_positions), num_heads, sm_count),
            dtype=torch.uint8,
            device=DEVICE,
        )

        fi_out = trtllm_batch_decode_with_kv_cache_mla(
            query=query.unsqueeze(1),
            kv_cache=kv_cache_4d,
            workspace_buffer=workspace,
            qk_nope_head_dim=QK_NOPE_DIM,
            kv_lora_rank=KV_LORA_RANK,
            qk_rope_head_dim=QK_ROPE_DIM,
            block_tables=indices.unsqueeze(1),
            seq_lens=seq_lens,
            max_seq_len=win,
            sparse_mla_top_k=win,
            bmm1_scale=bmm1_scale,
            bmm2_scale=1.0,
            sinks=sinks,
            backend="trtllm-gen",
            multi_ctas_kv_counter_buffer=counter,
        ).squeeze(1)

        # Exact FP32 causal SWA absorbed MLA reference with learnable sinks.
        ref_out = torch.empty_like(fi_out)
        with true_fp32_matmul():
            for t in range(len(query_positions)):
                row_idx = indices[t]
                valid_mask = row_idx >= 0
                slots_t = row_idx[valid_mask].long()
                k_t = kv_flat[slots_t].float()  # [K, 576]
                v_t = k_t[:, :KV_LORA_RANK]  # [K, 512]
                q_t = query[t].float()  # [H, 576]
                logits = (q_t @ k_t.t()) * bmm1_scale  # [H, K]
                logits_with_sink = torch.cat([logits, sinks[:, None]], dim=-1)
                probs = torch.softmax(logits_with_sink, dim=-1)[:, :-1]
                ref_out[t] = (probs @ v_t).to(torch.bfloat16)

        assert not torch.isnan(fi_out).any(), "FlashInfer read an unmapped NaN slot"
        max_abs = float((fi_out.float() - ref_out.float()).abs().max())
        assert max_abs < 5e-3, f"FlashInfer SWA MLA max_abs_err={max_abs:.6f} exceeded 5e-3"
    finally:
        mgr.shutdown()
