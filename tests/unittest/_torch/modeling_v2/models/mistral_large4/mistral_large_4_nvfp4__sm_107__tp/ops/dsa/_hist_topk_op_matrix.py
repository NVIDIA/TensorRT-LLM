# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU certification matrix for ML4 SM107 ISS `hist_topk` (exact global top-2048 over MNNVL).

Not a pytest module; the collected entry point is `test_modeling_v2_hist_topk_op_matrix.py`.
Only torch and the standard library are imported at module scope.
"""

from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import time
import zlib
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List

import torch
import torch.distributed as dist

_WORKER_FLAG = "--rank-worker"
DEADLINE_S = 1200

op: Any = None
canonical_rows: Any = None
shard_size: Any = None
shard_capacity: Any = None
validating: Any = None
WORKSPACE: Any = None
RANK = 0
WORLD = 1

_SPECIAL_BITS = (
    0x7F800000,
    -0x00800000,
    0x00000000,
    -0x80000000,
    0x7FC00000,
    -0x00400000,
    0x7FFFFFFF,
)


def _full_logits(spec: dict, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    rows, kv_len, pattern = spec["rows"], spec["kv_len"], spec["pattern"]
    if pattern == "ties":
        logits = torch.randint(0, 64, (rows, kv_len), generator=gen).float()
    elif pattern == "equal":
        logits = torch.ones(rows, kv_len)
    elif pattern == "saturated":
        logits = 1.0 + torch.rand(rows, kv_len, generator=gen) * 2.0**-10
    else:
        logits = torch.randn(rows, kv_len, generator=gen)
    if pattern == "special":
        values = torch.tensor(_SPECIAL_BITS, dtype=torch.int64).to(torch.int32).view(torch.float32)
        for value in values:
            index = torch.randint(0, kv_len, (rows, 64), generator=gen)
            logits.scatter_(1, index, value.expand(rows, 64).contiguous())
    return logits.cuda()


def _shard(full: torch.Tensor, kv_len: int, rank: int, width: int) -> torch.Tensor:
    size = shard_size(kv_len, WORLD)
    n = min(max(kv_len - rank * size, 0), size)
    shard = torch.full((full.shape[0], width), float("nan"), device="cuda")
    shard[:, :n] = full[:, rank * size : rank * size + n]
    return shard


def _assert_same_on_every_rank(t: torch.Tensor, where: str) -> None:
    lo, hi = t.clone(), t.clone()
    dist.all_reduce(lo, op=dist.ReduceOp.MIN)
    dist.all_reduce(hi, op=dist.ReduceOp.MAX)
    assert torch.equal(lo, hi), f"{where}: ranks produced different outputs"


def _mine() -> List[int]:
    return [i for i, c in enumerate(op.CELLS) if c.spec["group_size"] == WORLD]


def check_certified_cells() -> None:
    mine = _mine()
    assert mine, f"no cells for group_size={WORLD}"
    for idx in mine:
        cell = op.CELLS[idx]
        spec = cell.spec
        seed = zlib.crc32(cell.why.encode()) % 2**31
        kv_len, rows, next_n = spec["kv_len"], spec["rows"], spec["next_n"]
        width = shard_capacity(kv_len, WORLD)
        full = _full_logits(spec, seed)
        shards = [_shard(full, kv_len, r, width) for r in range(WORLD)]
        kv_lens = torch.tensor([kv_len], dtype=torch.int32, device="cuda")
        out = torch.full((rows, 2048), -7, dtype=torch.int32, device="cuda")
        with validating(op):
            got = op(
                shards[RANK], kv_lens, out, WORKSPACE.comm_buffer, WORKSPACE.state, next_n, WORLD
            )
        torch.cuda.synchronize()
        assert got is out
        assert int(WORKSPACE.state[2].item()) == 0, f"{cell.why}: peer wait timed out"
        _assert_same_on_every_rank(out, cell.why)
        expected = op.reference(
            shards, kv_lens, out, WORKSPACE.comm_buffer, WORKSPACE.state, next_n, WORLD
        )
        assert torch.equal(canonical_rows(out), expected), f"{cell.why}: exact top-2048 mismatch"


def check_cuda_graph_replay_and_buffer_rotation() -> None:
    rows, next_n = 4, 4
    max_len = min(WORLD * 98304, 1_048_584)
    width = shard_capacity(max_len, WORLD)
    shard_buf = torch.empty((rows, width), dtype=torch.float32, device="cuda")
    kv_lens = torch.tensor([262_144], dtype=torch.int32, device="cuda")
    out = torch.empty((rows, 2048), dtype=torch.int32, device="cuda")

    full = _full_logits(dict(rows=rows, kv_len=262_144, pattern="randn"), seed=901)
    shard_buf.copy_(_shard(full, 262_144, RANK, width))
    op(shard_buf, kv_lens, out, WORKSPACE.comm_buffer, WORKSPACE.state, next_n, WORLD)
    torch.cuda.synchronize()
    dist.barrier()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, capture_error_mode="thread_local"):
        op(shard_buf, kv_lens, out, WORKSPACE.comm_buffer, WORKSPACE.state, next_n, WORLD)

    for rnd, kv_len in enumerate((1500, 2051, 131_073, max_len)):
        full = _full_logits(dict(rows=rows, kv_len=kv_len, pattern="randn"), seed=1000 + rnd)
        shards = [_shard(full, kv_len, r, width) for r in range(WORLD)]
        shard_buf.copy_(shards[RANK])
        kv_lens.fill_(kv_len)
        out.fill_(-9)
        torch.cuda.synchronize()
        dist.barrier()
        graph.replay()
        torch.cuda.synchronize()
        assert int(WORKSPACE.state[2].item()) == 0
        _assert_same_on_every_rank(out, f"graph replay len={kv_len}")
        expected = op.reference(
            shards, kv_lens, out, WORKSPACE.comm_buffer, WORKSPACE.state, next_n, WORLD
        )
        assert torch.equal(canonical_rows(out), expected), f"graph replay mismatch len={kv_len}"


def check_tp4_iss() -> None:
    """Exercise the real group vote, MQA producer and selector using the existing four ranks."""
    if WORLD != 4:
        return
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__tp.ops.dsa._hist_topk import (  # noqa: E501
        load_dsa_native_ops,
    )
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__tp.ops.dsa._tp4_iss import (  # noqa: E501
        build_tp4_iss,
    )
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__tp.ops.dsa.tp4_iss import (  # noqa: E501
        MAX_LENGTH,
        row_epochs,
        tp4_iss_prepare,
        tp4_iss_select,
    )
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.cute_dsl_fp8_paged_mqa_logits import (  # noqa: E501
        cute_dsl_fp8_paged_mqa_logits,
    )
    from tensorrt_llm.mapping import Mapping

    mapping = Mapping(world_size=4, rank=RANK, gpus_per_node=4, tp_size=4)
    mc = WORKSPACE.handle.get_mc_buffer((1,), torch.int32, 0)
    args = dict(mapping=mapping, multicast_available=bool(mc.data_ptr()), comm=dist.group.WORLD)
    veto = args | {"multicast_available": bool(mc.data_ptr()) and RANK != 1}
    assert build_tp4_iss(**veto) is None
    ws = build_tp4_iss(**args)
    assert ws is not None
    assert ws.buffer.data_ptr() != WORKSPACE.comm_buffer.data_ptr()
    native = load_dsa_native_ops()
    fake = torch.empty(1, device="meta", dtype=torch.int32)
    assert native.ml4_tp4_iss_capacity(fake, RANK) == 0
    fake_pages = fake.view(1, 1)
    assert native.ml4_tp4_iss_prepare(fake, fake_pages, fake, fake_pages, RANK, 1, 32) is None
    assert (
        native.ml4_tp4_iss_select(fake_pages.float(), fake, fake, fake, fake, fake, RANK, 1) is None
    )
    for cell in tp4_iss_select.CELLS:
        page_size = cell.spec["page_size"]
        n = cell.spec["next_n"]
        live = cell.spec["lengths"]
        batch, rows = len(live), len(live) * n
        before_warmup = row_epochs(ws.state).clone()
        ws.converge_warmup(page_size)
        # Warmup executes one L = bypass + 1 exchange on C=8 (row 0) and one on C=4 (rows 0..8).
        expected_warmup = before_warmup.clone()
        expected_warmup[0] += 2
        expected_warmup[1:9] += 1
        assert int(ws.state[0].item()) == 0
        assert torch.equal(row_epochs(ws.state), expected_warmup)
        _assert_same_on_every_rank(row_epochs(ws.state), f"warmup {cell.why}")
        # Unit FP8 codes, a single active head, and exact integer scales give an
        # independent score of 128 * scale for every key. A strided table exercises
        # row addressing independently from the compact table passed to MQA.
        width = -(-MAX_LENGTH // page_size)
        pool = torch.full((width, page_size, 1, 132), 0x38, dtype=torch.uint8, device="cuda")
        scales = pool.view(width, -1)[:, page_size * 128 :].view(torch.float32)
        scales.copy_(torch.arange(width * page_size, device="cuda").view_as(scales) + 1)
        ids = torch.arange(batch * (width + 7), device="cuda").view(batch, -1)
        pages = ((ids * 17 + 13) % width).int()[:, :width]
        lengths = torch.ones(batch, dtype=torch.int32, device="cuda")
        q = torch.ones((batch, n, 32, 128), device="cuda").to(torch.float8_e4m3fn)
        weights = torch.zeros((rows, 32), device="cuda")
        weights[:, 0] = 1
        out = torch.empty((rows, 2048), dtype=torch.int32, device="cuda")

        def run() -> None:
            meta = ws.prepare(lengths, pages, n, page_size)
            logits = cute_dsl_fp8_paged_mqa_logits(
                q,
                pool,
                weights,
                meta["shard_ctx"],
                meta["shard_block_table"],
                meta["schedule"],
                meta["capacity"],
            )
            tp4_iss_select(
                logits, lengths, out, ws.buffer, ws.state, ws.local_bnd, RANK, n, ws.bypass
            )

        run()
        torch.cuda.synchronize()
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, capture_error_mode="thread_local"):
            run()
        for turn, values in enumerate((live, (1,) * batch, live[::-1], live)):
            lengths.copy_(torch.tensor(values, dtype=torch.int32))
            pages.add_(1).remainder_(width)
            if turn == 2:
                # Multiple 65,535+ bins per shard and exact ties across all four ranks.
                scales.remainder_(2)
            if turn == 3:
                scales.fill_(1)
            before = row_epochs(ws.state).clone()
            out.fill_(-7)
            graph.replay()
            torch.cuda.synchronize()
            assert int(ws.state[0].item()) == 0
            _assert_same_on_every_rank(out, cell.why)
            lengths_exp = lengths.long().repeat_interleave(n)
            subs = torch.arange(n, dtype=torch.long, device="cuda").repeat(batch)
            row_wins = lengths_exp - n + subs + 1
            increment = ((row_wins > 2048) & (lengths_exp > ws.bypass)).long()
            before[:rows].add_(increment)
            assert torch.equal(before, row_epochs(ws.state))
            table = ws.pages[: batch * (262400 // page_size)].view(batch, -1)
            ctx, ref_pages = tp4_iss_prepare.reference(
                lengths, pages, ws.contexts[:batch], table, RANK, n, page_size, ws.bypass
            )
            assert torch.equal(ws.contexts[:batch], ctx)
            assert torch.equal(table, ref_pages)
            for b, length in enumerate(values):
                full = scales[pages[b, : -(-length // page_size)].long()].flatten() * 128
                actual = out[b * n : (b + 1) * n]
                expected = tp4_iss_select.reference(
                    full.expand(n, -1),
                    lengths[b : b + 1],
                    actual,
                    ws.buffer,
                    ws.state,
                    ws.local_bnd,
                    RANK,
                    n,
                    ws.bypass,
                )
                assert torch.equal(canonical_rows(actual), expected), (cell.why, turn, b)
                for i in range(n):
                    if length - n + i + 1 <= 2048:
                        assert torch.equal(actual[i], expected[i])

    # Deliberately poison the lookahead and unused columns. The last three keys
    # of every earlier shard win even for the first verification row.
    # Also include L=65536 special (no hasTail) before L=MAX_LENGTH special (hasTail=True)
    # to separate NaN/special-bit handling from 1M+8 tail handling cleanly.
    for length, pattern in (
        (65_536, "special"),
        (MAX_LENGTH, "special"),
        (MAX_LENGTH, "saturated"),
        (MAX_LENGTH, "ties"),
        (MAX_LENGTH, "equal"),
    ):
        full = _full_logits(dict(rows=4, kv_len=length, pattern=pattern), seed=8321)
        width = shard_size(length, 4)
        for r in range(1, 4):
            full[:, r * width - 3 : r * width] = torch.inf
        shard = _shard(full, length, RANK, width + 128)
        lengths = torch.tensor([length], dtype=torch.int32, device="cuda")
        out = torch.empty((4, 2048), dtype=torch.int32, device="cuda")
        tp4_iss_select(shard, lengths, out, ws.buffer, ws.state, ws.local_bnd, RANK, 4, ws.bypass)
        assert int(ws.state[0].item()) == 0
        _assert_same_on_every_rank(out, f"{pattern}@{length}")
        expected = tp4_iss_select.reference(
            full, lengths, out, ws.buffer, ws.state, ws.local_bnd, RANK, 4, ws.bypass
        )
        got_canon = canonical_rows(out)
        if not torch.equal(got_canon, expected):
            if RANK == 0:
                chunk_c8 = width // 8
                for row_i in range(4):
                    if not torch.equal(got_canon[row_i], expected[row_i]):
                        got_set = set(got_canon[row_i].tolist())
                        exp_set = set(expected[row_i].tolist())
                        missing = sorted(exp_set - got_set)[:12]
                        extra = sorted(got_set - exp_set)[:12]
                        bits = full[row_i].view(torch.int32)
                        m_info = [
                            (
                                t,
                                t // width,
                                (t % width) // chunk_c8,
                                (t % width) % chunk_c8,
                                hex(int(bits[t].item()) & 0xFFFFFFFF),
                            )
                            for t in missing
                        ]
                        e_info = [
                            (
                                t,
                                t // width,
                                (t % width) // chunk_c8,
                                (t % width) % chunk_c8,
                                hex(int(bits[t].item()) & 0xFFFFFFFF),
                            )
                            for t in extra
                        ]
                        print(
                            f"[diag {pattern}@{length} row={row_i}] "
                            f"n_miss={len(exp_set - got_set)} n_extra={len(got_set - exp_set)} "
                            f"missing={m_info} extra={e_info}",
                            flush=True,
                        )
            raise AssertionError(f"{pattern}@{length}")

    # Exercise C=4 streaming path (rows >= 9, L > 524,800) with adversarial patterns.
    for pattern in ("randn", "saturated", "ties"):
        length = 600_000
        full = _full_logits(dict(rows=12, kv_len=length, pattern=pattern), seed=9421)
        width = shard_size(length, 4)
        shard = _shard(full, length, RANK, width + 128)
        lengths = torch.full((3,), length, dtype=torch.int32, device="cuda")
        out = torch.empty((12, 2048), dtype=torch.int32, device="cuda")
        tp4_iss_select(shard, lengths, out, ws.buffer, ws.state, ws.local_bnd, RANK, 4, ws.bypass)
        assert int(ws.state[0].item()) == 0
        _assert_same_on_every_rank(out, f"streaming-C4-{pattern}")
        expected = tp4_iss_select.reference(
            full, lengths, out, ws.buffer, ws.state, ws.local_bnd, RANK, 4, ws.bypass
        )
        assert torch.equal(canonical_rows(out), expected), f"streaming-C4-{pattern}"

    # Exercise runtime-tunable bypass > 32768 (local cluster radix up to 131,072).
    for local_len in (65_536, 98_304, 131_072):
        full = _full_logits(dict(rows=12, kv_len=local_len, pattern="randn"), seed=7100 + local_len)
        lengths = torch.full((3,), local_len, dtype=torch.int32, device="cuda")
        out = torch.empty((12, 2048), dtype=torch.int32, device="cuda")
        before = row_epochs(ws.state).clone()
        tp4_iss_select(full, lengths, out, ws.buffer, ws.state, ws.local_bnd, RANK, 4, 131_072)
        assert int(ws.state[0].item()) == 0
        assert torch.equal(row_epochs(ws.state), before)
        _assert_same_on_every_rank(out, f"local-bypass-{local_len}")
        expected = tp4_iss_select.reference(
            full, lengths, out, ws.buffer, ws.state, ws.local_bnd, RANK, 4, 131_072
        )
        assert torch.equal(canonical_rows(out), expected), f"local-bypass-{local_len}"

    _check_tp4_verify_replay(ws, 1)
    _check_tp4_verify_replay(ws, 4)
    _check_tp4_ring_rotation(ws, tp4_iss_select)
    _check_tp4_side_stream_and_persistent_wave(ws, tp4_iss_select)


def _check_tp4_verify_replay(ws: Any, n: int) -> None:
    """Replay old graphs after changing buckets and growing the shared MQA arena."""
    from tensorrt_llm._torch.memory_buffer_utils import get_memory_buffers
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__tp import (  # noqa: E501
        modeling,
    )
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.indexer_topk_decode import (  # noqa: E501
        indexer_topk_decode,
    )
    from tensorrt_llm.deep_gemm import get_paged_mqa_logits_metadata

    page, limit = 32, 1_048_584
    # Each tuple holds the graph bucket and live lengths. Include both sides of
    # the eight-row target boundary and change the shard alignment on replay.
    buckets: tuple[int, ...]
    cases: tuple[tuple[int, tuple[int, ...]], ...]
    if n == 1:
        buckets = (8, 9)
        cases = (
            (8, (32767, 32768, 32769, 2048, 2049, 65535, 65536, 65537)),
            (9, (32769, 32767, 32768, 2049, 2048, 65537, 65536, 65535, 1)),
            (8, (65536, 65537, 65535, 32769, 32768, 32767, 2049, 2048)),
        )
    else:
        buckets = (2, 3, 16, 20)
        # A mixed 64-row workload and a full-context outlier both fit in
        # the disjoint page pool needed by the three half-million requests.
        mixed = (2048, 2051, 32767, 32768, 32769, 65535, 65536, 65537) + (
            98304,
            112000,
            131072,
            131073,
            196608,
            262144,
            32769,
            131072,
        )
        cases = (
            (2, (32769, 2051)),
            (3, (32767, 32768, 32769)),
            (16, (32769,) + (2051,) * 12),
            (20, (32769,) + (2051,) * 19),
            (2, (32768, 2051)),
            (16, (33280,) + (2051,) * 13),
            (2, (33281, 2051)),
            (3, (524799, 524800, 524801)),
            (16, (32769,) + (2051,) * 14),
            (2, (65536, 2051)),
            (3, (65537, 65536, 65535)),
            (16, mixed),
            (2, (65537, 2051)),
            (16, (1048576,) + (32768,) * 15),
            (2, (32769, 2051)),
        )
    # Use distinct physical pages for every request, including padding.
    num_pages = max(sum(-(-length // page) for length in live) + b - len(live) for b, live in cases)
    pool = torch.full((num_pages, page, 1, 132), 0x38, dtype=torch.uint8, device="cuda")
    scales = pool.view(num_pages, -1)[:, page * 128 :].view(torch.float32)
    pages = torch.zeros((20, 32772), dtype=torch.int32, device="cuda")
    lengths = torch.full((20,), n, dtype=torch.int32, device="cuda")
    q = torch.ones((20, n, 32, 128), device="cuda").to(torch.float8_e4m3fn)
    weights = torch.zeros((80, 32), device="cuda")
    weights[:, 0] = 1
    out = torch.empty((80, 2048), dtype=torch.int32, device="cuda")
    aux = torch.empty((80, 10, 2048), dtype=torch.int32, device="cuda")
    aux_scores = torch.empty_like(aux, dtype=torch.float32)
    core = SimpleNamespace(tp_size=4, _tp4_iss=ws, _tp4_page_size=page)
    # Resolve the original local selector for these shapes only. B20 has 80
    # verification rows and takes the generic fallback at this width.
    verify = tuple(b * n for b in buckets if n == 4 and b * n in modeling._TOPK_VERIFY_ROWS)
    original = modeling.build_decode_topk_selector(
        torch.cuda.current_device(),
        limit,
        2048,
        verify_columns=modeling._TOPK_VERIFY_COLUMNS if verify else None,
        verify_rows=verify,
        use_pdl=False,
    )
    sms = torch.cuda.get_device_properties(pool.device).multi_processor_count
    md = SimpleNamespace(
        tokens_per_block=page,
        max_seq_len=limit,
        indexer_k_cache_block_offsets=pages,
        kv_lens_cuda_runtime=lengths,
        kv_cache_manager=SimpleNamespace(get_indexer_k_cache_buffers=lambda layer: pool),
    )
    assert ws.accepts_layout(md, [0])
    if RANK == 3:
        md.max_seq_len -= 8
    assert not ws.accepts_layout(md, [0])

    def replicated(b: int) -> torch.Tensor:
        schedule = get_paged_mqa_logits_metadata(lengths[:b].view(b, 1), 64, sms)
        return modeling.cute_dsl_fp8_paged_mqa_logits(
            q[:b], pool, weights[: b * n], lengths[:b], pages[:b], schedule, limit
        )

    def run(b: int) -> torch.Tensor:
        step = dict(
            num_seqs=b,
            num_contexts=0,
            skip_gen=False,
            uniform_decode=True,
            tokens_per_block=page,
            max_seq_len=limit,
            sparse_offload_state=None,
            kv_lens_cuda=lengths[:b],
            indexer_k_cache_block_offsets=pages[:b],
        )
        meta = modeling.MistralLarge4TpModelingV2._prepare_iss_step(core, step, b * n, False)
        assert (meta is None) == (b == 20)
        if meta is None:
            logits = replicated(b)
            modeling.dsa_indexer_topk_decode(
                logits, lengths, out, n, aux, aux_scores, selector=original
            )
        else:
            logits = modeling.cute_dsl_fp8_paged_mqa_logits(
                q[:b],
                pool,
                weights[: b * n],
                meta["shard_ctx"],
                meta["shard_block_table"],
                meta["schedule"],
                meta["capacity"],
            )
            modeling.tp4_iss_select(
                logits,
                lengths[:b],
                out[: b * n],
                ws.buffer,
                ws.state,
                ws.local_bnd,
                RANK,
                n,
                ws.bypass,
            )
        return logits

    graphs: dict[int, tuple[torch.cuda.CUDAGraph, int, int]] = {}
    scales.fill_(1)
    for b in buckets:
        run(b)
        torch.cuda.synchronize()
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, capture_error_mode="thread_local"):
            scores = run(b)
        # Keeping the returned view alive here would mask premature arena reclamation.
        graphs[b] = graph, scores.data_ptr(), scores.stride(0)
        del scores

    for turn, (b, live) in enumerate(cases):
        graph, address, stride = graphs[b]
        values = live + (n,) * (b - len(live))
        lengths[:b].copy_(torch.tensor(values, dtype=torch.int32))
        page_ids = torch.arange(num_pages, dtype=torch.int32, device="cuda").roll(turn + 1)
        pages.zero_()
        offset = 0
        for seq, length in enumerate(values):
            count = -(-length // page)
            pages[seq, :count].copy_(page_ids[offset : offset + count])
            offset += count
        length = values[0]
        width = shard_size(length, 4)
        # Interior shard tails win on every row. The final three global keys
        # must appear only as they become causal.
        winners = torch.tensor(
            [end - j for end in (width, 2 * width, 3 * width, length) for j in (3, 2, 1)],
            device="cuda",
        )
        scales.copy_(torch.arange(1, num_pages * page + 1, device="cuda").view_as(scales))
        physical = pages[0, winners // page].long()
        scales[physical, winners % page] = torch.arange(12, device="cuda").float() + 2_000_000
        # Derive the first request's scores independently of both the packed
        # scale view and the device table. Rolling page IDs by one moves each
        # logical key back 32 physical slots. One unit head gives a dot of 128.
        slots = (torch.arange(length, device="cuda") - (turn + 1) * page) % (num_pages * page)
        assert torch.equal(physical * page + winners % page, slots[winners])
        assert slots[winners].unique().numel() == 12
        oracle = (slots + 1).float()
        oracle[winners] = torch.arange(2_000_000, 2_000_012, dtype=torch.float32, device="cuda")
        oracle.mul_(128)
        # The scales are distinct, exactly representable integers. Use the plain
        # FP32 torch.topk oracle without the histogram operator's bit transform.
        from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__tp.ops.dsa.tp4_iss import (  # noqa: E501
            row_epochs,
        )

        before = row_epochs(ws.state).clone()
        full = replicated(b)
        actual = out[: b * n]
        actual.fill_(-7)
        expected = indexer_topk_decode.reference(full, lengths[:b], actual, n)
        expected = canonical_rows(expected)
        modeling.dsa_indexer_topk_decode(
            full, lengths[:b], actual, n, aux, aux_scores, selector=original
        )
        assert torch.equal(canonical_rows(actual), expected), ("replicated", n, turn)
        assert torch.equal(row_epochs(ws.state), before)
        # MQA returns an arena view. Save the first sequence before poisoning
        # the captured view so missing stores cannot inherit valid scores.
        prefix = full[:n, :length].clone()
        del full
        blocks = get_memory_buffers().buffers["cute_dsl_mqa_logits"]
        (storage,) = [
            block.buffer
            for block in blocks
            if block.is_reserved and block.buffer.data_ptr() == address
        ]
        scores = storage.view(torch.float32)[: b * n * stride].view(b * n, stride)
        scores[:, : max(values)].fill_(float("nan"))
        out.fill_(-7)
        graph.replay()
        torch.cuda.synchronize()
        assert int(ws.state[0].item()) == 0
        _assert_same_on_every_rank(actual if b <= 16 else canonical_rows(actual), f"replay {turn}")
        _assert_same_on_every_rank(row_epochs(ws.state), f"TP4 epochs {turn}")
        distributed = b <= 16 and length > ws.bypass
        if b <= 16:
            lens_b = lengths[:b].long().repeat_interleave(n)
            subs_b = torch.arange(n, dtype=torch.long, device="cuda").repeat(b)
            wins_b = lens_b - n + subs_b + 1
            before[: b * n].add_(((wins_b > 2048) & (lens_b > ws.bypass)).long())
        assert torch.equal(row_epochs(ws.state), before)
        assert torch.equal(canonical_rows(actual), expected), (turn, b, live, length)
        for i in range(n):
            visible = length - n + i + 1
            start = RANK * width if distributed else 0
            stop = min(start + width, visible) if distributed else visible
            assert torch.equal(prefix[i, :visible], oracle[:visible]), (turn, RANK, i)
            assert torch.equal(scores[i, : stop - start], prefix[i, start:stop])
            assert torch.equal(torch.isin(winners, actual[i].long()), winners < visible)
        del scores, storage, blocks


def _check_tp4_ring_rotation(ws: Any, select: Callable[..., torch.Tensor]) -> None:
    """Exercise 3-slot Lamport ring rotation and clearPrevious over 200+ back-to-back replays."""
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__tp.ops.dsa.tp4_iss import (  # noqa: E501
        row_epochs,
    )

    # Four distributed steps for every local step. Each shard has 600 equal
    # maxima. The 2048 largest global IDs among those 2400 must win, including
    # 248 from rank zero. Compute the expected IDs directly, without ordered_keys.
    cycle = (32769, 33281, 32768, 65536, 65537)
    repeats = 64
    values = torch.tensor(cycle, dtype=torch.int32, device="cuda")
    templates = torch.zeros((len(cycle), 32768), device="cuda", dtype=torch.float32)
    expected = torch.empty((len(cycle), 2048), dtype=torch.int32, device="cuda")
    for i, length in enumerate(cycle):
        templates[i, i : i + 600] = 1.0
        high = torch.arange(i, i + 600, dtype=torch.int32, device="cuda")
        if length == 32768:
            # Local bypass takes all maxima and the largest 1448 zero-score IDs.
            expected[i, :600] = high
            expected[i, 600:] = torch.arange(length - 1448, length, device="cuda")
        else:
            width = ((length + 511) // 512) * 128
            expected[i] = torch.cat([high + r * width for r in range(4)])[-2048:]

    logits = templates[:1].clone()
    length_buf = values[:1].clone()
    output = torch.empty_like(expected[:1])
    args = (logits, length_buf, output, ws.buffer, ws.state, ws.local_bnd, RANK, 1, ws.bypass)
    select(*args)
    torch.cuda.synchronize()
    dist.barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, capture_error_mode="thread_local"):
        select(*args)

    before = row_epochs(ws.state).clone()
    results = torch.empty((repeats, *expected.shape), dtype=torch.int32, device="cuda")
    # Enqueue the entire sequence without inter-rank barriers or host reads.
    for iteration in range(repeats):
        for i in range(len(cycle)):
            logits[0].copy_(templates[i])
            length_buf.copy_(values[i : i + 1])
            graph.replay()
            results[iteration, i].copy_(output[0])
    torch.cuda.synchronize()
    assert int(ws.state[0].item()) == 0
    _assert_same_on_every_rank(results, "TP4 changed-input replay")
    deltas = int((values > ws.bypass).sum().item()) * repeats
    after = row_epochs(ws.state)
    assert int(after[0].item()) == int(before[0].item()) + deltas
    assert torch.equal(after[1:], before[1:])
    assert torch.equal(results.sort(dim=-1).values, expected.expand_as(results))


def _check_tp4_side_stream_and_persistent_wave(
    ws: Any, select: Callable[..., torch.Tensor]
) -> None:
    """Exercise 64-row persistent C=4 cluster wave + concurrent _latent_stream capture (F5)."""
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__tp import (  # noqa: E501
        modeling,
    )
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__tp.ops.dsa.tp4_iss import (  # noqa: E501
        row_epochs,
    )

    rows, length = 64, 32769
    width = ((length + 511) // 512) * 128
    # Every rank has 600 equal maxima at [0, 600); global winners are the 2048 largest IDs.
    logits = torch.zeros((rows, width), device="cuda", dtype=torch.float32)
    logits[:, :600] = 1.0
    lengths = torch.full((16,), length, dtype=torch.int32, device="cuda")
    output = torch.empty((rows, 2048), dtype=torch.int32, device="cuda")
    high = torch.arange(600, dtype=torch.int32, device="cuda")
    expected_row = torch.cat([high + r * width for r in range(4)])[-2048:]
    expected = expected_row.unsqueeze(0).expand(rows, -1)

    # Mirror DecodeTarget._attention's _run_parallel_in_capture fork/join onto a side stream.
    side = torch.cuda.Stream()
    fork_ev = torch.cuda.Event()
    join_ev = torch.cuda.Event()
    a = torch.ones((rows, 256), dtype=torch.bfloat16, device="cuda")
    b = torch.ones((256, 256), dtype=torch.bfloat16, device="cuda")
    side_out = torch.empty((rows, 256), dtype=torch.bfloat16, device="cuda")

    def do_side() -> None:
        torch.mm(a, b, out=side_out)
        side_out.add_(1.0)

    def step() -> None:
        def do_select() -> None:
            select(logits, lengths, output, ws.buffer, ws.state, ws.local_bnd, RANK, 4, ws.bypass)

        modeling._run_parallel_in_capture(do_select, do_side, fork_ev, join_ev, side)

    # Eagerly warm up side_stream cuBLAS handle before capture (eager _run_parallel_in_capture
    # executes do_side on the default stream).
    with torch.cuda.stream(side):
        do_side()
    side.synchronize()

    # Warm up and verify back-to-back persistent multi-wave replays across all 3 Lamport slots.
    step()
    torch.cuda.synchronize()
    assert int(ws.state[0].item()) == 0
    _assert_same_on_every_rank(output, "persistent-wave side-stream warmup")
    dist.barrier()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, capture_error_mode="thread_local"):
        step()

    before = row_epochs(ws.state).clone()
    for replay_idx in range(6):
        output.fill_(-7)
        side_out.zero_()
        graph.replay()
        torch.cuda.synchronize()
        assert int(ws.state[0].item()) == 0
        _assert_same_on_every_rank(output, f"persistent-wave + side-stream replay {replay_idx}")
        _assert_same_on_every_rank(row_epochs(ws.state), f"persistent-wave epochs {replay_idx}")
        assert torch.equal(row_epochs(ws.state), before + (replay_idx + 1))
        assert torch.equal(output.sort(dim=-1).values, expected)
        assert torch.equal(side_out, torch.full_like(side_out, 257.0))


CHECKS = (
    check_certified_cells,
    check_cuda_graph_replay_and_buffer_rotation,
    check_tp4_iss,
)


def _run_one_rank() -> int:
    global op, canonical_rows, shard_size, shard_capacity, validating, WORKSPACE, RANK, WORLD
    rank = int(os.environ.get("RANK", os.environ.get("SLURM_PROCID", "0")))
    world = int(os.environ.get("WORLD_SIZE", os.environ.get("SLURM_NTASKS", "1")))
    local_rank = int(os.environ.get("LOCAL_RANK", os.environ.get("SLURM_LOCALID", str(rank))))
    local_world = int(
        os.environ.get("LOCAL_WORLD_SIZE", os.environ.get("SLURM_NTASKS_PER_NODE", str(world)))
    )
    torch.cuda.set_device(local_rank)
    dist.init_process_group(
        "cpu:gloo,cuda:nccl",
        init_method="env://",
        rank=rank,
        world_size=world,
        device_id=torch.device("cuda", local_rank),
    )

    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__tp.ops.dsa import (  # noqa: E501
        _hist_topk,
    )
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__tp.ops.dsa import (  # noqa: E501
        hist_topk as entry,
    )
    from tensorrt_llm.mapping import Mapping

    sys.path.insert(0, str(Path(__file__).resolve().parents[5]))
    from _validating import validating as _validating_cm

    op = entry.hist_topk
    canonical_rows = entry.canonical_rows
    shard_size = _hist_topk.shard_size
    shard_capacity = _hist_topk.shard_capacity
    validating = _validating_cm
    RANK, WORLD = rank, world
    assert 2 <= WORLD <= _hist_topk.MAX_RANKS, f"unsupported world size {WORLD}"
    mapping = Mapping(world_size=world, rank=rank, gpus_per_node=local_world, tp_size=world)
    WORKSPACE = _hist_topk.create_hist_topk_workspace(mapping, comm=dist.group.WORLD)

    for check in CHECKS:
        try:
            check()
            dist.barrier()
        except BaseException:
            import traceback

            print(f"[rank {RANK}] FAILED {check.__name__}", flush=True)
            traceback.print_exc()
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(13)
    torch.cuda.synchronize()
    os._exit(0)


def _spawn_ranks() -> None:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    assert visible, "set CUDA_VISIBLE_DEVICES to the devices this run owns"
    world_size = len([d for d in visible.split(",") if d.strip()])
    assert world_size >= 2, f"need at least 2 GPUs, found {world_size}"
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = dict(
        os.environ,
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        WORLD_SIZE=str(world_size),
        LOCAL_WORLD_SIZE=str(world_size),
        TLLM_DISABLE_MPI="1",
    )
    env = {k: v for k, v in env.items() if not k.startswith(("PMIX_", "PMI_", "OMPI_", "SLURM_"))}
    children = [
        subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), _WORKER_FLAG],
            env=dict(env, RANK=str(r), LOCAL_RANK=str(r)),
            start_new_session=True,
        )
        for r in range(world_size)
    ]

    def _kill_all() -> None:
        for p in children:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        for p in children:
            p.wait()

    deadline = time.monotonic() + DEADLINE_S
    live = set(range(world_size))
    failure = None
    while live and failure is None:
        if time.monotonic() > deadline:
            failure = f"did not finish in {DEADLINE_S}s (wedged)"
            break
        for r in sorted(live):
            code = children[r].poll()
            if code is None:
                continue
            live.discard(r)
            if code != 0:
                failure = f"rank {r} exited {code}"
                break
        time.sleep(0.5)
    if failure is not None:
        _kill_all()
        raise AssertionError(f"the {world_size}-rank run failed: {failure}")


if __name__ == "__main__":
    if _WORKER_FLAG in sys.argv:
        sys.exit(_run_one_rank())
    _spawn_ranks()
    print("OK")
