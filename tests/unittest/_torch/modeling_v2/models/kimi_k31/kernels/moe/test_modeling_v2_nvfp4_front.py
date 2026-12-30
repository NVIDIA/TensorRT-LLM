# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Test expert order and local runner tables for the SM103 MoE front."""

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="requires SM103",
)


def test_top16_paired_survivors():
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass import Int32

    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.moe import moe_front as front

    @cute.kernel
    def select(keys: cute.Tensor, out: cute.Tensor, paired: cutlass.Constexpr):
        tid, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        e = tid * 4
        work = cutlass.Array(Int32, 896, space=cutlass.AddressSpace.smem, alignment=16)
        hi = cutlass.Array(Int32, 64, space=cutlass.AddressSpace.smem, alignment=16)
        lo = cutlass.Array(Int32, 64, space=cutlass.AddressSpace.smem, alignment=16)
        meta = cutlass.Array(Int32, 48, space=cutlass.AddressSpace.smem, alignment=16)
        eq = cutlass.Array(Int32, 112, space=cutlass.AddressSpace.smem, alignment=16)
        for j in cutlass.range_constexpr(4):
            work.store(Int32(0), idx=e + j)
        if tid < 64:
            hi.store(Int32(-1), idx=tid)
            lo.store(Int32(-1), idx=tid)
        cute.arch.barrier()
        value = front._top16_thresh_7w(
            keys[row, e],
            keys[row, e + 1],
            keys[row, e + 2],
            keys[row, e + 3],
            e,
            work,
            hi,
            lo,
            meta,
            eq,
            tid // 32,
            tid % 32,
            paired,
        )
        if tid < 16:
            out[row, tid] = value

    @cute.jit
    def launch(
        keys: cute.Tensor, out: cute.Tensor, paired: cutlass.Constexpr, stream: cuda.CUstream
    ):
        select(keys, out, paired).launch(
            grid=(keys.shape[0], 1, 1), block=(224, 1, 1), stream=stream
        )

    # Four warps each have fourth maximum zero, fixing the cutoff at zero.
    # Ties across the two halves must pick the lowest IDs, even with stale padding.
    counts = (15, 16, 32, 33, 47, 63, 64, 65)
    keys = torch.full((len(counts), 896), -2, dtype=torch.int32)
    for row, n in enumerate(counts):
        warps = keys[row].view(7, 32, 4)
        warps[:4, :3, 0] = 1
        warps[:4, 3, 0] = 0
        warps[4:].view(-1)[: n - 12] = 1
    rng = torch.Generator().manual_seed(71)
    random_keys = torch.randint(-9, 10, (64, 896), generator=rng, dtype=torch.int32)
    keys = torch.cat((keys, keys - 777, random_keys)).cuda()
    expected = keys.argsort(dim=1, descending=True, stable=True)[:, :16].int()
    for paired in (False, True):
        out = torch.full_like(expected, -1)
        launch(
            cute.runtime.from_dlpack(keys),
            cute.runtime.from_dlpack(out),
            paired,
            cuda.CUstream(torch.cuda.current_stream().cuda_stream),
        )
        torch.testing.assert_close(out, expected, rtol=0, atol=0)


def test_eight_row_runner_permutation():
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass import Int32
    from cutlass.experimental import primitives as prims

    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.moe import moe_front as front

    @cute.kernel
    def permute(
        ids: cutlass.Array,
        offset: Int32,
        flags: cutlass.Array,
        e2p: cutlass.Array,
        p2t: cutlass.Array,
        total: cutlass.Array,
        owner: cutlass.Array,
        limit: cutlass.Array,
        count: cutlass.Array,
    ):
        tid, _, _ = cute.arch.thread_idx()
        masks = cutlass.Array(Int32, 512, space=cutlass.AddressSpace.smem, alignment=16)
        active = cutlass.Array(Int32, 32, space=cutlass.AddressSpace.smem, alignment=16)
        rows = cutlass.Array(Int32, 128, space=cutlass.AddressSpace.smem, alignment=16)
        ready = cutlass.Array(cutlass.Int64, 1, space=cutlass.AddressSpace.smem, alignment=8)
        for j in cutlass.range_constexpr(4):
            masks.store(Int32(0), idx=tid + 128 * j)
        if tid < 32:
            active.store(Int32(0), idx=tid)
        rows.store(ids.load(idx=tid), idx=tid)
        if tid == 0:
            prims.mbarrier_init(ready, 1)
        cute.arch.barrier()
        if tid == 0:
            prims.mbarrier_arrive(ready)
        front._sort_eight_tokens(
            tid, flags, masks, active, e2p, p2t, total, owner, limit, count, offset, rows, ready
        )

    @cute.jit
    def launch(
        ids: cute.Tensor,
        offset: Int32,
        flags: cute.Tensor,
        e2p: cute.Tensor,
        p2t: cute.Tensor,
        total: cute.Tensor,
        owner: cute.Tensor,
        limit: cute.Tensor,
        count: cute.Tensor,
        stream: cuda.CUstream,
    ):
        permute(ids, offset, flags, e2p, p2t, total, owner, limit, count).launch(
            grid=(1, 1, 1), block=(128, 1, 1), stream=stream
        )

    ids = torch.arange(128, dtype=torch.int32).view(8, 16) * 7
    ids[:, :4] = torch.tensor([31, 32, 447, 895])
    for data, offset in ((ids, 0), (ids, 448), (torch.arange(128).int().view(8, 16), 448)):
        outputs = [
            torch.full((n,), -2, dtype=torch.int32, device="cuda")
            for n in (2, 128, 1024, 1, 128, 128, 1)
        ]
        launch(
            cute.runtime.from_dlpack(data.flatten().cuda()),
            offset,
            *(cute.runtime.from_dlpack(v) for v in outputs),
            cuda.CUstream(torch.cuda.current_stream().cuda_stream),
        )
        flags, e2p, p2t, total, owner, limit, count = [v.tolist() for v in outputs]
        local = [v - offset for v in data.flatten().tolist()]
        experts = sorted({v for v in local if 0 <= v < 448})
        assert count == [len(experts)] and total == [8 * len(experts)] and flags[1] == 0
        assert owner[: len(experts)] == experts
        expected = [-1] * 128
        for tile, expert in enumerate(experts):
            slots = [i for i, v in enumerate(local) if v == expert]
            assert limit[tile] == 8 * tile + len(slots)
            for j, i in enumerate(slots):
                expected[i] = 8 * tile + j
                assert p2t[8 * tile + j] == i // 16
        assert e2p == expected


def test_tp8_verify_quantization() -> None:
    """Compare the seven quantization warps with the full CTA on the same latent row."""
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass import Int32

    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.moe import moe_front as front

    @cute.kernel
    def quantize(
        slots: cutlass.Array, words: cutlass.Array, scales: cutlass.Array, factor: cutlass.Array
    ):
        tid, _, _ = cute.arch.thread_idx()
        front._quant_token(tid, slots, Int32(0), words, scales, factor, Int32(0), 56, 336, True)
        if tid >= 224:
            front._quant_tp8_token(
                tid - 224, slots, Int32(8 * 336), words, scales, factor, Int32(1), 56, 336
            )

    @cute.jit
    def launch(
        slots: cute.Tensor,
        words: cute.Tensor,
        scales: cute.Tensor,
        factor: cute.Tensor,
        stream: cuda.CUstream,
    ):
        quantize(slots, words, scales, factor).launch(
            grid=(1, 1, 1), block=(448, 1, 1), stream=stream
        )

    # Each rank publishes 56 latent vectors and 112 router logits per token.
    row = torch.arange(8 * 336 * 2, dtype=torch.float32).remainder(509).sub_(254)
    slots = row.bfloat16().view(torch.int32).repeat(2).cuda()
    words = torch.zeros((2, 448), dtype=torch.int32, device="cuda")
    scales = torch.zeros((2, 224), dtype=torch.uint8, device="cuda")
    factor = torch.ones(1, device="cuda").view(torch.int32)
    launch(
        *(cute.runtime.from_dlpack(t.flatten()) for t in (slots, words, scales, factor)),
        cuda.CUstream(torch.cuda.current_stream().cuda_stream),
    )
    assert torch.equal(words[0], words[1])
    assert torch.equal(scales[0], scales[1])
    published = slots.view(2, 8, 336)
    assert torch.all(published[:, :, :224] == front.EMPTY_WORD)
    assert torch.all(published[:, :, 224:] != front.EMPTY_WORD)


def test_tp8_verify_tile_bounds() -> None:
    """Check tile owners and exclusive limits at expert counts below, at, and above 16."""
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass import Int32

    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.moe import moe_front as front

    @cute.kernel
    def permute(
        ids: cutlass.Array,
        e2p: cutlass.Array,
        p2t: cutlass.Array,
        total: cutlass.Array,
        owner: cutlass.Array,
        limit: cutlass.Array,
        count: cutlass.Array,
    ):
        tid, _, _ = cute.arch.thread_idx()
        masks = cutlass.Array(Int32, 896, space=cutlass.AddressSpace.smem, alignment=16)
        tiles = cutlass.Array(Int32, 896, space=cutlass.AddressSpace.smem, alignment=16)
        active = cutlass.Array(Int32, 32, space=cutlass.AddressSpace.smem, alignment=16)
        base = cutlass.Array(Int32, 16, space=cutlass.AddressSpace.smem, alignment=16)
        ready = cutlass.Array(cutlass.Int64, 1, space=cutlass.AddressSpace.smem, alignment=8)
        for i in cutlass.range_constexpr(4):
            masks.store(Int32(0), idx=tid + 224 * i)
        if tid < 32:
            active.store(Int32(0), idx=tid)
        cute.arch.barrier()
        front._runner_sort(
            tid,
            total,
            ids,
            masks,
            tiles,
            active,
            base,
            e2p,
            p2t,
            total,
            owner,
            limit,
            count,
            Int32(30),
            Int32(30),
            Int32(0),
            Int32(896),
            Int32(4),
            cutlass.Boolean(False),
            ids,
            ready,
            ids,
            Int32(0),
            False,
            False,
            True,
        )

    @cute.jit
    def launch(
        ids: cute.Tensor,
        e2p: cute.Tensor,
        p2t: cute.Tensor,
        total: cute.Tensor,
        owner: cute.Tensor,
        limit: cute.Tensor,
        count: cute.Tensor,
        stream: cuda.CUstream,
    ):
        permute(ids, e2p, p2t, total, owner, limit, count).launch(
            grid=(1, 1, 1), block=(224, 1, 1), stream=stream
        )

    data = torch.arange(30 * 16, dtype=torch.int32).reshape(30, 16)
    for column, rows in enumerate((15, 16, 17, 30)):
        data[:rows, column] = 895 - column
    inputs = data.flatten().cuda()
    outputs = [
        torch.full((n,), -1, dtype=torch.int32, device="cuda")
        for n in (480, 480 * 16, 1, 480, 480, 1)
    ]
    launch(
        cute.runtime.from_dlpack(inputs),
        *(cute.runtime.from_dlpack(v) for v in outputs),
        cuda.CUstream(torch.cuda.current_stream().cuda_stream),
    )
    e2p, p2t, total, owner, limit, count = [v.tolist() for v in outputs]
    expected = [-1] * 480
    tile = 0
    for expert in data.unique(sorted=True).tolist():
        positions = (data.flatten() == expert).nonzero().flatten().tolist()
        for first in range(0, len(positions), 16):
            group = positions[first : first + 16]
            assert owner[tile] == expert
            assert limit[tile] == tile * 16 + len(group)
            for row, pos in enumerate(group):
                expected[pos] = tile * 16 + row
                assert p2t[expected[pos]] == pos // 16
            tile += 1
    assert count == [tile] and total == [tile * 16]
    assert e2p == expected


def test_full_verify_front_cache(monkeypatch) -> None:
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.moe import moe_front as front

    device = torch.device("cuda", torch.cuda.current_device())
    cfg = front._launch_config(8, 7168, 16, 384, front.DEFAULT_RING, device)
    cache = {(cfg, 4.0, 25.0, True, True, False): object()}
    monkeypatch.setattr(front, "_compiled", cache)

    def ready(n):
        return front.is_compiled(n, 7168, 16, 384, device, 4.0, 25.0, do_sort=True, nvfp4=True)

    assert ready(7) and not ready(8)
    cache.clear()
    cache[cfg, 4.0, 25.0, True, True, True] = object()
    assert ready(8) and not ready(7)
    assert not front.is_compiled(8, 7168, 16, 384, device, 4.0, 25.0, do_sort=True)

    args = (24, 7168, 8, 0, front.DEFAULT_RING, device)
    cfg = front._launch_config(*args, full_verify=True)
    assert cfg[6] == 5
    assert front._launch_config(*args)[6] == front.DEFAULT_RING
    assert front._launch_config(24, 7168, 8, 0, 3, device, full_verify=True)[6] == 3
    cache.clear()
    cache[cfg, 4.0, 25.0, True, True, True] = object()
    for rows in (23, 24, 25, 29, 30, 31):
        assert front.is_compiled(rows, 7168, 8, 0, device, 4.0, 25.0, do_sort=True, nvfp4=True) == (
            rows in (24, 30)
        )


def test_verify_front_token_halves():
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass import Float32, Int32
    from cutlass.experimental import primitives as prims

    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.moe import moe_front as front

    @cute.kernel
    def exchange(
        parts: cute.Tensor, bank: Int32, rank: Int32, out: cutlass.Array, shared: cutlass.Array
    ):
        block, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        peer = cute.arch.block_idx_in_cluster()
        buf = cutlass.Array(Float32, 8 * 32 * 4, space=cutlass.AddressSpace.smem, alignment=16)
        ready = cutlass.Array(cutlass.Int64, 1, space=cutlass.AddressSpace.smem, alignment=8)
        if tid == 0:
            prims.mbarrier_init(ready, 1)
            prims.mbarrier_arrive_expect_tx(ready, 7 * 32 * 4 * 4)
        prims.fence_mbarrier_init()
        prims.barrier_cluster_arrive_relaxed()
        prims.barrier_cluster_wait()
        prims.barrier_cta_sync(0)
        acc = [Float32(0.0)] * 8
        for j in cutlass.range_constexpr(8):
            acc[j] = parts[block, tid, j]
        front._exchange_token_halves(
            acc,
            buf,
            ready,
            out,
            shared,
            block // 8,
            peer,
            tid // 32,
            tid % 32,
            bank,
            rank,
            4.0,
            25.0,
        )

    @cute.jit
    def launch(
        parts: cute.Tensor,
        bank: Int32,
        rank: Int32,
        out: cute.Tensor,
        shared: cute.Tensor,
        stream: cuda.CUstream,
    ):
        exchange(parts, bank, rank, out, shared).launch(
            grid=(40, 1, 1), block=(64, 1, 1), cluster=(8, 1, 1), stream=stream
        )

    # The five head half-tiles contain 224 latent rows, 56 logits and 40 padding rows.
    rng = torch.Generator(device="cuda").manual_seed(761)
    out = torch.empty((2, front.M_WS, 16, 168), device="cuda", dtype=torch.int32)
    shared = torch.full((8 * 384,), 19, device="cuda", dtype=torch.int16)
    for bank, rank in ((0, 15), (1, 0), (0, 11)):
        parts = torch.randn((5, 8, 64, 8), device="cuda", generator=rng)
        parts[0, :, :2].fill_(-1e-42)
        parts[1, :3, 4, :] = torch.tensor([1e10, -1e10, 1.0], device="cuda")[:, None]
        sums = torch.zeros_like(parts[:, 0])
        for source in range(8):
            sums += parts[:, source]
        rows = sums.reshape(320, 8).T.contiguous()
        latent = rows[:, :224].bfloat16()
        latent.masked_fill_(latent == 0, 0.0)
        out.fill_(front.EMPTY_WORD)
        expected = out.clone()
        expected[bank, :8, rank, :112].copy_(latent.view(torch.int32))
        expected[bank, :8, rank, 112:].copy_(rows[:, 224:280].view(torch.int32))
        launch(
            cute.runtime.from_dlpack(parts.view(40, 64, 8)),
            bank,
            rank,
            cute.runtime.from_dlpack(out.flatten()),
            cute.runtime.from_dlpack(shared),
            cuda.CUstream(torch.cuda.current_stream().cuda_stream),
        )
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
        assert bool((shared == 19).all())
