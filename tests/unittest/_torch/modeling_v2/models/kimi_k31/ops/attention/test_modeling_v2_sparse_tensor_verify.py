# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention.sparse_tensor_verify import (
    SparseTensorVerify,
)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="requires SM103",
)
def test_replayed_sparse_value_average_includes_empty_physical_rows(monkeypatch):
    monkeypatch.setenv("TRTLLM_ENABLE_PDL", "1")
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(318)
    pool = (
        torch.randint(-1, 2, (64, 576), device=device, generator=generator)
        .float()
        .to(torch.float8_e4m3fn)
    )
    query = torch.zeros((8, 6, 576), device=device, dtype=torch.uint8)
    ids = torch.arange(8 * 2048, device=device, dtype=torch.int32).view(8, 2048) % 35
    output = torch.empty((8, 3072), device=device, dtype=torch.bfloat16)
    score_scale = torch.tensor([1.0, 1.4426950408889634], device=device)
    value_scale = torch.full((1,), 0.5, device=device)

    kernel = SparseTensorVerify()

    lengths = torch.full((4,), 8192, dtype=torch.int32, device=device)

    def run():
        return kernel.try_run(
            query, pool, ids, output, score_scale, value_scale, kv_lens=lengths[:1]
        )

    from flashinfer.mla import trtllm_batch_decode_with_kv_cache_mla

    native = torch.empty_like(output).view(4, 2, 6, 512)
    workspace = torch.zeros(128 << 20, dtype=torch.uint8, device=device)
    assert run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        assert run()
    for step in range(2):
        ids[step::3, ::7] = -1
        ids[6] = -1
        ids[7] = step
        graph.replay()
        value = pool.float()[ids.long().clamp_min(0), :512]
        value.masked_fill_(ids.unsqueeze(-1) < 0, 0)
        expected = (value.sum(1) * (0.5 / 2048)).bfloat16()
        trtllm_batch_decode_with_kv_cache_mla(
            query.view(torch.float8_e4m3fn).view(4, 2, 6, 576),
            pool.view(-1, 64, 576),
            workspace,
            128,
            512,
            64,
            ids.view(4, 2, 2048),
            lengths,
            8192,
            sparse_mla_top_k=2048,
            bmm1_scale=1.0,
            bmm2_scale=0.5,
            enable_pdl=True,
            backend="trtllm-gen",
            is_var_seq=True,
            out=native,
        )
        assert torch.equal(output.view_as(native), native)
        rounded = expected[:, None, :].expand(-1, 6, -1)
        lower = torch.nextafter(rounded, torch.full_like(rounded, -torch.inf))
        upper = torch.nextafter(rounded, torch.full_like(rounded, torch.inf))
        actual = output.view(8, 6, 512)
        assert ((lower <= actual) & (actual <= upper)).all()
        assert torch.count_nonzero(actual[6]) == 0


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="requires SM103",
)
def test_sparse_tensor_map_replay_after_preparing_another_pool(monkeypatch):
    monkeypatch.setenv("TRTLLM_ENABLE_PDL", "1")
    dev = torch.device("cuda")
    q = torch.zeros((8, 6, 576), dtype=torch.uint8, device=dev)
    a = torch.ones((64, 576), device=dev).to(torch.float8_e4m3fn)
    b = torch.full((128, 576), -2.0, device=dev).to(torch.float8_e4m3fn)
    ids = torch.arange(2048, device=dev, dtype=torch.int32).remainder(64).repeat(8, 1)
    y = torch.empty((8, 3072), dtype=torch.bfloat16, device=dev)
    scale = torch.tensor([1.0, 1.4426950408889634], device=dev)
    kv_lens = torch.tensor([8192], dtype=torch.int32, device=dev)
    kernel = SparseTensorVerify()
    assert kernel.try_run(q, a, ids, y, scale, scale[:1], kv_lens=kv_lens)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        assert kernel.try_run(q, a, ids, y, scale, scale[:1], kv_lens=kv_lens)
    assert kernel.try_run(q, b, ids, y, scale, scale[:1], kv_lens=kv_lens)
    assert torch.equal(y, torch.full_like(y, -2))
    graph.replay()
    assert torch.equal(y, torch.ones_like(y))
    assert not kernel.try_run(q, a, ids, y, scale[:1], scale[:1], kv_lens=kv_lens)
    assert not kernel.try_run(q, a, ids[:, ::2], y, scale, scale[:1], kv_lens=kv_lens)
    assert not kernel.try_run(q, a, ids, y, scale, scale[:1], kv_lens=None)
    monkeypatch.setenv("TRTLLM_ENABLE_PDL", "0")
    assert not kernel.try_run(q, a, ids, y, scale, scale[:1], kv_lens=kv_lens)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="requires SM103",
)
def test_sparse_tensor_verify_replays_both_score_panels(monkeypatch):
    """Each head selects one of two values, with the larger score alternating between panels."""
    monkeypatch.setenv("TRTLLM_ENABLE_PDL", "1")
    device = torch.device("cuda")
    pool = torch.ones((64, 576), device=device)
    pool[0].neg_()
    pool = pool.to(torch.float8_e4m3fn)
    sign = (torch.arange(8, device=device)[:, None] + torch.arange(6, device=device)) % 2
    sign = sign.float() * 2 - 1
    query = torch.zeros((8, 6, 576), device=device)
    query[:, ::2, 0] = 16 * sign[:, ::2]
    query[:, 1::2, -1] = 16 * sign[:, 1::2]
    query = query.to(torch.float8_e4m3fn)
    ids = (torch.arange(2048, dtype=torch.int32, device=device) // 128 % 2).repeat(8, 1)
    y = torch.empty((8, 3072), dtype=torch.bfloat16, device=device)
    scale = torch.tensor([1.0, 1.4426950408889634], device=device)
    kv_lens = torch.tensor([8192], dtype=torch.int32, device=device)
    kernel = SparseTensorVerify()
    assert kernel.try_run(query, pool, ids, y, scale, scale[:1], kv_lens=kv_lens)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        assert kernel.try_run(query, pool, ids, y, scale, scale[:1], kv_lens=kv_lens)
    # The two scores are +16 and -16. The smaller contribution is below BF16 resolution.
    expected = sign.bfloat16().unsqueeze(-1).expand(8, 6, 512)
    for _ in range(4):
        ids.bitwise_xor_(1)
        y.fill_(float("nan"))
        graph.replay()
        assert torch.equal(y.view_as(expected), expected)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="requires SM103",
)
@pytest.mark.parametrize("kv_len", [8, 15, 64, 513, 2047, 2048, 4096])
def test_sparse_tensor_verify_short_sequence_causal_mask_matches_native(monkeypatch, kv_len: int):
    """Short sequences (kv_len < 2048) must mask slots >= kv_len - 7 + row to -inf like native."""
    from flashinfer.mla import trtllm_batch_decode_with_kv_cache_mla

    monkeypatch.setenv("TRTLLM_ENABLE_PDL", "1")
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(900 + kv_len)
    pool = (
        torch.randn((64, 576), device=device, generator=generator)
        .clamp(-4.0, 4.0)
        .to(torch.float8_e4m3fn)
    )
    query = (
        torch.randn((8, 6, 576), device=device, generator=generator)
        .clamp(-4.0, 4.0)
        .to(torch.float8_e4m3fn)
    )
    ids = torch.full((8, 2048), -1, device=device, dtype=torch.int32)
    for row in range(8):
        valid = min(2048, max(0, kv_len - 7 + row))
        if valid > 0:
            ids[row, :valid] = torch.arange(valid, device=device, dtype=torch.int32) % 64
        # Inject an interior -1 hole inside the causal window to verify both masks coexist.
        if valid > 4:
            ids[row, 3] = -1
    output = torch.empty((8, 3072), device=device, dtype=torch.bfloat16)
    native = torch.empty((1, 8, 6, 512), device=device, dtype=torch.bfloat16)
    workspace = torch.zeros(128 << 20, dtype=torch.uint8, device=device)
    kv_lens = torch.tensor([kv_len], dtype=torch.int32, device=device)
    score_scale = torch.tensor([0.125, 0.125 * 1.4426950408889634], device=device)
    value_scale = torch.tensor([0.5], device=device)

    kernel = SparseTensorVerify()
    assert kernel.try_run(query, pool, ids, output, score_scale, value_scale, kv_lens=kv_lens)
    trtllm_batch_decode_with_kv_cache_mla(
        query.view(1, 8, 6, 576),
        pool.view(-1, 64, 576),
        workspace,
        128,
        512,
        64,
        ids.view(1, 8, 2048),
        kv_lens,
        max(kv_len, 2048),
        sparse_mla_top_k=2048,
        bmm1_scale=0.125,
        bmm2_scale=0.5,
        enable_pdl=True,
        backend="trtllm-gen",
        is_var_seq=True,
        out=native,
    )
    actual = output.view_as(native)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual.float(), native.float(), atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="requires SM103",
)
def test_sparse_verify_graph_retains_physical_row_bound(monkeypatch):
    """Capture two views of one pool; only the longer view can see row 64."""
    monkeypatch.setenv("TRTLLM_ENABLE_PDL", "1")
    device = torch.device("cuda")
    pattern = (torch.arange(576, device=device) % 2).float() * 2 - 1
    pool = torch.full((65, 576), float("nan"), device=device)
    pool[0] = -pattern
    pool[64] = pattern
    pool = pool.to(torch.float8_e4m3fn)
    query = torch.zeros((8, 6, 576), device=device)
    positive = (torch.arange(8, device=device)[:, None] + torch.arange(6, device=device)) % 2
    sign = positive.float() * 2 - 1
    # Exercise all four latent segments and the 64-byte rotary tail.
    for head, col in enumerate((0, 127, 128, 319, 511, 575)):
        query[:, head, col] = 32 * sign[:, head] * pattern[col]
    query = query.to(torch.float8_e4m3fn)
    ids = (torch.arange(2048, dtype=torch.int32, device=device) % 2 * 64).repeat(8, 1)
    scale = torch.tensor([1.0, 1.4426950408889634], device=device)
    kv_lens = torch.tensor([8192], dtype=torch.int32, device=device)
    kernel = SparseTensorVerify()
    expected = sign.unsqueeze(-1) * pattern[:512]
    captures = []
    for rows in (64, 65):
        out = torch.empty((8, 3072), dtype=torch.bfloat16, device=device)
        args = (query, pool[:rows], ids, out, scale, scale[:1])
        assert kernel.try_run(*args, kv_lens=kv_lens)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            assert kernel.try_run(*args, kv_lens=kv_lens)
        # In the shorter view the positive scores select the zero-filled OOB row.
        target = expected.masked_fill(positive.bool().unsqueeze(-1), 0) if rows == 64 else expected
        captures.append((graph, out, target.bfloat16()))
    for _ in range(4):
        ids.bitwise_xor_(64)
        for graph, out, target in captures:
            out.fill_(float("nan"))
            graph.replay()
            assert torch.equal(out.view_as(target), target)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="requires SM103",
)
def test_sparse_verify_pv_owners_merge_all_splits(monkeypatch):
    """Distinct latent channels and split contributions identify a stale or misplaced PV tile."""
    monkeypatch.setenv("TRTLLM_ENABLE_PDL", "1")
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(52)
    pool = torch.randint(1, 8, (128, 576), generator=generator, device=device).float()
    pool[0::2, -1] = -1
    pool[1::2, -1] = 1
    pool = pool.to(torch.float8_e4m3fn)
    want = pool.float()[:, :512].view(8, 8, 2, 512).mean(1)
    rows = torch.arange(8, device=device, dtype=torch.int32)
    positive = (rows[:, None] + torch.arange(6, device=device)) % 2
    query = torch.zeros((8, 6, 576), device=device)
    query[:, :, -1] = 32 * positive.float() - 16
    query = query.to(torch.float8_e4m3fn)
    panels = torch.arange(2048, device=device, dtype=torch.int32) // 128
    ids = rows[:, None] * 16 + panels
    scale = torch.tensor([1.0, 1.4426950408889634], device=device)
    kv_lens = torch.tensor([8192], dtype=torch.int32, device=device)
    out = torch.empty((8, 3072), dtype=torch.bfloat16, device=device)
    kernel = SparseTensorVerify()
    assert kernel.try_run(query, pool, ids, out, scale, scale[:1], kv_lens=kv_lens)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        assert kernel.try_run(query, pool, ids, out, scale, scale[:1], kv_lens=kv_lens)
    # Every split supplies 128 copies of each sign. The lower score is
    # negligible in BF16; the eight winners have an exactly representable mean.
    for step in range(8):
        row = (rows + step) % 8
        ids.copy_(row[:, None] * 16 + (panels ^ (step % 2)))
        out.fill_(float("nan"))
        graph.replay()
        expected = want[row[:, None], positive].bfloat16()
        assert torch.equal(out.view_as(expected), expected)
