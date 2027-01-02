# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host scheduling, FP8 scan and variable-length sparse MLA decode tests."""

import math
import os
from contextlib import nullcontext
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from tensorrt_llm._torch.attention.backends.sparse.dsa import floodgate as fg
from tensorrt_llm._torch.attention.backends.sparse.dsa.metadata import DSAtrtllmAttentionMetadata
from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE

if IS_CUTLASS_DSL_AVAILABLE:
    from tensorrt_llm._torch.attention.kernels.blackwell.floodgate import (
        FloodgateScanRunner,
        scan_fp8,
    )
    from tensorrt_llm._torch.attention.kernels.blackwell.floodgate.fp8_shift import (
        rescale_fp8_tokens,
    )
    from tensorrt_llm._torch.attention.kernels.blackwell.floodgate.scan_fp8 import (
        SCAN_EVICT_FIRST_MIN_KEYS,
    )
    from tensorrt_llm._torch.attention.kernels.blackwell.floodgate.scan_plan import (
        PLAN_BLOCK_IDS,
        PLAN_LIVE_KEYS,
        PLAN_WORDS,
        scan_plan,
    )
    from tensorrt_llm._torch.attention.kernels.blackwell.sparse_mla.varlen_decode_fp8 import (
        VarlenSparseMlaDecodeRunner,
    )


@pytest.fixture(autouse=True)
def _isolate_runners(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> None:
    for name in tuple(os.environ):
        if name.startswith("TRTLLM_FLOODGATE"):
            monkeypatch.delenv(name)
    monkeypatch.setenv(fg.FLOODGATE_ENV, "1")
    monkeypatch.delenv("FORCE_DETERMINISTIC", raising=False)
    monkeypatch.delenv("FORCE_ATTENTION_KERNEL_DETERMINISTIC", raising=False)
    if IS_CUTLASS_DSL_AVAILABLE:
        monkeypatch.setattr(VarlenSparseMlaDecodeRunner, "switches", {})
    elif request.node.originalname not in {
        "test_opt_in_disabled_by_default",
        "test_wide_scan_threshold",
        "test_wide_scan_cuda_graph",
        "test_floodgate_fmha_pin",
        "test_floodgate_mtp_page_transition",
    }:
        pytest.skip("CuTe DSL required for the Blackwell runners")


@pytest.fixture
def blackwell() -> torch.device:
    """Run CuTe kernels only on the architectures supported by Floodgate."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("Blackwell SM100/SM103 required")
    return torch.device("cuda", torch.cuda.current_device())


@dataclass
class _DecodeInputs:
    q: torch.Tensor
    kv_pool: torch.Tensor
    idx_bt: torch.Tensor
    iq: torch.Tensor
    iw: torch.Tensor
    idx_kv: torch.Tensor
    kv_lens: torch.Tensor
    scale: float = 1 / math.sqrt(192)

    def attention_args(self, out: torch.Tensor, cap: int) -> tuple:
        return self.q, self.kv_pool, self.kv_lens, out, self.scale, cap

    def args(self, out: torch.Tensor, cap: int) -> tuple:
        """Positional inputs for the scan."""
        return (
            self.q,
            self.kv_pool,
            self.idx_bt,
            self.iq,
            self.iw,
            None,
            self.idx_kv,
            self.idx_bt,
            self.kv_lens,
            out,
            self.scale,
            cap,
        )


def _make_decode_inputs(
    num_reqs: int,
    rpr: int,
    ctx: int,
    heads: int,
    idx_heads: int,
    *,
    device: torch.device,
    seed: int = 42,
) -> _DecodeInputs:
    gen = torch.Generator(device=device).manual_seed(seed)
    tpb = 64
    rows = num_reqs * rpr
    pages = ctx // tpb
    total_blocks = num_reqs * pages
    idx_kv = torch.empty(total_blocks, tpb, 1, 132, dtype=torch.uint8, device=device)
    k_fp8 = (torch.randn(total_blocks, tpb, 128, generator=gen, device=device) * 0.5).to(
        torch.float8_e4m3fn
    )
    k_sc = torch.rand(total_blocks, tpb, generator=gen, device=device) * 0.5 + 0.5
    flat = idx_kv.view(total_blocks, tpb * 132)
    flat[:, : tpb * 128] = k_fp8.view(torch.uint8).reshape(total_blocks, -1)
    flat[:, tpb * 128 :] = k_sc.view(torch.uint8).reshape(total_blocks, -1)

    idx_bt = torch.arange(total_blocks, dtype=torch.int32, device=device).reshape(num_reqs, pages)
    kv_pool = (torch.randn(total_blocks * tpb, 576, generator=gen, device=device) * 0.25).to(
        torch.float8_e4m3fn
    )
    q = (torch.randn(rows, heads, 576, generator=gen, device=device) * 0.25).to(torch.float8_e4m3fn)
    iq_raw = (torch.randn(rows, idx_heads, 128, generator=gen, device=device) * 0.5).to(
        torch.float8_e4m3fn
    )
    iw_raw = torch.randn(rows, idx_heads, generator=gen, device=device) * 0.5
    iq, iw = rescale_fp8_tokens(iq_raw, iw_raw)
    base_lens = torch.full((num_reqs,), ctx, dtype=torch.int32, device=device)
    if rpr > 1:
        offsets = torch.arange(1 - rpr, 1, dtype=torch.int32, device=device)
        kv_lens = (base_lens[:, None] + offsets[None, :]).reshape(-1)
    else:
        kv_lens = base_lens
    return _DecodeInputs(q, kv_pool, idx_bt, iq, iw, idx_kv, kv_lens)


def _checked_lists(lists: torch.Tensor, counts: torch.Tensor, paired: bool = False) -> torch.Tensor:
    """Validate the consumed prefix before comparing unordered IDs and membership flags."""
    width = lists.shape[1] * (2 if paired else 1)
    unions = lists.reshape(-1, width)
    if paired:
        counts = counts[::2]
    live = torch.arange(width, device=lists.device) < counts[:, None]
    assert (counts >= 0).all() and (counts <= width).all()
    assert (unions[live] >= 0).all()
    assert (unions[~live] == -1).all()
    if paired:
        assert (unions[live] >> 29 > 0).all()
    # Sorting now preserves the boundary between the validated prefix and padding.
    return unions.sort(descending=True).values


def _reference_sparse_mla(
    q: torch.Tensor,
    kv_pool: torch.Tensor,
    lists: torch.Tensor,
    kept_counts: torch.Tensor,
    scale: float,
    pair_rows: bool = False,
) -> torch.Tensor:
    """PyTorch FP32 reference for variable-K sparse MLA over global KV-pool row indices."""
    rows, heads, _ = q.shape
    out = torch.empty((rows, heads, 512), dtype=torch.float32, device=q.device)
    # Copy counts once and gather only the selected FP8 rows before widening.
    counts = kept_counts.tolist()
    if pair_rows:
        lists = lists.reshape(rows // 2, -1)
    q_f = q.float()
    for r in range(rows):
        if pair_rows:
            raw = lists[r // 2, : counts[r - r % 2]]
            bit = 29 + (r % 2)
            mask = ((raw >> bit) & 1) != 0
            idx = (raw[mask] & ((1 << 29) - 1)).long()
        else:
            idx = lists[r, : counts[r]].long()
        k_sel = kv_pool.view(torch.uint8).index_select(0, idx).view(kv_pool.dtype).float()
        scores = torch.matmul(q_f[r], k_sel.T)  # [heads, selected]
        centered = scores - scores.amax(dim=-1, keepdim=True) if scores.shape[1] else scores
        probs = torch.softmax(centered * scale, dim=-1)
        out[r] = torch.matmul(probs, k_sel[:, :512])
    return out


def _reference_scan(
    iq: torch.Tensor,
    iw: torch.Tensor,
    idx_kv: torch.Tensor,
    idx_bt: torch.Tensor,
    mla_bt: torch.Tensor,
    lengths: torch.Tensor,
    pair_rows: bool,
    sample_stride: int = 8,
) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute scores, thresholds and global pool IDs independently of the scan kernel."""
    rows = iq.shape[0]
    rpr = rows // idx_bt.shape[0]
    page = idx_kv.shape[1]
    packed = idx_kv.flatten(1)
    keys = packed[:, : page * 128].view(torch.float8_e4m3fn).reshape(-1, page, 128).float()
    scales = packed[:, page * 128 :].view(torch.float32)
    pos = torch.arange(idx_bt.shape[1] * page, device=iq.device)
    sample = pos // 16 % sample_stride == sample_stride // 2
    lists = []
    counts = torch.zeros_like(lengths)
    histograms = []
    row_scores = []
    gates = torch.zeros_like(lengths)
    for req in range(idx_bt.shape[0]):
        blocks = idx_bt[req].long()
        k = keys[blocks].flatten(0, 1)
        scale = scales[blocks].flatten()
        pool_ids = (mla_bt[req, pos // page] * 2 + 1) * page + (pos % page).int()
        masks = []
        for j in range(rpr):
            row = req * rpr + j
            length = int(lengths[row])
            dots = iq[row].float() @ k.T
            scores = (dots.relu() * iw[row, :, None].float()).sum(0) * scale
            row_scores.append(scores)
            valid = pos < length
            samples = scores[sample & valid]
            # Only the histogram and published gate use the FP16 encoding.
            bits = samples.half().view(torch.int16).int() & 0xFFFF
            ordered = torch.where(bits >= 0x8000, bits ^ 0xFFFF, bits | 0x8000)
            histograms.append(torch.bincount((ordered >> 8).long(), minlength=256))
            e = 2048 * samples.numel() / length
            rank = math.ceil(e + 0.5 * math.sqrt(e))
            if length > 2048 and 0 < rank <= samples.numel():
                gate = samples.topk(rank).values[-1]
                gates[row] = gate.half().view(torch.int16).int() & 0xFFFF
                valid = valid & (scores >= gate)
            masks.append(valid)
        for j in range(0, rpr, 2 if pair_rows else 1):
            ids = pool_ids
            keep = masks[j]
            if pair_rows:
                ids = ids | (masks[j].int() << 29) | (masks[j + 1].int() << 30)
                keep = keep | masks[j + 1]
            lists.append(ids[keep])
            counts[req * rpr + j] = lists[-1].numel()
    return lists, counts, torch.stack(histograms).int(), gates, torch.stack(row_scores)


@pytest.mark.parametrize(
    "lengths,rpr,idx_heads,page,pair_rows,planned,window,clusters,groups,sample_stride",
    [
        ((32768,), 1, 64, 64, False, True, False, None, 3, 8),
        # Cross a request boundary with different indexer and MLA page tables.
        ((32768, 2201, 3071, 8194), 1, 32, 64, False, True, False, None, 3, 8),
        ((1024, 2112, 2113, 4095), 1, 32, 32, False, False, False, None, 3, 8),
        ((32768, 2201), 2, 64, 32, False, False, False, 1, 3, 8),
        # The second request straddles a 128-step local and a 129-step global slice.
        ((24576, 32768, 8448), 2, 64, 64, False, True, False, 2, 3, 8),
        ((8192, 8075), 4, 64, 64, False, True, True, 1, 2, 8),
        # Five requests exceed the four-request limit of a Q4 list item.
        ((8192, 1024, 2113, 1440, 2115), 4, 64, 64, False, True, True, 1, 3, 8),
        # Three scoring groups wrap both TMEM slots across the 16-step item boundary.
        ((16387, 2177), 4, 64, 64, False, True, False, 4, 3, 8),
        # Three pair steps on five clusters leave two empty slices and partial last tiles.
        ((258, 127), 4, 64, 64, False, True, False, 5, 3, 8),
        # The same live rows in a sparse-capacity graph leave most clusters idle.
        ((258, 127), 4, 64, 64, False, True, False, None, 3, 8),
        ((8192, 2114), 4, 32, 64, True, False, False, None, 3, 8),
        ((4096, 2305), 1, 32, 64, False, False, False, 2, 3, 4),
    ],
)
@pytest.mark.parametrize("local_scores", [False, True], ids=["global", "local"])
def test_floodgate_scan_matches_fp32(
    blackwell: torch.device,
    lengths: tuple[int, ...],
    rpr: int,
    idx_heads: int,
    page: int,
    pair_rows: bool,
    planned: bool,
    window: bool,
    clusters: int | None,
    groups: int,
    sample_stride: int,
    local_scores: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check Kernel 1 alone, including ties, causal tails and both pair membership bits."""

    device = blackwell
    gen = torch.Generator(device=device).manual_seed(117)
    rows = len(lengths) * rpr
    pages = math.ceil(max(lengths) / page)
    short_q4 = rpr == 4 and max(lengths) < 2048
    if short_q4:
        pages = (32768 if clusters is None else 2048) // page
        monkeypatch.setattr(FloodgateScanRunner, "kernel_cache", {})
    blocks = len(lengths) * pages
    cap = pages * page
    lens = torch.tensor(lengths, device=device, dtype=torch.int32)
    offsets = torch.arange(1 - rpr, 1, device=device, dtype=torch.int32)
    ctx_lens = (lens[:, None] + offsets).flatten()
    idx_bt = torch.randperm(blocks, generator=gen, device=device, dtype=torch.int32).view(-1, pages)
    mla_bt = idx_bt.flip(1)
    heads = 64 if pair_rows else 128
    q = torch.empty(rows, heads, 576, device=device, dtype=torch.float8_e4m3fn)
    kv_pool = q.new_empty((2 * blocks * page, 576))
    out = torch.empty(rows, heads, 512, device=device, dtype=torch.bfloat16)

    # Integer dot products over 32 dimensions, unit weights and binary scales keep every
    # intermediate exact in FP16. This allows strict equality with the FP32 reference.
    def ternary(*shape: int) -> torch.Tensor:
        return torch.randint(-1, 2, shape, generator=gen, device=device, dtype=torch.int32)

    keys = ternary(blocks, page, 128)
    scales = torch.exp2(ternary(blocks, page).float())
    query = ternary(rows, idx_heads, 128)
    query.view(rows, idx_heads, 32, 4)[..., 1:] = 0
    iw = ternary(rows, idx_heads).half()
    iw[::2] = -1  # Exercise negative gates and reversed low-byte order.
    if window:
        # Encode sample numbers 0..1023 using ten heads. Each gate has ties among
        # nonsampled keys, while ranks 265 and 264 have distinct scores.
        pos = torch.arange(cap, device=device, dtype=torch.int32)
        number = (pos // 128) * 16 + pos % 16
        shifts = torch.arange(10, device=device, dtype=torch.int32)
        keys[idx_bt[0], :, :10] = ((number[:, None] >> shifts) & 1).view(pages, page, 10)
        scales[idx_bt[0]] = 1
        query[:rpr] = 0
        query[:rpr, :10, :10] = torch.eye(10, dtype=torch.int32, device=device)
        iw[:rpr] = 0
        iw[:rpr, :10] = -(1 << shifts).half()

    iq = query.float().to(torch.float8_e4m3fn)
    idx_kv = torch.empty(blocks, page, 1, 132, dtype=torch.uint8, device=device)
    packed = idx_kv.flatten(1)
    packed[:, : page * 128] = keys.float().to(torch.float8_e4m3fn).view(torch.uint8).flatten(1)
    packed[:, page * 128 :] = scales.view(torch.uint8)
    lists, states = FloodgateScanRunner.scratch(rows, cap, device)
    scratch = FloodgateScanRunner.scores_buffer(rows, cap, device)
    monkeypatch.setattr(FloodgateScanRunner, "scores_buffer", Mock(return_value=scratch))
    stored = scratch[:, :cap]

    def scan() -> None:
        lists.fill_(-1)
        cache = {} if planned else None
        if cache is not None:
            FloodgateScanRunner.plan_scan(
                cache,
                ctx_lens,
                rows,
                idx_bt,
                page,
                rpr,
                rpr,
                sample_stride,
                clusters,
                score_short_rows=True,
            )
        FloodgateScanRunner.run(
            q,
            kv_pool,
            mla_bt,
            iq,
            iw,
            None,
            idx_kv,
            idx_bt,
            ctx_lens,
            out,
            1.0,
            cap,
            lists=lists,
            states=states,
            sample_stride=sample_stride,
            scan_groups=groups,
            sample_z=0.5,
            topk=2048,
            rows_per_request=rpr,
            scan_rows=rpr,
            pair_rows=pair_rows,
            mla_block_scale=2,
            mla_block_offset=1,
            scan_plan_cache=cache,
            max_clusters=clusters,
            score_short_rows=True,
            list_window=window,
            local_scores=local_scores,
            pdl=planned,
        )
        if cache is not None:
            assert len(cache) == 1
        if short_q4:
            config = next(reversed(FloodgateScanRunner.kernel_cache))
            assert config.logical_q4 == (cap > 2048)

    def check() -> None:
        expected, counts, hist, gates, scores = _reference_scan(
            iq, iw, idx_kv, idx_bt, mla_bt, ctx_lens, pair_rows, sample_stride
        )
        if window:
            assert gates[:4].short().view(torch.float16).tolist() == [-264, -264, -264, -263]
        pos = torch.arange(cap, device=device)[None, :]
        valid = pos < ctx_lens[:, None]
        steps = (ctx_lens[rpr - 1 :: rpr] + 255) // 256
        if local_scores:
            sampled = pos // 16 % sample_stride == sample_stride // 2
            private = valid & ~sampled
            if rpr == 2:
                # Each Q2 step needs 512 bytes. Only slices of at most 128 steps
                # fit, and a single row can have both kinds of score storage.
                assert clusters is not None
                first = (steps.cumsum(0) - steps).repeat_interleave(rpr)
                step = first[:, None] + pos // 256
                total = int(steps.sum())
                for c in range(clusters):
                    lo, hi = c * total // clusters, (c + 1) * total // clusters
                    if hi - lo > 128:
                        private &= (step < lo) | (step >= hi)
            assert torch.isnan(stored[private]).all()
            valid &= ~private
        torch.testing.assert_close(stored[valid].float(), scores[valid], rtol=0, atol=0)
        torch.testing.assert_close(states[:, 2], steps.repeat_interleave(rpr) * 8, rtol=0, atol=0)
        torch.testing.assert_close(states[:, 0], counts, rtol=0, atol=0)
        torch.testing.assert_close(states[:, 32:288], hist, rtol=0, atol=0)
        torch.testing.assert_close(states[:, 4], gates, rtol=0, atol=0)
        stride = 2 if pair_rows else 1
        for i, wanted in enumerate(expected):
            union = lists[i * stride : (i + 1) * stride].flatten()
            got = union[: wanted.numel()]
            assert (union[wanted.numel() :] == -1).all()
            # CTA reservations may race. Compare every ID and flag, including multiplicity.
            torch.testing.assert_close(got.sort().values, wanted.sort().values, rtol=0, atol=0)
            ids = got & ((1 << 29) - 1)
            same_group = ids[1:] // 8 == ids[:-1] // 8
            assert torch.all(ids[1:][same_group] < ids[:-1][same_group])

    lists.fill_(-1)
    stored.fill_(torch.nan)
    scan()
    check()
    if (planned and rpr == 1) or (local_scores and rpr == 2 and clusters == 1):
        if rpr == 2:
            ctx_lens[:2].copy_(24576 + offsets)
            ctx_lens[2:].copy_(8192 + offsets)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            scan()
        # Q2 has 128 steps at the limit and 129 one key later. Reuse the
        # exact same graph and scratch addresses for both transitions.
        replays = (2112, 2113) if rpr == 1 else (8192, 8193, 8192)
        for length in replays:
            if rpr == 1:
                ctx_lens.fill_(length)
            else:
                ctx_lens[2:].copy_(length + offsets)
            idx_bt.copy_(idx_bt.roll(1, 1))
            mla_bt.copy_(mla_bt.roll(-1, 1))
            stored.fill_(torch.nan)
            graph.replay()
            check()


@pytest.mark.cpu_only
def test_wide_scan_threshold() -> None:
    """Verify the four-query dispatch with the live request lengths on the host."""
    lens = torch.full((8,), 32768, dtype=torch.int32, device="cpu")
    md = SimpleNamespace(kv_lens_runtime=lens, num_contexts=0, num_seqs=8)
    assert fg._wide_scan(md, 4, 64)
    assert not fg._wide_scan(md, 4, 32)
    lens.fill_(25000)
    assert fg._wide_scan(md, 4, 64)
    lens[0] -= 1
    md._floodgate_step = None
    assert not fg._wide_scan(md, 4, 64)


@pytest.mark.parametrize("heads,threshold", [(64, 8), (32, 16)])
@pytest.mark.cpu_only
def test_wide_scan_cuda_graph(heads: int, threshold: int) -> None:
    """Warmup and capture must pick the same width even with placeholder lengths."""
    md = SimpleNamespace(
        is_cuda_graph=True,
        num_generations=threshold,
        num_contexts=0,
        num_seqs=threshold,
        kv_lens_runtime=torch.ones(threshold, dtype=torch.int32, device="cpu"),
    )
    assert fg._wide_scan(md, 4, heads)
    assert not fg._wide_scan(md, 4, 128)
    assert not fg._wide_scan(md, 2, heads)
    md.is_cuda_graph = False
    assert not fg._wide_scan(md, 4, heads)
    md.kv_lens_runtime.fill_(131072)
    md._floodgate_step = None
    md.num_generations = md.num_seqs = threshold - 1
    assert fg._wide_scan(md, 4, heads)
    md.is_cuda_graph = True
    assert not fg._wide_scan(md, 4, heads)


@pytest.mark.cpu_only
def test_floodgate_geometry() -> None:
    md = SimpleNamespace(is_cuda_graph=True, num_generations=32, kv_cache_manager=object())
    indexer = SimpleNamespace(
        use_fp4=False,
        compress_ratio=1,
        head_dim=128,
        n_heads=32,
        top_k=SimpleNamespace(needs_gvr_prior=False, decode_implementation="cuda_radix"),
    )
    with patch.object(
        FloodgateScanRunner, "scan_query_rows", wraps=FloodgateScanRunner.scan_query_rows
    ) as query_rows:
        assert fg._indexer_applies(indexer, md, 4)
        query_rows.assert_called_once_with(4, 4, 8)
    assert not FloodgateScanRunner.default_pair_rows(48, 4, 4, 8, 16)
    assert FloodgateScanRunner.default_pair_rows(64, 4, 4, 8, 16)
    for heads, n in [(0, 1), (48, 1), (8, 1), (64, 5)]:
        indexer.n_heads = heads
        assert not fg._indexer_applies(indexer, md, n)
    assert scan_fp8._direct_limit(2048, 8, 0.5, 8192, False) == 2112
    assert scan_fp8._direct_limit(2048, 8, 0.5, 2050, False) == 2050
    assert scan_fp8._direct_limit(2048, 8, 0.5, 8192, True) == 0
    assert fg._list_cap(SimpleNamespace(max_seq_len=2049), 2048) == 2176
    assert fg._list_cap(SimpleNamespace(max_seq_len=32768), 2049) == 8320


@pytest.mark.parametrize(
    "rows,heads,idx_heads,rpr,length,inline,list_gates,stages",
    [
        (128, 64, 32, 1, 8192, True, False, 6),
        (192, 128, 64, 1, 8192, True, True, 8),
        (192, 128, 64, 1, 163840, True, False, 8),
        (256, 96, 32, 1, 8192, True, True, 9),
        (256, 96, 32, 1, 163840, True, True, 9),
        (256, 128, 64, 1, 8192, False, True, 6),
        (128, 128, 64, 1, 32768, True, False, 7),
        (256, 64, 32, 4, 8192, True, False, 6),
        (256, 64, 32, 4, 163840, True, True, 6),
        (256, 128, 64, 4, 8192, True, True, 5),
        (256, 128, 64, 4, 163840, True, True, 6),
        (512, 128, 64, 4, 8192, False, True, 6),
        (512, 128, 64, 4, 8192, True, True, 6),
        (128, 128, 64, 4, 32768, True, False, 5),
        (128, 128, 64, 4, 163840, True, False, 5),
        (128, 128, 64, 4, 32768, False, False, 5),
    ],
)
@pytest.mark.cpu_only
def test_floodgate_scan_schedule(
    rows: int,
    heads: int,
    idx_heads: int,
    rpr: int,
    length: int,
    inline: bool,
    list_gates: bool,
    stages: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check dispatch and cache separation without compiling or launching a GPU kernel."""

    runner = FloodgateScanRunner
    monkeypatch.setattr(runner, "kernel_cache", {})
    monkeypatch.setattr(runner, "cta_pairs", lambda device: 76)
    monkeypatch.setattr(
        runner,
        "scores_buffer",
        Mock(return_value=torch.empty(1, 512, dtype=torch.float16, device="cpu")),
    )
    compile_scan = Mock(return_value=Mock())
    monkeypatch.setattr(scan_fp8.cute, "compile", compile_scan)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: SimpleNamespace(cuda_stream=0))
    q = torch.empty(rows, heads, 576, device="cpu", dtype=torch.float8_e4m3fn)
    table = q.new_empty((rows // rpr, length // 64), dtype=torch.int32)
    monkeypatch.setattr(scan_fp8, "scan_plan", Mock(return_value=table.new_empty((76, PLAN_WORDS))))
    lengths = table.new_full((rows,), length)
    args = (
        q,
        q.new_empty((1, 576)),
        table,
        q.new_empty((rows, idx_heads, 128)),
        q.new_empty((rows, idx_heads), dtype=torch.float32 if inline else torch.float16),
        None,
        q.new_empty((1, 64, 1, 132), dtype=torch.uint8),
        table,
        lengths,
        q.new_empty((rows, heads, 512), dtype=torch.bfloat16),
        1.0,
        8192,
    )

    def run(first: bool = False, local_scores: bool | None = None) -> None:
        request_lens = lengths if rpr == 1 else lengths[rpr - 1 :: rpr].contiguous()
        runner.run(
            *args,
            max_clusters=76,
            pair_rows=length <= 16384 and runner.default_pair_rows(heads, rpr, rpr, 8, rows),
            rows_per_request=rpr,
            scan_rows=rpr,
            scan_plan_cache={},
            inline_rescale=inline,
            local_scores=local_scores,
            request_lens=request_lens if first else None,
        )

    run()
    cfg = next(iter(runner.kernel_cache))
    assert (cfg.list_gates, cfg.scan_ring_stages) == (list_gates, stages)
    assert cfg.wide_list == (rows >= 128 and cfg.list_window and not cfg.pair_rows)
    kernel = compile_scan.call_args.args[0]
    assert kernel.wide_masks == (cfg.wide_list and (rpr == 4 or stages <= 6))
    assert cfg.local_scores == (rpr == 1 or heads == 128 or length > 16384)
    assert cfg.batch_q4 == (rpr == 4 and idx_heads == 64 and (inline or rows >= 256))
    if rpr == 4 and idx_heads == 64:
        assert cfg.stagger_q4 == (not inline or rows >= 256)
    run(first=True)
    producer = next(reversed(runner.kernel_cache))
    assert producer.prepare_step and not producer.stagger_q4
    assert producer.scan_ring_stages == (9 if stages == 9 else 6)

    run(local_scores=not cfg.local_scores)
    override = next(reversed(runner.kernel_cache))
    assert override.local_scores != cfg.local_scores
    if cfg.pair_rows:
        assert override.list_gates == override.local_scores
    if cfg.logical_q4 and not cfg.batch_q4:
        assert not override.stagger_q4
    assert len(runner.kernel_cache) == 3


def _triton_device() -> torch.device:
    if os.environ.get("TRITON_INTERPRET") == "1":
        return torch.device("cpu")
    if torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 9):
        return torch.device("cuda", torch.cuda.current_device())
    pytest.skip("Triton needs CUDA or TRITON_INTERPRET=1")


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.cpu_only
def test_floodgate_rescale_no_cast_launch(
    dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The decode prologue must forward contiguous weights directly to Triton."""
    from tensorrt_llm._torch.attention.kernels.blackwell.floodgate import fp8_shift

    launch = Mock()
    monkeypatch.setattr(fp8_shift, "_rescale_tokens_kernel", {(1,): launch})
    q = torch.empty(1, 64, 128, device="cpu", dtype=torch.float8_e4m3fn)
    weights = q.new_empty((1, 64), dtype=dtype)
    clear = q.new_empty((1, 288), dtype=torch.int32)
    rescale_fp8_tokens(q, weights, w_dtype=torch.float16, clear=clear, pdl=True)
    launch.assert_called_once()
    assert launch.call_args.args[1] is weights
    with pytest.raises(ValueError, match="destination"):
        rescale_fp8_tokens(q, weights, w_dtype=dtype, destinations=(q[:, :-1], weights))
    launch.assert_called_once()


@pytest.mark.parametrize(
    "dtype,heads,tokens,words,stride",
    [
        (torch.float16, 64, 1, 288, 1),
        (torch.bfloat16, 32, 8, 288, 1),
        (torch.bfloat16, 64, 8, 288, 2),
        (torch.float32, 64, 8, 288, 1),
        (torch.float16, 32, 4, 287, 2),
        (torch.bfloat16, 64, 4, 289, 2),
    ],
)
def test_floodgate_rescale_weights(
    dtype: torch.dtype, heads: int, tokens: int, words: int, stride: int
) -> None:
    """Match explicit FP32 widening bit for bit and guard the end of the state clear."""
    device = _triton_device()
    if device.type == "cuda" and torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("Blackwell SM100/SM103 required")

    gen = torch.Generator(device=device).manual_seed(173)
    q = torch.randint(-96, 97, (tokens, heads, 128), generator=gen, device=device)
    q = q.float().to(torch.float8_e4m3fn)
    raw = torch.randn(tokens, heads * stride, generator=gen, device=device)
    weights = raw.to(dtype)[:, ::stride]
    weights[0, 0] = 65504  # Scaling before widening would overflow FP16.
    if heads == 64 and tokens > 1:
        # Two half-ULPs make the power-of-two normalization sensitive to reduction order.
        q[1].view(torch.uint8).zero_()
        weights[1].zero_()
        weights[1, 0] = 1
        weights[1, 16] = weights[1, 48] = 2**-24
    storage = torch.full((tokens * words + 4,), -1, device=device, dtype=torch.int32)
    unit = q.new_full((tokens + 1,), -1, dtype=torch.float32) if words != 288 else None
    expected_unit = unit.clone() if unit is not None else None
    expected_q, expected_w = rescale_fp8_tokens(
        q, weights.float().contiguous(), w_dtype=torch.float16, unit=expected_unit
    )
    actual_q, actual_w = rescale_fp8_tokens(
        q,
        weights,
        w_dtype=torch.float16,
        clear=storage[:-4].view(tokens, words),
        unit=unit,
        pdl=device.type == "cuda",
    )
    assert torch.equal(actual_q.view(torch.uint8), expected_q.view(torch.uint8))
    assert torch.equal(actual_w.view(torch.int16), expected_w.view(torch.int16))
    dst_q = torch.empty_like(q)
    dst_q.view(torch.uint8).fill_(0x7F)
    dst_w = torch.full_like(actual_w, float("nan"))
    supplied_q, supplied_w = rescale_fp8_tokens(
        q,
        weights,
        w_dtype=torch.float16,
        clear=storage[:-4].view(tokens, words),
        unit=unit,
        pdl=device.type == "cuda",
        destinations=(dst_q, dst_w),
    )
    assert supplied_q is dst_q and supplied_w is dst_w
    assert torch.equal(dst_q.view(torch.uint8), actual_q.view(torch.uint8))
    assert torch.equal(dst_w.view(torch.int16), actual_w.view(torch.int16))
    assert not storage[:-4].any() and (storage[-4:] == -1).all()
    if unit is not None:
        assert expected_unit is not None and torch.equal(unit, expected_unit)
        assert (unit[:-1] > 0).all() and unit[-1] == -1


def test_floodgate_rescale_skips_direct_requests() -> None:
    """Only requests which need Q4 scoring write rescaled operands. All states are reset."""
    device = _triton_device()
    lengths = torch.tensor([2112, 2113], device=device, dtype=torch.int32)
    rows = 4 * lengths.numel()
    q = torch.full((rows, 64, 128), 32.0, device=device).to(torch.float8_e4m3fn)
    w = torch.ones((rows, 64), device=device)
    states = lengths.new_full((rows, 288), -1)
    lists = lengths.new_empty(rows, 8192)
    expected_q, expected_w = rescale_fp8_tokens(q, w, w_dtype=torch.float16)
    dst_q, dst_w = torch.empty_like(q), torch.empty_like(expected_w)
    md = SimpleNamespace(num_ctx_tokens=0, num_contexts=0, num_generations=2, kv_lens_cuda=lengths)

    def overlap() -> None:
        fg._rescale_indexer(
            md, [q, q, q, w, w], lists, states, topk=2048, overlap=True, destinations=(dst_q, dst_w)
        )

    overlap()
    graph = None
    if device.type == "cuda":
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            overlap()
    for _ in range(2):
        lengths.copy_(lengths.flip(0))
        dst_q.view(torch.uint8).fill_(0x55)
        dst_w.fill_(-7)
        states.fill_(-1)
        if graph is None:
            overlap()
        else:
            graph.replay()
        active = (lengths > 2112).repeat_interleave(4)
        assert torch.equal(dst_q.view(torch.uint8)[active], expected_q.view(torch.uint8)[active])
        assert torch.equal(dst_w[active], expected_w[active])
        assert (dst_q.view(torch.uint8)[~active] == 0x55).all()
        assert (dst_w[~active] == -7).all()
        assert not states.any()


def test_scan_plan_live_keys() -> None:
    """Only the longest causal row per request counts toward the eviction threshold."""
    device = _triton_device()

    total = 614401
    assert SCAN_EVICT_FIRST_MIN_KEYS == 614400
    lengths = [131071, 122881, 98301, 120004, 100007]
    lengths.append(total - sum(lengths))
    lens = torch.tensor(lengths, device=device, dtype=torch.int32)
    offsets = torch.arange(-3, 1, device=device, dtype=torch.int32)
    ctx_lens = (lens[:, None] + offsets).flatten()
    table = lens.new_zeros((len(lengths), 131072 // 64))
    plan = scan_plan(ctx_lens, 4, 76, table, 4, 64)
    assert plan.shape == (76, PLAN_WORDS)
    assert (plan[:, PLAN_LIVE_KEYS] == total).all()
    assert (plan[:, PLAN_LIVE_KEYS] >= SCAN_EVICT_FIRST_MIN_KEYS).eq(total >= 614400).all()


def test_floodgate_direct_plan(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check the partition and plan cache when short rows separate two scored ranges."""
    device = _triton_device()
    if device.type == "cpu":
        monkeypatch.setattr(FloodgateScanRunner, "cta_pairs", lambda device: 76)
    clusters = min(FloodgateScanRunner.cta_pairs(device), 76)
    requests = torch.tensor(
        [8500] + [4] * 35 + [1070, 1071, 2048, 2049, 2112, 2113, 1],
        device=device,
        dtype=torch.int32,
    )
    lens = (requests[:, None] + torch.arange(-3, 1, device=device, dtype=torch.int32)).flatten()
    table = requests.new_zeros((len(requests), 133))
    table[:, 0] = torch.arange(len(requests), device=device)
    cache = {}
    for topk, diagnostic in [(2048, False), (1024, False), (2048, True)]:
        FloodgateScanRunner.plan_scan(
            cache,
            lens,
            len(lens),
            table,
            64,
            4,
            4,
            max_clusters=clusters,
            topk=topk,
            score_short_rows=diagnostic,
        )
        plan = next(reversed(cache.values()))
        steps = (requests + 255) // 256
        if not diagnostic:
            steps[requests <= (2112 if topk == 2048 else 1070)] = 0
        ends = steps.cumsum(0)
        bounds = torch.arange(clusters + 1, device=device) * ends[-1] // clusters
        owners = torch.searchsorted(ends, bounds[:-1], right=True)
        expected = torch.stack(
            (owners, bounds[:-1] - (ends - steps)[owners], bounds[:-1], bounds[1:]), dim=1
        )
        assert torch.equal(plan[:, :4], expected)
        assert (plan[:, PLAN_LIVE_KEYS] == requests.sum()).all()
    assert len(cache) == 3

    lens.fill_(2048)
    empty = scan_plan(lens, 4, 76, table, 4, 64)
    assert (empty[:, 0] == len(requests)).all()
    assert not empty[:, 1:4].any()
    assert not empty[:, PLAN_BLOCK_IDS:PLAN_LIVE_KEYS].any()


@pytest.mark.parametrize("batch,ctx", [(64, 8192), (32, 32768)])
@pytest.mark.parametrize("inline", [False, True])
def test_floodgate_q4_replay(
    blackwell: torch.device, batch: int, ctx: int, inline: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Replay the same producer and consumer as requests finish, including an empty scan."""
    device = blackwell
    gen = torch.Generator(device=device).manual_seed(166)
    runner = FloodgateScanRunner
    clusters = min(runner.cta_pairs(), 76)
    rows, cap, page = batch * 4, 8192, 64
    pages = math.ceil(max(ctx, 8500) / page)
    # Share a small pool of index pages but use distinct, permuted MLA pages per request.
    idx_bt = torch.arange(pages, device=device, dtype=torch.int32).repeat(batch, 1)
    mla_bt = torch.randperm(batch * pages, device=device, dtype=torch.int32, generator=gen).view(
        batch, pages
    )
    packed = torch.empty(pages, page * 132, dtype=torch.uint8, device=device)
    keys = torch.randn(pages, page * 128, device=device, generator=gen) * 0.5
    packed[:, : page * 128] = keys.to(torch.float8_e4m3fn).view(torch.uint8)
    packed[:, page * 128 :].view(torch.float32).uniform_(0.5, 1, generator=gen)
    idx_kv = packed.view(-1, page, 1, 132)
    iq = (torch.randn(rows, 64, 128, device=device, generator=gen) * 8).to(torch.float8_e4m3fn)
    iw = torch.randn(rows, 64, device=device, generator=gen)
    ref_q, ref_w = rescale_fp8_tokens(iq, iw, w_dtype=torch.float16)
    q = iq.new_empty(rows, 128, 576)
    pool = iq.new_empty(1, 576)
    out = iq.new_empty((rows, 128, 512), dtype=torch.bfloat16)
    requests = idx_bt.new_full((batch,), ctx)
    offsets = torch.arange(-3, 1, device=device, dtype=torch.int32)
    lens = idx_bt.new_empty(rows)
    scores = runner.scores_buffer(rows, pages * page, device)
    monkeypatch.setattr(runner, "scores_buffer", Mock(return_value=scores))
    cache = {}
    clear = idx_bt.new_empty(rows, 288)
    first, cached, reference = [runner.scratch(rows, cap, device) for _ in range(3)]

    def scan(buffers: tuple[torch.Tensor, torch.Tensor], *, prepare: bool = False) -> None:
        lists, states = buffers
        lists.fill_(-1)
        diagnostic = buffers is reference
        if diagnostic:
            idx_q, idx_w = ref_q, ref_w
        elif inline:
            idx_q, idx_w = iq, iw
        else:
            idx_q, idx_w = rescale_fp8_tokens(
                iq, iw, w_dtype=torch.float16, clear=states, request_lens=requests
            )
        runner.run(
            q,
            pool,
            mla_bt,
            idx_q,
            idx_w,
            None,
            idx_kv,
            idx_bt,
            lens,
            out,
            1.0,
            cap,
            lists=lists,
            states=states,
            sample_z=0.5,
            rows_per_request=4,
            scan_rows=4,
            max_clusters=clusters,
            mla_block_scale=2,
            mla_block_offset=1,
            pdl=True,
            scan_plan_cache=None if diagnostic else cache,
            inline_rescale=inline and not diagnostic,
            score_short_rows=diagnostic,
            states_cleared=not inline and not diagnostic,
            clear_states=clear if inline and not diagnostic else None,
            request_lens=requests if prepare else None,
        )

    def step() -> None:
        scan(first, prepare=True)
        scan(cached)

    step()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    cases = [[ctx] * batch]
    if batch == 64:
        cases.extend([[8500] * 47 + [pad] * 17 for pad in (4, 1)])
        cases.append([8500] + [4] * 40 + [2112, 2049, 2048] + [8500] * 20)
        cases.append([1, 4, 1024, 2048] * 16)
    for lengths in cases:
        requests.copy_(requests.new_tensor(lengths))
        expected_lens = (requests[:, None] + offsets).clamp_min(0).flatten()
        direct = (requests <= 2112).repeat_interleave(4)
        lens.copy_(expected_lens)
        scan(reference)
        ref_lists, ref_states = reference
        expected_plan = scan_plan(lens, 4, clusters, idx_bt, 4, page, 2112)
        scores.fill_(torch.nan)
        lens.fill_(-1)
        clear.fill_(-1)
        plan = next(iter(cache.values()))
        plan.fill_(-1)
        graph.replay()
        assert torch.equal(lens, expected_lens)
        assert torch.equal(plan[:, : PLAN_LIVE_KEYS + 1], expected_plan[:, : PLAN_LIVE_KEYS + 1])
        if inline:
            assert not clear.any()
        assert torch.isnan(scores[direct]).all()
        positions = torch.arange(2112, dtype=torch.int32, device=device)
        blocks = mla_bt.repeat_interleave(4, dim=0)[direct][:, positions // page]
        ids = (blocks * 2 + 1) * page + positions % page
        ids.masked_fill_(positions >= expected_lens[direct, None], -1)
        for lists, states in (first, cached):
            assert torch.equal(states[~direct], ref_states[~direct])
            counts = ref_states[~direct, 0]
            assert torch.equal(
                _checked_lists(lists[~direct], counts), _checked_lists(ref_lists[~direct], counts)
            )
            assert torch.equal(states[direct, 0], expected_lens[direct])
            assert not states[direct, 1:].any()
            assert torch.equal(
                _checked_lists(lists[direct, :2112], expected_lens[direct]),
                ids.sort(descending=True).values,
            )
            assert (lists[direct, 2112:] == -1).all()


@pytest.mark.parametrize(
    "heads,idx_heads,rpr", [(96, 32, 1), (128, 64, 1), (64, 32, 4), (128, 64, 4)]
)
def test_floodgate_multirow_publication(
    blackwell: torch.device, heads: int, idx_heads: int, rpr: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check full and partial publication batches against independently released warp counts."""
    rows, cap = 256, 8704
    requests = rows // rpr
    paired = rpr == 4 and heads == 64
    runner = FloodgateScanRunner
    # Reuse one request's K pages and vary the causal boundaries. Two clusters
    # force multiple publication batches, split requests and gaps of direct rows.
    inp = _make_decode_inputs(1, rpr, cap, heads, idx_heads, device=blackwell)
    table = inp.idx_bt.repeat(requests, 1)
    last = table.new_tensor([8192, 2112, 2113, 1, 2049, 2048, 8500, 4097]).repeat(requests // 8)
    last[-1] = 8192  # Shift the cluster boundary into the next request.
    offsets = torch.arange(1 - rpr, 1, device=table.device, dtype=torch.int32)
    lengths = (last[:, None] + offsets).clamp_min(0).flatten()
    q = inp.q.new_empty((rows, heads, 576))
    out = q.new_empty((rows, heads, 512), dtype=torch.bfloat16)
    iq = inp.iq.repeat(requests, 1, 1)
    iw = inp.iw.repeat(requests, 1)
    scores = runner.scores_buffer(rows, cap, table.device)
    monkeypatch.setattr(runner, "scores_buffer", Mock(return_value=scores))

    def scan(aggregate: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        lists, states = runner.scratch(rows, cap, table.device)
        lists.fill_(-1)
        scores.fill_(torch.nan)
        runner.run(
            q,
            inp.kv_pool,
            table,
            iq,
            iw,
            None,
            inp.idx_kv,
            table,
            lengths,
            out,
            inp.scale,
            cap,
            lists=lists,
            states=states,
            rows_per_request=rpr,
            scan_rows=rpr,
            pair_rows=paired,
            sample_z=0.5,
            max_clusters=2,
            list_gates=aggregate,
            local_scores=False,
            aggregate_scored=aggregate,
            scan_plan_cache={},
        )
        return scores.view(torch.int16).clone(), states, _checked_lists(lists, states[:, 0], paired)

    reference = scan(False)
    actual = scan(True)
    for got, expected in zip(actual, reference, strict=True):
        assert torch.equal(got, expected)


@pytest.mark.parametrize("rpr", [1, 4])
def test_floodgate_windowed_ties(
    blackwell: torch.device, rpr: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check every state word and list entry with signed-zero gates and unsampled NaNs."""
    runner = FloodgateScanRunner
    device = blackwell
    rows, length, capacity = 256, 8192, 163840
    scratch = runner.scores_buffer(rows, capacity, device)
    monkeypatch.setattr(runner, "scores_buffer", Mock(return_value=scratch))
    inp = _make_decode_inputs(1, rpr, length, 128, 64, device=device)
    if runner.cta_pairs() < 38:
        pytest.skip("Requires 38 resident CTA pairs")
    table = inp.idx_bt.repeat(rows // rpr, 1)
    table = torch.nn.functional.pad(table, (0, (capacity - length) // 64), value=-1)
    lens = length - torch.arange(rows, device=device, dtype=torch.int32) % 4
    if rpr == 4:
        lens = lens.view(-1, 4).flip(1).flatten()
    # A unit dot product with one nonzero weight reproduces the FP16 scales.
    iq = torch.zeros(rows, 64, 128, device=device)
    iq[:, 0, 0] = 1
    iw = iq[:, :, 0].half().contiguous()
    packed = inp.idx_kv.flatten(1)
    packed[:, : 64 * 128].fill_(0x38)  # E4M3 1.0
    pos = torch.arange(length, device=device)
    sample = pos % 128 // 16 == 4
    scale = torch.tensor([0.0, -0.0, -1.0, float("nan"), 1.0, -1.0, 0.0, 1.0], device=device)
    score = scale.repeat(length // 8)
    # The 264th sample is +0 and the 265th is -0 in the ordered FP16 histogram.
    score[sample] = torch.tensor([1.0] * 263 + [0.0] + [-0.0] * 760, device=device)
    packed[:, 64 * 128 :].view(torch.float32).copy_(score.view(-1, 64))
    lists, states = runner.scratch(rows, length, device)
    lists.fill_(-1)
    runner.run(
        inp.q.new_empty((rows, 128, 576)),
        inp.kv_pool,
        table,
        iq.to(torch.float8_e4m3fn),
        iw,
        None,
        inp.idx_kv,
        table,
        lens,
        iq.new_empty((rows, 128, 512), dtype=torch.bfloat16),
        1.0,
        length,
        lists=lists,
        states=states,
        sample_z=0.5,
        rows_per_request=rpr,
        scan_rows=rpr,
        max_clusters=38,
        max_row_len=capacity,
        local_scores=False,
        scan_plan_cache={},
    )
    valid = pos[None, :] < lens[:, None]
    keep = valid & (score >= 0)
    expected = torch.zeros_like(states)
    expected[:, 0] = keep.sum(1)
    expected[:, 2] = 8 * 32
    expected[:, 4] = (lens != length).int() * 0x8000
    expected[:, 3] = 0x10000 | expected[:, 4]
    expected[:, 32 + 0xBC] = 263
    expected[:, 32 + 0x80] = 1
    expected[:, 32 + 0x7F] = 760
    assert torch.equal(states, expected)
    ids = torch.where(keep, pos.int(), -1)
    assert torch.equal(_checked_lists(lists, expected[:, 0]), ids.sort(descending=True).values)
    actual = scratch[:, :length]
    ref = score.half().expand_as(actual)
    assert torch.equal(actual.isnan() & valid, ref.isnan() & valid)
    finite = valid & ~ref.isnan()
    assert torch.equal(actual.view(torch.int16)[finite], ref.view(torch.int16)[finite])


def test_floodgate_direct_pairs(blackwell: torch.device) -> None:
    """A Q2 union belongs to the even query, with the final key exclusive to its peer."""
    inp = _make_decode_inputs(2, 4, 2048, 64, 32, device=blackwell)
    lens = inp.kv_lens
    lens[:4] = lens.new_tensor([-2, -1, 0, 1])
    out = inp.q.new_empty((8, 64, 512), dtype=torch.bfloat16)
    args = inp.args(out, 1024)
    lists, states = FloodgateScanRunner.scratch(8, 1024, blackwell)
    lists.fill_(-1)
    FloodgateScanRunner.run(
        *args,
        lists=lists,
        states=states,
        rows_per_request=4,
        scan_rows=2,
        pair_rows=True,
    )
    assert not states[1::2].any()
    assert torch.equal(states[::2, 0], lens[1::2].clamp_min(0))
    for row in (2, 4, 6):
        length = int(lens[row + 1])
        ids = torch.arange(length, dtype=torch.int32, device=lens.device) + (row // 4) * 2048
        ids |= 3 << 29
        ids[-1] ^= 1 << 29
        union = lists[row : row + 2].flatten()
        assert torch.equal(union[:length].sort().values, ids.sort().values)
        assert (union[length:] == -1).all()

    # One member of the second pair has no keys, but its peer reads a large value.
    inp.q.view(torch.uint8).zero_()
    inp.kv_pool.view(torch.uint8).fill_(0x70)  # E4M3 128
    out.fill_(torch.nan)
    VarlenSparseMlaDecodeRunner.run(
        *inp.attention_args(out, 1024),
        lists=lists,
        states=states,
        rows_per_request=4,
        scan_rows=2,
        pair_rows=True,
        attend_only=True,
    )
    ref = _reference_sparse_mla(inp.q, inp.kv_pool, lists, states[:, 0], inp.scale, pair_rows=True)
    assert (out[lens <= 0] == 0).all()
    torch.testing.assert_close(out[lens > 0].float(), ref[lens > 0], rtol=0.005, atol=0)


@pytest.mark.parametrize("count", [1, 2, 3, 24, 61])
@pytest.mark.cpu_only
def test_floodgate_state_ring(count: int) -> None:
    """Simulate eager warmup and fixed-pointer graph replay, including the last-to-first edge."""
    owner = object()
    layers = []
    for i in range(count):
        for shared in (False, True):
            mla = SimpleNamespace(
                pp_mapping=owner,
                layer_idx=2 * i + int(shared),
                num_hidden_layers=2 * count,
                mqa=SimpleNamespace(indexer=None if shared else SimpleNamespace(n_heads=32)),
            )
            fg.register_layer(mla)
            if shared:
                assert not hasattr(mla, "_floodgate_selector")
            else:
                fg.register_layer(mla)
                layers.append(mla)

    draft = SimpleNamespace(
        pp_mapping=owner, layer_idx=2 * count, num_hidden_layers=2 * count, mqa=layers[0].mqa
    )
    fg.register_layer(draft)
    assert not hasattr(draft, "_floodgate_selector")
    assert layers[0]._floodgate_selector[0].selectors == count

    def capture(rows: int) -> list:
        bindings = []
        for index, layer in enumerate(layers):
            lists, active, retired, ring = fg._scratch_ring(
                layer, rows, torch.device("cpu"), 128, inline_rescale=True
            )
            bindings.append((lists, active, retired))
            if ring is not None:
                assert ring.states.shape[0] == 2 + count % 2
                ring.next_index = (index + 1) % count
        return bindings

    def step(bindings: list, epoch: int) -> None:
        previous = bindings[-1][1]
        for i, (lists, active, retired) in enumerate(bindings):
            assert lists.data_ptr() == bindings[0][0].data_ptr()
            if count == 1:
                assert retired is None
                # The single-selector path invokes run with states_cleared=False.
                active.zero_()
            else:
                assert retired.data_ptr() == previous.data_ptr() != active.data_ptr()
                if i or epoch:
                    assert torch.all(retired == (epoch * count + i))
                retired.zero_()
            assert not active.any()
            active.fill_(epoch * count + i + 1)
            # A shared K2 consumes the same selection and cannot advance the ring.
            assert torch.all(active == (epoch * count + i + 1))
            previous = active

    warm = capture(4)
    step(warm, 0)
    step(capture(8), 0)
    bindings = capture(4)
    assert len({active.data_ptr() for _, active, _ in bindings}) == (
        1 if count == 1 else 2 + count % 2
    )
    for epoch in range(1, 4):
        step(bindings, epoch)
    step(capture(4), 4)
    if count > 1:
        # A partial eager pass must not poison the next complete forward.
        _, active, _, _ = fg._scratch_ring(
            layers[0], 4, torch.device("cpu"), 128, inline_rescale=True
        )
        active.fill_(-1)
        step(capture(4), 0)

    other = SimpleNamespace(pp_mapping=owner, layer_idx=0, mqa=layers[0].mqa)
    fg.register_layer(other)
    assert other._floodgate_selector[0] is not layers[0]._floodgate_selector[0]
    assert layers[-1]._floodgate_selector[0].selectors == count


@pytest.mark.cpu_only
def test_cold_capture_does_not_cache_scratch(monkeypatch: pytest.MonkeyPatch) -> None:
    """A graph-private allocation must never become the next graph's eager scratch."""
    layer = SimpleNamespace(pp_mapping=object(), layer_idx=0, mqa=SimpleNamespace(indexer=object()))
    fg.register_layer(layer)
    fg.register_layer(SimpleNamespace(pp_mapping=layer.pp_mapping, layer_idx=1, mqa=layer.mqa))
    device = torch.device("cuda")
    lists = Mock(is_cuda=True)
    monkeypatch.setattr(torch, "empty", Mock(return_value=lists))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    _, active, retired, _ = fg._scratch_ring(layer, 4, device, 128, inline_rescale=True)
    assert active is lists.new_empty.return_value and retired is None
    assert not layer._floodgate_selector[0].buffers


@pytest.mark.parametrize("n", [2, 4])
@pytest.mark.cpu_only
def test_floodgate_pair_rows_threshold(n: int) -> None:
    assert not FloodgateScanRunner.default_pair_rows(64, 1, 0, 8, 16)
    for rows in (16 - n, 16):
        for scan_rows in (0,) if n == 2 else (0, n):
            assert FloodgateScanRunner.default_pair_rows(64, n, scan_rows, 8, rows) == (rows >= 16)
            assert not FloodgateScanRunner.default_pair_rows(128, n, scan_rows, 8, rows)


@pytest.mark.parametrize(
    "dtype,idx_heads,rpr,paired,pdl",
    [
        (torch.float32, 64, 1, False, True),
        (torch.float16, 64, 4, False, False),
        (torch.bfloat16, 32, 4, True, True),
        (torch.float32, 32, 2, False, True),
    ],
)
def test_floodgate_inline_rescale(
    blackwell: torch.device,
    dtype: torch.dtype,
    idx_heads: int,
    rpr: int,
    paired: bool,
    pdl: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compare both the plan-producing and plan-consuming kernels with standalone rescaling."""
    # One cluster forces wraps of the three SMEM item slots, and two chunks per row.
    batch, length, cap = 5, 4352, 8192
    heads = 64 if idx_heads == 32 else 128
    inp = _make_decode_inputs(batch, rpr, length, heads, idx_heads, device=blackwell)
    rows = inp.q.shape[0]
    q = inp.q
    device = blackwell
    gen = torch.Generator(device=device).manual_seed(182)
    raw = torch.randn((rows, idx_heads + 1, 128), generator=gen, device=device)
    raw *= torch.rand((rows, idx_heads + 1, 1), generator=gen, device=device) * 110
    raw[:, 0] = 448
    raw[:, 1, :8] = torch.arange(8, device=device) * (2**-9)
    raw[:, 2] = 0
    iq = raw.clamp(-448, 448).to(torch.float8_e4m3fn)[:, :-1]
    assert not iq.is_contiguous()
    iw = torch.randn((rows, idx_heads), generator=gen, device=device).to(dtype)
    iw[0, 0] = 65504
    if idx_heads == 64:
        iq[1].view(torch.uint8).zero_()
        # The two half-ULPs must not change the unit. Keep head zero visible in the scores.
        iq[1, 0].view(torch.uint8).fill_(0x30)
        iw[1].zero_()
        iw[1, 0] = 1
        iw[1, 16] = iw[1, 48] = 2**-24
    runner = FloodgateScanRunner
    out = q.new_empty((rows, heads, 512), dtype=torch.bfloat16)
    lists, states = runner.scratch(rows, cap, device)
    ref_q, ref_w = rescale_fp8_tokens(iq.contiguous(), iw, w_dtype=torch.float16, clear=states)
    assert not torch.equal(ref_q.view(torch.uint8), iq.view(torch.uint8))
    lengths = inp.kv_lens
    table = inp.idx_bt
    scores = runner.scores_buffer(rows, length, device)
    monkeypatch.setattr(runner, "scores_buffer", Mock(return_value=scores))
    cache = {}
    poison = 0x5A5A5A5A
    guard = torch.full((rows * 288 + 8,), poison, device=device, dtype=torch.int32)
    clear = guard[4:-4].view(rows, 288)
    actual_lens = lengths.clone() if rpr == 1 else torch.zeros_like(lengths)
    request_lens = actual_lens if rpr == 1 else lengths[rpr - 1 :: rpr].contiguous()

    def scan(inline: bool, first: bool = False) -> None:
        lists.fill_(-1)
        scores.zero_()
        runner.run(
            q,
            inp.kv_pool,
            table,
            iq if inline else ref_q,
            iw if inline else ref_w,
            None,
            inp.idx_kv,
            table,
            actual_lens if inline else lengths,
            out,
            inp.scale,
            cap,
            lists=lists,
            states=states,
            states_cleared=True,
            max_clusters=1,
            rows_per_request=rpr,
            scan_rows=rpr,
            sample_z=0.5,
            pdl=pdl,
            pair_rows=paired,
            scan_plan_cache=cache if inline else {},
            inline_rescale=inline,
            local_scores=False,
            clear_states=clear if inline else None,
            request_lens=request_lens if first else None,
        )

    scan(False)
    expected = (
        scores.view(torch.int16).clone(),
        states.clone(),
        _checked_lists(lists, states[:, 0], paired),
    )
    ref_plan = scan_plan(lengths, rpr, 1, table, rpr, 64)

    def check() -> None:
        assert not clear.any() and (guard[:4] == poison).all() and (guard[-4:] == poison).all()
        assert torch.equal(actual_lens, lengths)
        assert torch.equal(scores.view(torch.int16), expected[0])
        assert torch.equal(states, expected[1])
        assert torch.equal(_checked_lists(lists, expected[1][:, 0], paired), expected[2])
        assert len(cache) == 1
        plan = next(iter(cache.values()))
        assert torch.equal(plan[:, : PLAN_LIVE_KEYS + 1], ref_plan[:, : PLAN_LIVE_KEYS + 1])

    for first in (True, False):
        states.zero_()
        clear.fill_(poison)
        scan(True, first)
        check()

    if paired:
        # Replay the producer at fixed addresses with all its outputs poisoned.
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            scan(True, True)
        for _ in range(2):
            states.zero_()
            clear.fill_(poison)
            actual_lens.fill_(-1)
            next(iter(cache.values())).fill_(-1)
            graph.replay()
            check()


@pytest.mark.parametrize("mode", ["inline", "serial", "overlap"])
@pytest.mark.cpu_only
def test_scan_plan_cache(monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    """Exercise both forward schedules and the direct runner with one plan per step."""
    from tensorrt_llm._torch.attention.kernels.blackwell.floodgate import fp8_shift
    from tensorrt_llm._torch.modules import multi_stream_utils

    inline = mode == "inline"
    overlap = mode == "overlap"
    fork = Mock(side_effect=lambda main, aux, *_: (main(), aux()))
    monkeypatch.setattr(multi_stream_utils, "maybe_execute_in_parallel", fork)
    monkeypatch.setattr(multi_stream_utils, "do_multi_stream", lambda: overlap)

    monkeypatch.setenv("TRTLLM_ENABLE_PDL", "1")
    monkeypatch.setattr(FloodgateScanRunner, "cta_pairs", lambda device: 76)
    planner = Mock(return_value=torch.empty((76, PLAN_WORDS), dtype=torch.int32, device="cpu"))
    monkeypatch.setattr(scan_fp8, "scan_plan", planner)

    def simulate_scan(*args, **kwargs) -> None:
        if kwargs["scan_plan_cache"] is not None:
            key, plan = FloodgateScanRunner._planned(
                kwargs["scan_plan_cache"],
                args[8],
                rows,
                4,
                76,
                args[7],
                4,
                64,
                prepare_step=kwargs["request_lens"] is not None,
            )
            kwargs["scan_plan_cache"][key] = plan

    scan = Mock(side_effect=simulate_scan)
    monkeypatch.setattr(FloodgateScanRunner, "run", scan)
    attend = Mock()
    monkeypatch.setattr(VarlenSparseMlaDecodeRunner, "run", attend)
    batch, heads, idx_heads = (
        (16, 48, 32) if inline else (32, 128, 64) if overlap else (64, 128, 64)
    )
    rows = batch * 4
    q = torch.empty(rows, heads, 192, device="cpu", dtype=torch.bfloat16)
    out = q.new_empty(rows, heads, 128)
    padded = idx_heads if overlap else idx_heads + 1
    iq = q.new_empty(rows + 2, padded, 128, dtype=torch.float8_e4m3fn)[:, :idx_heads]
    iw = q.new_empty(rows + 2, idx_heads, dtype=torch.float32)
    rescale = Mock(return_value=(iq[2:].contiguous(), iw[2:].half()))
    monkeypatch.setattr(fp8_shift, "rescale_fp8_tokens", rescale)
    table = q.new_zeros((batch, 64), dtype=torch.int32)
    manager = SimpleNamespace(
        tokens_per_block=64,
        max_seq_len=4096,
        get_primary_pool_page_index_params=lambda layer: (2, layer),
        get_indexer_k_cache_buffers=lambda _: q.new_empty(1, 64, 1, 132, dtype=torch.uint8),
    )
    md = SimpleNamespace(
        is_cuda_graph=True,
        num_seqs=batch,
        num_generations=batch,
        num_contexts=0,
        num_ctx_tokens=2,
        kv_cache_manager=manager,
        kv_lens_cuda=table.new_full((batch,), 4096),
        indexer_k_cache_block_offsets=table,
        _cached_block_table_gen=table,
        _cached_pool_view=iq.new_empty(128, 576),
        _ensure_pool_view_cached=lambda: None,
    )
    cache = fg._scan_plan_cache(md)
    assert cache == {}

    md.mla_cu_q_rows = table.new_full((batch + 4,), -1)
    md.mla_cu_kv_seqlens = table.new_full((batch + 4,), -2)
    md._mla_scheduler_buffers_valid = False

    def rope(*args: object, **kwargs: bool) -> None:
        assert not planner.called
        assert not md._mla_scheduler_buffers_valid
        for view, buf in zip(args[4:6], (md.mla_cu_q_rows, md.mla_cu_kv_seqlens)):
            assert isinstance(view, torch.Tensor) and view.shape == (batch + 1,)
            assert view.data_ptr() == buf.data_ptr()
        assert kwargs == dict(precomputed_cu_seqlens=True, precomputed_fmha_scheduler=True)

    mqa = SimpleNamespace(
        indexer=SimpleNamespace(layer_idx=0, index_topk=2048, n_heads=idx_heads),
        get_local_layer_idx=lambda _: 0,
        mla_rope_generation=rope,
    )
    mla = SimpleNamespace(
        mqa=mqa,
        num_heads_tp=heads,
        num_heads_tp_cp=heads,
        qk_head_dim=192,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        kv_lora_rank=512,
        v_head_dim=128,
        softmax_scale=1.0,
        k_b_proj_trans=q,
        _locality_domain_k_b_proj_trans_shards=None,
        _bmm_bf16_out=Mock(),
        v_b_proj=q.new_empty((heads, 512, 128)),
        _locality_domain_v_b_proj_shards=None,
        pp_mapping=object(),
        aux_stream=object(),
        ln_events=(object(), object()),
    )
    intermediates = (iq, None, None, iw, None)
    stack = [SimpleNamespace(**vars(mla), layer_idx=i) for i in range(2)]
    for member in stack:
        fg.register_layer(member)
    for layer, mla in enumerate(stack):
        mqa.indexer.layer_idx = layer
        fg.forward_generation(mla, q, md, out, None, intermediates)
        assert mla._bmm_bf16_out.call_args.args[1] is mla.v_b_proj
        assert mla._bmm_bf16_out.call_args.args[3].data_ptr() == out.data_ptr()
        assert fork.call_count == (layer + 1 if overlap else 0)
        assert scan.call_args.kwargs["scan_plan_cache"] is cache
        assert not scan.call_args.kwargs["pair_rows"]
        assert scan.call_args.kwargs["inline_rescale"] == inline
        assert (scan.call_args.kwargs["request_lens"] is not None) == (layer == 0)
        if inline:
            rescale.assert_not_called()
            assert scan.call_args.kwargs["clear_states"] is not None
            assert scan.call_args.args[3].data_ptr() == iq[2:].data_ptr()
            assert scan.call_args.args[4].data_ptr() == iw[2:].data_ptr()
        else:
            assert rescale.call_count == layer + 1
            assert rescale.call_args.kwargs["pdl"] == (not overlap)
            if overlap:
                passed_lens = rescale.call_args.kwargs["request_lens"]
                assert passed_lens.data_ptr() == md.kv_lens_cuda.data_ptr()
                assert rescale.call_args.kwargs["topk"] == 2112
            assert scan.call_args.kwargs["topk"] == 2048
            assert rescale.call_args.kwargs["clear"] is scan.call_args.kwargs["states"]
            assert rescale.call_args.args[0].is_contiguous()
            assert scan.call_args.args[3] is rescale.return_value[0]
            assert scan.call_args.args[4] is rescale.return_value[1]
        assert attend.call_args.kwargs["attend_epoch"] == 0
        active = scan.call_args.kwargs["states"]
        shared = SimpleNamespace(**vars(mla))
        shared.mqa = SimpleNamespace(indexer=None, get_local_layer_idx=lambda _: 1)
        fg.run(shared, md, None, iq.new_empty(rows, heads, 576))
        assert scan.call_count == layer + 1
        assert attend.call_args.kwargs["states"] is active
        assert attend.call_args.args[1].data_ptr() == md._cached_pool_view[64:].data_ptr()
        assert attend.call_args.kwargs["attend_epoch"] == 1
        # Use the actual runner's key with the exact inputs forwarded to K1.
        FloodgateScanRunner.plan_scan(cache, scan.call_args.args[8], rows, table, 64, 4, 4)
    assert len(cache) == 1 and not planner.called
    md._group_remap_batched = {}
    DSAtrtllmAttentionMetadata._invalidate_pool_view_cache(md)
    assert fg._scan_plan_cache(md) == {} and fg._scan_plan_cache(md) is not cache
    single = SimpleNamespace(**vars(mla))
    del single._floodgate_selector
    fg.run(single, md, intermediates, iq.new_empty(rows, heads, 576))
    assert scan.call_args.kwargs["clear_states"] is None
    assert scan.call_args.kwargs["scan_plan_cache"] is fg._scan_plan_cache(md)
    assert rescale.call_count == {"inline": 0, "overlap": 2, "serial": 3}[mode]
    if overlap:
        monkeypatch.setattr(multi_stream_utils, "do_multi_stream", lambda: False)
        assert not fg._overlap_rescale(mla, md, rows, intermediates)
    monkeypatch.setenv("TRTLLM_ENABLE_PDL", "0")
    assert not fg._pdl()
    monkeypatch.setenv("TRTLLM_ENABLE_PDL", "1")
    assert fg._pdl()


@pytest.mark.cpu_only
def test_opt_in_disabled_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """Floodgate must be opt-in and disabled by default."""
    monkeypatch.delenv(fg.FLOODGATE_ENV, raising=False)
    assert not fg.enabled()
    model = SimpleNamespace(max_seq_len=131072, spec_config=SimpleNamespace(tokens_per_gen_step=4))
    capacities = dict(
        max_batch_size=64, max_num_tokens=1024, max_seq_len=4096, enable_cuda_graph=True
    )
    assert fg.workspace_bytes(model, **capacities) == 0
    layer = SimpleNamespace(mqa=SimpleNamespace(indexer=object()))
    fg.register_layer(layer)
    assert not fg.applies(layer, Mock(), Mock())
    monkeypatch.setenv(fg.FLOODGATE_ENV, "1")
    assert fg.enabled()
    assert fg.workspace_bytes(model, **capacities) == 0
    assert not fg.applies(layer, Mock(), Mock())


@pytest.mark.parametrize(
    "heads,idx_heads,num_reqs,rpr,ctx,pair_rows",
    [
        (128, 64, 1, 1, 4096, False),
        (128, 64, 32, 1, 8192, False),
        (128, 64, 128, 1, 4096, False),
        pytest.param(128, 64, 2, 4, 32768, False, id="dm3_2x32k"),
        (128, 64, 8, 4, 8192, False),
        (128, 64, 64, 4, 8192, False),
        (64, 32, 4, 1, 8192, False),
        (64, 32, 16, 4, 8192, True),
        pytest.param(64, 32, 8, 4, 32768, True, id="gm3_8x32k"),
        pytest.param(64, 32, 8, 4, 16384, True, id="gm3_8x16k"),
        pytest.param(64, 32, 64, 4, 8192, True, id="gm3_64x8k"),
        # Dense short-context path (no sample gate below 2113 keys)
        (128, 64, 4, 1, 1024, False),
    ],
)
def test_floodgate_matches_reference(
    blackwell: torch.device,
    heads: int,
    idx_heads: int,
    num_reqs: int,
    rpr: int,
    ctx: int,
    pair_rows: bool,
) -> None:
    """Kernel 1 (scan_only) + Kernel 2 (attend_only) match PyTorch variable-K sparse MLA."""

    device = blackwell
    inp = _make_decode_inputs(num_reqs, rpr, ctx, heads, idx_heads, device=device)
    rows = inp.q.shape[0]
    k_cap = 8192
    topk = 2048
    stride = 8
    lists, states = FloodgateScanRunner.scratch(rows, k_cap, device)
    states.zero_()
    out = torch.empty((rows, heads, 512), dtype=torch.bfloat16, device=device)

    threshold = fg.WIDE_SCAN_TOKENS_32 if idx_heads <= 32 else fg.WIDE_SCAN_TOKENS_64
    # Exercise the four-way helper schedule below the wide-scan threshold.
    four_way = rpr == 4 and num_reqs == 2 and not pair_rows
    scan_rows = rpr if rpr == 4 and (four_way or num_reqs * ctx >= threshold) else 0
    paired_split = pair_rows and num_reqs == 8 and ctx == 16384
    paired_multi_wave = pair_rows and num_reqs == 64
    mla = SimpleNamespace(softmax_scale=inp.scale)
    md = SimpleNamespace(_cached_block_table_gen=inp.idx_bt)
    sel = fg.run_scan_only(
        mla,
        md,
        inp.q,
        inp.kv_pool,
        inp.iq,
        inp.iw,
        inp.idx_kv,
        inp.idx_bt,
        inp.kv_lens,
        out,
        lists,
        states,
        rows=rows,
        n=rpr,
        topk=topk,
        stride=stride,
        z=0.5,
        scan_rows=scan_rows,
        pair_rows=pair_rows,
        block_scale=1,
        block_offset=0,
        max_len=ctx,
        scan_plan_cache={} if four_way or paired_split or paired_multi_wave else None,
    )
    assert sel.pair_rows == (pair_rows and ctx <= 2 * k_cap)
    pair_rows = sel.pair_rows
    fg.run_attend_only(mla, md, inp.q, inp.kv_pool, out, sel)
    torch.cuda.synchronize()

    if four_way and VarlenSparseMlaDecodeRunner.cta_pairs() == 76:
        config = VarlenSparseMlaDecodeRunner.switches
        assert (
            not config["q_by_k_loader"] and config["sc_helpers"] and config["sc_helper_group"] == 4
        )
    if paired_split and VarlenSparseMlaDecodeRunner.cta_pairs() == 76:
        config = VarlenSparseMlaDecodeRunner.switches
        assert scan_rows == 0 and sel.att_scan_rows == 2
        assert config["pair_rows"] and config["split_combine"]
        assert not (config["sc_helpers"] or config["split_combine_tmem"])
    if paired_multi_wave and VarlenSparseMlaDecodeRunner.cta_pairs() == 76:
        config = VarlenSparseMlaDecodeRunner.switches
        assert config["pair_rows"] and config["num_heads"] == 128
        assert config["k_cap"] == 8192
        assert config["kv_inplace"] and config["kv_stages"] == 5
        assert config["q_first"] and not config["q_by_k_loader"]
        assert not (config["stream_k"] or config["sk_kept"] or config["split_combine"])

    cnts = sel.states[:, 0].contiguous()
    assert cnts.is_contiguous() and cnts.shape == (rows,) and cnts.dtype == torch.int32
    active = cnts[::2] if pair_rows else cnts
    assert (active > 0).all() and (active <= k_cap * (2 if pair_rows else 1)).all()
    if ctx <= 2048:
        assert torch.equal(active, inp.kv_lens[1::2].clamp_min(0) if pair_rows else inp.kv_lens)

    # Verify accuracy against PyTorch FP32 reference over the exact variable-length selection lists
    # Include the last two pool lists for paired batches spanning multiple waves.
    check = slice(-16, None) if paired_multi_wave else slice(rows if paired_split else 16)
    ref = _reference_sparse_mla(
        inp.q[check],
        inp.kv_pool,
        lists[check],
        cnts[check],
        inp.scale,
        pair_rows=pair_rows,
    )
    assert torch.isfinite(out).all()
    actual = out[check].float().flatten(1)
    expected = ref.flatten(1)
    cosine = torch.nn.functional.cosine_similarity(actual, expected)
    assert (cosine > 0.999).all()
    assert ((actual - expected).norm(dim=1) < 0.05 * expected.norm(dim=1)).all()


@pytest.mark.parametrize("heads,idx_heads,seed", [(128, 64, 77), (96, 32, 896), (48, 32, 848)])
def test_floodgate_cuda_graph_capture_and_replay(
    blackwell: torch.device, heads: int, idx_heads: int, seed: int
) -> None:
    """Check eager decode and capture/replay, including Kimi 96H and 48H."""
    device = blackwell
    rows = 8
    inp = _make_decode_inputs(rows, 1, 8192, heads, idx_heads, seed=seed, device=device)
    k_cap = 8192
    lists, states = FloodgateScanRunner.scratch(rows, k_cap, device)
    out_lat = torch.empty((rows, heads, 512), dtype=torch.bfloat16, device=device)

    args = inp.args(out_lat, k_cap)

    def _step() -> None:
        FloodgateScanRunner.run(*args, lists=lists, states=states, pdl=True, sample_z=0.5)
        VarlenSparseMlaDecodeRunner.run(
            *inp.attention_args(out_lat, k_cap),
            lists=lists,
            states=states,
            attend_only=True,
            attend_q_early=True,
            pdl=True,
            umma_ptx=True,
        )

    _step()
    torch.cuda.synchronize()
    assert ((states[:, 0] > 0) & (states[:, 0] <= k_cap)).all()
    eager_lat = out_lat.clone()
    ref_lat = _reference_sparse_mla(inp.q, inp.kv_pool, lists, states[:rows, 0], inp.scale)
    cos = torch.nn.functional.cosine_similarity(
        eager_lat.float().reshape(-1), ref_lat.reshape(-1), dim=0
    ).item()
    assert cos > 0.999, f"Floodgate CUDA Graph cosine too low: {cos}"

    out_lat.zero_()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        _step()
    g.replay()
    torch.cuda.synchronize()
    assert torch.allclose(out_lat.float(), eager_lat.float(), atol=1e-2, rtol=1e-2)
    if heads == 128:
        for length, value in ((0, 1.0), (129, 2.0)):
            inp.kv_lens.fill_(length)
            inp.kv_pool.copy_(torch.full_like(inp.kv_pool, value, dtype=torch.float32))
            out_lat.fill_(torch.nan)
            g.replay()
            assert (states[:, 0] == length).all()
            if length:
                ref = _reference_sparse_mla(inp.q, inp.kv_pool, lists, inp.kv_lens, inp.scale)
                torch.testing.assert_close(out_lat.float(), ref, rtol=0.005, atol=0)
            else:
                assert (out_lat == 0).all()


def test_floodgate_attention_only_replay(blackwell: torch.device) -> None:
    """The same helper epoch must be safe without an intervening selector."""
    runner = VarlenSparseMlaDecodeRunner
    if runner.cta_pairs() < 17:
        pytest.skip("Requires at least 17 resident CTA pairs")
    inp = _make_decode_inputs(1, 1, 128, 128, 64, device=blackwell)
    out = inp.q.new_empty((1, 128, 512), dtype=torch.bfloat16)
    lists, states = runner.scratch(1, 8192, blackwell)
    lists.zero_()
    states.zero_()
    states[0, 0] = 1

    def attend() -> None:
        runner.run(
            *inp.attention_args(out, 8192),
            lists=lists,
            states=states,
            attend_only=True,
            pair_rows=False,
        )

    attend()
    assert runner.switches["sc_helpers"]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        attend()
    for value in (1, 2, 4):
        inp.q.view(torch.uint8).zero_()
        inp.kv_pool.copy_(torch.full_like(inp.kv_pool, value, dtype=torch.float32))
        out.fill_(torch.nan)
        graph.replay()
        assert (out == value).all()


@pytest.mark.parametrize(
    "heads,pdl,kept",
    [
        (96, False, (1536, 1537, 2304, 2305)),
        (96, True, (2048, 2049, 2176, 2177)),
        (128, False, (1536, 1537, 2304, 2305)),
        (128, True, (2048, 2049, 2176, 2177)),
        # Two 128-head rows exceed the paired-lane limit even with enough idle CTAs.
        (128, True, (1152, 1153)),
        # A single 96-head row also checks the masked stores after the final real head.
        (96, True, (1153,)),
        (128, True, (1,)),
        # Only even CTAs publish for 64 heads. Exercise one, two, three and eight tiles.
        (64, True, (2150,)),
        (64, False, (1152, 1153)),
        (64, True, (2304, 2305)),
        (64, True, (0, 8192)),
    ],
)
def test_floodgate_helper_epochs(
    blackwell: torch.device, heads: int, pdl: bool, kept: tuple[int, ...]
) -> None:
    """Reuse both counter pairs twice and guard the physical padding beyond the last row."""

    device = blackwell
    counts = torch.tensor(kept, dtype=torch.int32, device=device)
    # An empty row still consumes a masked tile.
    tiles = ((counts + 127) // 128).clamp_min(1)
    per_split = (tiles + 8) // 9
    live = (tiles + per_split - 1) // per_split
    counter = live + ((live * live) << 16)
    expected = torch.stack((counter, counter if heads > 64 else torch.zeros_like(counter)), dim=1)
    rows, cap = counts.numel(), 8192
    runner = VarlenSparseMlaDecodeRunner
    # The helpers require at least 16 idle CTAs and at most 12 merge tasks per idle CTA.
    idle_ctas = 2 * (runner.cta_pairs() - 9 * rows)
    tasks = rows * (64 if heads == 64 else 128)
    if idle_ctas < 16 or tasks > 12 * idle_ctas:
        pytest.skip("Not enough idle clusters for nine-way split helpers")
    inp = _make_decode_inputs(rows, 1, cap, heads, 32, device=device)
    lists, states = FloodgateScanRunner.scratch(rows, cap, device)
    lists.copy_(torch.arange(rows * cap, dtype=torch.int32, device=device).view(rows, cap))
    states.zero_()
    states[:, 0] = counts
    control_states = states.clone()
    storage = torch.full((rows * heads + 32, 512), -123, device=device, dtype=torch.bfloat16)
    out = storage[:-32].view(rows, heads, 512)

    def attend(
        q: torch.Tensor,
        kv: torch.Tensor,
        epoch: int,
        result: torch.Tensor,
        counters: torch.Tensor,
        *,
        group: int | None = None,
    ) -> None:
        result.fill_(torch.nan)
        runner.run(
            q,
            kv,
            inp.kv_lens,
            result,
            inp.scale,
            cap,
            lists=lists,
            states=counters,
            sc_helper_group=group,
            attend_only=True,
            fresh_counters=True,
            pdl=pdl,
            attend_epoch=epoch,
            attend_q_early=epoch == 0,
            umma_ptx=True,
        )

    control = torch.empty_like(out)
    # The five layers share immutable indices but have different queries and KV payloads.
    gen = torch.Generator(device=device).manual_seed(43)
    for epoch in range(5):
        q = (torch.randn(rows, heads, 576, generator=gen, device=device) * 0.25).to(
            torch.float8_e4m3fn
        )
        kv = inp.kv_pool.view(torch.uint8).roll(epoch, 0).view(torch.float8_e4m3fn)
        attend(q, kv, epoch, out, states)
        assert runner.switches["sc_helpers"]
        assert runner.switches["sc_helper_group"] == 9
        assert runner.switches["kv_inplace"]
        assert runner.switches["sc_single"]
        paired = rows * heads <= 128 and 2 * tasks <= 12 * idle_ctas
        assert runner.switches["sc_pair"] == paired
        assert runner.switches["sc_vec"] == (4 if paired or (pdl and epoch > 0) else 8)
        assert runner.switches["shared_list_early"] == (pdl and epoch > 0)
        assert (storage[-32:] == -123).all()
        current, alternate = (18, 13) if epoch % 2 == 0 else (13, 18)
        assert not states[:, alternate : alternate + 2].any()
        assert torch.equal(states[:, current : current + 2], expected)
        ref = _reference_sparse_mla(q, kv, lists, counts, inp.scale)
        cosine = torch.nn.functional.cosine_similarity(out.float().flatten(1), ref.flatten(1))
        assert (cosine[counts > 0] > 0.999).all()
        error = (out.float() - ref).flatten(1).norm(dim=1)
        assert (error <= 0.05 * ref.flatten(1).norm(dim=1)).all()
        assert not out[counts == 0].any()
        # A group wider than the nine live splits takes the general one-lane
        # path with the same summation order and an extra masked load.
        if pdl or heads == 64:
            attend(q, kv, epoch, control, control_states, group=10)
            assert not runner.switches["sc_single"] and not runner.switches["sc_pair"]
            assert torch.equal(states, control_states)
            assert torch.equal(control.view(torch.int16), out.view(torch.int16))


def test_floodgate_helper_exact(blackwell: torch.device) -> None:
    """Use power-of-two softmax weights so BF16 output equals the FP32 reference exactly."""

    runner = VarlenSparseMlaDecodeRunner
    if runner.cta_pairs() < 17:
        pytest.skip("Nine active clusters and eight helper clusters required")
    device = blackwell
    heads, splits, keys, cap = 128, 9, 256, 8192
    inp = _make_decode_inputs(1, 1, splits * keys, heads, 64, device=device)
    lists, states = runner.scratch(1, cap, device)
    lists[0, : splits * keys] = torch.arange(splits * keys, dtype=torch.int32, device=device)
    states.zero_()
    states[0, 0] = splits * keys
    out = inp.q.new_empty((1, heads, 512), dtype=torch.bfloat16)
    head = torch.arange(heads, device=device)
    payload = torch.zeros((splits, 576), device=device, dtype=torch.float32)
    gen = torch.Generator(device=device).manual_seed(42)
    payload[:, :512] = torch.randint(-4, 5, (splits, 512), generator=gen, device=device)
    payload[:, 512 : 512 + splits] = 3 * torch.eye(splits, device=device)
    kv = payload.repeat_interleave(keys, dim=0).to(torch.float8_e4m3fn)
    for epoch in range(5):
        chosen = (head + epoch) % splits
        query = payload.new_zeros((1, heads, 576))
        query[0, head, 512 + chosen] = 1
        runner.run(
            query.to(torch.float8_e4m3fn),
            kv,
            inp.kv_lens,
            out,
            math.log(2),
            cap,
            lists=lists,
            states=states,
            attend_only=True,
            attend_epoch=epoch,
            split_kv=splits,
            kv_inplace=False,
            split_combine_helpers=True,
        )
        assert runner.switches["sc_single"] and not runner.switches["kv_inplace"]
        # The chosen split gets weight 2**3. Each other split gets weight one.
        expected = (payload[:, :512].sum(0) + 7 * payload[chosen, :512]) / 16
        assert torch.equal(out[0].float(), expected)

    # Nonrepresentable split means can cancel after BF16 rounding.
    values = payload.new_zeros((splits, keys, 576))
    values[0::3, :, :512] = 128
    values[0::3, 0, :512] = 192
    values[1::3, :, :512] = -128
    runner.run(
        inp.q.zero_(),
        values.flatten(0, 1).to(inp.q.dtype),
        inp.kv_lens,
        out,
        inp.scale,
        cap,
        lists=lists,
        states=states,
        attend_only=True,
        split_kv=splits,
        kv_inplace=False,
        split_combine_helpers=True,
    )
    means = values[..., :512].mean(dim=1)
    expected = means.mean(dim=0)
    bound = torch.finfo(torch.bfloat16).eps * means.abs().mean(dim=0)
    assert ((out.float() - expected).abs() <= bound).all()


@pytest.mark.parametrize("rows,splits", [(8, 8), (32, 2)])
def test_floodgate_48h_reduction(blackwell: torch.device, rows: int, splits: int) -> None:
    """Compare the two-split TMEM merge and eight-split vector loads to the FP32 reducer."""
    runner = VarlenSparseMlaDecodeRunner
    device = blackwell
    cap, heads = 8192, 48
    inp = _make_decode_inputs(rows, 1, 4096, heads, 32, device=device)
    if runner.cta_pairs() < 64:
        pytest.skip("Requires 64 resident CTA pairs")
    lists, states = runner.scratch(rows, cap, device)
    lists.fill_(-1)
    lists[:, :4096] = torch.arange(rows * 4096, device=device).view(rows, 4096)
    states.zero_()
    counts = states.new_tensor([0, 1, 64, 128, 129, 2048, 2203, 4096]).repeat(rows // 8)
    states[:, 0] = counts
    control = states.clone()
    storage = torch.full((rows * heads + 16, 512), -123, dtype=torch.bfloat16, device=device)
    out = storage[:-16].view(rows, heads, 512)
    ref = torch.empty_like(out)

    def attend(epoch: int, dst: torch.Tensor, counters: torch.Tensor, optimized: bool) -> None:
        dst.fill_(torch.nan)
        runner.run(
            *inp.attention_args(dst, cap),
            lists=lists,
            states=counters,
            attend_only=True,
            attend_epoch=epoch,
            attend_q_early=epoch == 0,
            pdl=epoch != 1,
            max_clusters=64,
            split_kv=None if optimized else splits,
            split_combine=None if optimized else False,
        )
        assert runner.switches["split_combine"] == (optimized and splits == 2)
        assert runner.switches["split_combine_tmem"] == (optimized and splits == 2)
        assert runner.switches["prefetch_splits"] == (8 if optimized and splits == 8 else 0)

    for epoch in range(3):
        attend(epoch, ref, control, False)
        attend(epoch, out, states, True)
        assert (storage[-16:] == -123).all()
        assert torch.equal(states[:, 0], counts) and torch.equal(control[:, 0], counts)
        assert not out[counts == 0].any()
        if splits == 8:
            assert torch.equal(out, ref)
        active = counts > 0
        assert active.any()
        similarity = torch.nn.functional.cosine_similarity(
            out[active].float().flatten(1), ref[active].float().flatten(1)
        )
        assert (similarity >= 0.99999).all()
        error = (out.float() - ref.float()).flatten(1).norm(dim=1)
        assert (error <= 0.05 * ref.float().flatten(1).norm(dim=1)).all()
        counts = counts.roll(1)
        states[:, 0] = counts
        control[:, 0] = counts


@pytest.mark.parametrize("rows,clusters,stream", [(64, 2, False), (65, 2, False), (73, 17, True)])
def test_floodgate_persistent_counts(
    blackwell: torch.device, rows: int, clusters: int, stream: bool
) -> None:
    """Vary a cluster's row lengths across waves and refresh them on each layer."""
    runner = VarlenSparseMlaDecodeRunner
    device = blackwell
    cap, heads = 4096, 128
    inp = _make_decode_inputs(1, 1, cap, heads, 64, device=device)
    if runner.cta_pairs() < clusters:
        pytest.skip("Not enough resident CTA pairs")
    lists, states = runner.scratch(rows, cap, device)
    lists.copy_(torch.arange(cap, device=device))
    states.zero_()
    counts = states.new_tensor([0, 1, 64, 128, 129, 2048, 2203, 4096])
    q = inp.q.new_zeros((rows, heads, 576))
    out = q.new_empty((rows, heads, 512), dtype=torch.bfloat16)
    # Zero Q makes the exact answer a prefix mean. Distinct values in adjacent
    # tiles expose stale tile counts and incorrect masks.
    values = (torch.arange(cap, device=device) // 128 % 4 + 1).float()
    kv = values[:, None].expand(-1, 576).to(q.dtype).contiguous()
    sums = torch.nn.functional.pad(values.cumsum(0), (1, 0))
    lens = states.new_full((rows,), cap)
    for epoch in range(2):
        kept = counts.roll(epoch).repeat(math.ceil(rows / len(counts)))[:rows]
        states[:, 0] = kept
        out.fill_(torch.nan)
        runner.run(
            q,
            kv,
            lens,
            out,
            inp.scale,
            cap,
            lists=lists,
            states=states,
            attend_only=True,
            pdl=True,
            attend_epoch=epoch,
            max_clusters=clusters,
            stream_k=stream,
            sk_kept=stream,
        )
        assert runner.switches["cache_counts"] == (not stream and rows <= 32 * clusters)
        assert runner.switches["sk_kept"] == stream
        assert torch.equal(states[:, 0], kept)
        kept = kept.long()
        expected = sums[kept] / kept.clamp_min(1)
        torch.testing.assert_close(
            out.float(), expected[:, None, None].expand_as(out), rtol=0.006, atol=0
        )


def test_floodgate_48h_mtp_unpaired(blackwell: torch.device) -> None:
    """Both runners must keep independent lists for 48-head MTP queries."""

    inp = _make_decode_inputs(1, 4, 4096, 48, 32, device=blackwell)
    out = inp.q.new_empty((4, 48, 512), dtype=torch.bfloat16)
    args = inp.args(out, 8192)
    lists, states = FloodgateScanRunner.run(*args, rows_per_request=4, scan_rows=4, sample_z=0.5)
    counts = states[:, 0]
    assert ((counts > 0) & (counts <= 4096)).all()
    VarlenSparseMlaDecodeRunner.run(
        *inp.attention_args(out, 8192),
        lists=lists,
        states=states,
        rows_per_request=4,
        scan_rows=4,
        attend_only=True,
    )
    assert not VarlenSparseMlaDecodeRunner.switches["pair_rows"]
    ref = _reference_sparse_mla(inp.q, inp.kv_pool, lists, counts, inp.scale)
    cosine = torch.nn.functional.cosine_similarity(out.float().flatten(1), ref.flatten(1))
    assert (cosine > 0.999).all()
    assert ((out.float() - ref).flatten(1).norm(dim=1) <= 0.05 * ref.flatten(1).norm(dim=1)).all()


@pytest.mark.parametrize(
    "requests,rpr,ctx,segments,idx_heads",
    [
        (1, 1, 32768, 1, 64),
        (1, 1, 32768, 1, 32),
        (4, 1, 32768, 2, 32),
        (8, 1, 32768, 2, 64),
        (32, 1, 32768, 2, 64),
        (128, 1, 8192, 3, 64),
        (32, 4, 32768, 2, 64),
        (128, 4, 8192, 3, 64),
    ],
    ids=["d1x32k", "g1x32k", "g4x32k", "d8x32k", "d32x32k", "d128x8k", "dm3_32x32k", "dm3_128x8k"],
)
def test_floodgate_short_list(
    blackwell: torch.device,
    requests: int,
    rpr: int,
    ctx: int,
    segments: int,
    idx_heads: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compare the Q1 short list and Q4 packed, striped list with general serial emission."""

    device = blackwell
    gen = torch.Generator(device=device).manual_seed(127)
    page, cap = 64, 8192
    rows = requests * rpr
    clusters = min(FloodgateScanRunner.cta_pairs(), 76)
    if clusters <= 64:
        pytest.skip("The multi-row cases need slices shorter than 64 steps to cross row boundaries")
    pages, steps = ctx // page, ctx // 256
    total = requests * steps
    bounds = [i * total // clusters for i in range(clusters + 1)]
    if clusters % requests == 0:
        # A request boundary coincides with a cluster boundary, including g4 on 76 clusters.
        segments = 1
    assert (
        max((hi - 1) // steps - lo // steps + 1 for lo, hi in zip(bounds, bounds[1:])) == segments
    )
    assert max(hi - lo for lo, hi in zip(bounds, bounds[1:])) <= 64
    idx_bt = torch.arange(requests * pages, dtype=torch.int32, device=device).view(requests, pages)
    mla_bt = idx_bt.flip(1)
    lengths = idx_bt.new_full((requests, rpr), ctx - 3)
    if rpr == 4:
        # Vary the final partial tile while preserving the step counts above.
        lengths -= torch.arange(requests, dtype=torch.int32, device=device)[:, None]
        lengths += torch.arange(1 - rpr, 1, dtype=torch.int32, device=device)
    lengths = lengths.flatten()
    iq = (
        torch.randint(-1, 2, (rows, idx_heads, 128), generator=gen, device=device)
        .float()
        .to(torch.float8_e4m3fn)
    )
    iw = torch.full((rows, idx_heads), -0.25, dtype=torch.float16, device=device)
    iw[1::2].neg_()
    packed = torch.empty(requests * pages, page * 132, dtype=torch.uint8, device=device)
    keys = torch.randint(
        -2, 3, (requests * pages, page * 128), dtype=torch.int8, generator=gen, device=device
    )
    packed[:, : page * 128] = keys.half().to(torch.float8_e4m3fn).view(torch.uint8)
    packed[:, page * 128 :].view(torch.float32).fill_(1)
    idx_kv = packed.view(-1, page, 1, 132)
    # Scan-only uses the shape of Q and the pool. Neither payload is read.
    q = iq.new_empty(rows, 2 * idx_heads, 576)
    pool = q.new_empty(1, 576)
    out = q.new_empty((rows, 2 * idx_heads, 512), dtype=torch.bfloat16)
    monkeypatch.setattr(FloodgateScanRunner, "kernel_cache", {})
    cache = {}

    def scan(optimized: bool) -> tuple[torch.Tensor, torch.Tensor]:
        lists, states = FloodgateScanRunner.scratch(rows, cap, device)
        lists.fill_(-1)
        FloodgateScanRunner.run(
            q,
            pool,
            mla_bt,
            iq,
            iw,
            None,
            idx_kv,
            idx_bt,
            lengths,
            out,
            1.0,
            cap,
            lists=lists,
            states=states,
            sample_z=0.5,
            rows_per_request=rpr,
            scan_rows=rpr,
            scan_plan_cache=cache,
            max_clusters=clusters,
            scan_groups=None if optimized else 3,
            local_scores=True,
            short_list_steps=(64 if requests > 32 else None) if optimized else 0,
            mla_block_scale=2,
            mla_block_offset=1,
        )
        config = next(reversed(FloodgateScanRunner.kernel_cache))
        assert config.scan_groups == (2 if rows == 1 and optimized else 3)
        if rpr == 1 and requests <= 32:
            assert config.retire == "early_publish"
            capacity = 8 if requests <= 4 else 64
            assert config.short_list_steps == (capacity if optimized else 0)
        if rows == 1:
            assert (config.scan_ring_stages, config.scan_acc_stages) == (6, 8)
        if rpr == 4:
            assert config.scan_acc_stages == 2 and config.pipeline_q4 == optimized
            assert config.logical_q4 and config.stagger_q4
            assert config.striped_q4 == optimized
            assert config.locality_gates == (optimized and ctx == 32768)
        counts = states[:, 0]
        assert ((counts > 0) & (counts <= cap)).all()
        assert not states[:, 1].any()
        assert (states[::2, 4] & 0x8000).all()
        samples = (lengths // 128) * 16 + (lengths % 128 - 64).clamp(0, 16)
        assert torch.equal(states[:, 32:].sum(1), samples)
        assert torch.equal(states[:, 3], states[:, 4] | 65536)
        valid = torch.arange(cap, device=device)[None, :] < counts[:, None]
        assert (lists[~valid] == -1).all()
        # Atomic reservations race across CTAs. Stable grouping removes only that
        # permutation and preserves the exact emission order within each CTA.
        block = (lists // page - 1) // 2
        key = (pages - 1 - block % pages) * page + lists % page
        step = block // pages * steps + key // 256
        cluster = ((step + 1) * clusters - 1) // total
        owner = (2 * cluster + key // 128 % 2).masked_fill(~valid, 2 * clusters)
        return states, lists.gather(1, owner.argsort(dim=1, stable=True))

    # Exercise the general emission path at the same shape and keep the
    # production runner free of environment switches for individual stages.
    config_cls = scan_fp8._ScanConfig

    def serial_config(**kwargs) -> scan_fp8._ScanConfig:
        kwargs.update(pipeline_q4=False, striped_q4=False, locality_gates=False)
        return config_cls(**kwargs)

    with monkeypatch.context() as control:
        control.setattr(scan_fp8, "_ScanConfig", serial_config)
        general_state, general_ids = scan(False)
    optimized_state, optimized_ids = scan(True)
    assert torch.equal(optimized_state, general_state)
    assert torch.equal(optimized_ids, general_ids)


@pytest.mark.parametrize("ctx", [512, 16384])
def test_floodgate_short_list_clipping(blackwell: torch.device, ctx: int) -> None:
    """Overflow a two-step or 64-step reservation without writing beyond capacity."""

    inp = _make_decode_inputs(1, 1, ctx, 128, 64, device=blackwell)
    inp.iw.zero_()
    out = inp.q.new_empty((1, 128, 512), dtype=torch.bfloat16)
    cap = 128
    storage = inp.idx_bt.new_full((1, ctx), -1)
    _, states = FloodgateScanRunner.scratch(1, cap, storage.device)
    FloodgateScanRunner.run(
        *inp.args(out, cap),
        lists=storage[:, :cap],
        score_short_rows=ctx == 512,
        local_scores=True,
        short_list_steps=64,
        states=states,
        max_clusters=1,
        sample_z=0.5,
    )
    assert states[0, 0] == ctx
    assert states[0, 2] == (16 if ctx == 512 else 512)
    assert (storage[:, cap:] == -1).all()
    first = storage[0, 0] - 7
    assert first == 0 or first == 128
    assert torch.equal(storage[0, :cap], first + (torch.arange(cap, device=storage.device) ^ 7))


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "sm, supported", [(90, False), (100, True), (103, True), (107, False), (120, False)]
)
def test_floodgate_dispatch(sm: int, supported: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    from tensorrt_llm import _utils
    from tensorrt_llm._torch import cute_dsl_utils

    monkeypatch.setenv(fg.FLOODGATE_ENV, "1")
    ordinal_zero = 107 if supported else 100
    monkeypatch.setattr(_utils, "get_sm_version", lambda: ordinal_zero)
    device = torch.device("cuda:1")
    q = SimpleNamespace(shape=(8,), is_cuda=True, device=device, dtype=torch.bfloat16)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_capability",
        lambda dev: divmod(sm if dev == device else ordinal_zero, 10),
    )
    monkeypatch.setattr(fg, "_kernel_target", lambda: f"sm_{sm}a")
    monkeypatch.setattr(cute_dsl_utils, "IS_CUTLASS_DSL_AVAILABLE", True)
    indexer = SimpleNamespace(
        use_fp4=False,
        compress_ratio=1,
        head_dim=128,
        n_heads=32,
        top_k=SimpleNamespace(needs_gvr_prior=False, decode_implementation="cuda_radix"),
    )
    weights = SimpleNamespace(dtype=torch.bfloat16, device=device)
    mla = SimpleNamespace(
        layer_idx=0,
        num_hidden_layers=2,
        pp_mapping=object(),
        mqa=SimpleNamespace(
            indexer=indexer, has_fp8_kv_cache=True, get_local_layer_idx=lambda _: 0
        ),
        kv_cache_dtype="fp8",
        num_heads_tp_cp=64,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        use_cute_dsl_bf16_bmm=False,
        k_b_proj_trans=weights,
        v_b_proj=weights,
    )
    shared = SimpleNamespace(**vars(mla))
    shared.mqa = SimpleNamespace(
        indexer=None, has_fp8_kv_cache=True, get_local_layer_idx=lambda _: 1
    )
    shared.layer_idx = 1
    fg.register_layer(mla)
    fg.register_layer(shared)
    md = SimpleNamespace(
        num_generations=2,
        kv_cache_manager=SimpleNamespace(
            tokens_per_block=64, get_primary_pool_page_index_params=lambda layer: (2, layer)
        ),
    )
    operands = [weights]
    from tensorrt_llm._torch.attention.backends.sparse.dsa import module

    monkeypatch.setattr(module, "get_sm_version", lambda: ordinal_zero)
    mla.forward_absorption_generation = Mock()
    with patch.object(fg, "forward_generation") as forward:
        module.forward_generation_sparse_attn(
            mla, q, weights, weights, md, weights, indexer_intermediates=operands
        )
        assert forward.called is supported
        assert mla.forward_absorption_generation.called is not supported
    assert fg.applies(mla, md, q, operands) is supported
    assert not fg.applies(shared, md, q)
    if not supported:
        return
    step = fg._step_state(md)
    shared.v_b_proj = SimpleNamespace(dtype=torch.bfloat16, device=torch.device("cuda:0"))
    assert not fg.applies(mla, md, q, operands)
    shared.v_b_proj = weights
    for flag in ("FORCE_DETERMINISTIC", "FORCE_ATTENTION_KERNEL_DETERMINISTIC"):
        with monkeypatch.context() as context:
            context.setenv(flag, "1")
            step.selection = object()
            assert not fg.applies(mla, md, q, operands)
            assert step.selection is None and not fg.applies(shared, md, q)
    top = indexer.top_k
    top.gvr_self_sampling = top.gvr_deterministic = True
    assert fg.applies(mla, md, q, operands)
    top.decode_implementation = "cute_dsl_gvr"
    assert not fg.applies(mla, md, q, operands)
    top.gvr_deterministic = False
    q.shape = (4,)
    md.max_gen_seq_len = 2
    assert fg.applies(mla, md, q, operands)
    md.max_gen_seq_len = 3
    assert not fg.applies(mla, md, q, operands)
    q.shape = (8,)
    md.max_gen_seq_len = 4
    for layer in (mla, shared):
        layer.mqa._fmha_manager = SimpleNamespace(has_absolute_fmha_pin=True)
        assert not fg.applies(mla, md, q, operands)
        layer.mqa._fmha_manager.has_absolute_fmha_pin = False
        layer.use_cute_dsl_bf16_bmm = True
        assert not fg.applies(mla, md, q, operands)
        layer.use_cute_dsl_bf16_bmm = False
    with monkeypatch.context() as context:
        context.setattr(fg, "_kernel_target", lambda: "sm_107a")
        assert not fg.applies(mla, md, q, operands)
        context.setattr(fg, "_kernel_target", lambda: "sm_103f")
        assert fg.applies(mla, md, q, operands) is (sm == 103)
        context.setattr(fg, "_kernel_target", lambda: f"sm_{sm}f")
        assert fg.applies(mla, md, q, operands)
        context.setattr(_utils, "get_sm_version", lambda: sm)
        assert fg.applies(mla, md, q, operands)
    for layer in (mla, shared):
        layer.use_cute_dsl_blockscaling_bmm = False
        for name in ("k_b_proj_trans", "v_b_proj"):
            setattr(layer, name, SimpleNamespace(device=device, dtype=torch.float8_e4m3fn))
            setattr(layer, name + "_dequant", weights)
    with patch.object(fg, "forward_generation") as forward:
        for layer in (mla, shared):
            module.forward_generation_sparse_attn(
                layer, q, weights, weights, md, weights, indexer_intermediates=operands
            )
            step.selection = object()
        assert forward.call_count == 2
        shared.v_b_proj_dequant = SimpleNamespace(device=device, dtype=torch.float16)
        assert not fg.applies(mla, md, q, operands)
        assert step.selection is None
        shared.v_b_proj_dequant = weights
    step.selection = object()
    assert fg.applies(shared, md, q)
    for flag in (
        "in_mtp_draft_loop",
        "is_spec_dec_tree",
        "is_spec_dec_dynamic_tree",
        "has_mixed_precision_high_rows",
    ):
        with monkeypatch.context() as context:
            context.setattr(md, flag, True, raising=False)
            assert not fg.applies(shared, md, q)
            assert not fg.applies(mla, md, q, operands)
        step.selection = object()
    for layer in (mla, shared):
        with monkeypatch.context() as context:
            context.setattr(layer, "layer_idx", layer.num_hidden_layers)
            assert not fg.applies(layer, md, q, operands)
            assert not fg._step_applies(layer, md, q)
    with monkeypatch.context() as context:
        context.setattr(
            md.kv_cache_manager, "get_primary_pool_page_index_params", lambda layer: (2, 1 - layer)
        )
        assert not fg.applies(mla, md, q, operands)
    shared.v_b_proj = None
    assert not fg.applies(mla, md, q, operands)
    assert step.selection is None
    shared.v_b_proj = weights
    step.selection = object()
    indexer.use_fp4 = True
    assert not fg.applies(mla, md, q, operands)
    assert step.selection is None and not fg.applies(shared, md, q)
    indexer.use_fp4 = False
    monkeypatch.setattr(cute_dsl_utils, "IS_CUTLASS_DSL_AVAILABLE", False)
    assert not fg.applies(mla, md, q, operands)


@pytest.fixture
def host_inputs(monkeypatch: pytest.MonkeyPatch) -> _DecodeInputs:
    """Minimal aligned runner inputs. No CUDA context or kernel launch is required."""
    for runner in (FloodgateScanRunner, VarlenSparseMlaDecodeRunner):
        monkeypatch.setattr(runner, "cta_pairs", lambda device: 4)
        monkeypatch.setattr(runner, "kernel_cache", {})
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: SimpleNamespace(cuda_stream=0))
    q = torch.empty(2, 64, 576, device="cpu", dtype=torch.float8_e4m3fn)
    return _DecodeInputs(
        q,
        q.new_empty(128, 576),
        q.new_zeros((2, 2), dtype=torch.int32),
        q.new_empty(2, 32, 128),
        q.new_empty((2, 32), dtype=torch.float16),
        q.new_empty((2, 64, 1, 132), dtype=torch.uint8),
        q.new_tensor([127, 128], dtype=torch.int32),
    )


@pytest.mark.cpu_only
def test_floodgate_residency(monkeypatch: pytest.MonkeyPatch) -> None:
    from tensorrt_llm._torch import cute_dsl_utils
    from tensorrt_llm._torch.attention.kernels.blackwell.sparse_mla import runner as common

    runner = common.SparseMlaRunner
    monkeypatch.setattr(runner, "_max_clusters", {})
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda device: SimpleNamespace(device=device, cuda_stream=0)
    )
    hardware = Mock()
    hardware.return_value.get_max_active_clusters.side_effect = [76, 32, 68, 72]
    monkeypatch.setattr(common.cutlass.utils, "HardwareInfo", hardware)
    assert runner.cta_pairs(torch.device("cuda:0")) == 76
    assert runner.cta_pairs(torch.device("cuda:1")) == 32
    assert runner.cta_pairs(torch.device("cuda:0")) == 76
    assert hardware.call_count == 2
    for reserve, expected in ((16, 68), (16, 68), (8, 72), (0, 76)):
        monkeypatch.setattr(cute_dsl_utils, "_sm_reserve", reserve)
        assert runner.cta_pairs(torch.device("cuda:0")) == expected
    assert hardware.call_count == 4


@pytest.mark.cpu_only
def test_floodgate_host_validation(
    host_inputs: _DecodeInputs, monkeypatch: pytest.MonkeyPatch
) -> None:
    inp = host_inputs
    args = inp.args(inp.q.new_empty((2, 64, 512), dtype=torch.bfloat16), 128)
    for clusters in (0, 5):
        with pytest.raises(ValueError, match="max_clusters"):
            FloodgateScanRunner.run(*args, max_clusters=clusters)
        with pytest.raises(ValueError, match="max_clusters"):
            VarlenSparseMlaDecodeRunner.run(
                *inp.attention_args(args[9], 128), attend_only=True, max_clusters=clusters
            )
    for invalid in (
        dict(sample_stride=3),
        dict(sample_z=-0.5),
        dict(sample_z=0.3),
        dict(scan_rows=3),
        dict(pair_rows=True),
        dict(rows_per_request=0),
    ):
        with pytest.raises(ValueError):
            FloodgateScanRunner.run(*args, **invalid)
    lists, states = FloodgateScanRunner.scratch(2, 128, inp.q.device)
    for invalid in (
        dict(split_kv=0),
        dict(split_kv=33),
        dict(sc_helper_group=0),
        dict(sc_helper_group=33),
        dict(pair_rows=True),
    ):
        with pytest.raises(ValueError):
            VarlenSparseMlaDecodeRunner.run(
                *inp.attention_args(args[9], 128),
                attend_only=True,
                lists=lists,
                states=states,
                **invalid,
            )
    with pytest.raises(ValueError, match="128"):
        rescale_fp8_tokens(inp.iq.new_empty(2, 32, 256), inp.iw, bound="amax")


@pytest.mark.cpu_only
def test_floodgate_plan_failure(
    host_inputs: _DecodeInputs, monkeypatch: pytest.MonkeyPatch
) -> None:
    inp = host_inputs
    args = inp.args(inp.q.new_empty((2, 64, 512), dtype=torch.bfloat16), 128)
    lists, states = FloodgateScanRunner.scratch(2, 128, inp.q.device)
    cache = {}

    def run(**kwargs) -> None:
        FloodgateScanRunner.run(
            *args,
            lists=lists,
            states=states,
            rows_per_request=2,
            scan_plan_cache=cache,
            request_lens=inp.kv_lens[1:].clone(),
            **kwargs,
        )

    with pytest.raises(ValueError, match="clear_states"):
        run(clear_states=states)
    assert not cache
    build = Mock(side_effect=RuntimeError("compile"))
    monkeypatch.setattr(scan_fp8.cute, "compile", build)
    with pytest.raises(RuntimeError, match="compile"):
        run()
    assert not cache
    build.side_effect = None
    build.return_value = Mock(side_effect=RuntimeError("launch"))
    with pytest.raises(RuntimeError, match="launch"):
        run()
    assert not cache
    planner = Mock(return_value=states.new_empty(4, PLAN_WORDS))
    monkeypatch.setattr(scan_fp8, "scan_plan", planner)
    build.return_value.side_effect = None
    FloodgateScanRunner.run(
        *args, lists=lists, states=states, rows_per_request=2, scan_plan_cache=cache
    )
    planner.assert_called_once()
    assert list(cache.values()) == [planner.return_value]


@pytest.mark.cpu_only
def test_floodgate_workspace_alignment(
    host_inputs: _DecodeInputs, monkeypatch: pytest.MonkeyPatch
) -> None:
    inp = host_inputs
    runner = VarlenSparseMlaDecodeRunner
    lists, states = runner.scratch(2, 256, inp.q.device)
    launch = Mock()
    monkeypatch.setattr(scan_fp8.cute, "compile", Mock(return_value=launch))
    out = inp.q.new_empty((2, 64, 512), dtype=torch.bfloat16)
    FloodgateScanRunner.run(*inp.args(out, 256), lists=lists, states=states, rows_per_request=2)
    assert not next(iter(FloodgateScanRunner.kernel_cache)).pair_rows
    with pytest.raises(ValueError, match="private lists"):
        FloodgateScanRunner.run(*inp.args(out, 32), rows_per_request=2, pair_rows=True)
    workspace = inp.q.new_empty(2**22 + 16, dtype=torch.uint8)[16:]
    runner.run(
        *inp.attention_args(out, 256),
        lists=lists,
        states=states,
        split_kv=2,
        attend_only=True,
        rows_per_request=2,
        scan_rows=2,
        workspace=workspace,
    )
    assert not runner.switches["pair_rows"] and runner.switches["split_combine_tmem"]
    assert launch.call_args.args[4].data_ptr() % 32 == 0
    bad_out = out.new_empty(out.numel() + 8)[8:].view_as(out)
    with pytest.raises(ValueError, match="32-byte"):
        runner.run(*inp.attention_args(bad_out, 256), lists=lists, states=states, attend_only=True)


@pytest.mark.parametrize("paired", [False, True])
def test_floodgate_ungated_nan(blackwell: torch.device, paired: bool) -> None:
    """NaN scores cannot punch holes into a causal list without a sample gate."""
    inp = _make_decode_inputs(1, 2, 2112, 64, 32, device=blackwell)
    inp.kv_lens.copy_(inp.kv_lens.new_tensor([2048, 2049]))
    inp.idx_kv.flatten(1)[:, 64 * 128 :].view(torch.float32).fill_(torch.nan)
    lists, states = FloodgateScanRunner.scratch(2, 4096, blackwell)
    lists.fill_(-1)
    out = inp.q.new_empty((2, 64, 512), dtype=torch.bfloat16)
    FloodgateScanRunner.run(
        *inp.args(out, 4096),
        lists=lists,
        states=states,
        pair_rows=paired,
        score_short_rows=True,
        rows_per_request=2,
        sample_z=0.5,
    )
    expected = inp.kv_lens[1::2] if paired else inp.kv_lens
    stride = 2 if paired else 1
    assert torch.equal(states[::stride, 0], expected)
    _checked_lists(lists, states[:, 0], paired)


def test_floodgate_large_sample_rank(blackwell: torch.device) -> None:
    """The product of top-k and the sample count equals 2**31."""
    length, page, topk = 1 << 20, 64, 8192
    table = torch.arange(length // page, device=blackwell, dtype=torch.int32)[None, :]
    q = table.new_empty((1, 128, 576), dtype=torch.float8_e4m3fn)
    iq = q.new_zeros((1, 32, 128))
    iq.view(torch.uint8)[0, 0, 0] = 0x38
    iw = q.new_zeros((1, 32), dtype=torch.float16)
    iw[0, 0] = 1
    pages = table.new_full((length // page, page, 1, 132), 0x38, dtype=torch.uint8)
    scales = pages.flatten(1)[:, page * 128 :].view(torch.float32)
    scales.fill_(1)
    scales[0, 32] = 2
    _, states = FloodgateScanRunner.run(
        q,
        q.new_empty((1, 576)),
        table,
        iq,
        iw,
        None,
        pages,
        table,
        table.new_tensor([length]),
        q.new_empty((1, 128, 512), dtype=torch.bfloat16),
        1.0,
        topk,
        sample_stride=4,
        topk=topk,
    )
    assert states[0, 4] == 0x3C00  # Rank 2048 selects 1.0 instead of the lone maximum.
    assert states[0, 0] == length


def test_floodgate_extreme_logit(blackwell: torch.device) -> None:
    """Padding must not outrank a valid dot product below -1e6."""
    inp = _make_decode_inputs(1, 1, 128, 128, 64, device=blackwell)
    inp.q.view(torch.uint8).fill_(0x68)  # E4M3 64
    inp.kv_pool.view(torch.uint8).fill_(0xE8)  # E4M3 -64
    lists, states = FloodgateScanRunner.scratch(1, 128, blackwell)
    lists.zero_()
    states.zero_()
    states[0, 0] = 1
    out = inp.q.new_empty((1, 128, 512), dtype=torch.bfloat16)
    VarlenSparseMlaDecodeRunner.run(
        *inp.attention_args(out, 128), lists=lists, states=states, attend_only=True, split_kv=1
    )
    assert (out == -64).all()
    inp.scale = math.log(2) / 16
    VarlenSparseMlaDecodeRunner.run(
        *inp.attention_args(out, 128), lists=lists, states=states, attend_only=True, split_kv=1
    )
    assert (out == -64).all()


@pytest.mark.cpu_only
def test_floodgate_fmha_pin(monkeypatch: pytest.MonkeyPatch) -> None:
    from tensorrt_llm._torch.attention.backends.fmha import manager

    monkeypatch.setattr(manager, "get_enabled_fmha_lib_classes", lambda *a, **kw: [])
    for env, pinned in (("trtllm_gen", True), ("+trtllm_gen", False), ("-trtllm_gen", False)):
        monkeypatch.setenv("TLLM_FMHA_LIBS", env)
        instance = manager.FmhaManager(Mock())
        assert not manager.FmhaManager(Mock(), use_fmha_libs_env=False).has_absolute_fmha_pin
        assert manager.FmhaManager(Mock(), fmha_libs=["trtllm_gen"]).has_absolute_fmha_pin
        monkeypatch.delenv("TLLM_FMHA_LIBS")
        assert instance.has_absolute_fmha_pin is pinned


@pytest.mark.cpu_only
def test_floodgate_mtp_page_transition() -> None:
    """Reuse one table across short tiers while the ordinary MTP stride stays at four."""
    from tensorrt_llm._torch.attention.backends.sparse.dsa.cache_manager import (
        DSACacheManager,
        DSACacheManagerV2,
    )
    from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.inputs import (
        DecoderInputPreparer,
        HostLists,
    )

    table = torch.full((3, 4), -9, dtype=torch.int32, device="cpu")
    for width, peer, offset in ((2, 96, 0), (3, 31, 40)):
        packed = HostLists(sequence_lengths=[128], num_cached_tokens_per_seq=[0], request_ids=[12])
        for rid, end in ((4, 64), (93, peer)):
            # The verifier includes the preceding submission in its optimistic cached count.
            packed.extend_requests.append(
                SimpleNamespace(
                    is_dummy=False,
                    py_batch_idx=0,
                    py_seq_slot=rid,
                    py_request_id=rid,
                    max_beam_num_tokens=end - 2 * width + 1,
                    py_num_compressed_tokens=0,
                    py_prompt_len=8,
                )
            )
        assert (
            DecoderInputPreparer._pack_verifying_prefix(SimpleNamespace(lists=packed), width, False)
            == 2
        )
        seq_ids = packed.request_ids
        # The new context needs a draft page. Its middle page is not resident.
        slots = table.new_tensor([[2, -1, 11, 12], [7, 23, 8, 9], [13, 19, 27, 5]])
        slots[slots >= 0] += offset
        counts = [3, 2, 2 if peer > 64 else 1]
        for draft in (False, True):
            if draft:
                manager = SimpleNamespace(
                    tokens_per_block=64,
                    max_draft_len=3,
                    num_blocks=100,
                    host_kv_cache_block_offsets=slots.flip(0)[None, :, None, :],
                    index_mapper=SimpleNamespace(
                        get_copy_index=lambda *args: table.new_tensor([2, 1, 0])
                    ),
                    kv_cache_map={
                        rid: SimpleNamespace(num_blocks=n) for rid, n in zip(seq_ids, counts)
                    },
                )
                resolve = DSACacheManagerV2.get_pool_block_indices
            else:
                manager = SimpleNamespace(
                    tokens_per_block=64,
                    max_draft_len=3,
                    num_local_layers=2,
                    blocks_in_primary_pool=100,
                    host_kv_cache_block_offsets=slots[None, :, None, :] * 2,
                    max_attention_window_vec=[2048, 2048],
                    _owned_block_counts=None,
                    get_batch_cache_indices=Mock(
                        return_value=[list(range(1000, 1000 + n)) for n in counts]
                    ),
                )
                resolve = DSACacheManager.get_pool_block_indices
            pool = resolve(manager, 3, request_ids=seq_ids, num_contexts=1, max_blocks=3)
            assert pool.shape == (3, 3) and pool[1, 2] == -1
            if not draft:
                manager.get_batch_cache_indices.assert_called_once_with(seq_ids, window_size=2048)
                manager.impl = SimpleNamespace(copy_block_offsets=Mock(side_effect=counts))
                DSACacheManager._fill_host_block_offsets(manager, seq_ids, 1, 1)
                assert torch.equal(resolve(manager, 3, request_ids=seq_ids, max_blocks=3), pool)
                assert manager.get_batch_cache_indices.call_count == 1
                assert [
                    call.args[1:] for call in manager.impl.copy_block_offsets.call_args_list
                ] == list(enumerate(seq_ids))
            md = SimpleNamespace(
                kv_cache_manager=manager,
                _update_indexer_k_cache_block_offsets=lambda: pool,
                kv_cache_params=SimpleNamespace(
                    num_cached_tokens_per_seq=packed.num_cached_tokens_per_seq,
                    num_extra_kv_tokens=2 if draft else 0,
                ),
                enable_helix=False,
                num_contexts=1,
                num_seqs=3,
                num_generations=2,
                seq_lens_kv=table.new_tensor(packed.sequence_lengths),
                block_table=table,
                _draft_alloc_cap=3,
                max_gen_seq_len=max(packed.sequence_lengths[1:]),
                gen_token_stride=4,
                is_ragged_verify=False,
                _get_copy_state=lambda **kw: None,
                _snapshot_draft_host_copies=draft,
            )
            DSAtrtllmAttentionMetadata.prepare_for_indexer_k_cache(md)
            assert table[0, :3].tolist() == [2 + offset, -1, 11 + offset]
            assert table[1, :3].tolist() == [7 + offset, 23 + offset, -1]
            assert table[2, 1] == (19 + offset if peer == 96 else -1)
            assert md.seq_lens_kv.tolist() == [128, width, width]
            assert md.gen_token_stride == 4

    # No peer forces a second page into the copy. The shortened target alone must do so.
    table.fill_(-9)
    md.num_contexts = 0
    md.num_seqs = md.num_generations = 2
    md.seq_lens_kv = table.new_tensor([2, 2])
    md.max_gen_seq_len = 2
    md.kv_cache_params = SimpleNamespace(num_cached_tokens_per_seq=[62, 29], num_extra_kv_tokens=0)
    pool = pool[1:]
    DSAtrtllmAttentionMetadata.prepare_for_indexer_k_cache(md)
    assert table[0].tolist() == [47, 63, -9, -9]
    assert table[1, 1] == -1

    empty = table.clone()
    md.num_seqs = md.num_generations = 0
    md.seq_lens_kv = table.new_empty(0)
    md.kv_cache_params.num_cached_tokens_per_seq = []
    pool = pool[:0]
    DSAtrtllmAttentionMetadata.prepare_for_indexer_k_cache(md)
    assert torch.equal(table, empty)


@pytest.mark.cpu_only
def test_floodgate_whole_model_workspace(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use the same backend lookup as KV sizing with a small profiling pool."""
    from tensorrt_llm._torch.pyexecutor._util import get_attention_workspace_fixed_bytes

    device = torch.device("cuda:1")
    weight = SimpleNamespace(device=device, dtype=torch.bfloat16)
    indexer = SimpleNamespace(
        use_fp4=False,
        compress_ratio=1,
        head_dim=128,
        n_heads=64,
        index_topk=2048,
        top_k=SimpleNamespace(needs_gvr_prior=False, decode_implementation="cuda_radix"),
    )
    layer = SimpleNamespace(
        pp_mapping=object(),
        layer_idx=0,
        num_heads_tp_cp=128,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        kv_cache_dtype="fp8",
        k_b_proj_trans=weight,
        v_b_proj=weight,
        use_cute_dsl_bf16_bmm=False,
        mqa=SimpleNamespace(indexer=indexer, has_fp8_kv_cache=True),
    )
    model = SimpleNamespace(
        attn_backend="TRTLLM",
        pretrained_config=SimpleNamespace(architectures=["DeepseekV32ForCausalLM"]),
        max_seq_len=131072,
        spec_config=SimpleNamespace(tokens_per_gen_step=4),
        sparse_attention_config=SimpleNamespace(algorithm="dsa"),
        extra_attrs={"mla_layers": {"0": lambda: layer}},
    )
    monkeypatch.setattr(fg, "_target_applies", lambda device: True)
    monkeypatch.setattr(FloodgateScanRunner, "cta_pairs", lambda device: 76)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: SimpleNamespace(cuda_stream=7))

    def estimate(graph: bool, tokens: int = 256, batch: int = 128, **kwargs) -> int:
        return get_attention_workspace_fixed_bytes(
            model,
            layer.pp_mapping,
            max_batch_size=batch,
            max_num_tokens=tokens,
            max_seq_len=4096,
            enable_cuda_graph=graph,
            **kwargs,
        )

    assert estimate(True) == 0
    fg.register_layer(layer)
    monkeypatch.setenv("FORCE_ATTENTION_KERNEL_DETERMINISTIC", "1")
    monkeypatch.setenv("FORCE_DETERMINISTIC", "1")
    eager = estimate(False)
    stride = (131072 + 256 + 512) * 2
    assert eager >= 256 * stride + 256 * 128 * 576 * 2 + 2 * 76 * 128 * (512 * 2 + 8)
    stack, _ = layer._floodgate_selector
    stack.buffers[device, 7, 4, 8192, False] = Mock()
    smaller = estimate(False)
    assert smaller == eager - 4 * (8192 + 288) * 4
    assert estimate(True) >= smaller + 256 * stride
    assert estimate(False, 8) >= 8 * stride + 8421376
    assert estimate(True, tokens_per_block=128) == 0
    assert estimate(True, enable_kv_cache_offload=True) == 0
    layer.mqa.has_fp8_kv_cache = False
    assert estimate(True) == 0
    layer.mqa.has_fp8_kv_cache = True
    seeded = estimate(True)
    monkeypatch.delenv(fg.FLOODGATE_ENV)
    assert estimate(True) == seeded > 0

    model.spec_config = None
    monkeypatch.setenv("TRTLLM_GEMM_ALLREDUCE_FUSION_ENABLED", "0")
    runner = SimpleNamespace(supported_batch_sizes=[4], dynamic_draft_len_mapping=None)
    single = estimate(True, 512, 512, graph_runner=runner)
    runner.supported_batch_sizes = [4, 8]
    assert estimate(True, 512, 512, graph_runner=runner) - single == 508 * stride

    runner.supported_batch_sizes = [33]
    serving = SimpleNamespace(cuda_stream=9)

    def rings():
        return estimate(True, 34, 34, graph_runner=runner, execution_stream=serving)

    shared = rings()
    bucket = 64 * (8192 + 288) * 4
    monkeypatch.setenv("TRTLLM_GEMM_ALLREDUCE_FUSION_ENABLED", "1")
    assert rings() == shared + bucket
    stack.buffers[device, 9, 64, 8192, False] = Mock()
    assert rings() == shared
    runner._capture_stream = SimpleNamespace(cuda_stream=7)
    stack.buffers[device, 7, 64, 8192, False] = Mock()
    assert rings() == shared - bucket
    shortened = estimate(
        True, 34, 34, graph_runner=runner, execution_stream=serving, final_max_seq_len=7296
    )
    stack.buffers.clear()
    assert (
        estimate(
            True, 34, 34, graph_runner=runner, execution_stream=serving, final_max_seq_len=7296
        )
        == shortened
    )

    stack.selectors = 2
    for batch, width, ih in [(32, 8, 32), (24, 4, 64), (32, 4, 64), (64, 4, 64)]:
        model.spec_config = SimpleNamespace(tokens_per_gen_step=width)
        model.max_seq_len = 4096
        indexer.n_heads = ih
        with patch.object(fg, "_external_bytes", wraps=fg._external_bytes) as external:
            estimate(False, batch * width, batch)
            if batch == 64:
                external.assert_called_once_with(256, 64, 128)
            else:
                external.assert_not_called()
    model.spec_config = None
    model.max_seq_len = 1024
    with patch.object(fg._Workspace, "missing_bytes", return_value=0) as missing:
        fg.workspace_bytes(
            model, max_batch_size=256, max_num_tokens=256, max_seq_len=1024, enable_cuda_graph=False
        )
        assert missing.call_args.args[0] == 0


@pytest.mark.cpu_only
def test_floodgate_dsa_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    from tensorrt_llm._torch.attention.backends.sparse.dsa.cache_manager import (
        DSACacheManager,
        DSACacheManagerV2,
    )
    from tensorrt_llm._torch.pyexecutor import _util
    from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheManager

    manager = SimpleNamespace(pp_layers=[2, 3])
    config = SimpleNamespace(max_attention_window=[4096, 8192])
    windows = KVCacheManager._resolve_max_attention_window_vec(manager, config, 8192)
    assert windows == [4096, 8192]
    _, length, windows, _ = KVCacheManager._validate_and_adjust_attention_windows(
        manager, windows, {4096: (32, 0), 8192: (32, 0)}, 64, 8192
    )
    assert length == 2048 and windows == [2048, 2048]

    creator = object.__new__(_util.KvCacheCreator)
    creator._kv_cache_manager_cls = DSACacheManager
    creator._kv_cache_config = config
    creator._unification_max_seq_len = 8195
    creator._max_seq_len = 2048
    creator._speculative_config = None
    with pytest.raises(ValueError, match="kv_cache_config.max_attention_window"):
        creator._validate_dsa_windows()
    creator._kv_cache_manager_cls = KVCacheManager
    creator._validate_dsa_windows()
    creator._kv_cache_manager_cls = DSACacheManagerV2
    for full in (None, [8195], [8195, 9000]):
        config.max_attention_window = full
        creator._validate_dsa_windows()
    creator._is_disagg = False
    creator._cache_transceiver_config = None
    creator._draft_config = SimpleNamespace(
        sparse_attention_config=SimpleNamespace(algorithm="dsa"),
        pretrained_config=SimpleNamespace(sliding_window=128, use_sliding_window=True),
    )
    monkeypatch.setattr(creator, "_should_create_separate_draft_kv_cache", lambda: True)
    monkeypatch.setattr(creator, "_get_num_draft_layers", lambda: 1)
    monkeypatch.setattr(_util, "get_kv_cache_manager_cls", lambda *a, **kw: DSACacheManagerV2)
    with pytest.raises(
        ValueError, match="kv_cache_config.max_attention_window.*draft.*sliding_window"
    ):
        creator._validate_dsa_windows()


@pytest.mark.cpu_only
def test_floodgate_capture_cleanup() -> None:
    from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.graphs import DecoderCudaGraphs

    runner = Mock(is_warmup_only=True)
    decoder = SimpleNamespace(
        cuda_graph_runner=runner,
        breakable_cuda_graph_runner=None,
        _capturing_in_one_pass=False,
        _torch_compile_bypass=nullcontext,
    )
    for fail in (False, True):
        md = SimpleNamespace()

        def model(inputs):
            assert getattr(md, "_floodgate_step", None) is None
            step = fg._step_state(inputs["attn_metadata"])
            step.selection = object()
            step.scan_plan_cache["plan"] = 1
            assert fg._step_state(md).selection is step.selection
            if fail:
                raise RuntimeError("capture failure")
            return 42

        def capture(key, fn, inputs, **kwargs):
            fn(inputs)
            assert md._floodgate_step is None
            output = fn(inputs)
            assert md._floodgate_step is None
            # A postprocessing failure can leave new state outside the forward.
            md._floodgate_step = object()
            return output

        runner.capture.side_effect = capture
        with pytest.raises(RuntimeError, match="capture failure") if fail else nullcontext():
            assert (
                DecoderCudaGraphs._run(
                    decoder,
                    object(),
                    {"attn_metadata": md},
                    model,
                    Mock(),
                    attn_metadata=md,
                    draft_kv_cache_manager=None,
                    moe_load_balancer=None,
                    enable_spec_decode=False,
                    gather_context_logits=False,
                    position_id_offsets=None,
                )
                == 42
            )
        assert md._floodgate_step is None


@pytest.mark.cpu_only
def test_floodgate_eager_table_bound(
    host_inputs: _DecodeInputs, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Inspect the real K1 operands for direct, scored, paired and replayable rows."""
    inp = host_inputs
    batch, width = 4, 4
    rows = batch * width
    table = torch.zeros((batch, 512), dtype=torch.int32, device="cpu")
    manager = SimpleNamespace(
        tokens_per_block=64,
        is_mtp_target=True,
        is_draft=False,
        max_draft_len=3,
        max_seq_len=32768,
        get_primary_pool_page_index_params=lambda _: (1, 0),
        get_indexer_k_cache_buffers=lambda _: inp.idx_kv,
    )
    md = SimpleNamespace(
        is_cuda_graph=False,
        num_contexts=0,
        num_generations=batch,
        num_ctx_tokens=0,
        kv_cache_manager=manager,
        kv_lens_cuda=table.new_empty(batch),
        indexer_k_cache_block_offsets=table,
        _cached_pool_view=inp.kv_pool,
        _cached_block_table_gen=table,
        _ensure_pool_view_cached=lambda: None,
        _generation_block_offsets_need_capacity=lambda: True,
        generation_max_kv_len=lambda: length,
        _draft_alloc_cap=3,
        in_mtp_draft_loop=False,
        device_windows_mode=False,
        is_ragged_verify=False,
        is_spec_dec_tree=False,
        is_spec_dec_dynamic_tree=False,
        kv_cache_params=SimpleNamespace(use_full_generation_page_table=False),
    )
    layer = SimpleNamespace(
        num_heads_tp=64,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        softmax_scale=1.0,
        mqa=SimpleNamespace(
            get_local_layer_idx=lambda _: 0,
            indexer=SimpleNamespace(layer_idx=0, n_heads=32, index_topk=2048),
        ),
    )
    q = inp.q.new_empty(rows, 64, 576)
    iq = inp.iq.new_empty(rows, 32, 128)
    iw = inp.iw.new_empty(rows, 32)
    launch = Mock()
    monkeypatch.setattr(scan_fp8.cute, "compile", Mock(return_value=launch))
    monkeypatch.setattr(VarlenSparseMlaDecodeRunner, "run", Mock())
    # Keep both addresses and the table pitch fixed as the column count changes.
    plan_lengths = table.new_empty(rows)
    plans = set()
    for length in (2100, 2113, 16384, 16385):
        md._floodgate_step = None
        fg.run(layer, md, [iq, iq, iw, iw, iw], q)
        args = launch.call_args.args
        idx_bt, states, scores = args[3], args[9], args[11]
        assert idx_bt.shape == (batch, (length + 63) // 64)
        assert idx_bt.data_ptr() == table.data_ptr()
        assert scores.dtype == torch.float16 and scores.data_ptr() % 16 == 0
        assert (scores.data_ptr() == states.data_ptr()) == (length == 2100)
        if length == 2113:
            assert scores.shape == (rows, 2176 + 512)
        step = fg._step_state(md)
        assert step.selection.pair_rows == (length <= 16384)
        key, _ = FloodgateScanRunner._planned(
            {}, plan_lengths, rows, 2, 4, idx_bt, width, 64, prepare_step=True
        )
        plans.add(key)
    assert len(plans) == 4
    assert not fg._host_length_bounds_step(md, 2)
    for flag in ("is_cuda_graph", "in_mtp_draft_loop", "device_windows_mode"):
        with monkeypatch.context() as context:
            context.setattr(md, flag, True)
            assert not fg._host_length_bounds_step(md, width)
    manager.is_mtp_target = False
    assert not fg._host_length_bounds_step(md, width)

    # The one-token tier can receive a device correction from a two-token verification.
    real = object.__new__(DSAtrtllmAttentionMetadata)
    real.draft_kv_cache_manager = None
    real.kv_cache_params = SimpleNamespace(
        num_extra_kv_tokens=0, use_full_generation_page_table=False
    )
    real.runtime_features = None
    real.kv_cache_manager = manager
    manager.is_mtp_target = True
    manager.max_draft_len = 1
    real._draft_alloc_cap = 1
    assert real._generation_block_offsets_need_capacity()
    assert not fg._host_length_bounds_step(real, 1)
    assert fg._host_length_bounds_step(real, 2)
    md._generation_block_offsets_need_capacity = real._generation_block_offsets_need_capacity
    md._draft_alloc_cap = 1
    length = 2112
    md.kv_lens_cuda.fill_(2113)
    md._floodgate_step = None
    fg.run(layer, md, [iq, iq, iw, iw, iw], q[:batch])
    assert launch.call_args.args[3].shape[1] == 512
    assert launch.call_args.args[11].data_ptr() != launch.call_args.args[9].data_ptr()
    real._draft_alloc_cap = 0
    assert not real._generation_block_offsets_need_capacity()
    assert fg._host_length_bounds_step(real, 1)


@pytest.mark.cpu_only
def test_floodgate_failed_selector(
    host_inputs: _DecodeInputs, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fail before the last scan retires its predecessor and restart the same bucket."""
    inp = host_inputs
    layers = []
    owner = object()
    for i in range(3):
        layer = SimpleNamespace(
            pp_mapping=owner,
            layer_idx=i,
            num_heads_tp=64,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            softmax_scale=1.0,
            mqa=SimpleNamespace(
                get_local_layer_idx=lambda _: 0,
                indexer=SimpleNamespace(n_heads=32, index_topk=2048, layer_idx=i),
            ),
        )
        fg.register_layer(layer)
        layers.append(layer)
    md = SimpleNamespace(
        is_cuda_graph=False,
        num_contexts=0,
        num_generations=2,
        num_ctx_tokens=0,
        kv_cache_manager=SimpleNamespace(
            tokens_per_block=64,
            max_seq_len=128,
            get_primary_pool_page_index_params=lambda _: (1, 0),
            get_indexer_k_cache_buffers=lambda _: inp.idx_kv,
        ),
        kv_lens_cuda=inp.kv_lens,
        indexer_k_cache_block_offsets=inp.idx_bt,
        _cached_pool_view=inp.kv_pool,
        _cached_block_table_gen=inp.idx_bt,
        _ensure_pool_view_cached=lambda: None,
        _generation_block_offsets_need_capacity=lambda: False,
        generation_max_kv_len=lambda: 128,
    )
    calls = 0

    def scan(*args, states: torch.Tensor, clear_states: torch.Tensor, **kwargs) -> None:
        nonlocal calls
        assert not states.any()
        assert (clear_states == calls % 3).all()
        calls += 1
        if calls == 3:
            raise RuntimeError("submission")
        states.fill_((calls - 1) % 3 + 1)
        clear_states.zero_()

    monkeypatch.setattr(FloodgateScanRunner, "run", scan)
    monkeypatch.setattr(VarlenSparseMlaDecodeRunner, "run", Mock())

    def forward() -> None:
        for layer in layers:
            fg.run(layer, md, [inp.iq, None, None, inp.iw, None], inp.q)

    with pytest.raises(RuntimeError, match="submission"):
        forward()
    forward()
    assert calls == 6


@pytest.mark.cpu_only
def test_floodgate_launch_storage(
    host_inputs: _DecodeInputs, monkeypatch: pytest.MonkeyPatch
) -> None:
    import cutlass

    from tensorrt_llm._torch.attention.kernels.blackwell.sparse_mla.varlen_decode_fp8 import (
        VarlenSparseMlaDecodeFP8,
        _split_count,
    )

    inp = host_inputs
    out = inp.q.new_empty((2, 64, 512), dtype=torch.bfloat16)
    lists, states = FloodgateScanRunner.scratch(2, 128, inp.q.device)
    launch = Mock()
    monkeypatch.setattr(scan_fp8.cute, "compile", Mock(return_value=launch))
    for _ in range(2):
        FloodgateScanRunner.run(*inp.args(out, 128), max_row_len=65, score_short_rows=True)
        assert launch.call_args.args[11].shape == (2, 72 + 512)
    assert launch.call_args_list[0].args[11] is not launch.call_args_list[1].args[11]
    backing = inp.q.new_empty(2**22, dtype=torch.uint8)
    FloodgateScanRunner.run(
        *inp.args(out, 128),
        max_row_len=65,
        score_short_rows=True,
        score_workspace=backing.view(torch.float16),
    )
    assert launch.call_args.args[11].data_ptr() == backing.data_ptr()
    for rows, heads, cap, splits in [(4, 48, 7296, 19), (5, 32, 7680, 15)]:
        assert _split_count(rows, heads, cap // 128, 76, False, False) == splits
        assert (
            VarlenSparseMlaDecodeRunner.workspace_bound(rows, 1, heads, 8192, 2048, 76)
            >= rows * splits * 128 * 514 * 4
        )
    for stream in (True, False):
        for _ in range(2):
            VarlenSparseMlaDecodeRunner.run(
                *inp.attention_args(out, 128),
                lists=lists,
                states=states,
                attend_only=True,
                stream_k=stream,
                split_kv=None if stream else 2,
            )
        ws = launch.call_args.args[4]
        assert ws is not launch.call_args_list[-2].args[4]
        assert ws.nbytes == (8 * 128 * (512 * 2 + 8) if stream else 4 * 128 * (512 * 4 + 8))
        VarlenSparseMlaDecodeRunner.run(
            *inp.attention_args(out, 128),
            lists=lists,
            states=states,
            attend_only=True,
            stream_k=stream,
            split_kv=None if stream else 2,
            workspace=backing,
        )
        assert launch.call_args.args[4].data_ptr() == backing.data_ptr()
    with pytest.raises(ValueError, match="INT32"):
        VarlenSparseMlaDecodeFP8.get_workspace_size(16, 1, 512, 1024, 32, cutlass.Float32)
    misaligned = inp.q.new_empty(inp.q.numel() + 1)[1:].view_as(inp.q)
    with pytest.raises(ValueError, match="16-byte"):
        VarlenSparseMlaDecodeRunner.run(
            misaligned,
            *inp.attention_args(out, 128)[1:],
            lists=lists,
            states=states,
            attend_only=True,
        )
    with pytest.raises(ValueError, match="request_lens"):
        FloodgateScanRunner.run(
            *inp.args(out, 128), rows_per_request=2, request_lens=inp.kv_lens[1:]
        )
    for lens in (inp.kv_lens[:0], inp.kv_lens[:1], inp.kv_lens.repeat(2)[::2]):
        with pytest.raises(ValueError, match="groups"):
            scan_plan(lens, 2, 4, inp.idx_bt, 2, 64)


@pytest.mark.parametrize("rpr", [1, 2])
def test_floodgate_strided_pages_and_scale(blackwell: torch.device, rpr: int) -> None:
    """Only the sampled keys have a nonzero dot product after the FP32 scale."""
    # One cluster must pass the eighth slot even for the smallest scan geometry.
    length = 4096
    inp = _make_decode_inputs(1, rpr, length, 64, 64, device=blackwell)
    inp.iq.view(torch.uint8).fill_(0x38)
    inp.iw.zero_()
    inp.iw[:, 0] = 1
    packed = inp.idx_kv.flatten(1)
    keys = packed[:, : 64 * 128].view(-1, 64, 128)
    keys.zero_()
    keys[1::2, :16].fill_(0x68)  # E4M3 64
    packed[:, 64 * 128 :].view(torch.float32).fill_(2.0**-26)
    pool = torch.zeros_like(inp.idx_kv[:, None].expand(-1, 2, -1, -1, -1)).contiguous()
    pool[:, 1].copy_(inp.idx_kv)
    out = inp.q.new_empty((rpr, 64, 512), dtype=torch.bfloat16)
    expected = (
        torch.arange(32, device=blackwell)[:, None] * 128 + 64 + torch.arange(16, device=blackwell)
    ).flatten()
    for pages in (inp.idx_kv, pool[:, 1]):
        inp.idx_kv = pages
        lists, states = FloodgateScanRunner.run(
            *inp.args(out, length), rows_per_request=rpr, sample_z=0.5, max_clusters=1
        )
        assert (states[:, 0] == 512).all()
        assert (states[:, 4] == 0x0800).all()  # 8192 * 2**-26 = 2**-13
        assert torch.equal(lists[:, :512].sort().values, expected.expand(rpr, -1))


@pytest.mark.parametrize("local", [True, False])
def test_floodgate_active_negative_infinity(blackwell: torch.device, local: bool) -> None:
    """An active -Inf threshold must reject a nonsampled NaN in either gate path."""
    inp = _make_decode_inputs(1, 2, 4096, 64, 32, device=blackwell)
    inp.iq.view(torch.uint8).fill_(0x38)
    inp.iw.zero_()
    inp.iw[:, 0] = -1
    packed = inp.idx_kv.flatten(1)
    packed[:, : 64 * 128].fill_(0x38)
    scales = packed[:, 64 * 128 :].view(torch.float32)
    scales.fill_(1024)
    scales[0, 0] = torch.nan
    out = inp.q.new_empty((2, 64, 512), dtype=torch.bfloat16)
    lists, states = FloodgateScanRunner.run(
        *inp.args(out, 4096), rows_per_request=2, pair_rows=True, list_gates=local, sample_z=0.5
    )
    assert (states[:, 4] == 0xFC00).all()
    assert states[0, 0] == 4095
    ids = lists.flatten()[:4095].sort().values
    expected = torch.arange(1, 4096, device=blackwell, dtype=torch.int32) | (3 << 29)
    expected[-1] ^= 1 << 29
    assert torch.equal(ids, expected.sort().values)


def test_floodgate_weight_overflow(
    blackwell: torch.device, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only one token in a warp overflows. Check product and sum overflow separately."""
    inp = _make_decode_inputs(1, 2, 4096, 64, 32, device=blackwell)
    inp.iq.view(torch.uint8).fill_(0x7E)
    inp.iw.zero_()
    inp.iw[:, 0] = 1
    packed = inp.idx_kv.flatten(1)
    packed[:, : 64 * 128].fill_(0x38)
    packed[:, 64 * 128 :].view(torch.float32).fill_(1)
    unit = inp.iw.new_empty(2)
    scores = FloodgateScanRunner.scores_buffer(2, 4096, blackwell)
    monkeypatch.setattr(FloodgateScanRunner, "scores_buffer", Mock(return_value=scores))
    out = inp.q.new_empty((2, 64, 512), dtype=torch.bfloat16)
    for count, exponent in ((1, 120), (4, 117)):
        inp.iw[0, :count] = float(2**exponent)
        q, w = rescale_fp8_tokens(inp.iq, inp.iw, unit=unit)
        assert (q.float() == 0.875).all()
        assert (w[0, :count] == 1 / count).all() and w[1, 0] == 1
        assert unit.tolist() == [2.0 ** (-exponent - 9) / count, 2.0**-9]
        scores.fill_(torch.nan)
        FloodgateScanRunner.run(
            *inp.args(out, 4096),
            rows_per_request=2,
            inline_rescale=True,
            sample_z=0.5,
            local_scores=False,
        )
        assert (scores[:, :4095] == 112).all()


def test_floodgate_pv_mass_and_wrapping(blackwell: torch.device) -> None:
    """Move the peak across the first tile boundary and wrap the four-stage V ring."""
    inp = _make_decode_inputs(1, 1, 2048, 64, 32, device=blackwell)
    runner = VarlenSparseMlaDecodeRunner
    lists, states = runner.scratch(1, 2048, blackwell)
    lists[0] = torch.arange(2048, device=blackwell)
    states.zero_()
    states[0, 0] = 2048
    out = inp.q.new_empty((1, 64, 512), dtype=torch.bfloat16)

    def check(splits: int, inplace: bool) -> None:
        runner.run(
            *inp.attention_args(out, 2048),
            lists=lists,
            states=states,
            attend_only=True,
            split_kv=splits,
            kv_inplace=inplace,
            umma_ptx=True,
        )
        ref = _reference_sparse_mla(inp.q, inp.kv_pool, lists, states[:, 0], inp.scale)
        error = (out.float() - ref).norm(dim=-1)
        assert (error < 0.05 * ref.norm(dim=-1)).all()

    for inplace in (True, False):
        check(2, inplace)
    inp.q.view(torch.uint8).zero_()
    inp.q.view(torch.uint8)[:, :, 512] = 0x48  # E4M3 4
    for peak in (0, 128):
        kv = torch.zeros(2048, 576, device=blackwell)
        # Check constant, peak-only and signed values on the same fixed list.
        kv[:, 0] = 1
        kv[:, 2] = -1
        kv[peak, 1:3] = 1
        kv[peak, 512] = 7
        inp.kv_pool = kv.to(inp.q.dtype)
        for gap in (9.8, 12.48, 18.0):
            inp.scale = gap / 28
            check(1, True)
            prob = 1 / (1 + 2047 * math.exp(-gap))
            ref = kv.new_tensor([1, prob, 2 * prob - 1])
            torch.testing.assert_close(
                out[..., :3].float(), ref.expand(1, 64, 3), rtol=0.005, atol=0
            )
            assert (out[..., 1] == ref[1].bfloat16()).all()


@pytest.mark.parametrize("splits,combine", [(3, False), (2, True), (3, True)])
def test_floodgate_split_mass(blackwell: torch.device, splits: int, combine: bool) -> None:
    """Large equal logits must retain the mass of a partial last tile."""
    runner = VarlenSparseMlaDecodeRunner
    cap = 128 * splits
    inp = _make_decode_inputs(1, 1, cap, 64, 32, device=blackwell)
    lists, states = runner.scratch(1, cap, blackwell)
    states.zero_()
    lists[0] = torch.arange(cap, device=blackwell)
    inp.q.view(torch.uint8).zero_()
    inp.q.view(torch.uint8)[:, :, 512:] = 0x7E
    kv = torch.zeros(cap, 576, device=blackwell)
    kv[:, 512:] = 448
    kv[:, 0] = 384
    kv[-128:, 1] = 1
    inp.kv_pool = kv.to(inp.q.dtype)
    inp.scale = math.log(2) * 4
    out = inp.q.new_empty((1, 64, 512), dtype=torch.bfloat16)
    for length in (cap, cap - 32):
        states[0, 0] = length
        runner.run(
            *inp.attention_args(out, cap),
            lists=lists,
            states=states,
            attend_only=True,
            split_kv=splits,
            split_combine=combine,
            split_combine_helpers=False,
        )
        assert runner.switches["split_combine"] == combine
        assert (out[:, :, 0] == 384).all()
        expected = (128 + length - cap) / length
        torch.testing.assert_close(
            out[:, :, 1].float(),
            torch.full_like(out[:, :, 1].float(), expected),
            rtol=0.005,
            atol=0,
        )
    if splits == 3:
        # 42 products of 448 squared plus one or two give consecutive raw maxima.
        query = torch.zeros_like(inp.q, dtype=torch.float32)
        query[..., 512:554] = 448
        query[..., 554] = 1
        kv.zero_()
        kv[:, 512:554] = 448
        kv[:256, 554] = 1
        kv[256, 554] = 2
        kv[:256, 0] = 1
        inp.q = query.to(inp.q.dtype)
        inp.kv_pool = kv.to(inp.q.dtype)
        inp.scale = math.log(2) * 8
        states[0, 0] = 257
        runner.run(
            *inp.attention_args(out, cap),
            lists=lists,
            states=states,
            attend_only=True,
            split_kv=splits,
            split_combine=combine,
            split_combine_helpers=False,
        )
        logits = kv[:257] @ query[0, 0]
        assert (logits.min().item(), logits.max().item()) == (8429569, 8429570)
        expected_mass = torch.softmax((logits - logits.max()) * inp.scale, dim=0)[:256].sum()
        assert expected_mass.bfloat16() == 0.5
        assert (out[..., 0] == expected_mass.bfloat16()).all()
    if not combine:
        # Normalizing after the scale would overflow FP32 before the division.
        inp.q.view(torch.uint8).zero_()
        inp.kv_pool.view(torch.uint8).fill_(0x38)
        runner.run(
            *inp.attention_args(out, cap),
            lists=lists,
            states=states,
            attend_only=True,
            split_kv=splits,
            split_combine=False,
            output_scale=2.0**120,
        )
        assert (out == 2.0**120).all()


def test_floodgate_private_lists(blackwell: torch.device) -> None:
    """A tied first query cannot consume its neighbor's reservation budget."""
    inp = _make_decode_inputs(1, 2, 32768, 64, 32, device=blackwell)
    inp.iq.view(torch.uint8).fill_(0x38)
    inp.iw.zero_()
    inp.iw[1, 0] = 1
    packed = inp.idx_kv.flatten(1)
    packed[:, : 64 * 128].fill_(0x38)
    scales = packed[:, 64 * 128 :].view(torch.float32)
    scales.fill_(1)
    scales[-64:] = 2
    lists, states = FloodgateScanRunner.scratch(2, 8192, blackwell)
    states.zero_()
    lists.fill_(-1)
    out = inp.q.new_empty((2, 64, 512), dtype=torch.bfloat16)
    sel = fg.run_scan_only(
        SimpleNamespace(softmax_scale=inp.scale),
        SimpleNamespace(_cached_block_table_gen=inp.idx_bt),
        inp.q,
        inp.kv_pool,
        inp.iq,
        inp.iw,
        inp.idx_kv,
        inp.idx_bt,
        inp.kv_lens,
        out,
        lists,
        states,
        rows=2,
        n=2,
        topk=2048,
        stride=8,
        z=0.5,
        scan_rows=2,
        pair_rows=True,
        scan_plan_cache=None,
        block_scale=1,
        block_offset=0,
        max_len=32768,
    )
    assert not sel.pair_rows
    assert states[:, 0].tolist() == [32767, 4096]
    assert lists[0].unique().numel() == 8192 and ((lists[0] >= 0) & (lists[0] < 32767)).all()
    assert torch.equal(lists[1, :4096].sort().values, torch.arange(28672, 32768, device=blackwell))
    assert (lists[1, 4096:] == -1).all()


@pytest.mark.parametrize("length", [32, 4096])
def test_floodgate_generation(
    blackwell: torch.device, length: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run the DSA custom op with real BF16 projections and a native FP8 cache append."""
    from tensorrt_llm._torch.attention.backends.sparse.dsa import custom_ops
    from tensorrt_llm._torch.attention.mla import MLA
    from tensorrt_llm.quantization import QuantMode

    heads = 16
    capacity = max(64, length)
    inp = _make_decode_inputs(1, 1, capacity, heads, 32, device=blackwell)
    inp.kv_lens.fill_(length)
    gen = torch.Generator(device=blackwell).manual_seed(24836)

    def rand(*shape: int) -> torch.Tensor:
        return (torch.randn(*shape, device=blackwell, generator=gen) * 0.125).bfloat16()

    q = rand(1, heads, 192)
    latent = rand(1, 576)
    output = q.new_empty(1, heads * 128)
    packed = inp.idx_kv.flatten(1)
    packed[:, : 64 * 128].fill_(0x38)
    scales = packed[:, 64 * 128 :].view(torch.float32)
    scales.fill_(1)
    scales[1::2, :16] = 2
    scales[-1, -1] = 2
    inp.iq.view(torch.uint8).fill_(0x38)
    inp.iw.zero_()
    inp.iw[:, 0] = 1
    offsets = inp.idx_bt.view(1, 1, 1, -1).repeat(1, 1, 2, 1)
    pointers = torch.tensor(
        [[[inp.kv_pool.data_ptr(), 0], [0, 0]]], dtype=torch.int64, device="cpu"
    )
    mapping = torch.tensor([[0, 0]], dtype=torch.int32, device="cpu")
    table = q.new_zeros((capacity, 64, 2), dtype=torch.float32)
    table[:, :, 0] = 1
    table[length - 1, :, 0] = 0
    table[length - 1, :, 1] = 1
    manager = SimpleNamespace(
        tokens_per_block=64,
        max_seq_len=capacity,
        get_primary_pool_page_index_params=lambda _: (1, 0),
        get_indexer_k_cache_buffers=lambda _: inp.idx_kv,
    )
    md = SimpleNamespace(
        num_contexts=0,
        num_generations=1,
        num_ctx_tokens=0,
        num_tokens=1,
        num_seqs=1,
        is_cuda_graph=False,
        kv_lens_cuda=inp.kv_lens,
        kv_cache_manager=manager,
        _cached_block_table_gen=inp.idx_bt,
        _cached_pool_view=inp.kv_pool,
        indexer_k_cache_block_offsets=inp.idx_bt,
        _ensure_pool_view_cached=lambda: None,
        _generation_block_offsets_need_capacity=lambda: False,
        generation_max_kv_len=lambda: length,
        mla_cu_q_rows=inp.idx_bt.new_full((4,), -1),
        mla_cu_kv_seqlens=inp.idx_bt.new_full((4,), -2),
        _mla_scheduler_buffers_valid=False,
    )

    appends = 0

    def append(
        fused: torch.Tensor,
        pe: torch.Tensor,
        kv: torch.Tensor,
        meta: SimpleNamespace,
        cu_q: torch.Tensor,
        cu_kv: torch.Tensor,
        counter: torch.Tensor,
        s1: torch.Tensor,
        s2: torch.Tensor,
        quant: torch.Tensor,
        **flags: bool,
    ) -> None:
        nonlocal appends
        appends += 1
        assert not meta._mla_scheduler_buffers_valid
        assert cu_q.shape == cu_kv.shape == (2,)
        assert cu_q.data_ptr() == md.mla_cu_q_rows.data_ptr()
        assert cu_kv.data_ptr() == md.mla_cu_kv_seqlens.data_ptr()
        torch.ops.trtllm.mla_rope_generation(
            fused,
            pe,
            kv,
            table,
            cu_q,
            cu_kv,
            counter,
            s1,
            s2,
            quant,
            meta.kv_lens_cuda,
            torch.tensor([length], dtype=torch.int32, device="cpu"),
            torch.tensor([length - 1], dtype=torch.int32, device="cpu"),
            0,
            offsets,
            pointers,
            mapping,
            None,
            None,
            None,
            None,
            None,
            [None, None],
            1,
            0,
            heads,
            1,
            576,
            0,
            64,
            capacity,
            1,
            int(QuantMode.FP8_KV_CACHE),
            1.0,
            1536,
            512,
            128,
            64,
            128,
            True,
            **flags,
        )

    indexer = SimpleNamespace(
        layer_idx=0,
        index_topk=2048,
        n_heads=32,
        head_dim=128,
        use_fp4=False,
        compress_ratio=1,
        top_k=SimpleNamespace(needs_gvr_prior=False, decode_implementation="cuda_radix"),
        _update_k_cache=lambda *_: None,
        maybe_join_prev_topk_copy=lambda: None,
    )
    mqa = SimpleNamespace(
        indexer=indexer,
        has_fp8_kv_cache=True,
        get_local_layer_idx=lambda _: 0,
        prepare_sparse_write=lambda _: None,
        prefetch_next_sparse_history=lambda _: None,
        mla_rope_generation=append,
    )
    mla = SimpleNamespace(
        mqa=mqa,
        layer_idx=0,
        pp_mapping=object(),
        kv_cache_dtype="fp8",
        apply_rotary_emb=False,
        use_cute_dsl_bf16_bmm=False,
        num_heads_tp=heads,
        num_heads_tp_cp=heads,
        qk_head_dim=192,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        kv_lora_rank=512,
        v_head_dim=128,
        softmax_scale=inp.scale,
        k_b_proj_trans=rand(heads, 512, 128),
        v_b_proj=rand(heads, 128, 512),
        _locality_domain_k_b_proj_trans_shards=None,
        _locality_domain_v_b_proj_shards=None,
    )
    mla._bmm_bf16_out = MLA._bmm_bf16_out.__get__(mla)
    fg.register_layer(mla)
    monkeypatch.setattr(custom_ops, "_extract_extra_attrs", lambda _: (md, mla))
    history = inp.kv_pool.float()

    def rotate(x: torch.Tensor) -> torch.Tensor:
        return torch.stack((-x[..., 1::2], x[..., ::2]), dim=-1).flatten(-2)

    history[length - 1] = (
        torch.cat((latent[0, :512], rotate(latent[0, 512:]))).to(inp.q.dtype).float()
    )
    torch.ops.trtllm.mla_dsa_attn_inplace(
        q,
        latent[:, :512],
        latent[:, 512:],
        latent,
        [inp.iq, inp.iq[:, 0], inp.iw[:, :1], inp.iw, inp.iw],
        None,
        "0",
        output,
    )
    assert appends == 1
    assert torch.equal(inp.kv_pool.float(), history)
    positions = torch.arange(length, device=blackwell)
    ids = (
        positions
        if length <= 2048
        else positions[
            ((positions % 128 >= 64) & (positions % 128 < 80)) | (positions == length - 1)
        ]
    )
    sel = fg._step_state(md).selection
    assert sel.states[0, 0] == ids.numel()
    assert torch.equal(sel.topk_indices_global[0, : ids.numel()].sort().values, ids)
    absorbed = torch.einsum(
        "thk,hlk->thl", q[..., :128].float(), mla.k_b_proj_trans.float()
    ).bfloat16()
    query = torch.cat((absorbed, rotate(q[..., 128:])), dim=-1).to(inp.q.dtype).float()
    selected = history[ids]
    probs = torch.softmax(query @ selected.T * inp.scale, dim=-1)
    ref = torch.einsum("thl,hvl->thv", probs @ selected[:, :512], mla.v_b_proj.float())
    assert (output.float().view_as(ref) - ref).norm() < 0.05 * ref.norm()

    if length == 32:
        # Replay the entire prologue with a new append position and poisoned FMHA prefixes.
        graph = torch.cuda.CUDAGraph()
        md.is_cuda_graph = True
        md._floodgate_step = None
        with torch.cuda.graph(graph):
            fg.forward_generation(
                mla, q, md, output, latent, [inp.iq, inp.iq, inp.iw, inp.iw, inp.iw]
            )
        replay = fg._step_state(md).selection
        for end in (17, 48):
            inp.kv_lens.fill_(end)
            graph.replay()
            assert replay.states[0, 0] == end
            history[end - 1] = latent[0].to(inp.q.dtype).float()
            assert torch.equal(inp.kv_pool.float(), history)
            query = torch.cat((absorbed, q[..., 128:]), dim=-1).to(inp.q.dtype).float()
            probs = torch.softmax(query @ history[:end].T * inp.scale, dim=-1)
            ref = torch.einsum("thl,hvl->thv", probs @ history[:end, :512], mla.v_b_proj.float())
            assert (output.float().view_as(ref) - ref).norm() < 0.05 * ref.norm()
        assert not md._mla_scheduler_buffers_valid
        assert (md.mla_cu_q_rows == -1).all() and (md.mla_cu_kv_seqlens == -2).all()
