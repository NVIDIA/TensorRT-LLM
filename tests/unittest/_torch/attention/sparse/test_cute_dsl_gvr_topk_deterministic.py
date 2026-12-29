# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Deterministic self-sampling GVR top-K: fixed selected set, fixed order, optional ascending rows."""

import pytest
import torch

from tensorrt_llm._torch.kernels.blackwell.top_k import gvr_topk_decode_self_sampling_host as ss
from tensorrt_llm._utils import get_sm_version

skip_not_supported = pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() not in ss.SUPPORTED_SM_VERSIONS,
    reason="self-sampling GVR kernels target sm_90a, sm_100a and sm_103a",
)
skip_not_sm100 = pytest.mark.skipif(
    get_sm_version() not in (100, 103),
    reason=f"CuTe DSL GVR Top-K only supports SM 100/103, got SM {get_sm_version()}",
)

# (batch, n, k): one shape per kernel family (reg, reg_clus, clus, main R=1, main SPLIT)
_SHAPES = [
    (1, 8192, 512),
    (64, 32768, 1024),
    (64, 131072, 512),
    (128, 32768, 2048),
    (1, 524288, 1024),
    (256, 32783, 1024),
    (512, 32783, 2048),
    (256, 131087, 2048),
    (512, 131075, 1024),
    (4, 32771, 2048),  # reg_clus with K=2048
]
_PATTERNS = ["unique", "quantized", "equal", "boundary", "clustered"]


def _row(n: int, k: int, pattern: str) -> torch.Tensor:
    gen = torch.Generator().manual_seed(20261011 + n)
    base = torch.randperm(n, generator=gen).float() / n
    if pattern == "unique":
        return base
    if pattern == "quantized":
        return base.bfloat16().float()
    if pattern == "equal":
        return torch.ones(n)
    if pattern == "clustered":
        # Concentrate high scores in the chunks owned by a single warp.
        indices = torch.arange(n)
        return base + 2 * ((indices // 4) % 512 < 32).float()
    perm = torch.randperm(n, generator=gen)  # 64 ties straddling the boundary, 16 of them selected
    row = torch.zeros(n)
    row[perm[: k - 16]] = 2
    row[perm[k - 16 : k + 48]] = 1
    return row


def _oracle(row: torch.Tensor, k: int) -> set:
    """{score > tau} + the smallest indices among {score == tau}: stable sort by (-score, index)."""
    order = torch.sort(-row, stable=True).indices
    return set(order[:k].tolist())


def _run(scores, k, n, **kw):
    b = scores.shape[0]
    if scores.shape[1] % 16:
        scores = torch.nn.functional.pad(scores, (0, -scores.shape[1] % 16))
    lengths = torch.full((b,), n, dtype=torch.int32, device="cuda")
    out = torch.empty((b, k), dtype=torch.int32, device="cuda")
    ss.run_varlen(scores, lengths, out, max_seq_len=n, **kw)
    torch.cuda.synchronize()
    return out


@skip_not_supported
@pytest.mark.parametrize("pattern", _PATTERNS)
@pytest.mark.parametrize("b,n,k", _SHAPES)
def test_deterministic_set_and_order(b, n, k, pattern):
    row = _row(n, k, pattern)
    scores = row.cuda().unsqueeze(0).repeat(b, 1)
    oracle = _oracle(row, k)
    outs = [_run(scores, k, n, deterministic=True) for _ in range(4)]
    for out in outs:
        assert torch.equal(out, outs[0])  # fixed order across launches
        for r in (0, b - 1):
            assert set(out[r].tolist()) == oracle  # fixed selected set, smaller index wins ties


@skip_not_supported
@pytest.mark.parametrize("b,n,k", _SHAPES[::2])
def test_deterministic_sorted(b, n, k):
    row = _row(n, k, "quantized")
    scores = row.cuda().unsqueeze(0).repeat(b, 1)
    out = _run(scores, k, n, deterministic=True, sorting="ascending")
    assert torch.equal(out, out.sort(dim=1).values)
    assert set(out[0].tolist()) == _oracle(row, k)


@skip_not_supported
@pytest.mark.parametrize("rows,n,k", [(1, 8192, 512), (149, 32768, 1024), (297, 32768, 2048)])
def test_deterministic_prefill(rows, n, k):
    """Prefill windows [ks, ke) per row: oracle set in the local frame, fixed order, ascending option."""
    gen = torch.Generator().manual_seed(20261012 + n)
    scores = torch.randperm(rows * n, generator=gen).float().view(rows, n).bfloat16().float().cuda()
    ks = torch.randint(0, n // 4, (rows,), generator=gen, dtype=torch.int32)
    ke = n - torch.randint(0, n // 4, (rows,), generator=gen, dtype=torch.int32)
    out = torch.empty((rows, k), dtype=torch.int32, device="cuda")
    runs = []
    for _ in range(3):
        ss.run_prefill(scores, ks.cuda(), ke.cuda(), out, deterministic=True)
        torch.cuda.synchronize()
        runs.append(out.clone())
    assert torch.equal(runs[0], runs[1]) and torch.equal(runs[1], runs[2])
    for r in (0, rows - 1):
        row = scores[r, int(ks[r]) : int(ke[r])].cpu()
        assert set(runs[0][r].tolist()) == _oracle(row, k)  # local frame: column - ks
    ss.run_prefill(scores, ks.cuda(), ke.cuda(), out, deterministic=True, sorting="ascending")
    torch.cuda.synchronize()
    assert torch.equal(out, out.sort(dim=1).values)
    assert torch.equal(out.sort(dim=1).values, runs[0].sort(dim=1).values)


@skip_not_supported
def test_default_path_is_the_original_kernel():
    b, n, k = _SHAPES[2]
    row = _row(n, k, "unique")
    scores = row.cuda().unsqueeze(0).repeat(b, 1)
    out = _run(scores, k, n)
    assert set(out[0].tolist()) == _oracle(row, k)  # exact set on tie-free data
    with pytest.raises(ValueError):
        _run(scores, k, n, sorting="ascending")  # sorting needs deterministic=True


@skip_not_sm100
@pytest.mark.parametrize("deterministic", [False, True])
def test_main_varlen_mtp_mixed_lengths(deterministic):
    """Main-family MTP rows mask poisoned tails and pad short rows with -1."""
    num_rows, width, top_k = 128, 65536, 2048
    assert ss.route(num_rows, width, width, top_k, det=deterministic)["kernel"] == "main"
    next_n, compress_ratio = 2, 4
    row = _row(width, top_k, "unique")
    lengths = torch.tensor(
        [
            -compress_ratio,
            0,
            (top_k - 1) * compress_ratio,
            top_k * compress_ratio,
            top_k * compress_ratio + 1,
            (top_k + 1) * compress_ratio,
            width * compress_ratio,
            (width + 1) * compress_ratio,
        ],
        dtype=torch.int32,
    ).repeat(num_rows // (next_n * 8))
    row_indices = torch.arange(num_rows)
    effective_lengths = (
        (lengths[row_indices // next_n] - next_n + row_indices % next_n + 1) // compress_ratio
    ).clamp(0, width)
    scores = row.unsqueeze(0).repeat(num_rows, 1)
    scores[torch.arange(width)[None, :] >= effective_lengths[:, None]] = 1e30
    scores = scores.cuda()
    lengths = lengths.cuda()
    out = torch.full((num_rows, top_k), -99, dtype=torch.int32, device="cuda")
    oracles = {
        valid_length: _oracle(row[:valid_length], top_k)
        for valid_length in set(effective_lengths.tolist())
        if valid_length > top_k
    }

    ss.run_varlen(
        scores,
        lengths,
        out,
        next_n=next_n,
        compress_ratio=compress_ratio,
        max_seq_len=width * compress_ratio,
        deterministic=deterministic,
    )
    torch.cuda.synchronize()
    out_host = out.cpu()
    for row_index, valid_length in enumerate(effective_lengths.tolist()):
        if valid_length <= top_k:
            expected = torch.full((top_k,), -1, dtype=torch.int32)
            expected[:valid_length] = torch.arange(valid_length, dtype=torch.int32)
            assert torch.equal(out_host[row_index], expected)
        else:
            assert set(out_host[row_index].tolist()) == oracles[valid_length]


# The LL owner step on the attention-TP chain: one request of six decode rows (visible lengths keys - 5 .. keys) of a
# 204,800 / 409,600-column logits buffer, k 512, 3 % unmapped pages.
_FOLD_SHAPES = [(204800, 4096), (204800, 60000), (204800, 173056), (409600, 315000)]
# plus rows whose K-th score sits in a tie class of most of the row (unwritten KV pages score 0): the deterministic
# build's tie paths
_FOLD_PATTERNS = _PATTERNS + ["zero_prefix", "few_above"]


def _fold_row(width: int, keys: int, k: int, pattern: str) -> torch.Tensor:
    if pattern not in ("zero_prefix", "few_above"):
        return _row(width, k, pattern)
    gen = torch.Generator().manual_seed(20261217 + keys)
    row = torch.zeros(width)
    if pattern == "zero_prefix":  # scored keys only at the end of the rows
        row[keys - 1500 : keys] = torch.randn(1500, generator=gen)
    else:  # a third of the top-K above the tie class, anywhere
        row[torch.randperm(keys - 5, generator=gen)[: k // 3]] = 1.0
    return row


@skip_not_supported
@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("r_cap", [4, 8])
@pytest.mark.parametrize("pattern", _FOLD_PATTERNS)
@pytest.mark.parametrize("width,keys", _FOLD_SHAPES)
def test_deterministic_fold_is_the_separate_finalize(width, keys, pattern, r_cap, masked):
    """A deterministic launch folding CSA2's paged finalize writes the unfolded launch + ``finalize_selection_`` rows
    bit for bit, eagerly and replayed."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2.kernel import finalize_selection_

    rows, k, page = 6, 512, 64
    row = _fold_row(width, keys, k, pattern)
    gen = torch.Generator().manual_seed(width + keys)
    valid = torch.rand(rows, -(-width // page), generator=gen) >= 0.03
    scores = row.unsqueeze(0).repeat(rows, 1)
    if masked:
        scores = scores.masked_fill(~valid.repeat_interleave(page, 1)[:, :width], float("-inf"))
    scores, valid = scores.cuda(), valid.cuda()
    vis = torch.arange(keys - rows + 1, keys + 1, dtype=torch.int32, device="cuda")

    def fold(out):
        fd = dict(valid=valid, visible=vis, width=width, page=page, done=False)
        ss.run_varlen(scores, vis, out, max_seq_len=width, wide_cta_rows=True, deterministic=True, pdl=True,
                      r_cap=r_cap, finalize=fd)  # fmt: skip
        return fd["done"]

    out = torch.zeros(rows, k, dtype=torch.int32, device="cuda")
    assert fold(out), "the deterministic launch folds the finalize"
    sep = torch.zeros(rows, k, dtype=torch.int32, device="cuda")
    ss.run_varlen(
        scores, vis, sep, max_seq_len=width, wide_cta_rows=True, deterministic=True, r_cap=4
    )
    finalize_selection_(sep, width, valid=valid, row_lengths=vis, shuffle=True)
    torch.cuda.synchronize()
    assert torch.equal(out, sep)
    host, valid_host = scores.cpu(), valid.cpu()
    for r in (0, rows - 1):
        n = int(vis[r])
        want = sorted(i for i in _oracle(host[r, :n], k) if bool(valid_host[r, i // page]))
        assert out[r, : len(want)].tolist() == want and bool((out[r, len(want) :] == -1).all())
    # two chained launches (each a programmatic dependent of the previous one) captured and replayed
    outs = [torch.zeros(rows, k, dtype=torch.int32, device="cuda") for _ in range(2)]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for o in outs:
            fold(o)
    for _ in range(2):
        for o in outs:
            o.fill_(-7)
        graph.replay()
        torch.cuda.synchronize()
        assert all(torch.equal(o, out) for o in outs)


@pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() != 103, reason="SM103 owner scan"
)
@pytest.mark.parametrize("width,native,selected", [(204800, 4, 4), (409600, 8, 2)])
def test_deterministic_six_row_owner_scan(monkeypatch, width, native, selected):
    """Check warm and cold owner launches on tied rows without changing the default route."""
    keys, page, k = 173056, 64, 512
    scores = _fold_row(width, keys, k, "few_above").repeat(6, 1).cuda()
    valid = torch.ones((6, width // page), dtype=torch.bool, device="cuda")
    valid[:, 2::19] = False
    scores.masked_fill_(~valid.repeat_interleave(page, 1), float("-inf"))
    visible = torch.arange(keys - 5, keys + 1, dtype=torch.int32, device="cuda")
    reference = torch.empty((6, k), dtype=torch.int32, device="cuda")
    candidate = torch.empty_like(reference)
    cold = torch.empty_like(reference)
    dev = ss._device()
    compile_cluster = dev.get_compiled__clus
    launches = []
    miss = False

    def select(tpl, **kwargs):
        if kwargs.get("fin_k") != k:
            return compile_cluster(tpl, **kwargs)
        if tpl[1] == 2:
            assert kwargs["fused_merge"] and kwargs["det"] and kwargs["pdl"]
            if miss:
                assert kwargs["cached_only"]
                return None
        compiled = compile_cluster(tpl, **kwargs)
        assert compiled is not None

        def launch(*args):
            launches.append(tpl[1])
            return compiled(*args)

        return launch

    monkeypatch.setattr(dev, "get_compiled__clus", select)

    def run(out, short):
        fd = dict(valid=valid, visible=visible, width=width, page=page, done=False)
        if short:
            fd["short_scan"] = True
        ss.run_varlen(
            scores,
            visible,
            out,
            max_seq_len=width,
            wide_cta_rows=True,
            deterministic=True,
            pdl=True,
            r_cap=8,
            finalize=fd,
        )
        assert fd["done"]

    run(reference, False)
    run(candidate, True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        miss = True
        run(cold, True)
        miss = False
        run(candidate, True)
        run(reference, False)
    assert launches == [native, selected, native, selected, native]
    for shift in (0, 113):
        visible.sub_(shift)
        graph.replay()
        assert torch.equal(candidate, reference)
        assert torch.equal(cold, reference)
