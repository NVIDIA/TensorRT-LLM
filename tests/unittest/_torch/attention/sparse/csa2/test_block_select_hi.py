# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The block selection's launch forms on SM107 select exactly the reference's picks and publication."""

import contextlib

import pytest
import torch

from tensorrt_llm._torch.attention.backends.sparse.csa2 import block_select as bs

try:
    import cutlass.cute  # noqa: F401

    _HAVE_CUTE_DSL = True
except ImportError:
    _HAVE_CUTE_DSL = False

_ON_SM107 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 7)
sm107 = pytest.mark.skipif(
    not (_ON_SM107 and _HAVE_CUTE_DSL),
    reason="the narrow owner rows are SM107's (1024 threads per SM); needs the CuTe DSL",
)

SOURCE_WIDTH = 996608  # the candidate source's columns at a 996608-token maximum sequence
OWNER_WIDTH = SOURCE_WIDTH // 2  # the FULL owners' (ratio 2)
PUBLISH_K = 2048
_BIG = 1 << 20
_KEY_MAX = (1 << 32) - 1

# Overrides forcing each launch form (rows and width permitting); forms a case already ran are skipped.
OWNER_FORMS = {
    "rule": {},
    "256": dict(_OWNER_WAVE=0, _ROWS_PER_SM=_BIG),
    "256x4": dict(_OWNER_WAVE=0, _ROWS_PER_SM=0),
    "192x5": dict(_OWNER_WAVE=192, _OWNER_WAVE_ROWS_PER_SM=0),
    "160x6": dict(_OWNER_WAVE=160, _OWNER_WAVE_ROWS_PER_SM=0),
}
_ONLY_512 = dict(_PUBLISH_ROWS_PER_SM=_BIG, _PUBLISH_WAVE_ROWS_PER_SM=_BIG)
SOURCE_FORMS = {
    "rule": {},
    "512": dict(_ONLY_512, _PUB2=0),
    "512x2": dict(_ONLY_512, _PUB2=1),
    "256x3": dict(_PUBLISH_ROWS_PER_SM=0, _PUBLISH_WAVE_ROWS_PER_SM=_BIG),
    "256x4": dict(
        _PUBLISH_ROWS_PER_SM=_BIG, _PUBLISH_WAVE_ROWS_PER_SM=0, _PUBLISH_256_ROWS_PER_SM=_BIG
    ),
}
_OWNER_EXPECTED = {
    (threads, min_blocks, fast)
    for threads, min_blocks in ((256, 0), (256, 4), (192, 5), (160, 6))
    for fast in (False, True)
}
_SOURCE_EXPECTED = {
    (threads, min_blocks, fast)
    for threads, min_blocks in ((512, 0), (512, 2), (256, 4))
    for fast in (False, True)
}


@contextlib.contextmanager
def _forced(**attrs):
    saved = {name: getattr(bs, name) for name in attrs}
    try:
        for name, value in attrs.items():
            setattr(bs, name, value)
        yield
    finally:
        for name, value in saved.items():
            setattr(bs, name, value)


def _form(rows, width, publish_k):
    geometry = bs._rule_geometry(torch.cuda.current_device())
    assert geometry is not None, "the launch rules apply on SM107"
    return bs._launch_form(rows, width, publish_k, *geometry)


def _slots(width, publish_k):
    return -(-8 * min(publish_k, -(-width // 8)) // 32) * 32


# ---------------------------------------------------------------------------------------------------- inputs


def _visible(rows, width, history, gen):
    """Visible lengths of k3 groups of four rows (+0..3) over histories up to ``history`` columns."""
    requests = -(-rows // 4)
    u = torch.rand(requests, generator=gen, device="cuda", dtype=torch.float64)
    short = torch.exp(u * torch.log(torch.tensor(float(history), dtype=torch.float64)))
    long = history * (0.9 + 0.1 * u)
    base = torch.where(torch.arange(requests, device="cuda") % 2 == 0, short, long).long()
    visible = base.repeat_interleave(4)[:rows] + torch.arange(rows, device="cuda") % 4
    visible[1:16] = history - 3 * torch.arange(15, device="cuda")
    for row, length in enumerate((0, 1, 7, 8, 33, 4097, width, width - 7)):
        visible[20 + row] = length
    return visible.clamp(0, width).to(torch.int32)


def _inputs(rows, width, history, seed, top_k):
    """(logits, block_max32, valid, visible) as the split-row scorer leaves them, with crafted rows."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    visible = _visible(rows, width, history, gen)
    span = int(visible.max())
    ld = -(-width // 256) * 256
    logits = torch.empty(rows, ld, device="cuda")
    logits[:, :span].normal_(0.2, 1.6, generator=gen)
    cols = torch.arange(span, device="cuda")
    rnd = torch.randn(span, generator=gen, device="cuda")
    # k-th place ties: few distinct values
    logits[1, :span] = torch.round(rnd * 8) / 8
    # every logit equal (the lowest backed visible columns), then every logit -inf
    logits[2, :span] = 1.0
    logits[3, :span] = float("-inf")
    # fewer finite logits than picks: the -inf ones are selected after them, lowest column first
    logits[4, :span] = torch.where(cols % 997 == 0, rnd, float("-inf"))
    # +0 / -0 (equal keys) with a few positive values
    signs = torch.randint(0, 2, (span,), generator=gen, device="cuda") * 2 - 1
    logits[5, :span] = torch.where(cols % 97 == 0, rnd.abs() + 0.5, signs * 0.0)
    # distinct keys sharing their high digits (every radix digit refines)
    perm = torch.randperm(1 << 22, generator=gen, device="cuda")[:span]
    logits[6, :span] = 1 + perm.float() * 2**-23
    # one binade above the rest: exactly the picks' count of positions, then one less than the published blocks
    for row, count in ((7, top_k), (8, PUBLISH_K - 1)):
        logits[row, :span] = torch.rand(span, generator=gen, device="cuda") + 1
        blocks = max(int(visible[row]) // 8 - 2, 1)
        lifted = torch.randperm(blocks, generator=gen, device="cuda")[:count] * 8
        logits[row, lifted] += 63
    # far outliers (the fast select's capped first range): one huge positive and one huge negative value
    logits[9, :span] = -rnd.abs() - 1
    logits[9, 5] = 3e38
    logits[9, 6] = -3e38
    # equal maxima in every 32-column block
    logits[10, :span] = torch.round(rnd * 2) / 2 - 10
    logits[10, : span - span % 32 : 32] = 4.0
    valid = torch.rand(rows, -(-width // 64) + 3, generator=gen, device="cuda") > 0.05
    valid[11, ::3] = False
    # rows whose newest page (the pinned block's) is unbacked
    for row in (12, 13, 25):
        valid[row, max(int(visible[row]) - 1, 0) // 64] = False
    cols_ld = torch.arange(ld, device="cuda")
    for r0 in range(0, rows, 64):
        r1 = min(rows, r0 + 64)
        hole = ~valid[r0:r1].gather(1, (cols_ld // 64)[None, :].expand(r1 - r0, -1))
        hole |= cols_ld[None, :] >= visible[r0:r1, None]
        logits[r0:r1].masked_fill_(hole, float("inf"))
    bm32 = torch.empty(rows, -(-width // 128) * 4, device="cuda")
    covered = bm32.shape[1] * 32
    for r0 in range(0, rows, 64):
        r1 = min(rows, r0 + 64)
        seen = cols_ld[None, :covered] < visible[r0:r1, None]
        x = logits[r0:r1, :covered].masked_fill(~seen, float("-inf"))
        bm32[r0:r1] = x.view(r1 - r0, -1, 32).amax(-1)
    return logits[:, :width], bm32, valid, visible


# ------------------------------------------------------------------------------------------------- reference


def _ordered(x):
    """The kernel's order-preserving key of FP32 values as int64 (-0 as +0; never 0 for a non-NaN value)."""
    b = x.contiguous().view(torch.int32).long()
    b = torch.where(b == -(1 << 31), 0, b)
    return torch.where(b < 0, -1 - b, b + (1 << 31))


def _top(keys, k):
    """Per row the columns of the ``k`` largest positive keys, increasing, ``-1`` padded to ``k``."""
    kk = min(k, keys.shape[1])
    kth = torch.topk(keys, kk, dim=1).values[:, -1:]
    above = keys > kth
    tied = (keys == kth) & (keys > 0)
    take = above | (tied & (tied.cumsum(1) <= kk - above.sum(1, keepdim=True)))
    rows, cols = take.nonzero(as_tuple=True)
    counts = take.sum(1)
    out = torch.full((keys.shape[0], k), -1, dtype=torch.int32, device=keys.device)
    slot = torch.arange(rows.numel(), device=keys.device) - (counts.cumsum(0) - counts)[rows]
    out[rows, slot] = cols.int()
    return out


def _reference(logits, valid, visible, top_k, publish_k, slots):
    """(picks, (positions, block ids, counts) or None) of the flat selection, 128 rows at a time."""
    rows, width = logits.shape
    picks = torch.empty(rows, top_k, dtype=torch.int32, device="cuda")
    pub = None
    if publish_k:
        pub = (
            torch.full((rows, slots), -1, dtype=torch.int32, device="cuda"),
            torch.empty(rows, slots // 8, dtype=torch.int32, device="cuda"),
            torch.empty(rows, dtype=torch.int32, device="cuda"),
        )
    for r0 in range(0, rows, 128):
        r1 = min(rows, r0 + 128)
        vis = visible[r0:r1].long()
        span = max(-(-int(vis.max()) // 8) * 8, 8)
        cols = torch.arange(span, device="cuda")
        seen = cols[None, :] < vis[:, None]
        values = torch.nn.functional.pad(
            logits[r0:r1, : min(span, width)], (0, span - min(span, width))
        )
        keys = torch.where(seen, _ordered(values), 0)
        picks[r0:r1] = _top(torch.where(valid[r0:r1, cols // 64], keys, 0), top_k)
        if not publish_k:
            continue
        block_keys = keys.view(r1 - r0, -1, 8).amax(-1)
        block_pages = torch.arange(span // 8, device="cuda") // 8
        block_keys = torch.where(valid[r0:r1, block_pages], block_keys, 0)
        pin = ((vis - 1) // 8).clamp_min(0)[:, None]
        pinned = torch.where(vis[:, None] > 0, _KEY_MAX, block_keys.gather(1, pin))
        blocks = _top(block_keys.scatter(1, pin, pinned), publish_k).long()
        live = blocks >= 0
        c = live.sum(1)
        first = (8 * blocks)[:, :, None] + torch.arange(8, device="cuda")
        positions = torch.where(live[:, :, None] & (first < vis[:, None, None]), first, -1).flatten(
            1
        )
        n = min(slots, positions.shape[1])
        pub[0][r0:r1, :n] = positions[:, :n].int()
        last = torch.where(c > 0, blocks.gather(1, (c - 1).clamp_min(0)[:, None])[:, 0], 0)
        ids = torch.where(live, blocks, last[:, None])
        ids = torch.cat([ids, last[:, None].expand(-1, max(slots // 8 - ids.shape[1], 0))], 1)
        pub[1][r0:r1] = ids[:, : slots // 8].int()
        visible_in = (vis[:, None] - 8 * blocks).clamp(0, 8)
        pub[2][r0:r1] = torch.where(live, visible_in, 0).sum(1).int()
    return picks, pub


# ------------------------------------------------------------------------------------------------- the forms


def _outputs(rows, width, top_k, publish_k):
    """Outputs holding sentinels (a column past the row, -7) where the kernel must write."""
    picks = torch.full((rows, top_k), width, dtype=torch.int32, device="cuda")
    if not publish_k:
        return picks, None
    slots = _slots(width, publish_k)
    return picks, (
        torch.full((rows, slots), -7, dtype=torch.int32, device="cuda"),
        torch.full((rows, slots // 8), -7, dtype=torch.int32, device="cuda"),
        torch.full((rows,), -7, dtype=torch.int32, device="cuda"),
    )


def _equal(got, want, what):
    picks, pub = got
    ref_picks, ref_pub = want
    bad = (picks != ref_picks).any(1).nonzero().flatten().tolist()
    assert not bad, f"{what}: picks differ in rows {bad[:8]}"
    if ref_pub is not None:
        for name, a, b in zip(("positions", "block ids", "counts"), pub, ref_pub):
            bad = (a != b).view(a.shape[0], -1).any(1).nonzero().flatten().tolist()
            assert not bad, f"{what}: publication {name} differ in rows {bad[:8]}"


def _scribble(outputs):
    outputs[0].fill_(-5)
    if outputs[1] is not None:
        for t in outputs[1]:
            t.fill_(-5)


def _check_forms(rows, width, top_k, publish_k, history, seed, expected, replay_new=False):
    """Every form of ``expected`` (and the rule's) on one input set, eagerly and from CUDA graphs."""
    logits, bm32, valid, visible = _inputs(rows, width, history, seed, top_k)
    slots = _slots(width, publish_k)
    want = _reference(logits, valid, visible, top_k, publish_k, slots)
    runs = {}
    for fast in (0, 1):
        for name, overrides in (SOURCE_FORMS if publish_k else OWNER_FORMS).items():
            arm = dict(overrides, _FAST=fast) if name != "rule" else {}
            with _forced(**arm):
                form = _form(rows, width, publish_k)
                if form in runs:
                    continue
                outputs = _outputs(rows, width, top_k, publish_k)
                bs.block_select_(logits, bm32, valid, visible, outputs[0], outputs[1], publish_k)
                torch.cuda.synchronize()
                what = f"rows {rows} width {width} top {top_k} publish {publish_k} form {form} ({name})"
                _equal(outputs, want, what)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    bs.block_select_(
                        logits, bm32, valid, visible, outputs[0], outputs[1], publish_k
                    )
                runs[form] = (graph, outputs, what)
    covered = {(threads, min_blocks, fast) for threads, min_blocks, _, fast in runs}
    assert expected <= covered, f"forms not reached: {sorted(expected - covered)}"
    for graph, outputs, what in runs.values():
        _scribble(outputs)
        graph.replay()
        torch.cuda.synchronize()
        _equal(outputs, want, what + " [graph replay]")
    if replay_new:
        for dst, src in zip(
            (logits, bm32, valid, visible), _inputs(rows, width, history, seed + 1, top_k)
        ):
            dst.copy_(src)
        want = _reference(logits, valid, visible, top_k, publish_k, slots)
        for graph, outputs, what in runs.values():
            _scribble(outputs)
            graph.replay()
            torch.cuda.synchronize()
            _equal(outputs, want, what + " [graph replay, new inputs]")


@sm107
@pytest.mark.parametrize("rows", [255, 640, 1020, 1200])
@torch.inference_mode()
def test_owner_forms(rows):
    """FULL owners (512 picks, no publication) at the owners' width over ~160K-token histories (80K columns)."""
    _check_forms(rows, OWNER_WIDTH, 512, 0, 80000, 7100 + rows, _OWNER_EXPECTED, rows == 1020)


@sm107
@pytest.mark.parametrize(
    "rows,width",
    [(255, SOURCE_WIDTH), (640, OWNER_WIDTH), (1020, SOURCE_WIDTH), (1200, SOURCE_WIDTH)],
)
@torch.inference_mode()
def test_source_forms(rows, width):
    """Candidate sources (512 picks, 2048 published blocks) over ~160K-token histories (160K columns)."""
    expected = set(_SOURCE_EXPECTED)
    if len(bs._first_tiers(width, 256)) <= 3:
        expected |= {(256, 3, False), (256, 3, True)}
    _check_forms(rows, width, 512, PUBLISH_K, 160000, 7300 + rows, expected, rows == 1020)


@sm107
@torch.inference_mode()
def test_owner_forms_top_256():
    """FULL owners selecting 256 (fewer parents than threads at every level of the narrow rows)."""
    _check_forms(1020, OWNER_WIDTH, 256, 0, 80000, 7500, _OWNER_EXPECTED)
