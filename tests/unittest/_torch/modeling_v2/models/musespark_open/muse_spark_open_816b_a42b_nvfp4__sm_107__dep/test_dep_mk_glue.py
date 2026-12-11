# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The megakernel glue region (``mk/glue``, ``mk_glue.py``) of the DEP target.

Host: the installer serves exactly the glue levers, swaps function references only, and the
``t_path`` hook defaults to None (the TEP op).

Device (sm_107a):

* ``ShardTopK`` (class V) gives ``draft_shard_topk``'s int32 words bit for bit: random logits at
  1..256 rows of a 50512-column virtual shard (the model's draft head: 202048 / 4), ties of one
  value and across the top-k boundary, +-inf and NaN, a canonical-key table, the deployed
  drafter's canonical-key table with the TEP head's tie-order probes, value layouts anywhere on
  the BF16 number line (with the kernel's path counters), top_k 1..32, and a CUDA graph replay;
  calls it does not take (halves layout, short chunks) run the TEP op.
* ``Fixup`` (class N) is within ``mk_glue.FIXUP_TOLERANCE`` of the eager built-in arithmetic at
  b 1..32 (and the b 24-32 band of a full decode step) and blocks of 1..16 keys, returns the paged
  result unchanged on the last block position, takes the call-site layouts (strided q / k, the
  FMHA's out view), is deterministic and equal under a CUDA graph replay; calls outside its
  shapes run the built-in function.
  Tolerance reason: the built-in scores are a TF32 einsum (10-bit mantissa operands) and its
  ``P V`` a BF16 GEMM with its own accumulation order; the kernel uses BF16 tensor-core MMAs
  with FP32 accumulators in other orders, so results move by about one BF16 rounding of the
  output.
"""

from __future__ import annotations

import importlib
import math

import pytest
import test_modeling_v2_dep as base  # noqa: E402  (same directory; prepend import mode)

_DEP_DIR = base._DEP_DIR


def test_the_glue_installer_serves_the_glue_levers_only():
    text = (_DEP_DIR / "mk_glue.py").read_text()
    assert "def install(" in text and "def post_load(" in text
    assert "__class__" not in text  # function references only, nothing re-classed
    t_path = (_DEP_DIR / "t_path.py").read_text()
    assert "GLUE_SHARD_TOPK = None" in t_path


def _sm107() -> bool:
    try:
        import torch

        return torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 7)
    except Exception:  # noqa: BLE001 - any import / driver problem means no device here
        return False


pytestmark_device = pytest.mark.skipif(not _sm107(), reason="needs an sm_107a device")


def _glue():
    return importlib.import_module(f"{base._DEP_PKG}.mk.glue")


def _tep_topk():
    head = importlib.import_module(f"{base._TEP_PKG}.kernels.draft_head.head")
    return head.draft_shard_topk


SHARD = 202048 // 4


def _logits(rows, shard, seed, scale=4.0):
    import torch

    g = torch.Generator(device="cpu").manual_seed(seed)
    return (torch.randn((rows, shard), generator=g) * scale).to("cuda", torch.bfloat16)


def _canon():
    """A non-decreasing canonical-key table, identity on a band, groups of 4 outside it."""
    import torch

    keys = torch.arange(1 << 16, dtype=torch.int32)
    lo, hi = 0x3000, 0xC800
    table = keys.clone()
    table[:lo] = (keys[:lo] // 4) * 4
    table[hi + 1 : 0xFFFF] = (keys[hi + 1 : 0xFFFF] // 4) * 4
    table[0xFFFF] = 0xFFFF
    return table.cuda(), (lo, hi)


@pytestmark_device
@pytest.mark.parametrize("rows", [1, 7, 56, 189, 208, 216, 232, 256])
def test_shard_topk_is_bitwise_the_tep_op(rows):
    import torch

    glue = _glue()
    op = glue.ShardTopK(glue.library("check"), _tep_topk())
    x = _logits(rows, SHARD, rows)
    got = op(x, 16, glue.CHUNK, 32)
    assert op.declined == 0
    assert torch.equal(got, _tep_topk()(x, 16, glue.CHUNK, 32))
    assert torch.equal(got, glue.shard_topk_reference(x))
    canon, band = _canon()
    got = op(x, 16, glue.CHUNK, 32, canon=canon, canon_band=band)
    want = _tep_topk()(x, 16, glue.CHUNK, 32, canon=canon, canon_band=band)
    assert torch.equal(got, want)


@pytestmark_device
def test_shard_topk_ties_and_special_values():
    import torch

    glue = _glue()
    op = glue.ShardTopK(glue.library("check"), _tep_topk())
    tie = torch.full((3, SHARD), -2.25, dtype=torch.bfloat16, device="cuda")
    few = (torch.arange(SHARD, device="cuda") % 3).to(torch.bfloat16).reshape(1, SHARD)
    special = _logits(2, SHARD, 5)
    special[0, 3] = float("inf")
    special[0, 4100] = float("-inf")
    special[1, 7] = float("nan")
    special[1, 50000] = float("nan")
    zeros = torch.zeros((2, SHARD), dtype=torch.bfloat16, device="cuda")
    zeros[1] = -0.0
    for x in (tie, few, special, zeros):
        assert torch.equal(op(x, 16, glue.CHUNK, 32), _tep_topk()(x, 16, glue.CHUNK, 32))


@pytestmark_device
def test_shard_topk_row_strided_view_and_graph_replay():
    import torch

    glue = _glue()
    op = glue.ShardTopK(glue.library("lean"), _tep_topk())
    full = _logits(27 * 7, 4 * SHARD, 3)
    view = full.reshape(27 * 7 * 4, SHARD)
    want = _tep_topk()(view, 16, glue.CHUNK, 32)
    static_out = [None]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        op(view, 16, glue.CHUNK, 32)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_out[0] = op(view, 16, glue.CHUNK, 32)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(static_out[0], want)
    full.copy_(_logits(27 * 7, 4 * SHARD, 4))
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(static_out[0], _tep_topk()(view, 16, glue.CHUNK, 32))


@pytestmark_device
def test_shard_topk_declines_what_it_does_not_take():
    glue = _glue()
    calls = []

    def fallback(*args, **kwargs):
        calls.append(kwargs)
        return "fallback"

    op = glue.ShardTopK(glue.library("check"), fallback)
    x = _logits(2, SHARD, 1)
    assert op(x, 16, glue.CHUNK, 32, rank=0, num_ranks=4) == "fallback"
    assert op(_logits(2, 4096 + 8, 1), 16, glue.CHUNK, 32) == "fallback"  # 8-column tail chunk
    assert op(x, 16, 2048, 32) == "fallback"
    assert op.declined == 3


def _served_shapes(rows, shard, seed):
    """Logit rows whose top-k sits anywhere on the BF16 number line: a body centred below 0
    (the top-k straddles 0), values near 0 (a wide BF16 key span), integer-valued (heavy ties),
    one far outlier per chunk, the top of a chunk packed into adjacent columns, and the raw
    drafter scale (|x| up to a few hundred)."""
    import torch

    g = torch.Generator(device="cpu").manual_seed(seed)
    n = torch.randn((rows, shard), generator=g)
    out = {
        "below0": n * 10.0 - 30.0,
        "near0": n * 0.01,
        "ints": torch.round(n * 3.0),
        "outlier": n * 2.0 - 8.0,
        "packed": n * 1.0,
        "raw": n * 40.0 - 20.0,
    }
    out["outlier"][:, ::4096] = 200.0
    for c in range(0, shard - 64, 4096):
        out["packed"][:, c + 100 : c + 140] = 50.0 + torch.arange(40, dtype=torch.float32) / 8
    return {k: v.to("cuda", torch.bfloat16) for k, v in out.items()}


class _Drafter:
    """The deployed drafter's logit transform attributes (output multiplier, final softcap)."""

    logit_multiplier = 0.1767766952966369
    logit_softcap = 20.0


def _drafter_transform():
    dflash = importlib.import_module("tensorrt_llm._torch.models.modeling_dflash")
    lt = importlib.import_module(f"{base._TEP_PKG}.kernels.draft_head.logit_transform")
    _Drafter.apply_draft_logit_transform = dflash.DFlashForCausalLM.apply_draft_logit_transform
    import torch

    return lt.build(_Drafter(), torch.device("cuda"))


@pytestmark_device
@pytest.mark.parametrize("rows", [7, 216])
def test_shard_topk_bitwise_on_every_value_layout_and_its_paths(rows):
    import torch

    glue = _glue()
    op = glue.ShardTopK(glue.library("check"), _tep_topk())
    transform = _drafter_transform()
    canons = [{}, dict(canon=transform.canon, canon_band=transform.band)]
    for name, x in _served_shapes(rows, SHARD, rows).items():
        for kw in canons:
            op.stats = torch.zeros(len(glue.TOPK_STATS), dtype=torch.int32, device="cuda")
            got = op(x, 16, glue.CHUNK, 32, **kw)
            assert torch.equal(got, _tep_topk()(x, 16, glue.CHUNK, 32, **kw)), (name, bool(kw))
            stats = dict(zip(glue.TOPK_STATS, op.stats.tolist()))
            items = rows * (-(-SHARD // glue.CHUNK))
            assert stats["rank"] + stats["slots"] + stats["chunk"] == items, (name, stats)
            if name in ("below0", "near0", "outlier", "raw"):
                # Distinct-valued tops never need the whole-chunk search, whatever their scale.
                assert stats["chunk"] == 0, (name, stats)
    op.stats = None
    assert op.declined == 0


@pytestmark_device
def test_shard_topk_the_drafter_tie_groups_and_the_tep_probes():
    """The TEP head's tie-order probes (band edges, tie groups of the drafter's transform on
    the shards' first / last columns) with the deployed drafter's canonical-key table."""
    import torch

    glue = _glue()
    head = importlib.import_module(f"{base._TEP_PKG}.kernels.draft_head.head")
    op = glue.ShardTopK(glue.library("check"), _tep_topk())
    transform = _drafter_transform()
    assert transform is not None
    canon = dict(canon=transform.canon, canon_band=transform.band)
    vocab = 4 * SHARD
    for full in head.tie_order_probes(vocab, SHARD, transform, torch.device("cuda")):
        view = full.reshape(-1, SHARD)
        for kw in ({}, canon):
            assert torch.equal(
                op(view, 16, glue.CHUNK, 32, **kw), _tep_topk()(view, 16, glue.CHUNK, 32, **kw)
            )
    saturated = torch.full((2, SHARD), 2000.0, dtype=torch.bfloat16, device="cuda")
    saturated[1, ::3] = -3000.0
    for kw in ({}, canon):
        assert torch.equal(
            op(saturated, 16, glue.CHUNK, 32, **kw),
            _tep_topk()(saturated, 16, glue.CHUNK, 32, **kw),
        )


@pytestmark_device
@pytest.mark.parametrize("top_k", [1, 8, 32])
def test_shard_topk_other_top_k(top_k):
    import torch

    glue = _glue()
    op = glue.ShardTopK(glue.library("check"), _tep_topk())
    x = _logits(9, SHARD, 40 + top_k)
    tie = torch.full((1, SHARD), 0.5, dtype=torch.bfloat16, device="cuda")
    for t in (x, tie):
        assert torch.equal(op(t, top_k, glue.CHUNK, 32), glue.shard_topk_reference(t, top_k))
    assert op.declined == 0


def _fixup_inputs(B, S=8, H=8, G=16, D=128, seed=0, call_site=True):
    """Inputs in the layouts of the drafter's call site (``modeling_dflash``): Q / K come out
    of RoPE as [B, H, S, D] and are transposed to [B, S, H, D] views."""
    import torch

    g = torch.Generator(device="cpu").manual_seed(seed)

    def rnd(*shape, scale=1.0):
        return (torch.randn(shape, generator=g) * scale).to("cuda", torch.bfloat16)

    if call_site:
        q = rnd(B, H * G, S, D).transpose(1, 2).reshape(B, S, H, G, D)  # a view
        k = rnd(B, H, S, D).transpose(1, 2)
    else:
        q = rnd(B, S, H, G, D)
        k = rnd(B, S, H, D)
    v = rnd(B, S, H, D)
    out = rnd(B * S, H * G, D, scale=0.5).view(B, S, H, G, D)
    lse = (torch.randn((B * S, H * G), generator=g) * 2.0 + 3.0).to("cuda").view(B, S, H, G)
    offsets = torch.arange(S, device="cuda")
    later = (offsets[None, :] > offsets[:, None]).tril(1 << 20)
    return out, lse, q, k, v, D**-0.5, later


def _close(got, want, tol):
    err = (got.float() - want.float()).abs()
    bound = tol * want.float().abs().clamp_min(1.0)
    return bool((err <= bound).all()), float(err.max())


@pytestmark_device
@pytest.mark.parametrize("B", [1, 2, 5, 16, 24, 26, 27, 29, 32])
def test_fixup_is_within_tolerance_of_the_builtin(B):
    import torch

    glue = _glue()
    mk_glue = importlib.import_module(f"{base._DEP_PKG}.mk_glue")
    op = glue.Fixup(glue.library("check"), glue.fixup_reference)
    args = _fixup_inputs(B, seed=B)
    got = op(*args)
    assert op.declined == 0
    want = glue.fixup_reference(*args)
    ok, worst = _close(got, want, mk_glue.FIXUP_TOLERANCE)
    assert ok, worst
    # The last block position has no later key: the paged result comes back unchanged.
    assert torch.equal(got[:, -1], args[0][:, -1])
    assert torch.equal(got, op(*args))  # deterministic


@pytestmark_device
@pytest.mark.parametrize("S", [1, 3, 8, 12, 16])
def test_fixup_other_block_sizes(S):
    import torch

    glue = _glue()
    mk_glue = importlib.import_module(f"{base._DEP_PKG}.mk_glue")
    op = glue.Fixup(glue.library("check"), glue.fixup_reference)
    args = _fixup_inputs(5, S=S, seed=20 + S)
    got = op(*args)
    assert op.declined == 0
    ok, worst = _close(got, glue.fixup_reference(*args), mk_glue.FIXUP_TOLERANCE)
    assert ok, (S, worst)
    assert torch.equal(got[:, -1], args[0][:, -1])


@pytestmark_device
def test_fixup_contiguous_inputs_and_graph_replay():
    import torch

    glue = _glue()
    op = glue.Fixup(glue.library("lean"), glue.fixup_reference)
    args = _fixup_inputs(27, seed=3, call_site=False)
    eager = op(*args)
    out = [None]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        op(*args)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out[0] = op(*args)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out[0], eager)


@pytestmark_device
def test_fixup_declines_what_it_does_not_take():
    import torch

    glue = _glue()
    op = glue.Fixup(glue.library("check"), lambda *a: "fallback")
    out, lse, q, k, v, scale, later = _fixup_inputs(2, D=64)
    assert op(out, lse, q, k, v, scale, later) == "fallback"
    out, lse, q, k, v, scale, later = _fixup_inputs(2, S=17)
    assert op(out, lse, q, k, v, scale, later) == "fallback"
    out, lse, q, k, v, scale, later = _fixup_inputs(2)
    assert op(out.float(), lse, q, k, v, scale, later) == "fallback"
    out, lse, q, k, v, scale, later = _fixup_inputs(1)
    assert op(out[:0], lse[:0], q[:0], k[:0], v[:0], scale, later) == "fallback"  # no request
    assert op.declined == 4
    del torch


@pytestmark_device
def test_fixup_against_the_compiled_builtin():
    """The installed function (``@maybe_compile``) and the eager reference agree within the same
    tolerance as the kernel: the tolerance covers the built-in's own compile variance too."""
    glue = _glue()
    mk_glue = importlib.import_module(f"{base._DEP_PKG}.mk_glue")
    dflash = importlib.import_module("tensorrt_llm._torch.models.modeling_dflash")
    builtin = dflash.block_upper_triangle_fixup
    if isinstance(builtin, glue.Fixup):
        builtin = builtin.fallback
    args = _fixup_inputs(26, seed=9)
    op = glue.Fixup(glue.library("check"), builtin)
    ok, worst = _close(op(*args), builtin(*args), mk_glue.FIXUP_TOLERANCE)
    assert ok, worst
    assert math.isfinite(worst)
