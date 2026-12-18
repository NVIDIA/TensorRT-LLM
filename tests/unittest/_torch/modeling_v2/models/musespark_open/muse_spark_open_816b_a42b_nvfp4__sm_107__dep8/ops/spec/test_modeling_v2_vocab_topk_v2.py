# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the dep8 entry vocab_topk_fold_v2 (gen lever ``drafter_topk_v2``, on top of ``drafter_logit_fold``).

Every cell of ``VocabTopKFoldV2.CELLS``, with the table built by ``transform_table`` from the drafter's own
``DFlashForCausalLM.apply_draft_logit_transform`` (on a stand-in carrying the served multiplier and softcap) and ``lo
= tie_lo(table)``, against ``torch.topk(apply_draft_logit_transform(x), 16, dim=-1)`` -- the built-in computation --
and against the fold (``vocab_topk_fold``): values bit for bit (NaN payloads included) and indices equal (tie order),
as [rows, V] and as the drafter's [B, 7, V], eagerly and as a CUDA-graph replay. The cells cover the in-program exact
fallback (all-equal rows, saturated rows, fewer than 16 parts of a split holding a finite value, the last and shorter
split starved) and every BF16 bit pattern.

``tie_lo`` against a brute-force definition (both transforms); a decreasing transform is declined; the kernel's
one-compare candidate rule equals "raw key >= lo or NaN" for every group start and every raw key.

The lever (``gen_levers.install_drafter_logit_fold(..., topk_v2=True)``): from ``MIN_ROWS`` rows the fold runs v2,
below it the fold's own launches; a transform whose tie groups fail the check keeps the fold; both paths give the
built-in bits. Never inside a capture: the table and ``lo`` are built on the first eager call.

The transform is the one-pass soft cap; the table and the reference both come from the drafter's method.
"""

from __future__ import annotations

import zlib
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8 import (  # noqa: E501
    gen_levers,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.spec import (  # noqa: E501
    vocab_topk_v2 as v2mod,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.spec.vocab_topk import (  # noqa: E501
    TOP_K,
    transform_table,
    vocab_topk_fold,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.spec.vocab_topk_v2 import (  # noqa: E501
    MIN_ROWS,
    split_layout,
    tie_lo,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.spec.vocab_topk_v2 import (  # noqa: E501
    vocab_topk_fold_v2 as op,
)
from tensorrt_llm._torch.models.modeling_dflash import DFlashForCausalLM
from tensorrt_llm._torch.speculative import dflash as _dflash

__extra_import_path__ = ["../../../../..", "."]
from _validating import certifying  # noqa: E402,F401

assert torch.cuda.is_available(), "vocab_topk_fold_v2 requires a CUDA device"
VOCAB = 202048
#: The Muse Spark Open DFlash 2 drafter's transform (its config: output_multiplier, final_logit_softcapping).
MULTIPLIER, SOFTCAP = 0.1767766952966369, 20.0


def drafter(transform):
    if transform == "identity":
        return SimpleNamespace(logit_multiplier=1.0, logit_softcap=None)
    return SimpleNamespace(logit_multiplier=MULTIPLIER, logit_softcap=SOFTCAP)


def builtin_transform(model, logits):
    """The drafter's own method (unbound, on a stand-in with its two attributes); FP32 out."""
    return DFlashForCausalLM.apply_draft_logit_transform(model, logits).float()


def make_inputs(spec, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    rows, vocab = spec["rows"], spec.get("vocab", VOCAB)
    if spec.get("exhaustive"):
        bits = torch.arange(65536, dtype=torch.int32, device="cuda").to(torch.int16)
        perm = torch.randperm(65536, generator=g, device="cuda")
        return bits[perm].view(torch.bfloat16).reshape(rows, vocab).contiguous()
    if spec.get("all_equal"):
        return torch.full((rows, vocab), 1.5, dtype=torch.bfloat16, device="cuda")
    x = torch.randn(rows, vocab, generator=g, device="cuda") * 12
    if spec.get("saturated"):
        x = (
            x * 40
        )  # |logit| x multiplier / softcap >> 1: tanh rounds to exactly 1 for much of the top
    if spec.get("wide_ties"):
        x = x / 12
        x[:, torch.randint(0, vocab, (40,), generator=g, device="cuda")] = 7.0
        x[:, torch.randint(0, vocab, (8,), generator=g, device="cuda")] = 9.0
    x = x.to(torch.bfloat16)
    splits, wpp = split_layout(vocab)
    part, split = 2 * wpp, 2 * wpp * 64
    if spec.get(
        "few_finite"
    ):  # 10 finite values per split, each in its own part: T = -inf in every split
        y = torch.full_like(x, float("-inf"))
        cols = torch.tensor(
            [s * split + p * part + 37 * p % part for s in range(splits) for p in range(10)],
            device="cuda",
        )
        cols = cols[cols < vocab]
        y[:, cols] = x[:, cols]
        x = y
    if spec.get(
        "last_split_few_finite"
    ):  # only the last (shorter) split starved: 12 finite values in 12 parts
        last = (splits - 1) * split
        x[:, last:] = float("-inf")
        cols = torch.tensor([last + p * part + 11 for p in range(12)], device="cuda")
        x[:, cols] = (torch.randn(rows, 12, generator=g, device="cuda") * 12).to(torch.bfloat16)
    if spec.get("special"):
        cols = torch.randint(0, vocab, (rows, 6), generator=g, device="cuda")
        x.scatter_(1, cols[:, :2], float("nan"))
        x.scatter_(1, cols[:, 2:3], float("inf"))
        x.scatter_(1, cols[:, 3:4], float("-inf"))
        x.scatter_(1, cols[:, 4:5], 0.0)
        x.scatter_(1, cols[:, 5:6], -0.0)
        nans = torch.tensor(
            [0x7FC1, 0x7F81, 0x7FFF, -63, -127, -1], dtype=torch.int16, device="cuda"
        )  # both signs
        x.view(torch.int16)[:, :6] = nans
    return x.contiguous()


def check(out, ref):
    (v, i), (rv, ri) = out, ref
    assert torch.equal(i, ri), f"{int((i != ri).sum())} indices differ"
    assert torch.equal(v.view(torch.int32), rv.view(torch.int32)), "values differ"


def bf16_keys():
    """(raw radix key, BF16 pattern, NaN?) of every 16-bit pattern, int64 on the CPU."""
    b = torch.arange(65536, dtype=torch.int64)
    nan = ((b & 0x7F80) == 0x7F80) & ((b & 0x7F) != 0)
    key = torch.where((b & 0x8000) != 0, b ^ 0xFFFF, b ^ 0x8000)
    return key, b, nan


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why for c in op.CELLS])
def test_cell(cell, certifying):  # noqa: F811  (pytest fixture)
    certifying(op)
    model = drafter(cell.spec.get("transform", "softcap"))
    x = make_inputs(cell.spec, zlib.crc32(cell.why.encode()))
    table = transform_table(lambda v: builtin_transform(model, v), x.device)
    lo = tie_lo(table)
    op.is_valid(x, TOP_K, table, lo)
    builtin = torch.topk(builtin_transform(model, x), TOP_K, dim=-1)
    check(op(x, TOP_K, table, lo), builtin)
    check(op.reference(x, TOP_K, table, lo), builtin)
    check(vocab_topk_fold(x, TOP_K, table), builtin)
    if x.shape[0] % 7 == 0:  # the drafter's [B, 7, V] layout
        x3 = x.view(-1, 7, x.shape[-1])
        check(op(x3, TOP_K, table, lo), torch.topk(builtin_transform(model, x3), TOP_K, dim=-1))
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        op(x, TOP_K, table, lo)
    torch.cuda.current_stream().wait_stream(s)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replay = op(x, TOP_K, table, lo)
    graph.replay()
    torch.cuda.synchronize()
    check(replay, builtin)


@pytest.mark.parametrize("transform", ["softcap", "identity"])
def test_tie_lo_is_the_first_key_of_each_tie_group(transform):
    model = drafter(transform)
    table = transform_table(lambda v: builtin_transform(model, v), torch.device("cuda"))
    lo = tie_lo(table).cpu()
    key, b, nan = bf16_keys()
    t = table.cpu()
    u = t.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    r32 = torch.where((u >> 31) != 0, u ^ 0xFFFFFFFF, u ^ 0x80000000)
    by_key = {int(k): int(r) for k, r, n in zip(key.tolist(), r32.tolist(), nan.tolist()) if not n}
    by_key[0xFFFF] = 0xFFFFFFFF  # every NaN
    start, prev, bad = None, None, 0
    for k in sorted(by_key):
        if prev is None or by_key[k] != by_key[prev]:
            assert prev is None or by_key[k] > by_key[prev], "the transform decreases"
            start = k
        bad += int(lo[k]) != start
        prev = k
    assert bad == 0


def test_tie_lo_declines_a_decreasing_transform():
    table = transform_table(
        lambda v: builtin_transform(drafter("softcap"), v), torch.device("cuda")
    )
    broken = table.clone()
    broken[0x3F80] = -broken[0x3F80]  # BF16 1.0 transformed below its neighbours
    with pytest.raises(ValueError, match="decreases"):
        tie_lo(broken)


def test_the_candidate_rule_is_one_compare_for_every_key_and_group_start():
    key, _, _ = bf16_keys()
    rotated = (key + 0xFF81) & 0xFFFF
    nan_raw = (key < 0x7F) | (
        key > 0xFF80
    )  # raw keys of NaN patterns (no fix): below -inf, above +inf
    bad = 0
    for lo in range(65536):
        lo_rot = min(lo, 0xFF81) - 0x7F
        bad += int(((rotated >= lo_rot) != ((key >= lo) | nan_raw)).sum())
    assert bad == 0


def test_is_valid_refuses():
    x = torch.zeros(21, 64, device="cuda", dtype=torch.bfloat16)
    table = torch.zeros(65536, device="cuda")
    lo = torch.zeros(65536, dtype=torch.int32, device="cuda")
    with pytest.raises(ValueError, match="serves k"):
        op.is_valid(x, 8, table, lo)
    with pytest.raises(ValueError, match="int32 \\[65536\\]"):
        op.is_valid(x, TOP_K, table, lo.long())
    with pytest.raises(ValueError, match="int32 \\[65536\\]"):
        op.is_valid(x, TOP_K, table, lo[:100])
    with pytest.raises(ValueError, match="even vocab"):
        op(torch.zeros(21, 65, device="cuda", dtype=torch.bfloat16), TOP_K, table, lo)


class _Counting:
    """An entry that records the logits shape of every call and forwards the call and its guard."""

    def __init__(self, entry, calls):
        self.entry, self.calls = entry, calls

    def __call__(self, *args):
        self.calls.append(tuple(args[0].shape))
        return self.entry(*args)

    def is_valid(self, *args):
        return self.entry.is_valid(*args)


def _fold_with(monkeypatch, tie_lo_fails=False):
    installed, v2_calls, fold_calls = [], [], []
    monkeypatch.setattr(_dflash, "set_draft_logit_fold", lambda fn, source: installed.append(fn))
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.spec import (  # noqa: E501
        vocab_topk as foldmod,
    )

    monkeypatch.setattr(v2mod, "vocab_topk_fold_v2", _Counting(v2mod.vocab_topk_fold_v2, v2_calls))
    monkeypatch.setattr(foldmod, "vocab_topk_fold", _Counting(foldmod.vocab_topk_fold, fold_calls))
    if tie_lo_fails:

        def refuse(table):
            raise ValueError("test: tie groups refused")

        monkeypatch.setattr(v2mod, "tie_lo", refuse)
    mode = SimpleNamespace(name="DFLASH")
    dflash7 = SimpleNamespace(spec_config=SimpleNamespace(spec_dec_mode=mode, max_draft_len=7))
    gen_levers.install_drafter_logit_fold(dflash7, topk_v2=True)
    model = SimpleNamespace(logit_multiplier=MULTIPLIER, logit_softcap=SOFTCAP)
    model.apply_draft_logit_transform = (
        lambda logits: DFlashForCausalLM.apply_draft_logit_transform(model, logits)
    )
    return installed[0], model, v2_calls, fold_calls


@pytest.mark.parametrize("tie_lo_fails", [False, True])
def test_the_lever_takes_v2_from_min_rows(monkeypatch, tie_lo_fails):
    fold, model, v2_calls, fold_calls = _fold_with(monkeypatch, tie_lo_fails)
    for rows in (224, MIN_ROWS, 7):
        x = make_inputs(dict(rows=rows), 40 + rows).view(-1, 7, VOCAB)
        builtin = torch.topk(builtin_transform(model, x), TOP_K, dim=-1)
        check(fold(x, TOP_K, model), builtin)
    if tie_lo_fails:
        assert v2_calls == [] and len(fold_calls) == 3  # declined: the fold for every row count
    else:
        assert [s[0] * s[1] for s in v2_calls] == [224, MIN_ROWS] and [
            s[0] * s[1] for s in fold_calls
        ] == [7]


def test_the_lever_never_builds_lo_inside_a_capture(monkeypatch):
    fold, model, v2_calls, _ = _fold_with(monkeypatch)
    x = make_inputs(dict(rows=56), 21).view(8, 7, VOCAB)
    builtin = torch.topk(builtin_transform(model, x), TOP_K, dim=-1)

    def captured(fn):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(stream):
            with torch.cuda.graph(graph, stream=stream):
                out = fn()
        torch.cuda.current_stream().wait_stream(stream)
        return graph, out

    _, first = captured(lambda: fold(x, TOP_K, model))
    assert first is None and v2_calls == []  # no table / lo yet: declined under the capture
    check(fold(x, TOP_K, model), builtin)  # the eager call builds both and runs v2
    graph, later = captured(lambda: fold(x, TOP_K, model))
    graph.replay()
    torch.cuda.synchronize()
    check(later, builtin)
    assert len(v2_calls) == 2
