# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check DeepSeek-V4.1 owner plans against the engine's GLOBAL slots and compression batches.

The dep and tep8 tests cover context and generation steps, including buffer reuse for uniform steps.
The Encoder replay tests run on the SM103 attention TP, attention DP, dep and tep8 targets.
They check that a replay skips retired compressor pages and publishes only live groups for both
compression ratios.
"""

import importlib
from types import ModuleType
from types import SimpleNamespace as NS
from typing import Protocol

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="imports the target (CUDA build)"
)
DEV = "cuda"


@pytest.fixture(params=["dep", "tep8_moe_tp4_ep2"])
def att(request):
    return importlib.import_module(
        f"tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_nvfp4__sm_103__{request.param}.attention"
    )


@pytest.mark.parametrize(
    "rows, ends",
    [((5,), (5,)), ((3, 7, 1, 20), (3, 1008, 65, 57)), ((1, 130, 37), (2048, 259, 37))],
)
def test_context_owner_plan_is_the_engines(att, rows, ends):
    from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import CSA2TrtllmMetadata

    gen = torch.Generator(device=DEV).manual_seed(sum(rows))
    sources, ratios = (2, 3, 4), {2: 2, 3: 2, 4: 1}
    requests, n, cols = len(rows), sum(rows), 64
    tables = {
        o: torch.randperm(requests * cols, generator=gen, device=DEV)
        .view(requests, cols)
        .int()
        .contiguous()
        for o in sources
    }
    for t in tables.values():
        t[torch.rand(t.shape, generator=gen, device=DEV) < 0.05] = -1
    segs, t0 = [], 0
    for r, (k, e) in enumerate(zip(rows, ends)):
        segs.append((t0, t0 + k, r, e))
        t0 += k
    ctx = NS(
        pos=torch.zeros(n, dtype=torch.int32, device=DEV),
        segs=segs,
        paged=False,
        nreq=requests,
        cache={("t", o, att.GLOBAL): tables[o] for o in sources},
    )
    plan = att._owner_plan(ctx, sources, ratios)
    lengths = torch.tensor(rows, dtype=torch.int32, device=DEV)
    e = torch.tensor(ends, dtype=torch.int32, device=DEV)
    assert torch.equal(plan["ends"], e) and torch.equal(plan["lengths"], lengths)
    assert plan["cu_seq"].tolist() == [0, *torch.tensor(rows).cumsum(0).tolist()]
    assert plan["max_outputs"] == max(1, -(-max(rows) // 2))
    starts = e - lengths
    for o in sources:
        r = ratios[o]
        got = plan["owners"][o]
        slots, first = (
            torch.empty(n, dtype=torch.int64, device=DEV),
            torch.empty(n, dtype=torch.int32, device=DEV),
        )
        batch = (
            tuple(
                torch.empty(k, dtype=torch.int32, device=DEV)
                for k in (requests, requests, requests + 1)
            )
            if r == 2
            else (None,) * 3
        )
        CSA2TrtllmMetadata._refresh_owner_slots(
            starts, lengths, torch.zeros_like(starts), r, 128 // r, tables[o], slots, first, *batch
        )
        assert torch.equal(got[1], slots) and torch.equal(got[2], first), o
        assert len(got[5:]) == len(batch), o
        if r == 2:
            assert all(torch.equal(a, b) for a, b in zip(got[5:], batch)), o


class _Manager:
    """Stands in for the engine's CSA2CacheManager: the generation steps' owner plans live on it."""


def _gen_tables(requests, seed):
    gen = torch.Generator(device=DEV).manual_seed(seed)
    tables = {
        o: torch.randperm(requests * 64, generator=gen, device=DEV)
        .view(requests, 64)
        .int()
        .contiguous()
        for o in _SOURCES
    }
    for t in tables.values():
        t[torch.rand(t.shape, generator=gen, device=DEV) < 0.05] = -1
    return tables


_SOURCES, _RATIOS = (2, 3, 4), {2: 2, 3: 2, 4: 1}


def _gen_step(att, manager, tables, rows, uniform):
    """A paged generation step: `rows[r]` rows of request `r`, the last one at position `500 * (r + 1)`."""
    nreq, n = len(rows), sum(rows)
    ce = torch.tensor(
        [500 * (r + 1) + 1 for r, k in enumerate(rows) for _ in range(k)],
        dtype=torch.int32,
        device=DEV,
    )
    ctx = NS(
        pos=torch.zeros(n, dtype=torch.int32, device=DEV),
        ce=ce,
        nreq=nreq,
        paged=True,
        rows=None if uniform else tuple(rows),
        kvm=NS(kvm=manager),
        cache={("t", o, att.GLOBAL): tables[o] for o in _SOURCES},
    )
    return ctx, att._owner_plan(ctx, _SOURCES, _RATIOS)


def _assert_engines(plan, tables, rows):
    from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import CSA2TrtllmMetadata

    nreq, n = len(rows), sum(rows)
    lengths = torch.tensor(rows, dtype=torch.int32, device=DEV)
    ends = torch.tensor([500 * (r + 1) + 1 for r in range(nreq)], dtype=torch.int32, device=DEV)
    assert torch.equal(plan["ends"], ends) and torch.equal(plan["lengths"], lengths)
    for o in _SOURCES:
        r, got = _RATIOS[o], plan["owners"][o]
        slots, first = (
            torch.empty(n, dtype=torch.int64, device=DEV),
            torch.empty(n, dtype=torch.int32, device=DEV),
        )
        batch = (
            tuple(torch.empty(k, dtype=torch.int32, device=DEV) for k in (nreq, nreq, nreq + 1))
            if r == 2
            else (None,) * 3
        )
        CSA2TrtllmMetadata._refresh_owner_slots(
            ends - lengths,
            lengths,
            torch.zeros_like(ends),
            r,
            128 // r,
            tables[o],
            slots,
            first,
            *batch,
        )
        assert torch.equal(got[1], slots) and torch.equal(got[2], first), o
        assert len(got[5:]) == len(batch), o
        if r == 2:
            assert all(torch.equal(a, b) for a, b in zip(got[5:], batch)), o


def test_generation_owner_plans_are_the_engines(att):
    """Generation steps: every plan (uniform, and eager steps of mixed lengths churning through many shapes) equals
    the engine's PyTorch form, and a uniform step's plan (what a CUDA graph captures) keeps its buffers at fixed
    addresses across steps."""
    manager, tables = _Manager(), _gen_tables(4, 11)
    _, uniform = _gen_step(att, manager, tables, (4, 4, 4, 4), uniform=True)
    addresses = [t.data_ptr() for o in _SOURCES for t in uniform["owners"][o][1:3]]
    _assert_engines(uniform, tables, (4, 4, 4, 4))
    for k in range(3 * att._MIXED_PLANS):  # mixed lengths: draft lengths of 0 to 5 per request
        rows = (1 + k % 6, 1 + (k // 6) % 6, 4, 1 + k)
        _, plan = _gen_step(att, manager, tables, rows, uniform=False)
        _assert_engines(plan, tables, rows)
    _, again = _gen_step(att, manager, tables, (4, 4, 4, 4), uniform=True)
    assert [t.data_ptr() for o in _SOURCES for t in again["owners"][o][1:3]] == addresses
    _assert_engines(again, tables, (4, 4, 4, 4))


_PKG = "tensorrt_llm._torch.modeling_v2.models.deepseek_v41"
# Target package, core module and whether the core's `_step_ctx` (True) or the prefill target (False) reads the
# Encoder recovery.
_REPLAY_TARGETS = {
    "attention_tp": ("flash_nvfp4__sm_103__default.attention_tp", "core", True),
    "tep8": ("flash_nvfp4__sm_103__tep8_moe_tp4_ep2", "modeling", True),
    "attention_dp": ("flash_nvfp4__sm_103__default.attention_dp", "core", False),
    "dep": ("flash_nvfp4__sm_103__dep", "modeling", False),
}


class _ReplayStepCtx(Protocol):
    """The StepCtx fields that the Encoder replay test reads. Each target defines its own StepCtx class."""

    pos: torch.Tensor
    cache: dict
    hist_end: list[int] | None


def _replay_ctx(
    monkeypatch: pytest.MonkeyPatch,
    target: str,
    att: ModuleType,
    core: ModuleType,
    segs: list[tuple[int, int, int, int]],
    recovery: tuple[list[int], list[int]],
    n: int,
) -> _ReplayStepCtx:
    """Build a context step's StepCtx through the target's own Encoder recovery path."""
    _, _, in_step_ctx = _REPLAY_TARGETS[target]
    pos = torch.empty(n, dtype=torch.int32, device=DEV)
    if in_step_ctx:
        monkeypatch.setattr(core, "engine_swa_tables", lambda *args: None)
        monkeypatch.setattr(core, "KvPools", lambda *args: None)
        model = NS(_recovery=recovery, cfg=NS(num_hidden_layers=4), rope={})
        step = NS(positions=pos, tok_req=None, cs=None, ce=None, nreq=len(segs), uniform=False,
                  capturing=False)  # fmt: skip
        return core.ModelingV2Core._step_ctx(model, step, NS(kv_cache_manager=None), segs, False)
    seen = []
    monkeypatch.setattr(core, "_context_spans", lambda step, md: [span for *_, span in segs])
    model = NS(
        _recovery=recovery,
        _step_ctx=lambda step, md, segs, paged: att.StepCtx(
            pos=pos,
            rid=step.tok_req,
            cs=None,
            ce=None,
            segs=segs,
            kvm=None,
            rope={},
            nreq=len(segs),
        ),
        _run_layers=lambda step, ctx, md, ids, **kw: seen.append(ctx),
    )
    rid = torch.cat([torch.full((b - a,), r, device=DEV) for a, b, r, _ in segs])
    step = NS(capturing=False, positions=pos, bounds=[(a, b) for a, b, _, _ in segs], tok_req=rid)
    core.PrefillTarget().forward(model, step, NS(), None)
    return seen[0]


@pytest.mark.parametrize("target", list(_REPLAY_TARGETS))
@pytest.mark.parametrize("prefix,tail,fused", [(256, 4, True), (257, 69, False)])
def test_encoder_replay_skips_retired_compressor_pages(
    monkeypatch: pytest.MonkeyPatch, target: str, prefix: int, tail: int, fused: bool
) -> None:
    """Exercise both the fused and native reductions with a 140-row replay and a fresh request."""
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_compressor import (
        COMPRESS_DECODE_MAX_ROWS,
    )

    package, core_module, _ = _REPLAY_TARGETS[target]
    att = importlib.import_module(f"{_PKG}.{package}.attention")
    core = importlib.import_module(f"{_PKG}.{package}.{core_module}")
    # Expose the projected rows directly. A retired page maps to a sentinel here
    # so an incorrect state write fails the assertion without poisoning CUDA.
    monkeypatch.setattr(att, "csa2_bf16_lowm_proj", lambda x, w: x)
    n = 140 + tail
    src = torch.randn(n + 4, 1024, device=DEV, dtype=torch.bfloat16)
    pages = torch.tensor([[0, 0, 1], [2, 0, 0]], device=DEV, dtype=torch.int32)
    state = torch.full((3, 128, 512), 123.0, device=DEV)
    score = state.clone()
    segs = [(0, n, 0, prefix + tail), (n, n + 4, 1, 4)]
    ctx = _replay_ctx(monkeypatch, target, att, core, segs, ([prefix, 0], [prefix - 140, 0]), n + 4)
    assert ctx.hist_end == [prefix, 0]
    ctx.cache.update(
        {
            ("t", 2, att.GLOBAL): pages,
            ("t", 3, att.GLOBAL): pages,
            ("t", 2, att.COMP_KV): pages,
            ("t", 2, att.COMP_SCORE): pages,
            ("p", 2, att.COMP_KV): state,
            ("p", 2, att.COMP_SCORE): score,
        }
    )
    shared = dict(
        sources=[2, 3],
        ratios=[0, 0, 2, 1],
        c_norm=torch.ones(512, device=DEV, dtype=src.dtype),
        eps=1e-6,
        i_wk=torch.randn(128, 512, device=DEV, dtype=src.dtype),
    )
    # A set bf16 weight keeps the attention-DP targets from building it on first use.
    layer = NS(layer=2, ratio=2, c_wkvg_bf16=0, **shared)
    if target == "dep":  # a mixed step's context tile hands over the projection it already made
        latent, _, slots, first = att._Attention._compress(layer, ctx, None, ctx.pos, src)
    else:
        latent, _, slots, first = att._Attention._compress(layer, ctx, src, ctx.pos)
    count = tail + prefix % 2
    assert (state[0] == 123).all() and (score[0] == 123).all()
    assert latent.shape[0] == slots.numel() == count + 4
    assert (latent.shape[0] <= COMPRESS_DECODE_MAX_ROWS) == fused
    for page, rows in [(1, src[n - count : n]), (2, src[n:])]:
        assert torch.equal(state[page, : len(rows)], rows[:, :512].float())
        assert torch.equal(score[page, : len(rows)], rows[:, 512:].float())
    assert slots[slots >= 0].tolist() == [*range(64, 64 + count // 2), 128, 129]
    assert first[slots >= 0].tolist() == [*range(256, 256 + count, 2), 0, 2]

    # The ratio-1 boundary owner shares the step but starts exactly at the GLOBAL prefix.
    boundary = NS(layer=3, ratio=1, c_wkv=None, **shared)
    values = src[:, :512].contiguous()
    latent, _, slots, first = att._Attention._compress(boundary, ctx, values, ctx.pos)
    assert latent.shape[0] == tail + 4
    start = 128 + prefix % 128
    assert slots.tolist() == [*range(start, start + tail), *range(256, 260)]
    assert first.tolist() == [*range(prefix, prefix + tail), *range(4)]
