# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The BF16-expert layers' finalize fallback and its start-up warm-up on a GPU (the CPU harness
stubs dep8, so neither the kernels' real behaviour on all-non-local index rows nor WorkspaceFinalize itself is seen
there).

Warm-up (TLLM_MUSESPARK_FINALIZE_WARMUP=1, the real built-in kernels, Muse Spark's BF16-expert layer shapes: top-8 over
4096, BF16 gemm2 rows, int32 index, LARGE_FINALIZE_SPARSE on): through WorkspaceFinalize's first
eager call it launches 6 times with no CUDA error; no tensor but the launch wrappers' own outputs is written -- the
call's operands, the scratch operands it made, the norm weight and canaries around them keep their bytes; afterwards
the built-in finalize (dense and sparse) is bitwise the same as before it; a later call at each gemm2 row class (1, a
multiple of 16, neither) compiles nothing new; a second call does not warm again.
Fallback record (always on): a round whose rows are not a multiple of ep_size goes to the module's finalize, counted
once (eager), its reason the failed condition, its warning and its stats line logged.
"""

import os
import re
import types

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8 import (  # noqa: E402,E501
    finalize_fallback as ff,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8 import (  # noqa: E402,E501
    moe as d8moe,
)
from tensorrt_llm._torch.models import modeling_musespark_open as builtin  # noqa: E402

HIDDEN, TOP_K, EP = 4096, 8, 16
LINE = re.compile(
    r"dep8 finalize_in_workspace fallback: (\d+) calls since start \((\d+) eager, (\d+) in captures\); "
    r"by reason (\{.*\})"
)


class Log:
    def __init__(self):
        self.lines, self._keys = [], set()

    def warning_once(self, text, key):
        if key not in self._keys:
            self._keys.add(key)
            self.lines.append(("warning", text))

    def info(self, text):
        self.lines.append(("info", text))

    def warning(self, text):
        self.lines.append(("warning", text))


def _moe(sparse=True, four=False):
    w = (torch.randn(HIDDEN, device="cuda", dtype=torch.bfloat16) * 0.1 + 1).contiguous()
    return types.SimpleNamespace(
        top_k=TOP_K,
        expert_hidden_size=HIDDEN,
        post_expert_norm_weight=w,
        post_expert_norm_eps=1e-6,
        _large_finalize_sparse=sparse,
        _large_finalize_4warps=four,
        layer_idx=0,
    )


def _round(tokens, weights_dtype=torch.float32, seed=0):
    """A BF16-expert layer's finalize operands: gemm2 rows (one per local slot), the index (-1: non-local), weights."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    local = tokens * TOP_K // 4  # a quarter of the slots local to this rank
    gemm2 = torch.randn((local, HIDDEN), device="cuda", dtype=torch.bfloat16, generator=g)
    index = torch.full((tokens * TOP_K,), -1, device="cuda", dtype=torch.int32)
    slots = torch.randperm(tokens * TOP_K, device="cuda", generator=g)[:local]
    index[slots] = torch.arange(local, device="cuda", dtype=torch.int32)
    weights = torch.rand((tokens, TOP_K), device="cuda", generator=g).to(weights_dtype)
    return gemm2, index, weights


def _finalize(moe, gemm2, index, weights, tokens, sparse):
    return builtin.post_expert_norm_combine(
        gemm2,
        index,
        weights,
        moe.post_expert_norm_weight,
        moe.post_expert_norm_eps,
        num_tokens=tokens,
        top_k=TOP_K,
        hidden_size=HIDDEN,
        sparse_slots=sparse,
    )


def _specializations():
    """The compiled specializations of the two built-in kernels in this process (Triton's per-device caches)."""
    total = 0
    for kernel in (
        builtin._post_expert_norm_combine_kernel,
        builtin._post_expert_norm_combine_sparse_kernel,
    ):
        caches = getattr(kernel, "device_caches", None)
        if caches is not None:
            total += sum(len(entry[0]) for entry in caches.values())
            continue
        cache = getattr(kernel, "cache", None)
        if cache is None:
            pytest.skip("this Triton exposes no per-kernel cache to count specializations by")
        total += sum(len(v) for v in cache.values())
    return total


class FakeComm:
    ep_size = EP
    use_low_precision_combine = False
    payload_in_workspace = False

    def __init__(self, recorded):
        self._dispatch_state = {"runtime_max_tokens_per_rank": recorded}

    def use_cft_for_combine(self, runtime_max):
        return False


def _finalizer(monkeypatch, moe, warm):
    """A real WorkspaceFinalize over a stand-in MoE whose own finalize is the built-in one (what a fallback runs)."""
    monkeypatch.setenv(ff.WARMUP_ENV, "1" if warm else "0")
    calls = []

    def finalize(gemm2, index, weights, num_tokens, token_selected_slots=None):
        calls.append(num_tokens)
        return _finalize(moe, gemm2, index, weights, num_tokens, sparse=False)

    moe.finalize = finalize
    moe.experts = types.SimpleNamespace(comm=FakeComm(recorded=None))
    return d8moe.WorkspaceFinalize(moe, op=None, pdl=False), calls


@pytest.mark.parametrize("weights_dtype", [torch.float32, torch.bfloat16])
def test_the_warmup_launches_six_times_writes_nothing_but_its_outputs_and_changes_no_result(
    monkeypatch, weights_dtype
):
    monkeypatch.setattr(ff, "_WARMED", set())
    monkeypatch.setattr(ff, "FALLBACK", ff.FallbackRecord())
    log = Log()
    monkeypatch.setattr(d8moe, "logger", log)
    moe = _moe(sparse=True)
    tokens = 200  # >= 160: the sparse kernel's band in the built-in finalize
    gemm2, index, weights = _round(tokens, weights_dtype)
    before_dense = _finalize(moe, gemm2, index, weights, tokens, sparse=False)
    before_sparse = _finalize(moe, gemm2, index, weights, tokens, sparse=True)
    torch.cuda.synchronize()

    canaries = [torch.randn(1 << 18, device="cuda") for _ in range(4)]
    saved = {
        name: t.clone()
        for name, t in (
            ("gemm2", gemm2),
            ("index", index),
            ("weights", weights),
            ("norm", moe.post_expert_norm_weight),
        )
    }
    saved_canaries = [c.clone() for c in canaries]
    scratch = []
    real_scratch = ff._scratch_like

    def recorded(torch_, src, shape, fill):
        t = real_scratch(torch_, src, shape, fill)
        scratch.append((t, t.clone()))
        return t

    monkeypatch.setattr(ff, "_scratch_like", recorded)
    finalizer, calls = _finalizer(monkeypatch, moe, warm=True)
    # rows not a multiple of ep_size: the call itself falls back (the warm-up comes first, at the first eager call)
    finalizer(gemm2, index, weights, tokens)
    torch.cuda.synchronize()  # a CUDA error of the warm-up's launches surfaces here
    warm = [text for kind, text in log.lines if "finalize warm-up" in text]
    assert len(warm) == 1 and re.search(r"dep8 finalize warm-up: 6 launches", warm[0]), log.lines
    assert len(scratch) == 3 * len(ff.WARM_ROWS)
    for name, t in (
        ("gemm2", gemm2),
        ("index", index),
        ("weights", weights),
        ("norm", moe.post_expert_norm_weight),
    ):
        assert torch.equal(t, saved[name]), f"the warm-up wrote the call's {name}"
    for t, copy in scratch:
        assert torch.equal(t, copy), "the warm-up wrote one of its scratch operands"
    for c, copy in zip(canaries, saved_canaries):
        assert torch.equal(c, copy), "the warm-up wrote a tensor it was never given"

    assert torch.equal(_finalize(moe, gemm2, index, weights, tokens, sparse=False), before_dense)
    assert torch.equal(_finalize(moe, gemm2, index, weights, tokens, sparse=True), before_sparse)

    compiled = _specializations()
    for rows in ff.WARM_ROWS + (
        17,
        48,
    ):  # every gemm2 row class again (== 1, a multiple of 16, neither): none new
        tokens_ = 4
        g = torch.randn((rows, HIDDEN), device="cuda", dtype=torch.bfloat16)
        i = torch.randint(-1, rows, (tokens_ * TOP_K,), device="cuda", dtype=torch.int32)
        w = torch.rand((tokens_, TOP_K), device="cuda").to(weights_dtype)
        _finalize(moe, g, i, w, tokens_, sparse=False)
        builtin._sparse_post_expert_norm_combine(
            g,
            i,
            w,
            moe.post_expert_norm_weight,
            moe.post_expert_norm_eps,
            num_tokens=tokens_,
            top_k=TOP_K,
            hidden_size=HIDDEN,
        )
    torch.cuda.synchronize()
    assert _specializations() == compiled, (
        "a gemm2 row class the warm-up did not cover compiled after it"
    )

    finalizer(gemm2, index, weights, tokens)  # a second call: no second warm-up
    assert len([text for kind, text in log.lines if "finalize warm-up" in text]) == 1


def test_without_the_switch_nothing_is_warmed(monkeypatch):
    monkeypatch.setattr(ff, "_WARMED", set())
    monkeypatch.setattr(ff, "FALLBACK", ff.FallbackRecord())
    log = Log()
    monkeypatch.setattr(d8moe, "logger", log)
    moe = _moe()
    finalizer, _calls = _finalizer(monkeypatch, moe, warm=False)
    gemm2, index, weights = _round(17)
    finalizer(gemm2, index, weights, 17)
    assert not [text for _kind, text in log.lines if "finalize warm-up" in text] and not ff._WARMED


def test_a_round_whose_rows_are_not_a_multiple_of_ep_size_falls_back_counted_and_logged(
    monkeypatch,
):
    monkeypatch.setattr(ff, "_WARMED", set())
    monkeypatch.setattr(ff, "FALLBACK", ff.FallbackRecord())
    log = Log()
    monkeypatch.setattr(d8moe, "logger", log)
    moe = _moe()
    finalizer, calls = _finalizer(monkeypatch, moe, warm=False)
    rows = EP + 1
    gemm2, index, weights = _round(rows)
    out = finalizer(gemm2, index, weights, rows)
    torch.cuda.synchronize()
    assert calls == [rows] and finalizer.builtin == 1 and finalizer.in_workspace == 0
    assert torch.equal(
        out, _finalize(moe, gemm2, index, weights, rows, sparse=False)
    )  # the module's own finalize
    rec = ff.FALLBACK
    assert (rec.total, rec.eager, rec.captured) == (1, 1, 0)
    assert rec.reasons == {"rows not a multiple of ep_size": 1}
    warnings = [text for kind, text in log.lines if kind == "warning"]
    assert (
        len(warnings) == 1
        and "layer 0's finalize fell back to the module's finalize" in warnings[0]
    )
    assert "rows not a multiple of ep_size, 17 rows, eager" in warnings[0]
    stats = [LINE.search(text) for kind, text in log.lines if kind == "info"]
    stats = [m for m in stats if m]
    assert len(stats) == 1 and stats[0].groups()[:3] == ("1", "1", "0")
    assert '"rows not a multiple of ep_size": 1' in stats[0].group(4)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-q", *os.environ.get("PYTEST_ARGS", "").split()]))
