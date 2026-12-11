# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``dep_mk_front_join`` (``mk/front/join2.cuh``, ``join2.py``, ``join_fast.py``) on an sm107 device.

Every ``dep_mk_join2`` variant (the FFN join with gain, the post-attention join with and without
the FP32 feed, BF16 / FP32 next variance; lean and fat, with and without the pre-wait requests and
the early trigger) is bitwise the built-in Triton kernel at 1..256 rows, normal and heavy-tailed
inputs. The ``JoinFast`` mixin on a real ``MuseSparkOpenGatedResidual`` (and on its
``dep_router_feed`` form) returns the class behind's bits, eagerly and from a replayed CUDA graph
on new inputs; calls of 32 rows or fewer run the class behind.
"""

from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path

import pytest
import torch

_ROOT = Path(__file__).resolve().parents[7]
_DEP_DIR = (
    _ROOT
    / "tensorrt_llm/_torch/_experimental/modeling_v2/models/musespark_open"
    / "muse_spark_open_816b_a42b_nvfp4__sm_107__dep"
)
_ALIAS = "_musespark_open_dep_mk_join_under_test"


def _sm107() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 7)


_DEVICE = pytest.mark.skipif(not _sm107(), reason="needs an sm_107 device")


def _pkg():
    if _ALIAS not in sys.modules:
        package = types.ModuleType(_ALIAS)
        package.__path__ = [str(_DEP_DIR)]
        sys.modules[_ALIAS] = package
    return (
        importlib.import_module(f"{_ALIAS}.mk.front.join2"),
        importlib.import_module(f"{_ALIAS}.mk.front.join_fast"),
        importlib.import_module(f"{_ALIAS}.router_feed"),
    )


def test_the_mixin_names_its_lever_and_takes_no_cpu_call():
    _, JF, _ = _pkg()
    assert JF.MIN_ROWS == 33 and max(JF.PROOF_ROWS) == 256
    m = types.SimpleNamespace(_fused_enabled=True)
    cpu = torch.zeros(64, 8192)
    assert not JF.takes(m, cpu, cpu.to(torch.bfloat16), types.SimpleNamespace(use_gemma=True), None)


@_DEVICE
@pytest.mark.parametrize("form", ["ffn", "attn_feed", "attn"])
@pytest.mark.parametrize("norm_fp32", [False, True])
@pytest.mark.parametrize(
    "kw",
    [
        dict(lean=True, prewait=True, trigger=True),
        dict(lean=True, prewait=False, trigger=False),
        dict(lean=False, prewait=True, trigger=True),
    ],
)
def test_device_every_variant_is_bitwise_the_builtin_kernel(form, norm_fp32, kw):
    J2, _, _ = _pkg()
    j = J2.Join2(has_gain=form == "ffn", norm_fp32=norm_fp32, feed=form == "attn_feed", **kw)
    assert j.attrs["local"] == 0
    if kw["lean"]:
        assert j.attrs["regs"] <= 64
    assert J2.prove(j, (1, 8, 33, 64, 136, 176, 208, 232, 240, 256)) == []


def _join_module(feed: bool, norm_fp32: bool):
    from tensorrt_llm._torch.models.modeling_musespark_open import MuseSparkOpenGatedResidual
    from tensorrt_llm._torch.modules.rms_norm import RMSNorm

    _, JF, RF = _pkg()
    gen = torch.Generator(device="cuda").manual_seed(3)
    join = MuseSparkOpenGatedResidual(8192, torch.bfloat16).cuda()
    with torch.no_grad():
        join.gate.copy_((torch.randn(8192, generator=gen, device="cuda") * 0.5).to(torch.bfloat16))
    join.cache_derived_state()
    join._fused_enabled = True
    join._preqkv_norm_fp32 = norm_fp32
    nxt = RMSNorm(hidden_size=8192, eps=1e-6, dtype=torch.bfloat16, use_gemma=True).cuda()
    with torch.no_grad():
        nxt.weight.copy_((0.1 * torch.randn(8192, generator=gen, device="cuda")).to(torch.bfloat16))
    if feed:
        join.__class__ = RF._with_mixin(type(join))
    ref_cls = type(join)
    fast = MuseSparkOpenGatedResidual(8192, torch.bfloat16).cuda()
    fast.load_state_dict(join.state_dict())
    fast.cache_derived_state()
    fast._fused_enabled, fast._preqkv_norm_fp32 = True, norm_fp32
    fast.__class__ = JF._with_mixin(ref_cls)
    fast._dep_join_stats = {}
    return join, fast, nxt


def _call(module, residual, branch, nxt, gain, feed):
    if feed:
        module._dep_feed = None
    r, n = module._add_after_rmsnorm_and_norm(residual, branch, 1e-6, nxt, gain)
    f = module._dep_feed[1] if feed and module._dep_feed is not None else None
    return r, n, f


def _same(a, b):
    return all(
        (x is None and y is None) or torch.equal(x.view(torch.uint8), y.view(torch.uint8))
        for x, y in zip(a, b)
    )


@_DEVICE
@pytest.mark.parametrize("feed", [False, True])
@pytest.mark.parametrize("norm_fp32", [False, True])
def test_device_the_mixin_is_bitwise_the_class_behind_eager_and_graph(feed, norm_fp32):
    J2, _, _ = _pkg()
    join, fast, nxt = _join_module(feed, norm_fp32)
    gen = torch.Generator(device="cuda").manual_seed(5)
    gain = (
        None
        if feed
        else (1.0 + 0.1 * torch.randn(8192, generator=gen, device="cuda")).to(torch.bfloat16)
    )
    for rows in (16, 32, 33, 136, 208, 240, 256):
        residual, branch, *_ = J2.proof_inputs(rows, gen, rows % 2 == 0, False)
        assert _same(
            _call(fast, residual, branch, nxt, gain, feed),
            _call(join, residual, branch, nxt, gain, feed),
        )
    taken = sum(fast._dep_join_stats.values())
    assert taken == (4 if feed else 5)  # feed form: router_feed takes >= 129 rows
    rows = 208
    residual, branch, *_ = J2.proof_inputs(rows, gen, False, False)
    out = {}
    _call(fast, residual, branch, nxt, gain, feed)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out["fast"] = _call(fast, residual, branch, nxt, gain, feed)
    new_r, new_b, *_ = J2.proof_inputs(rows, gen, True, False)
    residual.copy_(new_r)
    branch.copy_(new_b)
    g.replay()
    torch.cuda.synchronize()
    assert _same(out["fast"], _call(join, residual, branch, nxt, gain, feed))


@_DEVICE
def test_device_the_mixin_declines_without_the_frozen_gate_cache():
    J2, _, _ = _pkg()
    join, fast, nxt = _join_module(False, False)
    gen = torch.Generator(device="cuda").manual_seed(9)
    gain = (1.0 + 0.1 * torch.randn(8192, generator=gen, device="cuda")).to(torch.bfloat16)
    residual, branch, *_ = J2.proof_inputs(208, gen, False, False)
    fast._cache_enabled = False
    join._cache_enabled = False
    assert _same(
        _call(fast, residual, branch, nxt, gain, False),
        _call(join, residual, branch, nxt, gain, False),
    )
    assert sum(fast._dep_join_stats.values()) == 0
