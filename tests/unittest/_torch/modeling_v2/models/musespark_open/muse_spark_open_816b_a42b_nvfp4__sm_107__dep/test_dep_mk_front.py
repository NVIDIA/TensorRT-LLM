# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The megakernel front region (the DEP target's ``mk_front.py`` and ``mk/front/``) on the host,
and on an sm107 device.

Host: ``mk_front.py`` is loaded from its file with the logger stubbed. The tests pin the region
installer: the front levers it builds install nothing at construction, ``dep_mk_front_prep`` arms
once after the weights load with the epilogue form ``dep_mk_front_prep_x2`` selects, and a lever
it does not build is refused.

Device (sm107 only, skipped elsewhere): the gemm core of ``mk/front/gemm_core.py`` and its 2-CTA
pair kernel are bitwise ``F.linear`` at every decode row count of b = 1..32 (8..256 rows) in the
band where ``F.linear`` runs a split-K-1 product, and a captured CUDA graph replays the core with
the same bits on new inputs.
"""

from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

_ROOT = Path(__file__).resolve().parents[7]
_FAMILY = _ROOT / "tensorrt_llm/_torch/_experimental/modeling_v2/models/musespark_open"
_DEP_DIR = _FAMILY / "muse_spark_open_816b_a42b_nvfp4__sm_107__dep"
_ALIAS = "_musespark_open_dep_mk_front_under_test"


class _Log:
    def __init__(self) -> None:
        self.lines = []

    def info(self, message, *args, **kwargs) -> None:
        self.lines.append(str(message))


_LOG = _Log()


def _load():
    package = types.ModuleType(_ALIAS)
    package.__path__ = [str(_DEP_DIR)]
    logger = types.ModuleType("tensorrt_llm.logger")
    logger.logger = _LOG
    saved = {name: sys.modules.get(name) for name in ("tensorrt_llm.logger",)}
    sys.modules[_ALIAS] = package
    sys.modules["tensorrt_llm.logger"] = logger
    try:
        return importlib.import_module(f"{_ALIAS}.mk_front")
    finally:
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


MF = _load()


def _core_module():
    return importlib.import_module(f"{_ALIAS}.mk.front.gemm_core")


# --------------------------------------------------------------------------
# The region installer
# --------------------------------------------------------------------------
def _model(layers=1):
    return types.SimpleNamespace(layers=[types.SimpleNamespace() for _ in range(layers)])


def test_the_region_installer_serves_the_front_levers_and_refuses_an_unbuilt_one():
    plan = types.SimpleNamespace(rank0=True, paths=set(MF.BUILT))
    assert MF.BUILT == ("dep_mk_front_prep", "dep_mk_front_prep_x2", "dep_mk_front_join")
    for name in MF.BUILT:
        assert MF.install(name, _model(2), plan, (10, 7), None) == {}
    with pytest.raises(ValueError, match="dep_mk_front is not built"):
        MF.install("dep_mk_front", _model(1), plan, (10, 7), None)
    assert MF.post_load("dep_mk_front", types.SimpleNamespace(llm=None), plan) is None
    model = _model(1)
    model._dep_mk_front_join_armed = True
    shell = types.SimpleNamespace(llm=types.SimpleNamespace(model=model))
    assert MF.post_load("dep_mk_front_join", shell, plan) is None  # armed once only


def test_the_prep_sub_lever_installs_nothing_at_construction_and_arms_once():
    model = _model(1)
    plan = types.SimpleNamespace(rank0=False, paths={"dep_prep_append", "dep_mk_front_prep"})
    assert MF.install("dep_mk_front_prep", model, plan, (10, 7), None) == {}
    model._dep_mk_front_prep_armed = True
    shell = types.SimpleNamespace(llm=types.SimpleNamespace(model=model))
    assert MF.post_load("dep_mk_front_prep", shell, plan) is None  # armed once only
    assert "dep_mk_front_prep" in MF.BUILT


def test_the_prep_x2_sub_lever_is_a_form_of_the_prep_lever_read_at_its_arming(monkeypatch):
    model = _model(1)
    plan = types.SimpleNamespace(
        rank0=False, paths={"dep_prep_append", "dep_mk_front_prep", "dep_mk_front_prep_x2"}
    )
    assert MF.install("dep_mk_front_prep_x2", model, plan, (10, 7), None) == {}
    shell = types.SimpleNamespace(llm=types.SimpleNamespace(model=model))
    assert MF.post_load("dep_mk_front_prep_x2", shell, plan) is None
    prep_fuse = importlib.import_module(f"{_ALIAS}.mk.front.prep_fuse")
    seen = []
    monkeypatch.setattr(
        prep_fuse, "install", lambda m, rank0=False, form=(0, 0): seen.append(form) or {"layers": 0}
    )
    assert MF.post_load("dep_mk_front_prep", shell, plan) == {"layers": 0}
    plan_off = types.SimpleNamespace(rank0=False, paths={"dep_prep_append", "dep_mk_front_prep"})
    model._dep_mk_front_prep_armed = False
    assert MF.post_load("dep_mk_front_prep", shell, plan_off) == {"layers": 0}
    assert seen == [prep_fuse.X2_FORM, (0, 0)] and prep_fuse.X2_FORM != (0, 0)


# --------------------------------------------------------------------------
# Device
# --------------------------------------------------------------------------
def _sm107() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 7)


_DEVICE = pytest.mark.skipif(not _sm107(), reason="needs an sm_107 device")
_ROWS = list(range(8, 257, 8))  # b = 1..32 at K = 7
_CORE_VARIANTS = [
    ("qkv", 18432, 8192, 96, 2),
    ("qkv", 18432, 8192, 96, 4),
    ("unpool", 8192, 4096, 48, 2),
    ("unpool", 8192, 4096, 64, 1),
]
# The 2-CTA pair kernel: (site, n, k, weight rows per pair, pairs sharing X by multicast).
_PAIR_VARIANTS = [
    # (site, n, k, weight rows per pair, pairs sharing X, stage group, L2 run-ahead, k-blocks per stage)
    ("qkv", 18432, 8192, 176, 1, 1, 0, 1),
    ("qkv", 18432, 8192, 176, 2, 1, 0, 1),
    ("qkv", 18432, 8192, 192, 4, 1, 0, 1),
    ("qkv", 18432, 8192, 176, 1, 4, 32, 1),
    ("qkv", 18432, 8192, 176, 1, 2, 0, 1),
    ("qkv", 18432, 8192, 176, 1, 1, 0, 2),
    ("qkv", 18432, 8192, 176, 1, 2, 0, 2),
    ("unpool", 8192, 4096, 80, 1, 1, 0, 1),
    ("unpool", 8192, 4096, 80, 2, 1, 0, 1),
    ("unpool", 8192, 4096, 80, 1, 2, 16, 1),
    ("unpool", 8192, 4096, 80, 1, 1, 0, 2),
]


def _inputs(rows, k, gen):
    normal = torch.randn(rows, k, generator=gen, device="cuda")
    heavy = torch.randn(rows, k, generator=gen, device="cuda") * 0.5
    heavy[:, :: max(1, k // 16)] *= 200.0
    heavy[rows // 3] = 0
    return normal.to(torch.bfloat16), heavy.to(torch.bfloat16)


@_DEVICE
@pytest.mark.parametrize("variant", _CORE_VARIANTS, ids=lambda v: f"{v[0]}-nt{v[3]}-cl{v[4]}")
def test_the_gemm_core_is_bitwise_f_linear_in_the_band_and_the_pair_core_below(variant):
    # In the fused band (>= 136 rows) against F.linear; below it F.linear may run another
    # (split-K) kernel, so there against the pair core, the same split-K-1 product.
    site, n, k, nt, cluster = variant
    gc = _core_module()
    core = gc.GemmCore(nt, halves=2, cluster=cluster, stages=0)
    pair = gc.GemmCore(176, pair=True, stages=0)
    gen = torch.Generator(device="cuda").manual_seed(1)
    w = (torch.randn(n, k, generator=gen, device="cuda") * 0.02).to(torch.bfloat16)
    for rows in _ROWS:
        for x in _inputs(rows, k, gen):
            ref = F.linear(x, w) if rows >= 136 else pair(x, w)
            assert torch.equal(core(x, w), ref), (site, rows)


@_DEVICE
@pytest.mark.parametrize(
    "variant", _PAIR_VARIANTS, ids=lambda v: f"{v[0]}-np{v[3]}-x{v[4]}-g{v[5]}-pf{v[6]}-k{v[7]}"
)
def test_the_pair_core_is_bitwise_f_linear_in_the_fused_band_and_one_product_below(variant):
    site, n, k, nt, xmc, group, pf, ks = variant
    gc = _core_module()
    core = gc.GemmCore(nt, pair=True, xmc=xmc, stages=0, group=group, pf=pf, ks=ks)
    plain = gc.GemmCore(nt, pair=True, stages=0) if (xmc, group, pf, ks) != (1, 1, 0, 1) else core
    gen = torch.Generator(device="cuda").manual_seed(7)
    w = (torch.randn(n, k, generator=gen, device="cuda") * 0.02).to(torch.bfloat16)
    for rows in _ROWS:
        for x in _inputs(rows, k, gen):
            y = core(x, w)
            assert torch.equal(y, plain(x, w)), (site, rows)
            if rows >= 136:
                assert torch.equal(y, F.linear(x, w)), (site, rows)


@_DEVICE
def test_the_gemm_core_replays_in_a_cuda_graph_with_the_same_bits_on_new_inputs():
    core = _core_module().GemmCore(96, halves=2, cluster=2, stages=0)
    gen = torch.Generator(device="cuda").manual_seed(2)
    ws = [
        (torch.randn(18432, 8192, generator=gen, device="cuda") * 0.02).to(torch.bfloat16)
        for _ in range(3)
    ]
    x = torch.randn(208, 8192, generator=gen, device="cuda").to(torch.bfloat16)
    core(x, ws[0])  # warm-up outside the capture
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        ys = []
        h = x
        for w in ws:
            ys.append(core(h, w))
    for _ in range(3):
        x.copy_(torch.randn(208, 8192, generator=gen, device="cuda").to(torch.bfloat16))
        graph.replay()
        torch.cuda.synchronize()
        for w, y in zip(ws, ys):
            assert torch.equal(y, F.linear(x, w))


@_DEVICE
def test_the_pair_core_w_layouts_and_stamps_keep_the_bits():
    gc = _core_module()
    gen = torch.Generator(device="cuda").manual_seed(6)
    n, k = 8192, 4096
    w = (torch.randn(n, k, generator=gen, device="cuda") * 0.02).to(torch.bfloat16)
    for layout in (0, 1, 2):
        core = gc.GemmCore(80, pair=True, stages=5, ks=2, wlayout=layout, stamp=True)
        wv = w if layout == 0 else gc.pack_weight(w, 80, layout)
        for rows in (136, 208, 256):
            x = _inputs(rows, k, gen)[1]
            y = torch.empty(rows, n, dtype=torch.bfloat16, device="cuda")
            st = torch.zeros(core.grid(n), gc.STAMP_WORDS, dtype=torch.int64, device="cuda")
            core.launch(core.plan(x, wv, y, stamps=st))
            torch.cuda.synchronize()
            assert torch.equal(y.view(torch.int16), F.linear(x, w).view(torch.int16)), (
                layout,
                rows,
            )
            assert bool((st[:, 12] >= st[:, 0]).all()) and bool((st[0::2, 4] > st[0::2, 2]).all())
