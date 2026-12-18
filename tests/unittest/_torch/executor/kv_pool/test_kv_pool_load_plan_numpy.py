# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The numpy load plans (TRTLLM_KV_POOL_LOAD_PLAN_NUMPY), on CPU: remote.region_table derives a layer group's region
table from `device_regions` and refuses regions that are not base + stride x page; remote.plan_rows_table gives
exactly plan_copies' copies (same copies, same order, same page ends) for random layouts and rows -- a page's host
bytes in one piece or split over several, both directions; and the switch."""

__extra_import_path__ = ["."]

import random

import numpy as np
import pytest
from dataplane_fakes import load_kv_pool  # noqa: E402

pytestmark = pytest.mark.cpu_only

load_kv_pool()
from tensorrt_llm._torch.pyexecutor.kv_pool import ctx_side as kc  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool import remote as kr  # noqa: E402

SEEDS = range(8)


def _layout(rng, groups=(0, 1)):
    """{group: [(base, stride, size)]}: regions of random sizes, each its own pool (stride >= size)."""
    out = {}
    for g in groups:
        regions = []
        for r in range(rng.randint(1, 40)):
            size = rng.choice((16, 64, 96, 128, 512, 4096))
            regions.append(
                (rng.randrange(1, 1 << 20) << 20, size + rng.choice((0, 0, 32, 4096)), size)
            )
        out[g] = regions
    return out


def _device_regions(layout):
    return lambda g, p: [(b + st * p, n) for b, st, n in layout[g]]


def _rows(rng, layout, n):
    rows = []
    for _ in range(n):
        g = rng.choice(sorted(layout))
        p = rng.randrange(0, 512)
        need = sum(n for _b, _s, n in layout[g])
        host = rng.randrange(1, 1 << 30) << 12
        kind = rng.random()
        if kind < 0.6:
            pieces = [(host, need)]
        elif kind < 0.75:
            pieces = [
                (host, need + rng.choice((1, 4096, 1 << 20)))
            ]  # a longer piece: clipped to the page
        else:  # split over 2-3 pieces at random cuts (one may run past the page)
            cuts = sorted(rng.sample(range(1, need), min(2, need - 1))) if need > 2 else []
            bounds = [0] + cuts + [need]
            pieces = [
                (host + 10_000_000 * k + a, b - a)
                for k, (a, b) in enumerate(zip(bounds, bounds[1:]))
            ]
        rows.append((g, p, pieces))
    return rows


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("to_host", (False, True), ids=("h2d", "d2h"))
def test_the_table_plan_is_plan_copies_exactly(seed, to_host):
    rng = random.Random(seed)
    layout = _layout(rng)
    regions_of = _device_regions(layout)
    tables = {g: kr.region_table(regions_of, g) for g in layout}
    rows = _rows(rng, layout, rng.randint(1, 60))
    want = kr.plan_copies([(regions_of(g, p), host) for g, p, host in rows], to_host=to_host)
    got = kr.plan_rows_table(tables, rows, to_host=to_host)
    for w, x in zip(want, got):
        assert isinstance(x, np.ndarray) and x.dtype == np.int64
        assert np.array_equal(np.asarray(w, dtype=np.int64), x)


def test_an_empty_plan():
    got = kr.plan_rows_table({}, [], to_host=False)
    assert all(isinstance(x, np.ndarray) and x.size == 0 for x in got)


def test_the_region_table_is_derived_and_checked():
    layout = {0: [(1 << 30, 4096, 1024), (2 << 30, 512, 512)]}
    bases, strides, sizes = kr.region_table(_device_regions(layout), 0)
    assert (
        bases.tolist() == [1 << 30, 2 << 30]
        and strides.tolist() == [4096, 512]
        and sizes.tolist() == [1024, 512]
    )
    bent = lambda g, p: [(1 << 30 + 0, 1024), ((2 << 30) + 512 * p + (8 if p == 2 else 0), 512)]  # noqa: E731
    assert kr.region_table(bent, 0) is None  # page 2 off the line through pages 0 and 1
    resized = lambda g, p: [(1 << 30, 1024 if p < 2 else 2048)]  # noqa: E731
    assert kr.region_table(resized, 0) is None
    counted = lambda g, p: [(1 << 30, 64)] * (1 if p == 0 else 2)  # noqa: E731
    assert kr.region_table(counted, 0) is None


@pytest.mark.parametrize(
    "env, on",
    [({}, False), ({kc.LOAD_PLAN_NUMPY_ENV: "0"}, False), ({kc.LOAD_PLAN_NUMPY_ENV: "1"}, True)],
)
def test_the_switch(env, on):
    assert kc.load_plan_numpy_on(env) is on


def test_a_bad_switch_value_is_refused():
    with pytest.raises(ValueError, match=kc.LOAD_PLAN_NUMPY_ENV):
        kc.load_plan_numpy_on({kc.LOAD_PLAN_NUMPY_ENV: "on"})
