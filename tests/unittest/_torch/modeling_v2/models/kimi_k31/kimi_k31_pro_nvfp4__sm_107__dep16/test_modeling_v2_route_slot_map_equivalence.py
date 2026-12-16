# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU equivalence of the two places a Kimi K3.1 dep16 launch of more than 256 rows can map its adaptive EPLB route.

Old: the routing launch writes expert ids, the quantize empties the routing past the rows (-1), and the MegaMoE
generation-phase token comm maps every route of the bucket's top-k plane (token ``route // top_k``) and counts the
picks of the counted rows (the exchange CTA of destination 0). New: the routing launch
(``kernels/moe/rubin_route_slots.py``) maps every pick of its rows with the same token and EP rank, counts the same
rows' picks, and the kernel without the adaptive route reads the slot ids. Both map a pick with the routers' device
function (``AdaptiveRouteMixin._adaptive_pick``), whose plain-integer definition is
``tests/unittest/_torch/moe/adaptive_eplb_router_reference.py``; what can differ is what each path feeds it and what
it counts, which this test replays literally for each path: the slots on the wire, the statistics row and the forward
count must be equal, element by element. Deliberately wrong new paths (token off by one, every row counted, another
rank) must differ.
"""

import importlib.util
import random
import sys
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.cpu_only

ROOT = Path(__file__).resolve().parents[7]
POLICY = ROOT / "tensorrt_llm/_torch/moe/fused_moe/adaptive_eplb/policy.py"
REFERENCE = ROOT / "tests/unittest/_torch/moe/adaptive_eplb_router_reference.py"
E, EP, LOCAL, TOPK = (
    896,
    16,
    60,
    16,
)  # Kimi K3.1 dep16: 56 home experts and 4 replica slots per rank
S = EP * LOCAL
MAX_TOKENS = 512


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def modules():
    return _module("_k31_slot_map_policy", POLICY), _module("_k31_slot_map_reference", REFERENCE)


def _table(pol, rng, load):
    """A packed route table row of a planned layout of ``load``, with random shares (some copies at 0)."""
    geometry = pol.ExpertGeometry(num_experts=E, num_slots=S, ep_size=EP)
    home = geometry.home_layout()
    layout = pol.plan_layout(load, geometry, home, home, pol.active_slots(geometry)).layout
    shares = np.where(np.asarray(layout) >= 0, rng.random(S), 0.0)
    shares[rng.random(S) < 0.05] = 0.0  # a copy that takes no pick
    return pol.build_route_tables(layout, shares, E, S).packed()


def _counted_rows(word, recording, stats_tokens):
    """``AdaptiveRouteMixin._adaptive_counted_rows``: the rows of a launch whose picks count."""
    real, requests = word & 0xFFFF, (word >> 16) & 0xFFFF
    rows = stats_tokens
    if requests == 0:
        rows = 0
    elif real < requests and stats_tokens % requests == 0:
        rows = stats_tokens // requests * real
    return 0 if recording == 0 else rows


def _old_path(ref, plane, rank, tables, word, recording, stats_tokens, first):
    """The token comm's map of the bucket's plane of expert ids (-1 past the rows)."""
    stats, forwards = np.zeros(E), int(recording != 0 and first)
    counted = _counted_rows(word, recording, stats_tokens)
    wire = np.full(plane.size, -1, dtype=np.int64)
    for route, expert in enumerate(plane.reshape(-1).tolist()):
        token = route // TOPK
        if 0 <= expert < E:
            if token < counted:
                stats[expert] += 1
            wire[route] = ref.slot(expert, token, rank, tables, E, S)
    return wire, stats, forwards


def _new_path(ref, ids, rows, rank, tables, word, recording, stats_tokens, first, mutate=None):
    """The routing launch's map of its picks, the quantize's -1 past the rows and the slot ids the kernel reads."""
    stats, forwards = np.zeros(E), int(recording != 0 and first)
    counted = _counted_rows(word, recording, stats_tokens)
    bucket = np.full((MAX_TOKENS, TOPK), -1, dtype=np.int64)
    for token in range(rows):
        for lane in range(TOPK):
            expert = int(ids[token, lane])
            if token < (rows if mutate == "count" else counted):
                stats[expert] += 1
            pick_token = token + 1 if mutate == "token" else token
            pick_rank = (rank + 1) % EP if mutate == "rank" else rank
            bucket[token, lane] = ref.slot(expert, pick_token, pick_rank, tables, E, S)
    bucket[rows:] = -1
    flat = bucket.reshape(-1)
    return np.where((flat >= 0) & (flat < S), flat, -1), stats, forwards


def _mismatching_cases(modules, cases, mutate=None):
    pol, ref = modules
    rng, pyrng = np.random.default_rng(20261209), random.Random(7)
    mismatching = 0
    for _ in range(cases):
        rows = pyrng.choice([257, 300, 384, 448, 510, 512])
        rank = pyrng.randrange(EP)
        load = rng.pareto(1.2, E) * 50
        tables = ref.unpack(_table(pol, rng, load), E, S)
        # Kimi-like hot routing: a few experts in most rows, none twice in a row.
        p = np.clip(load / load.sum(), 1e-6, None)
        p /= p.sum()
        ids = np.stack([rng.choice(E, TOPK, replace=False, p=p) for _ in range(rows)])
        plane = np.full((MAX_TOKENS, TOPK), -1, dtype=np.int64)
        plane[:rows] = ids
        requests = pyrng.choice(
            [0, rows, rows, 6, 2]
        )  # 0 counts nothing; fewer real than requests: padding
        real = requests if pyrng.random() < 0.5 else max(0, requests - pyrng.randrange(1, 3))
        word, recording, first = (
            (requests << 16) | real,
            pyrng.choice([0, 1, 1, 1]),
            pyrng.random() < 0.5,
        )
        args = (rank, tables, word, recording, rows, first)
        old = _old_path(ref, plane, *args)
        new = _new_path(ref, ids, rows, *args, mutate=mutate)
        equal = (
            np.array_equal(old[0], new[0]) and np.array_equal(old[1], new[1]) and old[2] == new[2]
        )
        mismatching += not equal
    return mismatching


@pytest.mark.parametrize("mutate", [None, "token", "count", "rank"])
def test_the_routing_launch_maps_and_counts_as_the_token_comm(modules, mutate):
    if mutate is None:
        assert _mismatching_cases(modules, 400) == 0
    else:  # a deliberately wrong new path must differ: the replay can tell the paths apart
        assert _mismatching_cases(modules, 60, mutate) > 0
