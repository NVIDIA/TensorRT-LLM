# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU host-model equivalence of the two places a Kimi K3.1 dep16 launch across 1..2048 rows maps
its adaptive EPLB route (GPU kernel execution is covered by ``test_modeling_v2_rubin_route_topk_out``).

Dispatch-router path: the routing launch writes expert ids, quantization empties rows past ``M``
(-1), and MegaMoE's generation-phase token comm maps every route of the bucket's top-k plane
(token ``route // top_k``) and counts the picks of the counted rows.

Routing-kernel path (``ops/moe/rubin_route_topk_out.py`` -> ``kernels/moe/rubin_route_tail.py``):
``K3RouteTailKernel`` (``1 <= M <= 256``, configured by ``rubin_route_tail.default_config``; only
``team_warp == 0`` writes and counts) and ``K3RouteWideKernel`` (``257 <= M <= 2048``: 16-token
independent CTAs) map every pick with ``AdaptiveRouteMixin._adaptive_pick``, CTA 0 adds the forward
count, quantization empties rows past ``M``, and MegaMoE runs without the adaptive route. Slots on
the wire, the statistics row and the forward count must be element-by-element equal; deliberately
mutated paths (``token``, ``count``, ``rank``, ``team_warp``) must differ.
"""

import __future__

import ast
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
TAIL = ROOT / "tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kernels/moe/rubin_route_tail.py"
E, EP, LOCAL, TOPK = 896, 16, 60, 16
S = EP * LOCAL
RUNGS = (128, 256, 512, 1024, 2048)
ROW_WIDTHS = (1, 8, 16, 32, 48, 64, 96, 128, 256, 257, 384, 510, 1024, 2048)


def _tail_defs():
    wanted = {"MAX_M", "MAX_CTAS", "_WIDE_TOKENS_PER_CTA", "default_config"}
    nodes = [
        node
        for node in ast.parse(TAIL.read_text()).body
        if (isinstance(node, ast.FunctionDef) and node.name in wanted)
        or (
            isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id in wanted for t in node.targets)
        )
    ]
    mod = ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[]))
    ns = {}
    code = compile(mod, str(TAIL), "exec", flags=__future__.annotations.compiler_flag)
    exec(code, ns)  # noqa: S102
    return ns


_TAIL = _tail_defs()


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
    """A packed route table row of a planned layout of ``load``, with random shares (some at 0)."""
    geometry = pol.ExpertGeometry(num_experts=E, num_slots=S, ep_size=EP)
    home = geometry.home_layout()
    layout = pol.plan_layout(load, geometry, home, home, pol.active_slots(geometry)).layout
    shares = np.where(np.asarray(layout) >= 0, rng.random(S), 0.0)
    shares[rng.random(S) < 0.05] = 0.0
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


def _kernel_geometry(rows):
    """``(num_ctas, per_cta, team_warps, teams)`` from ``rubin_route_tail.default_config``."""
    if rows <= _TAIL["MAX_M"]:
        num_ctas, team_warps, num_warps = _TAIL["default_config"](rows)
        return num_ctas, (rows + num_ctas - 1) // num_ctas, team_warps, num_warps // team_warps
    per_cta = _TAIL["_WIDE_TOKENS_PER_CTA"]
    return (rows + per_cta - 1) // per_cta, per_cta, 1, per_cta


def _new_path(ref, ids, rows, cap, rank, tables, word, recording, stats_tokens, first, mutate=None):
    """Replay ``K3RouteTailKernel`` (``<=256``) and ``K3RouteWideKernel`` (``>256``) into ``cap``."""
    stats, forwards = np.zeros(E), 0
    counted = _counted_rows(word, recording, stats_tokens)
    bucket = np.full((cap, TOPK), -1, dtype=np.int64)
    num_ctas, per_cta, team_warps, teams = _kernel_geometry(rows)
    for cta in range(num_ctas):
        if recording != 0 and cta == 0 and first:
            forwards += 1
        t_begin = cta * per_cta
        t_end = min(rows, t_begin + per_cta)
        for team in range(teams):
            for token in range(t_begin + team, t_end, teams):
                for team_warp in range(team_warps):
                    if team_warp != 0 and mutate != "team_warp":
                        continue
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
    widths = (1, 8, 16, 32) if mutate == "team_warp" else ROW_WIDTHS
    mismatching = 0
    for i in range(cases):
        rows = widths[i % len(widths)] if mutate is None else pyrng.choice(widths)
        cap = next(r for r in RUNGS if r >= rows)
        rank = pyrng.randrange(EP)
        load = rng.pareto(1.2, E) * 50
        tables = ref.unpack(_table(pol, rng, load), E, S)
        p = np.clip(load / load.sum(), 1e-6, None)
        p /= p.sum()
        ids = np.stack([rng.choice(E, TOPK, replace=False, p=p) for _ in range(rows)])
        plane = np.full((cap, TOPK), -1, dtype=np.int64)
        plane[:rows] = ids
        requests = pyrng.choice([0, rows, rows, 8, 2])
        real = requests if pyrng.random() < 0.5 else max(0, requests - pyrng.randrange(1, 3))
        word, recording, first = (
            (requests << 16) | real,
            pyrng.choice([0, 1, 1, 1]),
            pyrng.random() < 0.5,
        )
        args = (rank, tables, word, recording, rows, first)
        old = _old_path(ref, plane, *args)
        new = _new_path(ref, ids, rows, cap, *args, mutate=mutate)
        equal = (
            np.array_equal(old[0], new[0]) and np.array_equal(old[1], new[1]) and old[2] == new[2]
        )
        mismatching += not equal
    return mismatching


@pytest.mark.parametrize("mutate", [None, "token", "count", "rank", "team_warp"])
def test_the_routing_launch_maps_and_counts_as_the_token_comm(modules, mutate):
    if mutate is None:
        assert _mismatching_cases(modules, 168) == 0
    else:
        assert _mismatching_cases(modules, 48, mutate) > 0
