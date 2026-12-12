#!/usr/bin/env python3.11
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Offline preimplementation test of row-local slot scheduling. No CUDA timing.

Stock: fp8BlockMoeTpb.cu, routeRow, bitmap/wordBase, blkJ, and final 16-lane
reduction. Cut: cluster 8*t+k takes a token/slot, shared items follow at 8*T.
Exercise one output coordinate for which the sparse MMAs are all exact. This is
not an emulator for arbitrary CUDA expf, MMA inputs, or Triton reduction trees.
Run `python3.11 -IB slot_falsifier.py` for self-tests and a JSON witness.
"""

from __future__ import annotations

import json
import math
import random
import struct
import sys
import unittest
from pathlib import Path
from typing import Sequence, TypeAlias, TypedDict

Route: TypeAlias = "tuple[list[int], list[float]]"


class Partial(TypedDict):
    items: list[int]
    row0_nonzero_clusters: list[int]
    row0_partials_f32: list[str]
    row0_result_f32: str
    row0_result_bf16: str


class FourRows(TypedDict):
    hidden_one_hot_columns: list[int]
    winners: list[list[int]]
    weights_bf16: list[list[str]]
    stock: Partial
    fixed_slots: Partial


class Draft(TypedDict):
    winners: list[int]
    selected_logits_bf16: list[str]
    selected_weights_bf16: list[str]
    stock: Partial
    fixed_slots: Partial


E, K = 256, 8
BASE: tuple[int, ...] = (16, 32, 48, 64, 80, 96, 112, 128)
OTHER = (17, *BASE[1:])
COLUMNS = (
    BASE,
    OTHER,
    tuple(range(160, 168)),
    tuple(range(168, 176)),
    tuple(range(176, 184)),
    (17, *range(161, 168)),
)
SHARED = 1024
MAGNITUDES = (1, 0.125 + 2**-11 + 2**-26, 1, 0.125, 0.125, 0.125, 0.25, 0.125)
SIGNS = (1, 1, -1, 1, 1, 1, -1, -1)


def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def u32(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def bf16_bits(x: float) -> int:
    bits = u32(x)
    return (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16


def bf16(x: float) -> float:
    return struct.unpack("<f", struct.pack("<I", bf16_bits(x) << 16))[0]


def positive_e4m3(code: int) -> float:
    exp, mant = divmod(code, 8)
    return math.ldexp(1 + mant / 8, exp - 7) if exp else math.ldexp(mant, -9)


E4M3 = tuple(positive_e4m3(i) for i in range(127))


def e4m3(x: float) -> tuple[int, float]:
    # Finite fixture inputs, RN-even, signed zero, saturated at 448.
    code = min(range(127), key=lambda i: (abs(E4M3[i] - abs(x)), i & 1))
    return code | ((u32(x) >> 24) & 0x80), math.copysign(E4M3[code], x)


def input_quant(amax: float, x: float) -> tuple[int, float, float]:
    q = f32(448 / max(bf16(1e-10), amax))
    code, value = e4m3(f32(x * q))
    return code, value, f32(1 / q)


def route(row: Sequence[float]) -> Route:
    # Integer max of unique packed keys, not an unstable floating-point topk.
    keys: list[int] = []
    for idx, x in enumerate(row):
        bits = bf16_bits(x)
        order = (~bits & 0xFFFF) if bits & 0x8000 else bits | 0x8000
        keys.append((order << 16) | (E - 1 - idx))
    ids = [E - 1 - (key & 0xFFFF) for key in sorted(keys, reverse=True)[:K]]
    mx = bf16(row[ids[0]])
    ex = [f32(math.exp(f32(bf16(row[i]) - mx))) for i in ids]
    lanes = ex + [0.0] * (32 - K)
    for offset in (16, 8, 4, 2, 1):
        lanes = [f32(x + lanes[lane ^ offset]) for lane, x in enumerate(lanes)]
    return ids, [bf16(f32(x / lanes[k])) for k, x in enumerate(ex)]


def projected_rows(columns: Sequence[int]) -> list[Route]:
    # Each x is one-hot e_c. All 256 BF16 router weight rows are fixed; at
    # column c the eight COLUMNS[c] entries are +1 and the rest are -1.
    # Exactly one product contributes, independent of Triton's tl.sum order.
    return [route([bf16(1 if e in COLUMNS[c] else -1) for e in range(E)]) for c in columns]


def requant_single(value: float) -> tuple[float, float]:
    # A 128-wide vector with just one positive coordinate (TPB's internal
    # up/gate/activation quantization, not the producer's scale convention).
    sf = f32(max(f32(1e-10), value) / 448)
    _, q = e4m3(f32(value * f32(1 / sf)))
    return q, sf


def expert_value(sign: int, magnitude: float, weight: float) -> float:
    # In the local intermediate block, up and gate each have one active row
    # with e4m3 coefficient 1 at hidden coordinates 0..5. x is one-hot.
    # FP32 weight scales for these rows are 1 and 32. Only the first k-block
    # contributes; sums and MMAs inside this sparse block have no tie in order.
    _, xq, xs = input_quant(1, 1)
    up = f32(xq * f32(1 * xs))
    gate = f32(xq * f32(32 * xs))
    uq, us = requant_single(up)
    gq, gs = requant_single(gate)
    up, gate = f32(uq * us), f32(gq * gs)
    # For gate=32, even the fast exp used by siluFast gives 1+exp(-32) == 1f.
    denom = f32(1 + f32(math.exp(-gate)))
    aq, a_scale = requant_single(f32(f32(gate / denom) * up))
    # One nonzero FC2 code (+1/-1), one output coordinate. Each active
    # cluster has one item. Its final FMA starts at zero, as in the kernel.
    fc2_scale = f32(magnitude * 0.25)
    return f32(f32(aq * sign) * f32(fc2_scale * f32(a_scale * weight)))


def shared_values() -> list[float]:
    # One nonzero intermediate per 32-column item: BF16 gate=32, up=1,
    # gate-logit=0, BF16 down weight +/-1/64. All four items contribute.
    g, up = bf16(32), bf16(1)
    act = bf16(f32(f32(g / f32(1 + f32(math.exp(-g)))) * up))
    sigmoid = f32(1 / f32(1 + math.exp(-bf16(0))))
    return [f32(f32(act * bf16(d / 64)) * sigmoid) for d in (1, -1, 1, -1)]


def cluster_sum(values: Sequence[float]) -> float:
    # Qwen4 at T=4 has at most 32 distinct experts + 4 shared items and
    # 36 resident clusters; T=1 has 8 distinct experts and 15 clusters.
    # Thus each active cluster has exactly one item. Model q, q+16, q+32
    # serially in lane q followed by the exact four XOR stages, not sum().
    if len(values) > 36:
        raise ValueError("fixture exceeds the captured four-row grid")
    lanes: list[float] = []
    for q in range(16):
        acc = 0.0
        for value in values[q::16]:
            acc = f32(acc + value)
        lanes.append(acc)
    for offset in (8, 4, 2, 1):
        lanes = [f32(x + lanes[j ^ offset]) for j, x in enumerate(lanes)]
    return lanes[0]


def partial(routes: list[Route], fold: bool, direct: bool) -> Partial:
    # Output of row 0. For every other row's nonlocal item its partial is zero.
    # All expert blocks that are fetched for row 0, with their scale bits, are
    # the same between layouts; only the positions in the reduction change.
    ids, weights = routes[0]
    params = dict(zip(BASE, zip(SIGNS, MAGNITUDES)))
    values = {e: expert_value(*params[e], weights[k]) for k, e in enumerate(ids)}
    if direct:
        work = [e for winners, _ in routes for e in winners]
        parts = [values[e] for e in ids] + [0.0] * (len(work) - K)
    else:
        work = sorted({e for winners, _ in routes for e in winners})
        parts = [values.get(e, 0.0) for e in work]
    if fold:
        work.extend(range(SHARED, SHARED + 4))
        parts.extend(shared_values())
    total = cluster_sum(parts)
    return Partial(
        items=work,
        row0_nonzero_clusters=[i for i, x in enumerate(parts) if x != 0],
        row0_partials_f32=[f"{u32(x):08x}" for x in parts],
        row0_result_f32=f"{u32(total):08x}",
        row0_result_bf16=f"{bf16_bits(total):04x}",
    )


def cross_row_witness() -> dict[str, FourRows]:
    result: dict[str, FourRows] = {}
    for name, cols in [
        ("all_e0", [0, 0, 0, 0]),
        ("only_row1_e1", [0, 1, 0, 0]),
        ("distinct_before", [0, 2, 3, 4]),
        ("distinct_after", [0, 5, 3, 4]),
    ]:
        routes = projected_rows(cols)
        result[name] = FourRows(
            hidden_one_hot_columns=cols,
            winners=[r[0] for r in routes],
            weights_bf16=[[f"{bf16_bits(w):04x}" for w in r[1]] for r in routes],
            stock=partial(routes, True, False),
            fixed_slots=partial(routes, True, True),
        )
    return result


def draft_witness(rows: int = 1) -> Draft:
    # Distinct BF16 routed logits so slot 5/6 swap relative to expert ID
    # order. Even the largest weight change is below half a BF16 ULP here.
    ids = list(BASE)
    ids[5], ids[6] = ids[6], ids[5]
    row = [-1.0] * E
    for k, e in enumerate(ids):
        row[e] = bf16((K - k) / 65536)
    routes = [route(row) for _ in range(rows)]
    return Draft(
        winners=routes[0][0],
        selected_logits_bf16=[f"{bf16_bits(row[e]):04x}" for e in ids],
        selected_weights_bf16=[f"{bf16_bits(w):04x}" for w in routes[0][1]],
        stock=partial(routes, False, False),
        fixed_slots=partial(routes, False, True),
    )


def synthetic_lists() -> dict[str, dict[str, int]]:
    # These are *not* checkpoint activations. The traces contain no logits.
    rng = random.Random(6155672)
    result: dict[str, dict[str, int]] = {}
    for dist in ("independent", "correlated", "duplicate", "zero_padding"):
        common = [rng.gauss(0, 1) for _ in range(E)]
        ns: list[int] = []
        for _ in range(64):
            rows: list[list[int]] = []
            for t in range(4):
                vals = [rng.gauss(0, 1) for _ in range(E)]
                if dist == "correlated":
                    vals = [c + 0.25 * v for c, v in zip(common, vals)]
                if dist == "duplicate" and t:
                    rows.append(rows[0])
                else:
                    vals = [0.0] * E if dist == "zero_padding" and t >= 2 else vals
                    rows.append(route(vals)[0])
            ns.append(len({expert for row in rows for expert in row}))
        result[dist] = dict(matrices=len(ns), min_distinct=min(ns), max_distinct=max(ns))
    return result


class PreimplementationGate(unittest.TestCase):
    def test_four_row_shared_bf16_counterexample(self):
        cases = cross_row_witness()
        a, b = cases["all_e0"], cases["only_row1_e1"]
        self.assertEqual(a["winners"][0], b["winners"][0])
        self.assertEqual(a["weights_bf16"][0], ["3e00"] * K)
        self.assertEqual(a["weights_bf16"][0], b["weights_bf16"][0])
        self.assertEqual(a["stock"]["row0_result_f32"], "3e008001")
        self.assertEqual(b["stock"]["row0_result_f32"], "3e008000")
        self.assertEqual([p["stock"]["row0_result_bf16"] for p in (a, b)], ["3e01", "3e00"])
        self.assertEqual([p["fixed_slots"]["row0_result_bf16"] for p in (a, b)], ["3e01", "3e01"])
        self.assertEqual(len(b["stock"]["row0_nonzero_clusters"]), 12)

    def test_fully_disjoint_loads_same_shared_positions(self):
        cases = cross_row_witness()
        a, b = cases["distinct_before"], cases["distinct_after"]
        for case in (a, b):
            self.assertEqual(len(set(case["fixed_slots"]["items"])), 36)
            self.assertEqual(len(case["stock"]["items"]), 36)
            self.assertEqual(case["stock"]["items"][-4:], case["fixed_slots"]["items"][-4:])
        self.assertEqual(a["winners"][0], b["winners"][0])
        self.assertEqual([c["stock"]["row0_result_bf16"] for c in (a, b)], ["3e01", "3e00"])
        self.assertEqual([c["fixed_slots"]["row0_result_bf16"] for c in (a, b)], ["3e01", "3e01"])

    def test_draft_score_order_is_not_id_order(self):
        for rows in (4, 1):
            with self.subTest(rows=rows):
                d = draft_witness(rows)
                self.assertEqual(len(set(d["selected_logits_bf16"])), K)
                self.assertEqual(d["selected_weights_bf16"], ["3e00"] * K)
                self.assertEqual(d["winners"][5:7], [112, 96])
                self.assertEqual(d["stock"]["row0_result_bf16"], "3e00")
                self.assertEqual(d["fixed_slots"]["row0_result_bf16"], "3e01")

    def test_packed_key_and_input_rounding(self):
        self.assertEqual(route([0.0] * E), (list(range(K)), [0.125] * K))
        self.assertEqual(route([-0.0] * 248 + [0.0] * 8)[0], list(range(248, 256)))
        # A larger fp32 dot for id 8 would win if ranked before the BF16 store.
        row = [2.0] * 7 + [1.0, 1.001] + [-1.0] * (E - 9)
        self.assertEqual(route(row)[0], list(range(8)))
        self.assertEqual(max(range(7, 9), key=row.__getitem__), 8)

    def test_input_scale_and_e4m3_rounding(self):
        code, value, sf = input_quant(1, 1)
        self.assertEqual((code, value, f32(448 * sf)), (0x7E, 448, 1.0))
        self.assertEqual(u32(input_quant(0, 0)[2]), 0x2A7B6DB7)
        self.assertEqual(input_quant(1, -0.0)[0], 0x80)
        self.assertEqual(u32(input_quant(1.0234375, 1.0234375)[2]), 0x3B15B6DC)
        self.assertEqual(u32(f32(1.0234375 / 448)), 0x3B15B6DB)
        self.assertEqual(e4m3(1.0625), (0x38, 1.0))

    def test_block_loads_and_other_row_is_live(self):
        cases = cross_row_witness()
        a, b = cases["all_e0"], cases["only_row1_e1"]
        self.assertEqual(len(a["stock"]["items"]), 8 + 4)
        self.assertEqual(len(b["stock"]["items"]), 9 + 4)
        self.assertEqual(len(b["fixed_slots"]["items"]), 32 + 4)
        self.assertEqual(b["winners"][1], list(OTHER))
        # Expert 17 is live in row 1. The intermediate s2 * (sA * w) is rounded.
        self.assertEqual(u32(expert_value(1, 0.375, 0.125)), 0x3EC00001)
        self.assertEqual(shared_values(), [0.25, -0.25, 0.25, -0.25])

    def test_route_distributions_and_padding(self):
        d = synthetic_lists()
        self.assertEqual(d["duplicate"]["min_distinct"], K)
        self.assertEqual(d["duplicate"]["max_distinct"], K)
        self.assertGreater(d["independent"]["max_distinct"], d["correlated"]["max_distinct"])
        self.assertLessEqual(d["zero_padding"]["max_distinct"], 3 * K)
        self.assertGreater(d["zero_padding"]["min_distinct"], K)


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(PreimplementationGate)
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        sys.exit(1)
    print(
        json.dumps(
            dict(
                test_file=Path(__file__).name,
                scope="CPU scalar arithmetic witness, not GPU replay, timing, or checkpoint routing statistics",
                cross_row=cross_row_witness(),
                draft={str(t): draft_witness(t) for t in (4, 1)},
                synthetic=synthetic_lists(),
            ),
            indent=2,
        )
    )
