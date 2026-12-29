# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the ReactGraph physical power rule and boundary search."""

from __future__ import annotations

import struct
import unittest

import pytest

from tensorrt_llm._torch.pyexecutor.engine.runners.decoder import power_search

pytestmark = pytest.mark.cpu_only

HOT = [0.98, 0.99, 0.97]
COLD = [0.40, 0.42, 0.41]
THRESHOLDS = power_search.Thresholds(wall_cutoff=0.95)


class TestReactGraphPowerSearch(unittest.TestCase):
    def test_classify_samples_95ci(self) -> None:
        self.assertEqual(power_search.classify_samples([0.99, 0.99], cutoff=0.95), "pending")
        self.assertEqual(power_search.classify_samples([0.98, 0.99, 0.97], cutoff=0.95), "hot")
        self.assertEqual(power_search.classify_samples([0.70, 0.72, 0.71], cutoff=0.95), "cold")
        self.assertEqual(
            power_search.classify_samples([0.94, 0.96, 0.94, 0.96, 0.94, 0.96, 0.95], cutoff=0.95),
            "ambiguous",
        )

    def test_effective_cutoff_takes_lower_of_absolute_and_relative_marks(self) -> None:
        self.assertEqual(power_search.effective_cutoff(0.95, None), 0.95)
        self.assertEqual(power_search.effective_cutoff(0.95, 0.0), 0.95)
        self.assertAlmostEqual(power_search.effective_cutoff(0.95, 0.6), 0.57)
        self.assertEqual(power_search.effective_cutoff(0.95, 1.0), 0.95)

    def test_capped_clock_without_residency_is_cold(self) -> None:
        # The SW power cap holds the clock down while host launch gaps leave the GPU idle.
        result = power_search.classify_physical(
            [0.80, 0.82, 0.81], [1.0, 1.0, 1.0], [0.40, 0.45, 0.42], tgp_cutoff=0.95
        )
        self.assertEqual(result["state"], "cold")
        self.assertEqual(result["cap"], "hot")

    def test_wall_needs_confident_residency(self) -> None:
        for name, power, capped, util, expected in (
            ("power_wall", HOT, None, [1.0, 1.0, 1.0], "hot"),
            ("cap_wall", COLD, [0.9, 0.9, 0.9], [0.97, 0.98, 0.99], "hot"),
            ("below_every_mark", COLD, [0.0, 0.0, 0.0], [1.0, 1.0, 1.0], "cold"),
            ("util_unavailable", HOT, None, None, "cold"),
            ("util_unavailable_pending", [0.98, 0.99], None, None, "pending"),
            ("util_pending", HOT, None, [1.0, 1.0], "pending"),
            ("util_ambiguous", HOT, None, [0.88, 0.92, 0.88, 0.92, 0.88, 0.92, 0.90], "ambiguous"),
        ):
            with self.subTest(name=name):
                result = power_search.classify_physical(power, capped, util, tgp_cutoff=0.95)
                self.assertEqual(result["state"], expected)

    def test_relative_mark_counts_as_a_power_signal(self) -> None:
        power = [0.60, 0.61, 0.60]
        util = [1.0, 1.0, 1.0]
        self.assertEqual(
            power_search.classify_physical(power, None, util, tgp_cutoff=0.95)["state"], "cold"
        )
        result = power_search.classify_physical(
            power, None, util, tgp_cutoff=0.95, relative_cutoff=0.57
        )
        self.assertEqual(result["state"], "hot")
        self.assertEqual(result["power"], "cold")

    def test_capped_fraction_distinguishes_power_cap_from_user_clock_lock(self) -> None:
        pre = {"power_violation_ns": 0, "thermal_violation_ns": 0, "clocks_event_reasons": 0}
        lock = {
            "power_violation_ns": 900_000_000,
            "thermal_violation_ns": 0,
            "clocks_event_reasons": 0,
        }
        self.assertEqual(power_search.capped_fraction(pre, lock, 1.0), 0.0)
        cap = {**lock, "clocks_event_reasons": 0x4}
        self.assertAlmostEqual(power_search.capped_fraction(pre, cap, 1.0) or 0.0, 0.9)
        no_reasons_pre = {**pre, "clocks_event_reasons": None}
        no_reasons_post = {**lock, "clocks_event_reasons": None}
        self.assertIsNone(power_search.capped_fraction(no_reasons_pre, no_reasons_post, 1.0))

    def test_low_util_counter_ignores_clock_event_reasons(self) -> None:
        pre = {"low_util_violation_ns": 0, "clocks_event_reasons": None}
        post = {"low_util_violation_ns": 600_000_000, "clocks_event_reasons": None}
        self.assertAlmostEqual(
            power_search.violation_fraction(pre, post, "low_util_violation_ns", 1.0) or 0.0, 0.6
        )

    def test_classify_window_states(self) -> None:
        for name, signals, expected in (
            ("gaps", {"u_res": 0.5, "p_wall": 0.6}, "host_bound"),
            ("gaps_at_wall", {"u_res": 0.85, "p_wall": 0.99}, "host_bound"),
            ("wall", {"u_res": 0.93, "p_wall": 0.99}, "power_saturated"),
            ("capped", {"u_res": 0.99, "p_wall": 0.7, "power_capped_frac": 0.8}, "power_saturated"),
            ("light_gaps", {"u_res": 0.93, "p_wall": 0.7}, "host_bound"),
            ("resident", {"u_res": 0.99, "p_wall": 0.7}, "device_bound"),
            ("no_residency", {"p_wall": 0.7}, "ambiguous"),
            ("idle_clock", {"p_wall": 0.7, "low_util_frac": 0.6}, "host_bound"),
            (
                "resident_idle_clock",
                {"u_res": 0.99, "p_wall": 0.7, "low_util_frac": 0.6},
                "ambiguous",
            ),
        ):
            with self.subTest(name=name):
                self.assertEqual(power_search.classify_window(signals, THRESHOLDS), expected)

    def test_reduce_signals_carries_least_resident_rank_wall(self) -> None:
        calls: list[tuple[float, str]] = []

        def _allreduce(value: float, op: str) -> float:
            calls.append((value, op))
            peer = {"min": 0.99, "max": -1.0}[op]
            return min(value, peer) if op == "min" else max(value, peer)

        group = power_search.reduce_signals(
            {"u_res": 0.5, "p_wall": 0.7, "power_capped_frac": None}, _allreduce
        )
        self.assertEqual(group["u_res"], 0.5)
        self.assertEqual(group["starved_p_wall"], 0.7)
        self.assertIsNone(group["starved_power_capped_frac"])
        self.assertEqual(
            len(calls), len(power_search.GROUP_REDUCTIONS) + len(power_search.STARVED_KEYS)
        )
        self.assertFalse(power_search.starved_at_wall(group, THRESHOLDS))
        self.assertIsNone(power_search.starved_at_wall({}, THRESHOLDS))

    def test_boundedness_veto_keeps_host_bound_size_hot_only_by_relative_mark(self) -> None:
        host_bound = [{"u_res": 0.92, "p_wall": 0.6, "starved_p_wall": 0.6}] * 3
        relative_hot = {"state": "hot", "power": "cold", "cap": "cold"}
        self.assertEqual(power_search.veto(relative_hot, host_bound, THRESHOLDS), "cold")

        wall_hot = {"state": "hot", "power": "hot", "cap": None}
        at_wall = [{"u_res": 0.92, "p_wall": 0.99, "starved_p_wall": 0.99}] * 3
        self.assertEqual(power_search.veto(wall_hot, at_wall, THRESHOLDS), "hot")
        # A wall read only on peers waiting for the least-resident rank is not a limit.
        peers_at_wall = [{"u_res": 0.85, "p_wall": 0.99, "starved_p_wall": 0.7}] * 3
        self.assertEqual(power_search.veto(wall_hot, peers_at_wall, THRESHOLDS), "cold")

        device_bound = [{"u_res": 0.99, "p_wall": 0.6}] * 3
        self.assertEqual(power_search.veto(relative_hot, device_bound, THRESHOLDS), "hot")
        self.assertEqual(power_search.veto(relative_hot, [], THRESHOLDS), "hot")

    def test_boundedness_veto_resolves_host_bound_ambiguous_with_cold_wall(self) -> None:
        # Power straddles the relative mark while staying below the absolute wall on a
        # host-bound size; every resolution of the relative mark would be vetoed cold.
        pcts = [0.8916, 0.8647, 0.9460, 0.9623, 0.9450, 0.9131, 0.8906]
        caps = [0.0, 0.1478, 0.4473, 0.1567, 0.1927, 0.3979, 0.0]
        utils = [0.922, 0.896, 0.924, 0.898, 0.944, 0.930, 0.912]
        cls = power_search.classify_physical(
            pcts, caps, utils, tgp_cutoff=0.95, relative_cutoff=0.9041
        )
        self.assertEqual(cls["state"], "ambiguous")
        self.assertEqual(cls["power"], "cold")
        self.assertEqual(cls["cap"], "cold")
        groups = [
            {"u_res": u, "p_wall": p, "power_capped_frac": c, "starved_p_wall": p}
            for p, c, u in zip(pcts, caps, utils)
        ]
        self.assertEqual(power_search.veto(cls, groups, THRESHOLDS), "cold")

        ambiguous_power = {"state": "ambiguous", "power": "ambiguous", "cap": "cold"}
        ambiguous_cap = {"state": "ambiguous", "power": "cold", "cap": "ambiguous"}
        self.assertEqual(power_search.veto(ambiguous_power, groups, THRESHOLDS), "ambiguous")
        self.assertEqual(power_search.veto(ambiguous_cap, groups, THRESHOLDS), "ambiguous")

        device_bound = [{"u_res": 0.99, "p_wall": 0.91}] * 7
        self.assertEqual(power_search.veto(cls, device_bound, THRESHOLDS), "ambiguous")
        self.assertEqual(power_search.veto(cls, [], THRESHOLDS), "ambiguous")

    def test_search_cold_or_ambiguous_top_reports_top_state(self) -> None:
        for top_state in ("cold", "ambiguous"):
            with self.subTest(top_state=top_state):
                seen: list[int] = []

                def _classify(size: int, state: str = top_state) -> str:
                    seen.append(size)
                    return state

                result = power_search.search_power_boundary([1, 2, 4, 8, 16], _classify)
                self.assertEqual(result["top"], top_state)
                self.assertIsNone(result["cutoff"])
                self.assertEqual(seen, [16])

    def test_search_confirms_adjacent_transition(self) -> None:
        sizes = [1, 2, 4, 8, 16, 32, 64, 128, 256]
        seen: list[int] = []

        def _classify(size: int) -> str:
            seen.append(size)
            return "hot" if size >= 64 else "cold"

        result = power_search.search_power_boundary(sizes, _classify)
        self.assertEqual(result["top"], "hot")
        self.assertEqual(result["cutoff"], 32)
        self.assertEqual(result["first_hot"], 64)
        self.assertFalse(result["conservative_fallback"])
        self.assertIn(32, seen)
        self.assertIn(128, seen)
        self.assertEqual(len(seen), len(set(seen)))

    def test_search_nonmonotonic_confirmation_keeps_largest_confirmed_cold(self) -> None:
        states = {256: "hot", 16: "hot", 32: "cold", 64: "hot", 128: "cold"}
        result = power_search.search_power_boundary(
            [1, 2, 4, 8, 16, 32, 64, 128, 256], lambda size: states.get(size, "cold")
        )
        self.assertTrue(result["conservative_fallback"])
        self.assertEqual(result["cutoff"], 8)

    def test_search_nonmonotonic_fallback_excludes_ambiguous_sizes(self) -> None:
        states = {1: "cold", 2: "ambiguous", 4: "hot", 8: "cold", 16: "hot"}
        result = power_search.search_power_boundary(
            [1, 2, 4, 8, 16], lambda size: states[size]
        )
        self.assertTrue(result["conservative_fallback"])
        self.assertEqual(result["first_hot"], 4)
        self.assertEqual(result["cutoff"], 0)

    def test_search_ambiguous_below_top_resolves_cold_after_refinement(self) -> None:
        states = {16: "hot", 8: "hot", 4: "ambiguous"}
        seen: list[int] = []

        def _classify(size: int) -> str:
            seen.append(size)
            return states.get(size, "cold")

        result = power_search.search_power_boundary([1, 2, 4, 8, 16], _classify)
        self.assertEqual(result["cutoff"], 4)
        self.assertIn(2, seen)

    def test_search_every_candidate_hot_has_no_cold_size(self) -> None:
        result = power_search.search_power_boundary([1, 2, 4, 8, 16], lambda size: "hot")
        self.assertEqual(result["top"], "hot")
        self.assertEqual(result["cutoff"], 0)

    def test_search_rejects_unknown_state(self) -> None:
        with self.assertRaises(ValueError):
            power_search.search_power_boundary([1, 2], lambda size: "pending")

    def test_classify_samples_identical_at_cutoff_avoids_float_underflow(self) -> None:
        self.assertEqual(power_search.classify_samples([0.95, 0.95, 0.95], cutoff=0.95), "hot")
        self.assertEqual(
            power_search.classify_samples([0.9499, 0.9499, 0.9499], cutoff=0.95), "cold"
        )

    def test_reduce_group_preserves_starved_rank_under_float32_allreduce(self) -> None:
        def _f32(val: float) -> float:
            return struct.unpack("f", struct.pack("f", float(val)))[0]

        group = power_search.reduce_signals(
            {"u_res": 0.94, "p_wall": 0.60, "power_capped_frac": 0.0, "thermal_capped_frac": 0.0},
            lambda value, op: _f32(value),
        )
        self.assertAlmostEqual(group["starved_p_wall"], 0.60, places=5)


if __name__ == "__main__":
    unittest.main()
