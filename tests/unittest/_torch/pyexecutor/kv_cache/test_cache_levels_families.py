# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cache levels on every KV-cache-manager-V2 family: each manager class builds in every layout with the levels its
family supports (a family that cannot read a low GPU level runs with high-precision levels and says why), built the
way the executor builds it (the layout is decided and the codec provider created from the class first)."""

import pytest
from cache_levels_helpers import (  # noqa: F401  (clean_level_state: autouse)
    FAMILY_BUILDERS,
    FIRST_LAST_N,
    _build,
    clean_level_state,
    needs_gpu,
)

import tensorrt_llm  # noqa: F401  (registers torch.ops.trtllm)
from tensorrt_llm._torch.pyexecutor.kv_cache.levels import manager as wiring
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.table import COLD_PAGE_BLOB, RAW_FORMAT
from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel, CachePrecision

HIGH, LOW = CachePrecision.HIGH, CachePrecision.LOW


# ---- the mode a family runs (no GPU) -----------------------------------------------------------------------------


# ---- real managers (GPU) -------------------------------------------------------------------------------------------


def _precisions(manager):
    native = manager.impl
    return [
        native.cache_precision(CacheLevel(level)) for level in range(len(native.cache_tier_list))
    ]


def _expected(kind, mode, low_format="auto"):
    """(level names, precisions, the mode that runs, the low-precision format) for a family of that kind."""
    high = (("gpu.hi", "host.hi"), [HIGH, HIGH], "offload", None)
    if low_format == RAW_FORMAT and (mode == "cold_page" or kind != "records"):
        return (
            (("gpu.hi", "host.lo"), [HIGH, LOW], "cold_page", RAW_FORMAT)
            if mode != "first_last_n"
            else high
        )
    if kind == "none":
        return high
    if kind == "blob":
        return (
            (("gpu.hi", "host.lo"), [HIGH, LOW], "cold_page", COLD_PAGE_BLOB)
            if mode != "first_last_n"
            else high
        )
    # A family with a reader: its record format, or (the dense staging reader) main's cold-page pages without
    # a low GPU level and the NVFP4 row records with one.
    low, gpu_low = (
        ("fp8rope", "fp8rope") if kind == "records" else (COLD_PAGE_BLOB, wiring.NVFP4_ROWS)
    )
    return {
        "cold_page": (("gpu.hi", "host.lo"), [HIGH, LOW], "cold_page", low),
        "no_requant_cold_page": (
            ("gpu.hi", "gpu.lo", "host.lo"),
            [HIGH, LOW, LOW],
            "no_requant_cold_page",
            gpu_low,
        ),
        "first_last_n": (
            ("gpu.hi", "gpu.lo", "host.hi", "host.lo"),
            [HIGH, LOW, HIGH, LOW],
            "first_last_n",
            gpu_low,
        ),
    }[mode]


MODES = {
    "cold_page": {"mode": "cold_page"},
    "no_requant_cold_page": {"mode": "no_requant_cold_page", "gpu_lo_fraction": 0.4},
    "first_last_n": dict(FIRST_LAST_N, gpu_lo_fraction=0.5),
    "cold_page_raw": {"mode": "cold_page", "low_format": RAW_FORMAT},
}


@needs_gpu
@pytest.mark.parametrize("family", list(FAMILY_BUILDERS))
@pytest.mark.parametrize("mode", list(MODES))
def test_every_family_builds_every_mode(family, mode):
    """Every manager class builds in every mode, with the levels its family supports (a family that cannot read
    a low GPU level runs with high-precision levels and says why); the level rules of every layer group are
    there."""
    cache_levels = MODES[mode]
    kind = FAMILY_BUILDERS[family][3]
    names, precisions, runs, low_format = _expected(
        kind, cache_levels["mode"], cache_levels.get("low_format", "auto")
    )
    manager = _build(family, cache_levels)
    try:
        native = manager.impl
        rules = manager._cache_levels_rules
        assert tuple(rules["levels"]) == names
        assert _precisions(manager) == precisions
        assert (rules["requested_mode"], rules["mode"], rules["low_format"]) == (
            cache_levels["mode"],
            runs,
            low_format,
        )
        effective = manager._cache_levels_effective
        assert (effective.mode, effective.low_format) == (runs, low_format)
        assert (rules["reasons"] == []) == (runs == cache_levels["mode"])
        if runs == "offload":
            # Main's tiers: no level table, no codec, no runtime of the levels.
            assert (
                manager._cache_levels is None
                and manager._level_plan is None
                and manager._cache_levels_mover is None
            )
            assert not native.has_level_table and native.read_in_place_level is None
            assert list(manager.kv_cache_manager_py_config.cache_tier_precisions) == []
        else:
            mover = manager._cache_levels_mover
            assert native.has_level_table and mover.level_names == names
            assert manager._level_plan.low_format == low_format
            state = mover.state()
            assert state["levels"] == list(names) and state["layer_group"] in state["layer_groups"]
            if "gpu.lo" in names:
                assert manager._cache_levels.has_low_gpu_level and mover.reader is not None
                # The ONE reader of the manager, with the default connection; a layer with a sliding window
                # (layers 0 and 2 of the windowed layouts) is never read in the low GPU level.
                reader = manager.cache_levels_reader
                assert (
                    reader is mover.reader and reader.read_mode == "convert" == state["read_taken"]
                )
                assert (
                    state["read_kind"] == reader.kind == ("staging" if kind == "rows" else "gather")
                )
                windowed = family in ("dense_window", "dense_per_layer_geometry")
                assert manager.cache_levels_layer_has_reader(1 if windowed else 0)
                assert not (windowed and manager.cache_levels_layer_has_reader(0))
            else:
                assert not manager._cache_levels.has_low_gpu_level and mover.reader is None
                assert (
                    native.read_in_place_level is None
                    and not manager.cache_levels_layer_has_reader(0)
                )
                assert not hasattr(manager, "cache_levels_reader") and "read_kind" not in state
        # One rule row per layer group; every group is read in level 0 and holds pages there.
        groups = len(native.get_life_cycle_pool_group_indices(CacheLevel(0)))
        assert [row["layer_group"] for row in rules["life_cycles"]] == list(range(groups))
        for row in rules["life_cycles"]:
            assert row["read_at"][0] == "gpu.hi" and row["holds"][0]["level"] == "gpu.hi"
            assert row["route"][-1]["to"] == "drop"
    finally:
        manager.shutdown()


# ---- bytes through the levels --------------------------------------------------------------------------------------
