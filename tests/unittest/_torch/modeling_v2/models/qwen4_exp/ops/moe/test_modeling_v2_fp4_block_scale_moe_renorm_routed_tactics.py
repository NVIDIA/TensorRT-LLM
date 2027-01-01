# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests for pinned tactic bucketing in `ops/moe/fp4_block_scale_moe_renorm_routed`.

Verify that `_pinned_tactic` selects the nearest power-of-two bucket by geometric
midpoint, validates the tactic against the call's actual row count, and falls back to
the AutoTuner outside pinned buckets, during tuning mode, or when a config is invalid.
"""

from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.moe import (
    fp4_block_scale_moe_renorm_routed as M,
)

pytestmark = pytest.mark.cpu_only


# MV2-EXCEPTION(unit-test): regression test for non-power-of-two pinned tactic bucketing
# and actual-row-count config validation (PERF-BUCKET-001).


@pytest.fixture(autouse=True)
def _clear_checked_cache():
    M._checked_tactic.cache_clear()
    yield
    M._checked_tactic.cache_clear()


class _RecordingRunner:
    def __init__(self, valid_by_rows):
        self._valid_by_rows = valid_by_rows
        self.seen_rows: list[int] = []

    def get_valid_configs(self, top_k, hidden, intermediate, num_experts, rows):
        self.seen_rows.append(rows)
        if callable(self._valid_by_rows):
            return [list(t) for t in self._valid_by_rows(rows)]
        return [list(t) for t in self._valid_by_rows]


def _all_pinned_tactics() -> list[tuple[int, int]]:
    return [tactic for table in M._TACTIC_TABLES.values() for tactic in table.values()]


def _set_tuning_mode(monkeypatch, enabled: bool) -> None:
    monkeypatch.setattr(
        M.AutoTuner,
        "get",
        classmethod(lambda cls: SimpleNamespace(is_tuning_mode=enabled)),
    )


@pytest.mark.parametrize(
    "geometry, num_tokens, expected",
    [
        # QWEN4_DECODE_TACTICS (256, 8, 2048, 512): keys {64, 128, 256, 512}.
        (M.QWEN4_DECODE_TACTICS_GEOMETRY, 0, None),
        (M.QWEN4_DECODE_TACTICS_GEOMETRY, 45, None),
        (M.QWEN4_DECODE_TACTICS_GEOMETRY, 46, M.QWEN4_DECODE_TACTICS[64]),
        (M.QWEN4_DECODE_TACTICS_GEOMETRY, 64, M.QWEN4_DECODE_TACTICS[64]),
        (M.QWEN4_DECODE_TACTICS_GEOMETRY, 90, M.QWEN4_DECODE_TACTICS[64]),
        (M.QWEN4_DECODE_TACTICS_GEOMETRY, 91, M.QWEN4_DECODE_TACTICS[128]),
        (M.QWEN4_DECODE_TACTICS_GEOMETRY, 127, M.QWEN4_DECODE_TACTICS[128]),
        (M.QWEN4_DECODE_TACTICS_GEOMETRY, 181, M.QWEN4_DECODE_TACTICS[128]),
        (M.QWEN4_DECODE_TACTICS_GEOMETRY, 182, M.QWEN4_DECODE_TACTICS[256]),
        (M.QWEN4_DECODE_TACTICS_GEOMETRY, 192, M.QWEN4_DECODE_TACTICS[256]),
        (M.QWEN4_DECODE_TACTICS_GEOMETRY, 362, M.QWEN4_DECODE_TACTICS[256]),
        (M.QWEN4_DECODE_TACTICS_GEOMETRY, 363, M.QWEN4_DECODE_TACTICS[512]),
        (M.QWEN4_DECODE_TACTICS_GEOMETRY, 384, M.QWEN4_DECODE_TACTICS[512]),
        (M.QWEN4_DECODE_TACTICS_GEOMETRY, 511, M.QWEN4_DECODE_TACTICS[512]),
        (M.QWEN4_DECODE_TACTICS_GEOMETRY, 724, M.QWEN4_DECODE_TACTICS[512]),
        (M.QWEN4_DECODE_TACTICS_GEOMETRY, 725, None),
        (M.QWEN4_DECODE_TACTICS_GEOMETRY, 768, None),
        (M.QWEN4_DECODE_TACTICS_GEOMETRY, 1023, None),
        # DECODE_TACTICS (512, 10, 2560, 640): keys {1, 2, ..., 1024}.
        (M.DECODE_TACTICS_GEOMETRY, 0, None),
        (M.DECODE_TACTICS_GEOMETRY, 1, M.DECODE_TACTICS[1]),
        (M.DECODE_TACTICS_GEOMETRY, 192, M.DECODE_TACTICS[256]),
        (M.DECODE_TACTICS_GEOMETRY, 255, M.DECODE_TACTICS[256]),
        (M.DECODE_TACTICS_GEOMETRY, 384, M.DECODE_TACTICS[512]),
        (M.DECODE_TACTICS_GEOMETRY, 724, M.DECODE_TACTICS[512]),
        (M.DECODE_TACTICS_GEOMETRY, 725, M.DECODE_TACTICS[1024]),
        (M.DECODE_TACTICS_GEOMETRY, 768, M.DECODE_TACTICS[1024]),
        (M.DECODE_TACTICS_GEOMETRY, 1023, M.DECODE_TACTICS[1024]),
        (M.DECODE_TACTICS_GEOMETRY, 1448, M.DECODE_TACTICS[1024]),
        (M.DECODE_TACTICS_GEOMETRY, 1449, None),
        (M.DECODE_TACTICS_GEOMETRY, 2047, None),
    ],
)
def test_pinned_tactic_uses_nearest_geometric_bucket(monkeypatch, geometry, num_tokens, expected):
    runner = _RecordingRunner(_all_pinned_tactics())
    monkeypatch.setattr(M, "_runner", lambda: runner)
    _set_tuning_mode(monkeypatch, False)

    got = M._pinned_tactic(num_tokens, *geometry)
    assert got == expected
    if expected is not None:
        assert runner.seen_rows == [num_tokens]
    else:
        assert runner.seen_rows == []


def test_pinned_tactic_validates_against_actual_row_count(monkeypatch):
    """Reject a bucket's tactic when it is valid for the bucket but invalid at `num_tokens`."""
    pinned_512 = M.QWEN4_DECODE_TACTICS[512]
    runner = _RecordingRunner(lambda rows: [pinned_512] if rows == 512 else [])
    monkeypatch.setattr(M, "_runner", lambda: runner)
    _set_tuning_mode(monkeypatch, False)

    assert M._pinned_tactic(512, *M.QWEN4_DECODE_TACTICS_GEOMETRY) == pinned_512
    assert M._pinned_tactic(511, *M.QWEN4_DECODE_TACTICS_GEOMETRY) is None
    assert runner.seen_rows == [512, 511]


def test_pinned_tactic_defers_to_autotuner_during_tuning_mode(monkeypatch):
    runner = _RecordingRunner(_all_pinned_tactics())
    monkeypatch.setattr(M, "_runner", lambda: runner)
    _set_tuning_mode(monkeypatch, True)

    assert M._pinned_tactic(511, *M.QWEN4_DECODE_TACTICS_GEOMETRY) is None
    assert runner.seen_rows == []
