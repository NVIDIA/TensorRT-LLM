# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host contracts for cached, mixed, generation-only and idle BCG rank layouts."""

import importlib.util
import sys
import unittest
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_only

_PATH = (
    Path(__file__).resolve().parents[6]
    / "tensorrt_llm/_torch/modeling_v2/models/nemotron_h/breakable_step.py"
)
_SPEC = importlib.util.spec_from_file_location("_ultra_breakable_step", _PATH)
_MODULE = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MODULE
_SPEC.loader.exec_module(_MODULE)
make_layout = _MODULE.make_breakable_step_layout


class TestUltraBreakableStep(unittest.TestCase):
    def test_context_mixed_generation_and_idle_layouts(self):
        cases = (
            ((1, 256, 1, 256), False, (1, 256, 0, 0, 256, 0)),
            ((3, 117, 3, 117), False, (3, 117, 0, 0, 117, 0)),
            ((2, 257, 5, 275), True, (2, 257, 3, 18, 275, 6)),
            ((0, 0, 3, 18), True, (0, 0, 3, 18, 18, 6)),
            ((0, 0, 4, 4), False, (0, 0, 4, 4, 4, 1)),
            ((0, 0, 0, 0), True, (0, 0, 0, 0, 0, 0)),
        )
        for counts, verify, expected in cases:
            with self.subTest(counts=counts, verify=verify):
                layout = make_layout(
                    *counts,
                    runtime_draft_len=5 if verify else 0,
                    generation_lengths=[expected[-1]] * expected[2],
                )
                self.assertEqual(tuple(vars(layout).values()), expected)

    def test_invalid_metadata_fails_before_device_execution(self):
        for counts in (
            (True, 1, 1, 1),
            (1, -1, 1, 1),
            (1, 1.0, 1, 1),
            (2, 17, 1, 17),
            (2, 1, 2, 1),
            (1, 17, 1, 16),
            (0, 1, 1, 1),
            (1, 0, 1, 0),
            (1, 17, 1, 18),
            (0, 0, 2, 5),
            (0, 0, 2, 0),
        ):
            with self.subTest(counts=counts), self.assertRaises(ValueError):
                make_layout(*counts, runtime_draft_len=5, generation_lengths=())

    def test_generation_width_requires_verification(self):
        with self.assertRaisesRegex(ValueError, "verify width"):
            make_layout(1, 17, 3, 29, runtime_draft_len=0, generation_lengths=[6, 6])

    def test_each_request_must_match_the_current_draft_width(self):
        for draft_len, lengths in [(2, [1, 5]), (5, [3, 3]), (2, [3]), (2, [3, 3, 3])]:
            with (
                self.subTest(draft_len=draft_len, lengths=lengths),
                self.assertRaisesRegex(ValueError, "verify width"),
            ):
                make_layout(1, 17, 3, 23, runtime_draft_len=draft_len, generation_lengths=lengths)

    def test_host_validation_never_converts_tensor_like_counts(self):
        class DeviceValue:
            def __int__(self):
                raise AssertionError("A tensor-like count was converted to a host integer")

        with self.assertRaisesRegex(ValueError, "host integers"):
            make_layout(0, 0, 1, DeviceValue(), runtime_draft_len=5, generation_lengths=[6])


if __name__ == "__main__":
    unittest.main()
