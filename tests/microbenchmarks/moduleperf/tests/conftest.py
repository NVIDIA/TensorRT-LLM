# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pytest path setup for moduleperf's package-local CPU tests."""

from __future__ import annotations

import sys
from pathlib import Path

_MICROBENCHMARKS = Path(__file__).resolve().parents[2]
if str(_MICROBENCHMARKS) not in sys.path:
    sys.path.insert(0, str(_MICROBENCHMARKS))


def pytest_configure(config):
    config.addinivalue_line("markers", "cpu_only: test does not require a GPU")
