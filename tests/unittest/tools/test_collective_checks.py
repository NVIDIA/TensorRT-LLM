# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""CPU-only tests for ``_torch.helpers.CollectiveChecks`` and ``collective_checks``."""

import pytest
import torch
from _torch.helpers import CollectiveChecks, collective_checks

pytestmark = pytest.mark.cpu_only


def test_collective_checks_passes_when_all_checks_succeed() -> None:
    checks = CollectiveChecks(rank=0)
    assert checks.require(True, "ok")
    assert checks.assert_close(torch.tensor([1.0]), torch.tensor([1.0]))
    assert checks.raises(ValueError, "bad", lambda: (_ for _ in ()).throw(ValueError("bad input")))
    checks.raise_if_failed()


def test_collective_checks_defers_failures_until_after_cleanup() -> None:
    events: list[str] = []

    with pytest.raises(AssertionError) as exc_info:
        with collective_checks(
            rank=1,
            barrier=lambda: events.append("barrier"),
            close=lambda: events.append("close"),
            sync_cuda=False,
        ) as checks:
            assert not checks.require(False, ("mismatch", 3))
            assert not checks.raises(ValueError, "expected", lambda: None, "missing_err")

    assert events == ["barrier", "close"]
    msg = str(exc_info.value)
    assert "rank 1: ('mismatch', 3)" in msg
    assert "rank 1: missing_err:" in msg
    assert "DID NOT RAISE" in msg


def test_collective_checks_context_manager_skips_barrier_on_unexpected_exception() -> None:
    events: list[str] = []

    with pytest.raises(RuntimeError, match="boom"):
        with collective_checks(
            rank=0,
            barrier=lambda: events.append("barrier"),
            close=lambda: events.append("close"),
            sync_cuda=False,
        ) as checks:
            checks.require(False, "earlier failure")
            raise RuntimeError("boom")

    assert events == []


def test_collective_checks_assert_close_records_failure_independently() -> None:
    checks = CollectiveChecks(rank=2)
    assert not checks.assert_close(torch.tensor([1.0]), torch.tensor([2.0]), atol=0.1, rtol=0.0)

    with pytest.raises(AssertionError) as exc_info:
        checks.raise_if_failed()

    msg = str(exc_info.value)
    assert "rank 2:" in msg
    assert "Tensor-likes are not close" in msg


def test_collective_checks_raises_does_not_swallow_unexpected_exception() -> None:
    checks = CollectiveChecks(rank=0)
    with pytest.raises(RuntimeError, match="boom"):
        checks.raises(ValueError, "other", lambda: (_ for _ in ()).throw(RuntimeError("boom")))
