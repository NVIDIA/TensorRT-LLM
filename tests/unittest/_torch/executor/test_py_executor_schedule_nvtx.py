# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""PyExecutor._schedule's NVTX sub-ranges (decision-neutral) wrap the calls they are named for, so an nsys
capture splits the ctx executor's _schedule time into the fill-estimate all-gather (a pickled barrier of the
attention-DP ranks), the scheduler's own Python, the attention-DP balancing and the context-admission hook."""

import inspect
import re

import pytest

from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

pytestmark = pytest.mark.cpu_only

RANGES = {
    "_schedule.fill_allgather": ("estimate_pass_ctx_fill", "set_pass_cost_budget", "tp_allgather"),
    "_schedule.schedule_request": ("self.scheduler.schedule_request",),
    "_schedule.adp_balance": ("self._balance_adp_requests",),
    "_schedule.admission": ("admission.admit",),
}


def _blocks(src):
    """name -> the source lines inside each `with nvtx_range(name):` block (by indentation)."""
    lines, out = src.splitlines(), {}
    for i, line in enumerate(lines):
        m = re.match(r'^(\s*)with nvtx_range\("([^"]+)"\):\s*$', line)
        if not m:
            continue
        indent, body = len(m.group(1)), []
        for nxt in lines[i + 1 :]:
            if nxt.strip() and len(nxt) - len(nxt.lstrip()) <= indent:
                break
            body.append(nxt)
        out[m.group(2)] = "\n".join(body)
    return out


def test_every_sub_range_wraps_the_call_it_is_named_for():
    blocks = _blocks(inspect.getsource(PyExecutor._schedule))
    assert set(RANGES) <= set(blocks), sorted(blocks)
    for name, calls in RANGES.items():
        for call in calls:
            assert call in blocks[name], (name, call)


def test_the_outer_range_is_kept():
    src = inspect.getsource(PyExecutor._schedule)
    assert '@nvtx_range("_schedule")' in src
