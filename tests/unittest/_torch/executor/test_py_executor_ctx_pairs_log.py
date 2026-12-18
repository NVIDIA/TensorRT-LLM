# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TLLM_CTX_PAIRS_LOG diagnostic: a rank's exact scheduled context attention work per forward."""

from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.pyexecutor import py_executor as py_executor_module
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

pytestmark = pytest.mark.cpu_only


def _req(start, n, dummy=False):
    return SimpleNamespace(context_current_position=start, context_chunk_size=n, is_dummy=dummy)


def test_ctx_pairs_line_sums_causal_pairs_over_real_chunks(monkeypatch):
    lines = []
    monkeypatch.setattr(py_executor_module.logger, "info", lambda msg, *a, **k: lines.append(msg))
    executor = SimpleNamespace(iter_counter=4201, dist=SimpleNamespace(rank=3))
    batch = SimpleNamespace(
        context_requests=[_req(500_000, 2_048), _req(0, 4_096), _req(100, 7, dummy=True)]
    )
    PyExecutor._log_ctx_pairs(executor, batch)
    pairs = 2_048 * (500_000 + 1_024) + 4_096 * (0 + 2_048)
    assert lines == [
        f"ctx pairs: iter 4201 rank 3 chunks 2 tokens 6144 pairs {pairs} max_prefix 500000"
    ]


def test_ctx_pairs_log_is_off_by_default():
    assert (
        py_executor_module._CTX_PAIRS_LOG is False
        or py_executor_module.os.environ.get("TLLM_CTX_PAIRS_LOG") == "1"
    )
