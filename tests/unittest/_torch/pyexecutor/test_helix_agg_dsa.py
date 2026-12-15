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
"""DSA under aggregated Helix: the startup gate and the plan check."""

from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.inputs import (
    check_helix_plan_consistency,
)
from tensorrt_llm._torch.pyexecutor.py_executor_creator import _check_agg_helix_sparse_attention

pytestmark = pytest.mark.cpu_only


class _PlanningMetadata:
    def helix_agg_plan_summary(self):
        return ()


class _EngineMetadata:
    pass


@pytest.mark.parametrize(
    "algorithm, opt_in, fp4_kv_cache, indexer_k_dtype, metadata_cls, error",
    [
        (None, False, False, None, None, None),
        ("dsa", False, False, "fp8", None, "TLLM_HELIX_AGG_ENABLE_DSA"),
        ("dsa", True, False, "fp8", None, None),
        ("dsa", True, False, "fp8", _PlanningMetadata, None),
        ("dsa", True, True, "fp8", None, "not FP4"),
        ("dsa", True, False, "fp4", None, "not FP4"),
        ("dsa", True, False, "fp8", _EngineMetadata, "_EngineMetadata does not"),
        ("rocket", True, False, None, None, "rocket"),
    ],
)
def test_agg_helix_sparse_gate(
    monkeypatch, algorithm, opt_in, fp4_kv_cache, indexer_k_dtype, metadata_cls, error
):
    if opt_in:
        monkeypatch.setenv("TLLM_HELIX_AGG_ENABLE_DSA", "1")
    else:
        monkeypatch.delenv("TLLM_HELIX_AGG_ENABLE_DSA", raising=False)
    sparse = (
        None
        if algorithm is None
        else SimpleNamespace(algorithm=algorithm, indexer_k_dtype=indexer_k_dtype)
    )
    if error is None:
        _check_agg_helix_sparse_attention(sparse, fp4_kv_cache, metadata_cls)
    else:
        with pytest.raises(NotImplementedError, match=error):
            _check_agg_helix_sparse_attention(sparse, fp4_kv_cache, metadata_cls)


def test_agg_helix_dsa_refuses_block_reuse(monkeypatch):
    """Block reuse gives context requests cached tokens, which the Helix DSA prefill cannot run yet."""
    monkeypatch.setenv("TLLM_HELIX_AGG_ENABLE_DSA", "1")
    sparse = SimpleNamespace(algorithm="dsa", indexer_k_dtype="fp8")
    with pytest.raises(NotImplementedError, match="enable_block_reuse=False"):
        _check_agg_helix_sparse_attention(sparse, False, block_reuse=True)
    # Dense MLA under aggregated Helix keeps block reuse.
    _check_agg_helix_sparse_attention(None, False, block_reuse=True)


class _FakeDist:
    def __init__(self, summaries):
        self.summaries = summaries
        self.calls = 0

    def cp_allgather(self, obj):
        self.calls += 1
        return self.summaries


def test_check_helix_plan_consistency():
    plan = (False, False, 1, None, (0, 8), 14)
    metadata = SimpleNamespace(num_contexts=1, helix_agg_plan_summary=lambda: plan)

    check_helix_plan_consistency(metadata, _FakeDist([plan, plan]))

    skipped = (True,) + plan[1:]
    with pytest.raises(RuntimeError, match="disagree on the attention plan"):
        check_helix_plan_consistency(metadata, _FakeDist([plan, skipped]))

    # Generation-only steps do not gather.
    dist = _FakeDist([plan, skipped])
    check_helix_plan_consistency(
        SimpleNamespace(num_contexts=0, helix_agg_plan_summary=lambda: plan), dist
    )
    assert dist.calls == 0
