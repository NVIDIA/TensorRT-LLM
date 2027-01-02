# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.ops import sdpa
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.ops.sdpa import (
    cleanup_flashinfer_cute_sdpa_caches,
    h3_flashinfer_cute_dsl_sdpa,
)
from tensorrt_llm._utils import get_sm_version


@pytest.mark.cpu_only
@pytest.mark.parametrize("cell", h3_flashinfer_cute_dsl_sdpa.CELLS, ids=lambda c: c.why)
def test_sdpa_cells_cpu_reference_and_validation(cell) -> None:
    spec = cell.spec
    seq = min(int(spec["seq_len"]), 16)
    heads = int(spec["heads"])
    dim = int(spec["dim"])
    dtype = spec["dtype"]
    q = torch.randn(int(spec["batch"]), seq, heads, dim, dtype=dtype)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    scale = dim**-0.5

    sdpa.h3_flashinfer_cute_dsl_sdpa.is_valid(q, k, v, scale)
    assert sdpa.h3_flashinfer_cute_dsl_sdpa.can_use(q, k, v) is False  # CPU tensors rejected
    out = sdpa.h3_flashinfer_cute_dsl_sdpa.reference(q, k, v, scale)
    assert out.shape == q.shape and out.dtype == dtype
    assert torch.isfinite(out).all()


@pytest.mark.cpu_only
def test_flashinfer_cute_plan_caches_are_lru_bounded() -> None:
    import sys
    from contextlib import nullcontext
    from unittest.mock import patch

    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.kernels import (
        sdpa_flashinfer_cute as fi_mod,
    )

    class _FakeWrapper:
        def __init__(self, workspace, *, kv_layout="NHD", backend="cute-dsl"):
            self.workspace = workspace
            self.kv_layout = kv_layout
            self.backend = backend
            self.planned = 0

        def plan(self, *args, **kwargs):
            self.planned += 1

    st = fi_mod.FlashInferCuteState()
    st.workspaces[0] = torch.empty(16, dtype=torch.uint8)
    fake_fi = SimpleNamespace(
        BatchPrefillWithRaggedKVCacheWrapper=_FakeWrapper,
    )
    cpu = torch.device("cpu")
    with (
        fi_mod.flashinfer_cute_state_context(st),
        patch.dict(sys.modules, {"flashinfer": fake_fi}),
        patch.object(torch.cuda, "device", return_value=nullcontext()),
        patch.object(torch.cuda, "current_device", return_value=0),
    ):
        for i in range(6):
            fi_mod._get_fi_wrapper(
                cpu, 1, 16 + i, 4, 128, torch.bfloat16, 0.125, seq_len_kv=16 + i, state=st
            )
        assert len(st.cache) == fi_mod._MAX_PLAN_CACHE_ENTRIES
        fi_mod._get_fi_wrapper(cpu, 1, 18, 4, 128, torch.bfloat16, 0.125, seq_len_kv=18, state=st)
        fi_mod._get_fi_wrapper(cpu, 1, 30, 4, 128, torch.bfloat16, 0.125, seq_len_kv=30, state=st)
        assert len(st.cache) == fi_mod._MAX_PLAN_CACHE_ENTRIES
        seq_lens = {k[2] for k in st.cache}
        assert 18 in seq_lens and 19 not in seq_lens and 30 in seq_lens

        for i in range(6):
            ind = torch.tensor([0, 16 + i], dtype=torch.int32)
            fi_mod._get_fi_ragged_wrapper(
                cpu, ind, ind, ind, ind, 16 + i, 16 + i, 4, 128, torch.bfloat16, 0.125, state=st
            )
        assert len(st.ragged_cache) == fi_mod._MAX_PLAN_CACHE_ENTRIES


@pytest.mark.skipif(
    not (torch.cuda.is_available() and get_sm_version() == 100),
    reason="Requires SM100 CUDA",
)
@pytest.mark.parametrize("cell", h3_flashinfer_cute_dsl_sdpa.CELLS, ids=lambda c: c.why)
def test_sdpa_cells_match_reference_cuda(cell) -> None:
    spec = cell.spec
    torch.manual_seed(11)
    dev = torch.device("cuda")
    q = (
        torch.randn(
            int(spec["batch"]),
            int(spec["seq_len"]),
            int(spec["heads"]),
            int(spec["dim"]),
            device=dev,
            dtype=spec["dtype"],
        )
        * 0.25
    )
    k = torch.randn_like(q) * 0.25
    v = torch.randn_like(q) * 0.25
    scale = int(spec["dim"]) ** -0.5
    try:
        h3_flashinfer_cute_dsl_sdpa.is_valid(q, k, v, scale)
        actual = h3_flashinfer_cute_dsl_sdpa(q, k, v, scale)
        expected = h3_flashinfer_cute_dsl_sdpa.reference(q, k, v, scale)
        torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)
    finally:
        cleanup_flashinfer_cute_sdpa_caches()
