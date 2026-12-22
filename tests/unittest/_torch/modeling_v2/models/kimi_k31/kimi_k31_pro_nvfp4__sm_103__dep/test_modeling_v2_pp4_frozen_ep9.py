# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep.ops.common import (
    pp_prefill,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep.ops.moe.dep_nvfp4_megamoe import (
    K31DepNvfp4MegaMoeExperts,
)
from tensorrt_llm.mapping import Mapping


@pytest.mark.cpu_only
@pytest.mark.parametrize("ep", [9, 10])
def test_frozen_shared_expert_overlap(monkeypatch: pytest.MonkeyPatch, ep: int) -> None:
    monkeypatch.setattr(pp_prefill, "disagg_role", lambda: "context")
    monkeypatch.setattr(pp_prefill, "mxfp8_lowm_enabled", lambda: True)
    monkeypatch.setattr(pp_prefill, "ctx_cublas_rows", lambda _: True)
    for name in (
        "TRTLLM_K31_NV_CTX_MOE_CHUNK",
        "TRTLLM_K31_NV_CTX_MOE_RING",
        "TRTLLM_K31_NV_CTX_MOE_TACTIC",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(pp_prefill.ENV_PP_MOE_SHARED_OVERLAP, "1")
    for rank in range(ep):
        mapping = Mapping(
            world_size=4 * ep,
            rank=rank,
            tp_size=ep,
            pp_size=4,
            moe_ep_size=ep,
            enable_attention_dp=True,
        )
        config = SimpleNamespace(
            mapping=mapping, max_num_tokens=8192, moe_load_balancer=None, use_cuda_graph=False
        )
        assert pp_prefill.pp_moe_shared_overlap_enabled(config, mapping, True, object())

    config.max_num_tokens = 10240
    monkeypatch.delenv("TRTLLM_K31_PP_10K_SHARED_OVERLAP", raising=False)
    assert not pp_prefill.pp_moe_shared_overlap_enabled(config, mapping, True, object())
    monkeypatch.setenv("TRTLLM_K31_PP_10K_SHARED_OVERLAP", "0")
    assert not pp_prefill.pp_moe_shared_overlap_enabled(config, mapping, True, object())
    monkeypatch.setenv("TRTLLM_K31_PP_10K_SHARED_OVERLAP", "1")
    assert pp_prefill.pp_moe_shared_overlap_enabled(config, mapping, True, object())
    monkeypatch.setenv("TRTLLM_K31_NV_CTX_MOE_RING", "0")
    assert not pp_prefill.pp_moe_shared_overlap_enabled(config, mapping, True, object())


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("rows", "group_rows", "widths", "local"),
    [
        (10240, 10240, [8192, 2048], [8192, 2048]),
        (8100, 10177, [8192, 1985], [8100, 0]),
        (8100, 8127, [4096, 4031], [4096, 4004]),
    ],
)
def test_split_10k_prefill_preserves_peer_chunk_sequence(
    rows: int, group_rows: int, widths: list[int], local: list[int]
) -> None:
    calls = []
    first_event = object()

    def run_chunk(
        x: torch.Tensor,
        logits: torch.Tensor,
        group_width: int,
        *,
        output: torch.Tensor | None,
        first: bool,
        last: bool,
        expert_ready_event: object | None = None,
    ) -> torch.Tensor:
        assert first == (len(calls) == 0)
        assert last == (len(calls) + 1 == len(widths))
        assert x.shape[0] == logits.shape[0]
        calls.append((group_width, len(x), expert_ready_event))
        return x if output is None else output.copy_(x)

    expert = SimpleNamespace(
        _workspace=SimpleNamespace(
            chunk_tokens=4096,
            wide_steps=False,
            wide_step_tokens=8192,
            buckets=[SimpleNamespace(max_tokens=8192)],
        ),
        shared_overlap_min_rows=8128,
        _padded_ep_size=9,
        _split_wide_step=True,
        _run_chunk=run_chunk,
    )
    x = torch.arange(rows).view(-1, 1)
    result = K31DepNvfp4MegaMoeExperts.forward(
        expert, x, x, [rows, group_rows], expert_ready_event=first_event
    )
    assert torch.equal(result, x)
    assert calls == list(zip(widths, local, [first_event, None]))
