# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The GLM-5.3-Flash target flags the requests whose verified rows hold NaN or +-inf.

The step program's head buffer holds the verified rows only until the draft passes write each
sequence's draft state over its first rows, so the rows are read from the final-norm buffer: a
row read from the head buffer after the step can belong to another request. The step program
is stubbed here: no GPU or engine.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_nvfp4__sm_10x__tp4 import (  # noqa: E501
    modeling as M,
)
from tensorrt_llm._torch.speculative.interface import NONFINITE_REQUEST_FLAGS_KEY

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize("num_contexts", [0, 1])
def test_verified_rows_survive_the_draft_passes(num_contexts, monkeypatch) -> None:
    # Two generation requests of 4 rows, after one 3-token context (the prefill target, which
    # samples the rows at gather_ids) or none (the decode target, which samples every row).
    gens, H = 2, 4
    B, ctx_tokens = num_contexts + gens, 3 * num_contexts
    T = ctx_tokens + gens * (M.MTP_DRAFTS + 1)
    gather = torch.arange(ctx_tokens - 1 if num_contexts else 0, T, dtype=torch.int32)
    S = gather.shape[0]
    target_cls = M.PrefillTarget if num_contexts else M.DecodeTarget
    final_rows = torch.randn(T, H)
    final_rows[gather[-2].long(), 0] = float("nan")  # a verified row of the last request
    head_rows = torch.zeros(S, H)

    def forward(s) -> None:
        head_rows.copy_(final_rows[gather.long()])
        # Each sequence's draft state, the last request's non-finite: row B - 1 lies in the
        # window of the request before it.
        head_rows[:B] = 0.0
        head_rows[B - 1] = float("nan")

    target = object.__new__(target_cls)
    s = SimpleNamespace(B=B, nd=gens, kda_slots=0, graph=False)
    target.spec_in = lambda *args: (s, S, gather if num_contexts else None)
    pools = SimpleNamespace(dummy=torch.zeros(1), prev_accepted=torch.zeros(1), prev_stride=0)
    core = SimpleNamespace(
        _select_target=lambda md: target,
        step=SimpleNamespace(set_tune=lambda on: None, forward=forward),
        _pools_of=lambda mgr: pools,
        final_rows=final_rows,
        head_rows=head_rows,
        **{
            name: torch.zeros(B + 1, M.MTP_DRAFTS + 1, dtype=torch.int32)
            for name in (
                "spec_new",
                "spec_lens",
                "spec_next",
                "out_tokens",
                "out_drafts",
                "out_accepted",
            )
        },
    )
    monkeypatch.setattr(M.native_ops, "spec_accept", lambda *args: None)
    spec_metadata = SimpleNamespace(
        gather_ids=gather,
        batch_indices_cuda=torch.zeros(B, dtype=torch.int32),
        runtime_draft_len=M.MTP_DRAFTS,
        is_ragged_verify=False,
        is_cuda_graph=False,
        is_all_greedy_sample=True,
    )
    shell = SimpleNamespace(
        spec_config=object(),
        _force_accept=0.0,
        _temperature_only=False,
        model=SimpleNamespace(
            spec_step=lambda *args: M.Glm5NextTp4ModelingV2.spec_step(core, *args), mapping=None
        ),
    )
    md = SimpleNamespace(kv_cache_manager=None, num_contexts=num_contexts)

    outputs = M.ModelingV2Glm53FlashNvfp4Sm10xTp4.forward(
        shell, md, input_ids=torch.zeros(T, dtype=torch.int32), spec_metadata=spec_metadata
    )

    assert outputs[NONFINITE_REQUEST_FLAGS_KEY].tolist() == [False] * (B - 1) + [True]
