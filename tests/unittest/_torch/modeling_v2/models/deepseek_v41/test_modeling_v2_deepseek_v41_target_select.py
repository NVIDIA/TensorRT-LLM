# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Which path a step runs on every target's core (`_select_target`): generation-only steps take the paged decode path,
as the engine's backend serves them (dep / tep8: whatever their requests' row counts, e.g. a draft-less first step after
admission; dep2: uniform steps only); steps with context rows, and steps wider than `_PAGED_MAX_ROWS`, take the general
(prefill) path, except a generation step on the engine's CUDA-graph metadata (its warm-up runs and its capture), which
is paged at any width: the general path asserts it is never captured, so a graph batch of more than `_PAGED_MAX_ROWS`
rows (e.g. `cuda_graph_config.max_batch_size` 1280 with 3 drafts: 5120 rows) failed engine start there."""

import importlib
from types import SimpleNamespace as NS

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="imports the target (CUDA build)"
)
CORE = NS(_decode="decode", _prefill="prefill")
WIDE = "wide"  # `_PAGED_MAX_ROWS + 4` rows


@pytest.mark.parametrize("target", ["dep", "tep8_moe_tp4_ep2", "dep2", "cep2"])
@pytest.mark.parametrize(
    "rows, uniform, md, want",
    [
        (8, True, dict(num_contexts=0), "decode"),
        (7, False, dict(num_contexts=0), "decode"),  # dep2 / cep2: "prefill"
        (8, True, dict(num_contexts=1), "prefill"),
        (WIDE, True, dict(num_contexts=0), "prefill"),
        (WIDE, True, dict(num_contexts=0, is_cuda_graph=False), "prefill"),
        (WIDE, True, dict(num_contexts=0, is_cuda_graph=True), "decode"),
    ],
    ids=["uniform-gen", "mixed-gen", "context", "wide", "wide-eager", "wide-cuda-graph"],
)
def test_select_target(target, rows, uniform, md, want):
    mod = importlib.import_module(
        f"tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_nvfp4__sm_103__{target}.modeling"
    )
    if target in ("dep2", "cep2") and not uniform:
        want = "prefill"  # dep2 / cep2 decode path takes uniform steps only
    n = mod._PAGED_MAX_ROWS + 4 if rows == WIDE else rows
    assert mod.ModelingV2Core._select_target(CORE, NS(n=n, uniform=uniform), NS(**md)) == want
