# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU checks of the post-load option builder of qwen3_5_27b_fp8__sm_120__tp4."""

import json
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_5_27b_fp8__sm_120__tp4.options import (
    Sm120Tp4Options,
)
from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_5_27b_fp8__sm_120__tp4.runtime_options import (  # noqa: E501
    build_runtime,
)

pytestmark = pytest.mark.cpu_only


def _build(options, **over):
    args = dict(
        mapping=SimpleNamespace(tp_rank=0, tp_size=4, pp_size=1, cp_size=1, world_size=4),
        hidden_size=5120,
        vocab_size=248320,
        device=torch.device("cpu"),
        lm_head_weight=None,
        speculative=False,
        broadcast=lambda o: o,
        barrier=lambda: None,
        all_gather=None,
    )
    args.update(over)
    return build_runtime(options, **args)


def test_all_off_builds_nothing():
    rt = _build(Sm120Tp4Options())
    assert rt.ba_workspace is None and rt.host_allreduce is None and rt.draft_head is None


def test_draft_vocab_needs_speculation(tmp_path):
    f = tmp_path / "v.json"
    f.write_text(json.dumps([1, 2, 3]))
    with pytest.raises(ValueError, match="speculative"):
        _build(Sm120Tp4Options(draft_vocab_file=str(f)))


def test_host_allreduce_refused_off_sm120():
    # No SM120 device here (or a mapping that does not match): the op must raise, not fall back.
    with pytest.raises(RuntimeError, match="unavailable"):
        _build(
            Sm120Tp4Options(host_allreduce=True),
            mapping=SimpleNamespace(tp_rank=0, tp_size=2, pp_size=1, cp_size=1, world_size=2),
        )
