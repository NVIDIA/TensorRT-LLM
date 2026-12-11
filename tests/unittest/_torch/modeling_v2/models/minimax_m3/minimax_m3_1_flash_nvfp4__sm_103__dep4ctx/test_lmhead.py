# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The dep4ctx target's LM head for at most 128 rows (ops/lmhead.py).

CPU: the launch table and the eligibility predicate. GPU (sm_100 / sm_103): the first call per row count returns the
stock result and records the check; later calls return the fused logits, equal to `lm_head(x).float()` bit for bit.
"""

import importlib.util
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

import tensorrt_llm


def _load_op(name: str):
    """The dep4ctx target's `ops/<name>.py`, by file path: the op modules import nothing from the target package, so
    the test needs neither the package nor its native library."""
    key = f"_dep4ctx_test_ops_{name}"
    module = sys.modules.get(key)
    if module is None:
        path = (
            Path(tensorrt_llm.__file__).resolve().parent
            / "_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__dep4ctx/ops"
            / f"{name}.py"
        )
        spec = importlib.util.spec_from_file_location(key, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[key] = module
        spec.loader.exec_module(module)
    return module


HIDDEN = 512
VOCAB = 1000


class _Head(nn.Module):
    """A replicated, unquantized bf16 LM head with the attributes the predicate reads."""

    def __init__(self, device="cpu"):
        super().__init__()
        self.weight = nn.Parameter(
            (torch.randn((VOCAB, HIDDEN), device=device) * 0.02).to(torch.bfloat16),
            requires_grad=False,
        )
        self.bias = None
        self.has_any_quant = False
        self.padding_size = 0
        self.tp_size = 1

    def forward(self, x):
        return torch.nn.functional.linear(x, self.weight)


@pytest.mark.cpu_only
def test_launch_table():
    lm = _load_op("lmhead")
    assert lm._MAX_ROWS == 128
    assert lm._cfg(1) == (64, 128, 4, 4)
    assert lm._cfg(16) == (64, 128, 4, 4)
    assert lm._cfg(64) == (128, 128, 4, 4)
    assert lm._cfg(128) == (256, 64, 4, 8)


@pytest.mark.cpu_only
def test_declines_ineligible_heads():
    lm = _load_op("lmhead")
    head = _Head()
    too_many = torch.empty((129, HIDDEN), dtype=torch.bfloat16)
    assert not lm._eligible(too_many, head)
    head.tp_size = 4
    assert not lm._eligible(torch.empty((8, HIDDEN), dtype=torch.bfloat16), head)
    head.tp_size = 1
    head.has_any_quant = True
    assert not lm._eligible(torch.empty((8, HIDDEN), dtype=torch.bfloat16), head)
    head.has_any_quant = False
    assert not lm._eligible(torch.empty((8, HIDDEN), dtype=torch.float32), head)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)),
    reason="sm_100 / sm_103 only",
)
@pytest.mark.parametrize("rows", [1, 33, 128])
def test_bitwise_after_first_call(rows):
    lm = _load_op("lmhead")
    torch.manual_seed(rows)
    head = _Head("cuda")
    x = torch.randn((rows, HIDDEN), device="cuda").to(torch.bfloat16)
    ref = head(x).float()
    first = lm.logits(x, head)
    assert torch.equal(first.view(torch.int32), ref.view(torch.int32))
    assert lm._verified[(rows, (VOCAB, HIDDEN))]
    fused = lm.logits(x, head)
    assert fused is not None
    assert torch.equal(fused.view(torch.int32), ref.view(torch.int32))
