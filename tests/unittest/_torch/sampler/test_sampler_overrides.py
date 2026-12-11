# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The FlashInfer sampler ops' model-installed overrides: off by default, taken when installed, declined per call."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.pyexecutor.sampler.ops import flashinfer as fi_ops
from tensorrt_llm._torch.pyexecutor.sampler.ops import m31_fused_probs

pytestmark = pytest.mark.cpu_only


class _StockFlashInfer:
    """Records the stock calls; softmax and renorm return tagged tensors."""

    def __init__(self):
        self.calls = []
        self.sampling = SimpleNamespace(
            softmax=self._softmax,
            top_p_renorm_probs=self._renorm,
            top_k_mask_logits=lambda logits, top_k: logits,
        )

    def _softmax(self, logits, temperature, enable_pdl=None):
        self.calls.append(("softmax",))
        return torch.full_like(logits, 1.0)

    def _renorm(self, probs, top_p, **kwargs):
        self.calls.append(("renorm", kwargs))
        return torch.full_like(probs, 2.0)


@pytest.fixture
def stock(monkeypatch):
    fake = _StockFlashInfer()
    monkeypatch.setattr(fi_ops, "flashinfer", fake)
    monkeypatch.setattr(fi_ops, "get_env_enable_pdl", lambda: False)
    yield fake
    fi_ops.set_softmax_override(None)
    fi_ops.set_top_p_renorm_override(None)
    fi_ops.set_top_p_renorm_deterministic(False)


def _inputs(rows=2, vocab=8):
    return torch.zeros(rows, vocab), torch.ones(rows), torch.full((rows,), 0.9)


def test_defaults_run_the_stock_calls(stock):
    logits, temps, top_p = _inputs()
    out = fi_ops.compute_probs_from_logits_op(logits, temps, None, top_p)
    assert torch.equal(out, torch.full_like(logits, 2.0))
    assert stock.calls == [("softmax",), ("renorm", {})]
    assert fi_ops.installed_softmax_override() is None
    assert fi_ops.installed_top_p_renorm_override() is None
    assert not m31_fused_probs.armed()


def test_deterministic_renorm_is_opt_in(stock):
    _, _, top_p = _inputs()
    probs = torch.zeros(2, 8)
    fi_ops.top_p_renorm_probs_op(probs, top_p)
    fi_ops.set_top_p_renorm_deterministic(True)
    fi_ops.top_p_renorm_probs_op(probs, top_p)
    assert stock.calls == [("renorm", {}), ("renorm", {"is_deterministic": True})]


def test_overrides_take_or_decline(stock):
    logits, temps, top_p = _inputs()
    take = {"softmax": True, "renorm": True}

    def softmax(x, t):
        return torch.full_like(x, 3.0) if take["softmax"] else None

    def renorm(p, tp):
        return p + 1.0 if take["renorm"] else None

    fi_ops.set_softmax_override(softmax)
    fi_ops.set_top_p_renorm_override(renorm)
    assert torch.equal(fi_ops.softmax_op(logits, temps), torch.full_like(logits, 3.0))
    out = fi_ops.compute_probs_from_logits_op(logits, temps, None, top_p)
    assert torch.equal(out, torch.full_like(logits, 4.0))
    assert stock.calls == []

    take["softmax"] = False
    take["renorm"] = False
    out = fi_ops.compute_probs_from_logits_op(logits, temps, None, top_p)
    assert torch.equal(out, torch.full_like(logits, 2.0))
    assert stock.calls == [("softmax",), ("renorm", {})]


def test_fused_probs_needs_prebuild(stock):
    logits, temps, top_p = _inputs()

    def softmax(x, t):
        return torch.full_like(x, 3.0)

    softmax.m31_flashinfer_exact = True

    def renorm(p, tp):
        return p + 1.0

    renorm.m31_keep_all_takes = lambda rows, tp, device: True
    fi_ops.set_softmax_override(softmax)
    fi_ops.set_top_p_renorm_override(renorm)
    assert m31_fused_probs.compute_probs(logits, temps, top_p, False) is None
    out = fi_ops.compute_probs_from_logits_op(logits, temps, None, top_p)
    assert torch.equal(out, torch.full_like(logits, 4.0))
