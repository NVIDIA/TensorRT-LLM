# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FP32 split-K routing on SM103 DEP24, including native FP32 weights, scratch guards, and M144 unwind."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep.ops.moe.split_router import (
    dep24_split_router as op,
)

__extra_import_path__ = ["../../../../..", "../../.."]
from _k31_utils import on_sm  # noqa: E402
from _validating import certifying  # noqa: E402,F401


@on_sm(103, reason="requires SM103")
@pytest.mark.parametrize("cell", op.CELLS, ids=lambda cell: str(cell.spec["rows"]))
@pytest.mark.parametrize("weight_mode", ["bf16_widened", "native_fp32"])
@torch.no_grad()
def test_split_router_logits_and_scratch(cell, weight_mode: str, monkeypatch, certifying):  # noqa: F811
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", True)
    rows, hidden, experts = (cell.spec[k] for k in ("rows", "hidden", "experts"))
    gen = torch.Generator(device="cuda").manual_seed(
        21100 + rows + (0 if weight_mode == "bf16_widened" else 1)
    )

    x = torch.randn((rows, hidden), device="cuda", generator=gen, dtype=torch.bfloat16).float()
    if weight_mode == "bf16_widened":
        weight = torch.randn(
            (experts, hidden), device="cuda", generator=gen, dtype=torch.bfloat16
        ).float()
    else:
        weight = torch.randn((experts, hidden), device="cuda", generator=gen, dtype=torch.float32)
    bias = torch.randn((experts,), device="cuda", generator=gen, dtype=torch.float32) * 0.01

    size = op.scratch_bytes(rows)
    storage = torch.full((size + 256,), 0xA5, dtype=torch.uint8, device="cuda")
    scratch = storage[128:-128]
    certifying(op)

    def check(y):
        expected = op.reference(x, weight, scratch)
        torch.testing.assert_close(y, expected, atol=5e-2, rtol=2e-2)
        scores_got = torch.sigmoid(y) + bias
        scores_ref = torch.sigmoid(expected) + bias
        assert torch.equal(scores_got.topk(16).indices, scores_ref.topk(16).indices)
        assert torch.all(storage[:128] == 0xA5) and torch.all(storage[-128:] == 0xA5)

    check(op(x, weight, scratch))
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        result = op(x, weight, scratch)
    for changed in (-x.roll(3, 1), torch.zeros_like(x)):
        x.copy_(changed)
        scratch.fill_(0x6D)
        g.replay()
        check(result)
    with pytest.raises(AssertionError):
        op.is_valid(x, weight, scratch[:-4])
    with pytest.raises(AssertionError):
        op.is_valid(x[:0], weight, scratch)
    # Reject overlapping scratch that aliases x or weight storage.
    with pytest.raises(AssertionError, match="overlaps"):
        op.is_valid(x, weight, x.view(torch.uint8).flatten())
    with pytest.raises(AssertionError, match="overlaps"):
        op.is_valid(x, weight, weight.view(torch.uint8).flatten())


@pytest.mark.cpu_only
@pytest.mark.parametrize("rows", [144, 180])
@pytest.mark.parametrize("fail_at", [None, "route_tokens", "megamoe"])
def test_m144_m180_three_stream_branch_ordering_and_exception_joins(
    monkeypatch, rows: int, fail_at: str | None
):
    """Verify M144 & M180 3-stream ordering (M180 routes first and releases shared MLP on
    moe_main_event) and exception-safe joins of every started auxiliary stream."""
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep import (
        modeling as dep_mod,
    )

    events: list[str] = []

    class _FakeEvent:
        def __init__(self, name: str):
            self._name = name

        def record(self, stream=None):
            events.append(f"rec:{self._name}")

        def wait(self, stream=None):
            events.append(f"wait:{self._name}")

    class _FakeTensor:
        def __init__(self, shape, dtype):
            self.shape = shape
            self.ndim = len(shape)
            self.dtype = dtype
            self.is_cuda = True

        def is_contiguous(self):
            return True

        def record_stream(self, s):
            pass

    monkeypatch.setattr(dep_mod, "do_multi_stream", lambda: True)
    monkeypatch.setattr(dep_mod, "flashinfer_rmsnorm", lambda y, w, eps: y)
    monkeypatch.setattr(torch.cuda, "stream", lambda s: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev=None: object())

    moe = object.__new__(dep_mod.K31Nvfp4MoE)
    moe._early_fp32_router = True
    moe._fused_head = False
    moe._route_stream = object()
    moe.shared_expert_stream = object()
    moe._route_events = (_FakeEvent("fork"), _FakeEvent("latent_ready"))
    moe.moe_main_event = _FakeEvent("moe_main")
    moe.moe_shared_event = _FakeEvent("moe_shared")
    moe.routed_expert_down_proj = SimpleNamespace(weight=_FakeTensor((3584, 7168), torch.bfloat16))
    moe.routed_expert_up_proj = SimpleNamespace(weight=_FakeTensor((7168, 3584), torch.bfloat16))
    moe.gate = SimpleNamespace(weight=_FakeTensor((896, 7168), torch.float32))
    moe.routed_expert_norm = SimpleNamespace(weight=None, variance_epsilon=1e-6)
    moe.shared_experts = SimpleNamespace(low_m_forward=lambda x: events.append("shared") or x)

    def _route_logits(x):
        if fail_at == "route_tokens":
            raise RuntimeError("route_boom")
        return x

    def _experts(x, logits, all_rank_num_tokens=None, **kw):
        if fail_at == "megamoe":
            raise RuntimeError("megamoe_boom")
        return x

    moe._router_logits = _route_logits
    moe._routed_projection = lambda x, proj: x
    moe.routed_experts = type(
        "_E",
        (),
        {
            "decode_staging": staticmethod(lambda r, counts: ("bucket", None)),
            "stage_projection": staticmethod(
                lambda data, plan, *, route: events.append(
                    "stage_route" if route else "stage_quant"
                )
            ),
            "__call__": staticmethod(_experts),
        },
    )()

    x = _FakeTensor((rows, 7168), torch.bfloat16)
    if fail_at is None:
        with torch.no_grad():
            moe.forward(x, return_parts=True)
        assert "rec:latent_ready" in events and "wait:latent_ready" in events
        assert "rec:moe_shared" in events and "wait:moe_shared" in events
        if rows == 180:
            # M180 runs route_tokens first, records moe_main, and shared MLP waits on moe_main.
            assert events.index("stage_route") < events.index("rec:moe_main")
            assert events.index("rec:moe_main") < events.index("wait:moe_main")
            assert events.index("wait:moe_main") < events.index("shared")
    else:
        with torch.no_grad(), pytest.raises(RuntimeError, match="boom"):
            moe.forward(x, return_parts=True)
        if not (rows == 180 and fail_at == "route_tokens"):
            assert "rec:latent_ready" in events and "wait:latent_ready" in events
        if fail_at == "megamoe":
            assert "rec:moe_shared" in events and "wait:moe_shared" in events
