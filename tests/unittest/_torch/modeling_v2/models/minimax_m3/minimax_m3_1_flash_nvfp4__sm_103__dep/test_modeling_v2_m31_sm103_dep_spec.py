# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The sm_103 DEP target's speculation tail: install decisions, the worker wrappers' routing and the host-side
helpers, on stub workers and CPU tensors. CPU only."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget

try:
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__dep import (  # noqa: E501
        limits as dep_limits,
    )
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__dep.spec import (  # noqa: E501
        drafter_mxfp8,
        lmhead_tp,
        prologue,
        tail,
    )
except NoTarget as exc:
    pytest.skip(str(exc), allow_module_level=True)

pytestmark = pytest.mark.cpu_only


def _limits(batch=22, draft=7):
    rows = batch * (1 + draft)
    return dep_limits.DepLimits(
        max_batch_size=batch, max_draft_len=draft, max_num_tokens=rows, moe_max_num_tokens=rows
    )


@pytest.mark.parametrize("batch, rows", [(8, 128), (12, 128), (14, 128), (16, 128), (22, 176)])
def test_lmhead_exchange_rows_follow_the_decode_step(batch, rows):
    limits = _limits(batch)
    assert limits.lmhead_tp_max_rows == rows
    assert lmhead_tp.round_rows(limits.lmhead_tp_max_rows) == rows


def test_exchange_rows_round_up_to_eight():
    assert lmhead_tp.round_rows(1) == 8
    assert lmhead_tp.round_rows(130) == 136


def test_install_declines_a_worker_that_is_not_dspark():
    model = SimpleNamespace(
        spec_worker=object(),
        draft_model=object(),
        model_config=SimpleNamespace(mapping=SimpleNamespace(rank=0, enable_attention_dp=True)),
    )
    out = tail.install(model, _limits())
    assert set(out) == {"tail"} and out["tail"].startswith("not installed")


def test_bind_routes_through_the_instance_and_keeps_the_class():
    class Worker:
        def step(self, x):
            return ("stock", x)

    w = Worker()
    tail._bind(w, "step", lambda orig, x: ("wrapped", orig(x)))
    assert w.step(3) == ("wrapped", ("stock", 3))
    assert Worker().step(3) == ("stock", 3)


def test_hook_reports_taken_and_declined_hooks():
    worker = SimpleNamespace(
        enable_a=lambda fn: True, enable_b=lambda fn: False, enable_c=lambda m, on: None
    )
    assert tail._hook(worker, "enable_a", None) == "on"
    assert tail._hook(worker, "enable_b", None) == "off"
    assert tail._hook(worker, "enable_c", None, True) == "on"
    with pytest.raises(AttributeError):
        tail._hook(worker, "enable_missing", None)


def _tail(force=0.0, draft=7):
    worker = SimpleNamespace(force_num_accepted_tokens=force, max_draft_len=draft)
    t = tail.SpecTail.__new__(tail.SpecTail)
    t.worker = worker
    return t


@pytest.mark.parametrize(
    "force, expected",
    [
        (0.0, (0, 0, 0, 0.0)),
        (2.0, (1, 3, 8, 0.0)),
        (2.5, (2, 3, 8, 0.5)),
        (7.5, (1, 8, 8, 0.0)),
    ],
)
def test_forced_acceptance_matches_the_worker_rule(force, expected):
    spec_metadata = SimpleNamespace(is_cuda_graph=False)
    mode, base_total, max_total, frac = _tail(force)._force_args(spec_metadata, 7)
    assert (mode, base_total, max_total) == expected[:3]
    assert frac == pytest.approx(expected[3])


def test_stub_is_recognized_only_by_its_zero_stride_view():
    base = torch.full((1,), float("nan"))
    stub = base.expand(4, 10)
    assert tail._is_stub(stub, base)
    assert tail._is_stub(stub.reshape(2, 2, 10), base)
    assert not tail._is_stub(torch.zeros(4, 10), base)
    assert not tail._is_stub(stub, None)


def test_sampler_returns_held_tokens_only_for_its_stub():
    t = _tail()
    base = torch.full((1,), float("nan"))
    stub = base.expand(16, 10)
    tokens = torch.arange(16)
    t.target_tokens = (stub, tokens)
    greedy = SimpleNamespace(is_all_greedy_sample=True)
    assert t.sample_tokens(lambda *a: "stock", stub, greedy, 0, 2) is tokens
    assert t.sample_tokens(lambda *a: "stock", torch.zeros(16, 10), greedy, 0, 2) == "stock"
    with pytest.raises(RuntimeError):
        t.sample_tokens(lambda *a: "stock", stub, SimpleNamespace(is_all_greedy_sample=False), 0, 2)


def test_msa_kv_update_declines_host_tensors():
    i32 = torch.zeros(4, dtype=torch.int32)
    assert not prologue.msa_kv_update(
        i32,
        i32,
        i32,
        i32,
        i32,
        torch.zeros((4, 2), dtype=torch.int32),
        128,
        4,
        4,
        i32,
        None,
        i32,
        None,
    )


def test_drafter_mxfp8_declines_without_attention_dp_or_drafter():
    assert drafter_mxfp8.decline_reason(None, True) == "no drafter"
    assert drafter_mxfp8.decline_reason(object(), False) == "needs attention DP"
