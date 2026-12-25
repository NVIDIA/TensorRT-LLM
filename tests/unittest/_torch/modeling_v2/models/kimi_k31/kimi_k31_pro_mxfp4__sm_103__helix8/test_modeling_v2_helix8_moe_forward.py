# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The helix8 target's unfused MoE forward (``K31MoE.forward`` for the rows the front and the fused tail do not
serve), built without its constructor on stand-in modules: where the shared expert's all-reduce is issued.

The shared expert's GEMMs run on the auxiliary stream beside the routed experts and leave this rank's partial; its
all-reduce is issued after the routed all-reduce, beside the up projection, and the final join covers it. Issued on
the auxiliary stream beside the routed experts instead, the collective races the first expert GEMM for the SMs and
the ranks enter it at different times.
"""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE

# Stand-in modules on CPU tensors: no GPU runs it.
pytestmark = pytest.mark.cpu_only

if not IS_CUTLASS_DSL_AVAILABLE:
    pytest.skip("the helix8 target imports the CuTe DSL kernels", allow_module_level=True)

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_mxfp4__sm_103__helix8 import (  # noqa: E402, E501
    modeling,
)
from tensorrt_llm._torch.modules.multi_stream_utils import with_multi_stream  # noqa: E402


def _order(calls, *names):
    """The positions of ``names`` in ``calls`` (each present once), asserted increasing."""
    positions = []
    for name in names:
        assert calls.count(name) == 1, (name, calls)
        positions.append(calls.index(name))
    assert positions == sorted(positions), (names, calls)


@pytest.mark.parametrize("multi_stream", [True, False], ids=["forked", "serial"])
@pytest.mark.parametrize("shared_reduces", [True, False], ids=["sharded", "replicated"])
def test_unfused_forward_reduces_the_shared_expert_after_the_routed_latent(
    monkeypatch: pytest.MonkeyPatch, multi_stream: bool, shared_reduces: bool
) -> None:
    calls = []
    current_stream = "main"
    aux_stream = object()
    routed_reduce, shared_reduce = object(), object()

    class _Event:
        def __init__(self, name: str) -> None:
            self.name = name
            self.count = 0

        def record(self) -> None:
            self.count += 1
            calls.append((f"{self.name}{self.count}_record", current_stream))

        def wait(self) -> None:
            calls.append((f"{self.name}{self.count}_wait", current_stream))

    @contextmanager
    def use_stream(stream: object):
        nonlocal current_stream
        assert stream is aux_stream
        previous_stream, current_stream = current_stream, "aux"
        try:
            yield
        finally:
            current_stream = previous_stream

    class _Projection(nn.Module):
        """Not an ``nn.Linear``: ``_routed_projection`` calls it as it is."""

        def __init__(self, name: str) -> None:
            super().__init__()
            self.name = name

        def forward(self, value: torch.Tensor) -> torch.Tensor:
            calls.append((self.name, current_stream))
            return value + 1

    class _RoutedExperts:
        all_reduce = routed_reduce

        def __call__(self, value: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
            calls.append(("routed_experts", current_stream))
            return value * 2

    class _SharedDown:
        all_reduce = shared_reduce if shared_reduces else None

        def __call__(self, value: torch.Tensor, *, reduce: bool = True) -> torch.Tensor:
            assert reduce is False, "the forward reduces the shared partial itself"
            calls.append(("shared_down", current_stream))
            return value * 3

    class _Shared:
        down_proj = _SharedDown()

        def low_m_gate_up_act(self, value: torch.Tensor) -> torch.Tensor:
            calls.append(("shared_gate_up", current_stream))
            return value

        def low_m_forward(self, value: torch.Tensor, *, reduce: bool = True) -> torch.Tensor:
            assert not shared_reduces and reduce is True
            calls.append(("shared_whole", current_stream))
            return value * 3

    def fake_allreduce(value, all_reduce, fusion_op, norm_weight, eps):
        if all_reduce is routed_reduce:
            assert fusion_op == modeling.FUSION_RMS_NORM and norm_weight is norm.weight
            calls.append(("routed_allreduce", current_stream))
            return value + 10
        assert all_reduce is shared_reduce and fusion_op == modeling.FUSION_NONE
        assert norm_weight is None and eps is None
        calls.append(("shared_allreduce", current_stream))
        return value + 5

    norm = SimpleNamespace(weight=torch.ones(4), variance_epsilon=1e-6)
    moe = modeling.K31MoE.__new__(modeling.K31MoE)
    nn.Module.__init__(moe)
    moe._front_w = None
    moe._head_only = False
    moe.gate = SimpleNamespace(compute_logits=lambda value: value)
    moe.routed_experts = _RoutedExperts()
    moe.routed_expert_down_proj = _Projection("routed_down")
    moe.routed_expert_up_proj = _Projection("routed_up")
    moe.routed_expert_norm = norm
    moe.shared_experts = _Shared()
    moe.shared_expert_stream = aux_stream
    moe.moe_main_event = _Event("fork")
    moe.moe_shared_event = _Event("join")

    monkeypatch.setattr(modeling, "allreduce_module", fake_allreduce)
    monkeypatch.setattr(torch.cuda, "stream", use_stream)
    # maybe_execute_in_parallel records the auxiliary outputs on the calling stream after the join: keep that
    # query and lookup off the CUDA runtime.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: current_stream)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)

    # The same module twice: a second forward records fresh dependencies on the same events.
    for _ in range(2):
        calls.clear()
        moe.moe_main_event.count = moe.moe_shared_event.count = 0
        with with_multi_stream(multi_stream):
            routed_out, shared_out = moe(torch.ones(2, 4))

        # routed: down (+1), experts (x2), all-reduce (+10), up (+1); shared: x3, then all-reduce (+5) where it reduces
        torch.testing.assert_close(routed_out, torch.full((2, 4), 15.0))
        torch.testing.assert_close(shared_out, torch.full((2, 4), 8.0 if shared_reduces else 3.0))
        side = "aux" if multi_stream else "main"
        _order(
            calls, ("routed_experts", "main"), ("routed_allreduce", "main"), ("routed_up", "main")
        )
        if not shared_reduces:
            assert ("shared_whole", side) in calls
            assert not any(name == "shared_allreduce" for name, _ in calls)
            continue
        # The shared GEMMs leave a partial: no collective beside the routed experts.
        _order(calls, ("shared_gate_up", side), ("shared_down", side), ("routed_allreduce", "main"))
        _order(calls, ("routed_allreduce", "main"), ("shared_allreduce", side))
        if multi_stream:
            # The shared GEMMs join before the routed all-reduce; the shared all-reduce forks after it and the
            # final join covers it.
            _order(
                calls,
                ("fork1_record", "main"),
                ("routed_experts", "main"),
                ("fork1_wait", "aux"),
                ("shared_down", "aux"),
                ("join1_record", "aux"),
                ("join1_wait", "main"),
                ("routed_allreduce", "main"),
                ("fork2_record", "main"),
                ("routed_up", "main"),
                ("fork2_wait", "aux"),
                ("shared_allreduce", "aux"),
                ("join2_record", "aux"),
                ("join2_wait", "main"),
            )


class _StopAfterLoad(Exception):
    """Raised by the stand-in loader: the test reads what the drafter's config call received."""


@pytest.mark.parametrize(
    "opt_in, expected", [(None, False), (False, False), (True, True)], ids=["unset", "off", "on"]
)
def test_drafter_config_loads_with_the_operators_trust_setting(
    monkeypatch: pytest.MonkeyPatch, opt_in, expected: bool
) -> None:
    """The drafter's checkpoint config is loaded with ``trust_remote_code`` from the setting routing stored on the
    spec config (off unless the operator opted in), never a fixed value."""
    seen = {}

    def from_pretrained(path, **kwargs):
        seen["path"] = path
        seen.update(kwargs)
        raise _StopAfterLoad

    monkeypatch.setattr(modeling.ModelConfig, "from_pretrained", staticmethod(from_pretrained))
    model_config = SimpleNamespace(
        attn_backend="TRTLLM",
        moe_backend="CUTEDSL",
        mapping=SimpleNamespace(mapping_for_full_rows=lambda: "full-rows-mapping"),
        max_num_tokens=8192,
        moe_max_num_tokens=8192,
        max_seq_len=4096,
    )
    spec_config = SimpleNamespace(speculative_model="/drafter", moe_backend=None)
    if opt_in is not None:
        spec_config._k31_trust_remote_code = opt_in
    with pytest.raises(_StopAfterLoad):
        modeling.dflash2_draft_config(model_config, spec_config)
    assert seen["path"] == "/drafter"
    assert seen["trust_remote_code"] is expected


class _FrontReached(Exception):
    """Raised by the stand-in front kernels: the call went into the front."""


def _front_moe(monkeypatch: pytest.MonkeyPatch, budget: int) -> "modeling.K31MoE":
    """A ``K31MoE`` built without its constructor whose front-served call for 6 rows reaches a front kernel unless
    the MoE token budget (``moe_max_num_tokens``) stops it."""
    moe = modeling.K31MoE.__new__(modeling.K31MoE)
    nn.Module.__init__(moe)
    moe._front_fold = object()
    moe._front_shared_cols = 0
    moe._front_tp = 8
    moe._front_caps = ()
    moe._front_w = object()
    moe._front_ws = object()
    moe.gate = SimpleNamespace(e_score_correction_bias=None, routed_scaling_factor=1.0)
    moe.routed_experts = SimpleNamespace(
        expert_size_per_partition=896, moe_max_num_tokens=budget, slot_start=0
    )
    moe.shared_expert_stream = None
    moe._tail_for = lambda m: SimpleNamespace(pushes_shared_early=lambda rows: False)
    moe._critical_path_stream = lambda m: None

    def _reached(*args, **kwargs):
        raise _FrontReached

    monkeypatch.setattr(torch.cuda, "current_stream", lambda: None)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(modeling._k31_front, "runner_sort_fits", lambda *args: True)
    monkeypatch.setattr(modeling._k31_front, "moe_front_runner_sort", _reached)
    monkeypatch.setattr(modeling._k31_front, "moe_front", _reached)
    return moe


def test_front_call_over_the_moe_token_budget_goes_to_the_unfused_forward(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Six rows against a budget of four: the routed experts would split the front's routing into chunks, so the
    front-served call returns None before it launches a front kernel and the unfused forward chunks these rows."""
    moe = _front_moe(monkeypatch, budget=4)
    assert moe._front_forward(torch.ones(6, 8, dtype=torch.bfloat16)) is None


def test_front_call_at_the_moe_token_budget_reaches_the_front(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    moe = _front_moe(monkeypatch, budget=6)
    with pytest.raises(_FrontReached):
        moe._front_forward(torch.ones(6, 8, dtype=torch.bfloat16))
