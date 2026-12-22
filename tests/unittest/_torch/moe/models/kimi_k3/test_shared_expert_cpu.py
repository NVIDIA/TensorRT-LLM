# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check Kimi K3 shared expert scheduling on the host."""

from collections.abc import Iterator
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from torch import nn


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "defer,multi_stream,is_compiling,has_aux_stream",
    [
        (False, True, False, True),
        (True, True, False, True),
        (True, False, False, True),
    ],
    ids=["ordinary_shared", "parallel", "serial"],
)
def test_kimi_k3_shared_allreduce_ordering(
    monkeypatch: pytest.MonkeyPatch,
    defer: bool,
    multi_stream: bool,
    is_compiling: bool,
    has_aux_stream: bool,
) -> None:
    """Check shared-allreduce dependencies and result propagation without CUDA work."""
    from tensorrt_llm._torch.autotuner import AutoTuner
    from tensorrt_llm._torch.distributed import AllReduceParams
    from tensorrt_llm._torch.models import modeling_kimi_linear
    from tensorrt_llm._torch.modules.multi_stream_utils import with_multi_stream

    calls = []
    current_stream = "main"
    aux_stream = object() if has_aux_stream else None
    parallel = multi_stream and has_aux_stream and not is_compiling
    overlap = defer and parallel

    class _Event:
        def __init__(self, name: str, enabled: bool) -> None:
            self.name = name
            self.enabled = enabled
            self.recorded = False

        def record(self) -> None:
            assert self.enabled
            assert not self.recorded
            self.recorded = True
            calls.append((f"{self.name}_record", current_stream))

        def wait(self) -> None:
            assert self.enabled
            assert self.recorded
            self.recorded = False
            calls.append((f"{self.name}_wait", current_stream))

    @contextmanager
    def use_stream(stream: object) -> Iterator[None]:
        nonlocal current_stream
        assert parallel and stream is aux_stream
        previous_stream = current_stream
        current_stream = "aux"
        try:
            yield
        finally:
            current_stream = previous_stream

    class _Projection(nn.Module):
        def __init__(self, name: str) -> None:
            super().__init__()
            self.name = name

        def forward(self, value: torch.Tensor) -> torch.Tensor:
            calls.append((self.name, current_stream))
            return value

    def routed_experts(value: torch.Tensor, logits: torch.Tensor, **kwargs) -> torch.Tensor:
        calls.append(("routed_moe", current_stream))
        return value * 2

    # The forward reads the routed experts' backend for the per-launch SM
    # reserve; the stand-in's backend is the no-reserve MoEImplBase default.
    routed_experts.backend = SimpleNamespace(
        reserve_sms_for_concurrent_kernels=lambda num_sms: None
    )
    routed_experts.comm = None

    def shared_allreduce(value: torch.Tensor) -> torch.Tensor:
        calls.append(("shared_allreduce", current_stream))
        return value + 5

    class _Shared(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.down_proj = SimpleNamespace(all_reduce=shared_allreduce)

        def forward(
            self, value: torch.Tensor, final_all_reduce_params: AllReduceParams | None = None
        ) -> torch.Tensor:
            calls.append(("shared_local", current_stream))
            partial = value * 3
            if defer:
                assert final_all_reduce_params.enable_allreduce is False
                return partial
            assert final_all_reduce_params is None
            return self.down_proj.all_reduce(partial)

    runtime = modeling_kimi_linear.KimiK3MoERuntime.__new__(modeling_kimi_linear.KimiK3MoERuntime)
    nn.Module.__init__(runtime)
    runtime.gate = SimpleNamespace(compute_logits=lambda value: value)
    runtime.routed_experts = routed_experts
    runtime.routed_expert_down_proj = _Projection("routed_down")
    runtime.routed_expert_norm = _Projection("routed_norm")
    runtime.routed_expert_up_proj = _Projection("routed_up")
    runtime.shared_experts = _Shared()
    runtime._reduce_routed_output = False
    runtime._defer_shared_allreduce = defer
    # _shared_sms as __init__ builds it here: the stand-in backend reserves none.
    runtime._shared_sms = 0
    runtime.shared_expert_stream = aux_stream
    runtime.moe_main_event = _Event("fork", parallel)
    runtime.moe_shared_event = _Event("shared_done", parallel)
    midpoint_event = _Event("midpoint", overlap) if defer else None
    runtime.moe_routed_event = midpoint_event
    runtime.latent_down_stream = None
    runtime.moe_latent_fork_event = None
    runtime.moe_latent_ready_event = None

    monkeypatch.setattr(torch.cuda, "stream", use_stream)
    # maybe_execute_in_parallel records the aux outputs on the calling stream
    # after the join; keep that query and lookup off the CUDA runtime too.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: current_stream)
    monkeypatch.setattr(torch.cuda, "Event", lambda: pytest.fail("Events must be initialized once"))
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: is_compiling)
    # The serial path still asks the AutoTuner whether a tuning pass owns this
    # forward, and bringing the real singleton up needs a CUDA device the CPU
    # stand-in lacks. Not tuning: the reserve is the zero the no-reserve
    # backend above declares.
    monkeypatch.setattr(AutoTuner, "get", lambda: SimpleNamespace(is_tuning_mode=False))

    shared_stream = "aux" if parallel else "main"

    # Reusing the same owner must record fresh dependencies without replacing events.
    for _ in range(2):
        calls.clear()
        with with_multi_stream(multi_stream):
            output = runtime(torch.ones(2, 4))
        assert runtime.moe_routed_event is midpoint_event
        assert sum(name == "shared_allreduce" for name, _ in calls) == 1
        allreduce = calls.index(("shared_allreduce", shared_stream))
        assert calls.index(("shared_local", shared_stream)) < allreduce
        if overlap:
            # Fence all routed chunks, but leave the norm/up tail free to overlap.
            recorded = calls.index(("midpoint_record", "main"))
            assert calls.index(("routed_moe", "main")) < recorded
            assert recorded < calls.index(("routed_norm", "main"))
            assert recorded < calls.index(("midpoint_wait", "aux")) < allreduce
        if parallel:
            # The final join must cover the shared all-reduce.
            completed = calls.index(("shared_done_record", "aux"))
            assert allreduce < completed < calls.index(("shared_done_wait", "main"))
        elif defer:
            assert calls.index(("routed_moe", "main")) < allreduce
        torch.testing.assert_close(output, torch.full((2, 4), 10.0))


@pytest.mark.cpu_only
@pytest.mark.parametrize("multi_stream", [True, False], ids=["forked", "serial"])
def test_kimi_k3_latent_down_projection_overlaps_routing(
    monkeypatch: pytest.MonkeyPatch, multi_stream: bool
) -> None:
    """The latent down-projection forks onto the CuteDSL quantization stream
    before the router GEMM, and the MoE receives the event to join."""
    from tensorrt_llm._torch.autotuner import AutoTuner
    from tensorrt_llm._torch.models import modeling_kimi_linear
    from tensorrt_llm._torch.modules.multi_stream_utils import with_multi_stream

    calls = []
    current_stream = "main"
    latent_stream = object()

    class _Event:
        def __init__(self, name: str) -> None:
            self.name = name

        def record(self) -> None:
            calls.append((f"{self.name}_record", current_stream))

        def wait(self) -> None:
            calls.append((f"{self.name}_wait", current_stream))

    @contextmanager
    def use_stream(stream: object) -> Iterator[None]:
        nonlocal current_stream
        assert stream is latent_stream
        previous_stream = current_stream
        current_stream = "latent"
        try:
            yield
        finally:
            current_stream = previous_stream

    class _Projection(nn.Module):
        def __init__(self, name: str) -> None:
            super().__init__()
            self.name = name

        def forward(self, value: torch.Tensor) -> torch.Tensor:
            calls.append((self.name, current_stream))
            return value + 1

    received = {}

    class _RoutedExperts:
        """BF16-input routed experts (no NVFP4 input contract)."""

        # The forward reads the routed experts' backend for the per-launch SM
        # reserve; the stand-in's backend is the no-reserve MoEImplBase default.
        backend = SimpleNamespace(reserve_sms_for_concurrent_kernels=lambda num_sms: None)
        comm = None

        def __call__(self, value: torch.Tensor, logits: torch.Tensor, **kwargs) -> torch.Tensor:
            calls.append(("routed_moe", current_stream))
            received.update(kwargs)
            return value

        def nvfp4_input_scale(self, num_tokens: int) -> None:
            return None

    class _Shared:
        """Shared stand-in: zero output, with the plain down-projection the
        runtime inspects for the SM-limit pairing.

        An empty SimpleNamespace down-projection carries none of the traits
        that route the shared GEMMs past torch's cuBLAS (FP8 weight-read swap,
        CuTe DSL GEMM)."""

        down_proj = SimpleNamespace()

        def __call__(self, value, final_all_reduce_params=None):
            return value * 0

    def compute_logits(value: torch.Tensor) -> torch.Tensor:
        calls.append(("router_gemm", current_stream))
        return value

    runtime = modeling_kimi_linear.KimiK3MoERuntime.__new__(modeling_kimi_linear.KimiK3MoERuntime)
    nn.Module.__init__(runtime)
    runtime.gate = SimpleNamespace(compute_logits=compute_logits)
    runtime.routed_experts = _RoutedExperts()
    runtime.routed_expert_down_proj = _Projection("routed_down")
    runtime.routed_expert_norm = _Projection("routed_norm")
    runtime.routed_expert_up_proj = _Projection("routed_up")
    runtime.shared_experts = _Shared()
    runtime._reduce_routed_output = False
    runtime._defer_shared_allreduce = False
    runtime.shared_expert_stream = None
    runtime._shared_gemms_can_lead = False
    # _shared_sms as __init__ builds it here: the stand-in backend reserves none.
    runtime._shared_sms = 0
    runtime.moe_main_event = _Event("fork")
    runtime.moe_shared_event = _Event("shared_done")
    runtime.moe_routed_event = None
    runtime.latent_down_stream = latent_stream
    runtime.moe_latent_fork_event = _Event("latent_fork")
    runtime.moe_latent_ready_event = _Event("latent_ready")

    monkeypatch.setattr(torch.cuda, "stream", use_stream)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)
    # The serial path still asks the AutoTuner whether a tuning pass owns this
    # forward, and bringing the real singleton up needs a CUDA device the CPU
    # stand-in lacks. Not tuning: the reserve is the zero the no-reserve
    # backend above declares.
    monkeypatch.setattr(AutoTuner, "get", lambda: SimpleNamespace(is_tuning_mode=False))

    with with_multi_stream(multi_stream):
        output = runtime(torch.zeros(2, 4))

    # down (+1), norm (+1), up (+1); the shared branch contributes zero.
    torch.testing.assert_close(output, torch.full((2, 4), 3.0))
    if multi_stream:
        assert calls.index(("latent_fork_record", "main")) < calls.index(
            ("latent_fork_wait", "latent")
        )
        assert calls.index(("latent_fork_wait", "latent")) < calls.index(("routed_down", "latent"))
        assert calls.index(("routed_down", "latent")) < calls.index(
            ("latent_ready_record", "latent")
        )
        # The router GEMM is issued on main after the fork, not after the join.
        assert calls.index(("latent_fork_record", "main")) < calls.index(("router_gemm", "main"))
        assert received["input_ready_event"] is runtime.moe_latent_ready_event
    else:
        assert ("routed_down", "main") in calls
        assert "input_ready_event" not in received


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "num_tokens,all_rank_num_tokens,cap,has_comm,multi_stream,expected",
    [
        (2, None, 32, True, True, True),
        (0, None, 32, True, True, True),
        (33, None, 32, True, True, False),
        (0, None, 0, True, True, False),
        (2, None, 32, False, True, False),
        (2, None, 32, True, False, False),
        (2, [2, 32], 32, True, True, True),
        (2, [2, 33], 32, True, True, False),
    ],
    ids=[
        "small_batch",
        "empty_rank",
        "above_token_cap",
        "cap_zero",
        "fused_comm",
        "serial",
        "peers_within_cap",
        "peer_above_cap",
    ],
)
def test_kimi_k3_shared_expert_waits_for_routed_dispatch(
    monkeypatch: pytest.MonkeyPatch,
    num_tokens: int,
    all_rank_num_tokens: list[int] | None,
    cap: int,
    has_comm: bool,
    multi_stream: bool,
    expected: bool,
) -> None:
    """At small batches with an external comm strategy, the routed MoE
    receives ``dispatch_start_event`` and the shared expert waits on it on the
    aux stream after the routed branch recorded it; otherwise neither side
    touches the event."""
    from tensorrt_llm._torch.autotuner import AutoTuner
    from tensorrt_llm._torch.models import modeling_kimi_linear
    from tensorrt_llm._torch.modules.multi_stream_utils import with_multi_stream

    monkeypatch.setattr(modeling_kimi_linear, "_SHARED_EXPERT_AT_DISPATCH_MAX_TOKENS", cap)

    calls = []
    current_stream = "main"
    aux_stream = object()

    class _Event:
        def __init__(self, name: str) -> None:
            self.name = name

        def record(self) -> None:
            calls.append((f"{self.name}_record", current_stream))

        def wait(self) -> None:
            calls.append((f"{self.name}_wait", current_stream))

    @contextmanager
    def use_stream(stream: object) -> Iterator[None]:
        nonlocal current_stream
        assert stream is aux_stream
        previous_stream = current_stream
        current_stream = "aux"
        try:
            yield
        finally:
            current_stream = previous_stream

    class _Projection(nn.Module):
        def __init__(self, name: str) -> None:
            super().__init__()
            self.name = name

        def forward(self, value: torch.Tensor) -> torch.Tensor:
            calls.append((self.name, current_stream))
            return value + 1

    def routed_experts(value: torch.Tensor, logits: torch.Tensor, **kwargs) -> torch.Tensor:
        calls.append(("routed_moe", current_stream))
        event = kwargs.get("dispatch_start_event")
        if event is not None:
            # ExternalCommMoEScheduler records it right before comm.dispatch.
            event.record()
        return value

    routed_experts.backend = SimpleNamespace(
        reserve_sms_for_concurrent_kernels=lambda num_sms: None
    )
    routed_experts.comm = object() if has_comm else None

    class _Shared:
        down_proj = SimpleNamespace()

        def __call__(self, value: torch.Tensor, final_all_reduce_params=None) -> torch.Tensor:
            calls.append(("shared_local", current_stream))
            return value * 0

    runtime = modeling_kimi_linear.KimiK3MoERuntime.__new__(modeling_kimi_linear.KimiK3MoERuntime)
    nn.Module.__init__(runtime)
    runtime.gate = SimpleNamespace(compute_logits=lambda value: value)
    runtime.routed_experts = routed_experts
    runtime.routed_expert_down_proj = _Projection("routed_down")
    runtime.routed_expert_norm = _Projection("routed_norm")
    runtime.routed_expert_up_proj = _Projection("routed_up")
    runtime.shared_experts = _Shared()
    runtime._reduce_routed_output = False
    runtime._defer_shared_allreduce = False
    runtime._shared_sms = 0
    runtime.shared_expert_stream = aux_stream
    runtime.moe_main_event = _Event("fork")
    runtime.moe_shared_event = _Event("shared_done")
    runtime.moe_routed_event = None
    runtime.moe_dispatch_start_event = _Event("dispatch_start")
    runtime.latent_down_stream = None
    runtime.moe_latent_fork_event = None
    runtime.moe_latent_ready_event = None

    monkeypatch.setattr(torch.cuda, "stream", use_stream)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: current_stream)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)
    monkeypatch.setattr(AutoTuner, "get", lambda: SimpleNamespace(is_tuning_mode=False))

    with with_multi_stream(multi_stream):
        output = runtime(torch.zeros(num_tokens, 4), all_rank_num_tokens=all_rank_num_tokens)

    # down (+1), norm (+1), up (+1); the shared branch contributes zero.
    torch.testing.assert_close(output, torch.full((num_tokens, 4), 3.0))
    if expected:
        assert (
            calls.index(("dispatch_start_record", "main"))
            < calls.index(("dispatch_start_wait", "aux"))
            < calls.index(("shared_local", "aux"))
        )
    else:
        assert not any(name.startswith("dispatch_start") for name, _ in calls)


@pytest.mark.cpu_only
def test_kimi_k3_shared_expert_at_dispatch_max_tokens_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """``KIMI_K3_SHARED_EXPERT_AT_DISPATCH_MAX_TOKENS``: a non-negative integer, default 32, ``0``
    disabling the hold; anything else fails loudly."""
    from tensorrt_llm._torch.models import modeling_kimi_linear as mkl

    env = mkl.KIMI_K3_SHARED_EXPERT_AT_DISPATCH_MAX_TOKENS_ENV
    monkeypatch.delenv(env, raising=False)
    assert mkl._read_shared_expert_at_dispatch_max_tokens() == 32
    for raw, value in (("0", 0), ("16", 16)):
        monkeypatch.setenv(env, raw)
        assert mkl._read_shared_expert_at_dispatch_max_tokens() == value
    for bad in ("-1", "32tok", "1.5"):
        monkeypatch.setenv(env, bad)
        with pytest.raises(ValueError, match=env):
            mkl._read_shared_expert_at_dispatch_max_tokens()
