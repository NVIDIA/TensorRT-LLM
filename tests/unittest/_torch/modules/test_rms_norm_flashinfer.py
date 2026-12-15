# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""RMSNorm's FlashInfer path: the trtllm::flashinfer_*rmsnorm ops and their eager bypass."""

import collections

import pytest
import torch

from tensorrt_llm._torch.flashinfer_utils import IS_FLASHINFER_AVAILABLE, get_env_enable_pdl
from tensorrt_llm._torch.modules.rms_norm import RMSNorm

pytestmark = pytest.mark.skipif(not IS_FLASHINFER_AVAILABLE, reason="FlashInfer is not available")

HANDLES = (
    "flashinfer_rmsnorm",
    "flashinfer_fused_add_rmsnorm",
    "flashinfer_gemma_rmsnorm",
    "flashinfer_gemma_fused_add_rmsnorm",
)


def _fi_ops():
    from tensorrt_llm._torch.custom_ops import flashinfer_custom_ops

    return flashinfer_custom_ops


def _handle_name(use_gemma, residual):
    return f"flashinfer_{'gemma_' if use_gemma else ''}{'fused_add_' if residual else ''}rmsnorm"


@pytest.fixture
def dispatched(monkeypatch):
    """Count the calls the op handles make to the C++ dispatcher."""
    calls = collections.Counter()
    for name in HANDLES:
        handle = getattr(_fi_ops(), name)
        overload = handle._op

        def spy(*args, _name=name, _overload=overload, **kwargs):
            calls[_name] += 1
            return _overload(*args, **kwargs)

        monkeypatch.setattr(handle, "_op", spy)
    return calls


def _spy(monkeypatch, module, name, calls):
    fn = getattr(module, name)

    def spy(*args, **kwargs):
        calls[name] += 1
        calls[f"{name}.enable_pdl"] = kwargs.get("enable_pdl")
        return fn(*args, **kwargs)

    monkeypatch.setattr(module, name, spy)


@pytest.fixture
def flashinfer_calls(monkeypatch):
    """Count the FlashInfer functions the op bodies call, with routing resolved afresh."""
    fi_ops = _fi_ops()
    calls = collections.Counter()
    for name in (
        "rmsnorm",
        "fused_add_rmsnorm",
        "gemma_rmsnorm",
        "gemma_fused_add_rmsnorm",
        "_rmsnorm_cute",
        "_fused_add_rmsnorm_cute",
    ):
        if getattr(fi_ops, name) is not None:
            _spy(monkeypatch, fi_ops, name, calls)
    monkeypatch.setattr(fi_ops, "_cute_norm_devices", {})
    return calls


def _make_norm(hidden_size, dtype, use_gemma):
    norm = RMSNorm(
        hidden_size=hidden_size, eps=1e-6, dtype=dtype, device="cuda", use_gemma=use_gemma
    )
    torch.manual_seed(0)
    norm.weight.data.copy_(
        torch.randn(hidden_size, device="cuda", dtype=dtype) * 0.2 + (0.0 if use_gemma else 1.0)
    )
    return norm


def _make_input(layout, num_tokens, hidden_size, dtype):
    if layout == "contiguous":
        return torch.randn(num_tokens, hidden_size, device="cuda", dtype=dtype)
    if layout == "column_slice":
        return torch.randn(num_tokens, 2 * hidden_size, device="cuda", dtype=dtype)[:, hidden_size:]
    assert layout == "3d"
    return torch.randn(num_tokens, 4, hidden_size, device="cuda", dtype=dtype)


def _public(use_gemma, residual):
    import flashinfer.norm

    return getattr(
        flashinfer.norm, f"{'gemma_' if use_gemma else ''}{'fused_add_' if residual else ''}rmsnorm"
    )


@torch.inference_mode()
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("use_gemma", [False, True], ids=["rms", "gemma"])
@pytest.mark.parametrize("layout", ["contiguous", "column_slice", "3d"])
@pytest.mark.parametrize("num_tokens", [1, 503])
def test_eager_rmsnorm_matches_flashinfer(dispatched, dtype, use_gemma, layout, num_tokens):
    hidden_size = 128 if layout == "3d" else 2560
    norm = _make_norm(hidden_size, dtype, use_gemma)
    x = _make_input(layout, num_tokens, hidden_size, dtype)

    ref = _public(use_gemma, residual=False)(
        x.clone(), norm.weight, norm.variance_epsilon, enable_pdl=get_env_enable_pdl()
    )
    out = norm(x.clone())
    assert torch.equal(out, ref)
    # The eager call skips the dispatcher; a call through it runs the same body.
    assert not dispatched
    op = getattr(torch.ops.trtllm, _handle_name(use_gemma, residual=False))
    assert torch.equal(op(x.clone(), norm.weight, norm.variance_epsilon), ref)


@torch.inference_mode()
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("use_gemma", [False, True], ids=["rms", "gemma"])
@pytest.mark.parametrize("layout", ["contiguous", "column_slice"])
@pytest.mark.parametrize("num_tokens", [1, 503])
def test_eager_fused_add_rmsnorm_matches_flashinfer(
    dispatched, dtype, use_gemma, layout, num_tokens
):
    hidden_size = 2560
    norm = _make_norm(hidden_size, dtype, use_gemma)
    x = _make_input(layout, num_tokens, hidden_size, dtype)
    residual = _make_input(layout, num_tokens, hidden_size, dtype)

    x_ref, residual_ref = x.clone(), residual.clone()
    _public(use_gemma, residual=True)(
        x_ref, residual_ref, norm.weight, norm.variance_epsilon, enable_pdl=get_env_enable_pdl()
    )
    x_out, residual_out = x.clone(), residual.clone()
    out, new_residual = norm(x_out, residual_out)

    # hidden_states and residual are updated in place.
    assert out is x_out and new_residual is residual_out
    assert torch.equal(x_out, x_ref)
    assert torch.equal(residual_out, residual_ref)
    assert not dispatched

    x_op, residual_op = x.clone(), residual.clone()
    getattr(torch.ops.trtllm, _handle_name(use_gemma, residual=True))(
        x_op, residual_op, norm.weight, norm.variance_epsilon
    )
    assert torch.equal(x_op, x_ref) and torch.equal(residual_op, residual_ref)


@torch.inference_mode()
@pytest.mark.parametrize("use_gemma", [False, True], ids=["rms", "gemma"])
def test_torch_compile_keeps_custom_ops(dispatched, use_gemma):
    hidden_size = 1024
    dtype = torch.bfloat16
    norm = _make_norm(hidden_size, dtype, use_gemma)
    x = torch.randn(16, hidden_size, device="cuda", dtype=dtype)
    residual = torch.randn_like(x)
    graph_targets = []

    def record_graph(gm, example_inputs):
        graph_targets.extend(
            str(node.target) for node in gm.graph.nodes if node.op == "call_function"
        )
        return gm

    @torch.compile(backend=record_graph, fullgraph=True)
    def fn(x, residual):
        y, residual = norm(x, residual)
        return norm(y), residual

    torch._dynamo.reset()
    try:
        out, new_residual = fn(x.clone(), residual.clone())
    finally:
        torch._dynamo.reset()

    prefix = "trtllm.flashinfer_gemma_" if use_gemma else "trtllm.flashinfer_"
    assert f"{prefix}fused_add_rmsnorm.default" in graph_targets
    assert f"{prefix}rmsnorm.default" in graph_targets

    x_ref, residual_ref = x.clone(), residual.clone()
    y_ref, residual_ref = norm(x_ref, residual_ref)
    assert torch.equal(out, norm(y_ref))
    assert torch.equal(new_residual, residual_ref)


def _public_uses_launcher(use_gemma, residual, x, weight):
    """Whether FlashInfer's public function calls its CuTe DSL launcher for ``x``."""
    import flashinfer.norm

    launcher = "fused_add_rmsnorm_cute" if residual else "rmsnorm_cute"
    if getattr(flashinfer.norm, launcher, None) is None:
        return False
    calls = collections.Counter()
    with pytest.MonkeyPatch.context() as mp:
        _spy(mp, flashinfer.norm, launcher, calls)
        if residual:
            _public(use_gemma, residual)(x.clone(), torch.randn_like(x), weight)
        else:
            _public(use_gemma, residual)(x, weight)
    return calls[launcher] == 1


@torch.inference_mode()
@pytest.mark.parametrize("pdl", ["0", "1"])
@pytest.mark.parametrize("use_gemma", [False, True], ids=["rms", "gemma"])
@pytest.mark.parametrize("residual", [False, True], ids=["rmsnorm", "fused_add_rmsnorm"])
def test_launcher_routing_follows_flashinfer(
    flashinfer_calls, monkeypatch, pdl, use_gemma, residual
):
    """The op body calls the CuTe DSL launcher exactly when the public function does, with
    the PDL setting the public function would use."""
    from flashinfer.utils import device_support_pdl

    monkeypatch.setenv("TRTLLM_ENABLE_PDL", pdl)
    x = torch.randn(503, 2560, device="cuda", dtype=torch.bfloat16)
    norm = _make_norm(2560, torch.bfloat16, use_gemma)
    uses_launcher = _public_uses_launcher(use_gemma, residual, x, norm.weight)

    if residual:
        r = torch.randn_like(x)
        x_ref, r_ref = x.clone(), r.clone()
        _public(use_gemma, residual)(x_ref, r_ref, norm.weight, norm.variance_epsilon)
        calls_before = flashinfer_calls.copy()
        out, new_residual = norm(x, r)
        assert torch.equal(out, x_ref) and torch.equal(new_residual, r_ref)
    else:
        ref = _public(use_gemma, residual)(x, norm.weight, norm.variance_epsilon)
        calls_before = flashinfer_calls.copy()
        assert torch.equal(norm(x), ref)

    public = f"{'gemma_' if use_gemma else ''}{'fused_add_' if residual else ''}rmsnorm"
    launcher = "_fused_add_rmsnorm_cute" if residual else "_rmsnorm_cute"
    called = collections.Counter(
        {k: v for k, v in (flashinfer_calls - calls_before).items() if "." not in k}
    )
    assert called == {launcher if uses_launcher else public: 1}
    expected_pdl = pdl == "1" and (not uses_launcher or device_support_pdl(x.device))
    name = launcher if uses_launcher else public
    assert flashinfer_calls[f"{name}.enable_pdl"] == expected_pdl


@torch.inference_mode()
@pytest.mark.parametrize(
    "setting",
    [
        ("api_log_level", None, None),
        ("env", "FLASHINFER_TRACE_DUMP", "1"),
        ("use_cuda_norm", None, None),
        ("launchers_unavailable", None, None),
    ],
    ids=["api_log_level", "trace_dump", "use_cuda_norm", "launchers_unavailable"],
)
def test_launchers_skipped_when_flashinfer_would_not_use_them(
    flashinfer_calls, monkeypatch, setting
):
    """FlashInfer logging, tracing, its CUDA norm kernels or missing launchers route calls to
    the public functions."""
    import flashinfer.api_logging
    import flashinfer.norm

    fi_ops = _fi_ops()
    x = torch.randn(4, 2560, device="cuda", dtype=torch.bfloat16)
    weight = torch.ones(2560, device="cuda", dtype=torch.bfloat16)
    if not _public_uses_launcher(False, True, x, weight):
        pytest.skip("FlashInfer does not use its CuTe DSL norms on this device")
    assert fi_ops._cute_norm_device(x) is not None

    monkeypatch.setattr(fi_ops, "_cute_norm_devices", {})
    kind, key, value = setting
    if kind == "api_log_level":
        monkeypatch.setattr(flashinfer.api_logging, "_API_LOG_LEVEL", 1)
    elif kind == "env":
        monkeypatch.setenv(key, value)
    elif kind == "use_cuda_norm":
        monkeypatch.setattr(flashinfer.norm, "_use_cuda_norm", lambda device: True)
    else:
        monkeypatch.setattr(fi_ops, "_CUTE_NORM_LAUNCHERS_AVAILABLE", False)
    assert fi_ops._cute_norm_device(x) is None
    if kind != "launchers_unavailable":
        # FlashInfer itself would log, dump or JIT-build its CUDA norms on these calls.
        return

    before = flashinfer_calls.copy()
    fi_ops.flashinfer_fused_add_rmsnorm(x, torch.randn_like(x), weight, 1e-6)
    fi_ops.flashinfer_rmsnorm(x, weight, 1e-6)
    called = {k: v for k, v in (flashinfer_calls - before).items() if "." not in k}
    assert called == {"fused_add_rmsnorm": 1, "rmsnorm": 1}


@torch.inference_mode()
def test_pdl_setting_is_kept_per_device_until_reset(flashinfer_calls, monkeypatch):
    """The launcher route keeps the TRTLLM_ENABLE_PDL setting it resolved with until
    reset_rmsnorm_routing(), which engine setup calls."""
    from flashinfer.utils import device_support_pdl

    from tensorrt_llm._torch.pyexecutor.engine import model_setup
    from tensorrt_llm.mapping import Mapping

    x = torch.randn(4, 2560, device="cuda", dtype=torch.bfloat16)
    weight = torch.ones(2560, device="cuda", dtype=torch.bfloat16)
    if not (_public_uses_launcher(False, False, x, weight) and device_support_pdl(x.device)):
        pytest.skip("FlashInfer does not launch its CuTe DSL norms with PDL on this device")
    fi_ops = _fi_ops()
    monkeypatch.setenv("TRTLLM_ENABLE_PDL", "1")
    fi_ops.flashinfer_rmsnorm(x, weight, 1e-6)
    assert flashinfer_calls["_rmsnorm_cute.enable_pdl"] is True

    monkeypatch.setenv("TRTLLM_ENABLE_PDL", "0")
    fi_ops.flashinfer_rmsnorm(x, weight, 1e-6)
    assert flashinfer_calls["_rmsnorm_cute.enable_pdl"] is True

    monkeypatch.setattr(model_setup, "_configure_deep_gemm_pdl", lambda: None)
    model_setup.init_process_setup(Mapping(), None)
    fi_ops.flashinfer_rmsnorm(x, weight, 1e-6)
    assert flashinfer_calls["_rmsnorm_cute.enable_pdl"] is False
    assert flashinfer_calls["_rmsnorm_cute"] == 3


def test_non_cuda_inputs_use_the_public_functions():
    assert _fi_ops()._cute_norm_device(torch.empty(4, 8)) is None


@torch.inference_mode()
def test_rmsnorm_calls_the_custom_ops_package_handles(monkeypatch):
    """RMSNorm resolves the op handles through tensorrt_llm._torch.custom_ops on each call."""
    from tensorrt_llm._torch import custom_ops

    calls = []
    original = custom_ops.flashinfer_rmsnorm

    def spy(*args):
        calls.append(tuple(args[0].shape))
        return original(*args)

    monkeypatch.setattr(custom_ops, "flashinfer_rmsnorm", spy)
    norm = _make_norm(1280, torch.bfloat16, use_gemma=False)
    norm(torch.randn(3, 1280, device="cuda", dtype=torch.bfloat16))
    assert calls == [(3, 1280)]
