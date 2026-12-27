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
"""Tests for the MiniMax-H3 fused AdaLN kernels (RMSNorm + gathered modulation, gated residual)."""

from collections.abc import Callable
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

import tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.transformer as h3
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.kernels import (
    adaln_cute as adaln_cute_module,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.kernels.fused_adaln import (
    h3_adaln_supported,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.ops.adaln import (
    _pad_mod_rows,
    gate_res_norm_mod,
    gate_res_norm_mod_ext,
    gate_res_norm_mod_final,
    norm_mod,
)

from ..components.test_minimax_h3_transformer import (
    _initialize_weights,
    _make_model_config,
    _model_inputs,
)

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")


@pytest.mark.cpu_only
def test_fake_adaln_outputs_use_native_contiguous_layout():
    x = torch.empty(3, 2, 8, device="meta", dtype=torch.bfloat16).transpose(0, 1)
    w, mod = x.new_empty((8,)), x.new_empty((2, 48))
    gate, mod_final = x.new_empty((2, 8)), x.new_empty((2, 16))
    idx = torch.empty(3, dtype=torch.long, device="meta")
    norm = norm_mod(x, w, mod, idx, 1e-5, 0, 1)
    residual, gated = gate_res_norm_mod(x, x, w, mod, idx, 1e-5, 2, 0, 1)
    ext_res, ext_mod = gate_res_norm_mod_ext(x, x, gate, w, mod, idx, 1e-5, 0, 1)
    final_mod = gate_res_norm_mod_final(x, x, gate, w, mod_final, idx, idx, 1e-5, 1, 0)
    for out in (norm, residual, gated, ext_res, ext_mod, final_mod):
        assert out.shape == x.shape and out.is_contiguous()
    mod_short = torch.arange(18, dtype=torch.bfloat16).reshape(3, 6)
    padded = _pad_mod_rows(mod_short)
    assert padded.shape == (6, 6)
    assert torch.equal(padded[:3], mod_short)


@pytest.mark.cpu_only
def test_adaln_cute_compile_failure_propagates_and_recovers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cuda_dev = torch.device("cuda:0")
    rows = 4
    d_dim = adaln_cute_module.D
    mod_d = adaln_cute_module.MOD_D

    def _fake_tensor(shape: tuple[int, ...], dtype: torch.dtype) -> SimpleNamespace:
        ns = SimpleNamespace(
            shape=shape,
            ndim=len(shape),
            dtype=dtype,
            device=cuda_dev,
            is_cuda=True,
            is_contiguous=lambda: True,
        )
        ns.reshape = lambda *new_shape: SimpleNamespace(
            shape=(rows, d_dim),
            ndim=2,
            dtype=dtype,
            device=cuda_dev,
            is_cuda=True,
            is_contiguous=lambda: True,
        )
        return ns

    x = _fake_tensor((1, rows, d_dim), torch.bfloat16)
    a = _fake_tensor((1, rows, d_dim), torch.bfloat16)
    w = _fake_tensor((d_dim,), torch.bfloat16)
    mod = _fake_tensor((adaln_cute_module.M_ROWS, mod_d), torch.bfloat16)
    idx = _fake_tensor((rows,), torch.int32)

    monkeypatch.setattr(adaln_cute_module, "_CUTE_AVAILABLE", True)
    monkeypatch.setattr(adaln_cute_module.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        adaln_cute_module.torch.cuda, "get_device_capability", lambda _dev=None: (10, 0)
    )
    monkeypatch.setattr(adaln_cute_module.torch.cuda, "device", lambda _dev: nullcontext())
    monkeypatch.setattr(adaln_cute_module, "_ensure_aligned_32", lambda t: t)
    monkeypatch.setattr(
        adaln_cute_module.torch,
        "empty",
        lambda shape, *, dtype, device: torch.zeros(shape, dtype=dtype),
    )
    monkeypatch.setattr(
        adaln_cute_module.fused_adaln,
        "h3_gate_res_norm_mod",
        lambda *_a, **_kw: pytest.fail("compile failure must not silently fall back"),
    )

    def _boom(_device_idx: int) -> Callable[..., None]:
        raise RuntimeError("transient adaln compile error")

    monkeypatch.setattr(adaln_cute_module, "_get_compiled", _boom)
    with pytest.raises(RuntimeError, match="transient adaln compile error"):
        adaln_cute_module._adaln_gate_res_norm_mod_cute_op._init_fn(x, a, w, mod, idx)
    assert adaln_cute_module.adaln_cute_available(cuda_dev) is True

    compile_calls = 0

    def _fake_kernel(
        _x: object,
        _a: object,
        _w: object,
        _mod: object,
        _idx: object,
        x1: torch.Tensor,
        m: torch.Tensor,
    ) -> None:
        x1.fill_(2.0)
        m.fill_(4.0)

    def _fake_get_compiled(_device_idx: int) -> Callable[..., None]:
        nonlocal compile_calls
        compile_calls += 1
        return _fake_kernel

    monkeypatch.setattr(adaln_cute_module, "_get_compiled", _fake_get_compiled)
    x1_out, m_out = adaln_cute_module._adaln_gate_res_norm_mod_cute_op._init_fn(x, a, w, mod, idx)
    assert compile_calls == 1
    assert x1_out.shape == (1, rows, d_dim) and m_out.shape == (1, rows, d_dim)
    assert float(x1_out[0, 0, 0]) == 2.0 and float(m_out[0, 0, 0]) == 4.0


def _rmsnorm_bf16(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """The reference norm: FP32 statistics, output rounded to BF16 like the custom RMSNorm op."""
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * weight.float()).to(
        torch.bfloat16
    )


def _inputs(rows=1029, hidden=1536, n_mod=6, seed=3, batch=1):
    torch.manual_seed(seed)
    x = torch.randn((batch, rows, hidden), device="cuda", dtype=torch.bfloat16)
    a = torch.randn((batch, rows, hidden), device="cuda", dtype=torch.bfloat16)
    w = (1 + 0.1 * torch.randn(hidden, device="cuda")).to(torch.bfloat16)
    mod = (0.5 * torch.randn((n_mod, 6 * hidden), device="cuda")).to(torch.bfloat16)
    idx = torch.randint(0, n_mod, (rows,), device="cuda")
    return x, a, w, mod, idx


@requires_cuda
@pytest.mark.parametrize(
    ("hidden", "batch"), [(c.spec["hidden"], c.spec["batch"]) for c in norm_mod.CELLS]
)
def test_norm_mod_matches_reference_within_rounding(hidden, batch):
    x, _, w, mod, idx = _inputs(hidden=hidden, batch=batch)
    hidden = x.shape[-1]
    for table in (mod, mod[:, : 2 * hidden].contiguous()):
        scale, shift = table[:, hidden : 2 * hidden], table[:, :hidden]
        expected = (
            _rmsnorm_bf16(x, w, 1e-5).float() * (1.0 + scale.index_select(0, idx).float())
            + shift.index_select(0, idx).float()
        )
        norm_mod.is_valid(x, w, table, idx, 1e-5, 1, 0)
        actual = norm_mod(x, w, table, idx, 1e-5, 1, 0)
        ref = norm_mod.reference(x, w, table, idx, 1e-5, 1, 0)
        assert actual.shape == x.shape and actual.dtype == torch.bfloat16
        assert (actual.float() - expected).abs().max() <= expected.abs().max() * 2**-7
        torch.testing.assert_close(ref, expected, rtol=1e-5, atol=1e-5)


@requires_cuda
@pytest.mark.parametrize(
    ("hidden", "batch"), [(c.spec["hidden"], c.spec["batch"]) for c in gate_res_norm_mod.CELLS]
)
def test_gate_res_norm_mod_matches_single_rounding_residual_and_norm(hidden, batch, monkeypatch):
    x, a, w, mod, idx = _inputs(hidden=hidden, batch=batch)
    hidden = x.shape[-1]
    gate = mod[:, 2 * hidden : 3 * hidden]
    scale = mod[:, 4 * hidden : 5 * hidden]
    shift = mod[:, 3 * hidden : 4 * hidden]
    # The kernel forms x + gate * a in FP32 and rounds once, matching the compiled region
    # (Inductor fuses the two BF16 ops into one FP32 chain); the eager path rounds twice.
    expected_x1 = (x.float() + gate.index_select(0, idx).float() * a.float()).to(torch.bfloat16)
    eager_x1 = x + gate.index_select(0, idx) * a
    expected_m = (
        _rmsnorm_bf16(expected_x1, w, 1e-5).float() * (1.0 + scale.index_select(0, idx).float())
        + shift.index_select(0, idx).float()
    )
    cute_calls = 0
    orig_get_compiled = adaln_cute_module._get_compiled

    def _spy_get_compiled(device_idx: int):
        fn = orig_get_compiled(device_idx)

        def _wrapped(*args, **kwargs):
            nonlocal cute_calls
            result = fn(*args, **kwargs)
            cute_calls += 1
            return result

        return _wrapped

    monkeypatch.setattr(adaln_cute_module, "_get_compiled", _spy_get_compiled)
    expect_cute = (
        hidden == adaln_cute_module.D
        and batch == 1
        and adaln_cute_module.adaln_cute_available(x.device)
    )
    gate_res_norm_mod.is_valid(x, a, w, mod, idx, 1e-5, 2, 4, 3)
    x1, m = gate_res_norm_mod(x, a, w, mod, idx, 1e-5, 2, 4, 3)
    if expect_cute:
        assert cute_calls == 1
    assert torch.equal(x1, expected_x1)
    assert (x1.float() - eager_x1.float()).abs().max() <= eager_x1.float().abs().max() * 2**-7
    assert (m.float() - expected_m).abs().max() <= expected_m.abs().max() * 2**-7


@requires_cuda
@pytest.mark.parametrize(
    ("hidden", "batch"),
    [(c.spec["hidden"], c.spec["batch"]) for c in gate_res_norm_mod_ext.CELLS],
)
def test_gate_res_norm_mod_ext_matches_reference(hidden, batch):
    x, a, w, mod, idx = _inputs(hidden=hidden, batch=batch)
    gate = (0.5 * torch.randn((mod.shape[0], hidden), device="cuda")).to(torch.bfloat16)
    gate_res_norm_mod_ext.is_valid(x, a, gate, w, mod, idx, 1e-5, 1, 0)
    expected_x1, expected_m = gate_res_norm_mod_ext.reference(x, a, gate, w, mod, idx, 1e-5, 1, 0)
    x1, m = gate_res_norm_mod_ext(x, a, gate, w, mod, idx, 1e-5, 1, 0)
    assert torch.equal(x1, expected_x1)
    assert (m.float() - expected_m).abs().max() <= expected_m.abs().max() * 2**-7


@requires_cuda
@pytest.mark.parametrize(
    ("hidden", "batch"),
    [(c.spec["hidden"], c.spec["batch"]) for c in gate_res_norm_mod_final.CELLS],
)
def test_gate_res_norm_mod_final_matches_reference(hidden, batch):
    x, a, w, mod, gate_idx = _inputs(hidden=hidden, batch=batch)
    gate = (0.5 * torch.randn((mod.shape[0], hidden), device="cuda")).to(torch.bfloat16)
    mod_final = (0.5 * torch.randn((3, 2 * hidden), device="cuda")).to(torch.bfloat16)
    mod_idx = torch.randint(0, 3, (x.shape[-2],), device="cuda")
    gate_res_norm_mod_final.is_valid(x, a, gate, w, mod_final, gate_idx, mod_idx, 1e-5, 1, 0)
    expected_m = gate_res_norm_mod_final.reference(
        x, a, gate, w, mod_final, gate_idx, mod_idx, 1e-5, 1, 0
    )
    m = gate_res_norm_mod_final(x, a, gate, w, mod_final, gate_idx, mod_idx, 1e-5, 1, 0)
    assert m.shape == x.shape and m.dtype == torch.bfloat16
    assert (m.float() - expected_m).abs().max() <= expected_m.abs().max() * 2**-7


@requires_cuda
def test_supported_gate():
    assert h3_adaln_supported(5376, torch.bfloat16)
    assert not h3_adaln_supported(5376, torch.float16)
    assert not h3_adaln_supported(6 * 1024 + 1, torch.bfloat16)


@requires_cuda
def test_block_dispatch_matches_separate_path_within_rounding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Model output with the fused AdaLN kernels is close to the separate norm + modulation path.

    The fused kernels modulate in FP32 with one rounding where the eager path rounds after each
    BF16 op, so the outputs are not bit-identical; they agree to BF16 rounding noise. The bound
    is a few BF16 ulps of the output scale on the one-layer tiny model used here.
    """
    inputs = _model_inputs("cuda")
    outputs = {}
    calls: list[bool] = []
    op_cls = type(h3.h3_norm_mod)
    orig_call = op_cls.__call__

    def tracked(self: object, *args: object, **kwargs: object) -> torch.Tensor:
        calls.append(True)
        return orig_call(self, *args, **kwargs)

    monkeypatch.setattr(op_cls, "__call__", tracked)
    supported = h3.h3_adaln_supported
    for fuse in (True, False):
        # The block caches the support decision at construction, so patch the predicate.
        monkeypatch.setattr(h3, "h3_adaln_supported", supported if fuse else (lambda *args: False))
        torch.manual_seed(0)
        model = (
            h3.MiniMaxH3Transformer3DModel(_make_model_config(num_layers=1, num_refiner_layers=1))
            .to("cuda")
            .eval()
        )
        _initialize_weights(model, scale=0.1)
        model.requires_grad_(False)
        before = len(calls)
        with torch.inference_mode():
            outputs[fuse] = model(**inputs)
        assert (len(calls) > before) == fuse
    for key in ("sample", "audio_sample"):
        fused_out = getattr(outputs[True], key).float()
        ref = getattr(outputs[False], key).float()
        assert fused_out.shape == ref.shape
        assert (fused_out - ref).abs().max() <= ref.abs().max() * 2**-6
