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
"""NVFP4 Linear with Four Over Six (4/6) activation quantization."""

import pytest
import torch
from utils.util import skip_pre_blackwell

from tensorrt_llm._torch.modules.linear import (
    Linear,
    NVFP4FourOverSixLinearMethod,
    NVFP4LinearMethod,
    is_dynamic_nvfp4_input_eligible,
    is_static_nvfp4_input_eligible,
)
from tensorrt_llm._torch.utils import Fp4QuantizedTensor
from tensorrt_llm.math_utils import pad_up
from tensorrt_llm.models.modeling_utils import NVFP4FourOverSixConfig, QuantAlgo, QuantConfig

SF_VEC = 16
E2M1_GRID = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
E2M1_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
)


def _inputs(kind: str, m: int, k: int, seed: int = 0) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    if kind == "normal":
        x = torch.randn((m, k), generator=gen)
    elif kind == "outliers":
        # Heavy-tailed activations: a few channels carry most of the range.
        x = torch.randn((m, k), generator=gen)
        x[:, torch.randperm(k, generator=gen)[: max(1, k // 64)]] *= 40.0
    elif kind == "zeros":
        x = torch.zeros((m, k))
        x[:, :SF_VEC] = torch.randn((m, SF_VEC), generator=gen)
    else:
        raise ValueError(kind)
    return x.to(torch.bfloat16).cuda()


def _decode(codes: torch.Tensor, sf_linear: torch.Tensor, global_scale: float, k: int):
    """Packed E2M1 [m, k/2] and linear E4M3 block scales [m, k/16] -> fp32 [m, k]."""
    m = codes.shape[0]
    v = codes.view(torch.uint8).cpu()
    vals = torch.stack([E2M1_LUT[(v & 0xF).long()], E2M1_LUT[(v >> 4).long()]], -1)
    vals = vals.reshape(m, k // SF_VEC, SF_VEC)
    scales = sf_linear.view(torch.uint8).cpu().view(torch.float8_e4m3fn).float()
    scales = scales.reshape(m, -1)[:, : k // SF_VEC]
    return (vals * scales.unsqueeze(-1)).reshape(m, k) / global_scale


def _round_e2m1(y: torch.Tensor) -> torch.Tensor:
    """Round to the nearest E2M1 value, ties to even (magnitude saturates at 6)."""
    mag = y.abs().clamp(max=6.0)
    dist = (mag.unsqueeze(-1) - E2M1_GRID).abs()
    # On a tie, prefer the even code (0, 1, 2, 4): grid indices 0, 2, 4, 6.
    odd = (torch.arange(E2M1_GRID.numel()) % 2).float() * 1e-6
    idx = (dist + odd).argmin(-1)
    return E2M1_GRID[idx] * torch.sign(y)


def _reference_4over6(x: torch.Tensor, global_scale: float, err_mode: str):
    """Per-block choice of the x6 / x4 candidate, as FlashInfer's 4over6 recipe defines it.

    Returns (dequantized fp32 [m, k], chosen E4M3 block-scale bytes uint8 [m, k/16],
    chose_four bool [m, k/16], err4, err6).
    """
    m, k = x.shape
    xb = x.float().cpu().reshape(m, k // SF_VEC, SF_VEC)
    vmax = xb.abs().amax(-1, keepdim=True)
    sf6_hp = global_scale * vmax / 6.0
    sf6_e4m3 = sf6_hp.clamp(max=448.0).to(torch.float8_e4m3fn)
    sf4_e4m3 = (sf6_hp * 1.5).clamp(max=448.0).to(torch.float8_e4m3fn)
    sf6, sf4 = sf6_e4m3.float(), sf4_e4m3.float()

    def candidate(sf):
        step = sf / global_scale
        q = _round_e2m1(torch.where(step > 0, xb / step, torch.zeros_like(xb)))
        return q * step

    deq4, deq6 = candidate(sf4), candidate(sf6)
    if err_mode == "MSE":
        err4 = ((deq4 - xb) ** 2).sum(-1)
        err6 = ((deq6 - xb) ** 2).sum(-1)
    else:
        err4 = (deq4 - xb).abs().sum(-1)
        err6 = (deq6 - xb).abs().sum(-1)
    four = err4 < err6
    deq = torch.where(four.unsqueeze(-1), deq4, deq6).reshape(m, k)
    sf_bytes = torch.where(
        four, sf4_e4m3.view(torch.uint8).squeeze(-1), sf6_e4m3.view(torch.uint8).squeeze(-1)
    )
    return deq, sf_bytes, four, err4, err6


def _recipe(err_mode="MSE", e4m3_max=256):
    from flashinfer.quantization.nvfp4_quantization_utils import NVFP44Over6Config

    return NVFP44Over6Config(e4m3_max=e4m3_max, err_mode=err_mode, err_use_fast_math=False)


@skip_pre_blackwell
@pytest.mark.parametrize("m", [1, 7, 128, 300])
@pytest.mark.parametrize("k", [256, 4096])
def test_flashinfer_layout_matches_trtllm_quantizer(m, k) -> None:
    """With 4/6 off, FlashInfer's quantizer writes the bytes TRT-LLM's does, so
    nvfp4_gemm reads its output unchanged."""
    from flashinfer import fp4_quantize

    x = _inputs("outliers", m, k)
    g = (448.0 * 6.0 / x.abs().max().float()).reshape(1)
    ref_q, ref_sf = torch.ops.trtllm.fp4_quantize(x, g, SF_VEC, False)
    q, sf = fp4_quantize(x, g, SF_VEC, False, is_sf_swizzled_layout=True, nvfp4_4over6=None)
    assert torch.equal(q.view(torch.uint8).flatten(), ref_q.view(torch.uint8).flatten())
    assert torch.equal(sf.view(torch.uint8).flatten(), ref_sf.view(torch.uint8).flatten())


@skip_pre_blackwell
@pytest.mark.parametrize("err_mode", ["MSE", "MAE"])
@pytest.mark.parametrize("kind", ["normal", "outliers", "zeros"])
@pytest.mark.parametrize("m,k", [(1, 256), (7, 4096), (300, 256)])
def test_4over6_quantizer_matches_reference(err_mode, kind, m, k) -> None:
    from flashinfer import fp4_quantize

    x = _inputs(kind, m, k)
    g = float(256.0 * 6.0 / x.abs().max().float())
    q, sf = fp4_quantize(
        x,
        torch.tensor([g], device="cuda"),
        SF_VEC,
        False,
        is_sf_swizzled_layout=False,
        nvfp4_4over6=_recipe(err_mode),
    )
    got = _decode(q, sf, g, k)
    ref, ref_sf, four, err4, err6 = _reference_4over6(x, g, err_mode)
    got_sf = sf.view(torch.uint8).cpu().reshape(m, -1)[:, : k // SF_VEC]

    # Every block whose two candidate errors are not near-equal must pick the
    # reference's block scale. Values exactly halfway between two E2M1 codes may
    # round either way at equal error, so the blocks are compared by their
    # reconstruction error rather than code by code.
    decisive = (err4 - err6).abs() > 1e-4 * err6.clamp(min=1e-30)
    assert torch.equal(got_sf[decisive], ref_sf[decisive]), (
        f"{int((got_sf != ref_sf)[decisive].sum())} of {int(decisive.sum())} blocks "
        "chose a different block scale"
    )
    xb = x.float().cpu().reshape(m, k // SF_VEC, SF_VEC)
    diff_got = got.reshape(m, k // SF_VEC, SF_VEC) - xb
    diff_ref = ref.reshape(m, k // SF_VEC, SF_VEC) - xb
    if err_mode == "MSE":
        err_got, err_ref = (diff_got**2).sum(-1), (diff_ref**2).sum(-1)
    else:
        err_got, err_ref = diff_got.abs().sum(-1), diff_ref.abs().sum(-1)
    torch.testing.assert_close(err_got, err_ref, rtol=1e-4, atol=1e-30)
    if kind != "zeros":
        assert four.any(), "the test inputs should exercise the x4 candidate"


@skip_pre_blackwell
def test_4over6_lowers_activation_error() -> None:
    from flashinfer import fp4_quantize

    x = _inputs("outliers", 256, 4096)
    xf = x.float().cpu()
    errors = {}
    for name, e4m3_max, recipe in (("six", 448, None), ("four_over_six", 256, _recipe())):
        g = float(e4m3_max * 6.0 / x.abs().max().float())
        q, sf = fp4_quantize(
            x,
            torch.tensor([g], device="cuda"),
            SF_VEC,
            False,
            is_sf_swizzled_layout=False,
            nvfp4_4over6=recipe,
        )
        errors[name] = ((_decode(q, sf, g, 4096) - xf) ** 2).mean().item()
    assert errors["four_over_six"] < errors["six"], errors


def _quant_config(**block):
    return QuantConfig(
        quant_algo=QuantAlgo.NVFP4,
        activation_4over6=NVFP4FourOverSixConfig(**block) if block is not None else None,
    )


def _build_linear(quant_config, x, w):
    """NVFP4 Linear loaded as from a ModelOpt checkpoint (scales amax / (6 * 448))."""
    n, k = w.shape
    w_global = 448.0 * 6.0 / w.abs().max().float()
    w_fp4, w_sf = torch.ops.trtllm.fp4_quantize(w, w_global, SF_VEC, False)
    w_sf_linear = torch.ops.trtllm.block_scale_interleave_reverse(
        w_sf.cpu().view(pad_up(n, 128), -1)
    )
    linear = Linear(
        in_features=k, out_features=n, bias=False, dtype=torch.bfloat16, quant_config=quant_config
    )
    linear.load_weights(
        [
            {
                "input_scale": (x.abs().max().float() / (448.0 * 6.0)).cpu(),
                "weight": w_fp4.cpu(),
                "weight_scale": w_sf_linear.view(torch.float8_e4m3fn),
                "weight_scale_2": (1.0 / w_global).cpu(),
            }
        ]
    )
    return linear.cuda(), w_fp4, w_sf_linear, float(w_global)


def _weights(n, k, seed=1):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return (torch.randn((n, k), generator=gen) / k**0.5).to(torch.bfloat16).cuda()


@skip_pre_blackwell
@pytest.mark.parametrize("input_scale_e4m3_max", [448, 256])
def test_scales_follow_declared_convention(input_scale_e4m3_max) -> None:
    x = _inputs("outliers", 8, 256)
    w = _weights(64, 256)
    amax = x.abs().max().float().item()
    linear, *_ = _build_linear(_quant_config(input_scale_e4m3_max=input_scale_e4m3_max), x, w)
    assert isinstance(linear.quant_method, NVFP4FourOverSixLinearMethod)
    # The test checkpoint stores amax / (6 * 448); a checkpoint declaring 256
    # is read as amax' / (6 * 256) with amax' = amax * 256 / 448.
    stored_amax = amax * (256.0 / 448.0 if input_scale_e4m3_max == 256 else 1.0)
    w_scale_2 = linear.weight_scale_2.item()
    torch.testing.assert_close(
        linear.input_scale.item(), 256.0 * 6.0 / stored_amax, rtol=1e-6, atol=0
    )
    torch.testing.assert_close(
        linear.alpha.item(), stored_amax / (256.0 * 6.0) * w_scale_2, rtol=1e-6, atol=0
    )


@skip_pre_blackwell
@pytest.mark.parametrize("m", [1, 7, 128, 300])
def test_linear_matches_dequantized_reference(m) -> None:
    from flashinfer import fp4_quantize

    k, n = 512, 256
    x = _inputs("outliers", m, k)
    w = _weights(n, k)
    linear, w_fp4, w_sf_linear, w_global = _build_linear(_quant_config(), x, w)
    with torch.inference_mode():
        out = linear(x)

    g = linear.input_scale.item()
    q, sf = fp4_quantize(
        x,
        linear.input_scale,
        SF_VEC,
        False,
        is_sf_swizzled_layout=False,
        nvfp4_4over6=_recipe(),
    )
    x_hat = _decode(q, sf, g, k)
    w_hat = _decode(w_fp4, w_sf_linear, w_global, k)
    ref = x_hat @ w_hat.T
    torch.testing.assert_close(
        out.float().cpu(), ref, rtol=2e-2, atol=2e-2 * ref.abs().max().item()
    )


@skip_pre_blackwell
def test_linear_error_below_plain_nvfp4() -> None:
    k, n = 4096, 512
    x = _inputs("outliers", 256, k)
    w = _weights(n, k)
    exact = x.float() @ w.float().T
    errs = {}
    for name, qc in (("plain", QuantConfig(quant_algo=QuantAlgo.NVFP4)), ("4/6", _quant_config())):
        linear, *_ = _build_linear(qc, x, w)
        with torch.inference_mode():
            errs[name] = ((linear(x).float() - exact) ** 2).mean().item()
    assert errs["4/6"] < errs["plain"], errs


@skip_pre_blackwell
def test_search_off_control_is_bit_identical_to_plain() -> None:
    """search=False with a 448 global scale is the standard encoding on the new
    path, so its output equals NVFP4LinearMethod's bit for bit."""
    k, n = 512, 256
    x = _inputs("outliers", 37, k)
    w = _weights(n, k)
    plain, *_ = _build_linear(QuantConfig(quant_algo=QuantAlgo.NVFP4), x, w)
    control, *_ = _build_linear(_quant_config(search=False, e4m3_max=448), x, w)
    assert type(plain.quant_method) is NVFP4LinearMethod
    assert isinstance(control.quant_method, NVFP4FourOverSixLinearMethod)
    with torch.inference_mode():
        assert torch.equal(plain(x), control(x))


@skip_pre_blackwell
def test_prequantized_input_is_rejected_and_folds_are_gated() -> None:
    x = _inputs("normal", 4, 256)
    w = _weights(64, 256)
    linear, *_ = _build_linear(_quant_config(), x, w)
    plain, *_ = _build_linear(QuantConfig(quant_algo=QuantAlgo.NVFP4), x, w)
    assert is_static_nvfp4_input_eligible(plain)
    assert not is_static_nvfp4_input_eligible(linear)
    linear.force_dynamic_quantization = True
    assert not is_dynamic_nvfp4_input_eligible(linear)
    linear.force_dynamic_quantization = False

    g = (448.0 * 6.0 / x.abs().max().float()).reshape(1)
    q, sf = torch.ops.trtllm.fp4_quantize(x, g, SF_VEC, False)
    with torch.inference_mode(), pytest.raises(RuntimeError, match="Four Over Six"):
        linear(Fp4QuantizedTensor(q, sf))


@skip_pre_blackwell
def test_cuda_graph_replay_matches_eager() -> None:
    x = _inputs("outliers", 64, 512)
    w = _weights(256, 512)
    linear, *_ = _build_linear(_quant_config(), x, w)
    static_x = x.clone()
    # Replay on an input the graph was not captured with.
    new_x = _inputs("outliers", 64, 512, seed=7)
    with torch.inference_mode():
        for _ in range(2):  # warm up outside the graph
            linear(static_x)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            static_out = linear(static_x)
        static_x.copy_(new_x)
        graph.replay()
        torch.cuda.synchronize()
        eager = linear(new_x)
    assert not torch.equal(new_x, x)
    assert torch.equal(static_out, eager)


@skip_pre_blackwell
def test_dynamic_quantization_matches_dequantized_reference() -> None:
    """Without a calibrated scale, the global scale is e4m3_max * 6 / amax of the input."""
    from flashinfer import fp4_quantize

    k, n = 512, 256
    x = _inputs("outliers", 37, k)
    w = _weights(n, k)
    # Calibrate on a much larger range, so a calibrated scale would not match.
    linear, w_fp4, w_sf_linear, w_global = _build_linear(_quant_config(), x * 8, w)
    linear.force_dynamic_quantization = True
    with torch.inference_mode():
        out = linear(x)

    g = (256.0 * 6.0 / x.abs().max().float()).reshape(1)
    q, sf = fp4_quantize(x, g, SF_VEC, False, is_sf_swizzled_layout=False, nvfp4_4over6=_recipe())
    ref = _decode(q, sf, g.item(), k) @ _decode(w_fp4, w_sf_linear, w_global, k).T
    torch.testing.assert_close(
        out.float().cpu(), ref, rtol=2e-2, atol=2e-2 * ref.abs().max().item()
    )


@skip_pre_blackwell
@pytest.mark.parametrize("dynamic", [False, True])
def test_pre_quant_scale_is_applied_before_quantizing(dynamic) -> None:
    k, n = 512, 256
    x = _inputs("normal", 16, k)
    w = _weights(n, k)
    gen = torch.Generator(device="cpu").manual_seed(3)
    scale = (torch.rand(k, generator=gen) + 0.5).to(torch.bfloat16).cuda()
    scaled, *_ = _build_linear(_quant_config(), x, w)
    reference, *_ = _build_linear(_quant_config(), x, w)
    scaled.pre_quant_scale = torch.nn.Parameter(scale, requires_grad=False)
    scaled.force_dynamic_quantization = reference.force_dynamic_quantization = dynamic
    with torch.inference_mode():
        assert torch.equal(scaled(x), reference(x * scale))


@skip_pre_blackwell
@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("input_dtype", [torch.bfloat16, torch.float32])
def test_empty_input(dynamic, input_dtype) -> None:
    k, n = 512, 256
    x = _inputs("normal", 4, k)
    linear, *_ = _build_linear(_quant_config(), x, _weights(n, k))
    linear.force_dynamic_quantization = dynamic
    with torch.inference_mode():
        out = linear(x[:0].to(input_dtype))
    assert out.shape == (0, n)
    assert out.dtype == linear.dtype


@skip_pre_blackwell
def test_one_row_transposed_view() -> None:
    """A [1, K] view of a [K, 1] tensor has stride(-2) == 1, which FlashInfer
    would read as column-major."""
    k, n = 512, 256
    column = _inputs("outliers", k, 1)
    row = column.t()
    assert row.is_contiguous() and row.stride(-2) == 1
    linear, *_ = _build_linear(_quant_config(), column, _weights(n, k))
    with torch.inference_mode():
        out = linear(row)
        ref = linear(row.flatten().unsqueeze(0))
    assert torch.equal(out, ref)


@skip_pre_blackwell
def test_input_quantize_traces_with_torch_compile() -> None:
    """The quantize step is a registered Torch op with a fake, so
    torch.compile(fullgraph=True) traces it."""
    x = _inputs("outliers", 64, 512)
    linear, *_ = _build_linear(_quant_config(), x, _weights(256, 512))

    def quantize(t):
        return linear.quant_method._input_prepare(linear, t)

    torch._dynamo.reset()
    with torch.inference_mode():
        eager = quantize(x)
        compiled = torch.compile(quantize, fullgraph=True)(x)
    for a, b in zip(eager, compiled):
        assert torch.equal(a, b)
