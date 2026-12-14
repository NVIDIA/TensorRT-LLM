# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The dispatcher entry of the FP8 block-scale low-M GEMM (``trtllm::fp8_block_scale_low_m_gemm``).

The Kimi K3 Helix16 generation target's generic FP8 block-scale GEMM calls it for few rows; the
vendored kernel module registers it (with a fake). The entry must have the upstream schema, give
the kernel module's own launch bit for bit, and serve the target's call.
"""

import pytest
import torch

from tensorrt_llm._torch.cute_dsl_utils import (
    IS_CUTLASS_DSL_AVAILABLE,
    IS_CUTLASS_DSL_RUBIN_AVAILABLE,
)

pytestmark = pytest.mark.skipif(not IS_CUTLASS_DSL_AVAILABLE, reason="needs the CuTe DSL")


def _capability():
    return torch.cuda.get_device_capability() if torch.cuda.is_available() else None


needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
# The low-M kernel runs on SM100 / SM103, and on SM107 with a Rubin-capable CuTe DSL.
needs_low_m_gpu = pytest.mark.skipif(
    not (
        _capability() in ((10, 0), (10, 3))
        or (_capability() == (10, 7) and IS_CUTLASS_DSL_RUBIN_AVAILABLE)
    ),
    reason="needs an SM100/SM103 GPU, or SM107 with a Rubin-capable CuTe DSL",
)

SCHEMA = (
    "trtllm::fp8_block_scale_low_m_gemm(Tensor input, Tensor weight, Tensor weight_scale, "
    "Tensor? gate=None, bool sigmoid=False) -> Tensor"
)


def _kernel_module():
    from tensorrt_llm._torch.kernels.blackwell import fp8_block_scale_low_m_gemm

    return fp8_block_scale_low_m_gemm


def _make_weight(n, k, seed):
    """N(0, 0.02) FP8 weight quantized per 128 x 128 block with power-of-two scales."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    w = torch.randn((n, k), device="cuda", generator=gen) * 0.02
    blocks = w.view(n // 128, 128, k // 128, 128)
    amax = blocks.abs().amax(dim=(1, 3)).clamp(min=1e-4)
    scale = torch.exp2(torch.ceil(torch.log2(amax / 448.0)))
    w_fp8 = (blocks / scale[:, None, :, None]).to(torch.float8_e4m3fn).view(n, k)
    return w_fp8, scale.float()


def _pack(scale, n, k):
    """The DeepGEMM-packed UE8M0 scale the low-M GEMM reads."""
    from tensorrt_llm.quantization.utils.fp8_utils import transform_sf_into_required_layout

    return transform_sf_into_required_layout(scale, mn=n, k=k, recipe=(1, 128, 128), is_sfa=False)


def _make_activation(m, k, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed + 1)
    return torch.randn((m, k), device="cuda", generator=gen).to(torch.bfloat16)


def _mxfp8_emulated_reference(x, w_fp8, scale):
    """FP32 GEMM on the MXFP8 activation the kernel quantizes to (1 x 32 UE8M0 + E4M3)."""
    m, k = x.shape
    groups = x.float().view(m, k // 32, 32)
    amax = groups.abs().amax(-1, keepdim=True).clamp(min=1.0014e-4)
    exp = torch.ceil(torch.log2(amax / 448.0))
    xq = (groups / torch.exp2(exp)).to(torch.float8_e4m3fn).float() * torch.exp2(exp)
    n = w_fp8.shape[0]
    expanded = scale.repeat_interleave(128, 0).repeat_interleave(128, 1)[:n, :k]
    return xq.view(m, k) @ (w_fp8.float() * expanded).t()


def _rel_err(out, ref):
    return ((out.float() - ref).norm() / ref.norm()).item()


def test_the_module_registers_the_upstream_schema():
    _kernel_module()
    assert str(torch.ops.trtllm.fp8_block_scale_low_m_gemm.default._schema) == SCHEMA


@needs_cuda
def test_fake_gives_the_bf16_output_shape():
    from torch._subclasses.fake_tensor import FakeTensorMode

    _kernel_module()
    with FakeTensorMode():
        x = torch.empty((3, 256), dtype=torch.bfloat16, device="cuda")
        w = torch.empty((384, 256), dtype=torch.float8_e4m3fn, device="cuda")
        s = torch.empty((384, 1), dtype=torch.int32, device="cuda")
        out = torch.ops.trtllm.fp8_block_scale_low_m_gemm(x, w, s)
    assert tuple(out.shape) == (3, 384) and out.dtype == torch.bfloat16


@needs_low_m_gpu
@pytest.mark.parametrize("n, k", [(384, 1280), (7168, 768)])
@pytest.mark.parametrize("m", [1, 2, 4, 8, 32])
def test_op_is_the_kernel_launch(m, n, k):
    """The entry gives the module's own launch bit for bit, within the kernel's tolerance against
    the emulated MXFP8 product (the bound of the upstream kernel test)."""
    mod = _kernel_module()
    w_fp8, scale = _make_weight(n, k, seed=n + k)
    packed = _pack(scale, n, k)
    x = _make_activation(m, k, seed=m)
    out = torch.ops.trtllm.fp8_block_scale_low_m_gemm(x, w_fp8, packed)
    direct = torch.empty_like(out)
    mod.run_low_m_gemm(x, w_fp8, packed, direct, use_pdl=mod.TRTLLM_ENABLE_PDL)
    torch.cuda.synchronize()
    assert out.shape == (m, n) and out.dtype == torch.bfloat16
    assert torch.equal(out, direct)
    assert _rel_err(out, _mxfp8_emulated_reference(x, w_fp8, scale)) < 5e-3


@needs_low_m_gpu
def test_gated_and_sigmoid_variants_are_the_kernel_launch():
    mod = _kernel_module()
    n, k, m = 384, 1280, 4
    w_fp8, scale = _make_weight(n, k, seed=3)
    packed = _pack(scale, n, k)
    x = _make_activation(m, k, seed=7)
    gate = _make_activation(m, k, seed=11)
    for kwargs in (dict(gate=gate), dict(sigmoid=True)):
        out = torch.ops.trtllm.fp8_block_scale_low_m_gemm(x, w_fp8, packed, **kwargs)
        direct = torch.empty_like(out)
        mod.run_low_m_gemm(x, w_fp8, packed, direct, use_pdl=mod.TRTLLM_ENABLE_PDL, **kwargs)
        torch.cuda.synchronize()
        assert torch.equal(out, direct), kwargs


@needs_low_m_gpu
def test_op_rejects_unsupported_inputs():
    mod = _kernel_module()
    n, k = 384, 1280
    w_fp8, scale = _make_weight(n, k, seed=2)
    packed = _pack(scale, n, k)
    with pytest.raises(ValueError):
        torch.ops.trtllm.fp8_block_scale_low_m_gemm(
            torch.zeros((mod.MAX_M + 1, k), device="cuda", dtype=torch.bfloat16), w_fp8, packed
        )
    with pytest.raises(ValueError):
        torch.ops.trtllm.fp8_block_scale_low_m_gemm(
            torch.zeros((4, k), device="cuda", dtype=torch.bfloat16), w_fp8, packed.contiguous()
        )


@needs_low_m_gpu
@pytest.mark.parametrize("m", [1, 4])
def test_cuda_graph_replays_the_eager_result(m):
    n, k = 7168, 768
    w_fp8, scale = _make_weight(n, k, seed=5)
    packed = _pack(scale, n, k)
    x = _make_activation(m, k, seed=9)
    eager = torch.ops.trtllm.fp8_block_scale_low_m_gemm(x, w_fp8, packed)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        torch.ops.trtllm.fp8_block_scale_low_m_gemm(x, w_fp8, packed)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = torch.ops.trtllm.fp8_block_scale_low_m_gemm(x, w_fp8, packed)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, eager)


@needs_low_m_gpu
@pytest.mark.parametrize("m", [1, 3])
def test_the_targets_generic_gemm_calls_the_entry(m):
    """``fp8_block_scale_gemm`` of the target with a low-M limit serves its rows through the entry
    with the packed scale (argument order of the call site)."""
    from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.kimi_k3_nvfp4__sm_107__helix16_moetp16ep1 import (  # noqa: E501
        modeling,
    )

    n, k = 384, 1280
    w_fp8, scale = _make_weight(n, k, seed=13)
    packed = _pack(scale, n, k)
    x = _make_activation(m, k, seed=17)
    expected = torch.ops.trtllm.fp8_block_scale_low_m_gemm(x, w_fp8, packed)
    out = modeling.fp8_block_scale_gemm(x, w_fp8, scale, low_m_max=m, low_m_scale=packed)
    torch.cuda.synchronize()
    assert torch.equal(out, expected)
