# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU tests for fused DSpark RMSNorm and RoPE."""

import pytest
import torch

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from tensorrt_llm._utils import get_sm_version

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or not IS_CUTLASS_DSL_AVAILABLE
    or get_sm_version() not in (100, 103, 107),
    reason="DSpark fused RMSNorm+RoPE requires an SM100, SM103, or SM107 CUDA GPU",
)


def _make_inputs(
    batch: int,
    seq: int,
    hidden_dim: int,
    rope_dim: int,
    num_heads: int,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    torch.manual_seed(seed)
    shape = (batch, seq, hidden_dim)
    if num_heads > 1:
        shape = (batch, seq, num_heads, hidden_dim)
    x = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(hidden_dim, device="cuda", dtype=torch.bfloat16)
    angles = torch.randn(batch * seq, max(1, rope_dim // 2), device="cuda", dtype=torch.float32)
    freqs = torch.stack((torch.cos(angles), torch.sin(angles)), dim=-1)
    return x, weight, freqs


def _with_row_padding(x: torch.Tensor, padding: int) -> torch.Tensor:
    """Copy x into the last columns of wider rows, like the K/V part of a fused GEMM output."""
    storage = torch.empty((*x.shape[:-1], padding + x.shape[-1]), device=x.device, dtype=x.dtype)
    padded = storage[..., padding:]
    padded.copy_(x)
    return padded


def _reference(
    x: torch.Tensor,
    weight: torch.Tensor,
    freqs: torch.Tensor,
    num_heads: int,
    rope_dim: int,
    eps: float,
    apply_weight: bool,
    apply_rmsnorm: bool,
    inverse_rope: bool,
):
    output = x.float()
    if apply_rmsnorm:
        output = output * torch.rsqrt(output.square().mean(dim=-1, keepdim=True) + eps)
    if apply_weight:
        output = output * weight.float()

    if rope_dim > 0:
        flat = output.reshape(-1, output.shape[-1])
        row_freqs = freqs.repeat_interleave(num_heads, dim=0)
        real = flat[:, -rope_dim::2].clone()
        imag = flat[:, -rope_dim + 1 :: 2].clone()
        cos = row_freqs[..., 0]
        sin = row_freqs[..., 1]
        if inverse_rope:
            sin = -sin
        flat[:, -rope_dim::2] = real * cos - imag * sin
        flat[:, -rope_dim + 1 :: 2] = imag * cos + real * sin
    return output.to(x.dtype)


def test_fused_dspark_rmsnorm_rope_supported_architectures():
    from tensorrt_llm._torch.custom_ops.dspark_rmsnorm_rope_custom_op import (
        _get_dspark_arch_str,
        _is_dspark_rmsnorm_rope_sm_supported,
    )

    assert all(_is_dspark_rmsnorm_rope_sm_supported(sm) for sm in (100, 103, 107))
    assert not any(_is_dspark_rmsnorm_rope_sm_supported(sm) for sm in (90, 101, 110, 120))
    assert _is_dspark_rmsnorm_rope_sm_supported()
    assert _get_dspark_arch_str(107) == "sm_107"


@pytest.mark.parametrize(
    "invalid_case",
    [
        "x_dtype",
        "weight_dtype",
        "freq_dtype",
        "odd_rope_dim",
        "unaligned_rope_pairs",
        "freq_rows",
        "x_layout",
    ],
)
def test_fused_dspark_rmsnorm_rope_support_gate_rejects_invalid_inputs(invalid_case):
    from tensorrt_llm._torch.custom_ops.dspark_rmsnorm_rope_custom_op import (
        is_fused_dspark_rmsnorm_rope_supported,
    )

    inputs = list(_make_inputs(2, 5, 512, 64, 1))
    rope_dim = 64
    if invalid_case == "x_dtype":
        inputs[0] = inputs[0].float()
    elif invalid_case == "weight_dtype":
        inputs[1] = inputs[1].float()
    elif invalid_case == "freq_dtype":
        inputs[2] = inputs[2].to(torch.bfloat16)
    elif invalid_case == "odd_rope_dim":
        rope_dim = 63
    elif invalid_case == "unaligned_rope_pairs":
        rope_dim = 32
    elif invalid_case == "freq_rows":
        inputs[2] = inputs[2][:-1]
    else:
        inputs[0] = inputs[0].transpose(0, 1).contiguous().transpose(0, 1)

    assert not is_fused_dspark_rmsnorm_rope_supported(*inputs, num_heads=1, rope_dim=rope_dim)


def test_cute_dsl_dspark_rmsnorm_rope_rejects_invalid_inputs():
    from tensorrt_llm._torch.custom_ops.dspark_rmsnorm_rope_custom_op import (
        cute_dsl_dspark_rmsnorm_rope,
    )

    x, weight, freqs = _make_inputs(2, 5, 512, 64, 1)
    with pytest.raises(ValueError, match="requires regular row-strided BF16"):
        cute_dsl_dspark_rmsnorm_rope(x.float(), weight, freqs, 1, 64, 1e-6, True, True, False)


def test_dspark_rmsnorm_rope_kernel_rejects_invalid_num_heads():
    from tensorrt_llm._torch.attention.kernels.blackwell.dspark.rmsnorm_rope import (
        DSparkRMSNormRoPEKernel,
    )

    with pytest.raises(ValueError, match="num_heads must be positive"):
        DSparkRMSNormRoPEKernel(512, 64, 0, 1e-6, True, True, False)


@pytest.mark.parametrize(
    "hidden_dim,rope_dim,num_heads,apply_weight,apply_rmsnorm,inverse_rope",
    [
        (512, 64, 1, True, True, False),
        (512, 64, 1, True, False, False),
        (512, 64, 24, False, True, False),
        (512, 64, 24, False, False, True),
        (1024, 0, 1, True, True, False),
    ],
)
def test_fused_dspark_rmsnorm_rope_matches_reference(
    hidden_dim,
    rope_dim,
    num_heads,
    apply_weight,
    apply_rmsnorm,
    inverse_rope,
):
    from tensorrt_llm._torch.custom_ops.dspark_rmsnorm_rope_custom_op import (
        cute_dsl_dspark_rmsnorm_rope,
    )

    inputs = _make_inputs(2, 5, hidden_dim, rope_dim, num_heads, seed=hidden_dim)
    eps = 1e-6
    actual = cute_dsl_dspark_rmsnorm_rope(
        *inputs,
        num_heads,
        rope_dim,
        eps,
        apply_weight,
        apply_rmsnorm,
        inverse_rope,
    )
    expected = _reference(
        *inputs,
        num_heads,
        rope_dim,
        eps,
        apply_weight,
        apply_rmsnorm,
        inverse_rope,
    )
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)


def test_fused_dspark_rmsnorm_rope_cuda_graph_replay():
    from tensorrt_llm._torch.custom_ops.dspark_rmsnorm_rope_custom_op import (
        cute_dsl_dspark_rmsnorm_rope,
    )

    x, weight, freqs = _make_inputs(2, 5, 512, 64, 24, seed=1)
    args = (24, 64, 1e-6, False, True, False)
    cute_dsl_dspark_rmsnorm_rope(x, weight, freqs, *args)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = cute_dsl_dspark_rmsnorm_rope(x, weight, freqs, *args)

    x.copy_(torch.randn_like(x))
    expected = _reference(x, weight, freqs, *args)
    graph.replay()
    torch.testing.assert_close(captured, expected, rtol=2e-2, atol=2e-2)


def test_fused_dspark_rmsnorm_rope_compiles_once_per_row_layout_across_batches():
    from tensorrt_llm._torch.custom_ops.dspark_rmsnorm_rope_custom_op import (
        _compile_fused_dspark_rmsnorm_rope,
        cute_dsl_dspark_rmsnorm_rope,
    )

    _compile_fused_dspark_rmsnorm_rope.cache_clear()
    args = (1, 64, 1e-6, True, True, False)
    # Every batch runs compact rows. The two padded batches also run the same rows
    # as row-strided views, with different row strides.
    for batch, padding in ((1, 0), (3, 0), (2, 64), (4, 128)):
        x, weight, freqs = _make_inputs(batch, 5, 512, 64, 1, seed=batch)
        compact_output = cute_dsl_dspark_rmsnorm_rope(x, weight, freqs, *args)
        torch.testing.assert_close(
            compact_output, _reference(x, weight, freqs, *args), rtol=2e-2, atol=2e-2
        )
        if padding:
            strided_x = _with_row_padding(x, padding)
            # Row-strided rows give the same bits as compact rows.
            torch.testing.assert_close(
                cute_dsl_dspark_rmsnorm_rope(strided_x, weight, freqs, *args),
                compact_output,
                rtol=0,
                atol=0,
            )

    # Compact rows and row-strided views compile separately; neither recompiles
    # when the batch or the row stride changes.
    cache_info = _compile_fused_dspark_rmsnorm_rope.cache_info()
    assert cache_info.misses == 2
    assert cache_info.hits == 4


@pytest.mark.parametrize("split_norm", [False, True])
def test_fused_dspark_rmsnorm_rope_norm_dim(split_norm):
    """norm_dim bounds the RMS reduction; the default must not move DSv4.

    split_norm=False is the DSv4 regression gate (whole-row RMS, weight over the
    whole row). split_norm=True is what DeepSeek-style MLA needs: normalize the
    latent, leave k_pe raw.

    Driven through ``_rmsnorm_rope_batched`` rather than the custom op, because
    the plumbing under test is the dispatcher's -- it forwards norm_dim to the
    support predicate and to the kernel. The predicate is asserted first so a
    fused path that silently stopped applying never reads as a pass; that is what
    made this test's original home (hw_agnostic, CPU/H100 only) vacuous.
    """
    from tensorrt_llm._torch.custom_ops.dspark_rmsnorm_rope_custom_op import (
        is_fused_dspark_rmsnorm_rope_supported,
    )
    from tensorrt_llm._torch.models.modeling_dspark import _rmsnorm, _rmsnorm_rope_batched

    torch.manual_seed(0)
    hidden, rope_dim, rows = 576, 64, 16
    nope = hidden - rope_dim
    norm_dim = nope if split_norm else hidden
    eps = 1e-5
    x = torch.randn(1, rows, hidden, dtype=torch.bfloat16, device="cuda")
    w = torch.randn(norm_dim, dtype=torch.bfloat16, device="cuda").abs() + 0.5
    ang = torch.rand(1, rows, rope_dim // 2, device="cuda", dtype=torch.float32) * 6.28
    freqs = torch.complex(ang.cos(), ang.sin())

    freqs_real = torch.view_as_real(freqs).reshape(-1, freqs.shape[-1], 2)
    assert is_fused_dspark_rmsnorm_rope_supported(x, w, freqs_real, 1, rope_dim, norm_dim)

    got = _rmsnorm_rope_batched(x, w, eps, rope_dim, freqs, norm_dim=norm_dim)

    head = x[..., :norm_dim]
    normed = _rmsnorm(head, w, eps)
    ref = torch.cat([normed, x[..., norm_dim:]], dim=-1) if split_norm else normed
    xc = torch.view_as_complex(ref[..., nope:].float().unflatten(-1, (-1, 2)))
    rot = torch.view_as_real(xc * freqs.view(1, rows, 1, rope_dim // 2).squeeze(2)).flatten(-2)
    ref = torch.cat([ref[..., :nope], rot.to(ref.dtype)], dim=-1)

    torch.testing.assert_close(got.float(), ref.float(), atol=2e-2, rtol=2e-2)


# One row flattens to a compact [1, 576] view, so it takes the compact-row kernel.
@pytest.mark.parametrize("rows", [1, 16])
def test_fused_dspark_rmsnorm_rope_reads_mla_layer_slice_in_place(rows):
    """The MLA drafter passes each layer's slice of one fused GEMM output.

    ``latent[:, layer]`` has row stride ``layers * 576``. The fused path must
    read it with the row-strided kernel and match a compact copy bitwise.
    """
    from tensorrt_llm._torch.custom_ops.dspark_rmsnorm_rope_custom_op import (
        _compile_fused_dspark_rmsnorm_rope,
        is_fused_dspark_rmsnorm_rope_supported,
    )
    from tensorrt_llm._torch.models.modeling_dspark import _rmsnorm_rope_batched

    torch.manual_seed(rows)
    layers, hidden, rope_dim = 3, 576, 64
    norm_dim = hidden - rope_dim
    eps = 1e-5
    latent = torch.randn(rows, layers, hidden, dtype=torch.bfloat16, device="cuda")
    w = torch.randn(norm_dim, dtype=torch.bfloat16, device="cuda").abs() + 0.5
    ang = torch.rand(1, rows, rope_dim // 2, device="cuda", dtype=torch.float32) * 6.28
    freqs = torch.complex(ang.cos(), ang.sin())
    x = latent[:, 1].unsqueeze(0)
    compact = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    compact.copy_(x)

    assert x.stride(1) == layers * hidden
    freqs_real = torch.view_as_real(freqs).reshape(-1, freqs.shape[-1], 2)
    assert is_fused_dspark_rmsnorm_rope_supported(x, w, freqs_real, 1, rope_dim, norm_dim)
    _compile_fused_dspark_rmsnorm_rope.cache_clear()
    got = _rmsnorm_rope_batched(x, w, eps, rope_dim, freqs, norm_dim=norm_dim)
    expected = _rmsnorm_rope_batched(compact, w, eps, rope_dim, freqs, norm_dim=norm_dim)

    # With several rows, the slice and the compact copy each compile their own row
    # layout. With one row, both use the compact-row kernel.
    assert _compile_fused_dspark_rmsnorm_rope.cache_info().misses == (1 if rows == 1 else 2)
    torch.testing.assert_close(got, expected, rtol=0, atol=0)


def test_fused_dspark_rmsnorm_rope_accepts_no_weight() -> None:
    """A gain-less call may pass None, and must match passing an ignored weight.

    The kernel is compiled with apply_weight=False, so the weight operand is not
    in its signature at all; None is the only thing a caller without a norm gain
    should have to produce. Asserting equality against a real-but-ignored weight
    is what catches a compile wrapper that silently starts applying it.
    """
    from tensorrt_llm._torch.custom_ops.dspark_rmsnorm_rope_custom_op import (
        cute_dsl_dspark_rmsnorm_rope,
        is_fused_dspark_rmsnorm_rope_supported,
    )

    x, weight, freqs = _make_inputs(2, 5, 512, 64, 1, seed=11)
    args = (1, 64, 1e-6, False, True, False)

    assert is_fused_dspark_rmsnorm_rope_supported(x, None, freqs, 1, 64)
    without = cute_dsl_dspark_rmsnorm_rope(x, None, freqs, *args)
    with_ignored = cute_dsl_dspark_rmsnorm_rope(x, weight, freqs, *args)
    expected = _reference(x, weight, freqs, *args)

    torch.testing.assert_close(without, with_ignored, rtol=0, atol=0)
    torch.testing.assert_close(without, expected, rtol=2e-2, atol=2e-2)


def test_fused_dspark_rmsnorm_rope_rejects_missing_weight() -> None:
    from tensorrt_llm._torch.custom_ops.dspark_rmsnorm_rope_custom_op import (
        cute_dsl_dspark_rmsnorm_rope,
    )

    x, _, freqs = _make_inputs(2, 5, 512, 64, 1, seed=12)
    with pytest.raises(ValueError, match="needs a weight when apply_weight is set"):
        cute_dsl_dspark_rmsnorm_rope(x, None, freqs, 1, 64, 1e-6, True, True, False)


@pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() != 107 or not IS_CUTLASS_DSL_AVAILABLE,
    reason="the SM107 NVRTC draft-block kernel against the CuTe DSL op",
)
@pytest.mark.parametrize("block", [1, 5, 8])
def test_sm107_draft_block_matches_the_cute_op(block):
    """The attention-TP draft's SM107 draft-block RMSNorm + RoPE: the CuTe DSL op's rows within one BF16 rounding (its
    sum of squares runs in another order), zero padding rows, the same bits eagerly and replayed from a CUDA graph."""
    from tensorrt_llm._torch.attention.kernels.blackwell.dspark.rmsnorm_rope_fused_sm107 import (
        dspark_draft_block_sm107,
    )
    from tensorrt_llm._torch.custom_ops.dspark_rmsnorm_rope_custom_op import (
        cute_dsl_dspark_rmsnorm_rope_draft_block,
    )

    g = 3
    torch.manual_seed(block)
    x = (torch.randn(g, block, 512, device="cuda") * 3).bfloat16()
    weight = (1 + 0.1 * torch.randn(512, device="cuda")).bfloat16()
    angle = torch.rand(g * block, 32, device="cuda") * 6.283
    freqs = torch.stack([angle.cos(), angle.sin()], dim=-1).contiguous()
    got = dspark_draft_block_sm107(x, weight, freqs, 1e-6)
    want = cute_dsl_dspark_rmsnorm_rope_draft_block(x, weight, freqs, 1e-6)
    assert got is not None and got.shape == want.shape == (g, 8, 512)
    assert torch.count_nonzero(got[:, block:]) == 0
    ga = got[:, :block].contiguous().view(torch.int16).to(torch.int32)
    wa = want[:, :block].contiguous().view(torch.int16).to(torch.int32)
    # the monotone integer order of BF16 bit patterns: neighbours differ by one
    ga = torch.where(ga < 0, -32768 - ga, ga)
    wa = torch.where(wa < 0, -32768 - wa, wa)
    assert int((ga - wa).abs().max()) <= 1
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = dspark_draft_block_sm107(x, weight, freqs, 1e-6)
    x.copy_((torch.randn_like(x.float()) * 3).bfloat16())
    graph.replay()
    assert torch.equal(captured, dspark_draft_block_sm107(x, weight, freqs, 1e-6))
