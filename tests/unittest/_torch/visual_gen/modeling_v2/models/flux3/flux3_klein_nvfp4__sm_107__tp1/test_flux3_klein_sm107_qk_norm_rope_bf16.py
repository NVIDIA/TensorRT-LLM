# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU tests of the sm_107 target's Triton BF16 QK RMSNorm + RoPE op
(``ops/qk_norm_rope_bf16.py``) on the FLUX.3 shapes (24 heads of 128, the FLUX RoPE tables).

* Some RoPE contraction form is bitwise ``fused_dit_qk_norm_rope`` in the even and in the odd
  outputs, and V stays untouched.
* The op, from a process-start state (it picks its forms on the first call), is bitwise the
  CUDA op at the image (16384), single-block (16464, 16896) and edge row counts, on several
  data ranges; the second call launches the Triton kernel and not the CUDA op.
* The op and the CUDA op it replaces are both within one band of the same FP64 reference
  (RMSNorm and RoPE in FP64, one rounding to BF16).
* Fallbacks, bitwise the CUDA op and without a Triton launch: fewer than ``MIN_ROWS`` rows, a
  head count the tile does not divide, a disabled kernel, a self-check with no bitwise form,
  a failed launch, and a CUDA graph capture before the forms are chosen.
* Under ``torch.compile(fullgraph=True)`` the op traces (no graph break) and stays bitwise.
* ``torch.library.opcheck`` (schema and fake tensor).

SM107 only (skipped on other GPUs).
"""

import pytest
import torch

from tensorrt_llm._torch.visual_gen.modeling_v2.models.flux3.flux3_klein_nvfp4__sm_107__tp1.ops import (  # noqa: E501
    OP_NAMESPACE,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.flux3.flux3_klein_nvfp4__sm_107__tp1.ops import (  # noqa: E501
    qk_norm_rope_bf16 as qk,
)
from tensorrt_llm._torch.visual_gen.models.flux.pos_embed_flux import FluxPosEmbed
from tensorrt_llm._torch.visual_gen.models.flux3.pipeline_flux3 import (
    _prepare_image_ids,
    _prepare_text_ids,
)

__extra_import_path__ = ["~/tests/unittest/_torch/visual_gen/modeling_v2"]
from _vg_nvfp4_operands import assert_bf16_band  # noqa: E402

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
    reason="The FLUX.3-klein NVFP4 sm_107 Modeling V2 target runs on sm_107",
)

DEV = "cuda"
HEADS = 24
EPS = 1e-6
#: Text tokens of the single blocks (FLUX.3 2048 x 2048: 16384 image tokens).
SHAPES = {"image": (128, 0), "single": (128, 80), "single-512": (128, 512)}
#: (scale, zero rows) of the QKV values.
DATA = {
    "randn": (1.0, False),
    "wide": (300.0, False),
    "narrow": (1e-3, False),
    "zeros": (1.0, True),
}
#: The band of both kernels against the FP64 reference: a fraction of elements may differ, each
#: by one BF16 ulp beyond an FP32 rounding allowance of the RoPE sum (cancellation).
MAX_FRAC = 1e-2
MAX_ULPS = 1


def _op():
    return getattr(torch.ops, OP_NAMESPACE).qk_norm_rope_bf16


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.int16)


def _rope(image_side: int, text: int):
    """FP32 cos, sin [S, 128] of FLUX.3's position ids (image tokens, then text tokens), as
    ``_bf16_attention_mlp`` passes them."""
    ids = [_prepare_image_ids(image_side, image_side, torch.device(DEV))]
    if text:
        ids.append(_prepare_text_ids(text, torch.device(DEV)))
    ids = torch.cat(ids, dim=-2) if len(ids) > 1 else ids[0]
    cos, sin = FluxPosEmbed(theta=10000, axes_dim=[32, 32, 32, 32])(ids)
    cos, sin = cos.reshape(-1, 128).contiguous(), sin.reshape(-1, 128).contiguous()
    assert cos.dtype == sin.dtype == torch.float32
    return cos, sin


def _inputs(rows: int, data: str, seed: int, heads: int = HEADS):
    scale, zero_rows = DATA[data]
    g = torch.Generator(device=DEV).manual_seed(seed)
    qkv = (torch.randn(rows, 3 * heads * 128, generator=g, device=DEV) * scale).to(torch.bfloat16)
    if zero_rows:
        qkv[::7] = 0
    norm_q = (1 + 0.1 * torch.randn(128, generator=g, device=DEV)).to(torch.bfloat16)
    norm_k = (1 + 0.1 * torch.randn(128, generator=g, device=DEV)).to(torch.bfloat16)
    return qkv, norm_q, norm_k


def _table_rows(rows: int, seed: int):
    """FP32 cos, sin [rows, 128] cut from the 2048 x 2048 single-block tables."""
    cos, sin = _rope(128, 512)
    index = torch.randperm(cos.shape[0], device=DEV, generator=_gen(seed))[:rows]
    return cos[index].contiguous(), sin[index].contiguous()


def _gen(seed: int) -> torch.Generator:
    return torch.Generator(device=DEV).manual_seed(seed)


def _cuda_op(qkv, norm_q, norm_k, cos, sin, heads: int = HEADS) -> torch.Tensor:
    out = qkv.clone()
    qk._stock(out, norm_q, norm_k, cos, sin, heads, EPS)
    return out


class _Calls:
    def __init__(self, fn):
        self.fn = fn
        self.count = 0

    def __call__(self, *args, **kwargs):
        self.count += 1
        return self.fn(*args, **kwargs)


@pytest.fixture
def fresh_state(monkeypatch):
    """The op as at process start (forms not chosen, self-check on); restored afterwards."""
    for key, value in (
        ("self_check", True),
        ("modes", None),
        ("disabled", None),
        ("check", None),
        ("logged", False),
    ):
        monkeypatch.setitem(qk._STATE, key, value)
    return monkeypatch


# -- the RoPE contraction forms ----------------------------------------------------------------


@pytest.mark.parametrize("data", sorted(DATA))
def test_a_rope_form_is_bitwise_the_cuda_op(data) -> None:
    cos, sin = _rope(128, 80)
    qkv, norm_q, norm_k = _inputs(cos.shape[0], data, seed=1)
    before = qkv.clone()
    result = qk.compare_forms(qkv, norm_q, norm_k, cos, sin, HEADS, EPS)
    assert torch.equal(_bits(qkv), _bits(before)), "compare_forms changed its input"
    assert result["rows"] == cos.shape[0]
    assert result["v_untouched"], result
    assert result["even"] is not None and result["odd"] is not None, result


# -- the op against the CUDA op ----------------------------------------------------------------


@pytest.mark.parametrize("data", sorted(DATA))
@pytest.mark.parametrize("shape", sorted(SHAPES))
def test_op_is_bitwise_the_cuda_op(shape, data, fresh_state) -> None:
    cos, sin = _rope(*SHAPES[shape])
    qkv, norm_q, norm_k = _inputs(cos.shape[0], data, seed=2)
    expected = _cuda_op(qkv, norm_q, norm_k, cos, sin)
    out = qkv.clone()
    _op()(out, norm_q, norm_k, cos, sin, HEADS, EPS)  # picks the forms, then launches Triton
    assert qk._STATE["disabled"] is None, qk._STATE["disabled"]
    assert qk._STATE["modes"] is not None
    assert torch.equal(_bits(out), _bits(expected))

    launch, stock = _Calls(qk._launch), _Calls(qk._stock)
    fresh_state.setattr(qk, "_launch", launch)
    fresh_state.setattr(qk, "_stock", stock)
    out = qkv.clone()
    _op()(out, norm_q, norm_k, cos, sin, HEADS, EPS)
    assert launch.count == 1 and stock.count == 0
    assert torch.equal(_bits(out), _bits(expected))


@pytest.mark.parametrize("rows", [1024, 1025, 4097])
def test_op_is_bitwise_the_cuda_op_at_edge_rows(rows, fresh_state) -> None:
    """``MIN_ROWS`` itself, and odd counts (a partial last token tile)."""
    cos, sin = _table_rows(rows, seed=rows)
    qkv, norm_q, norm_k = _inputs(rows, "randn", seed=rows)
    expected = _cuda_op(qkv, norm_q, norm_k, cos, sin)
    launch = _Calls(qk._launch)
    fresh_state.setattr(qk, "_launch", launch)
    out = qkv.clone()
    _op()(out, norm_q, norm_k, cos, sin, HEADS, EPS)
    assert launch.count >= 1 and qk._STATE["disabled"] is None
    assert torch.equal(_bits(out), _bits(expected))


# -- both kernels against one FP64 reference ---------------------------------------------------


def _fp64_reference(qkv, norm_q, norm_k, cos, sin, heads: int = HEADS):
    """(BF16 result, FP32 per-element allowance): per-head RMSNorm of q and k and interleaved
    RoPE in FP64, rounded once to BF16; V as given. The allowance is 2^-20 of the magnitude of
    each RoPE output's two products (an FP32 evaluation error bound with margin)."""
    rows = qkv.shape[0]
    qk_width = 2 * heads * 128
    x = qkv[:, :qk_width].double().view(rows, 2 * heads, 128)
    weight = torch.stack([norm_q.double()] * heads + [norm_k.double()] * heads)  # [2H, 128]
    r = torch.rsqrt(x.square().mean(-1, keepdim=True) + EPS)
    y = x * r * weight
    y0, y1 = y[..., 0::2], y[..., 1::2]
    c, s = cos.double().view(rows, 1, 128), sin.double().view(rows, 1, 128)
    c0, c1, s0, s1 = c[..., 0::2], c[..., 1::2], s[..., 0::2], s[..., 1::2]
    even = y0 * c0 - y1 * s0
    odd = y1 * c1 + y0 * s1
    out = torch.stack([even, odd], dim=-1).reshape(rows, qk_width)
    bound = torch.stack([(y0 * c0).abs() + (y1 * s0).abs(), (y1 * c1).abs() + (y0 * s1).abs()])
    bound = bound.permute(1, 2, 3, 0).reshape(rows, qk_width) * 2.0**-20
    ref = qkv.clone()
    ref[:, :qk_width] = out.to(torch.bfloat16)
    tol = torch.zeros(qkv.shape, dtype=torch.float32, device=qkv.device)
    tol[:, :qk_width] = bound.float()
    return ref, tol


@pytest.mark.parametrize("data", sorted(DATA))
def test_op_and_cuda_op_are_in_the_fp64_band(data, fresh_state) -> None:
    cos, sin = _rope(128, 80)
    qkv, norm_q, norm_k = _inputs(cos.shape[0], data, seed=3)
    ref, tol = _fp64_reference(qkv, norm_q, norm_k, cos, sin)
    qk_width = 2 * HEADS * 128
    out = qkv.clone()
    _op()(out, norm_q, norm_k, cos, sin, HEADS, EPS)
    assert qk._STATE["disabled"] is None, qk._STATE["disabled"]
    cuda = _cuda_op(qkv, norm_q, norm_k, cos, sin)
    for name, result in (("triton", out), ("cuda op", cuda)):
        assert torch.equal(_bits(result[:, qk_width:]), _bits(qkv[:, qk_width:])), name
        assert_bf16_band(result, ref, MAX_FRAC, max_ulps=MAX_ULPS, abs_tol=tol)


# -- fallbacks -----------------------------------------------------------------------------------


def _assert_cuda_op_only(fresh_state, qkv, norm_q, norm_k, cos, sin, heads: int = HEADS) -> None:
    expected = _cuda_op(qkv, norm_q, norm_k, cos, sin, heads)
    launch = _Calls(qk._launch)
    fresh_state.setattr(qk, "_launch", launch)
    out = qkv.clone()
    _op()(out, norm_q, norm_k, cos, sin, heads, EPS)
    assert launch.count == 0
    assert torch.equal(_bits(out), _bits(expected))


def test_fewer_than_min_rows_run_the_cuda_op(fresh_state) -> None:
    rows = qk.MIN_ROWS - 1
    cos, sin = _table_rows(rows, seed=5)
    _assert_cuda_op_only(fresh_state, *_inputs(rows, "randn", seed=5), cos, sin)
    assert qk._STATE["modes"] is None


def test_untiled_head_count_runs_the_cuda_op(fresh_state) -> None:
    cos, sin = _table_rows(2048, seed=6)
    _assert_cuda_op_only(fresh_state, *_inputs(2048, "randn", seed=6, heads=4), cos, sin, heads=4)


def test_disabled_kernel_runs_the_cuda_op(fresh_state) -> None:
    fresh_state.setitem(qk._STATE, "disabled", "disabled by the test")
    cos, sin = _table_rows(2048, seed=7)
    _assert_cuda_op_only(fresh_state, *_inputs(2048, "randn", seed=7), cos, sin)


def test_self_check_without_a_bitwise_form_disables_the_kernel(fresh_state) -> None:
    def no_form(*_args, **_kwargs):
        return {"rows": 1, "even": None, "odd": 0, "v_untouched": True, "mismatches": {}}

    fresh_state.setattr(qk, "compare_forms", no_form)
    cos, sin = _table_rows(2048, seed=8)
    _assert_cuda_op_only(fresh_state, *_inputs(2048, "randn", seed=8), cos, sin)
    assert "no RoPE contraction form" in qk._STATE["disabled"]


def test_failed_launch_disables_the_kernel(fresh_state) -> None:
    fresh_state.setitem(qk._STATE, "modes", (0, 0))
    cos, sin = _table_rows(2048, seed=9)
    qkv, norm_q, norm_k = _inputs(2048, "randn", seed=9)
    expected = _cuda_op(qkv, norm_q, norm_k, cos, sin)

    def broken(*_args, **_kwargs):
        raise RuntimeError("launch failed (test)")

    fresh_state.setattr(qk, "_launch", broken)
    out = qkv.clone()
    _op()(out, norm_q, norm_k, cos, sin, HEADS, EPS)
    assert "launch failed (test)" in qk._STATE["disabled"]
    assert torch.equal(_bits(out), _bits(expected))


def test_capture_before_the_forms_are_chosen_runs_the_cuda_op(fresh_state) -> None:
    cos, sin = _table_rows(2048, seed=10)
    qkv, norm_q, norm_k = _inputs(2048, "randn", seed=10)
    expected = _cuda_op(qkv, norm_q, norm_k, cos, sin)
    out = qkv.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _op()(out, norm_q, norm_k, cos, sin, HEADS, EPS)
    assert qk._STATE["modes"] is None, "the op chose its forms during a capture"
    out.copy_(qkv)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(_bits(out), _bits(expected))


# -- torch.compile and opcheck -----------------------------------------------------------------


def test_compiled_call_is_bitwise_the_cuda_op(fresh_state) -> None:
    def block(qkv, norm_q, norm_k, cos, sin):
        qkv = qkv.clone()
        _op()(qkv, norm_q, norm_k, cos, sin, HEADS, EPS)
        return qkv

    compiled = torch.compile(block, fullgraph=True, dynamic=True)
    for rows in (2048, 80):
        cos, sin = _table_rows(rows, seed=rows)
        qkv, norm_q, norm_k = _inputs(rows, "randn", seed=rows)
        expected = _cuda_op(qkv, norm_q, norm_k, cos, sin)
        assert torch.equal(_bits(compiled(qkv, norm_q, norm_k, cos, sin)), _bits(expected)), rows


@pytest.mark.parametrize("rows", [2048, 80])
def test_opcheck(rows, fresh_state) -> None:
    cos, sin = _table_rows(rows, seed=11)
    qkv, norm_q, norm_k = _inputs(rows, "randn", seed=11)
    torch.library.opcheck(
        _op().default,
        (qkv, norm_q, norm_k, cos, sin, HEADS, EPS),
        test_utils=("test_schema", "test_faketensor"),
    )
