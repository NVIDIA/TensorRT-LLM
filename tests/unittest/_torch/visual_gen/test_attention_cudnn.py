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

import os

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.attention.backends.interface import PredefinedAttentionMask
from tensorrt_llm._torch.utils import unswizzle_sf
from tensorrt_llm._torch.visual_gen.attention.backends import create_attention
from tensorrt_llm._torch.visual_gen.attention.backends import cudnn as cudnn_backend
from tensorrt_llm._torch.visual_gen.attention.backends.cudnn import (
    CuDNNAttention,
    _quantize_mxfp8_qk,
    _quantize_mxfp8_v,
)
from tensorrt_llm._torch.visual_gen.attention.backends.interface import (
    AttentionTensorLayout,
    as_fused_qkv,
    is_fused_qkv,
)
from tensorrt_llm.visual_gen.args import AttentionConfig, QuantAttentionConfig

# Quantization dtype -> quant_attention_config accepted by AttentionConfig.
QUANT_CONFIGS = {
    None: None,
    "fp8": QuantAttentionConfig(qk_dtype="fp8", v_dtype="fp8"),
    "mxfp8": QuantAttentionConfig(qk_dtype="mxfp8", v_dtype="mxfp8"),
}

# (name, batch, num_heads, num_kv_heads, seq_len_q, seq_len_kv, head_dim)
SHAPES = [
    ("mha", 2, 8, 8, 512, 512, 128),
    ("gqa", 1, 16, 4, 1024, 1024, 128),
    ("mqa", 1, 16, 1, 256, 256, 64),
    ("cross_gqa", 1, 8, 2, 512, 333, 128),
]

# Cosine similarity against an FP32 reference. The quantized dtypes are bounded by
# the FP8 P*V GEMM that cuDNN performs internally on both quantized paths.
MIN_COSINE = {None: 0.9999, "fp8": 0.995, "mxfp8": 0.995}


def _require_cudnn(quant_dtype: str | None) -> None:
    if not torch.cuda.is_available():
        pytest.skip("cuDNN attention backend requires CUDA.")
    if quant_dtype is not None and torch.cuda.get_device_capability()[0] < 10:
        pytest.skip("cuDNN FP8/MXFP8 SDPA requires a Blackwell-class GPU (sm100+).")
    if quant_dtype is not None and torch.cuda.get_device_capability()[0] == 12:
        if torch.cuda.get_device_capability()[1] != 0:
            pytest.skip("cuDNN quantized SDPA is not supported on SM12x other than SM120.")
        if quant_dtype == "mxfp8":
            pytest.skip("cuDNN MXFP8 SDPA is not validated on SM120; only per-tensor FP8 is.")


def _make_qkv(batch, num_heads, num_kv_heads, seq_q, seq_kv, head_dim, device):
    torch.manual_seed(0)
    q = torch.randn(batch, seq_q, num_heads, head_dim, device=device, dtype=torch.bfloat16)
    k = torch.randn(batch, seq_kv, num_kv_heads, head_dim, device=device, dtype=torch.bfloat16)
    v = torch.randn(batch, seq_kv, num_kv_heads, head_dim, device=device, dtype=torch.bfloat16)
    return q, k, v


def _reference(q, k, v, is_causal):
    """FP32 SDPA reference plus its log-sum-exp."""
    q, k, v = (t.transpose(1, 2) for t in (q, k, v))
    num_heads, num_kv_heads = q.shape[1], k.shape[1]
    out = F.scaled_dot_product_attention(
        q.float(), k.float(), v.float(), is_causal=is_causal, enable_gqa=num_heads != num_kv_heads
    )
    k_rep = k.float().repeat_interleave(num_heads // num_kv_heads, dim=1)
    logits = (q.float() @ k_rep.transpose(-1, -2)) * q.shape[-1] ** -0.5
    if is_causal:
        seq_q, seq_kv = q.shape[2], k.shape[2]
        causal_mask = torch.ones(seq_q, seq_kv, device=q.device, dtype=torch.bool)
        logits = logits.masked_fill(causal_mask.triu(seq_kv - seq_q + 1), float("-inf"))
    return out.transpose(1, 2), torch.logsumexp(logits, dim=-1)


@pytest.mark.parametrize("quant_dtype", list(QUANT_CONFIGS), ids=["unquantized", "fp8", "mxfp8"])
@pytest.mark.parametrize("shape", SHAPES, ids=[s[0] for s in SHAPES])
@pytest.mark.parametrize("is_causal", [False, True])
def test_cudnn_attention(quant_dtype, shape, is_causal):
    """Output and LSE match an FP32 SDPA reference for every quantization mode and mask."""
    _require_cudnn(quant_dtype)
    _, batch, num_heads, num_kv_heads, seq_q, seq_kv, head_dim = shape
    if is_causal and seq_q != seq_kv:
        pytest.skip("Causal masking is only meaningful for self attention.")

    device = torch.device("cuda")
    q, k, v = _make_qkv(batch, num_heads, num_kv_heads, seq_q, seq_kv, head_dim, device)
    attention = CuDNNAttention(
        num_heads=num_heads,
        head_dim=head_dim,
        num_kv_heads=num_kv_heads,
        dtype=torch.bfloat16,
        quant_attention_config=QUANT_CONFIGS[quant_dtype],
    )
    assert attention.quant_dtype == quant_dtype
    mask = PredefinedAttentionMask.CAUSAL if is_causal else PredefinedAttentionMask.FULL
    output, lse = attention.forward_with_lse(q, k, v, attention_mask=mask)

    ref_out, ref_lse = _reference(q, k, v, is_causal)
    assert output.shape == (batch, seq_q, num_heads, head_dim)
    assert output.dtype == torch.bfloat16
    assert lse.shape == (batch, num_heads, seq_q)

    cosine = F.cosine_similarity(output.float().flatten(), ref_out.flatten(), dim=0).item()
    assert cosine > MIN_COSINE[quant_dtype], (
        f"quant_dtype={quant_dtype!r}: cosine similarity {cosine} too low"
    )
    # LSE is computed in FP32 by cuDNN in all modes; only the quantized logits differ.
    torch.testing.assert_close(
        lse, ref_lse, atol=0.5 if quant_dtype is not None else 1e-2, rtol=0.0
    )


@pytest.mark.parametrize("seq_len", [128, 1000])
@pytest.mark.parametrize("head_dim", [32, 64, 128])
def test_mxfp8_scale_factor_layout_roundtrip(seq_len, head_dim):
    """Dequantizing with cuDNN's documented layout reproduces the input tensor.

    Guards the two scale-factor layouts the MXFP8 mode relies on: Q/K block along
    the head dim (``[B, H, S_padded, D_scale]``, ``stride[3] == 1``) and V blocks
    along the sequence dim (``[B, H, S_scale, D_padded]``, ``stride[2] == 1``).
    Both come out of ``torch.ops.trtllm.mxfp8_quantize``'s swizzled (``F8_128x4``)
    buffer, so a layout regression shows up here rather than as a silent accuracy
    loss inside cuDNN.
    """
    _require_cudnn("mxfp8")
    device = torch.device("cuda")
    batch, num_heads = 2, 3
    torch.manual_seed(0)

    def dequant_e8m0(scale_factors):
        return torch.exp2(scale_factors.float() - 127.0)

    # Block-aligned dynamic range: a wrong scale mapping cannot average out.
    channel_gain = 10.0 ** (torch.arange(head_dim, device=device) // 32 % 7 - 3)
    x_qk = (
        torch.randn(batch, num_heads, seq_len, head_dim, device=device) * channel_gain
    ).bfloat16()
    x_q, scale_factors = _quantize_mxfp8_qk(x_qk)
    seq_padded, d_scale = scale_factors.shape[2], scale_factors.shape[3]
    linear_sf = unswizzle_sf(
        scale_factors.reshape(-1), batch * num_heads * seq_padded, d_scale * 32, 32
    ).view(batch, num_heads, seq_padded, d_scale)[:, :, :seq_len, : head_dim // 32]
    dequantized = x_q.float() * dequant_e8m0(linear_sf).repeat_interleave(32, dim=-1)
    rel_err = ((dequantized - x_qk.float()).norm() / x_qk.float().norm()).item()
    assert rel_err < 0.05, f"Q/K MXFP8 round-trip error {rel_err} exceeds e4m3 block noise"

    token_gain = (10.0 ** (torch.arange(seq_len, device=device) // 32 % 7 - 3)).view(seq_len, 1)
    x_v = (torch.randn(batch, num_heads, seq_len, head_dim, device=device) * token_gain).bfloat16()
    v_q, v_sf = _quantize_mxfp8_v(x_v)
    s_scale, d_padded = v_sf.shape[2], v_sf.shape[3]
    assert v_sf.stride(2) == 1, "cuDNN requires descale_v to have a contiguous S-scale dimension"
    linear_v_sf = unswizzle_sf(
        v_sf.permute(0, 1, 3, 2).reshape(-1), batch * num_heads * d_padded, s_scale * 32, 32
    ).view(batch, num_heads, d_padded, s_scale)[:, :, :head_dim, :]
    v_scale = dequant_e8m0(linear_v_sf).repeat_interleave(32, dim=-1)[..., :seq_len]
    dequantized_v = v_q.float() * v_scale.permute(0, 1, 3, 2)
    rel_err_v = ((dequantized_v - x_v.float()).norm() / x_v.float().norm()).item()
    assert rel_err_v < 0.05, f"V MXFP8 round-trip error {rel_err_v} exceeds e4m3 block noise"


def test_cudnn_graph_cache_reuses_plans():
    """Repeated calls with the same geometry reuse one compiled graph."""
    _require_cudnn(None)
    device = torch.device("cuda")
    q, k, v = _make_qkv(1, 4, 4, 256, 256, 64, device)
    attention = CuDNNAttention(num_heads=4, head_dim=64, dtype=torch.bfloat16)

    CuDNNAttention.clear_graph_cache()
    attention.forward(q, k, v)
    assert len(CuDNNAttention._graph_cache) == 1
    attention.forward(q, k, v)
    assert len(CuDNNAttention._graph_cache) == 1
    # A different mask needs its own plan.
    attention.forward(q, k, v, attention_mask=PredefinedAttentionMask.CAUSAL)
    assert len(CuDNNAttention._graph_cache) == 2


def test_cudnn_backend_wires_validated_quant_dtype():
    """create_attention("CUDNN") wires the validated quantization dtype into the backend."""
    _require_cudnn("mxfp8")
    attention = create_attention(
        backend="CUDNN",
        layer_idx=0,
        num_heads=8,
        head_dim=128,
        num_kv_heads=8,
        dtype=torch.bfloat16,
        attention_config=AttentionConfig(
            backend="CUDNN", quant_attention_config=QUANT_CONFIGS["mxfp8"]
        ),
    )
    assert isinstance(attention, CuDNNAttention)
    assert attention.quant_dtype == "mxfp8"
    assert attention.preferred_layout == AttentionTensorLayout.NHD
    assert attention.support_lse() and not attention.support_fused_qkv()


FROST_ENV = "CUDNN_FRONTEND_ENABLE_FROST_ENGINES"


def test_cudnn_sm120_rejects_mxfp8(monkeypatch):
    """Only per-tensor FP8 is supported on SM120; MXFP8 is rejected up front (no GPU needed)."""
    monkeypatch.setattr(cudnn_backend, "get_sm_version", lambda: 120)
    with pytest.raises(RuntimeError, match="only supports fp8"):
        CuDNNAttention.check_hardware_compatibility(torch.device("cpu"), "mxfp8")


@pytest.mark.parametrize("value", ["0", "false", "", "off"])
def test_cudnn_sm120_fp8_rejects_disabled_frost(monkeypatch, value):
    """An explicit disable of the FROST engines names the cause instead of failing at build."""
    monkeypatch.setattr(cudnn_backend, "get_sm_version", lambda: 120)
    monkeypatch.setenv(FROST_ENV, value)
    with pytest.raises(RuntimeError, match=FROST_ENV):
        CuDNNAttention.check_hardware_compatibility(torch.device("cpu"), "fp8")
    assert os.environ[FROST_ENV] == value


@pytest.mark.parametrize("value", ["1", "true", "ON"])
def test_cudnn_sm120_fp8_accepts_enabled_frost(monkeypatch, value):
    monkeypatch.setattr(cudnn_backend, "get_sm_version", lambda: 120)
    monkeypatch.setenv(FROST_ENV, value)
    CuDNNAttention.check_hardware_compatibility(torch.device("cpu"), "fp8")
    assert os.environ[FROST_ENV] == value


def test_cudnn_sm120_check_does_not_set_frost_env(monkeypatch):
    """The compatibility check must not leave the opt-in set for the rest of the process."""
    monkeypatch.setattr(cudnn_backend, "get_sm_version", lambda: 120)
    # Record the original state first so teardown restores it even if it was absent.
    monkeypatch.setenv(FROST_ENV, "1")
    monkeypatch.delenv(FROST_ENV)
    CuDNNAttention.check_hardware_compatibility(torch.device("cpu"), "fp8")
    assert FROST_ENV not in os.environ


@pytest.mark.parametrize(
    "preset,inside,after",
    [(None, "1", None), ("0", "0", "0"), ("1", "1", "1")],
    ids=["unset", "explicit_0", "explicit_1"],
)
def test_cudnn_frost_engines_offered_is_scoped(monkeypatch, preset, inside, after):
    """The FROST opt-in is set only while the graph builds; a user value is never changed."""
    monkeypatch.setenv(FROST_ENV, "0")  # records the original state for teardown
    if preset is None:
        monkeypatch.delenv(FROST_ENV)
    else:
        monkeypatch.setenv(FROST_ENV, preset)
    with cudnn_backend._frost_engines_offered():
        assert os.environ.get(FROST_ENV) == inside
    assert os.environ.get(FROST_ENV) == after


def test_cudnn_frost_engines_restored_when_build_fails(monkeypatch):
    monkeypatch.setenv(FROST_ENV, "0")
    monkeypatch.delenv(FROST_ENV)
    with pytest.raises(ValueError):
        with cudnn_backend._frost_engines_offered():
            raise ValueError("graph build failed")
    assert FROST_ENV not in os.environ


@pytest.mark.parametrize("num_kv_heads", [8, 2], ids=["mha", "gqa"])
def test_cudnn_fp8_attention_with_fused_qkv(num_kv_heads):
    """Packed Q/K/V are quantized through the shared-scale path; separate ones are not.

    The shared scale shifts the output slightly, so the two paths are compared at the
    suite's FP8 tolerance rather than for equality.
    """
    _require_cudnn("fp8")
    device = torch.device("cuda")
    batch, num_heads, seq_len, head_dim = 1, 8, 256, 64
    q_dim, kv_dim = num_heads * head_dim, num_kv_heads * head_dim

    # Q/K/V as views into one buffer, the way get_qkv splits under FUSE_QKV.
    torch.manual_seed(0)
    qkv = torch.randn(batch, seq_len, q_dim + 2 * kv_dim, device=device, dtype=torch.bfloat16)
    q, k, v = (
        x.view(batch, seq_len, -1, head_dim) for x in qkv.split([q_dim, kv_dim, kv_dim], dim=-1)
    )

    assert is_fused_qkv(q, k, v)
    fused_qkv = as_fused_qkv(q, k, v)
    assert fused_qkv.data_ptr() == qkv.data_ptr(), "fused view must alias, not copy"
    torch.testing.assert_close(fused_qkv, qkv, atol=0.0, rtol=0.0)

    # Cloning breaks the shared storage, so equal values take the per-tensor path.
    separate = tuple(x.contiguous() for x in (q, k, v))
    assert not is_fused_qkv(*separate)

    attention = CuDNNAttention(
        num_heads=num_heads,
        head_dim=head_dim,
        num_kv_heads=num_kv_heads,
        dtype=torch.bfloat16,
        quant_attention_config=QUANT_CONFIGS["fp8"],
    )
    fused_out = attention.forward(q, k, v)
    separate_out = attention.forward(*separate)
    ref_out, _ = _reference(q, k, v, is_causal=False)

    for what, a, b in (
        ("fused vs reference", fused_out.float(), ref_out),
        ("separate vs reference", separate_out.float(), ref_out),
        ("fused vs separate", fused_out.float(), separate_out.float()),
    ):
        cosine = F.cosine_similarity(a.flatten(), b.flatten(), dim=0).item()
        assert cosine > MIN_COSINE["fp8"], f"{what}: cosine similarity {cosine} too low"


@pytest.mark.cpu_only
def test_cudnn_graph_cache_evicts_lru_beyond_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    from contextlib import nullcontext
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class _Shape:
        tag: str
        num_pages: int = 0

    CuDNNAttention.clear_graph_cache()
    monkeypatch.setattr(CuDNNAttention, "_MAX_GRAPH_CACHE_ENTRIES", 2)
    monkeypatch.setattr(
        CuDNNAttention, "check_hardware_compatibility", classmethod(lambda cls, *a: None)
    )
    monkeypatch.setattr(torch.cuda, "device", lambda _idx: nullcontext())
    built: list[str] = []

    def _fake_build(
        quant_dtype: str | None,
        shape: _Shape,
        is_causal: bool,
        sm_scale: float,
        out_dtype: torch.dtype,
        with_lse: bool,
    ) -> str:
        built.append(shape.tag)
        return f"bundle:{shape.tag}"

    monkeypatch.setattr(CuDNNAttention, "_build_graph", staticmethod(_fake_build))
    capturing = [False]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing[0])
    try:
        dev = torch.device("cuda", 0)
        s1, s2, s3, s4, s5, s6 = (
            _Shape("s1"),
            _Shape("s2"),
            _Shape("s3"),
            _Shape("s4"),
            _Shape("s5"),
            _Shape("s6"),
        )
        b1 = CuDNNAttention._get_or_build_graph(None, s1, False, 1.0, torch.bfloat16, False, dev)
        b2 = CuDNNAttention._get_or_build_graph(None, s2, False, 1.0, torch.bfloat16, False, dev)
        # Verify eager LRU refresh independently of capture protection:
        # touch s1 eagerly so s2 becomes LRU, then insert s3 and confirm s2 is evicted.
        assert (
            CuDNNAttention._get_or_build_graph(None, s1, False, 1.0, torch.bfloat16, False, dev)
            is b1
        )
        b3 = CuDNNAttention._get_or_build_graph(None, s3, False, 1.0, torch.bfloat16, False, dev)
        assert b2 == "bundle:s2" and b3 == "bundle:s3"
        assert len(CuDNNAttention._graph_cache) == 2
        assert {k[2].tag for k in CuDNNAttention._graph_cache} == {"s1", "s3"}
        # Pin s1 (cache hit) and s4 (cache miss); cap applies only to unpinned entries
        # (2 pinned + at most 2 unpinned = 4 total).
        capturing[0] = True
        assert (
            CuDNNAttention._get_or_build_graph(None, s1, False, 1.0, torch.bfloat16, False, dev)
            is b1
        )
        b4 = CuDNNAttention._get_or_build_graph(None, s4, False, 1.0, torch.bfloat16, False, dev)
        capturing[0] = False
        assert b4 == "bundle:s4"
        # Insert unpinned s5 and s6: oldest unpinned s3 is evicted while pinned s1, s4 remain.
        CuDNNAttention._get_or_build_graph(None, s5, False, 1.0, torch.bfloat16, False, dev)
        CuDNNAttention._get_or_build_graph(None, s6, False, 1.0, torch.bfloat16, False, dev)
        assert len(CuDNNAttention._graph_cache) == 4
        assert {k[2].tag for k in CuDNNAttention._graph_cache} == {"s1", "s4", "s5", "s6"}
        assert built == ["s1", "s2", "s3", "s4", "s5", "s6"]
    finally:
        CuDNNAttention.clear_graph_cache()


def test_cudnn_fp8_attention_static_fp8_io():
    """A pre-quantized e4m3 Q with a static descale, and an e4m3 output for a static-FP8 consumer."""
    _require_cudnn("fp8")
    device = torch.device("cuda")
    batch, num_heads, seq_q, seq_kv, head_dim = 2, 8, 1024, 512, 128
    q, k, v = _make_qkv(batch, num_heads, num_heads, seq_q, seq_kv, head_dim, device)
    attention = CuDNNAttention(
        num_heads=num_heads,
        head_dim=head_dim,
        dtype=torch.bfloat16,
        quant_attention_config=QUANT_CONFIGS["fp8"],
    )
    assert attention.accepts_static_fp8_io()
    ref, _ = _reference(q, k, v, is_causal=False)
    out_bf16 = attention.forward(q, k, v)

    # Static Q scale: twice the |Q| maximum, as a calibrated or bounded scale would leave headroom.
    q_descale = (2.0 * q.float().abs().amax() / 448.0).reshape(1)
    q8 = (q.float() / q_descale).to(torch.float8_e4m3fn)
    out_static_q = attention.forward(q8, k, v, q_descale=q_descale)
    assert out_static_q.dtype == torch.bfloat16
    assert F.cosine_similarity(out_static_q.float().flatten(), ref.float().flatten(), dim=0) > 0.995

    out_inv_scale = torch.full((1,), 100.0, device=device)
    out_fp8 = attention.forward(q, k, v, out_inv_scale=out_inv_scale)
    assert out_fp8.dtype == torch.float8_e4m3fn and out_fp8.shape == out_bf16.shape
    expected = (out_bf16.float() * out_inv_scale).clamp(-448, 448).to(torch.float8_e4m3fn)
    # One rounding instead of BF16 then FP8: rare one-step differences only.
    same = (out_fp8.view(torch.uint8) == expected.view(torch.uint8)).float().mean().item()
    assert same > 0.95, f"only {same:.4f} of FP8 bytes match"
    cosine = F.cosine_similarity(out_fp8.float().flatten(), expected.float().flatten(), dim=0)
    assert cosine > 0.9999

    # Both together, as the cross-attention with a static-FP8 to_out runs it.
    out_both = attention.forward(q8, k, v, q_descale=q_descale, out_inv_scale=out_inv_scale)
    expected = (out_static_q.float() * out_inv_scale).clamp(-448, 448).to(torch.float8_e4m3fn)
    assert out_both.dtype == torch.float8_e4m3fn
    same = (out_both.view(torch.uint8) == expected.view(torch.uint8)).float().mean().item()
    assert same > 0.95, f"only {same:.4f} of FP8 bytes match"


@pytest.mark.parametrize(
    "quant_dtype, case, error, match",
    [
        ("fp8", "bf16_q_with_descale", ValueError, "e4m3 q"),
        ("fp8", "descale_two_elements", ValueError, "single-element"),
        ("fp8", "out_scale_on_cpu", ValueError, "single-element"),
        ("fp8", "out_scale_with_lse", ValueError, "LSE"),
        ("fp8", "static_scale_with_kv_cache", NotImplementedError, "K/V cache"),
        (None, "unquantized", ValueError, "FP8 attention"),
        ("mxfp8", "mxfp8", ValueError, "FP8 attention"),
    ],
)
def test_cudnn_static_fp8_io_rejections(quant_dtype, case, error, match):
    """Static Q / output scales are rejected before any graph is built, in every unsupported setup."""
    _require_cudnn(quant_dtype)
    device = torch.device("cuda")
    q, k, v = _make_qkv(1, 8, 8, 256, 256, 128, device)
    attention = CuDNNAttention(
        num_heads=8,
        head_dim=128,
        dtype=torch.bfloat16,
        quant_attention_config=QUANT_CONFIGS[quant_dtype] if quant_dtype else None,
    )
    scale = torch.ones(1, device=device)
    q8 = q.to(torch.float8_e4m3fn)
    kwargs = dict(q=q8, q_descale=scale)
    if case == "bf16_q_with_descale":
        kwargs = dict(q=q, q_descale=scale)
    elif case == "descale_two_elements":
        kwargs = dict(q=q8, q_descale=torch.ones(2, device=device))
    elif case == "out_scale_on_cpu":
        kwargs = dict(q=q, out_inv_scale=torch.ones(1))
    elif case == "out_scale_with_lse":
        kwargs = dict(q=q, out_inv_scale=scale)
    elif case == "static_scale_with_kv_cache":
        kwargs["kv"] = object()
    with pytest.raises(error, match=match):
        if case == "out_scale_with_lse":
            attention.forward_with_lse(kwargs.pop("q"), k, v, **kwargs)
        else:
            attention.forward(kwargs.pop("q"), k, v, **kwargs)
