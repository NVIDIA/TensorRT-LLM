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
"""KimiK3MLAAttention._pack_dsa_projections: which layers pack and what the packed weights hold."""

from types import MethodType, SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modules.fp8_packed_rows import Fp8PackedRows
from tensorrt_llm._torch.modules.kimi_k3_mla.kimi_k3_mla_attention import KimiK3MLAAttention
from tensorrt_llm._utils import is_sm_100f


def _linear(out_features, in_features, dtype=torch.bfloat16, quant=False):
    return SimpleNamespace(
        weight=torch.nn.Parameter(
            torch.randn(out_features, in_features).to(dtype), requires_grad=False
        ),
        bias=None,
        has_any_quant=quant,
        lora=None,
    )


def _attention(*, indexer=True, kv_a_quant=False, qa_fused_scale=None, gate=False):
    idx = None
    if indexer:
        idx = SimpleNamespace(
            projection_free=False,
            wk=_linear(128, 256, dtype=torch.float32),
            weights_proj=_linear(32, 256, dtype=torch.float32),
            wq_b=_linear(512, 64),
        )
    attn = SimpleNamespace(
        mqa=SimpleNamespace(indexer=idx),
        kv_a_proj_with_mqa=_linear(96, 256, quant=kv_a_quant),
        q_b_proj=_linear(192, 64),
        _resolve_qa_fused_scale=lambda: qa_fused_scale,
        use_output_gate=gate,
        g_proj=_linear(48, 256) if gate else None,
        _k31_packed_gate=False,
        dsa_pack_fp8_projections=False,
    )
    attn._pack_dsa_fp8_projections = MethodType(KimiK3MLAAttention._pack_dsa_fp8_projections, attn)
    return attn


def test_packs_both_inputs_into_row_views():
    attn = _attention()
    kv_a, q_b = attn.kv_a_proj_with_mqa.weight.clone(), attn.q_b_proj.weight.clone()
    wk = attn.mqa.indexer.wk.weight.to(torch.bfloat16)
    wp = attn.mqa.indexer.weights_proj.weight.to(torch.bfloat16)
    wq_b = attn.mqa.indexer.wq_b.weight.clone()

    KimiK3MLAAttention._pack_dsa_projections(attn)

    hidden, q = attn.dsa_packed_hidden_weight, attn.dsa_packed_q_weight
    assert hidden.shape == (96 + 128 + 32, 256) and q.shape == (192 + 512, 64)
    torch.testing.assert_close(hidden, torch.cat([kv_a, wk, wp]), rtol=0, atol=0)
    torch.testing.assert_close(q, torch.cat([q_b, wq_b]), rtol=0, atol=0)
    # The module weights alias the packed rows, so the pack adds no memory.
    assert attn.kv_a_proj_with_mqa.weight.data_ptr() == hidden.data_ptr()
    assert attn.q_b_proj.weight.data_ptr() == q.data_ptr()
    assert attn.mqa.indexer.wq_b.weight.data_ptr() == q[192:].data_ptr()
    # One GEMM over the packed weight equals the separate projections.
    x = torch.randn(3, 256).to(torch.bfloat16)
    out = F.linear(x, hidden).split([96, 128, 32], -1)
    for got, w in zip(out, (kv_a, wk, wp)):
        torch.testing.assert_close(got, F.linear(x, w))


def test_gate_stays_separate_by_default():
    attn = _attention(gate=True)
    g = attn.g_proj.weight
    KimiK3MLAAttention._pack_dsa_projections(attn)
    assert attn.dsa_packed_hidden_weight.shape == (96 + 128 + 32, 256)
    assert attn.dsa_packed_gate_rows == 0 and attn.g_proj.weight is g


def test_packed_gate_rows_follow_the_indexer_rows():
    """Packed gate: g_proj's rows close the packed hidden-state weight; g_proj's weight becomes their row
    view."""
    attn = _attention(gate=True)
    attn._k31_packed_gate = True
    kv_a, g = attn.kv_a_proj_with_mqa.weight.clone(), attn.g_proj.weight.clone()
    wk = attn.mqa.indexer.wk.weight.to(torch.bfloat16)
    wp = attn.mqa.indexer.weights_proj.weight.to(torch.bfloat16)

    KimiK3MLAAttention._pack_dsa_projections(attn)

    hidden = attn.dsa_packed_hidden_weight
    assert hidden.shape == (96 + 128 + 32 + 48, 256) and attn.dsa_packed_gate_rows == 48
    torch.testing.assert_close(hidden, torch.cat([kv_a, wk, wp, g]), rtol=0, atol=0)
    assert attn.g_proj.weight.data_ptr() == hidden[96 + 128 + 32 :].data_ptr()
    torch.testing.assert_close(attn.g_proj.weight, g, rtol=0, atol=0)


@pytest.mark.parametrize(
    "kwargs",
    [dict(indexer=False), dict(kv_a_quant=True), dict(qa_fused_scale=torch.ones(1))],
    ids=["no_indexer_k3", "quantized_kv_a", "fused_qa_scale"],
)
def test_leaves_unpackable_layers_alone(kwargs):
    attn = _attention(**kwargs)
    KimiK3MLAAttention._pack_dsa_projections(attn)
    assert attn.dsa_packed_hidden_weight is None and attn.dsa_packed_q_weight is None


def test_quantized_q_b_packs_only_the_hidden_input():
    attn = _attention()
    attn.q_b_proj.has_any_quant = True
    KimiK3MLAAttention._pack_dsa_projections(attn)
    assert attn.dsa_packed_hidden_weight is not None and attn.dsa_packed_q_weight is None


def test_packed_indexer_q_rows_are_token_major():
    """A column slice of the packed [q_b | wq_b] output must reach the FP8 cat-quantize kernel as
    [tokens * heads, head_dim] rows with one row stride (its only stride argument)."""
    from tensorrt_llm._torch.attention.backends.sparse.dsa.indexer import Indexer

    n_heads, head_dim, tokens = 2, 128, 3
    indexer = SimpleNamespace(
        n_heads=n_heads, head_dim=head_dim, rotary_emb=None, k_norm=lambda k: k, wq_b=None
    )
    packed_out = torch.randn(tokens, 192 + n_heads * head_dim)
    q_slice = packed_out[:, 192:]
    q_pe, q_nope, _, _ = Indexer._qk_projection_and_rope(
        indexer, None, torch.randn(tokens, head_dim), None, q_proj_out=q_slice
    )
    rows = q_nope.reshape(-1, head_dim // 2)
    assert q_nope.stride(-2) == head_dim and q_nope.stride(0) == n_heads * head_dim
    torch.testing.assert_close(
        rows, q_slice.reshape(tokens * n_heads, head_dim)[:, head_dim // 2 :]
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("tokens", [128, 1000, 4096, 8192])
def test_split_q_projection_matches_packed_gemm(tokens):
    """From _DSA_SPLIT_Q_PROJ_MIN_TOKENS tokens forward_dsa_proj runs the packed [q_b_proj | wq_b] projection
    as two GEMMs on row slices of the packed weight; at Kimi K3.1's shape (q_lora 1536, 96 x 192 MLA q columns,
    32 x 128 indexer q columns) both outputs equal the packed GEMM's column slices bitwise."""
    from tensorrt_llm._torch.attention.backends.sparse.dsa import module as dsa_module

    assert tokens >= dsa_module._DSA_SPLIT_Q_PROJ_MIN_TOKENS
    torch.manual_seed(tokens)
    mla_n, idx_n, q_lora = 96 * 192, 32 * 128, 1536
    packed = (torch.randn(mla_n + idx_n, q_lora, device="cuda") * q_lora**-0.5).to(torch.bfloat16)
    qr = torch.randn(tokens, q_lora, device="cuda").to(torch.bfloat16)
    q_ref, idx_ref = F.linear(qr, packed).split([mla_n, idx_n], -1)
    q = F.linear(qr, packed[:mla_n])
    idx_q = F.linear(qr, packed[mla_n:])
    assert q.is_contiguous() and idx_q.is_contiguous()
    assert torch.equal(q, q_ref) and torch.equal(idx_q, idx_ref)


def _fp8_linear(out_features, in_features, seed):
    """An FP8 block-scale projection as the K3 model holds it on SM100f: codes, packed scale, and the accessor
    that hands them out as GEMM operands. ``bf16`` keeps the values it was converted from."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    bf16 = (
        torch.randn(out_features, in_features, generator=gen, device="cuda") * in_features**-0.5
    ).to(torch.bfloat16)
    own = Fp8PackedRows.pack([bf16])
    linear = SimpleNamespace(
        weight=own.weight,
        weight_scale=own.weight_scale,
        bias=None,
        has_any_quant=True,
        lora=None,
        bf16=bf16,
    )
    linear.fp8_block_scale_operands = lambda: (linear.weight, linear.weight_scale)
    return linear


def _fp8_values(linear):
    """The values an FP8 block-scale projection holds: its codes times the scales of its rows."""
    weight, scale = linear.weight, linear.weight_scale
    blocks = weight.shape[1] // 128
    words = torch.empty(scale.shape, dtype=torch.int32, device=scale.device).copy_(scale)
    exponent = words.view(torch.uint8)[:, :blocks].to(torch.int32) - 127
    return torch.ldexp(weight.float(), exponent.repeat_interleave(128, dim=1))


def _fp8_attention(*, gate=True, packed_gate=True, q_b_rows=256):
    attn = _attention(gate=gate)
    attn._k31_packed_gate = packed_gate
    attn.dsa_pack_fp8_projections = True
    # 112 + 160 rows end off a 128-row boundary: the gate's rows lie behind zero rows.
    attn.kv_a_proj_with_mqa = _fp8_linear(112, 256, 1)
    attn.q_b_proj = _fp8_linear(q_b_rows, 128, 2)
    if gate:
        attn.g_proj = _fp8_linear(48, 256, 3)
    idx = attn.mqa.indexer
    idx.wk, idx.weights_proj = _linear(128, 256, dtype=torch.float32), _linear(32, 256)
    idx.wq_b = _linear(512, 128)
    for linear in (idx.wk, idx.weights_proj, idx.wq_b):
        linear.weight.data = (linear.weight.data.float() * linear.weight.shape[1] ** -0.5).to(
            device="cuda", dtype=linear.weight.dtype
        )
    return attn


def _relative_error(got, want):
    return (
        torch.linalg.vector_norm(got.float() - want.float())
        / torch.linalg.vector_norm(want.float())
    ).item()


_BLACKWELL = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_sm_100f(), reason="requires Blackwell"
)


@_BLACKWELL
@torch.inference_mode()
def test_fp8_projections_pack_as_fp8_rows():
    """FP8 block-scale kv_a / q_b / g_proj: the packed weights hold their values, the indexer's rows converted
    behind them and the gate from a 128-row boundary; the projections' operands become row views of the packed
    ones; the packed GEMM's columns follow every projection's BF16 values within the conversion's error."""
    import tensorrt_llm._torch.custom_ops  # noqa: F401 - registers torch.ops.trtllm

    attn = _fp8_attention()
    kv_a, q_b, g = attn.kv_a_proj_with_mqa, attn.q_b_proj, attn.g_proj
    values = {name: _fp8_values(lin) for name, lin in (("kv_a", kv_a), ("q_b", q_b), ("g", g))}
    idx = attn.mqa.indexer
    wq_b = idx.wq_b.weight.clone()

    KimiK3MLAAttention._pack_dsa_projections(attn)

    hidden, q = attn.dsa_packed_hidden_weight, attn.dsa_packed_q_weight
    assert isinstance(hidden, Fp8PackedRows) and isinstance(q, Fp8PackedRows)
    assert hidden.ranges == ((0, 112), (112, 272), (384, 432)) and hidden.shape == (432, 256)
    assert q.ranges == ((0, 256), (256, 768)) and q.shape == (768, 128)
    assert attn.dsa_packed_gate_rows == 48
    # The BF16 kernel plan does not apply to FP8 rows.
    assert attn.dsa_packed_gemm_plan is None
    # The FP8 projections read the packed codes, with the scales of their rows, and hold their values. Only
    # kv_a's last block, which shares a block of the packed rows with the indexer's first rows, may round
    # what a larger scale moves below the E4M3 normal range.
    assert kv_a.weight.data_ptr() == hidden.weight.data_ptr() and kv_a.weight.shape == (112, 256)
    assert g.weight.data_ptr() == hidden.weight[384:].data_ptr() and g.weight.shape == (48, 256)
    assert q_b.weight.data_ptr() == q.weight.data_ptr() and q_b.weight.shape == (256, 128)
    assert torch.equal(_fp8_values(g), values["g"])
    assert torch.equal(_fp8_values(q_b), values["q_b"])
    assert _relative_error(_fp8_values(kv_a), values["kv_a"]) < 1e-3
    # The indexer's modules keep their BF16 weights.
    assert idx.wq_b.weight.dtype == torch.bfloat16 and torch.equal(idx.wq_b.weight, wq_b)

    x = torch.randn(6, 256, device="cuda").to(torch.bfloat16)
    out = hidden.linear(x)
    references = (
        (0, kv_a.bf16),
        (112, idx.wk.weight.to(torch.bfloat16)),
        (240, idx.weights_proj.weight.to(torch.bfloat16)),
        (384, g.bf16),
    )
    for start, weight in references:
        got = out[:, start : start + weight.shape[0]]
        assert _relative_error(got, F.linear(x, weight)) < 0.06
    assert torch.count_nonzero(out[:, 272:384]) == 0
    # Each projection's operands are a GEMM operand of their own.
    for lin in (kv_a, g):
        own = Fp8PackedRows(lin.weight, lin.weight_scale).linear(x)
        assert _relative_error(own, F.linear(x, lin.bf16)) < 0.06
    xq = torch.randn(6, 128, device="cuda").to(torch.bfloat16)
    assert _relative_error(q[:256].linear(xq), F.linear(xq, q_b.bf16)) < 0.06
    assert _relative_error(q[256:].linear(xq), F.linear(xq, wq_b)) < 0.06


@_BLACKWELL
def test_fp8_gate_stays_separate_without_the_packed_gate():
    attn = _fp8_attention(packed_gate=False)
    g = attn.g_proj.weight
    KimiK3MLAAttention._pack_dsa_projections(attn)
    assert attn.dsa_packed_hidden_weight.shape == (112 + 128 + 32, 256)
    assert attn.dsa_packed_gate_rows == 0 and attn.g_proj.weight is g


@_BLACKWELL
@pytest.mark.parametrize("q_b", ["plain", "off_the_block_grid"])
def test_fp8_kv_a_without_a_packable_q_b_packs_only_the_hidden_input(q_b):
    """q_b_proj in BF16, or FP8 with rows that do not end on a 128-row boundary (the indexer's rows behind
    them would not be a GEMM operand of their own): only the hidden-state projections pack."""
    attn = _fp8_attention(gate=False, q_b_rows=192)
    if q_b == "plain":
        attn.q_b_proj = _linear(192, 128)
    KimiK3MLAAttention._pack_dsa_projections(attn)
    assert isinstance(attn.dsa_packed_hidden_weight, Fp8PackedRows)
    assert attn.dsa_packed_q_weight is None


@_BLACKWELL
@pytest.mark.parametrize("case", ["fused_qa_scale", "not_set_to_pack"])
def test_fp8_layer_stays_unpacked(case):
    """A fused q_a scale, or FP8 projections that no load option converted for packing (a FP8 checkpoint,
    whose indexer stays BF16)."""
    attn = _fp8_attention()
    kv_a = attn.kv_a_proj_with_mqa.weight
    if case == "fused_qa_scale":
        attn._resolve_qa_fused_scale = lambda: torch.ones(1)
    else:
        attn.dsa_pack_fp8_projections = False
    KimiK3MLAAttention._pack_dsa_projections(attn)
    assert attn.dsa_packed_hidden_weight is None and attn.dsa_packed_q_weight is None
    assert attn.kv_a_proj_with_mqa.weight is kv_a
