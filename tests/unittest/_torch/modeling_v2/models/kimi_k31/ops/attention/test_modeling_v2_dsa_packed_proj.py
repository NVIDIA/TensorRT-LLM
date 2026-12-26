# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the packed DSA projections: the packed path returns the unpacked path's outputs.

The operands are exact in BF16 GEMMs (small integers with sparse weights, so every partial sum is an integer far
below 2^8), which makes every GEMM kernel -- cuBLAS on the separate weights, cuBLAS on the packed weight, the
low-M CuTe DSL kernels -- produce identical columns. What is left to differ is the plumbing (row order of the
packed weight, the column split, the views, the indexer finishing), and that is checked bit for bit against the
general target's ``forward_dsa_proj``; the deferred index quantization against the FP8 quantization it defers.
"""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_rmsnorm import flashinfer_rmsnorm
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.dsa_graph_ops import (
    forward_dsa_proj,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.dsa_indexer import K31Indexer
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.dsa_packed_proj import (
    PACKED_HIDDEN_WEIGHT,
    forward_dsa_proj_packed,
    pack_dsa_hidden_projection,
    packed_output_gate,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.dsa_params import k31_dsa_params
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm.low_m_plans import K31_LOW_M_PLANS
from tensorrt_llm.llmapi.llm_args import DeepSeekSparseAttentionConfig

__extra_import_path__ = ["."]
from _k31_dsa_inputs import (  # noqa: E402 — needs the path declared above
    BYTES_PER_TOKEN,
    raw_index_cache,
    slot_mappings,
)

assert torch.cuda.is_available(), "the packed DSA projections require a CUDA device"

HIDDEN, Q_LORA, KV_LORA, ROPE = 7168, 1536, 512, 64
QK_HEAD = 128 + 64  # qk_nope + rope per MLA head
V_HEAD = 128


def _indexer() -> K31Indexer:
    sparse = DeepSeekSparseAttentionConfig(index_head_dim=128, index_n_heads=32, index_topk=2048)
    pretrained = SimpleNamespace(index_rope_dim=0)
    params = k31_dsa_params(sparse.to_sparse_params(pretrained_config=pretrained), pretrained)
    mla = SimpleNamespace(hidden_size=HIDDEN, q_lora_rank=Q_LORA, qk_rope_head_dim=ROPE)
    return K31Indexer(mla, params, torch.bfloat16).cuda()


def _exact(rows, cols, gen, density):
    """Small-integer BF16 values, mostly zero: GEMM sums stay exact integers in any order."""
    vals = torch.randint(-2, 3, (rows, cols), generator=gen, device="cuda").float()
    keep = torch.rand(rows, cols, generator=gen, device="cuda") < density
    return (vals * keep).to(torch.bfloat16)


class _FakeMLA(torch.nn.Module):
    """The attributes and BF16 methods of the target's MLA layer that ``forward_dsa_proj`` reads."""

    dsa_deferred_q_b = None

    def __init__(self, heads: int, gen):
        super().__init__()
        self.q_lora_rank, self.kv_lora_rank, self.qk_rope_head_dim = Q_LORA, KV_LORA, ROPE
        self.num_heads_tp, self.qk_head_dim = heads, QK_HEAD
        self.use_output_gate = True
        lin = lambda n, k: torch.nn.Linear(k, n, bias=False, dtype=torch.bfloat16, device="cuda")  # noqa: E731
        self.kv_a_proj_with_mqa = lin(Q_LORA + KV_LORA + ROPE, HIDDEN)
        self.q_b_proj = lin(heads * QK_HEAD, Q_LORA)
        self.g_proj = lin(heads * V_HEAD, HIDDEN)
        self.q_a_layernorm = SimpleNamespace(
            weight=torch.ones(Q_LORA, dtype=torch.bfloat16, device="cuda"), variance_epsilon=1e-6
        )
        self.kv_a_layernorm = SimpleNamespace(
            weight=torch.ones(KV_LORA, dtype=torch.bfloat16, device="cuda"), variance_epsilon=1e-6
        )
        self.mqa = SimpleNamespace(indexer=_indexer())
        self.ln_events = [torch.cuda.Event(), torch.cuda.Event()]
        self.aux_stream = None
        idx = self.mqa.indexer
        with torch.no_grad():
            for m in (self.kv_a_proj_with_mqa, self.g_proj, idx.wk, idx.weights_proj):
                m.weight.copy_(_exact(*m.weight.shape, gen, 0.002))
            for m in (self.q_b_proj, idx.wq_b):
                m.weight.copy_(_exact(*m.weight.shape, gen, 0.01))
        idx.post_load_weights()  # the fused [wk | weights_proj] weight

    def _project_qkv_a(self, hidden_states):
        return F.linear(hidden_states, self.kv_a_proj_with_mqa.weight)

    def _q_a_layernorm(self, q):
        n = flashinfer_rmsnorm(q, self.q_a_layernorm.weight, self.q_a_layernorm.variance_epsilon)
        return n, n

    def _kv_a_layernorm(self, compressed_kv):
        return flashinfer_rmsnorm(
            compressed_kv, self.kv_a_layernorm.weight, self.kv_a_layernorm.variance_epsilon
        )


def _bits(t):
    return t.contiguous().view(torch.uint8)


@pytest.mark.parametrize("rows, grouped", ((5, False), (120, True), (144, True)))
def test_packed_matches_unpacked(rows, grouped) -> None:
    heads = 96
    metadata = SimpleNamespace(num_contexts=0, num_seqs=rows // 6) if grouped else None
    gen = torch.Generator(device="cuda").manual_seed(rows * 31 + heads)
    attn = _FakeMLA(heads, gen)
    attn._dep24_fp8_query = grouped
    x = _exact(rows, HIDDEN, gen, 0.05)
    with torch.no_grad():
        ref = forward_dsa_proj(attn, None, x, None)
        ref_gate = F.linear(x, attn.g_proj.weight)
        weights_before = {n: p.detach().clone() for n, p in attn.named_parameters()}
        assert pack_dsa_hidden_projection(attn)
        packed = getattr(attn, PACKED_HIDDEN_WEIGHT)
        assert packed.shape == (Q_LORA + KV_LORA + ROPE + 128 + 32 + heads * V_HEAD, HIDDEN)
        # The module weights are row views of the packed weight, with their values unchanged.
        for n, p in attn.named_parameters():
            assert torch.equal(p, weights_before[n]), n
        assert attn.kv_a_proj_with_mqa.weight.data_ptr() == packed.data_ptr()
        out = forward_dsa_proj_packed(attn, None, x, metadata, K31_LOW_M_PLANS["dep16"], True)
        gate = packed_output_gate(attn, x)
    assert len(out) == len(ref) == 8
    for i, (o, r) in enumerate(zip(out, ref)):
        assert o.shape == r.shape and o.dtype == r.dtype, i
        assert torch.equal(_bits(o), _bits(r)), f"output {i} differs"
    assert gate is not None and torch.equal(gate, ref_gate)
    assert packed_output_gate(attn, x) is None  # consumed


# ---------------------------------------------------------------------------------------------
# The perf targets' deferred index quantization: BF16 index projections in Op 1, the fused FP8
# prologue in Op 2 (dsa_graph_ops._fused_index_prologue).
# ---------------------------------------------------------------------------------------------

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention import (  # noqa: E402
    dsa_graph_ops,
)

_PAGE = 64


class _Manager:
    def __init__(self, view):
        self.view = view

    def get_indexer_k_cache_buffers(self, layer_idx):
        return self.view


@pytest.mark.parametrize("heads,rows,tokens", ((6, 40, 27),))
def test_deferred_index_quant_matches_op1_quant_and_cache_update(heads, rows, tokens) -> None:
    """Op 1 BF16 projections + Op 2 fused prologue == Op 1 FP8 quantization + Op 2 _update_k_cache:
    every indexer intermediate, the latent rows and every cache byte, bit for bit (``rows`` padded rows,
    ``tokens`` of them the step's)."""
    gen = torch.Generator(device="cuda").manual_seed(rows * 7 + heads)
    attn = _FakeMLA(heads, gen)
    x = _exact(rows, HIDDEN, gen, 0.05)
    indexer = attn.mqa.indexer
    indexer.layer_idx = 0
    # A random-byte index-key cache (padded page stride) and distinct slot mappings of the tokens.
    cache_gen = torch.Generator().manual_seed(rows * 7 + heads)
    pages = tokens // _PAGE + 8
    base_a, view_a = raw_index_cache(pages, _PAGE, cache_gen, page_stride_pad=512)
    slot_fp8, slot_scale = slot_mappings(tokens, pages, _PAGE, cache_gen)
    base_b = base_a.clone()
    view_b = base_b[:, : _PAGE * BYTES_PER_TOKEN].view(view_a.shape)
    with torch.no_grad():
        assert pack_dsa_hidden_projection(attn)
        ref = forward_dsa_proj_packed(attn, None, x, None, None, True)
        deferred = forward_dsa_proj_packed(attn, None, x, None, None, True, defer_index_quant=True)
        assert len(deferred) == 6
        # A custom op's returns may not alias each other: one tensor per storage.
        storages = [t.untyped_storage().data_ptr() for t in deferred]
        assert len(set(storages)) == len(storages), "two Op 1 returns share a storage"
        kpe_tail = deferred[2]
        k_pe = kpe_tail[:, :ROPE]
        index_weights = kpe_tail[:, ROPE + 128 : ROPE + 160]
        for i, o in enumerate((deferred[0], deferred[1], k_pe)):
            assert torch.equal(_bits(o), _bits(ref[i])), f"output {i} differs"
        md_a = SimpleNamespace(
            kv_cache_manager=_Manager(view_a),
            slot_mapping_fp8=slot_fp8,
            slot_mapping_scale=slot_scale,
        )
        q_fp8, k_fp8, k_scale, weights = (t[:tokens] for t in ref[4:])
        indexer._update_k_cache(k_fp8, k_scale, md_a)
        md_b = SimpleNamespace(
            kv_cache_manager=_Manager(view_b),
            slot_mapping_fp8=slot_fp8,
            slot_mapping_scale=slot_scale,
        )
        got, latent = dsa_graph_ops._fused_index_prologue(
            attn,
            deferred[4],
            kpe_tail[:, ROPE : ROPE + indexer.head_dim],
            index_weights,
            deferred[1][:tokens],
            k_pe[:tokens],
            md_b,
            tokens,
            fuse_k_norm=True,
        )
    torch.cuda.synchronize()
    for i, (o, r) in enumerate(zip(got, [q_fp8, k_fp8, k_scale, weights])):
        assert o.shape == r.shape and o.dtype == r.dtype, i
        assert torch.equal(_bits(o), _bits(r)), f"indexer intermediate {i} differs"
    assert torch.equal(_bits(latent), _bits(ref[3][:tokens]))
    assert torch.equal(base_a, base_b), "index-key cache bytes differ"


# ---------------------------------------------------------------------------------------------
# The Helix layers' fused index prologue (``dsa_fused_index_prologue``): the key cache is sharded over the CP
# group, so a rank writes the keys of the tokens it owns and passes a negative slot for the others.
# ---------------------------------------------------------------------------------------------


def test_fused_index_prologue_layer_predicate() -> None:
    """The perf backend's flag and the Helix MLA's ``dsa_fused_index_prologue`` both route a layer with a full
    indexer and the packed hidden projection through the fused prologue; neither flag, no indexer or no packed
    weight does not."""
    attn = _FakeMLA(6, torch.Generator(device="cuda").manual_seed(3))
    assert pack_dsa_hidden_projection(attn)
    assert not dsa_graph_ops._fused_index_prologue_layer(attn)
    attn.dsa_fused_index_prologue = True
    assert dsa_graph_ops._fused_index_prologue_layer(attn)
    attn.dsa_fused_index_prologue = False
    attn.mqa._k31_perf = True
    assert dsa_graph_ops._fused_index_prologue_layer(attn)
    attn.mqa._k31_perf = False
    attn.dsa_fused_index_prologue = True
    attn.mqa.indexer, indexer = None, attn.mqa.indexer
    assert not dsa_graph_ops._fused_index_prologue_layer(attn)
    attn.mqa.indexer = indexer
    delattr(attn, PACKED_HIDDEN_WEIGHT)
    assert not dsa_graph_ops._fused_index_prologue_layer(attn)


# (name, positions of the step's tokens in the sequence, the tokens this rank owns): a verify block of six rows
# that spans the 64-token page boundary (positions 63 and 64), with all, none, or some of its tokens owned.
_HELIX_CASES = {
    "all-owned": ((61, 62, 63, 64, 65, 66), (True,) * 6),
    "none-owned": ((61, 62, 63, 64, 65, 66), (False,) * 6),
    "boundary-split": ((61, 62, 63, 64, 65, 66), (False, True, True, False, True, False)),
    "page-start": ((64, 65, 66, 67, 68, 69), (True, False, True, False, False, True)),
}


@pytest.mark.parametrize("case", list(_HELIX_CASES.values()), ids=list(_HELIX_CASES))
def test_helix_fused_index_prologue_writes_only_owned_keys(case) -> None:
    """The fused prologue with Helix slot mappings (a negative slot for a token another rank owns) returns the
    unfused path's indexer intermediates and latent rows, writes the key and scale bytes of exactly the owned
    tokens (at the slots of their page and offset, across the page boundary) and leaves every other cache byte
    as it was."""
    positions, owned = case
    tokens, rows, heads = len(positions), len(positions) + 2, 6
    gen = torch.Generator(device="cuda").manual_seed(sum(positions) + heads)
    attn = _FakeMLA(heads, gen)
    attn.dsa_fused_index_prologue = True
    x = _exact(rows, HIDDEN, gen, 0.05)
    indexer = attn.mqa.indexer
    indexer.layer_idx = 0
    cache_gen = torch.Generator().manual_seed(sum(positions))
    pages = 6
    base, view = raw_index_cache(pages, _PAGE, cache_gen, page_stride_pad=512)
    before = base.clone()
    # Logical page n of the sequence lives in physical page ``table[n]``.
    table = (4, 1, 3)
    fp8_slots, scale_slots = [], []
    for position, owner in zip(positions, owned):
        block = table[position // _PAGE] * _PAGE * BYTES_PER_TOKEN
        offset = position % _PAGE
        fp8_slots.append(block + offset * 128 if owner else -1)
        scale_slots.append(block + _PAGE * 128 + offset * 4 if owner else -1)
    metadata = SimpleNamespace(
        kv_cache_manager=_Manager(view),
        slot_mapping_fp8=torch.tensor(fp8_slots, dtype=torch.int64, device="cuda"),
        slot_mapping_scale=torch.tensor(scale_slots, dtype=torch.int64, device="cuda"),
    )
    with torch.no_grad():
        assert pack_dsa_hidden_projection(attn)
        ref = forward_dsa_proj_packed(attn, None, x, None, None, True)
        # The projection entry itself defers the index quantization for this layer (the Helix flag is on): the
        # six-output list of the deferred contract, which the fused prologue completes.
        deferred = forward_dsa_proj(attn, None, x, None)
        assert len(deferred) == 6
        kpe_tail = deferred[2]
        k_pe = kpe_tail[:, :ROPE]
        got, latent = dsa_graph_ops._fused_index_prologue(
            attn,
            deferred[4],
            kpe_tail[:, ROPE : ROPE + indexer.head_dim],
            kpe_tail[:, ROPE + 128 : ROPE + 160],
            deferred[1][:tokens],
            k_pe[:tokens],
            metadata,
            tokens,
            fuse_k_norm=True,
        )
    torch.cuda.synchronize()
    want = [t[:tokens] for t in ref[4:]]
    # Q, K, the K scale and the index weights: a prologue that drops one must not pass on the rest.
    assert len(got) == len(want) == 4
    for i, (o, r) in enumerate(zip(got, want)):
        assert o.shape == r.shape and o.dtype == r.dtype, i
        assert torch.equal(_bits(o), _bits(r)), f"indexer intermediate {i} differs"
    assert torch.equal(_bits(latent), _bits(ref[3][:tokens]))
    # The cache: the initial bytes, with the owned tokens' key bytes and scale bytes written at their slots.
    expected = before.clone()
    k_fp8, k_scale = want[1], want[2]
    for t, owner in enumerate(owned):
        if not owner:
            continue
        for slot, payload in (
            (fp8_slots[t], k_fp8[t].contiguous().view(torch.uint8)),
            (scale_slots[t], k_scale[t].contiguous().view(torch.uint8)),
        ):
            page, rem = divmod(slot, _PAGE * BYTES_PER_TOKEN)
            expected[page, rem : rem + payload.numel()] = payload
    assert torch.equal(base, expected), "the cache differs from the owner-only writes"
    if not any(owned):
        assert torch.equal(base, before), "a rank that owns none of the tokens wrote to the cache"
