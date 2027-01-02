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
"""CPU + CUDA unit tests for SM103 8-head FP8 DSA indexer prologue & MQA logits (SM103 + SM103)."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.ops.attention.fp8_dsa_indexer import (
    DEFAULT_K_AMAX_FLOOR,
    DEFAULT_Q_AMAX_FLOOR,
    M5IndexerWeights,
    pack_fused_index_cache_pages,
    quantize_fp8_ue8m0,
    run_fp8_dsa_indexer,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.attention import (
    INDEXER_CACHE_BYTES_PER_TOKEN,
    INDEXER_HEAD_DIM,
    INDEXER_NUM_HEADS,
    PREFILL_BLOCK_N,
    PREFILL_BLOCK_Q,
    IndexerSlotCoords,
    compute_indexer_slot_coords,
    fast_layernorm_bf16,
    fp8_mqa_logits_8h_batched_prefill_paged,
    fp8_mqa_logits_8h_prefill_paged,
    fp8_mqa_logits_8h_prefill_paged_ref,
    ml5_indexer_fp8_prologue,
    ml5_indexer_fp8_prologue_ref,
    pack_indexer_wk_w,
    run_sm103_fp8_dsa_indexer,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.attention import (
    fp8_mqa_logits_8h as _mqa_mod,
)

_REPO_ROOT = Path(__file__).resolve().parents[9]
_ATTN_PKG_DIR = (
    _REPO_ROOT
    / "tensorrt_llm"
    / "_torch"
    / "modeling_v2"
    / "models"
    / "mistral_5_flash"
    / "sm103_common"
    / "kernels"
    / "attention"
)


def _has_blackwell_cuda() -> bool:
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability(0)
    return major >= 10


_REQUIRES_CUDA = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Requires CUDA device for Triton kernel execution"
)
_REQUIRES_SM100 = pytest.mark.skipif(
    not _has_blackwell_cuda(), reason="Requires SM100+/SM103 Blackwell CUDA device"
)


def _make_indexer_weights(
    hidden_size: int = 256,
    n_heads: int = INDEXER_NUM_HEADS,
    head_dim: int = INDEXER_HEAD_DIM,
    *,
    seed: int = 42,
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device | str = "cpu",
) -> M5IndexerWeights:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    dev = torch.device(device)
    return M5IndexerWeights(
        q_input_norm_weight=(1.0 + 0.1 * torch.randn(hidden_size, generator=gen)).to(dev, dtype),
        q_input_norm_bias=(0.05 * torch.randn(hidden_size, generator=gen)).to(dev, dtype),
        wq_b=(0.05 * torch.randn(n_heads * head_dim, hidden_size, generator=gen)).to(dev, dtype),
        wk=(0.05 * torch.randn(head_dim, hidden_size, generator=gen)).to(dev, dtype),
        k_norm_weight=(1.0 + 0.1 * torch.randn(head_dim, generator=gen)).to(dev, dtype),
        k_norm_bias=(0.05 * torch.randn(head_dim, generator=gen)).to(dev, dtype),
        weights_proj=(0.1 * torch.randn(n_heads, hidden_size, generator=gen)).to(dev, dtype),
    )


def _unpack_fused_cache(
    k_cache_fp8: torch.Tensor,
    head_dim: int = INDEXER_HEAD_DIM,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unpack ``[P, page, 1, D+4]`` uint8 (strided dim-0 supported) into ``(k_fp8, k_scale)``."""
    num_pages, page_size = int(k_cache_fp8.shape[0]), int(k_cache_fp8.shape[1])
    u8 = k_cache_fp8.contiguous().view(torch.uint8).reshape(num_pages, page_size * (head_dim + 4))
    k_fp8 = (
        u8[:, : page_size * head_dim]
        .reshape(num_pages, page_size, head_dim)
        .contiguous()
        .view(torch.float8_e4m3fn)
    )
    k_scale = (
        u8[:, page_size * head_dim :].contiguous().view(torch.float32).reshape(num_pages, page_size)
    )
    return k_fp8, k_scale


# ===========================================================================
# Static policy & Triton 3.9 compliance checks (CPU)
# ===========================================================================


@pytest.mark.cpu_only
def test_attention_package_zero_cross_family_or_default_target_imports() -> None:
    """Enforce zero sibling-family imports or mxfp4__sm_10x__default imports."""
    expected = {"__init__.py", "indexer_prologue.py", "fp8_mqa_logits_8h.py"}
    present = {p.name for p in _ATTN_PKG_DIR.glob("*.py")}
    assert expected.issubset(present), f"Missing expected files: {expected - present}"

    forbidden = ("kimi_k31", "deepseek", "mistral_large4", "qwen4_exp", "mxfp4__sm_10x__default")
    for path in sorted(_ATTN_PKG_DIR.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for bad in forbidden:
                        assert bad not in alias.name, f"{path.name} imports forbidden {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                for bad in forbidden:
                    assert bad not in mod, f"{path.name} imports from forbidden {mod}"


@pytest.mark.cpu_only
def test_triton_jit_kernels_have_zero_non_constexpr_module_globals() -> None:
    """Enforce Triton 3.9+ compliance across every ``@triton.jit`` kernel in ``kernels/attention``."""
    found_kernels: list[str] = []
    for path in sorted(_ATTN_PKG_DIR.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        mod_globals: set[str] = set()
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        mod_globals.add(target.id)
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                mod_globals.add(node.target.id)
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef):
                continue
            is_triton_jit = any(
                (
                    isinstance(d, ast.Attribute)
                    and isinstance(d.value, ast.Name)
                    and d.value.id == "triton"
                    and d.attr == "jit"
                )
                or (
                    isinstance(d, ast.Call)
                    and isinstance(d.func, ast.Attribute)
                    and isinstance(d.func.value, ast.Name)
                    and d.func.value.id == "triton"
                    and d.func.attr == "jit"
                )
                for d in node.decorator_list
            )
            if not is_triton_jit:
                continue
            found_kernels.append(node.name)
            bound = {a.arg for a in node.args.args + node.args.kwonlyargs}
            loaded: set[str] = set()
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name):
                    if isinstance(sub.ctx, ast.Store):
                        bound.add(sub.id)
                    elif isinstance(sub.ctx, ast.Load):
                        loaded.add(sub.id)
            leaked = sorted((loaded - bound) & mod_globals)
            assert not leaked, (
                f"{path.name}:{node.lineno} @triton.jit {node.name} references module globals "
                f"{leaked} (Triton 3.9+ raises CompilationError unless passed as tl.constexpr)"
            )

            # Enforce zero scalar-argument `.to(tl.int64)` and zero `tl.cast(scalar_arg, tl.int64)`
            # calls on plain kernel scalar parameters (Triton 3.9+ trap).
            param_names = {a.arg for a in node.args.args + node.args.kwonlyargs}
            for sub in ast.walk(node):
                if not isinstance(sub, ast.Call):
                    continue
                if (
                    isinstance(sub.func, ast.Attribute)
                    and sub.func.attr == "to"
                    and isinstance(sub.func.value, ast.Name)
                    and sub.func.value.id in param_names
                ):
                    raise AssertionError(
                        f"{path.name}:{sub.lineno} @triton.jit {node.name} calls "
                        f"`{sub.func.value.id}.to(...)` on a scalar kernel parameter"
                    )
                if (
                    isinstance(sub.func, ast.Attribute)
                    and isinstance(sub.func.value, ast.Name)
                    and sub.func.value.id == "tl"
                    and sub.func.attr == "cast"
                    and len(sub.args) >= 1
                    and isinstance(sub.args[0], ast.Name)
                    and sub.args[0].id in param_names
                ):
                    raise AssertionError(
                        f"{path.name}:{sub.lineno} @triton.jit {node.name} calls "
                        f"`tl.cast({sub.args[0].id}, ...)` on a scalar kernel parameter"
                    )
    assert len(found_kernels) >= 5, f"Expected >= 5 Triton kernels, found {found_kernels}"


# ===========================================================================
# SM103 CPU unit tests: LayerNorm, packing, slot coords, prologue parity
# ===========================================================================


@pytest.mark.cpu_only
@pytest.mark.parametrize("hidden_size", [128, 256, 5632])
def test_fast_layernorm_bf16_cpu_parity(hidden_size: int) -> None:
    gen = torch.Generator().manual_seed(11 + hidden_size)
    x = torch.randn((7, hidden_size), generator=gen).to(torch.bfloat16)
    w = (1.0 + 0.1 * torch.randn(hidden_size, generator=gen)).to(torch.bfloat16)
    b = (0.05 * torch.randn(hidden_size, generator=gen)).to(torch.bfloat16)

    got = fast_layernorm_bf16(x, w, b, eps=1e-6)
    ref = F.layer_norm(x, (hidden_size,), w, b, eps=1e-6)
    assert got.dtype == torch.bfloat16
    assert torch.equal(got, ref)

    # Also check empty rows and explicit out= buffer.
    out_buf = torch.empty_like(x)
    got_out = fast_layernorm_bf16(x, w, b, eps=1e-6, out=out_buf)
    assert got_out is out_buf
    assert torch.equal(out_buf, ref)
    assert fast_layernorm_bf16(x[:0], w, b).shape == (0, hidden_size)


@pytest.mark.cpu_only
def test_pack_indexer_wk_w_exact_equivalence() -> None:
    gen = torch.Generator().manual_seed(21)
    hidden = 512
    wk = torch.randn((INDEXER_HEAD_DIM, hidden), generator=gen).to(torch.bfloat16)
    weights_proj = torch.randn((INDEXER_NUM_HEADS, hidden), generator=gen).to(torch.bfloat16)
    x = torch.randn((13, hidden), generator=gen).to(torch.bfloat16)

    wk_w, wk_w_t = pack_indexer_wk_w(wk, weights_proj)
    assert wk_w.shape == (INDEXER_HEAD_DIM + INDEXER_NUM_HEADS, hidden)
    assert wk_w_t.shape == (hidden, INDEXER_HEAD_DIM + INDEXER_NUM_HEADS)
    assert wk_w.is_contiguous()

    kw = F.linear(x, wk_w)
    torch.testing.assert_close(kw[:, :INDEXER_HEAD_DIM], F.linear(x, wk), atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(
        kw[:, INDEXER_HEAD_DIM:], F.linear(x, weights_proj), atol=1e-2, rtol=1e-2
    )


@pytest.mark.cpu_only
def test_compute_indexer_slot_coords_mixed_and_uniform() -> None:
    # Mixed batch: req 0 prefill 70 (kv=70), req 1 decode 1 (kv=130), req 2 MTP verify 4 (kv=68).
    coords = compute_indexer_slot_coords([70, 1, 4], [70, 130, 68], tokens_per_block=64)
    assert coords.req_id.shape == (75,)
    assert coords.logical_page.shape == (75,)
    assert coords.offset_in_page.shape == (75,)

    # Req 0: positions 0..69 -> page 0 offsets 0..63, page 1 offsets 0..5.
    assert torch.all(coords.req_id[:70] == 0)
    assert int(coords.logical_page[63]) == 0 and int(coords.offset_in_page[63]) == 63
    assert int(coords.logical_page[64]) == 1 and int(coords.offset_in_page[64]) == 0
    assert int(coords.logical_page[69]) == 1 and int(coords.offset_in_page[69]) == 5

    # Req 1: position 129 -> page 2 offset 1.
    assert int(coords.req_id[70]) == 1
    assert int(coords.logical_page[70]) == 2 and int(coords.offset_in_page[70]) == 1

    # Req 2: positions 64, 65, 66, 67 -> page 1 offsets 0, 1, 2, 3.
    assert torch.all(coords.req_id[71:] == 2)
    assert coords.logical_page[71:].tolist() == [1, 1, 1, 1]
    assert coords.offset_in_page[71:].tolist() == [0, 1, 2, 3]

    # Uniform MTP verify (next_n=4) with explicit uniform_next_n matches ragged path identically.
    c_u = compute_indexer_slot_coords(
        [4, 4, 4], [65, 128, 200], tokens_per_block=64, uniform_next_n=4
    )
    c_r = compute_indexer_slot_coords([4, 4, 4], [65, 128, 200], tokens_per_block=64)
    assert torch.equal(c_u.req_id, c_r.req_id)
    assert torch.equal(c_u.logical_page, c_r.logical_page)
    assert torch.equal(c_u.offset_in_page, c_r.offset_in_page)


@pytest.mark.cpu_only
@pytest.mark.parametrize("pad_to_32", [False, True])
def test_ml5_indexer_fp8_prologue_cpu_parity_and_strided_pool(pad_to_32: bool) -> None:
    """Verify prologue matches F.layer_norm + quantize_fp8_ue8m0 + 132B V2 strided pool scatter."""
    page_size = 16
    num_slots, coalesced_layers, active_slot = 8, 3, 1
    gen = torch.Generator().manual_seed(101 + int(pad_to_32))

    seq_lens = [19, 1, 4]
    kv_lens = [19, 25, 20]
    total_tokens = sum(seq_lens)

    k_raw = torch.randn((total_tokens, INDEXER_HEAD_DIM), generator=gen).to(torch.bfloat16)
    k_nw = (1.0 + 0.1 * torch.randn(INDEXER_HEAD_DIM, generator=gen)).to(torch.bfloat16)
    k_nb = (0.05 * torch.randn(INDEXER_HEAD_DIM, generator=gen)).to(torch.bfloat16)
    q_raw = torch.randn((total_tokens, INDEXER_NUM_HEADS, INDEXER_HEAD_DIM), generator=gen).to(
        torch.bfloat16
    )
    w_raw = torch.randn((total_tokens, INDEXER_NUM_HEADS), generator=gen).to(torch.bfloat16)

    # Strided V2 coalesced pool [num_slots, coalesced_layers, page_size, 1, 132].
    backing = torch.zeros(
        (num_slots, coalesced_layers, page_size, 1, INDEXER_CACHE_BYTES_PER_TOKEN),
        dtype=torch.uint8,
    )
    k_cache_view = backing[:, active_slot]
    assert not k_cache_view.is_contiguous()

    bt = torch.tensor([[6, 2], [7, 0], [5, 3]], dtype=torch.int32)
    coords = compute_indexer_slot_coords(seq_lens, kv_lens, tokens_per_block=page_size)

    q_fp8, w_scaled = ml5_indexer_fp8_prologue(
        k_raw,
        k_nw,
        k_nb,
        k_cache_view,
        coords,
        block_table=bt,
        q_raw=q_raw,
        w_raw=w_raw,
        norm_eps=1e-6,
        pad_to_32=pad_to_32,
    )
    assert q_fp8 is not None and w_scaled is not None
    expected_heads = 32 if pad_to_32 else INDEXER_NUM_HEADS
    assert q_fp8.shape == (total_tokens, expected_heads, INDEXER_HEAD_DIM)
    assert q_fp8.dtype == torch.float8_e4m3fn
    assert w_scaled.shape == (total_tokens, expected_heads)
    assert w_scaled.dtype == torch.float32

    # Reference Q and w_scaled.
    ref_q_fp8, ref_q_scale = quantize_fp8_ue8m0(q_raw, amax_floor=DEFAULT_Q_AMAX_FLOOR)
    weight_scale = (INDEXER_HEAD_DIM**-0.5) * (INDEXER_NUM_HEADS**-0.5)
    ref_w_scaled = (w_raw.float() * ref_q_scale) * weight_scale
    assert torch.equal(q_fp8[:, :INDEXER_NUM_HEADS].view(torch.uint8), ref_q_fp8.view(torch.uint8))
    assert torch.equal(w_scaled[:, :INDEXER_NUM_HEADS], ref_w_scaled)
    if pad_to_32:
        assert torch.all(q_fp8[:, INDEXER_NUM_HEADS:].view(torch.uint8) == 0)
        assert torch.all(w_scaled[:, INDEXER_NUM_HEADS:] == 0.0)

    # Reference K cache content and non-interference with neighbor coalesced layers.
    assert int(backing[:, 0].sum()) == 0
    assert int(backing[:, 2].sum()) == 0
    ref_k = F.layer_norm(k_raw, (INDEXER_HEAD_DIM,), k_nw, k_nb, eps=1e-6)
    ref_k_fp8, ref_k_scale = quantize_fp8_ue8m0(ref_k, amax_floor=DEFAULT_K_AMAX_FLOOR)
    got_k_fp8, got_k_scale = _unpack_fused_cache(k_cache_view)
    for t in range(total_tokens):
        r = int(coords.req_id[t])
        lp = int(coords.logical_page[t])
        off = int(coords.offset_in_page[t])
        pp = int(bt[r, lp])
        assert torch.equal(got_k_fp8[pp, off].view(torch.uint8), ref_k_fp8[t].view(torch.uint8))
        assert float(got_k_scale[pp, off]) == float(ref_k_scale[t])


# ===========================================================================
# SM103 CPU unit tests: Decode probing/fallback, paged prefill, drop-in entry
# ===========================================================================


@pytest.mark.cpu_only
def test_prefill_paged_8h_cpu_ref_and_clean_logits_semantics() -> None:
    """Verify paged 8-head prefill scorer matches exact FP32 dot+ReLU+scale reference."""
    page_size = 32
    kv_len = 95
    num_q = 37
    gen = torch.Generator().manual_seed(303)

    q_f = torch.randn((num_q, INDEXER_NUM_HEADS, INDEXER_HEAD_DIM), generator=gen)
    k_f = torch.randn((kv_len, INDEXER_HEAD_DIM), generator=gen)
    w_f = torch.randn((num_q, INDEXER_NUM_HEADS), generator=gen)
    q_fp8, q_s = quantize_fp8_ue8m0(q_f)
    k_fp8, k_s = quantize_fp8_ue8m0(k_f)
    w_scaled = (w_f * q_s) * ((INDEXER_HEAD_DIM**-0.5) * (INDEXER_NUM_HEADS**-0.5))

    num_pages = 5
    bt = torch.tensor([4, 1, 3], dtype=torch.int32)
    k_sep = torch.zeros((num_pages, page_size, INDEXER_HEAD_DIM), dtype=torch.float8_e4m3fn)
    s_sep = torch.zeros((num_pages, page_size), dtype=torch.float32)
    for pos in range(kv_len):
        pp = int(bt[pos // page_size])
        k_sep[pp, pos % page_size] = k_fp8[pos]
        s_sep[pp, pos % page_size] = k_s[pos]
    fused = pack_fused_index_cache_pages(k_sep, s_sep)

    ks = torch.zeros((num_q,), dtype=torch.int32)
    ke = torch.arange(kv_len - num_q + 1, kv_len + 1, dtype=torch.int32)

    got_clean = fp8_mqa_logits_8h_prefill_paged(
        q_fp8, w_scaled, fused, bt, ks, ke, kv_len, clean_logits=True
    )
    ref = fp8_mqa_logits_8h_prefill_paged_ref(
        q_fp8, w_scaled, fused, bt, ks, ke, kv_len, clean_logits=True
    )
    assert torch.equal(got_clean, ref)
    # Check non-clean mode leaves valid [ks, ke) entries exact.
    sentinel = torch.full((num_q, 96), -999.0, dtype=torch.float32)
    got_unclean = fp8_mqa_logits_8h_prefill_paged(
        q_fp8, w_scaled, fused, bt, ks, ke, kv_len, clean_logits=False, out=sentinel
    )
    for r in range(num_q):
        end = int(ke[r])
        assert torch.equal(got_unclean[r, :end], ref[r, :end])
        assert torch.all(got_unclean[r, end:kv_len] == -999.0)


@pytest.mark.cpu_only
def test_run_sm103_fp8_dsa_indexer_edge_cases_and_fallback() -> None:
    """Verify 0-token fast path, non-fused separate cache fallback, and paged decode mock wiring."""
    hidden, page_size, topk = 128, 16, 16
    weights = _make_indexer_weights(hidden_size=hidden, seed=811)
    fused = torch.zeros((4, page_size, 1, INDEXER_CACHE_BYTES_PER_TOKEN), dtype=torch.uint8)

    # 1. Zero tokens returns empty [0, topk] (or None when skip_select=True).
    empty_x = torch.empty((0, hidden), dtype=torch.bfloat16)
    out0 = run_sm103_fp8_dsa_indexer(empty_x, weights, fused, None, attn_metadata=None, topk=topk)
    assert out0 is not None and out0.shape == (0, topk) and out0.dtype == torch.int32
    assert (
        run_sm103_fp8_dsa_indexer(
            empty_x, weights, fused, None, attn_metadata=None, topk=topk, skip_select=True
        )
        is None
    )

    # 2. Separate (k_cache_fp8, k_cache_scales) cache delegates cleanly to baseline run_fp8_dsa_indexer.
    gen = torch.Generator().manual_seed(812)
    x = torch.randn((24, hidden), generator=gen).to(torch.bfloat16)
    k_sep1 = torch.zeros((24, 128), dtype=torch.float8_e4m3fn)
    s_sep1 = torch.zeros((24,), dtype=torch.float32)
    k_sep2 = torch.zeros_like(k_sep1)
    s_sep2 = torch.zeros_like(s_sep1)
    got_sep = run_sm103_fp8_dsa_indexer(
        x, weights, k_sep1, s_sep1, attn_metadata=None, topk=topk, backend="ref"
    )
    ref_sep = run_fp8_dsa_indexer(
        x, weights, k_sep2, s_sep2, attn_metadata=None, topk=topk, backend="ref"
    )
    assert got_sep is not None and ref_sep is not None
    assert torch.equal(got_sep, ref_sep)

    # 3. Pure decode via paged_decode_op exercises native H=8 shape [B, next_n, 8, 128] end-to-end.
    _mqa_mod._DECODE_HEADS_CACHE.clear()
    num_pages = 8
    bt = torch.tensor([[3, 1], [6, 2]], dtype=torch.int32)
    cache_ref = torch.zeros(
        (num_pages, page_size, 1, INDEXER_CACHE_BYTES_PER_TOKEN), dtype=torch.uint8
    )
    cache_sm = torch.zeros_like(cache_ref)
    x_seq0 = torch.randn((24, hidden), generator=gen).to(torch.bfloat16)
    x_seq1 = torch.randn((22, hidden), generator=gen).to(torch.bfloat16)

    prime_meta = SimpleNamespace(
        num_seqs=2,
        seq_lens=[20, 18],
        kv_lens=[20, 18],
        num_contexts=2,
        block_table=bt,
        tokens_per_block=page_size,
    )
    prime_x = torch.cat([x_seq0[:20], x_seq1[:18]], dim=0)
    run_fp8_dsa_indexer(prime_x, weights, cache_ref, None, prime_meta, topk=topk, backend="ref")
    run_sm103_fp8_dsa_indexer(
        prime_x, weights, cache_sm, None, prime_meta, topk=topk, backend="ref", skip_select=True
    )

    observed_q_shapes: list[tuple[int, ...]] = []

    def exact_cpu_paged_decode_op(
        q_4d: torch.Tensor,
        kv_fused: torch.Tensor,
        w_2d: torch.Tensor,
        context_lens: torch.Tensor,
        block_table: torch.Tensor,
        schedule_meta: torch.Tensor,
        max_context_len: int,
        *args: Any,
    ) -> torch.Tensor:
        observed_q_shapes.append(tuple(int(s) for s in q_4d.shape))
        b, nn, h, d = (int(s) for s in q_4d.shape)
        out_logits = torch.full((b * nn, max_context_len), -float("inf"), dtype=torch.float32)
        for req in range(b):
            kl = int(context_lens[req])
            ks = torch.zeros((nn,), dtype=torch.int32)
            ke = torch.arange(kl - nn + 1, kl + 1, dtype=torch.int32)
            scores = fp8_mqa_logits_8h_prefill_paged_ref(
                q_4d[req],
                w_2d[req * nn : (req + 1) * nn],
                kv_fused,
                block_table[req],
                ks,
                ke,
                kl,
                clean_logits=True,
            )
            out_logits[req * nn : (req + 1) * nn, :kl] = scores
        return out_logits

    dec_x = torch.cat([x_seq0[20:24], x_seq1[18:22]], dim=0)
    dec_meta = SimpleNamespace(
        num_seqs=2,
        seq_lens=[4, 4],
        kv_lens=[24, 22],
        num_contexts=0,
        block_table=bt,
        tokens_per_block=page_size,
        max_seq_len=64,
    )
    ref_dec = run_fp8_dsa_indexer(
        dec_x, weights, cache_ref, None, dec_meta, topk=topk, backend="ref"
    )
    got_dec = run_sm103_fp8_dsa_indexer(
        dec_x,
        weights,
        cache_sm,
        None,
        dec_meta,
        topk=topk,
        backend="ref",
        paged_decode_op=exact_cpu_paged_decode_op,
    )
    assert observed_q_shapes == [(2, 4, 8, 128)]
    assert ref_dec is not None and got_dec is not None
    assert torch.equal(got_dec, ref_dec)
    _mqa_mod._DECODE_HEADS_CACHE.clear()


@pytest.mark.cpu_only
def test_prefill_tile_constants() -> None:
    # 16 queries x 8 heads = 128 MMA M-rows per tile, matching 4x query packing over H=32.
    assert PREFILL_BLOCK_Q == 16
    assert INDEXER_NUM_HEADS == 8
    assert PREFILL_BLOCK_Q * INDEXER_NUM_HEADS == 128
    assert PREFILL_BLOCK_N == 128
    assert INDEXER_HEAD_DIM == 128


@pytest.mark.cpu_only
def test_b1_dummy_rows_and_oob_logical_page_do_not_corrupt_live_page0_slot0() -> None:
    """Regression B1: dummy rows (kv_lens=0 or kv_lens=1,next_n=4) and l_page>=max_blocks.

    Verifies:
      1. ``compute_indexer_slot_coords`` emits ``logical_page=-1, offset_in_page=-1`` for any
         ``pos < 0`` (never clamping negative positions to 0).
      2. Dummy rows pointing to ``block_table[req, 0] == 0`` with ``kv_lens=0`` or
         ``kv_lens=1, next_n=4`` MUST leave live physical page 0 slot 0 untouched (for
         ``kv_lens=1, next_n=4``, tokens 0..2 are skipped and only token 3 writes its own page).
      3. Out-of-bounds ``logical_page >= block_table.shape[1]`` (e.g. stale/huge ``kv_lens``)
         is safely skipped without raising or corrupting live cache pages.
    """
    page_size = 16
    num_pages = 4
    k_cache = torch.zeros(
        (num_pages, page_size, 1, INDEXER_CACHE_BYTES_PER_TOKEN), dtype=torch.uint8
    )

    # Pre-populate live physical page 0, slot 0 with a known sentinel pattern.
    sentinel_bytes = torch.arange(INDEXER_CACHE_BYTES_PER_TOKEN, dtype=torch.uint8) + 17
    k_cache[0, 0, 0] = sentinel_bytes.clone()
    live_page0_slot0_before = k_cache[0, 0, 0].clone()

    # Case 1: Dummy request with kv_lens=0, seq_lens=4 (all pos = -4, -3, -2, -1) and
    # block_table[0, 0] = 0 (zero-initialized padding row aliasing live page 0!).
    coords_zero = compute_indexer_slot_coords(
        [4], [0], tokens_per_block=page_size, uniform_next_n=4
    )
    assert coords_zero.logical_page.tolist() == [-1, -1, -1, -1]
    assert coords_zero.offset_in_page.tolist() == [-1, -1, -1, -1]

    gen = torch.Generator().manual_seed(2026)
    k_raw_4 = torch.randn((4, INDEXER_HEAD_DIM), generator=gen).to(torch.bfloat16)
    bt_alias_page0 = torch.tensor([[0, 1]], dtype=torch.int32)
    ml5_indexer_fp8_prologue(
        k_raw_4,
        None,
        None,
        k_cache,
        coords_zero,
        block_table=bt_alias_page0,
    )
    assert torch.equal(k_cache[0, 0, 0], live_page0_slot0_before)

    # Case 2: CUDA-graph MTP verify dummy row with kv_lens=1, next_n=4 -> pos = [-3, -2, -1, 0].
    # First 3 tokens MUST emit (-1, -1); only token 3 has pos=0 (page 0, offset 0 of its own row).
    # Put req 0 on live page 0 (kv_lens=0 dummy) and req 1 on scratch page 2 (kv_lens=1, next_n=4).
    coords_mix = compute_indexer_slot_coords(
        [4, 4], [0, 1], tokens_per_block=page_size, uniform_next_n=4
    )
    assert coords_mix.logical_page.tolist() == [-1, -1, -1, -1, -1, -1, -1, 0]
    assert coords_mix.offset_in_page.tolist() == [-1, -1, -1, -1, -1, -1, -1, 0]

    k_raw_8 = torch.randn((8, INDEXER_HEAD_DIM), generator=gen).to(torch.bfloat16)
    bt_two = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32)
    ml5_indexer_fp8_prologue(
        k_raw_8,
        None,
        None,
        k_cache,
        coords_mix,
        block_table=bt_two,
    )
    # Live page 0 slot 0 remains 100% untouched!
    assert torch.equal(k_cache[0, 0, 0], live_page0_slot0_before)
    # Scratch page 2 slot 0 received token 7 (the sole valid token with pos=0), not tokens 4..6!
    ref_k7 = F.layer_norm(k_raw_8[7:8], (INDEXER_HEAD_DIM,), None, None, eps=1e-6)
    ref_k7_fp8, ref_k7_scale = quantize_fp8_ue8m0(ref_k7, amax_floor=DEFAULT_K_AMAX_FLOOR)
    got_k_fp8, got_k_scale = _unpack_fused_cache(k_cache)
    assert torch.equal(got_k_fp8[2, 0].view(torch.uint8), ref_k7_fp8[0].view(torch.uint8))
    assert float(got_k_scale[2, 0]) == float(ref_k7_scale[0])

    # Case 3: Out-of-bounds logical_page >= block_table.shape[1] (max_blocks=2, l_page=5) safely
    # skipped without IndexError / IMA and without touching live page 0 slot 0.
    oob_coords = IndexerSlotCoords(
        req_id=torch.tensor([0, 1], dtype=torch.int32),
        logical_page=torch.tensor([5, -1], dtype=torch.int32),
        offset_in_page=torch.tensor([0, 0], dtype=torch.int32),
        tokens_per_block=page_size,
    )
    k_cache_snap = k_cache.clone()
    ml5_indexer_fp8_prologue(
        k_raw_4[:2],
        None,
        None,
        k_cache,
        oob_coords,
        block_table=bt_two,
    )
    assert torch.equal(k_cache, k_cache_snap)


@pytest.mark.cpu_only
def test_m1_batched_paged_prefill_clean_logits_fills_neg_inf_past_kv_len() -> None:
    """Regression M1: CLEAN_LOGITS=True on ragged batched prefill fills -inf in [kv_len, max_kv)."""
    page_size = 32
    # Req 0 has kv_len=150 (smaller than req 1's kv_len=320 -> crosses BLOCK_N=128 tile boundary).
    kv_len0, sl0 = 150, 20
    kv_len1, sl1 = 320, 18
    total_q = sl0 + sl1
    gen = torch.Generator().manual_seed(2027)

    q_f = torch.randn((total_q, INDEXER_NUM_HEADS, INDEXER_HEAD_DIM), generator=gen)
    w_f = torch.randn((total_q, INDEXER_NUM_HEADS), generator=gen)
    q_fp8, q_s = quantize_fp8_ue8m0(q_f)
    w_scaled = (w_f * q_s) * ((INDEXER_HEAD_DIM**-0.5) * (INDEXER_NUM_HEADS**-0.5))

    num_pages_req0 = (kv_len0 + page_size - 1) // page_size
    num_pages_req1 = (kv_len1 + page_size - 1) // page_size
    max_blocks = max(num_pages_req0, num_pages_req1)
    num_pages = num_pages_req0 + num_pages_req1 + 2

    k_sep = torch.zeros((num_pages, page_size, INDEXER_HEAD_DIM), dtype=torch.float8_e4m3fn)
    s_sep = torch.zeros((num_pages, page_size), dtype=torch.float32)
    bt = torch.full((2, max_blocks), -1, dtype=torch.int32)

    p_cursor = 0
    for req_idx, kl in enumerate((kv_len0, kv_len1)):
        k_req, s_req = quantize_fp8_ue8m0(torch.randn((kl, INDEXER_HEAD_DIM), generator=gen))
        n_p = (kl + page_size - 1) // page_size
        for lp in range(n_p):
            bt[req_idx, lp] = p_cursor
            lo = lp * page_size
            hi = min(lo + page_size, kl)
            k_sep[p_cursor, : hi - lo] = k_req[lo:hi]
            s_sep[p_cursor, : hi - lo] = s_req[lo:hi]
            p_cursor += 1
    fused = pack_fused_index_cache_pages(k_sep, s_sep)

    # Pre-fill output buffer with finite garbage (+999.0) so any unwritten tail past kv_len0 fails!
    padded_max_kl = ((kv_len1 + 3) // 4) * 4
    dirty_out = torch.full((total_q, padded_max_kl), 999.0, dtype=torch.float32)
    req_specs = [(0, 0, sl0, kv_len0), (1, sl0, sl1, kv_len1)]
    logits_packed, ks_packed, ke_packed = fp8_mqa_logits_8h_batched_prefill_paged(
        q_fp8, w_scaled, fused, bt, req_specs, clean_logits=True, out=dirty_out
    )
    assert logits_packed.shape == (total_q, kv_len1)
    assert ks_packed.shape == (total_q,) and ke_packed.shape == (total_q,)

    # Req 0: valid causal entries match single-req ref; EVERY column >= ke (including [150, 320))
    # MUST be -inf (zero leftover +999.0 garbage).
    ref0 = fp8_mqa_logits_8h_prefill_paged_ref(
        q_fp8[:sl0],
        w_scaled[:sl0],
        fused,
        bt[0],
        ks_packed[:sl0],
        ke_packed[:sl0],
        kv_len0,
        clean_logits=True,
    )
    ref1 = fp8_mqa_logits_8h_prefill_paged_ref(
        q_fp8[sl0:],
        w_scaled[sl0:],
        fused,
        bt[1],
        ks_packed[sl0:],
        ke_packed[sl0:],
        kv_len1,
        clean_logits=True,
    )
    assert torch.equal(logits_packed[:sl0, :kv_len0], ref0)
    assert torch.all(logits_packed[:sl0, kv_len0:kv_len1] == -float("inf"))
    assert torch.equal(logits_packed[sl0:, :kv_len1], ref1)


@pytest.mark.cpu_only
def test_m3_no_hot_path_torch_cat_when_wk_w_t_omitted(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression M3: omitting wk_w_t runs two separate linear ops instead of pack_indexer_wk_w."""
    hidden, page_size, topk = 128, 16, 16
    weights = _make_indexer_weights(hidden_size=hidden, seed=2028)
    gen = torch.Generator().manual_seed(2029)
    x = torch.randn((24, hidden), generator=gen).to(torch.bfloat16)
    bt = torch.tensor([[0, 1]], dtype=torch.int32)
    meta = SimpleNamespace(
        num_seqs=1,
        seq_lens=[24],
        kv_lens=[24],
        num_contexts=1,
        block_table=bt,
        tokens_per_block=page_size,
    )
    cache_a = torch.zeros((4, page_size, 1, INDEXER_CACHE_BYTES_PER_TOKEN), dtype=torch.uint8)
    cache_b = torch.zeros_like(cache_a)

    # Forbid calling pack_indexer_wk_w when wk_w_t=None.
    from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.attention import (
        indexer_prologue as _prologue_mod,
    )

    _, prepacked_wk_w_t = pack_indexer_wk_w(weights.wk, weights.weights_proj)
    ref = run_sm103_fp8_dsa_indexer(
        x, weights, cache_a, None, meta, topk=topk, backend="ref", wk_w_t=prepacked_wk_w_t
    )

    def _forbid_pack(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("pack_indexer_wk_w must not be called on hot path when wk_w_t is None")

    monkeypatch.setattr(_prologue_mod, "pack_indexer_wk_w", _forbid_pack)
    got = run_sm103_fp8_dsa_indexer(
        x, weights, cache_b, None, meta, topk=topk, backend="ref", wk_w_t=None
    )
    assert ref is not None and got is not None
    assert torch.equal(got, ref)
    assert torch.equal(cache_a, cache_b)


@pytest.mark.cpu_only
def test_m4_prefill_paged_ref_bounds_checks_short_block_table() -> None:
    """Regression M4: short block_table with l_pages >= max_blocks safely zero-fills without crash."""
    page_size = 16
    kv_len = 48  # needs 3 logical pages, but block_table only has 2 entries!
    num_q = 8
    gen = torch.Generator().manual_seed(2030)
    q_fp8, _ = quantize_fp8_ue8m0(
        torch.randn((num_q, INDEXER_NUM_HEADS, INDEXER_HEAD_DIM), generator=gen)
    )
    w_scaled = torch.ones((num_q, INDEXER_NUM_HEADS), dtype=torch.float32)
    k_sep = torch.zeros((4, page_size, INDEXER_HEAD_DIM), dtype=torch.float8_e4m3fn)
    s_sep = torch.ones((4, page_size), dtype=torch.float32)
    fused = pack_fused_index_cache_pages(k_sep, s_sep)
    short_bt = torch.tensor([0, 1], dtype=torch.int32)  # max_blocks = 2 < 3
    ks = torch.zeros((num_q,), dtype=torch.int32)
    ke = torch.full((num_q,), kv_len, dtype=torch.int32)

    out = fp8_mqa_logits_8h_prefill_paged(
        q_fp8, w_scaled, fused, short_bt, ks, ke, kv_len, clean_logits=True
    )
    assert out.shape == (num_q, kv_len)
    assert torch.isfinite(out).all()


@pytest.mark.cpu_only
def test_m2_cuda_paged_decode_op_requires_real_schedule_meta() -> None:
    """Verify M2: supplied scheduler_metadata is forwarded verbatim to paged_decode_op
    whereas absent scheduler_metadata falls back to the CPU-only dummy (2, 2) tensor."""
    seen_scheds: list[torch.Tensor] = []

    def _spy_paged_op(q, k_cache, w, kv_lens, block_table, sched, max_ctx, *_extra):
        del q, k_cache, w, block_table
        seen_scheds.append(sched)
        return torch.zeros((int(kv_lens.numel()), int(max_ctx)), dtype=torch.float32)

    weights = _make_indexer_weights(hidden_size=32, n_heads=8, head_dim=128)
    hidden = torch.randn((2, 32), dtype=torch.bfloat16)
    k_cache = torch.zeros((4, 64, 1, 132), dtype=torch.uint8)
    bt = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32)
    real_sched = torch.tensor([[11, 22], [33, 44]], dtype=torch.int32)

    for sched_val in (real_sched, None):
        md = SimpleNamespace(
            num_contexts=0,
            num_seqs=2,
            seq_lens=torch.tensor([1, 1], dtype=torch.int32),
            kv_lens_runtime=torch.tensor([80, 96], dtype=torch.int32),
            max_seq_len=128,
            block_table=bt,
            tokens_per_block=64,
            scheduler_metadata=sched_val,
        )
        run_sm103_fp8_dsa_indexer(
            hidden,
            weights,
            k_cache,
            None,
            md,
            topk=16,
            paged_decode_op=_spy_paged_op,
        )

    assert len(seen_scheds) == 2
    assert seen_scheds[0] is real_sched
    assert tuple(seen_scheds[1].shape) == (2, 2)


# ===========================================================================
# CUDA / Blackwell GPU parity tests (run on GB300 dev jobs)
# ===========================================================================


@_REQUIRES_CUDA
@pytest.mark.parametrize("num_tokens", [1, 4, 16, 128])
def test_cuda_fast_layernorm_bf16_ml5_5632_parity(num_tokens: int) -> None:
    device = torch.device("cuda")
    hidden = 5632
    gen = torch.Generator(device="cpu").manual_seed(900 + num_tokens)
    x = torch.randn((num_tokens, hidden), generator=gen).to(device, torch.bfloat16)
    w = (1.0 + 0.1 * torch.randn(hidden, generator=gen)).to(device, torch.bfloat16)
    b = (0.05 * torch.randn(hidden, generator=gen)).to(device, torch.bfloat16)

    got = fast_layernorm_bf16(x, w, b, eps=1e-6)
    ref = F.layer_norm(x, (hidden,), w, b, eps=1e-6)
    torch.testing.assert_close(got, ref, atol=1.6e-2, rtol=1e-2)


@_REQUIRES_CUDA
@pytest.mark.parametrize("pad_to_32", [False, True])
def test_cuda_ml5_indexer_fp8_prologue_triton_vs_ref(pad_to_32: bool) -> None:
    device = torch.device("cuda")
    page_size = 64
    num_slots, coalesced_layers, active_slot = 16, 3, 2
    seq_lens = [70, 1, 4, 4]
    kv_lens = [70, 130, 195, 68]
    total_tokens = sum(seq_lens)

    gen = torch.Generator(device="cpu").manual_seed(950 + int(pad_to_32))
    k_raw = torch.randn((total_tokens, 128), generator=gen).to(device, torch.bfloat16)
    k_nw = (1.0 + 0.1 * torch.randn(128, generator=gen)).to(device, torch.bfloat16)
    k_nb = (0.05 * torch.randn(128, generator=gen)).to(device, torch.bfloat16)
    q_raw = torch.randn((total_tokens, 8, 128), generator=gen).to(device, torch.bfloat16)
    w_raw = torch.randn((total_tokens, 8), generator=gen).to(device, torch.bfloat16)

    backing_got = torch.zeros(
        (num_slots, coalesced_layers, page_size, 1, INDEXER_CACHE_BYTES_PER_TOKEN),
        dtype=torch.uint8,
        device=device,
    )
    backing_ref = torch.zeros_like(backing_got)
    bt = torch.tensor(
        [[10, 3, 14, 0], [12, 5, 1, 0], [15, 7, 2, 4], [9, 6, 0, 0]],
        dtype=torch.int32,
        device=device,
    )
    coords = compute_indexer_slot_coords(
        seq_lens, kv_lens, tokens_per_block=page_size, device=device
    )

    q_got, w_got = ml5_indexer_fp8_prologue(
        k_raw,
        k_nw,
        k_nb,
        backing_got[:, active_slot],
        coords,
        block_table=bt,
        q_raw=q_raw,
        w_raw=w_raw,
        pad_to_32=pad_to_32,
    )
    q_ref, w_ref = ml5_indexer_fp8_prologue_ref(
        k_raw,
        k_nw,
        k_nb,
        backing_ref[:, active_slot],
        coords,
        block_table=bt,
        q_raw=q_raw,
        w_raw=w_raw,
        pad_to_32=pad_to_32,
    )
    assert q_got is not None and w_got is not None and q_ref is not None and w_ref is not None
    assert torch.equal(q_got.view(torch.uint8), q_ref.view(torch.uint8))
    torch.testing.assert_close(w_got, w_ref, atol=1e-6, rtol=1e-6)
    # K cache scales and FP8 bytes match reference (allowing <=1 ULP BF16 LN rounding).
    k_got, s_got = _unpack_fused_cache(backing_got[:, active_slot])
    k_ref, s_ref = _unpack_fused_cache(backing_ref[:, active_slot])
    torch.testing.assert_close(s_got, s_ref, atol=0.0, rtol=0.0)
    torch.testing.assert_close(k_got.float(), k_ref.float(), atol=1e-1, rtol=1e-1)
    assert int(backing_got[:, 0].sum()) == 0
    assert int(backing_got[:, 1].sum()) == 0


@_REQUIRES_CUDA
def test_cuda_b1_dummy_rows_and_oob_lpage_preserve_live_page0_slot0() -> None:
    """CUDA/Triton regression for B1: uniform + ragged slot coords & prologue bounds."""
    device = torch.device("cuda")
    page_size = 64
    num_pages = 4
    k_cache = torch.zeros(
        (num_pages, page_size, 1, INDEXER_CACHE_BYTES_PER_TOKEN), dtype=torch.uint8, device=device
    )
    sentinel = (torch.arange(INDEXER_CACHE_BYTES_PER_TOKEN, dtype=torch.uint8) + 23).to(device)
    k_cache[0, 0, 0] = sentinel.clone()
    before = k_cache[0, 0, 0].clone()

    # Uniform kernel: req 0 has kv_lens=0 (all 4 tokens invalid), req 1 has kv_lens=1, next_n=4.
    coords_u = compute_indexer_slot_coords(
        torch.tensor([4, 4], dtype=torch.int32, device=device),
        torch.tensor([0, 1], dtype=torch.int32, device=device),
        tokens_per_block=page_size,
        num_tokens=8,
        uniform_next_n=4,
        device=device,
    )
    assert coords_u.logical_page.cpu().tolist() == [-1, -1, -1, -1, -1, -1, -1, 0]
    assert coords_u.offset_in_page.cpu().tolist() == [-1, -1, -1, -1, -1, -1, -1, 0]

    # Ragged kernel: same negative-position invariants.
    coords_r = compute_indexer_slot_coords(
        torch.tensor([4, 4], dtype=torch.int32, device=device),
        torch.tensor([0, 1], dtype=torch.int32, device=device),
        tokens_per_block=page_size,
        num_tokens=8,
        uniform_next_n=None,
        device=device,
    )
    assert torch.equal(coords_u.logical_page, coords_r.logical_page)
    assert torch.equal(coords_u.offset_in_page, coords_r.offset_in_page)

    bt = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32, device=device)
    k_raw = torch.randn((8, INDEXER_HEAD_DIM), device=device, dtype=torch.bfloat16)
    ml5_indexer_fp8_prologue(k_raw, None, None, k_cache, coords_u, block_table=bt)
    assert torch.equal(k_cache[0, 0, 0], before)

    # Out-of-bounds logical_page >= block_table.shape[1] safely skipped on GPU.
    oob = IndexerSlotCoords(
        req_id=torch.tensor([0, 1], dtype=torch.int32, device=device),
        logical_page=torch.tensor([99, -1], dtype=torch.int32, device=device),
        offset_in_page=torch.tensor([0, 0], dtype=torch.int32, device=device),
        tokens_per_block=page_size,
    )
    snap = k_cache.clone()
    ml5_indexer_fp8_prologue(k_raw[:2], None, None, k_cache, oob, block_table=bt)
    assert torch.equal(k_cache, snap)


@_REQUIRES_SM100
def test_sm100_m1_batched_prefill_clean_logits_fills_neg_inf_past_kv_len() -> None:
    """SM100+/SM103 Triton regression for M1: CLEAN_LOGITS=True fills -inf for k_base >= kv_len."""
    device = torch.device("cuda")
    page_size = 64
    kv_len0, sl0 = 150, 20
    kv_len1, sl1 = 384, 18
    total_q = sl0 + sl1
    gen = torch.Generator(device="cpu").manual_seed(2031)

    q_fp8, q_s = quantize_fp8_ue8m0(torch.randn((total_q, 8, 128), generator=gen).to(device))
    w_scaled = (torch.randn((total_q, 8), generator=gen).to(device) * q_s) * (
        (128**-0.5) * (8**-0.5)
    )
    n0 = (kv_len0 + page_size - 1) // page_size
    n1 = (kv_len1 + page_size - 1) // page_size
    max_blocks = max(n0, n1)
    num_pages = n0 + n1 + 2

    k_sep = torch.zeros((num_pages, page_size, 128), dtype=torch.float8_e4m3fn, device=device)
    s_sep = torch.zeros((num_pages, page_size), dtype=torch.float32, device=device)
    bt = torch.full((2, max_blocks), -1, dtype=torch.int32, device=device)
    cur = 0
    for req_idx, kl in enumerate((kv_len0, kv_len1)):
        kr, sr = quantize_fp8_ue8m0(torch.randn((kl, 128), generator=gen).to(device))
        for lp in range((kl + page_size - 1) // page_size):
            bt[req_idx, lp] = cur
            lo = lp * page_size
            hi = min(lo + page_size, kl)
            k_sep[cur, : hi - lo] = kr[lo:hi]
            s_sep[cur, : hi - lo] = sr[lo:hi]
            cur += 1
    fused = pack_fused_index_cache_pages(k_sep, s_sep)

    padded_max_kl = ((kv_len1 + 3) // 4) * 4
    dirty_out = torch.full((total_q, padded_max_kl), 777.0, dtype=torch.float32, device=device)
    logits, ks, ke = fp8_mqa_logits_8h_batched_prefill_paged(
        q_fp8,
        w_scaled,
        fused,
        bt,
        [(0, 0, sl0, kv_len0), (1, sl0, sl1, kv_len1)],
        clean_logits=True,
        out=dirty_out,
    )
    assert torch.all(logits[:sl0, kv_len0:kv_len1] == -float("inf"))
    ref0 = fp8_mqa_logits_8h_prefill_paged_ref(
        q_fp8[:sl0], w_scaled[:sl0], fused, bt[0], ks[:sl0], ke[:sl0], kv_len0, clean_logits=True
    )
    torch.testing.assert_close(logits[:sl0, :kv_len0], ref0, atol=1e-4, rtol=1e-4)


@_REQUIRES_SM100
@pytest.mark.parametrize(("num_q", "kv_len"), [(17, 256), (64, 2304), (128, 4096)])
def test_sm100_prefill_8h_paged_triton_vs_ref(num_q: int, kv_len: int) -> None:
    """Verify 4x query-packed H=8 paged Triton prefill matches FP32 reference on SM100+/SM103."""
    device = torch.device("cuda")
    page_size = 64
    num_pages = (kv_len + page_size - 1) // page_size + 4

    gen = torch.Generator(device="cpu").manual_seed(1100 + num_q + kv_len)
    q_f = torch.randn((num_q, 8, 128), generator=gen).to(device)
    k_f = torch.randn((kv_len, 128), generator=gen).to(device)
    w_f = torch.randn((num_q, 8), generator=gen).to(device)
    q_fp8, q_s = quantize_fp8_ue8m0(q_f)
    k_fp8, k_s = quantize_fp8_ue8m0(k_f)
    w_scaled = (w_f * q_s) * ((128**-0.5) * (8**-0.5))

    perm = torch.randperm(num_pages, generator=gen, dtype=torch.int32).to(device)
    bt = perm[: (kv_len + page_size - 1) // page_size].contiguous()
    k_sep = torch.zeros((num_pages, page_size, 128), dtype=torch.float8_e4m3fn, device=device)
    s_sep = torch.zeros((num_pages, page_size), dtype=torch.float32, device=device)
    for p in range(bt.numel()):
        lo = p * page_size
        hi = min(lo + page_size, kv_len)
        pp = int(bt[p])
        k_sep[pp, : hi - lo] = k_fp8[lo:hi]
        s_sep[pp, : hi - lo] = k_s[lo:hi]
    fused = pack_fused_index_cache_pages(k_sep, s_sep)

    ks = torch.zeros((num_q,), dtype=torch.int32, device=device)
    ke = torch.arange(kv_len - num_q + 1, kv_len + 1, dtype=torch.int32, device=device)

    got = fp8_mqa_logits_8h_prefill_paged(
        q_fp8, w_scaled, fused, bt, ks, ke, kv_len, clean_logits=True
    )
    ref = fp8_mqa_logits_8h_prefill_paged_ref(
        q_fp8, w_scaled, fused, bt, ks, ke, kv_len, clean_logits=True
    )
    torch.testing.assert_close(got, ref, atol=1e-4, rtol=1e-4)

    # Verify causal early-skip with clean_logits=False still matches valid [0, ke) entries exactly.
    got_unclean = fp8_mqa_logits_8h_prefill_paged(
        q_fp8, w_scaled, fused, bt, ks, ke, kv_len, clean_logits=False
    )
    for r in range(num_q):
        end = int(ke[r])
        torch.testing.assert_close(got_unclean[r, :end], ref[r, :end], atol=1e-4, rtol=1e-4)


@_REQUIRES_SM100
@pytest.mark.parametrize("next_n", [1, 4])
def test_sm100_end_to_end_indexer_8h_vs_baseline(next_n: int) -> None:
    """Verify full SM103 8-head prefill + decode parity against baseline ``run_fp8_dsa_indexer``."""
    device = torch.device("cuda")
    hidden, page_size, topk = 5632, 64, 2048
    prefill_len = 2304
    total_len = prefill_len + next_n
    num_pages = (total_len + page_size - 1) // page_size + 4

    weights = _make_indexer_weights(hidden_size=hidden, seed=1200 + next_n, device=device)
    _, wk_w_t = pack_indexer_wk_w(weights.wk, weights.weights_proj)
    wq_b_t = weights.wq_b.t()

    gen = torch.Generator(device="cpu").manual_seed(1300 + next_n)
    x_all = torch.randn((total_len, hidden), generator=gen).to(device, torch.bfloat16)
    bt = torch.arange(num_pages - 1, -1, -1, dtype=torch.int32, device=device).unsqueeze(0)

    cache_base = torch.zeros(
        (num_pages, page_size, 1, INDEXER_CACHE_BYTES_PER_TOKEN), dtype=torch.uint8, device=device
    )
    cache_sm103 = torch.zeros_like(cache_base)

    # 1. Prefill > 2048 tokens.
    prefill_meta = SimpleNamespace(
        num_seqs=1,
        seq_lens=[prefill_len],
        kv_lens=[prefill_len],
        seq_lens_cuda=torch.tensor([prefill_len], dtype=torch.int32, device=device),
        kv_lens_cuda=torch.tensor([prefill_len], dtype=torch.int32, device=device),
        num_contexts=1,
        block_table=bt,
        tokens_per_block=page_size,
        max_seq_len=4096,
    )
    base_pre = run_fp8_dsa_indexer(
        x_all[:prefill_len], weights, cache_base, None, prefill_meta, topk=topk, backend="blackwell"
    )
    sm103_pre = run_sm103_fp8_dsa_indexer(
        x_all[:prefill_len],
        weights,
        cache_sm103,
        None,
        prefill_meta,
        topk=topk,
        backend="sm103",
        wk_w_t=wk_w_t,
        wq_b_t=wq_b_t,
    )
    assert base_pre is not None and sm103_pre is not None
    # Check >= 99.9% Jaccard overlap on top-2048 indices.
    for row in (0, 2047, 2048, prefill_len - 1):
        s_base = set(base_pre[row].tolist())
        s_sm = set(sm103_pre[row].tolist())
        jaccard = len(s_base & s_sm) / max(1, len(s_base | s_sm))
        assert jaccard >= 0.999, f"Prefill row {row} Jaccard {jaccard:.5f} < 0.999"

    # 2. Decode (next_n=1 or MTP verify next_n=4) with native H=8 wrapper.
    decode_meta = SimpleNamespace(
        num_seqs=1,
        seq_lens=[next_n],
        kv_lens=[total_len],
        seq_lens_cuda=torch.tensor([next_n], dtype=torch.int32, device=device),
        kv_lens_cuda=torch.tensor([total_len], dtype=torch.int32, device=device),
        num_contexts=0,
        block_table=bt,
        tokens_per_block=page_size,
        max_seq_len=4096,
    )
    base_dec = run_fp8_dsa_indexer(
        x_all[prefill_len:], weights, cache_base, None, decode_meta, topk=topk, backend="blackwell"
    )
    sm103_dec = run_sm103_fp8_dsa_indexer(
        x_all[prefill_len:],
        weights,
        cache_sm103,
        None,
        decode_meta,
        topk=topk,
        backend="sm103",
        wk_w_t=wk_w_t,
        wq_b_t=wq_b_t,
    )
    assert base_dec is not None and sm103_dec is not None
    for row in range(next_n):
        s_base = set(base_dec[row].tolist())
        s_sm = set(sm103_dec[row].tolist())
        jaccard = len(s_base & s_sm) / max(1, len(s_base | s_sm))
        assert jaccard >= 0.999, f"Decode next_n={next_n} row {row} Jaccard {jaccard:.5f} < 0.999"
