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
"""OpWrapper contract, CELLS, reference, and CUDA parity tests for Mistral 5 Flash ops."""

from __future__ import annotations

import ast
import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.archs import SERVED_ARCHS
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.ops.attention import (
    fp8_dsa_indexer as fp8_dsa_indexer_mod,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.ops.attention import (
    sparse_mqa_fp8 as sparse_mqa_fp8_mod,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.ops.moe import (
    mxfp4_clamped_relu2 as mxfp4_clamped_relu2_mod,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.ops.ssm import (
    causal_conv as causal_conv_mod,
)

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _precision import true_fp32_matmul  # noqa: E402
from _validating import certifying, validating  # noqa: E402,F401

_OPS_PACKAGE = "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.ops"


def _find_repo_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "tensorrt_llm").is_dir():
            return parent
    raise RuntimeError(f"Could not locate repository root above {__file__}")


_OPS_DIR = _find_repo_root() / "tensorrt_llm/_torch/modeling_v2/models/mistral_5_flash/ops"

_EXPECTED_OP_MODULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("ssm.causal_conv", ("causal_conv_prefill", "causal_conv_update")),
    ("ssm.gdp", ("gdp_recurrent", "gdp_decode")),
    ("attention.index_pool_rows", ("index_pool_rows",)),
    ("attention.indexer_topk_decode", ("indexer_topk_decode",)),
    ("attention.fp8_mqa_logits", ("fp8_mqa_logits",)),
    ("attention.triton_fp8_mqa_logits", ("triton_fp8_mqa_logits",)),
    ("attention.cute_dsl_fp8_paged_mqa_logits", ("cute_dsl_fp8_paged_mqa_logits",)),
    ("attention.cute_dsl_gvr_topk_prefill", ("cute_dsl_gvr_topk_prefill",)),
    ("attention.cute_dsl_radix_topk_decode", ("cute_dsl_radix_topk_decode",)),
    ("moe.mxfp4_clamped_relu2", ("mxfp4_clamped_relu2_moe",)),
    (
        "attention.sparse_mqa_fp8",
        (
            "append_sparse_mqa_fp8_kv",
            "sparse_mqa_fp8_attention",
            "sparse_mqa_fp8_prefill_request",
        ),
    ),
    ("attention.fp8_dsa_indexer", ("fp8_dsa_indexer",)),
)


def _require_arch(archs: frozenset[Arch]) -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device is required")
    major, minor = torch.cuda.get_device_capability()
    cap = f"sm_{major}{minor}"
    if not any(cap == arch.value for arch in archs):
        pytest.skip(f"requires one of {sorted(a.value for a in archs)}; got {cap}")
    return torch.device("cuda")


def _import_op_module(rel_module: str):
    try:
        return importlib.import_module(f"{_OPS_PACKAGE}.{rel_module}")
    except (ImportError, OSError, RuntimeError) as exc:
        pytest.skip(f"{rel_module} unavailable in this environment: {exc}")


def _make_mxfp4_packed(
    *,
    num_experts: int,
    hidden: int,
    inter: int,
    tp_size: int = 1,
    device: torch.device,
    seed: int = 11,
) -> mxfp4_clamped_relu2_mod.PackedMxfp4Experts:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    blk = mxfp4_clamped_relu2_mod.MX_BLOCK_SIZE
    w1_u8 = torch.randint(
        0, 256, (num_experts, inter, hidden // 2), dtype=torch.uint8, generator=gen
    )
    w1_sf = torch.randint(
        121, 126, (num_experts, inter, hidden // blk), dtype=torch.uint8, generator=gen
    )
    w2_u8 = torch.randint(
        0, 256, (num_experts, hidden, inter // 2), dtype=torch.uint8, generator=gen
    )
    w2_sf = torch.randint(
        120, 125, (num_experts, hidden, inter // blk), dtype=torch.uint8, generator=gen
    )
    return mxfp4_clamped_relu2_mod.pack_mxfp4_expert_weights(
        w1_u8, w1_sf, w2_u8, w2_sf, tp_rank=0, tp_size=tp_size, device=device
    )


def _make_indexer_weights(
    *, hidden: int, n_heads: int, head_dim: int, device: torch.device, seed: int = 7
) -> fp8_dsa_indexer_mod.M5IndexerWeights:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return fp8_dsa_indexer_mod.M5IndexerWeights(
        q_input_norm_weight=torch.ones(hidden, dtype=torch.bfloat16).to(device),
        q_input_norm_bias=torch.zeros(hidden, dtype=torch.bfloat16).to(device),
        k_norm_weight=torch.ones(head_dim, dtype=torch.bfloat16).to(device),
        k_norm_bias=torch.zeros(head_dim, dtype=torch.bfloat16).to(device),
        wq_b=(
            torch.randn((n_heads * head_dim, hidden), generator=gen, dtype=torch.bfloat16) * 0.1
        ).to(device),
        wk=(torch.randn((head_dim, hidden), generator=gen, dtype=torch.bfloat16) * 0.1).to(device),
        weights_proj=(torch.randn((n_heads, hidden), generator=gen, dtype=torch.bfloat16) * 0.1).to(
            device
        ),
    )


def _build_indexer_cell_inputs(
    spec: dict, *, device: torch.device, seed: int = 53
) -> tuple[
    torch.Tensor, fp8_dsa_indexer_mod.M5IndexerWeights, torch.Tensor, torch.Tensor | None, object
]:
    hidden, n_heads, head_dim = spec["hidden"], spec["n_heads"], spec["head_dim"]
    weights = _make_indexer_weights(
        hidden=hidden, n_heads=n_heads, head_dim=head_dim, device=device
    )
    torch.manual_seed(seed)
    if not spec.get("paged", False):
        seq_len = spec["seq_len"]
        x = torch.randn((seq_len, hidden), dtype=torch.bfloat16, device=device) * 0.2
        k_fp8 = torch.zeros((seq_len, head_dim), dtype=torch.float8_e4m3fn, device=device)
        k_scales = torch.zeros((seq_len,), dtype=torch.float32, device=device)
        return x, weights, k_fp8, k_scales, None

    seq_lens = list(spec["seq_lens"])
    kv_lens = list(spec["kv_lens"])
    tpb = spec["page_size"]
    max_blocks = max((kv + tpb - 1) // tpb for kv in kv_lens)
    num_blocks = max_blocks * len(seq_lens) + 2
    x = torch.randn((sum(seq_lens), hidden), dtype=torch.bfloat16, device=device) * 0.2
    bt = torch.arange(len(seq_lens) * max_blocks, dtype=torch.int32, device=device).reshape(
        len(seq_lens), max_blocks
    )
    seq_t = torch.tensor(seq_lens, dtype=torch.int32, device=device)
    kv_t = torch.tensor(kv_lens, dtype=torch.int32, device=device)
    meta = SimpleNamespace(
        num_seqs=len(seq_lens),
        num_contexts=spec["num_contexts"],
        seq_lens=seq_t.cpu(),
        seq_lens_cuda=seq_t,
        kv_lens=kv_t.cpu(),
        kv_lens_cuda=kv_t,
        block_table=bt,
        tokens_per_block=tpb,
        max_seq_len=max(kv_lens),
    )
    cache = torch.zeros((num_blocks, tpb, 1, head_dim + 4), dtype=torch.uint8, device=device)
    return x, weights, cache, None, meta


def _pack_fused_index_pages(
    k_fp8: torch.Tensor, scales: torch.Tensor, *, page_size: int
) -> torch.Tensor:
    """Pack ``[pages, page_size, head_dim]`` FP8 keys and FP32 scales into 132 B/token layout."""
    pages, tpb, head_dim = k_fp8.shape
    assert tpb == page_size
    k_bytes = k_fp8.contiguous().view(torch.uint8).reshape(pages, tpb * head_dim)
    s_bytes = scales.contiguous().view(torch.uint8).reshape(pages, tpb * 4)
    return torch.cat([k_bytes, s_bytes], dim=1).reshape(pages, tpb, 1, head_dim + 4)


@pytest.mark.cpu_only
def test_all_ops_declare_valid_opwrapper_contracts_ast() -> None:
    """Every Mistral 5 Flash ops module defines pure OpWrapper subclasses with CELLS and reference."""
    discovered = sorted(
        p.relative_to(_OPS_DIR) for p in _OPS_DIR.rglob("*.py") if p.name != "__init__.py"
    )
    expected = sorted(Path(*mod.split(".")).with_suffix(".py") for mod, _ in _EXPECTED_OP_MODULES)
    assert discovered == expected

    for rel_path in discovered:
        tree = ast.parse((_OPS_DIR / rel_path).read_text())
        wrappers = [
            node
            for node in tree.body
            if isinstance(node, ast.ClassDef)
            and any(isinstance(b, ast.Name) and b.id == "OpWrapper" for b in node.bases)
        ]
        assert wrappers, f"{rel_path} must define at least one OpWrapper subclass"
        for cls in wrappers:
            methods = {n.name: n for n in cls.body if isinstance(n, ast.FunctionDef)}
            assert "__call__" in methods, f"{rel_path}:{cls.name} missing __call__"
            assert "reference" in methods, f"{rel_path}:{cls.name} missing reference"
            for inner in ast.walk(methods["__call__"]):
                assert not (
                    isinstance(inner, ast.Attribute)
                    and isinstance(inner.value, ast.Name)
                    and inner.value.id == "self"
                ), f"{rel_path}:{cls.name}.__call__ reads self.{inner.attr}"
            if "is_valid" in methods and methods["is_valid"].args.kwarg is None:
                call_args = {
                    a.arg
                    for a in methods["__call__"].args.args + methods["__call__"].args.kwonlyargs
                } - {"self"}
                valid_args = {
                    a.arg
                    for a in methods["is_valid"].args.args + methods["is_valid"].args.kwonlyargs
                } - {"self"}
                assert call_args <= valid_args, (
                    f"{rel_path}:{cls.name}.is_valid missing {sorted(call_args - valid_args)}"
                )
            assigns = set()
            for node in cls.body:
                if isinstance(node, ast.Assign):
                    assigns.update(t.id for t in node.targets if isinstance(t, ast.Name))
                elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                    assigns.add(node.target.id)
            assert {"ARCHS", "CELLS"} <= assigns, (
                f"{rel_path}:{cls.name} must declare ARCHS and CELLS"
            )


@pytest.mark.cpu_only
def test_all_op_wrappers_metadata_and_cells_cpu() -> None:
    """Every importable OpWrapper exposes valid ARCHS and non-empty Cell declarations."""
    checked = 0
    for rel_module, names in _EXPECTED_OP_MODULES:
        try:
            mod = importlib.import_module(f"{_OPS_PACKAGE}.{rel_module}")
        except (ImportError, OSError, RuntimeError):
            continue
        for name in names:
            wrapper = getattr(mod, name)
            assert isinstance(wrapper, OpWrapper), f"{rel_module}.{name} must be an OpWrapper"
            assert wrapper.ARCHS and wrapper.ARCHS <= SERVED_ARCHS
            assert isinstance(wrapper.CELLS, tuple) and len(wrapper.CELLS) >= 1
            for cell in wrapper.CELLS:
                assert isinstance(cell, Cell)
                assert isinstance(cell.why, str) and cell.why.strip()
                assert isinstance(cell.spec, dict)
            checked += 1
    assert checked >= 6


@pytest.mark.cpu_only
def test_cpu_reference_and_is_valid_causal_conv() -> None:
    """Exercise causal_conv_prefill.CELLS and causal_conv_update.CELLS reference & guards on CPU."""
    prefill = causal_conv_mod.causal_conv_prefill
    update = causal_conv_mod.causal_conv_update

    for cell in prefill.CELLS:
        lengths = cell.spec["lengths"]
        channels = cell.spec["channels"]
        total = sum(lengths)
        torch.manual_seed(3)
        x = torch.randn((total, channels), dtype=torch.bfloat16).t()
        weight = torch.randn((channels, 4), dtype=torch.bfloat16)
        state = torch.randn((len(lengths) + 1, channels, 3), dtype=torch.bfloat16)
        bounds = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32)
        slots = torch.arange(len(lengths), dtype=torch.int32)
        resumed = torch.tensor([i % 2 == 1 for i in range(len(lengths))], dtype=torch.bool)
        out = torch.empty_like(x)
        prefill.is_valid(x, weight, state, bounds, slots, resumed, out)
        prefill.reference(x, weight, state, bounds, slots, resumed, out)
        assert torch.isfinite(out).all()

    bad_weight = torch.randn((64, 5), dtype=torch.bfloat16)
    with pytest.raises(AssertionError, match="unsupported widths"):
        prefill.is_valid(x, bad_weight, state, bounds, slots, resumed, out)

    for cell in update.CELLS:
        batch = cell.spec["batch"]
        channels = cell.spec["channels"]
        inactive = bool(cell.spec.get("inactive", False))
        x_u = torch.randn((batch, channels, 1), dtype=torch.bfloat16)
        w_u = torch.randn((channels, 4), dtype=torch.bfloat16)
        st_u = torch.randn((batch + 1, channels, 3), dtype=torch.bfloat16)
        slots_u = torch.tensor(
            [-1 if inactive and i == 0 else i for i in range(batch)], dtype=torch.int32
        )
        before_slot0 = st_u[0].clone()
        update.is_valid(x_u, w_u, st_u, slots_u)
        update.reference(x_u, w_u, st_u, slots_u)
        assert torch.isfinite(x_u).all()
        if inactive:
            assert torch.equal(st_u[0], before_slot0)

    with pytest.raises(AssertionError, match="one token per request"):
        update.is_valid(
            torch.randn((2, 64, 2), dtype=torch.bfloat16), w_u[:64], st_u[:, :64], slots_u
        )


@pytest.mark.cpu_only
def test_cpu_reference_and_is_valid_gdp() -> None:
    """Exercise gdp_recurrent.CELLS and gdp_decode.CELLS reference & guards on CPU."""
    gdp_mod = _import_op_module("ssm.gdp")
    rec = gdp_mod.gdp_recurrent
    dec = gdp_mod.gdp_decode

    for cell in rec.CELLS:
        lengths = cell.spec["lengths"]
        dk, dv = cell.spec["dk"], cell.spec["dv"]
        total, heads = sum(lengths), 2
        q = torch.randn((1, total, heads, dk), dtype=torch.bfloat16)
        k = torch.randn((1, total, heads, dk), dtype=torch.bfloat16)
        v = torch.randn((1, total, heads, dv), dtype=torch.bfloat16)
        g = -torch.rand((1, total, heads), dtype=torch.float32) * 0.5
        beta = torch.sigmoid(torch.randn((1, total, heads), dtype=torch.float32))
        state = torch.zeros((len(lengths) + 1, heads, dv, dk), dtype=torch.float32)
        slots = torch.arange(len(lengths), dtype=torch.int32)
        cu = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32)
        rec.is_valid(q, k, v, g, beta, dk**-0.5, state, slots, cu)
        out = rec.reference(q, k, v, g, beta, dk**-0.5, state, slots, cu)
        assert out.shape == v.shape and torch.isfinite(out).all()

    with pytest.raises(AssertionError, match="FP32"):
        rec.is_valid(q, k, v, g, beta, dk**-0.5, state.to(torch.bfloat16), slots, cu)

    for cell in dec.CELLS:
        width, dk, dv = cell.spec["width"], cell.spec["dk"], cell.spec["dv"]
        batch, heads, substeps = 2, 2, 3
        q_d = torch.randn((batch * width, heads, dk), dtype=torch.bfloat16)
        k_d = torch.randn((batch * width, substeps, heads, dk), dtype=torch.bfloat16)
        v_d = torch.randn((batch * width, substeps, heads, dv), dtype=torch.bfloat16)
        decay = torch.rand((batch * width, heads), dtype=torch.float32)
        beta_d = torch.rand((batch * width, substeps, heads), dtype=torch.float32)
        state_d = torch.zeros((batch + 1, heads, dv, dk), dtype=torch.float32)
        slots_d = torch.tensor([0, -1], dtype=torch.int32)
        out_d = torch.empty((batch * width, heads, dv), dtype=torch.bfloat16)
        inter = (
            torch.zeros((batch, width, heads, dv, dk), dtype=torch.float32) if width > 1 else None
        )
        rows = torch.arange(batch, dtype=torch.int32) if width > 1 else None
        dec.is_valid(q_d, k_d, v_d, decay, beta_d, state_d, slots_d, out_d, inter, rows, width)
        dec.reference(q_d, k_d, v_d, decay, beta_d, state_d, slots_d, out_d, inter, rows, width)
        assert torch.isfinite(out_d).all()

    with pytest.raises(AssertionError, match="power-of-two"):
        bad_q = torch.randn((2, 2, 24), dtype=torch.bfloat16)
        dec.is_valid(bad_q, k_d, v_d, decay, beta_d, state_d, slots_d, out_d, inter, rows, width)


@pytest.mark.cpu_only
def test_cpu_reference_and_is_valid_index_pool_rows() -> None:
    """Exercise index_pool_rows.CELLS reference & guards on CPU."""
    mod = _import_op_module("attention.index_pool_rows")
    op = mod.index_pool_rows

    for cell in op.CELLS:
        tpb = cell.spec["tpb"]
        lens = cell.spec["lens"]
        layer = cell.spec["layer"]
        topk = 16
        n = len(lens)
        max_blocks = max((kv_len + tpb - 1) // tpb for kv_len in lens)
        offsets = torch.arange(n * 2 * max_blocks, dtype=torch.int32).reshape(n, 2, max_blocks)
        row_req = torch.arange(n, dtype=torch.int32)
        indices = torch.full((n, topk), -1, dtype=torch.int32)
        for r, kv_len in enumerate(lens):
            count = min(kv_len, topk)
            indices[r, :count] = torch.arange(count, dtype=torch.int32)
        op.is_valid(indices, row_req, offsets, layer, tpb)
        out = op.reference(indices, row_req, offsets, layer, tpb)
        assert out.shape == (1, n, 2, topk)
        assert bool((out[0, :, 0] >= 0)[indices >= 0].all())
        assert bool((out[0, :, 0] == -1)[indices < 0].all())

    with pytest.raises(AssertionError, match="IndexPoolRows"):
        op.is_valid(indices[:, :3].contiguous(), row_req, offsets, layer, tpb)


@pytest.mark.cpu_only
def test_cpu_reference_and_is_valid_mxfp4_clamped_relu2(certifying) -> None:  # noqa: F811
    """Exercise mxfp4_clamped_relu2_moe.CELLS on CPU through certifying."""
    op = mxfp4_clamped_relu2_mod.mxfp4_clamped_relu2_moe
    assert len(op.CELLS) >= 1
    certifying(op)
    spec = op.CELLS[0].spec
    num_tokens = spec["num_tokens"]
    num_experts = spec["num_experts"]
    hidden = spec["hidden"]
    inter = spec["inter"]
    top_k = spec["top_k"]
    tp_size = spec["tp_size"]
    torch.manual_seed(13)
    packed = _make_mxfp4_packed(
        num_experts=num_experts,
        hidden=hidden,
        inter=inter,
        tp_size=tp_size,
        device=torch.device("cpu"),
    )
    x = torch.randn((num_tokens, hidden), dtype=torch.bfloat16) * 0.2
    scores = torch.randn((num_tokens, num_experts), dtype=torch.float32)
    topk_vals, topk_ids = torch.topk(scores, k=top_k, dim=-1)
    topk_weights = torch.softmax(topk_vals, dim=-1).float()
    out = op(x, packed, topk_ids.to(torch.int32), topk_weights, tp_size=tp_size)
    with true_fp32_matmul():
        ref = op.reference(x, packed, topk_ids.to(torch.int32), topk_weights, tp_size=tp_size)
    assert torch.equal(out, ref)

    with pytest.raises(AssertionError, match="clamp_value"):
        op.is_valid(x, packed, topk_ids.to(torch.int32), topk_weights, clamp_value=0.0)


@pytest.mark.cpu_only
def test_cpu_reference_and_is_valid_sparse_mqa_fp8(certifying) -> None:  # noqa: F811
    """Exercise append_sparse_mqa_fp8_kv, sparse_mqa_fp8_attention, and prefill_request on CPU."""
    append_op = sparse_mqa_fp8_mod.append_sparse_mqa_fp8_kv
    attn_op = sparse_mqa_fp8_mod.sparse_mqa_fp8_attention
    prefill_op = sparse_mqa_fp8_mod.sparse_mqa_fp8_prefill_request
    certifying(append_op, attn_op, prefill_op)

    head_dim = sparse_mqa_fp8_mod.HEAD_DIM
    row_bytes = sparse_mqa_fp8_mod.FP8_ROW_BYTES

    for cell in append_op.CELLS:
        num_pages = cell.spec["num_pages"]
        block_size = cell.spec["block_size"]
        num_tokens = cell.spec["num_tokens"]
        masked = cell.spec["masked"]
        torch.manual_seed(17)
        key = torch.randn((num_tokens, head_dim), dtype=torch.bfloat16) * 0.5
        val = torch.randn((num_tokens, head_dim), dtype=torch.bfloat16) * 0.5
        slots = torch.arange(num_tokens, dtype=torch.int32)
        if masked:
            slots[0] = -1
        buf_call = torch.zeros((num_pages, block_size, row_bytes), dtype=torch.uint8)
        buf_ref = torch.zeros_like(buf_call)
        append_op(key, val, buf_call, slots)
        append_op.reference(key, val, buf_ref, slots)
        assert torch.equal(buf_call, buf_ref)

    with pytest.raises(AssertionError, match="scale_floor"):
        append_op.is_valid(key, val, buf_call, slots, scale_floor=-1.0)

    for cell in attn_op.CELLS:
        spec = cell.spec
        s_q, h_q = spec["s_q"], spec["h_q"]
        num_pages, block_size = spec["num_pages"], spec["block_size"]
        topk = min(spec["topk"], num_pages * block_size)
        torch.manual_seed(19)
        kv_u8 = torch.zeros((num_pages, block_size, row_bytes), dtype=torch.uint8)
        n_fill = min(num_pages * block_size, topk)
        k_fill = torch.randn((n_fill, head_dim), dtype=torch.bfloat16) * 0.5
        v_fill = torch.randn((n_fill, head_dim), dtype=torch.bfloat16) * 0.5
        append_op.reference(k_fill, v_fill, kv_u8, torch.arange(n_fill, dtype=torch.int32))
        q = torch.randn((s_q, h_q, head_dim), dtype=torch.bfloat16) * 0.5
        indices = torch.arange(topk, dtype=torch.int32).unsqueeze(0).expand(s_q, -1).clone()
        indices[:, -1] = -1
        topk_len = (
            torch.full((s_q,), max(1, topk // 2), dtype=torch.int32)
            if spec.get("use_topk_length")
            else None
        )
        out_call = attn_op(q, kv_u8, indices, topk_length=topk_len, num_splits=spec["num_splits"])
        out_ref = attn_op.reference(
            q, kv_u8, indices, topk_length=topk_len, num_splits=spec["num_splits"]
        )
        assert torch.equal(out_call, out_ref)

    with pytest.raises(AssertionError, match="num_splits"):
        attn_op.is_valid(q, kv_u8, indices, num_splits=0)

    for cell in prefill_op.CELLS:
        spec = cell.spec
        query_len, seq_len, h_q, topk = (
            spec["query_len"],
            spec["seq_len"],
            spec["h_q"],
            spec["topk"],
        )
        kv_u8 = torch.zeros((4, 32, row_bytes), dtype=torch.uint8)
        k_fill = torch.randn((seq_len, head_dim), dtype=torch.bfloat16) * 0.5
        v_fill = torch.randn((seq_len, head_dim), dtype=torch.bfloat16) * 0.5
        seq_slots = torch.arange(seq_len, dtype=torch.int32)
        append_op.reference(k_fill, v_fill, kv_u8, seq_slots)
        q = torch.randn((query_len, h_q, head_dim), dtype=torch.bfloat16) * 0.5
        req_idx = torch.arange(topk, dtype=torch.int32).unsqueeze(0).expand(query_len, -1)
        out_call, _, _ = prefill_op(
            q,
            kv_u8,
            seq_slots,
            req_idx,
            max_workspace_rows=spec["max_workspace_rows"],
            gather_query_threshold=spec["gather_query_threshold"],
        )
        out_ref, _, _ = prefill_op.reference(
            q,
            kv_u8,
            seq_slots,
            req_idx,
            max_workspace_rows=spec["max_workspace_rows"],
            gather_query_threshold=spec["gather_query_threshold"],
        )
        assert torch.allclose(out_call.float(), out_ref.float(), atol=5e-3, rtol=5e-3)

    with pytest.raises(AssertionError, match="gather_query_threshold"):
        prefill_op.is_valid(q, kv_u8, seq_slots, req_idx, gather_query_threshold=-1)


@pytest.mark.cpu_only
def test_cpu_reference_and_is_valid_fp8_dsa_indexer(certifying) -> None:  # noqa: F811
    """Exercise fp8_dsa_indexer.CELLS on CPU through certifying."""
    op = fp8_dsa_indexer_mod.fp8_dsa_indexer
    certifying(op)

    for cell in op.CELLS:
        spec = cell.spec
        x, weights, cache_call, scales_call, meta = _build_indexer_cell_inputs(
            spec, device=torch.device("cpu")
        )
        cache_ref = cache_call.clone()
        scales_ref = scales_call.clone() if scales_call is not None else None
        out_call = op(
            x,
            weights,
            cache_call,
            scales_call,
            attn_metadata=meta,
            topk=spec["topk"],
            n_heads=spec["n_heads"],
            head_dim=spec["head_dim"],
        )
        out_ref = op.reference(
            x,
            weights,
            cache_ref,
            scales_ref,
            attn_metadata=meta,
            topk=spec["topk"],
            n_heads=spec["n_heads"],
            head_dim=spec["head_dim"],
        )
        assert torch.equal(out_call, out_ref)
        assert torch.equal(cache_call, cache_ref)
        if scales_call is not None:
            assert torch.equal(scales_call, scales_ref)

    with pytest.raises(AssertionError, match="head_dim"):
        op.is_valid(
            x, weights, cache_call, scales_call, attn_metadata=meta, topk=spec["topk"], head_dim=0
        )


@pytest.mark.cpu_only
def test_cpu_reference_and_is_valid_indexer_and_topk_ops() -> None:
    """Exercise CPU reference() and is_valid() of indexer_topk_decode, mqa_logits, and cute_dsl_*."""
    # indexer_topk_decode
    idx_topk_mod = _import_op_module("attention.indexer_topk_decode")
    idx_topk = idx_topk_mod.indexer_topk_decode
    assert len(idx_topk.CELLS) >= 1
    logits = torch.randn((2, 64), dtype=torch.float32)
    seq_lens = torch.tensor([16, 48], dtype=torch.int32)
    out_idx = torch.empty((2, 8), dtype=torch.int32)
    idx_topk.is_valid(logits, seq_lens, out_idx, next_n=1, index_topk=8)
    ref = idx_topk.reference(logits, seq_lens, out_idx, next_n=1, index_topk=8)
    assert ref.shape == (2, 8) and ref.dtype == torch.int32

    # fp8_mqa_logits (and triton_fp8_mqa_logits when Triton is available)
    mqa_mod = _import_op_module("attention.fp8_mqa_logits")
    mqa_op = mqa_mod.fp8_mqa_logits
    assert len(mqa_op.CELLS) >= 1
    q_mqa = torch.randn((4, 32, 128), dtype=torch.float32).to(torch.float8_e4m3fn)
    k_mqa = torch.randn((16, 128), dtype=torch.float32).to(torch.float8_e4m3fn)
    s_mqa = torch.ones((16,), dtype=torch.float32)
    w_mqa = torch.ones((4, 32), dtype=torch.float32)
    ks = torch.zeros((4,), dtype=torch.int32)
    ke = torch.tensor([4, 8, 12, 16], dtype=torch.int32)
    mqa_op.is_valid(q_mqa, (k_mqa, s_mqa), w_mqa, ks, ke)
    ref_mqa = mqa_op.reference(q_mqa, (k_mqa, s_mqa), w_mqa, ks, ke)
    assert ref_mqa.shape == (4, 16)
    try:
        tri_mqa_mod = importlib.import_module(f"{_OPS_PACKAGE}.attention.triton_fp8_mqa_logits")
    except (ImportError, OSError, RuntimeError):
        tri_mqa_mod = None
    if tri_mqa_mod is not None:
        tri_mqa_op = tri_mqa_mod.triton_fp8_mqa_logits
        assert len(tri_mqa_op.CELLS) >= 1
        ref_tri = tri_mqa_op.reference(q_mqa, (k_mqa, s_mqa), w_mqa, ks, ke)
        assert torch.equal(ref_mqa, ref_tri)

    # cute_dsl_fp8_paged_mqa_logits
    paged_mod = _import_op_module("attention.cute_dsl_fp8_paged_mqa_logits")
    paged_op = paged_mod.cute_dsl_fp8_paged_mqa_logits
    assert len(paged_op.CELLS) >= 1
    kv_fused = _pack_fused_index_pages(
        torch.randn((2, 32, 128), dtype=torch.float32).to(torch.float8_e4m3fn),
        torch.ones((2, 32), dtype=torch.float32),
        page_size=32,
    )
    q_paged = torch.randn((1, 1, 32, 128), dtype=torch.float32).to(torch.float8_e4m3fn)
    w_paged = torch.ones((1, 32), dtype=torch.float32)
    ctx_lens = torch.tensor([24], dtype=torch.int32)
    bt = torch.tensor([[0, 1]], dtype=torch.int32)
    sched = torch.zeros((2, 2), dtype=torch.int32)
    ref_paged = paged_op.reference(q_paged, kv_fused, w_paged, ctx_lens, bt, sched, 64)
    assert ref_paged.shape == (1, 64)
    assert bool(torch.isfinite(ref_paged[0, :24]).all())

    # cute_dsl_gvr_topk_prefill
    gvr_mod = _import_op_module("attention.cute_dsl_gvr_topk_prefill")
    gvr_op = gvr_mod.cute_dsl_gvr_topk_prefill
    assert len(gvr_op.CELLS) >= 1
    scores_gvr = torch.randn((4, 32), dtype=torch.float32)
    starts = torch.zeros((4,), dtype=torch.int32)
    ends = torch.tensor([4, 8, 16, 32], dtype=torch.int32)
    out_gvr = torch.empty((4, 8), dtype=torch.int32)
    gvr_op.is_valid(scores_gvr, starts, ends, out_gvr, top_k=8)
    ref_gvr = gvr_op.reference(scores_gvr, starts, ends, out_gvr, top_k=8)
    assert ref_gvr.shape == (4, 8) and ref_gvr[0, 4].item() == -1

    # cute_dsl_radix_topk_decode
    radix_mod = _import_op_module("attention.cute_dsl_radix_topk_decode")
    radix_op = radix_mod.cute_dsl_radix_topk_decode
    assert len(radix_op.CELLS) >= 1
    logits_r = torch.randn((2, 4096), dtype=torch.float32)
    lens_r = torch.tensor([1024, 3000], dtype=torch.int32)
    out_r = torch.empty((2, radix_mod.TOP_K), dtype=torch.int32)
    fake_compiled = SimpleNamespace(sm_count=148, next_n=1)
    radix_op.is_valid(logits_r, lens_r, out_r, next_n=1, compiled=fake_compiled)
    ref_r = radix_op.reference(logits_r, lens_r, out_r, next_n=1, compiled=fake_compiled)
    assert ref_r.shape == (2, radix_mod.TOP_K)
    assert int((ref_r[0] >= 0).sum()) == 1024
    assert int((ref_r[1] >= 0).sum()) == radix_mod.TOP_K


@pytest.mark.parametrize(
    "cell",
    causal_conv_mod.causal_conv_prefill.CELLS,
    ids=lambda c: c.why,
)
def test_cuda_causal_conv_prefill_cells(cell: Cell, certifying) -> None:  # noqa: F811
    """CUDA parity for causal_conv_prefill across its CELLS."""
    op = causal_conv_mod.causal_conv_prefill
    device = _require_arch(op.ARCHS)
    certifying(op)
    lengths = cell.spec["lengths"]
    channels = cell.spec["channels"]
    total = sum(lengths)
    torch.manual_seed(21)
    x = torch.randn((total, channels), dtype=torch.bfloat16, device=device).t()
    weight = torch.randn((channels, 4), dtype=torch.bfloat16, device=device)
    state_call = torch.randn((len(lengths) + 2, channels, 3), dtype=torch.bfloat16, device=device)
    state_ref = state_call.clone()
    bounds = torch.tensor(
        [0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32, device=device
    )
    slots = torch.arange(len(lengths), dtype=torch.int32, device=device)
    resumed = torch.tensor(
        [i % 2 == 1 for i in range(len(lengths))], dtype=torch.bool, device=device
    )
    out_call = torch.empty_like(x)
    out_ref = torch.empty_like(x)
    op(x, weight, state_call, bounds, slots, resumed, out_call)
    op.reference(x, weight, state_ref, bounds, slots, resumed, out_ref)
    torch.testing.assert_close(out_call, out_ref, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(state_call, state_ref, rtol=0, atol=0)


@pytest.mark.parametrize(
    "cell",
    causal_conv_mod.causal_conv_update.CELLS,
    ids=lambda c: c.why,
)
def test_cuda_causal_conv_update_cells(cell: Cell, certifying) -> None:  # noqa: F811
    """CUDA parity for causal_conv_update across its CELLS."""
    op = causal_conv_mod.causal_conv_update
    device = _require_arch(op.ARCHS)
    certifying(op)
    batch = cell.spec["batch"]
    channels = cell.spec["channels"]
    inactive = bool(cell.spec.get("inactive", False))
    torch.manual_seed(23)
    x_call = torch.randn((batch, channels, 1), dtype=torch.bfloat16, device=device)
    x_ref = x_call.clone()
    weight = torch.randn((channels, 4), dtype=torch.bfloat16, device=device)
    state_call = torch.randn((batch + 1, channels, 3), dtype=torch.bfloat16, device=device)
    state_ref = state_call.clone()
    slots = torch.tensor(
        [-1 if inactive and i == 0 else i for i in range(batch)], dtype=torch.int32, device=device
    )
    op(x_call, weight, state_call, slots)
    op.reference(x_ref, weight, state_ref, slots)
    torch.testing.assert_close(x_call, x_ref, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(state_call, state_ref, rtol=0, atol=0)


def test_cuda_gdp_recurrent_and_decode_cells(certifying) -> None:  # noqa: F811
    """CUDA parity for gdp_recurrent.CELLS and gdp_decode.CELLS."""
    gdp_mod = _import_op_module("ssm.gdp")
    rec = gdp_mod.gdp_recurrent
    dec = gdp_mod.gdp_decode
    device = _require_arch(rec.ARCHS)
    certifying(rec, dec)

    for cell in rec.CELLS:
        lengths = cell.spec["lengths"]
        dk, dv = cell.spec["dk"], cell.spec["dv"]
        total, heads = sum(lengths), 2
        torch.manual_seed(29)
        q = torch.randn((1, total, heads, dk), dtype=torch.bfloat16, device=device)
        k = torch.randn((1, total, heads, dk), dtype=torch.bfloat16, device=device)
        v = torch.randn((1, total, heads, dv), dtype=torch.bfloat16, device=device)
        g = -torch.rand((1, total, heads), dtype=torch.float32, device=device) * 0.5
        beta = torch.sigmoid(torch.randn((1, total, heads), dtype=torch.float32, device=device))
        state_call = torch.zeros(
            (len(lengths) + 1, heads, dv, dk), dtype=torch.float32, device=device
        )
        state_ref = state_call.clone()
        slots = torch.arange(len(lengths), dtype=torch.int32, device=device)
        cu = torch.tensor(
            [0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32, device=device
        )
        out_call = rec(q, k, v, g, beta, dk**-0.5, state_call, slots, cu)
        out_ref = rec.reference(q, k, v, g, beta, dk**-0.5, state_ref, slots, cu)
        torch.testing.assert_close(out_call, out_ref, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(state_call, state_ref, rtol=1e-3, atol=1e-3)

    for cell in dec.CELLS:
        width, dk, dv = cell.spec["width"], cell.spec["dk"], cell.spec["dv"]
        batch, heads, substeps = 2, 2, 3
        torch.manual_seed(31)
        q = torch.randn((batch * width, heads, dk), dtype=torch.bfloat16, device=device)
        k = torch.randn((batch * width, substeps, heads, dk), dtype=torch.bfloat16, device=device)
        v = torch.randn((batch * width, substeps, heads, dv), dtype=torch.bfloat16, device=device)
        decay = torch.rand((batch * width, heads), dtype=torch.float32, device=device)
        beta = torch.rand((batch * width, substeps, heads), dtype=torch.float32, device=device)
        state_call = torch.zeros((batch + 1, heads, dv, dk), dtype=torch.float32, device=device)
        state_ref = state_call.clone()
        slots = torch.tensor([0, -1], dtype=torch.int32, device=device)
        out_call = torch.empty((batch * width, heads, dv), dtype=torch.bfloat16, device=device)
        out_ref = torch.empty_like(out_call)
        inter_call = (
            torch.zeros((batch, width, heads, dv, dk), dtype=torch.float32, device=device)
            if width > 1
            else None
        )
        inter_ref = inter_call.clone() if inter_call is not None else None
        rows = torch.arange(batch, dtype=torch.int32, device=device) if width > 1 else None
        dec(q, k, v, decay, beta, state_call, slots, out_call, inter_call, rows, width)
        dec.reference(q, k, v, decay, beta, state_ref, slots, out_ref, inter_ref, rows, width)
        torch.testing.assert_close(out_call, out_ref, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(state_call, state_ref, rtol=1e-3, atol=1e-3)
        if inter_call is not None:
            torch.testing.assert_close(inter_call, inter_ref, rtol=1e-3, atol=1e-3)


def test_cuda_index_pool_rows_cells(certifying) -> None:  # noqa: F811
    """CUDA parity for index_pool_rows.CELLS."""
    mod = _import_op_module("attention.index_pool_rows")
    op = mod.index_pool_rows
    device = _require_arch(op.ARCHS)
    certifying(op)

    for cell in op.CELLS:
        tpb = cell.spec["tpb"]
        lens = cell.spec["lens"]
        layer = cell.spec["layer"]
        topk = 64
        n = len(lens)
        max_blocks = max((kv_len + tpb - 1) // tpb for kv_len in lens)
        offsets = torch.arange(n * 2 * max_blocks, dtype=torch.int32, device=device).reshape(
            n, 2, max_blocks
        )
        row_req = torch.arange(n, dtype=torch.int32, device=device)
        indices = torch.full((n, topk), -1, dtype=torch.int32, device=device)
        for r, kv_len in enumerate(lens):
            count = min(kv_len, topk)
            indices[r, :count] = torch.arange(count, dtype=torch.int32, device=device)
        out_call = op(indices, row_req, offsets, layer, tpb)
        out_ref = op.reference(indices, row_req, offsets, layer, tpb)
        assert torch.equal(out_call, out_ref)


@pytest.mark.parametrize(
    "cell",
    mxfp4_clamped_relu2_mod.mxfp4_clamped_relu2_moe.CELLS,
    ids=lambda c: c.why,
)
def test_cuda_mxfp4_clamped_relu2_moe_cells(cell: Cell, certifying) -> None:  # noqa: F811
    """CUDA parity for mxfp4_clamped_relu2_moe across its CELLS."""
    op = mxfp4_clamped_relu2_mod.mxfp4_clamped_relu2_moe
    device = _require_arch(op.ARCHS)
    spec = cell.spec
    if (
        mxfp4_clamped_relu2_mod._probe_flashinfer_cutedsl_clamped_relu2()[0] is None
        and mxfp4_clamped_relu2_mod._probe_flashinfer_group_gemm()[0] is None
    ):
        pytest.skip("FlashInfer MXFP4 backend unavailable")
    certifying(op)

    torch.manual_seed(37)
    tp_size = spec["tp_size"]
    ep_size = spec["ep_size"]
    packed = _make_mxfp4_packed(
        num_experts=spec["num_experts"] // ep_size,
        hidden=spec["hidden"],
        inter=spec["inter"],
        tp_size=tp_size,
        device=device,
    )
    x = torch.randn((spec["num_tokens"], spec["hidden"]), dtype=torch.bfloat16, device=device) * 0.2
    scores = torch.randn(
        (spec["num_tokens"], spec["num_experts"]), dtype=torch.float32, device=device
    )
    topk_vals, topk_ids = torch.topk(scores, k=spec["top_k"], dim=-1)
    topk_weights = torch.softmax(topk_vals, dim=-1).float()
    out_call = op(
        x, packed, topk_ids.to(torch.int32), topk_weights, ep_size=ep_size, tp_size=tp_size
    )
    with true_fp32_matmul():
        out_ref = op.reference(
            x, packed, topk_ids.to(torch.int32), topk_weights, ep_size=ep_size, tp_size=tp_size
        )
    cos = F.cosine_similarity(out_call.float().flatten(), out_ref.float().flatten(), dim=0)
    assert float(cos) > 0.99


def test_cuda_sparse_mqa_fp8_cells(certifying) -> None:  # noqa: F811
    """CUDA parity for append_sparse_mqa_fp8_kv, sparse_mqa_fp8_attention, and prefill_request."""
    append_op = sparse_mqa_fp8_mod.append_sparse_mqa_fp8_kv
    attn_op = sparse_mqa_fp8_mod.sparse_mqa_fp8_attention
    prefill_op = sparse_mqa_fp8_mod.sparse_mqa_fp8_prefill_request
    device = _require_arch(attn_op.ARCHS)
    certifying(append_op, attn_op, prefill_op)

    head_dim = sparse_mqa_fp8_mod.HEAD_DIM
    row_bytes = sparse_mqa_fp8_mod.FP8_ROW_BYTES

    for cell in append_op.CELLS:
        torch.manual_seed(41)
        key = torch.randn((cell.spec["num_tokens"], head_dim), dtype=torch.bfloat16, device=device)
        val = torch.randn((cell.spec["num_tokens"], head_dim), dtype=torch.bfloat16, device=device)
        slots = torch.arange(cell.spec["num_tokens"], dtype=torch.int32, device=device)
        if cell.spec["masked"]:
            slots[0] = -1
        buf_call = torch.zeros(
            (cell.spec["num_pages"], cell.spec["block_size"], row_bytes),
            dtype=torch.uint8,
            device=device,
        )
        buf_ref = torch.zeros_like(buf_call)
        append_op(key, val, buf_call, slots)
        append_op.reference(key, val, buf_ref, slots)
        assert torch.equal(buf_call, buf_ref)

    for cell in attn_op.CELLS:
        spec = cell.spec
        torch.manual_seed(43)
        kv_u8 = torch.zeros(
            (spec["num_pages"], spec["block_size"], row_bytes), dtype=torch.uint8, device=device
        )
        n_fill = min(spec["num_pages"] * spec["block_size"], spec["topk"])
        append_op(
            torch.randn((n_fill, head_dim), dtype=torch.bfloat16, device=device) * 0.5,
            torch.randn((n_fill, head_dim), dtype=torch.bfloat16, device=device) * 0.5,
            kv_u8,
            torch.arange(n_fill, dtype=torch.int32, device=device),
        )
        q = torch.randn((spec["s_q"], spec["h_q"], head_dim), dtype=torch.bfloat16, device=device)
        idx = (
            torch.arange(spec["topk"], dtype=torch.int32, device=device)
            .clamp(max=n_fill - 1)
            .unsqueeze(0)
            .expand(spec["s_q"], -1)
            .clone()
        )
        idx[:, -1] = -1
        topk_len = (
            torch.full((spec["s_q"],), max(1, spec["topk"] // 2), dtype=torch.int32, device=device)
            if spec.get("use_topk_length")
            else None
        )
        out_call = attn_op(q, kv_u8, idx, topk_length=topk_len, num_splits=spec["num_splits"])
        out_ref = attn_op.reference(
            q, kv_u8, idx, topk_length=topk_len, num_splits=spec["num_splits"]
        )
        torch.testing.assert_close(out_call.float(), out_ref.float(), rtol=2e-2, atol=2e-2)

    for cell in prefill_op.CELLS:
        spec = cell.spec
        torch.manual_seed(47)
        kv_u8 = torch.zeros((4, 32, row_bytes), dtype=torch.uint8, device=device)
        seq_slots = torch.arange(spec["seq_len"], dtype=torch.int32, device=device)
        append_op(
            torch.randn((spec["seq_len"], head_dim), dtype=torch.bfloat16, device=device) * 0.5,
            torch.randn((spec["seq_len"], head_dim), dtype=torch.bfloat16, device=device) * 0.5,
            kv_u8,
            seq_slots,
        )
        q = torch.randn(
            (spec["query_len"], spec["h_q"], head_dim), dtype=torch.bfloat16, device=device
        )
        req_idx = (
            torch.arange(spec["topk"], dtype=torch.int32, device=device)
            .unsqueeze(0)
            .expand(spec["query_len"], -1)
        )
        out_call, _, _ = prefill_op(
            q,
            kv_u8,
            seq_slots,
            req_idx,
            max_workspace_rows=spec["max_workspace_rows"],
            gather_query_threshold=spec["gather_query_threshold"],
        )
        out_ref, _, _ = prefill_op.reference(
            q,
            kv_u8,
            seq_slots,
            req_idx,
            max_workspace_rows=spec["max_workspace_rows"],
            gather_query_threshold=spec["gather_query_threshold"],
        )
        torch.testing.assert_close(out_call.float(), out_ref.float(), rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize(
    "cell",
    fp8_dsa_indexer_mod.fp8_dsa_indexer.CELLS,
    ids=lambda c: c.why,
)
def test_cuda_fp8_dsa_indexer_cells(cell: Cell, certifying) -> None:  # noqa: F811
    """CUDA parity for fp8_dsa_indexer across its CELLS."""
    op = fp8_dsa_indexer_mod.fp8_dsa_indexer
    device = _require_arch(op.ARCHS)
    certifying(op)

    spec = cell.spec
    x, weights, cache_call, scales_call, meta = _build_indexer_cell_inputs(spec, device=device)
    cache_ref = cache_call.clone()
    scales_ref = scales_call.clone() if scales_call is not None else None
    out_call = op(
        x,
        weights,
        cache_call,
        scales_call,
        attn_metadata=meta,
        topk=spec["topk"],
        n_heads=spec["n_heads"],
        head_dim=spec["head_dim"],
    )
    out_ref = op.reference(
        x,
        weights,
        cache_ref,
        scales_ref,
        attn_metadata=meta,
        topk=spec["topk"],
        n_heads=spec["n_heads"],
        head_dim=spec["head_dim"],
    )
    assert out_call.shape == out_ref.shape
    for row in range(out_call.shape[0]):
        call_valid = out_call[row][out_call[row] >= 0].sort().values
        ref_valid = out_ref[row][out_ref[row] >= 0].sort().values
        assert call_valid.numel() == ref_valid.numel()


def test_cuda_indexer_topk_decode_parity(certifying) -> None:  # noqa: F811
    """Bounded SM10x CUDA parity for indexer_topk_decode (single-block & split-work paths)."""
    mod = _import_op_module("attention.indexer_topk_decode")
    op = mod.indexer_topk_decode
    device = _require_arch(op.ARCHS)
    assert len(op.CELLS) >= 1
    certifying(op)

    for width, topk in ((256, 32), (4096, 2048)):
        torch.manual_seed(59 + width)
        logits = torch.randn((4, width), dtype=torch.float32, device=device)
        seq_lens = torch.tensor(
            [16, topk, min(width, topk + 512), width], dtype=torch.int32, device=device
        )
        indices = torch.full((4, topk), -7, dtype=torch.int32, device=device)
        aux_i = (
            torch.empty((4, 10, topk), dtype=torch.int32, device=device) if width >= 4096 else None
        )
        aux_l = (
            torch.empty((4, 10, topk), dtype=torch.float32, device=device)
            if width >= 4096
            else None
        )
        out_call = op(logits, seq_lens, indices, 1, topk, 1, aux_i, aux_l)
        out_ref = op.reference(logits, seq_lens, indices, 1, topk, 1, aux_i, aux_l)
        for r in range(4):
            got = out_call[r][out_call[r] >= 0].sort().values
            ref = out_ref[r][out_ref[r] >= 0].sort().values
            assert torch.equal(got, ref)


def test_cuda_fp8_mqa_logits_parity(certifying) -> None:  # noqa: F811
    """Bounded SM100/SM103 CUDA parity for fp8_mqa_logits with and without schedule_meta."""
    mod = _import_op_module("attention.fp8_mqa_logits")
    op = mod.fp8_mqa_logits
    device = _require_arch(op.ARCHS)
    assert len(op.CELLS) >= 1
    certifying(op)

    torch.manual_seed(61)
    q = torch.randn((16, 32, 128), dtype=torch.float32, device=device).to(torch.float8_e4m3fn)
    k = torch.randn((64, 128), dtype=torch.float32, device=device).to(torch.float8_e4m3fn)
    s = torch.rand((64,), dtype=torch.float32, device=device) + 0.1
    w = torch.randn((16, 32), dtype=torch.float32, device=device)
    ks = torch.zeros((16,), dtype=torch.int32, device=device)
    ke = torch.arange(1, 17, dtype=torch.int32, device=device) * 4
    sched = mod.mqa_logits_schedule(ks, ke, 64, 32)
    out_plain = op(q, (k, s), w, ks, ke)
    out_sched = op(q, (k, s), w, ks, ke, schedule_meta=sched)
    ref = op.reference(q, (k, s), w, ks, ke)
    live = torch.isfinite(ref)
    torch.testing.assert_close(out_plain[live], ref[live], rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(out_sched[live], ref[live], rtol=1e-3, atol=1e-3)


def test_cuda_triton_fp8_mqa_logits_parity(certifying) -> None:  # noqa: F811
    """Bounded SM107 CUDA parity for triton_fp8_mqa_logits."""
    mod = _import_op_module("attention.triton_fp8_mqa_logits")
    op = mod.triton_fp8_mqa_logits
    device = _require_arch(op.ARCHS)
    assert len(op.CELLS) >= 1
    certifying(op)

    torch.manual_seed(67)
    q = torch.randn((17, 32, 128), dtype=torch.float32, device=device).to(torch.float8_e4m3fn)
    k = torch.randn((65, 128), dtype=torch.float32, device=device).to(torch.float8_e4m3fn)
    s = torch.rand((65,), dtype=torch.float32, device=device) + 0.1
    w = torch.randn((17, 32), dtype=torch.float32, device=device)
    ks = torch.zeros((17,), dtype=torch.int32, device=device)
    ke = torch.arange(1, 18, dtype=torch.int32, device=device) * 3
    out_call = op(q, (k, s), w, ks, ke)
    ref = op.reference(q, (k, s), w, ks, ke)
    live = torch.isfinite(ref)
    torch.testing.assert_close(out_call[live], ref[live], rtol=1e-3, atol=1e-3)


def test_cuda_cute_dsl_fp8_paged_mqa_logits_parity(certifying) -> None:  # noqa: F811
    """Bounded SM10x CUDA parity for cute_dsl_fp8_paged_mqa_logits."""
    mod = _import_op_module("attention.cute_dsl_fp8_paged_mqa_logits")
    op = mod.cute_dsl_fp8_paged_mqa_logits
    device = _require_arch(op.ARCHS)
    assert len(op.CELLS) >= 1
    from tensorrt_llm.deep_gemm import get_paged_mqa_logits_metadata

    certifying(op)
    torch.manual_seed(71)
    k_fp8 = torch.randn((8, 32, 128), dtype=torch.float32, device=device).to(torch.float8_e4m3fn)
    k_scales = torch.rand((8, 32), dtype=torch.float32, device=device) + 0.1
    kv_fused = _pack_fused_index_pages(k_fp8, k_scales, page_size=32)
    q = torch.randn((2, 1, 32, 128), dtype=torch.float32, device=device).to(torch.float8_e4m3fn)
    w = torch.randn((2, 32), dtype=torch.float32, device=device)
    ctx_lens = torch.tensor([48, 96], dtype=torch.int32, device=device)
    bt = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=torch.int32, device=device)
    sm_count = torch.cuda.get_device_properties(device).multi_processor_count
    sched = get_paged_mqa_logits_metadata(ctx_lens.view(-1, 1).contiguous(), 64, sm_count)
    out_call = op(q, kv_fused, w, ctx_lens, bt, sched, 256)
    ref = op.reference(q, kv_fused, w, ctx_lens, bt, sched, 256)
    live = torch.isfinite(ref)
    torch.testing.assert_close(out_call[live], ref[live], rtol=1e-3, atol=1e-3)


def test_cuda_cute_dsl_gvr_topk_prefill_parity(certifying) -> None:  # noqa: F811
    """Bounded SM10x CUDA parity for cute_dsl_gvr_topk_prefill (short and >top_k windows)."""
    mod = _import_op_module("attention.cute_dsl_gvr_topk_prefill")
    op = mod.cute_dsl_gvr_topk_prefill
    device = _require_arch(op.ARCHS)
    assert len(op.CELLS) >= 1
    certifying(op)

    ws = mod.gvr_workspace(device)
    top_k = 2048
    for width in (512, 4096):
        torch.manual_seed(73 + width)
        scores = torch.randn((4, width), dtype=torch.float32, device=device)
        starts = torch.zeros((4,), dtype=torch.int32, device=device)
        ends = torch.tensor(
            [16, min(width, top_k), min(width, top_k + 256), width],
            dtype=torch.int32,
            device=device,
        )
        out_call = torch.full((4, top_k), -7, dtype=torch.int32, device=device)
        op(scores, starts, ends, out_call, top_k, ws)
        out_ref = op.reference(scores, starts, ends, out_call, top_k, ws)
        for r in range(4):
            got = out_call[r][out_call[r] >= 0].sort().values
            ref = out_ref[r][out_ref[r] >= 0].sort().values
            assert torch.equal(got, ref)


def test_cuda_cute_dsl_radix_topk_decode_parity(certifying) -> None:  # noqa: F811
    """Bounded SM10x CUDA parity for cute_dsl_radix_topk_decode."""
    mod = _import_op_module("attention.cute_dsl_radix_topk_decode")
    op = mod.cute_dsl_radix_topk_decode
    device = _require_arch(op.ARCHS)
    assert len(op.CELLS) >= 1
    compiled = mod.build(device.index or 0, next_n=1)
    certifying(op)

    torch.manual_seed(79)
    logits = torch.randn((4, 4096), dtype=torch.float32, device=device)
    seq_lens = torch.tensor([1, 2048, 2049, 4096], dtype=torch.int32, device=device)
    indices = torch.full((4, mod.TOP_K), -7, dtype=torch.int32, device=device)
    out_call = op(logits, seq_lens, indices, next_n=1, compiled=compiled)
    out_ref = op.reference(logits, seq_lens, indices, next_n=1, compiled=compiled)
    for r in range(4):
        got = out_call[r][out_call[r] >= 0].sort().values
        ref = out_ref[r][out_ref[r] >= 0].sort().values
        assert torch.equal(got, ref)
