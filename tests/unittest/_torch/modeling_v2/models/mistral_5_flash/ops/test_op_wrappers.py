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
import math
import zlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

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


def _load_op_cells(rel_module: str, op_name: str) -> tuple[Cell, ...]:
    """Return ``op.CELLS`` for parametrized GPU tests, or empty tuple if unavailable on CPU."""
    try:
        mod = importlib.import_module(f"{_OPS_PACKAGE}.{rel_module}")
    except (ImportError, OSError, RuntimeError):
        return ()
    return tuple(getattr(mod, op_name).CELLS)


def _cell_params(rel_module: str, op_name: str) -> list:
    cells = _load_op_cells(rel_module, op_name)
    if not cells:
        return [pytest.param(None, id=f"{op_name}-unavailable")]
    return [pytest.param(cell, id=cell.why[:72]) for cell in cells]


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


def _compute_indexer_ref_row_scores(
    x: torch.Tensor,
    weights: fp8_dsa_indexer_mod.M5IndexerWeights,
    k_cache_fp8: torch.Tensor,
    k_cache_scales: torch.Tensor | None,
    meta: Any,
    spec: dict,
    *,
    norm_eps: float = 1e-6,
) -> list[tuple[int, torch.Tensor]]:
    """Return ``(causal_len, scores_f64)`` per output row matching ``fp8_dsa_indexer`` math."""
    n_heads = int(spec["n_heads"])
    head_dim = int(spec["head_dim"])
    num_tokens, hidden_size = x.shape
    batch = fp8_dsa_indexer_mod._parse_attn_metadata(meta, num_tokens, k_cache_fp8, head_dim)
    q_in = F.layer_norm(
        x,
        (hidden_size,),
        weights.q_input_norm_weight,
        weights.q_input_norm_bias,
        eps=norm_eps,
    )
    q = F.linear(q_in, weights.wq_b).view(num_tokens, n_heads, head_dim)
    head_weights = F.linear(x, weights.weights_proj).float()
    weights_scale = (head_dim**-0.5) * (n_heads**-0.5)
    q_fp8, q_scale = fp8_dsa_indexer_mod.quantize_fp8_ue8m0(
        q, amax_floor=fp8_dsa_indexer_mod.DEFAULT_Q_AMAX_FLOOR
    )
    w_scaled = head_weights * q_scale * weights_scale

    rows_out: list[tuple[int, torch.Tensor]] = []
    row_offset = 0
    for req_idx, (sl, kl) in enumerate(zip(batch.seq_lens, batch.kv_lens)):
        if sl == 0:
            continue
        k_seq_fp8, k_seq_scale = fp8_dsa_indexer_mod._gather_seq_keys(
            k_cache_fp8, k_cache_scales, batch, req_idx, head_dim
        )
        q_seq = q_fp8[row_offset : row_offset + sl].float().double()
        w_seq = w_scaled[row_offset : row_offset + sl].double()
        k_seq = k_seq_fp8.float().double()
        ks_seq = k_seq_scale.double()
        scores = torch.zeros((sl, kl), dtype=torch.float64, device=x.device)
        for h in range(n_heads):
            scores += (q_seq[:, h] @ k_seq.t()).relu() * w_seq[:, h : h + 1]
        scores *= ks_seq.unsqueeze(0)
        start_pos = kl - sl
        for local_r in range(sl):
            causal_len = start_pos + local_r + 1
            rows_out.append((causal_len, scores[local_r, :causal_len]))
        row_offset += sl
    return rows_out


def _assert_dsa_indexer_parity(
    out_call: torch.Tensor,
    out_ref: torch.Tensor,
    *,
    x: torch.Tensor,
    weights: fp8_dsa_indexer_mod.M5IndexerWeights,
    cache_call: torch.Tensor,
    cache_ref: torch.Tensor,
    scales_call: torch.Tensor | None,
    scales_ref: torch.Tensor | None,
    meta: Any,
    spec: dict,
    score_rtol: float = 1e-3,
    score_atol: float = 1e-4,
) -> None:
    """Verify exact short-row prefix/padding, ranked top-k IDs with tie/rounding policy, and written caches."""
    assert out_call.shape == out_ref.shape and out_call.dtype == out_ref.dtype == torch.int32
    # 1. Written cache & scales parity (separate or fused 132-byte paged layout).
    assert torch.equal(cache_call.view(torch.uint8), cache_ref.view(torch.uint8)), (
        "written indexer K cache bytes differ from reference"
    )
    assert bool((cache_call.view(torch.uint8) != 0).any()), "indexer K cache was not written"
    if scales_call is not None or scales_ref is not None:
        assert scales_call is not None and scales_ref is not None
        assert torch.equal(scales_call, scales_ref), (
            "written indexer K scales differ from reference"
        )
        assert bool((scales_call > 0).all()), "written indexer K scales must be strictly positive"
    else:
        head_dim = int(spec["head_dim"])
        batch = fp8_dsa_indexer_mod._parse_attn_metadata(meta, x.shape[0], cache_call, head_dim)
        for req_idx, (sl, kl) in enumerate(zip(batch.seq_lens, batch.kv_lens)):
            if sl == 0:
                continue
            _, k_seq_scale = fp8_dsa_indexer_mod._gather_seq_keys(
                cache_call, None, batch, req_idx, head_dim
            )
            written_scales = k_seq_scale[kl - sl : kl]
            assert bool(torch.isfinite(written_scales).all() and (written_scales > 0).all()), (
                f"fused paged K scales for request {req_idx} must be finite and positive"
            )

    topk = int(spec["topk"])
    row_info = _compute_indexer_ref_row_scores(x, weights, cache_ref, scales_ref, meta, spec)
    assert len(row_info) == out_call.shape[0]

    for row, (causal_len, row_scores) in enumerate(row_info):
        got_row = out_call[row]
        ref_row = out_ref[row]
        if causal_len <= topk:
            # 2. Short rows: exact causal identity prefix [0..causal_len-1] followed by -1 padding.
            expected = torch.full((topk,), -1, dtype=torch.int32, device=got_row.device)
            expected[:causal_len] = torch.arange(
                causal_len, dtype=torch.int32, device=got_row.device
            )
            assert torch.equal(got_row, expected), (
                f"short row {row} (len={causal_len}, topk={topk}) must be exact causal prefix + -1 padding"
            )
            assert torch.equal(ref_row, expected)
            continue

        # 3. Ranked rows: valid, distinct, causal, and matching reference IDs up to explicit tie/rounding band.
        assert bool((got_row >= 0).all() and (got_row < causal_len).all()), (
            f"ranked row {row} has out-of-range or -1 index (causal_len={causal_len})"
        )
        assert got_row.unique().numel() == topk, f"ranked row {row} has duplicate indices"

        ref_sorted_scores = row_scores.sort(descending=True).values
        kth_score = float(ref_sorted_scores[topk - 1].item())
        max_abs = float(row_scores.abs().max().item()) if row_scores.numel() else 0.0
        # Explicit policy for ties and FP8/FP32 accumulation differences around the k-th threshold:
        # every key strictly above kth + band must be selected, every selected key must be >= kth - band,
        # and when the k-th score is strictly separated from the (k+1)-th by > 2 * band, selected ID sets
        # must match exactly.
        band = max(score_atol, score_rtol * max_abs)
        got_set = set(got_row.tolist())
        ref_set = set(ref_row.tolist())

        must_select = set((row_scores > kth_score + band).nonzero(as_tuple=True)[0].tolist())
        missed = must_select - got_set
        assert not missed, (
            f"ranked row {row} missed keys strictly above cutoff+{band:.3e}: {sorted(missed)[:8]}"
        )

        got_scores = row_scores[got_row.long()]
        min_selected = float(got_scores.min().item())
        assert min_selected >= kth_score - band, (
            f"ranked row {row} selected key with score {min_selected:.6g} below cutoff-band "
            f"({kth_score - band:.6g}, kth={kth_score:.6g}, band={band:.3e})"
        )
        if causal_len > topk:
            next_score = float(ref_sorted_scores[topk].item())
            if kth_score - next_score > 2.0 * band:
                assert got_set == ref_set, (
                    f"ranked row {row} differs from reference despite unambiguous cutoff gap "
                    f"({kth_score - next_score:.3e} > {2.0 * band:.3e})"
                )
        got_sorted_scores = got_scores.sort(descending=True).values
        torch.testing.assert_close(
            got_sorted_scores, ref_sorted_scores[:topk], rtol=score_rtol, atol=score_atol
        )


@pytest.mark.cpu_only
def test_cpu_reference_and_is_valid_fp8_dsa_indexer(certifying) -> None:  # noqa: F811
    """Exercise fp8_dsa_indexer.CELLS on CPU through certifying with full F7 parity & negative checks."""
    op = fp8_dsa_indexer_mod.fp8_dsa_indexer
    certifying(op)

    last_ranked: tuple | None = None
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
        _assert_dsa_indexer_parity(
            out_call,
            out_ref,
            x=x,
            weights=weights,
            cache_call=cache_call,
            cache_ref=cache_ref,
            scales_call=scales_call,
            scales_ref=scales_ref,
            meta=meta,
            spec=spec,
        )
        if not spec.get("paged", False) and spec["seq_len"] > spec["topk"]:
            last_ranked = (
                out_call,
                out_ref,
                x,
                weights,
                cache_call,
                cache_ref,
                scales_call,
                scales_ref,
                meta,
                spec,
            )

    # Negative checks proving _assert_dsa_indexer_parity catches every failure mode F7 flags:
    assert last_ranked is not None
    out_c, out_r, x_r, w_r, cc, cr, sc, sr, m_r, sp_r = last_ranked
    # (a) Short row with wrong prefix order fails even though valid count is unchanged.
    bad_short = out_c.clone()
    bad_short[3, 0], bad_short[3, 1] = bad_short[3, 1].item(), bad_short[3, 0].item()
    with pytest.raises(AssertionError, match="short row"):
        _assert_dsa_indexer_parity(
            bad_short,
            out_r,
            x=x_r,
            weights=w_r,
            cache_call=cc,
            cache_ref=cr,
            scales_call=sc,
            scales_ref=sr,
            meta=m_r,
            spec=sp_r,
        )
    # (b) Ranked row selecting different IDs with the same valid count fails.
    bad_ranked = out_c.clone()
    bad_ranked[-1] = torch.arange(sp_r["topk"], dtype=torch.int32)
    if set(bad_ranked[-1].tolist()) == set(out_r[-1].tolist()):
        bad_ranked[-1] = torch.arange(
            sp_r["seq_len"] - sp_r["topk"], sp_r["seq_len"], dtype=torch.int32
        )
    with pytest.raises(AssertionError):
        _assert_dsa_indexer_parity(
            bad_ranked,
            out_r,
            x=x_r,
            weights=w_r,
            cache_call=cc,
            cache_ref=cr,
            scales_call=sc,
            scales_ref=sr,
            meta=m_r,
            spec=sp_r,
        )
    # (c) Corrupted written cache fails.
    bad_cache = cc.clone()
    bad_cache.view(torch.uint8)[0, 0] ^= 0xFF
    with pytest.raises(AssertionError, match="K cache bytes"):
        _assert_dsa_indexer_parity(
            out_c,
            out_r,
            x=x_r,
            weights=w_r,
            cache_call=bad_cache,
            cache_ref=cr,
            scales_call=sc,
            scales_ref=sr,
            meta=m_r,
            spec=sp_r,
        )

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
    assert ref_paged.shape == (1, 64) and ref_paged.dtype == torch.float32
    assert bool(torch.isfinite(ref_paged[0, :24]).all())
    ref_paged_bf16 = paged_op.reference(
        q_paged, kv_fused, w_paged, ctx_lens, bt, sched, 64, output_dtype=torch.bfloat16
    )
    assert ref_paged_bf16.dtype == torch.bfloat16
    torch.testing.assert_close(
        ref_paged_bf16[0, :24], ref_paged[0, :24].to(torch.bfloat16), atol=0.0, rtol=0.0
    )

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
    """CUDA parity for fp8_dsa_indexer across its CELLS with exact short/ranked/cache checks."""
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
    _assert_dsa_indexer_parity(
        out_call,
        out_ref,
        x=x,
        weights=weights,
        cache_call=cache_call,
        cache_ref=cache_ref,
        scales_call=scales_call,
        scales_ref=scales_ref,
        meta=meta,
        spec=spec,
    )


_MQA_ULP = 2.0**-23
_MQA_MAX_ULP = 8.0
_E4M3_MAX = 448.0
_TOPK_POISON = 1.0e9
_TOPK_UNWRITTEN = -7
_RADIX_PAD_KEY = 0xFF7FFFFF
_RADIX_SPECIAL_BITS = (
    0x7FC00000,
    0x7F800001,
    0xFFC00000,
    0xFF800001,
    0x7F800000,
    0xFF800000,
    0xFF7FFFFF,
    0x7F7FFFFF,
    0x80000000,
    0x00000000,
    0x00000001,
    0x80000001,
)


def _mqa_term_magnitude(
    q: torch.Tensor, k: torch.Tensor, k_scale: torch.Tensor, weights: torch.Tensor
) -> torch.Tensor:
    qa, ka, wa = q.float().abs(), k.float().abs(), weights.float().abs()
    mag = torch.zeros((q.shape[0], k.shape[0]), dtype=torch.float32, device=q.device)
    with true_fp32_matmul():
        for h in range(q.shape[1]):
            mag += (qa[:, h] @ ka.t()) * wa[:, h : h + 1]
    return mag * k_scale.float().abs().unsqueeze(0)


def _check_mqa_logits_blocked(
    out: torch.Tensor,
    op: OpWrapper,
    q: torch.Tensor,
    k: torch.Tensor,
    k_scale: torch.Tensor,
    w: torch.Tensor,
    ks: torch.Tensor,
    ke: torch.Tensor,
    *,
    ref_elem_budget: int = 1 << 24,
) -> None:
    """Compare FP8 MQA logits against ``op.reference`` in row slices to bound fp64 memory at 1M."""
    n = int(k.shape[0])
    assert out.dtype == torch.float32 and tuple(out.shape) == (q.shape[0], n)
    ref_rows = max(1, min(int(q.shape[0]), ref_elem_budget // max(n, 1)))
    max_ulp, sq_err, sq_ref = 0.0, 0.0, 0.0
    for lo in range(0, int(q.shape[0]), ref_rows):
        rows = slice(lo, lo + ref_rows)
        c0 = max(0, min(int(ks[rows].min()), n))
        c1 = max(min(int(ke[rows].max()), n), c0)
        block = out[rows]
        assert bool(torch.isneginf(block[:, :c0]).all() and torch.isneginf(block[:, c1:]).all()), (
            "out-of-window logit entry is not -inf"
        )
        if c1 == c0:
            continue
        q_s, k_s, ks_s, w_s = q[rows], k[c0:c1], k_scale[c0:c1], w[rows]
        ref = op.reference(q_s, (k_s, ks_s), w_s, ks[rows] - c0, ke[rows] - c0)
        got = block[:, c0:c1]
        assert torch.equal(torch.isneginf(got), torch.isneginf(ref))
        live = torch.isfinite(ref)
        assert bool(torch.isfinite(got[live]).all())
        o = torch.where(live, got, torch.zeros_like(got)).double()
        r = torch.where(live, ref, torch.zeros_like(ref)).double()
        mag = _mqa_term_magnitude(q_s, k_s, ks_s, w_s).double().clamp_min(1e-30)
        if o.numel():
            max_ulp = max(max_ulp, float(((o - r).abs() / mag).max()) / _MQA_ULP)
        sq_err += float(((o - r) ** 2).sum())
        sq_ref += float((r**2).sum())
    assert max_ulp <= _MQA_MAX_ULP, f"max error {max_ulp:.3g} ulp > {_MQA_MAX_ULP}"
    rel_rms = (sq_err**0.5) / max(sq_ref**0.5, 1e-30) / _MQA_ULP
    assert rel_rms <= _MQA_MAX_ULP, f"relative RMS {rel_rms:.3g} ulp > {_MQA_MAX_ULP}"


def _decode_row_ends(seq_lens: list[int], next_n: int, rows: int, width: int) -> list[int]:
    return [
        max(0, min(width, seq_lens[r // next_n] - next_n + r % next_n + 1)) for r in range(rows)
    ]


def _radix_ordered_keys(values: torch.Tensor) -> torch.Tensor:
    bits = values.contiguous().view(torch.int32).long() & 0xFFFFFFFF
    return torch.where(bits >= 0x80000000, bits, (~bits) & 0x7FFFFFFF)


def _make_decode_topk_row_scores(
    kind: str, row: int, end: int, gen: torch.Generator
) -> torch.Tensor:
    if kind == "perm":
        return torch.randperm(end, generator=gen).float()
    if kind == "indexer":
        s = (torch.randn(8, end, generator=gen) - 2.0).clamp_min_(0)
        w = torch.randn(8, 1, generator=gen)
        return (s * w).sum(0)
    if kind == "ties":
        if row % 3 == 0:
            return torch.randint(0, 16, (end,), generator=gen).float()
        zeros = torch.zeros(end)
        if row % 3 == 2:
            zeros[torch.rand(end, generator=gen) < 0.5] = -0.0
        return zeros
    if kind == "wide":
        exponent = torch.randperm(end, generator=gen).double() / max(end, 1) * 200.0 - 100.0
        sign = torch.where(torch.rand(end, generator=gen) < 0.5, -1.0, 1.0).double()
        return (sign * torch.exp2(exponent)).float()
    if kind == "special":
        vals = torch.randperm(end, generator=gen).float() - end / 2
        pick = torch.randint(0, len(_RADIX_SPECIAL_BITS), (end,), generator=gen)
        bits = torch.tensor(_RADIX_SPECIAL_BITS, dtype=torch.int64)[pick]
        special = (bits - (bits >= 2**31).long() * 2**32).to(torch.int32).view(torch.float32)
        frac = 0.7 if row % 2 == 0 else 0.95
        return torch.where(torch.rand(end, generator=gen) < frac, special, vals)
    if kind == "negnan":
        if row % 2 == 0:
            vals = torch.randperm(end, generator=gen).float() - end / 3
        else:
            vals = torch.zeros(end)
            k_pos = min(1000, end)
            vals[torch.randperm(end, generator=gen)[:k_pos]] = (
                torch.rand(k_pos, generator=gen) + 1.0
            )
        nan_bits = torch.tensor([0xFFC00000, 0xFF800001, 0x7FC00000], dtype=torch.int64)
        pick = nan_bits[torch.randint(0, 3, (end,), generator=gen)]
        nans = (pick - (pick >= 2**31).long() * 2**32).to(torch.int32).view(torch.float32)
        return torch.where(torch.rand(end, generator=gen) < 0.03, nans, vals)
    if kind == "crowded":
        if row % 2 == 0:
            vals = torch.zeros(end)
            k_pos = min(1000, end)
            vals[torch.randperm(end, generator=gen)[:k_pos]] = (
                torch.rand(k_pos, generator=gen) + 1.0
            )
            return vals
        return 1.0 + torch.randperm(end, generator=gen).float() / (4.0 * max(end, 1))
    raise ValueError(f"Unsupported decode top-k score pattern: {kind!r}")


def _make_decode_topk_logits(
    spec: dict,
    seq_lens: list[int],
    *,
    device: torch.device,
    seed: int,
) -> torch.Tensor:
    next_n = int(spec["next_n"])
    width = int(spec["width"])
    row_pad = int(spec.get("row_pad", 0))
    rows = len(seq_lens) * next_n
    stride = width + row_pad
    gen = torch.Generator(device="cpu").manual_seed(seed)
    score_kind = str(spec.get("scores", "perm"))
    parent = torch.full((rows, stride), _TOPK_POISON, dtype=torch.float32)
    for r in range(rows):
        end = _decode_row_ends(seq_lens, next_n, rows, width)[r]
        if end > 0:
            parent[r, :end] = _make_decode_topk_row_scores(score_kind, r, end, gen)
    return parent.to(device)[:, :width]


@pytest.mark.parametrize(
    "cell",
    _cell_params("attention.indexer_topk_decode", "indexer_topk_decode"),
)
def test_cuda_indexer_topk_decode_cells(cell: Cell | None, certifying) -> None:  # noqa: F811
    """CELLS-driven SM10x CUDA parity for indexer_topk_decode."""
    mod = _import_op_module("attention.indexer_topk_decode")
    op = mod.indexer_topk_decode
    device = _require_arch(op.ARCHS)
    assert cell is not None and cell in op.CELLS
    certifying(op)

    spec = cell.spec
    next_n = int(spec["next_n"])
    width = int(spec["width"])
    topk = int(spec["index_topk"])
    seq_lens_all = list(spec["seq_lens"])
    by_score = spec.get("scores") == "ties"
    batches = list(spec.get("batches") or spec.get("graph_batches") or (len(seq_lens_all),))
    seed = zlib.crc32(cell.why.encode()) % (2**31)
    logits_full = _make_decode_topk_logits(spec, seq_lens_all, device=device, seed=seed)
    aux_rows = int(spec.get("aux_rows", max(16, max(batches) * next_n)))
    aux_i = torch.empty((aux_rows, 10, topk), dtype=torch.int32, device=device)
    aux_l = torch.empty((aux_rows, 10, topk), dtype=torch.float32, device=device)

    for batch in batches:
        seq_lens = seq_lens_all[:batch]
        rows = batch * next_n
        logits = logits_full[:rows]
        lens_t = torch.tensor(seq_lens, dtype=torch.int32, device=device)
        tail_of = spec.get("tail_of")
        if tail_of is not None:
            buf = torch.full(
                (int(tail_of), topk), _TOPK_UNWRITTEN, dtype=torch.int32, device=device
            )
            indices = buf[int(tail_of) - rows :]
        else:
            buf = torch.full((rows, topk), _TOPK_UNWRITTEN, dtype=torch.int32, device=device)
            indices = buf
        out_call = op(logits, lens_t, indices, next_n, topk, 1, aux_i, aux_l)
        out_ref = op.reference(logits, lens_t, indices.clone(), next_n, topk, 1, aux_i, aux_l)
        if tail_of is not None:
            assert bool((buf[: int(tail_of) - rows] == _TOPK_UNWRITTEN).all())
        ends = _decode_row_ends(seq_lens, next_n, rows, width)
        for r, end in enumerate(ends):
            n = min(topk, end)
            row = out_call[r]
            assert bool((row[n:] == -1).all() and (row[:n] >= 0).all())
            won = row[:n].long()
            assert won.unique().numel() == n and bool((won < end).all())
            if by_score:
                assert torch.equal(
                    logits[r, won].sort().values,
                    logits[r, out_ref[r, :n].long()].sort().values,
                )
            else:
                assert torch.equal(won.sort().values, out_ref[r, :n].long().sort().values)
    del logits_full, aux_i, aux_l
    torch.cuda.empty_cache()


@pytest.mark.parametrize(
    "cell",
    _cell_params("attention.fp8_mqa_logits", "fp8_mqa_logits"),
)
def test_cuda_fp8_mqa_logits_cells(cell: Cell | None, certifying) -> None:  # noqa: F811
    """CELLS-driven SM100/SM103 CUDA parity for fp8_mqa_logits with and without schedule_meta."""
    mod = _import_op_module("attention.fp8_mqa_logits")
    op = mod.fp8_mqa_logits
    device = _require_arch(op.ARCHS)
    assert cell is not None and cell in op.CELLS
    certifying(op)

    spec = cell.spec
    seed = zlib.crc32(cell.why.encode()) % (2**31)
    gen = torch.Generator(device=device).manual_seed(seed)
    heads, dim = int(spec["heads"]), int(spec["head_dim"])
    starts, ends, col = [], [], 0
    for cached, new in spec["seqs"]:
        for t in range(new):
            starts.append(col)
            ends.append(col + cached + t + 1)
        col += cached + new
    total_rows = len(starts)
    lo, hi = spec.get("rows", (0, total_rows))
    rows = hi - lo
    q = torch.randn((rows, heads, dim), generator=gen, device=device).to(torch.float8_e4m3fn)
    k_raw = torch.randn((col, dim), generator=gen, device=device)
    k_scale = (k_raw.abs().amax(dim=-1) / _E4M3_MAX).clamp_min(1e-12).contiguous()
    k = (k_raw / k_scale.unsqueeze(-1)).to(torch.float8_e4m3fn)
    w = (
        torch.randn((rows, heads), generator=gen, device=device) * (dim**-0.5 * heads**-0.5)
    ).contiguous()
    ks = torch.tensor(starts[lo:hi], dtype=torch.int32, device=device)
    ke = torch.tensor(ends[lo:hi], dtype=torch.int32, device=device)

    out_plain = op(q, (k, k_scale), w, ks, ke)
    assert out_plain.stride(1) == 1 and out_plain.stride(0) == (col + 256 + 255) // 256 * 256
    _check_mqa_logits_blocked(out_plain, op, q, k, k_scale, w, ks, ke)

    sched = mod.mqa_logits_schedule(ks, ke, col, heads)
    out_sched = op(q, (k, k_scale), w, ks, ke, schedule_meta=sched)
    _check_mqa_logits_blocked(out_sched, op, q, k, k_scale, w, ks, ke)
    del out_plain, out_sched, q, k, k_scale, w, ks, ke, sched
    torch.cuda.empty_cache()


@pytest.mark.parametrize(
    "cell",
    _cell_params("attention.triton_fp8_mqa_logits", "triton_fp8_mqa_logits"),
)
def test_cuda_triton_fp8_mqa_logits_cells(cell: Cell | None, certifying) -> None:  # noqa: F811
    """CELLS-driven SM107 CUDA parity for triton_fp8_mqa_logits (including 32K and 1M tiles)."""
    mod = _import_op_module("attention.triton_fp8_mqa_logits")
    op = mod.triton_fp8_mqa_logits
    device = _require_arch(op.ARCHS)
    assert cell is not None and cell in op.CELLS
    certifying(op)

    spec = cell.spec
    m, n = int(spec["m"]), int(spec["n"])
    strided = bool(spec.get("strided", False))
    seed = zlib.crc32(cell.why.encode()) % (2**31)
    gen = torch.Generator(device=device).manual_seed(seed)
    q = torch.randn((m, 32, 128), generator=gen, device=device).to(torch.float8_e4m3fn)
    k = torch.randn((n, 128), generator=gen, device=device).to(torch.float8_e4m3fn)
    scale = torch.rand((n,), generator=gen, device=device) + 0.01
    weight = torch.randn((m, 32), generator=gen, device=device) * (128**-0.5 * 32**-0.5)
    start = torch.arange(m, dtype=torch.int32, device=device) % max(n // 2, 1)
    end = (start + torch.arange(m, dtype=torch.int32, device=device) * 71 + 1).clamp(max=n + 17)
    if m > 1:
        end[0] = start[0]
    if strided:

        def _strided(t: torch.Tensor) -> torch.Tensor:
            buf = torch.zeros(t.numel() * 2, dtype=t.dtype, device=t.device)
            buf[::2].copy_(t)
            return buf[::2]

        scale, start, end = (_strided(t) for t in (scale, start, end))
        weight_buf = torch.randn((m, 64), generator=gen, device=device) * (128**-0.5 * 32**-0.5)
        weight = weight_buf[:, ::2]

    out_call = op(q, (k, scale), weight, start, end)
    assert out_call.stride(0) % 4 == 0
    _check_mqa_logits_blocked(out_call, op, q, k, scale, weight, start, end)
    del out_call, q, k, scale, weight, start, end
    torch.cuda.empty_cache()


def _write_fused_index_keys(
    kv_fused: torch.Tensor, pages: list[int], n: int, gen: torch.Generator
) -> None:
    tpb, dim = int(kv_fused.shape[1]), int(kv_fused.shape[3]) - 4
    device = kv_fused.device
    keys = torch.randn((n, dim), generator=gen, device=device)
    scale = (keys.abs().amax(-1) / _E4M3_MAX).clamp_min(1e-12)
    codes = (keys / scale.unsqueeze(-1)).to(torch.float8_e4m3fn).view(torch.uint8)
    flat = kv_fused.view(kv_fused.shape[0], -1)
    tok = torch.arange(n, device=device)
    page = torch.as_tensor(pages, device=device).long()[tok // tpb].unsqueeze(1)
    slot = (tok % tpb).unsqueeze(1)
    flat[page, slot * dim + torch.arange(dim, device=device)] = codes
    flat[page, tpb * dim + slot * 4 + torch.arange(4, device=device)] = scale.view(
        torch.uint8
    ).view(n, 4)


@pytest.mark.parametrize(
    "cell",
    _cell_params("attention.cute_dsl_fp8_paged_mqa_logits", "cute_dsl_fp8_paged_mqa_logits"),
)
def test_cuda_cute_dsl_fp8_paged_mqa_logits_cells(
    cell: Cell | None,
    certifying,  # noqa: F811
) -> None:
    """CELLS-driven SM10x CUDA parity for cute_dsl_fp8_paged_mqa_logits (v2 pools & manager_v2)."""
    mod = _import_op_module("attention.cute_dsl_fp8_paged_mqa_logits")
    op = mod.cute_dsl_fp8_paged_mqa_logits
    device = _require_arch(op.ARCHS)
    assert cell is not None and cell in op.CELLS
    from tensorrt_llm.deep_gemm import get_paged_mqa_logits_metadata

    certifying(op)
    spec = cell.spec
    seed = zlib.crc32(cell.why.encode()) % (2**31)
    gen = torch.Generator(device=device).manual_seed(seed)
    cpu_gen = torch.Generator(device="cpu").manual_seed(seed)

    heads = int(spec["heads"])
    dim = int(spec["head_dim"])
    tpb = int(spec["tokens_per_block"])
    next_n = int(spec["next_n"])
    max_ctx = int(spec["max_context_len"])
    lens = list(spec["context_lens"])
    batch = len(lens)
    pad = int(spec.get("padding", 0))
    live = batch - pad
    seqs = list(lens[:live]) + list(lens[live : live + 1])
    need = [math.ceil(n / tpb) for n in seqs]
    first_seq = int(spec.get("first_seq", 0))
    q_offset = int(spec.get("q_offset", 0))
    table_rows = int(spec.get("table_rows", first_seq + batch))
    table_width = int(spec.get("table_width", max(need)))
    layout = spec.get("layout", "v2")
    poison_byte = 0x7F
    manager = None
    owned = None

    try:
        if layout == "manager_v2":
            from tensorrt_llm._torch.attention.backends.sparse.dsa.cache_manager import (
                DSACacheManagerV2,
            )
            from tensorrt_llm.bindings import DataType
            from tensorrt_llm.bindings.internal.batch_manager import CacheType
            from tensorrt_llm.llmapi.llm_args import DeepSeekSparseAttentionConfig, KvCacheConfig
            from tensorrt_llm.mapping import Mapping

            torch.cuda.empty_cache()
            pool_layers = int(spec["pool_layers"])
            pattern = [1 if i < pool_layers else 0 for i in range(72)]
            manager = DSACacheManagerV2(
                kv_cache_config=KvCacheConfig(
                    enable_block_reuse=False, max_tokens=int(spec["max_tokens"]), host_cache_size=0
                ),
                kv_cache_type=CacheType.SELFKONLY,
                num_layers=72,
                num_kv_heads=1,
                head_dim=576,
                tokens_per_block=tpb,
                max_seq_len=max_ctx,
                max_batch_size=16,
                mapping=Mapping(world_size=1, rank=0, tp_size=1, pp_size=1),
                dtype=DataType.FP8,
                sparse_attention_config=DeepSeekSparseAttentionConfig(index_head_dim=dim),
                pretrained_config=SimpleNamespace(
                    num_hidden_layers=72, qk_rope_head_dim=64, index_topk_pattern=pattern
                ),
                max_num_tokens=int(spec.get("max_num_tokens", 32768)),
            )
            ids = list(range(len(seqs)))
            added = manager.add_dummy_requests(ids, seqs, is_gen=False)
            assert added is not None
            blocks_t = manager.get_pool_block_indices(
                len(ids), request_ids=ids, num_contexts=len(ids)
            )
            page_table_mgr = (blocks_t.long() * manager.indexer_k_cache_page_scale).to(torch.int32)
            kv_fused = manager.get_indexer_k_cache_buffers(int(spec["layer"]))
            kv_fused.fill_(poison_byte)
            page_lists = [page_table_mgr[b, :k] for b, k in enumerate(need)]
            table_full = torch.zeros((table_rows, table_width), dtype=torch.int32, device=device)
        else:
            page_bytes = tpb * (dim + 4)
            rows_pool = int(spec["pool_layers"])
            row_pool = int(spec["pool_row"])
            num_blocks = int(spec["num_blocks"])
            owned = torch.full(
                (num_blocks * rows_pool * page_bytes,),
                poison_byte,
                dtype=torch.uint8,
                device=device,
            )
            kv_fused = owned[row_pool * page_bytes :].view(
                num_blocks * rows_pool - row_pool, tpb, 1, dim + 4
            )
            if sum(need) <= num_blocks:
                if spec.get("tail"):
                    ids_t = torch.arange(num_blocks - sum(need), num_blocks)
                    ids_t = ids_t[torch.randperm(sum(need), generator=cpu_gen)]
                else:
                    ids_t = torch.randperm(num_blocks, generator=cpu_gen)[: sum(need)]
            else:
                usable = num_blocks - 8
                ids_t = torch.cat([torch.randperm(usable, generator=cpu_gen)[:k] for k in need])
            page_lists = [(p * rows_pool).to(torch.int32) for p in torch.split(ids_t, need)]
            free_mask = torch.ones(num_blocks, dtype=torch.bool)
            free_mask[ids_t] = False
            free_ids = free_mask.nonzero().flatten()
            stale = torch.randint(0, free_ids.numel(), (table_rows, table_width), generator=cpu_gen)
            table_full = (free_ids[stale] * rows_pool).to(torch.int32).to(device)

        for b in range(batch):
            pages = page_lists[min(b, live)]
            table_full[first_seq + b, : pages.numel()] = pages.to(device)
        for pages, n_tok in zip(page_lists, seqs):
            _write_fused_index_keys(kv_fused, pages.tolist(), n_tok, gen)

        q_parent = torch.randn(
            (q_offset + batch * next_n, heads, dim), generator=gen, device=device
        ).to(torch.float8_e4m3fn)
        q = q_parent[q_offset:].view(batch, next_n, heads, dim)
        w = (
            torch.randn((batch * next_n, heads), generator=gen, device=device)
            * (dim**-0.5 * heads**-0.5)
        ).contiguous()
        ctx_t = torch.tensor(lens, dtype=torch.int32, device=device)
        bt = table_full[first_seq : first_seq + batch]
        sm_count = torch.cuda.get_device_properties(device).multi_processor_count
        sched = get_paged_mqa_logits_metadata(ctx_t.view(-1, 1).contiguous(), 64, sm_count)

        out_call = op(q, kv_fused, w, ctx_t, bt, sched, max_ctx)
        out_ref = op.reference(q, kv_fused, w, ctx_t, bt, sched, max_ctx)
        assert out_call.shape == out_ref.shape == (batch * next_n, max_ctx)
        causal = ~torch.isnan(out_ref)
        assert torch.equal(torch.isneginf(out_call[causal]), torch.isneginf(out_ref[causal]))
        live_mask = torch.isfinite(out_ref)
        assert bool(torch.isfinite(out_call[live_mask]).all())
        torch.testing.assert_close(out_call[live_mask], out_ref[live_mask], rtol=1e-3, atol=1e-3)
    finally:
        if manager is not None:
            manager.shutdown()
        del owned
        torch.cuda.empty_cache()


def _gvr_windows(
    requests: list[tuple[int, int, int | None]], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, int]:
    starts, ends, offset = [], [], 0
    for cached, new, taken in requests:
        first = 0 if taken is None else new - taken
        for j in range(first, new):
            starts.append(offset)
            ends.append(offset + cached + j + 1)
        offset += cached + new
    return (
        torch.tensor(starts, dtype=torch.int32, device=device),
        torch.tensor(ends, dtype=torch.int32, device=device),
        offset,
    )


@pytest.mark.parametrize(
    "cell",
    _cell_params("attention.cute_dsl_gvr_topk_prefill", "cute_dsl_gvr_topk_prefill"),
)
def test_cuda_cute_dsl_gvr_topk_prefill_cells(
    cell: Cell | None,
    certifying,  # noqa: F811
) -> None:
    """CELLS-driven SM10x CUDA parity for cute_dsl_gvr_topk_prefill across tiers & score patterns."""
    mod = _import_op_module("attention.cute_dsl_gvr_topk_prefill")
    op = mod.cute_dsl_gvr_topk_prefill
    device = _require_arch(op.ARCHS)
    assert cell is not None and cell in op.CELLS
    certifying(op)

    spec = cell.spec
    top_k = int(spec["top_k"])
    values_kind = str(spec["values"])
    ws = mod.gvr_workspace(device)
    seed = zlib.crc32(cell.why.encode()) % (2**31)

    for blk_idx, requests in enumerate(spec["blocks"]):
        gen = torch.Generator(device=device).manual_seed(seed + blk_idx)
        row_starts, row_ends, width = _gvr_windows(requests, device)
        rows = int(row_starts.shape[0])
        if values_kind == "logits":
            cap = torch.cuda.get_device_capability(device)
            scorer_mod = _import_op_module(
                "attention.triton_fp8_mqa_logits" if cap == (10, 7) else "attention.fp8_mqa_logits"
            )
            scorer = (
                scorer_mod.triton_fp8_mqa_logits if cap == (10, 7) else scorer_mod.fp8_mqa_logits
            )
            q = torch.randn((rows, 32, 128), generator=gen, device=device).to(torch.float8_e4m3fn)
            k = torch.randn((width, 128), generator=gen, device=device).to(torch.float8_e4m3fn)
            k_scale = torch.rand((width,), generator=gen, device=device) + 0.5
            w = torch.randn((rows, 32), generator=gen, device=device) * (128 * 32) ** -0.5
            input_values = scorer(q, (k, k_scale), w, row_starts, row_ends)
            del q, k, k_scale, w
        else:
            if values_kind == "ties":
                scores = torch.randint(0, 4, (rows, width), generator=gen, device=device).float()
            else:
                perm = torch.rand((rows, width), generator=gen, device=device)
                for lo in range(0, rows, 1024):
                    perm[lo : lo + 1024] = perm[lo : lo + 1024].argsort(dim=1).float()
                if values_kind == "distinct":
                    scores = perm
                elif values_kind == "narrow":
                    scores = perm.mul_(2.0**-20).add_(1.0)
                else:
                    assert values_kind == "spread", values_kind
                    scores = perm.sub_(width - 1).mul_(2.0**-13).add_(15.0).exp2_()
            cols = torch.arange(width, device=device)
            outside = (cols < row_starts[:, None]) | (cols >= row_ends[:, None])
            scores.masked_fill_(outside, 1.0e30)
            del outside
            stride = (width + 255) // 256 * 256 + 256
            base = torch.full((rows, stride), 1.0e30, dtype=torch.float32, device=device)
            base[:, :width] = scores
            del scores
            input_values = base[:, :width]

        out_call = torch.full((rows, top_k), _TOPK_UNWRITTEN, dtype=torch.int32, device=device)
        op(input_values, row_starts, row_ends, out_call, top_k, ws)
        out_ref = op.reference(input_values, row_starts, row_ends, out_call.clone(), top_k, ws)
        for r in range(rows):
            win_len = int(row_ends[r]) - int(row_starts[r])
            if win_len <= top_k:
                expected = torch.full((top_k,), -1, dtype=torch.int32, device=device)
                if win_len > 0:
                    expected[:win_len] = torch.arange(win_len, dtype=torch.int32, device=device)
                assert torch.equal(out_call[r], expected)
            else:
                assert bool((out_call[r] >= 0).all() and (out_call[r] < win_len).all())
                assert out_call[r].unique().numel() == top_k
                if values_kind == "ties":
                    row_scores = input_values[r, int(row_starts[r]) : int(row_ends[r])]
                    expected = torch.argsort(-row_scores, stable=True)[:top_k].to(torch.int32)
                    assert torch.equal(out_call[r].sort().values, expected.sort().values)
                else:
                    assert torch.equal(out_call[r].sort().values, out_ref[r].sort().values)
        del input_values, out_call, out_ref
        torch.cuda.empty_cache()


@pytest.mark.parametrize(
    "cell",
    _cell_params("attention.cute_dsl_radix_topk_decode", "cute_dsl_radix_topk_decode"),
)
def test_cuda_cute_dsl_radix_topk_decode_cells(
    cell: Cell | None,
    certifying,  # noqa: F811
) -> None:
    """CELLS-driven SM10x CUDA parity for cute_dsl_radix_topk_decode across widths & score patterns."""
    mod = _import_op_module("attention.cute_dsl_radix_topk_decode")
    op = mod.cute_dsl_radix_topk_decode
    device = _require_arch(op.ARCHS)
    assert cell is not None and cell in op.CELLS
    certifying(op)

    spec = cell.spec
    next_n = int(spec["next_n"])
    width = int(spec["width"])
    seq_lens_all = list(spec["seq_lens"])
    compiled = mod.build(device.index or 0, next_n=next_n)
    batches = list(spec.get("batches") or spec.get("graph_batches") or (len(seq_lens_all),))
    seed = zlib.crc32(cell.why.encode()) % (2**31)
    logits_full = _make_decode_topk_logits(spec, seq_lens_all, device=device, seed=seed)

    for batch in batches:
        seq_lens = seq_lens_all[:batch]
        rows = batch * next_n
        logits = logits_full[:rows]
        lens_t = torch.tensor(seq_lens, dtype=torch.int32, device=device)
        tail_of = spec.get("tail_of")
        if tail_of is not None:
            buf = torch.full(
                (int(tail_of), mod.TOP_K), _TOPK_UNWRITTEN, dtype=torch.int32, device=device
            )
            indices = buf[int(tail_of) - rows :]
        else:
            buf = torch.full((rows, mod.TOP_K), _TOPK_UNWRITTEN, dtype=torch.int32, device=device)
            indices = buf
        out_call = op(logits, lens_t, indices, next_n=next_n, compiled=compiled)
        assert out_call is indices
        out_ref = op.reference(logits, lens_t, indices.clone(), next_n=next_n, compiled=compiled)
        if tail_of is not None:
            assert bool((buf[: int(tail_of) - rows] == _TOPK_UNWRITTEN).all())
        keys = _radix_ordered_keys(logits)
        ends = _decode_row_ends(seq_lens, next_n, rows, width)
        for r, end in enumerate(ends):
            sets = []
            for sel in (out_call[r], out_ref[r]):
                cols = sel[sel >= 0].long()
                assert bool(((sel >= 0) | (sel == -1)).all())
                assert cols.unique().numel() == cols.numel()
                assert bool((cols < end).all())
                pads = torch.full((int((sel == -1).sum()),), _RADIX_PAD_KEY, device=device)
                sets.append(torch.cat([keys[r, cols], pads]).sort().values)
            assert torch.equal(sets[0], sets[1]), f"row {r} (end={end}) key multiset differs"
    del logits_full
    torch.cuda.empty_cache()
