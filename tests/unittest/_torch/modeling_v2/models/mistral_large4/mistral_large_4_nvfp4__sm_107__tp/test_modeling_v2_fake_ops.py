# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU FakeTensorMode and meta-tensor tests for SM107 TP native op fakes (`fake_ops.py`)."""

from __future__ import annotations

import importlib
import inspect

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from tensorrt_llm._torch.modeling_v2._native import load_target_ops, namespace_of
from tensorrt_llm._torch.modeling_v2._router_index import NoTarget

pytestmark = pytest.mark.cpu_only

_TARGET = "tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__tp"
_NS = namespace_of(f"{_TARGET}.fake_ops")

# Exact Torch library schemas matching csrc/ml4Tp4IssOp.cpp and csrc/ml4DsaHistTopKOp.cpp.
# Used only on CPU-only installations where the SM107 native library is not compiled.
_SCHEMAS = (
    "ml4_tp4_iss_capacity(Tensor buffer, int rank) -> int",
    "ml4_tp4_iss_prepare(Tensor lengths, Tensor pages, Tensor(a!) contexts, Tensor(b!) table, "
    "int rank, int next_n, int page_size, int bypass=32768) -> ()",
    "ml4_tp4_iss_select(Tensor logits, Tensor lengths, Tensor(a!) out, Tensor(b!) buffer, "
    "Tensor(c!) state, Tensor(d!) local_bnd, int rank, int next_n, int bypass=32768) -> ()",
    "ml4_dsa_hist_topk(Tensor logits, Tensor kv_lens, Tensor(a!) out, Tensor(b!) comm_buffer, "
    "Tensor(c!) state, int next_n, int group_size) -> ()",
    "ml4_dsa_hist_shard_meta(Tensor kv_lens, Tensor block_table, Tensor(a!) shard_ctx, "
    "Tensor(b!) shard_block_table, int group_size, int rank, int tokens_per_block) -> ()",
)


def _target_schemas() -> dict:
    return {
        s.name.split("::", 1)[1]: s
        for s in torch._C._jit_get_all_schemas()
        if s.name.split("::", 1)[0] == _NS
    }


_FALLBACK_LIB = None
try:
    load_target_ops(_TARGET)
except NoTarget:
    if not _target_schemas():
        _FALLBACK_LIB = torch.library.Library(_NS, "DEF")
        for _schema in _SCHEMAS:
            _FALLBACK_LIB.define(_schema)

fake_ops = importlib.import_module(f"{_TARGET}.fake_ops")


def test_fake_ops_namespace_and_schema_defaults() -> None:
    """Every SM107 TP native op has a matching fake with default `bypass=32768`."""
    assert fake_ops._NS == _NS
    schemas = _target_schemas()
    expected_ops = {
        "ml4_tp4_iss_capacity",
        "ml4_tp4_iss_prepare",
        "ml4_tp4_iss_select",
        "ml4_dsa_hist_topk",
        "ml4_dsa_hist_shard_meta",
    }
    assert expected_ops <= set(schemas)
    for op_name in sorted(expected_ops):
        assert torch._C._dispatch_has_kernel_for_dispatch_key(f"{_NS}::{op_name}", "Meta")
        fake_fn = getattr(fake_ops, f"fake_{op_name}", None)
        assert fake_fn is not None
        schema_args = [a.name for a in schemas[op_name].arguments]
        assert list(inspect.signature(fake_fn).parameters) == schema_args
    for op_name in ("ml4_tp4_iss_prepare", "ml4_tp4_iss_select"):
        bypass_arg = next(a for a in schemas[op_name].arguments if a.name == "bypass")
        assert bypass_arg.default_value == 32_768
        fake_fn = getattr(fake_ops, f"fake_{op_name}")
        assert inspect.signature(fake_fn).parameters["bypass"].default == 32_768


@pytest.mark.parametrize("device", ["cuda", "meta"])
def test_tp4_iss_and_hist_topk_fakes_under_fake_tensor_mode(device: str) -> None:
    """All SM107 TP native fakes trace cleanly under FakeTensorMode with default and explicit bypass."""
    ns = getattr(torch.ops, _NS)
    batch, next_n, topk, width, page_size = 4, 4, 2048, 8192, 32
    rows = batch * next_n
    pages_per_req = width // page_size

    with FakeTensorMode():
        buf = torch.empty((1024,), dtype=torch.int32, device=device)
        assert ns.ml4_tp4_iss_capacity(buf, 0) == 0

        lengths = torch.empty((batch,), dtype=torch.int32, device=device)
        pages = torch.empty((batch, pages_per_req), dtype=torch.int32, device=device)
        contexts = torch.empty((batch,), dtype=torch.int32, device=device)
        table = torch.empty((batch, pages_per_req), dtype=torch.int32, device=device)
        assert ns.ml4_tp4_iss_prepare(lengths, pages, contexts, table, 1, next_n, page_size) is None
        assert (
            ns.ml4_tp4_iss_prepare(lengths, pages, contexts, table, 1, next_n, page_size, 65_536)
            is None
        )
        assert contexts.shape == (batch,) and contexts.dtype == torch.int32
        assert table.shape == (batch, pages_per_req) and table.dtype == torch.int32

        logits = torch.empty((rows, width), dtype=torch.float32, device=device)
        out = torch.empty((rows, topk), dtype=torch.int32, device=device)
        state = torch.empty((128,), dtype=torch.int32, device=device)
        local_bnd = torch.empty((256,), dtype=torch.int32, device=device)
        assert ns.ml4_tp4_iss_select(logits, lengths, out, buf, state, local_bnd, 1, next_n) is None
        assert (
            ns.ml4_tp4_iss_select(logits, lengths, out, buf, state, local_bnd, 1, next_n, 65_536)
            is None
        )
        assert out.shape == (rows, topk) and out.dtype == torch.int32

        kv_lens = torch.empty((1,), dtype=torch.int32, device=device)
        block_table = torch.empty((1, pages_per_req), dtype=torch.int32, device=device)
        assert ns.ml4_dsa_hist_topk(logits, kv_lens, out, buf, state, next_n, 4) is None
        shard_ctx = torch.empty((1,), dtype=torch.int32, device=device)
        shard_bt = torch.empty((pages_per_req,), dtype=torch.int32, device=device)
        assert (
            ns.ml4_dsa_hist_shard_meta(kv_lens, block_table, shard_ctx, shard_bt, 4, 0, page_size)
            is None
        )


def test_tp4_iss_fakes_on_direct_meta_tensors() -> None:
    """Direct meta-tensor dispatch hits the registered fake kernels without CUDA."""
    ns = getattr(torch.ops, _NS)
    meta_1d = torch.empty((4,), dtype=torch.int32, device="meta")
    meta_2d = torch.empty((4, 16), dtype=torch.int32, device="meta")
    meta_logits = torch.empty((16, 128), dtype=torch.float32, device="meta")
    meta_out = torch.empty((16, 2048), dtype=torch.int32, device="meta")

    assert ns.ml4_tp4_iss_capacity(meta_1d, 0) == 0
    assert ns.ml4_tp4_iss_prepare(meta_1d, meta_2d, meta_1d, meta_2d, 0, 4, 32) is None
    assert (
        ns.ml4_tp4_iss_select(meta_logits, meta_1d, meta_out, meta_1d, meta_1d, meta_1d, 0, 4)
        is None
    )
    assert ns.ml4_dsa_hist_topk(meta_logits, meta_1d[:1], meta_out, meta_1d, meta_1d, 4, 4) is None
    assert (
        ns.ml4_dsa_hist_shard_meta(meta_1d[:1], meta_2d[:1], meta_1d[:1], meta_1d, 4, 0, 32) is None
    )
