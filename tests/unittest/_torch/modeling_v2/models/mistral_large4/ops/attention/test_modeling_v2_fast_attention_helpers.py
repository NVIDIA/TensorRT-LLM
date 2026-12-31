# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for SM103 fast attention helpers and context workspace index offset dispatch."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_103__tep import (  # noqa: E501
    modeling as sm103_tep,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_103__tp import (  # noqa: E501
    modeling as sm103_tp,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention import (
    flash_mla_sparse_ctx as ctx_mod,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.convert_req_index_to_workspace import (  # noqa: E501
    convert_req_index_to_workspace,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.fast_attention_helpers import (  # noqa: E501
    effective_gen_col_width,
    optimal_gvr_prefill_tile,
)

pytestmark = pytest.mark.cpu_only


class _FakeCudaTensor(torch.Tensor):
    @staticmethod
    def __new__(cls, data: torch.Tensor):
        return torch.Tensor._make_subclass(cls, data, require_grad=False)

    @property
    def is_cuda(self) -> bool:
        return True


def test_effective_gen_col_width_capture_vs_eager(monkeypatch) -> None:
    """Capture keeps static max_ctx_len; eager rounds max gen KV length up to 256 and clamps."""
    step = {"kv_lens_host": torch.tensor([50000, 120, 300, 512], dtype=torch.int32)}

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert effective_gen_col_width(step, ctx=1, num_gens=3, max_ctx_len=1048576) == 1048576

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    # Mixed step: skips context row 0 (50000), takes max([120, 300, 512]) == 512.
    assert effective_gen_col_width(step, ctx=1, num_gens=3, max_ctx_len=1048576) == 512
    # Missing host KV lengths or non-positive num_gens fall back to max_ctx_len.
    assert effective_gen_col_width({}, ctx=0, num_gens=2, max_ctx_len=8192) == 8192
    assert (
        effective_gen_col_width({"kv_lens_host": None}, ctx=0, num_gens=2, max_ctx_len=8192) == 8192
    )
    assert effective_gen_col_width(step, ctx=1, num_gens=0, max_ctx_len=8192) == 8192


@pytest.mark.parametrize(
    ("kv_len", "max_ctx_len", "expected"),
    [
        (0, 4096, 256),
        (1, 4096, 256),
        (256, 4096, 256),
        (257, 4096, 512),
        (4096, 8192, 4096),
        (4097, 8192, 4352),
        (4097, 4200, 4200),
        (100, 128, 128),
    ],
)
def test_effective_gen_col_width_rounding_and_clamping(
    monkeypatch, kv_len: int, max_ctx_len: int, expected: int
) -> None:
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    step = {"kv_lens_host": torch.tensor([kv_len], dtype=torch.int32)}
    assert effective_gen_col_width(step, ctx=0, num_gens=1, max_ctx_len=max_ctx_len) == expected


@pytest.mark.parametrize(
    ("tc_rows", "n_kv", "budget", "sm_count", "expected"),
    [
        # Fits in a single tile: return exact tc_rows.
        (512, 1024, 1 << 28, 152, 512),
        # max_t = 500 -> ceil(900 / 500) = 2; t_wave = 456 -> ceil(900 / 456) = 2 (lossless snap).
        (900, 200, 100_000, 152, 456),
        # max_t = 500 -> ceil(1000 / 500) = 2; t_wave = 456 -> ceil(1000 / 456) = 3 (keep 500).
        (1000, 200, 100_000, 152, 500),
        # max_t = 813 -> ceil(1000 / 813) = 2; t_wave = 760 -> ceil(1000 / 760) = 2 (lossless snap).
        (1000, 330_000, 1 << 28, 152, 760),
        # max_t = 128 < sm_count (152): t_wave = 0, keep max_t = 128.
        (300, 1_048_576, 1 << 27, 152, 128),
        # n_kv exceeds budget: floor at 1.
        (16, 1_000_000, 500_000, 152, 1),
        # Custom SM count: max_t = 150 -> ceil(250 / 150) = 2; t_wave = 128 -> ceil(250 / 128) = 2.
        (250, 10, 1500, 64, 128),
    ],
)
def test_optimal_gvr_prefill_tile_wave_snapping_and_pass_preservation(
    tc_rows: int, n_kv: int, budget: int, sm_count: int, expected: int
) -> None:
    tile = optimal_gvr_prefill_tile(tc_rows, n_kv, budget, sm_count=sm_count)
    assert tile == expected
    max_t = max(1, min(tc_rows, budget // max(n_kv, 1)))
    assert 1 <= tile <= max_t
    assert math.ceil(tc_rows / tile) == math.ceil(tc_rows / max_t)


def test_convert_req_index_to_workspace_reference_and_guards_cpu() -> None:
    """Family-level convert_req_index_to_workspace reference preserves -1 and guards bad inputs."""
    req_id = torch.tensor([0, 0, 1, 1], dtype=torch.int32)
    sel = torch.tensor(
        [[0, 5, -1, -1], [2, 7, 9, -1], [0, 1, -1, -1], [3, -1, 4, 8]], dtype=torch.int32
    )
    ws_off = torch.tensor([0, 100], dtype=torch.int32)
    out = torch.empty_like(sel)

    convert_req_index_to_workspace.is_valid(req_id, sel, ws_off, out)
    ref = convert_req_index_to_workspace.reference(req_id, sel, ws_off, out)
    expected = torch.tensor(
        [[0, 5, -1, -1], [2, 7, 9, -1], [100, 101, -1, -1], [103, -1, 104, 108]],
        dtype=torch.int32,
    )
    assert torch.equal(ref, expected)

    with pytest.raises(ValueError, match="int32"):
        convert_req_index_to_workspace.is_valid(req_id.long(), sel, ws_off, out)
    with pytest.raises(ValueError, match="must match sel"):
        convert_req_index_to_workspace.is_valid(req_id, sel, ws_off, out[:2])
    with pytest.raises(ValueError, match="contiguous rows"):
        convert_req_index_to_workspace.is_valid(req_id, sel.t().contiguous().t(), ws_off, out)


def test_flash_mla_sparse_ctx_uses_identity_for_single_req_and_triton_for_multi_req(
    monkeypatch,
) -> None:
    """Single-request workspace steps pass sel directly; multi-request steps run Triton offset."""
    offset_calls: list[int] = []
    prefill_idx: list[torch.Tensor] = []

    def _fake_dequant(pool, row, kv_req, kv_pos, block_table, dst):
        return dst

    def _fake_offset(req_idx, sel, ws_off, out):
        offset_calls.append(out.data_ptr())
        out.copy_(convert_req_index_to_workspace.reference(req_idx, sel, ws_off, out))
        return out

    def _fake_prefill(fused_q, ws, idx, softmax_scale, lat_out):
        prefill_idx.append(idx)
        return lat_out

    monkeypatch.setattr(ctx_mod, "ds_mla_dequant_gather_tiled", _fake_dequant)
    monkeypatch.setattr(ctx_mod, "convert_req_index_to_workspace", _fake_offset)
    monkeypatch.setattr(ctx_mod, "flash_mla_sparse_prefill", _fake_prefill)

    dev = torch.device("cpu")
    # Verify both sm_103__tp and sm_103__tep set ws_off=None for n_ctx==1 and int32 tensor for n_ctx>1.
    tp_target = sm103_tp.PrefillTarget.__new__(sm103_tp.PrefillTarget)
    tp_target.core = SimpleNamespace(ctx_workspace_rows=4096, lat_dim=576, _mla_decode=None)
    tp_target._ws_buf = None
    step1 = dict(
        num_contexts=1,
        ctx_cached_tokens=100,
        num_ctx_tokens=300,
        cu_ctx_kv=torch.tensor([0, 400], dtype=torch.int64),
    )
    step2 = dict(
        num_contexts=2,
        ctx_cached_tokens=100,
        num_ctx_tokens=300,
        cu_ctx_kv=torch.tensor([0, 250, 400], dtype=torch.int64),
    )
    assert tp_target._ctx_workspace(step1, 300, dev).ws_off is None
    assert torch.equal(
        tp_target._ctx_workspace(step2, 300, dev).ws_off, torch.tensor([0, 250], dtype=torch.int32)
    )

    tep_target = sm103_tep.PrefillTarget.__new__(sm103_tep.PrefillTarget)
    tep_target.core = SimpleNamespace(ctx_workspace_rows=4096, lat_dim=576, _mla_decode=None)
    assert tep_target._ctx_workspace(step1, 300, dev).ws_off is None
    assert torch.equal(
        tep_target._ctx_workspace(step2, 300, dev).ws_off, torch.tensor([0, 250], dtype=torch.int32)
    )

    # Dispatch check: ws_off=None -> zero offset calls, sel passed unchanged.
    fused_q = _FakeCudaTensor(torch.zeros((4, 16, 576), dtype=torch.bfloat16))
    pool = _FakeCudaTensor(torch.zeros((4, 2, 32, 656), dtype=torch.uint8))
    table = _FakeCudaTensor(torch.zeros((2, 4), dtype=torch.int32))
    req_idx = _FakeCudaTensor(torch.tensor([0, 0, 1, 1], dtype=torch.int32))
    sel_raw = torch.tensor(
        [[0, 1, -1, -1], [2, -1, 3, -1], [0, 4, -1, -1], [1, 2, 3, -1]], dtype=torch.int32
    )
    sel = _FakeCudaTensor(sel_raw.clone())
    lat_out = _FakeCudaTensor(torch.empty((4, 16, 512), dtype=torch.bfloat16))
    ws_buf = _FakeCudaTensor(torch.empty((16, 576), dtype=torch.bfloat16))

    ctx_single = SimpleNamespace(
        ws_buf=ws_buf, kept=None, ws={}, kv_req=req_idx, kv_pos=req_idx, ws_off=None
    )
    ctx_mod.flash_mla_sparse_ctx(
        fused_q,
        pool,
        pool,
        table,
        req_idx,
        sel,
        0.1,
        lat_out,
        ctx=ctx_single,
        kv_source=0,
        shared_source=False,
        pool_row=0,
        tokens_per_block=32,
        stride_factor=64,
        idx_topk=4,
    )
    assert offset_calls == []
    assert prefill_idx[-1] is sel

    # Multi-request CUDA dispatch: calls convert_req_index_to_workspace, reuses _idx_buf, leaves sel untouched.
    ws_off = _FakeCudaTensor(torch.tensor([0, 10], dtype=torch.int32))
    ctx_multi = SimpleNamespace(
        ws_buf=ws_buf, kept=None, ws={}, kv_req=req_idx, kv_pos=req_idx, ws_off=ws_off
    )
    for _ in range(2):
        ctx_mod.flash_mla_sparse_ctx(
            fused_q,
            pool,
            pool,
            table,
            req_idx,
            sel,
            0.1,
            lat_out,
            ctx=ctx_multi,
            kv_source=0,
            shared_source=False,
            pool_row=0,
            tokens_per_block=32,
            stride_factor=64,
            idx_topk=4,
        )
    assert len(offset_calls) == 2 and offset_calls[0] == offset_calls[1]
    assert torch.equal(sel, sel_raw)
    assert torch.equal(
        prefill_idx[-1],
        torch.tensor(
            [[0, 1, -1, -1], [2, -1, 3, -1], [10, 14, -1, -1], [11, 12, 13, -1]],
            dtype=torch.int32,
        ),
    )
