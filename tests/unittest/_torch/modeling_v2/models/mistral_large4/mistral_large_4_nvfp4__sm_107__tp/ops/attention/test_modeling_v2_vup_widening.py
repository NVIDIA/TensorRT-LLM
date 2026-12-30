# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU dispatch and SM107 GPU parity tests for low/mid-row fused combine+V-up decode."""

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention import (
    cute_dsl_ds_mla_sparse_decode as mla_mod,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.cute_dsl_ds_mla_sparse_decode import (  # noqa: E501
    GLOBAL_MAX_ROWS,
    GLOBAL_SPLITS,
    CompiledDsMlaSparseDecode,
    build,
    cute_dsl_ds_mla_sparse_decode_vup,
    supports_fused_vup,
)
from tensorrt_llm._utils import get_sm_version

_IS_SM107 = torch.cuda.is_available() and get_sm_version() == 107
_requires_sm107 = pytest.mark.skipif(not _IS_SM107, reason="requires VR200/SM107 GPU")

_ROW_BYTES = mla_mod.ROW_BYTES
_KV_DIM = mla_mod.D_NOPE
_LAT_DIM = mla_mod.D_TOTAL
_TOPK = 2048
_PAGE_SIZE = 32
_OWNERS = 63
_SCALE = 128**-0.5


def _fake_compiled(*, num_heads: int = 16, num_sms: int = 212) -> CompiledDsMlaSparseDecode:
    global_direct = {ns: (object(), object()) for ns in GLOBAL_SPLITS}
    vup_keys = {(ns, vb) for ns in GLOBAL_SPLITS for vb in mla_mod.VUP_BLOCKS_SUPPORTED}
    return CompiledDsMlaSparseDecode(
        device_index=0,
        num_heads=num_heads,
        num_sms=num_sms,
        fns={ns: object() for ns in mla_mod.SPLITS},
        global_fns=(object(), object()),
        global_direct_fns=global_direct,
        combine_vup_fns={k: object() for k in vup_keys},
        coop_direct_vup_fns={k: object() for k in mla_mod._coop_direct_vup_modes(num_heads)},
        direct_fns={ns: object() for ns in mla_mod.SPLITS},
        workspaces=None,
    )


@pytest.mark.cpu_only
def test_sm107_212sm_vup_widening_row_head_cap() -> None:
    """Verify SM107 212-SM fused combine+V-up eligibility across TP4 and TP8 row caps."""
    tp4 = _fake_compiled(num_heads=16, num_sms=212)
    tp8 = _fake_compiled(num_heads=8, num_sms=212)

    for rows in range(1, 15):
        assert supports_fused_vup(rows, tp4, direct=True) is True
    assert supports_fused_vup(15, tp4, direct=True) is False

    # TP8 (H=8) supports fused combine+V-up up to 28 rows (28 * 8 = 224).
    assert supports_fused_vup(28, tp8, direct=True) is True
    assert supports_fused_vup(29, tp8, direct=True) is False
    assert supports_fused_vup(GLOBAL_MAX_ROWS, tp4, direct=False) is True
    assert supports_fused_vup(GLOBAL_MAX_ROWS + 1, tp4, direct=False) is False


def _make_decode_inputs(rows: int, heads: int, seed: int) -> dict[str, torch.Tensor]:
    dev = torch.device("cuda", torch.cuda.current_device())
    g = torch.Generator(device=dev).manual_seed(seed)
    kv_len = 8192
    blocks_per_req = kv_len // _PAGE_SIZE
    num_blocks = blocks_per_req + 8
    q = (
        torch.randn((rows, heads, _LAT_DIM), dtype=torch.float32, device=dev, generator=g) * 0.25
    ).to(torch.bfloat16)
    kv_cache = torch.randint(
        0,
        256,
        (num_blocks, _OWNERS, _PAGE_SIZE, _ROW_BYTES),
        dtype=torch.uint8,
        device=dev,
        generator=g,
    )
    # Set valid FP8 E4M3 scales (0x3c00 -> 1.0 in bf16/f16-like scale bytes) via finite floats.
    kv_cache[..., _KV_DIM : _KV_DIM + 16].view(torch.float32).fill_(1.0)
    kv_cache[..., _KV_DIM + 16 :].view(torch.bfloat16).uniform_(-0.25, 0.25, generator=g)
    block_table = (
        torch.arange(blocks_per_req, dtype=torch.int32, device=dev)
        .unsqueeze(0)
        .expand(rows, -1)
        .contiguous()
    )
    req_id = torch.arange(rows, dtype=torch.int32, device=dev)
    indices = torch.randint(0, kv_len, (rows, _TOPK), dtype=torch.int32, device=dev, generator=g)
    indices[-1, _TOPK // 2 :] = -1
    v_b = (
        (torch.randn((heads, 128, _KV_DIM), dtype=torch.float32, device=dev, generator=g) * 0.05)
        .to(torch.bfloat16)
        .contiguous()
    )
    return dict(
        q=q,
        kv_cache=kv_cache,
        indices=indices,
        v_b=v_b,
        req_id=req_id,
        block_table=block_table,
    )


@_requires_sm107
def test_sm107_gpu_vup_widened_row13_parity() -> None:
    """SM107 eager parity check at the widened M=13 fused combine+V-up boundary."""
    dev = torch.cuda.current_device()
    heads, rows = 16, 13
    compiled = build(dev, num_heads=heads)
    inp = _make_decode_inputs(rows, heads, seed=10713)
    out_eager = torch.empty((rows, heads, 128), dtype=torch.bfloat16, device="cuda")

    cute_dsl_ds_mla_sparse_decode_vup(
        inp["q"],
        inp["kv_cache"],
        inp["indices"],
        inp["v_b"],
        out_eager,
        _SCALE,
        compiled,
        req_id=inp["req_id"],
        block_table=inp["block_table"],
        block_size=_PAGE_SIZE,
        stride_factor=_OWNERS * _PAGE_SIZE,
        layer_id=0,
    )
    ref = cute_dsl_ds_mla_sparse_decode_vup.reference(
        inp["q"],
        inp["kv_cache"],
        inp["indices"],
        inp["v_b"],
        torch.empty_like(out_eager),
        _SCALE,
        compiled,
        req_id=inp["req_id"],
        block_table=inp["block_table"],
        block_size=_PAGE_SIZE,
        stride_factor=_OWNERS * _PAGE_SIZE,
        layer_id=0,
    )
    assert torch.allclose(out_eager.float(), ref.float(), rtol=2e-2, atol=2e-2)
