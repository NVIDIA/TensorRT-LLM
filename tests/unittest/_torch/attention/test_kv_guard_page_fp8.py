# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The KVCacheManagerV2 guard page on an FP8 pool, and the gen page-0 audit.

``TRTLLM_KV_GUARD_PAGE=zero`` reserves the first slot of a fresh pool (page index 0: where the TRTLLM attention path
parks every evicted sliding-window entry) and fills it. FP8 has no ``index_fill_`` kernel, so ``_fill_kv_pages`` fills
through a ``uint8`` view with the value's own FP8 bits; before this the reservation silently stood down on FP8.
``audit_page0`` counts e4m3 NaN bytes in KV page index 0 per KV head.
"""

import pytest
import torch

from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import _fill_kv_pages

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
def test_fill_fp8_pages(device, dtype):
    buf = torch.full((6, 2, 4, 32, 64), 1.5, device=device).to(
        dtype
    )  # [pages, K/V, heads, tokens, dim]
    before = buf.view(torch.uint8).clone()
    assert _fill_kv_pages(buf, [0, 3], 0.0)
    u8 = buf.view(torch.uint8)
    assert int(u8[[0, 3]].count_nonzero()) == 0
    keep = [1, 2, 4, 5]
    assert torch.equal(u8[keep], before[keep])
    assert _fill_kv_pages(buf, [5], float("nan"))
    assert bool((u8[5] == 0x7F).all())
    assert torch.isnan(buf[5].float()).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_audit_page0_counts_nan_bytes(monkeypatch):
    import tensorrt_llm._torch.attention.backends.fmha.flashinfer_trtllm_gen as fg

    monkeypatch.setattr(fg, "_GEN_V_TAIL_AUDIT_S", 3600.0)
    monkeypatch.setattr(fg, "_GEN_V_TAIL_AUDIT", {})
    monkeypatch.setattr(fg, "_GEN_V_TAIL_AUDIT_THREAD", [object()])  # no logging thread in the test
    pool = torch.zeros(5, 4, 32, 64, dtype=torch.uint8, device="cuda")
    pool[0, 2, 7, 3] = 0x7F
    pool[0, 2, 9, :5] = 0xFF
    pool[0, 0, 0, 0] = 0x7E  # finite (448)
    pool[1] = 0xFF  # page 1 is not audited
    fp8 = pool.view(torch.float8_e4m3fn)
    fg.audit_page0(fp8, key=3)
    fg.audit_page0(fp8, key=4)  # another layer: not the mirrored one, does nothing
    torch.cuda.synchronize()
    slot = fg._GEN_V_TAIL_AUDIT["page0"]
    assert slot["counts"].tolist() == [6, 1]
    assert slot["host"].tolist() == [6, 1]
