# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The dep4ctx target's token-centric NVFP4 QKV + indexer insert (ops/ctx_insert.py, csrc/ctxInsertSm103.cu).

CPU: the wrapper's gate (token count, argument geometry) on meta tensors. GPU (sm_103 with the target built): the op's
q / index-q and every K / V cache byte against torch.ops.trtllm.minimax_m3_nvfp4_qkv_indexer_norm_rope_kv_insert, and
its NVFP4 index-K pages decoded against that op's E4M3 index-K.
"""

import importlib.util
from pathlib import Path

import pytest
import torch

_REPO = Path(__file__).resolve().parents[7]
_TARGET = (
    _REPO
    / "tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__dep4ctx"
)

HQ, HKV, HIDX, HD, ROT = 16, 1, 1, 128, 64


def _load_wrapper():
    """ops/ctx_insert.py by path, so the CPU tests do not load the target's native library."""
    spec = importlib.util.spec_from_file_location(
        "_dep4ctx_ctx_insert", _TARGET / "ops/ctx_insert.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _args(num_tokens, num_pages=4, device="meta", width_heads=None):
    width = (width_heads if width_heads is not None else HQ + 3 * HKV + 1) * HD
    packed = torch.empty((num_tokens, width), dtype=torch.bfloat16, device=device)
    main_cache = torch.empty((num_pages, 2, HKV, 128, HD // 2), dtype=torch.uint8, device=device)
    scales = torch.empty((num_pages, 2, HKV, 128, HD // 16), dtype=torch.uint8, device=device)
    index_k = torch.empty((num_pages, 1, 128, 72), dtype=torch.uint8, device=device)
    slots = torch.empty((num_tokens,), dtype=torch.int32, device=device)
    kv_scale = torch.empty((3,), dtype=torch.float32, device=device)
    w = torch.empty((HD,), dtype=torch.bfloat16, device=device)
    rope = torch.empty((4096, 2, ROT // 2), dtype=torch.float32, device=device)
    static_args = (HQ, HKV, HIDX, HD, ROT, 1e-6, w, w, w, w, rope)
    positions = torch.empty((num_tokens,), dtype=torch.int32, device=device)
    return packed, main_cache, scales, index_k, slots, kv_scale, static_args, positions


@pytest.mark.cpu_only
def test_supports_accepts_production_geometry():
    wrapper = _load_wrapper()
    assert wrapper.supports(*_args(2048))


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "mutate",
    [
        "head_dim",
        "index_heads",
        "fp8_index_k",
        "packed_width",
        "positions_dtype",
        "short_slots",
    ],
)
def test_supports_declines(mutate):
    wrapper = _load_wrapper()
    args = list(_args(2048))
    static_args = list(args[6])
    if mutate == "head_dim":
        static_args[3] = 64
    elif mutate == "index_heads":
        static_args[2] = 2
    elif mutate == "fp8_index_k":
        args[3] = torch.empty((4, 1, 128, 128), dtype=torch.float8_e4m3fn, device="meta")
    elif mutate == "packed_width":
        args[0] = torch.empty((2048, (HQ + 2 * HKV + 1) * HD), dtype=torch.bfloat16, device="meta")
    elif mutate == "positions_dtype":
        args[7] = torch.empty((2048,), dtype=torch.int64, device="meta")
    elif mutate == "short_slots":
        args[4] = torch.empty((2047,), dtype=torch.int32, device="meta")
    args[6] = tuple(static_args)
    assert not wrapper.supports(*args)


@pytest.mark.cpu_only
def test_run_declines_below_min_tokens():
    wrapper = _load_wrapper()
    assert wrapper.MIN_TOKENS == 1024
    # Declined before any native call: these meta tensors would fail one.
    assert wrapper.run(*_args(wrapper.MIN_TOKENS - 1)) is None


@pytest.mark.cpu_only
def test_run_declines_unsupported_geometry():
    wrapper = _load_wrapper()
    args = list(_args(wrapper.MIN_TOKENS))
    args[3] = torch.empty((4, 1, 128, 128), dtype=torch.float8_e4m3fn, device="meta")
    assert wrapper.run(*args) is None


def _decode_nvfp4_index_k(pages, slots):
    """[tokens, 128] float32 from the NVFP4 index-K pages (E2M1 codes, low nibble even, then E4M3 group scales)."""
    lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        device=pages.device,
    )
    flat = pages.view(pages.shape[0], -1)
    page, row = slots // 128, slots % 128
    codes = torch.stack([flat[page, row * 64 + i] for i in range(64)], dim=1)  # [tokens, 64] uint8
    low, high = (codes & 0xF).long(), (codes >> 4).long()
    values = torch.stack([lut[low], lut[high]], dim=2).reshape(-1, 128)
    scales = torch.stack([flat[page, 8192 + row * 8 + g] for g in range(8)], dim=1)
    scales = scales.view(torch.float8_e4m3fn).float()
    return values * scales.repeat_interleave(16, dim=1)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="needs an sm_103 GPU",
)
def test_matches_per_head_producer():
    if not hasattr(torch.ops.trtllm, "minimax_m3_nvfp4_qkv_indexer_norm_rope_kv_insert"):
        pytest.skip("the per-(token, head) NVFP4 producer op is not built")
    try:
        from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__dep4ctx.ops import (
            ctx_insert,
        )

        ctx_insert.insert  # noqa: B018
    except Exception as exc:  # noqa: BLE001 - a build without the target skips
        pytest.skip(f"the dep4ctx target library is not available: {exc!r}")
    torch.manual_seed(0)
    dev = "cuda"
    n, pages = 1536, 16
    packed = (torch.randn((n, (HQ + 3 * HKV + 1) * HD), device=dev) * 3).to(torch.bfloat16)
    slots = torch.randperm(pages * 128, device=dev)[:n].to(torch.int32)
    slots[::97] = -1
    positions = torch.randint(0, 4096, (n,), device=dev, dtype=torch.int32)
    weights = [(torch.randn(HD, device=dev) * 0.1).to(torch.bfloat16) for _ in range(4)]
    angles = torch.rand((4096, ROT // 2), device=dev) * 6.28
    rope = torch.stack([angles.cos(), angles.sin()], dim=1).contiguous()
    kv_scale = torch.tensor([1.0, 0.75, 1.25], device=dev)
    static_args = (HQ, HKV, HIDX, HD, ROT, 1e-6, *weights, rope)

    def caches(index_dtype, index_width):
        return (
            torch.zeros((pages, 2, HKV, 128, HD // 2), dtype=torch.uint8, device=dev),
            torch.zeros((pages, 2, HKV, 128, HD // 16), dtype=torch.uint8, device=dev),
            torch.zeros((pages, 1, 128, index_width), dtype=torch.uint8, device=dev).view(
                index_dtype
            ),
        )

    main_ref, scale_ref, index_ref = caches(torch.float8_e4m3fn, 128)
    q_ref, iq_ref = torch.ops.trtllm.minimax_m3_nvfp4_qkv_indexer_norm_rope_kv_insert(
        packed, main_ref, scale_ref, index_ref, slots, kv_scale, *static_args, positions
    )
    main_out, scale_out, index_out = caches(torch.uint8, 72)
    q, iq = ctx_insert.insert(
        packed, main_out, scale_out, index_out, slots, kv_scale, static_args, positions
    )
    torch.cuda.synchronize()
    assert torch.equal(q.view(torch.uint8), q_ref.view(torch.uint8))
    assert torch.equal(iq.view(torch.uint8), iq_ref.view(torch.uint8))
    assert torch.equal(main_out, main_ref)
    assert torch.equal(scale_out, scale_ref)
    live = slots[slots >= 0].long()
    decoded = _decode_nvfp4_index_k(index_out, live)
    reference = index_ref.view(pages * 128, 128)[live].float()
    # NVFP4 holds about one significant bit per element: compare against the E4M3 index-K loosely.
    assert torch.allclose(decoded, reference, rtol=0.5, atol=0.5)
