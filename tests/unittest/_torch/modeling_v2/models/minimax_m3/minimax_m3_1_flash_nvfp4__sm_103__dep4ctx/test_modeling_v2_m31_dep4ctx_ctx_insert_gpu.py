# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Both kernels of the producer op `minimax_m31_ctx_insert` write the same bytes.

The op runs its token-centric kernel on eager calls of at least 1024 tokens and its per-(token, head) kernel
otherwise, so the cases start at that boundary. Eager and `compiled` calls on identical inputs must give equal q,
index_q and NVFP4 main and index-K caches. Slots include -1 and out-of-pool values, which must leave the caches
untouched: KV token rows no valid slot names keep their bytes, and a step whose slots are all invalid writes nothing.
"""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2._native import load_target_ops
from tensorrt_llm._torch.modeling_v2._router_index import NoTarget

_TARGET = (
    "tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__dep4ctx"
)

if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
    pytest.skip("the dep4ctx producer runs on sm_103", allow_module_level=True)
try:
    native_ops = load_target_ops(_TARGET)
except NoTarget as error:
    # Raised only when this build did not compile the target; a broken library fails the module.
    pytest.skip(f"this build does not carry the dep4ctx target: {error}", allow_module_level=True)

HQ, HKV, HIDX, DIM, ROT, PAGE = 64, 4, 4, 128, 64, 128
PAGES = 48
EPS = 1e-6


def _caches():
    gen = torch.Generator(device="cuda").manual_seed(1)
    main = torch.randint(
        0, 256, (PAGES, 2, HKV, PAGE, DIM // 2), dtype=torch.uint8, device="cuda", generator=gen
    )
    scales = torch.randint(
        0, 256, (PAGES, 2, HKV, PAGE, DIM // 16), dtype=torch.uint8, device="cuda", generator=gen
    )
    index = torch.randint(
        0,
        256,
        (PAGES, 1, PAGE, DIM // 2 + DIM // 16),
        dtype=torch.uint8,
        device="cuda",
        generator=gen,
    )
    return main, scales, index


def _token_rows(cache: torch.Tensor) -> torch.Tensor:
    """[PAGES * PAGE, ...]: each token slot's bytes, gathered over the planes and heads of `cache`."""
    pages, page = cache.shape[0], cache.shape[-2]
    return cache.movedim(-2, 1).reshape(pages * page, -1)


def _inputs(tokens: int):
    gen = torch.Generator(device="cuda").manual_seed(tokens)
    weights = [
        (torch.randn(DIM, device="cuda", generator=gen) * 0.1).to(torch.bfloat16) for _ in range(4)
    ]
    max_positions = 70_000
    angles = torch.rand((max_positions, ROT // 2), device="cuda", generator=gen) * 6.283
    rotary = torch.stack((angles.cos(), angles.sin()), dim=1).contiguous()
    kv_quant_scale = torch.tensor([1.0, 0.75, 1.25], dtype=torch.float32, device="cuda")
    packed = (torch.randn((tokens, (HQ + 3 * HKV + 1) * DIM), device="cuda", generator=gen) * 3).to(
        torch.bfloat16
    )
    packed[:, :DIM] *= 1000
    slots = torch.randperm(PAGES * PAGE, device="cuda", generator=gen)[:tokens].to(torch.int32)
    slots[0] = -1
    slots[1] = PAGES * PAGE + 5
    positions = torch.randint(
        0, max_positions, (tokens,), dtype=torch.int32, device="cuda", generator=gen
    )
    return packed, slots, kv_quant_scale, weights, rotary, positions


def _insert(packed, slots, kv_quant_scale, weights, rotary, positions, compiled):
    main, scales, index = _caches()
    q, index_q = native_ops.minimax_m31_ctx_insert(
        packed,
        main,
        scales,
        index,
        slots,
        kv_quant_scale,
        HQ,
        HKV,
        HIDX,
        DIM,
        ROT,
        EPS,
        *weights,
        rotary,
        positions,
        compiled,
        True,
    )
    return q, index_q, main, scales, index


@pytest.mark.parametrize("tokens", [1024, 4097])
def test_token_centric_and_per_head_kernels_write_the_same_bytes(tokens):
    packed, slots, kv_quant_scale, weights, rotary, positions = _inputs(tokens)
    valid = slots[(slots >= 0) & (slots < PAGES * PAGE)].long()
    unwritten = torch.ones(PAGES * PAGE, dtype=torch.bool, device="cuda")
    unwritten[valid] = False
    main0 = _caches()[0]
    results = []
    for compiled in (False, True):
        q, index_q, main, scales, index = _insert(
            packed, slots, kv_quant_scale, weights, rotary, positions, compiled
        )
        # KV token rows that no valid slot names keep their bytes. The scale planes and index-K pages are not laid
        # out one row per token; the all-invalid case below covers them.
        assert torch.equal(_token_rows(main)[unwritten], _token_rows(main0)[unwritten])
        results.append([t.view(torch.uint8) for t in (q, index_q, main, scales, index)])
    for name, eager, compiled in zip(("q", "index_q", "main", "scales", "index_k"), *results):
        assert torch.equal(eager, compiled), name


@pytest.mark.parametrize("tokens", [1024, 4097])
def test_invalid_slots_write_nothing(tokens):
    packed, slots, kv_quant_scale, weights, rotary, positions = _inputs(tokens)
    slots[0::2] = -1
    slots[1::2] = PAGES * PAGE + 5
    initial = _caches()
    for compiled in (False, True):
        caches = _insert(packed, slots, kv_quant_scale, weights, rotary, positions, compiled)[2:]
        for name, cache, before in zip(("main", "scales", "index_k"), caches, initial):
            assert torch.equal(cache, before), f"{name}, compiled={compiled}"
