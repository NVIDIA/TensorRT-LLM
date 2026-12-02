# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DEP target's horizontal producers' index-K modes, chosen by the index_k_cache dtype.

Mode 0 (float8_e4m3fn) writes E4M3 rows, mode 1 (uint8) quantizes the index-K straight into NVFP4 index-K pages and
mode 2 (bfloat16, tests only) writes the bf16-rounded rows mode 1 quantizes. On identical inputs every other output
(q, index-Q, main K/V and their scales) is bitwise the same in all modes, and mode 1's pages are the NVFP4 index-K
writer's (the reference) on mode 2's rows within one E4M3 scale code and one E2M1 code, for both producers (FP8 and
NVFP4 main KV), on random and stress rows. The direct modes refuse index-K caches they would misaddress or misread.
"""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__dep import (  # noqa: E501
    native_ops,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.msa.kernels import nvfp4_index_k

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2/models/minimax_m3"]
from _m3_tolerance import assert_close_to_reference  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

PAGE = 128
DIM = 128
BYTES_PER_TOKEN = DIM // 2 + DIM // 16  # 72
PAGE_BYTES = PAGE * BYTES_PER_TOKEN  # 9216
DATA_BYTES = PAGE * DIM // 2  # 8192
NUM_PAGES = 4
# Two requests of 8 query tokens (K7 rows): page edges (0, 127, 128, 255), a padded row (-1), and a slot past the
# last page (page >= num_pages), which every cache must leave untouched.
SLOTS = (0, 1, 127, 128, 129, 255, -1, 300, 301, 302, 303, 304, NUM_PAGES * PAGE, 510, 511, 256)
POSITIONS = tuple(range(100, 108)) + tuple(range(7, 15))
E4M3_448 = 0x7E
E4M3_2_POW_MINUS_9 = 0x01
E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _require_sm107():
    if torch.cuda.get_device_capability() != (10, 7):
        pytest.skip("the NVFP4 index-K pages need SM107")


def _rope_cache(max_positions, rotary_dim=64, base=5_000_000.0):
    positions = torch.arange(max_positions, dtype=torch.float32, device="cuda")
    inverse_frequency = 1.0 / (
        base ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32, device="cuda") / rotary_dim)
    )
    frequency = torch.outer(positions, inverse_frequency)
    return torch.stack((frequency.cos(), frequency.sin()), dim=1).contiguous()


def _main_caches(main_kv, num_kv_heads):
    """Zeroed main K/V caches (and their scales for NVFP4) with a guard page on each side; returns (pools, views)."""
    if main_kv == "fp8":
        pool = torch.zeros(
            NUM_PAGES + 2, 2, num_kv_heads, PAGE, DIM, dtype=torch.float8_e4m3fn, device="cuda"
        )
        return (pool,), (pool[1:-1],)
    data = torch.zeros(NUM_PAGES + 2, 2, num_kv_heads, PAGE, 64, dtype=torch.uint8, device="cuda")
    scales = torch.zeros(NUM_PAGES + 2, 2, num_kv_heads, PAGE, 8, dtype=torch.uint8, device="cuda")
    return (data, scales), (data[1:-1], scales[1:-1])


def _index_cache(mode, pages_shape="4d"):
    """The zeroed index-K cache of a mode with a guard page on each side; returns (pool, view)."""
    if mode == 0:
        pool = torch.zeros(NUM_PAGES + 2, 1, PAGE, DIM, dtype=torch.float8_e4m3fn, device="cuda")
    elif mode == 1:
        pool = torch.zeros(
            NUM_PAGES + 2, 1, PAGE, BYTES_PER_TOKEN, dtype=torch.uint8, device="cuda"
        )
        if pages_shape == "2d":
            pool = pool.view(NUM_PAGES + 2, PAGE_BYTES)
    else:
        pool = torch.zeros(NUM_PAGES + 2, 1, PAGE, DIM, dtype=torch.bfloat16, device="cuda")
    return pool, pool[1:-1]


def _produce(main_kv, inputs, main_views, index_view):
    packed, slots, positions, weights, rope, inv_scales, num_heads_q, num_kv_heads = inputs
    if main_kv == "fp8":
        return native_ops.minimax_m3_fp8_qkv_indexer_norm_rope_kv_insert(
            packed,
            main_views[0],
            index_view,
            slots,
            num_heads_q,
            num_kv_heads,
            num_kv_heads,
            DIM,
            64,
            1e-5,
            *weights,
            rope,
            positions,
        )
    return native_ops.minimax_m3_nvfp4_qkv_indexer_norm_rope_kv_insert(
        packed,
        main_views[0],
        main_views[1],
        index_view,
        slots,
        inv_scales,
        num_heads_q,
        num_kv_heads,
        num_kv_heads,
        DIM,
        64,
        1e-5,
        *weights,
        rope,
        positions,
    )


def _inputs(num_heads_q, num_kv_heads, stress="random", seed=1234):
    torch.manual_seed(seed)
    num_tokens = len(SLOTS)
    total_heads = num_heads_q + 3 * num_kv_heads + 1
    packed = torch.randn(num_tokens, total_heads * DIM, dtype=torch.bfloat16, device="cuda")
    weights = [torch.randn(DIM, dtype=torch.bfloat16, device="cuda") * 0.5 for _ in range(4)]
    positions = torch.tensor(POSITIONS, dtype=torch.int32, device="cuda")
    index_k = packed[:, -DIM:]
    if stress == "zeros":
        # A zero row normalizes to zero: scale 2^-9, every code +0.
        index_k.zero_()
    elif stress == "group_scale":
        # Group amax spread over 2^-12..2^12 (position 0: RoPE is the identity, so the groups stay apart).
        exponents = torch.tensor([-12, -8, -4, 0, 4, 8, 12, -12], device="cuda")
        index_k.mul_(torch.exp2(exponents.float()).repeat_interleave(16).to(torch.bfloat16))
        positions.zero_()
    elif stress == "saturate":
        # (1 + w) = 1025 drives amax / 6 past 448: the scale saturates and the codes clip at +-6.
        weights[3] = torch.full((DIM,), 1024.0, dtype=torch.bfloat16, device="cuda")
    slots = torch.tensor(SLOTS, dtype=torch.int32, device="cuda")
    inv_scales = torch.tensor([1.0, 1.75, 0.625], dtype=torch.float32, device="cuda")
    return (
        packed,
        slots,
        positions,
        weights,
        _rope_cache(512),
        inv_scales,
        num_heads_q,
        num_kv_heads,
    )


def _live(slots):
    return (slots >= 0) & (slots < NUM_PAGES * PAGE)


def _writer_pages(tap_view, slots):
    """The NVFP4 index-K writer's pages (with guard pages) on the bf16 tap's rows at the live slots."""
    pool, view = _index_cache(1)
    live = _live(slots)
    rows = tap_view.reshape(-1, DIM)[slots.clamp(0, NUM_PAGES * PAGE - 1).long()]
    nvfp4_index_k.write(rows, torch.where(live, slots, -1), view)
    return pool


def _bytes(tensor):
    return tensor.view(torch.uint8)


def _run_modes(main_kv, inputs, pages_shape="4d"):
    """Run the producer once per mode on fresh caches; returns {mode: (outputs, main pools, index pool)}."""
    runs = {}
    for mode in (0, 1, 2):
        main_pools, main_views = _main_caches(main_kv, inputs[-1])
        index_pool, index_view = _index_cache(mode, pages_shape)
        outputs = _produce(main_kv, inputs, main_views, index_view)
        runs[mode] = (outputs, main_pools, index_pool)
    torch.cuda.synchronize()
    return runs


def _assert_modes_agree(runs):
    """q, index-Q and the main caches (with guard pages) bitwise equal across modes."""
    # Tolerance: exact; the mode only selects the index-K store: q, index-Q and the main caches come from the same
    # instructions on the same inputs in every mode, so a difference is a mode reaching the wrong output, not a
    # rounding.
    (q0, iq0), main0, _ = runs[0]
    for mode in (1, 2):
        (q, iq), main, _ = runs[mode]
        assert torch.equal(_bytes(q), _bytes(q0))
        assert torch.equal(_bytes(iq), _bytes(iq0))
        for got, want in zip(main, main0):
            assert torch.equal(_bytes(got), _bytes(want))


def _decode_tokens(data, scale):
    """(values, E2M1 magnitudes, scales), each [T, 128], of the tokens' 64 code bytes (low nibble = even element)
    and 8 E4M3 16-element scales."""
    table = torch.tensor(E2M1_VALUES, device=data.device)
    nib = torch.stack([data & 0xF, data >> 4], dim=-1).flatten(-2).long()
    magnitude = table[nib & 7]
    scales = scale.view(torch.float8_e4m3fn).float().repeat_interleave(DIM // 8, dim=-1)
    return magnitude * torch.where(nib >= 8, -1.0, 1.0) * scales, magnitude, scales


def _half_gap(magnitude):
    """Half the larger E2M1 gap next to a code: 0.25 below 2, 0.5 below 4, 1 at 4 and 6 (which also covers the clip at
    6 when the scale rounded down: |x| / scale <= 6 / (1 - 2**-4) < 7)."""
    return torch.where(magnitude < 2, 0.25, torch.where(magnitude < 4, 0.5, 1.0))


def _token_byte_mask(slots):
    """The pool bytes [NUM_PAGES + 2, PAGE_BYTES] that hold a live slot's codes or scales."""
    mask = torch.zeros(NUM_PAGES + 2, PAGE_BYTES, dtype=torch.bool, device="cuda")
    live = slots[_live(slots)].long()
    page, t = (live // PAGE + 1).unsqueeze(1), live % PAGE
    mask[page, (t * (DIM // 2)).unsqueeze(1) + torch.arange(DIM // 2, device="cuda")] = True
    mask[
        page, DATA_BYTES + (t * (DIM // 16)).unsqueeze(1) + torch.arange(DIM // 16, device="cuda")
    ] = True
    return mask


def _assert_pages_equal_writer(runs, slots):
    pages_pool = runs[1][2].reshape(NUM_PAGES + 2, PAGE_BYTES)
    tap_pool = runs[2][2]
    expected = _writer_pages(tap_pool[1:-1], slots).reshape(NUM_PAGES + 2, PAGE_BYTES)
    got_data, got_scale = _token_bytes(pages_pool, slots)
    want_data, want_scale = _token_bytes(expected, slots)
    # Tolerance: atol=0, rtol=2**-3 (one E4M3 code) on the scales: each side rounds amax / 6 of the same bf16 rows to
    # E4M3 once, and the division by 6 is not exact, so an approximate reciprocal can move that rounding by one code.
    assert_close_to_reference(
        got_scale.view(torch.float8_e4m3fn).float(),
        want_scale.view(torch.float8_e4m3fn).float(),
        atol=0.0,
        rtol=2.0**-3,
        what="E4M3 16-element scales",
    )
    # Tolerance (the values): each side rounds the same bf16 element x to the nearest E2M1 code under its own scale,
    # so it is within half the larger E2M1 gap next to its code (times that scale) of x; the two are at most the sum
    # of those apart. A swapped nibble or a wrong token is several gaps.
    got, got_magnitude, got_scales = _decode_tokens(got_data, got_scale)
    want, want_magnitude, want_scales = _decode_tokens(want_data, want_scale)
    bound = _half_gap(got_magnitude) * got_scales + _half_gap(want_magnitude) * want_scales
    excess = (got - want).abs() - bound
    assert bool((excess <= 0).all()), ("NVFP4 values", float(excess.max()))
    # Tolerance: exact; the bytes outside the live tokens (guard pages, skipped slots) are not written (no arithmetic).
    outside = ~_token_byte_mask(slots)
    assert torch.equal(pages_pool[outside], expected[outside])
    for pool in (pages_pool, _bytes(tap_pool), _bytes(runs[0][2])):
        assert torch.count_nonzero(pool[0]).item() == 0
        assert torch.count_nonzero(pool[-1]).item() == 0
    return pages_pool


def _token_bytes(pages_pool, slots):
    """Per live slot: (64 data bytes, 8 scale bytes) of the token."""
    view = pages_pool[1:-1]
    live = slots[_live(slots)].long()
    page, t = live // PAGE, live % PAGE
    data_index = (t * (DIM // 2)).unsqueeze(1) + torch.arange(DIM // 2, device="cuda")
    scale_index = (
        DATA_BYTES + (t * (DIM // 16)).unsqueeze(1) + torch.arange(DIM // 16, device="cuda")
    )
    return view[page.unsqueeze(1), data_index], view[page.unsqueeze(1), scale_index]


def _report_vs_sink_pack(runs, slots, label):
    """Report (do not assert) the fraction of code bytes that differ from the E4M3 sink + pack."""
    sink = runs[0][2][1:-1]
    pool, view = _index_cache(1)
    nvfp4_index_k.write_from_sink(sink, torch.where(_live(slots), slots, -1), slots.numel(), view)
    direct_data, direct_scale = _token_bytes(runs[1][2].reshape(NUM_PAGES + 2, PAGE_BYTES), slots)
    pack_data, pack_scale = _token_bytes(pool.reshape(NUM_PAGES + 2, PAGE_BYTES), slots)
    print(
        f"[idxk producer nvfp4] {label}: data bytes differing vs sink+pack "
        f"{(direct_data != pack_data).float().mean().item():.4f}, scale bytes "
        f"{(direct_scale != pack_scale).float().mean().item():.4f}"
    )


# (heads q, KV heads, pages shape, stress): random rows at the tp8 and DEP head counts with 4-D and 2-D pages, and the
# stress rows (zero rows, group amax spread over 2^-12..2^12, a saturating scale) at the tp8 head count.
_MODE_CASES = [
    pytest.param(hq, hkv, pages_shape, "random", id=f"{tag}-{pages_shape}")
    for hq, hkv, tag in ((8, 1, "tp8-hq8-hkv1"), (64, 4, "dep-hq64-hkv4"))
    for pages_shape in ("4d", "2d")
] + [
    pytest.param(8, 1, "4d", stress, id=f"tp8-hq8-hkv1-{stress}")
    for stress in ("zeros", "group_scale", "saturate")
]


@pytest.mark.parametrize("main_kv", ["fp8", "nvfp4"])
@pytest.mark.parametrize("num_heads_q,num_kv_heads,pages_shape,stress", _MODE_CASES)
@torch.inference_mode()
def test_nvfp4_index_k_mode_matches_the_writer_on_the_bf16_tap(
    main_kv, num_heads_q, num_kv_heads, pages_shape, stress
):
    _require_sm107()
    inputs = _inputs(num_heads_q, num_kv_heads, stress=stress)
    slots = inputs[1]
    runs = _run_modes(main_kv, inputs, pages_shape)
    _assert_modes_agree(runs)
    pages_pool = _assert_pages_equal_writer(runs, slots)
    if stress != "random":
        data, scale = _token_bytes(pages_pool, slots)
    if stress == "zeros":
        assert torch.count_nonzero(data).item() == 0
        assert bool((scale == E4M3_2_POW_MINUS_9).all())
    elif stress == "group_scale":
        # Groups 4..7 (unrotated) keep their 2^4..2^12 / 2^-12 spread: distinct scale bytes per token.
        assert bool((scale[:, 4:].amax(dim=1) > scale[:, 4:].amin(dim=1)).all())
    elif stress == "saturate":
        assert bool((scale == E4M3_448).any())
    label = f"hq{num_heads_q} hkv{num_kv_heads}" if stress == "random" else stress
    _report_vs_sink_pack(runs, slots, f"{main_kv} {label}")


@pytest.mark.parametrize("main_kv", ["nvfp4"])
@pytest.mark.parametrize(
    "invalid,error",
    [
        ("page_stride_alignment", "16-byte aligned"),
        ("base_alignment", "16-byte aligned"),
        ("page_count", "same number of pages"),
        ("page_bytes", "must hold 9216 bytes"),
        ("page_not_contiguous", "page must be contiguous"),
        ("tap_page_count", "same number of pages"),
        ("tap_alignment", "8-byte store alignment"),
        ("float32", "torch.float8_e4m3fn"),
    ],
)
def test_direct_index_k_modes_reject_invalid_caches(main_kv, invalid, error):
    inputs = _inputs(8, 1)
    _, main_views = _main_caches(main_kv, 1)
    if invalid == "page_stride_alignment":
        stride = PAGE_BYTES + 8
        index = torch.zeros(NUM_PAGES * stride, dtype=torch.uint8, device="cuda").as_strided(
            (NUM_PAGES, 1, PAGE, BYTES_PER_TOKEN), (stride, PAGE_BYTES, BYTES_PER_TOKEN, 1)
        )
    elif invalid == "base_alignment":
        index = torch.zeros(NUM_PAGES * PAGE_BYTES + 8, dtype=torch.uint8, device="cuda")[8:].view(
            NUM_PAGES, 1, PAGE, BYTES_PER_TOKEN
        )
    elif invalid == "page_count":
        index = _index_cache(1)[0]
    elif invalid == "page_bytes":
        index = torch.zeros(NUM_PAGES, 1, PAGE, 64, dtype=torch.uint8, device="cuda")
    elif invalid == "page_not_contiguous":
        index = torch.zeros(NUM_PAGES, 1, PAGE, 80, dtype=torch.uint8, device="cuda")[
            ..., :BYTES_PER_TOKEN
        ]
    elif invalid == "tap_page_count":
        index = _index_cache(2)[0]
    elif invalid == "tap_alignment":
        index = torch.zeros(NUM_PAGES * PAGE * DIM + 2, dtype=torch.bfloat16, device="cuda")[
            2:
        ].view(NUM_PAGES, 1, PAGE, DIM)
    else:
        index = torch.zeros(NUM_PAGES, 1, PAGE, DIM, dtype=torch.float32, device="cuda")
    with pytest.raises(RuntimeError, match=error):
        _produce(main_kv, inputs, main_views, index)
