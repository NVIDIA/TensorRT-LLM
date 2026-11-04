# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CUDA tests of the DFlash draft context cache in FP8 (E4M3 codes with per-layer scales).

The drafter writes ``e4m3(clamp(x / s, +-448))`` through ``modeling_dflash.dflash_store_fp8_kv``
(the worker's context writes and the block append alike) and its non-causal windowed attention
uses scaled TRTLLM-Gen decode plus the future-block merge. The DFlash 2 Beam drafter
has five such layers, a 4096-token window, eight-row blocks and 10 query / 2 KV heads of 128
per TP4 rank on 32-token pages.

What is checked, against references that never call the code under test:

* stored bytes equal an independent table-based E4M3 encoder (round to nearest, ties to even,
  saturation at +-448) for non-unit scales, signed zeros, subnormals, ties and out-of-range
  values, at the pages and slots the block table names; the worker's context write puts each
  layer's codes in that layer's pool with that layer's scale;
* the windowed read over an FP8 pool against explicit FP32 masked attention over the
  independently decoded values, at the 4095/4096/4097 window boundary, within the approved
  read-path bounds (relative RMS 0.00388, worst row 0.0129);
* fault controls: an inverted, omitted, doubled or other layer's scale on the read exceeds
  those bounds; poisoned stale-tail and foreign pages contribute nothing (bitwise), while a
  corrupted block table that addresses them is detected;
* the drafter's FP8 capability and scale configuration refuse what they cannot serve.

Needs one CUDA device; no model files.
"""

from __future__ import annotations

import types

import pytest
import torch
from _torch.speculative.test_dflash_attention import (
    BLOCK,
    HKV,
    HQ,
    PAGE,
    SCALE,
    WINDOW,
    D,
    read_window,
)
from torch import nn

from tensorrt_llm._torch.models.modeling_dflash import DFlashForCausalLM, dflash_store_fp8_kv
from tensorrt_llm._torch.speculative.dflash import DFlashWorker
from tensorrt_llm.quantization.mode import QuantAlgo

#: Approved read-path bounds of the drafter against its FP32 oracle (F3).
REL_RMS_BOUND = 0.00388
WORST_ROW_BOUND = 0.0129
#: Scales of the five Beam draft layers, and further non-unit scales.
DRAFT_SCALES = (2.0, 2.0, 2.0, 8.0, 4.0)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")


# ---------------------------------------------------------------------------------------------
# Independent E4M3 codec: every finite code's value, nearest with ties to even
# ---------------------------------------------------------------------------------------------


def _e4m3_values() -> torch.Tensor:
    """Value of each code 0..126 (positive, finite), from the bit fields: exponent bias 7."""
    values = []
    for code in range(127):
        exponent, mantissa = code >> 3, code & 7
        if exponent == 0:
            values.append(mantissa / 8.0 * 2.0**-6)
        else:
            values.append((1.0 + mantissa / 8.0) * 2.0 ** (exponent - 7))
    return torch.tensor(values, dtype=torch.float64)


_VALUES = _e4m3_values()


def encode(x: torch.Tensor, scale: float) -> torch.Tensor:
    """uint8 E4M3 codes of ``fp32(x) * fp32(1/scale)``, saturated to +-448, ties to even."""
    y = (x.float() * (1.0 / scale)).double().cpu()
    mag = y.abs().clamp(max=448.0)
    values = _VALUES
    hi = torch.searchsorted(values, mag.flatten()).clamp(max=126)
    lo = (hi - 1).clamp(min=0)
    d_hi = (values[hi] - mag.flatten()).abs()
    d_lo = (mag.flatten() - values[lo]).abs()
    pick_lo = (d_lo < d_hi) | ((d_lo == d_hi) & (lo % 2 == 0))
    code = torch.where(pick_lo, lo, hi).view(mag.shape)
    sign = (y < 0) | ((y == 0) & torch.signbit(y))
    return (code | (sign.long() << 7)).to(torch.uint8).to(x.device)


def decode(codes: torch.Tensor, scale: float) -> torch.Tensor:
    """FP32 values ``value(code) * scale`` of uint8 E4M3 codes."""
    c = codes.long().cpu()
    mag = _VALUES[(c & 0x7F).clamp(max=126)]
    value = torch.where((c & 0x80) != 0, -mag, mag)
    return (value * scale).float().to(codes.device)


def test_independent_codec_matches_the_e4m3_definition():
    """The codec's anchors: 448 max, 2^-9 smallest subnormal, ties to even, saturation."""
    x = torch.tensor([448.0, 464.0, 1000.0, 2.0**-9, 2.0**-10, 1.0625, 1.1875, -0.0, -3.0])
    codes = encode(x, 1.0).tolist()
    assert codes[0] == codes[1] == codes[2] == 0x7E
    assert codes[3] == 1 and codes[4] == 0  # 2^-10 is the tie between 0 and 2^-9: even 0
    assert codes[5] == 0x38 and codes[6] == 0x3A  # 1.0625 -> 1.0, 1.1875 -> 1.25 (even)
    assert codes[7] == 0x80
    assert decode(encode(x, 1.0), 1.0).tolist()[8] == -3.0


# ---------------------------------------------------------------------------------------------
# Pool fixtures
# ---------------------------------------------------------------------------------------------


def _fp8_pool(ctx_lens, poison: int = 0):
    """An FP8 HND pool with interleaved per-request pages (see the BF16 windowed tests)."""
    rows = len(ctx_lens)
    pages_per_row = (max(ctx_lens) + BLOCK + PAGE - 1) // PAGE + 1
    total = rows * pages_per_row
    pool = torch.full((total, 2, HKV, PAGE, D), poison, dtype=torch.uint8, device="cuda")
    tables = torch.arange(total, dtype=torch.int32, device="cuda").view(pages_per_row, rows).t()
    return pool.view(torch.float8_e4m3fn), tables.contiguous()


def _place(pool, tables, row, positions, k_codes, v_codes):
    raw = pool.view(torch.uint8)
    for i, p in enumerate(positions):
        page = int(tables[row, p // PAGE])
        raw[page, 0, :, p % PAGE] = k_codes[i]
        raw[page, 1, :, p % PAGE] = v_codes[i]


def _oracle_keys(ctx: int, j: int) -> list:
    q = ctx + j
    return [k for k in range(0, ctx + BLOCK) if abs(q - k) <= WINDOW - 1]


def _fp32_attention(q, k_vals, v_vals, ctx):
    """[BLOCK, HQ, D] FP32 masked softmax attention over decoded keys at positions 0..ctx+7."""
    out = torch.empty(BLOCK, HQ, D, dtype=torch.float32, device=q.device)
    group = HQ // HKV
    for j in range(BLOCK):
        keys = torch.tensor(_oracle_keys(ctx, j), device=q.device)
        kj, vj = k_vals[keys], v_vals[keys]  # [n, HKV, D]
        for h in range(HQ):
            logits = (kj[:, h // group].double() @ q[j, h].double()) * SCALE
            p = torch.softmax(logits, dim=0)
            out[j, h] = (p[:, None] * vj[:, h // group].double()).sum(0).float()
    return out


def _metrics(out, ref):
    o, r = out.double().reshape(-1, D), ref.double().reshape(-1, D)
    rel_rms = float((o - r).norm() / r.norm())
    worst = float(((o - r).abs().amax(1) / r.abs().amax(1).clamp_min(1e-30)).max())
    return rel_rms, worst


def _case(ctx: int, scale: float, seed: int):
    """One request at context ``ctx``: random K/V (unit-ish magnitudes x scale x 8), encoded
    independently and placed in an FP8 pool; returns the inputs of the read and its oracle."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    n = ctx + BLOCK
    k = (torch.randn(n, HKV, D, generator=g) * 8 * scale).to(torch.bfloat16).cuda()
    v = (torch.randn(n, HKV, D, generator=g) * 8 * scale).to(torch.bfloat16).cuda()
    q = (torch.randn(1, BLOCK, HQ, D, generator=g) * 0.25).to(torch.bfloat16).cuda()
    kc, vc = encode(k, scale), encode(v, scale)
    pool, tables = _fp8_pool([ctx])
    _place(pool, tables, 0, range(n), kc, vc)
    lengths = torch.tensor([ctx], device="cuda", dtype=torch.int32)
    ref = _fp32_attention(q[0].float(), decode(kc, scale), decode(vc, scale), ctx)
    return q, pool, tables, lengths, kc, vc, ref


# ---------------------------------------------------------------------------------------------
# Writes
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("scale", [2.0, 8.0, 4.0, 0.5, 1.5])
def test_store_writes_the_independent_codes_at_the_addressed_slots(scale):
    torch.manual_seed(int(scale * 10))
    n = 70
    x = (torch.randn(n, HKV, D, device="cuda") * 64 * scale).to(torch.bfloat16)
    specials = torch.tensor(
        [448.0, -448.0, 464.0, 500.0, -1000.0, 0.0, -0.0, 2.0**-9, 2.0**-10, 1.0625, 1.1875],
        device="cuda",
    )
    x[: len(specials), 0, 0] = (specials * scale).to(torch.bfloat16)
    y = torch.flip(x, dims=[0]).contiguous()
    pool, tables = _fp8_pool([n])
    positions = torch.randperm(n, device="cuda")
    pages = tables[0].long()[positions // PAGE]
    k_codes, v_codes = dflash_store_fp8_kv(pool, pages, positions % PAGE, x, y, scale)
    raw = pool.view(torch.uint8)
    got_k = raw[pages, 0, :, positions % PAGE]
    got_v = raw[pages, 1, :, positions % PAGE]
    assert torch.equal(got_k, k_codes.view(torch.uint8))
    assert torch.equal(got_v, v_codes.view(torch.uint8))
    assert torch.equal(got_k, encode(x, scale)), "K codes differ from the independent encoder"
    assert torch.equal(got_v, encode(y, scale)), "V codes differ from the independent encoder"
    written = torch.zeros(pool.shape[0], PAGE, dtype=torch.bool, device="cuda")
    written[pages, positions % PAGE] = True
    untouched = raw.permute(0, 3, 1, 2, 4)[~written]
    assert int(untouched.count_nonzero()) == 0, "a slot outside the addressed ones was written"
    assert int(((got_k & 0x7F) == 0x7F).sum() + ((got_v & 0x7F) == 0x7F).sum()) == 0


def _bare_worker(tables, pool_layers, scales):
    """The worker state ``_store_context_kv_paged`` reads, bound to a managed FP8 pool."""
    worker = DFlashWorker.__new__(DFlashWorker)
    nn.Module.__init__(worker)
    worker._ctx_block_tables = tables
    worker._ctx_page_table = None
    worker._ctx_page_size = PAGE
    worker._ctx_kv_buf = pool_layers
    worker._ctx_kv_scales = tuple(scales)
    worker._ctx_paged_append = None
    return worker


def test_worker_context_write_quantizes_each_layer_with_its_scale():
    """``DFlashWorker._store_context_kv_paged`` over an FP8 pool: layer l's codes, scaled by
    layer l's scale, at the page of (block-table row, position) of every row."""
    torch.manual_seed(5)
    layers = len(DRAFT_SCALES)
    n = 40
    _, tables = _fp8_pool([64, 64])
    pool_layers = [_fp8_pool([64, 64])[0] for _ in range(layers)]
    worker = _bare_worker(tables, pool_layers, DRAFT_SCALES)
    k = (torch.randn(n, layers, HKV, D, device="cuda") * 100).to(torch.bfloat16)
    v = (torch.randn(n, layers, HKV, D, device="cuda") * 100).to(torch.bfloat16)
    rows = torch.tensor([0] * 20 + [1] * 20, device="cuda")
    positions = torch.cat([torch.arange(20), torch.arange(30, 50)]).cuda()
    worker._store_context_kv_paged(k, v, rows, positions)
    for layer, scale in enumerate(DRAFT_SCALES):
        raw = pool_layers[layer].view(torch.uint8)
        pages = tables[rows, positions // PAGE].long()
        got_k = raw[pages, 0, :, positions % PAGE]
        got_v = raw[pages, 1, :, positions % PAGE]
        assert torch.equal(got_k, encode(k[:, layer], scale)), f"layer {layer} K"
        assert torch.equal(got_v, encode(v[:, layer], scale)), f"layer {layer} V"
    # Wrong-layer ownership would differ: layers 3 (s=8) and 4 (s=4) codes are not layer 0's.
    raw3 = pool_layers[3].view(torch.uint8)
    pages = tables[rows, positions // PAGE].long()
    assert not torch.equal(raw3[pages, 0, :, positions % PAGE], encode(k[:, 3], DRAFT_SCALES[0]))


# ---------------------------------------------------------------------------------------------
# Reads
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("ctx", [4095, 4096, 4097, 300])
@pytest.mark.parametrize("scale", [2.0, 8.0, 4.0, 0.5, 1.5])
def test_windowed_read_matches_the_fp32_oracle(ctx, scale):
    q, pool, tables, lengths, _, _, ref = _case(ctx, scale, seed=ctx + int(scale * 10))
    out = read_window(q, pool, tables, lengths, kv_scale=scale)[0]
    assert out.dtype == torch.bfloat16 and bool(torch.isfinite(out).all())
    rel_rms, worst = _metrics(out, ref)
    assert rel_rms <= REL_RMS_BOUND, f"rel_rms {rel_rms:.3e} > {REL_RMS_BOUND}"
    assert worst <= WORST_ROW_BOUND, f"worst row {worst:.3e} > {WORST_ROW_BOUND}"


@pytest.mark.parametrize(
    "fault,factor",
    [("inverted", 0.5), ("omitted", 1.0), ("doubled", 4.0), ("wrong_layer", 8.0)],
)
def test_wrong_read_scale_exceeds_the_bounds(fault, factor):
    """Fault controls at s = 2: the correct read is inside the bounds, each wrong factor is not."""
    q, pool, tables, lengths, _, _, ref = _case(4096, 2.0, seed=77)
    good = _metrics(read_window(q, pool, tables, lengths, kv_scale=2.0)[0], ref)
    assert good[0] <= REL_RMS_BOUND and good[1] <= WORST_ROW_BOUND
    bad = _metrics(read_window(q, pool, tables, lengths, kv_scale=factor)[0], ref)
    assert bad[0] > REL_RMS_BOUND and bad[1] > WORST_ROW_BOUND, f"{fault}: {bad}"


def test_reading_an_fp8_pool_without_its_scale_is_refused():
    pool, tables = _fp8_pool([0])
    model = _stub_drafter(layers=1)

    def forward(cache):
        model.dflash_forward(
            noise_embedding=torch.empty(1, BLOCK, HQ * D, dtype=torch.bfloat16, device="cuda"),
            query_positions=torch.arange(BLOCK, device="cuda")[None],
            num_ctx_per_req=torch.zeros(1, dtype=torch.int32, device="cuda"),
            ctx_k_cache=torch.empty(0),
            ctx_v_cache=torch.empty(0),
            ctx_cache_batch_idx=torch.tensor([0], device="cuda"),
            ctx_kv_cache=cache.unsqueeze(0),
            ctx_page_table=tables,
        )

    with pytest.raises(ValueError, match="FP8 scales unset"):
        forward(pool)
    model.set_kv_cache_scales([2.0])
    with pytest.raises(ValueError, match="FP8 scales configured"):
        forward(pool.bfloat16())


@pytest.mark.parametrize("ctx", [4095, 4096, 4097])
def test_stale_tail_and_foreign_pages_contribute_nothing(ctx):
    """Poisoned codes (448 x s) past the block and on another request's pages leave the output
    bitwise unchanged; a block table row that points a valid page at the foreign page is
    detected by the oracle."""
    scale = 4.0
    q, pool, tables, lengths, kc, vc, ref = _case(ctx, scale, seed=ctx)
    clean = read_window(q, pool, tables, lengths, kv_scale=scale)
    # A second request owning interleaved pages, and stale codes past ctx + BLOCK.
    pool2, tables2 = _fp8_pool([ctx, ctx], poison=0x7E)
    n = ctx + BLOCK
    _place(pool2, tables2, 0, range(n), kc, vc)
    raw = pool2.view(torch.uint8)
    last_page = int(tables2[0, (n - 1) // PAGE])
    raw[last_page, :, :, (n - 1) % PAGE + 1 :] = 0x7E  # stale tail of the row's own page
    poisoned = read_window(q, pool2, tables2[:1], lengths, kv_scale=scale)
    assert torch.equal(clean, poisoned), "a stale or foreign slot reached the read"
    # Fault: the row's first valid page replaced by the other request's (poisoned) page.
    bad_tables = tables2[:1].clone()
    first = (ctx - (WINDOW - 1)) // PAGE if ctx >= WINDOW else 0
    bad_tables[0, first] = tables2[1, first]
    wrong = read_window(q, pool2, bad_tables, lengths, kv_scale=scale)[0]
    rel_rms, worst = _metrics(wrong, ref)
    assert rel_rms > REL_RMS_BOUND or worst > WORST_ROW_BOUND, "foreign page not detected"


# ---------------------------------------------------------------------------------------------
# Exact read-outs, eagerly and from CUDA-graph replays
# ---------------------------------------------------------------------------------------------
#
# The one-model runtime runs the draft step inside its captured generation graphs: the window
# gather from the device context lengths and block table, then this read. `_CapturedRead`
# captures that pair once and replays it after writing a request's query block, pool contents,
# block table and context length into the graph's buffers.

#: Q and the hot K are this value in every element: the hot logit is 128 * 36 / sqrt(128) ~ 407
#: above every zero key's, whose softmax weight underflows to exactly 0.
HOT = 6.0
#: The BF16 read-out tests' relative band for a weight inside the key set.
WINDOW_WEIGHT_RTOL = 6e-3


def _pool_rows(ctx: int, pages_per_row: int, poison: int = 0):
    """One request's FP8 HND pool of ``pages_per_row`` pages, in order (cf. ``_fp8_pool``)."""
    pool = torch.full((pages_per_row, 2, HKV, PAGE, D), poison, dtype=torch.uint8, device="cuda")
    tables = torch.arange(pages_per_row, dtype=torch.int32, device="cuda").view(1, pages_per_row)
    return pool.view(torch.float8_e4m3fn), tables


def _pages_for(ctx: int) -> int:
    return (ctx + BLOCK + PAGE - 1) // PAGE + 1


class _CapturedRead:
    """The window gather and the FP8 windowed read captured in one CUDA graph."""

    def __init__(self, q, pool, tables, num_ctx, kv_scale: float):
        self.q = q.clone()
        self.pool = pool.view(torch.uint8).clone().view(torch.float8_e4m3fn)
        self.tables = tables.clone()
        self.num_ctx = num_ctx.clone()
        self.kv_scale = kv_scale
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                self._read()
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream, capture_error_mode="thread_local"):
            self.out = self._read()
        torch.cuda.synchronize()

    def _read(self) -> torch.Tensor:
        gather = dflash_window_gather(self.tables, self.num_ctx, BLOCK, WINDOW, PAGE)
        return dflash_windowed_block_attention(
            self.q, self.pool, gather, SCALE, kv_scale=self.kv_scale
        )

    def replay(self, q, pool, tables, num_ctx) -> torch.Tensor:
        self.q.copy_(q)
        self.pool.view(torch.uint8).copy_(pool.view(torch.uint8))
        self.tables.copy_(tables)
        self.num_ctx.copy_(num_ctx)
        self.graph.replay()
        torch.cuda.synchronize()
        return self.out.clone()


def _eager_read(q, pool, tables, num_ctx, kv_scale: float) -> torch.Tensor:
    gather = dflash_window_gather(tables, num_ctx, BLOCK, WINDOW, PAGE)
    return dflash_windowed_block_attention(q, pool, gather, SCALE, kv_scale=kv_scale)


def _peaked_case(ctx: int, scale: float, hot: int, seed: int, pages_per_row: int):
    """A block whose softmax collapses on key ``hot``; returns the read inputs and the value row
    every query head must return: the hot key's stored codes times s, in BF16."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    n = ctx + BLOCK
    k = torch.zeros(n, HKV, D, dtype=torch.bfloat16)
    k[hot] = HOT
    v = (torch.randn(n, HKV, D, generator=g) * 4 * scale).to(torch.bfloat16)
    kc, vc = encode(k.cuda(), scale), encode(v.cuda(), scale)
    pool, tables = _pool_rows(ctx, pages_per_row)
    _place(pool, tables, 0, range(n), kc, vc)
    q = torch.full((1, BLOCK, HQ, D), HOT, dtype=torch.bfloat16, device="cuda")
    expect = decode(vc[hot], scale).to(torch.bfloat16).repeat_interleave(HQ // HKV, dim=0)
    return (q, pool, tables, torch.tensor([ctx], device="cuda")), expect


@pytest.mark.parametrize("execution", ["eager", "captured"])
@pytest.mark.parametrize("scale", [2.0, 8.0, 4.0, 1.0], ids=["s2", "s8", "s4", "s1"])
def test_peaked_read_returns_the_hot_value_row(scale, execution):
    """A query block whose softmax collapses on one key returns, in every row and query head,
    that key's stored codes times s rounded to BF16 (exact at a power-of-two s), bit for bit.
    Captured: one graph serves two requests whose hot keys, values and context lengths differ."""
    pages = _pages_for(4097)
    cases = [
        _peaked_case(4097, scale, hot=2048, seed=11, pages_per_row=pages),
        _peaked_case(300, scale, hot=150, seed=12, pages_per_row=pages),
        _peaked_case(4095, scale, hot=7, seed=13, pages_per_row=pages),
    ]
    read = _CapturedRead(*cases[1][0], kv_scale=scale) if execution == "captured" else None
    for i, (inputs, expect) in enumerate(cases):
        out = read.replay(*inputs) if read else _eager_read(*inputs, kv_scale=scale)
        for j in range(BLOCK):
            diff = (out[0, j].float() - expect.float()).abs().max().item()
            assert torch.equal(out[0, j], expect), f"case {i} row {j}: not the hot V row ({diff})"


def _onehot_window_case(ctx: int, scale: float, seed: int, pages_per_row: int):
    """K = 0, so each row's softmax is uniform over exactly its keys, and V[t] = s * e_t for
    t < 128 (stored as the e4m3 code of 1.0), so column t / s is key t's weight."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    n = ctx + BLOCK
    k = torch.zeros(n, HKV, D, dtype=torch.bfloat16)
    v = torch.zeros(n, HKV, D, dtype=torch.bfloat16)
    for t in range(min(n, D)):
        v[t, :, t] = scale
    pool, tables = _pool_rows(ctx, pages_per_row)
    _place(pool, tables, 0, range(n), encode(k.cuda(), scale), encode(v.cuda(), scale))
    q = (torch.randn(1, BLOCK, HQ, D, generator=g) * 0.25).to(torch.bfloat16).cuda()
    return q, pool, tables, torch.tensor([ctx], device="cuda")


def _assert_window_weights(out: torch.Tensor, ctx: int, scale: float, label: str) -> None:
    """Row j at position ctx + j: keys below ctx + j - 4095 carry exactly zero weight, every key
    from there up to 127 carries 1 / n_j within the band (n_j = the row's key count)."""
    w = out[0].float() / scale  # [BLOCK, HQ, D]
    for j in range(BLOCK):
        lo = max(0, ctx + j - (WINDOW - 1))
        n = ctx + BLOCK - lo
        assert bool((w[j, :, :lo] == 0).all()), f"{label} row {j}: a key below {lo} is attended"
        torch.testing.assert_close(
            w[j, :, lo:],
            torch.full_like(w[j, :, lo:], 1.0 / n),
            rtol=WINDOW_WEIGHT_RTOL,
            atol=0.0,
            msg=lambda m, j=j: f"{label} row {j}: weights inside the key set are off\n{m}",
        )


@pytest.mark.parametrize("execution", ["eager", "captured"])
@pytest.mark.parametrize("ctx", [4095, 4096, 4097])
def test_window_readout_attends_exactly_the_integer_key_set(ctx, execution):
    """The one-hot read-out of the 4096-token window over an e4m3 pool at s = 2: each row of the
    block gives the keys outside its integer key set exactly zero weight and the keys inside
    their uniform weight. Captured: the graph is captured at another context length and then
    replayed at ``ctx``, so the window follows the device context length of the replay."""
    scale = 2.0
    pages = _pages_for(4097)
    inputs = _onehot_window_case(ctx, scale, seed=ctx, pages_per_row=pages)
    if execution == "captured":
        read = _CapturedRead(
            *_onehot_window_case(300, scale, seed=1, pages_per_row=pages), kv_scale=scale
        )
        out = read.replay(*inputs)
    else:
        out = _eager_read(*inputs, kv_scale=scale)
    _assert_window_weights(out, ctx, scale, f"{execution} ctx {ctx}")


@pytest.mark.parametrize("ctx", [4095, 4096, 4097])
def test_replayed_read_ignores_stale_tail_and_foreign_pages(ctx):
    """``test_stale_tail_and_foreign_pages_contribute_nothing`` from a captured graph: replayed
    over the poisoned pool (stale tail and interleaved foreign pages at code 0x7E), the read
    equals the clean eager read bitwise; after the block table's first valid page is pointed at
    the foreign page in place, the next replay leaves the oracle bounds; restoring the table
    restores the bitwise read."""
    scale = 4.0
    q, pool, tables, gather, kc, vc, ref = _case(ctx, scale, seed=ctx)
    clean = dflash_windowed_block_attention(q, pool, gather, SCALE, kv_scale=scale)
    pool2, tables2 = _fp8_pool([ctx, ctx], poison=0x7E)
    n = ctx + BLOCK
    _place(pool2, tables2, 0, range(n), kc, vc)
    raw = pool2.view(torch.uint8)
    last_page = int(tables2[0, (n - 1) // PAGE])
    raw[last_page, :, :, (n - 1) % PAGE + 1 :] = 0x7E
    num_ctx = torch.tensor([ctx], device="cuda")
    own = tables2[:1].clone()
    read = _CapturedRead(q, pool2, own, num_ctx, scale)
    assert torch.equal(read.replay(q, pool2, own, num_ctx), clean), (
        "a stale or foreign slot was read"
    )
    bad = own.clone()
    first = (ctx - (WINDOW - 1)) // PAGE if ctx >= WINDOW else 0
    bad[0, first] = tables2[1, first]
    rel_rms, worst = _metrics(read.replay(q, pool2, bad, num_ctx)[0], ref)
    assert rel_rms > REL_RMS_BOUND or worst > WORST_ROW_BOUND, "foreign page not detected"
    assert torch.equal(read.replay(q, pool2, own, num_ctx), clean), "the restored table differs"


# ---------------------------------------------------------------------------------------------
# Capability and configuration
# ---------------------------------------------------------------------------------------------


def _stub_drafter(backend="TRTLLM", causal=False, window=4096, fp8_config=True, layers=5):
    model = DFlashForCausalLM.__new__(DFlashForCausalLM)
    nn.Module.__init__(model)
    model.config = types.SimpleNamespace(num_hidden_layers=layers)
    model.model_config = types.SimpleNamespace(
        quant_config=types.SimpleNamespace(
            kv_cache_quant_algo=QuantAlgo.FP8 if fp8_config else None
        )
    )
    model.dflash_attention_backend = backend
    model._kv_cache_scales = None
    w = window - 1
    model._resolve_block_attention = lambda layer: (causal, (w, 0 if causal else w))
    return model


def test_drafter_fp8_configuration_accepts_only_what_it_reads():
    model = _stub_drafter()
    assert model.draft_kv_dtype is None
    assert model.fp8_kv_cache_unsupported_reason() is None
    model.set_kv_cache_scales(DRAFT_SCALES)
    assert model.kv_cache_scales == DRAFT_SCALES
    assert model.draft_kv_dtype == torch.float8_e4m3fn
    model.set_kv_cache_scales(list(DRAFT_SCALES))  # identical: accepted
    with pytest.raises(ValueError, match="fixed"):
        model.set_kv_cache_scales((1.0,) * 5)
    for bad in [(2.0,) * 4, (2.0, 2.0, 2.0, 0.0, 4.0), (2.0, 2.0, float("nan"), 8.0, 4.0)]:
        with pytest.raises(ValueError, match="finite positive"):
            _stub_drafter().set_kv_cache_scales(bad)
    # Finite positive, but the FP32 scale or reciprocal the store/read use is zero, subnormal
    # or infinite: 1e-300 -> s = 0; 1e300 -> s = inf; 1e-40 -> subnormal s, 1/s = inf.
    for bad in (1e-300, 1e300, 1e-40):
        stub = _stub_drafter()
        with pytest.raises(ValueError, match="layer 3 scale .* unusable in FP32"):
            stub.set_kv_cache_scales((2.0, 2.0, 2.0, bad, 4.0))
        assert stub.kv_cache_scales is None
    with pytest.raises(ValueError, match="not configured as FP8"):
        _stub_drafter(fp8_config=False).set_kv_cache_scales(DRAFT_SCALES)
    # The configured decimal rounds to an FP32 scale before taking the reciprocal.
    decimal = 1.00000007
    model = _stub_drafter()
    model.set_kv_cache_scales([decimal] * 5)
    rounded = torch.tensor(decimal, dtype=torch.float32)
    assert model.kv_cache_scales == (rounded.item(),) * 5
    model.set_kv_cache_scales([decimal] * 5)
    with pytest.raises(ValueError, match="fixed"):
        model.set_kv_cache_scales([rounded.item()] * 5)

    for kwargs, reason in [
        ({"backend": "VANILLA"}, "not TRTLLM"),
        ({"backend": "FA4"}, "not TRTLLM"),
        ({"causal": True}, "non-causal windowed"),
        ({"window": 0}, "non-causal windowed"),
    ]:
        stub = _stub_drafter(**kwargs)
        assert reason in stub.fp8_kv_cache_unsupported_reason()
        with pytest.raises(ValueError, match="cannot store its KV cache in FP8"):
            stub.set_kv_cache_scales(DRAFT_SCALES)
