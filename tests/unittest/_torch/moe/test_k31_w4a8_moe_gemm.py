# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kimi K3.1 routed experts in CuTe DSL on one GPU.

* ``k31_w4a8_route.route_tables``: every pick of a local expert gets its own row in that expert's
  tile, picks of other ranks' experts get none (tiles of 8 rows; in the variants for more than 8 rows
  an expert that more than 8 rows picked has a tile per 8 of them).
* ``k31_w4a8_moe_gemm.run_w4a8_moe`` (FC1 then FC2, without ``publish``): the BF16 expert rows
  against plain torch on the dequantized operands, with the tables of the routing kernel and with
  tables in the order of the TRTLLM-Gen runner's sort (ascending experts). The two table orders
  only change where a pick's row lives, so their rows are the same bits.
* ``k31_w4a8_moe_fc12.run_w4a8_moe_fc12`` (FC1 and FC2 in one launch): the bits of the two launches,
  however its FC2 units are dealt, and a workspace that is zero again after the launch.

The publishing FC2 and the one-kernel tail behind it need 8 ranks:
``multi_gpu/test_k31_published_experts.py``.
"""

import collections

import pytest
import torch


def _supported() -> bool:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)[0] != 10:
        return False
    try:
        import cutlass  # noqa: F401
    except ImportError:
        return False
    return True


pytestmark = pytest.mark.skipif(not _supported(), reason="needs an SM10x GPU and the CuTe DSL")

LATENT, INTER, TOP_K, TILE = 3584, 768, 16, 8
GATE_CAP, LINEAR_CAP = 4.0, 25.0
# The stored order of the 32 rows of a weight block (the runner's 32-row shuffle).
_BLK32_SRC = tuple(4 * (r % 8) + r // 8 for r in range(32))
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def _modules():
    from tensorrt_llm._torch.moe.kernels.blackwell import k31_w4a8_moe_gemm, k31_w4a8_route

    return k31_w4a8_moe_gemm, k31_w4a8_route


# ------------------------------------------------------------------ plain-torch reference
def _ue8m0(sf):
    bits = sf.to(torch.int32) << 23
    bits = torch.where(sf == 0, torch.full_like(bits, 0x00400000), bits)
    return bits.view(torch.float32)


def _deq_e4m3(q, sf):
    return (q.float().unflatten(-1, (-1, 32)) * _ue8m0(sf)[..., None]).flatten(-2)


def _deq_e2m1(packed, sf):
    lut = torch.tensor(_E2M1, dtype=torch.float32, device=packed.device)
    vals = lut[torch.stack([(packed & 0xF).long(), (packed >> 4).long()], dim=-1).flatten(-2)]
    return (vals.unflatten(-1, (-1, 32)) * _ue8m0(sf)[..., None]).flatten(-2)


def _deinterleave(flat, rows, cols):
    """The 128x4-interleaved scale factors of one expert as ``[rows, cols]``."""
    m = torch.arange(rows, device=flat.device)[:, None]
    k = torch.arange(cols, device=flat.device)[None, :]
    off = (
        (m // 128) * ((cols + 3) // 4 * 512)
        + (k // 4) * 512
        + (m % 32) * 16
        + ((m % 128) // 32) * 4
        + k % 4
    )
    return flat.reshape(-1)[off.reshape(-1)].reshape(rows, cols)


def _fc1_rows(inter, dev):
    """Stored rows of FC1's (linear, gate) pair per output (gated-act interleave + 32-row shuffle)."""
    j = torch.arange(inter, device=dev)
    inv = torch.empty(32, dtype=torch.long)
    for stored, src in enumerate(_BLK32_SRC):
        inv[src] = stored
    inv = inv.to(dev)
    lin, gate = 2 * j, 2 * j + 1
    return (lin // 32) * 32 + inv[lin % 32], (gate // 32) * 32 + inv[gate % 32]


def _fc2_cols(hidden, dev):
    r = torch.arange(hidden, device=dev)
    src = torch.tensor(_BLK32_SRC, dtype=torch.long, device=dev)
    return (r // 32) * 32 + src[r % 32]


def _mxfp8_quant(v):
    """``mxfp8_quantize``'s arithmetic on FP32 ``[N, K]``: (E4M3 ``[N, K]``, UE8M0 ``[N, K / 32]``)."""
    n, k = v.shape
    blk = v.reshape(n, k // 32, 32)
    amax = blk.abs().amax(-1)
    sf = amax * torch.tensor(1.0 / 448.0, dtype=torch.float32, device=v.device)
    bits = sf.view(torch.int32)
    ex = (bits >> 23) & 0xFF
    mant = bits & 0x7FFFFF
    sub = torch.where(mant > 0x400000, torch.ones_like(ex), torch.zeros_like(ex))
    eb = torch.where(ex == 0, sub, ex + (mant != 0).to(torch.int32)).clamp(max=254)
    sb = (254 - eb) << 23
    sb = torch.where(eb == 254, torch.full_like(sb, 0x00400000), sb)
    sb = torch.where(eb == 0, torch.full_like(sb, 0x3F800000), sb)
    sb = torch.where(amax == 0, torch.zeros_like(sb), sb)
    q = (blk * sb.view(torch.float32)[..., None]).clamp(-448.0, 448.0)
    return q.to(torch.float8_e4m3fn).reshape(n, k), eb.to(torch.uint8)


def _reference_rows(xq, xsf, ids, offset, local, w1, w1_sf, w2, w2_sf):
    """BF16 expert rows ``[M, 16, LATENT]`` of the local picks in plain torch (zero elsewhere)."""
    dev = xq.device
    x = _deq_e4m3(xq, xsf)
    loc = ids.long() - offset
    own = (loc >= 0) & (loc < local)
    inter = w1.shape[1] // 2
    lin_rows, gate_rows = _fc1_rows(inter, dev)
    cols = _fc2_cols(LATENT, dev)
    out = torch.zeros(ids.shape[0], TOP_K, LATENT, dtype=torch.bfloat16, device=dev)
    for e in torch.unique(loc[own]).tolist():
        tok, slot = (loc == e).nonzero(as_tuple=True)
        a = _deq_e2m1(w1[e], _deinterleave(w1_sf[e], 2 * inter, LATENT // 32))
        acc = x[tok] @ a.t()
        gate, lin = acc[:, gate_rows], acc[:, lin_rows]
        h = (
            LINEAR_CAP
            * torch.tanh(lin / LINEAR_CAP)
            * GATE_CAP
            * torch.tanh(gate / GATE_CAP)
            * torch.sigmoid(gate)
        )
        hq, hs = _mxfp8_quant(h)
        b = _deq_e2m1(w2[e], _deinterleave(w2_sf[e], LATENT, inter // 32))
        o2 = _deq_e4m3(hq, hs) @ b.t()
        ye = torch.empty_like(o2)
        ye[:, cols] = o2
        out[tok, slot] = ye.to(torch.bfloat16)
    return out, own


# ------------------------------------------------------------------ inputs
def _ids(m, num_experts, seed):
    g = torch.Generator().manual_seed(seed)
    ids = torch.argsort(torch.rand(m, num_experts, generator=g), dim=1)[:, :TOP_K]
    return ids.to(torch.int32).contiguous()


def _runner_order_tables(ids, offset, local):
    """Routing tables in the order of the TRTLLM-Gen runner's sort (ascending local experts), built
    on the host: ``(e2p [M * 16], p2t, tile_expert, tile_limit, num_tiles [1], max_tiles)``."""
    m = ids.shape[0]
    max_tiles = m * TOP_K
    loc = ids.long() - offset
    own = (loc >= 0) & (loc < local)
    e2p = torch.full((m * TOP_K,), -1, dtype=torch.int32)
    p2t = torch.full((max_tiles * TILE,), -1, dtype=torch.int32)
    tile_expert = torch.zeros(max_tiles, dtype=torch.int32)
    tile_limit = torch.zeros(max_tiles, dtype=torch.int32)
    tiles = 0
    for e in sorted(set(loc[own].tolist())):
        tok, slot = (loc == e).nonzero(as_tuple=True)
        # A row picks an expert at most once; the expert's rows fill neighbouring tiles of 8.
        for j in range(len(tok)):
            e2p[int(tok[j]) * TOP_K + int(slot[j])] = tiles * TILE + j
            p2t[tiles * TILE + j] = int(tok[j])
        for first in range(0, len(tok), TILE):
            tile_expert[tiles] = e
            tile_limit[tiles] = tiles * TILE + min(TILE, len(tok) - first)
            tiles += 1
    return e2p, p2t, tile_expert, tile_limit, torch.tensor([tiles], dtype=torch.int32), max_tiles


def _check_tables(ids, offset, local, e2p, p2t, tile_expert, tile_limit, num_tiles):
    """Every local pick has its own row in a tile of its expert; other picks have none. An expert has a
    tile per 8 of its rows."""
    m = ids.shape[0]
    loc = ids.cpu().long() - offset
    own = (loc >= 0) & (loc < local)
    e2p, p2t, tile_expert, tile_limit = (t.cpu() for t in (e2p, p2t, tile_expert, tile_limit))
    tiles = int(num_tiles.cpu()[0])
    counts = collections.Counter(loc[own].tolist())
    assert tiles == sum(-(-rows // TILE) for rows in counts.values())
    assert tiles <= tile_expert.shape[0]
    seen = set()
    for t in range(m):
        for k in range(TOP_K):
            row = int(e2p[t * TOP_K + k])
            if not own[t, k]:
                assert row == -1, (t, k, row)
                continue
            tile = row // TILE
            assert 0 <= tile < tiles and int(tile_expert[tile]) == int(loc[t, k]), (t, k, row)
            assert row < int(tile_limit[tile]) and int(p2t[row]) == t and row not in seen, (t, k)
            seen.add(row)
    held = collections.Counter()
    for tile in range(tiles):
        rows = int(tile_limit[tile]) - tile * TILE
        assert 1 <= rows <= TILE, tile
        held[int(tile_expert[tile])] += rows
    assert held == counts


# ------------------------------------------------------------------ tests
# (number of experts, local offset, local experts): the two TP4 x EP2 ranks of Kimi K3.1 (896
# experts), a rank of EP8 (112 local experts), the most local experts the narrow tables take, a
# TP8 x EP1 rank (all 896 experts: the wide tables) and the most those take, and a rank that owns
# every one of a few experts (several rows per tile, up to full tiles; with 16 experts every row
# picks each of them).
@pytest.mark.parametrize(
    "num_experts, offset, local",
    [
        (896, 0, 448),
        (896, 448, 448),
        (896, 112, 112),
        (896, 0, 512),
        (896, 0, 896),
        (1024, 0, 1024),
        (24, 0, 24),
        (16, 0, 16),
    ],
)
@pytest.mark.parametrize("m", [1, 2, 3, 5, 6, 8, 9, 12, 16, 17, 24, 32, 33, 48, 64])
def test_route_tables_match_the_ids(m, num_experts, offset, local):
    _, route = _modules()
    # More than 8 rows: the variants for more rows (a call says how many rows its calls take at most).
    max_rows = route.MAX_ROWS if m <= route.MAX_ROWS else route.VARIANT_ROWS[-1]
    variant = route.variant_rows(m, max_rows)
    assert variant == (8 if m <= 8 else 16 if m <= 16 else 32 if m <= 32 else 64)
    for seed in range(3):
        ids = _ids(m, num_experts, 100 * m + seed).cuda()
        tables = route.route_tables(ids, offset, local, max_rows)
        torch.cuda.synchronize()
        assert tables[2].shape[0] == route.max_tiles(m, local)
        assert tables[1].shape[0] == route.max_tiles(m, local) * TILE
        _check_tables(ids, offset, local, *tables)


@pytest.mark.parametrize("local", [16, 112, 127, 128, 448, 512, 896, 1024])
def test_buffer_tiles_hold_the_tables_of_every_call(local):
    _, route = _modules()
    assert route.buffer_tiles(route.MAX_ROWS, local) == route.MAX_ROWS * TOP_K
    for limit in range(1, route.VARIANT_ROWS[-1] + 1):
        # Also where the tables of an 8-row call are the widest (fewer than 128 local experts).
        calls = [route.max_tiles(rows, local) for rows in range(1, limit + 1)]
        assert route.buffer_tiles(limit, local) == max(calls), limit


def test_route_tables_reject_unsupported_calls():
    _, route = _modules()
    ids = _ids(4, 896, 0).cuda()
    with pytest.raises(ValueError):
        route.route_tables(_ids(9, 896, 0).cuda(), 0, 448)  # more than 8 rows
    with pytest.raises(ValueError):
        route.route_tables(_ids(17, 896, 0).cuda(), 0, 448, 16)  # more rows than the call's limit
    with pytest.raises(ValueError):
        route.route_tables(_ids(65, 896, 0).cuda(), 0, 448, 65)  # more than the widest variant
    with pytest.raises(ValueError):
        route.route_tables(ids.long(), 0, 448)  # not int32
    with pytest.raises(ValueError):
        route.route_tables(ids, 0, 1025)  # more local experts than the widest tables hold


# (rows, number of experts, local offset, local experts, most rows of the calls, local intermediate
# size). 32 local experts of 64: one tile per expert up to 24 rows, mostly two at 48 rows.
_EXPERT_CASES = [
    (m, 64, offset, 32, 8 if m <= 8 else 64, INTER)
    for m in (1, 6, 8, 12, 24, 48)
    for offset in (0, 32)
]
# Every row picks each of 16 local experts: 2, 3 and 4 tiles per expert.
_EXPERT_CASES += [(m, 16, 0, 16, 32, INTER) for m in (9, 24, 32)]
# 112 local experts (MoE EP 8) where calls take up to 9 or 14 rows: the tables of an 8-row call are
# the widest.
_EXPERT_CASES += [(8, 896, 112, 112, 9, INTER), (8, 896, 112, 112, 14, INTER)]
_EXPERT_CASES += [(14, 896, 112, 112, 14, INTER)]
# MoE TP 8 x EP 1: a rank holds an eighth of every expert (FC2 units of 3 pipeline stages).
_EXPERT_CASES += [(6, 896, 0, 896, 8, INTER // 2), (24, 896, 0, 896, 32, INTER // 2)]


@torch.inference_mode()
@pytest.mark.parametrize("m, num_experts, offset, local, limit, inter", _EXPERT_CASES)
def test_experts_match_plain_torch(m, num_experts, offset, local, limit, inter):
    gemm, route = _modules()
    from tensorrt_llm._torch.moe.kernels.blackwell import k31_w4a8_moe_fc12 as fc12

    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(77 + offset)

    def packed(*shape):
        return torch.randint(0, 256, shape, generator=g, device=dev, dtype=torch.uint8)

    def scales(*shape):
        return torch.randint(118, 124, shape, generator=g, device=dev, dtype=torch.uint8)

    w1, w1_sf = packed(local, 2 * inter, LATENT // 2), scales(local, 2 * inter, LATENT // 32)
    w2, w2_sf = packed(local, LATENT, inter // 2), scales(local, LATENT, inter // 32)
    ids = _ids(m, num_experts, 7 * m + offset).cuda()
    x = torch.randn(m, LATENT, generator=torch.Generator().manual_seed(m)) * 2
    xq, xsf = _mxfp8_quant(x.cuda())

    def experts(
        e2p, p2t, tile_expert, tile_limit, num_tiles, max_tiles, early, buffer_tiles, comp=None
    ):
        """``early``: FC1 releases FC2 early and FC2 loads its weights before its wait, as the model
        launches them (the same bits as the plain launches). ``comp``: FC1 and FC2 in one launch
        that deals its FC2 units with this ``comp``. The buffers hold ``buffer_tiles`` tiles."""
        max_rows = buffer_tiles * TILE
        h = torch.empty(max_rows, inter, dtype=torch.float8_e4m3fn, device=dev)
        h_sf = torch.empty(max_rows, inter // 32, dtype=torch.uint8, device=dev)
        workspace = torch.zeros(
            gemm.workspace_bytes(buffer_tiles, inter, LATENT, TILE), dtype=torch.uint8, device=dev
        )
        y = torch.zeros(max_rows, LATENT, dtype=torch.bfloat16, device=dev)
        tables = (tile_expert, tile_limit, p2t, num_tiles, workspace)
        common = dict(n_tile=TILE, max_tiles=max_tiles, gate_cap=GATE_CAP, linear_cap=LINEAR_CAP)
        if comp is not None:
            fc12.run_w4a8_moe_fc12(
                w1, w1_sf, w2, w2_sf, xq, xsf, h, h_sf, y, *tables, comp=comp, **common
            )
            # The launch counts in the workspace and leaves it zero for the next one.
            assert not bool(workspace.any())
        else:
            gemm.run_w4a8_moe(
                w1, w1_sf, None, None, xq, xsf, h, h_sf, None, *tables, early_release=early, **common
            )  # fmt: skip
            gemm.run_w4a8_moe(
                None, None, w2, w2_sf, None, None, h, h_sf, y, *tables, early_weights=early, **common
            )  # fmt: skip
        torch.cuda.synchronize()
        # The rows by pick: [M, 16, LATENT] (the rows of other ranks' picks are not compared).
        return y[e2p.view(m, TOP_K).clamp(min=0).long()]

    kernel_tables = route.route_tables(ids, offset, local, limit)
    torch.cuda.synchronize()
    _check_tables(ids, offset, local, *kernel_tables)
    # As the model does: buffers for the tables of any call of up to ``limit`` rows.
    got = experts(*kernel_tables, kernel_tables[2].shape[0], True, route.buffer_tiles(limit, local))
    runner_tables = _runner_order_tables(ids.cpu(), offset, local)
    got_runner_order = experts(
        *(t.cuda() for t in runner_tables[:5]), runner_tables[5], False, runner_tables[5]
    )

    ref, own = _reference_rows(xq, xsf, ids, offset, local, w1, w1_sf, w2, w2_sf)
    assert bool(own.any())
    # The kernel's SiTU gate uses approximate tanh / sigmoid and FP32 tensor-core accumulation, so a
    # small share of the BF16 outputs differs from the reference by a few rounding steps.
    scale = float(ref[own].float().abs().mean())
    worst = float((got[own].float() - ref[own].float()).abs().max())
    equal = float((got[own] == ref[own]).float().mean())
    assert worst <= 0.25 * scale, (worst, scale)
    assert equal >= 0.97, equal
    # Neither where a pick's row lives nor the launch options change its value.
    assert torch.equal(got[own].view(torch.int16), got_runner_order[own].view(torch.int16))
    # Nor do one launch for FC1 and FC2 and the way it deals its FC2 units: its own deal for this
    # intermediate size, the deal of the other size, and plain round-robin.
    assert (fc12.default_comp(INTER), fc12.default_comp(INTER // 2)) == (4, 9)
    # FC2 units of the full local size keep the read of their expert one unit ahead; shorter units
    # read it two units ahead.
    ahead = [fc12.W4A8MoeFc12Kernel(TILE, size).fc2_two_ahead for size in (INTER, INTER // 2)]
    assert ahead == [False, True]
    # A launch that does not publish has no tail to release early: the option stays off.
    early = fc12.W4A8MoeFc12Kernel(TILE, INTER, release_before_publish=True)
    assert not early.release_before_publish
    buffer_tiles = route.buffer_tiles(limit, local)
    for comp in sorted({fc12.default_comp(inter), fc12.default_comp(INTER), 0}, reverse=True):
        one = experts(*kernel_tables, kernel_tables[2].shape[0], True, buffer_tiles, comp)
        assert torch.equal(got[own].view(torch.int16), one[own].view(torch.int16)), comp
