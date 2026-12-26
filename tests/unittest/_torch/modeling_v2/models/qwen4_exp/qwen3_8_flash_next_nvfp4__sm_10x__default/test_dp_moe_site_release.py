# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MoE site's early release (`DP_MOE_SITE_RELEASE_ENV`, opt-in): the build (off by default,
every decline, the kernels it compiles), both site forms taking it on the switch alone, and on
SM103 the values: switch on against off bitwise at every row count the site-B fold serves (and
the unfolded site's), eagerly and replayed from a CUDA graph whose up kernel releases a PDL
router on its stream and a cuBLAS GEMM forked to a side stream, on fresh inputs at every replay
(a dependent that read `mixed` before its own wait would see the previous replay's)."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen3_8_flash_next_nvfp4__sm_10x__default import (  # noqa: E501
    modeling as M,
)


def _core(siteb_up=None, tiles=True, **over):
    core = SimpleNamespace(
        hc_count=4,
        hidden=2560,
        hc_lowrank=320,
        hc_tiles=tiles,
        dp_rank=0,
        dp_size=8,
        _siteb=None
        if siteb_up is None
        else SimpleNamespace(up=dict(siteb_up), gemm={r: None for r in siteb_up}),
    )
    for k, v in over.items():
        setattr(core, k, v)
    return core


def _arm(monkeypatch, value="1", rank=True, pdl=True, comm="lamport_step", fail=False):
    if value is None:
        monkeypatch.delenv(M.DP_MOE_SITE_RELEASE_ENV, raising=False)
    else:
        monkeypatch.setenv(M.DP_MOE_SITE_RELEASE_ENV, value)
    monkeypatch.setenv(M.DP_MOE_COMM_ENV, comm)
    monkeypatch.setattr(M, "_dp_decode_rank", lambda core, device: rank)
    monkeypatch.setattr(M, "_DECODE_PROJ_PDL", pdl)
    compiled = []

    def precompile(c, h, r, device, variants, ss=False):
        if fail:
            raise RuntimeError("no compile")
        compiled.append((list(variants), ss))

    monkeypatch.setattr(M, "hc_up_precompile", precompile)
    warned = []
    monkeypatch.setattr(M.logger, "warning", warned.append)
    return compiled, warned


@pytest.mark.cpu_only
def test_default_on_and_opt_out(monkeypatch):
    compiled, warned = _arm(monkeypatch, None)
    assert M._moe_site_release_build(_core(), torch.device("cpu")) is True
    assert compiled and not warned
    compiled, warned = _arm(monkeypatch, "0")
    assert M._moe_site_release_build(_core(), torch.device("cpu")) is False
    compiled, warned = _arm(monkeypatch, "0")
    assert M._moe_site_release_build(_core(), torch.device("cpu")) is False
    assert not compiled and not warned


@pytest.mark.cpu_only
def test_rejects_another_spelling(monkeypatch):
    _arm(monkeypatch, "early")
    with pytest.raises(ValueError, match=M.DP_MOE_SITE_RELEASE_ENV):
        M._moe_site_release_build(_core(), torch.device("cpu"))


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "kw, why",
    [
        (dict(rank=False), "attention-DP rank"),
        (dict(pdl=False), "TRTLLM_ENABLE_PDL=0"),
        (dict(comm="nccl"), "Lamport transport"),
    ],
)
def test_declines_where_it_cannot_take_effect(monkeypatch, kw, why):
    compiled, warned = _arm(monkeypatch, **kw)
    assert M._moe_site_release_build(_core(), torch.device("cpu")) is False
    assert not compiled
    assert len(warned) == 1 and M.DP_MOE_SITE_RELEASE_ENV in warned[0] and why in warned[0]


@pytest.mark.cpu_only
def test_declines_a_kernel_that_does_not_compile(monkeypatch):
    _, warned = _arm(monkeypatch, fail=True)
    assert M._moe_site_release_build(_core(), torch.device("cpu")) is False
    assert len(warned) == 1 and "did not compile" in warned[0]


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "core, want",
    [
        (_core(), [([(True, 128), (True, 64)], False)]),
        (_core(tiles=False), [([(True, 128)], False)]),
        # With the fold: its deferred-rstd form at each tile it uses.
        (
            _core({20: 64, 80: 64, 144: 128}),
            [([(True, 128), (True, 64)], False), ([(True, 64), (True, 128)], True)],
        ),
    ],
)
def test_compiles_every_releasing_kernel(monkeypatch, core, want):
    compiled, warned = _arm(monkeypatch)
    assert M._moe_site_release_build(core, torch.device("cpu")) is True
    assert compiled == want and not warned


@pytest.mark.cpu_only
@pytest.mark.parametrize("release", [False, True])
@pytest.mark.parametrize("pack", [False, True])
def test_both_sites_take_the_switch_alone(monkeypatch, release, pack):
    """The fold and the unfolded site release on `moe_site_release` and on nothing else (the
    packed gather's presence does not matter)."""
    calls = []
    monkeypatch.setattr(
        M,
        "qwen4_exp_hc_decode_tc_first_ss",
        lambda y, ss, first, rank, c, eps, **kw: ("low", "inj", "r"),
    )
    monkeypatch.setattr(
        M,
        "qwen4_exp_hc_up_gate_mean",
        lambda low, up, y, c, release_early=False, tm=128, rstd=None: calls.append(
            ("fold", release_early, tm)
        )
        or "mixed",
    )
    core = SimpleNamespace(
        _siteb=SimpleNamespace(first={20: {"tm": 64}}, up={20: 64}),
        hc_lowrank=320,
        hc_count=4,
        eps=1e-6,
        dp_size=8,
        moe_site_release=release,
        _dp_pack=object() if pack else None,
    )
    L = SimpleNamespace(mhc_first="first", mhc_up="up", mhc_norm="norm")
    target = SimpleNamespace(
        core=core,
        _hc_site=lambda *a, release=False, **k: calls.append(("site", release)) or ("h", "m", "i"),
    )
    folded = M._SiteBFolded(torch.zeros(20, 16), "y", "ss")
    M.DecodeTarget._hc_moe_site(target, None, folded, None, L)
    assert M.DecodeTarget._hc_moe_site(target, "hc", "out", "inj", L) == ("h", "m", "i", None)
    assert calls == [("fold", release, 64), ("site", release)]


# --------------------------------------------------------------------------- GPU (SM103) ---

_SM103 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 3)
gpu = pytest.mark.skipif(not _SM103, reason="SM103: the site's kernels")

STREAM, RANK, HIDDEN, EXPERTS, SH_GUG = 10240, 320, 2560, 512, 1025


def _weights(seed):
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(seed)
    first = torch.zeros(384, STREAM, device=dev)
    first[: RANK + 4] = torch.randn(RANK + 4, STREAM, generator=g, device=dev) * 0.03
    router = (torch.randn(EXPERTS, HIDDEN, generator=g, device=dev) * 0.02).to(torch.bfloat16)
    sh_gug = (torch.randn(SH_GUG, HIDDEN, generator=g, device=dev) * 0.02).to(torch.bfloat16)
    return SimpleNamespace(
        out=(torch.randn(2560, 6144, generator=g, device=dev) * 6144**-0.5).to(torch.bfloat16).t(),
        mhc_norm=(torch.randn(STREAM, generator=g, device=dev) * 0.5).to(torch.bfloat16),
        mhc_first=first.to(torch.bfloat16).t(),
        mhc_up=(torch.randn(STREAM, RANK, generator=g, device=dev) * 0.068).to(torch.bfloat16).t(),
        router_mid=M.MidWeight(router),
        sh_gug=sh_gug.t(),
    )


def _site_core(release, lowrows=None):
    core = SimpleNamespace(
        hc_tiles=True,
        hc_first_x2=False,
        hc_lowrank=RANK,
        hc_count=4,
        stream=STREAM,
        hidden=HIDDEN,
        eps=1e-6,
        hc_first_cols=352,
        moe_site_release=release,
    )
    if lowrows is not None:
        core.hc_rowsn_lo = lowrows
    return core


def _fold_st(core, rows):
    """`_siteb_build`'s entry for `rows` (None where the build would not serve them), the
    output projections' table extended down to 4 rows as `DP_OUT_PROJ_BF16_ROWSLO_ENV` does."""
    shape = M._out_proj_shape(rows, 4)
    if shape is None or rows % 4 or rows > min(M._SITEB_MAX_ROWS, M._HC_TC_FIRST_MAX_ROWS):
        return None
    form = M._hc_first_form(core, rows, True)
    fplan = M.hc_tc_first_ss_plan(rows, form.get("tm", 128), "rows_on_n" in form, "tm64x2" in form)
    if fplan[2] % 4:
        return None
    return M._SiteB(
        gemm={rows: shape},
        attn_rows=frozenset(),
        first={rows: form},
        up={rows: M._hc_up_tile(core, rows, False)},
        skip=-1,
        plan32=(),
    )


def _inputs(rows, seed):
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(seed)
    x = torch.randn(rows, 6144, generator=g, device=dev).to(torch.bfloat16)
    hc = torch.randn(rows, STREAM, generator=g, device=dev).to(torch.bfloat16)
    inject = (torch.rand(rows, 4, generator=g, device=dev) * 2).to(torch.bfloat16)
    return x, hc, inject


def _fold(core, st, L, x, hc, inject):
    """The fold's three launches from the output projection's input: `(hc, mixed, inject)`."""
    mpad, plan = st.gemm[x.shape[0]]
    w = L.out.t()
    folded = M._SiteBFolded(*M.mid_mm_inject(x, w, plan, hc, inject, L.mhc_norm, mpad=mpad))
    return M._siteb_site(core, folded, L, st)[:3]


def _plain(core, L, x, hc, inject):
    """The unfolded site behind the bf16 output projection: `(hc, mixed, inject)`."""
    hc2, normed = M.qwen4_exp_hc_inject_norm(
        hc, M.cublas_mm(x, L.out), inject, L.mhc_norm, core.eps, core.hc_count
    )
    mixed, inj = M._hc_mixer(
        core, normed, L.mhc_first, L.mhc_up, True, getattr(core, "moe_site_release", False)
    )
    return hc2, mixed, inj


def _equal(a, b):
    return all(torch.equal(u, v) for u, v in zip(a, b))


_FOLD_ROWS = list(range(4, M._SITEB_MAX_ROWS + 1, 4))


@gpu
@pytest.mark.parametrize("lowrows", [None, 8])
@pytest.mark.parametrize("rows", _FOLD_ROWS)
def test_fold_is_bitwise_with_the_release(rows, lowrows):
    """Every row count the fold can serve (with and without the low-rows floor's first form):
    the releasing site gives the switch-off site's residual, `mixed` and injection bit for bit."""
    off, on = _site_core(False, lowrows), _site_core(True, lowrows)
    st = _fold_st(off, rows)
    if st is None:
        pytest.skip(f"the fold does not serve {rows} rows")
    L = _weights(rows)
    args = _inputs(rows, 100 + rows)
    ref = _fold(off, st, L, *args)
    got = _fold(on, st, L, *args)
    again = _fold(on, st, L, *args)
    torch.cuda.synchronize()
    assert _equal(ref, got) and _equal(got, again)


@gpu
@pytest.mark.parametrize("rows", [4, 8, 16, 20, 32, 64, 68, 96, 112, 128, 144, 192, 256])
def test_unfolded_site_is_bitwise_with_the_release(rows):
    """The unfolded attention-DP MoE site (the releasing tile `_hc_up_tile` gives it), on the
    default first-projection forms."""
    L = _weights(rows)
    args = _inputs(rows, 300 + rows)
    ref = _plain(_site_core(False), L, *args)
    got = _plain(_site_core(True), L, *args)
    torch.cuda.synchronize()
    assert _equal(ref, got)


def _dependents(core, L, site, args, main, side):
    """The site, then its PDL dependents as `_moe_block` launches them: the side stream forked
    right behind the site, the owner's router (`mid_rows_mm`) on the main stream, the shared
    expert's first GEMM (cuBLAS) on the side stream, joined."""
    hc, mixed, inj = site(core, L, *args)
    side.wait_stream(main)
    logits = M.mid_rows_mm_op(mixed, L.router_mid)
    with torch.cuda.stream(side):
        gug = M.cublas_mm(mixed, L.sh_gug)
    main.wait_stream(side)
    return hc, mixed, inj, logits, gug


@gpu
@pytest.mark.parametrize("form", ["fold", "plain"])
@pytest.mark.parametrize("rows", [20, 32, 64, 96])
def test_graph_replay_with_pdl_dependents(rows, form):
    """dep8 at 5 / 8 / 16 / 24 requests a rank. A CUDA graph of the releasing site and its two
    dependents, replayed on fresh inputs each time, gives what the switch-off site and the same
    dependents give eagerly on those inputs, bit for bit; replaying one input twice gives the
    same bits (determinism)."""
    off, on = _site_core(False, 8), _site_core(True, 8)
    if form == "fold":
        st = _fold_st(off, rows)
        assert st is not None

        def site(core, L, x, hc, inject):
            return _fold(core, st, L, x, hc, inject)
    else:
        site = _plain
    L = _weights(rows)
    static = [t.clone() for t in _inputs(rows, 500)]
    main = torch.cuda.current_stream()
    side = torch.cuda.Stream()
    M.mid_rows_precompile(L.router_mid, rows, rows)
    # Warm-up (compiles every launch) on a side stream, as a capture needs.
    warm = torch.cuda.Stream()
    warm.wait_stream(main)
    with torch.cuda.stream(warm):
        _dependents(on, L, site, static, warm, side)
    main.wait_stream(warm)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        cap = torch.cuda.current_stream()
        out = _dependents(on, L, site, static, cap, side)
    for k in range(6):
        fresh = _inputs(rows, 600 + 7 * rows + k)
        for t, f in zip(static, fresh):
            t.copy_(f)
        graph.replay()
        torch.cuda.synchronize()
        got = [t.clone() for t in out]
        ref = _dependents(off, L, site, fresh, main, side)
        torch.cuda.synchronize()
        assert _equal(got, ref), f"replay {k}"
        graph.replay()
        torch.cuda.synchronize()
        assert _equal(got, out), f"replay {k} again"
