# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``dep_mk_attn``: the DEP attention region's decode (``mk/attn/attn_mk.py``,
``mk/attn/mr_split_kv_dep.py``, ``mk_attn.py``, the grouped call's ``mk_window`` branch).

Host part (no device): the lever is a region lever, served by ``mk_attn`` through
``mk/registry.py``; the installer takes the registry contract and refuses (a lever it does not
build, no ``dep_full_attention_mr``, layers off the grouped path, off sm_107) before it marks a
layer; the region call drops only the TEP decline's compile check.

Device part (sm107 with the built package; skipped elsewhere): the region call is bitwise the
grouped call (``GroupedMultiRequestCall`` without the lever: query permute copy, TEP split + Triton
combine, output permute copy) on the output and on every partial slot, at 2..32 sequences and
1, 3, 8 rows per request, with NaN bytes past each request's last key and in unreferenced pages;
a captured graph replays to the eager bits at other lengths; the grouped call whose step has a
``mk_window`` launches it, eager and under a CUDA-graph capture with no TEP split build
compiled. Every split build is tested with both merges:
the Triton combine and the fused last-arriver merge (whose counters are zero after each call).
"""

from __future__ import annotations

import importlib
import os
from pathlib import Path

import pytest
import torch

_ROOT = Path(__file__).resolve().parents[7]
_PKG = (
    "tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open."
    "muse_spark_open_816b_a42b_nvfp4__sm_107__dep"
)
G, H, D, PAGE = 16, 128, 64, 32
WINDOW = 2048

_ON_SM107 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 7)
device = pytest.mark.skipif(not _ON_SM107, reason="needs an sm_107 device and the built package")


def _dispatch():
    return importlib.import_module(f"{_PKG}.dispatch")


# ---- host --------------------------------------------------------------------------------------


def _mk_attn():
    try:
        return importlib.import_module(f"{_PKG}.mk_attn")
    except ImportError as e:  # pragma: no cover - the package needs its runtime
        pytest.skip(f"the DEP package does not import here: {e}")


def test_the_lever_is_a_region_lever():
    """``dep_mk_attn`` is the attention region's one lever (``mk/registry.py`` resolves
    ``mk_attn``): one ``FastPath``, the megakernel text, not ``BITWISE_PATHS``."""
    try:
        dispatch = _dispatch()
        registry = importlib.import_module(f"{_PKG}.mk.registry")
    except ImportError as e:  # pragma: no cover
        pytest.skip(f"the DEP package does not import here: {e}")
    names = [path.name for path in dispatch.FAST_PATHS]
    assert [name for name in names if dispatch.mk_region(name) == "attn"] == ["dep_mk_attn"]
    assert dispatch.KNOB_ONLY["dep_mk_attn"].startswith("megakernel region")
    assert "dep_mk_attn" not in dispatch.BITWISE_PATHS
    assert dispatch.DEPENDS_ON["dep_mk_attn"] == ()
    assert registry.region_module("attn") is _mk_attn()


class _Plan:
    def __init__(self, *paths):
        self.paths = frozenset(paths)
        self.rank0 = False

    def enabled(self, name):
        return name in self.paths


def test_the_installer_takes_the_registry_contract_and_refuses_before_marking():
    import types

    mk_attn = _mk_attn()
    attn = types.SimpleNamespace(layer_idx=3, is_sliding=False)
    model = types.SimpleNamespace(layers=[types.SimpleNamespace(self_attn=attn)])
    with pytest.raises(ValueError, match="not built"):
        mk_attn.install("dep_mk_attn_swa", model, _Plan("dep_mk_attn_swa"), None, None)
    with pytest.raises(ValueError, match="builds on dep_full_attention_mr, which is off"):
        mk_attn.install("dep_mk_attn", model, _Plan("dep_mk_attn"), None, None)
    plan = _Plan("dep_full_attention_mr", "dep_mk_attn")
    with pytest.raises(ValueError, match="does not serve layers"):
        mk_attn.install("dep_mk_attn", model, plan, None, None)
    assert vars(attn) == {"layer_idx": 3, "is_sliding": False}
    # post_load: nothing marked, nothing compiled; once.
    shell = types.SimpleNamespace(llm=types.SimpleNamespace(model=model))
    assert mk_attn.post_load("dep_mk_attn", shell, plan) == 0
    assert mk_attn.post_load("dep_mk_attn", shell, plan) is None
    assert mk_attn.post_load("dep_mk_attn_swa", shell, plan) is None


def test_the_knob_off_step_launches_the_grouped_tep_call():
    attention = _mk_attn()._attention
    assert attention.GroupedStep().mk_window is None


def test_the_only_capture_reason_the_region_call_drops_is_the_tep_compile_check():
    """The TEP decline's compile check is its last statement, after every host check, and
    returns exactly ``TEP_UNCOMPILED``; the region call drops that reason only."""
    mk_attn = _mk_attn()
    tep_mr = mk_attn._attention.tep("kernels.multi_request_split_kv.attention")
    source = Path(tep_mr.__file__).read_text()
    body = source[source.index("    def decline(") : source.index("    def launch(")]
    assert body.count(f'return "{mk_attn.TEP_UNCOMPILED}"') == 1
    assert body.rindex("for failed, reason in checks:") < body.index(mk_attn.TEP_UNCOMPILED)
    assert body.rstrip().endswith("return None")


# ---- device ------------------------------------------------------------------------------------


def _inputs(n, rows, seed, long_tail=False):
    """Seeded lengths (rows .. 24k, a few at exact page multiples, one long with ``long_tail``),
    a random page permutation over a pool with spare pages, E4M3 pool and query, and NaN bytes
    in every unreferenced page and past each request's last key."""
    gen = torch.Generator().manual_seed(seed)
    lengths = [int(x) for x in torch.randint(rows, 24_000, (n,), generator=gen)]
    lengths[0] = max(rows, 32 * (lengths[0] // 32))
    if long_tail:
        lengths[-1] = 300_001
    pages_of = [-(-x // PAGE) for x in lengths]
    total = 2 * sum(pages_of) + 9
    perm = torch.randperm(total, generator=gen).to(torch.int32)
    width = max(pages_of) + 3
    tables = torch.full((n, 2, width), total - 1, dtype=torch.int32)
    used = 0
    for b, c in enumerate(pages_of):
        for kv in range(2):
            tables[b, kv, :c] = perm[used : used + c]
            used += c
    dgen = torch.Generator(device="cuda").manual_seed(seed + 1)
    pool = (torch.randn(total, G, PAGE, D, device="cuda", generator=dgen) * 2).to(
        torch.float8_e4m3fn
    )
    nan = torch.tensor(0x7F, dtype=torch.uint8, device="cuda")
    pool_bytes = pool.view(torch.uint8)
    referenced = torch.zeros(total, dtype=torch.bool)
    referenced[perm[:used].long()] = True
    pool_bytes[~referenced.cuda()] = nan
    for b, length in enumerate(lengths):
        if length % PAGE:
            for kv in range(2):
                pool_bytes[int(tables[b, kv, pages_of[b] - 1]), :, length % PAGE :] = nan
    q = (torch.randn(n * rows, H, D, device="cuda", generator=dgen) * 4).to(torch.float8_e4m3fn)
    seq_lens = torch.tensor(lengths, dtype=torch.int32, device="cuda")
    scales = (torch.tensor([0.125], device="cuda"), torch.tensor([0.875], device="cuda"))
    return pool, tables.cuda(), seq_lens, q, scales


def _grouped(attention, q, pool, tables, seq_lens, scales, out, rows, workspace=None, window=0):
    mr = attention.tep("ops.attention.multi_request_split_kv")
    n = seq_lens.numel()
    gq = attention.group_query(q, n, rows)
    go = torch.empty(gq.shape[0], 32 * D, dtype=torch.bfloat16, device="cuda")
    mr.multi_request_split_kv(gq.view(gq.shape[0], -1), attention.group_pool(pool),
                              attention.group_block_tables(tables, n),
                              attention.group_seq_lens(seq_lens), scales[0], scales[1], go,
                              window=window, enable_pdl=True, workspace=workspace)  # fmt: skip
    attention.ungroup_output(go, out, n, rows)
    return out


#: The region split's builds under test (``attn_mk.decode`` options): the defaults (full layers:
#: P in its own TMEM columns on a 24-page ring; window layers: TMEM P in S's columns), TMEM P in
#: S's columns / shared-memory P / TMEM P in its own columns (both with QK(t + 2) early), the
#: Triton combine / the fused last-arriver merge, pages loaded before the dependency wait, one
#: shared ring / separate K (24 pages) and V (12 pages) rings.
BUILDS = {
    "default": dict(),
    "tsep": dict(p_tsep=True),
    "tsep_fused": dict(p_tsep=True, fuse_merge=True),
    "tsep_rings": dict(p_tsep=True, stages=24, stages_v=12),
    "tsep_st24": dict(p_tsep=True, stages=24),
    "tmem": dict(p_smem=False, p_tsep=False),
    "smem": dict(p_smem=True),
    "tmem_fused": dict(p_smem=False, p_tsep=False, fuse_merge=True),
    "smem_fused": dict(p_smem=True, fuse_merge=True),
    "smem_fused_early": dict(p_smem=True, fuse_merge=True, kv_early=True),
    "smem_rings": dict(p_smem=True, stages=24, stages_v=12),
    "smem_rings_fused_early": dict(
        p_smem=True, fuse_merge=True, kv_early=True, stages=24, stages_v=12
    ),  # fmt: skip
}


@pytest.fixture(scope="module")
def mods():
    if not _ON_SM107:
        pytest.skip("needs an sm_107 device")
    attention = importlib.import_module(f"{_PKG}.attention")
    attn_mk = importlib.import_module(f"{_PKG}.mk.attn.attn_mk")
    dev = torch.cuda.current_device()
    attention.precompile_full_attention_mr(dev, (True,))
    mr = attention.tep("ops.attention.multi_request_split_kv")
    for requests in (64, 128):
        mr.precompile(dev, True, 4, WINDOW, q_fp8=True, device_scale=True, requests=requests)
    for build in BUILDS.values():
        for window in (0, WINDOW):
            attn_mk.precompile(dev, True, window=window, **build)
    return attention, attn_mk


@device
@pytest.mark.parametrize("window", [0, WINDOW])
@pytest.mark.parametrize("build", sorted(BUILDS))
@pytest.mark.parametrize(
    "n,rows",
    [(2, 8), (3, 8), (7, 8), (16, 8), (17, 8), (24, 8), (26, 8), (27, 8), (30, 8), (32, 8),
     (5, 1), (26, 1), (9, 3), (29, 3)],
)  # fmt: skip
def test_device_the_region_call_is_bitwise_the_grouped_call(mods, n, rows, build, window):
    """Every build of ``BUILDS``, full and sliding-window, against the grouped call of the same
    window. The long requests at 2, 17 and 27 sequences take more than 16 partial slots each
    (the fused merge's multi-chunk paths)."""
    attention, attn_mk = mods
    pool, tables, seq_lens, q, scales = _inputs(n, rows, 100 * n + rows,
                                                long_tail=n in (2, 17, 27))  # fmt: skip
    ws_ref = attention.tep("ops.attention.multi_request_split_kv").workspace_for(
        q.device, 4, requests=4 * n
    )
    ws = attn_mk.workspace_for(q.device, 4 * n)
    for t in (*ws_ref, *ws):
        t.fill_(float("nan"))
    ref = torch.empty(n * rows, H * D, dtype=torch.bfloat16, device="cuda")
    out = torch.full_like(ref, float("nan"))
    _grouped(attention, q, pool, tables, seq_lens, scales, ref, rows, ws_ref, window)
    attn_mk.decode(q, pool, tables, seq_lens, scales[0], scales[1], out, rows, window, True, ws,
                   **BUILDS[build])  # fmt: skip
    torch.cuda.synchronize()
    assert torch.equal(out.view(torch.int16), ref.view(torch.int16))
    assert not attn_mk.counters(q.device.index).any()
    assert torch.equal(ws[0].view(torch.int16), ws_ref[0].view(torch.int16))
    assert torch.equal(ws[1].view(torch.int32), ws_ref[1].view(torch.int32))


#: Class N sliding-window builds (``direct``): CTA c writes pseudo-request c's rows when the batch
#: fits the grid (no FP16 partial), else the balanced split with the one-pass fused merge.
@device
@pytest.mark.parametrize("build", sorted(BUILDS))
def test_device_a_captured_region_call_replays_to_the_eager_bits_at_other_lengths(mods, build):
    attention, attn_mk = mods
    n, rows = 24, 8
    pool, tables, seq_lens, q, scales = _inputs(n, rows, 7)
    out = torch.empty(n * rows, H * D, dtype=torch.bfloat16, device="cuda")

    def call():
        attn_mk.decode(q, pool, tables, seq_lens, scales[0], scales[1], out, rows, 0, True,
                       **BUILDS[build])  # fmt: skip

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        call()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            call()
    torch.cuda.current_stream().wait_stream(side)
    for shrink in (0, 1, 33, 700):
        seq_lens.sub_(shrink)
        graph.replay()
        torch.cuda.synchronize()
        replayed = out.clone()
        ref = torch.empty_like(out)
        _grouped(attention, q, pool, tables, seq_lens, scales, ref, rows)
        torch.cuda.synchronize()
        assert torch.equal(replayed.view(torch.int16), ref.view(torch.int16)), shrink


def _decode_kwargs(attention, q, pool, tables, seq_lens, scales, out, rows, window):
    """The keyword arguments of flashinfer's trtllm-gen decode call as ``run_generation`` makes
    them for one layer (``window_left`` 2047 on a sliding-window layer)."""
    kwargs = {
        name: None
        for name in attention.tep("kernels.multi_request_split_kv.attention").DECODE_KWARGS
    }
    kwargs.update(query=q, kv_cache=(pool, pool), block_tables=tables, seq_lens=seq_lens,
                  max_seq_len=int(seq_lens.max()), q_len_per_req=rows, out=out,
                  bmm1_scale=scales[0], bmm2_scale=scales[1],
                  window_left=window - 1 if window else -1, kv_layout="HND",
                  backend="trtllm-gen", enable_pdl=True, uses_shared_paged_kv_idx=False)  # fmt: skip
    return kwargs


@device
def test_device_the_grouped_call_with_mk_launches_the_region_kernels(mods):
    attention, attn_mk = mods
    n, rows = 12, 8
    pool, tables, seq_lens, q, scales = _inputs(n, rows, 11)
    out = torch.empty(n * rows, H * D, dtype=torch.bfloat16, device="cuda")
    kwargs = _decode_kwargs(attention, q, pool, tables, seq_lens, scales, out, rows, 0)
    step = attention.GroupedStep()
    step.mk_window = 0
    call = attention.GroupedMultiRequestCall(step=step)
    assert call.decline(kwargs) is None
    call.launch(kwargs)
    assert call.launched
    ref = _grouped(attention, q, pool, tables, seq_lens, scales, torch.empty_like(out), rows)
    torch.cuda.synchronize()
    assert torch.equal(out.view(torch.int16), ref.view(torch.int16))
    # The knob-off call is the grouped call as before.
    off = attention.GroupedMultiRequestCall(step=attention.GroupedStep())
    out2 = torch.empty_like(out)
    assert off.decline(dict(kwargs, out=out2)) is None
    off.launch(dict(kwargs, out=out2))
    torch.cuda.synchronize()
    assert torch.equal(out2.view(torch.int16), ref.view(torch.int16))


@device
def test_device_the_installer_marks_the_grouped_layers_step_through_the_registry(mods):
    """``registry.install`` -> ``mk_attn.install`` on full-attention layers that
    ``dep_full_attention_mr`` re-classed: their shared step takes window 0, the
    sliding-window layers stay off the grouped path."""
    import types

    attention, _ = mods
    registry = importlib.import_module(f"{_PKG}.mk.registry")

    class _Attention:
        def __init__(self, layer_idx, is_sliding):
            self.layer_idx, self.is_sliding = layer_idx, is_sliding

    attns = [_Attention(i, i % 2 == 1) for i in range(4)]
    model = types.SimpleNamespace(layers=[types.SimpleNamespace(self_attn=a) for a in attns])
    step, _ = attention.adopt_full_attention_mr([a for a in attns if not a.is_sliding])
    assert step.mk_window is None
    plan = _Plan("dep_full_attention_mr", "dep_mk_attn")
    assert registry.install("dep_mk_attn", model, plan, None, None) == 2
    assert step.mk_window == 0
    assert all(
        not isinstance(a, attention.GroupedMultiRequestAttention) for a in attns if a.is_sliding
    )
    assert _mk_attn()._layers_of(model) == [attns[0], attns[2]]


@device
@pytest.mark.parametrize("window", [0, WINDOW])
@pytest.mark.parametrize("n,rows", [(26, 8), (12, 8), (32, 8), (5, 1)])
def test_device_the_grouped_call_with_mk_is_captured_without_the_tep_builds(
    mods, monkeypatch, n, rows, window
):
    """Deployment mode: the decode graphs are captured with no TEP split build compiled for the
    call's window (no installer compiles the window-2048 one), so the call must take the
    capture on the region build alone, record the region kernels, and replay to the grouped
    call's bits; without the region build it declines."""
    attention, attn_mk = mods
    mr = attention.tep("ops.attention.multi_request_split_kv")
    monkeypatch.setattr(mr, "_compiled_keys", set())
    pool, tables, seq_lens, q, scales = _inputs(n, rows, 31 * n + rows + window)
    out = torch.full((n * rows, H * D), float("nan"), dtype=torch.bfloat16, device="cuda")
    kwargs = _decode_kwargs(attention, q, pool, tables, seq_lens, scales, out, rows, window)
    step = attention.GroupedStep()
    step.mk_window = window
    reasons = []

    def call():
        grouped = attention.GroupedMultiRequestCall(step=step)
        reasons.append(grouped.decline(kwargs))
        if reasons[-1] is None:
            grouped.launch(kwargs)

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        call()  # the eager warm-up step
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            call()
    torch.cuda.current_stream().wait_stream(side)
    assert reasons == [None, None]
    assert not mr._compiled_keys  # the capture saw no TEP split build
    out.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    ref = _grouped(attention, q, pool, tables, seq_lens, scales, torch.empty_like(out), rows,
                   window=window)  # fmt: skip
    torch.cuda.synchronize()
    assert torch.equal(out.view(torch.int16), ref.view(torch.int16))
    # Control: with the TEP compile check kept, the same capture declines
    # on the TEP reason. (The eager reference above compiled and registered its TEP build.)
    mk_attn = _mk_attn()
    monkeypatch.setattr(mr, "_compiled_keys", set())
    monkeypatch.setattr(mk_attn, "TEP_UNCOMPILED", "a reason the TEP decline never returns")
    with torch.cuda.stream(side):
        kept = torch.cuda.CUDAGraph()
        with torch.cuda.graph(kept):
            reason = attention.GroupedMultiRequestCall(step=step).decline(kwargs)
            torch.zeros(1, device="cuda")
    torch.cuda.current_stream().wait_stream(side)
    assert reason == "head groups: multi_request_split_kv was not compiled before this capture"
    monkeypatch.undo()
    # Without the region build the capture declines (the graph would record the built-in FMHA).
    monkeypatch.setattr(mr, "_compiled_keys", set())
    monkeypatch.setattr(attn_mk, "_compiled_keys", set())
    with torch.cuda.stream(side):
        empty = torch.cuda.CUDAGraph()
        with torch.cuda.graph(empty):
            reason = attention.GroupedMultiRequestCall(step=step).decline(kwargs)
            torch.zeros(1, device="cuda")
    torch.cuda.current_stream().wait_stream(side)
    assert reason == "dep_mk_attn: the dep_mk_attn build was not compiled before this capture"


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-v", *os.sys.argv[1:]]))
