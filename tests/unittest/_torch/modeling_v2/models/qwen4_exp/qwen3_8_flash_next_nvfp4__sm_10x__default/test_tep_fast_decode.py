# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A tep4 rank's decode forms (`TEP_FAST_DECODE_ENV`).

* **Layout** (`_tep_fast_decode`, CPU): on by default at tep4 only (attention TP4 without
  attention DP, four 128-expert windows); `0` turns it off; set at another layout it warns.
* **Hyper-connection sites** (`DecodeTarget._hc_site` / `_hc_moe_site`, CPU, recorders): with
  `hc_decode_pairs` a decode site of one row takes the GEMV pair, of 2..`_HC_DECODE_ROWS_MAX`
  rows the tcgen05 rows pair (the MoE site with its NVFP4 epilogue), larger ones the
  three-launch site; without it every site keeps the three launches. On GPU, the tep4 trunk
  and MoE sites take the same pair eagerly and captured, and a CUDA graph replayed over refilled
  operands gives the eager call's bits (1, 2, 8 and 16 rows; under `TEP_HC_ROWS32_ENV=tile`,
  the one-launch two-tile pair at 17, 20 and 24 rows).
* **Sparse GQA at the tep4 shard** (GPU): `qsa_sparse_gqa_splitk_cute` over 6 q heads on one
  e4m3 KV head, gated by the trunk's projection row, within the band every sparse GQA entry
  holds against its fp32 reference, eagerly and replayed from a CUDA graph; through the
  dispatch (`_sparse_gqa_decode`) an eager step takes the same form as a captured one and
  computes the replay's bits. The shard's first call, which names the target's reach
  (`max_rows`), compiles every plan up to 16 rows.

The route front at tep4 is covered by `test_route_front.py` and the op's tep4 cells.
"""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention import (
    qsa_sparse_gqa_splitk_cute__decode as splitk_mod,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen3_8_flash_next_nvfp4__sm_10x__default import (  # noqa: E501
    modeling as M,
)

__extra_import_path__ = ["../../.."]
from _validating import assert_within_ulp  # noqa: E402 — needs the path declared above


def _core(world=4, attn_tp=4, dp=1, local=128, one_rank=False):
    return SimpleNamespace(
        one_rank=one_rank,
        dp_size=dp,
        attn_tp_size=attn_tp,
        mapping=SimpleNamespace(world_size=world),
        local_experts=local,
        num_experts=512,
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "value, core, expected",
    [
        (None, _core(), True),  # tep4, the default
        ("0", _core(), False),
        ("1", _core(), True),
        (None, _core(local=512), False),  # tp4: every expert at a quarter of its intermediate
        (None, _core(attn_tp=1, dp=4), False),  # dep4
        (None, _core(world=2, attn_tp=2, local=256), False),  # tep2
        (None, _core(world=1, attn_tp=1, local=512, one_rank=True), False),
    ],
)
def test_layout(monkeypatch, value, core, expected):
    if value is None:
        monkeypatch.delenv(M.TEP_FAST_DECODE_ENV, raising=False)
    else:
        monkeypatch.setenv(M.TEP_FAST_DECODE_ENV, value)
    assert M._tep_fast_decode(core) is expected


@pytest.mark.cpu_only
def test_set_at_another_layout_warns(monkeypatch):
    warned = []
    monkeypatch.setenv(M.TEP_FAST_DECODE_ENV, "1")
    monkeypatch.setattr(M.logger, "warning", warned.append)
    assert not M._tep_fast_decode(_core(attn_tp=1, dp=4))
    assert len(warned) == 1 and M.TEP_FAST_DECODE_ENV in warned[0]


def _sites(monkeypatch, pairs: bool):
    calls = []

    def rec(name, out):
        def f(*args, **kw):
            calls.append(name)
            return out

        return f

    hc = torch.zeros(1)
    monkeypatch.setattr(M, "qwen4_exp_hc_decode_rows_first", rec("rows", (hc, hc, hc, hc)))
    monkeypatch.setattr(M, "qwen4_exp_hc_decode_rows_mix", rec("rows_mix", (hc, "xq", "xsf")))
    monkeypatch.setattr(M, "qwen4_exp_hc_decode_first_cute", rec("gemv", (hc, hc, hc)))
    monkeypatch.setattr(M, "qwen4_exp_hc_decode_mix_cute", rec("gemv_mix", (hc, hc)))
    monkeypatch.setattr(
        M, "qwen4_exp_hc_decode_mix_fp4_cute", rec("gemv_mix_fp4", (hc, hc, "xq", "xsf"))
    )
    monkeypatch.setattr(M, "qwen4_exp_hc_inject_norm", rec("inject_norm", (hc, hc)))
    monkeypatch.setattr(M, "_hc_mixer", rec("mixer", (hc, hc)))
    monkeypatch.setattr(M, "_hc_moe_mixer", rec("moe_mixer", (hc, hc, None)))
    target = M.DecodeTarget.__new__(M.DecodeTarget)
    target.core = SimpleNamespace(
        hc_decode_pairs=pairs, hc_lowrank=24, hc_count=4, eps=1e-6, dp_size=1
    )
    return target, calls


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "pairs, rows, expected",
    [
        (True, 1, ["gemv", "gemv_mix"]),
        (True, 4, ["rows", "rows_mix"]),
        (True, M._HC_DECODE_ROWS_MAX, ["rows", "rows_mix"]),
        (True, M._HC_DECODE_ROWS_MAX + 1, ["inject_norm", "mixer"]),
        (False, 4, ["inject_norm", "mixer"]),
    ],
)
def test_hc_site_forms(monkeypatch, pairs, rows, expected):
    target, calls = _sites(monkeypatch, pairs)
    target._hc_site(torch.zeros(rows, 8), None, None, None, None, None, True)
    assert calls == expected


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "pairs, rows, expected, fp4",
    [
        (True, 1, ["gemv", "gemv_mix_fp4"], ("xq", "xsf")),
        (True, 16, ["rows", "rows_mix"], ("xq", "xsf")),
        (False, 16, ["inject_norm", "moe_mixer"], None),
    ],
)
def test_hc_moe_site_forms(monkeypatch, pairs, rows, expected, fp4):
    """The MoE site returns the runner's NVFP4 activation from the pair's own epilogue."""
    target, calls = _sites(monkeypatch, pairs)
    L = SimpleNamespace(
        mhc_norm=None, mhc_first=None, mhc_up=None, moe_gscale=torch.ones(1), mhc_rows=None
    )
    out = target._hc_moe_site(torch.zeros(rows, 8), None, None, L)
    assert calls == expected and out[3] == fp4


_GPU = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="the CuTe split-K decode kernel serves SM10x",
)

#: The tep4 shard: 6 q heads on one KV head of 256, 32-token pages, 2048 + 4 - 1 selected tokens.
_HQ, _HKV, _D, _TPB, _WIDTH = 6, 1, 256, 32, 2051


def _tep4_call(rows: int, seed: int, device):
    """`rows` verify rows, four a request, deep in each request's sequence: an e4m3 pool, the
    trunk's gate (columns of its fused projection row) and a selection of every visible token
    up to the width, front-packed."""
    gen = torch.Generator(device=device).manual_seed(seed)
    requests = rows // 4
    pages_per_request = 96
    pages = requests * pages_per_request + 7
    shape = (pages, _HKV, _TPB, _D)
    k = (torch.randn(shape, generator=gen, device=device) * 0.5).to(torch.float8_e4m3fn)
    v = (torch.randn(shape, generator=gen, device=device) * 0.5).to(torch.float8_e4m3fn)
    perm = torch.randperm(pages, generator=gen, device=device)[: requests * pages_per_request]
    table = perm.view(requests, pages_per_request).to(torch.int32).contiguous()
    req = torch.arange(rows, device=device).div(4, rounding_mode="floor").to(torch.int32)
    last = 3000 - 37 * torch.arange(requests, device=device)
    pos = (last.repeat_interleave(4) - 3 + torch.arange(rows, device=device) % 4).long()
    col = torch.arange(_WIDTH, device=device)[None, :]
    start = (pos + 1 - _WIDTH).clamp_min(0)[:, None]
    sel = torch.where(col + start <= pos[:, None], col + start, -1).to(torch.int32)
    row_heads = _HQ + 2 * _HKV + _HQ + 3
    row = torch.randn(rows, row_heads * _D, generator=gen, device=device).to(torch.bfloat16)
    q = row[:, : _HQ * _D].view(rows, _HQ, _D)
    gate_lo = (_HQ + 2 * _HKV) * _D
    return dict(
        q=q,
        k_cache=k,
        v_cache=v,
        block_table=table,
        selected_tokens=sel,
        request_indices=req,
        tokens_per_block=_TPB,
        softmax_scale=_D**-0.5,
        output_gate=row[:, gate_lo : gate_lo + _HQ * _D],
    )


@_GPU
@pytest.mark.parametrize("rows", [4, 8, 12, 16])
def test_splitk_serves_the_tep4_shard(rows):
    op = M.qsa_sparse_gqa_splitk_cute
    device = torch.device("cuda")
    args = _tep4_call(rows, 1000 + rows, device)
    core = SimpleNamespace(tep_fast=True)
    assert not op.serves(args["q"], args["k_cache"], args["selected_tokens"])
    assert M._splitk_serves(core, args["q"], args["k_cache"], args["selected_tokens"])
    out = op(**args)
    assert out.shape == (rows, _HQ, _D) and not bool(out.isnan().any())
    assert_within_ulp(out, op.reference(**args), element_ulp=4.0, rms_ulp=2.0)

    # Captured once, the operands refilled in place, replayed: the eager call's bits.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
        captured = op(**args)
    torch.cuda.current_stream().wait_stream(stream)
    fresh = _tep4_call(rows, 2000 + rows, device)
    for name in ("k_cache", "v_cache", "q", "output_gate"):
        args[name].copy_(fresh[name])
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(captured, op(**args))
    assert_within_ulp(captured, op.reference(**args), element_ulp=4.0, rms_ulp=2.0)


@_GPU
@pytest.mark.parametrize("rows", [4, 8, 16])
def test_tep4_eager_step_and_its_replay_take_the_same_form(rows):
    """The tep4 shard's sparse GQA form is picked by the row count alone, as at one rank: an
    eager generation step takes split-K like a captured one. Through `_sparse_gqa_decode`, the
    eager call is split-K's output, and a CUDA graph of the same call replayed over refilled
    operands gives the eager call's bits on them."""
    device = torch.device("cuda")
    args = _tep4_call(rows, 4000 + rows, device)
    core = SimpleNamespace(tep_fast=True, softmax_scale=args["softmax_scale"], compress_ratio=4)
    kv = SimpleNamespace(k=args["k_cache"], v=args["v_cache"], k_scale=None)

    def step():
        return M._sparse_gqa_decode(
            core, kv, args["q"], args["block_table"], args["selected_tokens"],
            args["request_indices"], args["tokens_per_block"], args["output_gate"], 4,
        )  # fmt: skip

    eager = step()
    assert eager is not None
    assert torch.equal(eager, M.qsa_sparse_gqa_splitk_cute(**args))
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
        captured = step()
    torch.cuda.current_stream().wait_stream(stream)
    fresh = _tep4_call(rows, 5000 + rows, device)
    for name in ("k_cache", "v_cache", "q", "output_gate"):
        args[name].copy_(fresh[name])
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(captured, step())


#: The hyper-connection site's operands (`ops/hc`'s tests): hidden 2560, four streams, low rank 320.
_HC_HIDDEN, _HC_C, _HC_RANK = 2560, 4, 320


def _hc_operands(rows: int, seed: int, device):
    g = torch.Generator(device=device).manual_seed(seed)

    def rnd(*shape, scale=1.0):
        return (torch.randn(*shape, generator=g, device=device) * scale).to(torch.bfloat16)

    width = _HC_HIDDEN * _HC_C
    return dict(
        first=rnd(384, width, scale=0.01).t(),
        up=rnd(width, _HC_RANK, scale=0.05).t(),
        norm=rnd(width, scale=0.1),
        hc=rnd(rows, width, scale=0.5),
        block=rnd(rows, _HC_HIDDEN, scale=0.5),
        shared=rnd(rows, _HC_HIDDEN, scale=0.5),
        gate=rnd(rows, 1),
        inject=(torch.rand(rows, _HC_C, generator=g, device=device) * 2).to(torch.bfloat16),
        gscale=torch.tensor([448.0 * 6 / 4.0], device=device),
    )


def _flat(out):
    """A site's outputs as a flat tuple of tensors (the MoE site nests its NVFP4 pair)."""
    flat = []
    for t in out:
        flat.extend(t if isinstance(t, tuple) else (t,))
    return tuple(t.clone() for t in flat if t is not None)


@_GPU
@pytest.mark.parametrize("rows", [1, 2, 8, M._HC_DECODE_ROWS_MAX])
@pytest.mark.parametrize("site", ["trunk", "moe"])
def test_tep4_hc_site_eager_step_and_its_replay_take_the_same_form(monkeypatch, site, rows):
    """A tep4 rank's hyper-connection sites (`hc_decode_pairs`) are picked by the row count
    alone, as at one rank: an eager step runs the same pair as a captured one (the GEMV pair at
    one row, the tcgen05 rows pair up to `_HC_DECODE_ROWS_MAX`), and a CUDA graph of the site
    replayed over refilled operands gives the eager call's bits on them. `trunk`: the site after
    a MoE block (the block output formed from the routed rows, the shared expert and its gate,
    plus the injection); `moe`: the MoE site with the routed experts' NVFP4 input."""
    _hc_site_eager_and_replay(monkeypatch, site, rows, None)


@_GPU
@pytest.mark.parametrize("rows", [17, 20, M._HC_ROWS32_TILE_MAX_ROWS])
@pytest.mark.parametrize("site", ["trunk", "moe"])
def test_tep4_hc_tile_site_eager_step_and_its_replay_take_the_same_form(monkeypatch, site, rows):
    """`TEP_HC_ROWS32_ENV=tile` (`tep_hc_rows32 == "tile"`) at 17.._HC_ROWS32_TILE_MAX_ROWS rows:
    the eager and the captured step both run the rows pair as one launch of two m16 tiles a CTA
    (`groups=1`), and a CUDA graph of the site replayed over refilled operands gives the eager
    call's bits on them, at the trunk site after a MoE block and at the MoE site."""
    _hc_site_eager_and_replay(monkeypatch, site, rows, "tile")


def _hc_site_eager_and_replay(monkeypatch, site, rows, rows32):
    device = torch.device("cuda")
    calls = []
    groups_seen = []
    for name in (
        "qwen4_exp_hc_decode_rows_first",
        "qwen4_exp_hc_decode_rows_mix",
        "qwen4_exp_hc_decode_first_cute",
        "qwen4_exp_hc_decode_mix_cute",
        "qwen4_exp_hc_decode_mix_fp4_cute",
        "qwen4_exp_hc_inject_norm",
    ):

        def rec(*args, _name=name, _fn=getattr(M, name), **kw):
            calls.append(_name)
            if "groups" in kw:
                groups_seen.append(kw["groups"])
            return _fn(*args, **kw)

        monkeypatch.setattr(M, name, rec)
    target = M.DecodeTarget.__new__(M.DecodeTarget)
    target.core = SimpleNamespace(
        hc_decode_pairs=True,
        tep_hc_rows32=rows32,
        hc_lowrank=_HC_RANK,
        hc_count=_HC_C,
        eps=1e-6,
        dp_size=1,
    )
    o = _hc_operands(rows, 6000 + rows, device)
    L = SimpleNamespace(
        mhc_norm=o["norm"], mhc_first=o["first"], mhc_up=o["up"], moe_gscale=o["gscale"]
    )

    def step():
        if site == "moe":
            return target._hc_moe_site(o["hc"], o["block"], o["inject"], L)
        return target._hc_site(
            o["hc"], o["block"], o["inject"], o["norm"], o["first"], o["up"], True,
            moe=(o["gate"], o["shared"], None, None),
        )  # fmt: skip

    pair = "gemv" if rows == 1 else "rows"
    expected = {
        ("gemv", "trunk"): ["qwen4_exp_hc_decode_first_cute", "qwen4_exp_hc_decode_mix_cute"],
        ("gemv", "moe"): ["qwen4_exp_hc_decode_first_cute", "qwen4_exp_hc_decode_mix_fp4_cute"],
        ("rows", "trunk"): ["qwen4_exp_hc_decode_rows_first", "qwen4_exp_hc_decode_rows_mix"],
        ("rows", "moe"): ["qwen4_exp_hc_decode_rows_first", "qwen4_exp_hc_decode_rows_mix"],
    }[pair, site]
    groups = [1] if pair == "rows" else []
    step()
    torch.cuda.synchronize()
    assert calls == expected and groups_seen == groups, "the eager step's form"
    calls.clear()
    groups_seen.clear()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
        captured = step()
    torch.cuda.current_stream().wait_stream(stream)
    assert calls == expected and groups_seen == groups, "the captured step's form"
    fresh = _hc_operands(rows, 7000 + rows, device)
    names = ("hc", "block", "inject", "shared", "gate")

    def refill():
        for name in names:
            o[name].copy_(fresh[name])

    refill()
    graph.replay()
    torch.cuda.synchronize()
    replayed = _flat(captured)
    refill()  # the eager call reads the same operands, whatever the replay wrote
    eager = _flat(step())
    torch.cuda.synchronize()
    assert len(replayed) == len(eager) == (5 if site == "moe" else 3)
    for a, b in zip(replayed, eager):
        assert torch.equal(a, b), "replay bits == eager bits"


def _splitk_compiled():
    """The split-K op's compiled `(splits, tiles per split)` split passes and merge widths."""
    keys = splitk_mod._COMPILED
    splits = {k[-3:-1] for k in keys if k[0] != "merge"}
    merges = {k[2] for k in keys if k[0] == "merge"}
    return splits, merges


@_GPU
def test_splitk_first_call_compiles_every_plan_up_to_the_callers_reach(monkeypatch):
    """The tep4 shard is not in the op's `MAX_ROWS`: a first call of 4 rows compiles the 4-row
    plans only, unless the caller names its reach (`max_rows`, the target's 16). With it, that
    call compiles the split pass and merge of every plan 1..16 rows reach, and no later call of
    up to 16 rows, gated or not, compiles another."""
    device = torch.device("cuda")
    op = M.qsa_sparse_gqa_splitk_cute
    reach = M._TEP_SPLITK_MAX_ROWS[(_HQ, _HKV, torch.float8_e4m3fn)]
    args = _tep4_call(reach, 5000, device)
    assert (_HQ, _HKV, torch.float8_e4m3fn) not in splitk_mod.MAX_ROWS
    elem = 1  # e4m3
    sliced = ("q", "selected_tokens", "request_indices", "output_gate")

    def call(rows, gated=True, **kwargs):
        a = {n: (v[:rows] if n in sliced else v) for n, v in args.items()}
        if not gated:
            del a["output_gate"]
        return op(**a, **kwargs)

    def plans(rows):
        return set(splitk_mod.reachable_plans(rows, _HKV, _WIDTH, elem))

    assert plans(4) < plans(reach), "the reach adds plans past the first call's rows"
    for named in (None, reach):
        monkeypatch.setattr(splitk_mod, "_COMPILED", {})
        monkeypatch.setattr(splitk_mod, "_PLANNED", {})
        call(4, max_rows=named)
        want = plans(4 if named is None else reach)
        splits, merges = _splitk_compiled()
        assert splits == want, (named, sorted(splits), sorted(want))
        assert merges == {n for n, _ in want if n > 1}, (named, sorted(merges))
    compiled = set(splitk_mod._COMPILED)
    for rows in range(1, reach + 1):
        for gated in (True, False):
            call(rows, gated)
            assert set(splitk_mod._COMPILED) == compiled, f"{rows} rows, gated={gated} compiled"


@_GPU
def test_draft_gate_view_through_the_dispatch():
    """The draft layer's gate is the second half of each head's 512-wide q projection
    (`_mtp_qkv`: `[rows, 6, 256]` at a head stride of 512). Through `_sparse_gqa_decode` at the
    tep4 shard every head is gated by its own half: the result is the reference's with that view,
    and not what the gate read as contiguous heads would give."""
    rows = 4
    op = M.qsa_sparse_gqa_splitk_cute
    device = torch.device("cuda")
    args = _tep4_call(rows, 3000, device)
    gen = torch.Generator(device=device).manual_seed(3001)
    qg = torch.randn(rows, _HQ, 2 * _D, generator=gen, device=device)
    qg[:, :, _D:] += 2.0 * torch.arange(_HQ, device=device)[None, :, None] - 5.0  # per head
    qg = qg.to(torch.bfloat16)
    gate = qg[:, :, _D:]
    assert gate.stride() == (2 * _HQ * _D, 2 * _D, 1)
    core = SimpleNamespace(tep_fast=True, softmax_scale=args["softmax_scale"])
    kv = SimpleNamespace(k=args["k_cache"], v=args["v_cache"], k_scale=None)
    out = M._sparse_gqa_decode(
        core, kv, args["q"], args["block_table"], args["selected_tokens"],
        args["request_indices"], args["tokens_per_block"], gate, 4,
    )  # fmt: skip
    assert out is not None and out.shape == (rows, _HQ, _D)
    assert_within_ulp(
        out, op.reference(**dict(args, output_gate=gate)), element_ulp=4.0, rms_ulp=2.0
    )
    flat = torch.as_strided(gate, (rows, _HQ, _D), (2 * _HQ * _D, _D, 1))
    assert not torch.equal(out, op.reference(**dict(args, output_gate=flat)))


# ---- `TEP_TPSUM_LAMPORT_ENV`: the plain Lamport TP sum (CPU) ----


@pytest.mark.cpu_only
def test_tpsum_lamport_off_by_default(monkeypatch):
    monkeypatch.setenv(M.TEP_TPSUM_LAMPORT_ENV, "0")
    assert M._tep_tpsum_build(SimpleNamespace(tep_fast=True, one_rank=False), "cuda") is None


@pytest.mark.cpu_only
def test_tpsum_lamport_at_another_layout_warns(monkeypatch):
    warned = []
    monkeypatch.setenv(M.TEP_TPSUM_LAMPORT_ENV, "1")
    monkeypatch.setattr(M.logger, "warning", warned.append)
    core = SimpleNamespace(tep_fast=False, one_rank=False)
    assert M._tep_tpsum_build(core, "cuda") is None
    assert len(warned) == 1 and M.TEP_TPSUM_LAMPORT_ENV in warned[0]


@pytest.mark.cpu_only
def test_tpsum_lamport_op_routes():
    """Operands the plain launch takes go to it (which picks its slots on the device, so the
    wrapper counts nothing a capture could bake in); others keep the stock sum."""
    calls = []

    class _Op:
        takes = staticmethod(lambda x: x.dtype == torch.bfloat16 and x.shape[0] <= 32)

        def __call__(self, x):
            calls.append(("lamport", x.shape[0]))
            return x

    def stock(x):
        calls.append(("stock", None))
        return x

    f = M._TepTpSumOp(_Op(), stock)
    for rows in (4, 16, 33, 20, 1):
        f(torch.zeros(rows, 2, dtype=torch.bfloat16))
    f(torch.zeros(4, 2, dtype=torch.int32))
    assert calls == [
        ("lamport", 4),
        ("lamport", 16),
        ("stock", None),
        ("lamport", 20),
        ("lamport", 1),
        ("stock", None),
    ]
    assert not hasattr(f, "calls")


@pytest.mark.cpu_only
def test_tpsum_lamport_bind_survives_a_rebuilt_stock_sum():
    """`post_load_weights` rebuilds `tp_sum` / `expert_sum` at every pass: the built launch is
    bound again over the new stock sum, and binding twice wraps once."""

    def stock(x):
        return x

    op = SimpleNamespace(takes=lambda x: False)
    core = SimpleNamespace(
        tp_sum=stock, _tep_tpsum=op, _tep_tpsum_attempted=True, dp_size=1, expert_sum=None
    )
    core._expert_sum_op = M.Qwen4ExpDefaultModelingV2._expert_sum_op.__get__(core)
    M._tep_tpsum_bind(core, None)
    assert isinstance(core.tp_sum, M._TepTpSumOp) and core.tp_sum.stock is stock
    assert core.expert_sum(lambda x: x + 1, 1, 0) == 2
    bound = core.tp_sum
    M._tep_tpsum_bind(core, None)
    assert core.tp_sum is bound
    core.tp_sum = lambda x: x + 2
    M._tep_tpsum_bind(core, None)
    assert core.expert_sum(lambda x: x, 1, 0) == 3

    def fail(candidate):
        raise MemoryError("expert binding")

    core.tp_sum = stock
    core._expert_sum_op = fail
    previous = core.expert_sum
    with pytest.raises(MemoryError, match="expert binding"):
        M._tep_tpsum_bind(core, None)
    assert core.tp_sum is stock and core.expert_sum is previous


@_GPU
def test_splitk_shard_plans_follow_the_largest_reach(monkeypatch):
    """The tep4 shard is not in the op's row table, so a call's `max_rows` sets how far its first
    call plans. A 4-row call without it plans 4 rows; the same call with `max_rows=16` then
    compiles the plans past them (a form already planned is not settled for good); a 16-row call
    and a smaller reach compile nothing more."""
    from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention import (
        qsa_sparse_gqa_splitk_cute__decode as splitk,
    )

    monkeypatch.setattr(splitk, "_COMPILED", {})
    monkeypatch.setattr(splitk, "_PLANNED", {})
    op = M.qsa_sparse_gqa_splitk_cute
    args = _tep4_call(16, 3002, torch.device("cuda"))
    sliced = ("q", "selected_tokens", "request_indices", "output_gate")

    def call(rows, **kw):
        op(**{n: (v[:rows] if n in sliced else v) for n, v in args.items()}, **kw)
        torch.cuda.synchronize()
        return set(splitk._COMPILED)

    at_4 = call(4)
    width, elem = args["selected_tokens"].shape[1], 1
    assert splitk.reachable_plans(16, _HKV, width, elem) != splitk.reachable_plans(
        4, _HKV, width, elem
    ), "the reach must add plans for this test to show anything"
    at_16 = call(4, max_rows=16)
    assert at_16 > at_4
    assert call(16) == at_16
    assert call(4, max_rows=8) == at_16


# ---- `TEP_HC_ROWS32_ENV`: the rows pair past 16 rows (CPU) ----


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "value, tep_fast, one_rank, expected, warns",
    [
        (None, True, False, None, False),  # off by default
        ("1", True, False, "grid", False),
        ("grid", True, False, "grid", False),
        ("tile", True, False, "tile", False),
        ("0", True, False, None, False),
        ("1", False, False, None, True),  # fast forms off: ignored with a warning
        ("tile", False, True, None, True),  # one rank: ignored with a warning
    ],
)
def test_hc_rows32_switch(monkeypatch, value, tep_fast, one_rank, expected, warns):
    warned = []
    if value is None:
        monkeypatch.delenv(M.TEP_HC_ROWS32_ENV, raising=False)
    else:
        monkeypatch.setenv(M.TEP_HC_ROWS32_ENV, value)
    monkeypatch.setattr(M.logger, "warning", warned.append)
    core = SimpleNamespace(tep_fast=tep_fast, one_rank=one_rank)
    assert M._tep_hc_rows32(core) == expected
    assert bool(warned) is warns


@pytest.mark.cpu_only
def test_hc_rows32_switch_refuses_other_spellings(monkeypatch):
    monkeypatch.setenv(M.TEP_HC_ROWS32_ENV, "rows")
    with pytest.raises(ValueError):
        M._tep_hc_rows32(SimpleNamespace(tep_fast=True, one_rank=False))


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "mode, rows, groups",
    [
        (None, 1, 0),
        (None, 16, 1),
        (None, 20, 0),
        ("grid", 1, 0),
        ("grid", 8, 1),
        ("grid", 16, 1),
        ("grid", 17, 0),  # odd: no equal groups
        ("grid", 18, 2),
        ("grid", 32, 2),
        ("grid", 34, 0),
        ("tile", 17, 1),
        ("tile", M._HC_ROWS32_TILE_MAX_ROWS, 1),
        ("tile", M._HC_ROWS32_TILE_MAX_ROWS + 1, 0),
        ("tile", 32, 0),
    ],
)
def test_hc_rows_groups(mode, rows, groups):
    assert M._hc_rows_groups(SimpleNamespace(tep_hc_rows32=mode), rows) == groups


def _grouped_sites(monkeypatch, mode):
    calls = []

    def rec(name, out):
        def f(*args, **kw):
            calls.append((name, kw.get("groups")))
            return out

        return f

    hc = torch.zeros(1)
    monkeypatch.setattr(M, "qwen4_exp_hc_decode_rows_first", rec("rows", (hc, hc, hc, hc)))
    monkeypatch.setattr(M, "qwen4_exp_hc_decode_rows_mix", rec("rows_mix", (hc, "xq", "xsf")))
    monkeypatch.setattr(M, "qwen4_exp_hc_inject_norm", rec("inject_norm", (hc, hc)))
    monkeypatch.setattr(M, "_hc_mixer", rec("mixer", (hc, hc)))
    monkeypatch.setattr(M, "_hc_moe_mixer", rec("moe_mixer", (hc, hc, None)))
    target = M.DecodeTarget.__new__(M.DecodeTarget)
    target.core = SimpleNamespace(
        hc_decode_pairs=True, tep_hc_rows32=mode, hc_lowrank=24, hc_count=4, eps=1e-6, dp_size=1
    )
    return target, calls


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "mode, rows, expected",
    [
        (None, 24, [("inject_norm", None), ("mixer", None)]),
        ("grid", 16, [("rows", 1), ("rows_mix", None)]),
        ("grid", 24, [("rows", 2), ("rows_mix", None)]),
        ("grid", 32, [("rows", 2), ("rows_mix", None)]),
        ("grid", 33, [("inject_norm", None), ("mixer", None)]),
        ("tile", 20, [("rows", 1), ("rows_mix", None)]),
        ("tile", 28, [("inject_norm", None), ("mixer", None)]),
    ],
)
def test_hc_site_grouped_forms(monkeypatch, mode, rows, expected):
    target, calls = _grouped_sites(monkeypatch, mode)
    target._hc_site(torch.zeros(rows, 8), None, None, None, None, None, True)
    assert calls == expected


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "mode, rows, expected, fp4",
    [
        (None, 20, [("inject_norm", None), ("moe_mixer", None)], None),
        ("grid", 20, [("rows", 2), ("rows_mix", None)], ("xq", "xsf")),
        ("grid", 32, [("rows", 2), ("rows_mix", None)], ("xq", "xsf")),
        ("tile", 24, [("rows", 1), ("rows_mix", None)], ("xq", "xsf")),
    ],
)
def test_hc_moe_site_grouped_forms(monkeypatch, mode, rows, expected, fp4):
    target, calls = _grouped_sites(monkeypatch, mode)
    L = SimpleNamespace(
        mhc_norm=None, mhc_first=None, mhc_up=None, moe_gscale=torch.ones(1), mhc_rows=None
    )
    out = target._hc_moe_site(torch.zeros(rows, 8), None, None, L)
    assert calls == expected and out[3] == fp4


# ---- `TEP_GQA_ROWS32_ENV` / `TEP_MOE_ROWS32_ENV`: the tep4 forms past 16 rows (CPU) ----


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "value, e4m3, expected, warns",
    [
        (None, True, True, False),  # on by default
        ("0", True, False, False),
        ("1", True, True, False),
        ("1", False, False, True),  # needs the e4m3 entry: ignored with a warning
    ],
)
def test_gqa_rows32_switch(monkeypatch, value, e4m3, expected, warns):
    warned = []
    monkeypatch.delenv(M.TEP_GQA_ROWS32_ENV, raising=False)
    if value is not None:
        monkeypatch.setenv(M.TEP_GQA_ROWS32_ENV, value)
    monkeypatch.setattr(M.logger, "warning", warned.append)
    assert M._tep_gqa_rows32(SimpleNamespace(tep_gqa_e4m3=e4m3)) is expected
    assert bool(warned) is warns


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "on, rows, heads, kv_heads, dtype, expected",
    [
        (True, 16, 6, 1, torch.float8_e4m3fn, False),  # the split-K rows keep their routing
        (True, 17, 6, 1, torch.float8_e4m3fn, True),
        (True, 32, 6, 1, torch.float8_e4m3fn, True),
        (True, 33, 6, 1, torch.float8_e4m3fn, False),  # past the e4m3 entry's rows
        (True, 20, 6, 1, torch.bfloat16, False),  # a geometry the table does not list
        (True, 20, 12, 1, torch.float8_e4m3fn, False),
        (False, 20, 6, 1, torch.float8_e4m3fn, False),
    ],
)
def test_gqa_rows32_serves(on, rows, heads, kv_heads, dtype, expected):
    q = torch.empty([rows, heads, 256], dtype=torch.bfloat16, device="meta")
    k = torch.empty([8, kv_heads, 32, 256], dtype=dtype, device="meta")
    assert M._tep_gqa_rows32_serves(SimpleNamespace(tep_gqa_rows32=on), q, k) is expected


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "value, tep_fast, one_rank, expected, warns",
    [
        (None, True, False, True, False),  # on by default
        ("1", True, False, True, False),
        ("0", True, False, False, False),
        ("1", False, False, False, True),  # fast forms off: ignored with a warning
        ("1", True, True, False, True),  # one rank: ignored with a warning
    ],
)
def test_moe_rows32_switch(monkeypatch, value, tep_fast, one_rank, expected, warns):
    warned = []
    monkeypatch.delenv(M.TEP_MOE_ROWS32_ENV, raising=False)
    if value is not None:
        monkeypatch.setenv(M.TEP_MOE_ROWS32_ENV, value)
    monkeypatch.setattr(M.logger, "warning", warned.append)
    core = SimpleNamespace(tep_fast=tep_fast, one_rank=one_rank)
    assert M._tep_moe_rows32(core) is expected
    assert bool(warned) is warns


@pytest.mark.cpu_only
@pytest.mark.parametrize("on", [False, True])
def test_moe_rows32_caps(on):
    core = SimpleNamespace(tep_moe_rows32=on)
    assert M._tep_moe_max_rows(core, 16) == (32 if on else 16)
    assert M._tep_moe_max_rows(core, M._TEP_ROUTE_FRONT_MAX_ROWS) == max(
        M._TEP_ROUTE_FRONT_MAX_ROWS, 32
    )
    assert M._tep_finar_max_rows(core) == (
        M._TEP_FINAR.WIDE_MAX_ROWS if on else M._TEP_FINAR.MAX_ROWS
    )
    assert M._TEP_FINAR.WIDE_MAX_ROWS == M._TEP_FINAR.TP_SUM_MAX_ROWS == M._TEP_FINAR.MAX_ROWS >= 32


@pytest.mark.cpu_only
@pytest.mark.parametrize("on, expected", [(False, 16), (True, 20)])
def test_decode_front_rows32_cap(on, expected):
    """Under `TEP_MOE_ROWS32_ENV` the decode front serves to 20 rows; the route front keeps at
    least 32 rows (up to `_TEP_ROUTE_FRONT_MAX_ROWS`)."""
    core = SimpleNamespace(tep_moe_rows32=on)
    assert M._tep_decode_front_max_rows(core) == expected
    assert M._tep_moe_max_rows(core, 16) == (32 if on else 16)


# ---- `TEP_INDEX_ROWS32_ENV`: 17-32 trunk rows on the visible split ----


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "value, tep_fast, expected, warns",
    [
        (None, True, True, False),  # on by default
        ("0", True, False, False),
        ("1", True, True, False),
        ("1", False, False, True),  # fast forms off: ignored with a warning
    ],
)
def test_index_rows32_switch(monkeypatch, value, tep_fast, expected, warns):
    warned = []
    monkeypatch.delenv(M.TEP_INDEX_ROWS32_ENV, raising=False)
    if value is not None:
        monkeypatch.setenv(M.TEP_INDEX_ROWS32_ENV, value)
    monkeypatch.setattr(M.logger, "warning", warned.append)
    assert M._tep_index_rows32(SimpleNamespace(tep_fast=tep_fast)) is expected
    assert bool(warned) is warns


def _index_core(on, split=16):
    return SimpleNamespace(
        tep_fast=True,
        tep_index_rows32=on,
        tep_index_split=split,
        tep_index_prefetch=False,
        index_key_fp8=False,
        compress_ratio=4,
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "on, rows, p, rpr, split",
    [
        (False, 20, 4, 4, None),  # request groups from 17 rows
        (False, 32, 4, 4, None),
        (True, 16, 4, 1, (16, 1)),  # unchanged below 17 rows
        (True, 20, 4, 1, (16, 1)),
        (True, 32, 4, 1, (16, 1)),
        (True, 36, 4, 4, None),  # past 32 rows: request groups
        (True, 20, 1, 1, None),  # one row a request (a draft pass): unchanged
    ],
)
def test_index_rows32_dispatch(monkeypatch, on, rows, p, rpr, split):
    seen = []
    monkeypatch.setattr(M, "qsa_paged_index_scores", lambda **kw: seen.append(kw))
    monkeypatch.setattr(M, "_index_groups_cute_serves", lambda *a: False)
    q = torch.empty([rows, 4, 128], dtype=torch.bfloat16, device="meta")
    logical = torch.empty([rows], dtype=torch.int64, device="meta")
    req = torch.empty([rows], dtype=torch.int32, device="meta")
    M._decode_index_scores(_index_core(on), q, None, None, logical, req, 32, p)
    assert len(seen) == 1
    assert seen[0]["rows_per_request"] == rpr
    assert seen[0].get("split_shape") == split


def _index_call(rows, seed, device, p=4):
    """`rows` verify rows, `p` a request, over a bf16 index pool of ~100k-token contexts: q at 4
    index heads of 128, the positions of each request's last `p` tokens."""
    gen = torch.Generator(device=device).manual_seed(seed)
    tpb, dim = 32, 128
    requests = rows // p
    ctx = 90000 + torch.randint(0, 30000, (requests,), generator=gen, device=device)
    pages = (ctx + tpb - 1) // tpb
    width = int(pages.max()) + 2
    total = int(pages.sum()) + 3
    cache = torch.randn(total, tpb, 1, dim, generator=gen, device=device).to(torch.bfloat16)
    perm = torch.randperm(total, generator=gen, device=device).to(torch.int32)
    table = torch.zeros(requests, width, dtype=torch.int32, device=device)
    off = 0
    for r in range(requests):
        n = int(pages[r])
        table[r, :n] = perm[off : off + n]
        off += n
    pos = (ctx.repeat_interleave(p) - p + torch.arange(rows, device=device) % p).long()
    req = torch.arange(rows, device=device).div(p, rounding_mode="floor").to(torch.int32)
    q = torch.randn(rows, 4, dim, generator=gen, device=device).to(torch.bfloat16)
    return q, cache, table, pos, req, tpb


def _visible(out, pos, cr=4):
    seen = torch.clamp((pos + 1) // cr, max=out.shape[1])
    mask = torch.arange(out.shape[1], device=out.device)[None, :] < seen[:, None]
    return torch.where(mask, out, 0.0)


_GPU_ANY = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@_GPU_ANY
@pytest.mark.parametrize("rows", [20, 24, 28, 32])
def test_index_rows32_is_bitwise_the_request_groups_eager_and_replayed(monkeypatch, rows):
    """At 17-32 rows the visible split under `TEP_INDEX_ROWS32_ENV` gives the request-group
    kernel's scores bitwise on every visible column, eagerly and replayed from a CUDA graph over
    refilled operands."""
    monkeypatch.setattr(M, "_index_groups_cute_serves", lambda *a: False)
    device = torch.device("cuda")
    q, cache, table, pos, req, tpb = _index_call(rows, 300 + rows, device)

    def step(on):
        return M._decode_index_scores(_index_core(on), q, cache, table, pos, req, tpb, 4)

    eager = step(True)
    torch.cuda.synchronize()
    assert torch.equal(_visible(eager, pos), _visible(step(False), pos))
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
        captured = step(True)
    torch.cuda.current_stream().wait_stream(stream)
    gen = torch.Generator(device=device).manual_seed(900 + rows)
    q.copy_(torch.randn(q.shape, generator=gen, device=device).to(q.dtype))
    cache.copy_(torch.randn(cache.shape, generator=gen, device=device).to(cache.dtype))
    graph.replay()
    torch.cuda.synchronize()
    want = step(False)
    torch.cuda.synchronize()
    assert torch.equal(_visible(captured, pos), _visible(want, pos))


# ---- `TEP_GQA_ROWS32_ENV`: the e4m3 entry at 17-32 rows through the dispatch (GPU) ----


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="the e4m3 decode kernel requires SM103",
)
@pytest.mark.parametrize("rows", [20, 24, 28, 32])
def test_tep4_gqa_rows32_eager_step_and_its_replay(rows):
    """Past split-K's 16 rows a tep4 rank under `TEP_GQA_ROWS32_ENV` takes the e4m3 entry through
    `_sparse_gqa_decode`, eager or captured: the entry's output, within the band every sparse GQA
    entry holds against its fp32 reference, and a CUDA graph of the step replayed over refilled
    operands gives the eager call's bits on them."""
    device = torch.device("cuda")
    args = _tep4_call(rows, 6000 + rows, device)
    core = SimpleNamespace(
        tep_fast=True,
        tep_gqa_e4m3=True,
        tep_gqa_rows32=True,
        tep_splitk_cap=16,
        softmax_scale=args["softmax_scale"],
        compress_ratio=4,
    )
    kv = SimpleNamespace(k=args["k_cache"], v=args["v_cache"], k_scale=None)
    entry = M.qsa_paged_sparse_gqa_e4m3_decode
    pos = (
        args["q"], args["k_cache"], args["v_cache"], args["block_table"], args["selected_tokens"],
        args["request_indices"], args["tokens_per_block"], args["softmax_scale"],
        args["output_gate"],
    )  # fmt: skip

    def step():
        return M._sparse_gqa_decode(
            core, kv, args["q"], args["block_table"], args["selected_tokens"],
            args["request_indices"], args["tokens_per_block"], args["output_gate"], 4,
        )  # fmt: skip

    assert not M._splitk_serves(core, args["q"], args["k_cache"], args["selected_tokens"])
    assert M._tep_gqa_rows32_serves(core, args["q"], args["k_cache"])
    eager = step()
    assert eager is not None
    assert torch.equal(eager, entry(*pos))
    assert_within_ulp(eager, entry.reference(*pos), element_ulp=4.0, rms_ulp=2.0)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
        captured = step()
    torch.cuda.current_stream().wait_stream(stream)
    fresh = _tep4_call(rows, 7000 + rows, device)
    for name in ("k_cache", "v_cache", "q", "output_gate"):
        args[name].copy_(fresh[name])
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(captured, step())


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "splitk_env, splitk_cap, rows32_env, expected",
    [
        ("16", 16, None, False),
        ("8", 8, None, False),
        ("16", 16, "1", True),
        ("32", 32, None, True),
        (None, 32, "0", False),
    ],
)
def test_gqa_rows32_honors_explicit_splitk_max_rows(
    monkeypatch, splitk_env, splitk_cap, rows32_env, expected
):
    if splitk_env is None:
        monkeypatch.delenv("TRTLLM_QWEN4_EXP_TEP_SPLITK_MAX_ROWS", raising=False)
    else:
        monkeypatch.setenv("TRTLLM_QWEN4_EXP_TEP_SPLITK_MAX_ROWS", splitk_env)
    if rows32_env is None:
        monkeypatch.delenv(M.TEP_GQA_ROWS32_ENV, raising=False)
    else:
        monkeypatch.setenv(M.TEP_GQA_ROWS32_ENV, rows32_env)
    core = SimpleNamespace(tep_gqa_e4m3=True, tep_splitk_cap=splitk_cap)
    assert M._tep_gqa_rows32(core) is expected


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "failure", ["oom", "transport", "rollback", "vote", "post-launch", "bind", "log"]
)
def test_tpsum_lamport_preparation_failure(monkeypatch, failure):
    """Vote on a local OOM. Never vote again after a terminal transport or rollback failure."""
    import contextlib
    import threading
    import weakref

    import torch.distributed as dist

    from tensorrt_llm._errors import RuntimeInitError
    from tensorrt_llm._torch.distributed import initialization as dist_init
    from tensorrt_llm._torch.distributed.communicator import Distributed
    from tensorrt_llm._torch.distributed.mnnvl_memory import (
        MnnvlCollectiveError,
        MnnvlRollbackError,
        _transport_failed,
    )
    from tensorrt_llm._torch.distributed.peer_buffers import _READY, _UNSAFE

    launched = failure in ("post-launch", "bind", "log")
    world = 4
    barrier = threading.Barrier(world, timeout=5)
    pg = object()
    builds = []
    outputs = []
    retained = []
    handles = [object() for _ in range(world)]
    monkeypatch.setattr(M._TEP_FINAR, "_retained_targets", retained)
    shared_slots: list = [None] * world
    vote_calls = []
    op_calls = []
    allgather_calls = []

    def all_reduce(t, op, group):
        assert group is pg and op == dist.ReduceOp.MIN and t.device.type == "cpu"
        shared_slots[tl.rank] = t.item()
        vote_calls.append((tl.rank, t.item()))
        barrier.wait()
        result = min(shared_slots)
        barrier.wait()
        if failure == "vote" and len(vote_calls) == 2 * world:
            raise RuntimeError("host transport failure")
        t.fill_(result)

    tl = threading.local()

    class _FakeOp:
        workspace_bytes = 1024
        mnnvl_mem = None

        def __call__(self, x, out=None):
            op_calls.append(tl.rank)
            if tl.rank == 2 and failure == "post-launch":
                raise RuntimeError("launch failed")
            assert out is not None
            return out.zero_()

    orig_empty_like = torch.empty_like
    orig_randn = torch.randn
    orig_generator = torch.Generator

    def _oom_on_rank2(tensor, *a, **kw):
        if failure == "oom" and getattr(tl, "rank", None) == 2:
            if outputs:
                raise torch.OutOfMemoryError("CUDA out of memory")
            out = orig_empty_like(tensor, *a, **kw)
            outputs.append(weakref.ref(out))
            return out
        return orig_empty_like(tensor, *a, **kw)

    monkeypatch.setenv(M.TEP_TPSUM_LAMPORT_ENV, "1")
    monkeypatch.setattr(M, "_TEP_TPSUM_CHECK_ROWS", (1, 4) if failure == "oom" else (4,))
    if launched:
        monkeypatch.setattr(M._TEP_FINAR, "tp_sum_reference", lambda xs: torch.zeros_like(xs[0]))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d=None: (10, 3))
    monkeypatch.setattr(Distributed, "get", staticmethod(lambda mapping: SimpleNamespace()))
    monkeypatch.setattr(dist_init, "ensure_cutedsl_torch_distributed", lambda w, **kw: None)
    monkeypatch.setattr(dist, "get_world_size", lambda group: world)
    monkeypatch.setattr(dist, "get_rank", lambda group: tl.rank)
    monkeypatch.setattr(dist, "all_reduce", all_reduce)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda dev: None)
    monkeypatch.setattr(dist, "all_gather", lambda out, x: allgather_calls.append(tl.rank))
    monkeypatch.setattr(torch.cuda, "device", lambda _d: contextlib.nullcontext())
    monkeypatch.setattr(torch, "Generator", lambda device=None: orig_generator(device="cpu"))
    monkeypatch.setattr(
        torch, "randn", lambda *a, device=None, **kw: orig_randn(*a, device="cpu", **kw)
    )

    def build(*args, **kwargs):
        builds.append(tl.rank)
        if failure == "transport":
            raise RuntimeError("wrapped transport failure") from MnnvlCollectiveError("failed")
        if failure == "rollback":
            raise MnnvlRollbackError("rollback failed")
        kwargs["setup"].handle = handles[tl.rank]
        return _FakeOp()

    monkeypatch.setattr(M, "tep_tp_sum_build", build)
    monkeypatch.setattr(M, "get_env_enable_pdl", lambda: False)
    monkeypatch.setattr(torch, "empty_like", _oom_on_rank2)

    results = [object()] * world
    errors = []

    def expert_sum(candidate):
        if tl.rank == 2 and failure == "bind":
            raise MemoryError("expert binding")
        return candidate

    def fail_info(message: str) -> None:
        raise MemoryError("logger")

    if failure == "log":
        monkeypatch.setattr(M.logger, "info", fail_info)

    def _worker(r: int):
        tl.rank = r
        try:
            core = SimpleNamespace(
                tp_sum=None,
                expert_sum=None,
                _expert_sum_op=expert_sum,
                tep_fast=True,
                one_rank=False,
                attn_tp_size=world,
                hidden=M._TEP_FINAR.HIDDEN,
                mapping=SimpleNamespace(
                    tp_size=world, tp_rank=r, rank=r, is_multi_node=lambda: False, tp_group_pg=pg
                ),
            )
            try:
                results[r] = M._tep_tpsum_build(core, SimpleNamespace(type="cuda"))
            finally:
                assert core.tp_sum is core.expert_sum
                assert (core.tp_sum is not None) == (failure == "log")
        except BaseException as exc:  # noqa: BLE001
            errors.append((r, exc))

    threads = [threading.Thread(target=_worker, args=(r,)) for r in range(world)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
        assert not t.is_alive(), "rank deadlocked during _tep_tpsum_build"

    # Each rank reserves a host slot, then votes on its reference inputs.
    assert len(vote_calls) == (3 if launched else 2) * world
    assert sorted(builds) == ([] if failure in ("oom", "vote") else list(range(world)))
    if failure == "log":
        assert errors == [] and not retained
        assert all(isinstance(result, _FakeOp) for result in results)
    elif failure == "oom":
        assert errors == []
        assert results == [None] * world
        assert (2, 0) in vote_calls
        assert not retained
        assert len(outputs) == 1 and outputs[0]() is None
    else:
        assert sorted(r for r, _ in errors) == list(range(world))
        if failure == "transport":
            assert all(_transport_failed(exc) for _, exc in errors)
        elif failure == "rollback":
            assert all(isinstance(exc, MnnvlRollbackError) for _, exc in errors)
        else:
            assert all(isinstance(exc, RuntimeInitError) for _, exc in errors)
            assert len(retained) == world
            if launched:
                assert {setup.handle for setup in retained} == set(handles)
    assert sorted(op_calls) == (list(range(world)) if launched else [])
    if failure in ("post-launch", "bind"):
        assert [(r, v) for r, v in vote_calls if v == _UNSAFE] == [(2, _UNSAFE)]
    assert all(status in (_READY, 0, _UNSAFE) for _, status in vote_calls)
    assert allgather_calls == []


@pytest.mark.cpu_only
@pytest.mark.parametrize("fault", ["root", "empty", "broadcast", "client", "world"])
def test_tpsum_lamport_store_refusal(monkeypatch, fault: str) -> None:
    """Only the broadcast root refusal permits fallback without further communication."""
    from unittest.mock import Mock

    import tensorrt_llm._utils as utils
    from tensorrt_llm._torch.distributed import initialization as init
    from tensorrt_llm._torch.distributed.peer_buffers import _PeerVote

    class BadRepr(RuntimeError):
        def __repr__(self) -> str:
            raise MemoryError("formatting")

    monkeypatch.setenv(M.TEP_TPSUM_LAMPORT_ENV, "1")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: (10, 3))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(init.dist, "is_initialized", lambda: False)
    monkeypatch.setattr(init, "_pick_rendezvous_host", lambda: "localhost")
    comm = Mock()
    rank = int(fault in ("client", "empty"))
    monkeypatch.setattr(utils, "mpi_rank", lambda: rank)
    monkeypatch.setattr(utils, "mpi_world_size", lambda: 4)
    monkeypatch.setattr(utils, "mpi_comm", lambda: comm)
    monkeypatch.setattr(init, "init_torch_distributed", Mock(side_effect=RuntimeError("world")))
    if fault == "broadcast":
        comm.bcast.side_effect = RuntimeError("broadcast")
    elif fault == "client":
        comm.bcast.return_value = ("localhost", 1, False, None)
    elif fault == "empty":
        comm.bcast.return_value = (None, None, False, "")
    else:
        comm.bcast.side_effect = lambda payload, root: payload
        comm.allgather.return_value = ["host"] * 4
    store = Mock(side_effect=BadRepr(fault) if fault == "root" else RuntimeError(fault))
    if fault == "world":
        store = Mock(return_value=SimpleNamespace(port=1))
    monkeypatch.setattr(init.dist, "TCPStore", store)
    monkeypatch.setattr(init, "_RootStoreRefused", Mock(side_effect=MemoryError("exception")))
    monkeypatch.setattr(M.logger, "warning", Mock(side_effect=MemoryError("warning")))
    vote = Mock()
    monkeypatch.setattr(_PeerVote, "for_tp", vote)
    core = SimpleNamespace(
        tep_fast=True,
        one_rank=False,
        hidden=M._TEP_FINAR.HIDDEN,
        mapping=SimpleNamespace(tp_rank=rank, is_multi_node=lambda: False),
        _tep_tpsum=None,
        _tep_tpsum_attempted=False,
    )
    if fault in ("root", "empty"):
        M._tep_tpsum_bind(core, torch.device("cuda"))
        M._tep_tpsum_bind(core, torch.device("cuda"))
        assert core._tep_tpsum is None and core._tep_tpsum_attempted
        monkeypatch.setenv(M.XLAYER_PF_ENV, "a1_pf:denseB")
        assert M._xlayer_pf_build(core, torch.device("cuda")) is None
    else:
        with pytest.raises(RuntimeError, match=fault):
            M._tep_tpsum_bind(core, torch.device("cuda"))
        assert not core._tep_tpsum_attempted
    comm.bcast.assert_called_once()
    vote.assert_not_called()


@pytest.mark.cpu_only
def test_xlayer_pf_build_rejects_site_b_only_dep_target(monkeypatch):
    """DEP prefetch supports Site A only: Site-B-only target raises, and missing `_rs_inject`
    returns None without arming an unused prefetch."""
    core = SimpleNamespace(
        _decode=SimpleNamespace(_layers=[]),
        hc_lowrank=4,
        hc_count=4,
        stream=16,
        ple_layer=-1,
        dp_size=4,
        dp_rank=0,
        _rs_inject=None,
    )
    monkeypatch.setenv(M.XLAYER_PF_ENV, "dep_evl:denseB")
    with pytest.raises(ValueError, match="DEP prefetch supports Site A only"):
        M._xlayer_pf_build(core, torch.device("cpu"))

    monkeypatch.setenv(M.XLAYER_PF_ENV, "dep_evl:optAB")
    assert M._xlayer_pf_build(core, torch.device("cpu")) is None


@pytest.mark.cpu_only
def test_fuse_hc_first_projections_reuses_packed_addresses_on_repeat_call():
    """Repeat visits to `_fuse_hc_first_projections` reuse the packed buffer in place so captured
    HC prefetch addresses stay stable."""
    core = object.__new__(M.Qwen4ExpDefaultModelingV2)
    torch.nn.Module.__init__(core)
    core.num_layers = 1
    core.stream = 16
    core.mtp_enabled = False
    core.w = torch.nn.ParameterDict(
        {
            "l0_ahc_down": torch.nn.Parameter(torch.ones(4, 16, dtype=torch.bfloat16)),
            "l0_ahc_inject": torch.nn.Parameter(torch.full((4, 16), 2.0, dtype=torch.bfloat16)),
            "l0_mhc_down": torch.nn.Parameter(torch.full((4, 16), 3.0, dtype=torch.bfloat16)),
            "l0_mhc_inject": torch.nn.Parameter(torch.full((4, 16), 4.0, dtype=torch.bfloat16)),
            "fhc_down": torch.nn.Parameter(torch.full((4, 16), 5.0, dtype=torch.bfloat16)),
        }
    )
    core._fuse_hc_first_projections()
    ptr_ahc = core._hc_first[(0, "ahc")].data_ptr()
    ptr_fhc = core._hc_first["fhc"].data_ptr()
    # Replace one parameter with a fresh tensor and re-run: packed storage address stays fixed.
    core.w["l0_ahc_down"].data = torch.full((4, 16), 7.0, dtype=torch.bfloat16)
    core._fuse_hc_first_projections()
    assert core._hc_first[(0, "ahc")].data_ptr() == ptr_ahc
    assert core._hc_first["fhc"].data_ptr() == ptr_fhc
    assert float(core._hc_first[(0, "ahc")][0, 0]) == 7.0
    assert core.w["l0_ahc_down"].data.data_ptr() == ptr_ahc


@pytest.mark.cpu_only
def test_topk_c4_rows_frozen_per_core_not_cached_globally(monkeypatch):
    """Changing `DP_TOPK_C4_ENV` between two models produces distinct frozen ranges."""
    monkeypatch.setenv(M.DP_TOPK_C4_ENV, "40:64")
    r1 = M._topk_c4_rows()
    monkeypatch.setenv(M.DP_TOPK_C4_ENV, "0")
    r2 = M._topk_c4_rows()
    assert r1 == (40, 64)
    assert r2 is None
    scores = torch.empty((48, 256))
    assert M._topk_placement(scores, False, c4_rows=r1) == {"cluster": 4}
    assert M._topk_placement(scores, False, c4_rows=r2) != {"cluster": 4}


@pytest.mark.cpu_only
def test_fp8_draft_moe_fast_drops_module_global_workspace_cache():
    """`fp8_draft_moe_fast` keeps workspaces on the core rather than in a module-global dict."""
    from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.moe import fp8_draft_moe_fast as fdm

    assert not hasattr(fdm, "_WS_CACHE")
    assert hasattr(fdm, "alloc_fp8_draft_moe_workspace")


@pytest.mark.cpu_only
def test_kv_scale_helpers_prefer_per_layer_calibrated_scales():
    """Per-layer calibrated KV scales override the unit fallback without breaking unit defaults."""
    from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen3_8_flash_next_nvfp4__sm_10x__default import (  # noqa: E501
        pool as _pool,
    )

    unit = torch.ones(3, dtype=torch.float32)
    cal_qo = torch.tensor([1.0, 2.0, 4.0], dtype=torch.float32)
    cal_oq = cal_qo.reciprocal()
    core = SimpleNamespace(kv_scale_orig_quant=unit, kv_scale_quant_orig=unit)
    k = torch.empty(1)
    kv_unit = _pool.KvPlanes(k=k, v=k)
    kv_cal = _pool.KvPlanes(k=k, v=k, scale_orig_quant=cal_oq, scale_quant_orig=cal_qo)
    assert M._kv_orig_quant(core, kv_unit) is unit
    assert M._kv_quant_orig(core, kv_unit) is unit
    assert M._kv_orig_quant(core, kv_cal) is cal_oq
    assert M._kv_quant_orig(core, kv_cal) is cal_qo


@pytest.mark.cpu_only
def test_kv_calib_scales_loading_and_nvfp4_only_application(monkeypatch):
    """Paired `k_scale`/`v_scale` fills `_kv_calib_scales`, half pair raises ValueError,
    `TRTLLM_LOAD_KV_SCALES=0` consumes the pair while keeping none, FP8 keeps unit scales,
    and NVFP4 builds `(1 / [1, k, v], [1, k, v])`."""
    from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen3_8_flash_next_nvfp4__sm_10x__default import (  # noqa: E501
        weights as WT,
    )

    d = SimpleNamespace(is_attn=(False, True), num_layers=2, mtp_enabled=True)
    k0 = "model.language_model.layers.1.self_attn.k_proj.k_scale"
    v0 = "model.language_model.layers.1.self_attn.v_proj.v_scale"
    km = "mtp.layers.0.self_attn.k_proj.k_scale"
    vm = "mtp.layers.0.self_attn.v_proj.v_scale"
    weights = {
        k0: torch.tensor(2.0, dtype=torch.float32),
        v0: torch.tensor(4.0, dtype=torch.float32),
        km: torch.tensor(8.0, dtype=torch.float32),
        vm: torch.tensor(16.0, dtype=torch.float32),
    }

    # 1. Default TRTLLM_LOAD_KV_SCALES=1 consumes and loads paired scales.
    monkeypatch.delenv("TRTLLM_LOAD_KV_SCALES", raising=False)
    consumed: set[str] = set()
    calib = WT._load_kv_calib_scales(d, weights, consumed)
    assert consumed == {k0, v0, km, vm}
    assert calib == {1: (2.0, 4.0), 2: (8.0, 16.0)}

    # 2. Half pair raises ValueError naming both keys.
    with pytest.raises(ValueError, match="k_scale.*v_scale"):
        WT._load_kv_calib_scales(d, {k0: weights[k0]}, set())

    # 3. TRTLLM_LOAD_KV_SCALES=0 still consumes the pair but keeps no calibrated overrides.
    monkeypatch.setenv("TRTLLM_LOAD_KV_SCALES", "0")
    consumed_off: set[str] = set()
    assert WT._load_kv_calib_scales(d, weights, consumed_off) == {}
    assert consumed_off == {k0, v0, km, vm}

    # 4. FP8 core keeps unit scales (empty `_layer_kv_scales`); NVFP4 core builds `(1/[1,k,v], [1,k,v])`.
    assert M._build_layer_kv_scales(M.QM_FP8_KV_CACHE, calib, torch.device("cpu")) == {}
    nvfp4_scales = M._build_layer_kv_scales(M.QM_NVFP4_KV_CACHE, calib, torch.device("cpu"))
    oq, qo = nvfp4_scales[1]
    assert torch.equal(qo, torch.tensor([1.0, 2.0, 4.0], dtype=torch.float32))
    assert torch.equal(oq, torch.tensor([1.0, 0.5, 0.25], dtype=torch.float32))
    oq_m, qo_m = nvfp4_scales[2]
    assert torch.equal(qo_m, torch.tensor([1.0, 8.0, 16.0], dtype=torch.float32))
    assert torch.equal(oq_m, torch.tensor([1.0, 0.125, 0.0625], dtype=torch.float32))
