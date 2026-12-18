# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One-GPU tests of the a2a_stack entries: the two JIT libraries, the launch envelopes, and the stack's round on
one rank against its references and against the served v2 chain's kernels.

The stack's entries are collectives; their multi-rank cells run in ``_a2a_stack_op_matrix.py`` beside this file
(four or eight MPI ranks over MNNVL, started by a launcher). One rank (``ep 1``, plain device memory for the regions,
32 experts so the routing metadata's local window is the whole set) still runs every kernel of a round, so here:

* the libraries build for the device (sm_103a or sm_107a) and bind (ABI versions, struct sizes, the layout report: LX
  4,980,736 B and hop 26,525,696 B per rank at 8 ranks), the prerouted glue's runner sizes;
* every launch refuses arguments outside its envelope before launching;
* ``finalize_push`` without push is bitwise ``finalize_bf16``'s hoisted and sparse kernels (the served finalize of
  160 and more rows) on every cell and on 106,496 diag rows (normal, wide range, tiny, underflowing, huge, row
  scales, random BF16 bits incl. NaN / inf, zero rows, gain exactly 0, eps 1e-5 / 1e-6);
* ``a2a_stack_dispatch`` on one rank: the LX rows, ids and routing metadata equal the reference on every cell,
  payload words equal to the sentinel arrive as 0 (the value-exact class) and nothing else changes;
* ``prerouted_experts`` on the routing metadata (the dispatch's order) gives every (token, slot)'s FC2 row bitwise
  the catalog op's (its own routing kernel and order), on every cell; the metadata's count fields equal the
  TRTLLM-Gen routing kernel's;
* a whole round (dispatch, experts, finalize push, combine) equals the stock combine of ``finalize_bf16``'s rows,
  bitwise, and leaves both regions all-sentinel; two rounds in a CUDA graph replayed on new inputs equal eager;
  the epoch resync after an abandoned dispatch makes the next round's parity the host's;
* the transport's abandon (``StackState.abandon`` on this rank's regions, no peers) realigns the device epochs and
  the host counter to an even round boundary (wrap-around included), and a graph of two rounds captured before an
  abandoned round replays bitwise the eager rounds and the served chain's kernels (the abandon-replay sequence:
  capture 2, abandon 1, replay).
"""

from __future__ import annotations

import ctypes

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.catalog._op import Arch
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.a2a_stack import (  # noqa: E501
    transport as stack_transport,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.comm import (  # noqa: E501
    a2a_stack_combine as combine_module,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.comm import (  # noqa: E501
    a2a_stack_dispatch as dispatch_module,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.comm._a2a import (  # noqa: E501
    library,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.moe import (  # noqa: E501
    finalize_bf16 as finalize_module,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.moe import (  # noqa: E501
    finalize_push as push_module,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.moe import (  # noqa: E501
    prerouted_experts as experts_module,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.moe._prerouted import (  # noqa: E501
    library as moe_library,
)

a2a_stack_dispatch = dispatch_module.a2a_stack_dispatch
a2a_stack_combine = combine_module.a2a_stack_combine
finalize_push = push_module.finalize_push
prerouted_experts = experts_module.prerouted_experts
finalize_bf16 = finalize_module.finalize_bf16

assert torch.cuda.is_available(), "the a2a_stack entries require a CUDA device"

HID, TOPK, EXPERTS1 = 4096, 8, 32
TIMEOUT = 50_000_000_000
INTER = 4096  # the Muse dep8 expert width (expert_tactics' geometry)


def tactic_for(tokens_per_rank):
    """expert_tactics' named tactic for a round of ``tokens_per_rank`` (its bucket: the largest power of two), from the
    device's table: config indices are per architecture (the sm107 table's indices run out of the sm103 runner's
    config list -- an rc 139 on GB300)."""
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.expert_tactics import (  # noqa: E501
        table,
    )

    return table.expert_tactics_for(table.device_sm())[1 << (int(tokens_per_rank).bit_length() - 1)]


def bits(t):
    return t.contiguous().view(torch.int16)


def ndiff(a, b):
    assert a.shape == b.shape, (a.shape, b.shape)
    return int((bits(a) != bits(b)).sum())


# ----------------------------------------------------------------------------------------------- declarations


@pytest.mark.parametrize(
    "entry",
    [a2a_stack_dispatch, a2a_stack_combine, finalize_push, prerouted_experts],
    ids=lambda e: type(e).__name__,
)
def test_declarations(entry):
    assert entry.ARCHS == frozenset({Arch.SM_103, Arch.SM_107})  # sm103: EP8 op matrix on GB300
    whys = [cell.why for cell in entry.CELLS]
    assert whys and len(whys) == len(set(whys))


def test_the_libraries_build_and_bind():
    lib = library.a2a_stack()
    assert lib is library.a2a_stack(), "built once per process"
    report = lib.sizes(8)
    assert report[3:9] == (9_830_400, 4_915_200, 53_035_008, 19_480_576, 256, 32)
    assert (lib.max_tokens, lib.max_local, lib.epoch_d_offset, lib.epoch_c_offset) == (
        256,
        32,
        0,
        128,
    )
    assert len(lib.digest) == 12 and lib.digest in lib.path
    assert lib.path not in (library.a2a_v2().path, library.a2a_ctx().path)
    moe = moe_library.library()
    assert len(moe.digest) == 12 and moe.digest in moe.path
    assert moe.fine_grained() is False
    # the first five sizes depend on the tile only; the config is one the device's runner lists for tile 32 there
    ok, default = moe.valid(32, 0, 256, 8, HID, 2048, 32, 236)
    sizes = moe.sizes(32, 0, 256, 8, HID, 2048, 256, 0, 32, 236 if ok else default)
    assert sizes[:5] == (3040, 3040, 3040, 3041, 95), sizes


# ----------------------------------------------------------------------------------------------- one-rank regions


class OneRank:
    """Plain device memory laid out as one rank's regions (``ep 1``): LX, hop, a workspace row with the routing
    words, the metadata buffers; sentinel-filled like the transport's. It also carries the attributes
    ``transport.StackState.abandon`` reads (``me``, ``mapping``, ``epoch_c``, ``hy_row``, ``fill_sentinels``), so the
    transport's own abandon runs on it (with ``no_peers``)."""

    def __init__(self):
        self.lib = library.a2a_stack()
        rep = self.lib.sizes(1)
        self.lx_bytes, self.lx_par, self.hy_bytes, self.cin0 = rep[3], rep[4], rep[5], rep[6]
        self.me, self.mapping, self.epoch_c = 0, None, rep[10]
        self.lx = torch.empty((1, self.lx_bytes), dtype=torch.uint8, device="cuda")
        self.hy = torch.zeros((1, self.hy_bytes), dtype=torch.uint8, device="cuda")
        self.ws = torch.zeros((1, 65536), dtype=torch.uint8, device="cuda")
        tok = rep[
            7
        ]  # the library's tokens per rank (kLXMaxTok): the routing words and e2p hold tok x 8 entries
        self.offs = (0, tok * 8 * 4)
        self.meta = (
            torch.full((tok * 8,), -7, dtype=torch.int32, device="cuda"),
            torch.full((8192,), -7, dtype=torch.int32, device="cuda"),
            torch.full((512,), -7, dtype=torch.int32, device="cuda"),
            torch.full((512,), -7, dtype=torch.int32, device="cuda"),
            torch.zeros(1, dtype=torch.int32, device="cuda"),
            torch.zeros(1, dtype=torch.int32, device="cuda"),
        )
        self.rounds = 0
        self.fill()

    def stream(self):
        return torch.cuda.current_stream().cuda_stream

    def fill(self):
        assert (
            self.lib.lib.dep8_a2a_stack_fill32(
                self.lx.data_ptr(), self.lx_bytes, 0x80000000, self.stream()
            )
            == 0
        )
        assert (
            self.lib.lib.dep8_a2a_stack_fill64(
                self.hy.data_ptr() + self.cin0,
                self.hy_bytes - self.cin0,
                0xFFFFFFFFFFFFFFFF,
                self.stream(),
            )
            == 0
        )

    fill_sentinels = fill

    def hy_row(self, rank):
        return self.hy.data_ptr() + rank * self.hy.stride(0)

    def epochs(self):
        """(E_d, E_c) of this rank's hop row, as the kernels' unsigned words (synchronises)."""
        ed, ec = (int(v) & 0xFFFFFFFF for v in self.hy[0][:132].view(torch.int32)[[0, 32]].tolist())
        return ed, ec

    def non_sentinel(self):
        c = torch.zeros(2, dtype=torch.int64, device="cuda")
        assert (
            self.lib.lib.dep8_a2a_stack_count_ne32(
                self.lx.data_ptr(), self.lx_bytes, 0x80000000, c.data_ptr(), self.stream()
            )
            == 0
        )
        assert (
            self.lib.lib.dep8_a2a_stack_count_ne64(
                self.hy.data_ptr() + self.cin0,
                self.hy_bytes - self.cin0,
                0xFFFFFFFFFFFFFFFF,
                c.data_ptr() + 8,
                self.stream(),
            )
            == 0
        )
        return tuple(c.tolist())

    def lx_views(self, par, n):
        b, o = self.lx[0], par * self.lx_par
        return dict(
            x=b[o : o + n * 2048].view(n, 2048),
            sf=b[o + n * 2048 : o + n * 2304].view(n, 256),
            sc=b[o + n * 2304 : o + n * 2320].view(torch.bfloat16).view(n, 8),
            ids=b[o + n * 2320 : o + n * 2352].view(torch.int32).view(n, 8),
        )

    def dispatch(self, payloads, rmax, tile, experts=EXPERTS1, trigger_late=True):
        par = self.rounds & 1
        self.rounds += 1
        a2a_stack_dispatch(
            payloads[2],
            payloads,
            self.lx,
            self.ws,
            self.hy,
            *self.offs,
            self.meta,
            0,
            1,
            experts,
            rmax,
            par,
            tile,
            TIMEOUT,
            trigger_late=trigger_late,
        )
        return par

    def combine(self, L, rmax):
        out = torch.empty((max(L, 1), HID), dtype=torch.bfloat16, device="cuda")[:L]
        a2a_stack_combine(self.ws, self.hy, *self.offs, out, 0, 1, L, rmax, HID, 4, TIMEOUT)
        return out

    def topk(self, L):
        row = self.ws[0]
        return (
            row[self.offs[0] : self.offs[0] + L * 32].view(torch.int32).view(L, 8),
            row[self.offs[1] : self.offs[1] + L * 32].view(torch.int32).view(L, 8),
        )


def payloads_of(L, routing, seed, experts=EXPERTS1, inject=False):
    g = torch.Generator(device="cuda").manual_seed(seed)
    n = max(L, 1)
    x = torch.randint(0, 256, (n, 2048), generator=g, device="cuda", dtype=torch.uint8)[
        :L
    ].contiguous()
    sf = (
        (torch.rand(n, 256, generator=g, device="cuda") * 0.5 + 0.5)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)[:L]
    )
    sf = sf.contiguous()
    pool = 8 if routing == "few" else experts
    ids = (
        torch.rand(n, pool, generator=g, device="cuda")
        .topk(TOPK, dim=1)
        .indices.to(torch.int32)[:L]
        .contiguous()
    )
    sc = (
        (torch.rand(n, TOPK, generator=g, device="cuda") + 0.05).to(torch.bfloat16)[:L].contiguous()
    )
    if inject and L:
        xw = x.view(torch.int32)
        xw[:, ::37] = torch.iinfo(torch.int32).min  # NVFP4 words "+0 x 7, -0" -> arrive as 0
        sw = sf.view(torch.int32)
        sw[::3, 5] = torch.iinfo(
            torch.int32
        ).min  # a fourth e4m3 scale of -0 (never from the quantizer)
    return [x, sf, ids, sc]


def rmax_of(tokens):
    return 32 if tokens == "uneven" else int(tokens)


def L_of(tokens):
    return 19 if tokens == "uneven" else int(tokens)


# ----------------------------------------------------------------------------------------------- envelopes


def test_the_launches_refuse_outside_their_envelope():
    r = OneRank()
    lib = r.lib
    a = lib.DispatchArgs()
    (
        a.ep,
        a.me,
        a.L,
        a.rmax,
        a.ep_base,
        a.ep_rem,
        a.nloc,
        a.loc_off,
        a.tile_log2,
        a.par,
        a.trig_mode,
    ) = (1, 0, 4, 4, 32, 0, 32, 0, 5, 0, 1)
    s = r.stream()
    for field, bad in (
        ("rmax", 257),
        ("ep", 9),
        ("L", 5),
        ("par", 2),
        ("nloc", 64),
        ("ep_rem", 1),
        ("loc_off", 3),
    ):
        old = getattr(a, field)
        setattr(a, field, bad)
        if field == "nloc":
            a.ep_base = 64
        assert lib.lib.dep8_a2a_stack_dispatch(ctypes.byref(a), 1, s) < 0, field
        setattr(a, field, old)
        a.ep_base = 32
    f = lib.FinalizeArgs()
    f.ep, f.rmax, f.par, f.trig_mode, f.out, f.g2_rows = 1, 4, 0, 0, 0, 1
    assert lib.lib.dep8_a2a_stack_finalize(ctypes.byref(f), 0, 1, s) < 0, "local mode without out"
    f.rmax = 257
    assert lib.lib.dep8_a2a_stack_finalize(ctypes.byref(f), 1, 1, s) < 0, "rmax"
    c = lib.CombineArgs()
    c.ep, c.rmax, c.L, c.hidden, c.split, c.out = 1, 4, 0, 4096, 3, 0
    assert lib.lib.dep8_a2a_stack_combine(ctypes.byref(c), 1, s) < 0, "split 3"
    c.split, c.hidden = 4, 4100
    assert lib.lib.dep8_a2a_stack_combine(ctypes.byref(c), 1, s) < 0, "hidden"
    c.hidden, c.L = 4096, 2
    assert lib.lib.dep8_a2a_stack_combine(ctypes.byref(c), 1, s) < 0, "rows without out"
    torch.cuda.synchronize()
    assert r.non_sentinel() == (0, 0), "a refused launch touched the regions"


# ----------------------------------------------------------------------------------------------- finalize


def _finalize_set(kind, seed, g2_rows=2048, rows=512):
    g = torch.Generator(device="cuda").manual_seed(seed)
    dev = "cuda"
    if kind == "edge":
        kind = ("wide", "tiny", "zeros_nan", "bits")[seed % 4]
    if kind == "normal":
        x = torch.randn(g2_rows, HID, device=dev, generator=g)
    elif kind == "wide":
        x = torch.exp(torch.rand(g2_rows, HID, device=dev, generator=g) * 24 - 12) * torch.sign(
            torch.randn(g2_rows, HID, device=dev, generator=g)
        )
    elif kind == "tiny":
        x = torch.randn(g2_rows, HID, device=dev, generator=g) * 1e-22
    elif kind == "tinier":
        x = torch.randn(g2_rows, HID, device=dev, generator=g) * 1e-30
    elif kind == "huge":
        x = torch.randn(g2_rows, HID, device=dev, generator=g) * 1e18
    elif kind == "rowscale":
        x = torch.randn(g2_rows, HID, device=dev, generator=g) * torch.exp(
            torch.rand(g2_rows, 1, device=dev, generator=g) * 80 - 40
        )
    elif kind == "zeros_nan":
        x = torch.randn(g2_rows, HID, device=dev, generator=g)
        x[::7] = 0
        x[3::11, ::97] = float("nan")
        x[5::13, 1::89] = float("inf")
    if kind == "bits":
        g2 = (
            torch.randint(0, 65536, (g2_rows, HID), device=dev, generator=g, dtype=torch.int32)
            .to(torch.int16)
            .view(torch.bfloat16)
        )
    else:
        g2 = x.to(torch.bfloat16)
    e2p = torch.randint(0, g2_rows, (rows, 8), device=dev, generator=g, dtype=torch.int32)
    keep = torch.rand(rows, 8, device=dev, generator=g) < 0.45
    keep[::9] = True
    keep[4::9] = False
    e2p = torch.where(keep, e2p, torch.full_like(e2p, -1))
    w = torch.rand(rows, 8, device=dev, generator=g).to(torch.bfloat16)
    w[2::17, 3] = 0
    nw = torch.randn(HID, device=dev, generator=g) * 0.1
    nw[::301] = -1.0  # gain exactly 0
    return g2.contiguous(), e2p.contiguous(), w.contiguous(), nw.to(torch.bfloat16).contiguous()


def _push_local(g2, e2p, w, nw, eps, rows):
    ep, rmax = (8, rows // 8) if rows % 8 == 0 and rows // 8 <= 256 else (1, rows)
    out = torch.full((rows, HID), 7.0, dtype=torch.bfloat16, device="cuda")
    finalize_push(g2, g2.shape[0], e2p, w, nw, eps, out, None, None, 0, ep, rmax, 0, False)
    return out


def _served(g2, e2p, w, nw, eps, rows, kernel):
    out = torch.empty((rows, HID), dtype=torch.bfloat16, device="cuda")
    return finalize_bf16(g2, e2p, w, nw, eps, out, kernel, 4, False)


@pytest.mark.parametrize("cell", finalize_push.CELLS, ids=lambda c: c.why)
def test_finalize_push_cells_are_the_sparse_finalize_bitwise(cell):
    rows = cell.spec["rows"]
    g2, e2p, w, nw = _finalize_set(cell.spec.get("values", "normal"), rows, rows=rows)
    if cell.spec.get("pad_rows"):
        e2p[1::5] = -1
    for eps in (1e-5, 1e-6):
        out = _push_local(g2, e2p, w, nw, eps, rows)
        assert ndiff(out, _served(g2, e2p, w, nw, eps, rows, "sparse")) == 0
        if rows <= finalize_module.HOISTED_MAX_ROWS:
            assert ndiff(out, _served(g2, e2p, w, nw, eps, rows, "hoisted")) == 0
        if "values" not in cell.spec:
            ref = finalize_push.reference(
                g2, g2.shape[0], e2p, w, nw, eps, out, None, None, 0, 1, rows, 0, False
            )
            err = (out.float() - ref.float()).abs().max()
            assert float(err) <= 2.0**-6 * max(1.0, float(ref.float().abs().max())), (
                "far from the FP64 reference"
            )


def test_finalize_push_diag_106496_rows_is_the_sparse_finalize_bitwise():
    """The diag sizes: 13 repetitions x 8 kinds x 2 eps x 512 rows."""
    kinds = ["normal", "wide", "tiny", "tinier", "huge", "rowscale", "bits", "zeros_nan"]
    total, bad = 0, {}
    for rep in range(13):
        for ki, kind in enumerate(kinds):
            for eps in (1e-5, 1e-6):
                g2, e2p, w, nw = _finalize_set(kind, 1000 * rep + 10 * ki + (eps == 1e-6))
                out = _push_local(g2, e2p, w, nw, eps, 512)
                d = ndiff(out, _served(g2, e2p, w, nw, eps, 512, "hoisted"))
                d += ndiff(out, _served(g2, e2p, w, nw, eps, 512, "sparse"))
                if d:
                    bad[f"{kind}/{rep}/{eps}"] = d
                total += 512
    assert total == 106_496
    assert not bad, f"finalize_push differs from finalize_bf16 on {bad}"


# ----------------------------------------------------------------------------------------------- dispatch


@pytest.mark.parametrize("cell", a2a_stack_dispatch.CELLS, ids=lambda c: c.why)
def test_dispatch_cells_on_one_rank(cell):
    """One rank: every routed row of every token lands in row c with canonical words, ids -1 elsewhere, and the
    routing metadata is the reference's; the chunks the round consumed are reset by the finalize afterwards."""
    tokens, routing = cell.spec["tokens"], cell.spec["routing"]
    L, rmax = L_of(tokens), rmax_of(tokens)
    r = OneRank()
    payloads = payloads_of(
        L,
        "few" if routing == "one_rank" else "uniform",
        hash(cell.why) % 2**31,
        inject=cell.spec.get("inject_sentinel", False),
    )
    tile = tactic_for(rmax)[0]
    par = r.dispatch(payloads, rmax, tile)
    torch.cuda.synchronize()
    ref = a2a_stack_dispatch.reference([payloads[2]], [payloads], 1, EXPERTS1, rmax, tile)
    v = r.lx_views(par, rmax)
    routed = ref["routed"][0]
    for key, p in (("x", 0), ("sf", 1), ("ids", 2), ("sc", 3)):
        got = v[key].cpu().view(torch.uint8).view(rmax, -1)[routed]
        want = ref["rows"][0][p].view(torch.uint8).view(rmax, -1)[routed]
        assert torch.equal(got, want), key
    assert torch.equal(v["ids"].cpu(), ref["ids"][0])
    meta = ref["meta"][0]
    e2p, p2t, cta_b, cta_m, nonexit, perm = (t.cpu() for t in r.meta)
    assert torch.equal(e2p[: rmax * 8].view(rmax, 8), meta["e2p"])
    assert all(int(p2t[p]) == row for p, row in meta["p2t"].items())
    n = int(meta["num_nonexit"])
    assert int(nonexit) == n and int(perm) == meta["perm_size"]
    assert torch.equal(cta_b[:n], meta["cta_batch"]) and torch.equal(cta_m[:n], meta["cta_mnlim"])
    tt, ts = r.topk(L)
    assert torch.equal(tt.cpu(), ref["topk_target"][0]) and torch.equal(
        ts.cpu(), ref["topk_send"][0]
    )
    if cell.spec.get("inject_sentinel"):
        sent = payloads[0].view(torch.int32) == torch.iinfo(torch.int32).min
        assert int(sent.sum()) > 0 and int((v["x"].view(torch.int32)[:L][sent]).abs().sum()) == 0


# ----------------------------------------------------------------------------------------------- experts


class Weights:
    """32 local experts of synthetic NVFP4 weights and the catalog op's arguments."""

    def __init__(self, seed=11, experts=256, local_offset=0, nloc=32):
        g = torch.Generator(device="cuda").manual_seed(seed)
        self.w1 = torch.randint(
            0, 256, (nloc, 2 * INTER, HID // 2), dtype=torch.uint8, device="cuda", generator=g
        )
        self.s1 = (
            torch.rand(nloc, 2 * INTER, HID // 16, device="cuda", generator=g) * 0.5 + 0.5
        ).to(torch.float8_e4m3fn)
        self.w2 = torch.randint(
            0, 256, (nloc, HID, INTER // 2), dtype=torch.uint8, device="cuda", generator=g
        )
        self.s2 = (torch.rand(nloc, HID, INTER // 16, device="cuda", generator=g) * 0.5 + 0.5).to(
            torch.float8_e4m3fn
        )
        o = torch.full((nloc,), 1e-3, device="cuda")
        self.arguments = dict(
            gemm1_weights=self.w1,
            gemm1_weights_scale=self.s1,
            gemm1_bias=None,
            gemm1_alpha=None,
            gemm1_beta=None,
            gemm1_clamp_limit=None,
            gemm2_weights=self.w2,
            gemm2_weights_scale=self.s2,
            gemm2_bias=None,
            output1_scale_scalar=o,
            output1_scale_gate_scalar=o,
            output2_scale_scalar=o,
            num_experts=experts,
            intermediate_size=INTER,
            local_expert_offset=local_offset,
            local_num_experts=nloc,
            routing_method_type=1,
            act_type=0,
            tune_max_num_tokens=8192,
            use_dp=True,
        )


def _metadata_tensors(meta, rows, sizes):
    e2p = meta["e2p"].reshape(-1).cuda()
    p2t = torch.full((max(sizes[3], 1),), 0, dtype=torch.int32)
    for p, row in meta["p2t"].items():
        p2t[p] = row
    n = int(meta["num_nonexit"])
    cta_b = torch.zeros(max(sizes[4], 1), dtype=torch.int32)
    cta_m = torch.zeros(max(sizes[4], 1), dtype=torch.int32)
    cta_b[:n], cta_m[:n] = meta["cta_batch"], meta["cta_mnlim"]
    return (
        e2p,
        p2t.cuda(),
        cta_b.cuda(),
        cta_m.cuda(),
        torch.tensor([n], dtype=torch.int32, device="cuda"),
        torch.tensor([meta["perm_size"]], dtype=torch.int32, device="cuda"),
    )


def _buffers(sizes):
    return {
        name: torch.zeros(max(sizes[index], 16), dtype=torch.uint8, device="cuda")
        for name, (index, _) in experts_module.BUFFERS.items()
    }


@pytest.mark.parametrize("cell", prerouted_experts.CELLS, ids=lambda c: c.why)
def test_prerouted_experts_cells_are_the_catalog_op_bitwise(cell):
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.comm.a2a_stack_dispatch import (  # noqa: E501
        routing_metadata,
    )

    rows = cell.spec["rows"]
    routing = cell.spec.get("routing", "uniform")
    wts = Weights()
    g = torch.Generator(device="cuda").manual_seed(rows)
    x = torch.randint(0, 256, (rows, 2048), generator=g, device="cuda", dtype=torch.uint8)
    sf = (
        (torch.rand(rows, 256, generator=g, device="cuda") * 0.5 + 0.5)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
    )
    pool = 32 if routing == "one_rank" else 256
    ids = (
        torch.rand(rows, pool, generator=g, device="cuda")
        .topk(TOPK, dim=1)
        .indices.to(torch.int32)
        .contiguous()
    )
    if routing == "sparse":  # two rows in three with no local expert at all
        far = (
            torch.rand(rows, 224, generator=g, device="cuda")
            .topk(TOPK, dim=1)
            .indices.to(torch.int32)
            + 32
        )
        ids = torch.where(
            torch.arange(rows, device="cuda")[:, None] % 3 == 0, ids, far
        ).contiguous()
    sc = (torch.rand(rows, TOPK, generator=g, device="cuda") + 0.05).to(torch.bfloat16)
    lib = moe_library.library()
    tile, config = tactic_for(rows // 8)
    sizes = lib.sizes(tile, 0, rows, 8, HID, INTER, 256, 0, 32, config)
    meta = routing_metadata(ids, 0, 32, tile)
    metadata = _metadata_tensors(meta, rows, sizes)
    buffers = _buffers(sizes)
    g2 = prerouted_experts(
        x,
        sf.reshape(-1),
        ids,
        sc,
        metadata,
        wts.arguments,
        tile,
        config,
        buffers,
        max(sizes[1], sizes[2]),
        sizes[2],
    )
    ref_g2, ref_e2p = prerouted_experts.reference(
        x,
        sf,
        ids,
        sc,
        metadata,
        wts.arguments,
        tile,
        config,
        buffers,
        max(sizes[1], sizes[2]),
        sizes[2],
    )
    torch.cuda.synchronize()
    ref_rows = ref_g2.view(-1, HID).shape[0]
    mine, theirs = metadata[0].view(rows, 8).long(), ref_e2p.view(rows, 8).long()
    local = mine >= 0
    assert torch.equal(local, (theirs >= 0) & (theirs < ref_rows)), (
        "the two routings disagree on which slots are local"
    )
    got = g2[mine.clamp(min=0)][local]
    want = ref_g2.view(-1, HID)[theirs.clamp(min=0)][local]
    assert int(local.sum()) > 0 and ndiff(got, want) == 0
    # the count fields of the metadata equal the TRTLLM-Gen routing kernel's
    rt = {
        k: torch.zeros(n, dtype=torch.int32, device="cuda")
        for k, n in (
            ("idx", rows * 8),
            ("hist", 512),
            ("perm", 1),
            ("e2p", rows * 8),
            ("p2t", sizes[3]),
            ("tpe", 256),
            ("ctab", sizes[4]),
            ("ctam", sizes[4]),
            ("nne", 1),
        )
    }
    rc = lib.lib.dep8_moe_prerouted_routing(
        lib.runner(tile, 0),
        rows,
        8,
        256,
        0,
        32,
        1,
        ids.data_ptr(),
        sc.data_ptr(),
        rt["idx"].data_ptr(),
        rt["hist"].data_ptr(),
        rt["perm"].data_ptr(),
        rt["e2p"].data_ptr(),
        rt["p2t"].data_ptr(),
        rt["tpe"].data_ptr(),
        rt["ctab"].data_ptr(),
        rt["ctam"].data_ptr(),
        rt["nne"].data_ptr(),
        torch.cuda.current_stream().cuda_stream,
    )
    assert rc == 0
    torch.cuda.synchronize()
    n = int(meta["num_nonexit"])
    assert int(rt["nne"]) == n and int(rt["perm"]) == meta["perm_size"]
    assert torch.equal(rt["ctab"][:n].cpu(), meta["cta_batch"]) and torch.equal(
        rt["ctam"][:n].cpu(), meta["cta_mnlim"]
    )


# ----------------------------------------------------------------------------------------------- whole round


def _round(r, wts, payloads, L, rmax, nw, eps=1e-5, combine=True):
    """One stack round on one rank: dispatch, experts on its metadata, finalize push, combine (``combine=False``:
    the round stops after the finalize push, as an abandoned round does)."""
    lib = moe_library.library()
    tile, config = tactic_for(rmax)
    ok, default = lib.valid(tile, 0, rmax, 8, HID, INTER, 32, config)
    config = config if ok else default  # (one rank: rmax rows; the table's configs are EP8's)
    par = r.dispatch(payloads, rmax, tile)
    v = r.lx_views(par, rmax)
    sizes = lib.sizes(tile, 0, rmax, 8, HID, INTER, EXPERTS1, 0, 32, config)
    if not hasattr(r, "buffers"):  # one persistent set (allocated eagerly, before any capture)
        all_sizes = [
            lib.sizes(t, 0, rm, 8, HID, INTER, EXPERTS1, 0, 32, c)
            for rm in (128, 256)
            for t, c in ((8, 145), (16, 136), (32, 236), (128, 23), (128, 20))
            if lib.valid(t, 0, rm, 8, HID, INTER, 32, c)[0]
        ]
        r.buffers = _buffers([max(column) for column in zip(sizes, *all_sizes)])
    buffers = r.buffers
    g2 = prerouted_experts(
        v["x"],
        v["sf"].reshape(-1),
        v["ids"],
        v["sc"],
        r.meta,
        wts.arguments,
        tile,
        config,
        buffers,
        max(sizes[1], sizes[2]),
        sizes[2],
    )
    finalize_push(
        g2, sizes[2], r.meta[0], v["sc"], nw, eps, None, r.lx, r.hy, 0, 1, rmax, par, True
    )
    if not combine:
        return None, (g2, sizes, (tile, config))
    return r.combine(L, rmax), (g2, sizes, (tile, config))


def _reference_round(wts, payloads, L, rmax, nw, tactic, eps=1e-5):
    """The served chain's kernels on the same rows: the catalog op (its routing), finalize_bf16 (sparse), the stock
    combine tree (one rank: every token's contributions are its own rows)."""
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.comm.a2a_stack_dispatch import (  # noqa: E501
        canonical,
    )

    x = torch.zeros((rmax, 2048), dtype=torch.uint8, device="cuda")
    sf = torch.zeros((rmax, 256), dtype=torch.uint8, device="cuda")
    ids = torch.full((rmax, 8), -1, dtype=torch.int32, device="cuda")
    sc = torch.zeros((rmax, 8), dtype=torch.bfloat16, device="cuda")
    x[:L], sf[:L], ids[:L], sc[:L] = (
        canonical(payloads[0]),
        canonical(payloads[1]),
        payloads[2],
        payloads[3],
    )
    # pad rows (not routed): the op needs ids; distinct ones, their slots dropped below
    ids_run = torch.where(
        ids >= 0, ids, torch.arange(8, dtype=torch.int32, device="cuda")[None, :]
    ).contiguous()
    out = prerouted_experts.reference(
        x, sf, ids_run, sc, None, wts.arguments, tactic[0], tactic[1], None, 0, 0
    )
    e2p = torch.where(ids >= 0, out[1].view(rmax, 8), torch.full_like(ids, -1))
    rows = finalize_bf16(
        out[0].view(-1, HID), e2p.contiguous(), sc, nw, eps, None, "sparse", 4, False
    )
    tt = torch.zeros((L, 8), dtype=torch.int32)
    ts = torch.full((L, 8), -1, dtype=torch.int32)
    ts[:, 0] = torch.arange(L)
    return a2a_stack_combine.reference([rows.cpu()], tt, ts, 0, rmax)


@pytest.mark.parametrize("tokens", [20, 32, 64, 128, "uneven"])
def test_a_whole_round_is_the_served_chain_bitwise_and_leaves_the_regions_clean(tokens):
    L, rmax = L_of(tokens), rmax_of(tokens)
    r = OneRank()
    wts = Weights(experts=EXPERTS1)
    nw = (torch.randn(HID, device="cuda") * 0.1).to(torch.bfloat16)
    payloads = payloads_of(L, "uniform", 5 + L)
    out, (_g2, _sizes, tactic) = _round(r, wts, payloads, L, rmax, nw)
    torch.cuda.synchronize()
    want = _reference_round(wts, payloads, L, rmax, nw, tactic)
    assert ndiff(out.cpu(), want) == 0
    assert r.non_sentinel() == (0, 0), "a completed round left non-sentinel words"


def test_two_rounds_in_a_cuda_graph_replay_like_eager():
    """An even number of rounds per graph (the parity rule): the replay's outputs on new inputs equal eager rounds."""
    L, rmax = 32, 32
    r = OneRank()
    wts = Weights(experts=EXPERTS1)
    nw = (torch.randn(HID, device="cuda") * 0.1).to(torch.bfloat16)
    static = [payloads_of(L, "uniform", 100), payloads_of(L, "uniform", 101)]
    _round(r, wts, static[0], L, rmax, nw)  # warm: buffers, library, runner
    _round(r, wts, static[1], L, rmax, nw)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
        g_out = [_round(r, wts, static[i], L, rmax, nw)[0] for i in range(2)]
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    for salt in (7, 8, 9):
        fresh = [payloads_of(L, "uniform", 1000 * salt + i) for i in range(2)]
        for i in range(2):
            for s_, f_ in zip(static[i], fresh[i]):
                s_.copy_(f_)
        graph.replay()
        torch.cuda.synchronize()
        replayed = [o.clone() for o in g_out]
        eager = [_round(r, wts, fresh[i], L, rmax, nw)[0] for i in range(2)]
        torch.cuda.synchronize()
        assert all(ndiff(a, b) == 0 for a, b in zip(replayed, eager))
    assert r.non_sentinel() == (0, 0)


def test_the_epoch_resync_after_an_abandoned_dispatch_gives_the_next_round_the_host_parity():
    L, rmax = 32, 32
    r = OneRank()
    wts = Weights(experts=EXPERTS1)
    nw = (torch.randn(HID, device="cuda") * 0.1).to(torch.bfloat16)
    r.dispatch(
        payloads_of(L, "uniform", 3), rmax, 32
    )  # round 0 (parity 0), abandoned: no finalize, no combine
    torch.cuda.synchronize()
    r.fill()
    assert r.lib.lib.dep8_a2a_stack_epoch_resync(r.hy.data_ptr(), r.stream()) == 0
    torch.cuda.synchronize()
    ed, ec = (int(v) for v in r.hy[0][:132].view(torch.int32)[[0, 32]].tolist())
    assert (ed, ec) == (1, 2)
    payloads = payloads_of(L, "uniform", 4)
    out, (_g2, _sizes, tactic) = _round(
        r, wts, payloads, L, rmax, nw
    )  # round 1 (parity 1): no trap, correct
    torch.cuda.synchronize()
    assert ndiff(out.cpu(), _reference_round(wts, payloads, L, rmax, nw, tactic)) == 0
    assert r.non_sentinel() == (0, 0)


# ----------------------------------------------------------------------------------------------- abandon realignment


@pytest.fixture
def no_peers(monkeypatch):
    """``StackState.abandon``'s barriers on one rank: the MNNVL communicator replaced by a no-op barrier."""
    from types import SimpleNamespace

    from tensorrt_llm._mnnvl_utils import MnnvlMemory

    monkeypatch.setattr(
        MnnvlMemory, "get_comm", staticmethod(lambda mapping: SimpleNamespace(barrier=lambda: None))
    )


def _as_int32(v):
    return v - (1 << 32) if v >= 1 << 31 else v


@pytest.mark.parametrize(
    "e_d, rounds",
    [
        (1, 1),  # the first round abandoned: E_c 2 -> 4, host 1 -> 2
        (3, 2),  # the second round abandoned: already at the boundary (E_c 4, host 2)
        (
            5,
            5,
        ),  # the abandon-replay position (2 eager + 2 captured + 1 abandoned): E_c 6 -> 8, host 5 -> 6
        (7, 4),  # an even number of dispatches in the interrupted step: unchanged (E_c 8, host 4)
        (
            3,
            5,
        ),  # a capture that raised past its 3rd stack dispatch (host ahead, device not): E_c 4, host 6
        (0x7FFFFFFD, 1),
        (0x7FFFFFFF, 2),  # across the int32 sign bit
        (0xFFFFFFFD, 7),
        (0xFFFFFFFF, 8),  # unsigned wrap-around to 0
    ],
)
def test_the_abandon_realigns_both_counters_to_an_even_round_boundary(no_peers, e_d, rounds):
    r = OneRank()
    r.hy[0][0:4].view(torch.int32).fill_(_as_int32(e_d))
    r.lx[0][:4096].fill_(7)  # stale words: the abandon refills them
    r.rounds = rounds
    torch.cuda.synchronize()
    stack_transport.StackState.abandon(r)
    ed, ec = r.epochs()
    assert ed == e_d, "the abandon does not move E_d"
    assert ec == ((e_d + 4) & ~3) & 0xFFFFFFFF, "E_c: the first multiple of 4 above E_d"
    assert (ec - e_d) & 0xFFFFFFFF in (1, 3) and ec % 4 == 0
    assert r.rounds == rounds + (rounds & 1) and r.rounds % 2 == 0
    assert ((ec + 1) >> 1) & 1 == r.rounds & 1 == 0, (
        "the next dispatch's device parity is the host's, and even"
    )
    assert r.non_sentinel() == (0, 0)


def _capture_two_rounds(r, wts, static, L, rmax, nw):
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
        g_out = [_round(r, wts, static[i], L, rmax, nw)[0] for i in range(2)]
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    return graph, g_out


@pytest.mark.parametrize("abandoned", ["dispatch", "finalize"])
def test_capture_two_rounds_abandon_one_replay_is_bitwise_eager(no_peers, abandoned):
    """The abandon-replay sequence at one rank: two eager rounds, two rounds captured (host 4; device E_c 4), a
    third round abandoned after its dispatch (or after its experts and finalize push) through the transport's
    abandon, then the graph replayed on new inputs: no parity trap, the replay bitwise the eager rounds and the
    served chain's kernels, regions clean, and eager rounds after it as well."""
    L, rmax = 32, 32
    r = OneRank()
    wts = Weights(experts=EXPERTS1)
    nw = (torch.randn(HID, device="cuda") * 0.1).to(torch.bfloat16)
    static = [payloads_of(L, "uniform", 300), payloads_of(L, "uniform", 301)]
    _round(r, wts, static[0], L, rmax, nw)  # warm: buffers, library, runner
    _round(r, wts, static[1], L, rmax, nw)
    torch.cuda.synchronize()
    graph, g_out = _capture_two_rounds(r, wts, static, L, rmax, nw)
    assert r.rounds == 4 and r.epochs() == (3, 4), (
        "captured at an even boundary; the capture moved no epoch"
    )
    lost = payloads_of(L, "few" if abandoned == "finalize" else "uniform", 302)
    if abandoned == "dispatch":
        r.dispatch(lost, rmax, tactic_for(rmax)[0])
    else:
        _round(r, wts, lost, L, rmax, nw, combine=False)
    torch.cuda.synchronize()
    assert r.rounds == 5 and r.epochs()[0] == 5
    stack_transport.StackState.abandon(r)
    assert r.rounds == 6 and r.epochs() == (5, 8), "realigned: one round skipped on both sides"
    assert r.non_sentinel() == (0, 0)
    for salt in (21, 22):
        fresh = [payloads_of(L, "uniform", 1000 * salt + i) for i in range(2)]
        for i in range(2):
            for s_, f_ in zip(static[i], fresh[i]):
                s_.copy_(f_)
        graph.replay()
        torch.cuda.synchronize()
        replayed = [o.clone() for o in g_out]
        eager = [_round(r, wts, fresh[i], L, rmax, nw) for i in range(2)]
        torch.cuda.synchronize()
        for i in range(2):
            assert ndiff(replayed[i], eager[i][0]) == 0, f"salt {salt} round {i}: replay != eager"
            want = _reference_round(wts, fresh[i], L, rmax, nw, eager[i][1][2])
            assert ndiff(replayed[i].cpu(), want) == 0, (
                f"salt {salt} round {i}: replay != the served chain"
            )
        assert r.non_sentinel() == (0, 0)
    assert r.rounds == 10 and r.epochs()[1] % 4 == 0
