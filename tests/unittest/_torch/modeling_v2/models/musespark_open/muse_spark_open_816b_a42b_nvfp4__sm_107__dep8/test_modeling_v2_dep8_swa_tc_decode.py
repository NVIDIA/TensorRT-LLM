# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""swa_tc_decode (gen lever): the sliding-window verify-step FMHA on SwaTcDecodeKernel, on one GB300.

The accuracy gate: on the measured shapes (the roofline bench's construction: B requests of 20,000 + 37 b keys, E4M3
Q / K / V of N(0, 0.7), separate K and V page ids, seed 1 + B) the kernel's relative L2 error against an fp64
attention of the same E4M3 bytes is no worse than the served trtllm-gen kernel's (the call
``FlashInferTrtllmGenFmha.run_generation`` makes, through ``_trtllm_gen_decode``). Plus: edge lengths (window and page
boundaries, short requests), CUDA-graph replays with changing lengths, pages and queries for three batch sizes (each
replay bit for bit an eager launch on the same inputs), the stand-in's launch (bit for bit the kernel's entry), and the
fallbacks -- steps outside the request range and declined calls run the built-in FMHA bit for bit as without the lever.
"""

import importlib
import math
from types import SimpleNamespace

import pytest
import torch

D8 = (
    "tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open."
    "muse_spark_open_816b_a42b_nvfp4__sm_107__dep8"
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="swa_tc_decode is measured on GB300 (sm_103) only",
)

Q, H, KVH, D, P, W = 8, 128, 16, 64, 32, 2048


def _mods():
    fi = importlib.import_module(
        "tensorrt_llm._torch.attention.backends.fmha.flashinfer_trtllm_gen"
    )
    k = importlib.import_module(D8 + ".kernels.swa_tc_decode.kernel")
    a = importlib.import_module(D8 + ".kernels.swa_tc_decode.attention")
    return fi, k, a


class _Case:
    """One sliding-window layer's verify-step call of B requests (``bench_attn.Case`` of the roofline bench)."""

    def __init__(self, lens, seed, copies=2, max_len=0, full=False):
        fi, _, _ = _mods()
        self.fi = fi
        g = torch.Generator(device="cuda")
        g.manual_seed(seed)
        self.B = B = len(lens)
        self.lens = list(lens)
        max_pages = -(-max(max(lens), max_len) // P)
        # the window's pages of each request (``full``: every page of the table, distinct, for any later length)
        firsts = [0 if full else max(L - Q - W + 1, 0) // P for L in lens]
        npages = [max_pages if full else -(-L // P) - f for L, f in zip(lens, firsts)]
        n_used = 2 * sum(npages)
        n_blocks = n_used + 1
        self.pools, self.tables = [], []
        for _ in range(copies):
            pool = torch.empty(n_blocks, KVH, P, D, dtype=torch.float8_e4m3fn, device="cuda")
            flat = pool.view(n_blocks, -1)
            step = max(1, (1 << 28) // flat.shape[1])
            for s0 in range(0, n_blocks, step):
                s1 = min(n_blocks, s0 + step)
                flat[s0:s1] = (
                    torch.randn(s1 - s0, flat.shape[1], device="cuda", generator=g) * 0.7
                ).to(torch.float8_e4m3fn)
            bt = torch.full((B, 2, max_pages), n_used, dtype=torch.int32, device="cuda")
            perm = torch.randperm(n_used, device="cuda", generator=g).to(torch.int32)
            nxt = 0
            for b in range(B):
                n = npages[b]
                bt[b, 0, firsts[b] : firsts[b] + n] = perm[nxt : nxt + n]
                bt[b, 1, firsts[b] : firsts[b] + n] = perm[nxt + n : nxt + 2 * n]
                nxt += 2 * n
            self.pools.append(pool)
            self.tables.append(bt)
        self.seq_lens = torch.tensor(lens, dtype=torch.int32, device="cuda")
        self.q = (torch.randn(B * Q, H, D, device="cuda", generator=g) * 0.7).to(
            torch.float8_e4m3fn
        )
        raw = 1.0 / math.sqrt(D)
        self.bmm1 = torch.tensor([raw, raw * math.log2(math.e)], dtype=torch.float32, device="cuda")
        self.bmm2 = torch.tensor([1.0], dtype=torch.float32, device="cuda")
        self.ws = torch.zeros(256 << 20, dtype=torch.uint8, device="cuda")
        sm = torch.cuda.get_device_properties(0).multi_processor_count
        self.counters = torch.zeros(
            fi._get_multi_ctas_kv_counter_size(H, 64, sm * fi._DECODE_SM_SCALE_MAX),
            dtype=torch.uint8,
            device="cuda",
        )

    def out(self):
        return torch.empty(self.B * Q, H, D, dtype=torch.bfloat16, device="cuda")

    def kwargs(self, out, c=0):
        """The decode FMHA call's keyword arguments, as ``run_generation`` passes them."""
        return dict(
            query=self.q,
            kv_cache=(self.pools[c], self.pools[c]),
            workspace_buffer=self.ws,
            block_tables=self.tables[c],
            seq_lens=self.seq_lens,
            max_seq_len=max(self.lens),
            bmm1_scale=self.bmm1,
            bmm2_scale=self.bmm2,
            window_left=W - 1,
            out=out,
            sinks=None,
            kv_layout="HND",
            enable_pdl=True,
            backend="trtllm-gen",
            q_len_per_req=Q,
            max_q_len=None,
            cum_seq_lens_q=None,
            kv_cache_sf=None,
            uses_shared_paged_kv_idx=False,
            bmm1_scale_log2=self.bmm1.narrow(0, 1, 1),
            multi_ctas_kv_counter_buffer=self.counters,
        )

    def served(self, c=0, **override):
        out = self.out()
        self.fi._trtllm_gen_decode(1, **{**self.kwargs(out, c), **override})
        torch.cuda.synchronize()
        return out

    def mine(self, c=0, out=None):
        _, k, _ = _mods()
        out = self.out() if out is None else out
        k.swa_tc_decode(
            self.q, self.pools[c], self.tables[c], self.seq_lens, self.bmm1, self.bmm2, out
        )
        torch.cuda.synchronize()
        return out

    def reference(self, c=0):
        """fp64 attention of copy ``c`` at the live lengths (rows without a key in their window: 0)."""
        pool, bt = self.pools[c], self.tables[c]
        lens = [int(x) for x in self.seq_lens.tolist()]
        ref = torch.zeros(self.B * Q, H, D, dtype=torch.float64, device="cuda")
        qf = self.q.to(torch.float64)
        for b, L in enumerate(lens):
            keys = torch.arange(max(L - Q - W + 1, 0), L, device="cuda")
            kk = pool[bt[b, 0, keys // P].long(), :, keys % P].to(torch.float64)
            vv = pool[bt[b, 1, keys // P].long(), :, keys % P].to(torch.float64)
            for r in range(Q):
                pos = L - Q + r
                m = (keys <= pos) & (keys > pos - W)
                if not bool(m.any()):
                    continue
                qq = qf[b * Q + r].view(KVH, H // KVH, D)
                s = torch.einsum("hgd,nhd->hgn", qq, kk) * float(self.bmm1[0])
                s = s.masked_fill(~m.view(1, 1, -1), float("-inf"))
                ref[b * Q + r] = torch.einsum("hgn,nhd->hgd", torch.softmax(s, dim=-1), vv).reshape(
                    H, D
                )
        return ref


def _rel_l2(out, ref):
    return float((out.double() - ref).norm() / ref.norm())


def _gate(B):
    case = _Case([20000 + 37 * b for b in range(B)], seed=1 + B)
    ref = case.reference()
    served, mine = case.served(), case.mine()
    assert torch.isfinite(mine.float()).all()
    assert torch.equal(case.mine(), mine), "deterministic"
    return _rel_l2(served, ref), _rel_l2(mine, ref)


@pytest.mark.parametrize("B", [22, 24, 26, 28, 30, 32])
def test_error_vs_fp64_no_worse_than_the_served_kernel(B):
    """The gate, at every batch of the lever's default range (the roofline bench's shapes)."""
    e_served, e_mine = _gate(B)
    assert e_mine <= e_served, f"B={B}: rel L2 {e_mine:.6e} vs served {e_served:.6e}"


@pytest.mark.parametrize("B", [34, 36, 38, 39, 40])
def test_error_vs_fp64_above_the_default_range(B):
    """The batches ``MUSESPARK_OPEN_DEP8_SWA_TC_MAX_REQUESTS`` can add: measured 0.007..0.056 % above the served
    kernel's error at 34, 36, 38 and 40 requests (below it at 39); held to 0.1 %."""
    e_served, e_mine = _gate(B)
    assert e_mine <= e_served * 1.001, f"B={B}: rel L2 {e_mine:.6e} vs served {e_served:.6e}"


def _poison_outside_the_windows(case):
    """The bytes of the pages read that no row's window holds: K NaN and V 448 (the E4M3 maximum) before the first
    in-window key of the request's first row, K and V NaN at and past ``L`` in the last page."""
    pool = case.pools[0].view(torch.uint8)
    bt = case.tables[0]
    for b, L in enumerate(case.lens):
        lo = max(L - Q - W + 1, 0)
        for keys, v_byte in (
            (torch.arange(lo // P * P, lo, device="cuda"), 0x7E),
            (torch.arange(L, -(-L // P) * P, device="cuda"), 0x7F),
        ):
            if keys.numel():
                pool[bt[b, 0, keys // P].long(), :, keys % P] = 0x7F
                pool[bt[b, 1, keys // P].long(), :, keys % P] = v_byte


def test_edge_lengths():
    """Window and page boundaries, sequences shorter than the window, rows without a key (L < 8: zeros), and the
    bytes outside every window: the result does not change by a bit when they are NaN or huge."""
    lens = [
        5,
        8,
        9,
        31,
        32,
        33,
        40,
        63,
        64,
        65,
        100,
        1000,
        2047,
        2048,
        2055,
        2056,
        2057,
        2088,
        2100,
        4095,
        4096,
        5000,
        20001,
        20031,
    ]
    case = _Case(lens, seed=7, copies=1)
    ref = case.reference()
    served, mine = case.served(), case.mine()
    assert torch.isfinite(mine.float()).all()
    assert torch.equal(mine[:3].float(), torch.zeros_like(mine[:3].float())), (
        "rows 0..2 of L=5 attend no key"
    )
    keep = torch.ones(len(lens) * Q, dtype=torch.bool, device="cuda")
    keep[:Q] = False  # the L=5 request: the served kernel's rows without a key are not compared
    e_served, e_mine = _rel_l2(served[keep], ref[keep]), _rel_l2(mine[keep], ref[keep])
    assert e_mine <= e_served * 1.01, f"rel L2 {e_mine:.6e} vs served {e_served:.6e}"
    _poison_outside_the_windows(case)
    assert torch.equal(case.mine(), mine)


def test_graph_replays_follow_lengths_pages_and_queries_over_batch_changes():
    """Graphs captured at 22, 30 and 38 requests, replayed in turn over rounds of new lengths (grown by 8 like a
    decode step, then shuffled), permuted pages and new queries: each replay is an eager launch bit for bit, and its
    error stays the served kernel's."""
    _, k, _ = _mods()
    cases, graphs, outs = [], [], []
    for B in (22, 30, 38):
        case = _Case(
            [12000 + 211 * b for b in range(B)],
            seed=100 + B,
            copies=1,
            max_len=12000 + 211 * B + 64,
            full=True,
        )
        k.precompile(torch.cuda.current_device(), True)
        out = case.mine()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            k.swa_tc_decode(
                case.q, case.pools[0], case.tables[0], case.seq_lens, case.bmm1, case.bmm2, out
            )
        cases.append(case)
        graphs.append(graph)
        outs.append(out)
    g = torch.Generator(device="cuda")
    g.manual_seed(3)
    for rnd in range(3):
        for case, graph, out in zip(cases, graphs, outs):
            lens = (
                case.seq_lens + 8
                if rnd == 0
                else case.seq_lens[torch.randperm(case.B, device="cuda", generator=g)]
            )
            if rnd == 2:
                lens = lens - (torch.arange(case.B, device="cuda", dtype=torch.int32) % 5) * 1000
            case.seq_lens.copy_(lens)
            bt = case.tables[0]
            perm = torch.randperm(case.pools[0].shape[0], device="cuda", generator=g).to(
                torch.int32
            )
            bt.copy_(perm[bt.long()])
            case.q.copy_(
                (torch.randn(case.q.shape, device="cuda", generator=g) * 0.7).to(
                    torch.float8_e4m3fn
                )
            )
            graph.replay()
            torch.cuda.synchronize()
            case.lens = [int(x) for x in case.seq_lens.tolist()]
            eager = case.mine()
            assert torch.equal(out, eager), f"B={case.B} round {rnd}"
            ref = case.reference()
            assert _rel_l2(out, ref) <= _rel_l2(case.served(), ref) * 1.01, (
                f"B={case.B} round {rnd}"
            )


def _taken(B):
    return SimpleNamespace(num_contexts=0, num_seqs=B, beam_width=1)


def test_takes_the_request_range_of_pure_decode_steps_only():
    _, _, a = _mods()
    layer = a.LayerSwaDecode()
    assert (a.MIN_REQUESTS, a.MAX_REQUESTS, a.MAX_REQUESTS_LIMIT) == (22, 32, 40)
    assert [B for B in range(1, 48) if layer.takes(_taken(B))] == list(range(22, 33))
    assert [B for B in range(1, 48) if a.LayerSwaDecode(max_requests=40).takes(_taken(B))] == list(
        range(22, 41)
    )
    assert not layer.takes(SimpleNamespace(num_contexts=1, num_seqs=30, beam_width=1))
    assert not layer.takes(SimpleNamespace(num_contexts=0, num_seqs=30, beam_width=2))


def test_the_stand_in_launches_the_kernel_on_the_call_arguments():
    fi, _, a = _mods()
    case = _Case([20000 + 37 * b for b in range(24)], seed=25, copies=1)
    direct = case.mine()
    out = case.out()
    launched = a.CENSUS.launched
    with a.LayerSwaDecode().around(None, _taken(24)):
        assert type(fi.flashinfer).__name__ == "_FlashinferStandIn"
        fi._trtllm_gen_decode(1, **case.kwargs(out))
    torch.cuda.synchronize()
    assert a.CENSUS.launched == launched + 1
    assert torch.equal(out, direct)
    assert "swa_tc_decode engagement on this rank (t): calls=" in a.CENSUS.line("t")


@pytest.mark.parametrize("B", [21, 33])
def test_steps_outside_the_range_run_the_builtin_call_unchanged(B):
    fi, _, a = _mods()
    case = _Case([9000 + 37 * b for b in range(B)], seed=B, copies=1)
    builtin = case.served()
    real = fi.flashinfer
    calls = a.CENSUS.calls
    out = case.out()
    with a.LayerSwaDecode().around(None, _taken(B)):
        assert fi.flashinfer is real
        fi._trtllm_gen_decode(1, **case.kwargs(out))
    torch.cuda.synchronize()
    assert a.CENSUS.calls == calls
    assert torch.equal(out, builtin)


@pytest.mark.parametrize(
    "variant",
    ["another window", "no fp32 device FMHA scales", "positional arguments", "a second call"],
)
def test_declined_calls_run_the_builtin_fmha_bit_for_bit(variant):
    fi, _, a = _mods()
    case = _Case([20000 + 37 * b for b in range(24)], seed=11, copies=1)
    override = {}
    if variant == "another window":
        override = dict(window_left=1023)
    elif variant == "no fp32 device FMHA scales":
        override = dict(bmm1_scale=float(case.bmm1[0]), bmm2_scale=1.0, bmm1_scale_log2=None)
    builtin = case.served(**override)
    assert torch.equal(case.served(**override), builtin), "the built-in FMHA is deterministic"
    out = case.out()
    fallbacks, launched = dict(a.CENSUS.fallbacks), a.CENSUS.launched
    with a.LayerSwaDecode().around(None, _taken(24)):
        kw = {**case.kwargs(out), **override}
        if variant == "positional arguments":
            query = kw.pop("query")
            fi.flashinfer.decode.trtllm_batch_decode_with_kv_cache(query, **kw)
        elif variant == "a second call":
            fi._trtllm_gen_decode(1, **{**kw, "out": case.out()})
            fi._trtllm_gen_decode(1, **kw)
        else:
            fi._trtllm_gen_decode(1, **kw)
    torch.cuda.synchronize()
    assert torch.equal(out, builtin)
    if (
        variant == "a second call"
    ):  # the census counts the call as launched (its first FMHA call was the kernel)
        assert a.CENSUS.launched == launched + 1
    else:
        assert a.CENSUS.fallbacks.get(variant, 0) == fallbacks.get(variant, 0) + 1


def test_a_capture_without_the_build_runs_the_builtin_fmha(monkeypatch):
    fi, k, a = _mods()
    case = _Case([20000 + 37 * b for b in range(24)], seed=12, copies=1)
    builtin = case.served()
    monkeypatch.setattr(k, "_compiled_keys", set())
    out = case.out()
    graph = torch.cuda.CUDAGraph()
    fallbacks = a.CENSUS.fallbacks.get("not compiled before this capture", 0)
    with torch.cuda.graph(graph):
        with a.LayerSwaDecode().around(None, _taken(24)):
            fi._trtllm_gen_decode(1, **case.kwargs(out))
    graph.replay()
    torch.cuda.synchronize()
    assert a.CENSUS.fallbacks["not compiled before this capture"] == fallbacks + 1
    assert torch.equal(out, builtin)


def test_the_kernel_name_in_a_trace():
    """What an nsys / torch-profiler trace of a verify step shows on the sliding-window layers with the lever on."""
    from torch.profiler import ProfilerActivity, profile

    case = _Case([20000 + 37 * b for b in range(24)], seed=13, copies=1)
    case.mine()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        case.mine()
    names = {e.key for e in prof.key_averages() if "SwaTcDecodeKernel" in e.key}
    print("swa_tc_decode kernel:", sorted(names))
    assert len(names) == 1


def test_layer_refusal_takes_the_checkpoints_sliding_window_layers():
    _, _, a = _mods()
    swa = dict(
        is_sliding=True,
        attention_window_size=2048,
        num_key_value_heads=16,
        num_heads=128,
        head_dim=64,
    )
    assert a.layer_refusal(SimpleNamespace(**swa)) is None
    assert a.layer_refusal(
        SimpleNamespace(**{**swa, "is_sliding": False, "attention_window_size": None})
    ) == ("a global layer; window None")
    assert (
        a.layer_refusal(SimpleNamespace(**{**swa, "attention_window_size": 4096})) == "window 4096"
    )
    assert a.layer_refusal(
        SimpleNamespace(**{**swa, "num_key_value_heads": 8, "num_heads": 64})
    ) == ("8 KV heads per rank; 64 query heads per rank")
    assert a.device_refusal() is None


def test_decline_names_each_departure_from_the_plain_call():
    _, k, a = _mods()
    case = _Case([3000 + 37 * b for b in range(24)], seed=14, copies=1)
    k.precompile(torch.cuda.current_device(), True)
    out = case.out()
    plain = case.kwargs(out)
    pool, tables = case.pools[0], case.tables[0]
    wide = torch.empty(out.numel() + 8, dtype=torch.bfloat16, device="cuda")
    departures = {
        "other FMHA arguments": dict(extra=None),
        "not one K/V pool": dict(kv_cache=(pool, pool.clone())),
        "another cache view": dict(kv_cache=(pool.view(-1, 8, 32, 128),) * 2),
        "another window": dict(window_left=-1),
        "attention sinks": dict(sinks=torch.zeros(H, device="cuda")),
        "a scaled KV cache": dict(kv_cache_sf=(pool, pool)),
        "another KV layout": dict(kv_layout="NHD"),
        "another backend": dict(backend="xqa"),
        "ragged query lengths": dict(max_q_len=Q),
        "another query length": dict(q_len_per_req=4),
        "shared K/V page ids": dict(uses_shared_paged_kv_idx=True),
        "another query": dict(query=case.q.to(torch.bfloat16)),
        "another batch": dict(
            seq_lens=case.seq_lens[:21], query=case.q[: 21 * Q], out=out[: 21 * Q]
        ),
        "another block table": dict(block_tables=tables[:, :1]),
        "another output": dict(out=out.to(torch.float16)),
        "a misaligned tensor": dict(out=wide[1 : 1 + out.numel()].view(out.shape)),
        "no fp32 device FMHA scales": dict(bmm1_scale=0.125),
    }
    assert a.SwaCall().decline(plain) is None
    for reason, change in departures.items():
        assert a.SwaCall().decline({**plain, **change}) == reason, reason
