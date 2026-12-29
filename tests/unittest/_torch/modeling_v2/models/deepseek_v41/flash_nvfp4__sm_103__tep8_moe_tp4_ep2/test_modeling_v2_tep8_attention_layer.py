# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The tep8 target's attention layers under a CUDA graph, on one GPU: the layers built at world size 1 (attention TP 1:
every head on this rank and no output all-reduce, the same kernels a TP8 rank runs on its eight heads), random weights
and pools as the dep target's attention test. A uniform generation step of the candidate source and its consumer is
warmed up eagerly, captured, and replayed on new inputs: outputs and picks bit for bit the eager layers'.

On SM103 and SM107, one TP8 rank of the TEP16 layout (8 heads, one of two attention replicas) runs a decode step (one
request of six rows) through an owner, its Reuse layer, the candidate source, a consumer and its Reuse layer on the side
streams of the multi-stream graph: replayed, it gives the eager step's outputs and picks bit for bit, and the direct
decode's keys-as-M forms (the main-row image, the ready window rows) give the plain decode's outputs and picks bit for
bit. The target's decode copy plan lands a DSpark step's copies under ``TLLM_DEVICE_COPY_CHECK=1``."""

import contextlib
import dataclasses
import importlib
import itertools
import os
import subprocess
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

TARGET = "tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_nvfp4__sm_103__tep8_moe_tp4_ep2"
SM103 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="sm_103 (GB300)",
)
SM107 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
    reason="sm_107 (VR200)",
)
IS_SM103 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 3)
SM103_OR_SM107 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((10, 3), (10, 7)),
    reason="sm_103 (GB300) or sm_107 (VR200)",
)
att = importlib.import_module(f"{TARGET}.attention")
rope_mod = importlib.import_module(
    "tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_rope"
)
DEV, MAXSEQ = "cuda", 16384
RATIOS = [0, 0] + [2] * 18 + [1] * 20 + [0, 0, 0]
CFG = NS(
    rms_norm_eps=1e-6,
    hidden_size=5120,
    head_dim=512,
    qk_rope_head_dim=64,
    num_attention_heads=64,
    q_lora_rank=1280,
    o_lora_rank=1024,
    o_groups=8,
    sliding_window=128,
    compress_ratios=RATIOS,
    kv_source_layer_ids=[2, 8, 14, 20],
    index_source_layer_ids=[2, 8, 14, 20, 24, 28, 32, 36],
    candidate_source_layer_id=20,
    candidate_block_size=8,
    candidate_topk_blocks=2048,
    index_topk=512,
    index_n_heads=32,
    index_head_dim=128,
)


_COLS = MAXSEQ // 128 + 1  # page-table columns of a request
_MAXREQ = 80  # requests of the widest step below


class _Kvm:
    """Random pools and page tables in which every request owns its pages (a step's row writes never collide); the
    index pages carry sane UE8M0 scales (finite scores without ties), the fp8 rows no NaN bytes."""

    def __init__(self, nreq):
        self.g = torch.Generator(device=DEV).manual_seed(7)
        self.kvm, self.pools, self.tables = NS(max_seq_len=MAXSEQ), {}, {}
        for layer, role in itertools.product(
            (2, 20), ("SWA", "GLOBAL", "INDEX", "COMPRESSOR_KV", "COMPRESSOR_SCORE")
        ):
            self.pool(
                layer, role
            )  # every pool in a fixed order, whatever order (and stream) the layer asks in
        self.swa_tables = torch.stack(
            [self.step_table(layer, "SWA", nreq) for layer in range(len(RATIOS))]
        ).contiguous()

    def pool(self, layer, role):
        r = max(RATIOS[layer], 1)
        pages = _MAXREQ * _COLS
        shape, dt = {
            "SWA": ((pages, 128, 528), torch.uint8),
            "GLOBAL": ((pages, 128 // r, 288), torch.uint8),
            "INDEX": ((pages, 128 // r, 68), torch.uint8),
            "COMPRESSOR_KV": ((pages, 128, 512), torch.float32),
            "COMPRESSOR_SCORE": ((pages, 128, 512), torch.float32),
        }[role]
        key = (role, shape)
        if key not in self.pools:
            if (
                role == "INDEX"
            ):  # native 64-row footer pages: 64 x 64 data bytes, then 64 x 4 UE8M0 scale bytes
                p = torch.randint(0, 256, shape, dtype=dt, device=DEV, generator=self.g)
                scales = p.view(-1, 64 * 68)[:, 64 * 64 :]
                scales.copy_(
                    torch.randint(124, 130, scales.shape, dtype=dt, device=DEV, generator=self.g)
                )
            elif dt == torch.uint8:
                p = torch.randint(0, 100, shape, dtype=dt, device=DEV, generator=self.g)
                tail = {"GLOBAL": (256, 56), "SWA": (512, 120)}[role]
                p[..., tail[0] :] = tail[1]
            else:
                p = torch.randn(shape, device=DEV, generator=self.g)
            self.pools[key] = p
        return self.pools[key]

    def step_table(self, layer, role, nreq):
        # a persistent table per (layer, role, batch), as the engine keeps: plans key on it
        key = (layer, role, nreq)
        if key not in self.tables:
            self.tables[key] = torch.arange(nreq * _COLS, device=DEV, dtype=torch.int32).view(
                nreq, _COLS
            )
        return self.tables[key]


def _gen_ctx(nreq, qlen, uniform=False):
    bases = 3000 + (torch.arange(nreq, device=DEV) * 997) % 12000  # a different history per request
    pos = (bases.repeat_interleave(qlen) + torch.arange(qlen, device=DEV).repeat(nreq)).int()
    rid = torch.arange(nreq, device=DEV).repeat_interleave(qlen)
    cs = pos - (torch.arange(nreq * qlen, device=DEV) % qlen).int()
    rope = {
        0: rope_mod.csa2_rope_table(64, MAXSEQ + 8, 0, 10000.0, 1.0, 32, 1, DEV),
        1: rope_mod.csa2_rope_table(64, MAXSEQ + 8, 65536, 160000.0, 16.0, 32, 1, DEV),
    }
    return att.StepCtx(
        pos=pos,
        rid=rid,
        cs=cs,
        ce=cs + qlen,
        segs=[],
        kvm=_Kvm(nreq),
        rope=rope,
        nreq=nreq,
        paged=True,
        uniform=uniform,
    )


def _layer(L, tp=1, replicas=1):
    torch.manual_seed(L)
    mapping = NS(
        enable_attention_dp=False, world_size=tp * replicas, tp_size=tp, tp_rank=0, pp_size=replicas,
        has_pp=lambda: False,
    )  # fmt: skip
    m = att._Attention(CFG, L, mapping).to(DEV)
    for _, p in m.named_parameters():
        if p.dtype == torch.float8_e4m3fn:
            p.data.copy_(torch.randn(p.shape, device=p.device).to(p.dtype))
        elif p.dtype == torch.uint8:
            p.data.fill_(121)
        elif p.dtype.is_floating_point:
            p.data.normal_(0, 0.02)
    m.attn_sink.data.normal_(0, 1)
    m.wo_a_scale.data.fill_(
        2.0**-6 if m.wo_a_scale.dtype.is_floating_point else 121
    )  # 2^-6, as a multiplier or a UE8M0 code
    for nm in ("q_norm", "kv_norm", "c_norm", "i_knorm"):
        if hasattr(m, nm):
            getattr(m, nm).data.fill_(1.0)
    # the target's load-time weight preparation (fused q_a | kv, swizzled scales)
    m.post_load(sm103=IS_SM103)
    return m


def _uniform_step():
    """SM103: a uniform 16 x 4 generation step of the candidate source and its consumer (layers 20 -> 24)."""
    nreq, qlen = 16, 4
    ctx = _gen_ctx(nreq, qlen, uniform=True)
    layers = [_layer(L) for L in (20, 24)]
    for m in layers:
        m.side_stream = m.weights_stream = m.query_stream = None
    x = torch.empty(nreq * qlen, 5120, device=DEV, dtype=torch.bfloat16)

    def step(captured):
        return [m(x, ctx) for m in layers], ctx.topk.clone()

    def inputs(seed):
        gen = torch.Generator(device=DEV).manual_seed(seed)
        x.copy_(torch.randn(x.shape, device=DEV, generator=gen))

    return step, inputs, lambda: None


def _ll_step():
    """SM107: one TP8 rank of TEP16 runs the six-row LL step through layers 0-3, 20, 24 and 25 on the multi-stream
    graph's side streams; the captured step refreshes its positions on the plans stream (spans on a third), the eager
    one on the model stream, and every replay moves the positions on (the second across a page edge)."""
    nreq, qlen = 1, 6
    x = torch.empty(nreq * qlen, 5120, device=DEV, dtype=torch.bfloat16)
    layers = [_layer(L, tp=8, replicas=2) for L in (0, 1, 2, 3, 20, 24, 25)]
    side, weights, plans, spans = (torch.cuda.Stream() for _ in range(4))
    for m in layers:
        m.side_stream, m.weights_stream = side, weights
    base = _gen_ctx(nreq, qlen, uniform=True)
    fresh = base.pos.clone()  # what the refresh writes into the step's positions
    offsets = torch.arange(qlen, device=DEV, dtype=torch.int32).repeat(nreq)
    offsets = torch.stack((offsets, offsets - qlen))

    def step(captured):
        ctx = dataclasses.replace(base, cache={}, swa=None, topk=None, cands=None)
        ready = None
        if captured:
            plans.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(plans):
                ctx.pos.copy_(fresh)
                refreshed = torch.cuda.Event()
                refreshed.record()
            spans.wait_event(refreshed)
            with torch.cuda.stream(spans):
                ctx.cs, ctx.ce = ctx.pos - offsets
                ready = torch.cuda.Event()
                ready.record()
            ctx.ce.record_stream(plans)
        else:
            ctx.pos.copy_(fresh)
            ctx.cs, ctx.ce = ctx.pos - offsets
        m0 = layers[0]
        att.prefetch_step_plans(
            ctx, m0.sources, m0.ratios, plans, readers=(side, weights), spans_ready=ready
        )
        return [m(x, ctx) for m in layers], ctx.topk

    def inputs(seed):
        gen = torch.Generator(device=DEV).manual_seed(seed)
        x.copy_(torch.randn(x.shape, device=DEV, generator=gen))

    return step, inputs, lambda: fresh.add_(64)


@pytest.mark.parametrize(
    "ll",
    [pytest.param(False, marks=SM103, id="sm103"), pytest.param(True, marks=SM107, id="sm107_ll")],
)
def test_generation_step_cuda_graph_replays_the_eager_layers(ll):
    """The target's whole-layer CUDA graph contract (as the engine captures its decode steps): a generation step,
    warmed up eagerly as the engine does, then captured and replayed on new inputs, gives the eager layers' outputs and
    picks bit for bit."""
    step, inputs, advance = _ll_step() if ll else _uniform_step()
    with contextlib.ExitStack() as modes:
        if ll:
            from tensorrt_llm._torch.modules.linear import flashinfer_mxfp8_decode_graph_capture
            from tensorrt_llm._torch.modules.multi_stream_utils import with_multi_stream

            modes.enter_context(flashinfer_mxfp8_decode_graph_capture())
            modes.enter_context(with_multi_stream(True))
        inputs(3)
        step(False)  # the engine's warm-up: plans, workspaces and kernels built eagerly
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            g_outs, g_picks = step(True)
        for seed in (4, 5, 6):
            inputs(seed)
            advance()
            graph.replay()
            torch.cuda.synchronize()
            outs, picks = step(False)
            torch.cuda.synchronize()
            assert torch.equal(g_picks, picks)
            for got, ref in zip(g_outs, outs):
                assert torch.equal(got, ref)


@SM103_OR_SM107
def test_ll_step_keys_as_m_forms_match_the_plain_decode(monkeypatch):
    """One TP8 rank of the TEP16 layout, six-row step through layers 0, 2, 3, 20, 24, 25: the SM103 or SM107 forms give
    the plain path's outputs and picks bit for bit, on one stream and on the multi-stream graph's side streams."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import reindex_select as rs
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention import (
        csa2_indexer_decode as dec,
    )
    from tensorrt_llm._torch.modules.multi_stream_utils import with_multi_stream

    nreq, qlen = 1, 6
    x = torch.empty(nreq * qlen, 5120, device=DEV, dtype=torch.bfloat16)

    def build(forms):
        layers = [_layer(L, tp=8, replicas=2) for L in (0, 2, 3, 20, 24, 25)]
        side, weights = torch.cuda.Stream(), torch.cuda.Stream()
        for m in layers:
            assert m.hl == 8 and m.deterministic_select
            m.side_stream, m.weights_stream = side, weights
            if not forms:
                # the plain path: no row image, no ready rows, no early store releases, no packed index queries
                m._direct_decode_forms = m._sm103_image = m._sm103_pre_swa = False
                m._fl_early = m._fl_holes = m._reindex_early = m._idxq_pack = False
        return layers

    plans = torch.cuda.Stream()

    def step(layers, base):
        # a step's own context over the same pools; layer 0 joins the window plan only, the first owner the owner plan
        ctx = dataclasses.replace(base, cache={}, swa=None, topk=None, cands=None)
        m0 = layers[0]
        att.prefetch_step_plans(
            ctx, m0.sources, m0.ratios, plans, readers=(m0.side_stream, m0.weights_stream)
        )
        outs = [m0(x, ctx)]
        outs += [m(x, ctx) for m in layers[1:]]
        return outs, ctx.topk.clone()

    def inputs(seed):
        gen = torch.Generator(device=DEV).manual_seed(seed)
        x.copy_(torch.randn(x.shape, device=DEV, generator=gen))

    runs = {}
    capable, fast = dec.csa2_full_logits_capable, rs._sm107_applies
    for forms in (True, False):
        # the plain path scores the index logits with DeepGEMM and selects on the base reindex kernel
        monkeypatch.setattr(
            dec, "csa2_full_logits_capable", capable if forms else (lambda index: False)
        )
        monkeypatch.setattr(rs, "_sm107_applies", fast if forms else (lambda *a: False))
        layers = build(forms)
        assert all((m._direct_decode_forms or m._sm103_image) == forms for m in layers)
        ctx = _gen_ctx(nreq, qlen, uniform=True)
        inputs(3)
        # on one stream, then on the multi-stream graph's side streams, where the late queries and their forms run
        eager = step(layers, ctx)
        torch.cuda.synchronize()
        eager = ([o.clone() for o in eager[0]], eager[1])
        with with_multi_stream(True):
            multi = step(layers, ctx)
        torch.cuda.synchronize()
        assert torch.equal(multi[1], eager[1])
        for got, ref in zip(multi[0], eager[0]):
            assert torch.equal(got, ref)
        runs[forms] = eager
    (outs_on, picks_on), (outs_off, picks_off) = runs[True], runs[False]
    assert torch.equal(picks_on, picks_off)
    for a, b in zip(outs_on, outs_off):
        assert torch.equal(a, b)


_COPY_CHECK = os.environ.get("TLLM_DEVICE_COPY_CHECK") == "1"


@pytest.mark.skipif(not _COPY_CHECK, reason="run under TLLM_DEVICE_COPY_CHECK=1 by the test below")
def test_dspark_step_copies_land_through_the_decode_copy_plan():
    """One DSpark decode step's copies under the target's copy plan, through the engine's own producers: the positions,
    attention lengths and Philox uploads stage into the pack, a CSA2 page-row upload lands before the eager launch
    that reads it, the graph's static inputs stage device to device, and the replay after the flush reads them all."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2.cache_manager import (
        CSA2CacheManager,
        _PageCopySite,
    )
    from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.step_hooks import DECODE_COPY_PLAN
    from tensorrt_llm._torch.pyexecutor import device_copy
    from tensorrt_llm._torch.pyexecutor.cuda_graph_runner import CUDAGraphRunner
    from tensorrt_llm._torch.pyexecutor.device_copy import CopySite, DeviceCopier
    from tensorrt_llm._torch.speculative.interface import _upload_host_values

    assert device_copy.CHECK_MODE
    rows = 6  # one request of six rows, as the LL step
    i32 = dict(dtype=torch.int32, device=DEV)
    ids, static_ids = torch.zeros(rows, **i32), torch.zeros(rows, **i32)
    pos, static_pos = torch.zeros(rows, **i32), torch.zeros(rows, **i32)
    meta = NS(
        num_seqs=1,
        kv_lens_cuda=torch.zeros(8, **i32),
        prompt_lens_cuda=torch.zeros(8, **i32),
        prompt_lens_cpu=torch.zeros(8, dtype=torch.int32),
    )
    rng = [torch.zeros(8, dtype=torch.int64, device=DEV) for _ in range(4)]
    rng_sites = (
        CopySite.SPEC_RNG_REQUEST_SEEDS,
        CopySite.SPEC_RNG_REQUEST_OFFSETS,
        CopySite.SPEC_RNG_SEEDS,
        CopySite.SPEC_RNG_OFFSETS,
    )
    pages = NS(_device_batch_rows=torch.zeros(1, **i32))

    def read():
        lens = (meta.kv_lens_cuda[:1], meta.prompt_lens_cuda[:1])
        return torch.cat([static_ids, static_pos, *lens]).long(), torch.cat([r[:1] for r in rng])

    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = read()
    copier = DeviceCopier(DECODE_COPY_PLAN, torch.device(DEV, torch.cuda.current_device()))
    for step in range(3):
        # the previous step's tokens, on the device
        ids.copy_(torch.arange(rows, dtype=torch.int32) + 10 * step)
        host_pos = torch.arange(rows, dtype=torch.int32) + 100 * step
        meta.prompt_lens_cpu[0] = 50 + step
        host_kv = torch.tensor([200 + step], dtype=torch.int32)
        seeds = [np.array([7 + step + k], dtype=np.int64) for k in range(4)]
        page_rows = torch.arange(4, dtype=torch.int32) + step
        with device_copy.active(copier):
            device_copy.begin()
            device_copy.copy(CopySite.INPUT_POSITION_IDS, pos, host_pos)
            TrtllmAttentionMetadata._upload_prompt_lens_h2d(meta)
            TrtllmAttentionMetadata._upload_kv_lens_h2d(meta, host_kv)
            for buf, value, site in zip(rng, seeds, rng_sites):
                _upload_host_values(buf, value, site=site)
            staged = CSA2CacheManager.upload_for_next_launch(
                pages, page_rows, _PageCopySite.CHANGED_ROWS
            )
            doubled = staged * 2  # the eager launch that reads the page rows
            CUDAGraphRunner._copy_static_input(CopySite.GRAPH_INPUT_IDS, static_ids, ids)
            CUDAGraphRunner._copy_static_input(CopySite.GRAPH_POSITION_IDS, static_pos, pos)
            device_copy.flush()
        graph.replay()
        torch.cuda.synchronize()
        lens = torch.tensor([200 + step, 50 + step])
        expected = torch.cat([ids.cpu().long(), host_pos.long(), lens])
        assert torch.equal(out[0].cpu(), expected)
        assert torch.equal(out[1].cpu(), torch.tensor([7 + step + k for k in range(4)]))
        assert torch.equal(doubled.cpu(), page_rows * 2)


@pytest.mark.skipif(
    not torch.cuda.is_available() or _COPY_CHECK, reason="CUDA, once outside the check"
)
def test_dspark_step_copies_under_the_device_copy_check():
    """The copy-plan step above in a fresh process with TLLM_DEVICE_COPY_CHECK=1, so every check is armed at import."""
    env = dict(os.environ, TLLM_DEVICE_COPY_CHECK="1")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            f"{__file__}::test_dspark_step_copies_land_through_the_decode_copy_plan",
        ],
        capture_output=True,
        text=True,
        env=env,
        timeout=900,
    )
    assert result.returncode == 0, result.stdout[-6000:] + result.stderr[-3000:]
