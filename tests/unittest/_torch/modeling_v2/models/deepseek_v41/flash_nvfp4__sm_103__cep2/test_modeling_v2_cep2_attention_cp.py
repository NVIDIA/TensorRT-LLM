# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Two-rank attention-CP tests of the cep2 target (`flash_nvfp4__sm_103__cep2`).

Covers the context-parallel KV publication across two SM103 ranks (`_Attention.forward`,
`_Attention.publish_global`, `_cp_publish`, `_cp_publish_compressed_only`, `_cp_publish_state`):

* a split long prompt chunk paired with an unsplit odd-length chunk (which leaves an unpaired
  ratio-2 compressor-state row) across SWA-only (layer 0), ratio-2 KV/index owner (layer 2),
  ratio-2 reuse (layer 3) and ratio-1 KV/index/candidate owner (layer 20), plus `publish_global`;
* a chained multi-layer context step (with a 1-row chunk on one rank to cover the one-row packed
  slice stride) followed by a pure decode step, plus verifying mixed context+generation steps fall
  back to replicated execution so generation KV replicas cannot diverge across ranks.

Asserts both ranks hold bit-identical SWA, GLOBAL, INDEX and ratio-2 compressor-state pools after
every layer, and that their outputs match a single-rank unsplit run of the same layers.
"""

import copy
import dataclasses
import importlib
import pickle
import sys
import traceback
from types import SimpleNamespace as NS
from unittest.mock import patch

import cloudpickle
import numpy as np
import pytest
import torch
from mpi4py import MPI

import tensorrt_llm
from tensorrt_llm.mapping import Mapping

cloudpickle.register_pickle_by_value(sys.modules[__name__])
MPI.pickle.__init__(cloudpickle.dumps, cloudpickle.loads, pickle.HIGHEST_PROTOCOL)

pytestmark = [
    pytest.mark.threadleak(enabled=False),
    pytest.mark.skipif(
        not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
        reason="needs SM103",
    ),
]

_CEP2_PKG = "tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_nvfp4__sm_103__cep2"
_ROPE_MOD = "tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_rope"
_MAXSEQ = 4096
_RATIOS = [0, 0] + [2] * 18 + [1] * 20 + [0, 0, 0]
_CFG = NS(
    rms_norm_eps=1e-6,
    hidden_size=5120,
    head_dim=512,
    qk_rope_head_dim=64,
    num_attention_heads=64,
    q_lora_rank=1280,
    o_lora_rank=1024,
    o_groups=8,
    sliding_window=128,
    compress_ratios=_RATIOS,
    kv_source_layer_ids=[2, 8, 14, 20],
    index_source_layer_ids=[2, 8, 14, 20, 24, 28, 32, 36],
    candidate_source_layer_id=20,
    candidate_block_size=8,
    candidate_topk_blocks=64,
    index_topk=64,
    index_n_heads=32,
    index_head_dim=128,
)


class _Kvm:
    """Minimal per-layer KV pools and page tables matching `KvPools`."""

    def __init__(self, nreq: int, device: torch.device, seed: int = 7):
        g = torch.Generator(device=device).manual_seed(seed)
        self.device = device
        self.kvm = NS(max_seq_len=_MAXSEQ)
        self.blocks = _MAXSEQ // 128 + 1
        self.pages = max(64, nreq * self.blocks)
        self.pools: dict[tuple[int, str], torch.Tensor] = {}
        self._g = g
        self.swa_tables = torch.stack(
            [self.step_table(layer, "SWA", nreq) for layer in range(len(_RATIOS))]
        ).contiguous()

    def pool(self, layer: int, role: str) -> torch.Tensor:
        key = (layer, role)
        if key not in self.pools:
            r = max(_RATIOS[layer], 1)
            shape, dt = {
                "SWA": ((self.pages, 128, 528), torch.uint8),
                "GLOBAL": ((max(128, self.pages), 128 // r, 288), torch.uint8),
                "INDEX": ((max(128, self.pages), 128 // r, 68), torch.uint8),
                "COMPRESSOR_KV": ((self.pages, 128, 512), torch.float32),
                "COMPRESSOR_SCORE": ((self.pages, 128, 512), torch.float32),
            }[role]
            if dt == torch.uint8:
                p = torch.randint(0, 100, shape, dtype=dt, device=self.device, generator=self._g)
                if role == "GLOBAL":
                    p[..., 256:] = 56
                if role == "SWA":
                    p[..., 512:] = 120
            else:
                p = torch.randn(shape, device=self.device, generator=self._g)
            self.pools[key] = p
        return self.pools[key]

    def step_table(self, layer: int, role: str, nreq: int) -> torch.Tensor:
        n = self.pool(layer, role).shape[0]
        return (torch.arange(nreq * self.blocks, device=self.device, dtype=torch.int32) % n).view(
            nreq, -1
        )


def _build_layer(att, layer_idx: int, mapping, device: torch.device, cfg=_CFG):
    torch.manual_seed(100 + layer_idx)
    m = att._Attention(cfg, layer_idx, mapping).to(device)
    for p in m.parameters():
        if p.dtype == torch.float8_e4m3fn:
            p.data.copy_(torch.randn(p.shape, device=device).to(p.dtype))
        elif p.dtype == torch.uint8:
            p.data.fill_(121)
        elif p.dtype.is_floating_point:
            p.data.normal_(0, 0.02)
    m.attn_sink.data.normal_(0, 1)
    m.wo_a_scale.data.fill_(2.0**-6)
    for nm in ("q_norm", "kv_norm", "c_norm", "i_knorm"):
        if hasattr(m, nm):
            getattr(m, nm).data.fill_(1.0)
    m.prep_projections(device)
    return m


def _rope(rope_mod, device: torch.device) -> dict[int, torch.Tensor]:
    return {
        0: rope_mod.csa2_rope_table(64, _MAXSEQ + 8, 0, 10000.0, 1.0, 32, 1, device),
        1: rope_mod.csa2_rope_table(64, _MAXSEQ + 8, 65536, 160000.0, 16.0, 32, 1, device),
    }


def _group_tensors(starts, lengths, device: torch.device):
    pos = torch.cat(
        [torch.arange(s, s + L, dtype=torch.int32, device=device) for s, L in zip(starts, lengths)]
    )
    rid = torch.cat(
        [torch.full((L,), r, dtype=torch.int64, device=device) for r, L in enumerate(lengths)]
    )
    cs = torch.cat(
        [torch.full((L,), s, dtype=torch.int32, device=device) for s, L in zip(starts, lengths)]
    )
    ce = torch.cat(
        [torch.full((L,), s + L, dtype=torch.int32, device=device) for s, L in zip(starts, lengths)]
    )
    offs = np.concatenate([[0], np.cumsum(lengths)])
    segs = [
        (int(offs[r]), int(offs[r + 1]), r, int(starts[r] + lengths[r]))
        for r in range(len(lengths))
    ]
    return pos, rid, cs, ce, segs


def _cp_ctx(att, mod, plan, mapping, kvm, rope, device: torch.device):
    entries = plan.local_entries
    nreq = plan.num_requests
    lens = [e.length for e in entries]
    firsts = [e.start for e in entries]
    offs = np.concatenate([[0], np.cumsum(lens)])
    pos = (
        torch.cat(
            [
                torch.arange(e.start, e.start + e.length, dtype=torch.int32, device=device)
                for e in entries
                if e.length
            ]
        )
        if sum(lens)
        else torch.empty(0, dtype=torch.int32, device=device)
    )
    rid = torch.tensor(np.repeat(np.arange(nreq), lens), dtype=torch.int64, device=device)
    cs = torch.tensor(np.repeat(firsts, lens), dtype=torch.int32, device=device)
    ce = torch.tensor(
        np.repeat([s + L for s, L in zip(firsts, lens)], lens), dtype=torch.int32, device=device
    )
    segs = [(int(offs[r]), int(offs[r + 1]), r, firsts[r] + lens[r]) for r in range(nreq)]
    state = mod.ModelingV2Core._cp_state(plan, device)
    ctx_counts = [
        sum(e.length for e in plan.entries[r][: plan.num_contexts]) for r in range(plan.cp_size)
    ]
    ranges = plan.group_row_ranges()
    cp_rows = (
        np.concatenate([np.arange(b, b + L) for b, L in ranges]).astype(np.int64)
        if ranges
        else np.zeros(0, dtype=np.int64)
    )
    return (
        att.StepCtx(
            pos=pos,
            rid=rid,
            cs=cs,
            ce=ce,
            segs=segs,
            kvm=kvm,
            rope=rope,
            nreq=nreq,
            paged=False,
            cp_mapping=mapping,
            cp_counts=ctx_counts,
            cp_state_rows=state["cp_state_rows"],
            cp_state_counts=state["cp_state_counts"],
        ),
        torch.tensor(cp_rows, dtype=torch.int64, device=device),
    )


def _assert_replicas_equal(kvm: _Kvm, checks: list[tuple[int, str]], rank: int) -> None:
    torch.cuda.synchronize()
    comm = MPI.COMM_WORLD
    errors = []
    for layer, role in checks:
        mine = kvm.pool(layer, role).cpu()
        ref = comm.bcast(mine if rank == 0 else None, root=0)
        if not torch.equal(mine, ref):
            errors.append(
                f"rank {rank} replica mismatch at layer={layer} role={role}: "
                f"{(mine != ref).sum().item()} differing elements"
            )
    all_errors = [e for errs in comm.allgather(errors) for e in errs]
    assert not all_errors, "\n".join(all_errors)


def _assert_unpaired_state_equal(
    kvm: _Kvm,
    kvm_ref: _Kvm | None,
    layer: int,
    unpaired: list[tuple[int, int]],
    rank: int,
) -> None:
    """Verify ratio-2 unpaired chunk-end compressor-state rows match bit-for-bit across ranks and
    against the single-rank reference (already-paired state rows are never read by later steps)."""
    if not unpaired:
        return
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_rows_io import (
        csa2_gather_rows,
        csa2_row_addr,
    )

    torch.cuda.synchronize()
    comm = MPI.COMM_WORLD
    rids = torch.tensor([r for r, _ in unpaired], dtype=torch.int64, device=kvm.device)
    poss = torch.tensor([p for _, p in unpaired], dtype=torch.int64, device=kvm.device)
    errors = []
    for role in ("COMPRESSOR_KV", "COMPRESSOR_SCORE"):
        addr = csa2_row_addr(kvm.step_table(layer, role, kvm.swa_tables.shape[1]), rids, poss, 128)
        mine = csa2_gather_rows(kvm.pool(layer, role), addr).cpu()
        ref = comm.bcast(mine if rank == 0 else None, root=0)
        if not torch.equal(mine, ref):
            errors.append(
                f"rank {rank} unpaired state mismatch at layer={layer} role={role}: "
                f"{(mine != ref).sum().item()} differing elements"
            )
        if rank == 0 and kvm_ref is not None:
            ref_addr = csa2_row_addr(
                kvm_ref.step_table(layer, role, kvm_ref.swa_tables.shape[1]), rids, poss, 128
            )
            single = csa2_gather_rows(kvm_ref.pool(layer, role), ref_addr).cpu()
            if not torch.allclose(mine, single, rtol=1e-4, atol=1e-4):
                errors.append(
                    f"unpaired state vs single-rank mismatch at layer={layer} role={role}: "
                    f"max diff {(mine - single).abs().max().item():.5f}"
                )
    all_errors = [e for errs in comm.allgather(errors) for e in errs]
    assert not all_errors, "\n".join(all_errors)


def _assert_close(got: torch.Tensor, ref: torch.Tensor, label: str, max_rel: float = 0.05) -> None:
    assert torch.isfinite(got).all(), f"non-finite output in {label}"
    rel = (got.float() - ref.float()).norm() / ref.float().norm().clamp(min=1e-6)
    assert float(rel) < max_rel, f"{label}: relative L2 error {float(rel):.4f} >= {max_rel}"


def _check_fused_prefix(att, mod, cp_plan, mapping, device: torch.device) -> None:
    """Check the last 1024 rows of a split 256K request against the ordinary packed selector."""
    from _v41_util import check_packed_topk_scores, request_index_pools

    span, chunk = 262144, 1024
    cfg = NS(**{**vars(_CFG), "index_topk": 512})
    with pytest.MonkeyPatch.context() as env:
        env.setenv("TLLM_CSA2_PREFILL_TOPK", "GVR_V2_Fused")
        layer = _build_layer(att, 2, mapping, device, cfg)
        peer = copy.copy(layer)
        att.reserve_gvr_v2([layer, peer], chunk, span)
        assert layer._gvr_v2 is peer._gvr_v2 is None
        env.setenv("TRTLLM_CSA2_DISABLE_SM103_INDEXER", "1")
        att.reserve_gvr_v2([layer, peer], chunk, span + 1)
        assert layer._gvr_v2 is peer._gvr_v2 is None
        env.delenv("TRTLLM_CSA2_DISABLE_SM103_INDEXER")
        att.reserve_gvr_v2([layer, peer], chunk, None)
        assert layer._gvr_v2 is peer._gvr_v2 and layer._gvr_v2.max_keys == 524288
        att.reserve_gvr_v2([layer, peer], chunk, span + 1)
        assert layer._gvr_v2 is peer._gvr_v2 and layer._gvr_v2.max_keys == span // 2
    plan = cp_plan.build_attention_cp_plan(
        [span - chunk],
        [chunk],
        [10],
        [],
        [],
        [],
        cp_size=2,
        cp_rank=mapping.tp_rank,
        min_split_tokens=1024,
        alignment=128,
    )
    pool, table = request_index_pools(2, [span], seed=13)
    # Both ranks have the same complete prefix. Each sees a different causal limit.
    kvm = NS(
        kvm=NS(
            max_seq_len=span + 1,
            batch_intervals_mapped=lambda specs, begin, counts, width, rows: (
                int(begin[0]) == int(rows[0]) == 0 and 0 < int(counts[0]) <= width
            ),
        ),
        pool=lambda layer, role: pool,
        step_table=lambda layer, role, nreq: table,
    )
    ctx, rows = _cp_ctx(att, mod, plan, mapping, kvm, {}, device)
    assert len(rows) == chunk // 2
    plan, _ = layer._prefill_index_plan(ctx)
    # Keep the same eligible local group. The global request length controls admission on both ranks.
    for length in (0, 131072, 196608, span - 1, span, span + 1):
        ctx.cp_prompt_len = length
        assert layer._use_gvr_v2(ctx, plan[0]) == (length >= span)
    ctx.cp_prompt_len = span
    with patch.object(kvm.kvm, "batch_intervals_mapped", return_value=False):
        assert not layer._use_gvr_v2(ctx, plan[0])
    assert layer._use_gvr_v2(ctx, plan[0])
    x = torch.randn(chunk, cfg.hidden_size, device=device, dtype=torch.bfloat16)[rows]
    q = torch.randn(chunk, 32, 128, device=device, dtype=torch.bfloat16)[rows]
    workspace = layer._gvr_v2
    arena = workspace.pool
    try_topk = workspace.try_topk
    fused_rows = 0

    def checked_topk(*inputs: torch.Tensor) -> torch.Tensor:
        nonlocal fused_rows
        ids = try_topk(*inputs)
        assert ids is not None, f"rank {mapping.tp_rank} fell back to dense selection"
        fused_rows += len(ids)
        return ids

    with patch.object(workspace, "try_topk", checked_topk):
        layer._index_topk(ctx, x, q, ctx.pos)
    assert fused_rows == len(rows)
    assert layer._gvr_v2._cache.pool is arena
    picks = ctx.topk
    visible = (ctx.pos.long() + 1) // 2
    assert picks.shape == (len(rows), 512)
    assert (picks >= 0).all() and (picks < visible[:, None]).all()
    assert (picks[:, 1:] > picks[:, :-1]).all()

    ref = dataclasses.replace(ctx, cp_mapping=None, cache={}, topk=None)
    with check_packed_topk_scores(picks, visible):
        layer._index_topk(ref, x, q, ref.pos)
    assert layer._gvr_v2._cache.pool is arena


def test_cep2_fused_prefix() -> None:
    """Both logical ranks are local selections and need no collective."""
    att = importlib.import_module(f"{_CEP2_PKG}.attention")
    mod = importlib.import_module(f"{_CEP2_PKG}.modeling")
    cp_plan = importlib.import_module(f"{_CEP2_PKG}.cp_plan")
    device = torch.device("cuda", torch.cuda.current_device())
    for rank in (0, 1):
        mapping = Mapping(world_size=2, tp_size=2, moe_ep_size=2, rank=rank)
        _check_fused_prefix(att, mod, cp_plan, mapping, device)


def _rank_body(case: str) -> bool:
    rank = tensorrt_llm.mpi_rank()
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    try:
        att = importlib.import_module(f"{_CEP2_PKG}.attention")
        mod = importlib.import_module(f"{_CEP2_PKG}.modeling")
        cp_plan = importlib.import_module(f"{_CEP2_PKG}.cp_plan")
        rope_mod = importlib.import_module(_ROPE_MOD)

        mapping = Mapping(world_size=2, tp_size=2, moe_ep_size=2, rank=rank)
        rope = _rope(rope_mod, device)

        if case == "split_and_unpaired_state":
            # Req 0: 2048 rows split across both ranks on a 128-token boundary.
            # Req 1: 257 rows from pos 128 -> unsplit, ends at even pos 384 (unpaired ratio-2 state).
            ctx_starts, ctx_lens, ctx_keys = [0, 128], [2048, 257], [10, 11]
            layers = [0, 2, 3, 20]
        else:
            assert case == "chained_layers_and_decode_followup"
            # Mixed context+generation steps must run replicated (`_cp_plan` returns None) so
            # generation rows execute identical attention/GEMM kernels on every KV replica.
            mixed_core = NS(mapping=mapping)
            mixed_md = NS(
                num_contexts=1,
                kv_cache_params=NS(num_cached_tokens_per_seq=[0, 2048]),
                request_ids=[10, 31],
            )
            assert mod.ModelingV2Core._cp_plan(mixed_core, mixed_md, [128, 1]) is None
            # Pure-context step with a 1-row chunk on one rank (one-row packed stride edge) +
            # 128-row chunk on the peer, chained across layers and followed by a pure decode step.
            ctx_starts, ctx_lens, ctx_keys = [0, 128], [128, 1], [10, 31]
            layers = [0, 2, 3]

        plan = cp_plan.build_attention_cp_plan(
            ctx_starts,
            ctx_lens,
            ctx_keys,
            [],
            [],
            [],
            cp_size=2,
            cp_rank=rank,
            min_split_tokens=1024,
            alignment=128,
        )
        starts = ctx_starts
        lengths = ctx_lens
        nreq = len(lengths)
        total = sum(lengths)

        kvm_cp = _Kvm(nreq, device, seed=7)
        ctx_cp, cp_rows = _cp_ctx(att, mod, plan, mapping, kvm_cp, rope, device)

        kvm_ref = _Kvm(nreq, device, seed=7) if rank == 0 else None
        ctx_ref = None
        if rank == 0:
            pos_g, rid_g, cs_g, ce_g, segs_g = _group_tensors(starts, lengths, device)
            ctx_ref = att.StepCtx(
                pos=pos_g,
                rid=rid_g,
                cs=cs_g,
                ce=ce_g,
                segs=segs_g,
                kvm=kvm_ref,
                rope=rope,
                nreq=nreq,
                paged=False,
            )

        unpaired_ctx = [
            (r, s + L - 1)
            for r, (s, L) in enumerate(zip(ctx_starts, ctx_lens))
            if (s + L - 1) % 2 == 0
        ]

        comm = MPI.COMM_WORLD
        # Run all layers of the 2-rank CP pass before the single-rank reference pass on rank 0:
        # `csa2_shared_stage` reuses a module-level compacted bank across layers of one forward pass.
        built_layers = {L: _build_layer(att, L, mapping, device) for L in layers}
        x_by_layer = {}
        cp_outputs = {}
        chained = case == "chained_layers_and_decode_followup"
        g0 = torch.Generator(device=device).manual_seed(500)
        h_local = (
            torch.randn(
                total, _CFG.hidden_size, device=device, dtype=torch.bfloat16, generator=g0
            ).index_select(0, cp_rows)
            if chained
            else None
        )
        for L in layers:
            layer = built_layers[L]
            if chained:
                out_cp = layer(h_local, ctx_cp)
                h_local = (h_local + 0.1 * out_cp).contiguous()
            else:
                g_in = torch.Generator(device=device).manual_seed(500 + L)
                x_group = torch.randn(
                    total, _CFG.hidden_size, device=device, dtype=torch.bfloat16, generator=g_in
                )
                x_by_layer[L] = x_group
                out_cp = layer(x_group.index_select(0, cp_rows), ctx_cp)

            checks = [(L, "SWA")]
            if layer.is_owner:
                checks += [(L, "GLOBAL"), (L, "INDEX")]
            _assert_replicas_equal(kvm_cp, checks, rank)
            cp_outputs[L] = comm.gather((cp_rows.cpu(), out_cp.cpu()), root=0)

        if chained:
            # Follow immediately with a replicated pure-decode step on the same KV pools and assert
            # both KV replicas and decode outputs remain bit-for-bit identical across ranks.
            dec_pos = torch.tensor(
                [s + L for s, L in zip(starts, lengths)], dtype=torch.int32, device=device
            )
            dec_rid = torch.arange(nreq, dtype=torch.int64, device=device)
            ctx_dec = att.StepCtx(
                pos=dec_pos,
                rid=dec_rid,
                cs=dec_pos,
                ce=dec_pos + 1,
                segs=[],
                kvm=kvm_cp,
                rope=rope,
                nreq=nreq,
                paged=True,
            )
            g_dec = torch.Generator(device=device).manual_seed(777)
            h_dec = torch.randn(
                nreq, _CFG.hidden_size, device=device, dtype=torch.bfloat16, generator=g_dec
            )
            for L in layers:
                layer = built_layers[L]
                out_dec = layer(h_dec, ctx_dec)
                h_dec = (h_dec + 0.1 * out_dec).contiguous()
                checks = [(L, "SWA")]
                if layer.is_owner:
                    checks += [(L, "GLOBAL"), (L, "INDEX")]
                _assert_replicas_equal(kvm_cp, checks, rank)
            torch.cuda.synchronize()
            mine_dec = h_dec.cpu()
            ref_dec = comm.bcast(mine_dec if rank == 0 else None, root=0)
            dec_err = (
                None if torch.equal(mine_dec, ref_dec) else "decode output diverged across ranks"
            )
            all_dec_errs = [e for e in comm.allgather(dec_err) if e is not None]
            assert not all_dec_errs, "\n".join(all_dec_errs)
            return True

        parity_err = None
        if rank == 0:
            try:
                for L in layers:
                    out_ref = built_layers[L](x_by_layer[L], ctx_ref)
                    torch.cuda.synchronize()
                    out_ref_cpu = out_ref.cpu()
                    for r, (rows_r, got_r) in enumerate(cp_outputs[L]):
                        # Layers with compressed attention attend top-k rows among random near-equal
                        # scores; use a wider gate matching dep2's attention-layer test.
                        tol = 0.05 if L == 0 else 0.35
                        _assert_close(
                            got_r, out_ref_cpu.index_select(0, rows_r), f"{case} L{L} r{r}", tol
                        )
            except Exception as exc:
                parity_err = f"{type(exc).__name__}: {exc}"
        parity_err = comm.bcast(parity_err, root=0)
        assert parity_err is None, parity_err
        for L in layers:
            if built_layers[L].is_owner and built_layers[L].ratio == 2:
                _assert_unpaired_state_equal(kvm_cp, kvm_ref, L, unpaired_ctx, rank)

        # Also verify `publish_global` on the replay-boundary owner layer (layer 20) on fresh pools:
        # both ranks hold bit-identical GLOBAL/INDEX replicas, and the written bytes match single-rank.
        layer20 = _build_layer(att, 20, mapping, device)
        g_pg = torch.Generator(device=device).manual_seed(920)
        x_pg = torch.randn(
            total, _CFG.hidden_size, device=device, dtype=torch.bfloat16, generator=g_pg
        )
        kvm_pg = _Kvm(nreq, device, seed=19)
        ctx_pg, pg_rows = _cp_ctx(att, mod, plan, mapping, kvm_pg, rope, device)
        layer20.publish_global(x_pg.index_select(0, pg_rows), ctx_pg)
        _assert_replicas_equal(kvm_pg, [(20, "GLOBAL"), (20, "INDEX")], rank)
        pg_err = None
        if rank == 0:
            try:
                kvm_pg_ref = _Kvm(nreq, device, seed=19)
                pos_g, rid_g, cs_g, ce_g, segs_g = _group_tensors(starts, lengths, device)
                ctx_pg_ref = att.StepCtx(
                    pos=pos_g,
                    rid=rid_g,
                    cs=cs_g,
                    ce=ce_g,
                    segs=segs_g,
                    kvm=kvm_pg_ref,
                    rope=rope,
                    nreq=nreq,
                    paged=False,
                )
                from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_pack_rows import (
                    csa2_unpack_rows,
                )
                from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_rows_io import (
                    csa2_gather_rows,
                    csa2_gather_rows_footer,
                    csa2_row_addr,
                )

                layer20.publish_global(x_pg, ctx_pg_ref)
                torch.cuda.synchronize()
                addr = csa2_row_addr(kvm_pg.step_table(20, "GLOBAL", nreq), rid_g, pos_g, 128)
                got_g = csa2_unpack_rows(
                    csa2_gather_rows(kvm_pg.pool(20, "GLOBAL"), addr), "main", torch.bfloat16
                )
                ref_g = csa2_unpack_rows(
                    csa2_gather_rows(kvm_pg_ref.pool(20, "GLOBAL"), addr), "main", torch.bfloat16
                )
                _assert_close(got_g, ref_g, "publish_global GLOBAL", max_rel=0.05)
                got_i = csa2_unpack_rows(
                    csa2_gather_rows_footer(kvm_pg.pool(20, "INDEX"), addr),
                    "index",
                    torch.bfloat16,
                )
                ref_i = csa2_unpack_rows(
                    csa2_gather_rows_footer(kvm_pg_ref.pool(20, "INDEX"), addr),
                    "index",
                    torch.bfloat16,
                )
                _assert_close(got_i, ref_i, "publish_global INDEX", max_rel=0.05)
            except Exception as exc:
                pg_err = f"{type(exc).__name__}: {exc}"
        pg_err = comm.bcast(pg_err, root=0)
        assert pg_err is None, pg_err
        torch.cuda.synchronize()
    except Exception:
        traceback.print_exc()
        raise
    return True


@pytest.mark.parametrize(
    "case",
    [
        "split_and_unpaired_state",
        "chained_layers_and_decode_followup",
    ],
)
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs 2 SM103 GPUs")
@pytest.mark.parametrize("mpi_pool_executor", [2], indirect=True)
def test_cep2_attention_cp_replicas_and_parity(mpi_pool_executor, case):
    """Two-rank cep2 attention-CP produces bit-identical KV replicas and matches single-rank outputs."""
    world = mpi_pool_executor.num_workers
    results = mpi_pool_executor.map(_rank_body, [case] * world)
    for r in results:
        assert r is True
