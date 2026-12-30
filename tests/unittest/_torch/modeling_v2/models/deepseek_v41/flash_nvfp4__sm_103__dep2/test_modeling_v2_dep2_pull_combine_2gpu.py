# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Two GPUs: the dep2 target's EP2 pull combine (`_Moe._forward_a2a`, `PulledRows.materialize`) equals the native
all-to-all combine of the same step bit for bit."""

import dataclasses
import pickle
import sys
import traceback
import zlib
from types import SimpleNamespace as NS

import cloudpickle
import pytest
import torch
from mpi4py import MPI

import tensorrt_llm

cloudpickle.register_pickle_by_value(sys.modules[__name__])
MPI.pickle.__init__(cloudpickle.dumps, cloudpickle.loads, pickle.HIGHEST_PROTOCOL)

pytestmark = [
    pytest.mark.threadleak(enabled=False),
    pytest.mark.skipif(
        not torch.cuda.is_available()
        or torch.cuda.device_count() < 2
        or torch.cuda.get_device_capability() != (10, 7),
        reason="needs 2 SM107 GPUs",
    ),
]
H, K, E, ROWS, LAYERS = 5120, 6, 16, 12288, 3
# (rank 0 rows, rank 1 rows) per step: both busy (pull), rank 1 empty (pull, n = 0), a sentinel-sized step (native),
# more rows (pull), both at the workspace's limit (pull)
STEPS = [(2048, 1536), (1200, 0), (64, 32), (3000, 2500), (12288, 12288)]
PUSH_MIN_ROWS = 1024  # the tiled dispatch's boundary in the push runs (the target's is 8192)


def _inputs(step, layer, rank, n):
    g = torch.Generator(device="cuda").manual_seed(100000 * step + 1000 * layer + rank)
    ids = (
        torch.argsort(torch.rand(n, E, generator=g, device="cuda"), dim=1)[:, :K]
        .to(torch.int32)
        .contiguous()
    )
    w = (torch.rand(n, K, generator=g, device="cuda") / K).contiguous()
    xq = torch.randint(0, 256, (n, H // 2), generator=g, device="cuda", dtype=torch.uint8)
    xsf = torch.zeros(n, H // 16, dtype=torch.uint8, device="cuda")
    addend = torch.randn(n, H, generator=g, device="cuda").bfloat16()
    return (ids, w, xq, xsf), addend


def _stub_moe_class(dep2):
    class _StubMoe(dep2._Moe):
        """dep2's `_Moe` with its routing and experts stubbed (see the module docstring); every other method is the
        target's."""

        def __init__(self, cfg, mapping, layer_idx):
            torch.nn.Module.__init__(self)
            self.cfg, self.topk = cfg, cfg.num_experts_per_tok
            self.pull_sync = self.pull_regions = None
            self.parity = layer_idx % 2
            self.aux_stream = None
            self._routed_event, self._shared_event = torch.cuda.Event(), torch.cuda.Event()
            self._forked = None
            self.a2a = None
            self.local = cfg.n_routed_experts // mapping.moe_ep_size
            self.offset = mapping.moe_ep_rank * self.local
            self.weights_dtype = torch.float32
            self.placement = None
            self.next_inputs = None
            self.push = None

        def _route_quant(self, x, pre=None, image=None, unrouted=None):
            return self.next_inputs

        def _run_experts(self, ids, w, xq, xsf, out=None, zeroed=False, row_map=None):
            local = (ids >= self.offset) & (ids < self.offset + self.local)
            coef = (w.float() * local).sum(1, keepdim=True)
            base = xq.float() * (1.0 / 255.0) - 0.5
            val = (torch.cat([base, base.flip(1)], 1) * coef).to(torch.bfloat16)
            if not zeroed:
                out.zero_()
            rows = local.any(1).nonzero().view(-1)
            # added, as FC2 adds into the region: a region the pull path left unzeroed shows as a mismatch; with a row
            # map at the received row's token row (the fused FC12's fc2_row_map)
            dest = rows if row_map is None else row_map.index_select(0, rows).long()
            out.index_add_(0, dest, val.index_select(0, rows))
            return out

    return _StubMoe


_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _cell_inputs(spec, why, src):
    """Rank `src`'s rows of a tiled-dispatch cell (a pure function of the cell and the rank): codes whose first 8 bytes
    name the row, scales, ids, fp32 weights."""
    g = torch.Generator(device="cuda").manual_seed((zlib.crc32(why.encode()) + 7919 * src) % 2**31)
    n, e, k = spec["rows"][src], spec["experts"], spec["top_k"]
    ids = torch.argsort(torch.rand(n, e, generator=g, device="cuda"), dim=1)[:, :k].to(torch.int32)
    if spec.get("skew"):
        ids[0::4] = ids[0::4] % (e // 2)  # all on rank 0's window
        ids[1::4] = ids[1::4] % (e // 2) + e // 2  # all on rank 1's window
        ids[2::8] = -1  # routed nowhere
    if spec.get("none") == src:
        ids.fill_(-1)
    xq = torch.randint(
        0, 256, (n, spec["hidden"] // 2), generator=g, device="cuda", dtype=torch.uint8
    )
    row_id = torch.arange(n, device="cuda", dtype=torch.int64) + (src << 40)
    xq[:, :8] = row_id.view(torch.uint8).view(n, 8)
    xsf = torch.randint(
        0, 256, (n, spec["hidden"] // 16), generator=g, device="cuda", dtype=torch.uint8
    )
    w = torch.rand(n, k, generator=g, device="cuda")
    return [xq, xsf, ids.contiguous(), w]


def _partial(rows, rank):
    """An exact bf16 function of a received row's codes and the receiving rank: low nibbles as e2m1, both halves."""
    code = rows.to(torch.int64) & 0x0F
    mag = torch.tensor(_E2M1, device=rows.device)[code & 7]
    v = torch.where(code >= 8, -mag, mag) * (rank + 1) + 0.0
    return torch.cat([v, v], dim=1).to(torch.bfloat16)


def _check_push_cells(rank, a2a, push, regions):
    """`moe_a2a_push_dispatch` against its reference on its cells: live rows received as sets, dead rows' ids -1, and
    the native combine over its routes, bitwise."""
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_nvfp4__sm_103__dep2.ops.moe.moe_a2a_push import (
        moe_a2a_push_dispatch as op,
    )
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.moe.moe_a2a import (
        INVALID_EXPERT,
        moe_a2a_combine,
    )

    def order(x):
        return torch.argsort(x[:, :8].contiguous().view(torch.int64).view(-1))

    for cell in op.CELLS:
        s = cell.spec
        allin = [_cell_inputs(s, cell.why, r) for r in range(2)]
        mine = allin[rank]
        rows = max(max(1, c) for c in s["rows"])
        args = (mine[2], mine, 2, a2a.workspace, a2a.metainfo, rows, rank, 2, s["experts"],
                a2a.sentinel_max_rows, push, 300)  # fmt: skip
        op.is_valid(*args)
        recv, offset = op(*args)
        expected = op.reference([a[2] for a in allin], allin, 2, rank, s["experts"])
        partial = torch.full((2 * rows, s["hidden"]), 1.0e4, dtype=torch.bfloat16, device="cuda")
        for src in range(2):
            want, c = expected[src], expected[src][0].shape[0]
            got = [t[src * rows : src * rows + c] for t in recv]
            og, ow = order(got[0]), order(want[0])
            for g_, w_ in zip(got, want):
                assert torch.equal(g_[og], w_[ow]), (cell.why, "rows from rank", src)
            dead = recv[2][src * rows + c : (src + 1) * rows]
            assert bool((dead == INVALID_EXPERT).all()), (cell.why, "dead rows from rank", src)
            partial[src * rows : src * rows + c] = _partial(got[0], rank)
        n = mine[0].shape[0]
        out = moe_a2a_combine(partial, n, a2a.workspace, a2a.metainfo, rows, rank, 2, s["top_k"], offset,
                              a2a.sentinel_max_rows)  # fmt: skip
        # the combine staged the partials into the workspace's region the pull path tags
        regions.invalidate(0)
        contributions = []
        for r in range(2):
            lo, hi = s["experts"] * r // 2, s["experts"] * (r + 1) // 2
            sent = ((mine[2] >= lo) & (mine[2] < hi)).any(dim=1, keepdim=True)
            contributions.append(
                torch.where(sent, _partial(mine[0], r).float(), 0.0).to(torch.bfloat16)
            )
        assert torch.equal(out, moe_a2a_combine.reference(contributions)), (cell.why, "combine")
        torch.cuda.synchronize()
    print(
        f"[rank{rank}] tiled dispatch cells vs reference: PASS ({len(op.CELLS)} cells)", flush=True
    )


def _rank_body(_worker=None):
    rank = tensorrt_llm.mpi_rank()
    torch.cuda.set_device(rank)
    try:
        from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_nvfp4__sm_103__dep2 import (
            modeling as dep2,
        )
        from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_pulled_post_mapping import (
            PulledRows,
        )
        from tensorrt_llm.mapping import Mapping

        mapping = Mapping(world_size=2, rank=rank, gpus_per_node=4, tp_size=2, moe_ep_size=2, moe_tp_size=1,
                          enable_attention_dp=True)  # fmt: skip
        cfg = NS(hidden_size=H, num_experts_per_tok=K, n_routed_experts=E)
        moes = [_stub_moe_class(dep2)(cfg, mapping, li) for li in range(LAYERS)]
        core = NS(mapping=mapping, cfg=cfg, _a2a_rows=ROWS, layers=[NS(moe=m) for m in moes])
        a2a = dep2.ModelingV2Core._build_a2a(core)
        sync, regions = moes[0].pull_sync, moes[0].pull_regions
        assert sync is not None and regions is not None, "EP2 builds the pull combine"
        # NaN poison: the second region starts as BF16 NaN bytes; its zero tags must zero every byte the experts
        # add into or the pull reads first
        regions.region(rank).fill_(0xFF)
        regions.zeroed.zero_()
        push_cfg = moes[0].push
        assert push_cfg is not None, "SM107 EP2 engages the tiled dispatch"
        for m in moes:
            m.push = None  # the engine's dispatch, unless a run asks for the tiled one

        from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_mega_boundary import (
            hc_mega_boundary,
            takes_pulled,
        )
        from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_post_mapping import (
            hc_post_mapping,
        )
        from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_pulled_post_mapping import (
            hc_pulled_post_mapping,
        )

        posts_checked, boundaries_checked, deferred = [], [], []
        layer = NS(_zero_stream=torch.cuda.Stream())
        for name in ("_detach_zero", "_zero_fork"):
            setattr(layer, name, getattr(dep2._Layer, name).__get__(layer))

        def boundary_check(out, s, li):
            """Token rows: the one-kernel boundary reading the partials itself (pulled X, which also zeroes the other
            region) against the boundary of the materialized rows."""
            n = out.n
            if not (takes_pulled(out) and hc_mega_boundary.available(n, H)):
                return
            g = torch.Generator(device="cuda").manual_seed(9000 + 100 * s + li)
            mix = 24
            rest = (torch.randn(n, 4, H, generator=g, device="cuda").bfloat16(),
                    2 * torch.rand(n, 4, generator=g, device="cuda"),
                    torch.softmax(torch.randn(n, 4, 4, generator=g, device="cuda"), dim=-1),
                    torch.rand(n, 4, generator=g, device="cuda") + 0.05,
                    torch.randn(mix, 4 * H, generator=g, device="cuda") * (2.0 / (4 * H) ** 0.5),
                    torch.tensor([0.5, 0.5, 0.5], device="cuda"),
                    torch.randn(mix, generator=g, device="cuda") * 0.1,
                    (1 + 0.1 * torch.randn(H, generator=g, device="cuda")).bfloat16(),
                    4, 20, 1e-6, 1e-6, 1e-6, 2.0)  # fmt: skip
            # zeroes the other region, as the pull would
            got = hc_mega_boundary(out, *rest, mxfp8=True)
            want = hc_mega_boundary(out.materialize(), *rest, mxfp8=True)
            for a, b in zip(got[:5] + got[5], want[:5] + want[5]):
                assert torch.equal(a.view(torch.uint8), b.view(torch.uint8)), ("boundary", s, li)
            boundaries_checked.append((s, li, n))

        def consume(out, s, li, token_rows=False, defer=False):
            """The pulled combine's consumers (post mapping, materialized rows, the pulled-X boundary) against
            `hc_post_mapping` and native; `defer` zeroes on the side stream."""
            assert out.token_rows == token_rows, (s, li)
            if defer:
                job = layer._detach_zero((out, None, None), None)
                event = layer._zero_fork(job)
                rows_ = out.materialize()  # zeroes nothing now
                dep2._Layer._zero_join(event)
                deferred.append((s, li, job is not None))
                return rows_
            if token_rows and li % 2 == 0:
                boundary_check(out, s, li)
            if li % 2:
                n = out.n
                g = torch.Generator(device="cuda").manual_seed(7000 + 100 * s + li)
                residual = torch.randn(n, 4, H, generator=g, device="cuda").bfloat16()
                post = 2 * torch.rand(n, 4, generator=g, device="cuda")
                comb = torch.softmax(torch.randn(n, 4, 4, generator=g, device="cuda"), dim=-1)
                got_post = hc_pulled_post_mapping(out, residual, post, comb)
                rows_ = out.materialize()  # zeroes the same region again (same bytes, same tag)
                assert torch.equal(got_post, hc_post_mapping(rows_, residual, post, comb)), (
                    "post",
                    s,
                    li,
                )
                posts_checked.append((s, li, n))
                return rows_
            return out.materialize()

        def run(pull: bool, token_rows: bool = False, defer: bool = False, push: bool = False):
            outs, kinds = {}, {}
            for s, counts in enumerate(STEPS):
                for li, m in enumerate(moes):
                    m.pull_sync = sync if pull else None
                    m.token_rows = token_rows
                    m.push = dataclasses.replace(push_cfg, min_rows=PUSH_MIN_ROWS) if push else None
                    n = counts[rank]
                    inputs, addend = _inputs(s, li, rank, n)
                    m.next_inputs = inputs
                    x = torch.empty(n, H, dtype=torch.bfloat16, device="cuda")
                    out = m._forward_a2a(x, list(counts), addend)
                    kinds[s, li] = type(out).__name__
                    if isinstance(out, PulledRows):
                        # the consumer: the next boundary, before the next layer's experts
                        out = consume(out, s, li, token_rows, defer)
                    outs[s, li] = out.clone()
            torch.cuda.synchronize()
            return outs, kinds

        def compare(native, pulled):
            bad = []
            for key in native:
                a, b = native[key], pulled[key]
                if a.shape != b.shape or not torch.equal(a, b):
                    diff = (
                        float((a.float() - b.float()).abs().max())
                        if a.shape == b.shape and a.numel()
                        else None
                    )
                    bad.append((key, tuple(a.shape), tuple(b.shape), diff))
            return bad

        native, native_kinds = run(pull=False)
        assert all(k != "PulledRows" for k in native_kinds.values())
        # the busy pull steps took the pull path on this rank (an n = 0 rank returns its empty rows directly)
        expect = sum(1 for s, c in enumerate(STEPS) for _ in range(LAYERS)
                     if c[rank] > 0 and max(c) >= dep2._PULL_COMBINE_MIN_ROWS
                     and max(c) > a2a.sentinel_max_rows)  # fmt: skip
        pulls = None
        for variant in (
            dict(),
            dict(token_rows=True),
            dict(defer=True),
            dict(token_rows=True, defer=True),
        ):
            pulled, pulled_kinds = run(pull=True, **variant)
            got = sum(k == "PulledRows" for k in pulled_kinds.values())
            assert got == expect, (variant, got, expect, pulled_kinds)
            bad = compare(native, pulled)
            assert not bad, (variant, bad)
            print(f"[rank{rank}] pull combine {variant or 'send indices'} bitwise vs native: PASS ({got} pulled "
                  "layer steps)", flush=True)  # fmt: skip
            pulls = got
        assert posts_checked, "no pulled step reached the pulled post mapping"
        assert deferred and all(taken for _, _, taken in deferred), (
            "a deferred zeroing was not taken"
        )
        if torch.cuda.get_device_capability() == (10, 7):
            assert boundaries_checked, "no token-row step reached the pulled-X boundary"
        _check_push_cells(rank, a2a, push_cfg, regions)
        from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_nvfp4__sm_103__dep2.kernels import (
            moe_a2a_push as push_kernel,
        )

        tiled, launch = [], push_kernel.launch
        push_kernel.launch = lambda *a, **k: (tiled.append(1), launch(*a, **k))[1]
        expect_tiled = sum(LAYERS for c in STEPS
                           if max(c) >= PUSH_MIN_ROWS and max(c) > a2a.sentinel_max_rows)  # fmt: skip
        try:
            for variant in (dict(pull=False), dict(pull=True, token_rows=True)):
                tiled.clear()
                pushed, _ = run(push=True, **variant)
                assert len(tiled) == expect_tiled, (variant, len(tiled), expect_tiled)
                bad = compare(native, pushed)
                assert not bad, ("tiled dispatch", variant, bad)
                print(f"[rank{rank}] tiled dispatch {variant} bitwise vs native: PASS ({len(tiled)} tiled "
                      "layer steps)", flush=True)  # fmt: skip
        finally:
            push_kernel.launch = launch
        return True, pulls
    except Exception:
        traceback.print_exc()
        raise


@pytest.mark.parametrize("mpi_pool_executor", [2], indirect=True)
def test_pull_combine_bitwise_vs_native(mpi_pool_executor):
    results = list(mpi_pool_executor.map(_rank_body, [0, 1]))
    for ok, pulls in results:
        assert ok and pulls > 0, results


if __name__ == "__main__":  # one srun task per GPU (MPI over PMIx), as the index share check runs
    import os

    os.environ.setdefault("TLLM_LOG_LEVEL", "INFO")
    ok, pulls = _rank_body()
    print(
        f"[rank{tensorrt_llm.mpi_rank()}] pull combine bitwise vs native: {'PASS' if ok else 'FAIL'} ({pulls} pulled "
        "layer steps)",
        flush=True,
    )
    MPI.COMM_WORLD.Barrier()
