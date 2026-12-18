# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Multi-rank certification matrix of the a2a_stack entries against the v2 chain's kernels (MNNVL, one
MPI rank per GPU).

    srun -N1 --ntasks-per-node=4 --mpi=pmix python3 _a2a_stack_op_matrix.py --out DIR      (EP4, 128 experts)
    srun -N2 --ntasks-per-node=4 --mpi=pmix python3 _a2a_stack_op_matrix.py --out DIR      (EP8, 256 experts)
    srun -N4 --ntasks-per-node=4 --mpi=pmix python3 _a2a_stack_op_matrix.py --out DIR      (EP16, 256 experts; stack16)

Not collected by pytest (leading underscore): an MPI world of one rank per GPU over MNNVL. One real
``NVLinkOneSided`` workspace re-classed by the target's own installers (``a2a_decode``, ``a2a_context_combine``) on a
one-layer stand-in shell, the stack's regions (``kernels.a2a_stack.transport.StackState``) and protocol ahead of the
v2 one, 32 local experts per rank (EP4 runs 128 experts so that the routing metadata's 32-expert window holds), the
synthetic NVFP4 expert weights (per rank) and the Muse dep8 expert width 4,096. Inputs are a pure function of
(case, source rank), so every rank regenerates any source's tokens.

Per round, on the same inputs: the **stack round** through the communication object (the stack protocol's dispatch,
``prerouted_experts`` on its routing metadata, ``finalize_push``, the stack protocol's combine) and the **v2 round**
(the v2 protocol's dispatch, the catalog ``fp4_block_scale_moe_runner`` with the same tactic, ``finalize_bf16`` into
the combine region with the served kernel choice, the v2 combine). Checks (RESULT lines from rank 0, each the AND over
ranks; a VERDICT line and file at the end):

* cells: every ``CELLS`` entry of ``a2a_stack_dispatch``, ``prerouted_experts``, ``finalize_push`` and
  ``a2a_stack_combine`` at its rows per rank: the round takes the stack; the LX rows, ids and routing metadata equal
  the dispatch reference; every (token, local slot)'s FC2 row equals the v2 round's (each through its own index);
  the combine output equals the v2 round's bitwise; both regions are all-sentinel afterwards;
* sentinel words: rows with payload words equal to the sentinel: the stack's output vs the v2 round on the raw rows
  (differing elements reported: the value-exact class's observable effect) and on the canonical rows (must be 0);
* graph: two stack rounds captured, replayed on new inputs, bitwise the eager rounds;
* abandon: a stack dispatch without its round on every rank, ``reset_state`` (the transport's abandon), then rounds
  of the stack and of v2, all bitwise;
* abandon_replay: at an even round boundary, two stack rounds captured, a third abandoned by
  ``reset_state`` (after its dispatch; again after its experts and finalize push), the graph replayed on new inputs:
  no parity trap, bitwise the eager stack rounds and the v2 rounds; the host counter and the device epochs realigned
  to the even boundary, regions clean, rounds after it bitwise;
* interleave: ``--rounds`` rounds of a random maximum 1..160 and random per-rank counts up to it, random routing (the
  stack's band, v2 below it, the stock kernels above 128), each round bitwise its v2 round; kernel pairs tallied;
* agreed load: every rank holds the same library digests; a build failure injected on one rank raises everywhere;
* stack16: at EP16 every rank holds 16 local experts (256 experts) and the stack protocol dispatches on
  the token grid (``lxm_dispatch_tok_kernel<16, 16>``: the rmax x ep grid serves <= 8 ranks), the tactics are the
  16-local sm103 table; ``one_rank`` routing then sends up to 2,048 rows to one local expert (the hot-expert case);
* stamp (``--stamp``): the served token-grid dispatch's STAMP instantiation inside full stack
  rounds at 256 and 160 tokens per rank (uniform routing): ``rounds`` rounds per CUDA graph, each with its own
  ``rmax x 32`` stamp buffer, replayed ``replays`` times; per round and rank the median over CTAs of phase 3 -> 4
  (the receive section) and of 1 -> 6; the last arriver = the MIN over ranks of the per-rank median, per round;
* lean (``--lean``): the token-grid dispatch's LEAN instantiation (receive / histogram polls per group of
  sources) against the served token-grid dispatch on identical inputs, at EP8 (<8, 32>) and EP16 (<16, 16>): per case
  one stack round each way -- LX views, routing metadata, FC2 rows, combine output bitwise -- then graph-timed rounds
  served / lean / served / lean; with ``--stamp`` the stamp section also runs on the lean build (``stamp_lean``);
* timing (``--timing``): at 152 and 256 tokens per rank (uniform counts, uniform routing), the stack
  round vs the v2 round on the same inputs -- each first compared (``compare_rounds``: output bitwise / class), then 8
  rounds of each captured in one CUDA graph and replayed 10 x: microseconds per round, every rank (max and median over
  ranks reported). ``--only-timing`` skips the certification sections.

The expert tactic of a round is the device's ``expert_tactics`` table (``EXPERT_TACTICS_BY_SM``: the sm107 table's
config indices are not sm103's).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import types
import zlib

sys.dont_write_bytecode = True

import torch  # noqa: E402
from mpi4py import MPI  # noqa: E402

COMM = MPI.COMM_WORLD
RANK, EP = COMM.Get_rank(), COMM.Get_size()
torch.cuda.set_device(RANK % torch.cuda.device_count())

D8 = "tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8"
HIDDEN, TOPK, INTER, MAX_TOKENS = 4096, 8, 4096, 8192
NLOC = 16 if EP > 8 else 32  # stack16: 256 experts over 16 ranks; EP4 / EP8 keep 32 local experts
EXPERTS = NLOC * EP
TIMEOUT = 50_000_000_000
EPS = 1e-5
FAILS = []


def emit(**kw):
    if RANK == 0:
        print("RESULT " + json.dumps(kw), flush=True)


def everywhere(ok: bool) -> bool:
    return all(COMM.allgather(bool(ok)))


def check(ok: bool, what: str) -> bool:
    ok = everywhere(ok)
    if not ok:
        FAILS.append(what)
    return ok


def bits(t):
    return t.contiguous().view(torch.int16)


def ndiff(a, b):
    return int((bits(a) != bits(b)).sum()) if a.shape == b.shape else -1


def art_of(tokens):
    if tokens == "uneven":
        if EP == 16:
            return [32, 0, 7, 1, 19, 0, 5, 3, 32, 1, 0, 7, 2, 19, 4, 0]
        return ([32, 0, 7, 1, 19, 0, 5, 3] if EP == 8 else [32, 0, 7, 19])[:EP]
    return [int(tokens)] * EP


def source_inputs(case, src, tokens, routing, inject=False):
    """Rank ``src``'s four payloads: NVFP4 bytes, e4m3 block scales in [0.5, 1], top-8 ids, BF16 scales."""
    gen = torch.Generator(device="cuda").manual_seed(
        zlib.crc32(f"{case}/{src}".encode()) & 0x7FFFFFFF
    )
    n = max(tokens, 1)
    x = torch.randint(0, 256, (n, 2048), generator=gen, device="cuda", dtype=torch.uint8)
    sf = (
        (torch.rand(n, 256, generator=gen, device="cuda") * 0.5 + 0.5)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
    )
    pool = NLOC if routing == "one_rank" else EXPERTS
    ids = (
        torch.rand(n, pool, generator=gen, device="cuda").topk(TOPK, dim=1).indices.to(torch.int32)
    )
    sc = (torch.rand(n, TOPK, generator=gen, device="cuda") + 0.05).to(torch.bfloat16)
    x, sf, ids, sc = (t[:tokens].contiguous() for t in (x, sf, ids, sc))
    if inject and tokens:
        x.view(torch.int32)[:, ::37] = torch.iinfo(torch.int32).min
        sf.view(torch.int32)[::3, 5] = torch.iinfo(torch.int32).min
    return [x, sf, ids, sc]


class Env:
    """The workspace, the two protocols, the stack's regions and buffers, this rank's experts."""

    def __init__(self):
        import importlib

        import tensorrt_llm  # noqa: F401
        from tensorrt_llm._mnnvl_utils import MnnvlMemory
        from tensorrt_llm._torch.moe.fused_moe.communication.nvlink_one_sided import NVLinkOneSided
        from tensorrt_llm.mapping import Mapping

        m = {
            n: importlib.import_module(f"{D8}.{n}")
            for n in (
                "dispatch",
                "comm",
                "kernels.a2a_decode",
                "kernels.a2a_context_combine",
                "kernels.a2a_stack",
                "kernels.a2a_stack.transport",
                "kernels.expert_tactics.table",
                "ops.comm._a2a.library",
                "ops.moe._prerouted.library",
                "ops.comm.a2a_stack_dispatch",
                "ops.comm.a2a_stack_combine",
                "ops.moe.finalize_push",
                "ops.moe.prerouted_experts",
                "ops.moe.finalize_bf16",
            )
        }
        self.m = types.SimpleNamespace(**{k.replace(".", "_"): v for k, v in m.items()})
        MnnvlMemory.initialize()
        self.mapping = Mapping(
            world_size=EP,
            rank=RANK,
            tp_size=EP,
            moe_ep_size=EP,
            enable_attention_dp=True,
            gpus_per_node=4,
        )
        nos = NVLinkOneSided(
            self.mapping, EXPERTS, TOPK, MAX_TOKENS, hidden_size=HIDDEN, dtype=torch.bfloat16
        )
        shell = types.SimpleNamespace(
            llm=types.SimpleNamespace(
                model=types.SimpleNamespace(
                    layers=[
                        types.SimpleNamespace(
                            feed_forward=types.SimpleNamespace(
                                experts=types.SimpleNamespace(comm=nos)
                            )
                        )
                    ]
                )
            ),
            model_config=types.SimpleNamespace(mapping=self.mapping),
        )
        plan = self.m.dispatch.plan_of("a2a_context_combine")
        self.m.kernels_a2a_decode.install(shell, plan)
        self.m.kernels_a2a_context_combine.install(shell, plan)
        self.comm = nos
        self.v2 = nos._d8_protocols[0]
        lib = self.m.ops_comm__a2a_library
        self.stack_lib = lib.load_agreed(self.mapping, "a2a_stack")
        self.moe_lib = self.m.ops_moe__prerouted_library.load_agreed(self.mapping)
        g = torch.Generator(device="cuda").manual_seed(1000 + RANK)
        self.w1 = torch.randint(
            0, 256, (NLOC, 2 * INTER, HIDDEN // 2), dtype=torch.uint8, device="cuda", generator=g
        )
        self.s1 = (
            torch.rand(NLOC, 2 * INTER, HIDDEN // 16, device="cuda", generator=g) * 0.5 + 0.5
        ).to(torch.float8_e4m3fn)
        self.w2 = torch.randint(
            0, 256, (NLOC, HIDDEN, INTER // 2), dtype=torch.uint8, device="cuda", generator=g
        )
        self.s2 = (
            torch.rand(NLOC, HIDDEN, INTER // 16, device="cuda", generator=g) * 0.5 + 0.5
        ).to(torch.float8_e4m3fn)
        o = torch.full((NLOC,), 1e-3, device="cuda")
        self.args = dict(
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
            num_experts=EXPERTS,
            intermediate_size=INTER,
            local_expert_offset=RANK * NLOC,
            local_num_experts=NLOC,
            routing_method_type=1,
            act_type=0,
            tune_max_num_tokens=8192,
            use_dp=True,
        )
        self.nw = (
            torch.randn(
                HIDDEN, device="cuda", generator=torch.Generator(device="cuda").manual_seed(77)
            )
            * 0.1
        ).to(torch.bfloat16)
        need = [0] * 10
        for rmax in range(1, self.m.kernels_a2a_stack_transport.MAX_TOKENS + 1):
            tile, config = self.tactic(rmax)
            sizes = self.moe_lib.sizes(
                tile, 0, EP * rmax, 8, HIDDEN, INTER, EXPERTS, RANK * NLOC, NLOC, config
            )
            need = [max(a, b) for a, b in zip(need, sizes)]
        self.buffers = self.m.kernels_a2a_stack._buffers(EP, need)
        tr = self.m.kernels_a2a_stack_transport
        self.state = nos._workspace_state[tr.STATE_KEY] = tr.StackState(
            nos, self.stack_lib, self.buffers
        )
        table = self.table()
        tactic = self.tactic
        self.tactics = types.SimpleNamespace(tactic=lambda rows: tactic(rows // EP), table=table)
        stand_in_moe = types.SimpleNamespace(_d8_tactics=self.tactics)
        self.stack = self.m.kernels_a2a_stack.StackProtocol(stand_in_moe, self.state, TIMEOUT, True)
        self.stack.token_grid = (
            EP > 8
        )  # stack16: only the token grid has the <16, 16> instantiation
        nos._d8_protocols = (self.stack, self.v2)

    def table(self):
        """The device's expert_tactics table of this run's local-expert count (the 16-local one at EP16)."""
        tt = self.m.kernels_expert_tactics_table
        sm = tt.device_sm()
        local = tt.EXPERT_TACTICS_BY_SM_LOCAL.get((sm, NLOC))
        return local if local is not None else tt.expert_tactics_for(sm)

    def tactic(self, rmax):
        """expert_tactics' (tile, config) for a round of ``rmax`` tokens per rank; the runner's default config of that
        tile when the table's is not valid at this EP's row count (both rounds then run that one)."""
        table = self.table()
        tile, config = table[1 << (int(rmax).bit_length() - 1)]
        ok, default = self.moe_lib.valid(tile, 0, EP * rmax, 8, HIDDEN, INTER, NLOC, config)
        return tile, (config if ok else default)


def stack_round(env, payloads, art, pick_stack=True):
    """One round through the communication object; the stack protocol's experts + finalize when it took the round,
    else the chain's own steps (catalog op + finalize_bf16 into the combine region)."""
    comm = env.comm
    rmax = max(art)
    saved = comm._d8_protocols
    if not pick_stack:
        comm._d8_protocols = (env.v2,)
    comm._d8_flat_chain_round = True  # as the flat chain marks its rounds (moe.Dep8MoE._d8_chain)
    try:
        x, sf, ids, sc = comm.dispatch(
            payloads[0], payloads[1], payloads[2], payloads[3], list(art), use_dp_padding=False
        )
        proto = comm._dispatch_state.get("d8_protocol")
        rows = EP * rmax
        tile, config = env.tactic(rmax)
        info = {"protocol": None if proto is None else proto.name}
        if proto is env.stack:
            par, _ = comm._dispatch_state["d8_stack_round"]
            info["par"] = par
            sizes = env.moe_lib.sizes(
                tile, 0, rows, 8, HIDDEN, INTER, EXPERTS, RANK * NLOC, NLOC, config
            )
            meta = env.buffers
            metadata = (
                meta["e2p"],
                meta["p2t"],
                meta["cta_batch"],
                meta["cta_mnlim"],
                meta["num_nonexit"],
                meta["perm_size"],
            )
            g2 = env.m.ops_moe_prerouted_experts.prerouted_experts(
                x,
                sf.reshape(-1),
                ids,
                sc,
                metadata,
                env.args,
                tile,
                config,
                meta,
                max(sizes[1], sizes[2]),
                sizes[2],
            )
            info["g2"], info["e2p"] = g2.clone(), meta["e2p"][: rows * 8].view(rows, 8).clone()
            info["lx"] = [t.clone() for t in (x, sf, ids, sc)]
            info["meta"] = [t.clone() for t in metadata]
            env.m.ops_moe_finalize_push.finalize_push(
                g2,
                sizes[2],
                meta["e2p"],
                sc,
                env.nw,
                EPS,
                None,
                env.state.lx,
                env.state.hy,
                RANK,
                EP,
                rmax,
                par,
                True,
            )
            payload = comm.get_combine_payload_tensor_in_workspace(
                rmax, HIDDEN, torch.bfloat16
            ).view(rows, HIDDEN)
        else:
            from tensorrt_llm._torch._experimental.modeling_v2.catalog.moe.fp4_block_scale_moe_runner import (
                fp4_block_scale_moe_runner,
            )

            a = env.args
            out = fp4_block_scale_moe_runner(
                None,
                None,
                x,
                sf.flatten().view(torch.float8_e4m3fn),
                a["gemm1_weights"],
                a["gemm1_weights_scale"],
                None,
                None,
                None,
                None,
                a["gemm2_weights"],
                a["gemm2_weights_scale"],
                None,
                a["output1_scale_scalar"],
                a["output1_scale_gate_scalar"],
                a["output2_scale_scalar"],
                EXPERTS,
                8,
                None,
                None,
                INTER,
                RANK * NLOC,
                NLOC,
                None,
                1,
                False,
                0,
                topk_weights=sc,
                topk_ids=ids,
                output=None,
                tune_max_num_tokens=8192,
                use_dp=True,
                tactic=[tile, config],
            )
            info["g2"], info["e2p"] = out[0].view(-1, HIDDEN).clone(), out[2].view(rows, 8).clone()
            info["lx"] = [t.clone() for t in (x, sf, ids, sc)]
            bf = env.m.ops_moe_finalize_bf16
            kernel, warps = bf.kernel_for(rows, True, False)
            payload = comm.get_combine_payload_tensor_in_workspace(
                rmax, HIDDEN, torch.bfloat16
            ).view(rows, HIDDEN)
            bf.finalize_bf16(out[0], out[2], sc, env.nw, EPS, payload, kernel, warps, True)
            comm.payload_in_workspace = True
        result = comm.combine(payload, all_rank_max_num_tokens=rmax)
        comm.payload_in_workspace = False
        torch.cuda.synchronize()
        info["pair"] = list(comm._d8_last_round)
        return result.clone(), info
    finally:
        comm._d8_protocols = saved
        comm._d8_flat_chain_round = False


def v2_slot_of(case_inputs, art, rank):
    """For every source s and token c routed to ``rank``: its v2 receive slot (token order among s's tokens)."""
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.comm.a2a_v2_dispatch import (  # noqa: E501
        target_ranks,
    )

    slots = {}
    for s in range(EP):
        ids = case_inputs[s][2].cpu()
        if ids.shape[0] == 0:
            continue
        mine = (target_ranks(ids, EXPERTS, EP) == rank).any(dim=1)
        j = 0
        for c in range(ids.shape[0]):
            if mine[c]:
                slots[(s, c)] = j
                j += 1
    return slots


def compare_rounds(env, case, art, routing, inject=False):
    """The stack round and the v2 round on the same inputs; the checks of a cell."""
    rmax = max(art)
    inputs = [source_inputs(case, s, art[s], routing, inject) for s in range(EP)]
    mine = inputs[RANK]
    out_s, st = stack_round(env, mine, art)
    hyg = env.state.non_sentinel()
    canon = env.m.ops_comm_a2a_stack_dispatch.canonical
    out_v, v2 = stack_round(
        env, [canon(mine[0]), canon(mine[1]), mine[2], mine[3]], art, pick_stack=False
    )
    res = dict(
        stack_took=st["protocol"] == "a2a_stack",
        v2_took=v2["protocol"] == "a2a_v2",
        pairs=[st["pair"], v2["pair"]],
        hygiene=hyg,
    )
    if not res["stack_took"]:
        res["out_eq_v2"] = ndiff(out_s, out_v) == 0
        return res, out_s, out_v
    # LX rows, ids and metadata vs the dispatch reference
    tile, _ = env.tactic(rmax)
    ref = env.m.ops_comm_a2a_stack_dispatch.a2a_stack_dispatch.reference(
        [i[2] for i in inputs], [i for i in inputs], EP, EXPERTS, rmax, tile
    )
    routed = ref["routed"][RANK]
    lx_ok = True
    for p in range(4):
        got = st["lx"][p].cpu().contiguous().view(torch.uint8).view(EP * rmax, -1)[routed]
        want = ref["rows"][RANK][p].contiguous().view(torch.uint8).view(EP * rmax, -1)[routed]
        lx_ok &= torch.equal(got, want)
    lx_ok &= torch.equal(st["lx"][2].cpu(), ref["ids"][RANK])
    meta = ref["meta"][RANK]
    n = int(meta["num_nonexit"])
    e2p, p2t, cta_b, cta_m, nne, perm = (t.cpu() for t in st["meta"])
    meta_ok = torch.equal(e2p[: EP * rmax * 8].view(-1, 8), meta["e2p"]) and int(nne) == n
    meta_ok &= int(perm) == meta["perm_size"] and torch.equal(cta_b[:n], meta["cta_batch"])
    meta_ok &= torch.equal(cta_m[:n], meta["cta_mnlim"]) and all(
        int(p2t[p]) == r for p, r in meta["p2t"].items()
    )
    # FC2 rows: (s, c, k) through the stack's index vs (s, v2 slot, k) through v2's
    slots = v2_slot_of(inputs, art, RANK)
    g2_ok, compared = True, 0
    se, ve = st["e2p"].cpu(), v2["e2p"].cpu()
    for (s, c), j in slots.items():
        for k in range(8):
            a, b = int(se[s * rmax + c, k]), int(ve[s * rmax + j, k])
            if (a >= 0) != (0 <= b < v2["g2"].shape[0]):
                g2_ok = False
            elif a >= 0:
                g2_ok &= torch.equal(bits(st["g2"][a]), bits(v2["g2"][b]))
                compared += 1
    res.update(
        lx_exact=lx_ok,
        metadata_exact=meta_ok,
        fc2_rows_equal=g2_ok,
        fc2_rows_compared=compared,
        out_eq_v2=ndiff(out_s, out_v) == 0,
        clean=hyg == (0, 0),
    )
    return res, out_s, out_v


def cell(env, entry, c):
    """A cell at its tokens per rank (``rows`` cells: EP8's dispatched rows / 8). The stack takes it when its
    dispatched rows at this EP are in the band (EP4: 40..128 tokens per rank)."""
    spec = c.spec
    tokens = spec["tokens"] if "tokens" in spec else max(1, spec["rows"] // 8)
    art = art_of(tokens)
    routing = "one_rank" if spec.get("routing") == "one_rank" else "uniform"
    case = f"{entry}/{c.why}"
    res, out_s, out_v = compare_rounds(
        env, case, art, routing, inject=spec.get("inject_sentinel", False)
    )
    expect_stack = env.stack.min_tokens <= max(art) <= env.m.kernels_a2a_stack_transport.MAX_TOKENS
    row = dict(
        what="cell",
        entry=entry,
        cell=c.why,
        art=art,
        took=check(res["stack_took"] == expect_stack, f"{case}: stack took {res['stack_took']}"),
        out_eq_v2=check(res["out_eq_v2"], f"{case}: stack != v2"),
        **{
            k: check(bool(res[k]), f"{case}: {k}")
            for k in ("lx_exact", "metadata_exact", "fc2_rows_equal", "clean")
            if k in res
        },
    )
    row["fc2_rows_compared"] = COMM.allgather(res.get("fc2_rows_compared"))
    emit(**row)


def injection(env):
    """Sentinel words in the NVFP4 rows / scales: the stack vs v2 on the raw rows and on the canonical rows."""
    rows = 32 if env.stack.min_tokens <= 32 else 64
    art = [rows] * EP
    case = "inject"
    inputs = [source_inputs(case, s, rows, "uniform", inject=True) for s in range(EP)]
    mine = inputs[RANK]
    out_s, st = stack_round(env, mine, art)
    canon = env.m.ops_comm_a2a_stack_dispatch.canonical
    out_c, _ = stack_round(
        env, [canon(mine[0]), canon(mine[1]), mine[2], mine[3]], art, pick_stack=False
    )
    out_r, _ = stack_round(env, mine, art, pick_stack=False)
    sent = int((mine[0].view(torch.int32) == torch.iinfo(torch.int32).min).sum()) + int(
        (mine[1].view(torch.int32) == torch.iinfo(torch.int32).min).sum()
    )
    emit(
        what="sentinel_words",
        art=art,
        sentinel_words_sent_per_rank=COMM.allgather(sent),
        stack_eq_v2_on_canonical_rows=check(
            ndiff(out_s, out_c) == 0, "inject: stack != v2 on canonical rows"
        ),
        diff_elems_stack_vs_v2_on_raw_rows=COMM.allgather(ndiff(out_s, out_r)),
        diff_elems_v2_raw_vs_v2_canonical=COMM.allgather(ndiff(out_r, out_c)),
    )


def experts_and_push(env, x, sf, ids, sc):
    """The stack round's experts on its routing metadata and the finalize pushing into the sources' combine-in
    buffers (as ``StackProtocol.experts_and_finalize``); returns the combine payload placeholder."""
    comm = env.comm
    par, rmax = comm._dispatch_state["d8_stack_round"]
    tile, config = env.tactic(rmax)
    dispatched = EP * rmax
    sizes = env.moe_lib.sizes(
        tile, 0, dispatched, 8, HIDDEN, INTER, EXPERTS, RANK * NLOC, NLOC, config
    )
    meta = env.buffers
    metadata = (
        meta["e2p"],
        meta["p2t"],
        meta["cta_batch"],
        meta["cta_mnlim"],
        meta["num_nonexit"],
        meta["perm_size"],
    )
    g2 = env.m.ops_moe_prerouted_experts.prerouted_experts(
        x,
        sf.reshape(-1),
        ids,
        sc,
        metadata,
        env.args,
        tile,
        config,
        meta,
        max(sizes[1], sizes[2]),
        sizes[2],
    )
    env.m.ops_moe_finalize_push.finalize_push(
        g2,
        sizes[2],
        meta["e2p"],
        sc,
        env.nw,
        EPS,
        None,
        env.state.lx,
        env.state.hy,
        RANK,
        EP,
        rmax,
        par,
        True,
    )
    return comm.get_combine_payload_tensor_in_workspace(rmax, HIDDEN, torch.bfloat16).view(
        dispatched, HIDDEN
    )


def capture_stack_rounds(env, static, art):
    """One CUDA graph of ``len(static)`` stack rounds through the communication object (an even count: the parity
    rule); returns the graph and its output tensors."""
    g = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    COMM.Barrier()
    outs = []
    with torch.cuda.stream(stream), torch.cuda.graph(g, stream=stream):
        for i in range(len(static)):
            comm = env.comm
            comm._d8_flat_chain_round = True
            x, sf, ids, sc = comm.dispatch(*static[i], list(art), use_dp_padding=False)
            comm._d8_flat_chain_round = False
            _par, rmax = comm._dispatch_state["d8_stack_round"]
            payload = experts_and_push(env, x, sf, ids, sc)
            outs.append(comm.combine(payload, all_rank_max_num_tokens=rmax))
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    return g, outs


def epochs(env):
    """(E_d, E_c) of this rank's stack hop row, as the kernels' unsigned words (synchronises)."""
    st = env.state
    row = st.hy[st.me]
    return tuple(
        int(row[o : o + 4].view(torch.int32).item()) & 0xFFFFFFFF for o in (st.epoch_d, st.epoch_c)
    )


def graph(env):
    """Two stack rounds captured (an even count: the parity rule), replayed on new inputs: == eager. 32 tokens per rank
    at EP8, 64 at EP4 (the band there starts at 40)."""
    rows = 32 if env.stack.min_tokens <= 32 else 64
    art = [rows] * EP
    static = [source_inputs(f"graph/{i}", RANK, rows, "uniform") for i in range(2)]
    for i in range(2):
        stack_round(env, static[i], art)
    g, outs = capture_stack_rounds(env, static, art)
    ok = True
    diffs = []
    for salt in (1, 2, 3):
        fresh = [source_inputs(f"graph/{i}/{salt}", RANK, rows, "uniform") for i in range(2)]
        for i in range(2):
            for buf, val in zip(static[i], fresh[i]):
                buf.copy_(val)
        torch.cuda.synchronize()
        COMM.Barrier()
        g.replay()
        torch.cuda.synchronize()
        replayed = [o.clone() for o in outs]
        eager = [stack_round(env, fresh[i], art)[0] for i in range(2)]
        d = [ndiff(a, b) for a, b in zip(replayed, eager)]
        diffs.append(d)
        ok &= all(v == 0 for v in d)
    del g
    emit(
        what="graph",
        rows=rows,
        rounds_per_graph=2,
        replays=3,
        diffs_per_rank=COMM.allgather(diffs),
        replay_eq_eager=check(ok, "graph"),
        clean=check(env.state.non_sentinel() == (0, 0), "graph hygiene"),
    )


def abandon(env):
    rows = 32 if env.stack.min_tokens <= 32 else 64
    art = [rows] * EP
    comm = env.comm
    x, sf, ids, sc = source_inputs("abandon", RANK, rows, "uniform")
    comm._d8_flat_chain_round = True
    comm.dispatch(x, sf, ids, sc, art, use_dp_padding=False)
    comm._d8_flat_chain_round = False
    was_stack = comm._dispatch_state.get("d8_protocol") is env.stack
    comm.reset_state()
    torch.cuda.synchronize()
    COMM.Barrier()
    ok = was_stack and env.state.non_sentinel() == (0, 0)
    for i, rows in enumerate((32, 8, 20, 128, 64, 200, 32)):
        res, out_s, out_v = compare_rounds(env, f"after_abandon/{i}", [rows] * EP, "uniform")
        ok &= res["out_eq_v2"]
    emit(what="abandon", abandoned_round_was_stack=was_stack, rounds_after_ok=check(ok, "abandon"))


def abandon_replay(env):
    """The abandon-replay sequence through the communication object, twice: the abandoned round stops after its
    dispatch, then after its experts and finalize push. Each pass starts at an even round boundary (one eager stack
    round first when the parts before left the host counter odd: the target's steps hold 60 or 0 stack rounds, this
    matrix's parts single ones), runs two eager stack rounds, captures two, abandons the third with ``reset_state`` on
    every rank (host counter at an odd position, as in the review), checks that both counters were realigned (host
    up to even, ``E_c`` = ``E_d`` + 3, a multiple of 4) and the regions are clean, replays the graph on new inputs
    twice (each replay == the eager stack rounds == the v2 rounds, bitwise) and runs rounds of every kind after."""
    rows = 32 if env.stack.min_tokens <= 32 else 64
    art = [rows] * EP
    comm = env.comm
    canon = env.m.ops_comm_a2a_stack_dispatch.canonical
    for abandoned in ("dispatch", "finalize"):
        tag = f"abandon_replay/{abandoned}"
        if env.state.rounds % 2:
            stack_round(env, source_inputs(f"{tag}/align", RANK, rows, "uniform"), art)
        boundary = env.state.rounds % 2 == 0 and epochs(env)[1] % 4 == 0
        static = [source_inputs(f"{tag}/static/{i}", RANK, rows, "uniform") for i in range(2)]
        for i in range(2):
            stack_round(env, static[i], art)
        g, outs = capture_stack_rounds(env, static, art)
        lost = source_inputs(
            f"{tag}/lost", RANK, rows, "one_rank" if abandoned == "finalize" else "uniform"
        )
        comm._d8_flat_chain_round = True
        try:
            x, sf, ids, sc = comm.dispatch(*lost, list(art), use_dp_padding=False)
        finally:
            comm._d8_flat_chain_round = False
        was_stack = comm._dispatch_state.get("d8_protocol") is env.stack
        if abandoned == "finalize" and was_stack:
            experts_and_push(env, x, sf, ids, sc)
        torch.cuda.synchronize()
        COMM.Barrier()
        host_before, ed_before = env.state.rounds, epochs(env)[0]
        comm.reset_state()
        torch.cuda.synchronize()
        COMM.Barrier()
        ed, ec = epochs(env)
        host = env.state.rounds
        realigned = (
            host_before % 2 == 1
            and host == host_before + 1
            and ed == ed_before
            and (ec - ed) & 0xFFFFFFFF == 3
            and ec % 4 == 0
        )
        clean = env.state.non_sentinel() == (0, 0)
        ok, diffs = True, []
        for salt in (1, 2):
            fresh = [
                source_inputs(f"{tag}/fresh/{salt}/{i}", RANK, rows, "uniform") for i in range(2)
            ]
            for i in range(2):
                for buf, val in zip(static[i], fresh[i]):
                    buf.copy_(val)
            torch.cuda.synchronize()
            COMM.Barrier()
            g.replay()
            torch.cuda.synchronize()
            replayed = [o.clone() for o in outs]
            eager = [stack_round(env, fresh[i], art)[0] for i in range(2)]
            v2 = [
                stack_round(env, [canon(f[0]), canon(f[1]), f[2], f[3]], art, pick_stack=False)[0]
                for f in fresh
            ]
            d = [(ndiff(a, b), ndiff(a, c)) for a, b, c in zip(replayed, eager, v2)]
            diffs.append(d)
            ok &= all(v == (0, 0) for v in d)
        del g
        after = True
        for i, t in enumerate((rows, 8, 128, 200)):
            res, _o, _v = compare_rounds(env, f"{tag}/after/{i}", [t] * EP, "uniform")
            after &= res["out_eq_v2"] and res.get("clean", True)
        emit(
            what="abandon_replay",
            abandoned=abandoned,
            rows=rows,
            host_before_abandon=host_before,
            host_after=host,
            epochs_after=[ed, ec],
            at_boundary=check(boundary, f"{tag}: not at an even boundary before the capture"),
            abandoned_round_was_stack=check(
                was_stack, f"{tag}: the abandoned round was not the stack's"
            ),
            realigned=check(realigned, f"{tag}: counters not realigned"),
            clean=check(clean, f"{tag}: regions not clean after the abandon"),
            diffs_per_rank=COMM.allgather(diffs),
            replay_eq_eager_eq_v2=check(ok, f"{tag}: replay"),
            rounds_after_ok=check(after, f"{tag}: rounds after"),
            clean_at_end=check(env.state.non_sentinel() == (0, 0), f"{tag}: regions at the end"),
        )


def interleave(env, rounds):
    rng = torch.Generator().manual_seed(20261105)
    tally, ok = {}, True
    for i in range(rounds):
        top = int(
            torch.randint(1, 301, (1,), generator=rng)
        )  # the round's maximum: v2 / the stack / stock (> 256)
        art = torch.randint(0, top + 1, (EP,), generator=rng).tolist()
        art[int(torch.randint(0, EP, (1,), generator=rng))] = top
        routing = "one_rank" if torch.rand(1, generator=rng).item() < 0.2 else "uniform"
        res, out_s, out_v = compare_rounds(env, f"interleave/{i}", art, routing)
        good = (
            res["out_eq_v2"]
            and res.get("clean", True)
            and res.get("fc2_rows_equal", True)
            and res.get("metadata_exact", True)
        )
        if not everywhere(good):
            FAILS.append(f"interleave round {i} art {art}")
            ok = False
        key = "/".join(res["pairs"][0])
        tally[key] = tally.get(key, 0) + 1
    emit(what="interleave", rounds=rounds, stack_round_pairs=tally, all_bitwise=ok)


def capture_rounds(env, static, art, use_stack):
    """One CUDA graph of ``len(static)`` rounds (an even count: the stack's parity rule) of one protocol: the stack
    round as ``capture_stack_rounds``, or the v2 round (the v2 protocol's dispatch, the catalog runner with the round's
    tactic, ``finalize_bf16`` into the combine region, the v2 combine)."""
    if use_stack:
        return capture_stack_rounds(env, static, art)
    from tensorrt_llm._torch._experimental.modeling_v2.catalog.moe.fp4_block_scale_moe_runner import (
        fp4_block_scale_moe_runner,
    )

    comm, a, bf = env.comm, env.args, env.m.ops_moe_finalize_bf16
    rmax = max(art)
    rows = EP * rmax
    tile, config = env.tactic(rmax)
    kernel, warps = bf.kernel_for(rows, True, False)
    g = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    COMM.Barrier()
    outs = []
    saved = comm._d8_protocols
    comm._d8_protocols = (env.v2,)
    try:
        with torch.cuda.stream(stream), torch.cuda.graph(g, stream=stream):
            for i in range(len(static)):
                comm._d8_flat_chain_round = True
                x, sf, ids, sc = comm.dispatch(*static[i], list(art), use_dp_padding=False)
                comm._d8_flat_chain_round = False
                out = fp4_block_scale_moe_runner(
                    None,
                    None,
                    x,
                    sf.flatten().view(torch.float8_e4m3fn),
                    a["gemm1_weights"],
                    a["gemm1_weights_scale"],
                    None,
                    None,
                    None,
                    None,
                    a["gemm2_weights"],
                    a["gemm2_weights_scale"],
                    None,
                    a["output1_scale_scalar"],
                    a["output1_scale_gate_scalar"],
                    a["output2_scale_scalar"],
                    EXPERTS,
                    8,
                    None,
                    None,
                    INTER,
                    RANK * NLOC,
                    NLOC,
                    None,
                    1,
                    False,
                    0,
                    topk_weights=sc,
                    topk_ids=ids,
                    output=None,
                    tune_max_num_tokens=8192,
                    use_dp=True,
                    tactic=[tile, config],
                )
                payload = comm.get_combine_payload_tensor_in_workspace(
                    rmax, HIDDEN, torch.bfloat16
                ).view(rows, HIDDEN)
                bf.finalize_bf16(out[0], out[2], sc, env.nw, EPS, payload, kernel, warps, True)
                comm.payload_in_workspace = True
                outs.append(comm.combine(payload, all_rank_max_num_tokens=rmax))
                comm.payload_in_workspace = False
    finally:
        comm._d8_protocols = saved
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    return g, outs


def timing(env, rows_list=(152, 256), rounds=8, replays=10):
    """The stack round vs the v2 round at ``rows_list`` tokens per rank: exactness (``compare_rounds``) and
    microseconds per round from a graph of ``rounds`` rounds replayed ``replays`` times (median), every rank."""
    import statistics

    for rows in rows_list:
        art = [rows] * EP
        res, _, _ = compare_rounds(env, f"timing/cmp/{rows}", art, "uniform")
        exact = dict(
            stack_took=check(res["stack_took"], f"timing {rows}: the stack did not take the round"),
            out_bitwise_v2=everywhere(res["out_eq_v2"]),
            fc2_rows_equal=everywhere(res.get("fc2_rows_equal", False)),
            metadata_exact=everywhere(res.get("metadata_exact", False)),
        )
        us = {}
        for name, use_stack in (("stack", True), ("v2", False)):
            static = [
                source_inputs(f"timing/{rows}/{i}", RANK, rows, "uniform") for i in range(rounds)
            ]
            for i in range(2):
                stack_round(env, static[i], art, pick_stack=use_stack)
            g, _outs = capture_rounds(env, static, art, use_stack)
            ts = []
            for _ in range(replays):
                torch.cuda.synchronize()
                COMM.Barrier()
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record()
                g.replay()
                b.record()
                b.synchronize()
                ts.append(a.elapsed_time(b) * 1e3 / rounds)
            del g
            us[name] = COMM.allgather(round(statistics.median(ts), 2))
        emit(
            what="timing",
            rows_per_rank=rows,
            rounds_per_graph=rounds,
            replays=replays,
            exact=exact,
            stack_us_per_rank=us["stack"],
            v2_us_per_rank=us["v2"],
            stack_us_max=max(us["stack"]),
            v2_us_max=max(us["v2"]),
            stack_us_median=statistics.median(us["stack"]),
            v2_us_median=statistics.median(us["v2"]),
            clean=check(env.state.non_sentinel() == (0, 0), f"timing {rows} hygiene"),
        )


def g2a(
    env,
    cases=(
        (20, "uniform"),
        (152, "uniform"),
        (256, "uniform"),
        (256, "one_rank"),
        ("uneven", "uniform"),
    ),
    rounds=8,
    replays=10,
):
    """The dispatch on the token grid (``StackProtocol.token_grid``) against the served grid on
    identical inputs: (1) per case, one stack round each way -- the received LX views (x, sf, ids, sc), the routing
    metadata (e2p, p2t, CTA tables, totals: the valid prefix), the FC2 rows and the combine output compared bitwise;
    (2) per row count 152 / 256, a CUDA graph of ``rounds`` stack rounds each way, replayed ``replays`` times (median
    us per round per rank, all ranks)."""
    import statistics

    if EP > 8:
        emit(
            what="g2a_skipped",
            ep=EP,
            why="stack16: EP > 8 has only the token-grid dispatch (no served grid to compare)",
        )
        return
    stack = env.stack
    for tokens, routing in cases:
        art = art_of(tokens) if tokens == "uneven" else [int(tokens)] * EP
        pay = source_inputs(f"g2a/{tokens}/{routing}", RANK, art[RANK], routing)
        res = {}
        for tg in (False, True):
            stack.token_grid = tg
            out, info = stack_round(env, pay, art)
            res[tg] = (out, info)
        stack.token_grid = False
        (o0, i0), (o1, i1) = res[False], res[True]
        took = i0.get("protocol") == "a2a_stack" and i1.get("protocol") == "a2a_stack"
        lx_eq = took and all(torch.equal(bits(a), bits(b)) for a, b in zip(i0["lx"], i1["lx"]))
        meta_eq = False
        if took:
            n_nonexit = int(i0["meta"][4].item())
            perm = int(i0["meta"][5].item())
            meta_eq = (
                torch.equal(i0["meta"][0], i1["meta"][0])
                and torch.equal(i0["meta"][2][:n_nonexit], i1["meta"][2][:n_nonexit])
                and torch.equal(i0["meta"][3][:n_nonexit], i1["meta"][3][:n_nonexit])
                and torch.equal(i0["meta"][4], i1["meta"][4])
                and torch.equal(i0["meta"][5], i1["meta"][5])
            )
            valid = i0["meta"][0][i0["meta"][0] >= 0].long()
            meta_eq = (
                meta_eq
                and torch.equal(i0["meta"][1][valid], i1["meta"][1][valid])
                and perm == int(i1["meta"][5].item())
            )
        g2_eq = took and torch.equal(bits(i0["g2"]), bits(i1["g2"]))
        out_eq = torch.equal(bits(o0), bits(o1))
        emit(
            what="g2a_exact",
            tokens=tokens,
            routing=routing,
            art=art,
            stack_took=check(took, f"g2a {tokens}: stack did not take"),
            lx_bitwise=check(lx_eq, f"g2a {tokens}/{routing}: LX views differ"),
            metadata_bitwise=check(meta_eq, f"g2a {tokens}/{routing}: routing metadata differs"),
            fc2_bitwise=check(g2_eq, f"g2a {tokens}/{routing}: FC2 rows differ"),
            out_bitwise=check(out_eq, f"g2a {tokens}/{routing}: combine output differs"),
            clean=check(env.state.non_sentinel() == (0, 0), f"g2a {tokens} hygiene"),
        )
    for rows in (152, 256):
        art = [rows] * EP
        us = {}
        for name, tg in (("served", False), ("token", True), ("served2", False), ("token2", True)):
            stack.token_grid = tg
            static = [
                source_inputs(f"g2a_t/{rows}/{i}", RANK, rows, "uniform") for i in range(rounds)
            ]
            for i in range(2):
                stack_round(env, static[i], art)
            g, _outs = capture_stack_rounds(env, static, art)
            ts = []
            for _ in range(replays):
                torch.cuda.synchronize()
                COMM.Barrier()
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record()
                g.replay()
                b.record()
                b.synchronize()
                ts.append(a.elapsed_time(b) * 1e3 / rounds)
            del g
            us[name] = COMM.allgather(round(statistics.median(ts), 2))
        stack.token_grid = False
        emit(
            what="g2a_timing",
            rows_per_rank=rows,
            rounds_per_graph=rounds,
            replays=replays,
            **{f"{k}_us_per_rank": v for k, v in us.items()},
            **{f"{k}_us_max": max(v) for k, v in us.items()},
            **{f"{k}_us_median": statistics.median(v) for k, v in us.items()},
            clean=check(env.state.non_sentinel() == (0, 0), f"g2a timing {rows} hygiene"),
        )


def stamp(env, rows_list=(256, 160), rounds=8, replays=10, lean=False):
    """The served token-grid dispatch's STAMP instantiation inside full stack rounds (uniform
    routing). Each of the ``rounds`` captured rounds has its own ``rmax x 32`` stamp buffer; after every replay each
    rank reads its buffers: per round, the median over CTAs of st[4] - st[3] (phase 3 -> 4, the receive section) and
    st[6] - st[1]; the last arriver per round = the MIN over ranks of the per-rank median of phase 3 -> 4."""
    import statistics

    stack = env.stack
    saved_grid, saved_lean = stack.token_grid, stack.lean
    stack.token_grid, stack.lean = True, lean
    for rows in rows_list:
        art = [rows] * EP
        bufs = [torch.zeros(rows * 32, dtype=torch.int64, device="cuda") for _ in range(rounds)]
        static = [source_inputs(f"stamp/{rows}/{i}", RANK, rows, "uniform") for i in range(rounds)]
        for i in range(2):
            stack_round(env, static[i], art)
        # capture_stack_rounds' capture, each round with its own stamp buffer (an even round count: the parity rule)
        g = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        COMM.Barrier()
        with torch.cuda.stream(stream), torch.cuda.graph(g, stream=stream):
            for i in range(rounds):
                stack.stamps = bufs[i]
                comm = env.comm
                comm._d8_flat_chain_round = True
                x, sf, ids, sc = comm.dispatch(*static[i], list(art), use_dp_padding=False)
                comm._d8_flat_chain_round = False
                _par, rmax = comm._dispatch_state["d8_stack_round"]
                payload = experts_and_push(env, x, sf, ids, sc)
                comm.combine(payload, all_rank_max_num_tokens=rmax)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        stack.stamps = None
        recv, whole, pre, table, span, ticks = [], [], [], [], [], set()
        roles = []  # per round (data rx end, wr rx end, histogram end, CTA barrier, tables) relative to phase 3
        for _ in range(replays):
            torch.cuda.synchronize()
            COMM.Barrier()
            g.replay()
            torch.cuda.synchronize()
            for b in bufs:
                st = b.view(rows, 32).double().cpu()
                recv.append(statistics.median((st[:, 4] - st[:, 3]).tolist()) / 1e3)
                whole.append(statistics.median((st[:, 6] - st[:, 1]).tolist()) / 1e3)
                pre.append(
                    statistics.median((st[:, 3] - st[:, 1]).tolist()) / 1e3
                )  # prologue + META + sends
                table.append(
                    statistics.median((st[:, 6] - st[:, 4]).tolist()) / 1e3
                )  # warp 0's table build
                # role stamps (slots 7 data tid 2 / 8 wr / 9 histogram tid 148 / 10 after the CTA barrier)
                roles.append(
                    [
                        round(statistics.median((st[:, k] - st[:, 3]).tolist()) / 1e3, 3)
                        for k in (7, 8, 9, 10)
                    ]
                    + [round(statistics.median((st[:, 6] - st[:, 10]).tolist()) / 1e3, 3)]
                )
                # the dispatch kernel's span on this rank after its grid-dependency wait: last CTA end - first CTA start
                span.append((float(st[:, 6].max()) - float(st[:, 1].min())) / 1e3)
            # %globaltimer granularity check: distinct sub-us residues of one buffer's stamps
            ticks |= {
                int(v) % 1000 for v in bufs[0].view(rows, 32)[:, [1, 3, 4, 6]].flatten().tolist()
            }
        del g
        per_rank = COMM.allgather(recv)
        whole_all = COMM.allgather(whole)
        roles_all = COMM.allgather(roles)
        last = [min(per_rank[r][i] for r in range(EP)) for i in range(len(recv))]
        min_rank = [min(range(EP), key=lambda r: per_rank[r][i]) for i in range(len(recv))]
        emit(
            what="stamp_lean" if lean else "stamp",
            ep=EP,
            rows_per_rank=rows,
            rounds=rounds,
            replays=replays,
            last_arriver_phase34_us_median=round(statistics.median(last), 3),
            last_arriver_phase34_us_p10_p90=[
                round(sorted(last)[len(last) // 10], 3),
                round(sorted(last)[(9 * len(last)) // 10], 3),
            ],
            rank_median_phase34_us=[round(statistics.median(v), 3) for v in per_rank],
            min_rank_phase16_us_median=round(
                statistics.median([whole_all[min_rank[i]][i] for i in range(len(recv))]), 3
            ),
            phase13_us_median=round(statistics.median(pre), 3),
            phase46_us_median=round(statistics.median(table), 3),
            timer_distinct_residues_ns=len(ticks),
            # min (last-arriver) rank, median over rounds: [data rx end, wr rx end, histogram end, CTA barrier] -
            # st[3], then st[6] - barrier (warp 0's tables + trigger)
            min_rank_roles_us=[
                round(
                    statistics.median([roles_all[min_rank[i]][i][k] for i in range(len(recv))]), 3
                )
                for k in range(5)
            ],
            dispatch_span_us_median=round(statistics.median(span), 3),
            dispatch_span_us_max_rank_median=round(
                max(statistics.median(v) for v in COMM.allgather(span)), 3
            ),
            round_trip_us=round(statistics.median(last) / max(EP - 1, 1), 3),
            clean=check(env.state.non_sentinel() == (0, 0), f"stamp {rows} hygiene"),
        )
    stack.token_grid, stack.lean = saved_grid, saved_lean


def lean_section(
    env,
    cases=(
        (20, "uniform"),
        (152, "uniform"),
        (256, "uniform"),
        (256, "one_rank"),
        ("uneven", "uniform"),
    ),
    rounds=8,
    replays=10,
):
    """The lean token-grid dispatch (``StackProtocol.lean``) against the served token-grid dispatch on identical
    inputs, at this EP's instantiation (<8, 32> at EP8, <16, 16> at EP16): (1) per case, one stack round each way -- the
    received LX views, the routing metadata (valid prefix), the FC2 rows and the combine output compared bitwise (the
    g2a comparison); (2) per row count 160 / 256, CUDA graphs of ``rounds`` stack rounds served / lean / served / lean,
    replayed ``replays`` times (median us per round per rank)."""
    import statistics

    stack = env.stack
    saved_grid, saved_lean = stack.token_grid, stack.lean
    stack.token_grid = True
    for tokens, routing in cases:
        art = art_of(tokens) if tokens == "uneven" else [int(tokens)] * EP
        pay = source_inputs(f"lean/{tokens}/{routing}", RANK, art[RANK], routing)
        res = {}
        for ln in (False, True):
            stack.lean = ln
            out, info = stack_round(env, pay, art)
            res[ln] = (out, info)
        stack.lean = False
        (o0, i0), (o1, i1) = res[False], res[True]
        took = i0.get("protocol") == "a2a_stack" and i1.get("protocol") == "a2a_stack"
        lx_eq = took and all(torch.equal(bits(a), bits(b)) for a, b in zip(i0["lx"], i1["lx"]))
        meta_eq = False
        if took:
            n_nonexit = int(i0["meta"][4].item())
            perm = int(i0["meta"][5].item())
            meta_eq = (
                torch.equal(i0["meta"][0], i1["meta"][0])
                and torch.equal(i0["meta"][2][:n_nonexit], i1["meta"][2][:n_nonexit])
                and torch.equal(i0["meta"][3][:n_nonexit], i1["meta"][3][:n_nonexit])
                and torch.equal(i0["meta"][4], i1["meta"][4])
                and torch.equal(i0["meta"][5], i1["meta"][5])
            )
            valid = i0["meta"][0][i0["meta"][0] >= 0].long()
            meta_eq = (
                meta_eq
                and torch.equal(i0["meta"][1][valid], i1["meta"][1][valid])
                and perm == int(i1["meta"][5].item())
            )
        g2_eq = took and torch.equal(bits(i0["g2"]), bits(i1["g2"]))
        out_eq = torch.equal(bits(o0), bits(o1))
        emit(
            what="lean_exact",
            ep=EP,
            tokens=tokens,
            routing=routing,
            art=art,
            stack_took=check(took, f"lean {tokens}: stack did not take"),
            lx_bitwise=check(lx_eq, f"lean {tokens}/{routing}: LX views differ"),
            metadata_bitwise=check(meta_eq, f"lean {tokens}/{routing}: routing metadata differs"),
            fc2_bitwise=check(g2_eq, f"lean {tokens}/{routing}: FC2 rows differ"),
            out_bitwise=check(out_eq, f"lean {tokens}/{routing}: combine output differs"),
            clean=check(env.state.non_sentinel() == (0, 0), f"lean {tokens} hygiene"),
        )
    for rows in (160, 256):
        art = [rows] * EP
        us = {}
        for name, ln in (("served", False), ("lean", True), ("served2", False), ("lean2", True)):
            stack.lean = ln
            static = [
                source_inputs(f"lean_t/{rows}/{i}", RANK, rows, "uniform") for i in range(rounds)
            ]
            for i in range(2):
                stack_round(env, static[i], art)
            g, _outs = capture_stack_rounds(env, static, art)
            ts = []
            for _ in range(replays):
                torch.cuda.synchronize()
                COMM.Barrier()
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record()
                g.replay()
                b.record()
                b.synchronize()
                ts.append(a.elapsed_time(b) * 1e3 / rounds)
            del g
            us[name] = COMM.allgather(round(statistics.median(ts), 2))
        stack.lean = False
        emit(
            what="lean_timing",
            ep=EP,
            rows_per_rank=rows,
            rounds_per_graph=rounds,
            replays=replays,
            **{f"{k}_us_per_rank": v for k, v in us.items()},
            **{f"{k}_us_max": max(v) for k, v in us.items()},
            **{f"{k}_us_median": statistics.median(v) for k, v in us.items()},
            clean=check(env.state.non_sentinel() == (0, 0), f"lean timing {rows} hygiene"),
        )
    stack.token_grid, stack.lean = saved_grid, saved_lean


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--rounds", type=int, default=60)
    ap.add_argument(
        "--timing",
        action="store_true",
        help="also time the stack round vs the v2 round (152 / 256)",
    )
    ap.add_argument(
        "--only-timing", action="store_true", help="the setup and the timing section only"
    )
    ap.add_argument(
        "--g2a",
        action="store_true",
        help="token-grid dispatch vs served, bitwise + timing, only",
    )
    ap.add_argument(
        "--stamp", action="store_true", help="also the phase 3 -> 4 measurement (stack16)"
    )
    ap.add_argument(
        "--lean",
        action="store_true",
        help="lean dispatch: bitwise + timing vs served (and, with "
        "--stamp, the lean build's stamps), only",
    )
    args = ap.parse_args()
    t0 = time.time()
    env = Env()
    digests = COMM.allgather((env.stack_lib.digest, env.moe_lib.digest))
    emit(
        what="setup",
        ep=EP,
        experts=EXPERTS,
        node=os.uname().nodename,
        protocols=[p.name for p in env.comm._d8_protocols],
        digests=digests[0],
        agreed_digests=check(len(set(digests)) == 1, "library digests differ across ranks"),
        lx_hop_bytes=[env.state.lx_bytes, env.state.hy_bytes],
        buffer_bytes=sum(t.numel() * t.element_size() for t in env.buffers.values()),
        clean_at_start=check(env.state.non_sentinel() == (0, 0), "regions not sentinel at start"),
        secs=round(time.time() - t0, 1),
    )

    if args.lean:
        lean_section(env)
        if args.stamp:
            stamp(env)
            stamp(env, lean=True)
        verdict = dict(
            what="verdict",
            all_pass=everywhere(not FAILS),
            fails=FAILS,
            ep=EP,
            secs=round(time.time() - t0, 1),
        )
        emit(**verdict)
        if RANK == 0:
            os.makedirs(args.out, exist_ok=True)
            with open(os.path.join(args.out, f"VERDICT_lean_ep{EP}.json"), "w") as f:
                json.dump(verdict, f, indent=1)
        return
    if args.g2a:
        g2a(env)
        verdict = dict(
            what="verdict",
            all_pass=everywhere(not FAILS),
            fails=FAILS,
            ep=EP,
            secs=round(time.time() - t0, 1),
        )
        emit(**verdict)
        return
    if args.only_timing:
        timing(env)
        verdict = dict(
            what="verdict",
            all_pass=everywhere(not FAILS),
            fails=FAILS,
            ep=EP,
            secs=round(time.time() - t0, 1),
        )
        emit(**verdict)
        return
    lib = env.m.ops_moe__prerouted_library
    real = lib.library
    lib.library = (
        (lambda: (_ for _ in ()).throw(RuntimeError("injected build failure")))
        if RANK == 1
        else real
    )
    try:
        lib.load_agreed(env.mapping)
        raised = False
    except RuntimeError as exc:
        raised = "failed to load on at least one rank" in str(exc)
    finally:
        lib.library = real
    emit(
        what="agreed_load_negative",
        injected_rank=1,
        raised_everywhere=check(raised, "agreed load: a rank went on"),
    )

    for entry, op in (
        ("a2a_stack_dispatch", env.m.ops_comm_a2a_stack_dispatch.a2a_stack_dispatch),
        ("prerouted_experts", env.m.ops_moe_prerouted_experts.prerouted_experts),
        ("finalize_push", env.m.ops_moe_finalize_push.finalize_push),
        ("a2a_stack_combine", env.m.ops_comm_a2a_stack_combine.a2a_stack_combine),
    ):
        for c in op.CELLS:
            cell(env, entry, c)
    injection(env)
    graph(env)
    abandon(env)
    abandon_replay(env)
    interleave(env, args.rounds)
    if args.timing:
        timing(env)
    if args.stamp:
        stamp(env)

    verdict = dict(
        what="verdict",
        all_pass=everywhere(not FAILS),
        fails=FAILS,
        ep=EP,
        secs=round(time.time() - t0, 1),
    )
    emit(**verdict)
    if RANK == 0:
        os.makedirs(args.out, exist_ok=True)
        with open(os.path.join(args.out, f"VERDICT_stack_ep{EP}.json"), "w") as f:
            json.dump(verdict, f, indent=1)


if __name__ == "__main__":
    main()
