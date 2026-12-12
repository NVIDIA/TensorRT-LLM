#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Offline CPython 3.11+ source-slice proof. No torch, CUDA, checkout mutation or imports from the checkout."""

import argparse
import ast
import contextlib
import enum
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any, NamedTuple, Optional, Sequence
from unittest.mock import patch

SHA = "b6155672f2fe81d47a8e239121daf13e201f6465"
T = "tensorrt_llm/_torch/"
D = T + "modeling_v2/models/qwen4_exp/qwen3_8_flash_next_fp8__sm_10x__default/"
MODEL = D + "modeling.py"
MGR = T + "modules/qwen4_exp/cache_manager.py"
FLA = T + "modules/fla/inforward_snapshot.py"
SCHED = T + "pyexecutor/scheduler/"
C = "ModelingV2Qwen38FlashNextFp8Sm10xDefault"
KEY = "TRTLLM_MODELING_V2_QWEN4_35B_INFORWARD_SNAPSHOT"


def pinned(root, path):
    data = subprocess.check_output(["git", "-C", str(root), "show", f"{SHA}:{path}"], text=True)
    return ast.parse(data, path)


def node(parent, name):
    return next(n for n in parent.body if getattr(n, "name", None) == name)


def class_subset(tree, name, keep):
    c = node(tree, name)
    c.decorator_list = []
    c.body = [n for n in c.body if getattr(n, "name", None) in keep]
    return c


def run(nodes, space):
    future = ast.parse("from __future__ import annotations").body[0]
    exec(
        compile(
            ast.fix_missing_locations(ast.Module(body=[future, *nodes], type_ignores=[])),
            "<pinned-slices>",
            "exec",
        ),
        space,
    )


def assignment(tree, name):
    matches = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == name for t in n.targets)
    ]
    assert len(matches) == 1, name
    return matches[0]


def wrapper(root, work):
    tree = ast.parse((root / MODEL).read_text()) if work else pinned(root, MODEL)
    cs = node(tree, C)
    # Look at the real constructor, not the similarly named constant, pool binder or docstrings.
    writes = [
        n
        for n in ast.walk(cs)
        if isinstance(n, ast.Assign)
        and any(
            isinstance(t, ast.Attribute) and t.attr == "inforward_snapshot_min_main"
            for t in n.targets
        )
    ]
    assert len(writes) == int(work)
    w = dict(os=os)
    wt = pinned(root, D + "weights.py")
    run([assignment(wt, x) for x in ("SWITCH_ON", "SWITCH_OFF")] + [node(wt, "switch")], w)
    g = dict(self=NS(), _weights=NS(switch=w["switch"]))
    if work:
        fi = pinned(root, D + "ops/ssm/flashinfer_chunk_gated_delta_rule.py")
        g["_GDN_INPLACE_MAX_TOKENS"] = ast.literal_eval(assignment(fi, "INPLACE_MAX_TOKENS").value)
        run(
            [assignment(tree, "_INFORWARD_MIN_MAIN"), assignment(tree, "_INFORWARD_ENV"), *writes],
            g,
        )
    return g["self"]


def adapter(root, wrapper_obj, draft):
    util = pinned(root, T + "pyexecutor/_util.py")
    creator = node(util, "KvCacheCreator")
    m = node(
        creator, "_create_one_model_draft_kv_cache_manager" if draft else "_create_kv_cache_manager"
    )
    outer = next(
        n
        for n in ast.walk(m)
        if isinstance(n, ast.Call) and ast.unparse(n.func) == "_create_kv_cache_manager"
    )
    kw = {k.arg: k.value for k in outer.keywords}
    g = dict(self=NS(_model_engine=NS(model=wrapper_obj)))
    g["model_engine"] = eval(
        compile(ast.Expression(kw["model_engine"]), "<actual adapter argument>", "eval"), g
    )
    f = node(util, "_create_kv_cache_manager")
    run([assignment(f, "model")], g)
    inner = next(
        n
        for n in ast.walk(f)
        if isinstance(n, ast.Call)
        and ast.unparse(n.func) == "construct_manager"
        and {"mamba_params", "model"} <= {k.arg for k in n.keywords}
    )
    fields = {k.arg: ast.unparse(k.value) for k in inner.keywords}
    assert (
        fields["is_draft"] == "is_draft"
        and fields["model"] == "model"
        and fields["model_config"] == "_model_config"
        and fields["sparse_attention_config"] == "sparse_attention_config"
    )
    assert "inforward_snapshot_min_main" not in fields
    assert not draft or ast.literal_eval(kw["is_draft"]) is True
    return g["model"]


def setup(root):
    class Base:
        def __init__(self, **kw):
            pass

    class Log:
        info = warning = staticmethod(lambda *args: None)

    g: dict[str, Any] = dict(
        os=os,
        NamedTuple=NamedTuple,
        Sequence=Sequence,
        Optional=Optional,
        logger=Log(),
        MambaHybridCacheManagerV2=Base,
        uses_gdn_fused_verify=lambda m: False,
        uses_gdn_mtp_replay=lambda m: False,
        _is_disagg_context_server=lambda v: False,
        override=lambda f: f,
        enum=enum,
    )
    fl = pinned(root, FLA)
    run(
        [n for n in fl.body if isinstance(n, ast.Assign)]
        + [
            node(fl, x)
            for x in (
                "_env_positive_int",
                "InforwardSnapshotEntry",
                "InforwardSnapshots",
                "InforwardSnapshotHost",
            )
        ],
        g,
    )
    run(
        [
            node(pinned(root, T + "pyexecutor/config_utils.py"), "is_qwen4_exp"),
            class_subset(
                pinned(root, MGR),
                "Qwen4ExpHybridCacheManager",
                {"__init__", "_inforward_extra_restore_buffers"},
            ),
        ],
        g,
    )
    s = pinned(root, SCHED + "scheduler_v2.py")
    g["ContextChunkingPolicy"] = NS(FORCE_CHUNK="force")
    g["get_draft_token_length"] = lambda r: len(r.py_draft_tokens)
    helpers = pinned(root, SCHED + "scheduler.py")
    run(
        [
            node(s, "ScheduleAction"),
            node(helpers, "_get_forced_context_chunk_size"),
            node(helpers, "_is_forced_context_chunk_boundary"),
        ],
        g,
    )
    g.update(_is_midchunk_snapshot_point=lambda *a: False, _is_midchunk_pass_point=lambda *a: False)
    cls = class_subset(
        s, "KVCacheV2Scheduler", {"_inforward_snapshot_point", "_try_schedule_context_chunked"}
    )
    cls.bases = []
    run([cls], g)
    # The outer scheduling pass supplies this exact generation-dependent row budget.
    all_sched = node(pinned(root, SCHED + "scheduler_v2.py"), "KVCacheV2Scheduler")
    g["budget_gate"] = next(
        n
        for n in ast.walk(all_sched)
        if isinstance(n, ast.Assign)
        and isinstance(n.value, ast.IfExp)
        and any(ast.unparse(t) == "self._inforward_snapshot_rows_left" for t in n.targets)
    )
    return g


def manager(g, m, draft=False):
    mgr = g["Qwen4ExpHybridCacheManager"](
        model_config=NS(pretrained_config=NS(architectures=["Qwen4ExpForCausalLM"])),
        model=m,
        is_draft=draft,
    )
    cfg = NS(
        enable_block_reuse=True, mamba_state_config=NS(additional_snapshot_offsets_from_end=[2])
    )
    mgr.__dict__.update(
        local_num_mamba_layers=0 if draft else 30,
        ssm_bytes=1048576,
        conv_bytes=49152,
        _state_layout=NS(conv_state_layout="q_k_v"),
        mapping=NS(pp_size=1),
        is_draft=draft,
        max_batch_size=160,
        kv_cache_config=cfg,
        enable_block_reuse=True,
    )
    rows, b = g["InforwardSnapshots"].layout(mgr) if mgr._supports_inforward_snapshot else (0, 0)
    mgr._inforward_snapshots.rows = rows
    mgr._inforward_snapshots.min_main = mgr._inforward_min_main_request if rows else 0
    mgr._inforward_snapshots.max_tail = 2 if rows else 0
    return mgr, b


class Request(NS):
    @property
    def is_last_context_chunk(self):
        return self.context_chunk_size == self.context_remaining_length


def schedule(
    g, mgr, cases, *, mixed=False, budget=8192, start=0, points=None, mm=False, recovery=False
):
    s = g["KVCacheV2Scheduler"]()
    s.__dict__.update(
        kv_cache_manager=mgr,
        chunking_policy="force",
        max_context_length=8192,
        chunk_unit_size=32,
        _ctx_unverified_short=set(),
        _ctx_decoder_hold_window=False,
        _inforward_snapshot_rows=mgr.inforward_snapshot_rows,
        _has_context_chunk_budget=lambda b: b.remaining_tokens > 0,
        _prepare_context_pair=lambda r: True,
        _pregrown_context_tokens=lambda r: 0,
        _align_chunk_to_mm_block=lambda r, size, *args: size,
        _try_allocate_context=lambda r, n: True,
        _try_schedule_cross_context=lambda r: g["ScheduleAction"].SCHEDULED,
    )
    mgr.context_replay_tokens = lambda r: 0 if recovery else None
    run([g["budget_gate"]], dict(self=s, scheduled_gen=[object()] if mixed else []))
    reqs = []
    for rid, length in enumerate(cases):
        r = Request(
            context_remaining_length=length - start,
            prompt_len=length,
            context_current_position=start,
            py_request_id=rid,
            py_mamba_inforward_snapshot_point=None,
            is_dummy_request=False,
            py_multimodal_data={"mm_bidirectional_blocks": mm},
            py_draft_tokens=[],
            expect_snapshot_points=[length - 2] if points is None else points,
        )
        action, charge, _ = s._try_schedule_context_chunked(
            r, NS(remaining_tokens=budget), lambda r: False
        )
        assert action is g["ScheduleAction"].SCHEDULED
        budget -= charge
        reqs.append(r)
    batch = NS(context_requests=reqs, generation_requests=[object()] if mixed else [])
    mgr._plan_inforward_snapshots(batch)
    assert all(r.py_mamba_inforward_snapshot_point is None for r in reqs)
    return [r.context_chunk_size for r in reqs], mgr.inforward_snapshot_plan.copy()


def finish_oracle(g, mgr):
    # Sentinel rows exercise the *actual* InforwardSnapshots.finish and Qwen extra buffers.
    # The fake native commit records the pool at call time, then gives back a different live slot.
    class Plane(list):
        def index_select(self, axis, index):
            assert axis == 0
            return [self[i] for i in index]

        def index_copy_(self, axis, index, source):
            assert axis == 0
            for i, v in zip(index, source):
                self[i] = v

    class Stack(list):
        device = "cpu"

        def unbind(self, axis):
            assert axis == 0
            return list(self)

    class Cache:
        is_active = True
        num_committed_tokens = 0
        history_length = 0

        def __init__(self, j):
            self.j = j
            self.snap = None

        def resize(self, cap, p):
            assert cap is None
            self.history_length = p
            return True

        def commit(self, tokens):
            assert self.history_length == len(tokens) == 94
            self.snap = [pool[self.j] for pool in pools]
            self.num_committed_tokens = len(tokens)

        def get_ssm_block_base_index(self, group):
            return self.j + 2

    pools = [Plane([10 * i + j for j in range(4)]) for i in range(4)]
    stage = [Plane([100 + i * 10 + j for j in range(2)]) for i in range(4)]
    snap = mgr._inforward_snapshots
    snap.rows = 2
    snap._stage_ssm = Stack([stage[0]])
    snap._stage_conv = Stack([stage[1]])
    mgr.all_ssm_states = [pools[0]]
    mgr.all_conv_states = [pools[1]]
    mgr._inforward_stage_ple = {1: (stage[2], stage[3])}
    mgr._ple_conv_states = {1: pools[2]}
    mgr._ple_ngram_contexts = {1: pools[3]}
    mgr._stream = None
    mgr.ssm_layer_group_id = 0
    mgr._branch_snapshot_points = {}
    mgr.kv_cache_map = {i: Cache(i) for i in range(2)}
    mgr._reuse_token_source = lambda r: list(range(96))
    mgr._augment_tokens_for_block_reuse = lambda tokens, req, start, end: tokens[start:end]
    _, plan = schedule(g, mgr, [96, 96])
    assert len(plan) == 2
    batch = NS(context_requests=[NS(py_request_id=i, is_dummy_request=False) for i in [1, 0]])
    g.update(
        torch=NS(cuda=NS(stream=lambda _: contextlib.nullcontext())),
        _host_slots_to_device=lambda ids, device: ids,
    )
    mgr.finish_inforward_snapshots(batch)
    for j, cache in mgr.kv_cache_map.items():
        assert cache.snap == [i * 10 + j for i in range(4)]
        assert [pool[j + 2] for pool in pools] == [100 + i * 10 + j for i in range(4)]
    assert not snap.plan
    print(
        "finish: 2 reverse-order entries; committed P from old slots, "
        "restored staged L into post-commit slots, including PLE conv and IDs"
    )


def main(root):
    g = setup(root)
    with patch.dict(os.environ, {}, clear=True):
        for base, flag in [(True, "1"), (False, ""), (False, "0"), (False, "1")]:
            os.environ[KEY] = flag
            w = wrapper(root, not base)
            tm, _ = manager(g, adapter(root, w, False))
            dm, _ = manager(g, adapter(root, w, True), True)
            actual = (
                tm._inforward_min_main_request,
                tm.inforward_snapshot_rows,
                dm._inforward_min_main_request,
                dm.inforward_snapshot_rows,
            )
            assert actual == ((65, 8, 0, 0) if not base and flag == "1" else (0, 0, 0, 0))
            print(
                "base" if base else "candidate",
                repr(flag),
                "target(min,rows),draft(min,rows)",
                actual,
            )
        _, row_bytes = manager(g, w)
        assert row_bytes == 32931840

        def check(name, expected, nplan, *args, **kw):
            sizes, plan = schedule(g, tm, *args, **kw)
            assert sizes == expected and len(plan) == nplan, (name, sizes, plan)
            for e in plan.values():
                assert e.num_after == 2 and e.num_before >= 65
            print(name, sizes, "planned", list(plan))

        check("carried final chunk", [4092], 1, [81916], start=77824)
        check("mixed", [4090], 0, [81916], start=77824, mixed=True)
        check("insufficient budget", [4090], 0, [81916], start=77824, budget=4091)
        check("before P 64", [64], 0, [66])
        check("before P 65", [67], 1, [67])
        check("not last point", [128], 0, [400], points=[128, 398])
        check("bidirectional MM", [398], 0, [400], mm=True)
        check("recovery", [398], 0, [400], recovery=True)
        check("overflow still schedules normally", [96] * 8 + [94], 8, [96] * 9)
        finish_oracle(g, tm)
        os.environ["TRTLLM_INFORWARD_SNAPSHOT_MAX_ROWS"] = "1"
        tm, _ = manager(g, w)
        check("one row", [96, 94], 1, [96, 96])
        print(
            "default stage bytes",
            8 * (row_bytes + 8192 * 9 * 2 + 2 * 8),
            "one row",
            row_bytes + 8192 * 9 * 2 + 2 * 8,
        )
    print(
        "PASS: exact model-fact assignment, factory arguments, constructor, layout, row gate, chunk sizing and plan. "
        "Pool I/O and surrounding admission mocked; not a GPU or full-import test."
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    a = ap.parse_args()
    main(a.root.resolve())
