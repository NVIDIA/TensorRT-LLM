# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E501
"""Dual-chain shared-EP decode (``dual.DualMode``): the per-step mode agreement across groups, the CUDA graph
floor it sets and the chain a call takes (CPU only: Gloo over a FileStore, two "groups" as two processes)."""

import importlib
import os
import tempfile
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch.distributed as dist
import torch.multiprocessing as mp

from tensorrt_llm._torch.pyexecutor import pre_forward_hooks

_PKG = (
    "tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open."
    "muse_spark_open_816b_a42b_nvfp4__sm_107__tep.kernels.h1_shared.dual"
)


def _dual_module():
    try:
        return importlib.import_module(_PKG)
    except Exception as error:  # the package imports CUDA-only modules on some builds
        pytest.skip(f"dual module not importable here: {error}")


def _mode(dual, group, path):
    shared = SimpleNamespace(n=16, group_size=8, rank=8 * group, gr=0, domain=None)

    class _Dual(dual.DualMode):
        def _pair_group(self):
            store = dist.FileStore(path, 2)
            from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__tep.ops.comm.shared_ep_domain import (
                _gloo_group,
            )

            return _gloo_group(dist.PrefixStore("t", store), group, 2, timedelta(seconds=60))

    return _Dual(shared, 128)


def _reqs(n, ctx=0):
    return SimpleNamespace(generation_requests=[object()] * n, context_requests=[object()] * ctx)


def _worker(group, path, plan, out):
    dual = _dual_module()
    m = _mode(dual, group, path)
    rows = []
    # warmup / capture: no agreement, chain by rows
    with pre_forward_hooks.warmup_scope():
        m.agree(_reqs(3), 8)
        rows.append((m.h1, m.serves_h1(128), m.serves_h1(136), pre_forward_hooks.graph_min_batch()))
    for own in plan[group]:
        m.agree(_reqs(own), 8)
        rows.append((m.h1, m.serves_h1(64), pre_forward_hooks.graph_min_batch()))
    m.agree(_reqs(2, ctx=1), 8)
    rows.append(
        (m.h1, m.local, pre_forward_hooks.graph_min_batch(), pre_forward_hooks.graph_eager())
    )
    # only group 1 has context rows (group 0 a small decode step): still local on both
    m.agree(_reqs(3, ctx=group), 8)
    rows.append((m.h1, m.local, m.serves_h1(64), pre_forward_hooks.graph_eager()))
    # back to decode: the next step agrees as usual
    m.agree(_reqs(3), 8)
    rows.append(
        (
            m.h1,
            m.local,
            pre_forward_hooks.graph_min_batch(),
            pre_forward_hooks.graph_eager(),
            list(m.steps),
        )
    )
    out[group] = rows


def test_dual_agreement_two_groups():
    _dual_module()
    plan = {0: [4, 16, 12, 30, 1], 1: [9, 16, 20, 2, 1]}
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "store")
        out = mp.Manager().dict()
        procs = [mp.Process(target=_worker, args=(g, path, plan, out)) for g in (0, 1)]
        for p in procs:
            p.start()
        for p in procs:
            p.join(120)
            assert p.exitcode == 0
    g0, g1 = out[0], out[1]
    # warmup: mode unset, rows decide (<= 128 rows: H1), no floor
    assert g0[0] == (None, True, False, 0) and g1[0] == g0[0]
    # served steps: both groups agree; H1 iff max(own) <= 16 (128 rows / 8 tokens); floor 17 on shared-EP steps
    want = [
        (True, True, 0),
        (True, True, 0),
        (False, False, 17),
        (False, False, 17),
        (True, True, 0),
    ]
    assert g0[1:6] == want and g1[1:6] == want
    # a step with context rows on any group runs no domain chain on any group: every group eager on its own TEP8 MoE
    assert g0[6] == (False, True, 0, True) and g1[6] == g0[6]
    assert g0[7] == (False, True, False, True) and g1[7] == g0[7]
    assert g0[8] == (True, False, 0, False, [4, 2, 2]) and g1[8] == g0[8]
    pre_forward_hooks.set_graph_min_batch(0)


def test_graph_floor_reset_in_warmup():
    pre_forward_hooks.set_graph_min_batch(17)
    with pre_forward_hooks.warmup_scope():
        assert pre_forward_hooks.warming() and pre_forward_hooks.graph_min_batch() == 0
    assert not pre_forward_hooks.warming() and pre_forward_hooks.graph_min_batch() == 17
    pre_forward_hooks.set_graph_min_batch(pre_forward_hooks.EAGER)
    assert pre_forward_hooks.graph_eager() and pre_forward_hooks.graph_min_batch() == 0
    with pre_forward_hooks.warmup_scope():
        assert not pre_forward_hooks.graph_eager()
    pre_forward_hooks.set_graph_min_batch(0)
