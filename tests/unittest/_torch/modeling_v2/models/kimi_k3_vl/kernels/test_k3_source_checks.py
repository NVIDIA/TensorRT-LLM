# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""The source checkers of ``_k3_source_checks`` flag the patterns they look for and accept the fixed forms. The
per-kernel ``test_*_source_checks.py`` files run them on the kernels; this file also checks the stock Kimi K3
router-logits kernel and ``k3r_moe/k3_router_exact.py``.

  pytest test_k3_source_checks.py
"""

import ast

import _k3_source_checks as sc
import pytest

pytestmark = pytest.mark.cpu_only


def test_mailbox_checker_catches_the_pattern():
    bad = ["    while not cute.arch.mbarrier_test_wait(mail_full.data_ptr(), 0):", "        pass"]
    bad_blocking = ["    cute.arch.mbarrier_wait(mail_full, 0)"]
    good = ["    while not _test_wait_cluster(mail_full.data_ptr(), 0):", "        pass"]
    good_acquire = ["    _mbar_wait_cluster_acquire(mail_full, 0)"]
    assert sc.cta_scope_mailbox_waits(bad, ("mail_full",)) == [1]
    assert sc.cta_scope_mailbox_waits(bad_blocking, ("mail_full",)) == [1]
    assert sc.cta_scope_mailbox_waits(good, ("mail_full",)) == []
    assert sc.cta_scope_mailbox_waits(good_acquire, ("mail_full",)) == []
    assert sc.waited_at_cluster_scope(good, "mail_full")
    assert sc.waited_at_cluster_scope(good_acquire, "mail_full")
    assert not sc.waited_at_cluster_scope(bad, "mail_full")
    assert not sc.waited_at_cluster_scope(bad_blocking, "mail_full")
    # Only the own-arrival block keeps CTA scope; the same wait before it or in its else branch is flagged.
    own = r"if cutlass\.const_expr\(no_cluster\):"
    branches = (
        bad + ["if cutlass.const_expr(no_cluster):", "    # own arrival"] + bad + ["else:"] + bad
    )
    assert sc.cta_scope_mailbox_waits(branches, ("mail_full",), own) == [1, 8]


def test_fence_checker_catches_the_patterns():
    """The checker flags both missing fences (and accepts the fenced forms)."""
    bad = [
        "def f():",
        "    while not cute.arch.mbarrier_try_wait(acc_full.data_ptr(), 0):",
        "        pass",
        "    acc = prims.tcgen05_ld('32x32b', ptr, num=8)",
        "    prims.tcgen05_wait(prims.Tcgen05Wait.LOAD)",
        "    prims.mbarrier_arrive(acc_empty)",
    ]
    assert [rule for _, rule in sc.violations(bad)] == [
        "tcgen05 op after a wait without fence::after_thread_sync",
        "arrive / barrier after tcgen05.wait::ld without fence::before_thread_sync",
    ]
    good = (
        bad[:3]
        + ["    prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)"]
        + bad[3:5]
        + ["    prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)"]
        + bad[5:]
    )
    assert sc.violations(good) == []


def test_checker_catches_an_unfenced_generic_read():
    """The proxy check flags a tcgen05 read after the wait without fence.proxy.async (and accepts the fenced form)."""
    wait = [
        "def f():",
        "    while not cute.arch.mbarrier_try_wait(",
        "        ab_full_fc1.subview(stage).data_ptr(), phase",
        "    ):",
        "        pass",
    ]
    copy = ["    prims.tcgen05_cp(shape, tmem_ptr, desc)"]
    fence = ['    prims.fence_proxy("async_shared", space=prims.SharedSpace.shared_cta)']
    assert sc.generic_reads(wait + copy, ("ab_full_fc1",)) == [(2, False)]
    assert sc.generic_reads(wait + fence + copy, ("ab_full_fc1",)) == [(2, True)]


def test_router_logits_mailbox_waits_acquire_at_cluster_scope():
    """The router-logits kernel's cross-CTA running-sum mailbox is waited on at cluster scope."""
    sc.check_mailbox_waits(
        "tensorrt_llm._torch.moe.kernels.blackwell.kimi_k3_router_logits", ("mbox_full",)
    )


def test_k3_router_exact_mailbox_waits_acquire_at_cluster_scope() -> None:
    """The Kimi K3 VL exact router kernel acquires its cross-CTA mailbox at cluster scope."""
    path = sc.FAMILY_SOURCE / "kernels/k3r_moe/k3_router_exact.py"
    sc.check_mailbox_waits(path, ("mbox_full",))
    (helper,) = (
        node
        for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name == "_mbar_wait_cluster_acquire"
    )
    wait, fence = helper.body[-2:]
    assert isinstance(wait, ast.While)
    assert ast.unparse(wait.test) == (
        "not prims.mbarrier_try_wait_parity(mbar_ptr, phase, "
        "scope=prims.MBarrierScope.CLUSTER, order=prims.MemOrder.RELAXED)"
    )
    assert ast.unparse(fence) == "prims.fence_sync_restrict(prims.MemOrder.ACQUIRE)"
