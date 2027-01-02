# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import gc
import importlib
import threading
import weakref
from types import SimpleNamespace

import pytest
import torch
from test_common.rank_barrier import (
    BoundedGroupComm,
    BoundedMpiParent,
    FullWorldMpiParent,
    run_ranks,
)

from tensorrt_llm._torch.distributed import ops as dist_ops
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp2 import (
    dspark as flash_tp2_dspark,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp2 import (
    modeling as flash_tp2_modeling,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp2.kernels import (
    m3_mc_allreduce as flash_tp2_mc,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp4 import (
    dspark as flash_tp4_dspark,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp2 import (
    modeling as tp2_modeling,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp2.ops import (
    m3_mc_allreduce as tp2_mc,
)
from tensorrt_llm.llmapi.llm_args import EagleDecodingConfig
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.cpu_only

_SM107_TARGETS = (
    (
        "tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp2.modeling",
        "tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp2.ops.m3_mc_allreduce",
        2,
    ),
    (
        "tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp4.modeling",
        "tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp4.ops.m3_mc_allreduce",
        4,
    ),
    (
        "tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp8.modeling",
        "tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp8.ops.m3_mc_allreduce",
        8,
    ),
    (
        "tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp2.modeling",
        "tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp2.kernels.m3_mc_allreduce",
        2,
    ),
    (
        "tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp4.modeling",
        "tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp4.kernels.m3_mc_allreduce",
        4,
    ),
    (
        "tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp8.modeling",
        "tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp8.kernels.m3_mc_allreduce",
        8,
    ),
)


@pytest.fixture(autouse=True)
def _clear_mcast_caches():
    def _clear():
        cached = getattr(dist_ops, "_mcast_device_supported_cached", None)
        if cached is not None:
            cached.cache_clear()

    _clear()
    yield
    _clear()


def test_deployment_workspace_ownership_and_lifecycle(monkeypatch):
    """Each deployment owns its workspace store, does zero env reads on warm hits, and releases on GC."""
    monkeypatch.setattr(tp2_mc, "_WORKSPACE", {})
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(dist_ops, "mpi_disabled", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)

    # Exercise production McAllReduceWorkspace.create under non-MPI ProcessGroup (no mpi_comm()).
    monkeypatch.setattr(
        dist_ops,
        "mpi_comm",
        lambda: pytest.fail("MPI must not be called when mpi_disabled() is True"),
    )

    def _fake_make_buffer(comm, nbytes, mapping, use_fabric):
        del nbytes, mapping, use_fabric
        buf = torch.zeros(64, dtype=torch.int32)
        return SimpleNamespace(
            comm=comm,
            get_uc_buffer=lambda rank, shape, dtype, offset: buf,
            get_mc_buffer=lambda shape, dtype, offset: buf,
        )

    monkeypatch.setattr(dist_ops, "_make_mnnvl_mcast_buffer", _fake_make_buffer)
    monkeypatch.setattr(
        tp2_mc.McAllReduceWorkspace,
        "flags_for",
        lambda self, cluster: torch.zeros(8, dtype=torch.int32),
    )

    # Deployment 1 (unsupported): declines on both ranks, writes nothing to store or _WORKSPACE.
    pg_declined = BoundedGroupComm(2)
    declined_stores = [{}, {}]
    declined_ranks = [
        SimpleNamespace(
            tp_size=2,
            tp_rank=r,
            local_rank=r,
            tp_group=[0, 1],
            tp_group_pg=pg_declined,
            enable_attention_dp=False,
            is_multi_node=lambda: False,
        )
        for r in (0, 1)
    ]
    monkeypatch.setattr(
        dist_ops,
        "mcast_device_supported",
        lambda device_idx, use_fabric_handle=False: False,
        raising=False,
    )
    declined_ok = run_ranks(
        [lambda m=m: dist_ops.mcast_group_supported(m, False) for m in declined_ranks],
        on_error=pg_declined.abort,
    )
    assert declined_ok == [False, False]
    res_declined = run_ranks(
        [
            lambda m=declined_ranks[r], s=declined_stores[r], ok=declined_ok[r]: (
                tp2_mc.get_workspace(m, 6144, store=s, mc_supported=ok)
            )
            for r in (0, 1)
        ],
        on_error=pg_declined.abort,
    )
    assert res_declined == [None, None]
    assert declined_stores == [{}, {}]
    assert tp2_mc._WORKSPACE == {}

    # Deployment 2 (capable): each rank owns its own McBuckets in its own store, using pg_capable.
    pg_capable = BoundedGroupComm(2)
    capable_stores = [{}, {}]
    capable_ranks = [
        SimpleNamespace(
            tp_size=2,
            tp_rank=r,
            local_rank=r,
            tp_group=[0, 1],
            tp_group_pg=pg_capable,
            enable_attention_dp=False,
            is_multi_node=lambda: False,
        )
        for r in (0, 1)
    ]
    monkeypatch.setattr(
        dist_ops,
        "mcast_device_supported",
        lambda device_idx, use_fabric_handle=False: True,
        raising=False,
    )
    capable_ok = run_ranks(
        [lambda m=m: dist_ops.mcast_group_supported(m, False) for m in capable_ranks],
        on_error=pg_capable.abort,
    )
    assert capable_ok == [True, True]
    res_capable = run_ranks(
        [
            lambda m=capable_ranks[r], s=capable_stores[r], ok=capable_ok[r]: (
                tp2_mc.get_workspace(m, 6144, store=s, mc_supported=ok)
            )
            for r in (0, 1)
        ],
        on_error=pg_capable.abort,
    )
    assert res_capable[0] is not None and res_capable[1] is not None
    assert res_capable[0] is not res_capable[1]
    for r in (0, 1):
        assert res_capable[r] is capable_stores[r][6144]
        assert res_capable[r].workspaces[0].rank == r
        assert res_capable[r].workspaces[0].comm is pg_capable
    assert tp2_mc._WORKSPACE == {}

    # Warm deployment hits perform zero TLLM_DISABLE_MPI / mpi_disabled() reads; declined stays None.
    monkeypatch.setattr(
        dist_ops,
        "mpi_disabled",
        lambda: pytest.fail("warm get_workspace lookup must not read TLLM_DISABLE_MPI"),
    )
    for _ in range(10):
        for r in (0, 1):
            assert (
                tp2_mc.get_workspace(
                    capable_ranks[r], 6144, store=capable_stores[r], mc_supported=True
                )
                is res_capable[r]
            )
            assert (
                tp2_mc.get_workspace(
                    declined_ranks[r], 6144, store=declined_stores[r], mc_supported=False
                )
                is None
            )

    # Dropping deployments releases both ProcessGroups and their workspaces cleanly.
    pg_refs = [weakref.ref(pg_declined), weakref.ref(pg_capable)]
    ws_refs = [weakref.ref(res_capable[0]), weakref.ref(res_capable[1])]
    del pg_declined, pg_capable, declined_ranks, capable_ranks
    del declined_stores, capable_stores, res_capable
    gc.collect()
    assert all(ref() is None for ref in pg_refs)
    assert all(ref() is None for ref in ws_refs)

    # Routed full-world TP2 MPI (matching minimax_m3/routing.py): 12 deployments borrow the parent
    # communicator directly with zero Create_group calls, keeping every bucket's communicator live.
    monkeypatch.setattr(dist_ops, "mpi_disabled", lambda: False)
    full_parent = FullWorldMpiParent(2)
    monkeypatch.setattr(dist_ops, "mpi_comm", lambda: full_parent)
    full_ranks = [Mapping(world_size=2, rank=r, gpus_per_node=2, tp_size=2) for r in (0, 1)]

    def _alloc_full(r: int, store: dict):
        full_parent.set_rank(r)
        ws = tp2_mc.get_workspace(full_ranks[r], 6144, store=store, mc_supported=True)
        assert ws is not None
        for b in ws.workspaces:
            assert b.comm is full_parent
            assert b.comm.allreduce(1) == 2
        return ws

    for _ in range(12):
        stores = [{}, {}]
        out = run_ranks(
            [lambda r=r, s=stores[r]: _alloc_full(r, s) for r in (0, 1)],
            on_error=full_parent.abort,
        )
        assert out[0] is not None and out[1] is not None
        del stores, out
    gc.collect()
    assert full_parent.create_group_calls == 0
    assert full_parent.free_calls == 0

    # Asymmetric flag-allocation failure on routed full-world TP2: rank 0 fails on bucket 0 while
    # rank 1 succeeds on every bucket. All collective bucket allocations finish in order and both
    # ranks agree on flag-setup failure without hanging or caching partial workspaces.
    def _rank0_first_bucket_flag_fail(self, cluster):
        del cluster
        if self.rank == 0 and self.max_tokens == tp2_mc.BUCKETS[0]:
            raise RuntimeError("simulated flag alloc failure")
        return torch.zeros(8, dtype=torch.int32)

    monkeypatch.setattr(
        tp2_mc.McAllReduceWorkspace,
        "flags_for",
        _rank0_first_bucket_flag_fail,
    )
    fail_stores = [{}, {}]
    before_ar = full_parent.allreduce_calls
    _, alloc_errs = run_ranks(
        [
            lambda r=r, m=full_ranks[r], s=fail_stores[r]: (
                full_parent.set_rank(r),
                tp2_mc.get_workspace(m, 6144, store=s, mc_supported=True),
            )[1]
            for r in (0, 1)
        ],
        on_error=full_parent.abort,
        allow_errors=True,
    )
    assert isinstance(alloc_errs[0], RuntimeError) and "flag alloc failure" in str(alloc_errs[0])
    assert isinstance(alloc_errs[1], RuntimeError) and "another rank" in str(alloc_errs[1])
    assert fail_stores == [{}, {}]
    assert full_parent.allreduce_calls - before_ar == 2 * (2 * len(tp2_mc.BUCKETS) + 1)
    assert full_parent.create_group_calls == 0
    assert full_parent.free_calls == 0
    monkeypatch.setattr(
        tp2_mc.McAllReduceWorkspace,
        "flags_for",
        lambda self, cluster: torch.zeros(8, dtype=torch.int32),
    )

    # Local buffer-initialization failure on rank 0 during the second bucket (uc.fill_ raises):
    # both ranks still participate in McAllReduceWorkspace.create's vote without stranding peers.
    r0_bucket_allocs = 0

    def _second_bucket_fill_fail(comm, nbytes, mapping, use_fabric):
        nonlocal r0_bucket_allocs
        del nbytes, use_fabric
        is_second = False
        if mapping.tp_rank == 0:
            r0_bucket_allocs += 1
            is_second = r0_bucket_allocs == 2
        buf = torch.zeros(64, dtype=torch.int32)
        if is_second:

            class _FailingBuf:
                def fill_(self, value):
                    del value
                    raise RuntimeError("simulated uc.fill_ failure on bucket 2")

            uc_buf = _FailingBuf()
        else:
            uc_buf = buf
        return SimpleNamespace(
            comm=comm,
            get_uc_buffer=lambda rank, shape, dtype, offset: uc_buf,
            get_mc_buffer=lambda shape, dtype, offset: buf,
        )

    monkeypatch.setattr(dist_ops, "_make_mnnvl_mcast_buffer", _second_bucket_fill_fail)
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp2.kernels import (
        m3_mc_allreduce as flash_tp2_mc,
    )
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp4.kernels import (
        m3_mc_allreduce as flash_tp4_mc,
    )
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp8.kernels import (
        m3_mc_allreduce as flash_tp8_mc,
    )

    for mod, tp, parent, ranks in (
        (tp2_mc, 2, full_parent, full_ranks),
        (flash_tp2_mc, 2, full_parent, full_ranks),
        (
            flash_tp4_mc,
            4,
            FullWorldMpiParent(4),
            [Mapping(world_size=4, rank=r, gpus_per_node=4, tp_size=4) for r in range(4)],
        ),
        (
            flash_tp8_mc,
            8,
            FullWorldMpiParent(8),
            [Mapping(world_size=8, rank=r, gpus_per_node=8, tp_size=8) for r in range(8)],
        ),
    ):
        r0_bucket_allocs = 0
        monkeypatch.setattr(dist_ops, "mpi_comm", lambda p=parent: p)
        init_fail_stores = [{} for _ in range(tp)]
        _, init_errs = run_ranks(
            [
                lambda r=r, m=ranks[r], s=init_fail_stores[r], p=parent, fn=mod.get_workspace: (
                    p.set_rank(r),
                    fn(m, 6144, store=s, mc_supported=True),
                )[1]
                for r in range(tp)
            ],
            on_error=parent.abort,
            allow_errors=True,
        )
        assert isinstance(init_errs[0], RuntimeError) and "uc.fill_ failure" in str(init_errs[0])
        assert all(
            isinstance(err, RuntimeError) and "another rank" in str(err) for err in init_errs[1:]
        ), init_errs
        assert init_fail_stores == [{} for _ in range(tp)]
        assert parent.create_group_calls == 0
        assert (
            run_ranks(
                [lambda r=r, p=parent: (p.set_rank(r), p.allreduce(1))[1] for r in range(tp)],
                on_error=parent.abort,
            )
            == [tp] * tp
        )
    monkeypatch.setattr(dist_ops, "mpi_comm", lambda: full_parent)
    monkeypatch.setattr(dist_ops, "_make_mnnvl_mcast_buffer", _fake_make_buffer)

    # Cross-node cold lookup forwards use_fabric_handle=True: multicast supported on both ranks but
    # fabric handles denied on rank 1 -> both return None without calling allocator; capable control
    # passes use_fabric=True to _make_mnnvl_mcast_buffer.
    cross_ranks = [Mapping(world_size=2, rank=r, gpus_per_node=1, tp_size=2) for r in (0, 1)]
    fabric_seen: list[bool] = []

    def _recording_make_buffer(comm, nbytes, mapping, use_fabric):
        fabric_seen.append(bool(use_fabric))
        return _fake_make_buffer(comm, nbytes, mapping, use_fabric)

    monkeypatch.setattr(dist_ops, "_make_mnnvl_mcast_buffer", _recording_make_buffer)
    monkeypatch.setattr(
        dist_ops,
        "mcast_device_supported",
        lambda device_idx, use_fabric_handle=False: (
            not use_fabric_handle or full_parent.Get_rank() == 0
        ),
        raising=False,
    )
    cross_declined = run_ranks(
        [
            lambda r=r, m=cross_ranks[r]: (
                full_parent.set_rank(r),
                tp2_mc.get_workspace(m, 6144, store={}),
            )[1]
            for r in (0, 1)
        ],
        on_error=full_parent.abort,
    )
    assert cross_declined == [None, None]
    assert fabric_seen == []

    monkeypatch.setattr(
        dist_ops,
        "mcast_device_supported",
        lambda device_idx, use_fabric_handle=False: True,
        raising=False,
    )
    cross_capable = run_ranks(
        [
            lambda r=r, m=cross_ranks[r]: (
                full_parent.set_rank(r),
                tp2_mc.get_workspace(m, 6144, store={}),
            )[1]
            for r in (0, 1)
        ],
        on_error=full_parent.abort,
    )
    assert all(ws is not None for ws in cross_capable)
    assert fabric_seen == [True] * (2 * len(tp2_mc.BUCKETS))
    monkeypatch.setattr(dist_ops, "_make_mnnvl_mcast_buffer", _fake_make_buffer)

    # No-store fallback binds to the active MPI parent: replacing parent A with unsupported parent B
    # using the same rank numbers (0, 1) must decline instead of returning parent A's handle.
    parent_a = FullWorldMpiParent(2)
    monkeypatch.setattr(dist_ops, "mpi_comm", lambda: parent_a)
    ranks_ab = [Mapping(world_size=2, rank=r, gpus_per_node=2, tp_size=2) for r in (0, 1)]
    out_a = run_ranks(
        [
            lambda r=r, m=ranks_ab[r]: (parent_a.set_rank(r), tp2_mc.get_workspace(m, 6144))[1]
            for r in (0, 1)
        ],
        on_error=parent_a.abort,
    )
    assert all(ws is not None for ws in out_a)
    assert parent_a.create_group_calls == 0

    parent_b = FullWorldMpiParent(2)
    monkeypatch.setattr(dist_ops, "mpi_comm", lambda: parent_b)
    monkeypatch.setattr(
        dist_ops,
        "mcast_device_supported",
        lambda device_idx, use_fabric_handle=False: False,
        raising=False,
    )
    out_b = run_ranks(
        [
            lambda r=r, m=ranks_ab[r]: (parent_b.set_rank(r), tp2_mc.get_workspace(m, 6144))[1]
            for r in (0, 1)
        ],
        on_error=parent_b.abort,
    )
    assert out_b == [None, None]
    assert parent_b.create_group_calls == 0


class _PerRankWorkspaceCache:
    """Isolate module-level ``_WORKSPACE`` per simulated rank thread (matching per-process globals)."""

    def __init__(self, rank_tls: threading.local) -> None:
        self._rank_tls = rank_tls
        self._per_rank: dict[int, dict] = {}

    def _bucket(self) -> dict:
        return self._per_rank.setdefault(self._rank_tls.rank, {})

    def get(self, key, default=None):
        return self._bucket().get(key, default)

    def __setitem__(self, key, value) -> None:
        self._bucket()[key] = value

    def __getitem__(self, key):
        return self._bucket()[key]

    def __contains__(self, key) -> bool:
        return key in self._bucket()


def test_capable_target_and_drafter_share_one_workspace_store_during_capture(monkeypatch):
    """Preservation control: build_dspark drafter reuses target's warmed buckets in capture with 0 extra allocs."""
    rank_tls = threading.local()
    monkeypatch.setattr(flash_tp2_mc, "_WORKSPACE", _PerRankWorkspaceCache(rank_tls))
    mpi_parent = FullWorldMpiParent(2, forbid_create_group=False)
    monkeypatch.setattr(dist_ops, "mpi_disabled", lambda: False)
    monkeypatch.setattr(dist_ops, "mpi_comm", lambda: mpi_parent)
    monkeypatch.setattr("tensorrt_llm._utils.mpi_comm", lambda: mpi_parent)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(
        dist_ops,
        "mcast_device_supported",
        lambda device_idx, use_fabric_handle=False: True,
        raising=False,
    )
    create_calls = 0

    def _fake_make_buffer(comm, nbytes, mapping, use_fabric):
        nonlocal create_calls
        del nbytes, mapping, use_fabric
        create_calls += 1
        buf = torch.zeros(64, dtype=torch.int32)
        return SimpleNamespace(
            comm=comm,
            get_uc_buffer=lambda rank, shape, dtype, offset: buf,
            get_mc_buffer=lambda shape, dtype, offset: buf,
        )

    monkeypatch.setattr(dist_ops, "_make_mnnvl_mcast_buffer", _fake_make_buffer)
    monkeypatch.setattr(
        flash_tp2_mc.McAllReduceWorkspace,
        "flags_for",
        lambda self, cluster: torch.zeros(8, dtype=torch.int32),
    )
    monkeypatch.setattr(flash_tp2_dspark, "is_standalone_dspark", lambda spec: True)
    monkeypatch.setattr(
        flash_tp2_dspark.ModelConfig,
        "from_pretrained",
        classmethod(lambda cls, *a, **kw: SimpleNamespace(extra_attrs={})),
    )
    monkeypatch.setattr(flash_tp2_dspark, "external_drafter_config_kwargs", lambda mc, s: {})
    monkeypatch.setattr(flash_tp2_dspark, "keep_drafter_kv_dtype", lambda dc: None)
    monkeypatch.setattr(flash_tp2_dspark, "should_use_separate_draft_kv_cache", lambda s: False)
    monkeypatch.setattr(
        flash_tp2_dspark,
        "get_draft_model",
        lambda mc, dc, head, model: SimpleNamespace(
            fc=None, _dflash_fc_split=None, layers=[], logits_processor=None
        ),
    )
    monkeypatch.setattr(flash_tp2_dspark, "install_draft_oneshot_allreduce", lambda d, m: 0)

    def _fake_worker_init(self, spec, mapping, use_separate_draft_kv_cache=False) -> None:
        self.spec_config = spec
        self.mapping = mapping
        self.use_separate_draft_kv_cache = use_separate_draft_kv_cache

    monkeypatch.setattr(
        flash_tp2_dspark.DSparkWorker,
        "__init__",
        _fake_worker_init,
    )
    monkeypatch.setattr(
        flash_tp2_dspark.DSparkWorker,
        "set_draft_model",
        lambda self, dm: setattr(self, "draft_model", dm),
    )
    monkeypatch.setattr(flash_tp2_dspark, "S9B_MC", True)
    monkeypatch.setattr(flash_tp2_dspark, "install_draft_swiglu", lambda dm: 0)
    monkeypatch.setattr(flash_tp2_dspark, "routes_line", lambda *a, **kw: "")

    ranks = [Mapping(world_size=2, rank=r, gpus_per_node=2, tp_size=2) for r in (0, 1)]

    # 1. Construct each rank's drafter via production build_dspark(shell, model_config).
    shells = [
        SimpleNamespace(
            lm_head=None,
            logits_processor=None,
            epilogue=[],
            model=SimpleNamespace(
                mapping=ranks[r],
                rms_eps=1e-6,
                mc_supported=True,
                _mc_workspaces={},
            ),
        )
        for r in (0, 1)
    ]
    model_configs = [
        SimpleNamespace(
            mapping=ranks[r],
            spec_config=SimpleNamespace(speculative_model="draft", max_draft_len=0),
            extra_attrs={},
        )
        for r in (0, 1)
    ]
    built = run_ranks(
        [
            lambda r=r: (
                mpi_parent.set_rank(r),
                flash_tp2_dspark.build_dspark(shells[r], model_configs[r]),
            )[1]
            for r in (0, 1)
        ],
        on_error=mpi_parent.abort,
    )
    drafts = [b[1] for b in built]
    workers = [b[2] for b in built]

    # 2. Target warms up eagerly through production _mc_allreduce_norm (one bucket set per rank).
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    warm_seen: list[object] = [None, None]
    cap_seen: list[object] = [None, None]

    def _fake_mc_op(partial, residual, norm_w, eps, workspace, **kwargs):
        del norm_w, eps, kwargs
        if torch.cuda.is_current_stream_capturing():
            cap_seen[rank_tls.rank] = workspace
        else:
            warm_seen[rank_tls.rank] = workspace
        return partial, residual

    monkeypatch.setattr(flash_tp2_mc, "m3_mc_allreduce_norm", _fake_mc_op)
    x = torch.zeros((2, 6144), dtype=torch.bfloat16)
    norm_w = torch.ones(6144, dtype=torch.bfloat16)

    def _warm_rank(r: int):
        mpi_parent.set_rank(r)
        rank_tls.rank = r
        return flash_tp2_modeling._mc_allreduce_norm(shells[r].model, x, None, x, norm_w)

    run_ranks(
        [lambda r=r: _warm_rank(r) for r in (0, 1)],
        on_error=mpi_parent.abort,
    )
    assert create_calls == 2 * len(flash_tp2_mc.BUCKETS)
    assert all(ws is not None for ws in warm_seen)

    # 3. Both build_dspark workers run prebuild, and their installed _s9b_mc_op reuses the target's
    # warmed buckets during CUDA-graph capture with zero additional bucket allocations.
    installed_ops: list[object] = [None, None]
    for r in (0, 1):
        w = workers[r]
        for hook in flash_tp2_dspark._WORKER_HOOKS:
            setattr(w, hook, lambda *a, **kw: True)
        w.enable_fc_tp_split = lambda *a, **kw: False
        w.enable_fused_ar_norm_op = lambda dm, op, idx=r: (
            installed_ops.__setitem__(idx, op),
            True,
        )[1]
        w._tf_prebuild = lambda *a, **kw: None
        w.prebuild_s4 = lambda *a, **kw: False
        w._prebuild_draft_heads = lambda *a, **kw: None
        w._prebuild_a1 = lambda *a, **kw: None
        w._prebuild_draft_a1 = lambda *a, **kw: None
        w._prebuild_mcag = lambda *a, **kw: 0
        w._nnt_fold_target = None
        w._tg = None
    run_ranks(
        [
            lambda r=r: (
                mpi_parent.set_rank(r),
                setattr(rank_tls, "rank", r),
                workers[r].prebuild(None, drafts[r]),
            )[2]
            for r in (0, 1)
        ],
        on_error=mpi_parent.abort,
    )
    for r in (0, 1):
        assert installed_ops[r] is not None

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)

    def _capture_rank(r: int):
        mpi_parent.set_rank(r)
        rank_tls.rank = r
        return installed_ops[r](x, x, norm_w, 1e-6)

    cap_res = run_ranks(
        [lambda r=r: _capture_rank(r) for r in (0, 1)],
        on_error=mpi_parent.abort,
    )
    assert all(res is not None for res in cap_res)
    assert warm_seen[0] is not warm_seen[1]
    for r in (0, 1):
        assert cap_seen[r] is warm_seen[r]
        assert cap_seen[r].workspaces[0].rank == r
    assert create_calls == 2 * len(flash_tp2_mc.BUCKETS)


@pytest.mark.parametrize(("modeling_name", "mc_name", "tp_size"), _SM107_TARGETS)
def test_decode_target_forward_selects_native_vs_multicast_collective(
    monkeypatch, modeling_name, mc_name, tp_size
):
    del mc_name
    mod = importlib.import_module(modeling_name)

    def _run_forward(mc_supported: bool) -> tuple[int, int]:
        mc_calls = 0
        native_calls = 0
        hidden = torch.zeros((1, 16), dtype=torch.bfloat16)
        residual = torch.zeros((1, 16), dtype=torch.bfloat16)
        norm_w = torch.ones((16,), dtype=torch.bfloat16)

        def _fake_mc(core, x, x2, res, nw, **kwargs):
            nonlocal mc_calls
            del core, x2, nw, kwargs
            mc_calls += 1
            return x, res

        def _fake_native(core, x, res, nw):
            nonlocal native_calls
            del core, nw
            native_calls += 1
            return x, res

        monkeypatch.setattr(mod, "_mc_allreduce_norm", _fake_mc)
        monkeypatch.setattr(mod, "_native_allreduce_norm", _fake_native)
        monkeypatch.setattr(
            mod, "flashinfer_mxfp8_decode_graph_capture_active", lambda: False, raising=False
        )
        if hasattr(mod, "_record"):
            monkeypatch.setattr(mod, "_record", lambda *a, **kw: None)
        if hasattr(mod, "m3_report") and hasattr(mod.m3_report, "work"):
            monkeypatch.setattr(mod.m3_report, "work", lambda *a, **kw: None)

        core = SimpleNamespace(
            mc_supported=mc_supported,
            _mc_workspaces={},
            num_layers=1,
            moe_layers=frozenset(),
            w={"l0_post_norm": norm_w, "final_norm": norm_w},
            rms_eps=1e-6,
            mapping=Mapping(world_size=tp_size, rank=0, gpus_per_node=tp_size, tp_size=tp_size),
        )
        target = mod.DecodeTarget(core)
        seen_plans = []
        orig_layer = target._layer

        def _spy_layer(*args, **kwargs):
            seen_plans.append(args[1])
            return orig_layer(*args, **kwargs)

        monkeypatch.setattr(target, "_layer", _spy_layer)
        monkeypatch.setattr(target, "_check_step_contract", lambda md: None)
        monkeypatch.setattr(target, "step_args", lambda md: {"num_tokens": 1})
        monkeypatch.setattr(target, "_embed", lambda ids, n: (hidden, residual))
        monkeypatch.setattr(target, "_attention", lambda *a, **kw: (hidden, False))
        monkeypatch.setattr(target, "_swiglu_mlp", lambda *a, **kw: (hidden, False))
        if hasattr(target, "_hoist_take"):
            monkeypatch.setattr(target, "_hoist_take", lambda *a, **kw: None)

        input_ids = torch.zeros((1,), dtype=torch.int32)
        position_ids = torch.zeros((1,), dtype=torch.int32)
        target.forward(
            SimpleNamespace(),
            input_ids,
            position_ids,
            None,
            None,
            lambda *a, **kw: None,
            None,
        )
        return mc_calls, native_calls, seen_plans

    mc_off, nat_off, plans_off = _run_forward(mc_supported=False)
    assert (mc_off, nat_off) == (0, 2)
    assert plans_off and all(
        not p.attn_mc_ar and not p.moe_mc_ar and not p.qkv_prequant for p in plans_off
    )
    mc_on, nat_on, plans_on = _run_forward(mc_supported=True)
    assert (mc_on, nat_on) == (2, 0)
    assert plans_on and all(p.attn_mc_ar and p.moe_mc_ar and p.qkv_prequant for p in plans_on)


def test_tp2_boundaries_and_eagle3_worker_fallback_under_require_mode(monkeypatch):
    from tensorrt_llm._torch.modules.linear import TensorParallelMode

    tp2_modeling.set_require(True)
    tp2_modeling.reset_logged()
    try:
        native_calls = []

        def _fake_native(core, x, residual, norm_w):
            del core
            native_calls.append((x.shape, norm_w))
            return x, residual

        def _forbid_mc(*args, **kwargs):
            raise AssertionError("multicast path must not run when unsupported")

        monkeypatch.setattr(tp2_modeling, "_native_allreduce_norm", _fake_native)
        monkeypatch.setattr(tp2_mc, "get_workspace", _forbid_mc)

        mapping = Mapping(world_size=2, rank=0, gpus_per_node=2, tp_size=2)

        class _CoreStub:
            def __init__(self, m, mc_supported: bool) -> None:
                self.mapping = m
                self.mc_supported = mc_supported
                self._mc_workspaces = {}

        core = _CoreStub(mapping, mc_supported=False)
        prefill = tp2_modeling.PrefillTarget(core)
        decode = tp2_modeling.DecodeTarget(core)

        # Use 33 rows (> DECODE_MAX_TOKENS) so _generic_mc_finalize genuinely distinguishes
        # mc_supported=False from mc_supported=True rather than failing the row-count threshold.
        hidden = torch.zeros((33, 64), dtype=torch.bfloat16)
        residual = torch.zeros((33, 64), dtype=torch.bfloat16)
        norm_w = torch.ones((64,), dtype=torch.bfloat16)
        monkeypatch.setattr(decode, "_bucket_flags", lambda rows: (object(), object()))
        mc_finalize_calls = []
        monkeypatch.setattr(
            decode,
            "_mc_finalize",
            lambda *a, **kw: (mc_finalize_calls.append(a[1].shape[0]), (hidden, residual))[1],
        )

        prefill._generic_boundary(hidden, None, residual, norm_w)
        decode._generic_boundary(hidden, None, residual, norm_w)
        assert decode._generic_mc_finalize(0, hidden, residual, norm_w) is None
        assert mc_finalize_calls == []
        core.mc_supported = True
        assert decode._generic_mc_finalize(0, hidden, residual, norm_w) is not None
        assert mc_finalize_calls == [33]
        core.mc_supported = False
        assert len(native_calls) == 2

        parent = BoundedMpiParent(2)
        monkeypatch.setattr(dist_ops, "mpi_disabled", lambda: False)
        monkeypatch.setattr(dist_ops, "mpi_comm", lambda: parent)
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
        monkeypatch.setattr(
            dist_ops,
            "mcast_device_supported",
            lambda device_idx=None, use_fabric_handle=False: False,
            raising=False,
        )
        workers = run_ranks(
            [
                lambda r=r: tp2_modeling.M3Eagle3Worker(
                    EagleDecodingConfig(max_draft_len=3, speculative_model="dummy-draft"),
                    mapping=Mapping(world_size=2, rank=r, gpus_per_node=2, tp_size=2),
                )
                for r in range(2)
            ],
            on_error=parent.abort,
        )
        worker = workers[0]
        monkeypatch.setattr(worker, "_m3_structural_ok", lambda attn_md, spec_md: True)
        monkeypatch.setattr(worker, "_m3_sampled_verify_ok", lambda *a, **kw: True)
        monkeypatch.setattr(tp2_modeling.m3_draft_step_kernel, "head_supported", lambda head: True)

        class _ShardedHead(torch.nn.Module):
            tp_mode = TensorParallelMode.COLUMN
            padding_size = 0
            tp_size = 2
            bias = None

        sharded_head = _ShardedHead()
        greedy_key = next(iter(tp2_modeling.SHARD_ACCEPT.keys))
        sampled_key = next(iter(tp2_modeling.SAMPLED_ACCEPT.keys))
        attn_greedy = SimpleNamespace(num_seqs=greedy_key[1])
        spec_greedy = SimpleNamespace(
            is_all_greedy_sample=True, runtime_draft_len=greedy_key[0], enable_penalty=False
        )
        attn_sampled = SimpleNamespace(num_seqs=sampled_key[1])
        spec_sampled = SimpleNamespace(
            is_all_greedy_sample=False, runtime_draft_len=sampled_key[0], enable_penalty=False
        )
        draft_model = SimpleNamespace(lm_head=sharded_head, logits_processor=SimpleNamespace())
        spec_draft = SimpleNamespace(wants_advanced_draft_sampling=False)

        assert worker.tail_eligible(attn_greedy, spec_greedy, sharded_head) is False
        assert worker.tail_eligible(attn_sampled, spec_sampled, sharded_head) is False
        assert worker._m3_drafter_supported(draft_model) is False
        assert worker._m3_wide_draft_logits_ok(spec_draft, draft_model) is False

        # Capable control on the exact same eligible inputs confirms every gate is active.
        worker._mc_supported = True
        assert worker.tail_eligible(attn_greedy, spec_greedy, sharded_head) is True
        assert worker.tail_eligible(attn_sampled, spec_sampled, sharded_head) is True
        assert worker._m3_drafter_supported(draft_model) is True
        assert worker._m3_wide_draft_logits_ok(spec_draft, draft_model) is True
        worker._mc_supported = False

        # Prebuild target-head copies must be skipped when _mc_supported=False (and built when True).
        ugpu_calls = []
        monkeypatch.setattr(
            tp2_modeling.m3_ugpu_head_op,
            "prepare_head",
            lambda head: (ugpu_calls.append(head), object())[1],
        )
        assert worker.prebuild_ugpu_head(sharded_head) is False
        assert ugpu_calls == []
        worker._mc_supported = True
        assert worker.prebuild_ugpu_head(sharded_head) is True
        assert len(ugpu_calls) == 1
        worker._mc_supported = False

        from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp4 import (
            modeling as tp4_modeling,
        )

        tp4_worker = tp4_modeling.M3Eagle3Worker.__new__(tp4_modeling.M3Eagle3Worker)
        tp4_worker._mc_supported = False
        tp4_head_calls = []
        monkeypatch.setattr(tp4_modeling.m3_target_head_kernel, "head_supported", lambda head: True)
        monkeypatch.setattr(
            tp4_modeling.m3_target_head_kernel,
            "prepare_head",
            lambda head: (tp4_head_calls.append(head), SimpleNamespace(coded=True))[1],
        )
        assert tp4_worker.prebuild_target_head(sharded_head) is False
        assert tp4_head_calls == []
        tp4_worker._mc_supported = True
        assert tp4_worker.prebuild_target_head(sharded_head) is True
        assert len(tp4_head_calls) == 1

        monkeypatch.setattr(tp2_modeling.m3_shard_accept_kernel, "shard_accept", _forbid_mc)
        super_calls = []
        monkeypatch.setattr(
            tp2_modeling.Eagle3OneModelWorker,
            "greedy_sample_draft_with_tp_gather",
            lambda self,
            logits,
            spec_metadata=None,
            mapping_lm_head_tp=None,
            tokens_out=None,
            vocab_sharded=None: (
                super_calls.append(logits.shape),
                torch.zeros((logits.shape[0],), dtype=torch.int32),
            )[1],
        )
        draft_logits = torch.zeros((4, 64), dtype=torch.bfloat16)
        sampled = worker.greedy_sample_draft_with_tp_gather(
            draft_logits, spec_metadata=spec_draft, vocab_sharded=True
        )
        assert super_calls == [(4, 64)]
        assert sampled.shape == (4,)
    finally:
        tp2_modeling.set_require(False)
        tp2_modeling.reset_logged()


def test_flash_tp4_prebuild_agrees_and_propagates_driver_errors(monkeypatch):
    # Exercise production M3DSparkWorker.prebuild -> _tf_prebuild -> _tf_prebuild_gather using a
    # communicator usable on both base and fix so baseline genuinely reaches precompile_f32.
    agree_comm = BoundedGroupComm(4)
    parent = BoundedMpiParent(4)
    monkeypatch.setattr(dist_ops, "mpi_disabled", lambda: False)
    monkeypatch.setattr(dist_ops, "mpi_comm", lambda: parent)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "Stream", lambda: SimpleNamespace())
    monkeypatch.setattr(flash_tp4_dspark, "TAIL_FORK", True)
    monkeypatch.setattr(flash_tp4_dspark, "TAIL_FC_GATHER", True)
    monkeypatch.setattr(flash_tp4_dspark, "FC_SHARD", True)
    monkeypatch.setattr(flash_tp4_dspark, "HISLAYOUT", False)
    monkeypatch.setattr(flash_tp4_dspark, "MXDRAFT", False)
    monkeypatch.setattr(
        flash_tp4_dspark.FcShard,
        "build",
        classmethod(
            lambda cls, fc, mapping: SimpleNamespace(
                w_shard=torch.empty((16, 8), dtype=torch.bfloat16)
            )
        ),
    )
    monkeypatch.setattr(flash_tp4_dspark, "install_draft_swiglu", lambda dm: 0)
    monkeypatch.setattr(flash_tp4_dspark, "routes_line", lambda *a, **kw: "")

    def _forbid_precompile(*args, **kwargs):
        raise AssertionError("precompile_f32 must not run when any rank lacks multicast")

    monkeypatch.setattr(flash_tp4_dspark._allgather_cast, "precompile_f32", _forbid_precompile)

    def _run_rank(rank: int):
        mapping = Mapping(world_size=4, rank=rank, gpus_per_node=4, tp_size=4)
        worker = flash_tp4_dspark.M3DSparkWorker.__new__(flash_tp4_dspark.M3DSparkWorker)
        worker.mapping = mapping
        worker.spec_config = SimpleNamespace(max_draft_len=3)
        worker._tg = None
        worker._tf_aux = None
        worker._tf_gather = None
        worker._tf_capture_fast = False
        worker._nnt_fold_target = None
        for hook in flash_tp4_dspark._WORKER_HOOKS:
            setattr(worker, hook, lambda *a, **kw: False)
        worker._a1_all_ok = lambda ok: dist_ops._mnnvl_workspace_all_succeeded(agree_comm, bool(ok))
        worker._prebuild_dhead4 = lambda *a, **kw: None
        draft_model = SimpleNamespace(fc=SimpleNamespace(), _dflash_fc_split=None)
        worker.prebuild(None, draft_model)
        return worker._tf_gather

    # Rank 0 capable, ranks 1..3 unsupported -> all ranks return None together.
    monkeypatch.setattr(
        dist_ops,
        "mcast_device_supported",
        lambda device_idx=None, use_fabric_handle=False: device_idx == 0,
        raising=False,
    )
    out = run_ranks(
        [lambda r=r: _run_rank(r) for r in range(4)],
        on_error=lambda: (parent.abort(), agree_comm.abort()),
    )
    assert out == [None, None, None, None]

    # Rank 1 raises a CUDA driver error -> all 4 ranks raise without stranding peers.
    parent2 = BoundedMpiParent(4)
    monkeypatch.setattr(dist_ops, "mpi_comm", lambda: parent2)

    def _failing_probe(device_idx: int, use_fabric_handle: bool = False) -> bool:
        del use_fabric_handle
        if device_idx == 1:
            raise RuntimeError("CUDA Driver API error in cuDeviceGetAttribute: driver fault")
        return True

    monkeypatch.setattr(dist_ops, "mcast_device_supported", _failing_probe, raising=False)
    _, errs = run_ranks(
        [lambda r=r: _run_rank(r) for r in range(4)],
        on_error=lambda: (parent2.abort(), agree_comm.abort()),
        allow_errors=True,
    )
    assert isinstance(errs[1], RuntimeError) and "driver fault" in str(errs[1])
    for r in (0, 2, 3):
        assert isinstance(errs[r], RuntimeError) and "another TP rank" in str(errs[r])

    # Bounded 2-rank Flash TP2 prebuild_s4 check: both workers share valid tp_group=[0, 1] while
    # rank 0 reports mismatched tp_rank=1. _get_mnnvl_workspace_comm coordinates rank-index
    # validation across both workers, frees the comm, and raises RuntimeError on both (no hang).
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp2 import (
        dspark_markov_worker as flash_tp2_markov,
    )
    from tensorrt_llm._torch.modules.linear import TensorParallelMode

    class _RankedParent2(BoundedMpiParent):
        def __init__(self) -> None:
            super().__init__(2)
            self._rank_tls = threading.local()

        def set_rank(self, rank: int) -> None:
            self._rank_tls.rank = rank

        def Get_rank(self) -> int:  # noqa: N802
            return self._rank_tls.rank

    s4_parent = _RankedParent2()
    monkeypatch.setattr(dist_ops, "mpi_comm", lambda: s4_parent)
    monkeypatch.setattr(flash_tp2_markov, "disabled", lambda: False)
    monkeypatch.setattr(flash_tp2_markov.chain, "padded_rows", lambda *a, **kw: 1024)
    w1 = torch.zeros((64, flash_tp2_markov.MARKOV_RANK), dtype=torch.bfloat16)
    w2 = torch.zeros((64, flash_tp2_markov.MARKOV_RANK), dtype=torch.bfloat16)
    lm_head = SimpleNamespace(
        tp_mode=TensorParallelMode.COLUMN,
        padding_size=0,
        bias=None,
        out_features=32,
        weight=torch.zeros((32, 8), dtype=torch.bfloat16),
    )
    draft_model = SimpleNamespace(has_markov_head=True, markov_w1=w1, markov_w2=w2)
    m_bad_r0 = SimpleNamespace(
        tp_size=2,
        tp_rank=1,
        local_rank=0,
        tp_group=[0, 1],
        enable_attention_dp=False,
        is_multi_node=lambda: False,
    )
    m_ok_r1 = Mapping(world_size=2, rank=1, gpus_per_node=2, tp_size=2)

    def _run_s4(rank: int):
        s4_parent.set_rank(rank)
        worker = flash_tp2_markov.S4WorkerMixin()
        worker.mapping = m_bad_r0 if rank == 0 else m_ok_r1
        worker.max_draft_len = 3
        worker._mc_supported = False
        return worker.prebuild_s4(lm_head, draft_model)

    _, s4_errs = run_ranks(
        [lambda r=r: _run_s4(r) for r in (0, 1)],
        on_error=s4_parent.abort,
        allow_errors=True,
    )
    assert all(isinstance(e, RuntimeError) and "TP rank mismatch" in str(e) for e in s4_errs), (
        s4_errs
    )
    assert s4_parent.created_groups == [(0, 1), (0, 1)]
    assert s4_parent.free_calls == 2


def test_flash_tp4_prebuild_hoist_declines_without_multicast(monkeypatch):
    """Flash TP4 ModelCore._prebuild_hoist declines collectively before hoist install when mc_supported=False."""
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp4 import (
        modeling as flash_tp4_modeling,
    )
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp4.kernels import (
        m3_mc_allreduce as flash_tp4_mc,
    )

    parent = FullWorldMpiParent(4)
    monkeypatch.setattr(dist_ops, "mpi_disabled", lambda: False)
    monkeypatch.setattr(dist_ops, "mpi_comm", lambda: parent)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(flash_tp4_modeling, "TP4WC_HOIST", True)
    monkeypatch.setattr(
        flash_tp4_mc,
        "tp_agree",
        lambda mapping, ok: dist_ops._mnnvl_workspace_all_succeeded(parent, bool(ok)),
    )
    monkeypatch.setattr(flash_tp4_mc, "_tp_comm", lambda mapping: parent)
    monkeypatch.setattr(
        flash_tp4_modeling,
        "native_ops",
        SimpleNamespace(
            minimax_m3_sm107tp4_hoist_post=lambda *a, **kw: pytest.fail(
                "hoist must not install when mc_supported=False"
            )
        ),
    )
    monkeypatch.setattr(
        "tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp4.kernels.hoist.seams.install",
        lambda *a, **kw: pytest.fail("hoist seams.install must not run when mc_supported=False"),
    )

    def _run(r: int):
        parent.set_rank(r)
        core = SimpleNamespace(
            mapping=Mapping(world_size=4, rank=r, gpus_per_node=4, tp_size=4),
            mc_supported=False,
            hoist_blocks={},
        )
        flash_tp4_modeling.MiniMaxM3Tp4ModelingV2._prebuild_hoist(core)
        return core.hoist_blocks

    out = run_ranks([lambda r=r: _run(r) for r in range(4)], on_error=parent.abort)
    assert out == [{}, {}, {}, {}]
    assert parent.allreduce_calls == 4


def test_flash_tp2_graph_mode_moe_decode_disables_multicast_pushes(monkeypatch):
    """Flash TP2 graph-mode MoE decode skips multicast push/workspace calls when mc_supported=False."""
    hidden = torch.zeros((1, 16), dtype=torch.bfloat16)
    residual = torch.zeros((1, 16), dtype=torch.bfloat16)
    norm_w = torch.ones((16,), dtype=torch.bfloat16)
    monkeypatch.setattr(
        flash_tp2_modeling, "flashinfer_mxfp8_decode_graph_capture_active", lambda: True
    )
    monkeypatch.setattr(flash_tp2_modeling.m3_report, "work", lambda *a, **kw: None)

    def _run(mc_supported: bool) -> tuple[int, int]:
        mc_calls = 0
        native_calls = 0
        monkeypatch.setattr(
            flash_tp2_modeling,
            "_mc_allreduce_norm",
            lambda core, x, x2, res, nw, **kw: (
                pytest.fail("multicast allreduce must not run when unsupported")
                if not mc_supported
                else (x, res)
            ),
        )
        if mc_supported:

            def _count_mc(core, x, x2, res, nw, **kw):
                nonlocal mc_calls
                del core, x2, nw, kw
                mc_calls += 1
                return x, res

            monkeypatch.setattr(flash_tp2_modeling, "_mc_allreduce_norm", _count_mc)

        def _count_native(core, x, res, nw):
            nonlocal native_calls
            del core, nw
            native_calls += 1
            return x, res

        monkeypatch.setattr(flash_tp2_modeling, "_native_allreduce_norm", _count_native)
        if not mc_supported:
            monkeypatch.setattr(
                flash_tp2_mc,
                "get_workspace",
                lambda *a, **kw: pytest.fail("get_workspace must not run when mc_supported=False"),
            )
        core = SimpleNamespace(
            mc_supported=mc_supported,
            _mc_workspaces={},
            num_layers=1,
            moe_layers=frozenset({0}),
            sparse_layers=frozenset(),
            hidden=16,
            w={"l0_post_norm": norm_w, "final_norm": norm_w},
            rms_eps=1e-6,
            mapping=Mapping(world_size=2, rank=0, gpus_per_node=2, tp_size=2),
            engine=lambda i, n, shared=True: object(),
        )
        target = flash_tp2_modeling.DecodeTarget(core)
        monkeypatch.setattr(target, "_check_step_contract", lambda md: None)
        monkeypatch.setattr(target, "step_args", lambda md: {"num_tokens": 1})
        monkeypatch.setattr(target, "_embed", lambda ids, n: (hidden, residual))
        monkeypatch.setattr(target, "_attention", lambda *a, **kw: (hidden, False))
        monkeypatch.setattr(target, "_moe", lambda *a, **kw: (hidden, None, False, False))
        monkeypatch.setattr(target, "_push_gemm_target", lambda *a, **kw: None)
        if not mc_supported:
            monkeypatch.setattr(
                target,
                "_attn_push_target",
                lambda *a, **kw: pytest.fail("_attn_push_target must not run when unsupported"),
            )
            monkeypatch.setattr(
                target,
                "_moe_push_targets",
                lambda *a, **kw: pytest.fail("_moe_push_targets must not run when unsupported"),
            )
        else:
            monkeypatch.setattr(target, "_attn_push_target", lambda *a, **kw: None)
            monkeypatch.setattr(target, "_moe_push_targets", lambda *a, **kw: None)
        ids = torch.zeros((1,), dtype=torch.int32)
        target.forward(SimpleNamespace(), ids, ids, None, None, lambda *a, **kw: None, None)
        return mc_calls, native_calls

    assert _run(mc_supported=False) == (0, 2)
    assert _run(mc_supported=True) == (2, 0)


def test_flash_tp8_generic_moe_folded_sum_fallback_and_control(monkeypatch):
    """Flash TP8 prefill and generic decode pass combined MoE sum natively when mc_supported=False."""
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp8 import (
        modeling as flash_tp8_modeling,
    )
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp8.kernels import (
        m3_mc_allreduce as flash_tp8_mc,
    )

    shared_val = torch.full((4, 64), 1.0, dtype=torch.bfloat16)
    routed_val = torch.full((4, 64), 2.0, dtype=torch.bfloat16)
    residual = torch.zeros((4, 64), dtype=torch.bfloat16)
    norm_w = torch.ones((64,), dtype=torch.bfloat16)
    monkeypatch.setattr(flash_tp8_modeling, "_ctxnormq_allreduce_norm", lambda *a, **kw: None)

    for mode in ("prefill", "decode"):
        for mc_supported in (False, True):
            native_inputs: list[torch.Tensor] = []
            mc_folded: list[tuple[torch.Tensor, torch.Tensor]] = []
            return_parts_seen: list[bool] = []

            if not mc_supported:
                monkeypatch.setattr(
                    flash_tp8_mc,
                    "get_workspace",
                    lambda *a, **kw: pytest.fail("get_workspace must not run when unsupported"),
                )
                monkeypatch.setattr(
                    flash_tp8_modeling,
                    "_mc_allreduce_norm",
                    lambda *a, **kw: pytest.fail(
                        "_mc_allreduce_norm must not run when unsupported"
                    ),
                )
            else:

                def _record_mc(core, x, x2, res, nw, **kw):
                    del core, nw, kw
                    if x2 is not None:
                        mc_folded.append((x.clone(), x2.clone()))
                    return x, res

                monkeypatch.setattr(flash_tp8_modeling, "_mc_allreduce_norm", _record_mc)

            def _record_native(core, x, res, nw):
                del core, nw
                native_inputs.append(x.clone())
                return x, res

            monkeypatch.setattr(flash_tp8_modeling, "_native_allreduce_norm", _record_native)
            core = SimpleNamespace(
                mc_supported=mc_supported,
                _mc_workspaces={},
                num_layers=1,
                moe_layers=frozenset({0}),
                moe={0: SimpleNamespace(fc31_input_scale=None)},
                w={"l0_post_norm": norm_w, "final_norm": norm_w},
                rms_eps=1e-6,
                mapping=Mapping(world_size=8, rank=0, gpus_per_node=8, tp_size=8),
            )
            if mode == "prefill":
                target = flash_tp8_modeling.PrefillTarget(core)
                monkeypatch.setattr(
                    target, "_attention", lambda *a, **kw: (shared_val.clone(), False)
                )
                monkeypatch.setattr(
                    target,
                    "_moe",
                    lambda i, h, return_parts=False: (
                        return_parts_seen.append(bool(return_parts)),
                        (shared_val.clone(), routed_val.clone())
                        if return_parts
                        else (shared_val + routed_val, None),
                    )[1],
                )
                target._layer(
                    0, None, shared_val.clone(), residual.clone(), {}, None, lambda *a, **kw: None
                )
            else:
                target = flash_tp8_modeling.DecodeTarget(core)
                monkeypatch.setattr(
                    target, "_attention", lambda *a, **kw: (shared_val.clone(), False)
                )
                monkeypatch.setattr(
                    target,
                    "_moe",
                    lambda i, h, return_parts=False: (
                        return_parts_seen.append(bool(return_parts)),
                        (shared_val.clone(), routed_val.clone(), False, False)
                        if return_parts
                        else (shared_val + routed_val, None, False, False),
                    )[1],
                )
                target._generic_layer(
                    0, None, shared_val.clone(), residual.clone(), {}, None, lambda *a, **kw: None
                )

            if not mc_supported:
                assert return_parts_seen == [False]
                assert len(native_inputs) == 2
                assert torch.equal(native_inputs[-1], shared_val + routed_val)
            else:
                assert return_parts_seen == [True]
                assert len(mc_folded) == 1
                assert torch.equal(mc_folded[0][0], shared_val)
                assert torch.equal(mc_folded[0][1], routed_val)
