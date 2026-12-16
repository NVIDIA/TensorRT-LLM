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
"""Unit tests for CSA2 4-slot PeerOffload V2 (CPU + 1-GPU emulated)."""

from __future__ import annotations

import time
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

import tensorrt_llm._torch.distributed.peer_offload_v2 as po_mod
from tensorrt_llm._torch.attention.backends.sparse.csa2.backend import CSA2TrtllmAttention
from tensorrt_llm._torch.attention.backends.sparse.csa2.decoder_replay import (
    enter_decoder_replay,
    enter_remote_tail_decoder,
)
from tensorrt_llm._torch.attention.backends.sparse.csa2.indexer import CSA2Indexer
from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import (
    _PEER_OFFLOAD_FIELDS,
    CSA2IndexerGroup,
    CSA2OffloadPart,
    CSA2PeerOffload,
    CSA2TrtllmMetadata,
    plan_peer_offload,
)
from tensorrt_llm._torch.attention.backends.sparse.csa2.params import CSA2Layout, CSA2Mode
from tensorrt_llm._torch.distributed.peer_buffers import PeerBuffers, PeerTransport
from tensorrt_llm._torch.distributed.peer_offload_v2 import (
    FLAG_FIRST_PART,
    FLAG_LAST_PART,
    FLAG_SINGLE_PART,
    PEER_OFFLOAD_V2_ENV,
    PEER_OFFLOAD_V2_MIN_GAP_ENV,
    PEER_OFFLOAD_V2_OWN_FIRST_ENV,
    PEER_OFFLOAD_V2_PAY_MB_ENV,
    PEER_OFFLOAD_V2_RES_MB_ENV,
    PEER_OFFLOAD_V2_TIMEOUT_MS_ENV,
    PeerOffloadTimeoutError,
    PeerOffloadV2Channel,
    PeerOffloadV2Session,
    _close_peer_buffers_two_phase,
    csa2_layout_has_peer_offload_layers,
    peer_offload_v2_enabled,
    peer_offload_v2_reserved_bytes,
    peer_offload_v2_scenario_eligible,
    peer_offload_v2_sleep_incompatible,
)


def _blk(flag: int, pcs: list[tuple[int, int, int, int]]) -> list[int]:
    out = [0] * _PEER_OFFLOAD_FIELDS
    out[0], out[1] = flag, len(pcs)
    for i, piece in enumerate(pcs):
        out[2 + 4 * i : 6 + 4 * i] = list(piece)
    return out


def _fake_layout(*, has_ratio2_full: bool = True):
    layer = SimpleNamespace(
        mode=CSA2Mode.FULL if has_ratio2_full else CSA2Mode.SWA,
        candidate_source=None,
        kv_source=0,
    )
    return SimpleNamespace(
        candidate_source_layer_id=None,
        index_source_layer_ids=(0,),
        compress_ratios={0: 2},
        layer=lambda _i: layer,
    )


def _emulated_pair(slot_bytes: int, name: str, *, timeout_ms: int = 2000):
    dev = torch.device("cuda", torch.cuda.current_device())
    nb = PeerOffloadV2Channel.buffer_bytes(slot_bytes)
    b0 = torch.zeros(nb, dtype=torch.uint8, device=dev)
    b1 = torch.zeros(nb, dtype=torch.uint8, device=dev)
    c0 = PeerOffloadV2Channel(
        b0.data_ptr(),
        b1.data_ptr(),
        0,
        slot_bytes,
        name,
        device=dev,
        timeout_ms=timeout_ms,
        keepalive=(b0, b1),
    )
    c1 = PeerOffloadV2Channel(
        b1.data_ptr(),
        b0.data_ptr(),
        1,
        slot_bytes,
        name,
        device=dev,
        timeout_ms=timeout_ms,
        keepalive=(b0, b1),
    )
    return b0, b1, c0, c1


@pytest.mark.cpu_only
def test_auto_enable_scenario_gating_and_reserve(monkeypatch):
    # Control hardware capability probes so CPU-only CI passes without CUTLASS or SM100+.
    monkeypatch.setattr(po_mod, "IS_CUTLASS_DSL_AVAILABLE", True)
    monkeypatch.setattr(po_mod, "_sm_supported", lambda _dev=None: True)
    for env in (
        PEER_OFFLOAD_V2_ENV,
        PEER_OFFLOAD_V2_MIN_GAP_ENV,
        PEER_OFFLOAD_V2_PAY_MB_ENV,
        PEER_OFFLOAD_V2_RES_MB_ENV,
        PEER_OFFLOAD_V2_TIMEOUT_MS_ENV,
        PEER_OFFLOAD_V2_OWN_FIRST_ENV,
    ):
        monkeypatch.delenv(env, raising=False)
    m_ok = SimpleNamespace(tp_size=2, enable_attention_dp=True, pp_size=1, cp_size=1, tp_rank=0)
    cfg_ctx = SimpleNamespace(algorithm="csa2", get_kv_cache_offload_config=lambda: None)
    cfg_dec = SimpleNamespace(algorithm="csa2", get_kv_cache_offload_config=lambda: object())
    cfg_other = SimpleNamespace(algorithm="dsa", get_kv_cache_offload_config=lambda: None)
    layout_ok = _fake_layout(has_ratio2_full=True)
    layout_swa = _fake_layout(has_ratio2_full=False)

    assert peer_offload_v2_enabled()
    assert peer_offload_v2_scenario_eligible(
        m_ok, sparse_attention_config=cfg_ctx, max_num_tokens=4096, layout=layout_ok
    )
    assert not peer_offload_v2_scenario_eligible(
        m_ok,
        sparse_attention_config=cfg_ctx,
        max_num_tokens=4096,
        layout=layout_ok,
        model_supported=False,
    )
    sleep_memset = SimpleNamespace(restore_modes={"model_extra": "MEMSET"})
    sleep_none = SimpleNamespace(restore_modes={"model_extra": "NONE"})
    sleep_cpu = SimpleNamespace(restore_modes={"model_extra": "CPU"})
    assert peer_offload_v2_sleep_incompatible(sleep_memset)
    assert peer_offload_v2_sleep_incompatible(sleep_none)
    assert not peer_offload_v2_sleep_incompatible(sleep_cpu)
    assert not peer_offload_v2_scenario_eligible(
        m_ok,
        sparse_attention_config=cfg_ctx,
        max_num_tokens=4096,
        layout=layout_ok,
        sleep_config=sleep_memset,
    )
    assert peer_offload_v2_scenario_eligible(
        m_ok,
        sparse_attention_config=cfg_ctx,
        max_num_tokens=4096,
        layout=layout_ok,
        sleep_config=sleep_cpu,
    )
    assert not peer_offload_v2_scenario_eligible(
        m_ok, sparse_attention_config=cfg_ctx, max_num_tokens=4096, layout=layout_swa
    )
    assert not csa2_layout_has_peer_offload_layers(layout_swa)
    assert not peer_offload_v2_scenario_eligible(
        m_ok, sparse_attention_config=cfg_dec, max_num_tokens=8192, layout=layout_ok
    )
    assert not peer_offload_v2_scenario_eligible(
        m_ok, sparse_attention_config=cfg_other, max_num_tokens=8192, layout=layout_ok
    )
    assert not peer_offload_v2_scenario_eligible(
        m_ok, sparse_attention_config=cfg_ctx, max_num_tokens=2048, layout=layout_ok
    )
    assert not peer_offload_v2_scenario_eligible(
        SimpleNamespace(tp_size=4, enable_attention_dp=True, pp_size=1, cp_size=1),
        sparse_attention_config=cfg_ctx,
        max_num_tokens=8192,
    )
    assert not peer_offload_v2_scenario_eligible(
        SimpleNamespace(tp_size=2, enable_attention_dp=False, pp_size=1, cp_size=1),
        sparse_attention_config=cfg_ctx,
        max_num_tokens=8192,
    )
    assert not peer_offload_v2_scenario_eligible(
        SimpleNamespace(tp_size=2, enable_attention_dp=True, pp_size=2, cp_size=1),
        sparse_attention_config=cfg_ctx,
        max_num_tokens=8192,
    )
    assert not peer_offload_v2_scenario_eligible(
        SimpleNamespace(tp_size=2, enable_attention_dp=True, pp_size=1, cp_size=2),
        sparse_attention_config=cfg_ctx,
        max_num_tokens=8192,
    )
    # 2 MiB IPC-aligned: ceil(4*160 MiB + 256 B, 2 MiB)=642 MiB + ceil(4*64 MiB + 256 B, 2 MiB)=258 MiB.
    assert peer_offload_v2_reserved_bytes(
        m_ok, sparse_attention_config=cfg_ctx, max_num_tokens=4096, layout=layout_ok
    ) == (900 << 20)
    assert (
        peer_offload_v2_reserved_bytes(
            m_ok, sparse_attention_config=cfg_dec, max_num_tokens=8192, layout=layout_ok
        )
        == 0
    )
    assert (
        peer_offload_v2_reserved_bytes(
            m_ok, sparse_attention_config=cfg_ctx, max_num_tokens=4096, layout=layout_swa
        )
        == 0
    )
    monkeypatch.setenv(PEER_OFFLOAD_V2_ENV, "0")
    assert not peer_offload_v2_enabled()
    assert (
        peer_offload_v2_reserved_bytes(
            m_ok, sparse_attention_config=cfg_ctx, max_num_tokens=8192, layout=layout_ok
        )
        == 0
    )
    monkeypatch.delenv(PEER_OFFLOAD_V2_ENV)
    monkeypatch.setenv(PEER_OFFLOAD_V2_MIN_GAP_ENV, "0")
    assert not peer_offload_v2_enabled()
    assert (
        peer_offload_v2_reserved_bytes(
            m_ok, sparse_attention_config=cfg_ctx, max_num_tokens=8192, layout=layout_ok
        )
        == 0
    )


@pytest.mark.cpu_only
def test_declined_negotiation_reserves_zero_and_startup_votes(monkeypatch):
    # Verify declined startup (_peer_offload_negotiated=True, session=None) reserves 0 in both
    # CSA2TrtllmAttention.runtime_workspace_fixed_bytes and DeepseekV41ForCausalLM.runtime_hooks.
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import backend as csa2_backend
    from tensorrt_llm._torch.models import modeling_deepseekv41 as dsv41_mod

    monkeypatch.setattr(po_mod, "IS_CUTLASS_DSL_AVAILABLE", True)
    monkeypatch.setattr(po_mod, "_sm_supported", lambda _dev=None: True)
    monkeypatch.setattr(csa2_backend, "is_sm_100f", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _d: SimpleNamespace(multi_processor_count=132, major=10, minor=3),
    )
    for env in (
        PEER_OFFLOAD_V2_ENV,
        PEER_OFFLOAD_V2_MIN_GAP_ENV,
        PEER_OFFLOAD_V2_PAY_MB_ENV,
        PEER_OFFLOAD_V2_RES_MB_ENV,
    ):
        monkeypatch.delenv(env, raising=False)

    layout = CSA2Layout(
        compress_ratios=(2,),
        kv_source_layer_ids=(0,),
        index_source_layer_ids=(0,),
        index_topk=512,
        index_heads=32,
        index_head_dim=128,
    )
    monkeypatch.setattr(CSA2Layout, "from_hf_config", classmethod(lambda _cls, _cfg: layout))
    m_ok = SimpleNamespace(tp_size=2, enable_attention_dp=True, pp_size=1, cp_size=1, tp_rank=0)
    cfg_ctx = SimpleNamespace(algorithm="csa2", get_kv_cache_offload_config=lambda: None)
    mc = SimpleNamespace(
        pretrained_config=SimpleNamespace(layer_descriptors=[0]),
        spec_config=None,
        sparse_attention_config=cfg_ctx,
        mapping=m_ok,
        max_num_tokens=4096,
    )
    r_before = CSA2TrtllmAttention.runtime_workspace_fixed_bytes(
        mc, m_ok, max_batch_size=8, max_num_tokens=4096, max_seq_len=4096, enable_cuda_graph=False
    )
    mc._peer_offload_negotiated = True
    r_declined = CSA2TrtllmAttention.runtime_workspace_fixed_bytes(
        mc, m_ok, max_batch_size=8, max_num_tokens=4096, max_seq_len=4096, enable_cuda_graph=False
    )
    assert r_before - r_declined == (900 << 20)

    # Same contract on DeepseekV41ForCausalLM.runtime_hooks safety margin.
    monkeypatch.setattr(dsv41_mod, "is_blackwell_datacenter", lambda: False)
    lm_pre = dsv41_mod.DeepseekV41ForCausalLM.__new__(dsv41_mod.DeepseekV41ForCausalLM)
    lm_pre.model_config = SimpleNamespace(
        pretrained_config=SimpleNamespace(layer_descriptors=[0]),
        sparse_attention_config=cfg_ctx,
        mapping=m_ok,
        max_num_tokens=4096,
    )
    base_margin = 1024**3
    with mock.patch.object(
        dsv41_mod.DeepseekV4ForCausalLM,
        "runtime_hooks",
        new_callable=mock.PropertyMock,
        return_value=dsv41_mod.RuntimeHooks(torch_mem_safety_margin=base_margin),
    ):
        hooks_pre = lm_pre.runtime_hooks
        assert hooks_pre.torch_mem_safety_margin == base_margin + (900 << 20) + (64 << 20)
        lm_pre._peer_offload_negotiated = True
        hooks_declined = lm_pre.runtime_hooks
        assert hooks_declined.torch_mem_safety_margin == base_margin

    # Collective startup vote checks: asymmetric transport, timeout/own_first mismatch,
    # unsupported model, and sleep_config MEMSET must all decline WITHOUT calling PeerBuffers.create.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(po_mod, "_device_num_sms", lambda _d=None: 132)
    monkeypatch.setattr(po_mod, "_alloc_pinned_mapped", lambda _s, _dt: (torch.zeros(1), 0x1000))
    pb_called = []
    monkeypatch.setattr(
        PeerBuffers,
        "create",
        classmethod(lambda _cls, *_a, **_kw: pb_called.append(True) or None),
    )

    class _FakeDist:
        def __init__(self, peer_vote_fn):
            self._peer_vote_fn = peer_vote_fn

        def tp_allgather(self, local):
            return [local, self._peer_vote_fn(local)]

    # 1) Asymmetric transport probe ("ipc" vs None) declines before PeerBuffers.create.
    monkeypatch.setattr(po_mod, "_probe_local_transport", lambda _m: "ipc")
    fake_dist_asym = _FakeDist(lambda v: (False, None, *v[2:]))
    with mock.patch(
        "tensorrt_llm._torch.distributed.communicator.Distributed.get",
        return_value=fake_dist_asym,
    ):
        assert (
            PeerOffloadV2Session.create_collective(
                m_ok,
                sparse_attention_config=cfg_ctx,
                max_num_tokens=4096,
                layout=layout,
                device=torch.device("cpu"),
            )
            is None
        )
    assert not pb_called

    # 2) Timeout / own_first disagreement across ranks declines before PeerBuffers.create.
    fake_dist_tmo = _FakeDist(lambda v: (*v[:6], v[6] + 1000, v[7]))
    with mock.patch(
        "tensorrt_llm._torch.distributed.communicator.Distributed.get",
        return_value=fake_dist_tmo,
    ):
        assert (
            PeerOffloadV2Session.create_collective(
                m_ok,
                sparse_attention_config=cfg_ctx,
                max_num_tokens=4096,
                layout=layout,
                device=torch.device("cpu"),
            )
            is None
        )
    fake_dist_of = _FakeDist(lambda v: (*v[:7], not v[7]))
    with mock.patch(
        "tensorrt_llm._torch.distributed.communicator.Distributed.get",
        return_value=fake_dist_of,
    ):
        assert (
            PeerOffloadV2Session.create_collective(
                m_ok,
                sparse_attention_config=cfg_ctx,
                max_num_tokens=4096,
                layout=layout,
                device=torch.device("cpu"),
            )
            is None
        )
    # 3) Unsupported model (e.g. ModelingV2) and sleep_config MEMSET decline cleanly.
    fake_dist_same = _FakeDist(lambda v: v)
    with mock.patch(
        "tensorrt_llm._torch.distributed.communicator.Distributed.get",
        return_value=fake_dist_same,
    ):
        assert (
            PeerOffloadV2Session.create_collective(
                m_ok,
                sparse_attention_config=cfg_ctx,
                max_num_tokens=4096,
                layout=layout,
                device=torch.device("cpu"),
                model_supported=False,
            )
            is None
        )
        assert (
            PeerOffloadV2Session.create_collective(
                m_ok,
                sparse_attention_config=cfg_ctx,
                max_num_tokens=4096,
                layout=layout,
                device=torch.device("cpu"),
                sleep_config=SimpleNamespace(restore_modes={"model_extra": "MEMSET"}),
            )
            is None
        )
    assert not pb_called


@pytest.mark.cpu_only
def test_creator_init_frozen_model_config_and_rollback(monkeypatch):
    """Verify _init_peer_offload_session works with real frozen ModelConfig & registers rollback first."""
    from contextlib import ExitStack

    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.models.modeling_deepseekv41 import DeepseekV41Model
    from tensorrt_llm._torch.pyexecutor.py_executor_creator import _init_peer_offload_session

    m_ok = SimpleNamespace(tp_size=2, enable_attention_dp=True, pp_size=1, cp_size=1, tp_rank=0)
    cfg_ctx = SimpleNamespace(algorithm="csa2", get_kv_cache_offload_config=lambda: None)

    def _make_frozen_mc():
        mc = ModelConfig.__new__(ModelConfig)
        object.__setattr__(mc, "_frozen", False)
        mc.pretrained_config = SimpleNamespace(layer_descriptors=None)
        mc._peer_offload_negotiated = False
        mc._peer_offload_session = None
        object.__setattr__(mc, "_frozen", True)
        return mc

    # 1) Non-opted-in CSA2 model (e.g. ModelingV2): declines cleanly and marks frozen ModelConfig.
    seen_supported: list[bool] = []
    monkeypatch.setattr(
        PeerOffloadV2Session,
        "create_collective",
        classmethod(
            lambda _cls, *_a, **kw: seen_supported.append(bool(kw.get("model_supported"))) or None
        ),
    )
    mc_unsupported = _make_frozen_mc()
    lm_unsupported = SimpleNamespace(model=SimpleNamespace(), model_config=mc_unsupported)
    with ExitStack() as stack:
        sess = _init_peer_offload_session(
            model_engine=SimpleNamespace(model=lm_unsupported),
            mapping=m_ok,
            sparse_attention_config=cfg_ctx,
            max_num_tokens=4096,
            sleep_config=None,
            startup_cleanup=stack,
            peer_offload_transferred=[False],
        )
    assert sess is None
    assert seen_supported == [False]
    assert mc_unsupported._peer_offload_negotiated is True
    assert mc_unsupported._peer_offload_session is None
    assert lm_unsupported._peer_offload_negotiated is True

    # 2) Opted-in model: attaches session to frozen ModelConfig and propagates via prepare_adp_inputs.
    closed_calls: list[bool] = []
    fake_sess = SimpleNamespace(
        close_collective=lambda *, collective_safe=True: closed_calls.append(collective_safe)
    )
    monkeypatch.setattr(
        PeerOffloadV2Session,
        "create_collective",
        classmethod(
            lambda _cls, *_a, **kw: (
                seen_supported.append(bool(kw.get("model_supported"))),
                fake_sess,
            )[1]
        ),
    )
    mc_ok = _make_frozen_mc()
    inner_ok = DeepseekV41Model.__new__(DeepseekV41Model)
    inner_ok._peer_offload_session = None
    inner_ok._make_bounded_replay_plan = lambda *_a, **_kw: None
    lm_ok = SimpleNamespace(model=inner_ok, model_config=mc_ok)
    transferred = [False]
    with ExitStack() as stack:
        sess_ok = _init_peer_offload_session(
            model_engine=SimpleNamespace(model=lm_ok),
            mapping=m_ok,
            sparse_attention_config=cfg_ctx,
            max_num_tokens=4096,
            sleep_config=None,
            startup_cleanup=stack,
            peer_offload_transferred=transferred,
        )
        assert sess_ok is fake_sess
        assert seen_supported[-1] is True
        assert mc_ok._peer_offload_negotiated is True
        assert mc_ok._peer_offload_session is fake_sess
        assert inner_ok._peer_offload_session is fake_sess
        assert lm_ok._peer_offload_session is fake_sess
        attn_meta = SimpleNamespace()
        inner_ok.prepare_adp_inputs(attn_meta, all_token_states_required=False)
        assert attn_meta._peer_offload_session is fake_sess
        transferred[0] = True
    assert not closed_calls

    # 3) Startup rollback callback is registered BEFORE attribute mutation so any setattr failure
    #    still quarantines the newly allocated session via close_collective(collective_safe=False).
    class _ReadOnlyModel:
        _supports_csa2_peer_offload = True

        def __init__(self, mc):
            object.__setattr__(self, "model_config", mc)

        def __setattr__(self, name, value):
            raise AttributeError(f"cannot set {name}")

    with pytest.raises(AttributeError, match="_peer_offload_negotiated"):
        with ExitStack() as stack:
            _init_peer_offload_session(
                model_engine=SimpleNamespace(model=_ReadOnlyModel(_make_frozen_mc())),
                mapping=m_ok,
                sparse_attention_config=cfg_ctx,
                max_num_tokens=4096,
                sleep_config=None,
                startup_cleanup=stack,
                peer_offload_transferred=[False],
            )
    assert closed_calls == [False]

    # 4) Startup rollback callback is registered INSIDE allocation_scope so an exception raised
    #    on allocation_scope.__exit__ (e.g. post-stage CUDA memory query) still runs close once.
    class _FailingExitScope:
        def __enter__(self):
            return None

        def __exit__(self, exc_type, exc, tb):
            raise RuntimeError("post-stage mem query failed")

    closed_calls.clear()
    with pytest.raises(RuntimeError, match="post-stage mem query failed"):
        with ExitStack() as stack:
            _init_peer_offload_session(
                model_engine=SimpleNamespace(model=lm_ok),
                mapping=m_ok,
                sparse_attention_config=cfg_ctx,
                max_num_tokens=4096,
                sleep_config=None,
                startup_cleanup=stack,
                peer_offload_transferred=[False],
                allocation_scope=lambda _stage: _FailingExitScope(),
            )
    assert closed_calls == [False]


@pytest.mark.cpu_only
def test_two_phase_ipc_teardown_error_handling(monkeypatch):
    from cuda.bindings import runtime as cudart

    import tensorrt_llm._ipc_utils as ipc_utils_mod
    from tensorrt_llm._ipc_utils import IpcMemory
    from tensorrt_llm._torch.distributed import peer_buffers as pb_mod
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

    m_ok = SimpleNamespace(tp_size=2, tp_rank=0, gpus_per_node=2, enable_attention_dp=True)

    def _make_ipc_buf():
        ka = IpcMemory.__new__(IpcMemory)
        ka.mapping = m_ok
        ka.open_ipc = True
        ka.peer_ptrs = [0x1000, 0x2000]
        ka.local_ptr = 0x1000
        ka.label = "test"
        ka.nbytes = 4096
        ka.device = 0
        with IpcMemory._live_lock:
            IpcMemory._live[id(ka)] = (0, "test", 4096)
        buf = PeerBuffers(0x1000, [0x1000, 0x2000], 4096, PeerTransport.IPC, ka)
        return buf, ka

    def _cleanup_fake_ipc(*items):
        ids = {id(x) for x in items}
        for x in items:
            if hasattr(x, "open_ipc"):
                x.open_ipc = False
        po_mod._RETAINED_IPC_OWNERS[:] = [
            x for x in po_mod._RETAINED_IPC_OWNERS if id(x) not in ids
        ]
        pb_mod._RETAINED_FAILED_IPC[:] = [
            x for x in pb_mod._RETAINED_FAILED_IPC if id(x) not in ids
        ]
        with IpcMemory._live_lock:
            for item_id in ids:
                IpcMemory._live.pop(item_id, None)

    # 1) Failed cudaIpcCloseMemHandle must retain exports, skip cudaFree, and raise.
    buf1, ka1 = _make_ipc_buf()
    freed = []
    fake_dist = SimpleNamespace(tp_allgather=lambda ok: [ok, True])
    try:
        with (
            mock.patch(
                "tensorrt_llm._torch.distributed.communicator.Distributed.get",
                return_value=fake_dist,
            ),
            mock.patch.object(
                cudart,
                "cudaIpcCloseMemHandle",
                return_value=(cudart.cudaError_t.cudaErrorInvalidValue,),
            ),
            mock.patch.object(
                cudart,
                "cudaFree",
                side_effect=lambda p: (freed.append(p), (cudart.cudaError_t.cudaSuccess,))[1],
            ),
        ):
            before_ret = len(po_mod._RETAINED_IPC_OWNERS)
            with pytest.raises(RuntimeError, match="IPC import teardown failed"):
                _close_peer_buffers_two_phase([buf1], m_ok, collective_safe=True)
            assert not freed
            assert ka1.peer_ptrs[1] == 0x2000
            assert ka1.open_ipc is False
            assert len(po_mod._RETAINED_IPC_OWNERS) == before_ret + 1
    finally:
        _cleanup_fake_ipc(buf1, ka1)

    # 2) Failed cudaFree must preserve local_ptr + live accounting, quarantine owner, vote free_ok,
    #    and raise on BOTH local and peer ranks so ranks never diverge after rollback/teardown.
    buf2, ka2 = _make_ipc_buf()
    votes2: list[bool] = []
    dist2 = SimpleNamespace(tp_allgather=lambda ok: (votes2.append(ok), [ok, True])[1])
    try:
        with (
            mock.patch(
                "tensorrt_llm._torch.distributed.communicator.Distributed.get",
                return_value=dist2,
            ),
            mock.patch.object(
                cudart,
                "cudaIpcCloseMemHandle",
                return_value=(cudart.cudaError_t.cudaSuccess,),
            ),
            mock.patch.object(
                cudart,
                "cudaFree",
                return_value=(cudart.cudaError_t.cudaErrorInvalidDevicePointer,),
            ),
        ):
            before_ret = len(po_mod._RETAINED_IPC_OWNERS)
            with pytest.raises(RuntimeError, match="export free failed"):
                _close_peer_buffers_two_phase([buf2], m_ok, collective_safe=True)
            assert votes2 == [True, False]
            assert ka2.peer_ptrs[0] == 0x1000 and ka2.local_ptr == 0x1000
            assert ka2.open_ipc is False
            assert id(ka2) in IpcMemory._live
            assert len(po_mod._RETAINED_IPC_OWNERS) == before_ret + 1
    finally:
        _cleanup_fake_ipc(buf2, ka2)

    # 2b) Peer-only cudaFree failure (local cudaFree succeeds, peer votes False on free_ok) must
    #     also raise on the local rank so startup payload rollback cannot split across ranks.
    buf2b, ka2b = _make_ipc_buf()
    ag2b = [0]

    def _peer_free_fail(ok):
        ag2b[0] += 1
        return [ok, True] if ag2b[0] == 1 else [ok, False]

    try:
        with (
            mock.patch(
                "tensorrt_llm._torch.distributed.communicator.Distributed.get",
                return_value=SimpleNamespace(tp_allgather=_peer_free_fail),
            ),
            mock.patch.object(
                cudart,
                "cudaIpcCloseMemHandle",
                return_value=(cudart.cudaError_t.cudaSuccess,),
            ),
            mock.patch.object(
                cudart,
                "cudaFree",
                return_value=(cudart.cudaError_t.cudaSuccess,),
            ),
        ):
            with pytest.raises(RuntimeError, match="export free failed on peer rank"):
                _close_peer_buffers_two_phase([buf2b], m_ok, collective_safe=True)
            assert ka2b.open_ipc is False and ka2b.local_ptr == 0
            assert id(ka2b) not in IpcMemory._live
    finally:
        _cleanup_fake_ipc(buf2b, ka2b)

    # 3) Exception during tp_allgather(close_ok) must quarantine IPC owners with open_ipc=False
    #    so IpcMemory.__del__ never frees an export while a peer import may remain open.
    buf3, ka3 = _make_ipc_buf()
    freed3 = []
    failing_dist = SimpleNamespace(
        tp_allgather=lambda _ok: (_ for _ in ()).throw(RuntimeError("allgather broke"))
    )
    try:
        with (
            mock.patch(
                "tensorrt_llm._torch.distributed.communicator.Distributed.get",
                return_value=failing_dist,
            ),
            mock.patch.object(
                cudart,
                "cudaIpcCloseMemHandle",
                return_value=(cudart.cudaError_t.cudaSuccess,),
            ),
            mock.patch.object(
                cudart,
                "cudaFree",
                side_effect=lambda p: (freed3.append(p), (cudart.cudaError_t.cudaSuccess,))[1],
            ),
        ):
            with pytest.raises(RuntimeError, match="allgather broke"):
                _close_peer_buffers_two_phase([buf3], m_ok, collective_safe=True)
            assert not freed3
            assert ka3.open_ipc is False
            assert buf3._keepalive is None
            assert ka3 in po_mod._RETAINED_IPC_OWNERS
    finally:
        _cleanup_fake_ipc(buf3, ka3)

    # 4) close_collective when _drain_local raises on one channel must still participate in the
    #    close vote with close_ok=False, quarantine BOTH channels, and never free exports.
    buf4a, ka4a = _make_ipc_buf()
    buf4b, ka4b = _make_ipc_buf()
    votes4: list[bool] = []
    freed4: list[int] = []
    closed4: list[int] = []
    dist4 = SimpleNamespace(tp_allgather=lambda ok: (votes4.append(ok), [ok, True])[1])
    ch4a = SimpleNamespace(
        slot_bytes=4096, _keepalive=buf4a, _closed=False, _drain_local=lambda: None
    )
    ch4b = SimpleNamespace(
        slot_bytes=4096,
        _keepalive=buf4b,
        _closed=False,
        _drain_local=lambda: (_ for _ in ()).throw(RuntimeError("drain boom")),
    )
    try:
        sess4 = PeerOffloadV2Session(m_ok, ch4a, ch4b, min_gap_us=500, num_sms=132)
        with (
            mock.patch(
                "tensorrt_llm._torch.distributed.communicator.Distributed.get",
                return_value=dist4,
            ),
            mock.patch.object(
                cudart,
                "cudaIpcCloseMemHandle",
                side_effect=lambda p: (closed4.append(p), (cudart.cudaError_t.cudaSuccess,))[1],
            ),
            mock.patch.object(
                cudart,
                "cudaFree",
                side_effect=lambda p: (freed4.append(p), (cudart.cudaError_t.cudaSuccess,))[1],
            ),
        ):
            with pytest.raises(RuntimeError, match="drain boom"):
                sess4.close_collective(collective_safe=True)
            assert votes4 == [False]
            assert not closed4 and not freed4
            assert ka4a.open_ipc is False and ka4b.open_ipc is False
            assert ka4a in po_mod._RETAINED_IPC_OWNERS and ka4b in po_mod._RETAINED_IPC_OWNERS
            assert sess4._closed is True and ch4a._closed is True and ch4b._closed is True
    finally:
        _cleanup_fake_ipc(buf4a, ka4a, buf4b, ka4b)

    # 4b) Non-collective close_collective(collective_safe=False) when _drain_local raises must
    #     still quarantine all owners AND re-raise drain_err instead of swallowing it.
    buf4c, ka4c = _make_ipc_buf()
    ch4c = SimpleNamespace(
        slot_bytes=4096,
        _keepalive=buf4c,
        _closed=False,
        _drain_local=lambda: (_ for _ in ()).throw(RuntimeError("noncollective drain boom")),
    )
    ch4d = SimpleNamespace(
        slot_bytes=4096, _keepalive=None, _closed=False, _drain_local=lambda: None
    )
    try:
        sess4b = PeerOffloadV2Session(m_ok, ch4c, ch4d, min_gap_us=500, num_sms=132)
        with pytest.raises(RuntimeError, match="noncollective drain boom"):
            sess4b.close_collective(collective_safe=False)
        assert ka4c.open_ipc is False
        assert ka4c in po_mod._RETAINED_IPC_OWNERS
        assert sess4b._closed is True and ch4c._closed is True
    finally:
        _cleanup_fake_ipc(buf4c, ka4c)

    # 5) PeerBuffers._create_ipc partial-open rollback closes peer imports & votes BEFORE cudaFree.
    events5: list[str] = []
    created5: list[IpcMemory] = []
    orig_adopt = IpcMemory.adopt_local_buffer

    def _spy_adopt(self, ptr, size):
        created5.append(self)
        orig_adopt(self, ptr, size)

    ag_calls = [0]

    def _fake_ag(val):
        ag_calls[0] += 1
        if ag_calls[0] == 1:
            return [b"h0", b"h1"]
        if ag_calls[0] == 2:
            return [True, False]  # peer failed to open rank 0's handle
        events5.append(f"vote:{val}")
        return [val, True]

    dist5 = SimpleNamespace(tp_allgather=_fake_ag)
    try:
        with (
            mock.patch(
                "tensorrt_llm._torch.distributed.communicator.Distributed.get",
                return_value=dist5,
            ),
            mock.patch.object(IpcMemory, "adopt_local_buffer", _spy_adopt),
            mock.patch.object(
                cudart,
                "cudaGetDevice",
                return_value=(cudart.cudaError_t.cudaSuccess, 0),
            ),
            mock.patch.object(ipc_utils_mod, "_ipc_mem_handle_to_bytes", return_value=b"h0"),
            mock.patch.object(ipc_utils_mod, "_ipc_mem_handle_from_bytes", return_value=b"h1"),
            mock.patch.object(
                cudart,
                "cudaMalloc",
                return_value=(cudart.cudaError_t.cudaSuccess, 0x3000),
            ),
            mock.patch.object(
                cudart,
                "cudaMemset",
                return_value=(cudart.cudaError_t.cudaSuccess,),
            ),
            mock.patch.object(
                cudart,
                "cudaIpcGetMemHandle",
                return_value=(cudart.cudaError_t.cudaSuccess, b"raw0"),
            ),
            mock.patch.object(
                cudart,
                "cudaIpcOpenMemHandle",
                return_value=(cudart.cudaError_t.cudaSuccess, 0x4000),
            ),
            mock.patch.object(
                cudart,
                "cudaIpcCloseMemHandle",
                side_effect=lambda p: (
                    events5.append(f"close:{hex(p)}"),
                    (cudart.cudaError_t.cudaSuccess,),
                )[1],
            ),
            mock.patch.object(
                cudart,
                "cudaFree",
                side_effect=lambda p: (
                    events5.append(f"free:{hex(p)}"),
                    (cudart.cudaError_t.cudaSuccess,),
                )[1],
            ),
        ):
            assert PeerBuffers._create_ipc(m_ok, 4096) is None
        assert len(created5) == 1
        ka5 = created5[0]
        assert events5 == ["close:0x4000", "vote:True", "free:0x3000"]
        assert ka5.open_ipc is False and ka5.local_ptr == 0
        assert id(ka5) not in IpcMemory._live
    finally:
        _cleanup_fake_ipc(*created5)

    # 5b) PeerBuffers._create_ipc partial-open rollback when peer votes False on close ([True, False])
    #     must NOT call cudaFree and must retain the export with live accounting intact.
    events5b: list[str] = []
    created5b: list[IpcMemory] = []

    def _spy_adopt5b(self, ptr, size):
        created5b.append(self)
        orig_adopt(self, ptr, size)

    ag_calls5b = [0]

    def _fake_ag5b(val):
        ag_calls5b[0] += 1
        if ag_calls5b[0] == 1:
            return [b"h0", b"h1"]
        if ag_calls5b[0] == 2:
            return [True, False]
        events5b.append(f"vote:{val}")
        return [val, False]  # peer failed to close its import

    dist5b = SimpleNamespace(tp_allgather=_fake_ag5b)
    try:
        with (
            mock.patch(
                "tensorrt_llm._torch.distributed.communicator.Distributed.get",
                return_value=dist5b,
            ),
            mock.patch.object(IpcMemory, "adopt_local_buffer", _spy_adopt5b),
            mock.patch.object(
                cudart,
                "cudaGetDevice",
                return_value=(cudart.cudaError_t.cudaSuccess, 0),
            ),
            mock.patch.object(ipc_utils_mod, "_ipc_mem_handle_to_bytes", return_value=b"h0"),
            mock.patch.object(ipc_utils_mod, "_ipc_mem_handle_from_bytes", return_value=b"h1"),
            mock.patch.object(
                cudart,
                "cudaMalloc",
                return_value=(cudart.cudaError_t.cudaSuccess, 0x3100),
            ),
            mock.patch.object(
                cudart,
                "cudaMemset",
                return_value=(cudart.cudaError_t.cudaSuccess,),
            ),
            mock.patch.object(
                cudart,
                "cudaIpcGetMemHandle",
                return_value=(cudart.cudaError_t.cudaSuccess, b"raw0"),
            ),
            mock.patch.object(
                cudart,
                "cudaIpcOpenMemHandle",
                return_value=(cudart.cudaError_t.cudaSuccess, 0x4100),
            ),
            mock.patch.object(
                cudart,
                "cudaIpcCloseMemHandle",
                side_effect=lambda p: (
                    events5b.append(f"close:{hex(p)}"),
                    (cudart.cudaError_t.cudaSuccess,),
                )[1],
            ),
            mock.patch.object(
                cudart,
                "cudaFree",
                side_effect=lambda p: (
                    events5b.append(f"free:{hex(p)}"),
                    (cudart.cudaError_t.cudaSuccess,),
                )[1],
            ),
        ):
            assert PeerBuffers._create_ipc(m_ok, 4096) is None
        assert len(created5b) == 1
        ka5b = created5b[0]
        assert events5b == ["close:0x4100", "vote:True"]
        assert ka5b.open_ipc is False and ka5b.local_ptr == 0x3100
        assert ka5b in pb_mod._RETAINED_FAILED_IPC
        assert id(ka5b) in IpcMemory._live
    finally:
        _cleanup_fake_ipc(*created5b)

    # 6) PyExecutor.terminal_cleanup votes collective_safe across TP ranks before close_collective
    #    so a prepare_cleanup failure on one rank never strands its peer in a collective vote.
    ex_tc = PyExecutor.__new__(PyExecutor)
    tc_calls: list[bool] = []
    tc_votes: list[bool] = []
    ex_tc._terminal_model_engines = (
        SimpleNamespace(
            prepare_cleanup=lambda: (_ for _ in ()).throw(RuntimeError("prep failed")),
            shutdown_moe_load_balancer=lambda *, local_safe: local_safe,
            finish_cleanup=lambda: None,
        ),
    )
    ex_tc._peer_offload_session = SimpleNamespace(
        mapping=m_ok,
        close_collective=lambda *, collective_safe=True: tc_calls.append(collective_safe),
    )
    dist_tc = SimpleNamespace(tp_allgather=lambda ok: (tc_votes.append(ok), [ok, True])[1])
    with mock.patch(
        "tensorrt_llm._torch.distributed.communicator.Distributed.get",
        return_value=dist_tc,
    ):
        with pytest.raises(RuntimeError, match="prep failed"):
            ex_tc.terminal_cleanup(local_safe=True)
    assert tc_votes == [False]
    assert tc_calls == [False]
    assert ex_tc._peer_offload_session is None

    # 7) MNNVL quarantine must keep the underlying backing allocation owner (buf._keepalive)
    #    alive across non-collective teardown so GC never unmaps peer-mapped MNNVL memory.
    import gc
    import weakref

    class _FakeMnnvlOwner:
        pass

    mnnvl_owner = _FakeMnnvlOwner()
    owner_ref = weakref.ref(mnnvl_owner)
    mnnvl_buf = PeerBuffers(0x5000, [0x5000, 0x6000], 4096, PeerTransport.MNNVL, mnnvl_owner)
    ch_m1 = SimpleNamespace(
        slot_bytes=4096, _keepalive=mnnvl_buf, _closed=False, _drain_local=lambda: None
    )
    ch_m2 = SimpleNamespace(
        slot_bytes=4096, _keepalive=None, _closed=False, _drain_local=lambda: None
    )
    try:
        sess_m = PeerOffloadV2Session(m_ok, ch_m1, ch_m2, min_gap_us=500, num_sms=132)
        sess_m.close_collective(collective_safe=False)
        del mnnvl_owner
        gc.collect()
        assert owner_ref() is not None
        assert mnnvl_buf in po_mod._RETAINED_IPC_OWNERS
        assert mnnvl_buf._keepalive is owner_ref()
    finally:
        _cleanup_fake_ipc(mnnvl_buf)

    # 8) Exception during create_collective()'s tp_allgather(jit_ok) vote must quarantine both
    #    live IPC channel buffers with open_ipc=False without calling cudaFree.
    pay_b8, pay_ka8 = _make_ipc_buf()
    res_b8, res_ka8 = _make_ipc_buf()
    freed8: list[int] = []
    ag8 = [0]

    def _ag_jit_crash(val):
        ag8[0] += 1
        if ag8[0] == 1:
            return [val, val]  # startup eligibility vote succeeds
        raise RuntimeError("jit vote allgather crashed")

    created_bufs8 = [pay_b8, res_b8]
    try:
        with (
            mock.patch(
                "tensorrt_llm._torch.distributed.communicator.Distributed.get",
                return_value=SimpleNamespace(tp_allgather=_ag_jit_crash),
            ),
            mock.patch.object(po_mod, "_resolve_cuda_device", return_value=torch.device("cpu")),
            mock.patch.object(po_mod, "peer_offload_v2_scenario_eligible", return_value=True),
            mock.patch.object(po_mod, "_probe_local_transport", return_value="ipc"),
            mock.patch.object(po_mod, "_device_num_sms", return_value=132),
            mock.patch.object(
                po_mod, "_alloc_pinned_mapped", return_value=(torch.zeros(1, dtype=torch.int32), 1)
            ),
            mock.patch.object(
                PeerBuffers, "create", side_effect=lambda *_a, **_kw: created_bufs8.pop(0)
            ),
            mock.patch.object(
                po_mod,
                "PeerOffloadV2Channel",
                side_effect=RuntimeError("channel init failed"),
            ),
            mock.patch.object(
                cudart,
                "cudaFree",
                side_effect=lambda p: (freed8.append(p), (cudart.cudaError_t.cudaSuccess,))[1],
            ),
        ):
            with pytest.raises(RuntimeError, match="jit vote allgather crashed"):
                PeerOffloadV2Session.create_collective(
                    m_ok,
                    sparse_attention_config=SimpleNamespace(
                        algorithm="csa2", get_kv_cache_offload_config=lambda: None
                    ),
                    max_num_tokens=4096,
                    device=torch.device("cpu"),
                )
        assert not freed8
        assert pay_ka8.open_ipc is False and res_ka8.open_ipc is False
        assert pay_ka8 in po_mod._RETAINED_IPC_OWNERS and res_ka8 in po_mod._RETAINED_IPC_OWNERS
    finally:
        _cleanup_fake_ipc(pay_b8, pay_ka8, res_b8, res_ka8)


@pytest.mark.cpu_only
def test_planner_metadata_prep_and_executor_timeout_contracts():
    heavy = _blk(2, [(0, 4096, 131072, 65536)])
    light = _blk(2, [(0, 64, 0, 128)])
    empty_dummy = _blk(2, [])

    p_v2 = plan_peer_offload(
        [heavy, light],
        500,
        2,
        132,
        heads=16,
        topk=512,
        pay_slot_bytes=160 << 20,
        res_slot_bytes=64 << 20,
    )
    assert p_v2 is not None and p_v2.use_v2 and p_v2.sender == 0 and p_v2.receiver == 1
    assert p_v2.signature != 0

    # Multi-group ordering: whole-shipped parts precede any split part (at most 1 live gather),
    # even when the whole-shipped group has a higher group index than the split group.
    three_groups = _blk(
        2, [(0, 2048, 131072, 65536), (1, 2048, 131072, 65536), (2, 2100, 131072, 65536)]
    )
    p_three = plan_peer_offload([three_groups, empty_dummy], 500, 2, 132)
    assert p_three is not None
    splits = [p.split > 0 for p in p_three.parts]
    assert any(not s for s in splits) and sum(splits) == 1 and splits == sorted(splits)
    assert p_three.parts[0].group > p_three.parts[-1].group

    # Faulted / non-V2 rank unanimously falls back to local scoring (no unbudgeted NCCL).
    assert plan_peer_offload([heavy, _blk(0, [])], 500, 2, 132) is None
    assert plan_peer_offload([heavy, _blk(1, [(0, 64, 0, 128)])], 500, 2, 132) is None

    # Oversized payload or result slot rejects unanimously.
    assert (
        plan_peer_offload(
            [heavy, empty_dummy],
            500,
            2,
            132,
            heads=16,
            topk=512,
            pay_slot_bytes=1 << 20,
            res_slot_bytes=64 << 20,
        )
        is None
    )
    assert (
        plan_peer_offload(
            [heavy, empty_dummy],
            500,
            2,
            132,
            heads=16,
            topk=512,
            pay_slot_bytes=160 << 20,
            res_slot_bytes=1024,
        )
        is None
    )

    # Multi-request group with wide prefix (65535) followed by narrow prefix (8184) must NOT split
    # into a narrower suffix (which would switch Top-K from GVR to radix and alter cutoff ties).
    mixed_wide_then_narrow = _blk(2, [(0, 2048, 131070, 65535), (0, 2048, 16368, 8184)])
    p_mix = plan_peer_offload([mixed_wide_then_narrow, empty_dummy], 500, 2, 132)
    assert p_mix is None or all(part.width == 65535 for part in p_mix.parts)

    # Empty dummy receiver (flag=2, 0 pieces) still produces a valid V2 plan.
    p_dummy = plan_peer_offload([heavy, empty_dummy], 500, 2, 132)
    assert p_dummy is not None and p_dummy.use_v2 and p_dummy.sender == 0 and p_dummy.receiver == 1
    assert plan_peer_offload([heavy, heavy], 500, 2, 132) is None
    assert plan_peer_offload([heavy, light], 0, 2, 132) is None

    # Real _prepare_indexer_plans descriptor production + steady-gen reuse + breakable graph gate.
    layout = CSA2Layout(
        compress_ratios=(2,),
        kv_source_layer_ids=(0,),
        index_source_layer_ids=(0,),
        index_topk=512,
        index_heads=32,
        index_head_dim=128,
    )
    fake_session = SimpleNamespace(
        is_allocated=True,
        is_ready=True,
        min_gap_us=500,
        num_sms=132,
        pay_slot_bytes=160 << 20,
        res_slot_bytes=64 << 20,
    )
    meta = CSA2TrtllmMetadata.__new__(CSA2TrtllmMetadata)
    meta.mapping = SimpleNamespace(tp_size=2, enable_attention_dp=True, tp_rank=0)
    meta.kv_cache_manager = SimpleNamespace(layout=layout)
    meta.is_cuda_graph = False
    meta._num_tokens = 1024
    meta.padded_num_tokens = 1024
    meta.decoder_replay_plan = None
    meta.indexer_max_chunk_size = 32768
    meta.indexer_q_split_threshold = 8192
    meta.csa2_global_max_positions = {0: 65536}
    meta.csa2_request_query_ranges = [(0, 1024)]
    meta.csa2_num_context_requests = 1
    meta.csa2_request_start_positions = [131072]
    meta._peer_offload_session = fake_session
    with mock.patch("tensorrt_llm._utils.get_sm_version", return_value=103):
        meta._prepare_indexer_plans(lambda _name, arr: torch.as_tensor(arr))
    adp_counts = meta.get_adp_token_counts()
    assert len(adp_counts) == 3 + _PEER_OFFLOAD_FIELDS
    assert adp_counts[3] == 2 and adp_counts[4] == 1
    # (group_id=0, rows=1024, start_pos=131072, compressed_width=(131072+1024)//2=66048 -> capped 65536)
    assert adp_counts[5:9] == [0, 1024, 131072, 65536]

    # Native generation step (0 context requests) advertises healthy zero-piece receiver (flag=2, n=0).
    meta._num_tokens = 1
    meta.padded_num_tokens = 1
    meta.csa2_request_query_ranges = [(0, 1)]
    meta.csa2_num_context_requests = 0
    meta.csa2_request_start_positions = [2048]
    with mock.patch("tensorrt_llm._utils.get_sm_version", return_value=103):
        meta._prepare_indexer_plans(lambda _name, arr: torch.as_tensor(arr))
    gen_counts = meta.get_adp_token_counts()
    assert len(gen_counts) == 3 + _PEER_OFFLOAD_FIELDS
    assert gen_counts[3] == 2 and gen_counts[4] == 0

    # Breakable CUDA graph gates out offload; faulted session keeps collective width parity.
    with mock.patch(
        "tensorrt_llm._torch.pyexecutor.breakable_cuda_graph.is_in_breakable_cuda_graph",
        return_value=True,
    ):
        assert meta._peer_offload_block()[0] == 0
    fake_session.is_ready = False
    counts_faulted = meta.get_adp_token_counts()
    assert len(counts_faulted) == 3 + _PEER_OFFLOAD_FIELDS and counts_faulted[3] == 0
    meta._peer_offload_session = None
    assert len(meta.get_adp_token_counts()) == 3

    # enter_decoder_replay and enter_remote_tail_decoder clear stale offload plans.
    plan_meta = SimpleNamespace(
        csa2_indexer_offload=p_dummy,
        _csa2_offload_pieces=[(0, 128, 0, 2048)],
        all_rank_num_tokens=None,
    )
    replay_plan = SimpleNamespace(replay_all_rank_num_tokens=[64, 64], updates_local_metadata=False)
    enter_decoder_replay(plan_meta, replay_plan)  # type: ignore[arg-type]
    assert plan_meta.csa2_indexer_offload is None and plan_meta._csa2_offload_pieces is None
    tail_meta = SimpleNamespace(
        csa2_indexer_offload=p_dummy,
        _csa2_offload_pieces=[(0, 128, 0, 2048)],
        num_contexts=0,
        num_generations=1,
        _copy_csa2_tensor=lambda _name, t: t,
        _get_csa2_buffer=lambda _name, shape, dtype: torch.zeros(shape, dtype=dtype),
        csa2_replay_start_positions=torch.zeros(1, dtype=torch.int64),
    )
    enter_remote_tail_decoder(tail_meta, [])  # type: ignore[arg-type]
    assert tail_meta.csa2_indexer_offload is None and tail_meta._csa2_offload_pieces is None

    # Executor fault-escalation contracts (#18 & #19):
    # (a) _forward_step re-raises PeerOffloadTimeoutError without calling _handle_errors,
    #     while an ordinary RuntimeError is caught and routed to _handle_errors.
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

    def _make_exec_stub(forward_err):
        ex = PyExecutor.__new__(PyExecutor)
        ex.iter_counter = 0
        ex.enable_attention_dp = False
        ex.kv_connector_manager = None
        ex.is_warmup = True
        ex._is_kv_manager_v2 = False
        ex._loop_on_execution_stream = True
        ex.execution_stream = None
        ex.enable_spec_decode = False
        ex.runtime_draft_len = 0
        ex._iter_adp_dummy_ctx_tokens = 0
        ex._iter_adp_dummy_gen_tokens = 0
        handled: list[str] = []
        ex._maybe_record_hang_diagnostic_phase = lambda *_a, **_kw: None
        ex._compute_adp_dummy_tokens = lambda *_a, **_kw: (0, 0)
        ex._attach_encoder_output_to_execution_stream = lambda *_a, **_kw: None
        ex._handle_errors = lambda msg: handled.append(msg)
        ex.sampler = SimpleNamespace(get_cache_indirection=lambda: None)
        ex.model_engine = SimpleNamespace(
            route_capture=None,
            forward=lambda *_a, **_kw: (_ for _ in ()).throw(forward_err),
        )
        ex.resource_manager = SimpleNamespace(get_resource_manager=lambda _t: None)
        return ex, handled

    dummy_batch = SimpleNamespace(
        context_requests=[],
        generation_requests=[],
        num_context_requests=0,
        num_generation_requests=0,
        all_requests=lambda: [],
    )
    ex_tmo, tmo_handled = _make_exec_stub(PeerOffloadTimeoutError("peer timed out"))
    with pytest.raises(PeerOffloadTimeoutError):
        ex_tmo._forward_step(dummy_batch)
    assert not tmo_handled

    ex_rt, rt_handled = _make_exec_stub(RuntimeError("generic failure"))
    assert ex_rt._forward_step(dummy_batch) is None
    assert len(rt_handled) == 1

    # (b) _update_requests synchronizes sampler_event BEFORE check_fault() so a fault latched
    #     during GPU completion escapes and never commits sampled tokens.
    order: list[str] = []
    fault_latched = [False]

    class _SyncEvent:
        def synchronize(self):
            order.append("sync")
            fault_latched[0] = True

    class _Sess:
        def check_fault(self):
            order.append("check")
            if fault_latched[0]:
                raise PeerOffloadTimeoutError("latched during sync")

    ex_upd = PyExecutor.__new__(PyExecutor)
    ex_upd._peer_offload_session = _Sess()
    ex_upd.sampler = SimpleNamespace(update_requests=lambda *_a, **_kw: order.append("commit"))
    ex_upd._accumulate_spec_dec_stats = lambda *_a, **_kw: order.append("stats")
    ex_upd._handle_errors = lambda *_a, **_kw: order.append("handled")
    with pytest.raises(PeerOffloadTimeoutError):
        ex_upd._update_requests(SimpleNamespace(sampler_event=_SyncEvent()))
    assert order == ["sync", "check"]


def test_short_seq_receiver_does_not_skip_peer_offload():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from tensorrt_llm._torch.attention.backends.sparse.csa2.params import CSA2Params
    from tensorrt_llm.mapping import Mapping

    dev = torch.device("cuda")
    layout = CSA2Layout(
        compress_ratios=(2,),
        kv_source_layer_ids=(0,),
        index_source_layer_ids=(0,),
        index_topk=512,
        index_heads=32,
        index_head_dim=128,
    )
    opts = CSA2Params(layout=layout, skip_indexer_for_short_seqs=True, enable_heuristic_topk=False)
    idx = CSA2Indexer(layout, layer_idx=0, heads=32, head_dim=128, options=opts)
    plan = CSA2PeerOffload(
        sender=0,
        receiver=1,
        parts=(CSA2OffloadPart(0, 0, 64, 0, 256, 256, False, False),),
        gap_us=1200.0,
        shipped_us=600.0,
        use_v2=True,
    )
    fake_session = SimpleNamespace(is_allocated=True, is_ready=True)
    for case, num_ctx, count, start_pos, vis_len in (
        ("dummy_ctx", 1, 1, 0, 0),
        ("dummy_gen", 0, 1, 0, 0),
        ("short_ctx", 1, 4, 16, 8),
    ):
        called: dict[str, object] = {"offload": False, "groups": None}

        def _fake_offload(_m, _src, groups, _plan, *_rest, _c=called):
            _c["offload"] = True
            _c["groups"] = tuple(groups)

        def _fail_prepare_indexer(*_args, _case=case, **_kwargs):
            raise AssertionError(f"{_case}: short/dummy receiver must not invoke prepare_indexer")

        idx._run_groups_with_peer_offload = _fake_offload  # type: ignore[method-assign]
        meta = SimpleNamespace(
            is_cuda_graph=False,
            csa2_indices={},
            csa2_visible_lengths={0: torch.full((count,), vis_len, dtype=torch.int32, device=dev)},
            csa2_global_max_positions={0: vis_len},
            csa2_request_start_positions=[start_pos],
            csa2_request_query_ranges=[(0, count)],
            csa2_num_context_requests=num_ctx,
            csa2_indexer_offload=plan,
            _peer_offload_session=fake_session,
            csa2_indexer_groups={
                0: [CSA2IndexerGroup(True, 0, count, 0, count, None, vis_len, vis_len, None)]
            }
            if num_ctx
            else {},
            csa2_indexer_decode_planned=False,
            mapping=Mapping(world_size=2, tp_size=2, rank=1, enable_attention_dp=True),
            prepare_indexer=_fail_prepare_indexer,
            global_slot_tile=lambda _l, _s, _c, pos: pos.clone(),
        )
        out = idx.sparse_attn_indexer(
            meta,
            torch.zeros((count, 16), dtype=torch.bfloat16, device=dev),
            torch.zeros((count, 32, 64), dtype=torch.int8, device=dev),
            None,
            None,
            torch.zeros((count, 32), dtype=torch.float32, device=dev),
            torch.zeros((count, 32), dtype=torch.int32, device=dev),
        )
        assert called["offload"] is True and called["groups"] == (), case
        if vis_len == 0:
            assert (out == -1).all(), case
        else:
            assert torch.equal(
                out[:, :vis_len],
                torch.arange(vis_len, dtype=torch.int32, device=dev).expand(count, vis_len),
            )
            assert (out[:, vis_len:] == -1).all()


def test_emulated_4slot_validation_wraparound_rollover_and_stream_handoff():
    if not torch.cuda.is_available() or not po_mod.IS_CUTLASS_DSL_AVAILABLE:
        pytest.skip("CUDA + CUTLASS CuTe DSL required")
    dev = torch.device("cuda")
    h, topk = 4, 8
    _, _, pay_s, pay_r = _emulated_pair(1 << 20, "pay")
    _, _, res_s, res_r = _emulated_pair(1 << 20, "res")

    # 1. Raw-pointer API bounds / flag / device validation.
    small_segs = CSA2Indexer._offload_segments(4, 8, h)
    qd0 = torch.zeros((4, h, 64), dtype=torch.int8, device=dev)
    qs0 = torch.zeros((4, h), dtype=torch.int32, device=dev)
    wt0 = torch.zeros((4, h), dtype=torch.float32, device=dev)
    kd0 = torch.zeros((8, 64), dtype=torch.int8, device=dev)
    ks0 = torch.zeros(8, dtype=torch.int32, device=dev)
    kv0 = torch.ones(8, dtype=torch.bool, device=dev)
    bn0 = torch.zeros((5, 4), dtype=torch.int32, device=dev)
    with pytest.raises(ValueError):
        pay_s.pack_push_part(
            small_segs,
            pay_s.slot_bytes,
            FLAG_SINGLE_PART,
            (qd0, qs0, wt0),
            (kd0, ks0, kv0),
            bn0,
            0,
            4,
            0,
        )
    with pytest.raises(ValueError):
        pay_s.pack_push_part(
            small_segs, 0, FLAG_LAST_PART, (qd0, qs0, wt0), (kd0, ks0, kv0), bn0, 0, 4, 0
        )
    with pytest.raises(ValueError):
        pay_r.wait_payload(pay_r.slot_bytes + 1, dev)
    with pytest.raises(ValueError):
        res_s.push_results_and_ack(torch.zeros((1, 1), dtype=torch.int32))  # CPU tensor rejected

    # 2. Multi-part 3-part unaligned ko=3, odd keys=37 + changing data across >4 slots + stream handoff.
    stream_alt = torch.cuda.Stream(device=dev)
    for rnd in range(10):
        part_specs = [(6, 17, 1), (4, 37, 3), (5, 29, 2)]
        pbytes, refs, off = [], [], 0
        for p_idx, (r, k, ko) in enumerate(part_specs):
            segs = CSA2Indexer._offload_segments(r, k, h)
            sz = -(-(segs[-1][0] + segs[-1][1]) // 256) * 256
            pbytes.append((segs, sz, r, k, ko))
            qd = torch.randint(-120, 120, (r, h, 64), dtype=torch.int8, device=dev)
            qs = torch.randint(0, 1000, (r, h), dtype=torch.int32, device=dev)
            wt = torch.randn((r, h), dtype=torch.float32, device=dev)
            kd = torch.randint(-120, 120, (k + ko, 64), dtype=torch.int8, device=dev)
            ks = torch.randint(0, 1000, (k + ko,), dtype=torch.int32, device=dev)
            kv = torch.randint(0, 2, (k + ko,), dtype=torch.bool, device=dev)
            bn = torch.arange(5 * (r + 2), dtype=torch.int32, device=dev).view(5, r + 2) + 10 + rnd
            fl = (FLAG_FIRST_PART if p_idx == 0 else 0) | (
                FLAG_LAST_PART if p_idx == len(part_specs) - 1 else 0
            )
            if (rnd + p_idx) % 2 == 1:
                stream_alt.wait_stream(torch.cuda.default_stream(dev))
                ctx = torch.cuda.stream(stream_alt)
            else:
                ctx = torch.cuda.stream(torch.cuda.default_stream(dev))
            with ctx:
                pay_s.pack_push_part(
                    segs,
                    off,
                    fl,
                    (qd, qs, wt),
                    (kd[ko : ko + k], ks[ko : ko + k], kv[ko : ko + k]),
                    bn,
                    2,
                    r,
                    ko,
                )
            exp_bn = bn[:, 2 : 2 + r].clone()
            exp_bn[:2] -= ko
            refs.append((qd, qs, wt, exp_bn, kd[ko : ko + k], ks[ko : ko + k], kv[ko : ko + k]))
            off += sz
        recv = pay_r.wait_payload(off, dev)
        torch.cuda.synchronize()
        poff = 0
        for (segs, sz, r, k, _), ref in zip(pbytes, refs):
            c = recv[poff : poff + sz]
            got = [c[o : o + s] for o, s in segs]
            assert torch.equal(got[0].view(torch.int8).view(r, h, 64), ref[0])
            assert torch.equal(got[1].view(torch.int32).view(r, h), ref[1])
            assert torch.equal(got[2].view(torch.float32).view(r, h), ref[2])
            safe_bnd = torch.empty((5, r), dtype=torch.int32, device=dev)
            pay_r.copy_if_ok(safe_bnd, got[3].view(torch.int32).view(5, r), fallback_word=0)
            torch.cuda.synchronize()
            assert torch.equal(safe_bnd, ref[3])
            assert torch.equal(got[4].view(torch.int8).view(k, 64), ref[4])
            assert torch.equal(got[5].view(torch.int32).view(k), ref[5])
            assert torch.equal(got[6].view(torch.bool), ref[6])
            poff += sz
        sels = torch.randint(0, 64, (15, topk), dtype=torch.int32, device=dev) + rnd
        res_r.push_results_and_ack(sels, ack_channel=pay_r)
        got_sel = res_s.wait_results(15, topk, dev)
        dst_sel = torch.empty_like(got_sel)
        res_s.copy_if_ok(dst_sel, got_sel, fallback_word=-1)
        torch.cuda.synchronize()
        assert torch.equal(dst_sel, sels)
        res_s.ack_results()
        torch.cuda.synchronize()

    # 2b. Cross-stream source lifetime (record_stream): allocate payload/bounds/results on
    #     stream_prod, push on stream_alt behind a GPU gate, immediately drop source tensors and
    #     reuse/overwrite identical-size allocations on stream_prod before releasing stream_alt.
    _, _, life_gate_s, life_gate_r = _emulated_pair(4096, "lgate", timeout_ms=5000)
    life_gate_src = torch.zeros((1, 1), dtype=torch.int32, device=dev)
    stream_prod = torch.cuda.Stream(device=dev)
    stream_rel = torch.cuda.Stream(device=dev)
    stream_rel.wait_stream(torch.cuda.default_stream(dev))
    lr, lk, lko = 16, 64, 3
    lsegs = CSA2Indexer._offload_segments(lr, lk, h)
    lsz = -(-(lsegs[-1][0] + lsegs[-1][1]) // 256) * 256
    with torch.cuda.stream(stream_prod):
        # Pre-warm stream_prod's caching allocator pool before queuing the GPU gate so
        # post-delete churn allocations never trigger a synchronizing cudaMalloc behind the gate.
        _warm = [
            torch.empty((lr, h, 64), dtype=torch.int8, device=dev),
            torch.empty((lr, h), dtype=torch.int32, device=dev),
            torch.empty((lk + lko, 64), dtype=torch.int8, device=dev),
            torch.empty((5, lr + 2), dtype=torch.int32, device=dev),
            torch.empty((lr, topk), dtype=torch.int32, device=dev),
        ] * 4
        del _warm
        l_qd = torch.randint(-120, 120, (lr, h, 64), dtype=torch.int8, device=dev)
        l_qs = torch.randint(0, 1000, (lr, h), dtype=torch.int32, device=dev)
        l_wt = torch.randn((lr, h), dtype=torch.float32, device=dev)
        l_kd = torch.randint(-120, 120, (lk + lko, 64), dtype=torch.int8, device=dev)
        l_ks = torch.randint(0, 1000, (lk + lko,), dtype=torch.int32, device=dev)
        l_kv = torch.randint(0, 2, (lk + lko,), dtype=torch.bool, device=dev)
        l_bn = torch.arange(5 * (lr + 2), dtype=torch.int32, device=dev).view(5, lr + 2) + 33
        l_sel = torch.randint(0, 500, (lr, topk), dtype=torch.int32, device=dev)
    stream_prod.synchronize()
    exp_l = (
        l_qd.cpu(),
        l_qs.cpu(),
        l_wt.cpu(),
        (lambda b: (b[:2].sub_(lko), b)[1])(l_bn[:, 2 : 2 + lr].cpu()),
        l_kd[lko : lko + lk].cpu(),
        l_ks[lko : lko + lk].cpu(),
        l_kv[lko : lko + lk].cpu(),
        l_sel.cpu(),
    )
    stream_alt.wait_stream(stream_prod)
    with torch.cuda.stream(stream_alt):
        life_gate_r.wait_payload(4, dev)
        pay_s.pack_push_part(
            lsegs,
            0,
            FLAG_SINGLE_PART,
            (l_qd, l_qs, l_wt),
            (l_kd[lko : lko + lk], l_ks[lko : lko + lk], l_kv[lko : lko + lk]),
            l_bn,
            2,
            lr,
            lko,
        )
        res_r.push_results_and_ack(l_sel, ack_channel=pay_r)
    # Drop all source tensors before stream_alt runs and churn same-sized buffers on stream_prod.
    del l_qd, l_qs, l_wt, l_kd, l_ks, l_kv, l_bn, l_sel
    with torch.cuda.stream(stream_prod):
        for _ in range(4):
            _ = torch.full((lr, h, 64), -1, dtype=torch.int8, device=dev)
            _ = torch.full((lr, h), -1, dtype=torch.int32, device=dev)
            _ = torch.full((lk + lko, 64), -1, dtype=torch.int8, device=dev)
            _ = torch.full((5, lr + 2), -1, dtype=torch.int32, device=dev)
            _ = torch.full((lr, topk), -1, dtype=torch.int32, device=dev)
    with torch.cuda.stream(stream_rel):
        life_gate_s.push_results_and_ack(life_gate_src)
    with torch.cuda.stream(stream_alt):
        got_lp = pay_r.wait_payload(lsz, dev)
        got_ls = res_s.wait_results(lr, topk, dev)
        res_s.ack_results()
    torch.cuda.synchronize()
    assert not life_gate_r.faulted
    got_lsegs = [got_lp[o : o + s] for o, s in lsegs]
    assert torch.equal(got_lsegs[0].view(torch.int8).view(lr, h, 64).cpu(), exp_l[0])
    assert torch.equal(got_lsegs[1].view(torch.int32).view(lr, h).cpu(), exp_l[1])
    assert torch.equal(got_lsegs[2].view(torch.float32).view(lr, h).cpu(), exp_l[2])
    assert torch.equal(got_lsegs[3].view(torch.int32).view(5, lr).cpu(), exp_l[3])
    assert torch.equal(got_lsegs[4].view(torch.int8).view(lk, 64).cpu(), exp_l[4])
    assert torch.equal(got_lsegs[5].view(torch.int32).view(lk).cpu(), exp_l[5])
    assert torch.equal(got_lsegs[6].view(torch.bool).cpu(), exp_l[6])
    assert torch.equal(got_ls.cpu(), exp_l[7])

    # 3. 32-bit epoch rollover near 0xFFFFFFFE (signed wraparound safety) + 530-push ring wrap.
    _, _, roll_s, roll_r = _emulated_pair(4096, "roll")
    near_max = -2  # 0xFFFFFFFE in int32; +1 -> -1, +2 -> 0, +3 -> 1
    roll_s.send_state[0] = near_max
    roll_r.recv_state[0] = near_max
    roll_s.host_send_ep = 0xFFFFFFFE
    roll_r.host_recv_ep = 0xFFFFFFFE
    roll_r_ready_view = po_mod._cuda_view(
        roll_r.local_ptr + 4 * roll_r.slot_bytes, (4,), torch.int32, dev
    )
    roll_r_ready_view.copy_(torch.tensor([-4, -3, -2, -5], dtype=torch.int32, device=dev))
    roll_s_ack_view = po_mod._cuda_view(
        roll_s.local_ptr + 4 * roll_s.slot_bytes + po_mod._ACK_OFF_BYTES, (1,), torch.int32, dev
    )
    roll_s_ack_view.fill_(near_max)
    torch.cuda.synchronize()
    for step in range(8):
        sels = torch.full((4, topk), step + 100, dtype=torch.int32, device=dev)
        roll_s.push_results_and_ack(sels)
        got = roll_r.wait_results(4, topk, dev)
        torch.cuda.synchronize()
        assert torch.equal(got, sels)
        roll_r.ack_results()
        torch.cuda.synchronize()

    for i in range(530):
        sels = torch.full((4, topk), i, dtype=torch.int32, device=dev)
        res_r.push_results_and_ack(sels)
        got = res_s.wait_results(4, topk, dev)
        res_s.ack_results()
        if i in (255, 256, 511, 512, 529):
            torch.cuda.synchronize()
            assert torch.equal(got, sels)


def test_bounded_timeout_slot_sanitization_and_fault_suppression():
    if not torch.cuda.is_available() or not po_mod.IS_CUTLASS_DSL_AVAILABLE:
        pytest.skip("CUDA + CUTLASS CuTe DSL required")
    dev = torch.device("cuda")
    # Warm up kernels BEFORE measuring wall-clock timeout.
    _, _, warm_s, warm_r = _emulated_pair(4096, "warm", timeout_ms=2000)
    warm_s.push_results_and_ack(torch.ones((4, 4), dtype=torch.int32, device=dev))
    w_got = warm_r.wait_results(4, 4, dev)
    warm_r.copy_if_ok(torch.empty_like(w_got), w_got, fallback_word=-1)
    warm_r.ack_results()
    torch.cuda.synchronize()

    # 1. Two back-to-back queued waits before first timeout must sanitize BOTH slot 1 and slot 2
    #    (including unaligned tail bytes on wait_payload). Hold the stream behind a deterministic
    #    gate until all waits are queued, then release on a separate stream.
    _, _, gate_s, gate_r = _emulated_pair(4096, "tgate", timeout_ms=5000)
    gate_release_src = torch.zeros((1, 1), dtype=torch.int32, device=dev)
    release_stream = torch.cuda.Stream(device=dev)
    pb0, pb1, pay_s_late, pay_r = _emulated_pair(4096, "tpay", timeout_ms=40)
    rb0, rb1, _, res_r = _emulated_pair(4096, "tres", timeout_ms=40)
    pb1[: 4 * pay_r.slot_bytes].fill_(0x5A)
    rb1[: 4 * res_r.slot_bytes].fill_(0x5A)
    release_stream.wait_stream(torch.cuda.default_stream(dev))
    t0 = time.monotonic()
    gate_r.wait_payload(4, dev)
    pay_v1 = pay_r.wait_payload(256, dev)
    pay_v2 = pay_r.wait_payload(5, dev)
    res_v1 = res_r.wait_results(4, 8, dev)
    res_v2 = res_r.wait_results(4, 8, dev)
    with torch.cuda.stream(release_stream):
        gate_s.push_results_and_ack(gate_release_src)
    torch.cuda.synchronize()
    assert time.monotonic() - t0 < 5.0
    assert not gate_r.faulted
    assert torch.all(pay_v1 == 0) and torch.all(pay_v2 == 0)
    assert torch.all(res_v1 == -1) and torch.all(res_v2 == -1)
    with pytest.raises(PeerOffloadTimeoutError):
        pay_r.check_fault(sync=True)
    with pytest.raises(PeerOffloadTimeoutError):
        res_r.check_fault(sync=True)

    # 2. Late-peer-write isolation (#8):
    #    (a) Peer CL1+132 fault flag prevents late push from overwriting receiver's slot.
    pay_s_late.push_results_and_ack(torch.full((4, 8), 99, dtype=torch.int32, device=dev))
    torch.cuda.synchronize()
    assert pay_s_late.faulted and torch.all(pay_v1 == 0)
    #    (b) Even if garbage overwrites the exported slot directly, copy_if_ok never reads it,
    #        and rejects non-contiguous sources before touching source memory.
    pay_v1.fill_(0x7F)
    res_v1.fill_(777)
    private_bnd = torch.full((5, 4), 123, dtype=torch.int32, device=dev)
    private_res = torch.full((4, 8), 123, dtype=torch.int32, device=dev)
    with pytest.raises(ValueError, match="contiguous source"):
        res_r.copy_if_ok(private_res.t().contiguous(), res_v1.t(), fallback_word=-1)
    pay_r.copy_if_ok(private_bnd, pay_v1[:80].view(torch.int32).view(5, 4), fallback_word=0)
    res_r.copy_if_ok(private_res, res_v1, fallback_word=-1)
    torch.cuda.synchronize()
    assert torch.all(private_bnd == 0) and torch.all(private_res == -1)

    # 3. Producer CL1 backpressure timeout on 5th push without consumer ack.
    _, _, p2, _ = _emulated_pair(4096, "tb", timeout_ms=40)
    for _ in range(5):
        p2.push_results_and_ack(torch.zeros((4, 4), dtype=torch.int32, device=dev))
    torch.cuda.synchronize()
    with pytest.raises(PeerOffloadTimeoutError):
        p2.check_fault(sync=True)

    # 4. Receiver fault suppression (#21): seed target result slot with sentinel 0x3C and verify
    #    the copy itself is suppressed BEFORE wait_results() runs (and wait still times out).
    _, _, _, pay_rx_bad = _emulated_pair(4096, "bad_pay", timeout_ms=20)
    _, rb_bad_dst, res_tx, res_rx = _emulated_pair(4096, "bad_res", timeout_ms=40)
    pay_rx_bad.wait_payload(64, dev)
    torch.cuda.synchronize()
    assert pay_rx_bad.faulted
    slot1_slice = rb_bad_dst[res_rx.slot_bytes : res_rx.slot_bytes + 64]
    slot1_slice.fill_(0x3C)
    res_tx.push_results_and_ack(
        torch.full((4, 4), 42, dtype=torch.int32, device=dev), ack_channel=pay_rx_bad
    )
    torch.cuda.synchronize()
    assert res_tx.faulted
    assert torch.all(slot1_slice == 0x3C), "Faulted payload channel must suppress result copy"
    res_rx.wait_results(4, 4, dev)
    torch.cuda.synchronize()
    with pytest.raises(PeerOffloadTimeoutError):
        res_rx.check_fault(sync=True)
    sess = PeerOffloadV2Session(None, pay_rx_bad, res_rx, min_gap_us=500, num_sms=132)
    with pytest.raises(PeerOffloadTimeoutError):
        sess.check_fault()
