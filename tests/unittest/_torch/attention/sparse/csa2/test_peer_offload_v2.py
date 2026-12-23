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
    monkeypatch.setattr(csa2_backend, "get_sm_version", lambda: 103)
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

    # 9-field startup vote layout:
    # (ok, config_error, transport, min_gap, pay_b, res_b, num_sms, timeout_ms, own_first)
    _OK, _TRANSPORT, _TIMEOUT_MS, _OWN_FIRST = 0, 2, 7, 8

    def _peer_with(idx: int, val: object):
        def _mut(v):
            assert len(v) == 9 and v[_OK] is True and v[_TRANSPORT] == "ipc", v
            peer = list(v)
            peer[idx] = val
            return tuple(peer)

        return _mut

    # 1) Declined peer (_OK=False) and transport mismatch ("ipc" vs "mnnvl") decline before PeerBuffers.create.
    monkeypatch.setattr(po_mod, "_probe_local_transport", lambda _m: "ipc")
    for peer_mut in (
        _peer_with(_OK, False),
        _peer_with(_TRANSPORT, "mnnvl"),
        _peer_with(_TIMEOUT_MS, 31000),
        _peer_with(_OWN_FIRST, False),
    ):
        with mock.patch(
            "tensorrt_llm._torch.distributed.communicator.Distributed.get",
            return_value=_FakeDist(peer_mut),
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

    from tensorrt_llm._torch.distributed.communicator import Distributed
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.models.modeling_deepseekv41 import DeepseekV41Model
    from tensorrt_llm._torch.pyexecutor.py_executor_creator import _init_peer_offload_session

    m_ok = SimpleNamespace(tp_size=2, enable_attention_dp=True, pp_size=1, cp_size=1, tp_rank=0)
    cfg_ctx = SimpleNamespace(algorithm="csa2", get_kv_cache_offload_config=lambda: None)
    monkeypatch.setattr(
        Distributed,
        "get",
        classmethod(lambda _cls, _m: SimpleNamespace(tp_allgather=lambda v: [v, None])),
    )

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
    closed_calls: list[object] = []
    fake_sess = SimpleNamespace(
        close_collective=lambda *, collective_safe=True: closed_calls.append(collective_safe),
        quarantine=lambda: closed_calls.append("quarantine"),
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
    assert closed_calls == ["quarantine"]

    # 4) Startup rollback callback is registered INSIDE allocation_scope so an exception raised
    #    on allocation_scope.__exit__ (e.g. post-stage CUDA memory query) still quarantines once
    #    and propagates across ranks via host consensus.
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
    assert closed_calls == ["quarantine"]

    # 4b) Peer-rank allocation_scope.__exit__ failure also fails the healthy local rank and
    #     quarantines its session via startup_cleanup rollback.
    closed_calls.clear()
    monkeypatch.setattr(
        Distributed,
        "get",
        classmethod(
            lambda _cls, _m: SimpleNamespace(
                tp_allgather=lambda v: [v, "RuntimeError: peer post-stage mem query failed"]
            )
        ),
    )
    with pytest.raises(RuntimeError, match="allocation_scope exit failed on peer rank"):
        with ExitStack() as stack:
            _init_peer_offload_session(
                model_engine=SimpleNamespace(model=lm_ok),
                mapping=m_ok,
                sparse_attention_config=cfg_ctx,
                max_num_tokens=4096,
                sleep_config=None,
                startup_cleanup=stack,
                peer_offload_transferred=[False],
            )
    assert closed_calls == ["quarantine"]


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

    # 4c) PeerOffloadV2Channel.close(retain_ipc=True) must still quarantine its IPC export even
    #     when _drain_local() raises, so __del__ never frees exported memory after _closed=True.
    buf4e, ka4e = _make_ipc_buf()
    ch4e = PeerOffloadV2Channel.__new__(PeerOffloadV2Channel)
    ch4e._closed = False
    ch4e._keepalive = buf4e
    ch4e._drain_local = lambda: (_ for _ in ()).throw(RuntimeError("channel drain boom"))  # type: ignore[method-assign]
    try:
        with pytest.raises(RuntimeError, match="channel drain boom"):
            ch4e.close(retain_ipc=True)
        assert ch4e._closed is True and ch4e._keepalive is None
        assert ka4e.open_ipc is False
        assert ka4e in po_mod._RETAINED_IPC_OWNERS
    finally:
        _cleanup_fake_ipc(buf4e, ka4e)

    # 5) PeerBuffers._create_ipc partial-open rollback & open-status exception quarantine.
    orig_adopt = IpcMemory.adopt_local_buffer

    def _run_create_ipc_case(ag_fn, *, malloc_ptr: int, open_ptr: int):
        events: list[str] = []
        created: list[IpcMemory] = []

        def _spy_adopt(self, ptr, size):
            created.append(self)
            orig_adopt(self, ptr, size)

        dist_local = SimpleNamespace(tp_allgather=ag_fn)
        with (
            mock.patch(
                "tensorrt_llm._torch.distributed.communicator.Distributed.get",
                return_value=dist_local,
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
                return_value=(cudart.cudaError_t.cudaSuccess, malloc_ptr),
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
                return_value=(cudart.cudaError_t.cudaSuccess, open_ptr),
            ),
            mock.patch.object(
                cudart,
                "cudaIpcCloseMemHandle",
                side_effect=lambda p: (
                    events.append(f"close:{hex(p)}"),
                    (cudart.cudaError_t.cudaSuccess,),
                )[1],
            ),
            mock.patch.object(
                cudart,
                "cudaFree",
                side_effect=lambda p: (
                    events.append(f"free:{hex(p)}"),
                    (cudart.cudaError_t.cudaSuccess,),
                )[1],
            ),
        ):
            result = PeerBuffers._create_ipc(m_ok, 4096)
        return result, events, created

    # 5a) Partial-open rollback closes peer imports & votes BEFORE cudaFree, then votes free_ok.
    ag_calls = [0]
    vote_events5: list[str] = []

    def _fake_ag(val):
        ag_calls[0] += 1
        if ag_calls[0] == 1:
            return [b"h0", b"h1"]
        if ag_calls[0] == 2:
            return [True, False]  # peer failed to open rank 0's handle
        vote_events5.append(f"vote:{val}")
        return [val, True]

    created5: list[IpcMemory] = []
    try:
        res5, events5, created5 = _run_create_ipc_case(_fake_ag, malloc_ptr=0x3000, open_ptr=0x4000)
        assert res5 is None and len(created5) == 1
        ka5 = created5[0]
        assert events5 == ["close:0x4000", "free:0x3000"]
        assert vote_events5 == ["vote:True", "vote:True"]
        assert ka5.open_ipc is False and ka5.local_ptr == 0
        assert id(ka5) not in IpcMemory._live
    finally:
        _cleanup_fake_ipc(*created5)

    # 5b) Partial-open rollback when peer votes False on close ([True, False]) must NOT call
    #     cudaFree, must retain the export with live accounting intact, and must raise RuntimeError
    #     instead of disguising retained GPU memory as a clean refusal.
    ag_calls5b = [0]
    vote_events5b: list[str] = []
    first_handle5b: list[object] = []
    memset_calls5b: list[int] = []
    get_handle_calls5b: list[int] = []

    def _fake_ag5b(val):
        ag_calls5b[0] += 1
        if ag_calls5b[0] == 1:
            first_handle5b.append(val)
            return [b"h0", b"h1"]
        if ag_calls5b[0] == 2:
            return [True, False]
        vote_events5b.append(f"vote:{val}")
        return [val, False]  # peer failed to close its import

    created5b: list[IpcMemory] = []
    events5b: list[str] = []

    def _spy_adopt5b(self, ptr, size):
        created5b.append(self)
        orig_adopt(self, ptr, size)

    try:
        with (
            mock.patch(
                "tensorrt_llm._torch.distributed.communicator.Distributed.get",
                return_value=SimpleNamespace(tp_allgather=_fake_ag5b),
            ),
            mock.patch.object(IpcMemory, "adopt_local_buffer", _spy_adopt5b),
            mock.patch.object(
                cudart, "cudaGetDevice", return_value=(cudart.cudaError_t.cudaSuccess, 0)
            ),
            mock.patch.object(ipc_utils_mod, "_ipc_mem_handle_to_bytes", return_value=b"h0"),
            mock.patch.object(ipc_utils_mod, "_ipc_mem_handle_from_bytes", return_value=b"h1"),
            mock.patch.object(
                cudart, "cudaMalloc", return_value=(cudart.cudaError_t.cudaSuccess, 0x3100)
            ),
            mock.patch.object(
                cudart,
                "cudaMemset",
                side_effect=lambda p, _v, _n: (
                    memset_calls5b.append(p),
                    (cudart.cudaError_t.cudaSuccess,),
                )[1],
            ),
            mock.patch.object(
                cudart,
                "cudaIpcGetMemHandle",
                side_effect=lambda p: (
                    get_handle_calls5b.append(p),
                    (cudart.cudaError_t.cudaSuccess, b"h0"),
                )[1],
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
            with pytest.raises(RuntimeError, match="rollback close failed"):
                PeerBuffers._create_ipc(m_ok, 4096)
        assert memset_calls5b == [0x3100] and get_handle_calls5b == [0x3100]
        assert first_handle5b == [b"h0"]
        assert len(created5b) == 1
        ka5b = created5b[0]
        assert events5b == ["close:0x4100"] and vote_events5b == ["vote:True"]
        assert ka5b.open_ipc is False and ka5b.local_ptr == 0x3100
        assert ka5b in pb_mod._RETAINED_FAILED_IPC
        assert id(ka5b) in IpcMemory._live
    finally:
        _cleanup_fake_ipc(*created5b)

    # 5c) If the open-status tp_allgather raises after peer handles may be imported, disable
    #     destructor cleanup, retain the export, do NOT call cudaFree or another collective.
    ag_calls5c = [0]
    created5c: list[IpcMemory] = []

    def _fake_ag5c(val):
        ag_calls5c[0] += 1
        if ag_calls5c[0] == 1:
            return [b"h0", b"h1"]
        raise RuntimeError("open-status vote crashed")

    def _spy_adopt5c(self, ptr, size):
        created5c.append(self)
        orig_adopt(self, ptr, size)

    events5c: list[str] = []
    try:
        with (
            mock.patch(
                "tensorrt_llm._torch.distributed.communicator.Distributed.get",
                return_value=SimpleNamespace(tp_allgather=_fake_ag5c),
            ),
            mock.patch.object(IpcMemory, "adopt_local_buffer", _spy_adopt5c),
            mock.patch.object(
                cudart, "cudaGetDevice", return_value=(cudart.cudaError_t.cudaSuccess, 0)
            ),
            mock.patch.object(ipc_utils_mod, "_ipc_mem_handle_to_bytes", return_value=b"h0"),
            mock.patch.object(ipc_utils_mod, "_ipc_mem_handle_from_bytes", return_value=b"h1"),
            mock.patch.object(
                cudart, "cudaMalloc", return_value=(cudart.cudaError_t.cudaSuccess, 0x3200)
            ),
            mock.patch.object(cudart, "cudaMemset", return_value=(cudart.cudaError_t.cudaSuccess,)),
            mock.patch.object(
                cudart,
                "cudaIpcGetMemHandle",
                return_value=(cudart.cudaError_t.cudaSuccess, b"raw0"),
            ),
            mock.patch.object(
                cudart,
                "cudaIpcOpenMemHandle",
                return_value=(cudart.cudaError_t.cudaSuccess, 0x4200),
            ),
            mock.patch.object(
                cudart,
                "cudaFree",
                side_effect=lambda p: (
                    events5c.append(f"free:{hex(p)}"),
                    (cudart.cudaError_t.cudaSuccess,),
                )[1],
            ),
        ):
            with pytest.raises(RuntimeError, match="open-status vote crashed"):
                PeerBuffers._create_ipc(m_ok, 4096)
        assert ag_calls5c[0] == 2 and not events5c and len(created5c) == 1
        ka5c = created5c[0]
        assert ka5c.open_ipc is False and ka5c.local_ptr == 0x3200
        assert ka5c in pb_mod._RETAINED_FAILED_IPC
        assert id(ka5c) in IpcMemory._live
    finally:
        _cleanup_fake_ipc(*created5c)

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
        def __init__(self, *, fail_close: bool = False) -> None:
            self.fail_close = fail_close
            self.closed = 0
            self.quarantined = 0

        def close(self) -> None:
            self.closed += 1
            if self.fail_close:
                raise RuntimeError("mnnvl unmap failed")

        def quarantine(self) -> None:
            self.quarantined += 1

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
        assert owner_ref().quarantined == 1 and owner_ref().closed == 0
        assert mnnvl_buf in po_mod._RETAINED_IPC_OWNERS
        assert mnnvl_buf._keepalive is owner_ref()
    finally:
        _cleanup_fake_ipc(mnnvl_buf)

    # 7b) Explicit MNNVL release failure during collective teardown must preserve ownership,
    #     quarantine the failed owner, vote False in all_freed, and raise RuntimeError.
    mnnvl_bad = _FakeMnnvlOwner(fail_close=True)
    mnnvl_bad_buf = PeerBuffers(0x5100, [0x5100, 0x6100], 4096, PeerTransport.MNNVL, mnnvl_bad)
    votes_7b: list[bool] = []
    dist_7b = SimpleNamespace(tp_allgather=lambda ok: (votes_7b.append(ok), [ok, True])[1])
    try:
        with mock.patch(
            "tensorrt_llm._torch.distributed.communicator.Distributed.get",
            return_value=dist_7b,
        ):
            with pytest.raises(RuntimeError, match="MNNVL close.*mnnvl unmap failed"):
                PeerBuffers.close_many_two_phase([mnnvl_bad_buf], m_ok, collective_safe=True)
        assert votes_7b == [True, False]
        assert mnnvl_bad.closed == 1 and mnnvl_bad.quarantined == 1
        assert mnnvl_bad_buf._keepalive is mnnvl_bad
        assert mnnvl_bad_buf in po_mod._RETAINED_IPC_OWNERS
    finally:
        _cleanup_fake_ipc(mnnvl_bad_buf)

    # 7c) Explicit MNNVL release success during collective teardown calls close() once, detaches
    #     ownership, and votes True in all_freed.
    mnnvl_good = _FakeMnnvlOwner(fail_close=False)
    mnnvl_good_buf = PeerBuffers(0x5200, [0x5200, 0x6200], 4096, PeerTransport.MNNVL, mnnvl_good)
    votes_7c: list[bool] = []
    dist_7c = SimpleNamespace(tp_allgather=lambda ok: (votes_7c.append(ok), [ok, True])[1])
    with mock.patch(
        "tensorrt_llm._torch.distributed.communicator.Distributed.get",
        return_value=dist_7c,
    ):
        PeerBuffers.close_many_two_phase([mnnvl_good_buf], m_ok, collective_safe=True)
    assert votes_7c == [True, True]
    assert mnnvl_good.closed == 1 and mnnvl_good.quarantined == 0
    assert mnnvl_good_buf._keepalive is None

    # 7d) MnnvlMemory.close_mnnvl_memory retains allocated_map as BROKEN when unmap fails,
    #     and MnnvlMemory.close() sets _quarantined on failure and _closed on success.
    from tensorrt_llm._torch.distributed import mnnvl_memory as mnnvl_mod

    rec_ptr = 0xDEAD0001
    fake_rec = mnnvl_mod._MnnvlAllocationRecord(
        comm=None,
        comm_size=2,
        comm_rank=0,
        comm_membership=(0, 1),
        aligned_size=4096,
        mem_handles=[1, 2],
        start_address=0xDEAD0000,
        rank_stride=4096,
        address_offset=0,
        state=mnnvl_mod._MnnvlAllocationState.MAPPED,
    )
    mnnvl_mod.MnnvlMemory.allocated_map[rec_ptr] = fake_rec
    mnnvl_mod.MnnvlMemory.address_refcnt[0xDEAD0000] = 2
    try:
        mem_obj = mnnvl_mod.MnnvlMemory.__new__(mnnvl_mod.MnnvlMemory)
        mem_obj.ptr = rec_ptr
        mem_obj._closed = False
        mem_obj._quarantined = False
        with mock.patch.object(
            mnnvl_mod.MnnvlMemory,
            "_unmap_and_release_handles",
            side_effect=RuntimeError("cuMemUnmap failed"),
        ):
            with pytest.raises(RuntimeError, match="cuMemUnmap failed"):
                mem_obj.close()
        assert mem_obj._quarantined is True and mem_obj._closed is False
        assert rec_ptr in mnnvl_mod.MnnvlMemory.allocated_map
        assert fake_rec.state is mnnvl_mod._MnnvlAllocationState.BROKEN
        assert mnnvl_mod.MnnvlMemory.address_refcnt[0xDEAD0000] == 2
        # Subsequent close() / __del__ on a quarantined MnnvlMemory is a no-op.
        mem_obj.close()
        mem_obj.__del__()
    finally:
        mnnvl_mod.MnnvlMemory.allocated_map.pop(rec_ptr, None)
        mnnvl_mod.MnnvlMemory.address_refcnt.pop(0xDEAD0000, None)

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
            mock.patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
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

    # 8b) If PeerBuffers.create() raises for res_bufs after pay_bufs succeeded, quarantine
    #     pay_bufs immediately without starting another collective or calling cudaFree.
    pay_b8b, pay_ka8b = _make_ipc_buf()
    freed8b: list[int] = []
    ag8b = [0]

    def _ag_8b(val):
        ag8b[0] += 1
        return [val, val]

    create_calls8b = [0]

    def _create_8b(*_a, **_kw):
        create_calls8b[0] += 1
        if create_calls8b[0] == 1:
            return pay_b8b
        raise RuntimeError("res buffer create crashed")

    try:
        with (
            mock.patch(
                "tensorrt_llm._torch.distributed.communicator.Distributed.get",
                return_value=SimpleNamespace(tp_allgather=_ag_8b),
            ),
            mock.patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
            mock.patch.object(po_mod, "_resolve_cuda_device", return_value=torch.device("cpu")),
            mock.patch.object(po_mod, "peer_offload_v2_scenario_eligible", return_value=True),
            mock.patch.object(po_mod, "_probe_local_transport", return_value="ipc"),
            mock.patch.object(po_mod, "_device_num_sms", return_value=132),
            mock.patch.object(
                po_mod, "_alloc_pinned_mapped", return_value=(torch.zeros(1, dtype=torch.int32), 1)
            ),
            mock.patch.object(PeerBuffers, "create", side_effect=_create_8b),
            mock.patch.object(
                cudart,
                "cudaFree",
                side_effect=lambda p: (freed8b.append(p), (cudart.cudaError_t.cudaSuccess,))[1],
            ),
        ):
            with pytest.raises(RuntimeError, match="res buffer create crashed"):
                PeerOffloadV2Session.create_collective(
                    m_ok,
                    sparse_attention_config=SimpleNamespace(
                        algorithm="csa2", get_kv_cache_offload_config=lambda: None
                    ),
                    max_num_tokens=4096,
                    device=torch.device("cpu"),
                )
        assert ag8b[0] == 1 and not freed8b
        assert pay_ka8b.open_ipc is False and pay_ka8b in po_mod._RETAINED_IPC_OWNERS
    finally:
        _cleanup_fake_ipc(pay_b8b, pay_ka8b)

    # 9) Env var validation rejects malformed/out-of-range overrides and agrees across ranks before
    #    allocating peer buffers, while preserving documented zero-disable values.
    import os

    with mock.patch.dict(os.environ, {po_mod.PEER_OFFLOAD_V2_TIMEOUT_MS_ENV: "-1"}):
        with pytest.raises(
            ValueError, match="TRTLLM_CSA2_PEER_OFFLOAD_TIMEOUT_MS.*\\[1, 600000\\]"
        ):
            po_mod.peer_offload_v2_timeout_ms()
    with mock.patch.dict(os.environ, {po_mod.PEER_OFFLOAD_V2_PAY_MB_ENV: "not_an_int"}):
        with pytest.raises(ValueError, match="TRTLLM_CSA2_PEER_OFFLOAD_PAY_MB"):
            po_mod.peer_offload_v2_slot_bytes()
    with mock.patch.dict(os.environ, {po_mod.PEER_OFFLOAD_V2_ENV: "0"}):
        assert po_mod.peer_offload_v2_min_gap_us() == 0 and not po_mod.peer_offload_v2_enabled()
    with mock.patch.dict(
        os.environ,
        {po_mod.PEER_OFFLOAD_V2_ENV: "1", po_mod.PEER_OFFLOAD_V2_MIN_GAP_ENV: "0"},
    ):
        assert po_mod.peer_offload_v2_min_gap_us() == 0 and not po_mod.peer_offload_v2_enabled()

    # Peer rank env ValueError votes error across ranks and aborts before any buffer allocation.
    create_called9: list[bool] = []
    with (
        mock.patch(
            "tensorrt_llm._torch.distributed.communicator.Distributed.get",
            return_value=SimpleNamespace(
                tp_allgather=lambda v: [
                    v,
                    (False, "Invalid TRTLLM_CSA2_PEER_OFFLOAD_PAY_MB", None, 0, 0, 0, 0, 0, False),
                ]
            ),
        ),
        mock.patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
        mock.patch.object(po_mod, "_resolve_cuda_device", return_value=torch.device("cpu")),
        mock.patch.object(po_mod, "peer_offload_v2_scenario_eligible", return_value=True),
        mock.patch.object(po_mod, "_probe_local_transport", return_value="ipc"),
        mock.patch.object(po_mod, "_device_num_sms", return_value=132),
        mock.patch.object(
            po_mod, "_alloc_pinned_mapped", return_value=(torch.zeros(1, dtype=torch.int32), 1)
        ),
        mock.patch.object(
            PeerBuffers, "create", side_effect=lambda *_a, **_kw: create_called9.append(True)
        ),
    ):
        with pytest.raises(ValueError, match="peer rank.*TRTLLM_CSA2_PEER_OFFLOAD_PAY_MB"):
            PeerOffloadV2Session.create_collective(
                m_ok,
                sparse_attention_config=SimpleNamespace(
                    algorithm="csa2", get_kv_cache_offload_config=lambda: None
                ),
                max_num_tokens=4096,
                device=torch.device("cpu"),
            )
    assert not create_called9

    # 10) Preflight CUDA RuntimeError on one rank turns into a clean collective refusal vote
    #     instead of skipping the allgather and stranding the healthy peer.
    with (
        mock.patch(
            "tensorrt_llm._torch.distributed.communicator.Distributed.get",
            return_value=SimpleNamespace(
                tp_allgather=lambda v: [v, (True, None, "ipc", 500, 1, 1, 132, 30000, True)]
            ),
        ),
        mock.patch.object(
            po_mod, "_resolve_cuda_device", side_effect=RuntimeError("cuda query failed")
        ),
    ):
        assert (
            PeerOffloadV2Session.create_collective(
                m_ok,
                sparse_attention_config=SimpleNamespace(
                    algorithm="csa2", get_kv_cache_offload_config=lambda: None
                ),
                max_num_tokens=4096,
                device=torch.device("cpu"),
            )
            is None
        )

    # 11) Foreign IPC/MNNVL views raising cudaMallocAsync "ptr not found in ptr_info" on
    #     record_stream() are tolerated in _record_stream() while PyTorch-owned tensors still
    #     track and unrelated RuntimeErrors still propagate.
    from tensorrt_llm._torch.modules.multi_stream_utils import _record_stream

    tracked: list[str] = []

    class _FakeCudaTensor(torch.Tensor):
        _tag: str
        _err: str | None

        @staticmethod
        def __new__(cls, tag: str, *, err: str | None = None):
            t = torch.Tensor._make_subclass(cls, torch.zeros(1), require_grad=False)
            t._tag = tag
            t._err = err
            return t

        @property
        def is_cuda(self) -> bool:
            return True

        def record_stream(self, _stream) -> None:
            if self._err is not None:
                raise RuntimeError(self._err)
            tracked.append(self._tag)

    with mock.patch.object(
        torch.cuda.memory, "get_allocator_backend", return_value="cudaMallocAsync"
    ):
        _record_stream(
            (
                _FakeCudaTensor("owned"),
                _FakeCudaTensor("ipc_view", err="ptr not found in ptr_info"),
            ),
            object(),  # type: ignore[arg-type]
        )
        assert tracked == ["owned"]
        with pytest.raises(RuntimeError, match="unrelated stream error"):
            _record_stream(
                _FakeCudaTensor("bad", err="unrelated stream error"),
                object(),  # type: ignore[arg-type]
            )

    # 12) _check_peer_offload_startup_fault agrees across TP ranks AND runs strictly BEFORE
    #     _start_worker() inside create_py_executor(): verify both source call ordering and
    #     runtime gating so moving _start_worker() ahead of the fault check fails immediately.
    import ast
    from pathlib import Path

    from tensorrt_llm._torch.pyexecutor import py_executor_creator as creator_mod
    from tensorrt_llm._torch.pyexecutor.py_executor_creator import _check_peer_offload_startup_fault

    creator_src = Path(creator_mod.__file__).read_text()
    creator_tree = ast.parse(creator_src)
    create_fn = next(
        n
        for n in creator_tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_create_py_executor"
    )
    call_lines = {
        name: [
            node.lineno
            for node in ast.walk(create_fn)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == name
        ]
        for name in ("_check_peer_offload_startup_fault", "_start_worker")
    }
    assert call_lines["_check_peer_offload_startup_fault"] and call_lines["_start_worker"]
    assert max(call_lines["_check_peer_offload_startup_fault"]) < min(call_lines["_start_worker"])

    order_log: list[str] = []

    def _run_startup_gate(sess, dist_obj, start_fn):
        _check_peer_offload_startup_fault(sess, dist_obj)
        start_fn()

    sess_fault = SimpleNamespace(
        check_fault=lambda *, sync=False: (
            order_log.append("check_fault"),
            (_ for _ in ()).throw(PeerOffloadTimeoutError("warmup fault on rank 0")),
        )
    )
    sess_ok = SimpleNamespace(check_fault=lambda *, sync=False: order_log.append("check_ok"))
    dist_r0 = SimpleNamespace(rank=0, tp_allgather=lambda msg: [msg, None])
    dist_r1 = SimpleNamespace(
        rank=1,
        tp_allgather=lambda msg: ["rank 0: PeerOffloadTimeoutError: warmup fault on rank 0", msg],
    )
    with pytest.raises(PeerOffloadTimeoutError, match="warmup fault on rank 0"):
        _run_startup_gate(sess_fault, dist_r0, lambda: order_log.append("start_worker"))
    with pytest.raises(RuntimeError, match="startup fault check failed on peer rank"):
        _run_startup_gate(sess_ok, dist_r1, lambda: order_log.append("start_worker"))
    assert "start_worker" not in order_log

    order_log.clear()
    for r in (0, 1):
        _run_startup_gate(
            sess_ok,
            SimpleNamespace(rank=r, tp_allgather=lambda _msg: [None, None]),
            lambda r=r: order_log.append(f"start_{r}"),
        )
    assert order_log == ["check_ok", "start_0", "check_ok", "start_1"]

    # 13) PeerBuffers._create_ipc votes synchronize failure across ranks without calling a
    #     trailing tp_barrier() and quarantines exports on both failing and healthy ranks.
    for local_sync_fails in (True, False):
        ag_sync_calls = [0]
        first_sync_handle: list[object] = []
        sync_memset_calls: list[int] = []
        sync_get_handle_calls: list[int] = []
        created_sync: list[IpcMemory] = []

        def _ag_sync(val, _local_fails=local_sync_fails):
            ag_sync_calls[0] += 1
            if ag_sync_calls[0] == 1:
                first_sync_handle.append(val)
                return [b"h0", b"h1"]
            if ag_sync_calls[0] == 2:
                return [True, True]
            return [val, False if not _local_fails else True]

        def _spy_sync(self, ptr, size):
            created_sync.append(self)
            orig_adopt(self, ptr, size)

        def _sync_fn(_fail=local_sync_fails):
            if _fail:
                raise RuntimeError("cuda sync boom")

        try:
            with (
                mock.patch(
                    "tensorrt_llm._torch.distributed.communicator.Distributed.get",
                    return_value=SimpleNamespace(
                        tp_allgather=_ag_sync,
                        tp_barrier=lambda: (_ for _ in ()).throw(
                            AssertionError("trailing tp_barrier must not run")
                        ),
                    ),
                ),
                mock.patch.object(IpcMemory, "adopt_local_buffer", _spy_sync),
                mock.patch.object(
                    cudart, "cudaGetDevice", return_value=(cudart.cudaError_t.cudaSuccess, 0)
                ),
                mock.patch.object(ipc_utils_mod, "_ipc_mem_handle_to_bytes", return_value=b"h0"),
                mock.patch.object(ipc_utils_mod, "_ipc_mem_handle_from_bytes", return_value=b"h1"),
                mock.patch.object(
                    cudart, "cudaMalloc", return_value=(cudart.cudaError_t.cudaSuccess, 0x3300)
                ),
                mock.patch.object(
                    cudart,
                    "cudaMemset",
                    side_effect=lambda p, _v, _n: (
                        sync_memset_calls.append(p),
                        (cudart.cudaError_t.cudaSuccess,),
                    )[1],
                ),
                mock.patch.object(
                    cudart,
                    "cudaIpcGetMemHandle",
                    side_effect=lambda p: (
                        sync_get_handle_calls.append(p),
                        (cudart.cudaError_t.cudaSuccess, b"h0"),
                    )[1],
                ),
                mock.patch.object(
                    cudart,
                    "cudaIpcOpenMemHandle",
                    return_value=(cudart.cudaError_t.cudaSuccess, 0x4300),
                ),
                mock.patch.object(torch.cuda, "synchronize", side_effect=_sync_fn),
            ):
                expected = "cuda sync boom" if local_sync_fails else "synchronize failed on peer"
                with pytest.raises(RuntimeError, match=expected):
                    PeerBuffers._create_ipc(m_ok, 4096)
            assert sync_memset_calls == [0x3300] and sync_get_handle_calls == [0x3300]
            assert first_sync_handle == [b"h0"]
            assert ag_sync_calls[0] == 3 and len(created_sync) == 1
            assert created_sync[0] in pb_mod._RETAINED_FAILED_IPC
            assert created_sync[0].open_ipc is False
        finally:
            _cleanup_fake_ipc(*created_sync)

    # 14) PeerBuffers._create_mnnvl synchronizes BEFORE mem.close() on peer-setup rollback and
    #     quarantines without entering barrier() on single-rank synchronize failure.
    from tensorrt_llm._torch.distributed import mnnvl_memory as mnnvl_mod

    mnnvl_events: list[str] = []

    class _FakeTpMnnvl:
        _comm = None

        @classmethod
        def get_comm(cls, _m):
            return cls._comm

        def __init__(self, _m, _nbytes):
            self.ptr = 0x7000
            self.rank_stride = 4096
            self.quarantined = 0

        def as_torch_strided_tensor(self, _dt):
            return [SimpleNamespace(zero_=lambda: mnnvl_events.append("zero")), None]

        def close(self):
            mnnvl_events.append("close")

        def quarantine(self):
            self.quarantined += 1
            mnnvl_events.append("quarantine")

    # 14a) Peer fails setup -> local rank synchronizes BEFORE calling mem.close().
    mnnvl_ag_14a = [0]

    def _ag_14a(val):
        mnnvl_ag_14a[0] += 1
        if mnnvl_ag_14a[0] == 1:
            return [val, (False, True)]
        return [val, True]

    _FakeTpMnnvl._comm = SimpleNamespace(
        allgather=_ag_14a,
        barrier=lambda: (_ for _ in ()).throw(AssertionError("barrier must not run")),
    )
    with (
        mock.patch.object(mnnvl_mod, "TpMnnvlMemory", _FakeTpMnnvl),
        mock.patch.object(
            torch.cuda, "synchronize", side_effect=lambda: mnnvl_events.append("sync")
        ),
    ):
        assert PeerBuffers._create_mnnvl(m_ok, 4096) is None
    assert mnnvl_events == ["zero", "sync", "close"]

    # 14b) Single-rank synchronize failure votes False via allgather and quarantines without close().
    mnnvl_events.clear()
    _FakeTpMnnvl._comm = SimpleNamespace(
        allgather=lambda val: [val, (True, True)],
        barrier=lambda: (_ for _ in ()).throw(AssertionError("barrier must not run")),
    )
    prev_retained_len = len(pb_mod._RETAINED_FAILED_IPC)
    try:
        with (
            mock.patch.object(mnnvl_mod, "TpMnnvlMemory", _FakeTpMnnvl),
            mock.patch.object(
                torch.cuda,
                "synchronize",
                side_effect=RuntimeError("mnnvl sync boom"),
            ),
        ):
            with pytest.raises(RuntimeError, match="mnnvl sync boom"):
                PeerBuffers._create_mnnvl(m_ok, 4096)
        assert mnnvl_events == ["zero", "quarantine"]
        assert len(pb_mod._RETAINED_FAILED_IPC) == prev_retained_len + 1
    finally:
        del pb_mod._RETAINED_FAILED_IPC[prev_retained_len:]

    # 15) MnnvlMemory.close() must NOT report success when close_mnnvl_memory leaves a terminal
    #     (e.g. BROKEN) allocation still tracked in allocated_map.
    class _BrokenMnnvl(mnnvl_mod.MnnvlMemory):
        @classmethod
        def close_mnnvl_memory(cls, address):
            # Simulate BROKEN terminal allocation: returns cleanly without popping allocated_map.
            return None

    _BrokenMnnvl.allocated_map[0x9999] = object()
    broken_mem = object.__new__(_BrokenMnnvl)
    broken_mem.ptr = 0x9999
    broken_mem._closed = False
    broken_mem._quarantined = False
    with pytest.raises(RuntimeError, match="terminal state"):
        broken_mem.close()
    assert broken_mem._closed is False and broken_mem._quarantined is True

    # 16) PeerOffloadV2Channel.create() handles single-rank __init__ failure via collective
    #     two-phase rollback (close peer imports BEFORE cudaFree) instead of stranding the peer.
    buf16, ka16 = _make_ipc_buf()
    ev16: list[str] = []
    ag16_calls = [0]

    def _ag16(val):
        ag16_calls[0] += 1
        if ag16_calls[0] == 1:
            return [val, val]  # preflight vote agrees
        if ag16_calls[0] == 2:
            return [val, False]  # peer __init__ failed
        return [val, True]  # Phase 1 close & Phase 2 free succeed

    try:
        with (
            mock.patch.object(po_mod, "IS_CUTLASS_DSL_AVAILABLE", True),
            mock.patch.object(po_mod, "_sm_supported", return_value=True),
            mock.patch.object(po_mod, "_resolve_cuda_device", return_value=torch.device("cpu")),
            mock.patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
            mock.patch.object(
                po_mod, "_alloc_pinned_mapped", return_value=(torch.zeros(1, dtype=torch.int32), 1)
            ),
            mock.patch.object(po_mod, "_probe_local_transport", return_value="ipc"),
            mock.patch(
                "tensorrt_llm._torch.distributed.communicator.Distributed.get",
                return_value=SimpleNamespace(tp_allgather=_ag16),
            ),
            mock.patch.object(PeerBuffers, "create", return_value=buf16),
            mock.patch.object(
                PeerOffloadV2Channel,
                "__init__",
                return_value=None,
            ),
            mock.patch.object(PeerOffloadV2Channel, "_drain_local", return_value=None),
            mock.patch.object(
                cudart,
                "cudaIpcCloseMemHandle",
                side_effect=lambda p: (
                    ev16.append(f"close:{hex(p)}"),
                    (cudart.cudaError_t.cudaSuccess,),
                )[1],
            ),
            mock.patch.object(
                cudart,
                "cudaFree",
                side_effect=lambda p: (
                    ev16.append(f"free:{hex(p)}"),
                    (cudart.cudaError_t.cudaSuccess,),
                )[1],
            ),
        ):
            assert (
                PeerOffloadV2Channel.create(m_ok, "pay16", 4096, device=torch.device("cpu")) is None
            )
        assert ev16 == ["close:0x2000", "free:0x1000"]
        assert buf16._keepalive is None and ka16.open_ipc is False
    finally:
        _cleanup_fake_ipc(buf16, ka16)

    # 17) Sender gather lifetime regression & committed-offload error peer fault signaling:
    #     - Each whole-shipped gather is GC'd BEFORE the next _gather_prefix allocates, and the
    #       split gather is GC'd BEFORE local _own() scoring runs.
    #     - Receiver scoring failure signals peer fault and escalates PeerOffloadTimeoutError.
    import gc

    from tensorrt_llm._torch.attention.backends.sparse.csa2.params import CSA2Params

    idx_layout17 = CSA2Layout(
        compress_ratios=(2,),
        kv_source_layer_ids=(0,),
        index_source_layer_ids=(0,),
        index_topk=4,
        index_heads=2,
        index_head_dim=64,
    )
    idx_opts17 = CSA2Params(
        layout=idx_layout17, skip_indexer_for_short_seqs=False, enable_heuristic_topk=False
    )
    idx17 = CSA2Indexer(idx_layout17, layer_idx=0, heads=2, head_dim=64, options=idx_opts17)
    grps17 = [
        CSA2IndexerGroup(True, 0, 8, 0, 8, None, 16, 16, torch.zeros((1, 5), dtype=torch.int32)),
        CSA2IndexerGroup(True, 8, 16, 8, 16, None, 16, 16, torch.zeros((1, 5), dtype=torch.int32)),
        CSA2IndexerGroup(
            True, 16, 24, 16, 24, None, 16, 16, torch.zeros((1, 5), dtype=torch.int32)
        ),
    ]
    plan17 = CSA2PeerOffload(
        sender=0,
        receiver=1,
        parts=(
            CSA2OffloadPart(1, 0, 8, 0, 16, 16, False, False),
            CSA2OffloadPart(0, 4, 4, 0, 16, 16, False, False),
        ),
        gap_us=1000.0,
        shipped_us=500.0,
        use_v2=True,
    )
    gather_refs: list[tuple[int, weakref.ReferenceType[torch.Tensor]]] = []
    live_at_gather: list[list[int]] = []
    live_at_own: list[tuple[str, list[int]]] = []

    def _gather17(_meta, _kv, _desc, n_k, n_r, _vis):
        gc.collect()
        live_at_gather.append([i for i, r in gather_refs if r() is not None])
        kg = torch.zeros((n_k, 64), dtype=torch.int8)
        ksg = torch.zeros((n_k,), dtype=torch.int32)
        kvg = torch.ones((n_k,), dtype=torch.bool)
        bg = torch.zeros((5, n_r), dtype=torch.int32)
        gather_refs.append((len(gather_refs), weakref.ref(kg)))
        return kg, ksg, kvg, bg

    def _score_split17(*_args):
        gc.collect()
        # During split-part local scoring, gather 0 (whole group 1) must already be collected,
        # leaving only gather 1 (split group 0) alive.
        live_at_own.append(("split", [i for i, r in gather_refs if r() is not None]))

    def _run_packed17(*_args):
        gc.collect()
        # Before local _own() runs, BOTH whole gather 0 and split gather 1 must be collected!
        live_at_own.append(("own", [i for i, r in gather_refs if r() is not None]))

    idx17._gather_prefix = _gather17  # type: ignore[method-assign]
    idx17._score_prefill_rows = _score_split17  # type: ignore[method-assign]
    idx17._run_packed_group = _run_packed17  # type: ignore[method-assign]
    fake_ch_pay17 = SimpleNamespace(
        slot_bytes=1 << 20,
        pack_push_part=lambda *_a, **_kw: None,
        wait_payload=lambda sz, dev: torch.zeros(sz, dtype=torch.uint8, device=dev),
    )
    fake_ch_res17 = SimpleNamespace(
        slot_bytes=1 << 20,
        wait_results=lambda rows, topk, dev: torch.zeros((rows, topk), dtype=torch.int32),
        copy_if_ok=lambda dst, src, fallback_word=-1: dst.copy_(src),
        ack_results=lambda: None,
        push_results_and_ack=lambda *_a, **_kw: None,
    )
    signaled17: list[bool] = []
    fake_sess17 = SimpleNamespace(
        pay=fake_ch_pay17,
        res=fake_ch_res17,
        is_ready=True,
        own_first=True,
        signal_peer_fault=lambda: signaled17.append(True),
    )
    meta17_s = SimpleNamespace(
        mapping=SimpleNamespace(tp_rank=0, tp_size=2),
        csa2_indexer_offload=plan17,
        _peer_offload_session=fake_sess17,
    )
    q17 = torch.zeros((24, 2, 64), dtype=torch.int8)
    qs17 = torch.zeros((24, 2), dtype=torch.int32)
    w17 = torch.zeros((24, 2), dtype=torch.float32)
    vis17 = torch.full((24,), 16, dtype=torch.int32)
    out17 = torch.zeros((24, 4), dtype=torch.int32)
    idx17._run_groups_with_peer_offload(meta17_s, 0, grps17, plan17, q17, w17, qs17, vis17, out17)
    # Gather 0 (whole group 1) is collected BEFORE gather 1 (split group 0) allocates;
    # gather 1 is collected BEFORE local _own() scoring runs on group 2.
    assert live_at_gather == [[], []]
    assert live_at_own == [("split", [1]), ("own", [])]

    # Receiver scoring failure signals peer fault and escalates PeerOffloadTimeoutError.
    meta17_r = SimpleNamespace(
        mapping=SimpleNamespace(tp_rank=1, tp_size=2),
        csa2_indexer_offload=plan17,
        _peer_offload_session=fake_sess17,
    )
    idx17._score_offload_parts = lambda *_a, **_kw: (_ for _ in ()).throw(  # type: ignore[method-assign]
        RuntimeError("receiver OOM")
    )
    with pytest.raises(PeerOffloadTimeoutError, match="receiver aborted.*receiver OOM"):
        idx17._run_groups_with_peer_offload(
            meta17_r, 0, [], plan17, q17[:0], w17[:0], qs17[:0], vis17[:0], out17[:0]
        )
    assert signaled17 == [True]

    # 18) tp_allgather_host() routes TorchDist votes over a CPU-only Gloo/host ProcessGroup so
    #     status exchanges never invoke CUDA/NCCL after a poisoned CUDA context (B1), and
    #     preserves tuples, bytes (IPC handles), bools, ints, strs, None without pickle.
    import json

    from tensorrt_llm._torch.distributed.communicator import TorchDist
    from tensorrt_llm._torch.distributed.peer_buffers import _encode_host_obj, tp_allgather_host

    gloo_calls: list[object] = []
    fake_pg = SimpleNamespace(size=lambda: 2)
    fake_td = TorchDist.__new__(TorchDist)
    fake_td.mapping = SimpleNamespace(
        tp_size=2, tp_rank=0, gpus_per_node=2, enable_attention_dp=True, tp_group_pg=fake_pg
    )
    fake_td.tp_allgather = lambda _obj: (_ for _ in ()).throw(
        AssertionError("TorchDist.tp_allgather (NCCL/CUDA) must not be called by tp_allgather_host")
    )
    local_vote = (True, None, b"\x00\x01\xfe\xff" * 16, "ipc", 4096, False)
    peer_vote = (True, "peer_note", b"\xaa\xbb\xcc\xdd" * 16, "ipc", 4096, True)
    peer_bytes = json.dumps(_encode_host_obj(peer_vote), separators=(",", ":")).encode("utf-8")

    def _fake_all_gather(out, tensor, group=None):
        gloo_calls.append((tensor.dtype, group))
        assert tensor.device.type == "cpu"
        out[0].copy_(tensor)
        if tensor.dtype == torch.int64:
            out[1].fill_(len(peer_bytes))
        else:
            out[1].zero_()
            out[1][: len(peer_bytes)] = torch.frombuffer(bytearray(peer_bytes), dtype=torch.uint8)

    with (
        mock.patch.object(torch.distributed, "all_gather", side_effect=_fake_all_gather),
        mock.patch.object(
            torch.cuda,
            "current_device",
            side_effect=RuntimeError("CUDA context poisoned"),
        ),
    ):
        assert tp_allgather_host(fake_td, local_vote) == [local_vote, peer_vote]
    assert len(gloo_calls) == 2 and all(g is fake_pg for _, g in gloo_calls)

    # 19) MnnvlMemory.open_mnnvl_memory preflight & address-reservation rollback (B2 + M2):
    #     - Single-rank cuCtxGetDevice failure enters preflight comm.allgather and fails both ranks.
    #     - _checkpoint_allgather failure rolls back address reservation and restores prior state.
    #     - MnnvlCollectiveError propagates directly out of PeerBuffers._create_mnnvl without a
    #       follow-up allgather.
    preflight_ag: list[object] = []
    m_mnnvl = SimpleNamespace(
        rank=0, tp_size=2, tp_rank=0, gpus_per_node=2, enable_attention_dp=True
    )

    class _PreflightMnnvl(mnnvl_mod.MnnvlMemory):
        @classmethod
        def get_comm(cls, _m):
            return SimpleNamespace(
                Get_rank=lambda: 0,
                Get_size=lambda: 2,
                allgather=lambda v: (preflight_ag.append(v), [v, (1, 4096, None)])[1],
            )

    with (
        mock.patch.object(mnnvl_mod.MnnvlMemory, "initialize", return_value=None),
        mock.patch.object(
            mnnvl_mod.cuda, "cuCtxGetDevice", side_effect=RuntimeError("cuCtxGetDevice boom")
        ),
    ):
        with pytest.raises(RuntimeError, match=r"(?s)preflight failed.*cuCtxGetDevice boom"):
            _PreflightMnnvl.open_mnnvl_memory(m_mnnvl, 4096)
    assert len(preflight_ag) == 1 and "cuCtxGetDevice boom" in str(preflight_ag[0][2])

    # Address-reservation rollback restores previous window even when cuMemAddressFree fails.
    class _ReserveRollbackMnnvl(mnnvl_mod.MnnvlMemory):
        @classmethod
        def get_comm(cls, _m):
            return SimpleNamespace(
                Get_rank=lambda: 0,
                Get_size=lambda: 2,
                allgather=lambda v: [v, (1, 4096, None)],
            )

        @classmethod
        def get_allocation_granularity(cls, _dev):
            return 4096

        @classmethod
        def _address_window_fits(cls, _sz, _cs):
            return False

        @classmethod
        def new_mnnvl_memory_address(cls, _m, _sz):
            cls.current_start_address = 0x9000
            cls.current_rank_stride = 0x1000
            cls.current_mem_offset = 0
            cls.current_address_comm_size = 2

    _ReserveRollbackMnnvl.current_start_address = 0x1000
    _ReserveRollbackMnnvl.current_rank_stride = 0x200
    _ReserveRollbackMnnvl.current_mem_offset = 0x40
    _ReserveRollbackMnnvl.current_address_comm_size = 2

    prev_addr_ret = len(mnnvl_mod._RETAINED_FAILED_ADDRESS_RESERVATIONS)
    prev_dev_id = mnnvl_mod.MnnvlMemory.dev_id
    try:
        mnnvl_mod.MnnvlMemory.dev_id = 0
        for checkpoint_exc, expected_exc, expect_runtime_error in (
            (RuntimeError("checkpoint failed"), mnnvl_mod.MnnvlCollectiveError, True),
            (TimeoutError("checkpoint timeout"), mnnvl_mod.MnnvlCollectiveTimeoutError, False),
        ):
            _ReserveRollbackMnnvl.current_start_address = 0x1000
            _ReserveRollbackMnnvl.current_rank_stride = 0x200
            _ReserveRollbackMnnvl.current_mem_offset = 0x40
            _ReserveRollbackMnnvl.current_address_comm_size = 2
            ret_before = len(mnnvl_mod._RETAINED_FAILED_ADDRESS_RESERVATIONS)
            with (
                mock.patch.object(mnnvl_mod.MnnvlMemory, "initialize", return_value=None),
                mock.patch.object(
                    mnnvl_mod.cuda,
                    "cuCtxGetDevice",
                    return_value=(mnnvl_mod.cuda.CUresult.CUDA_SUCCESS, 0),
                ),
                mock.patch.object(
                    mnnvl_mod,
                    "_checkpoint_allgather",
                    side_effect=checkpoint_exc,
                ),
                mock.patch.object(mnnvl_mod.cuda, "CUdeviceptr", side_effect=lambda x: x),
                mock.patch.object(
                    mnnvl_mod.cuda, "cuMemAddressFree", side_effect=RuntimeError("free failed")
                ),
            ):
                with pytest.raises(expected_exc, match=str(checkpoint_exc)) as reserve_exc:
                    _ReserveRollbackMnnvl.open_mnnvl_memory(m_mnnvl, 4096)
            assert isinstance(reserve_exc.value, RuntimeError) is expect_runtime_error
            assert _ReserveRollbackMnnvl.current_start_address == 0x1000
            assert _ReserveRollbackMnnvl.current_rank_stride == 0x200
            assert _ReserveRollbackMnnvl.current_mem_offset == 0x40
            assert len(mnnvl_mod._RETAINED_FAILED_ADDRESS_RESERVATIONS) == ret_before + 1
    finally:
        mnnvl_mod.MnnvlMemory.dev_id = prev_dev_id
        del mnnvl_mod._RETAINED_FAILED_ADDRESS_RESERVATIONS[prev_addr_ret:]

    class _FailCollMnnvl:
        @classmethod
        def get_comm(cls, _m):
            return SimpleNamespace(
                allgather=lambda _v: (_ for _ in ()).throw(
                    AssertionError("must not call allgather after MnnvlCollectiveError")
                )
            )

        def __init__(self, _m, _n):
            raise mnnvl_mod.MnnvlCollectiveError("collective lost")

    with mock.patch.object(mnnvl_mod, "TpMnnvlMemory", _FailCollMnnvl):
        with pytest.raises(mnnvl_mod.MnnvlCollectiveError, match="collective lost"):
            PeerBuffers._create_mnnvl(m_ok, 4096)

    # ll_exchange._PeerBuffers.create() catches RuntimeError as an all-rank allocation fallback,
    # so MnnvlCollectiveTimeoutError (a single-rank timeout) MUST stay outside RuntimeError and
    # propagate as TimeoutError without entering comm.allgather().
    import tensorrt_llm._utils as trtllm_utils_mod
    from tensorrt_llm._torch.distributed import ll_exchange as ll_exchange_mod

    class _FailTimeoutMnnvl:
        @classmethod
        def get_comm(cls, _m):
            return SimpleNamespace(
                allgather=lambda _v: (_ for _ in ()).throw(
                    AssertionError("ll_exchange must not call allgather after timeout")
                )
            )

        def __init__(self, _m, _n):
            raise mnnvl_mod.MnnvlCollectiveTimeoutError("MNNVL handle export timed out")

    m_multi_node = SimpleNamespace(
        rank=0,
        tp_size=2,
        tp_rank=0,
        gpus_per_node=1,
        enable_attention_dp=True,
        is_multi_node=lambda: True,
    )
    with (
        mock.patch.object(trtllm_utils_mod, "mpi_disabled", return_value=False),
        mock.patch.object(mnnvl_mod.MnnvlMemory, "supports_mnnvl", return_value=True),
        mock.patch.object(mnnvl_mod, "TpMnnvlMemory", _FailTimeoutMnnvl),
    ):
        with pytest.raises(TimeoutError, match="handle export timed out") as ll_exc:
            ll_exchange_mod._PeerBuffers.create(m_multi_node, 4096)
        assert not isinstance(ll_exc.value, RuntimeError)

    # Raw TimeoutError from _checkpoint_allgather at BOTH handle-exchange checkpoints inside
    # _create_and_map_handles ("handle export" and "POSIX file descriptor import readiness")
    # must surface as MnnvlCollectiveTimeoutError (a TimeoutError outside RuntimeError,
    # preserving TimeoutError as __cause__) so PeerBuffers._create_mnnvl and ll_exchange
    # fail closed without entering unbounded comm.allgather() against a dead peer.
    for fail_op in ("handle export", "POSIX file descriptor import readiness"):
        create_mnnvl_ag_calls: list[object] = []
        in_open = [False]

        class _TimeoutHandleComm:
            def Get_rank(self):
                return 0

            def Get_size(self):
                return 2

            def allgather(self, v):
                if in_open[0]:
                    return [v, (1, 4096, None)]
                create_mnnvl_ag_calls.append(v)
                raise AssertionError(
                    f"PeerBuffers._create_mnnvl must not call comm.allgather after {fail_op} timeout"
                )

        tmo_comm = _TimeoutHandleComm()

        posix_prop = SimpleNamespace(
            requestedHandleTypes=mnnvl_mod.cuda.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR,
            location=SimpleNamespace(),
        )

        class _TimeoutHandleMnnvl(mnnvl_mod.MnnvlMemory):
            @classmethod
            def get_comm(cls, _m):
                return tmo_comm

            @classmethod
            def get_allocation_granularity(cls, _dev):
                return 4096

            @classmethod
            def _address_window_fits(cls, _sz, _cs):
                return True

            def __init__(self, mapping, size):
                in_open[0] = True
                try:
                    self.ptr, self.rank_stride = type(self).open_mnnvl_memory(mapping, size)
                finally:
                    in_open[0] = False

        _TimeoutHandleMnnvl.current_start_address = 0x10000
        _TimeoutHandleMnnvl.current_rank_stride = 0x4000
        _TimeoutHandleMnnvl.current_mem_offset = 0
        _TimeoutHandleMnnvl.current_address_comm_size = 2

        def _checkpoint_timeout(_comm, val, *, operation):
            if operation == "address reservation":
                return [None, None]
            if operation == "handle export":
                assert val["error"] is None, f"unexpected local handle export error: {val}"
            if operation == fail_op:
                raise TimeoutError(f"timed out at {fail_op}")
            if operation == "handle export":
                return [val, {"error": None, "handle": 99, "is_fabric": False, "pid": 1234}]
            raise AssertionError(f"unexpected checkpoint op {operation}")

        prev_dev_id2 = mnnvl_mod.MnnvlMemory.dev_id
        try:
            mnnvl_mod.MnnvlMemory.dev_id = 0
            with (
                mock.patch.object(mnnvl_mod, "TpMnnvlMemory", _TimeoutHandleMnnvl),
                mock.patch.object(mnnvl_mod.MnnvlMemory, "initialize", return_value=None),
                mock.patch.object(
                    mnnvl_mod.MnnvlMemory, "get_allocation_prop", return_value=posix_prop
                ),
                mock.patch.object(
                    mnnvl_mod.cuda,
                    "cuCtxGetDevice",
                    return_value=(mnnvl_mod.cuda.CUresult.CUDA_SUCCESS, 0),
                ),
                mock.patch.object(
                    mnnvl_mod.cuda,
                    "cuMemCreate",
                    return_value=(mnnvl_mod.cuda.CUresult.CUDA_SUCCESS, 0xCAFE),
                ),
                mock.patch.object(
                    mnnvl_mod.cuda,
                    "cuMemExportToShareableHandle",
                    return_value=(mnnvl_mod.cuda.CUresult.CUDA_SUCCESS, 77),
                ),
                mock.patch.object(
                    mnnvl_mod.cuda,
                    "cuMemRelease",
                    return_value=(mnnvl_mod.cuda.CUresult.CUDA_SUCCESS,),
                ),
                mock.patch.object(mnnvl_mod.os, "close", return_value=None),
                mock.patch.object(
                    mnnvl_mod.ctypes,
                    "CDLL",
                    return_value=SimpleNamespace(syscall=lambda *_a: 88),
                ),
                mock.patch.object(
                    mnnvl_mod, "_checkpoint_allgather", side_effect=_checkpoint_timeout
                ),
            ):
                with pytest.raises(
                    mnnvl_mod.MnnvlCollectiveTimeoutError, match=fail_op
                ) as exc_info:
                    PeerBuffers._create_mnnvl(m_mnnvl, 4096)
                assert isinstance(exc_info.value, TimeoutError)
                assert not isinstance(exc_info.value, RuntimeError)
                assert isinstance(exc_info.value.__cause__, TimeoutError)
                assert create_mnnvl_ag_calls == []
        finally:
            mnnvl_mod.MnnvlMemory.dev_id = prev_dev_id2

    # 19b) Non-Exception interrupts (KeyboardInterrupt) skip remaining setup/rollback/phase-2
    #      collectives, quarantine exported buffers locally, and re-raise KeyboardInterrupt
    #      without converting it to RuntimeError.
    import tensorrt_llm._ipc_utils as ipc_mod
    from tensorrt_llm._torch.distributed import communicator as dist_mod

    ret_before_ki = len(pb_mod._RETAINED_OWNERS)
    try:
        # (a) PeerBuffers._create_ipc(): KeyboardInterrupt during cudaIpcOpenMemHandle after
        #     handles were shared must quarantine ipc and skip the open-status vote.
        ki_ipc_votes: list[object] = []

        def _fake_ki_ipc_ag(_dist, val):
            ki_ipc_votes.append(val)
            if len(ki_ipc_votes) == 1:
                return [val, b"\x02" * 64]
            raise AssertionError("open-status vote must not run after KeyboardInterrupt")

        fake_cudart_ki = SimpleNamespace(
            cudaError_t=SimpleNamespace(cudaSuccess=0),
            cudaIpcMemLazyEnablePeerAccess=1,
            cudaGetDevice=lambda: (0, 0),
            cudaMalloc=lambda _sz: (0, 0xA000),
            cudaMemset=lambda *_a: (0,),
            cudaIpcGetMemHandle=lambda _p: (0, b"\x01" * 64),
            cudaIpcOpenMemHandle=lambda *_a: (_ for _ in ()).throw(KeyboardInterrupt("open ki")),
            cudaFree=lambda _p: (0,),
        )
        with (
            mock.patch.object(dist_mod.Distributed, "get", return_value=SimpleNamespace()),
            mock.patch.object(pb_mod, "tp_allgather_host", side_effect=_fake_ki_ipc_ag),
            mock.patch.object(ipc_mod, "cudart", fake_cudart_ki),
            mock.patch.object(ipc_mod, "_ipc_mem_handle_to_bytes", lambda h: h),
            mock.patch.object(ipc_mod, "_ipc_mem_handle_from_bytes", lambda h: h),
            mock.patch.object(ipc_mod, "_raise_if_error", lambda _e: None),
        ):
            with pytest.raises(KeyboardInterrupt, match="open ki"):
                PeerBuffers._create_ipc(m_ok, 4096)
        assert len(ki_ipc_votes) == 1
        assert len(pb_mod._RETAINED_OWNERS) == ret_before_ki + 1

        # (b) PeerBuffers._create_mnnvl(): KeyboardInterrupt during .zero_() after TpMnnvlMemory
        #     allocation must quarantine mem and skip comm.allgather().
        mnnvl_ki_quarantined: list[bool] = []

        class _KiMnnvl:
            @classmethod
            def get_comm(cls, _m):
                return SimpleNamespace(
                    allgather=lambda _v: (_ for _ in ()).throw(
                        AssertionError("comm.allgather must not run after KeyboardInterrupt")
                    )
                )

            def __init__(self, _m, _n):
                self.ptr = 0xB000
                self.rank_stride = 4096

            def as_torch_strided_tensor(self, _dtype):
                return [
                    SimpleNamespace(
                        zero_=lambda: (_ for _ in ()).throw(KeyboardInterrupt("zero ki"))
                    )
                ]

            def quarantine(self):
                mnnvl_ki_quarantined.append(True)

        with mock.patch.object(mnnvl_mod, "TpMnnvlMemory", _KiMnnvl):
            with pytest.raises(KeyboardInterrupt, match="zero ki"):
                PeerBuffers._create_mnnvl(m_ok, 4096)
        assert mnnvl_ki_quarantined == [True]
        assert len(pb_mod._RETAINED_OWNERS) == ret_before_ki + 2

        # (c) PeerOffloadV2Session.create_collective(): KeyboardInterrupt during CuTe DSL JIT
        #     must quarantine both pay_bufs and res_bufs and skip the JIT vote.
        ki_jit_votes: list[object] = []
        fake_pay_pb = PeerBuffers(0x1000, [0x1000, 0x2000], 4096, PeerTransport.MNNVL, object())
        fake_res_pb = PeerBuffers(0x3000, [0x3000, 0x4000], 4096, PeerTransport.MNNVL, object())
        created_pbs = [fake_pay_pb, fake_res_pb]

        def _fake_ki_sess_ag(_dist, val):
            ki_jit_votes.append(val)
            if len(ki_jit_votes) == 1:
                return [val, val]
            raise AssertionError("JIT vote must not run after KeyboardInterrupt")

        with (
            mock.patch.object(dist_mod.Distributed, "get", return_value=SimpleNamespace()),
            mock.patch.object(po_mod, "tp_allgather_host", side_effect=_fake_ki_sess_ag),
            mock.patch.object(po_mod, "_resolve_cuda_device", return_value=torch.device("cpu")),
            mock.patch.object(po_mod, "_device_sm", return_value=100),
            mock.patch.object(po_mod, "prefer_pinned", return_value=False),
            mock.patch.object(torch.cuda, "Event", return_value=object()),
            mock.patch.object(po_mod, "peer_offload_v2_scenario_eligible", return_value=True),
            mock.patch.object(po_mod, "_device_num_sms", return_value=148),
            mock.patch.object(po_mod, "_probe_local_transport", return_value="mnnvl"),
            mock.patch.object(
                po_mod,
                "_alloc_pinned_mapped",
                side_effect=[(torch.zeros(1, dtype=torch.int32), 0x111)] * 2,
            ),
            mock.patch.object(
                PeerBuffers, "create", side_effect=lambda *_a, **_k: created_pbs.pop(0)
            ),
            mock.patch.object(
                PeerOffloadV2Channel,
                "_kernels",
                side_effect=KeyboardInterrupt("jit ki"),
            ),
        ):
            with pytest.raises(KeyboardInterrupt, match="jit ki"):
                PeerOffloadV2Session.create_collective(
                    m_ok,
                    sparse_attention_config=SimpleNamespace(algorithm="csa2"),
                    max_num_tokens=4096,
                    layout=_fake_layout(has_ratio2_full=True),
                    device=torch.device("cpu"),
                )
        assert len(ki_jit_votes) == 1
        assert fake_pay_pb in pb_mod._RETAINED_OWNERS[ret_before_ki:]
        assert fake_res_pb in pb_mod._RETAINED_OWNERS[ret_before_ki:]

        # (d) PeerBuffers.close_many_two_phase(): KeyboardInterrupt during MNNVL release must
        #     quarantine remaining MNNVL buffers and re-raise KeyboardInterrupt (not RuntimeError).
        ki_close_votes: list[object] = []
        q_flags: list[str] = []

        def _fake_ki_close_ag(_dist, val):
            ki_close_votes.append(val)
            if len(ki_close_votes) == 1:
                return [True, True]
            raise AssertionError("all_freed vote must not run after KeyboardInterrupt")

        ka1 = SimpleNamespace(
            close=lambda: (_ for _ in ()).throw(KeyboardInterrupt("mnnvl close ki")),
            quarantine=lambda: q_flags.append("ka1"),
        )
        ka2 = SimpleNamespace(
            close=lambda: (_ for _ in ()).throw(AssertionError("ka2 close must not run")),
            quarantine=lambda: q_flags.append("ka2"),
        )
        mb1 = PeerBuffers(0x5000, [0x5000, 0x6000], 4096, PeerTransport.MNNVL, ka1)
        mb2 = PeerBuffers(0x7000, [0x7000, 0x8000], 4096, PeerTransport.MNNVL, ka2)
        with (
            mock.patch.object(dist_mod.Distributed, "get", return_value=SimpleNamespace()),
            mock.patch.object(pb_mod, "tp_allgather_host", side_effect=_fake_ki_close_ag),
        ):
            with pytest.raises(KeyboardInterrupt, match="mnnvl close ki"):
                PeerBuffers.close_many_two_phase([mb1, mb2], m_ok, collective_safe=True)
        assert len(ki_close_votes) == 1
        assert q_flags == ["ka1", "ka2"]
        assert mb1 in pb_mod._RETAINED_OWNERS[ret_before_ki:]
        assert mb2 in pb_mod._RETAINED_OWNERS[ret_before_ki:]
    finally:
        for retained in pb_mod._RETAINED_OWNERS[ret_before_ki:]:
            if isinstance(retained, ipc_mod.IpcMemory):
                with ipc_mod.IpcMemory._live_lock:
                    ipc_mod.IpcMemory._live.pop(id(retained), None)
        del pb_mod._RETAINED_OWNERS[ret_before_ki:]

    # 20) Startup preflight & sizing hooks (B4) + SM110/generation-role gate (m1) + alignment (m4):
    cfg_ctx = SimpleNamespace(algorithm="csa2", get_kv_cache_offload_config=lambda: None)
    layout_ok = _fake_layout(has_ratio2_full=True)
    monkeypatch.setenv(po_mod.PEER_OFFLOAD_V2_MIN_GAP_ENV, "not_an_int")
    assert (
        po_mod.peer_offload_v2_reserved_bytes(
            m_ok, sparse_attention_config=cfg_ctx, max_num_tokens=4096, layout=layout_ok
        )
        == 0
    )
    monkeypatch.delenv(po_mod.PEER_OFFLOAD_V2_MIN_GAP_ENV, raising=False)

    # PeerOffloadV2Session.create_collective propagates preflight_error collectively to peer rank.
    preflight_votes: list[object] = []
    with (
        mock.patch.object(po_mod, "_probe_local_transport", return_value="ipc"),
        mock.patch.object(
            po_mod, "_alloc_pinned_mapped", return_value=(torch.zeros(1, dtype=torch.int32), 1)
        ),
        mock.patch(
            "tensorrt_llm._torch.distributed.communicator.Distributed.get",
            return_value=SimpleNamespace(
                tp_allgather=lambda v: (
                    preflight_votes.append(v),
                    [
                        v,
                        (
                            False,
                            "preflight:RuntimeError: peer mem_get_info failed",
                            None,
                            0,
                            0,
                            0,
                            0,
                            0,
                            True,
                        ),
                    ],
                )[1]
            ),
        ),
    ):
        with pytest.raises(RuntimeError, match="preflight failed on peer rank.*mem_get_info"):
            PeerOffloadV2Session.create_collective(
                m_ok, sparse_attention_config=cfg_ctx, max_num_tokens=4096, layout=layout_ok
            )
    assert len(preflight_votes) == 1

    # PeerOffloadV2Channel.create() votes and propagates peer ValueError on invalid TIMEOUT_MS.
    monkeypatch.setenv(po_mod.PEER_OFFLOAD_V2_TIMEOUT_MS_ENV, "bad_timeout")
    ch_votes: list[object] = []
    with mock.patch(
        "tensorrt_llm._torch.distributed.communicator.Distributed.get",
        return_value=SimpleNamespace(
            tp_allgather=lambda v: (ch_votes.append(v), [v, (True, None, 4096, "ipc", 30000)])[1]
        ),
    ):
        with pytest.raises(ValueError, match="TRTLLM_CSA2_PEER_OFFLOAD_TIMEOUT_MS"):
            PeerOffloadV2Channel.create(m_ok, "bad_tmo", 4096)
    assert len(ch_votes) == 1 and ch_votes[0][1] is not None
    monkeypatch.delenv(po_mod.PEER_OFFLOAD_V2_TIMEOUT_MS_ENV, raising=False)

    # SM110 excluded, SM100/SM103 included; TRTLLM_DISAGG_ROLE=generation disables auto-enable (m1).
    with mock.patch.object(po_mod, "_device_sm", return_value=110):
        assert not po_mod._sm_supported()
    with (
        mock.patch.object(po_mod, "IS_CUTLASS_DSL_AVAILABLE", True),
        mock.patch.object(po_mod, "_device_sm", return_value=103),
    ):
        assert po_mod._sm_supported()
        monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "generation")
        assert not po_mod.peer_offload_v2_scenario_eligible(
            m_ok, sparse_attention_config=cfg_ctx, max_num_tokens=4096, layout=layout_ok
        )
        monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "context")
        assert po_mod.peer_offload_v2_scenario_eligible(
            m_ok, sparse_attention_config=cfg_ctx, max_num_tokens=4096, layout=layout_ok
        )
        monkeypatch.delenv("TRTLLM_DISAGG_ROLE", raising=False)

    # Raw pointer alignment checks on pack_push_part and copy_if_ok (m4).
    ch_align = object.__new__(PeerOffloadV2Channel)
    ch_align._closed = False
    ch_align._faulted = False
    ch_align._host_fault = None
    ch_align._multipart_open = False
    ch_align.slot_bytes = 4096
    ch_align.device = torch.device("cpu")
    with pytest.raises(ValueError, match="4-byte aligned"):
        ch_align.pack_push_part(
            [(0, 4), (4, 4), (8, 4), (13, 20), (36, 4), (40, 4), (44, 4)],
            0,
            FLAG_SINGLE_PART,
            (
                torch.zeros(4, dtype=torch.uint8),
                torch.zeros(4, dtype=torch.uint8),
                torch.zeros(4, dtype=torch.uint8),
            ),
            (
                torch.zeros(4, dtype=torch.uint8),
                torch.zeros(4, dtype=torch.uint8),
                torch.zeros(4, dtype=torch.uint8),
            ),
            torch.zeros((5, 1), dtype=torch.int32),
            0,
            1,
            0,
        )
    unaligned_dst = torch.zeros(8, dtype=torch.uint8)[1:5]
    aligned_src = torch.zeros(4, dtype=torch.uint8)
    with pytest.raises(ValueError, match="4-byte-aligned destination pointer"):
        ch_align.copy_if_ok(unaligned_dst, aligned_src, fallback_word=0)

    # 21) IPC rollback catches ValueError from _ipc_mem_handle_from_bytes and frees raw cudaMalloc
    #     when adopt_local_buffer raises, always completing all collective votes (M1).
    m1_ag_calls = [0]
    m1_freed: list[int] = []

    def _m1_ag(val):
        m1_ag_calls[0] += 1
        if m1_ag_calls[0] == 1:
            return [b"h0", b"h1"]
        return [val, True]

    with (
        mock.patch(
            "tensorrt_llm._torch.distributed.communicator.Distributed.get",
            return_value=SimpleNamespace(tp_allgather=_m1_ag),
        ),
        mock.patch.object(
            cudart, "cudaGetDevice", return_value=(cudart.cudaError_t.cudaSuccess, 0)
        ),
        mock.patch.object(
            cudart, "cudaMalloc", return_value=(cudart.cudaError_t.cudaSuccess, 0x5500)
        ),
        mock.patch.object(cudart, "cudaMemset", return_value=(cudart.cudaError_t.cudaSuccess,)),
        mock.patch.object(
            cudart, "cudaIpcGetMemHandle", return_value=(cudart.cudaError_t.cudaSuccess, b"h0")
        ),
        mock.patch.object(ipc_utils_mod, "_ipc_mem_handle_to_bytes", return_value=b"h0"),
        mock.patch.object(
            ipc_utils_mod,
            "_ipc_mem_handle_from_bytes",
            side_effect=ValueError("malformed handle bytes"),
        ),
        mock.patch.object(
            cudart,
            "cudaFree",
            side_effect=lambda p: (m1_freed.append(p), (cudart.cudaError_t.cudaSuccess,))[1],
        ),
    ):
        assert PeerBuffers._create_ipc(m_ok, 4096) is None
    assert m1_ag_calls[0] == 4 and m1_freed == [0x5500]

    # adopt_local_buffer failure frees raw_ptr and completes handle vote without leaking.
    m1b_ag_calls = [0]
    m1b_freed: list[int] = []
    with (
        mock.patch(
            "tensorrt_llm._torch.distributed.communicator.Distributed.get",
            return_value=SimpleNamespace(
                tp_allgather=lambda val: (
                    m1b_ag_calls.__setitem__(0, m1b_ag_calls[0] + 1),
                    [val, b"h1"],
                )[1]
            ),
        ),
        mock.patch.object(
            IpcMemory,
            "adopt_local_buffer",
            side_effect=RuntimeError("cudaGetDevice boom during adopt"),
        ),
        mock.patch.object(
            cudart, "cudaMalloc", return_value=(cudart.cudaError_t.cudaSuccess, 0x6600)
        ),
        mock.patch.object(
            cudart,
            "cudaFree",
            side_effect=lambda p: (m1b_freed.append(p), (cudart.cudaError_t.cudaSuccess,))[1],
        ),
    ):
        assert PeerBuffers._create_ipc(m_ok, 4096) is None
    assert m1b_ag_calls[0] == 1 and m1b_freed == [0x6600]

    # 22) Committed-offload pre-transfer errors (weights dtype check + signal_peer_fault error)
    #     must always escalate PeerOffloadTimeoutError without masking the exception (B5).
    bad_sess = SimpleNamespace(
        pay=fake_ch_pay17,
        res=fake_ch_res17,
        is_ready=True,
        own_first=True,
        signal_peer_fault=lambda: (_ for _ in ()).throw(RuntimeError("cuda notify failed")),
    )
    meta_b5 = SimpleNamespace(
        mapping=SimpleNamespace(tp_rank=0, tp_size=2),
        csa2_indexer_offload=plan17,
        _peer_offload_session=bad_sess,
    )
    with pytest.raises(PeerOffloadTimeoutError, match="FP32 index weights"):
        idx17._run_groups_with_peer_offload(
            meta_b5,
            0,
            grps17,
            plan17,
            q17,
            w17.to(torch.float16),
            qs17,
            vis17,
            out17,
        )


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
    meta.csa2_token_requests = torch.zeros(1, dtype=torch.int32)
    meta._peer_offload_session = fake_session
    with mock.patch(
        "tensorrt_llm._torch.attention.backends.sparse.csa2.metadata._indexer_sm_version",
        return_value=103,
    ):
        meta._prepare_indexer_plans(lambda _name, arr: torch.as_tensor(arr))
    adp_counts = meta.get_adp_token_counts()
    assert len(adp_counts) == 3 + _PEER_OFFLOAD_FIELDS
    assert adp_counts[3] == 2 and adp_counts[4] == 1
    # (group_id=0, rows=1024, start_pos=131072, compressed_width=(131072+1024)//2=66048 -> capped 65536)
    assert adp_counts[5:9] == [0, 1024, 131072, 65536]

    # SM103 fused ThrowawayPrefillTopK step (group.fallback_rows is set) stays local so the
    # planner never offloads it to the unfused fallback path or splits past tile_rows.
    meta._num_tokens = 8192
    meta.padded_num_tokens = 8192
    meta.indexer_q_split_threshold = 65536
    meta.csa2_global_max_positions = {0: 131072}
    meta.csa2_request_query_ranges = [(0, 8192)]
    meta.csa2_num_context_requests = 1
    meta.csa2_request_start_positions = [131072]
    meta.kv_cache_manager = SimpleNamespace(
        layout=layout, throwaway_topk=SimpleNamespace(can_run=lambda _w: True)
    )
    meta._prefix_pages_mapped = lambda *_a: True
    with (
        mock.patch(
            "tensorrt_llm._torch.attention.backends.sparse.csa2.metadata._indexer_sm_version",
            return_value=103,
        ),
        mock.patch.object(
            torch.cuda,
            "is_current_stream_capturing",
            return_value=False,
        ),
    ):
        meta._prepare_indexer_plans(lambda _name, arr: torch.as_tensor(arr))
    fused_group = meta.csa2_indexer_groups[0][0]
    assert fused_group.fallback_rows is not None
    assert fused_group.throwaway_prefix_len is not None
    assert meta._peer_offload_block() == [0] * _PEER_OFFLOAD_FIELDS
    assert meta.get_adp_token_counts()[3] == 0
    meta.kv_cache_manager = SimpleNamespace(layout=layout)
    meta.csa2_global_max_positions = {0: 65536}
    meta.indexer_q_split_threshold = 8192

    # Native generation step (0 context requests) advertises healthy zero-piece receiver (flag=2, n=0).
    meta._num_tokens = 1
    meta.padded_num_tokens = 1
    meta.csa2_request_query_ranges = [(0, 1)]
    meta.csa2_num_context_requests = 0
    meta.csa2_request_start_positions = [2048]
    with mock.patch(
        "tensorrt_llm._torch.attention.backends.sparse.csa2.metadata._indexer_sm_version",
        return_value=103,
    ):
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


@pytest.mark.parametrize(
    ("case", "num_ctx", "count", "start_pos", "vis_len"),
    [
        ("dummy_ctx", 1, 1, 0, 0),
        ("dummy_gen", 0, 1, 0, 0),
        ("short_ctx", 1, 4, 16, 8),
    ],
)
def test_short_seq_receiver_does_not_skip_peer_offload(
    case: str, num_ctx: int, count: int, start_pos: int, vis_len: int
) -> None:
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
    called: dict[str, object] = {"offload": False, "groups": None}

    def _fake_offload(_m, _src, groups, _plan, *_rest):
        called["offload"] = True
        called["groups"] = tuple(groups)

    def _fail_prepare_indexer(*_args, **_kwargs):
        raise AssertionError(f"{case}: short/dummy receiver must not invoke prepare_indexer")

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
        # Pre-warm stream_prod's caching allocator pool with distinct blocks per shape before
        # queuing the GPU gate so post-delete churn allocations never trigger a synchronizing
        # cudaMalloc behind the gate.
        _warm = [
            (
                torch.empty((lr, h, 64), dtype=torch.int8, device=dev),
                torch.empty((lr, h), dtype=torch.int32, device=dev),
                torch.empty((lk + lko, 64), dtype=torch.int8, device=dev),
                torch.empty((5, lr + 2), dtype=torch.int32, device=dev),
                torch.empty((lr, topk), dtype=torch.int32, device=dev),
            )
            for _ in range(4)
        ]
        del _warm
        l_qd = torch.randint(-120, 120, (lr, h, 64), dtype=torch.int8, device=dev)
        l_qs = torch.randint(0, 1000, (lr, h), dtype=torch.int32, device=dev)
        l_wt = torch.randn((lr, h), dtype=torch.float32, device=dev)
        l_kd = torch.randint(-120, 120, (lk + lko, 64), dtype=torch.int8, device=dev)
        l_ks = torch.randint(0, 1000, (lk + lko,), dtype=torch.int32, device=dev)
        l_kv = torch.randint(0, 2, (lk + lko,), dtype=torch.bool, device=dev)
        l_bn = torch.arange(5 * (lr + 2), dtype=torch.int32, device=dev).view(5, lr + 2) + 33
        l_sel = torch.randint(0, 500, (lr, topk), dtype=torch.int32, device=dev)
        # Also exercise noncontiguous transposed/strided views so missing _record_stream() on
        # original source tensors before .contiguous() fails reliably under churn (M4).
        l_qd_nc = l_qd.transpose(0, 1).contiguous().transpose(0, 1)
        l_bn_nc = l_bn.t().contiguous().t()
        l_sel_nc = l_sel.t().contiguous().t()
        assert (
            not l_qd_nc.is_contiguous()
            and not l_bn_nc.is_contiguous()
            and not l_sel_nc.is_contiguous()
        )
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
            (l_qd_nc, l_qs, l_wt),
            (l_kd[lko : lko + lk], l_ks[lko : lko + lk], l_kv[lko : lko + lk]),
            l_bn_nc,
            2,
            lr,
            lko,
        )
        res_r.push_results_and_ack(l_sel_nc, ack_channel=pay_r)
    # Drop all source tensors before stream_alt runs and churn same-sized buffers on stream_prod.
    del l_qd, l_qd_nc, l_qs, l_wt, l_kd, l_ks, l_kv, l_bn, l_bn_nc, l_sel, l_sel_nc
    with torch.cuda.stream(stream_prod):
        for _ in range(4):
            _ = torch.full((h, lr, 64), -1, dtype=torch.int8, device=dev)
            _ = torch.full((lr, h, 64), -1, dtype=torch.int8, device=dev)
            _ = torch.full((lr, h), -1, dtype=torch.int32, device=dev)
            _ = torch.full((lk + lko, 64), -1, dtype=torch.int8, device=dev)
            _ = torch.full((lr + 2, 5), -1, dtype=torch.int32, device=dev)
            _ = torch.full((5, lr + 2), -1, dtype=torch.int32, device=dev)
            _ = torch.full((topk, lr), -1, dtype=torch.int32, device=dev)
            _ = torch.full((lr, topk), -1, dtype=torch.int32, device=dev)
    # Order allocator churn strictly before gate release so missing record_stream() reliably fails.
    stream_rel.wait_stream(stream_prod)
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

    # 1. Two back-to-back queued waits before first timeout must latch fault cleanly WITHOUT
    #    mutating the exported slot (avoiding write-write races with an already-admitted producer
    #    CTA) while fault-gated copy_if_ok() into private storage returns strictly 0 / -1.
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
    priv_p1 = torch.full((256,), 7, dtype=torch.uint8, device=dev)
    priv_r1 = torch.full((4, 8), 7, dtype=torch.int32, device=dev)
    priv_r2 = torch.full((4, 8), 7, dtype=torch.int32, device=dev)
    pay_r.copy_if_ok(priv_p1, pay_v1, fallback_word=0)
    res_r.copy_if_ok(priv_r1, res_v1, fallback_word=-1)
    res_r.copy_if_ok(priv_r2, res_v2, fallback_word=-1)
    with torch.cuda.stream(release_stream):
        gate_s.push_results_and_ack(gate_release_src)
    torch.cuda.synchronize()
    assert time.monotonic() - t0 < 5.0
    assert not gate_r.faulted
    # Exported slots stay untouched (no write-write race with in-flight peer stores), while
    # private fault-gated copies yield strictly 0 / -1.
    assert torch.all(pay_v1 == 0x5A) and torch.all(pay_v2 == 0x5A)
    assert torch.all(priv_p1 == 0)
    assert torch.all(priv_r1 == -1) and torch.all(priv_r2 == -1)
    with pytest.raises(PeerOffloadTimeoutError):
        pay_r.check_fault(sync=True)
    with pytest.raises(PeerOffloadTimeoutError):
        res_r.check_fault(sync=True)

    # 2. Late-peer-write isolation (B6):
    #    (a) Peer CL1+132 fault flag prevents late push from overwriting receiver's slot.
    pay_s_late.push_results_and_ack(torch.full((4, 8), 99, dtype=torch.int32, device=dev))
    torch.cuda.synchronize()
    assert pay_s_late.faulted and torch.all(pay_v1 == 0x5A)
    #    (b) Concurrent in-flight writer overlapping receiver timeout: even when a separate stream
    #        continuously overwrites the exported slot while wait_results times out, copy_if_ok
    #        never observes the concurrent writes and returns strictly -1.
    _, rb_race, _, res_r_race = _emulated_pair(4096, "trace", timeout_ms=40)
    race_stream = torch.cuda.Stream(device=dev)
    race_slot = rb_race[res_r_race.slot_bytes : res_r_race.slot_bytes + 128]
    race_slot.fill_(0x33)
    race_v = res_r_race.wait_results(4, 8, dev)
    race_priv = torch.full((4, 8), 123, dtype=torch.int32, device=dev)
    res_r_race.copy_if_ok(race_priv, race_v, fallback_word=-1)
    with torch.cuda.stream(race_stream):
        for v in (0x11, 0x22, 0x44, 0x66):
            race_slot.fill_(v)
    torch.cuda.synchronize()
    assert res_r_race.faulted and torch.all(race_priv == -1)
    #    (c) Even if garbage overwrites the exported slot directly, copy_if_ok never reads it,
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
    #    (d) Exercise CSA2Indexer._score_offload_parts() after payload timeout under BOTH:
    #        (i) device-only faulted state (before host observes fault): _score_prefill_rows()
    #            receives strictly zeroed private bounds AND strictly False private k_valid;
    #        (ii) host-observed faulted state: _score_offload_parts() short-circuits with -1
    #             without invoking _score_prefill_rows().
    from tensorrt_llm._torch.attention.backends.sparse.csa2.params import CSA2Params

    idx_h, idx_r, idx_k = 4, 4, 8
    idx_layout = CSA2Layout(
        compress_ratios=(2,),
        kv_source_layer_ids=(0,),
        index_source_layer_ids=(0,),
        index_topk=8,
        index_heads=idx_h,
        index_head_dim=64,
    )
    idx_opts = CSA2Params(
        layout=idx_layout, skip_indexer_for_short_seqs=False, enable_heuristic_topk=False
    )
    idx_obj = CSA2Indexer(idx_layout, layer_idx=0, heads=idx_h, head_dim=64, options=idx_opts)
    idx_part = CSA2OffloadPart(0, 0, idx_r, 0, idx_k, idx_k, False, False)
    idx_plan = CSA2PeerOffload(
        sender=0, receiver=1, parts=(idx_part,), gap_us=1000.0, shipped_us=500.0, use_v2=True
    )
    idx_sz = idx_obj._offload_part_bytes(idx_part, idx_h)
    _, _, _, pay_r_idx = _emulated_pair(max(4096, idx_sz), "tpay_idx", timeout_ms=40)
    idx_recv = pay_r_idx.wait_payload(idx_sz, dev)
    torch.cuda.synchronize()
    assert pay_r_idx.faulted
    segs_idx = idx_obj._offload_segments(idx_r, idx_k, idx_h)
    bnd_off, bnd_len = segs_idx[3]
    kv_off, kv_len = segs_idx[6]
    idx_recv[bnd_off : bnd_off + bnd_len].view(torch.int32).fill_(999)
    idx_recv[kv_off : kv_off + kv_len].fill_(1)
    captured_bounds: list[torch.Tensor] = []
    captured_kv: list[torch.Tensor] = []

    def _capture_score_prefill_rows(*args):
        captured_kv.append(args[5].clone())
        captured_bounds.append(args[6].clone())

    idx_obj._score_prefill_rows = _capture_score_prefill_rows  # type: ignore[method-assign]
    # (i) Simulate queued kernels before host sees _host_fault: device recv_state[1]==1 still
    #     isolates both bounds (all 0) and k_valid (all False).
    pay_r_idx._faulted = False
    if pay_r_idx._host_fault is not None:
        pay_r_idx._host_fault[0] = 0
    idx_obj._score_offload_parts(idx_recv, idx_plan, [idx_sz], idx_h, pay_r_idx)
    torch.cuda.synchronize()
    assert len(captured_bounds) == 1 and len(captured_kv) == 1
    assert captured_bounds[0].shape == (5, idx_r) and torch.all(captured_bounds[0] == 0)
    assert captured_kv[0].shape == (idx_k,) and not bool(captured_kv[0].any())
    # (ii) Once host observes faulted==True, _score_offload_parts short-circuits with -1.
    captured_bounds.clear()
    pay_r_idx._faulted = True
    sels_short = idx_obj._score_offload_parts(idx_recv, idx_plan, [idx_sz], idx_h, pay_r_idx)
    torch.cuda.synchronize()
    assert captured_bounds == [] and torch.all(sels_short == -1)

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

    # 5. Peer fault signaling immediately unblocks an active WaitKernel well before timeout_ms
    #    EVEN WHEN called on the SAME default stream that is blocked in WaitKernel (M3).
    _, _, sig_s, sig_r = _emulated_pair(4096, "tsig", timeout_ms=5000)
    t_sig0 = time.monotonic()
    sig_got = sig_r.wait_results(4, 4, dev)
    sig_priv = torch.full((4, 4), 7, dtype=torch.int32, device=dev)
    sig_r.copy_if_ok(sig_priv, sig_got, fallback_word=-1)
    # Invoke signal_peer_fault on the SAME current stream: dedicated _fault_stream bypasses the
    # blocked WaitKernel and wakes it well before the 5000 ms timeout.
    sig_s.signal_peer_fault()
    torch.cuda.synchronize()
    assert time.monotonic() - t_sig0 < 2.0, "signal_peer_fault must wake peer WaitKernel promptly"
    assert sig_r.faulted and torch.all(sig_priv == -1)
