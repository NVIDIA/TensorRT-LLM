# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for model-owned hybrid managers and shared recurrent state."""

import math
from dataclasses import replace
from types import FunctionType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tensorrt_llm._torch.attention.backends.sparse.glm_kpool.cache_manager import (
    Glm5NextCacheManager,
)
from tensorrt_llm._torch.modules.fla.cache_manager import (
    GDNCachedReplayState,
    GDNFlashInferRingReplayState,
    GDNIntermediateState,
    GDNLayerCache,
    GDNMtpReplayState,
    GDNReplayManagerMixin,
    GDNReplayState,
    GDNVerifyMode,
    Qwen35HybridCacheManager,
    gdn_mtp_replay_layer_unsupported_reason,
    uses_gdn_mtp_replay,
)
from tensorrt_llm._torch.modules.fla.gdn_metadata import GDNMambaMetadata
from tensorrt_llm._torch.modules.fla.inforward_snapshot import (
    InforwardSnapshotEntry,
    InforwardSnapshotHost,
    InforwardSnapshots,
)
from tensorrt_llm._torch.modules.fla.replay_region import GDNReplayRegion
from tensorrt_llm._torch.modules.fla.replay_region import replay_slot_count as gdn_replay_slot_count
from tensorrt_llm._torch.modules.kimi_kda.cache_manager import (
    KDAIntermediateLayerCache,
    KDAIntermediateState,
    KDAReplayHost,
    KDAReplayLayerCache,
    KDAReplayState,
    KDAVerifyMode,
    KimiK3HybridCacheManager,
    create_kda_replay_state,
    get_kda_replay_num_spec,
)
from tensorrt_llm._torch.modules.kimi_kda.replay_region import REPLAY_STATE_REGION, KDAReplayRegion
from tensorrt_llm._torch.modules.mamba.cache_manager import (
    Mamba2LayerCache,
    Mamba2State,
    Mamba2VerifyMode,
    NemotronHybridCacheManager,
    ReplayHistory,
    uses_mamba_ssm_stochastic_rounding,
)
from tensorrt_llm._torch.modules.mamba.replay_metadata import ReplayMamba2Metadata
from tensorrt_llm._torch.modules.mamba.replay_region import Mamba2ReplayRegion
from tensorrt_llm._torch.modules.mamba.replay_region import (
    replay_slot_count as mamba2_replay_slot_count,
)
from tensorrt_llm._torch.modules.qwen4_exp.cache_manager import (
    PLE_CONV_STATE,
    PLE_NGRAM_CONTEXT,
    Qwen4ExpHybridCacheManager,
    Qwen4ExpPLECacheParams,
)
from tensorrt_llm._torch.pyexecutor.device_copy import CopySite, DeviceCopyBuffer
from tensorrt_llm._torch.pyexecutor.kv_cache.fp4_mla_layout_hooks import Fp4MlaLayoutHooks
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2, Role
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager import MambaHybridCacheManagerV2
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager.common import (
    MambaAcceptanceBatch,
    MambaHybridCacheManager,
    MambaLayerCache,
    MambaRole,
    MambaStateLayout,
)
from tensorrt_llm.llmapi.llm_args import KvCacheConfig, MambaStateConfig, MTPDecodingConfig
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.runtime.kv_cache_manager_v2 import (
    AttentionLayerConfig,
    BufferConfig,
    DataRole,
    GpuCacheTierConfig,
    HostCacheTierConfig,
    KVCacheManagerConfig,
    LayerId,
)


@pytest.mark.parametrize(
    "manager_cls",
    [
        NemotronHybridCacheManager,
        Qwen35HybridCacheManager,
        Qwen4ExpHybridCacheManager,
        KimiK3HybridCacheManager,
        Glm5NextCacheManager,
    ],
)
def test_model_managers_inherit_the_common_lifecycle(manager_cls):
    # Family replay mixins, the in-forward snapshot host, and the FP4 MLA hooks
    # compose beside MambaHybridCacheManagerV2 without changing its base lifecycle.
    mixins = (
        InforwardSnapshotHost,
        Fp4MlaLayoutHooks,
        GDNReplayManagerMixin,
        KDAReplayHost,
    )
    bases = tuple(base for base in manager_cls.__bases__ if base not in mixins)
    assert bases == (MambaHybridCacheManagerV2,)
    for method in (
        "try_commit_blocks",
        "_setup_state_pool",
    ):
        assert getattr(manager_cls, method) is getattr(MambaHybridCacheManagerV2, method)


@pytest.mark.parametrize(
    "manager_cls",
    [
        MambaHybridCacheManagerV2,
        NemotronHybridCacheManager,
        Qwen35HybridCacheManager,
        Qwen4ExpHybridCacheManager,
        KimiK3HybridCacheManager,
        Glm5NextCacheManager,
    ],
)
def test_v2_managers_do_not_expose_legacy_accessors(manager_cls):
    for name in (
        "get_intermediate_ssm_states",
        "get_intermediate_conv_states",
        "get_mamba_ssm_cache_dtype",
        "use_replay_state_update",
        "_init_speculative_state",
        "_validate_model_layout",
    ):
        assert not hasattr(manager_cls, name)


@pytest.mark.post_merge
def test_legacy_managers_keep_compatibility_accessors():
    from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager import (
        CppMambaHybridCacheManager,
        MambaCacheManager,
        MixedMambaHybridCacheManager,
        PythonMambaCacheManager,
    )

    for manager_cls in (
        PythonMambaCacheManager,
        MambaCacheManager,
        MixedMambaHybridCacheManager,
        CppMambaHybridCacheManager,
    ):
        for name in (
            "get_intermediate_ssm_states",
            "get_intermediate_conv_states",
            "get_mamba_ssm_cache_dtype",
            "use_replay_state_update",
        ):
            assert hasattr(manager_cls, name)


@pytest.mark.parametrize(
    "cls",
    [
        MambaHybridCacheManager,
        MambaHybridCacheManagerV2,
        NemotronHybridCacheManager,
        Qwen35HybridCacheManager,
        Qwen4ExpHybridCacheManager,
        KimiK3HybridCacheManager,
        Glm5NextCacheManager,
        Mamba2State,
        ReplayHistory,
        GDNReplayState,
        GDNCachedReplayState,
        GDNFlashInferRingReplayState,
        GDNMtpReplayState,
    ],
)
def test_inherited_method_overrides_are_annotated(cls):
    for name, attribute in vars(cls).items():
        if isinstance(attribute, (classmethod, staticmethod)):
            function = attribute.__func__
        elif isinstance(attribute, property):
            function = attribute.fget
        else:
            function = attribute
        if not isinstance(function, FunctionType):
            continue
        # A standalone concrete class does not implement a project override
        # contract merely because object defines __init__.
        inherited = any(name in vars(parent) for parent in cls.__mro__[1:] if parent is not object)
        assert getattr(function, "__override__", False) == inherited, f"{cls.__name__}.{name}"


def _layout(layers=(0, 1), slot_capacity=5):
    return MambaStateLayout(
        layer_mask=(True, True),
        pp_layers=layers,
        mamba_pp_layers=layers,
        mapping=Mapping(world_size=1, rank=0, tp_size=1, pp_size=1),
        conv_state_shape=(24, 3),
        ssm_state_shape=(2, 4, 4),
        conv_state_dtype=torch.float32,
        ssm_state_dtype=torch.float32,
        n_groups_per_rank=2,
        max_batch_size=3,
        state_index_capacity=4,
        slot_capacity=slot_capacity,
        spec_config=SimpleNamespace(tokens_per_gen_step=3),
        conv_section_dims=(8, 8, 8),
        conv_state_layout="q_k_v",
    )


# What a replay state offers its family's replay provider to declare, bind and reset its buffers.
_REPLAY_STATE_API = (
    "replay_shares_state_slot",
    "replay_layout",
    "bind_replay_pool",
    "reset_replay_slots",
)


def _state_views(layers=2, slots=5):
    states = torch.zeros(layers, slots, 2, 4, 4)
    return SimpleNamespace(
        all_ssm_states=list(states.unbind()),
        all_conv_states=[torch.zeros(slots, 24, 3) for _ in range(layers)],
        ssm_state_shape=[2, 4, 4],
    )


def _shutdown_manager(manager, monkeypatch):
    """Exercise real shutdown while replacing only the native pool teardown."""
    manager._recurrent_buffers = {"buffer": object()}
    manager._branch_snapshot_points = {"request": object()}
    if isinstance(manager, Qwen4ExpHybridCacheManager):
        manager._ple_conv_states = {42: object()}
        manager._ple_ngram_contexts = {42: object()}
        manager._ple_speculative_records = {42: object()}
        manager._qsa_speculative_records = {42: object()}

    def check_before_pool_shutdown():
        assert manager.intermediate_state_indices is None
        assert manager.intermediate_ssm_states is None
        assert manager.intermediate_conv_states is None
        assert not manager._recurrent_buffers
        assert not manager._branch_snapshot_points
        assert not manager.all_ssm_states and not manager.all_conv_states
        if isinstance(manager, Qwen4ExpHybridCacheManager):
            assert not manager._ple_conv_states and not manager._ple_ngram_contexts
            assert not manager._ple_speculative_records
            assert not manager._qsa_speculative_records
        if isinstance(manager, InforwardSnapshotHost):
            assert manager.inforward_snapshot_rows == 0
            assert manager.inforward_snapshot_plan == {}

    pool_shutdown = Mock(side_effect=check_before_pool_shutdown)
    monkeypatch.setattr(KVCacheManagerV2, "shutdown", pool_shutdown)
    manager.shutdown()
    pool_shutdown.assert_called_once_with()


def _prepare_model_layout(manager):
    """Supply constructor-resolved inputs when testing the pre-pool hook alone."""
    manager._mamba_ssm_stochastic_rounding = False
    manager._state_layout = replace(_layout(), spec_config=manager.spec_config)
    manager.local_num_mamba_layers = 2
    manager._global_n_groups = 2
    if isinstance(manager, Qwen4ExpHybridCacheManager):
        manager._ple_params = None
        manager._is_ple_draft = False
        manager._pretrained_config = None
        manager._mamba_layer_mask = [True, True]
        manager.conv_state_dtype = torch.float32


def test_qwen_managers_share_gdn_algorithm_not_model_inheritance(monkeypatch):
    def replay_state(cls) -> GDNCachedReplayState:
        manager = object.__new__(cls)
        manager._requested_replay = True
        manager.spec_config = SimpleNamespace(tokens_per_gen_step=3)
        _prepare_model_layout(manager)
        state = manager._initialize_spec_state()
        assert type(state) is GDNCachedReplayState
        return state

    monkeypatch.delenv("TRTLLM_QWEN4_EXP_GDN_COMMIT_TUNE", raising=False)
    qwen35 = replay_state(Qwen35HybridCacheManager)
    qwen4 = replay_state(Qwen4ExpHybridCacheManager)
    assert qwen35 is not qwen4
    assert not qwen35.tune_small_batch_commit
    assert qwen4.tune_small_batch_commit

    monkeypatch.setenv("TRTLLM_QWEN4_EXP_GDN_COMMIT_TUNE", "0")
    assert not replay_state(Qwen4ExpHybridCacheManager).tune_small_batch_commit


@pytest.mark.parametrize(
    "manager_cls",
    [
        NemotronHybridCacheManager,
        Qwen35HybridCacheManager,
        Qwen4ExpHybridCacheManager,
        KimiK3HybridCacheManager,
        Glm5NextCacheManager,
    ],
)
def test_model_initialization_validates_selected_replay(manager_cls):
    manager = object.__new__(manager_cls)
    manager.spec_config = SimpleNamespace(tokens_per_gen_step=3)
    manager._requested_replay = True
    manager._requested_num_spec = 2
    manager._requested_draft_records = False
    manager._kda_replay = None
    _prepare_model_layout(manager)
    manager._state_layout = replace(
        manager._state_layout, n_groups_per_rank=0, conv_state_layout="x_b_c"
    )
    with pytest.raises(ValueError, match="requires"):
        manager._initialize_spec_state()


@pytest.mark.parametrize(
    "requested_num_spec, selected_num_spec, decoding_type",
    [
        (2, None, "MTP"),
        (None, 2, "MTP"),
        (None, 2, "NGram"),
        (None, None, "MTP"),
        (None, None, None),
    ],
)
@pytest.mark.parametrize("manager_cls", [KimiK3HybridCacheManager, Glm5NextCacheManager])
def test_k3_initializes_only_the_selected_state(
    monkeypatch, requested_num_spec, selected_num_spec, decoding_type, manager_cls
):
    manager = object.__new__(manager_cls)
    manager._requested_num_spec = requested_num_spec
    manager._requested_draft_records = False
    manager._kda_replay = None
    manager.spec_config = (
        SimpleNamespace(decoding_type=decoding_type, tokens_per_gen_step=3)
        if decoding_type is not None
        else None
    )
    _prepare_model_layout(manager)
    intermediate_factory = Mock(wraps=KDAIntermediateState)
    replay_factory = Mock(wraps=KDAReplayState)
    selector = Mock(return_value=selected_num_spec)
    monkeypatch.setitem(
        manager_cls._initialize_spec_state.__globals__,
        "KDAIntermediateState",
        intermediate_factory,
    )
    # Both managers build the fused-verify state through create_kda_replay_state.
    monkeypatch.setitem(create_kda_replay_state.__globals__, "KDAReplayState", replay_factory)
    monkeypatch.setitem(
        manager_cls._initialize_spec_state.__globals__,
        "get_kda_replay_num_spec",
        selector,
    )

    manager._speculative_state = manager._initialize_spec_state()
    num_spec = requested_num_spec if requested_num_spec is not None else selected_num_spec
    if num_spec is not None:
        intermediate_factory.assert_not_called()
        replay_factory.assert_called_once_with(
            num_spec, stochastic_rounding=False, draft_records=False, replay_shares_state_slot=False
        )
        assert manager._speculative_state is manager._kda_replay
        state = manager._kda_replay
    else:
        replay_factory.assert_not_called()
        intermediate_factory.assert_called_once_with()
        assert manager._kda_replay is None
        state = manager._speculative_state
    if requested_num_spec is None:
        selector.assert_called_once_with(
            manager.spec_config,
            manager_supports_replay=True,
            head_k_dim=4,
            head_dim=4,
            conv_kernel=4,
        )
    else:
        selector.assert_not_called()

    manager._kda_replay_region = Mock(spec=KDAReplayRegion) if num_spec is not None else None
    manager._get_state_buffer = Mock()
    manager.layer_offsets = {0: 0, 1: 1}
    manager.get_region_group_ids = Mock(return_value=(2,))
    manager._host_state_indices = torch.zeros(4, dtype=torch.int32)
    manager._state_indices_buffer = SimpleNamespace(tensor=torch.zeros(4, dtype=torch.int32))
    manager._state_layout = object()
    manager.all_ssm_states, manager.all_conv_states = [], []
    bind = Mock()
    monkeypatch.setattr(state, "bind", bind)
    manager._setup_model_state()
    if num_spec is not None:
        manager._kda_replay_region.bind.assert_called_once_with(
            manager._get_state_buffer, manager.layer_offsets, (2,), 4, torch.device("cpu")
        )
    bind.assert_called_once_with(
        manager._state_layout, manager.all_ssm_states, manager.all_conv_states
    )

    shutdown = Mock(wraps=state.shutdown)
    monkeypatch.setattr(state, "shutdown", shutdown)
    _shutdown_manager(manager, monkeypatch)
    shutdown.assert_called_once_with()
    _shutdown_manager(manager, monkeypatch)
    assert shutdown.call_count == 2
    if num_spec is not None:
        assert manager._speculative_state is manager._kda_replay


def test_glm5_next_hands_the_models_draft_records_to_kda_replay(monkeypatch):
    manager = object.__new__(Glm5NextCacheManager)
    manager._requested_num_spec = 2
    manager._requested_draft_records = True
    manager._kda_replay = None
    manager.spec_config = SimpleNamespace(decoding_type="MTP", tokens_per_gen_step=3)
    _prepare_model_layout(manager)
    replay_factory = Mock(wraps=KDAReplayState)
    # The manager builds the fused-verify state through create_kda_replay_state.
    monkeypatch.setitem(create_kda_replay_state.__globals__, "KDAReplayState", replay_factory)

    state = manager._initialize_spec_state()

    replay_factory.assert_called_once_with(
        2, stochastic_rounding=False, draft_records=True, replay_shares_state_slot=True
    )
    assert state is manager._kda_replay
    assert state.draft_records
    assert state.replay_shares_state_slot


def test_base_manager_without_model_state(monkeypatch):
    manager = object.__new__(MambaHybridCacheManagerV2)
    manager.spec_config = None
    manager._speculative_state = manager._initialize_spec_state()
    assert manager._speculative_state is None
    manager._setup_model_state()
    manager._reset_context_mamba_slots(num_contexts=1)
    _shutdown_manager(manager, monkeypatch)
    assert manager.intermediate_state_indices is None
    assert manager.intermediate_ssm_states is None
    assert manager.intermediate_conv_states is None
    assert not hasattr(manager, "get_replay_state_update_metadata")


@pytest.mark.parametrize(
    "manager_cls",
    [
        MambaHybridCacheManager,
        MambaHybridCacheManagerV2,
        Qwen35HybridCacheManager,
        Qwen4ExpHybridCacheManager,
        KimiK3HybridCacheManager,
        Glm5NextCacheManager,
    ],
)
def test_seed_accessor_is_not_a_common_manager_capability(manager_cls):
    assert not hasattr(manager_cls, "get_mamba_ssm_rand_seed")


def test_mamba2_seed_lifecycle_without_speculative_decoding(monkeypatch):
    manager = object.__new__(NemotronHybridCacheManager)
    manager.spec_config = None
    manager._requested_replay = False
    manager._mamba_ssm_stochastic_rounding = True
    manager._state_layout = replace(_layout(), spec_config=None)
    views = _state_views()
    manager.all_ssm_states = views.all_ssm_states
    manager.all_conv_states = views.all_conv_states
    manager._speculative_state = manager._initialize_spec_state()
    manager._setup_model_state()
    seeds = manager.get_mamba_ssm_rand_seed()
    before = seeds.clone()
    manager._state_indices_buffer = DeviceCopyBuffer(
        torch.tensor([1], dtype=torch.int32), site=CopySite.RECURRENT_STATE_INDICES
    )
    manager._host_state_indices = manager.cuda_state_indices.clone()
    manager._reset_context_mamba_slots(num_contexts=1)
    assert manager.get_mamba_ssm_rand_seed() is seeds
    assert seeds[1] != before[1]
    torch.testing.assert_close(seeds[[0, 2, 3, 4]], before[[0, 2, 3, 4]])
    assert manager.intermediate_ssm_states is None
    _shutdown_manager(manager, monkeypatch)
    assert manager.get_mamba_ssm_rand_seed() is None


@pytest.mark.parametrize(
    "state",
    [GDNIntermediateState(), ReplayHistory(3), GDNCachedReplayState(3), KDAReplayState(2)],
)
def test_common_manager_consumes_model_state_contract(state, monkeypatch):
    manager = object.__new__(MambaHybridCacheManagerV2)
    manager.spec_config = SimpleNamespace(tokens_per_gen_step=3)
    manager._speculative_state = state
    manager._state_layout = _layout()
    views = _state_views()
    manager.all_ssm_states = views.all_ssm_states
    manager.all_conv_states = views.all_conv_states
    manager.mamba_layer_offsets = {42: 0}
    manager._setup_model_state()
    assert manager.intermediate_state_indices is state.intermediate_indices
    assert manager.intermediate_ssm_states is state.intermediate_ssm
    assert manager.intermediate_conv_states is state.intermediate_conv
    payload = manager.mamba_layer_cache(42)
    assert payload.conv is manager.all_conv_states[0]
    assert payload.temporal is manager.all_ssm_states[0]
    if isinstance(state, KDAReplayState):
        assert isinstance(payload, KDAReplayLayerCache)
        assert payload.kda_k_cache is not None
        assert payload.kda_g_cache is not None
    elif isinstance(state, (ReplayHistory, GDNReplayState)):
        assert isinstance(payload, (GDNLayerCache, Mamba2LayerCache))
        assert payload.old_x is not None
    else:
        assert isinstance(payload, GDNLayerCache)
        assert payload.intermediate_ssm is not None
    assert not hasattr(manager, "get_replay_state_update_metadata")
    _shutdown_manager(manager, monkeypatch)
    assert manager.intermediate_state_indices is None
    assert manager.intermediate_ssm_states is None
    assert manager.intermediate_conv_states is None


def test_base_manager_requires_model_for_speculative_decoding():
    manager = object.__new__(MambaHybridCacheManagerV2)
    manager.spec_config = SimpleNamespace(tokens_per_gen_step=3)
    with pytest.raises(NotImplementedError, match="model-specific"):
        manager._initialize_spec_state()
    manager._speculative_state = None
    manager.local_num_mamba_layers = 1
    manager._generation_state_indices = torch.empty(0, dtype=torch.int32)
    manager._dummy_request_mask_buffer = DeviceCopyBuffer(
        torch.empty(0, dtype=torch.bool), site=CopySite.RECURRENT_DUMMY_MASK
    )
    with pytest.raises(NotImplementedError, match="model manager"):
        manager.update_mamba_states(
            SimpleNamespace(num_seqs=0, num_contexts=0),
            torch.empty(0, dtype=torch.int32),
            state_indices=torch.empty(0, dtype=torch.int32),
        )


@pytest.mark.parametrize(
    "manager_cls",
    [NemotronHybridCacheManager, Qwen35HybridCacheManager, Qwen4ExpHybridCacheManager],
)
@pytest.mark.parametrize("mode", ["plain", "intermediate", "replay"])
def test_model_owns_speculative_state_lifecycle(monkeypatch, manager_cls, mode):
    manager = object.__new__(manager_cls)
    manager.spec_config = SimpleNamespace(tokens_per_gen_step=3) if mode != "plain" else None
    manager._requested_replay = mode == "replay"
    _prepare_model_layout(manager)
    manager._speculative_state = manager._initialize_spec_state()
    state = manager._speculative_state
    assert isinstance(state, (Mamba2State, GDNIntermediateState)) == (mode != "replay")
    assert isinstance(state, (ReplayHistory, GDNReplayState)) == (mode == "replay")

    manager._state_layout = object()
    manager.local_num_mamba_layers = 0
    if manager_cls is Qwen4ExpHybridCacheManager:
        manager._ple_conv_states = {}
        manager._ple_ngram_contexts = {}
    if issubclass(manager_cls, InforwardSnapshotHost):
        manager._inforward_snapshots = InforwardSnapshots()
    manager.mamba_layer_offsets = {42: 0}
    conv, ssm, payload = object(), object(), object()
    manager.all_conv_states, manager.all_ssm_states = [conv], [ssm]
    bind, reset, update, layer_cache = Mock(), Mock(), Mock(), Mock(return_value=payload)
    monkeypatch.setattr(state, "bind", bind)
    monkeypatch.setattr(state, "reset_slots", reset)
    monkeypatch.setattr(state, "update", update)
    monkeypatch.setattr(state, "make_layer_cache", layer_cache)
    manager._setup_model_state()
    bind.assert_called_once_with(
        manager._state_layout, manager.all_ssm_states, manager.all_conv_states
    )
    cache = manager.mamba_layer_cache(42)
    if mode == "plain":
        assert cache.conv is conv and cache.temporal is ssm
        layer_cache.assert_not_called()
    else:
        assert cache is payload
        layer_cache.assert_called_once_with(0, conv, ssm)

    if mode != "replay":
        state.intermediate_ssm = [ssm] if mode == "intermediate" else None
    state.intermediate_conv = [conv] if mode != "plain" else None
    assert manager.intermediate_ssm_states == ([ssm] if mode == "intermediate" else None)
    assert manager.intermediate_conv_states == ([conv] if mode != "plain" else None)
    manager.local_num_mamba_layers = 1
    manager._state_indices_buffer = DeviceCopyBuffer(
        torch.tensor([4, 2, 3], dtype=torch.int32), site=CopySite.RECURRENT_STATE_INDICES
    )
    manager._host_state_indices = manager.cuda_state_indices.clone()
    manager._generation_state_indices = torch.arange(2, dtype=torch.int32)
    manager._dummy_request_mask_buffer = DeviceCopyBuffer(
        torch.tensor([False, False, True]), site=CopySite.RECURRENT_DUMMY_MASK
    )
    manager._reset_context_mamba_slots(num_contexts=1)
    reset.assert_called_once()
    slots, host_slots = reset.call_args.args
    torch.testing.assert_close(slots, torch.tensor([4], dtype=torch.int64))
    assert host_slots == [4]
    manager._reset_context_mamba_slots(num_contexts=0)
    reset.assert_called_once()

    metadata = SimpleNamespace(num_seqs=3, num_contexts=1)
    manager.update_mamba_states(
        metadata,
        torch.tensor([1, 3, 2], dtype=torch.int32),
        state_indices=manager.cuda_state_indices,
    )
    update.assert_called_once()
    batch = update.call_args.args[0]
    assert batch.attention_metadata is metadata
    assert (batch.num_contexts, batch.num_generations) == (1, 2)
    assert batch.num_accepted_tokens.tolist() == [3, 2]
    assert batch.accepted_positions.tolist() == [2, 1]
    assert batch.source_state_indices.tolist() == [0, 1]
    assert batch.destination_state_indices.tolist() == [2, 3]
    assert batch.is_dummy_request.tolist() == [False, True]

    shutdown = Mock(wraps=state.shutdown)
    monkeypatch.setattr(state, "shutdown", shutdown)
    _shutdown_manager(manager, monkeypatch)
    shutdown.assert_called_once_with()
    assert manager.intermediate_ssm_states is None and state.intermediate_conv is None
    if mode == "replay":
        assert state.intermediate_ssm is None


@pytest.mark.parametrize(
    "state, shares_state_slot, shared_row",
    [
        (ReplayHistory(3), False, "mamba2_replay_meta"),
        (GDNCachedReplayState(3), False, "gdn_replay_meta"),
        (GDNFlashInferRingReplayState(3), True, "gdn_replay_meta"),
    ],
    ids=["mamba2", "gdn_triton", "gdn_ring"],
)
def test_replay_states_declare_their_buffers_to_the_manager(state, shares_state_slot, shared_row):
    """A replay state tells its family's replay provider its buffers per layer and whether its kernels address them
    by the recurrent-state slot; the provider declares them as the replay-state region or as buffers of the recurrent
    layer's config."""
    layout = _layout()
    assert all(hasattr(state, name) for name in _REPLAY_STATE_API)
    assert state.replay_shares_state_slot == shares_state_slot
    first, second = state.replay_layout(layout, 0), state.replay_layout(layout, 1)
    # The first local layer also holds the per-request row every layer shares.
    assert set(first) - set(second) == {DataRole(shared_row)}
    assert all(math.prod(shape) > 0 for _, shape in first.values())


@pytest.mark.parametrize(
    "state",
    [KDAReplayState(2), KDAReplayState(2, draft_records=True)],
    ids=["kda", "kda_draft_records"],
)
def test_kda_replay_state_declares_its_buffers_to_its_region(state):
    """KDA declares its planes and the shared accepted-draft row from its model geometry."""
    layout = _layout()
    first, second = state.replay_layout(layout, 0), state.replay_layout(layout, 1)
    # The first local layer also holds the per-request row every layer shares.
    assert set(first) - set(second) == {DataRole("prev_num_accepted_tokens")}
    assert all(math.prod(shape) > 0 for _, shape in first.values())


@pytest.mark.parametrize(
    "living_caches, max_util_for_resume, expected",
    [(4, 0.8, 5), (5, 1.0, 5), (9, 0.97, 10), (1, 0.5, 2)],
)
def test_kda_replay_slot_count_covers_every_owner_with_resume_headroom(
    living_caches, max_util_for_resume, expected
):
    """KDA's replay region holds one slot per living cache, and enough beyond them that resuming the last owner
    leaves the region at or below max_util_for_resume."""
    count = KDAReplayState.replay_slot_count(living_caches, max_util_for_resume)
    assert count == expected
    assert living_caches / count <= max_util_for_resume
    # One slot fewer would not leave that headroom.
    assert count == living_caches or living_caches / (count - 1) > max_util_for_resume
    with pytest.raises(ValueError, match="max_util_for_resume"):
        KDAReplayState.replay_slot_count(living_caches, 0.0)


@pytest.mark.parametrize(
    "state",
    [Mamba2State(), GDNIntermediateState(), KDAIntermediateState()],
    ids=["mamba2", "gdn", "kda"],
)
def test_states_without_replay_declare_no_replay_buffers(state):
    assert not any(hasattr(state, name) for name in _REPLAY_STATE_API)


@pytest.mark.parametrize(
    "manager_cls, state",
    [
        (NemotronHybridCacheManager, None),
        (NemotronHybridCacheManager, Mamba2State()),
        (Qwen35HybridCacheManager, None),
        (Qwen35HybridCacheManager, GDNIntermediateState()),
        (Qwen4ExpHybridCacheManager, GDNIntermediateState()),
    ],
)
def test_managers_without_replay_declare_no_replay_region(manager_cls, state):
    """Without its family's replay state the hybrid manager builds no replay provider, declares no region and has no
    replay layer group; its replay slots are its state slots."""
    manager = object.__new__(manager_cls)
    manager._speculative_state = state
    manager._context_only = False
    manager.mamba_pp_layers = [0, 1]
    assert manager._region_providers() == ()
    assert manager._replay_region is None
    assert manager.replay_layer_group_id is None
    manager._state_indices_buffer = DeviceCopyBuffer(
        torch.tensor([3, 1], dtype=torch.int32), site=CopySite.RECURRENT_STATE_INDICES
    )
    assert manager.cuda_replay_state_indices is manager.cuda_state_indices


@pytest.mark.parametrize(
    "manager_cls, state",
    [
        (NemotronHybridCacheManager, ReplayHistory(3)),
        (Qwen35HybridCacheManager, GDNCachedReplayState(3)),
        (Qwen4ExpHybridCacheManager, GDNCachedReplayState(3)),
    ],
)
def test_disaggregated_context_server_builds_no_replay_provider(manager_cls, state):
    """A disaggregated context server never decodes: its manager builds no replay provider for the replay state."""
    manager = object.__new__(manager_cls)
    manager._speculative_state = state
    manager._context_only = True
    manager.mamba_pp_layers = [0, 1]
    assert manager._region_providers() == ()
    assert manager._replay_region is None
    assert manager.get_disagg_ignored_roles() == frozenset()


def test_family_managers_name_their_family_mamba_metadata() -> None:
    """The shared and KDA managers leave metadata selection to the model."""
    assert NemotronHybridCacheManager.mamba_metadata_cls is ReplayMamba2Metadata
    assert Qwen35HybridCacheManager.mamba_metadata_cls is GDNMambaMetadata
    assert Qwen4ExpHybridCacheManager.mamba_metadata_cls is GDNMambaMetadata
    for manager_cls in (
        MambaHybridCacheManagerV2,
        KimiK3HybridCacheManager,
        Glm5NextCacheManager,
    ):
        assert getattr(object.__new__(manager_cls), "mamba_metadata_cls", None) is None


@pytest.mark.post_merge
def test_legacy_managers_do_not_name_family_metadata() -> None:
    from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager import (
        CppMambaHybridCacheManager,
        MambaCacheManager,
        MixedMambaHybridCacheManager,
    )

    for manager_cls in (
        MambaCacheManager,
        MixedMambaHybridCacheManager,
        CppMambaHybridCacheManager,
    ):
        assert getattr(object.__new__(manager_cls), "mamba_metadata_cls", None) is None


@pytest.mark.parametrize("use_v2", [True, pytest.param(False, marks=pytest.mark.post_merge)])
def test_gdn_serving_managers_choose_the_replay_partition(use_v2: bool) -> None:
    from tensorrt_llm._torch.modules.fla.cached_replay import CACHED_REPLAY_PARTITION_MIN_BATCH_SIZE
    from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager import (
        CppMambaHybridCacheManager,
        MixedMambaHybridCacheManager,
    )

    if use_v2:
        managers = (Qwen35HybridCacheManager, Qwen4ExpHybridCacheManager)
    else:
        assert object.__new__(MixedMambaHybridCacheManager).gdn_fused_verify is False
        managers = (MixedMambaHybridCacheManager, CppMambaHybridCacheManager)

    for manager_cls in managers:
        manager = object.__new__(manager_cls)
        manager.gdn_fused_verify = False
        assert not manager.gdn_replay_partitioned(CACHED_REPLAY_PARTITION_MIN_BATCH_SIZE - 1)
        assert manager.gdn_replay_partitioned(CACHED_REPLAY_PARTITION_MIN_BATCH_SIZE)
        manager.gdn_fused_verify = True
        assert not manager.gdn_replay_partitioned(CACHED_REPLAY_PARTITION_MIN_BATCH_SIZE)


def test_family_metadata_classes_are_independent():
    """The Mamba2 and GDN metadata classes extend the generic Mamba2Metadata side by side."""
    from tensorrt_llm._torch.modules.mamba.mamba2_metadata import Mamba2Metadata

    assert issubclass(ReplayMamba2Metadata, Mamba2Metadata)
    assert issubclass(GDNMambaMetadata, Mamba2Metadata)
    assert not issubclass(ReplayMamba2Metadata, GDNMambaMetadata)
    assert not issubclass(GDNMambaMetadata, ReplayMamba2Metadata)


def test_models_name_their_family_mamba_metadata():
    """The models name their family's metadata class, so the V1 managers, which serve both
    families, build it too; the multimodal wrappers name their language model's."""
    from tensorrt_llm._torch.models.modeling_minicpmv4_6 import MiniCPMV4_6Model
    from tensorrt_llm._torch.models.modeling_nemotron_h import NemotronHForCausalLM
    from tensorrt_llm._torch.models.modeling_nemotron_h_multimodal import NemotronHMultimodalModel
    from tensorrt_llm._torch.models.modeling_pplx_decider import PplxDeciderForDecision
    from tensorrt_llm._torch.models.modeling_qwen3_5 import (
        Qwen3_5ForCausalLM,
        Qwen3_5MoeForCausalLM,
        Qwen3_5MoeVLModel,
        Qwen3_5VLModel,
    )
    from tensorrt_llm._torch.models.modeling_qwen3_next import Qwen3NextForCausalLM
    from tensorrt_llm._torch.models.modeling_qwen4_exp import (
        Qwen4ExpForCausalLM,
        Qwen4ExpForConditionalGeneration,
    )

    for model_cls in (
        Qwen3NextForCausalLM,
        Qwen3_5ForCausalLM,
        Qwen3_5MoeForCausalLM,
        Qwen3_5VLModel,
        Qwen3_5MoeVLModel,
        Qwen4ExpForCausalLM,
        Qwen4ExpForConditionalGeneration,
        PplxDeciderForDecision,
    ):
        assert model_cls.mamba_metadata_cls is GDNMambaMetadata, model_cls
    assert NemotronHForCausalLM.mamba_metadata_cls is ReplayMamba2Metadata
    for wrapper_cls in (NemotronHMultimodalModel, MiniCPMV4_6Model):
        metadata_cls = wrapper_cls.mamba_metadata_cls.fget
        assert metadata_cls(SimpleNamespace(llm=object())) is None
        llm = SimpleNamespace(mamba_metadata_cls=ReplayMamba2Metadata)
        assert metadata_cls(SimpleNamespace(llm=llm)) is ReplayMamba2Metadata


def test_mamba_metadata_class_prefers_the_model_then_the_manager():
    """The model's metadata class wins over the cache manager's, which wins over Mamba2Metadata."""
    from tensorrt_llm._torch.modules.mamba.mamba2_metadata import Mamba2Metadata
    from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.metadata import (
        resolve_mamba_metadata_cls,
    )

    class ModelMetadata(Mamba2Metadata):
        pass

    model = SimpleNamespace(mamba_metadata_cls=ModelMetadata)
    plain_model = torch.nn.Module()
    replay_manager = object.__new__(NemotronHybridCacheManager)
    plain_manager = object.__new__(MambaHybridCacheManagerV2)
    assert resolve_mamba_metadata_cls(model, replay_manager) is ModelMetadata
    assert resolve_mamba_metadata_cls(model, plain_manager) is ModelMetadata
    assert resolve_mamba_metadata_cls(model) is ModelMetadata
    assert resolve_mamba_metadata_cls(plain_model, replay_manager) is ReplayMamba2Metadata
    assert (
        resolve_mamba_metadata_cls(SimpleNamespace(mamba_metadata_cls=None), replay_manager)
        is ReplayMamba2Metadata
    )
    assert (
        resolve_mamba_metadata_cls(plain_model, object.__new__(Qwen35HybridCacheManager))
        is GDNMambaMetadata
    )
    assert resolve_mamba_metadata_cls(plain_model, plain_manager) is Mamba2Metadata
    assert resolve_mamba_metadata_cls(plain_model, None) is Mamba2Metadata
    assert resolve_mamba_metadata_cls(plain_model) is Mamba2Metadata


@pytest.mark.parametrize(
    "model_metadata, manager_metadata, expected",
    [
        ("model", "manager", "model"),
        (None, "manager", "manager"),
        (None, None, "default"),
    ],
)
def test_attention_metadata_builds_the_resolved_mamba_metadata(
    monkeypatch, model_metadata, manager_metadata, expected
):
    """Attention metadata without a resolved class builds the cache manager's metadata class, else Mamba2Metadata; a
    class resolved from the model wins over both."""
    from tensorrt_llm._torch.attention.backends.interface import AttentionMetadata
    from tensorrt_llm._torch.modules.mamba import mamba2_metadata

    built = []

    def recording(name):
        class Recording:
            def __init__(self, max_batch_size, chunk_size, max_num_tokens=None):
                built.append((name, max_batch_size, chunk_size, max_num_tokens))
                self.prepared = []

            def prepare(self, attn_metadata):
                self.prepared.append(attn_metadata)

        return Recording

    monkeypatch.setattr(mamba2_metadata, "Mamba2Metadata", recording("default"))

    class Manager(NemotronHybridCacheManager):
        mamba_metadata_cls = recording("manager") if manager_metadata else None

    metadata = object.__new__(AttentionMetadata)
    metadata.mamba_metadata = None
    metadata.mamba_metadata_cls = recording("model") if model_metadata else None
    metadata.kv_cache_manager = object.__new__(Manager)
    metadata.max_num_requests = 3
    metadata.mamba_chunk_size = 8
    metadata.max_num_tokens = 64
    metadata._prepare_mamba_metadata()
    assert built == [(expected, 3, 8, 64)]
    assert metadata.mamba_metadata.prepared == [metadata]


def test_attention_metadata_builds_no_mamba_metadata_without_recurrent_state() -> None:
    """A cache manager that keeps no recurrent state gets no Mamba metadata, whatever class the model resolved."""
    from tensorrt_llm._torch.attention.backends.interface import AttentionMetadata

    metadata = object.__new__(AttentionMetadata)
    metadata.mamba_metadata = None
    metadata.mamba_metadata_cls = Mock()
    metadata.kv_cache_manager = object.__new__(KVCacheManagerV2)
    metadata._prepare_mamba_metadata()
    assert metadata.mamba_metadata is False
    metadata.mamba_metadata_cls.assert_not_called()


@pytest.mark.cpu_only
@pytest.mark.parametrize("draft_records", [False, True])
def test_kda_region_declares_storage_without_a_hybrid_manager(draft_records):
    """The replay state is a fixed PRIVATE region with or without the drafts' records, which then replace the
    per-draft caches among its planes."""
    from tensorrt_llm._torch.pyexecutor.kv_cache.regions import lay_out_regions
    from tensorrt_llm.runtime.kv_cache_manager_v2 import ReusePolicy, SsmLayerConfig

    state = KDAReplayState(2, draft_records=draft_records)
    context = _layout(layers=(4, 7))
    provider = KDAReplayRegion(state, context, {4: 0, 7: 1}, 5, 0.8)
    configs, layout = lay_out_regions(
        provider.declare_regions(),
        [
            SsmLayerConfig(
                layer_id=LayerId(i), buffers=[BufferConfig(role=MambaRole.SSM_STATE, size=128)]
            )
            for i in range(2)
        ],
    )
    (config,) = configs
    assert config.name == REPLAY_STATE_REGION
    assert config.reuse_policy == ReusePolicy.PRIVATE
    assert config.fixed_slot_count == 7
    assert {int(buffer.layer_id) for buffer in config.buffers} == {0, 1}
    count_buffers = [
        buffer
        for buffer in config.buffers
        if buffer.buffer.role == DataRole("prev_num_accepted_tokens")
    ]
    assert len(count_buffers) == 1 and int(count_buffers[0].layer_id) == 0
    assert (
        frozenset(
            plane.role
            for layer in layout.region(REPLAY_STATE_REGION).layers
            for plane in layer.planes
        )
        == provider.roles
    )
    assert (DataRole("kda_state_tok") in provider.roles) == draft_records
    assert (DataRole("kda_k_cache") in provider.roles) != draft_records
    assert provider.region.fixed_bytes() == 7 * provider.bytes_per_slot
    # The shared hybrid manager declares no region of its own: the KDA managers' provider declares the replay state.
    assert MambaHybridCacheManagerV2._region_providers is KVCacheManagerV2._region_providers
    for manager_cls in (KimiK3HybridCacheManager, Glm5NextCacheManager):
        manager = object.__new__(manager_cls)
        manager._speculative_state = state
        assert not hasattr(manager, "_managed_replay_state")


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "manager_cls, draft_records",
    [
        (KimiK3HybridCacheManager, False),
        (KimiK3HybridCacheManager, True),
        (Glm5NextCacheManager, False),
    ],
)
def test_kda_manager_excludes_replay_from_transfer(manager_cls, draft_records):
    """KDA's transfer hook excludes every replay role in either storage layout."""
    state = KDAReplayState(2, draft_records=draft_records)
    provider = KDAReplayRegion(state, _layout(), {0: 0, 1: 1}, 5, 0.8)
    manager = object.__new__(manager_cls)
    manager._kda_replay_region = provider

    ignored = manager.get_disagg_ignored_roles()

    assert ignored == provider.roles
    assert DataRole("prev_num_accepted_tokens") in ignored
    assert DataRole("kda_conv_q") in ignored
    assert (DataRole("kda_state_tok") in ignored) == draft_records
    assert ignored.isdisjoint({MambaRole.SSM_STATE, MambaRole.CONV_STATE})


_REPLAY_PROVIDERS = pytest.mark.parametrize(
    "provider_cls, make_state",
    [
        (Mamba2ReplayRegion, lambda: ReplayHistory(3)),
        (GDNReplayRegion, lambda: GDNCachedReplayState(3)),
        (KDAReplayRegion, lambda: KDAReplayState(2)),
    ],
    ids=["mamba2", "gdn", "kda"],
)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "provider_cls, state",
    [(Mamba2ReplayRegion, ReplayHistory(3)), (GDNReplayRegion, GDNCachedReplayState(3))],
    ids=["mamba2", "gdn"],
)
@pytest.mark.parametrize(
    "living_caches, max_util_for_resume, expected", [(5, 0.8, 7), (5, 1.0, 5), (9, 0.97, 10)]
)
def test_replay_region_declares_a_fixed_pool_of_every_living_cache(
    provider_cls, state, living_caches, max_util_for_resume, expected
):
    """Mamba2's and GDN's providers declare the replay history as the replay-state region on the recurrent layers:
    request-private, never handed off, ceil(living caches / max_util_for_resume) slots of the state's per-slot
    layout."""
    from tensorrt_llm._torch.pyexecutor.kv_cache.regions import (
        AllocationUnit,
        HandOff,
        RegionLifeCycle,
        lay_out_regions,
    )
    from tensorrt_llm.runtime.kv_cache_manager_v2 import ReusePolicy, SsmLayerConfig

    context = _layout(layers=(4, 7))
    provider = provider_cls(state, context, {4: 0, 7: 1}, living_caches, max_util_for_resume)
    assert mamba2_replay_slot_count(living_caches, max_util_for_resume) == expected
    assert gdn_replay_slot_count(living_caches, max_util_for_resume) == expected
    (region,) = provider.declare_regions()
    assert region is provider.region
    assert region.name == REPLAY_STATE_REGION
    assert region.life_cycle == RegionLifeCycle(AllocationUnit.REQUEST, HandOff.NEVER)
    assert region.fixed_slot_count == expected
    assert [int(layer.model_layer) for layer in region.layers] == [0, 1]
    assert set(provider.layouts) == {4, 7}
    for layer_id, layer in zip((4, 7), region.layers):
        layout = state.replay_layout(context, layer_id)
        assert provider.layouts[layer_id] == layout
        assert tuple(plane.role for plane in layer.planes) == tuple(layout)
    assert provider.roles == frozenset(
        role for layout in provider.layouts.values() for role in layout
    )
    assert provider.bytes_per_slot == sum(
        dtype.itemsize * math.prod(shape)
        for layout in provider.layouts.values()
        for dtype, shape in layout.values()
    )
    assert region.fixed_bytes() == expected * provider.bytes_per_slot
    # The history has replay slots of its own, so no buffer joins the recurrent layers.
    if provider_cls is GDNReplayRegion:
        assert provider.shared_buffers(4) == provider.shared_buffers(7) == []
    configs, _ = lay_out_regions(
        provider.declare_regions(),
        [
            SsmLayerConfig(
                layer_id=LayerId(i), buffers=[BufferConfig(role=MambaRole.SSM_STATE, size=128)]
            )
            for i in range(2)
        ],
    )
    (config,) = configs
    assert config.name == REPLAY_STATE_REGION
    assert config.reuse_policy == ReusePolicy.PRIVATE
    assert config.fixed_slot_count == expected
    with pytest.raises(ValueError, match="max_util_for_resume"):
        provider_cls(state, context, {4: 0, 7: 1}, living_caches, 0.0)


@pytest.mark.cpu_only
def test_gdn_ring_replay_declares_no_region_and_shares_the_state_slot(monkeypatch):
    """FlashInfer addresses its rings by the recurrent-state slot: GDN's provider declares no region and hands the
    rings to the recurrent layers' configs as buffers; its replay slots are the state slots."""
    state = GDNFlashInferRingReplayState(3)
    context = _layout(layers=(4, 7))
    provider = GDNReplayRegion(state, context, {4: 0, 7: 1}, 5, 0.8)
    assert provider.region is None
    assert provider.declare_regions() == ()
    assert provider.bytes_per_slot == 0
    assert set(provider.layouts) == {4, 7}
    for layer_id in (4, 7):
        layout = state.replay_layout(context, layer_id)
        assert [(buffer.role, buffer.size) for buffer in provider.shared_buffers(layer_id)] == [
            (role, dtype.itemsize * math.prod(shape)) for role, (dtype, shape) in layout.items()
        ]
    assert provider.shared_buffers(5) == []
    # The rings never leave the worker either.
    assert provider.roles == frozenset(
        role for layout in provider.layouts.values() for role in layout
    )
    assert DataRole("gdn_k_ring") in provider.roles

    monkeypatch.setattr(state, "bind_replay_pool", Mock())
    monkeypatch.setattr(state, "reset_replay_slots", Mock())
    with pytest.raises(RuntimeError, match="exactly one lifecycle"):
        provider.bind(Mock(), {4: 0, 7: 1}, (3,), 2, torch.device("cpu"))
    provider.bind(
        lambda layer, role, dtype, shape: torch.zeros([5, *shape], dtype=dtype),
        {4: 0, 7: 1},
        (),
        2,
        torch.device("cpu"),
    )
    assert provider.group_id is None
    state.bind_replay_pool.assert_called_once()
    state_slots = torch.tensor([3, 1], dtype=torch.int32)
    assert provider.cuda_indices(state_slots) is state_slots
    caches = {42: SimpleNamespace(get_ssm_block_base_index=Mock(side_effect=AssertionError))}
    provider.prepare([SimpleNamespace(py_request_id=42)], caches, state_slots, state_slots, 0, True)
    assert provider.request_indices([42]) == [3]
    assert state.reset_replay_slots.call_args.args[0].tolist() == [3]
    update = Mock()
    monkeypatch.setattr(state, "update", update)
    batch = SimpleNamespace(num_contexts=0, num_generations=1)
    provider.update(batch, state_slots)
    update.assert_called_once_with(batch)


@pytest.mark.cpu_only
@pytest.mark.parametrize("provider_cls", [Mamba2ReplayRegion, GDNReplayRegion])
def test_replay_region_estimate_matches_the_declared_fixed_pool(monkeypatch, provider_cls):
    """The estimate of a manager not yet built reserves what the provider will declare: ceil(IndexMapper capacity /
    max_util_for_resume) slots of the per-slot bytes, the capacity counting the overlap scheduler's second batch, the
    CUDA-graph padding dummies and the attention-DP dummy."""
    from tensorrt_llm._torch.pyexecutor.kv_cache import kv_cache_manager_v2
    from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager.common import (
        _get_num_cuda_graph_padding_dummy_slots,
    )

    # Two draft lengths reachable at batch size 4 need two CUDA-graph padding dummies.
    spec_config = MTPDecodingConfig(max_draft_len=4, draft_len_schedule={2: 4, 8: 2})
    assert _get_num_cuda_graph_padding_dummy_slots(spec_config, 4) == 2
    state = ReplayHistory(3) if provider_cls is Mamba2ReplayRegion else GDNCachedReplayState(3)
    context = _layout()
    for attention_dp, disable_overlap_scheduler in ((False, False), (True, False), (False, True)):
        mapping = Mapping(
            world_size=1, rank=0, tp_size=1, pp_size=1, enable_attention_dp=attention_dp
        )
        _, capacity = kv_cache_manager_v2._compute_index_mapper_capacity(
            4,
            mapping,
            is_disagg=False,
            disable_overlap_scheduler=disable_overlap_scheduler,
            num_reserved_index_slots=2 + int(attention_dp),
            has_guard_page=kv_cache_manager_v2._read_guard_page_setting()[1] is not None,
        )
        provider = provider_cls(state, context, {0: 0, 1: 1}, capacity, 0.8)
        assert provider.region.fixed_bytes() > 0
        assert (
            provider_cls.estimate_fixed_bytes(
                provider.bytes_per_slot,
                mapping,
                4,
                0.8,
                spec_config=spec_config,
                disable_overlap_scheduler=disable_overlap_scheduler,
            )
            == provider.region.fixed_bytes()
        )
    assert provider_cls.estimate_fixed_bytes(0, mapping, 4, 0.8, spec_config=spec_config) == 0


@pytest.mark.cpu_only
@_REPLAY_PROVIDERS
def test_replay_region_refreshes_moved_slots_without_resetting_live_history(
    monkeypatch, provider_cls, make_state
):
    """Each family's provider keeps its batch's replay slots in one stable index buffer that CUDA graphs read: an
    unchanged batch uploads nothing, a replay page that moved uploads again without resetting the request's live
    history, a fresh generation slot is reset once, and a released request's next slot is reset again."""

    state = make_state()
    provider = provider_cls(state, _layout(), {0: 1, 1: 3}, 5, 0.8)
    monkeypatch.setattr(state, "bind_replay_pool", Mock())
    monkeypatch.setattr(state, "reset_replay_slots", Mock())
    bound_layers = []

    def get_buffer(layer, role, dtype, shape):
        bound_layers.append(layer)
        return torch.zeros([7, *shape], dtype=dtype)

    # Binding uses the final layer mapping after empty layers have been removed.
    with pytest.raises(RuntimeError, match="exactly one lifecycle"):
        provider.bind(get_buffer, {0: 0, 1: 1}, (), 2, torch.device("cpu"))
    bound_layers.clear()
    provider.bind(get_buffer, {0: 0, 1: 1}, (3,), 2, torch.device("cpu"))
    assert provider.group_id == 3
    assert set(bound_layers) == {0, 1}
    state.bind_replay_pool.assert_called_once()
    uploads = Mock(wraps=provider._indices.update)
    monkeypatch.setattr(provider._indices, "update", uploads)
    state_slots = torch.tensor([1, 0], dtype=torch.int32)
    requests = [SimpleNamespace(py_request_id=42)]
    slot = 2
    groups = []

    def base_index(group):
        groups.append(group)
        return slot

    caches = {42: SimpleNamespace(get_ssm_block_base_index=base_index)}

    def prepare():
        provider.prepare(requests, caches, state_slots, state_slots, 0, True)

    prepare()
    assert set(groups) == {3}
    state.reset_replay_slots.assert_called_once()
    assert state.reset_replay_slots.call_args.args[0].tolist() == [2]
    indices_ptr = provider.cuda_indices(state_slots).data_ptr()
    assert provider.cuda_indices(state_slots).data_ptr() != state_slots.data_ptr()
    prepare()
    assert uploads.call_count == 1
    slot = 4
    prepare()
    assert uploads.call_count == 2
    assert provider.request_indices([42]) == [4]
    assert provider.cuda_indices(state_slots).tolist() == [4, 0]
    assert provider.cuda_indices(state_slots).data_ptr() == indices_ptr
    state.reset_replay_slots.assert_called_once()
    # Without the region shortcut, the buffer checks unchanged values itself.
    provider.prepare(requests, caches, state_slots, state_slots, 0, False)
    assert uploads.call_count == 3

    # A dropped upload must be retried even if the same request still owns the slot.
    provider._indices.invalidate()
    provider.cuda_indices(state_slots).fill_(-1)
    prepare()
    assert provider.cuda_indices(state_slots).tolist() == [4, 0]
    state.reset_replay_slots.assert_called_once()

    # A failed reset must leave both the previous batch and a retry safe to prepare.
    incoming = [SimpleNamespace(py_request_id=43)]
    incoming_caches = {43: SimpleNamespace(get_ssm_block_base_index=lambda group: 5)}
    state.reset_replay_slots.reset_mock()
    for retry in (False, True):
        with monkeypatch.context() as patch:
            patch.setattr(
                state, "reset_replay_slots", Mock(side_effect=RuntimeError("reset failed"))
            )
            with pytest.raises(RuntimeError, match="reset failed"):
                provider.prepare(incoming, incoming_caches, state_slots, state_slots, 0, True)
        if retry:
            provider.prepare(incoming, incoming_caches, state_slots, state_slots, 0, True)
            state.reset_replay_slots.assert_called_once()
            assert state.reset_replay_slots.call_args.args[0].tolist() == [5]
            assert provider.cuda_indices(state_slots).tolist() == [5, 0]
            state.reset_replay_slots.reset_mock()
        prepare()
        assert provider.cuda_indices(state_slots).tolist() == [4, 0]
        state.reset_replay_slots.assert_not_called()
    slot = -1
    with pytest.raises(RuntimeError, match="no resident replay slot"):
        prepare()
    slot = 4

    # A context request's replay slot is reset with its state slot.
    reset_slots = Mock()
    monkeypatch.setattr(state, "reset_slots", reset_slots)
    provider.reset_context(1, state_slots, state_slots)
    assert reset_slots.call_args.args[0].tolist() == [1]
    assert reset_slots.call_args.args[1] == [1]
    assert reset_slots.call_args.kwargs["replay_slots"].tolist() == [4]
    # Acceptance advances the generation rows' replay slots: the step metadata's static replay
    # slots when it has them, the provider's own buffer otherwise.
    update = Mock()
    monkeypatch.setattr(state, "update", update)
    batch = SimpleNamespace(attention_metadata=None, num_contexts=0, num_generations=1)
    provider.update(batch, state_slots)
    assert update.call_args.args[1].tolist() == [4]
    graph_slots = torch.tensor([9, 6], dtype=torch.int64)
    batch = SimpleNamespace(
        attention_metadata=SimpleNamespace(
            mamba_metadata=SimpleNamespace(replay_state_indices=graph_slots)
        ),
        num_contexts=1,
        num_generations=1,
    )
    provider.update(batch, state_slots)
    assert update.call_args.args[1].tolist() == [6]
    assert update.call_args.args[1].dtype == torch.int32

    provider.release(42)
    prepare()
    state.reset_replay_slots.assert_called_once()
    assert state.reset_replay_slots.call_args.args[0].tolist() == [4]
    provider.shutdown()
    assert provider.cuda_indices(state_slots) is state_slots
    with pytest.raises(KeyError):
        provider.request_indices([42])


def test_ple_adds_buffers_without_overriding_snapshot_or_budget_solver():
    manager = object.__new__(Qwen4ExpHybridCacheManager)
    manager._speculative_state = None
    manager._mamba_layer_mask = [True, True]
    manager.mamba_pp_layers = [0, 1]
    manager.ssm_bytes, manager.conv_bytes = 128, 288
    params = Qwen4ExpPLECacheParams(
        ple_layer_mask=[False, True],
        num_ple_layers=1,
        short_conv_channels=16,
        short_conv_state_len=6,
        ngram_context_len=2,
        conv_state_dtype=torch.bfloat16,
    )
    manager._init_qwen4_exp_ple_geometry(params, 2, torch.bfloat16)
    core = manager._get_recurrent_buffer_configs(0)
    ple = manager._get_recurrent_buffer_configs(1)
    assert [buffer.role for buffer in core] == [MambaRole.SSM_STATE, MambaRole.CONV_STATE]
    assert [buffer.role for buffer in ple[2:]] == [PLE_NGRAM_CONTEXT, PLE_CONV_STATE]
    # The PLE buffers are recurrent state: buffers of the recurrent layer's config, snapshotted with it, not a region.
    assert [buffer.size for buffer in ple[2:]] == [2 * 8, 16 * 6 * 2]
    manager.layer_offsets = {0: 0, 1: 1}
    manager._declare_regions()
    assert not manager.region_layout.regions
    assert manager._mamba_state_bytes_per_slot() == 2 * (128 + 288) + 16 * 6 * 2 + 2 * 8


@pytest.mark.parametrize("replay", [False, True])
@pytest.mark.parametrize("page_index_scale", [1, 2])
def test_warmup_cleanup_clears_registered_persistent_roles_only(
    monkeypatch, replay, page_index_scale
):
    from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager import (
        mamba_cache_manager_v2 as module,
    )

    manager = object.__new__(Qwen4ExpHybridCacheManager)
    manager._inforward_snapshots = InforwardSnapshots()
    manager._mamba_layer_mask = [False, True]
    manager.pp_layers = manager.mamba_pp_layers = [1]
    manager.layer_offsets = manager.mamba_layer_offsets = {1: 0}
    manager.local_num_mamba_layers = 1
    manager._state_layout = _layout(layers=(1,))
    manager.max_batch_size = manager._state_layout.max_batch_size
    manager.mapping = manager._state_layout.mapping
    manager.ssm_state_shape = list(manager._state_layout.ssm_state_shape)
    manager.conv_state_shape = list(manager._state_layout.conv_state_shape)
    manager.ssm_state_dtype = manager.conv_state_dtype = torch.float32
    manager.ssm_bytes, manager.conv_bytes = 128, 288
    manager._num_reserved_dummy_slots = 0
    manager._guard_page_by_layer = {}
    manager.kv_cache_config = SimpleNamespace()
    manager._minimum_live_gpu_quota = lambda: 0
    manager._init_qwen4_exp_ple_geometry(
        Qwen4ExpPLECacheParams(
            ple_layer_mask=[False, True],
            num_ple_layers=1,
            short_conv_channels=16,
            short_conv_state_len=6,
            ngram_context_len=2,
            conv_state_dtype=torch.bfloat16,
        ),
        2,
        torch.float32,
    )
    manager._build_cache_config(
        KVCacheManagerConfig(
            tokens_per_block=32,
            cache_tiers=[GpuCacheTierConfig(quota=1 << 20)],
            layers=[
                AttentionLayerConfig(
                    layer_id=LayerId(0), buffers=[BufferConfig(role=Role.KEY, size=256)]
                )
            ],
            initial_pool_ratio=[1.0],
        )
    )
    raw_buffers = {}

    def wrap_buffer(role, dtype, shape):
        raw_buffers[role] = torch.full(shape, 7, dtype=dtype)
        return raw_buffers[role]

    manager.impl = SimpleNamespace(
        get_mem_pool_base_address=lambda layer, role, mode: role,
        get_page_index_upper_bound=lambda layer, role: 5 * page_index_scale,
        get_page_index_scale=lambda layer, role: page_index_scale,
    )
    monkeypatch.setattr(module, "TensorWrapper", wrap_buffer)
    monkeypatch.setattr(module, "convert_to_torch_tensor", lambda tensor: tensor)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    manager._setup_states()
    manager._speculative_state = GDNCachedReplayState(3) if replay else GDNIntermediateState()
    manager._setup_model_state()
    state = manager._speculative_state
    scratch_before = {}
    for name, tensor in vars(state).items():
        if isinstance(tensor, torch.Tensor) and not name.startswith("_stacked_"):
            if tensor.is_floating_point():
                tensor.fill_(torch.nan)
            scratch_before[name] = tensor.clone()

    # Invalid scratch values must neither trigger the persistent-cache check
    # nor be modified by warmup cleanup (especially the arange index buffer).
    assert not manager.check_invalid_values_in_kv_cache()
    manager._ple_conv_states[1][0, 0, 0] = torch.nan
    assert manager.check_invalid_values_in_kv_cache(fill_with_zero=True)
    for tensor in (
        manager.all_ssm_states[0],
        manager.all_conv_states[0],
        manager._ple_conv_states[1],
        manager._ple_ngram_contexts[1],
    ):
        assert torch.count_nonzero(tensor) == 0
    for name, expected in scratch_before.items():
        torch.testing.assert_close(getattr(state, name), expected, equal_nan=True)
    if page_index_scale > 1:
        # The view must not clear a different layer's interleaved sub-pages.
        for raw in raw_buffers.values():
            assert torch.all(raw[1::page_index_scale] == 7)


@pytest.mark.parametrize("affine", [False, True])
def test_gdn_bind_accepts_affine_and_indirect_views(affine):
    manager = _state_views(layers=3)
    if not affine:
        backing = torch.zeros(4, 5, 2, 4, 4)
        manager.all_ssm_states = [backing[0], backing[1], backing[3]]
    state = GDNCachedReplayState(3)
    state.bind(_layout(layers=(0, 1, 2)), manager.all_ssm_states, manager.all_conv_states)
    assert (state._state_strides is not None) == affine
    assert (state._state_descriptors is not None) != affine
    assert isinstance(state.old_x, torch.Tensor)
    assert state.old_x.shape == (3, 5, 2, 16, 2, 4)
    owners = []
    for cls in (Qwen35HybridCacheManager, Qwen4ExpHybridCacheManager):
        owner = object.__new__(cls)
        owner._speculative_state = state
        owners.append(owner)
        assert owner.use_gdn_cached_replay_all_layer_commit
    state.shutdown()
    assert state._state_descriptors is None
    assert all(not owner.use_gdn_cached_replay_all_layer_commit for owner in owners)


@pytest.mark.parametrize(
    "state",
    [GDNIntermediateState(), ReplayHistory(3), GDNCachedReplayState(3), KDAReplayState(2)],
)
def test_no_local_recurrent_layers_allocate_no_algorithm_buffers(state):
    state.bind(_layout(layers=(), slot_capacity=0), [], [])
    state.reset_slots(torch.tensor([0]), [0])
    assert not any(isinstance(value, torch.Tensor) for value in vars(state).values())


def test_kda_acceptance_reset_relocation_and_transfer():
    manager = _state_views()
    state = KDAReplayState(2)
    state.bind(_layout(), manager.all_ssm_states, manager.all_conv_states)
    state.prev_num_accepted_tokens.copy_(torch.tensor([1, 2, 3, 4, 5], dtype=torch.int32))
    for buffer in state._layer_replay_buffers():
        for slot in range(5):
            buffer[:, slot].fill_(slot + 10)
    before = [buffer.clone() for buffer in state._layer_replay_buffers()]
    state.relocate_slots([0, 1], [1, 2])
    assert state.prev_num_accepted_tokens.tolist() == [1, 1, 2, 4, 5]
    for old, new in zip(before, state._layer_replay_buffers()):
        torch.testing.assert_close(new[:, 1], old[:, 0])
        torch.testing.assert_close(new[:, 2], old[:, 1])
    batch = MambaAcceptanceBatch(
        attention_metadata=None,
        num_contexts=0,
        num_generations=2,
        num_accepted_tokens=torch.tensor([3, 2]),
        accepted_positions=torch.tensor([2, 1]),
        source_state_indices=torch.arange(2),
        destination_state_indices=torch.tensor([1, 2]),
        is_dummy_request=torch.tensor([False, True]),
    )
    # The acceptance record is a CUDA kernel; CPU bookkeeping is refused unchanged.
    with pytest.raises(ValueError, match="unsupported tensor layout"):
        state.update(batch)
    assert state.prev_num_accepted_tokens.tolist() == [1, 1, 2, 4, 5]
    state.reset_slots(torch.tensor([1]), [1])
    assert state.prev_num_accepted_tokens[1] == 0
    for conv in manager.all_conv_states:
        conv[2].copy_(torch.arange(72).reshape(24, 3))
    state.seed_transferred_slots(torch.tensor([2]))
    for layer, conv in enumerate(manager.all_conv_states):
        for section, replay in enumerate((state.kda_conv_q, state.kda_conv_k, state.kda_conv_v)):
            assert replay.dtype is torch.bfloat16
            torch.testing.assert_close(
                replay[layer, 2, :, :3],
                conv[2, section * 8 : (section + 1) * 8].to(torch.bfloat16),
            )
            assert torch.count_nonzero(replay[layer, 2, :, 3:]) == 0
    assert state.prev_num_accepted_tokens[2] == 0
    assert torch.count_nonzero(state.kda_k_cache[:, 2]) == 0
    assert torch.count_nonzero(state.kda_g_cache[:, 2]) == 0


def test_kda_scratch_cost_matches_allocated_slot_buffers():
    layout = _layout()
    state = KDAReplayState(2)
    state.bind(layout, _state_views().all_ssm_states, _state_views().all_conv_states)
    buffers = (*state._layer_replay_buffers(), state.prev_num_accepted_tokens)
    # Beta cache rows retain their logical head count but include alignment padding.
    actual = sum(buffer.untyped_storage().nbytes() for buffer in buffers)
    estimated = sum(state.bytes_per_slot(layout, layer_id) for layer_id in layout.mamba_pp_layers)
    assert actual == estimated * layout.slot_capacity


@pytest.mark.parametrize("manager_cls", [KimiK3HybridCacheManager, Glm5NextCacheManager])
@pytest.mark.parametrize("replay", [False, True])
@pytest.mark.parametrize("pool_share", [0.25, 0.75])
@pytest.mark.parametrize("quota_source", ["max_tokens", "max_gpu_total_bytes", "both"])
@pytest.mark.parametrize("granularity", [1, 4096])
def test_kda_pool_allocation_includes_replay_in_native_quota(
    monkeypatch, manager_cls, replay, pool_share, quota_source, granularity
):
    from tensorrt_llm._torch.pyexecutor.kv_cache import kv_cache_manager_v2 as module

    layout = _layout()
    manager = object.__new__(manager_cls)
    manager._state_layout = layout
    manager.mamba_pp_layers = list(layout.mamba_pp_layers)
    manager.layer_offsets = {0: 0, 1: 1}
    manager._kda_replay = manager._speculative_state = KDAReplayState(2) if replay else None
    manager.ssm_bytes, manager.conv_bytes = 128, 288
    manager.max_batch_size = layout.max_batch_size
    manager.mapping = layout.mapping
    manager._num_reserved_dummy_slots = 1
    manager.kv_cache_config = KvCacheConfig(enable_block_reuse=False)
    manager.max_beam_width = 1
    manager._index_mapper_capacity = 2 * layout.max_batch_size + 1
    manager._declare_regions()
    assert (REPLAY_STATE_REGION in manager.region_layout) == replay
    if replay:
        assert manager.region_layout.region(REPLAY_STATE_REGION).fixed_slot_count == math.ceil(
            manager._index_mapper_capacity / manager.kv_cache_config.max_util_for_resume
        )
    persistent_bytes_per_slot = manager._mamba_state_bytes_per_slot()
    assert persistent_bytes_per_slot == 2 * (128 + 288)
    replay_bytes = manager._fixed_region_quota()
    assert bool(replay_bytes) == replay
    if replay:
        region = manager.region_layout.region(REPLAY_STATE_REGION)
        assert replay_bytes == region.fixed_slot_count * region.bytes_per_slot()
    total_quota = 1 << 20
    if quota_source in ("max_tokens", "both"):
        monkeypatch.setattr(
            KVCacheManagerV2, "_get_quota_from_max_tokens", lambda self, tokens: tokens * 64
        )
        # The replay pool is not one of the ratio-sized pools the resume headroom scales.
        ratio_sized_quota = manager._get_quota_from_max_tokens(16384)
        assert ratio_sized_quota == 16384 * 64 + 4 * persistent_bytes_per_slot
        max_util_for_resume = manager.kv_cache_config.max_util_for_resume
        total_quota = manager._gpu_quota_for_max_tokens(16384, max_util_for_resume)
        assert total_quota == math.ceil(ratio_sized_quota / max_util_for_resume) + replay_bytes

    class Pool:
        def __init__(self, config, **kwargs):
            self.quota = (
                (config.cache_tiers[0].quota + granularity - 1) // granularity * granularity
            )
            self.resize_calls = 0

        @property
        def slots(self):
            return int(self.quota * pool_share) // persistent_bytes_per_slot

        def get_quota(self, level):
            return self.quota

        def get_page_index_scale(self, layer, role):
            return 2

        def get_page_index_upper_bound(self, layer, role):
            return self.slots * 2 - 1

        def resize(self, level, quota):
            self.resize_calls += 1
            self.quota = (quota + granularity - 1) // granularity * granularity
            return True

    monkeypatch.setattr(module, "KVCacheManagerPy", Pool)
    config = KVCacheManagerConfig(
        tokens_per_block=32,
        layers=[],
        cache_tiers=[GpuCacheTierConfig(quota=total_quota), HostCacheTierConfig(quota=12345)],
    )
    byte_limit = total_quota if quota_source != "max_tokens" else None
    pool = manager._allocate_cache_pools(
        config, event_manager=None, cold_page_codec=None, max_gpu_total_bytes=byte_limit
    )
    # The native pool can have many more slots than the live batch needs.
    assert pool.slots > layout.max_batch_size
    assert pool.resize_calls == 0
    assert pool.quota == (total_quota + granularity - 1) // granularity * granularity
    assert manager._get_external_cache_bytes(pool) == 0
    # Host fallback retries must retain the original total GPU budget.
    assert config.cache_tiers[0].quota == total_quota
    assert config.cache_tiers[1].quota == 12345


@pytest.mark.cpu_only
def test_fixed_regions_stay_outside_the_resume_headroom(monkeypatch):
    """The GPU quota scales the ratio-sized pools by 1 / max_util_for_resume and adds the fixed regions as they are;
    the inverse that aligns token capacity across ranks takes the fixed regions out first."""
    manager = object.__new__(KVCacheManagerV2)
    monkeypatch.setattr(
        KVCacheManagerV2, "_get_quota_from_max_tokens", lambda self, tokens: tokens * 64
    )
    monkeypatch.setattr(
        KVCacheManagerV2, "_get_max_tokens_from_quota", lambda self, quota: quota // 64
    )
    monkeypatch.setattr(KVCacheManagerV2, "_fixed_region_quota", lambda self: 1000)
    quota = manager._gpu_quota_for_max_tokens(100, 0.5)
    assert quota == 100 * 64 * 2 + 1000
    assert manager._max_tokens_for_gpu_quota(quota, 0.5) == 100
    # A quota the fixed regions fill holds no tokens.
    assert manager._max_tokens_for_gpu_quota(999, 0.5) == 0


@pytest.mark.parametrize("resize_succeeds", [False, True])
def test_external_cache_reservation_rejects_unusable_quota(monkeypatch, resize_succeeds):
    from tensorrt_llm._torch.pyexecutor.kv_cache import kv_cache_manager_v2 as module

    manager = object.__new__(KVCacheManagerV2)
    manager._get_external_cache_bytes = lambda cache: 128
    cache = Mock()
    cache.get_quota.return_value = 1024
    cache.resize.return_value = resize_succeeds
    monkeypatch.setattr(module, "KVCacheManagerPy", lambda *args, **kwargs: cache)
    config = KVCacheManagerConfig(
        tokens_per_block=32, layers=[], cache_tiers=[GpuCacheTierConfig(quota=1024)]
    )
    # A backend that reports success without releasing memory must fail too.
    with pytest.raises(ValueError, match="external cache storage"):
        manager._allocate_cache_pools(
            config, event_manager=None, cold_page_codec=None, max_gpu_total_bytes=1024
        )
    cache.shutdown.assert_called_once()


@pytest.mark.parametrize(
    "gpu_quota,byte_limit,granularity,min_quota,fail_expand_above,expected_quota,max_resizes",
    [
        (1024, 1500, 256, 768, None, None, None),
        (1024, 1800, 256, 768, None, 768, None),
        (4096, 7000, 256, 768, None, 3328, None),
        # Failed upward probe that leaves a partially expanded pool must lower upper_quota and restore best_quota.
        (4096, 7000, 256, 768, 2300, 2304, None),
        # GiB-scale case exercises the 1/4096 early stop; exact bisection needs ~38 resizes.
        (80 << 30, (140 << 30) - 100, 16 << 20, 32 << 30, None, (70 << 30) - (16 << 20), 20),
    ],
)
def test_external_cache_reservation_handles_native_minimum_and_rounding(
    monkeypatch,
    gpu_quota,
    byte_limit,
    granularity,
    min_quota,
    fail_expand_above,
    expected_quota,
    max_resizes,
):
    from tensorrt_llm._torch.pyexecutor.kv_cache import kv_cache_manager_v2 as module

    manager = object.__new__(KVCacheManagerV2)
    manager._get_external_cache_bytes = lambda cache: cache.get_quota(module.GPU_LEVEL)

    class Pool:
        quota = gpu_quota
        resize_calls = 0
        shrunk = False
        shutdown_called = False

        def get_quota(self, level):
            return self.quota

        def resize(self, level, quota):
            self.resize_calls += 1
            rounded = (quota + granularity - 1) // granularity * granularity
            if rounded < min_quota:
                return False
            if fail_expand_above is not None and self.shrunk and quota > fail_expand_above:
                self.quota = gpu_quota - granularity
                return False
            self.quota = rounded
            if fail_expand_above is not None and quota <= fail_expand_above:
                self.shrunk = True
            return True

        def shutdown(self):
            self.shutdown_called = True

    pool = Pool()
    monkeypatch.setattr(module, "KVCacheManagerPy", lambda *args, **kwargs: pool)
    config = KVCacheManagerConfig(
        tokens_per_block=32, layers=[], cache_tiers=[GpuCacheTierConfig(quota=gpu_quota)]
    )
    if expected_quota is None:
        with pytest.raises(ValueError, match="external cache storage"):
            manager._allocate_cache_pools(
                config, event_manager=None, cold_page_codec=None, max_gpu_total_bytes=byte_limit
            )
        assert pool.shutdown_called
    else:
        manager._allocate_cache_pools(
            config, event_manager=None, cold_page_codec=None, max_gpu_total_bytes=byte_limit
        )
        assert pool.quota + manager._get_external_cache_bytes(pool) <= byte_limit
        assert pool.quota == expected_quota
        if max_resizes is not None:
            assert pool.resize_calls <= max_resizes
        assert not pool.shutdown_called


@pytest.mark.parametrize("manager_cls", [KimiK3HybridCacheManager, Glm5NextCacheManager])
@pytest.mark.parametrize("stochastic_rounding", [False, True])
@pytest.mark.parametrize("replay", [False, True])
@pytest.mark.parametrize("reuse", [False, True])
@pytest.mark.parametrize("interval", [0, 32])
def test_kda_affine_estimator_includes_replay_scratch(
    monkeypatch, manager_cls, stochastic_rounding, replay, reuse, interval
):
    from tensorrt_llm._torch.attention.backends.sparse.glm_kpool import cache_manager as glm_module
    from tensorrt_llm._torch.modules.kimi_kda import cache_manager as kda_module
    from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager import common

    layout = _layout()
    params = SimpleNamespace(
        n_groups=2,
        state_size=4,
        head_dim=4,
        conv_kernel=4,
        num_heads=2,
        dtype=layout.conv_state_dtype,
        mamba_ssm_cache_dtype=torch.float16,
        get_states_bytes_per_layer=lambda mapping: layer_bytes,
        get_layer_masks=lambda **kwargs: ([True, True], [False, False]),
    )

    layer_bytes = layout.conv_bytes + math.prod(layout.ssm_state_shape) * torch.float16.itemsize

    def local_layout(*args, **kwargs):
        return params, 2, 0

    monkeypatch.setattr(
        common, "_local_state_layers", lambda *args, **kwargs: (params, {0: 0, 1: 1}, 0)
    )
    monkeypatch.setattr(common, "_get_local_mamba_cache_layout", local_layout)
    monkeypatch.setattr(kda_module, "_get_local_mamba_cache_layout", local_layout)
    monkeypatch.setattr(glm_module, "_get_local_mamba_cache_layout", local_layout)
    monkeypatch.setattr(
        kda_module, "get_kda_replay_num_spec", lambda *args, **kwargs: 2 if replay else None
    )
    config = SimpleNamespace(
        pretrained_config=SimpleNamespace(index_head_dim=128),
        quant_config=SimpleNamespace(mamba_ssm_stochastic_rounding=stochastic_rounding),
        extra_attrs={},
    )
    monkeypatch.setattr(glm_module, "unwrap_glm5_next_text_config", lambda config: config)
    kv_config = KvCacheConfig(
        enable_block_reuse=reuse,
        mamba_state_config=MambaStateConfig(periodic_snapshot_interval=interval),
    )
    cost = manager_cls.get_cache_size_per_token(
        config,
        layout.mapping,
        max_batch_size=layout.max_batch_size,
        kv_cache_config=kv_config,
        spec_config=layout.spec_config,
    )
    seed_per_slot = replay_per_slot = 0
    if replay:
        state = KDAReplayState(2, stochastic_rounding=stochastic_rounding)
        state.bind(layout, _state_views().all_ssm_states, _state_views().all_conv_states)
        buffers = [*state._layer_replay_buffers(), state.prev_num_accepted_tokens]
        # KVCM pads the shared accepted-draft count from 4 to 16 bytes.
        replay_per_slot = (
            sum(buffer.untyped_storage().nbytes() for buffer in buffers) // layout.slot_capacity
            + 12
        )
        if stochastic_rounding:
            seed_per_slot = state.rand_seed.untyped_storage().nbytes() // layout.slot_capacity
    dummy_slots = common._get_num_cuda_graph_padding_dummy_slots(
        layout.spec_config, layout.max_batch_size
    )
    # Every recurrent-state slot, snapshots included, holds the seed; the replay buffers form a fixed pool of one
    # slot per IndexMapper slot (two leases per sequence with the overlap scheduler, plus the dummies), with the
    # headroom resume needs.
    state_bytes = 2 * layer_bytes + seed_per_slot
    living_caches = 2 * layout.max_batch_size + dummy_slots
    fixed_slots = math.ceil(living_caches / kv_config.max_util_for_resume)
    interval = kv_config.mamba_state_config.periodic_snapshot_interval
    slope = (state_bytes + interval - 1) // interval if reuse and interval > 0 else 0
    assert cost == (
        slope,
        (layout.max_batch_size + dummy_slots) * state_bytes + fixed_slots * replay_per_slot,
    )


@pytest.mark.parametrize("layer", [0, 1])
@pytest.mark.parametrize(
    "kind", ["intermediate", "kda_intermediate", "mamba2", "replay", "gdn", "kda"]
)
def test_layer_payload_preserves_storage_and_strides(kind, layer):
    states = {
        "intermediate": GDNIntermediateState,
        "kda_intermediate": KDAIntermediateState,
        "mamba2": lambda: Mamba2State(stochastic_rounding=True),
        "replay": lambda: ReplayHistory(3),
        "gdn": lambda: GDNCachedReplayState(3),
        "kda": lambda: KDAReplayState(2, stochastic_rounding=True),
    }
    state = states[kind]()
    layout = _layout()
    # Interleave persistent slots to exercise borrowed, non-contiguous pool views.
    conv = torch.zeros(2, 10, 24, 3)[:, ::2]
    ssm = torch.zeros(2, 10, 2, 4, 4)[:, ::2]
    state.bind(layout, list(ssm.unbind()), list(conv.unbind()))
    payload = state.make_layer_cache(layer, conv[layer], ssm[layer])
    expected_type = {
        "intermediate": GDNLayerCache,
        "kda_intermediate": KDAIntermediateLayerCache,
        "mamba2": Mamba2LayerCache,
        "replay": Mamba2LayerCache,
        "gdn": GDNLayerCache,
        "kda": KDAReplayLayerCache,
    }[kind]
    assert type(payload) is expected_type
    assert expected_type.__bases__ == (MambaLayerCache,)
    if kind in ("replay", "gdn", "kda"):
        assert expected_type.__module__ == type(state).__module__
    pairs = [(payload.conv, conv[layer]), (payload.temporal, ssm[layer])]
    if kind == "kda":
        assert isinstance(payload, KDAReplayLayerCache)
        assert payload.kda_verify_mode is KDAVerifyMode.FUSED_REPLAY
        assert not hasattr(payload, "intermediate_ssm")
        assert not hasattr(payload, "intermediate_conv_window")
        assert not hasattr(payload, "mamba_ssm_rand_seed")
        for name in (
            "kda_conv_q",
            "kda_conv_k",
            "kda_conv_v",
            "kda_k_cache",
            "kda_g_cache",
            "kda_v_cache",
            "kda_beta_cache",
        ):
            pairs.append((getattr(payload, name), getattr(state, name)[layer]))
        assert isinstance(state, KDAReplayState)
        assert payload.prev_num_accepted_tokens is state.prev_num_accepted_tokens
    else:
        assert isinstance(payload, (GDNLayerCache, Mamba2LayerCache, KDAIntermediateLayerCache))
        pairs.append((payload.intermediate_conv_window, state.intermediate_conv[layer]))
        if kind in ("replay", "gdn"):
            assert isinstance(payload, (GDNLayerCache, Mamba2LayerCache))
            assert payload.intermediate_ssm is None
            assert isinstance(state, (ReplayHistory, GDNReplayState))
            assert payload.cache_buf_idx is state.cache_buf_idx
            assert payload.prev_num_accepted_tokens is state.prev_num_accepted_tokens
            history = ("old_x", "old_B", "old_dt")
            if kind == "replay":
                history += ("old_dA_cumsum",)
            else:
                # GDN's cached replay embeds beta in its history; it keeps no dA cumsum.
                assert payload.old_dA_cumsum is None
            for name in history:
                pairs.append((getattr(payload, name), getattr(state, name)[layer]))
        else:
            pairs.append((payload.intermediate_ssm, state.intermediate_ssm[layer]))
        if kind in ("kda_intermediate", "intermediate", "gdn"):
            assert not hasattr(payload, "mamba_ssm_rand_seed")
        else:
            assert isinstance(payload, Mamba2LayerCache)
            assert isinstance(state, (Mamba2State, ReplayHistory))
            assert payload.mamba_ssm_rand_seed is state.rand_seed
    for view, source in pairs:
        assert view.data_ptr() == source.data_ptr()
        assert view.shape == source.shape
        assert view.stride() == source.stride()
        view.fill_(7)
        assert torch.all(source == 7)
    state.shutdown()


def test_kda_seed_lifecycle_is_independent_of_layer_payload():
    state = KDAReplayState(2, stochastic_rounding=True)
    layout = replace(_layout(), mapping=Mapping(world_size=2, tp_size=2, rank=1))
    views = _state_views()
    state.bind(layout, views.all_ssm_states, views.all_conv_states)
    original = state.rand_seed.clone()
    payload = state.make_layer_cache(0, views.all_conv_states[0], views.all_ssm_states[0])
    assert not hasattr(payload, "mamba_ssm_rand_seed")
    state.reset_slots(torch.tensor([1, 3]), [1, 3])
    assert torch.all(state.rand_seed[[1, 3]] != original[[1, 3]])
    torch.testing.assert_close(state.rand_seed[[0, 2, 4]], original[[0, 2, 4]])
    state.shutdown()
    assert state.rand_seed is None


def test_mamba2_seed_lifecycle_does_not_require_speculative_decoding():
    layout = replace(_layout(), spec_config=None, ssm_state_dtype=torch.float16)
    first, second = Mamba2State(stochastic_rounding=True), Mamba2State(stochastic_rounding=True)
    first.bind(layout, _state_views().all_ssm_states, _state_views().all_conv_states)
    second.bind(layout, _state_views().all_ssm_states, _state_views().all_conv_states)
    torch.testing.assert_close(first.rand_seed, second.rand_seed)
    assert torch.all(first.rand_seed > 0)
    assert first.intermediate_ssm is None
    original = first.rand_seed.clone()
    first.reset_slots(torch.tensor([1]), [1])
    assert first.rand_seed[1] != original[1]
    torch.testing.assert_close(first.rand_seed[[0, 2, 3, 4]], original[[0, 2, 3, 4]])


def test_replay_and_intermediate_are_independent_algorithms():
    from abc import ABC

    assert KDAIntermediateState.__bases__ == (object,)
    assert GDNIntermediateState.__bases__ == (object,)
    assert KDAReplayState.__bases__ == (object,)
    assert ReplayHistory.__bases__ == (object,)
    assert GDNReplayState.__bases__ == (ABC,)
    assert GDNCachedReplayState.__bases__ == (GDNReplayState,)
    assert GDNFlashInferRingReplayState.__bases__ == (GDNReplayState,)
    assert GDNMtpReplayState.__bases__ == (GDNReplayState,)
    assert not issubclass(GDNReplayState, ReplayHistory)
    assert ReplayHistory.__module__.endswith("modules.mamba.cache_manager")
    assert GDNReplayState.__module__.endswith("modules.fla.cache_manager")
    assert not any("modules.mamba" in cls.__module__ for cls in GDNReplayState.__mro__)
    assert Mamba2State.__bases__ == (object,)
    assert not issubclass(ReplayHistory, GDNIntermediateState)
    assert not issubclass(GDNReplayState, Mamba2State)
    assert ReplayHistory(3).intermediate_ssm is None
    assert GDNCachedReplayState(3).intermediate_ssm is None
    assert GDNFlashInferRingReplayState(3).intermediate_ssm is None
    state = GDNIntermediateState()
    assert not {"rand_seed", "_seed_request_counter", "_seed_rank_offset"}.intersection(vars(state))
    assert not hasattr(state, "_promote_conv")
    for replay_state in (
        GDNCachedReplayState(3),
        GDNFlashInferRingReplayState(3),
        GDNMtpReplayState(3),
    ):
        assert not {"rand_seed", "_seed_request_counter", "_seed_rank_offset"}.intersection(
            vars(replay_state)
        )


def test_mamba_seed_reset_matches_between_intermediate_and_replay():
    layout = replace(_layout(), mapping=Mapping(world_size=2, tp_size=2, rank=1))
    views = _state_views()
    intermediate, replay = Mamba2State(stochastic_rounding=True), ReplayHistory(3)
    for state in (intermediate, replay):
        state.bind(layout, views.all_ssm_states, views.all_conv_states)
    torch.testing.assert_close(intermediate.rand_seed, replay.rand_seed)
    original = intermediate.rand_seed.clone()
    replay.prev_num_accepted_tokens.fill_(7)
    replay.cache_buf_idx.fill_(1)
    history = [replay.old_x, replay.old_B, replay.old_dt, replay.old_dA_cumsum]
    for buffer in history:
        assert isinstance(buffer, torch.Tensor)
        buffer.fill_(4)
    slots = torch.tensor([3, 1])
    for state in (intermediate, replay):
        state.reset_slots(slots, [3, 1])
    torch.testing.assert_close(intermediate.rand_seed, replay.rand_seed)
    assert torch.all(intermediate.rand_seed[slots] != original[slots])
    torch.testing.assert_close(intermediate.rand_seed[[0, 2, 4]], original[[0, 2, 4]])
    assert replay.prev_num_accepted_tokens.tolist() == [7, 0, 7, 0, 7]
    assert replay.cache_buf_idx.tolist() == [1, 0, 1, 0, 1]
    for buffer in history:
        assert isinstance(buffer, torch.Tensor)
        assert torch.count_nonzero(buffer[:, slots]) == 0
        assert torch.all(buffer[:, [0, 2, 4]] == 4)
    for state in (intermediate, replay):
        cache = state.make_layer_cache(0, views.all_conv_states[0], views.all_ssm_states[0])
        assert isinstance(cache, Mamba2LayerCache)
        assert cache.mamba_ssm_rand_seed is state.rand_seed
        state.shutdown()
        assert state.rand_seed is None


def test_gdn_cached_replay_reset_clears_history_without_seed_buffer():
    layout = replace(_layout(), mapping=Mapping(world_size=2, tp_size=2, rank=1))
    views = _state_views()
    replay = GDNCachedReplayState(3)
    replay.bind(layout, views.all_ssm_states, views.all_conv_states)
    assert not hasattr(replay, "rand_seed")
    assert replay.prev_num_accepted_tokens is not None
    assert replay.cache_buf_idx is not None
    replay.prev_num_accepted_tokens.fill_(7)
    replay.cache_buf_idx.fill_(1)
    history = [replay.old_x, replay.old_B, replay.old_dt]
    for buffer in history:
        assert isinstance(buffer, torch.Tensor)
        buffer.fill_(4)
    slots = torch.tensor([3, 1])
    replay.reset_slots(slots, [3, 1])
    assert replay.prev_num_accepted_tokens.tolist() == [7, 0, 7, 0, 7]
    assert replay.cache_buf_idx.tolist() == [1, 0, 1, 0, 1]
    for buffer in history:
        assert isinstance(buffer, torch.Tensor)
        assert torch.count_nonzero(buffer[:, slots]) == 0
        assert torch.all(buffer[:, [0, 2, 4]] == 4)
    cache = replay.make_layer_cache(0, views.all_conv_states[0], views.all_ssm_states[0])
    assert isinstance(cache, GDNLayerCache)
    assert not hasattr(cache, "mamba_ssm_rand_seed")
    replay.shutdown()


@pytest.mark.parametrize(
    "state_cls",
    [GDNIntermediateState, KDAIntermediateState, Mamba2State, ReplayHistory, GDNCachedReplayState],
)
def test_accepted_state_promotion_preserves_algorithm_boundary(monkeypatch, state_cls):
    from tensorrt_llm._torch.pyexecutor.kv_cache import mamba_cache_manager

    replay = state_cls in (ReplayHistory, GDNCachedReplayState)
    state = state_cls(3) if replay else state_cls()
    views = _state_views()
    state.bind(_layout(), views.all_ssm_states, views.all_conv_states)
    state.intermediate_conv.copy_(
        torch.arange(state.intermediate_conv.numel()).reshape(state.intermediate_conv.shape)
    )
    if not replay:
        state.intermediate_ssm.fill_(7)
    batch = MambaAcceptanceBatch(
        attention_metadata=SimpleNamespace(mamba_metadata=SimpleNamespace(replay_active_width=3)),
        num_contexts=0,
        num_generations=2,
        num_accepted_tokens=torch.tensor([1, 3]),
        accepted_positions=torch.tensor([0, 2]),
        source_state_indices=torch.tensor([1, 0]),
        destination_state_indices=torch.tensor([4, 2]),
        is_dummy_request=None,
    )
    calls = []

    def promote(destination, source, source_indices, positions, destination_indices):
        calls.append(destination.data_ptr())
        for src, pos, dst in zip(
            source_indices.tolist(), positions.tolist(), destination_indices.tolist()
        ):
            destination[:, dst].copy_(source[:, src, pos])

    monkeypatch.setattr(mamba_cache_manager, "_promote_mamba_state_triton", promote)
    state.update(batch)
    assert len(calls) == (2 if replay else 4)
    for layer, conv in enumerate(views.all_conv_states):
        torch.testing.assert_close(conv[4], state.intermediate_conv[layer, 1, 0])
        torch.testing.assert_close(conv[2], state.intermediate_conv[layer, 0, 2])
        assert torch.count_nonzero(conv[[0, 1, 3]]) == 0
    for ssm in views.all_ssm_states:
        if replay:
            assert torch.count_nonzero(ssm) == 0
        else:
            assert torch.all(ssm[[4, 2]] == 7)
            assert torch.count_nonzero(ssm[[0, 1, 3]]) == 0
    cache = state.make_layer_cache(0, views.all_conv_states[0], views.all_ssm_states[0])
    assert (cache.intermediate_ssm is None) == replay
    if replay:
        assert state.prev_num_accepted_tokens.tolist() == [0, 0, 3, 0, 1]
        assert state.intermediate_ssm is None
    state.shutdown()


@pytest.mark.parametrize("state_cls", [ReplayHistory, GDNCachedReplayState])
@pytest.mark.parametrize(
    "separate_replay_slots", [False, True], ids=["state_slots", "replay_slots"]
)
def test_replay_acceptance_advances_the_given_replay_slots(
    monkeypatch, state_cls, separate_replay_slots
):
    """A replay state advances the bookkeeping of the replay slots its provider passes, or of the destination state
    slots without them, and promotes the accepted conv windows into the destination state slots. With the conv views
    of all layers stacked, GDN does both in one fused launch."""
    from tensorrt_llm._torch.modules.fla import replay_promotion
    from tensorrt_llm._torch.pyexecutor.kv_cache import mamba_cache_manager

    state = state_cls(3)
    views = _state_views()
    stacked_conv = torch.zeros(2, 5, 24, 3)
    views.all_conv_states = list(stacked_conv.unbind())
    state.bind(_layout(), views.all_ssm_states, views.all_conv_states)
    # The stacked view of affine CUDA pool views, which the CPU views here do not get.
    state._stacked_conv = stacked_conv
    state.prev_num_accepted_tokens.fill_(2)
    batch = MambaAcceptanceBatch(
        attention_metadata=SimpleNamespace(mamba_metadata=SimpleNamespace(replay_active_width=3)),
        num_contexts=0,
        num_generations=2,
        num_accepted_tokens=torch.tensor([1, 3], dtype=torch.int32),
        accepted_positions=torch.tensor([0, 2]),
        source_state_indices=torch.tensor([1, 0], dtype=torch.int32),
        destination_state_indices=torch.tensor([4, 2], dtype=torch.int32),
        is_dummy_request=torch.tensor([False, False]),
    )
    replay_slots = torch.tensor([3, 0], dtype=torch.int32) if separate_replay_slots else None
    fused, plain = [], []
    monkeypatch.setattr(
        replay_promotion,
        "promote_conv_and_advance_replay_triton",
        lambda *args, **kwargs: fused.append((args, kwargs)),
    )
    monkeypatch.setattr(
        mamba_cache_manager,
        "_promote_mamba_state_triton",
        lambda *args, **kwargs: plain.append((args, kwargs)),
    )
    if separate_replay_slots:
        state.update(batch, replay_slots)
    else:
        state.update(batch)
    rows = batch.destination_state_indices if replay_slots is None else replay_slots
    if state_cls is GDNCachedReplayState:
        assert not plain
        ((args, kwargs),) = fused
        assert args[0] is state._stacked_conv and args[1] is state.intermediate_conv
        assert args[4] is batch.destination_state_indices
        assert kwargs["replay_indices"] is rows
        assert kwargs["replay_pnat"] is state.prev_num_accepted_tokens
        assert kwargs["replay_cache_buf_idx"] is state.cache_buf_idx
        assert kwargs["dummy_request_mask"] is batch.is_dummy_request
        assert kwargs["position_source_is_token_count"]
    else:
        assert not fused
        ((args, _),) = plain
        assert args[0] is state._stacked_conv
        assert args[4].tolist() == [4, 2]
        expected = [2] * 5
        for slot, accepted in zip(rows.tolist(), (1, 3)):
            expected[slot] = 2 + accepted
        assert state.prev_num_accepted_tokens.tolist() == expected
    state.shutdown()


@pytest.mark.parametrize(
    "state",
    [
        GDNIntermediateState(),
        Mamba2State(),
        ReplayHistory(3),
        GDNCachedReplayState(3),
        GDNFlashInferRingReplayState(3),
        KDAReplayState(2),
    ],
)
def test_algorithm_borrows_only_tensor_views_and_releases_them(state):
    views = _state_views()
    state.bind(_layout(), views.all_ssm_states, views.all_conv_states)
    assert state._conv_states[0] is views.all_conv_states[0]
    assert not hasattr(state, "manager")
    if isinstance(
        state,
        (GDNIntermediateState, KDAIntermediateState, Mamba2State, ReplayHistory, GDNReplayState),
    ):
        assert state._ssm_states[0] is views.all_ssm_states[0]
        assert not hasattr(state, "_publish_compatibility_views")
    state.shutdown()
    state.shutdown()
    assert state._conv_states == ()
    if isinstance(
        state,
        (GDNIntermediateState, KDAIntermediateState, Mamba2State, ReplayHistory, GDNReplayState),
    ):
        assert state._ssm_states == ()
    assert not any(isinstance(value, torch.Tensor) for value in vars(state).values())
    # Releasing borrowed references must not mutate the persistent pool.
    assert views.all_conv_states[0].shape == (5, 24, 3)


@pytest.mark.parametrize(
    "cls", [GDNIntermediateState, Mamba2State, ReplayHistory, GDNReplayState, KDAReplayState]
)
def test_algorithm_methods_do_not_depend_on_manager(cls):
    for function in vars(cls).values():
        if not isinstance(function, FunctionType):
            continue
        code = function.__code__
        assert "manager" not in code.co_varnames[: code.co_argcount]
        assert not {
            "_request_id_to_state_index",
            "_request_id_to_is_dummy",
            "_publish_compatibility_views",
            "_publish_replay_views",
        }.intersection(code.co_names)


@pytest.mark.parametrize(
    "manager_cls",
    [
        NemotronHybridCacheManager,
        Qwen35HybridCacheManager,
        Qwen4ExpHybridCacheManager,
        KimiK3HybridCacheManager,
        Glm5NextCacheManager,
    ],
)
def test_model_compatibility_properties_follow_owned_state(manager_cls):
    manager = object.__new__(manager_cls)
    manager._speculative_state = GDNIntermediateState()
    if manager_cls is KimiK3HybridCacheManager:
        manager._kda_replay = None
    fields = {
        "intermediate_state_indices": "intermediate_indices",
        "intermediate_ssm_states": "intermediate_ssm",
        "intermediate_conv_states": "intermediate_conv",
    }
    for property_name, field in fields.items():
        value = torch.zeros(1)
        setattr(manager._speculative_state, field, value)
        assert getattr(manager, property_name) is value
        assert property_name not in vars(manager)
        with pytest.raises(AttributeError):
            setattr(manager, property_name, value)
    manager._speculative_state.shutdown()
    assert all(getattr(manager, name) is None for name in fields)


def test_k3_resolves_transfer_requests_before_calling_algorithm():
    manager = object.__new__(KimiK3HybridCacheManager)
    manager.local_num_mamba_layers = 1
    manager._request_id_to_state_index = {101: 3, 202: 1}
    replay = KDAReplayState(2)
    replay.prev_num_accepted_tokens = torch.zeros(5, dtype=torch.int32)
    replay.seed_transferred_slots = Mock()
    manager._kda_replay = replay
    manager.on_state_transfer_complete([101, 999, 202, 101])
    slots, replay_slots = replay.seed_transferred_slots.call_args.args
    assert slots.tolist() == [1, 3]
    assert slots.dtype == torch.long
    # Without replay slots of their own, the replay slots are the state slots.
    assert replay_slots.tolist() == [1, 3]
    replay.seed_transferred_slots.reset_mock()
    manager.on_state_transfer_complete([999])
    replay.seed_transferred_slots.assert_not_called()


@pytest.mark.parametrize(
    "draft_lengths",
    [
        [],
        [0, 0],
        [1, 0],
        pytest.param(
            [1, 1],
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="the acceptance record needs CUDA"
            ),
        ),
    ],
)
def test_k3_host_acceptance_handles_empty_mixed_and_completed_requests(draft_lengths):
    manager = object.__new__(KimiK3HybridCacheManager)
    manager.local_num_mamba_layers = 1
    replay = KDAReplayState(2)
    replay.prev_num_accepted_tokens = torch.tensor(
        [5, 6], dtype=torch.int32, device="cuda" if torch.cuda.is_available() else "cpu"
    )
    manager._kda_replay = replay
    manager._request_id_to_state_index = {101: 0}
    manager._request_id_to_is_dummy = {}
    requests = [
        SimpleNamespace(
            py_request_id=101 + i, py_draft_tokens=[1] * length, py_num_accepted_draft_tokens=1
        )
        for i, length in enumerate(draft_lengths)
    ]
    batch = SimpleNamespace(generation_requests=requests)
    if draft_lengths == [1, 0]:
        with pytest.raises(RuntimeError, match="Mixed drafted/undrafted"):
            manager._record_replay_request_acceptance(batch)
    else:
        manager._record_replay_request_acceptance(batch)
    assert replay.prev_num_accepted_tokens.tolist() == (
        [1, 6] if draft_lengths == [1, 1] else [5, 6]
    )


def _slot_view_manager(
    monkeypatch, *, scale=6, role_count=2, page_shape=(4, 2, 3), dtype=torch.float32
):
    manager = object.__new__(Qwen4ExpHybridCacheManager)
    manager.layer_offsets = {42: 0}
    page_elements = 1
    for dim in page_shape:
        page_elements *= dim
    page_bytes = page_elements * dtype.itemsize
    # First role belongs to a later coalesced layer, not the pool's first page.
    layer_offset = 2 if scale > 2 else 0
    backing = torch.arange((3 * scale + layer_offset) * page_elements, dtype=torch.float32).to(
        dtype
    )
    addresses = {
        Role.KEY: 1000 + layer_offset * page_bytes,
        Role.VALUE: 1000 + (layer_offset + 1) * page_bytes,
    }
    converter = SimpleNamespace(scale=scale, expansion=1, layer_offset=layer_offset)
    manager.impl = SimpleNamespace(
        get_mem_pool_base_address=lambda layer, role, mode: addresses[role],
        get_page_stride=lambda layer, role: page_bytes,
        get_page_index_converter=lambda layer, role: converter,
        get_page_index_upper_bound=lambda layer, role: 3 * scale - layer_offset,
    )
    globals_ = Qwen4ExpHybridCacheManager._get_view_by_role_and_layer.__globals__
    monkeypatch.setitem(globals_, "TensorWrapper", lambda address, dtype, shape: (address, shape))

    def convert(wrapper):
        address, shape = wrapper
        count = 1
        for dim in shape:
            count *= dim
        offset = (address - 1000) // dtype.itemsize
        return backing[offset : offset + count].reshape(shape)

    monkeypatch.setitem(globals_, "convert_to_torch_tensor", convert)
    roles = (Role.KEY, Role.VALUE)[:role_count]
    return manager, roles, list(page_shape), converter, backing


@pytest.mark.parametrize("role_count,scale", [(1, 1), (2, 2), (1, 6), (2, 6)])
@pytest.mark.parametrize("page_shape", [(4, 2, 3), (2, 4, 3)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_slot_role_view_preserves_coalesced_stride(
    monkeypatch, role_count, scale, page_shape, dtype
):
    manager, roles, shape, converter, backing = _slot_view_manager(
        monkeypatch, scale=scale, role_count=role_count, page_shape=page_shape, dtype=dtype
    )
    view = manager._get_view_by_role_and_layer(42, roles, dtype=dtype, page_shape=shape)
    assert view.shape == (3, role_count, *page_shape)
    assert view.stride(0) == scale * 24
    assert view.stride(1) == 24
    assert view.data_ptr() == backing.data_ptr() + converter.layer_offset * 24 * dtype.itemsize
    view[1, 0].fill_(7)
    start = (converter.layer_offset + scale) * 24
    assert torch.all(backing[start : start + 24] == 7)


@pytest.mark.parametrize("invalid", ["stride", "adjacency", "scale", "expansion", "page_count"])
def test_slot_role_view_rejects_incompatible_physical_layout(monkeypatch, invalid):
    manager, roles, shape, converter, _ = _slot_view_manager(monkeypatch)
    if invalid == "stride":
        manager.impl.get_page_stride = lambda layer, role: 1
    elif invalid == "adjacency":
        manager.impl.get_mem_pool_base_address = lambda layer, role, mode: 1000
    elif invalid == "scale":
        converter.scale = 1
    elif invalid == "expansion":
        converter.expansion = 2
    else:
        manager.impl.get_page_index_upper_bound = lambda layer, role: 1
    with pytest.raises(RuntimeError):
        manager._get_view_by_role_and_layer(42, roles, dtype=torch.float32, page_shape=shape)


def test_qwen4_position_uses_model_owned_slot_view(monkeypatch):
    manager = object.__new__(Qwen4ExpHybridCacheManager)
    manager.qsa_position_layer_id = 42
    manager.qsa_side_planes_size = None
    manager.tokens_per_block = 4
    manager._get_view_by_role_and_layer = Mock(
        return_value=torch.zeros(3, 1, 4, 3, dtype=torch.int32)
    )
    assert manager.get_qsa_position_buffer().shape == (3, 4, 3)
    manager._get_view_by_role_and_layer.assert_called_once()
    manager.qsa_position_layer_id = None
    manager._get_view_by_role_and_layer.reset_mock()
    assert manager.get_qsa_position_buffer() is None
    manager._get_view_by_role_and_layer.assert_not_called()


@pytest.mark.parametrize("kv_layout", ["NHD", "HND"])
def test_qwen4_main_kv_view_supplies_only_logical_geometry(monkeypatch, kv_layout):
    manager = object.__new__(Qwen4ExpHybridCacheManager)
    namespace = Qwen4ExpHybridCacheManager.get_buffers.__globals__
    manager._qsa_enabled = True
    manager.dtype = next(iter(namespace["QSA_SPARSE_KV_CACHE_DTYPES"]))
    manager.kv_cache_type = namespace["CacheTypeCpp"].SELF
    manager.layer_offsets = {42: 0}
    manager.head_dim_per_layer = [3]
    manager.num_kv_heads_per_layer = [2]
    manager.tokens_per_block = 4
    monkeypatch.setitem(namespace, "binding_to_torch_dtype", lambda dtype: torch.bfloat16)
    sentinel = object()
    manager._get_view_by_role_and_layer = Mock(return_value=sentinel)
    assert manager.get_buffers(42, kv_layout) is sentinel
    manager._get_view_by_role_and_layer.assert_called_once_with(
        42,
        (Role.KEY, Role.VALUE),
        dtype=torch.bfloat16,
        page_shape=[4, 2, 3] if kv_layout == "NHD" else [2, 4, 3],
    )
    assert manager.get_buffers(99, kv_layout) is None
    manager.kv_cache_type = namespace["CacheTypeCpp"].SELFKONLY
    with pytest.raises(NotImplementedError, match="both K and V"):
        manager.get_buffers(42, kv_layout)


@pytest.mark.parametrize("invalid", [None, "pool", "scale", "expansion"])
def test_qwen4_attention_pool_layout_validates_backend_contract(invalid):
    manager = object.__new__(Qwen4ExpHybridCacheManager)
    manager.layer_offsets = {42: 0}
    manager.qsa_position_layer_id = 42
    manager.qsa_sparse_layer_ids = [42]
    manager.layer_to_pool_mapping_dict = {0: 0}
    manager.num_attention_op_pools = 1
    converter = SimpleNamespace(scale=6, expansion=1)
    manager.impl = SimpleNamespace(get_page_index_converter=lambda layer, role: converter)
    if invalid == "pool":
        manager.layer_to_pool_mapping_dict[0] = 1
    elif invalid == "scale":
        converter.scale = 0
    elif invalid == "expansion":
        converter.expansion = 2
    if invalid is None:
        assert manager.get_qsa_attention_pool_layout() == (0, 6)
    else:
        with pytest.raises(RuntimeError):
            manager.get_qsa_attention_pool_layout()


@pytest.mark.parametrize("rank, local_layers", [(0, 1), (1, 2)])
def test_qwen4_c1_tail_bytes_per_pp_rank(monkeypatch, rank, local_layers):
    from tensorrt_llm._torch.configs import Qwen4ExpTextConfig
    from tensorrt_llm._torch.models.modeling_utils import ModelConfig
    from tensorrt_llm._torch.modules.qwen4_exp.cache_manager import (
        HOT_COMPACT_INDEX_ENV,
        _qsa_c1_tail_bytes_per_slot,
    )
    from tensorrt_llm.llmapi.llm_args import QSASparseAttentionConfig

    monkeypatch.setenv(HOT_COMPACT_INDEX_ENV, "1")
    monkeypatch.setenv("TRTLLM_QWEN4_EXP_INDEX_KEY_FP8", "1")
    monkeypatch.delenv("TRTLLM_QWEN4_EXP_CTX_COLDIDX", raising=False)
    mapping = Mapping(world_size=2, tp_size=1, pp_size=2, rank=rank)
    config = Qwen4ExpTextConfig(
        architectures=["Qwen4ExpForCausalLM"],
        num_hidden_layers=8,
        layer_types=["full_attention" if i in (3, 5, 7) else "linear_attention" for i in range(8)],
        ple_layer_ids=[],
        ple_conv_kernel_size=4,
        ngram_size=3,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=128,
        indexer_budget=2048,
        indexer_compress_ratio=4,
        torch_dtype="bfloat16",
    )
    model = ModelConfig(
        pretrained_config=config,
        mapping=mapping,
        sparse_attention_config=QSASparseAttentionConfig(),
    )
    estimate = Qwen4ExpHybridCacheManager._extra_state_bytes_per_rank
    expected = _qsa_c1_tail_bytes_per_slot(local_layers)
    assert estimate(model, mapping) == expected
    assert estimate(model, mapping, use_separate_draft_kv_cache=True) == expected
    model.sparse_attention_config = None
    assert estimate(model, mapping) == 0


def test_qwen4_c1_requires_a_local_recurrent_layer_only_for_local_qsa():
    manager = object.__new__(Qwen4ExpHybridCacheManager)
    manager._qsa_enabled = manager._hot_compact_index = True
    manager._is_ple_draft = False
    manager.qsa_sparse_layer_ids = [2, 5]
    manager.layer_offsets = {5: 0}
    manager.local_num_mamba_layers = 0
    with pytest.raises(ValueError, match="local Mamba layer"):
        manager._extra_buffers_per_layer(tokens_per_block=32)
    assert manager.qsa_layer_ordinal(5) == 0
    with pytest.raises(KeyError, match="not a local QSA"):
        manager.qsa_layer_ordinal(2)

    manager.local_num_mamba_layers = 1
    manager.qsa_index_dim = 128
    assert len(manager._qsa_tail_buffer_configs()) == 2
    assert manager._qsa_tail_num_layers == 1

    empty = object.__new__(Qwen4ExpHybridCacheManager)
    empty._qsa_enabled = empty._hot_compact_index = True
    empty.local_num_mamba_layers = 0
    empty.qsa_sparse_layer_ids = [2, 5]
    empty.layer_offsets = {}
    assert empty._extra_buffers_per_layer(tokens_per_block=32) == {}


def test_qwen4_requires_one_mapping_and_skips_nonlocal_layers():
    manager = object.__new__(Qwen4ExpHybridCacheManager)
    manager.qsa_position_layer_id = 42
    manager.qsa_sparse_layer_ids = [42, 43, 99]
    manager.layer_offsets = {42: 0, 43: 1}
    manager.layer_to_pool_mapping_dict = {0: 0, 1: 0}
    manager.num_attention_op_pools = 1
    converters = {
        0: SimpleNamespace(scale=6, expansion=1),
        1: SimpleNamespace(scale=6, expansion=1),
    }
    manager.impl = SimpleNamespace(
        get_page_index_converter=Mock(side_effect=lambda layer, role: converters[layer])
    )
    assert manager.get_qsa_attention_pool_layout() == (0, 6)
    assert {call.args[0] for call in manager.impl.get_page_index_converter.call_args_list} == {0, 1}
    converters[1].scale = 4
    with pytest.raises(RuntimeError, match="do not share"):
        manager.get_qsa_attention_pool_layout()


def test_constructor_validates_before_pool_and_binds_after_slot_capacity(monkeypatch):
    from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager import (
        mamba_cache_manager_v2 as module,
    )

    events = []
    zeros, arange = torch.zeros, torch.arange

    def cpu_zeros(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        if kwargs.get("device") == "cuda":
            kwargs["device"] = "cpu"
        return zeros(*args, **kwargs)

    def cpu_arange(*args, **kwargs):
        if kwargs.get("device") == "cuda":
            kwargs["device"] = "cpu"
        return arange(*args, **kwargs)

    def create_pool(self, *args, **kwargs):
        assert events == ["validate"]
        assert self._state_layout.slot_capacity is None
        assert len(self._get_recurrent_buffer_configs(0)) == 4
        events.append("pool")
        self.max_batch_size = kwargs["max_batch_size"]
        self.mapping = kwargs["mapping"]
        self.layer_offsets = {0: 0, 1: 1}
        self.impl = SimpleNamespace(
            get_buffer_group_id=lambda layer, role: 0,
            get_page_index_scale=lambda layer, role: 1,
            get_page_index_upper_bound=lambda layer, role: 5,
        )

    class ObservedQwen4(Qwen4ExpHybridCacheManager):
        def _initialize_spec_state(self):
            state = super()._initialize_spec_state()
            events.append("validate")
            return state

        def _get_state_buffer(self, local_layer_idx, role, dtype, state_shape):
            assert events[:2] == ["validate", "pool"]
            assert self._state_layout.slot_capacity == 5
            events.append(role)
            return zeros([5, *state_shape], dtype=dtype)

    monkeypatch.setattr(module.KVCacheManagerV2, "__init__", create_pool)
    monkeypatch.setattr(module, "get_pp_layers", lambda *args, **kwargs: ([0, 1], None))
    monkeypatch.setattr(torch, "zeros", cpu_zeros)
    monkeypatch.setattr(torch, "arange", cpu_arange)
    config = SimpleNamespace(enable_block_reuse=False)
    config.model_copy = lambda **kwargs: config
    params = Qwen4ExpPLECacheParams(
        ple_layer_mask=[True, False],
        num_ple_layers=1,
        short_conv_channels=16,
        short_conv_state_len=6,
        ngram_context_len=2,
        conv_state_dtype=torch.bfloat16,
    )
    from tensorrt_llm._torch.pyexecutor.config_utils import MambaKVCacheParams

    manager = ObservedQwen4(
        mamba_params=MambaKVCacheParams(
            state_size=4,
            conv_kernel=4,
            num_heads=2,
            n_groups=2,
            head_dim=4,
            mamba_layer_mask=[True, False],
            target_full_attention_layer_mask=[False, True],
            num_mamba_layers=1,
            num_draft_layers=0,
            dtype=torch.float32,
            mamba_ssm_cache_dtype=torch.float32,
        ),
        kv_cache_config=config,
        kv_cache_type=module.CacheTypeCpp.SELF,
        num_kv_heads=2,
        head_dim=4,
        tokens_per_block=32,
        max_seq_len=128,
        max_batch_size=2,
        mapping=Mapping(world_size=1, rank=0, tp_size=1, pp_size=1),
        layer_mask=[False, True],
        use_replay_state_update=False,
        qwen4_exp_ple_cache_params=params,
    )
    assert events == [
        "validate",
        "pool",
        MambaRole.SSM_STATE,
        MambaRole.CONV_STATE,
        PLE_CONV_STATE,
        PLE_NGRAM_CONTEXT,
    ]
    assert manager.ple_layer_cache(0)[0].shape == (5, 16, 6)


@pytest.mark.post_merge
@pytest.mark.parametrize("model_type", ["nemotron_hybrid", "qwen3_next", "kimi_linear"])
@pytest.mark.parametrize("enabled", [False, True])
def test_legacy_constructor_resolves_model_replay(monkeypatch, model_type, enabled):
    from tensorrt_llm._torch.modules.fla import cache_manager as gdn
    from tensorrt_llm._torch.modules.kimi_kda import cache_manager as kda
    from tensorrt_llm._torch.modules.mamba import cache_manager as mamba
    from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager import legacy

    spec = SimpleNamespace(tokens_per_gen_step=4)
    selectors = [
        Mock(return_value=SimpleNamespace(uses_replay=enabled)),
        Mock(return_value=object() if enabled else None),
        Mock(return_value=SimpleNamespace(num_speculative_tokens=3) if enabled else None),
    ]
    monkeypatch.setattr(mamba, "select_mamba2_state", selectors[0])
    monkeypatch.setattr(gdn, "select_gdn_replay_state", selectors[1])
    monkeypatch.setattr(kda, "select_kda_replay_state", selectors[2])
    mamba_init, kv_init = Mock(), Mock()
    monkeypatch.setattr(legacy.MambaCacheManager, "__init__", mamba_init)
    monkeypatch.setattr(legacy.KVCacheManager, "__init__", kv_init)
    legacy.MixedMambaHybridCacheManager(
        4,
        4,
        2,
        2,
        4,
        1,
        [True, False],
        torch.float32,
        torch.float32,
        SimpleNamespace(enable_block_reuse=False),
        legacy.CacheTypeCpp.SELF,
        num_layers=1,
        layer_mask=[False, True],
        num_kv_heads=2,
        head_dim=4,
        tokens_per_block=32,
        max_seq_len=128,
        max_batch_size=2,
        mapping=Mapping(world_size=1, tp_size=1, pp_size=1),
        spec_config=spec,
        model_type=model_type,
        use_replay_state_update=None,
    )
    expected_selector = ["nemotron_hybrid", "qwen3_next", "kimi_linear"].index(model_type)
    assert [selector.call_count for selector in selectors] == [
        int(i == expected_selector) for i in range(3)
    ]
    kwargs = mamba_init.call_args.kwargs
    assert kwargs["model_type"] == (
        "nemotron_hybrid" if model_type == "nemotron_hybrid" else "qwen3_next"
    )
    assert kwargs["use_replay_state_update"] == (enabled and model_type != "kimi_linear")
    assert kwargs["kda_replay_num_spec"] == (3 if enabled and model_type == "kimi_linear" else None)
    kv_init.assert_called_once()


@pytest.mark.post_merge
@pytest.mark.parametrize("requested", [False, True])
def test_legacy_replay_explicit_override_bypasses_auto_selection(monkeypatch, requested):
    from tensorrt_llm._torch.modules.mamba import cache_manager as mamba
    from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager import legacy

    selector = Mock(side_effect=AssertionError("Explicit replay flag must bypass selection"))
    monkeypatch.setattr(mamba, "select_mamba2_state", selector)
    assert legacy._resolve_legacy_replay_options(
        legacy.CppMambaHybridCacheManager,
        "nemotron_hybrid",
        object(),
        torch.float32,
        False,
        requested,
    ) == ("nemotron_hybrid", requested, None)
    selector.assert_not_called()


@pytest.mark.post_merge
def test_legacy_kda_replay_retains_cpp_manager_gate(monkeypatch):
    from tensorrt_llm._torch.modules.kimi_kda import _kda_kernels
    from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager import legacy

    monkeypatch.setattr(_kda_kernels, "is_kda_mtp_verify_available", lambda: True)
    spec = SimpleNamespace(tokens_per_gen_step=4)
    for manager_cls, expected in (
        (legacy.MixedMambaHybridCacheManager, 3),
        (legacy.CppMambaHybridCacheManager, None),
    ):
        assert legacy._resolve_legacy_replay_options(
            manager_cls,
            "kimi_linear",
            spec,
            torch.float32,
            False,
            False,
        ) == ("qwen3_next", False, expected)


_FP4_MLA_PRETRAINED_CONFIG = SimpleNamespace(kv_lora_rank=512, qk_rope_head_dim=64)


def _configure_attention_layout(manager, config, *, dtype, kv_cache_type, pretrained_config):
    return manager._configure_attention_cache_layout(
        config,
        kv_cache_type,
        dtype=dtype,
        tokens_per_block=128,
        head_dim=576,
        spec_config=None,
        mapping=Mapping(),
        pretrained_config=pretrained_config,
        is_disagg=False,
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize("manager_cls", [MambaHybridCacheManagerV2, Glm5NextCacheManager])
def test_shared_hybrid_manager_keeps_the_v2_attention_layout(manager_cls):
    """Only Kimi K3 selects the FP4 MLA layout; the shared manager keeps the V2 layout."""
    from tensorrt_llm._torch.pyexecutor.resource_manager import CacheTypeCpp, DataType

    manager = object.__new__(manager_cls)
    config = KvCacheConfig(dtype="nvfp4")

    assert (
        manager._configure_attention_cache_layout(
            config,
            CacheTypeCpp.SELFKONLY,
            dtype=DataType.NVFP4,
            tokens_per_block=128,
            head_dim=576,
            spec_config=None,
            mapping=Mapping(),
            pretrained_config=_FP4_MLA_PRETRAINED_CONFIG,
        )
        is config
    )
    assert manager._attention_cache_layout_policy is None
    assert manager_cls._estimate_attention_cache_cost(
        SimpleNamespace(), Mapping(), max_batch_size=4, tokens_per_block=128
    ) == (None, 0, 0)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "dtype_name, kv_cache_type_name, pretrained_config, selects",
    [
        ("NVFP4", "SELFKONLY", _FP4_MLA_PRETRAINED_CONFIG, True),
        ("FP8", "SELFKONLY", _FP4_MLA_PRETRAINED_CONFIG, False),
        ("NVFP4", "SELF", _FP4_MLA_PRETRAINED_CONFIG, False),
        ("NVFP4", "SELFKONLY", SimpleNamespace(kv_lora_rank=512), False),
        ("NVFP4", "SELFKONLY", None, False),
    ],
)
def test_kimi_k3_selects_the_fp4_mla_layout_for_an_nvfp4_latent_cache(
    monkeypatch, dtype_name, kv_cache_type_name, pretrained_config, selects
):
    """Kimi K3 composes the FP4 MLA layout for an NVFP4 K-only MLA latent cache, else keeps V2's."""
    from tensorrt_llm._torch.attention.backends.fp4_mla.cache_manager import (
        Fp4MlaV2CacheLayoutPolicy,
    )
    from tensorrt_llm._torch.pyexecutor.resource_manager import CacheTypeCpp, DataType

    configured = []
    returned = KvCacheConfig(dtype="nvfp4", enable_partial_reuse=False)

    def configure_manager(manager, kv_cache_config, kv_cache_type, **kwargs):
        configured.append((manager, kv_cache_type, kwargs))
        manager._attention_cache_layout_policy = Fp4MlaV2CacheLayoutPolicy
        return returned

    monkeypatch.setattr(
        Fp4MlaV2CacheLayoutPolicy, "configure_manager", staticmethod(configure_manager)
    )
    manager = object.__new__(KimiK3HybridCacheManager)
    config = KvCacheConfig(dtype="nvfp4")
    result = _configure_attention_layout(
        manager,
        config,
        dtype=getattr(DataType, dtype_name),
        kv_cache_type=getattr(CacheTypeCpp, kv_cache_type_name),
        pretrained_config=pretrained_config,
    )

    if selects:
        assert result is returned
        assert manager._attention_cache_layout_policy is Fp4MlaV2CacheLayoutPolicy
        ((target, kv_cache_type, kwargs),) = configured
        assert target is manager and kv_cache_type == CacheTypeCpp.SELFKONLY
        assert kwargs["pretrained_config"] is pretrained_config
        assert (kwargs["tokens_per_block"], kwargs["head_dim"]) == (128, 576)
    else:
        assert result is config
        assert configured == []
        assert manager._attention_cache_layout_policy is None


@pytest.mark.cpu_only
def test_kimi_k3_estimates_the_fp4_mla_attention_cost(monkeypatch):
    """Kimi K3 costs FP4 MLA pages and HP rings for an FP4 MLA model, the generic estimate otherwise."""
    from tensorrt_llm._torch.attention.backends.fp4_mla import cache_manager as fp4_mla
    from tensorrt_llm._torch.modules.kimi_kda import cache_manager as kda_cache_manager

    calls = []

    def fp4_cost(model_config, mapping, num_layers=None, **kwargs):
        calls.append((num_layers, kwargs))
        # One 1000-byte HP ring per resident sequence, the GEN preemption headroom included.
        return 40, (kwargs["max_batch_size"] + kwargs.get("gen_preemption_headroom", 0)) * 1000

    monkeypatch.setattr(
        fp4_mla.Fp4MlaKVCacheManagerV2, "get_cache_size_per_token", staticmethod(fp4_cost)
    )
    monkeypatch.setattr(
        kda_cache_manager, "_get_local_mamba_cache_layout", lambda *args, **kwargs: (None, 2, 3)
    )

    def model_config(fp4_kv_cache):
        return SimpleNamespace(
            pretrained_config=_FP4_MLA_PRETRAINED_CONFIG,
            quant_config=SimpleNamespace(
                quant_mode=SimpleNamespace(has_fp4_kv_cache=lambda: fp4_kv_cache)
            ),
        )

    mapping = Mapping()
    assert KimiK3HybridCacheManager._estimate_attention_cache_cost(
        model_config(True), mapping, max_batch_size=4, tokens_per_block=128, is_disagg=True
    ) == (40, 4000, 1000)
    ((num_layers, kwargs),) = calls
    assert num_layers == 3
    assert kwargs["tokens_per_block"] == 128 and kwargs["is_disagg"] is True
    # The paused residents of GEN slot preemption keep their HP rings: six rings for
    # four requests and a headroom of two, and still one ring per sequence.
    assert KimiK3HybridCacheManager._estimate_attention_cache_cost(
        model_config(True),
        mapping,
        max_batch_size=4,
        tokens_per_block=128,
        gen_preemption_headroom=2,
    ) == (40, 6000, 1000)
    assert calls[-1][1]["gen_preemption_headroom"] == 2
    assert KimiK3HybridCacheManager._estimate_attention_cache_cost(
        model_config(False), mapping, max_batch_size=4, tokens_per_block=128
    ) == (None, 0, 0)


def _hybrid_fp4_mla_model_config(pretrained_config):
    from tensorrt_llm.models.modeling_utils import QuantConfig
    from tensorrt_llm.quantization import QuantAlgo

    return SimpleNamespace(
        pretrained_config=pretrained_config,
        sparse_attention_config=None,
        quant_config=QuantConfig(kv_cache_quant_algo=QuantAlgo.NVFP4),
        attn_backend="TRTLLM",
        get_num_mamba_layers=lambda: 2,
    )


@pytest.mark.cpu_only
def test_fp4_mla_route_rejects_a_hybrid_family_other_than_kimi_k3():
    """No hybrid family but Kimi K3 has an FP4 MLA layout, so the route fails rather than build
    the shared manager without one."""
    from tensorrt_llm._torch.pyexecutor._util import get_kv_cache_manager_cls

    # A Nemotron-H hybrid pattern with MLA attention geometry.
    config = SimpleNamespace(
        architectures=["NemotronHForCausalLM"],
        model_type="nemotron_h",
        hybrid_override_pattern="M*",
        kv_lora_rank=512,
        qk_rope_head_dim=64,
    )
    with pytest.raises(
        ValueError, match="NemotronHybridCacheManager does not compose the FP4 MLA cache layout"
    ):
        get_kv_cache_manager_cls(
            _hybrid_fp4_mla_model_config(config),
            KvCacheConfig(use_kv_cache_manager_v2=True, enable_kv_pool_rebalance=False),
        )


@pytest.mark.cpu_only
def test_fp4_mla_route_builds_the_kimi_k3_manager():
    from tensorrt_llm._torch.pyexecutor._util import get_kv_cache_manager_cls

    config = SimpleNamespace(
        architectures=["KimiLinearForCausalLM"],
        model_type="kimi_linear",
        linear_attn_config={"full_attn_layers": [2]},
        kv_lora_rank=512,
        qk_rope_head_dim=64,
    )
    assert (
        get_kv_cache_manager_cls(
            _hybrid_fp4_mla_model_config(config),
            KvCacheConfig(use_kv_cache_manager_v2=True, enable_kv_pool_rebalance=False),
        )
        is KimiK3HybridCacheManager
    )


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("rows", [(0, 1), (2, 0)])
def test_inforward_restore_rows(fused, rows):
    snapshots = InforwardSnapshots(fused_restore=fused)
    snapshots._stage_ssm = torch.arange(24, device="cuda").view(1, 3, 8)
    snapshots._stage_conv = torch.arange(9, dtype=torch.int32, device="cuda").view(1, 3, 3)
    snapshots.plan = {i: InforwardSnapshotEntry(row, 8, 8, 1) for i, row in enumerate(rows)}
    manager = SimpleNamespace(
        kv_cache_map={
            i: SimpleNamespace(is_active=True, get_ssm_block_base_index=lambda _, slot=slot: slot)
            for i, slot in enumerate((3, 1))
        },
        ssm_layer_group_id=0,
        all_ssm_states=[torch.zeros(4, 8, dtype=torch.long, device="cuda")],
        all_conv_states=[torch.zeros(4, 3, dtype=torch.int32, device="cuda")],
        _stream=torch.cuda.current_stream(),
    )
    batch = SimpleNamespace(
        context_requests=[SimpleNamespace(py_request_id=i, is_dummy_request=True) for i in range(2)]
    )
    snapshots.finish(manager, batch)
    for pool, stage in (
        (manager.all_ssm_states[0], snapshots._stage_ssm[0]),
        (manager.all_conv_states[0], snapshots._stage_conv[0]),
    ):
        assert torch.equal(pool[[3, 1]], stage[list(rows)])
        assert not pool[[0, 2]].any()
    assert (snapshots._fused_plan is not None) == fused


def test_qwen4_inforward_snapshot_stages_and_restores_ple_state(monkeypatch):
    """Qwen4-Exp stages each local PLE layer's state beside the GDN rows and restores it.

    The floor on chunk tokens before P is the larger of the model's request and the PLE windows.
    """
    manager = object.__new__(Qwen4ExpHybridCacheManager)

    def base_setup(self):
        self._inforward_snapshots.rows = 2
        self._inforward_snapshots.min_main = 3

    monkeypatch.setattr(InforwardSnapshotHost, "_setup_inforward_snapshots", base_setup)
    manager._inforward_snapshots = InforwardSnapshots()
    manager.all_ssm_states = [torch.empty(1, 2, 1)]
    manager._inforward_min_main_request = 65
    manager._hot_compact_index = False
    manager._inforward_stage_ple = {}
    manager._ple_layer_ids = [5, 9]
    manager.layer_offsets = {5: 0}  # layer 9 lives on another PP rank
    manager._ple_conv_state_shape = [8, 9]
    manager._ple_ngram_context_shape = [2]
    manager._ple_conv_state_dtype = torch.bfloat16
    manager._setup_inforward_snapshots()

    assert set(manager._inforward_stage_ple) == {5}
    stage_conv, stage_ngram = manager.inforward_ple_stage_views(5)
    assert stage_conv.shape == (2, 8, 9) and stage_conv.dtype == torch.bfloat16
    assert stage_ngram.shape == (2, 2) and stage_ngram.dtype == torch.long
    assert manager.inforward_ple_stage_views(9) is None
    assert manager.inforward_snapshot_min_main == 65

    manager._ple_conv_states = {5: torch.zeros(4, 8, 9, dtype=torch.bfloat16)}
    manager._ple_ngram_contexts = {5: torch.zeros(4, 2, dtype=torch.long)}
    buffers = manager._inforward_extra_restore_buffers()
    assert [(pool.data_ptr(), stage.data_ptr()) for pool, stage in buffers] == [
        (manager._ple_conv_states[5].data_ptr(), stage_conv.data_ptr()),
        (manager._ple_ngram_contexts[5].data_ptr(), stage_ngram.data_ptr()),
    ]


@pytest.mark.cpu_only
def test_gdn_replay_variants_are_concrete_and_mutually_exclusive():
    with pytest.raises(TypeError):
        GDNReplayState(3)

    layout = _layout()
    views = _state_views()
    cached = GDNCachedReplayState(3)
    ring = GDNFlashInferRingReplayState(3)
    cached.bind(layout, views.all_ssm_states, views.all_conv_states)
    ring.bind(layout, views.all_ssm_states, views.all_conv_states)

    cached_lc = cached.make_layer_cache(0, views.all_conv_states[0], views.all_ssm_states[0])
    ring_lc = ring.make_layer_cache(0, views.all_conv_states[0], views.all_ssm_states[0])
    assert cached_lc.gdn_verify_mode is GDNVerifyMode.CACHED_REPLAY
    assert ring_lc.gdn_verify_mode is GDNVerifyMode.FLASHINFER_RING_REPLAY
    assert cached_lc.old_x is not None and cached_lc.cache_base is None
    assert ring_lc.cache_base is not None and ring_lc.old_x is None
    for attr in ("k_ring", "u_ring", "g_ring", "cache_base"):
        assert not hasattr(cached, attr)
    assert not hasattr(ring, "old_x")


@pytest.mark.cpu_only
def test_kda_replay_state_stays_concrete_and_exposes_verify_modes():
    state = KDAReplayState(2)
    assert type(state) is KDAReplayState
    layout = _layout()
    views = _state_views()
    state.bind(layout, views.all_ssm_states, views.all_conv_states)
    lc = state.make_layer_cache(0, views.all_conv_states[0], views.all_ssm_states[0])
    assert lc.kda_verify_mode is KDAVerifyMode.FUSED_REPLAY
    assert lc.uniform_verify_steps == 3
    empty_lc = KDAReplayLayerCache(conv=views.all_conv_states[0], temporal=views.all_ssm_states[0])
    assert empty_lc.kda_verify_mode is KDAVerifyMode.INTERMEDIATE

    inter = KDAIntermediateState()
    inter.bind(layout, views.all_ssm_states, views.all_conv_states)
    inter_lc = inter.make_layer_cache(0, views.all_conv_states[0], views.all_ssm_states[0])
    assert inter_lc.kda_verify_mode is KDAVerifyMode.INTERMEDIATE
    assert inter_lc.uniform_verify_steps == 3


@pytest.mark.cpu_only
def test_unified_startup_gates_across_all_three_families(monkeypatch):
    from tensorrt_llm._torch.modules.kimi_kda import _kda_kernels

    assert uses_mamba_ssm_stochastic_rounding(True, torch.float16)
    assert not uses_mamba_ssm_stochastic_rounding(True, torch.bfloat16)
    assert not uses_mamba_ssm_stochastic_rounding(False, torch.float16)

    good_layer = SimpleNamespace(
        conv1d=SimpleNamespace(bias=None),
        activation="silu",
        fused_verify=False,
        norm=SimpleNamespace(fp8_scale=None),
    )
    assert gdn_mtp_replay_layer_unsupported_reason(good_layer) is None
    assert (
        gdn_mtp_replay_layer_unsupported_reason(
            SimpleNamespace(
                conv1d=SimpleNamespace(bias=torch.zeros(4)),
                activation="silu",
                fused_verify=False,
                norm=SimpleNamespace(fp8_scale=None),
            )
        )
        is not None
    )
    assert (
        gdn_mtp_replay_layer_unsupported_reason(
            SimpleNamespace(
                conv1d=SimpleNamespace(bias=None),
                activation="relu",
                fused_verify=False,
                norm=SimpleNamespace(fp8_scale=None),
            )
        )
        is not None
    )
    assert (
        gdn_mtp_replay_layer_unsupported_reason(
            SimpleNamespace(
                conv1d=SimpleNamespace(bias=None),
                activation="silu",
                fused_verify=True,
                norm=SimpleNamespace(fp8_scale=torch.tensor(0.5)),
            )
        )
        is not None
    )

    monkeypatch.setattr(_kda_kernels, "is_kda_mtp_verify_available", lambda: True)
    monkeypatch.setattr(_kda_kernels, "kda_mtp_max_num_spec", lambda: 7)
    spec = SimpleNamespace(tokens_per_gen_step=4)
    assert (
        get_kda_replay_num_spec(spec, manager_supports_replay=True, head_k_dim=128, head_dim=128)
        == 3
    )
    assert (
        get_kda_replay_num_spec(spec, manager_supports_replay=True, head_k_dim=64, head_dim=128)
        is None
    )
    assert (
        get_kda_replay_num_spec(spec, manager_supports_replay=True, head_k_dim=128, head_dim=64)
        is None
    )


@pytest.mark.post_merge
@pytest.mark.cpu_only
def test_v1_legacy_state_and_managers_expose_verify_mode_contract():
    from tensorrt_llm._torch.modules.fla.cached_replay import CACHED_REPLAY_PARTITION_MIN_BATCH_SIZE
    from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager.legacy import (
        CppMambaHybridCacheManager,
        MambaCacheManager,
        MixedMambaHybridCacheManager,
        PythonMambaCacheManager,
    )

    conv = torch.zeros(2, 4, 3)
    ssm = torch.zeros(2, 2, 4, 4)
    base = PythonMambaCacheManager.State(conv=conv, temporal=ssm)
    assert base.mamba2_verify_mode is Mamba2VerifyMode.INTERMEDIATE
    assert base.gdn_verify_mode is GDNVerifyMode.INTERMEDIATE
    assert base.kda_verify_mode is KDAVerifyMode.INTERMEDIATE

    pnat = torch.zeros(2, dtype=torch.int32)
    buf_idx = torch.zeros(2, dtype=torch.int32)
    inter_idx = torch.arange(2, dtype=torch.int32)
    replay_spec = PythonMambaCacheManager.SpeculativeState(
        conv=conv,
        temporal=ssm,
        old_x=torch.zeros(2, 2, 4, 2, 4),
        prev_num_accepted_tokens=pnat,
        cache_buf_idx=buf_idx,
    )
    assert replay_spec.mamba2_verify_mode is Mamba2VerifyMode.REPLAY
    assert replay_spec.gdn_verify_mode is GDNVerifyMode.CACHED_REPLAY
    assert replay_spec.kda_verify_mode is KDAVerifyMode.INTERMEDIATE

    kda_spec = PythonMambaCacheManager.SpeculativeState(
        conv=conv, temporal=ssm, kda_k_cache=torch.zeros(2, 3, 16)
    )
    assert kda_spec.kda_verify_mode is KDAVerifyMode.FUSED_REPLAY
    assert kda_spec.uniform_verify_steps == 4

    py_mgr = object.__new__(PythonMambaCacheManager)
    py_mgr.mamba_cache = replay_spec
    py_mgr._use_replay_state_update = True
    py_mgr._use_kda_replay_update = False
    py_mgr.replay_step_width = 3
    py_mgr.replay_history_size = 4
    py_mgr.intermediate_state_indices = inter_idx
    assert py_mgr.mamba2_verify_mode is Mamba2VerifyMode.REPLAY
    assert py_mgr.gdn_verify_mode is GDNVerifyMode.CACHED_REPLAY
    assert py_mgr.kda_verify_mode is KDAVerifyMode.INTERMEDIATE
    assert py_mgr.all_layer_state_pools() == (ssm, conv)
    assert not py_mgr.gdn_replay_partitioned(CACHED_REPLAY_PARTITION_MIN_BATCH_SIZE - 1)
    assert py_mgr.gdn_replay_partitioned(CACHED_REPLAY_PARTITION_MIN_BATCH_SIZE)

    for wrapper_cls in (MambaCacheManager, MixedMambaHybridCacheManager):
        wrapper = object.__new__(wrapper_cls)
        wrapper._impl = py_mgr
        assert wrapper.mamba2_verify_mode is Mamba2VerifyMode.REPLAY
        assert wrapper.gdn_verify_mode is GDNVerifyMode.CACHED_REPLAY
        assert wrapper.kda_verify_mode is KDAVerifyMode.INTERMEDIATE
        assert wrapper.all_layer_state_pools() == (ssm, conv)
        assert wrapper.intermediate_state_indices is inter_idx
        assert not wrapper.gdn_replay_partitioned(CACHED_REPLAY_PARTITION_MIN_BATCH_SIZE - 1)
        assert wrapper.gdn_replay_partitioned(CACHED_REPLAY_PARTITION_MIN_BATCH_SIZE)

    py_mgr._use_replay_state_update = False
    py_mgr._use_kda_replay_update = True
    assert py_mgr.mamba2_verify_mode is Mamba2VerifyMode.INTERMEDIATE
    assert py_mgr.gdn_verify_mode is GDNVerifyMode.INTERMEDIATE
    assert py_mgr.kda_verify_mode is KDAVerifyMode.FUSED_REPLAY

    cpp_mgr = object.__new__(CppMambaHybridCacheManager)
    cpp_mgr._use_replay_state_update = True
    cpp_mgr._use_kda_replay_update = False
    cpp_mgr.prev_num_accepted_tokens = pnat
    cpp_mgr.cache_buf_idx = buf_idx
    cpp_mgr.replay_step_width = 3
    cpp_mgr.replay_history_size = 4
    cpp_mgr.all_ssm_states = ssm
    cpp_mgr.all_conv_states = conv
    cpp_mgr.gdn_fused_verify = False
    cpp_mgr.intermediate_state_indices = inter_idx
    assert cpp_mgr.mamba2_verify_mode is Mamba2VerifyMode.REPLAY
    assert cpp_mgr.gdn_verify_mode is GDNVerifyMode.CACHED_REPLAY
    assert cpp_mgr.kda_verify_mode is KDAVerifyMode.INTERMEDIATE
    assert cpp_mgr.all_layer_state_pools() == (ssm, conv)
    assert cpp_mgr.intermediate_state_indices is inter_idx
    assert not cpp_mgr.gdn_replay_partitioned(CACHED_REPLAY_PARTITION_MIN_BATCH_SIZE - 1)
    assert cpp_mgr.gdn_replay_partitioned(CACHED_REPLAY_PARTITION_MIN_BATCH_SIZE)

    cpp_mgr._use_replay_state_update = False
    cpp_mgr._use_kda_replay_update = True
    cpp_mgr.all_ssm_states = None
    assert cpp_mgr.mamba2_verify_mode is Mamba2VerifyMode.INTERMEDIATE
    assert cpp_mgr.gdn_verify_mode is GDNVerifyMode.INTERMEDIATE
    assert cpp_mgr.kda_verify_mode is KDAVerifyMode.FUSED_REPLAY
    assert cpp_mgr.all_layer_state_pools() is None


@pytest.mark.cpu_only
@pytest.mark.parametrize("manager_cls", [Qwen35HybridCacheManager, Qwen4ExpHybridCacheManager])
def test_gdn_mixin_all_layer_state_pools_caches_and_invalidates(monkeypatch, manager_cls):
    from tensorrt_llm._torch.modules.fla import cache_manager as fla_cm

    stack_calls = 0

    def alias_stack(views):
        nonlocal stack_calls
        stack_calls += 1
        ref = views[0]
        layer_stride = (views[1].data_ptr() - ref.data_ptr()) // ref.element_size()
        return ref.as_strided((len(views), *ref.shape), (layer_stride, *ref.stride()))

    monkeypatch.setattr(fla_cm, "_stack_state_views", alias_stack)
    monkeypatch.setattr(MambaHybridCacheManagerV2, "_restore_memory_bindings", lambda self: None)
    ssm_pool = torch.ones(2, 5, 2, 4, 4)
    conv_pool = torch.ones(2, 5, 24, 3)
    manager = object.__new__(manager_cls)
    manager.all_ssm_states = list(ssm_pool.unbind(0))
    manager.all_conv_states = list(conv_pool.unbind(0))
    manager._gdn_stacked_pools_cache = None
    manager._speculative_state = None
    manager._replay_region = None
    manager._inforward_snapshots = InforwardSnapshots()
    manager.local_num_mamba_layers = 2
    if manager_cls is Qwen4ExpHybridCacheManager:
        manager._ple_region = None

    first = manager.all_layer_state_pools()
    assert first is not None and stack_calls == 2
    assert manager.all_layer_state_pools() is first and stack_calls == 2
    assert not hasattr(manager, "_gdn_stacked_pools")

    # Resetting a slot through the stacked views writes directly into the backing pools.
    first[0][:, 0].zero_()
    first[1][:, 0].zero_()
    assert torch.count_nonzero(ssm_pool[:, 0]) == 0
    assert torch.all(ssm_pool[:, 1:] == 1)
    assert torch.count_nonzero(conv_pool[:, 0]) == 0
    assert torch.all(conv_pool[:, 1:] == 1)

    # _restore_memory_bindings clears the cache even when base pointers stay unchanged.
    manager._restore_memory_bindings()
    restored = manager.all_layer_state_pools()
    assert restored is not None and restored is not first and stack_calls == 4

    other_ssm = torch.zeros(2, 5, 2, 4, 4)
    other_conv = torch.zeros(2, 5, 24, 3)
    manager.all_ssm_states = list(other_ssm.unbind(0))
    manager.all_conv_states = list(other_conv.unbind(0))
    second = manager.all_layer_state_pools()
    assert second is not None and second is not restored and stack_calls == 6

    _shutdown_manager(manager, monkeypatch)
    assert manager._gdn_stacked_pools_cache is None


@pytest.mark.cpu_only
def test_layer_cache_at_layer_idx_preserves_verify_mode():
    from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.ops.cache.k3_ull_cache_manager import (
        K3UllKdaLayerCache,
    )
    from tensorrt_llm._torch.modules.kimi_kda.cache_manager import KDAMtpReplayLayerCache

    conv = torch.zeros(2, 4, 12, 3)
    ssm = torch.zeros(2, 4, 2, 4, 4)
    cases = [
        (
            Mamba2LayerCache(
                conv=conv,
                temporal=ssm,
                verify_mode=Mamba2VerifyMode.REPLAY,
                old_x=torch.zeros(2, 4, 3, 2, 4),
            ),
            "mamba2_verify_mode",
            Mamba2VerifyMode.REPLAY,
        ),
        (
            GDNLayerCache(
                conv=conv,
                temporal=ssm,
                verify_mode=GDNVerifyMode.MTP_REPLAY,
                old_x=torch.zeros(2, 4, 3, 2, 4),
            ),
            "gdn_verify_mode",
            GDNVerifyMode.MTP_REPLAY,
        ),
        (
            KDAIntermediateLayerCache(
                conv=conv,
                temporal=ssm,
                verify_mode=KDAVerifyMode.INTERMEDIATE,
                intermediate_ssm=torch.zeros(2, 4, 3, 2, 4, 4),
            ),
            "kda_verify_mode",
            KDAVerifyMode.INTERMEDIATE,
        ),
        (
            KDAReplayLayerCache(
                conv=conv,
                temporal=ssm,
                verify_mode=KDAVerifyMode.FUSED_REPLAY,
                kda_conv_q=torch.zeros(2, 4, 4, 5),
                kda_k_cache=torch.zeros(2, 4, 2, 4),
            ),
            "kda_verify_mode",
            KDAVerifyMode.FUSED_REPLAY,
        ),
        (
            KDAMtpReplayLayerCache(
                conv=conv,
                temporal=ssm,
                verify_mode=KDAVerifyMode.MTP_REPLAY,
                history_k=torch.zeros(2, 4, 2, 16, 4),
                candidate_x=torch.zeros(2, 4, 3, 12),
            ),
            "kda_verify_mode",
            KDAVerifyMode.MTP_REPLAY,
        ),
        (
            K3UllKdaLayerCache(
                conv=conv,
                temporal=ssm,
                verify_mode=KDAVerifyMode.CHECKPOINT,
                kda_ckpt=torch.zeros(2, 4, 3, 2, 4, 4),
            ),
            "kda_verify_mode",
            KDAVerifyMode.CHECKPOINT,
        ),
    ]
    for cache, prop, expected_mode in cases:
        sliced = cache.at_layer_idx(1)
        assert type(sliced) is type(cache)
        assert isinstance(
            sliced,
            (
                Mamba2LayerCache,
                GDNLayerCache,
                KDAIntermediateLayerCache,
                KDAReplayLayerCache,
                KDAMtpReplayLayerCache,
            ),
        )
        assert sliced.conv.data_ptr() == conv[1].data_ptr()
        assert sliced.temporal.data_ptr() == ssm[1].data_ptr()
        assert sliced.verify_mode is expected_mode
        assert getattr(sliced, prop) is expected_mode


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "manager_cls,prop,expected_manager_mode,expected_layer_mode",
    [
        (NemotronHybridCacheManager, "mamba2_verify_mode", None, Mamba2VerifyMode.INTERMEDIATE),
        (Qwen35HybridCacheManager, "gdn_verify_mode", None, GDNVerifyMode.INTERMEDIATE),
        (Qwen4ExpHybridCacheManager, "gdn_verify_mode", None, GDNVerifyMode.INTERMEDIATE),
        (
            KimiK3HybridCacheManager,
            "kda_verify_mode",
            KDAVerifyMode.INTERMEDIATE,
            KDAVerifyMode.INTERMEDIATE,
        ),
        (
            Glm5NextCacheManager,
            "kda_verify_mode",
            KDAVerifyMode.INTERMEDIATE,
            KDAVerifyMode.INTERMEDIATE,
        ),
    ],
)
def test_non_spec_mamba_layer_cache_returns_plain_two_field_view(
    manager_cls, prop, expected_manager_mode, expected_layer_mode
):
    from dataclasses import fields

    conv = torch.zeros(4, 12, 3)
    ssm = torch.zeros(4, 2, 4, 4)
    manager = object.__new__(manager_cls)
    manager.spec_config = None
    manager._speculative_state = None
    if issubclass(manager_cls, KDAReplayHost):
        manager._kda_replay = None
    manager.get_conv_states = lambda layer_idx: conv
    manager.get_ssm_states = lambda layer_idx: ssm

    assert getattr(manager, prop) is expected_manager_mode
    layer_cache = manager.mamba_layer_cache(0)
    assert isinstance(layer_cache, MambaLayerCache)
    assert tuple(f.name for f in fields(layer_cache)) == ("conv", "temporal")
    assert layer_cache.conv is conv and layer_cache.temporal is ssm
    assert getattr(layer_cache, prop) is expected_layer_mode
    if issubclass(manager_cls, KDAReplayHost):
        from tensorrt_llm._torch.modules.kimi_kda.cache_manager import _PlainKDALayerCache

        assert isinstance(layer_cache, _PlainKDALayerCache)
        with pytest.raises(RuntimeError, match="ragged speculative verification"):
            _ = layer_cache.uniform_verify_steps


@pytest.mark.post_merge
@pytest.mark.cpu_only
def test_v1_verify_mode_does_not_call_get_replay_state_update_metadata(monkeypatch):
    from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager.legacy import (
        CppMambaHybridCacheManager,
        PythonMambaCacheManager,
    )

    conv = torch.zeros(2, 4, 12, 3)
    ssm = torch.zeros(2, 4, 2, 4, 4)
    pnat = torch.zeros(4, dtype=torch.int32)
    buf_idx = torch.zeros(4, dtype=torch.int32)

    py_mgr = object.__new__(PythonMambaCacheManager)
    py_mgr.mamba_cache = PythonMambaCacheManager.SpeculativeState(
        conv=conv,
        temporal=ssm,
        old_x=torch.zeros(2, 4, 3, 2, 4),
        prev_num_accepted_tokens=pnat,
        cache_buf_idx=buf_idx,
    )
    py_mgr._use_replay_state_update = True
    py_mgr.replay_step_width = 3
    py_mgr.replay_history_size = 4

    cpp_mgr = object.__new__(CppMambaHybridCacheManager)
    cpp_mgr._use_replay_state_update = True
    cpp_mgr.prev_num_accepted_tokens = pnat
    cpp_mgr.cache_buf_idx = buf_idx
    cpp_mgr.replay_step_width = 3
    cpp_mgr.replay_history_size = 4

    for mgr in (py_mgr, cpp_mgr):
        spy = Mock(wraps=mgr.get_replay_state_update_metadata)
        monkeypatch.setattr(mgr, "get_replay_state_update_metadata", spy)

        assert mgr.use_replay_state_update is True
        assert mgr.mamba2_verify_mode is Mamba2VerifyMode.REPLAY
        assert mgr.gdn_verify_mode is GDNVerifyMode.CACHED_REPLAY
        assert spy.call_count == 0

        # Unbound replay buffers (replay_step_width=None) and disabled flag both fall back.
        mgr.replay_step_width = None
        assert mgr.use_replay_state_update is False
        assert mgr.mamba2_verify_mode is Mamba2VerifyMode.INTERMEDIATE
        assert mgr.gdn_verify_mode is GDNVerifyMode.INTERMEDIATE
        assert spy.call_count == 0

        mgr.replay_step_width = 3
        mgr._use_replay_state_update = False
        assert mgr.use_replay_state_update is False
        assert mgr.mamba2_verify_mode is Mamba2VerifyMode.INTERMEDIATE
        assert mgr.gdn_verify_mode is GDNVerifyMode.INTERMEDIATE
        assert spy.call_count == 0


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "head_v_dim,head_k_dim,conv_window,expected_mode",
    [
        (128, 128, 3, KDAVerifyMode.FUSED_REPLAY),
        (64, 64, 3, KDAVerifyMode.INTERMEDIATE),
        (128, 128, 2, KDAVerifyMode.INTERMEDIATE),
        (128, 128, 4, KDAVerifyMode.INTERMEDIATE),
    ],
)
def test_kda_real_selector_gates_head_dims_and_conv_kernel(
    monkeypatch, head_v_dim, head_k_dim, conv_window, expected_mode
):
    from tensorrt_llm._torch.modules.kimi_kda import _kda_kernels

    monkeypatch.setattr(_kda_kernels, "is_kda_mtp_verify_available", lambda: True)
    monkeypatch.setattr(_kda_kernels, "kda_mtp_max_num_spec", lambda: 7)

    manager = object.__new__(KimiK3HybridCacheManager)
    manager.spec_config = SimpleNamespace(decoding_type="MTP", tokens_per_gen_step=4)
    manager._requested_num_spec = None
    manager._requested_draft_records = False
    manager._kda_mtp_replay = False
    manager._mamba_ssm_stochastic_rounding = False
    manager.kda_context_only = False
    manager._kda_replay = None
    section = 4 * head_v_dim
    manager._state_layout = replace(
        _layout(),
        spec_config=manager.spec_config,
        conv_state_layout="q_k_v",
        conv_section_dims=(section, section, section),
        conv_state_shape=(3 * section, conv_window),
        ssm_state_shape=(4, head_v_dim, head_k_dim),
    )

    state = manager._initialize_spec_state()
    assert manager.kda_verify_mode is expected_mode
    if expected_mode is KDAVerifyMode.FUSED_REPLAY:
        assert isinstance(state, KDAReplayState)
        assert state.num_speculative_tokens == 3
    else:
        assert isinstance(state, KDAIntermediateState)
        assert manager._kda_replay is None


@pytest.mark.cpu_only
def test_kda_mixer_validates_conv_width_and_gates_optimized_decode(monkeypatch):
    from tensorrt_llm._torch.modules.kimi_kda import _kda_kernels
    from tensorrt_llm._torch.modules.kimi_kda.kimi_kda_mixer import KimiKDALinearAttention

    monkeypatch.setenv("TLLM_KDA_ENABLE_OPT_PREFILL", "1")
    monkeypatch.setattr(_kda_kernels, "is_kda_optimized_supported", lambda: True)
    monkeypatch.setattr(_kda_kernels, "is_intree_prefill_available", lambda: True)
    monkeypatch.setattr(_kda_kernels, "is_intree_mtp_available", lambda: True)

    def make_cfg(conv_size: int):
        return SimpleNamespace(
            hidden_size=256,
            rms_norm_eps=1e-5,
            linear_attn_config={
                "num_heads": 2,
                "head_dim": 128,
                "short_conv_kernel_size": conv_size,
                "gate_lower_bound": -5.0,
            },
        )

    for bad_width in (1, 5):
        with pytest.raises(ValueError, match="widths 2 through 4"):
            with torch.device("meta"):
                KimiKDALinearAttention(make_cfg(bad_width), layer_idx=0)

    with torch.device("meta"):
        three_tap = KimiKDALinearAttention(make_cfg(3), layer_idx=0)
        four_tap = KimiKDALinearAttention(make_cfg(4), layer_idx=0)

    assert three_tap._dispatch.prefill_kernel_path == "fla"
    assert three_tap._dispatch.decode_kernel_path == "fla"
    assert three_tap._dispatch.verify_kernel_path == "fla"
    assert four_tap._dispatch.prefill_kernel_path == "optimized"
    assert four_tap._dispatch.decode_kernel_path == "optimized"
    assert four_tap._dispatch.verify_kernel_path == "optimized"


@pytest.mark.cpu_only
@pytest.mark.parametrize("manager_cls", [Qwen35HybridCacheManager, Qwen4ExpHybridCacheManager])
@pytest.mark.parametrize(
    "with_bias,explicit_mtp",
    [(False, None), (True, None), (True, True)],
)
def test_gdn_manager_rejects_biased_conv_for_mtp_replay(
    monkeypatch, manager_cls, with_bias, explicit_mtp
):
    from tensorrt_llm._torch import cute_dsl_utils
    from tensorrt_llm._torch.modules.fla import cache_manager as fla_cm
    from tensorrt_llm._torch.modules.mamba.gdn_mixer import Qwen3NextGatedDeltaNet

    monkeypatch.setattr(fla_cm, "get_sm_version", lambda: 100)
    monkeypatch.setattr(fla_cm, "is_sm_100f", lambda sm: True)
    monkeypatch.setattr(fla_cm, "is_gdn_replay_enabled", lambda: True)
    monkeypatch.setattr(fla_cm, "is_gdn_flashinfer_replay_enabled", lambda: False)
    monkeypatch.setattr(cute_dsl_utils, "IS_CUTLASS_DSL_AVAILABLE", True)
    monkeypatch.setattr(MambaHybridCacheManagerV2, "__init__", lambda self, **kwargs: None)

    layer = object.__new__(Qwen3NextGatedDeltaNet)
    torch.nn.Module.__init__(layer)
    layer.fused_verify = False
    layer.activation = "silu"
    layer.norm = SimpleNamespace(fp8_scale=None)
    layer.conv1d = SimpleNamespace(bias=torch.zeros(4) if with_bias else None)

    class _Model(torch.nn.Module):
        def __init__(self, gdn_layer):
            super().__init__()
            self.gdn = gdn_layer

    model = _Model(layer)
    spec_config = SimpleNamespace(decoding_type="MTP", tokens_per_gen_step=4)
    manager = manager_cls(
        model=model,
        spec_config=spec_config,
        use_replay_state_update=True,
        gdn_mtp_replay=explicit_mtp,
    )
    manager.spec_config = spec_config
    manager.local_num_mamba_layers = 2
    manager._global_n_groups = 4
    manager._mamba_layer_mask = (True, True)
    manager.conv_state_dtype = torch.bfloat16
    manager._state_layout = replace(
        _layout(),
        spec_config=spec_config,
        conv_state_layout="q_k_v",
        conv_state_dtype=torch.bfloat16,
        ssm_state_dtype=torch.bfloat16,
        n_groups_per_rank=4,
        ssm_state_shape=(16, 128, 128),
        conv_state_shape=((2 * 4 * 128 + 16 * 128), 3),
    )

    state = manager._initialize_spec_state()
    manager._speculative_state = state
    if with_bias:
        assert manager._gdn_mtp_layer_unsupported_reason is not None
        assert isinstance(state, GDNCachedReplayState)
        assert manager.gdn_verify_mode is GDNVerifyMode.CACHED_REPLAY
    else:
        assert manager._gdn_mtp_layer_unsupported_reason is None
        assert manager.gdn_mtp_replay is True
        assert isinstance(state, GDNMtpReplayState)
        assert manager.gdn_verify_mode is GDNVerifyMode.MTP_REPLAY


@pytest.mark.cpu_only
@pytest.mark.parametrize("conv1d_state", ["created", "deferred_weights", "weights_removed"])
@pytest.mark.parametrize("with_bias", [False, True])
def test_gdn_mtp_replay_reads_linear_conv1d_bias_contract(monkeypatch, conv1d_state, with_bias):
    """Check bias eligibility on Linear conv1d before weight creation and after remove_weights."""
    from tensorrt_llm._torch.models.modeling_utils import remove_weights
    from tensorrt_llm._torch.modules.linear import Linear
    from tensorrt_llm._torch.modules.mamba.gdn_mixer import Qwen3NextGatedDeltaNet

    monkeypatch.setattr(MambaHybridCacheManagerV2, "__init__", lambda self, **kwargs: None)

    layer = object.__new__(Qwen3NextGatedDeltaNet)
    torch.nn.Module.__init__(layer)
    layer.fused_verify = False
    layer.activation = "silu"
    layer.norm = SimpleNamespace(fp8_scale=None)
    layer.conv1d = Linear(
        4,
        16,
        bias=with_bias,
        dtype=torch.bfloat16,
        skip_create_weights_in_init=(conv1d_state == "deferred_weights"),
        use_cute_dsl_blockscaling_mm=False,
    )
    if conv1d_state == "weights_removed":
        remove_weights(layer)

    if conv1d_state == "created":
        assert hasattr(layer.conv1d, "bias")
    else:
        assert not hasattr(layer.conv1d, "bias")

    model = torch.nn.ModuleList([layer])
    expected_reason = "requires a bias-free SiLU Conv4" if with_bias else None
    assert gdn_mtp_replay_layer_unsupported_reason(layer) == expected_reason
    assert uses_gdn_mtp_replay(model) is (not with_bias)
    assert Qwen35HybridCacheManager(model=model).gdn_mtp_replay is (not with_bias)
    assert Qwen4ExpHybridCacheManager(model=model).gdn_mtp_replay is (not with_bias)


@pytest.mark.post_merge
@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "head_k_dim,head_dim,conv_kernel,expected_num_spec",
    [
        (64, 64, 4, None),
        (128, 128, 3, None),
        (128, 128, 4, 3),
    ],
)
def test_mixed_v1_constructor_forwards_kda_geometry_and_conv(
    monkeypatch, head_k_dim, head_dim, conv_kernel, expected_num_spec
):
    from tensorrt_llm._torch.modules.kimi_kda import _kda_kernels
    from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager import legacy

    monkeypatch.setattr(_kda_kernels, "is_kda_mtp_verify_available", lambda: True)
    monkeypatch.setattr(_kda_kernels, "kda_mtp_max_num_spec", lambda: 7)

    mamba_init, kv_init = Mock(), Mock()
    monkeypatch.setattr(legacy.MambaCacheManager, "__init__", mamba_init)
    monkeypatch.setattr(legacy.KVCacheManager, "__init__", kv_init)

    spec_config = SimpleNamespace(decoding_type="MTP", tokens_per_gen_step=4)
    legacy.MixedMambaHybridCacheManager(
        head_k_dim,
        conv_kernel,
        4,
        4,
        head_dim,
        1,
        [True, False],
        torch.bfloat16,
        torch.float32,
        SimpleNamespace(enable_block_reuse=False),
        legacy.CacheTypeCpp.SELF,
        num_layers=1,
        layer_mask=[False, True],
        num_kv_heads=2,
        head_dim=head_dim,
        tokens_per_block=32,
        max_seq_len=128,
        max_batch_size=2,
        mapping=Mapping(world_size=1, tp_size=1, pp_size=1),
        spec_config=spec_config,
        model_type="kimi_linear",
    )
    kwargs = mamba_init.call_args.kwargs
    assert kwargs["model_type"] == "qwen3_next"
    assert kwargs["use_replay_state_update"] is False
    assert kwargs["kda_replay_num_spec"] == expected_num_spec
    kv_init.assert_called_once()


@pytest.mark.cpu_only
def test_kda_sizing_resolves_model_draft_records_and_gates_geometry(monkeypatch):
    from tensorrt_llm._torch.modules.kimi_kda import _kda_kernels
    from tensorrt_llm._torch.modules.kimi_kda import cache_manager as kda_cm
    from tensorrt_llm.llmapi.llm_args import KvCacheConfig

    monkeypatch.setattr(_kda_kernels, "is_kda_mtp_verify_available", lambda: True)
    monkeypatch.setattr(_kda_kernels, "kda_mtp_max_num_spec", lambda: 7)

    source = SimpleNamespace(
        num_heads=4,
        n_groups=4,
        head_dim=128,
        state_size=128,
        conv_kernel=4,
        dtype=torch.bfloat16,
        mamba_ssm_cache_dtype=torch.float32,
        mamba_ssm_stochastic_rounding=False,
    )
    monkeypatch.setattr(
        kda_cm,
        "_get_local_mamba_cache_layout",
        lambda model_config, mapping, **kw: (source, 2, 0),
    )
    model_config = SimpleNamespace(quant_config=None)
    mapping = Mapping(world_size=1, rank=0, tp_size=1, pp_size=1)
    spec_config = SimpleNamespace(decoding_type="MTP", tokens_per_gen_step=4)
    kv_cache_config = KvCacheConfig(max_tokens=1024, enable_block_reuse=False)
    model = SimpleNamespace(model=SimpleNamespace(kda_draft_records=True))

    fixed_bytes = Glm5NextCacheManager._estimate_fixed_region_bytes(
        model_config,
        mapping,
        max_batch_size=4,
        kv_cache_config=kv_cache_config,
        spec_config=spec_config,
        model=model,
    )
    extra_bytes = Glm5NextCacheManager._extra_state_bytes_per_rank(
        model_config,
        mapping,
        spec_config=spec_config,
        model=model,
    )
    expected_record_bytes = KDAReplayState.estimate_bytes_per_slot(
        model_config,
        mapping,
        spec_config=spec_config,
        kda_draft_records=True,
    )
    assert fixed_bytes == 0
    assert extra_bytes == expected_record_bytes > 0

    # Kimi stores the same draft records in a fixed pool, independent of recurrent slots.
    kimi_fixed = KimiK3HybridCacheManager._estimate_fixed_region_bytes(
        model_config,
        mapping,
        max_batch_size=4,
        kv_cache_config=kv_cache_config,
        spec_config=spec_config,
        model=model,
    )
    slots = KDAReplayRegion.estimate_slot_count(
        mapping, 4, kv_cache_config.max_util_for_resume, spec_config=spec_config
    )
    assert kimi_fixed == slots * expected_record_bytes
    assert (
        KimiK3HybridCacheManager._extra_state_bytes_per_rank(
            model_config, mapping, spec_config=spec_config, model=model
        )
        == 0
    )

    # An explicit False override takes precedence over model.model.kda_draft_records.
    override_fixed = Glm5NextCacheManager._estimate_fixed_region_bytes(
        model_config,
        mapping,
        max_batch_size=4,
        kv_cache_config=kv_cache_config,
        spec_config=spec_config,
        model=model,
        kda_draft_records=False,
    )
    override_extra = Glm5NextCacheManager._extra_state_bytes_per_rank(
        model_config,
        mapping,
        spec_config=spec_config,
        model=model,
        kda_draft_records=False,
    )
    assert override_fixed > 0
    assert override_extra == 0

    # Unsupported geometry falls back to intermediate storage with zero replay bytes.
    source.conv_kernel = 3
    assert (
        Glm5NextCacheManager._estimate_fixed_region_bytes(
            model_config,
            mapping,
            max_batch_size=4,
            kv_cache_config=kv_cache_config,
            spec_config=spec_config,
            model=model,
            kda_draft_records=False,
        )
        == 0
    )
    assert (
        Glm5NextCacheManager._extra_state_bytes_per_rank(
            model_config,
            mapping,
            spec_config=spec_config,
            model=model,
        )
        == 0
    )


@pytest.mark.cpu_only
def test_gdn_replay_sizing_honors_explicit_use_replay_override(monkeypatch):
    from tensorrt_llm._torch.modules.fla import cache_manager as fla_cm

    source = SimpleNamespace(
        num_heads=4,
        n_groups=4,
        head_dim=128,
        state_size=128,
        conv_kernel=4,
        dtype=torch.bfloat16,
        mamba_ssm_cache_dtype=torch.bfloat16,
        mamba_ssm_stochastic_rounding=False,
    )
    monkeypatch.setattr(fla_cm, "get_sm_version", lambda: 100)
    monkeypatch.setattr(fla_cm, "is_gdn_flashinfer_replay_enabled", lambda: False)
    monkeypatch.setattr(
        fla_cm,
        "_get_local_mamba_cache_layout",
        lambda model_config, mapping, **kw: (source, 1, 0),
    )

    model_config = SimpleNamespace(quant_config=None)
    mapping = Mapping(world_size=1, rank=0, tp_size=1, pp_size=1)
    spec_config = SimpleNamespace(decoding_type="MTP", tokens_per_gen_step=4)

    monkeypatch.setattr(fla_cm, "is_gdn_replay_enabled", lambda: True)
    auto_bytes = fla_cm.estimate_gdn_replay_bytes_per_slot(
        model_config, mapping, shares_state_slot=False, spec_config=spec_config
    )
    assert auto_bytes > 0
    assert (
        fla_cm.estimate_gdn_replay_bytes_per_slot(
            model_config,
            mapping,
            shares_state_slot=False,
            spec_config=spec_config,
            use_replay_state_update=False,
        )
        == 0
    )

    monkeypatch.setattr(fla_cm, "is_gdn_replay_enabled", lambda: False)
    assert (
        fla_cm.estimate_gdn_replay_bytes_per_slot(
            model_config, mapping, shares_state_slot=False, spec_config=spec_config
        )
        == 0
    )
    assert (
        fla_cm.estimate_gdn_replay_bytes_per_slot(
            model_config,
            mapping,
            shares_state_slot=False,
            spec_config=spec_config,
            use_replay_state_update=True,
        )
        == auto_bytes
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "offsets, cap, want",
    [
        ([0, 128], 64, 64),  # the final snapshot at the prompt end, one 128 tokens before it
        ([2], 64, 2),
        ([0, 128], 0, 128),  # a model that names no limit
    ],
)
def test_qwen4_inforward_snapshot_tail_is_capped_at_the_model_split(
    monkeypatch, offsets, cap, want
):
    """The manager keeps its staging rows but plans in-forward tails no longer than the model's
    split runs (`inforward_snapshot_max_tail`). A longer tail keeps the two-iteration path: the
    scheduler ends the chunk at P (`_inforward_snapshot_point`), so the binding never sees a
    tail it cannot serve."""
    monkeypatch.setenv("TRTLLM_INFORWARD_SNAPSHOT_MAX_ROWS", "4")
    monkeypatch.setenv("TRTLLM_INFORWARD_SNAPSHOT_STAGING_MIB", "1")
    manager = object.__new__(Qwen4ExpHybridCacheManager)
    manager._inforward_snapshots = InforwardSnapshots()
    manager._supports_inforward_snapshot = True
    manager._inforward_min_main_request = 1
    manager._inforward_max_tail_request = cap
    manager._hot_compact_index = False
    manager._inforward_stage_ple = {}
    manager._ple_layer_ids = []
    manager.layer_offsets = {}
    manager.local_num_mamba_layers = 1
    manager._state_layout = SimpleNamespace(conv_state_layout="q_k_v")
    manager.kv_cache_config = SimpleNamespace(
        enable_block_reuse=True,
        mamba_state_config=SimpleNamespace(additional_snapshot_offsets_from_end=offsets),
    )
    manager.enable_block_reuse = True
    manager.is_draft = False
    manager.mapping = SimpleNamespace(pp_size=1)
    manager.max_batch_size = 4
    manager.ssm_bytes, manager.conv_bytes = 128, 288
    manager.all_ssm_states = [torch.empty(1, 2, 4, 4)]
    manager.ssm_state_shape, manager.conv_state_shape = [2, 4, 4], [8, 3]
    manager.ssm_state_dtype = manager.conv_state_dtype = torch.float32
    manager._setup_inforward_snapshots()

    assert manager.inforward_snapshot_rows == 4
    assert manager.inforward_snapshot_max_tail == want
    assert manager.inforward_snapshot_min_main == 3  # the conv window


@pytest.mark.cpu_only
def test_qwen4_inforward_snapshot_64_token_cap_end_to_end_scheduler(monkeypatch):
    """A 64-token model tail cap carries through manager setup into scheduler gating."""
    from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import KVCacheV2Scheduler

    monkeypatch.setenv("TRTLLM_INFORWARD_SNAPSHOT_MAX_ROWS", "4")
    monkeypatch.setenv("TRTLLM_INFORWARD_SNAPSHOT_STAGING_MIB", "512")
    model_max_tail, model_min_main = 64, 3

    manager = object.__new__(Qwen4ExpHybridCacheManager)
    manager._inforward_snapshots = InforwardSnapshots()
    manager._supports_inforward_snapshot = True
    manager._inforward_min_main_request = model_min_main
    manager._inforward_max_tail_request = model_max_tail
    manager._hot_compact_index = False
    manager._inforward_stage_ple = {}
    manager._ple_layer_ids = []
    manager.layer_offsets = {}
    manager.local_num_mamba_layers = 1
    manager._state_layout = SimpleNamespace(conv_state_layout="q_k_v")
    manager.kv_cache_config = SimpleNamespace(
        enable_block_reuse=True,
        mamba_state_config=SimpleNamespace(additional_snapshot_offsets_from_end=[0, 128]),
    )
    manager.enable_block_reuse = True
    manager.is_draft = False
    manager.mapping = SimpleNamespace(pp_size=1)
    manager.max_batch_size = 4
    manager.ssm_bytes, manager.conv_bytes = 128, 288
    manager.all_ssm_states = [torch.empty(1, 2, 4, 4)]
    manager.ssm_state_shape, manager.conv_state_shape = [2, 4, 4], [8, 3]
    manager.ssm_state_dtype = manager.conv_state_dtype = torch.float32
    manager._setup_inforward_snapshots()
    assert manager.inforward_snapshot_max_tail == 64

    scheduler = object.__new__(KVCacheV2Scheduler)
    scheduler.kv_cache_manager = manager
    scheduler.max_context_length = None

    long_tail_req = SimpleNamespace(
        context_current_position=0,
        prompt_len=256,
        context_remaining_length=256,
        expect_snapshot_points=[128],
    )
    assert scheduler._inforward_snapshot_point(long_tail_req, 128, None) is None

    short_tail_req = SimpleNamespace(
        context_current_position=0,
        prompt_len=256,
        context_remaining_length=256,
        expect_snapshot_points=[254],
    )
    assert scheduler._inforward_snapshot_point(short_tail_req, 254, None) == 254


@pytest.mark.cpu_only
@pytest.mark.parametrize("packed", [True, False])
def test_qwen4_exp_noncompact_fp8_index_peer_role_validation(packed):
    """Non-compact FP8 index keys must advertise a distinct replicated DataRole so
    `AttentionPolicy.validate_peer_compatible` rejects CTX/GEN index-format mismatch
    before transferring KV."""
    import numpy as np

    from tensorrt_llm._torch.disaggregation.native.mixers.attention.peer import AttentionPolicy
    from tensorrt_llm._torch.disaggregation.resource.page import (
        BUFFER_ENTRY_DTYPE,
        AttentionLayerGroup,
        CacheKind,
        KVCachePageTable,
        LocalLayer,
        MapperKind,
        PhysicalPool,
        PhysicalPoolGroup,
        PoolView,
    )
    from tensorrt_llm._torch.modules.qwen4_exp.cache_manager import (
        QSA_INDEX_KEY_FP8,
        QSA_INDEX_POSITION,
        QSA_SIDE_PLANES,
        QSA_SIDE_PLANES_FP8,
        Qwen4ExpHybridCacheManager,
    )
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import Role

    def _make_stub(index_key_fp8: bool):
        mgr = object.__new__(Qwen4ExpHybridCacheManager)
        mgr._qsa_enabled = True
        mgr._hot_compact_index = False
        mgr._index_key_fp8 = index_key_fp8
        mgr.qsa_sparse_layer_ids = [3]
        mgr.layer_offsets = {3: 0}
        mgr.qsa_index_kv_heads = 1
        mgr.qsa_index_dim = 128
        mgr._replay_region = None
        mgr._main_cache_page_sizes = lambda _tpb: {8192} if packed else set()
        return mgr

    bf16_mgr = _make_stub(False)
    fp8_mgr = _make_stub(True)
    bf16_bufs = bf16_mgr._extra_buffers_per_layer(tokens_per_block=32)
    fp8_bufs = fp8_mgr._extra_buffers_per_layer(tokens_per_block=32)

    bf16_roles = [b.role for b in bf16_bufs[0]]
    fp8_roles = [b.role for b in fp8_bufs[0]]
    if packed:
        assert bf16_roles == [QSA_SIDE_PLANES]
        assert fp8_roles == [QSA_SIDE_PLANES_FP8]
    else:
        assert bf16_roles == [Role.INDEX_KEY, QSA_INDEX_POSITION]
        assert fp8_roles == [QSA_INDEX_KEY_FP8, QSA_INDEX_POSITION]

    mapper_kinds = fp8_mgr.get_disagg_role_mapper_kinds()
    assert mapper_kinds[QSA_INDEX_KEY_FP8] == MapperKind.REPLICATED
    assert mapper_kinds[QSA_SIDE_PLANES_FP8] == MapperKind.REPLICATED

    def _build_pt(bufs):
        views = []
        pools = []
        for idx, b in enumerate(bufs[0]):
            entries = np.array([(0, 0, b.size)], dtype=BUFFER_ENTRY_DTYPE)
            views.append(
                PoolView(
                    pool_idx=idx,
                    buffer_entries=entries,
                    pool_role=frozenset({str(b.role)}),
                    mapper_kind=MapperKind.REPLICATED,
                    bytes_per_layer=b.size,
                )
            )
            pools.append(
                PhysicalPool(
                    base_address=0x1000 * (idx + 1),
                    slot_bytes=b.size,
                    num_slots=4,
                    memory_type="VRAM",
                )
            )
        return KVCachePageTable(
            tokens_per_block=32,
            layer_groups=[
                AttentionLayerGroup(
                    kind=CacheKind.PAGED,
                    pool_group_idx=0,
                    kv_head_num_per_rank=1,
                    local_layers=[LocalLayer(local_layer_id=0, global_layer_id=3)],
                    pool_views=views,
                )
            ],
            pool_groups=[PhysicalPoolGroup(pools=pools)],
        )

    pt_bf16 = _build_pt(bf16_bufs)
    pt_fp8 = _build_pt(fp8_bufs)

    # Matching peers succeed
    AttentionPolicy.validate_peer_compatible(pt_bf16, pt_bf16)
    AttentionPolicy.validate_peer_compatible(pt_fp8, pt_fp8)

    # Mismatched CTX/GEN index format fails closed before transferring KV
    with pytest.raises(ValueError, match="replicated roles differ"):
        AttentionPolicy.validate_peer_compatible(pt_fp8, pt_bf16)
    with pytest.raises(ValueError, match="replicated roles differ"):
        AttentionPolicy.validate_peer_compatible(pt_bf16, pt_fp8)
