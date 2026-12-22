# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Configuration, budgeting, and context-worker admission for 2FP4 KDA."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from tensorrt_llm._torch.models.modeling_utils import get_model_config_recurrent_state_spec
from tensorrt_llm._torch.modules.kimi_kda.cache_manager import (
    KimiK3HybridCacheManager,
    kda_2fp4_states_bytes_per_layer,
)
from tensorrt_llm._torch.modules.kimi_kda.kda_2fp4 import HISTORY_SIZE, STATE_BYTES_PER_HEAD
from tensorrt_llm._torch.modules.kimi_kda.recurrent_region import RECURRENT_STATE_REGION
from tensorrt_llm._torch.pyexecutor._util import _create_kv_cache_manager, get_kv_cache_manager_cls
from tensorrt_llm._torch.pyexecutor.config_utils import extract_mamba_kv_cache_params
from tensorrt_llm._torch.pyexecutor.kv_cache.checkpoint import PeriodicCheckpoint
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager import MambaHybridCacheManagerV2
from tensorrt_llm.llmapi.llm_args import (
    DSparkDecodingConfig,
    KvCacheConfig,
    MTPDecodingConfig,
    TorchLlmArgs,
)
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantConfig

pytestmark = pytest.mark.cpu_only


def _cache_config(**kwargs) -> KvCacheConfig:
    return KvCacheConfig(mamba_state_config={"kda_2fp4_replay": True}, **kwargs)


def _model_config() -> SimpleNamespace:
    config = SimpleNamespace(
        architectures=["KimiLinearForCausalLM"],
        model_type="kimi_linear",
        vocab_size=1024,
        hidden_size=512,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_hidden_layers=4,
        kv_lora_rank=32,
        qk_rope_head_dim=8,
        dtype=torch.bfloat16,
        linear_attn_config={
            "head_dim": 128,
            "num_heads": 4,
            "short_conv_kernel_size": 4,
            "kda_layers": [1, 3],
            "full_attn_layers": [2, 4],
        },
    )
    return SimpleNamespace(
        pretrained_config=config,
        mapping=Mapping(),
        quant_config=None,
        sparse_attention_config=None,
        spec_config=None,
        get_num_mamba_layers=lambda: 2,
    )


def test_2fp4_defaults_to_disabled() -> None:
    # Off by default, so the V2-only check does not reject the V1 manager.
    config = KvCacheConfig(mamba_state_config={}, use_kv_cache_manager_v2=False)
    assert config.mamba_state_config.kda_2fp4_replay is False


@pytest.mark.parametrize("value", [None, {"decode": True}])
def test_2fp4_rejects_non_boolean_enablement(value: object) -> None:
    with pytest.raises(ValueError, match="kda_2fp4_replay"):
        KvCacheConfig(mamba_state_config={"kda_2fp4_replay": value})


def test_2fp4_configuration_and_physical_budget() -> None:
    config = _cache_config()
    assert config.mamba_state_config.kda_2fp4_replay is True
    params = extract_mamba_kv_cache_params(_model_config().pretrained_config)
    mapping = Mapping(world_size=2, tp_size=2)
    actual = kda_2fp4_states_bytes_per_layer(params, mapping)
    spec = get_model_config_recurrent_state_spec(_model_config())
    assert spec is not None
    assert (
        KimiK3HybridCacheManager._states_bytes_per_layer(spec, mapping, kv_cache_config=config)
        == actual
    )
    conv_bytes = (3 * 4 * 128 // 2) * 3 * torch.bfloat16.itemsize
    assert actual == conv_bytes + 2 * STATE_BYTES_PER_HEAD
    assert params.get_states_bytes_per_layer(mapping) > actual


def test_2fp4_region_budget_counts_packed_checkpoints_and_reserves_history_once() -> None:
    """One request and one dummy need live slots. Only the request retains two checkpoints."""
    model = _model_config()
    mapping = Mapping(world_size=2, tp_size=2)
    config = _cache_config(enable_block_reuse=True)
    manager = KimiK3HybridCacheManager
    history = manager._estimate_reserved_device_bytes(
        model, mapping, max_batch_size=1, kv_cache_config=config
    )
    assert history > 0
    with patch.object(manager, "_estimate_attention_cache_cost", return_value=(0, 0, 0)):
        slope, fixed = manager.get_cache_size_per_token(
            model,
            mapping,
            max_batch_size=1,
            max_seq_len=64,
            tokens_per_block=32,
            kv_cache_config=config,
            checkpoint_policies={RECURRENT_STATE_REGION: PeriodicCheckpoint(32)},
        )
    # Both KDA layers have two local heads and three BF16 convolution histories.
    conv_bytes = 3 * 2 * 128 * 3 * torch.bfloat16.itemsize
    slot_bytes = 2 * (2 * STATE_BYTES_PER_HEAD + conv_bytes)
    assert (slope, fixed) == (0, 4 * slot_bytes + history)


@pytest.mark.parametrize(
    "kwargs", [{"use_kv_cache_manager_v2": False}, {"enable_kv_pool_rebalance": True}]
)
def test_2fp4_rejects_unsupported_cache_layouts(kwargs: dict) -> None:
    with pytest.raises(ValueError, match="KDA 2FP4"):
        _cache_config(**kwargs)


def test_2fp4_rejects_non_kda_model() -> None:
    model = _model_config()
    model.pretrained_config = SimpleNamespace(
        architectures=["Qwen3NextForCausalLM"], model_type="qwen3_next"
    )
    with pytest.raises(ValueError, match="Kimi KDA"):
        get_kv_cache_manager_cls(model, _cache_config())


def test_2fp4_selects_the_glm5_next_manager() -> None:
    from tensorrt_llm._torch.attention.backends.sparse.glm_kpool import Glm5NextCacheManager

    model = SimpleNamespace(
        pretrained_config=SimpleNamespace(
            architectures=["Glm5NextForCausalLM"], model_type="glm5_next_text"
        ),
        sparse_attention_config=None,
        quant_config=None,
        get_num_mamba_layers=lambda: 2,
    )
    assert get_kv_cache_manager_cls(model, _cache_config()) is Glm5NextCacheManager


@pytest.mark.parametrize("dspark", [False, True])
def test_2fp4_live_history_budget(monkeypatch: pytest.MonkeyPatch, dspark: bool) -> None:
    """The live history table and the per-batch buffers are reserved beside the pools.

    The table holds one row per resident request and reserved dummy slot, each
    with every local layer's K/U/G history and length; no replay region is
    budgeted. A disaggregated context worker keeps no history.
    """
    from tensorrt_llm._torch.attention.backends.sparse.glm_kpool import Glm5NextCacheManager
    from tensorrt_llm._torch.custom_ops.cute_dsl_kda_2fp4_mtp_commit import DESC_FIELDS
    from tensorrt_llm._torch.custom_ops.cute_dsl_kda_2fp4_replay import REPLAY_WORKSPACE_INT32
    from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager.common import (
        _get_num_cuda_graph_padding_dummy_slots,
    )

    model = _model_config()
    spec_config = DSparkDecodingConfig(max_draft_len=3) if dspark else None
    capacity = HISTORY_SIZE + (4 if dspark else 0)
    # Two local layers of four heads, plus each layer's length row.
    row_bytes = 2 * (4 * capacity * 128 * (2 + 2 + 4) + 16)
    rows = 4 + _get_num_cuda_graph_padding_dummy_slots(spec_config, 4)
    if dspark:
        batch_bytes = 2 * 4 * 4 * (3 * 4 * 128) * 2 + 2 * 4 * 4 + 2 * DESC_FIELDS * 8
    else:
        batch_bytes = (4 + REPLAY_WORKSPACE_INT32) * 4
    kwargs = dict(max_batch_size=4, kv_cache_config=_cache_config(), spec_config=spec_config)
    for manager_cls in (KimiK3HybridCacheManager, Glm5NextCacheManager):
        assert manager_cls._estimate_fixed_region_bytes(model, Mapping(), **kwargs) == 0
        assert (
            manager_cls._estimate_reserved_device_bytes(model, Mapping(), **kwargs)
            == rows * row_bytes + batch_bytes
        )
        # Disaggregated serving adds the context-only requests' scratch row.
        assert (
            manager_cls._estimate_reserved_device_bytes(model, Mapping(), is_disagg=True, **kwargs)
            == (rows + 1) * row_bytes + batch_bytes
        )
    monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "context")
    assert (
        KimiK3HybridCacheManager._estimate_reserved_device_bytes(
            model, Mapping(), is_disagg=True, **kwargs
        )
        == 0
    )


def _dspark(**fields) -> DSparkDecodingConfig:
    """A standalone DSpark drafter with ``fields`` set as given, past DSpark's own validators."""
    return DSparkDecodingConfig(max_draft_len=3, speculative_model="/tmp/dummy_drafter").model_copy(
        update=fields
    )


@pytest.mark.parametrize("manager", ["kimi_k3", "glm5_next"])
@pytest.mark.parametrize(
    "disagg, reuse, request_rows",
    [(True, True, 8), (True, False, 4), (False, True, 4)],
)
def test_2fp4_pp_history_rows(
    monkeypatch: pytest.MonkeyPatch, manager: str, disagg: bool, reuse: bool, request_rows: int
) -> None:
    """At B=2, PP=2, a termination vote can retain four rows while four more are admitted."""
    from tensorrt_llm._torch.attention.backends.sparse.glm_kpool import Glm5NextCacheManager
    from tensorrt_llm._torch.modules.kimi_kda.cache_manager import KDA2Fp4ReplayState
    from tensorrt_llm._torch.modules.kimi_kda.replay_region import KDA2Fp4LiveHistory

    monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "generation")
    cls = KimiK3HybridCacheManager if manager == "kimi_k3" else Glm5NextCacheManager
    mapping = Mapping(world_size=2, pp_size=2)
    config = _cache_config(enable_block_reuse=reuse)
    mgr = object.__new__(cls)
    mgr.mapping = mapping
    mgr.kv_cache_config = config
    mgr.max_batch_size = 2
    mgr.gen_preemption_headroom = 1
    mgr.is_disagg = disagg
    mgr._num_reserved_dummy_slots = 1
    mgr.mamba_pp_layers = [0]
    mgr.layer_offsets = {0: 0}
    mgr._state_layout = SimpleNamespace(
        mamba_pp_layers=(0,),
        ssm_state_shape=(4, 1, STATE_BYTES_PER_HEAD),
        ssm_state_dtype=torch.uint8,
        conv_state_shape=(3 * 4 * 128, 3),
        conv_state_dtype=torch.bfloat16,
        max_batch_size=2,
    )
    mgr._kda_replay = KDA2Fp4ReplayState(None)
    mgr._declare_regions()
    if manager == "kimi_k3":
        (checkpoint,) = mgr.region_layout.regions
        assert checkpoint.name == RECURRENT_STATE_REGION
        assert checkpoint.bytes_per_slot() == 4 * STATE_BYTES_PER_HEAD + 3 * 4 * 128 * 3 * 2
    live = mgr._kda_replay_region
    assert isinstance(live, KDA2Fp4LiveHistory)
    live.bind(None, {}, (), batch_capacity=2, device=torch.device("cpu"))
    indices = torch.zeros(2, dtype=torch.int32)
    # Keep the previous microbatches' rows until the vote, plus one paused request and a dummy.
    ids = list(range(request_rows + 2))
    for i in range(0, len(ids), 2):
        batch = [
            SimpleNamespace(py_request_id=j, is_context_only_request=False) for j in ids[i : i + 2]
        ]
        live.prepare(batch, {}, indices, indices, num_contexts=0, skip_unchanged=False)
    assert len(set(live.request_indices(ids))) == len(ids) == live.capacity
    assert mgr._kda_replay.live_capacity == live.capacity + int(disagg)
    assert (
        cls._estimate_reserved_device_bytes(
            _model_config(),
            mapping,
            max_batch_size=2,
            kv_cache_config=config,
            is_disagg=disagg,
            gen_preemption_headroom=1,
        )
        == live.reserved_gpu_bytes()
    )


@pytest.mark.parametrize(
    "spec_config, message",
    [
        (
            MTPDecodingConfig(max_draft_len=3),
            "KDA 2FP4 speculative decoding currently supports DSpark only",
        ),
        (_dspark(max_draft_len=8), r"KDA 2FP4 DSpark requires 1\.\.7 draft tokens"),
        (
            _dspark(
                enable_confidence_scheduling=True, confidence_cost_table_path="/tmp/dummy_costs"
            ),
            r"KDA 2FP4 DSpark does not support speculative_config\.enable_confidence_scheduling",
        ),
    ],
    ids=["mtp", "eight-drafts", "confidence-scheduling"],
)
def test_2fp4_speculation_is_rejected_before_the_weights_load(spec_config, message) -> None:
    from tensorrt_llm._torch.modules.kimi_kda.kda_2fp4 import validate_speculative_config

    # Satisfy DSpark's own padding requirement so only the 2FP4 rule can reject scheduling.
    args = dict(
        model="/tmp/dummy_model",
        speculative_config=spec_config,
        cuda_graph_config={"enable_padding": True},
    )
    TorchLlmArgs(**args)
    with pytest.raises(ValueError, match=message):
        TorchLlmArgs(kv_cache_config=_cache_config(), **args)
    with pytest.raises(ValueError, match=message):
        validate_speculative_config(spec_config)


def test_2fp4_accepts_linear_dspark() -> None:
    TorchLlmArgs(
        model="/tmp/dummy_model",
        kv_cache_config=_cache_config(),
        speculative_config=_dspark(max_draft_len=5),
    )


def test_2fp4_rejects_kv_cache_sleep() -> None:
    """The 2FP4 histories live beside the KV cache pools, which a KV_CACHE sleep releases."""
    from tensorrt_llm._torch.modules.kimi_kda.cache_manager import (
        KDA2Fp4ReplayState,
        validate_kda_replay_sleep,
    )

    with pytest.raises(ValueError, match="KDA 2FP4 replay"):
        validate_kda_replay_sleep(object.__new__(KDA2Fp4ReplayState))


def test_2fp4_context_only_requests_share_the_scratch_row() -> None:
    """A context-only request keeps its batch indices through the KV transfer after its prefill.

    Those requests share one scratch row, so however many wait for their transfers, the
    requests prepared next still find live rows, and releasing them frees no live row.
    """
    from tensorrt_llm._torch.modules.kimi_kda.replay_region import KDA2Fp4LiveHistory

    state = SimpleNamespace(live_capacity=None, reset_replay_slots=lambda slots: None)
    live = KDA2Fp4LiveHistory(state, None, capacity=2, scratch_row=True)
    assert state.live_capacity == 3
    live.bind(None, {}, (), batch_capacity=8, device=torch.device("cpu"))
    indices = torch.zeros(8, dtype=torch.int32)

    def prepare(requests):
        live.prepare(requests, {}, indices, indices, len(requests), skip_unchanged=False)

    def request(request_id, context_only):
        return SimpleNamespace(
            py_request_id=request_id,
            is_context_only_request=context_only,
            is_disagg_generation_init_state=False,
        )

    in_transfer = [request(i, True) for i in range(6)]
    prepare(in_transfer)
    assert live.request_indices(list(range(6))) == [2] * 6
    prepare([request(10, False), request(11, False)])
    assert sorted(live.request_indices([10, 11])) == [0, 1]
    for transferred in in_transfer:
        live.release(transferred.py_request_id)
    with pytest.raises(RuntimeError, match="rows exhausted"):
        prepare([request(12, False)])


def test_2fp4_cancelled_receives_do_not_hold_history_rows() -> None:
    """A new batch can decode while cancelled receives still own their KV slots."""
    from tensorrt_llm._torch.modules.kimi_kda.replay_region import KDA2Fp4LiveHistory

    lengths = torch.tensor([5, 9, 11], dtype=torch.int32)
    state = SimpleNamespace(reset_replay_slots=lambda rows: lengths.index_fill_(0, rows, 0))
    live = KDA2Fp4LiveHistory(state, None, capacity=2, scratch_row=True)
    indices = torch.zeros(2, dtype=torch.int32)
    live.bind(None, {}, (), batch_capacity=2, device=indices.device)

    def receive(request_id: int) -> SimpleNamespace:
        return SimpleNamespace(
            py_request_id=request_id,
            is_context_only_request=False,
            is_disagg_generation_init_state=True,
        )

    cancelled = [receive(1), receive(2)]
    replacements = [receive(3), receive(4)]
    for batch in (cancelled, replacements):
        live.prepare(batch, {}, indices, indices, num_contexts=2, skip_unchanged=True)
        live.reset_context(2, indices, indices)
    assert live.request_indices([1, 2, 3, 4]) == [2] * 4
    live.seed_transferred_rows([3, 4])
    assert lengths.tolist() == [5, 9, 11]

    for request in replacements:
        request.is_disagg_generation_init_state = False
    live.prepare(replacements, {}, indices, indices, num_contexts=0, skip_unchanged=True)
    rows = live.request_indices([3, 4])
    assert sorted(rows) == [0, 1]
    assert live.cuda_indices(indices).tolist() == rows
    assert lengths[rows].tolist() == [0, 0]

    lengths[rows] = torch.tensor([4, 7], dtype=torch.int32)
    for request in cancelled:
        live.release(request.py_request_id)
    live.prepare(replacements, {}, indices, indices, num_contexts=0, skip_unchanged=True)
    assert live.request_indices([3, 4]) == rows
    assert lengths[rows].tolist() == [4, 7]

    # A new receive joins a running batch and reuses one dirty row.
    live.release(3)
    incoming = receive(5)
    live.prepare([incoming], {}, indices, indices, num_contexts=1, skip_unchanged=True)
    incoming.is_disagg_generation_init_state = False
    live.prepare([replacements[1], incoming], {}, indices, indices, 0, skip_unchanged=True)
    assert lengths[live.request_indices([4, 5])].tolist() == [7, 0]


@pytest.mark.parametrize("mtp", [False, True, "dspark"])
def test_2fp4_factory_keeps_decode_separate_from_mtp(
    monkeypatch: pytest.MonkeyPatch, mtp: bool | str
) -> None:
    captured = {}

    class RecordingManager(MambaHybridCacheManagerV2):
        def __init__(self, *args, **kwargs) -> None:
            captured.update(kwargs)

    monkeypatch.setattr("tensorrt_llm._torch.pyexecutor._util.get_sm_version", lambda: 100)
    spec = (
        DSparkDecodingConfig(max_draft_len=3)
        if mtp == "dspark"
        else MTPDecodingConfig(max_draft_len=3)
        if mtp
        else None
    )

    def create() -> None:
        _create_kv_cache_manager(
            model_engine=None,
            kv_cache_manager_cls=RecordingManager,
            mapping=Mapping(),
            kv_cache_config=_cache_config(),
            tokens_per_block=64,
            max_seq_len=2048,
            max_batch_size=4,
            spec_config=spec,
            sparse_attention_config=None,
            max_num_tokens=256,
            max_beam_width=1,
            kv_connector_manager=None,
            model_config=_model_config(),
            dtype=torch.bfloat16,
        )

    if mtp is True:
        with pytest.raises(ValueError, match="DSpark only"):
            create()
        assert not captured
    else:
        create()
        assert captured["kda_2fp4_replay"] is True
        assert "kda_replay_num_spec" not in captured
        assert captured["kda_mtp_replay"] is False
        assert captured["kda_draft_records"] is False
        assert captured["state_layout"].conv_section_dims == (512, 512, 512)


@pytest.mark.parametrize(
    "sm, quant_config, conv_width, message",
    [
        (90, None, 4, "SM100/SM103"),
        (120, None, 4, "SM100/SM103"),
        (100, QuantConfig(mamba_ssm_stochastic_rounding=True), 4, "stochastic rounding"),
        (100, None, 3, "Conv4"),
    ],
    ids=["sm90", "sm120", "stochastic-rounding", "conv3"],
)
def test_2fp4_factory_rejects_what_its_kernels_do_not_run(
    monkeypatch: pytest.MonkeyPatch, sm, quant_config, conv_width, message
) -> None:
    class RecordingManager(MambaHybridCacheManagerV2):
        def __init__(self, *args, **kwargs) -> None:
            pass

    monkeypatch.setattr("tensorrt_llm._torch.pyexecutor._util.get_sm_version", lambda: sm)
    model_config = _model_config()
    model_config.quant_config = quant_config
    model_config.pretrained_config.linear_attn_config["short_conv_kernel_size"] = conv_width
    with pytest.raises(ValueError, match=message):
        _create_kv_cache_manager(
            model_engine=None,
            kv_cache_manager_cls=RecordingManager,
            mapping=Mapping(),
            kv_cache_config=_cache_config(),
            tokens_per_block=64,
            max_seq_len=2048,
            max_batch_size=4,
            spec_config=None,
            sparse_attention_config=None,
            max_num_tokens=256,
            max_beam_width=1,
            kv_connector_manager=None,
            model_config=model_config,
            dtype=torch.bfloat16,
        )


def test_separate_dspark_drafter_does_not_inherit_2fp4_state() -> None:
    from tensorrt_llm._torch.pyexecutor._util import KvCacheCreator

    creator = object.__new__(KvCacheCreator)
    creator._get_draft_max_attention_window = lambda *_: None
    target = _cache_config()
    draft = creator._get_one_model_draft_kv_cache_config(target, 2048)
    assert target.mamba_state_config.kda_2fp4_replay
    assert not draft.mamba_state_config.kda_2fp4_replay


def test_dspark_draft_width_is_bounded() -> None:
    from tensorrt_llm._torch.modules.kimi_kda.kda_2fp4 import validate_speculative_config

    for draft in (1, 3, 6, 7):
        validate_speculative_config(DSparkDecodingConfig(max_draft_len=draft))
    with pytest.raises(ValueError, match="1..7"):
        validate_speculative_config(DSparkDecodingConfig(max_draft_len=8))


@pytest.mark.parametrize("dummy", [False, True])
def test_context_worker_admission_still_allows_attention_dp_dummies(dummy: bool) -> None:
    """A disaggregated context worker keeps no 2FP4 replay history: it runs
    attention-DP padding dummies but rejects real generation requests."""
    manager = object.__new__(KimiK3HybridCacheManager)
    manager._kda_2fp4 = True
    manager.kda_context_only = True
    manager.local_num_mamba_layers = 0
    manager._kda_replay = None
    batch = SimpleNamespace(generation_requests=[SimpleNamespace(is_dummy=dummy)])
    with patch.object(KVCacheManagerV2, "prepare_resources") as prepare:
        if dummy:
            manager.prepare_resources(batch)
            prepare.assert_called_once_with(batch)
        else:
            with pytest.raises(ValueError, match="context worker"):
                manager.prepare_resources(batch)
            prepare.assert_not_called()
