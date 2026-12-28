# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Seq-slot pool sizing.

Two pools are sized here, and keeping them distinct is the whole point:

The **seat pool** (``compute_max_num_sequences``) is how many sequences the
executor can seat at once: ``max_batch_size * pp_size`` under pipeline
parallelism, and otherwise ``max_batch_size`` doubled by the overlap headroom.
GEN preemption also reserves a seat for each paused resident.
Under the overlap scheduler, requests finished in the previous iteration still
hold their sequence slots when the next iteration's ``prepare_resources`` runs,
while the V2 capacity scheduler has already dropped them from its budget
(``no_schedule_after_state=GENERATION_TO_COMPLETE``) and the ADP router has
already excluded them from the counts admission subtracts from its capacity --
so a replacement cohort is admitted while the retiring one is still resident.
``should_enable_overlap_headroom`` is the single gate for that. It does not
depend on attention DP: ``ADPRouter.exclude_retiring_requests`` follows the gate,
and both branches of ``_fetch_new_requests`` read it -- the attention-DP branch
through the router's rank states, the other by discounting
``count_retiring_requests`` from ``len(active_requests)``. A context server is the
case that needs it most: every request retires the iteration after its prefill,
so without the headroom only the seats the previous iteration left unused can be
refilled and the batch alternates between partial fills (nvbug 6919819 measured a
``3, 1, 3, 1`` cadence at ``max_batch_size=4``). It stays off for V1 (the V1 capacity schedulers hardcode
``GENERATION_COMPLETE``) and for hybrids whose recurrent pools lack the extra retiring batch.
The gate reads ``resolved_kv_cache_manager_is_v2`` to follow the
selected manager, including C++ V2 beam search.

The **index pool** (``KVCacheManagerV2.max_admissible_sequences``) is widened by
a deliberately *broader* predicate -- ``is_disagg or (non-PP and overlap-on)`` --
so it equals the seat pool wherever the seat gate is on and runs ahead of it
elsewhere. The surplus is real: a request awaiting its KV transfer holds an
index lease and no seat at all (because ``SeqSlotManager.prepare_resources``
skips ``DISAGG_GENERATION_INIT``).
Hence ``validate_seq_slot_pool_covers_admission`` requires the index pool to
*cover* the seat pool rather than to equal it. Equalising them by widening the
seat pool is the thing not to do: surplus leases cost page-table rows, surplus
seats cost sampler and speculative-decoding state.

``compute_max_num_sequences`` is the single seat-pool implementation used both
for the executor's ``SeqSlotManager`` pool (``create_py_executor_instance``) and
for the sampler state (``create_torch_sampler_args``);
``resolve_max_num_sequences`` is how a consumer obtains it without re-deriving
it. Every other slot-indexed buffer follows the same number, since
``py_seq_slot`` indexes them all.
"""

import inspect
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from _torch.pyexecutor.engine_test_utils import DummyModel
from test_common.interface_checks import verify_instance

from tensorrt_llm._torch.models.modeling_multimodal_mixin import MultimodalModelMixin
from tensorrt_llm._torch.pyexecutor import _util as util_module
from tensorrt_llm._torch.pyexecutor import seq_slot_manager as seq_slot_manager_module
from tensorrt_llm._torch.pyexecutor._util import (
    KvCacheCreator,
    compute_max_num_sequences,
    create_torch_sampler_args,
    get_kv_cache_bounce_reserve_bytes,
    get_overlap_headroom_penalty_workspace_bytes,
    get_penalty_store,
    is_disagg_enabled,
    kv_cache_manager_v2_incompatible_features,
    resolve_max_num_sequences,
    resolved_kv_cache_manager_is_v2,
    should_enable_adp_dummy_fixes,
    should_enable_non_overlap_adp_forward_intent,
    should_enable_overlap_headroom,
    should_enable_scheduler_aware_adp_dummy,
    validate_seq_slot_pool_covers_admission,
)
from tensorrt_llm._torch.pyexecutor.cuda_graph_runner import (
    CUDA_GRAPH_DUMMY_REQUEST_ID,
    CUDAGraphRunner,
)
from tensorrt_llm._torch.pyexecutor.engine.multimodal import use_mrope
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.model_engine import ModelEngine
from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheManager, ResourceManagerType
from tensorrt_llm._torch.pyexecutor.sampler.penalties import PenaltyStore
from tensorrt_llm._torch.pyexecutor.seq_slot_manager import SeqSlotManager
from tensorrt_llm.llmapi.llm_args import (
    GenPreemptionConfig,
    KvCacheConfig,
    SchedulerConfig,
    SkipSoftmaxAttentionConfig,
    SleepConfig,
)
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.cpu_only

# (pp_size, disable_overlap, enable_overlap_headroom, expected_factor)
SIZING_CASES = [
    # No PP: aggregated baseline, then the extra micro-batch.
    (1, False, False, 1),
    (1, False, True, 2),
    (1, True, True, 1),
    # PP: sized by pp_size, with or without the flag set.
    (4, False, False, 4),
    (4, True, True, 4),
    (2, False, True, 2),
    (4, False, True, 4),
]


@pytest.mark.parametrize(
    "enable_attention_dp,pp_size,disable_overlap,is_v2,is_hybrid,expected",
    [
        # Attention DP, no PP, overlap on, V2.
        (True, 1, False, True, False, True),
        # The same without attention DP: an aggregated or context server
        # (nvbug 6919819) retires requests one iteration late just the same.
        (False, 1, False, True, False, True),
        (True, 1, True, True, False, False),
        (True, 2, False, True, False, False),
        (True, 4, False, True, False, False),
        (True, 1, False, False, False, False),
        (True, 1, False, True, True, False),
        (True, 1, False, False, True, False),
        (False, 1, True, True, False, False),
        (False, 2, False, True, False, False),
        (False, 1, False, False, False, False),
        (False, 1, False, True, True, False),
    ],
)
def test_overlap_headroom_gate(
    enable_attention_dp, pp_size, disable_overlap, is_v2, is_hybrid, expected
):
    mapping = Mapping(
        world_size=pp_size,
        tp_size=1,
        pp_size=pp_size,
        enable_attention_dp=enable_attention_dp,
    )

    assert (
        should_enable_overlap_headroom(
            mapping,
            disable_overlap,
            kv_cache_manager_is_v2=is_v2,
            is_hybrid=is_hybrid,
        )
        is expected
    )


def test_overlap_headroom_gate_does_not_depend_on_disaggregation():
    """Disagg is not a reason to widen the *seat* pool, only the index pool.

    The gate used to take ``cache_transceiver_config`` and return True for any
    disaggregated server. A request in KV transfer holds an index lease and no
    seat, so disaggregation alone never needs an extra seat; only a retiring
    request does. Asserting on the signature states the intent that a value test
    cannot: the parameter's mere presence is what invites the conflation back.
    """
    params = inspect.signature(should_enable_overlap_headroom).parameters
    assert "cache_transceiver_config" not in params
    assert "is_disagg" not in params


def test_overlap_headroom_gate_does_not_require_attention_dp():
    """Retiring requests hold a seat for one iteration with or without attention DP.

    The deferral comes from the overlap executor loop, which admits new work
    before ``_process_previous_batch`` frees the requests that finished in the
    previous iteration. Both branches of ``_fetch_new_requests`` discount those
    retiring requests when ``ADPRouter.exclude_retiring_requests`` is set, so the
    seats they hold must come from the headroom in both cases too. Gating the
    headroom on attention DP left a single-rank context server refilling only
    the seats its previous iteration had not used (nvbug 6919819).
    """
    kwargs = dict(kv_cache_manager_is_v2=True)
    with_adp = Mapping(world_size=1, tp_size=1, pp_size=1, enable_attention_dp=True)
    without_adp = Mapping(world_size=1, tp_size=1, pp_size=1, enable_attention_dp=False)

    assert should_enable_overlap_headroom(with_adp, False, **kwargs) is True
    assert should_enable_overlap_headroom(without_adp, False, **kwargs) is True
    # The overlap scheduler is what defers retirement; without it there is no
    # retiring request to seat.
    assert should_enable_overlap_headroom(without_adp, True, **kwargs) is False


@pytest.mark.parametrize("enable_attention_dp", [False, True])
def test_overlap_seat_pool_is_doubled_with_or_without_attention_dp(enable_attention_dp):
    """End-to-end: the gate reaches the seat count itself.

    Asserting on ``compute_max_num_sequences`` rather than on the predicate is
    what pins the consequence: ``2B`` seats for any non-PP overlap run on V2, so
    a retiring cohort of ``B`` and its replacement can be resident together.
    """
    max_batch_size = 8
    mapping = Mapping(
        world_size=1,
        tp_size=1,
        pp_size=1,
        enable_attention_dp=enable_attention_dp,
    )
    seats = compute_max_num_sequences(
        mapping,
        max_batch_size,
        False,
        enable_overlap_headroom=should_enable_overlap_headroom(
            mapping, False, kv_cache_manager_is_v2=True
        ),
    )
    assert seats == 2 * max_batch_size


@pytest.fixture
def gen_engine(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    monkeypatch.setenv("TLLM_GEN_ADMISSION_TTFT_PERCENTILE", "90")
    return SimpleNamespace(
        mapping=Mapping(),
        batch_size=8,
        max_num_tokens=8,
        max_beam_width=1,
        llm_args=SimpleNamespace(
            disable_overlap_scheduler=False,
            sleep_config=None,
            kv_cache_config=KvCacheConfig(use_kv_cache_manager_v2=True),
            scheduler_config=SchedulerConfig(gen_preemption=GenPreemptionConfig(tpot_budget=0.25)),
        ),
    )


def test_hybrid_gen_preemption_reserves_only_paused_seats(gen_engine: SimpleNamespace) -> None:
    gen_engine.model = SimpleNamespace(
        model_config=SimpleNamespace(
            pretrained_config=SimpleNamespace(architectures=["Qwen3NextForCausalLM"])
        )
    )
    # The model class needs a full config to declare its recurrent state.
    with patch(
        "tensorrt_llm._torch.pyexecutor.model_engine.declares_recurrent_state", return_value=True
    ):
        ModelEngine._init_seq_slots(gen_engine)
    assert gen_engine.enable_overlap_headroom is False
    assert gen_engine.gen_preemption_headroom == 3
    assert gen_engine.max_num_seq_slots == 11
    assert gen_engine.mrope_deltas is None


@pytest.mark.parametrize("target_uses_deltas", [False, True])
def test_injected_model_and_drafter_cover_the_executor_slots(
    gen_engine: SimpleNamespace, target_uses_deltas: bool
) -> None:
    class Model(MultimodalModelMixin, DummyModel):
        pass

    model = Model(torch.float16, rope_scaling={"type": "mrope"} if target_uses_deltas else None)
    draft_model = Model(torch.float16, rope_scaling={"type": "mrope"})
    model.draft_model = draft_model
    ModelEngine._load_model(
        gen_engine,
        model_path="",
        model=model,
        checkpoint_loader=None,
        model_weights_memory_tag=None,
        model_weights_restore_mode=None,
    )
    zeros = torch.zeros
    with patch.object(
        torch, "zeros", side_effect=lambda size, *, dtype, device: zeros(size, dtype=dtype)
    ):
        ModelEngine._init_seq_slots(gen_engine)

    cache = gen_engine.mrope_deltas
    assert use_mrope(model) is model.uses_mrope_deltas is target_uses_deltas
    assert draft_model.uses_mrope_deltas
    assert gen_engine.max_num_seq_slots == 19
    if not target_uses_deltas:
        assert cache is model._mrope_deltas is draft_model._mrope_deltas is None
        return
    assert model._mrope_deltas is draft_model._mrope_deltas is cache
    assert cache is not None and cache.shape == (20,) and cache.dtype == torch.int32


@pytest.mark.parametrize("max_beam_width", [1, 2, 4])
def test_v2_beam_search_keeps_overlap_headroom(max_beam_width: int) -> None:
    """Beam search retains V2 admission and sequence-slot geometry."""
    max_batch_size = 8
    mapping = Mapping(world_size=1, tp_size=1, pp_size=1, enable_attention_dp=True)
    kv_cache_config = KvCacheConfig(use_kv_cache_manager_v2=True)

    is_v2 = resolved_kv_cache_manager_is_v2(kv_cache_config, max_beam_width)
    assert is_v2 is True

    seats = compute_max_num_sequences(
        mapping,
        max_batch_size,
        False,
        enable_overlap_headroom=should_enable_overlap_headroom(
            mapping, False, kv_cache_manager_is_v2=is_v2
        ),
    )
    assert seats == 2 * max_batch_size


def _new_cache_creator() -> KvCacheCreator:
    creator = object.__new__(KvCacheCreator)
    creator._cache_transceiver_config = None
    return verify_instance(
        creator,
        "tensorrt_llm._torch.pyexecutor._util:KvCacheCreator",
        members=("_cache_transceiver_config", "_get_draft_cache_cost"),
    )


@pytest.mark.parametrize(
    "max_beam_width,has_kv_connector,enable_sleep",
    [
        (1, False, False),
        (2, False, False),
        (1, True, False),
        (4, True, False),
        (1, False, True),
        (1, True, True),
    ],
)
def test_resolved_v2_agrees_with_the_manager_the_creator_selects(
    max_beam_width, has_kv_connector, enable_sleep
):
    """Pin the predicate to the selection instead of restating its conditions.

    A value test over ``max_beam_width`` would still pass if the creator grew a
    third demotion trigger, and the pool would silently go back to being sized
    for a manager the executor does not hold. Driving both off
    ``kv_cache_manager_v2_incompatible_features`` and asserting they agree is
    what makes a new trigger a test failure rather than a regression.

    The ``has_kv_connector`` arms carry their weight in the other direction: a
    connector is served through the pool layout registration path and must not
    demote, so they fail if the fallback it used to force comes back.
    """
    kv_cache_config = KvCacheConfig(use_kv_cache_manager_v2=True)
    # A plain model: not Gemma4 hybrid (no per-layer head_dim) and not hybrid
    # linear, so C++ V2 supports beam search without a fallback.
    model_config = SimpleNamespace(
        pretrained_config=SimpleNamespace(architectures=["LlamaForCausalLM"], num_hidden_layers=2),
        sparse_attention_config=None,
    )
    creator = _new_cache_creator()
    creator._max_beam_width = max_beam_width
    creator._kv_connector_manager = object() if has_kv_connector else None
    creator._llm_args = SimpleNamespace(sleep_config=SleepConfig() if enable_sleep else None)

    selected = creator._validate_or_fallback_kv_cache_manager_v2(
        KVCacheManagerV2, model_config, kv_cache_config
    )
    resolved = resolved_kv_cache_manager_is_v2(kv_cache_config, max_beam_width)

    assert selected is KVCacheManagerV2
    assert resolved is issubclass(selected, KVCacheManagerV2)
    assert selected is (KVCacheManagerV2 if resolved else KVCacheManager)


@pytest.mark.parametrize("use_v2", [True, pytest.param(False, marks=pytest.mark.post_merge)])
@pytest.mark.parametrize(
    "max_beam_width,enable_sleep",
    [(1, False), (4, False), (1, True)],
)
def test_skip_softmax_selects_the_dense_manager_resolved_v2_predicts(
    use_v2: bool, max_beam_width: int, enable_sleep: bool
) -> None:
    """Skip Softmax keeps the dense KV cache, so it follows the dense V2 rules.

    ``resolved_kv_cache_manager_is_v2`` sizes the seat pool from the dense
    rules alone, so the manager the creator selects for a Skip Softmax model
    must be the one those rules predict: V2 when requested, including beam
    search and sleep, or V1 when explicitly selected.
    """
    kv_cache_config = KvCacheConfig(use_kv_cache_manager_v2=use_v2)
    model_config = SimpleNamespace(
        pretrained_config=SimpleNamespace(
            architectures=["Qwen3MoeForCausalLM"], num_hidden_layers=2
        ),
        sparse_attention_config=SkipSoftmaxAttentionConfig(threshold_scale_factor=1000.0),
    )
    creator = _new_cache_creator()
    creator._model_engine = SimpleNamespace(model=SimpleNamespace(model_config=model_config))
    creator._kv_cache_config = kv_cache_config
    creator._max_beam_width = max_beam_width
    creator._is_disagg = False
    creator._speculative_config = None
    creator._llm_args = SimpleNamespace(sleep_config=SleepConfig() if enable_sleep else None)

    selected = creator._get_model_kv_cache_manager_cls()
    resolved = resolved_kv_cache_manager_is_v2(kv_cache_config, max_beam_width)

    assert selected is (KVCacheManagerV2 if use_v2 else KVCacheManager)
    assert resolved is issubclass(selected, KVCacheManagerV2)


@pytest.mark.parametrize("max_beam_width", [1, 4])
@pytest.mark.parametrize("enable_sleep", [False, True])
def test_sparse_kv_cache_manager_v2_does_not_fall_back(
    max_beam_width: int, enable_sleep: bool
) -> None:
    """Sparse V2 selection accepts sleep but still rejects unsupported beam search."""
    model_config = SimpleNamespace(
        pretrained_config=SimpleNamespace(architectures=["DeepseekV32ForCausalLM"]),
        sparse_attention_config=SimpleNamespace(algorithm="dsa"),
    )
    creator = _new_cache_creator()
    creator._max_beam_width = max_beam_width
    creator._llm_args = SimpleNamespace(sleep_config=SleepConfig() if enable_sleep else None)

    if max_beam_width > 1:
        with pytest.raises(NotImplementedError, match="sparse-attention models.*'dsa'"):
            creator._validate_or_fallback_kv_cache_manager_v2(
                KVCacheManagerV2, model_config, KvCacheConfig()
            )
    else:
        selected = creator._validate_or_fallback_kv_cache_manager_v2(
            KVCacheManagerV2, model_config, KvCacheConfig()
        )
        assert selected is KVCacheManagerV2


@pytest.mark.parametrize("max_beam_width", [1, 2, 4])
@pytest.mark.parametrize("mla", [False, True])
@pytest.mark.parametrize("fp4_kv_cache", [False, True])
def test_v2_fp4_mla_beam_compatibility(max_beam_width: int, mla: bool, fp4_kv_cache: bool) -> None:
    """Reject unsupported beams before allocating a manager or preparing attention."""
    model_config = SimpleNamespace(
        pretrained_config=SimpleNamespace(
            architectures=["DeepseekV3ForCausalLM" if mla else "LlamaForCausalLM"],
            kv_lora_rank=512 if mla else None,
            qk_rope_head_dim=64 if mla else None,
        ),
        sparse_attention_config=None,
        quant_config=SimpleNamespace(
            quant_mode=SimpleNamespace(has_fp4_kv_cache=lambda: fp4_kv_cache)
        ),
    )
    creator = _new_cache_creator()
    creator._max_beam_width = max_beam_width
    creator._llm_args = SimpleNamespace(sleep_config=None)

    if mla and fp4_kv_cache and max_beam_width > 1:
        with pytest.raises(NotImplementedError, match="FP4 MLA.*max_beam_width > 1"):
            creator._validate_or_fallback_kv_cache_manager_v2(
                KVCacheManagerV2, model_config, KvCacheConfig()
            )
    else:
        assert (
            creator._validate_or_fallback_kv_cache_manager_v2(
                KVCacheManagerV2, model_config, KvCacheConfig()
            )
            is KVCacheManagerV2
        )


def test_resolved_v2_respects_an_explicit_v1_request():
    """A V1 request stays V1 however compatible the runtime features are."""
    assert resolved_kv_cache_manager_is_v2(KvCacheConfig(use_kv_cache_manager_v2=False), 1) is False
    # "auto" is resolved to a bool during model loading; an unresolved value is
    # not a V2 selection.
    assert (
        resolved_kv_cache_manager_is_v2(KvCacheConfig(use_kv_cache_manager_v2="auto"), 1) is False
    )


@pytest.mark.parametrize(
    "block_reuse_config",
    [{"policy": "per_conversation"}, {"swa_endpoint_rewind_tokens": 32}],
)
def test_sleep_preserves_v2_only_block_reuse_config(block_reuse_config):
    creator = _new_cache_creator()
    creator._max_beam_width = 1
    creator._llm_args = SimpleNamespace(sleep_config=SleepConfig())
    model_config = SimpleNamespace(
        pretrained_config=SimpleNamespace(architectures=["Qwen3ForCausalLM"]),
        sparse_attention_config=None,
    )
    kv_cache_config = KvCacheConfig(block_reuse_config=block_reuse_config)

    assert (
        creator._validate_or_fallback_kv_cache_manager_v2(
            KVCacheManagerV2, model_config, kv_cache_config
        )
        is KVCacheManagerV2
    )


@pytest.mark.parametrize("algorithm", ["rocket", "minimax_m3"])
def test_sleep_keeps_selected_sparse_v2_manager(algorithm: str) -> None:
    """Sleep must not replace a sparse V2 manager, even if the algorithm also has V1."""
    creator = object.__new__(KvCacheCreator)
    creator._max_beam_width = 1
    creator._llm_args = SimpleNamespace(sleep_config=SleepConfig())
    model_config = SimpleNamespace(
        pretrained_config=SimpleNamespace(architectures=["LlamaForCausalLM"]),
        sparse_attention_config=SimpleNamespace(algorithm=algorithm),
    )

    from tensorrt_llm._torch.attention.backends.sparse import get_sparse_attn_kv_cache_manager

    manager = get_sparse_attn_kv_cache_manager(
        model_config.sparse_attention_config, use_kv_cache_manager_v2=True
    )
    assert issubclass(manager, KVCacheManagerV2)
    assert (
        creator._validate_or_fallback_kv_cache_manager_v2(manager, model_config, KvCacheConfig())
        is manager
    )


@pytest.mark.parametrize("max_beam_width", [None, 1, 2, 4])
def test_v2_incompatible_features_allow_beam_search(max_beam_width: int | None) -> None:
    assert kv_cache_manager_v2_incompatible_features(max_beam_width) == []


def test_v2_incompatibility_does_not_depend_on_the_kv_connector():
    """A KV connector is served by pool layout registration, not a V1 fallback.

    Asserting this by signature rather than by value is what keeps the demotion
    from creeping back: a connector argument that no longer changes the answer
    would still invite callers to reason as though it did, exactly the
    conflation ``test_overlap_headroom_gate_does_not_depend_on_disaggregation``
    guards against for the seat pool.
    """
    for fn in (kv_cache_manager_v2_incompatible_features, resolved_kv_cache_manager_is_v2):
        params = inspect.signature(fn).parameters
        assert "has_kv_connector" not in params
        assert not [p for p in params if "connector" in p]


@pytest.mark.parametrize("pp_size,expected", [(1, True), (2, False)])
def test_adp_dummy_fix_gate(pp_size, expected):
    mapping = Mapping(world_size=pp_size, tp_size=1, pp_size=pp_size)
    assert should_enable_adp_dummy_fixes(mapping) is expected


@pytest.mark.parametrize(
    "model_type,pp_size,disable_overlap,expected",
    [
        ("kimi_k2", 1, True, True),
        ("kimi_k2", 1, False, False),
        ("deepseek_v4", 1, False, True),
        ("qwen3_5_moe", 1, False, True),
        ("deepseek_v4", 2, True, False),
    ],
)
def test_scheduler_aware_adp_dummy_scope(model_type, pp_size, disable_overlap, expected):
    mapping = Mapping(world_size=pp_size, tp_size=1, pp_size=pp_size)
    assert should_enable_scheduler_aware_adp_dummy(model_type, mapping, disable_overlap) is expected


@pytest.mark.parametrize(
    "pp_size,disable_overlap,expected",
    [
        (1, True, True),
        (1, False, False),
        (2, True, False),
    ],
)
def test_non_overlap_adp_forward_intent_scope(pp_size, disable_overlap, expected):
    mapping = Mapping(world_size=pp_size, tp_size=1, pp_size=pp_size)
    assert should_enable_non_overlap_adp_forward_intent(mapping, disable_overlap) is expected


@pytest.mark.parametrize(
    "pp_size,disable_overlap,enable_overlap_headroom,expected_factor", SIZING_CASES
)
def test_compute_max_num_sequences_scopes_overlap_headroom(
    pp_size, disable_overlap, enable_overlap_headroom, expected_factor
):
    max_batch_size = 8
    mapping = Mapping(world_size=pp_size, tp_size=1, pp_size=pp_size)
    assert (
        compute_max_num_sequences(
            mapping,
            max_batch_size,
            disable_overlap,
            enable_overlap_headroom=enable_overlap_headroom,
        )
        == max_batch_size * expected_factor
    )


def test_seat_pool_has_no_disagg_term():
    """The disaggregation 2x is confined to KVCacheManagerV2's index pool.

    A request awaiting its KV transfer holds an *index* lease and no seat at all:
    ``SeqSlotManager.prepare_resources`` skips ``DISAGG_GENERATION_INIT``
    requests outright and only seats one once its transmission completes, while
    admission stays at ``max_batch_size * pp_size``. So the index pool
    legitimately runs ahead of the seat pool, and doubling the *seat* pool would
    buy nothing while doubling everything keyed by seat -- sampler state,
    ``[seats, draft_len, vocab]`` draft probabilities (~800 MB at 512 seats), the
    penalty tensors and the pinned-host block-offset tables.

    Asserting on the signature rather than on a return value is deliberate: a
    value test cannot distinguish "the parameter is gone" from "the parameter
    defaults to False", and it is the parameter's *existence* that invites a
    caller to propagate the factor.
    """
    assert "is_disagg" not in inspect.signature(compute_max_num_sequences).parameters
    assert "is_disagg" not in inspect.signature(resolve_max_num_sequences).parameters


@pytest.mark.parametrize("enable_attention_dp", [False, True])
@pytest.mark.parametrize("pp_size", [1, 2])
@pytest.mark.parametrize("is_disagg", [False, True])
@pytest.mark.parametrize("disable_overlap_scheduler", [False, True])
def test_sizing_matches_kv_manager_admission_bound(
    enable_attention_dp, pp_size, is_disagg, disable_overlap_scheduler
):
    """The two pools are computed in different modules; hold them in step.

    Asserting the two expressions against each other rather than against literals
    means a drift in either one fails here rather than at startup in
    ``validate_seq_slot_pool_covers_admission`` -- and the assertion is exactly
    that validator's invariant.

    The seat gate is the narrower predicate: it has no disaggregation term,
    because a request in KV transfer holds an index lease and no seat. So the
    index pool runs ahead wherever the manager widens and the seat gate does not
    -- a disaggregated run without the overlap term, e.g. one with the overlap
    scheduler disabled. That direction is permitted; what must never happen is
    the reverse, which is what shipped as nvbug 6627795.
    """
    max_batch_size = 8
    mapping = Mapping(
        world_size=pp_size,
        tp_size=1,
        pp_size=pp_size,
        enable_attention_dp=enable_attention_dp,
    )
    enable_overlap_headroom = should_enable_overlap_headroom(
        mapping,
        disable_overlap_scheduler,
        kv_cache_manager_is_v2=True,
    )

    seats = compute_max_num_sequences(
        mapping,
        max_batch_size,
        disable_overlap_scheduler,
        enable_overlap_headroom=enable_overlap_headroom,
    )

    # Mirrors the arithmetic in KVCacheManagerV2.__init__.
    overlap_term = not disable_overlap_scheduler and pp_size == 1
    extra_leases = is_disagg or overlap_term
    admission_bound = max_batch_size * pp_size * (2 if extra_leases else 1)

    assert admission_bound >= seats

    if extra_leases and not enable_overlap_headroom:
        assert admission_bound == 2 * seats
    else:
        assert admission_bound == seats


class _FakeManager:
    """Stands in for a KV cache manager that publishes an admission bound."""

    def __init__(self, max_admissible_sequences):
        self.max_admissible_sequences = max_admissible_sequences


def test_validator_accepts_the_matching_pair():
    validate_seq_slot_pool_covers_admission(16, _FakeManager(16))


def test_validator_rejects_an_index_pool_below_the_seat_pool():
    """The direction that shipped as nvbug 6627795, and it is never legitimate.

    A one-sided ``seats >= admissible`` guard is what let it through: the seat
    pool grew to 2B while the index pool stayed at B+1, which satisfies the
    one-sided form and silently defers admitted requests one at a time.
    """
    with pytest.raises(ValueError, match="smaller than the seat"):
        validate_seq_slot_pool_covers_admission(16, _FakeManager(8))


def test_validator_permits_an_index_pool_above_the_seat_pool():
    """A surplus of index leases is the design, in three independent ways.

    Under disaggregation a request in KV transfer holds its index lease with no
    seat (``SeqSlotManager.prepare_resources`` skips ``DISAGG_GENERATION_INIT``),
    so the manager's ``is_disagg`` term deliberately has no seat-pool
    counterpart. A hybrid model suppresses the seat headroom -- SSM state is
    sized from ``max_batch_size`` -- while a V2 index pool behind it still
    widens. And a disaggregated run with the overlap scheduler disabled widens the
    index pool while the seat gate stays shut.

    That gap is accepted rather than engineered away: admission is capped
    independently at ``max_num_active_requests`` (``max_batch_size * pp_size``),
    so a surplus lease is never extra concurrency, and it is the cheap direction
    -- spare leases cost page-table rows, spare seats would cost sampler state,
    the eagerly allocated ``[seats, draft_len, vocab]`` draft probabilities and
    the pinned-host block-offset tables. Widening the seat pool to make the two
    numbers equal would buy allocation and no admission, which is why the
    validator checks coverage rather than equality.

    Asserting on the signature as well: ``is_disagg`` used to select which
    surplus was tolerated, and its absence is what stops the validator from
    growing a second copy of the manager's predicate.
    """
    validate_seq_slot_pool_covers_admission(16, _FakeManager(32))
    assert "is_disagg" not in inspect.signature(validate_seq_slot_pool_covers_admission).parameters


def test_validate_seq_slot_pool_ignores_managers_without_a_bound():
    """The V1/C++ manager does not publish one; the check must not fire."""
    validate_seq_slot_pool_covers_admission(1, Mock(spec=[]))
    validate_seq_slot_pool_covers_admission(1, None)


def test_validate_seq_slot_pool_ignores_a_non_integer_bound():
    """A bare ``Mock`` auto-creates the attribute, so ``is None`` is not enough.

    ``create_py_executor_instance`` is called with a ``Mock()`` cache manager in
    other modules' tests (e.g. test_dual_pool_kv_cache). Keying the opt-in on
    ``is None`` would let a ``Mock`` attribute reach the comparison and raise
    ``TypeError`` from a startup validator.
    """
    validate_seq_slot_pool_covers_admission(1, Mock())


@pytest.mark.parametrize(
    "cache_transceiver_config,expected",
    [
        (None, False),
        (SimpleNamespace(backend=None), False),
        (SimpleNamespace(backend="UCX"), True),
    ],
)
def test_is_disagg_enabled_is_the_single_definition(cache_transceiver_config, expected):
    """One definition of "this is a disaggregated server".

    The ``backend is not None`` test used to be inlined at each use site, which is
    how a derived fact acquires copies that then disagree.
    """
    assert is_disagg_enabled(cache_transceiver_config) is expected


@pytest.mark.parametrize(
    "explicit,engine_seats,expected",
    [
        (24, 16, 24),  # an explicit value wins
        (None, 16, 16),  # otherwise the engine's own pool
        (None, None, 16),  # only then recompute, *with* the engine's gate
    ],
)
def test_resolve_max_num_sequences_prefers_the_published_pool(explicit, engine_seats, expected):
    """The fallback must never be able to undercut the pool it indexes.

    The recomputing branch used to be the *first* branch and was called without
    ``enable_overlap_headroom``, so a caller that omitted ``max_num_sequences``
    silently sized the sampler and the executor's SeqSlotManager below the index
    pool they share indices with. The third row is that branch, and it must still
    land on the headroom value.
    """
    engine = SimpleNamespace(
        max_num_seq_slots=engine_seats,
        enable_overlap_headroom=True,
    )
    mapping = Mapping(world_size=1, tp_size=1, pp_size=1, enable_attention_dp=True)
    llm_args = SimpleNamespace(disable_overlap_scheduler=False)

    assert (
        resolve_max_num_sequences(
            engine,
            mapping,
            8,
            llm_args,
            max_num_sequences=explicit,
        )
        == expected
    )


def test_resolve_max_num_sequences_reads_llm_args_only_in_the_fallback():
    """The two short-circuit branches must not touch ``llm_args`` at all.

    Reading ``disable_overlap_scheduler`` at the *call site* made every caller
    depend on a field only the third branch uses, which broke callers that hold a
    lighter args object and pass ``max_num_sequences`` explicitly. An args object
    that raises on attribute access is the only way to state that as a test:
    asserting on the return value cannot distinguish "not used" from "used and
    happened to agree".
    """

    class _Exploding:
        def __getattr__(self, name):
            raise AssertionError(f"llm_args.{name} read on a path that must not need it")

    engine_with_pool = SimpleNamespace(max_num_seq_slots=16)
    mapping = Mapping(world_size=1, tp_size=1, pp_size=1, enable_attention_dp=True)

    # Branch 1: an explicit value wins, even with no pool published at all.
    assert (
        resolve_max_num_sequences(
            SimpleNamespace(),
            mapping,
            8,
            _Exploding(),
            max_num_sequences=24,
        )
        == 24
    )
    # Branch 2: the engine's published pool.
    assert resolve_max_num_sequences(engine_with_pool, mapping, 8, _Exploding()) == 16


def test_sampler_args_require_the_resolved_pool():
    """``max_num_sequences`` is required, and the raw material for re-deriving it
    is gone from the signature.

    ``create_torch_sampler_args`` used to default it by recomputing from
    ``mapping``/``max_batch_size`` without the headroom gate, i.e. it could only
    ever produce a number smaller than the slots the sampler indexes.
    """
    params = inspect.signature(create_torch_sampler_args).parameters

    assert params["max_num_sequences"].default is inspect.Parameter.empty
    assert "mapping" not in params
    assert "max_batch_size" not in params


@pytest.mark.parametrize(
    "pp_size, rank, share_beam_state, is_sampling_rank",
    [(1, 0, False, True), (2, 0, True, False), (2, 1, True, True)],
)
def test_instantiate_sampler_shares_beam_state_for_pp(
    pp_size: int, rank: int, share_beam_state: bool, is_sampling_rank: bool
) -> None:
    engine = SimpleNamespace(
        max_seq_len=16,
        spec_config=None,
        model=SimpleNamespace(model_config=SimpleNamespace(is_generation=True)),
    )
    llm_args = SimpleNamespace(
        sampler_force_async_worker=False,
        disable_overlap_scheduler=False,
        enable_speculative_beam_history_d2h=False,
        load_format=util_module.LoadFormat.AUTO,
    )
    mapping = Mapping(world_size=pp_size, rank=rank, tp_size=1, pp_size=pp_size)
    with patch.object(util_module.TorchSampler, "__init__", return_value=None) as initialize:
        sampler = util_module.instantiate_sampler(
            engine,
            llm_args,
            mapping,
            max_batch_size=1,
            max_beam_width=2,
            speculative_config=None,
            max_num_sequences=pp_size,
        )
    sampler_args = initialize.call_args.args[0]
    assert sampler_args.share_beam_search_state is share_beam_state
    assert sampler_args.is_sampling_rank is is_sampling_rank
    assert sampler.fail_nonfinite_logits is True


@pytest.mark.parametrize("slot_factor", [1, 2])
def test_sampler_uses_executor_slot_pool_capacity(slot_factor):
    max_batch_size = 8
    max_num_sequences = max_batch_size * slot_factor
    args = create_torch_sampler_args(
        max_seq_len=1024,
        speculative_config=None,
        max_beam_width=1,
        disable_overlap_scheduler=False,
        enable_async_worker=False,
        enable_speculative_beam_history_d2h=False,
        max_num_sequences=max_num_sequences,
        share_beam_search_state=False,
    )
    assert args.max_num_sequences == max_num_sequences


def _make_kv_cache_creator(disable_overlap_scheduler: bool, is_v2: bool = True) -> KvCacheCreator:
    """Minimal creator whose only job is to reach _create_kv_cache_manager."""
    c = _new_cache_creator()
    c._mapping = Mapping(world_size=1, tp_size=1, pp_size=1)
    c._kv_cache_config = Mock()
    c._tokens_per_block = 32
    c._max_seq_len = 1024
    c._max_batch_size = 8
    c._max_num_tokens = 8192
    c._max_beam_width = 1
    c._speculative_config = None
    c._sparse_attention_config = None
    c._kv_connector_manager = None
    c._execution_stream = None
    c._is_disagg = False
    c._is_kv_cache_manager_v2 = is_v2
    c._disable_overlap_scheduler = disable_overlap_scheduler
    c._llm_args = SimpleNamespace(
        kv_cache_config=SimpleNamespace(kv_events_config=None),
        enable_locality_domains=False,
    )
    # Short-circuit the post-construction max_seq_len fixup.
    c._skip_est = True
    c._get_model_kv_cache_manager_cls = Mock(
        return_value=KVCacheManagerV2 if is_v2 else KVCacheManager
    )
    c._should_create_separate_draft_kv_cache = Mock(return_value=False)
    c._enable_kv_cache_stats = Mock(return_value=False)
    return c


@pytest.mark.parametrize("disable_overlap_scheduler", [False, True])
def test_kv_cache_manager_receives_the_overlap_scheduler_flag(disable_overlap_scheduler):
    """The index pool needs the overlap flag, and only the creator can supply it.

    ``KVCacheManagerV2`` derives its own lease headroom from
    ``is_disagg or (overlap on and not has_pp)`` -- deliberately looser than the
    seat gate, since over-leasing is cheap and under-leasing hangs. That makes
    ``disable_overlap_scheduler`` load-bearing on the constructor: drop it and
    every aggregated V2 deployment silently reverts to a single cohort of leases,
    which is the nvbug 6627795 shortfall.
    """
    creator = _make_kv_cache_creator(disable_overlap_scheduler)
    creator._model_engine = SimpleNamespace(
        model=SimpleNamespace(model_config=SimpleNamespace(is_generation=True)),
    )

    with patch(
        "tensorrt_llm._torch.pyexecutor._util._create_kv_cache_manager",
        return_value=None,
    ) as create:
        creator._create_kv_cache_manager()

    assert create.call_args.kwargs["disable_overlap_scheduler"] is disable_overlap_scheduler


def _fake_req(request_id, *, init_state=False, transmission_complete=False):
    """Minimal stand-in for the attributes ``prepare_resources`` touches."""
    return SimpleNamespace(
        request_id=request_id,
        seq_slot=None,
        py_seq_slot=None,
        return_perf_metrics=False,
        is_disagg_generation_init_state=init_state,
        is_disagg_generation_transmission_complete=transmission_complete,
    )


def _batch(*requests):
    return SimpleNamespace(all_requests=lambda: list(requests))


def test_seq_slot_manager_skips_disagg_generation_init_without_raising():
    """Regression: the skip branch referenced an unimported ``logger``.

    ``SeqSlotManager.prepare_resources`` logs before ``continue``-ing past a
    ``DISAGG_GENERATION_INIT`` request, but ``seq_slot_manager.py`` never
    imported ``logger``, so reaching this branch raised ``NameError`` instead of
    deferring the request. Every disaggregated generation server takes this path
    on its first look at a request whose KV transfer has not completed.

    Patching the logger and asserting it was called is what pins the branch as
    *executed*: without it an empty body would satisfy the no-raise assertion
    just as well.
    """
    manager = SeqSlotManager(max_num_sequences=4)
    request = _fake_req(7, init_state=True)

    with patch.object(seq_slot_manager_module, "logger") as log:
        manager.prepare_resources(_batch(request))

    log.info.assert_called_once()
    # Deferred, not seated -- and no slot was consumed on its behalf.
    assert request.seq_slot is None
    assert request.py_seq_slot is None
    assert manager.slot_manager.get_slot(7) is None
    assert len(manager.slot_manager.free_slots) == 4


def test_seq_slot_manager_seats_the_request_once_its_transfer_completes():
    """The other half of the skip branch: the same request is seated later.

    Asserting both halves against one request is what shows the skip is a
    deferral rather than a drop.
    """
    manager = SeqSlotManager(max_num_sequences=4)
    request = _fake_req(7, init_state=True)

    with patch.object(seq_slot_manager_module, "logger"):
        manager.prepare_resources(_batch(request))
    assert request.seq_slot is None

    request.is_disagg_generation_init_state = False
    request.is_disagg_generation_transmission_complete = True
    manager.prepare_resources(_batch(request))

    assert request.seq_slot is not None
    assert request.py_seq_slot == request.seq_slot
    assert manager.slot_manager.get_slot(7) == request.seq_slot


def test_reseated_request_reseeds_its_mrope_delta():
    """A recompute pause frees the slot; the request may get the same index back.

    Another request can write that slot's delta in between, so a re-seated
    request must not count its old index as already seeded.
    """
    manager = SeqSlotManager(max_num_sequences=1)
    paused = _fake_req(7)
    paused.is_dummy = False
    paused.py_mrope_position_delta = torch.tensor([-3], dtype=torch.int32)
    manager.prepare_resources(_batch(paused))
    paused.py_mrope_delta_cache_slot = paused.py_seq_slot
    assert not CUDAGraphRunner._needs_mrope_delta_cache_update(paused)

    manager.free_resources(paused)
    paused.seq_slot = None  # LlmRequest.pause() resets it.
    other = _fake_req(8)
    manager.prepare_resources(_batch(other))
    manager.free_resources(other)
    manager.prepare_resources(_batch(paused))

    assert paused.py_seq_slot == other.py_seq_slot
    assert CUDAGraphRunner._needs_mrope_delta_cache_update(paused)


def test_kv_cache_bounce_reserve_matches_route_and_exec_pool_knobs(monkeypatch):
    from tensorrt_llm._torch.disaggregation.base import agent as base_agent
    from tensorrt_llm.llmapi.llm_args import CacheTransceiverConfig

    for env_var in (
        "TRTLLM_NIXL_BOUNCE_USE_ZERO_COPY_ARGUMENTS",
        "TRTLLM_NIXL_BOUNCE_MAX_CHUNK_SIZE_BYTES",
        "TRTLLM_NIXL_BOUNCE_COPY_STREAM_COUNT",
    ):
        monkeypatch.delenv(env_var, raising=False)
    monkeypatch.setattr(base_agent, "use_pure_python_transfer_agent", lambda: False)

    assert get_kv_cache_bounce_reserve_bytes(None) == 0
    assert (
        get_kv_cache_bounce_reserve_bytes(
            CacheTransceiverConfig(
                backend="NIXL", transceiver_runtime="PYTHON", kv_cache_bounce_size_mb=0
            )
        )
        == 0
    )
    # C++ transceiver ignores kv_cache_bounce_size_mb, so it must reserve 0.
    assert (
        get_kv_cache_bounce_reserve_bytes(
            CacheTransceiverConfig(
                backend="NIXL", transceiver_runtime="CPP", kv_cache_bounce_size_mb=512
            )
        )
        == 0
    )
    # Python NIXL with C++ transfer agent and default zero-copy arguments reserves the arena bytes.
    cfg_py_nixl = CacheTransceiverConfig(
        backend="NIXL", transceiver_runtime="PYTHON", kv_cache_bounce_size_mb=512
    )
    assert get_kv_cache_bounce_reserve_bytes(cfg_py_nixl) == (512 << 20)

    # Pure-Python transfer agent ignores kv_cache_bounce_size_mb and allocates no bounce arena.
    monkeypatch.setattr(base_agent, "use_pure_python_transfer_agent", lambda: True)
    assert get_kv_cache_bounce_reserve_bytes(cfg_py_nixl) == 0
    monkeypatch.setattr(base_agent, "use_pure_python_transfer_agent", lambda: False)

    # Disabling zero-copy arguments adds copy_stream_count * max(1024, max_chunk // 256) * 20.
    cfg_scratch = CacheTransceiverConfig(
        backend="NIXL",
        transceiver_runtime="PYTHON",
        kv_cache_bounce_size_mb=256,
        agent_bounce_params={
            "use_zero_copy_arguments": "0",
            "max_chunk_size": "16MB",
            "copy_stream_count": "4",
        },
    )
    expected_scratch = 4 * ((16 << 20) // 256) * 20
    assert get_kv_cache_bounce_reserve_bytes(cfg_scratch) == (256 << 20) + expected_scratch

    # Env vars apply when not overridden by agent_bounce_params, and max_chunk clamps to arena.
    monkeypatch.setenv("TRTLLM_NIXL_BOUNCE_USE_ZERO_COPY_ARGUMENTS", "false")
    monkeypatch.setenv("TRTLLM_NIXL_BOUNCE_MAX_CHUNK_SIZE_BYTES", "64MB")
    monkeypatch.setenv("TRTLLM_NIXL_BOUNCE_COPY_STREAM_COUNT", "2")
    cfg_clamped = CacheTransceiverConfig(
        backend="NIXL",
        transceiver_runtime="PYTHON",
        kv_cache_bounce_size_mb=16,
    )
    expected_clamped = 2 * ((16 << 20) // 256) * 20
    assert get_kv_cache_bounce_reserve_bytes(cfg_clamped) == (16 << 20) + expected_clamped

    # Valid agent_bounce_params values override valid TRTLLM_NIXL_BOUNCE_* env vars.
    cfg_override = CacheTransceiverConfig(
        backend="NIXL",
        transceiver_runtime="PYTHON",
        kv_cache_bounce_size_mb=64,
        agent_bounce_params={"max_chunk_size": "8MB", "copy_stream_count": "4"},
    )
    assert (
        get_kv_cache_bounce_reserve_bytes(cfg_override) == (64 << 20) + 4 * ((8 << 20) // 256) * 20
    )
    cfg_zero_copy = CacheTransceiverConfig(
        backend="NIXL",
        transceiver_runtime="PYTHON",
        kv_cache_bounce_size_mb=64,
        agent_bounce_params={"use_zero_copy_arguments": "1"},
    )
    assert get_kv_cache_bounce_reserve_bytes(cfg_zero_copy) == (64 << 20)

    # Padded values are rejected to match native BounceConfig parsers and keep fallback values.
    cfg_padded = CacheTransceiverConfig(
        backend="NIXL",
        transceiver_runtime="PYTHON",
        kv_cache_bounce_size_mb=64,
        agent_bounce_params={
            "use_zero_copy_arguments": " true ",
            "max_chunk_size": " 8MB ",
            "copy_stream_count": " 4 ",
        },
    )
    expected_padded_fallback = 2 * ((64 << 20) // 256) * 20
    assert get_kv_cache_bounce_reserve_bytes(cfg_padded) == (64 << 20) + expected_padded_fallback


def test_helix_kv_cache_sizing_deducts_nixl_bounce_reserve(monkeypatch):
    from tensorrt_llm._torch.disaggregation.base import agent as base_agent
    from tensorrt_llm.llmapi.llm_args import CacheTransceiverConfig

    monkeypatch.delenv("TRTLLM_NIXL_BOUNCE_USE_ZERO_COPY_ARGUMENTS", raising=False)
    monkeypatch.setattr(base_agent, "use_pure_python_transfer_agent", lambda: False)

    creator = object.__new__(KvCacheCreator)
    creator._kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.5)
    creator._is_disagg = True
    creator._cache_transceiver_config = CacheTransceiverConfig(
        backend="NIXL",
        transceiver_runtime="PYTHON",
        kv_cache_bounce_size_mb=1024,
    )
    free_mem = 10 << 30
    monkeypatch.setattr(util_module.torch.cuda, "mem_get_info", lambda: (free_mem, 20 << 30))
    creator._configure_helix_kv_cache_capacity()
    assert creator._kv_cache_config.max_gpu_total_bytes == int((free_mem - (1024 << 20)) * 0.5)

    # When the optional bounce arena would exhaust free memory on an otherwise viable worker,
    # skip the reserve so startup keeps positive KV capacity and falls back to direct NIXL.
    creator._kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.5)
    tight_free_mem = 1024 << 20
    monkeypatch.setattr(util_module.torch.cuda, "mem_get_info", lambda: (tight_free_mem, 20 << 30))
    creator._configure_helix_kv_cache_capacity()
    assert creator._kv_cache_config.max_gpu_total_bytes == int(tight_free_mem * 0.5)

    # Even when (free_mem - bounce_reserve) * fraction > 0, skipping is required if the remaining
    # local cap rounds down to zero whole physical pages after V2's cross-rank token sync.
    # Reproduce TP1/CP2, PP1, 61 layers * 1152 B/token/layer, 32-token pages (2,248,704 B/page),
    # 1 GiB + 2 MiB free, 1 GiB bounce arena, fraction=0.5.
    from tensorrt_llm._torch.pyexecutor._util import CacheCost
    from tensorrt_llm._torch.pyexecutor.kv_cache import kv_cache_manager_v2 as v2_mod
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from tensorrt_llm.mapping import CpType

    page_slope = 61 * 1152
    tokens_per_block = 32
    creator._model_engine = SimpleNamespace()
    creator._tokens_per_block = tokens_per_block
    creator._get_kv_size_per_token = lambda: CacheCost(slope=page_slope)
    creator._kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.5)
    almost_tight_free_mem = (1024 << 20) + (2 << 20)
    monkeypatch.setattr(
        util_module.torch.cuda, "mem_get_info", lambda: (almost_tight_free_mem, 20 << 30)
    )
    creator._configure_helix_kv_cache_capacity()
    assert creator._kv_cache_config.max_gpu_total_bytes == int(almost_tight_free_mem * 0.5)

    # Verify V2's post-sync allocatable quota is strictly positive (never 0) for this Helix config.
    v2_mgr = object.__new__(KVCacheManagerV2)
    v2_mgr.mapping = Mapping(world_size=2, rank=0, cp_size=2, cp_config={"cp_type": CpType.HELIX})
    v2_mgr.tokens_per_block = tokens_per_block
    v2_mgr._ledger_tokens_per_block = tokens_per_block * 2
    v2_mgr.max_batch_size = 1
    v2_mgr.gen_preemption_headroom = 0
    v2_mgr.max_num_tokens = 128
    v2_mgr.enable_swa_scratch_reuse = False
    v2_mgr._generation_kv_capacity_headroom = 0
    v2_mgr.layer_specs = None
    v2_mgr._fixed_region_quota = lambda: 0
    v2_mgr._get_runtime_cache_size_layer_components = lambda: ([1152] * 61, [None] * 61)
    v2_mgr._get_runtime_cache_size_scratch_group_keys = lambda: None
    monkeypatch.setattr(
        v2_mod.Distributed,
        "get",
        lambda _mapping: SimpleNamespace(allreduce=lambda val, op=None: val),
    )
    synced_quota = v2_mgr._resolve_gpu_quota_from_config(creator._kv_cache_config)
    assert synced_quota >= page_slope * tokens_per_block


def test_seq_slot_turnover_reuses_slots_and_stays_in_range():
    """Full retirement/replacement turnover over a pool sized 2B.

    Walks several generations of requests through the pool, freeing each cohort
    before admitting the next, and checks the two properties that matter for a
    ``py_seq_slot``-indexed buffer: every id stays inside ``[0, capacity)``, and
    ids are distinct among co-resident requests. A leak in ``free_resources``
    shows up as exhaustion; an off-by-one in sizing shows up as an id equal to
    the capacity, which would be an out-of-bounds write into sampler state.
    """
    capacity = 8
    manager = SeqSlotManager(max_num_sequences=capacity)

    next_id = 0
    for _ in range(5):
        cohort = [_fake_req(next_id + i) for i in range(capacity)]
        next_id += capacity
        manager.prepare_resources(_batch(*cohort))

        slots = [r.py_seq_slot for r in cohort]
        assert all(0 <= s < capacity for s in slots), slots
        assert len(set(slots)) == capacity
        assert not manager.slot_manager.free_slots

        for r in cohort:
            manager.free_resources(r)
        assert len(manager.slot_manager.free_slots) == capacity


def test_seq_slot_ids_remain_valid_after_partial_reuse():
    """High slot ids after allocation/reuse, which is where sizing bugs bite.

    ``SlotManager.free_slots`` is a ``set``, so a freed high id is handed back on
    a later ``add_slot`` in an order nothing should depend on. Retiring the
    lower half and admitting a replacement cohort is the turnover shape that
    nvbug 6627795 hit: the replacements coexist with the still-resident upper
    half, so the pool must hold both at once.
    """
    capacity = 8
    manager = SeqSlotManager(max_num_sequences=capacity)

    resident = [_fake_req(i) for i in range(capacity)]
    manager.prepare_resources(_batch(*resident))
    assert not manager.slot_manager.free_slots

    retiring, staying = resident[: capacity // 2], resident[capacity // 2 :]
    for r in retiring:
        manager.free_resources(r)

    replacements = [_fake_req(100 + i) for i in range(capacity // 2)]
    manager.prepare_resources(_batch(*replacements))

    live = staying + replacements
    slots = [r.py_seq_slot for r in live]
    assert all(0 <= s < capacity for s in slots), slots
    assert len(set(slots)) == len(live)
    assert not manager.slot_manager.free_slots


# The penalty workspace (``PenaltyStore.counts_cuda`` / ``presence_prefix_cuda``) is
# allocated on the first penalized request, after the KV cache has taken its share
# of free memory, so the estimation has to reserve the part the headroom adds.
@pytest.mark.parametrize("max_beam_width", [1, 4])
def test_penalty_workspace_reserve_covers_only_the_headroom_seats(max_beam_width):
    vocab_size, max_batch_size = 152064, 2048
    seats = compute_max_num_sequences(
        Mapping(world_size=1, tp_size=1, pp_size=1),
        max_batch_size,
        disable_overlap_scheduler=False,
        enable_overlap_headroom=True,
    )
    assert seats == 2 * max_batch_size
    reserve = get_overlap_headroom_penalty_workspace_bytes(
        max_num_sequences=seats,
        num_sequences_without_headroom=max_batch_size,
        max_beam_width=max_beam_width,
        vocab_size=vocab_size,
    )
    # int32 counts per beam of each extra seat, plus one bool prefix row per extra seat.
    assert reserve == max_batch_size * vocab_size * (4 * max_beam_width + 1)


@pytest.mark.parametrize(
    "max_num_sequences,num_sequences_without_headroom,vocab_size",
    [
        (8, 8, 1000),  # headroom off: the slack has always covered these seats
        (16, 16, 1000),  # pipeline parallelism: the pool is pp_size wide either way
        (16, 8, None),  # vocabulary unknown
    ],
)
def test_penalty_workspace_reserve_is_zero_without_extra_seats(
    max_num_sequences, num_sequences_without_headroom, vocab_size
):
    assert (
        get_overlap_headroom_penalty_workspace_bytes(
            max_num_sequences=max_num_sequences,
            num_sequences_without_headroom=num_sequences_without_headroom,
            max_beam_width=1,
            vocab_size=vocab_size,
        )
        == 0
    )


def _penalty_store(max_num_sequences, max_beam_width=1):
    return PenaltyStore.create(
        max_num_sequences=max_num_sequences, max_beam_width=max_beam_width, device="cpu"
    )


def _sampler_with(store):
    return SimpleNamespace(_penalty_handler=SimpleNamespace(store=store))


def test_penalty_store_is_read_from_the_torch_sampler_only():
    store = _penalty_store(16)
    assert get_penalty_store(_sampler_with(store)) is store
    # Early-stop samplers own no penalty handler, and estimation may have no sampler.
    assert get_penalty_store(SimpleNamespace()) is None
    assert get_penalty_store(None) is None
    # A mocked sampler auto-creates the attributes; that is not a store to size from.
    assert get_penalty_store(Mock()) is None


@pytest.mark.parametrize("enable_overlap_headroom", [False, True])
def test_kv_estimation_reserves_the_headroom_penalty_workspace(enable_overlap_headroom):
    """The reserve follows the profiling executor's own sampler store."""
    max_batch_size, vocab_size = 64, 1000
    mapping = Mapping(world_size=1, tp_size=1, pp_size=1)
    seats = compute_max_num_sequences(
        mapping, max_batch_size, False, enable_overlap_headroom=enable_overlap_headroom
    )
    creator = _new_cache_creator()
    creator._mapping = mapping
    creator._max_batch_size = max_batch_size
    creator._llm_args = SimpleNamespace(disable_overlap_scheduler=False)
    creator._model_engine = SimpleNamespace(
        model=SimpleNamespace(
            model_config=SimpleNamespace(pretrained_config=SimpleNamespace(vocab_size=vocab_size))
        )
    )
    py_executor = SimpleNamespace(sampler=_sampler_with(_penalty_store(seats)))
    expected = max_batch_size * vocab_size * 5 if enable_overlap_headroom else 0
    assert creator._get_penalty_workspace_reserve(py_executor) == expected
    # No executor (skipped estimation) or a sampler without penalties reserves nothing.
    assert creator._get_penalty_workspace_reserve(None) == 0
    assert creator._get_penalty_workspace_reserve(SimpleNamespace(sampler=SimpleNamespace())) == 0
    # Nor does a mocked executor, as the KV-estimation tests pass in.
    assert creator._get_penalty_workspace_reserve(Mock()) == 0


def test_torch_sampler_create_store_allocates_cba_only_on_sampling_rank(monkeypatch):
    """TorchSampler.__init__ allocates BeamSearchStore.cba only when is_sampling_rank=True."""
    import torch

    from tensorrt_llm._torch.pyexecutor.sampler import sampler as sampler_mod
    from tensorrt_llm._torch.pyexecutor.sampler.beam_search import BeamSearchStore

    orig_empty = torch.empty
    orig_create = BeamSearchStore.create
    orig_penalty = sampler_mod.PenaltyHandler

    class _CpuFinishHandler:
        def __init__(self, *, max_num_sequences, max_beam_width, max_tokens, max_seq_len):
            self.store = SimpleNamespace(
                finish_reasons_cuda=orig_empty(
                    (max_tokens, max_num_sequences, max_beam_width), dtype=torch.int32
                )
            )

    class _CpuSeedManager:
        def __init__(self, **_kw):
            pass

    def _cpu_empty(*args, **kwargs):
        kwargs["device"] = "cpu"
        return orig_empty(*args, **kwargs)

    def _cpu_int_tensor(shape, device="cuda"):
        return orig_empty(shape, device="cpu", dtype=torch.int32)

    def _cpu_beam_create(
        *, cache_indirection_shape, max_num_sequences, max_beam_width, device="cuda"
    ):
        return orig_create(
            cache_indirection_shape=cache_indirection_shape,
            max_num_sequences=max_num_sequences,
            max_beam_width=max_beam_width,
            device="cpu",
        )

    monkeypatch.setattr(sampler_mod, "IS_FLASHINFER_AVAILABLE", True)
    monkeypatch.setattr(sampler_mod.torch, "empty", _cpu_empty)
    monkeypatch.setattr(sampler_mod, "int_tensor", _cpu_int_tensor)
    monkeypatch.setattr(BeamSearchStore, "create", staticmethod(_cpu_beam_create))
    monkeypatch.setattr(sampler_mod, "TopPDecayHandler", lambda n: SimpleNamespace())
    monkeypatch.setattr(
        sampler_mod, "SlotSamplingParams", lambda n, device="cuda": SimpleNamespace()
    )
    monkeypatch.setattr(sampler_mod, "FinishReasonsHandler", _CpuFinishHandler)
    monkeypatch.setattr(
        sampler_mod, "PenaltyHandler", lambda **kw: orig_penalty(**{**kw, "device": "cpu"})
    )
    monkeypatch.setattr(sampler_mod, "_SeedManager", _CpuSeedManager)
    monkeypatch.setattr(
        sampler_mod.TorchSampler,
        "_async_worker_init",
        lambda self, enable_async_worker: setattr(self, "_enable_async_worker", False),
    )

    for is_sampling_rank in (True, False):
        sampler = sampler_mod.TorchSampler(
            sampler_mod.TorchSampler.Args(
                max_seq_len=16,
                max_draft_len=0,
                max_num_sequences=2,
                max_beam_width=4,
                max_total_draft_tokens=0,
                disable_overlap_scheduler=True,
                is_sampling_rank=is_sampling_rank,
            )
        )
        assert sampler._is_sampling_rank is is_sampling_rank
        assert sampler.store.beam_search_store is not None
        if is_sampling_rank:
            assert sampler.store.beam_search_store.cba is not None
            assert sampler.store.beam_search_store.cba.cba_tokens.shape == (2, 4, 16)
        else:
            assert sampler.store.beam_search_store.cba is None


def test_resource_factory_rejects_live_slots_before_rebinding(monkeypatch):
    previous = SeqSlotManager(4)
    previous.prepare_resources(_batch(_fake_req(CUDA_GRAPH_DUMMY_REQUEST_ID)))
    previous.shutdown()
    resources = {ResourceManagerType.SEQ_SLOT_MANAGER: previous}

    monkeypatch.setattr(util_module, "set_low_latency_dispatch", lambda enabled: None)
    monkeypatch.setattr(util_module, "SimpleUnifiedScheduler", Mock())
    monkeypatch.setattr(util_module, "create_kv_cache_transceiver", Mock(return_value=None))
    engine = SimpleNamespace(
        mm_encoder_item_scheduling_enabled=False,
        model=SimpleNamespace(
            model_config=SimpleNamespace(
                pretrained_config=SimpleNamespace(model_type="llama"), is_encoder_decoder=False
            )
        ),
    )
    scheduler_config = SchedulerConfig(
        use_python_scheduler=True,
        enable_prefix_aware_scheduling=True,
        capacity_scheduler_policy=util_module.CapacitySchedulerPolicy.MAX_UTILIZATION,
        waiting_queue_policy=util_module.WaitingQueuePolicy.FCFS,
    )
    kwargs = dict(
        dist=SimpleNamespace(),
        resources=resources,
        mapping=Mapping(world_size=1, tp_size=1, pp_size=1),
        llm_args=SimpleNamespace(extra_resource_managers={}),
        ctx_chunk_config=None,
        model_engine=engine,
        max_batch_size=2,
        max_num_tokens=128,
        max_num_sequences=4,
        scheduler_config=scheduler_config,
    )
    bound = util_module.create_py_executor_resources(**kwargs)
    manager = bound.resource_manager.resource_managers[ResourceManagerType.SEQ_SLOT_MANAGER]
    assert manager.get_max_resource_count() == 4
    assert not manager.slot_manager.slot_mapping
    manager.prepare_resources(_batch(_fake_req(100)))
    extra_manager = object()
    kwargs["llm_args"].extra_resource_managers = {"test_extra": extra_manager}
    with pytest.raises(RuntimeError, match="Sequence slots must be released"):
        util_module.create_py_executor_resources(**kwargs)
    assert "test_extra" not in resources
    assert manager.slot_manager.get_slot(100) is not None


@pytest.mark.parametrize(
    "is_disagg, role, enable_adp, expected_probe, native_admission",
    [
        (True, "context", False, True, False),
        (True, "generation", False, False, True),
        (True, "context", True, False, False),
        (False, "context", False, False, True),
    ],
)
@pytest.mark.parametrize("threshold, limit", [(None, None), (0, 0), (24_576, 24)])
def test_v2_scheduler_wiring_context_chunk_cap_and_demotion_probe(
    monkeypatch, is_disagg, role, enable_adp, expected_probe, native_admission, threshold, limit
) -> None:
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from tensorrt_llm._torch.pyexecutor.runtime_hooks import RuntimeHooks
    from tensorrt_llm.llmapi.llm_args import CacheTransceiverConfig, ContextChunkCapConfig

    captured = {}

    class _FakeScheduler:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    kv_mgr = object.__new__(KVCacheManagerV2)
    kv_mgr.enable_block_reuse = False
    kv_mgr.enable_joint_kv_cache_reuse = False
    resources = {ResourceManagerType.KV_CACHE_MANAGER: kv_mgr}

    monkeypatch.setattr(util_module, "set_low_latency_dispatch", lambda enabled: None)
    monkeypatch.setattr(util_module, "KVCacheV2Scheduler", _FakeScheduler)
    monkeypatch.setattr(
        util_module,
        "create_kv_cache_transceiver",
        Mock(return_value=object() if is_disagg else None),
    )
    engine = SimpleNamespace(
        mm_encoder_item_scheduling_enabled=False,
        model=SimpleNamespace(
            model_config=SimpleNamespace(
                pretrained_config=SimpleNamespace(model_type="llama"), is_encoder_decoder=False
            )
        ),
    )
    if native_admission:
        engine.model.runtime_hooks = RuntimeHooks(native_generation_admission=True)
    cap = ContextChunkCapConfig(max_tokens_per_request=4096, min_waiting_requests=12)
    scheduler_config = SchedulerConfig(
        use_python_scheduler=True,
        enable_prefix_aware_scheduling=True,
        capacity_scheduler_policy=util_module.CapacitySchedulerPolicy.MAX_UTILIZATION,
        waiting_queue_policy=util_module.WaitingQueuePolicy.FCFS,
        context_chunk_cap=cap,
        context_demote_uncached_tokens=threshold,
        context_demote_max_iters=limit,
    )
    monkeypatch.setenv("TLLM_V2_CTX_DEMOTE_UNCACHED_TOKENS", "4096")
    monkeypatch.setenv("TLLM_V2_CTX_DEMOTE_MAX_ITERS", "3")
    mapping = Mapping(world_size=1, tp_size=1, pp_size=1, enable_attention_dp=enable_adp)
    llm_args = SimpleNamespace(
        extra_resource_managers={},
        env_overrides={"TRTLLM_DISAGG_ROLE": role},
        cache_transceiver_config=None,
    )
    util_module.create_py_executor_resources(
        dist=SimpleNamespace(),
        resources=resources,
        mapping=mapping,
        llm_args=llm_args,
        ctx_chunk_config=(None, 64),
        model_engine=engine,
        max_batch_size=2,
        max_num_tokens=128,
        max_num_sequences=4,
        scheduler_config=scheduler_config,
        cache_transceiver_config=CacheTransceiverConfig(backend="NIXL") if is_disagg else None,
    )
    assert captured["context_chunk_cap"] == cap
    assert captured["context_demote_uncached_tokens"] == threshold
    assert captured["context_demote_max_iters"] == limit
    assert captured["context_demotion_probe"] is expected_probe
    assert captured["native_generation_admission"] is native_admission


@pytest.mark.parametrize(
    "connector_config",
    [
        None,
        {"connector": "mooncake-store"},
        {"connector": "mooncake-store", "admission_query": {}},
        {"connector": "mooncake-store", "admission_query": {"max_uncharged_parks": 2}},
    ],
    ids=["no_connector", "unset", "booking_only", "parks"],
)
def test_v2_scheduler_wiring_admission_query(monkeypatch, connector_config):
    """kv_connector_config.admission_query reaches the V2 scheduler through the resource factory."""
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from tensorrt_llm.llmapi.llm_args import KvCacheConnectorAdmissionConfig, KvCacheConnectorConfig

    captured = {}

    class _FakeScheduler:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    kv_mgr = object.__new__(KVCacheManagerV2)
    kv_mgr.enable_block_reuse = False
    kv_mgr.enable_joint_kv_cache_reuse = False
    monkeypatch.setattr(util_module, "set_low_latency_dispatch", lambda enabled: None)
    monkeypatch.setattr(util_module, "KVCacheV2Scheduler", _FakeScheduler)
    monkeypatch.setattr(util_module, "create_kv_cache_transceiver", Mock(return_value=None))
    engine = SimpleNamespace(
        mm_encoder_item_scheduling_enabled=False,
        model=SimpleNamespace(
            model_config=SimpleNamespace(
                pretrained_config=SimpleNamespace(model_type="llama"), is_encoder_decoder=False
            )
        ),
    )
    llm_args = SimpleNamespace(
        extra_resource_managers={},
        env_overrides={},
        cache_transceiver_config=None,
        # The real config class, so a renamed field fails here.
        kv_connector_config=(
            None if connector_config is None else KvCacheConnectorConfig(**connector_config)
        ),
    )
    util_module.create_py_executor_resources(
        dist=SimpleNamespace(),
        resources={ResourceManagerType.KV_CACHE_MANAGER: kv_mgr},
        mapping=Mapping(world_size=1, tp_size=1, pp_size=1),
        llm_args=llm_args,
        ctx_chunk_config=(None, 64),
        model_engine=engine,
        max_batch_size=2,
        max_num_tokens=128,
        max_num_sequences=4,
        scheduler_config=SchedulerConfig(use_python_scheduler=True),
        cache_transceiver_config=None,
    )

    admission = None if connector_config is None else connector_config.get("admission_query")
    expected = None if admission is None else KvCacheConnectorAdmissionConfig(**admission)
    assert captured["connector_admission"] == expected
