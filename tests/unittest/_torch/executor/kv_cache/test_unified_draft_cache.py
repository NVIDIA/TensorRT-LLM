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
"""CPU tests of the unified standalone draft cache in KVCacheManagerV2.

A standalone drafter whose context KV the target manager owns: its history
contract, the draft storage cost, the KvCacheCreator gating and kwargs, and
the engine hooks that publish the draft history after sampling.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.ssm.kda_dsa_cache_manager import (
    KimiK3DSAHybridCacheManager,
)
from tensorrt_llm._torch.modules.kimi_kda.cache_manager import KimiK3HybridCacheManager
from tensorrt_llm._torch.pyexecutor._util import KvCacheCreator
from tensorrt_llm._torch.pyexecutor.engine.runners.common import get_speculative_model
from tensorrt_llm._torch.pyexecutor.kv_cache import kv_cache_manager_v2 as kvm2
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.kv_cache.standalone_draft_cache import (
    DraftHistoryUpdate,
    StandaloneDraftHistory,
)
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm._torch.pyexecutor.resource_manager import ResourceManagerType
from tensorrt_llm._torch.speculative.dflash import DFlashWorker
from tensorrt_llm._torch.speculative.interface import SpeculativeDecodingMode, SpecWorkerBase
from tensorrt_llm.bindings import DataType
from tensorrt_llm.bindings.internal.batch_manager import CacheType
from tensorrt_llm.llmapi.llm_args import DFlashDecodingConfig, KvCacheConfig
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.cpu_only

# K3 DSpark MLA drafter: five layers of one 576-wide latent per token.
MLA_LAYERS = 5
MLA_LATENT = 576


# --- History contract -------------------------------------------------------


@pytest.mark.parametrize("valid_length, position", [(0, 0), (0, 7), (5, 5), (5, 9)])
def test_draft_history_accepts_valid_ranges(valid_length, position):
    history = StandaloneDraftHistory(valid_length, position)
    assert (history.valid_length, history.position) == (valid_length, position)


@pytest.mark.parametrize("valid_length, position", [(-1, 0), (6, 5), (1.0, 2), (True, 2)])
def test_draft_history_rejects_invalid_ranges(valid_length, position):
    with pytest.raises(ValueError):
        StandaloneDraftHistory(valid_length, position)


def test_draft_history_update_requires_one_pair_per_request():
    with pytest.raises(ValueError, match="one length/position pair"):
        DraftHistoryUpdate.capture(_manager(), (1, 2), torch.zeros(2, 3, dtype=torch.long))


def test_draft_history_update_publishes_only_live_unreplaced_requests():
    manager = _manager()
    manager.kv_cache_map = {
        rid: SimpleNamespace(is_active=True, capacity=100) for rid in (1, 2, 3, 4)
    }
    values = torch.tensor([[3, 10], [4, 11], [5, 12], [6, 13]])
    update = DraftHistoryUpdate.capture(manager, (1, 2, 3, 4), values)
    # The readback is a copy: later device writes do not change it.
    values.zero_()
    del manager.kv_cache_map[2]  # released
    manager.kv_cache_map[3] = SimpleNamespace(is_active=True)  # replaced
    manager.kv_cache_map[4].is_active = False  # suspended
    update.publish()
    assert manager.draft_history == {1: StandaloneDraftHistory(3, 10)}


# --- Draft storage cost -----------------------------------------------------


def test_draft_layer_sizes():
    assert kvm2._get_draft_layer_sizes() == ()
    assert (
        kvm2._get_draft_layer_sizes(
            draft_num_layers=MLA_LAYERS,
            draft_num_kv_heads=1,
            draft_head_dim=MLA_LATENT,
            draft_dtype=DataType.FP8,
            draft_kv_factor=1,
            draft_scratch_tokens=8,  # other draft kwargs are ignored
        )
        == (MLA_LATENT,) * MLA_LAYERS
    )
    assert (
        kvm2._get_draft_layer_sizes(
            draft_num_layers=2,
            draft_num_kv_heads=4,
            draft_head_dim=128,
            draft_dtype=DataType.BF16,
            draft_kv_factor=2,
        )
        == (4 * 128 * 2 * 2,) * 2
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"draft_num_layers": -1},
        {"draft_num_layers": 1, "draft_num_kv_heads": 0, "draft_head_dim": 8},
        {
            "draft_num_layers": 1,
            "draft_num_kv_heads": 1,
            "draft_head_dim": 8,
            "draft_dtype": DataType.FLOAT,
        },
        {
            "draft_num_layers": 1,
            "draft_num_kv_heads": 1,
            "draft_head_dim": 8,
            "draft_kv_factor": 3,
        },
    ],
)
def test_draft_layer_sizes_reject_invalid_storage(kwargs):
    with pytest.raises(ValueError):
        kvm2._get_draft_layer_sizes(**kwargs)


@pytest.mark.parametrize("helix_cp_size", [1, 8])
def test_draft_cost_charges_history_scratch_and_helix_subpages(helix_cp_size):
    sizes = (MLA_LATENT,) * MLA_LAYERS
    context, generation, per_request = kvm2._estimate_draft_cache_size_components(
        sizes,
        32,
        generation_capacity_headroom=1,
        scratch_tokens=8,
        helix_cp_size=helix_cp_size,
    )
    # Full history: every rank-local ledger token costs helix_cp_size draft
    # tokens (the rank keeps one page per CP rank's block); scratch is per request.
    assert context == generation == sum(sizes) * helix_cp_size
    assert per_request == 8 * sum(sizes)


@pytest.mark.parametrize("window", [None, 127])
def test_static_cache_cost_adds_unified_draft_layers(monkeypatch, window):
    # The family adds DSA indexer K and standalone draft KV to the hybrid target cost.
    target_slope, index_slope = 4000, 68

    def target_cost(
        cls, model_config, mapping, *, max_batch_size, draft_scratch_tokens=0, **kwargs
    ):
        return target_slope, max_batch_size * draft_scratch_tokens * target_slope

    monkeypatch.setattr(
        KimiK3HybridCacheManager, "get_cache_size_per_token", classmethod(target_cost)
    )

    model_config = SimpleNamespace(
        pretrained_config=SimpleNamespace(
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            num_hidden_layers=4,
        ),
        quant_config=None,
        sparse_attention_config=None,
        dkv_config=None,
        extra_attrs={},
    )
    manager_cls = KimiK3DSAHybridCacheManager
    monkeypatch.setattr(
        f"{manager_cls.__module__}._get_indexer_k_cache_size_per_token",
        lambda *_: index_slope,
    )

    def cost(**draft_kwargs):
        return manager_cls.get_cache_size_per_token(
            model_config,
            Mapping(world_size=4, tp_size=4),
            tokens_per_block=32,
            max_batch_size=4,
            kv_cache_config=KvCacheConfig(enable_block_reuse=False),
            spec_config=DFlashDecodingConfig(max_draft_len=7),
            **draft_kwargs,
        )

    base_slope, base_fixed = cost()
    slope, fixed = cost(
        draft_window_size=window,
        draft_num_layers=MLA_LAYERS,
        draft_num_kv_heads=1,
        draft_head_dim=MLA_LATENT,
        draft_dtype=DataType.FP8,
        draft_kv_factor=1,
        draft_scratch_tokens=8,
    )
    draft_bytes = MLA_LAYERS * MLA_LATENT
    assert slope - base_slope == (draft_bytes if window is None else 0)
    # The scratch is reserved in every layer, target and draft, of each request.
    expected_fixed = 4 * 8 * (target_slope + index_slope + draft_bytes)
    if window is not None:
        # 127 history tokens, one next write, and 8 speculative rows can span six 32-row pages.
        expected_fixed += 4 * 6 * 32 * draft_bytes
    assert fixed - base_fixed == expected_fixed


@pytest.mark.parametrize(
    "window, scratch_reuse, message",
    [(None, False, "draft sliding window"), (64, True, "enable_swa_scratch_reuse")],
)
def test_unified_cache_requires_persistent_windowed_pages(window, scratch_reuse, message):
    with pytest.raises(ValueError, match=message):
        KVCacheManagerV2(
            KvCacheConfig(max_tokens=1024, enable_swa_scratch_reuse=scratch_reuse),
            CacheType.SELF,
            num_layers=1,
            num_kv_heads=1,
            head_dim=64,
            tokens_per_block=32,
            max_seq_len=256,
            max_batch_size=1,
            mapping=Mapping(),
            draft_num_layers=2,
            draft_num_kv_heads=1,
            draft_head_dim=64,
            draft_window_size=window,
        )


# --- Manager draft history --------------------------------------------------


def _manager(*, window=None, capacity=100, draft_layers=(61,)):
    manager = object.__new__(KVCacheManagerV2)
    manager._shared_draft_cache_enabled = True
    manager.kv_cache_map = {7: SimpleNamespace(is_active=True, capacity=capacity)}
    manager._draft_dummy_request_ids = set()
    manager.draft_history = {}
    manager.draft_window_size = window
    manager._standalone_draft_layer_ids = tuple(draft_layers)
    manager.get_draft_transfer_identity = lambda: {"num_layers": MLA_LAYERS, "dtype": "fp8"}
    manager.get_draft_block_table = lambda request_ids, histories: None
    return manager


def test_set_draft_history_checks_the_allocation():
    manager = _manager(window=16)
    manager.set_draft_history(7, 10, 40)
    assert manager.get_draft_history(7) == StandaloneDraftHistory(10, 40)
    with pytest.raises(ValueError, match="exceeds allocated capacity"):
        manager.set_draft_history(7, 10, 101)
    with pytest.raises(ValueError, match="retention window"):
        manager.set_draft_history(7, 17, 40)
    with pytest.raises(ValueError, match="no active cache"):
        manager.set_draft_history(8, 0, 0)
    manager.kv_cache_map[7].is_active = False
    with pytest.raises(ValueError, match="no active cache"):
        manager.set_draft_history(7, 0, 0)


@pytest.mark.parametrize("overflow", [False, True])
def test_context_page_release_preserves_history_across_delayed_readback(monkeypatch, overflow):
    page_size = 64
    position = 3 * page_size
    manager = _manager(window=page_size, capacity=4 * page_size)
    manager.kv_cache_map[7].num_blocks = 4
    manager.max_blocks_per_seq = 4
    manager.tokens_per_block = page_size
    manager._helix_cp_size = manager._draft_cp_size = 1
    worker = DFlashWorker(DFlashDecodingConfig(max_draft_len=3), Mapping())
    worker._ctx_kv_manager = manager
    worker._history_window = page_size
    worker._managed_request_ids = (7,)
    worker._managed_snapshot_slots = torch.tensor([0])
    worker._ctx_len = torch.tensor([page_size])
    worker._ctx_position_offset = torch.zeros_like(worker._ctx_len)
    worker._req_ctx_pos[7] = page_size
    worker._after_context_chunk(7, 0, page_size)
    older = worker.snapshot_managed_draft_history().issue()

    if overflow:
        lengths = {}
        assert worker._drop_overflowing_chunk(7, 0, position, lengths)
        worker._ctx_len[0] = lengths[0]
    else:
        worker._req_ctx_pos[7] = position
        worker._after_context_chunk(7, 0, position)
        worker._ctx_len[0] = position
    latest = worker.snapshot_managed_draft_history()

    # The context server releases prefix pages before it publishes the older readback.
    pages = [kvm2.BAD_PAGE_INDEX, kvm2.BAD_PAGE_INDEX, 5, 6]
    monkeypatch.setattr(manager, "get_batch_cache_indices", lambda *args, **kwargs: [pages])
    expected = StandaloneDraftHistory(0 if overflow else page_size, position)
    assert manager.get_draft_history(7) == expected
    assert manager.get_draft_block_indices([7]) == [pages]
    older.publish()
    assert manager.get_draft_history(7) == expected
    assert manager.get_draft_block_indices([7]) == [pages]
    latest.publish()
    assert manager.get_draft_history(7) == expected


def test_draft_history_export_restore_round_trip():
    sender = _manager()
    assert _manager(draft_layers=()).export_draft_history(7) is None
    with pytest.raises(ValueError, match="no valid history to transfer"):
        sender.export_draft_history(7)
    sender.set_draft_history(7, 12, 30)
    metadata = sender.export_draft_history(7)

    receiver = _manager()
    receiver.restore_draft_history(7, metadata)
    assert receiver.get_draft_history(7) == StandaloneDraftHistory(12, 30)


def test_draft_history_restore_rejects_another_layout():
    sender = _manager()
    sender.set_draft_history(7, 12, 30)
    metadata = sender.export_draft_history(7)
    receiver = _manager()
    receiver.get_draft_transfer_identity = lambda: {"num_layers": MLA_LAYERS, "dtype": "bf16"}
    with pytest.raises(ValueError, match="layout does not match"):
        receiver.restore_draft_history(7, metadata)
    with pytest.raises(ValueError, match="layout does not match"):
        _manager(draft_layers=()).restore_draft_history(7, metadata)
    assert receiver.get_draft_history(7) is None


@pytest.mark.parametrize("draft_cp_size, expansion, draft_cp_rank", [(8, 1, 3), (1, 8, 0)])
def test_draft_pages_under_helix(draft_cp_size, expansion, draft_cp_rank):
    manager = object.__new__(KVCacheManagerV2)
    manager._shared_draft_cache_enabled = True
    manager.mapping = SimpleNamespace(tp_rank=1)
    manager._helix_cp_size = 8
    manager._helix_cp_rank = 3
    manager._draft_cp_size = draft_cp_size
    assert manager._draft_page_expansion == expansion
    assert manager.draft_cp_rank == draft_cp_rank


# --- Cache ownership and storage geometry ------------------------------------


def _deployment(
    *, disagg=False, dtype=None, context_kv_only=False, is_dflash=True, helix=False, draft=None
):
    return dict(
        model_engine=SimpleNamespace(model=SimpleNamespace(draft_model=draft)),
        mapping=SimpleNamespace(has_cp_helix=lambda: helix, helix_repurposed_cp_size=1),
        kv_cache_config=SimpleNamespace(),
        draft_config=SimpleNamespace(
            pretrained_config=SimpleNamespace(dflash_config={"attention_mode": "mla"}),
            mapping=Mapping(),
        ),
        spec_config=SimpleNamespace(
            spec_dec_mode=SpeculativeDecodingMode.DFLASH
            if is_dflash
            else SpeculativeDecodingMode.NONE,
            _use_shared_kv_cache=False,
            context_kv_only=context_kv_only,
            context_kv_dtype=dtype,
            max_draft_len=7,
            attention_backend="TRTLLM",
        ),
        is_disagg=disagg,
    )


@pytest.mark.parametrize(
    "disagg, helix, always_paged, managed",
    [
        (False, False, False, False),
        (False, False, True, True),
        (False, True, False, True),
        (True, False, False, True),
        (True, True, False, True),
    ],
)
@pytest.mark.parametrize("dtype", [None, "auto", "fp8"])
def test_k31_draft_cache_ownership(disagg, helix, always_paged, managed, dtype):
    draft = _mla_drafter(context_kv_fp8=dtype == "fp8")
    draft.unified_draft_cache_when_aggregated = always_paged
    deployment = _deployment(disagg=disagg, helix=helix, dtype=dtype, draft=draft)
    storage = KimiK3DSAHybridCacheManager.unified_draft_cache_kwargs(**deployment)
    if managed:
        assert storage["draft_num_layers"] == MLA_LAYERS
        assert storage["draft_dtype"] == (DataType.FP8 if dtype == "fp8" else DataType.BF16)
    else:
        assert storage == {}


@pytest.mark.parametrize("context_kv_only", [False, True], ids=["generation", "context"])
def test_disaggregated_workers_agree_on_storage(context_kv_only):
    draft = _mla_drafter()
    deployment = _deployment(disagg=True, dtype="fp8", context_kv_only=context_kv_only, draft=draft)
    storage = KimiK3DSAHybridCacheManager.unified_draft_cache_kwargs(**deployment)
    assert storage["draft_num_layers"] == MLA_LAYERS
    assert storage["draft_dtype"] == DataType.FP8


def test_k31_disaggregated_worker_requires_a_loaded_drafter():
    with pytest.raises(ValueError, match="draft_model"):
        KimiK3DSAHybridCacheManager.unified_draft_cache_kwargs(**_deployment(disagg=True))


def test_disaggregated_target_builds_one_kv_cache(monkeypatch):
    """The target owns the drafter's FP8 MLA history in the factory's estimate and allocation."""
    from tensorrt_llm._torch.pyexecutor import _util

    monkeypatch.delenv("TRTLLM_DISAGG_SHARED_DRAFT_KV", raising=False)
    deployment = _deployment(disagg=True, draft=_mla_drafter())
    creator = object.__new__(KvCacheCreator)
    target_config = SimpleNamespace(
        is_generation=True,
        pretrained_config=SimpleNamespace(),
        dkv_config=None,
    )
    manager_cls = KimiK3DSAHybridCacheManager
    creator._kv_cache_manager_cls = manager_cls
    creator._kv_cache_config = KvCacheConfig(max_attention_window=[128])
    creator._speculative_config = DFlashDecodingConfig(max_draft_len=7, attention_backend="VANILLA")
    creator._tokens_per_block = 64
    creator._max_batch_size = 2
    creator._max_num_tokens = 128
    creator._max_beam_width = 1
    creator._kv_connector_manager = creator._execution_stream = None
    creator._sparse_attention_config = None
    creator._disable_overlap_scheduler = True
    creator._llm_args = SimpleNamespace(kv_cache_config=creator._kv_cache_config)
    creator._draft_config = deployment["draft_config"]
    creator._mapping = Mapping(world_size=4, tp_size=4, rank=0)
    creator._model_engine = deployment["model_engine"]
    creator._model_engine.model.model_config = target_config
    creator._model_engine.model.modules = lambda: ()
    creator._is_disagg = True
    creator._skip_est = False
    creator._max_seq_len = 128
    creator._remote_donor = None
    creator._fp8_ctx_mla_kv_len_cap = None
    monkeypatch.setattr(creator, "_is_encoder_decoder", lambda: False)
    monkeypatch.setattr(
        creator, "_warn_if_admitted_concurrency_outruns_graph_capture", lambda: None
    )
    monkeypatch.setattr(creator, "_create_kv_cache_compression_manager", lambda _: None)
    monkeypatch.setattr(creator, "_get_model_kv_cache_manager_cls", lambda *_: manager_cls)
    monkeypatch.setattr(creator, "_enable_kv_cache_stats", lambda: False)
    target = MagicMock(spec=manager_cls)
    target.max_seq_len = creator._max_seq_len
    allocate = Mock(return_value=target)
    estimate = Mock(return_value=(100, 0))
    monkeypatch.setattr(_util, "_create_kv_cache_manager", allocate)
    monkeypatch.setattr(manager_cls, "get_cache_size_per_token", estimate)
    monkeypatch.setattr(
        "tensorrt_llm._torch.pyexecutor._util._register_kv_cache_monitor_providers", lambda *_: None
    )

    creator._per_manager_cache_cost(manager_cls, target_config)
    resources = {}
    creator.build_managers(resources)
    for call in (estimate, allocate):
        assert call.call_count == 1
        args = call.call_args.kwargs
        assert args.get("layer_specs") is None
        assert {k: v for k, v in args.items() if k.startswith("draft_")} == {
            "draft_num_layers": MLA_LAYERS,
            "draft_num_kv_heads": 1,
            "draft_total_num_kv_heads": 1,
            "draft_head_dim": MLA_LATENT,
            "draft_kv_factor": 1,
            "draft_scratch_tokens": 8,
            "draft_dtype": DataType.FP8,
            "draft_cp_size": 1,
        }
    assert allocate.call_args.kwargs["kv_cache_manager_cls"] is manager_cls
    assert resources[ResourceManagerType.KV_CACHE_MANAGER] is target
    assert resources[ResourceManagerType.DRAFT_KV_CACHE_MANAGER] is None


@pytest.mark.parametrize("disagg", [False, True])
def test_family_policy_applies_only_to_dflash(disagg):
    deployment = _deployment(disagg=disagg, is_dflash=False, draft=_mla_drafter())
    assert KimiK3DSAHybridCacheManager.unified_draft_cache_kwargs(**deployment) == {}


def _mla_drafter(*, helix_mapping=None, context_kv_fp8=True):
    return SimpleNamespace(
        supports_unified_draft_cache=True,
        _helix_mapping=helix_mapping,
        _kv_factor=1,
        _num_attn_layers=MLA_LAYERS,
        _head_dim=MLA_LATENT,
        dflash_attention_backend="TRTLLM",
        config=SimpleNamespace(max_position_embeddings=262144),
        fc=SimpleNamespace(weight=torch.empty(0, dtype=torch.bfloat16)),
        context_kv_fp8=context_kv_fp8,
    )


@pytest.mark.parametrize(
    "helix_mapping, draft_cp_size",
    [(None, 1), (SimpleNamespace(has_cp_helix=lambda: True, cp_size=8), 8)],
    ids=["no_helix", "helix8"],
)
@pytest.mark.parametrize(
    "context_kv_fp8, dtype", [(True, DataType.FP8), (False, DataType.BF16)], ids=["fp8", "bf16"]
)
def test_unified_draft_cache_kwargs_of_an_mla_drafter(
    helix_mapping, draft_cp_size, context_kv_fp8, dtype
):
    deployment = _deployment(
        disagg=True,
        draft=_mla_drafter(helix_mapping=helix_mapping, context_kv_fp8=context_kv_fp8),
    )
    kwargs = KimiK3DSAHybridCacheManager.unified_draft_cache_kwargs(**deployment)
    assert kwargs == dict(
        draft_num_layers=MLA_LAYERS,
        draft_kv_factor=1,
        draft_cp_size=draft_cp_size,
        draft_num_kv_heads=1,
        draft_head_dim=MLA_LATENT,
        draft_dtype=dtype,
        draft_total_num_kv_heads=1,
        draft_scratch_tokens=8,  # max_draft_len + 1
    )
    # The manager and its static estimator take the same kwargs.
    latent_bytes = MLA_LATENT if context_kv_fp8 else 2 * MLA_LATENT
    assert kvm2._get_draft_layer_sizes(**kwargs) == (latent_bytes,) * MLA_LAYERS


def test_context_server_spec_reserve_needs_context_kv_only():
    creator = object.__new__(KvCacheCreator)
    creator._model_engine = _deployment()["model_engine"]
    assert creator._get_context_kv_only_drafter_reserve(0.9) == 0


# --- Engine hooks -----------------------------------------------------------


def test_spec_worker_hooks_default_to_nothing():
    # SpecWorkerBase is abstract; call the defaults unbound.
    assert SpecWorkerBase.prepare_managed_draft_cache(None, None, None, None, None) is None
    assert SpecWorkerBase.snapshot_managed_draft_history(None) is None


@pytest.mark.parametrize("wrapper_attr", [None, "language_model", "llm"])
def test_runner_finds_the_speculative_worker(wrapper_attr):
    spec_model = SimpleNamespace(spec_worker=object(), draft_model=object())
    model = spec_model if wrapper_attr is None else SimpleNamespace(**{wrapper_attr: spec_model})
    assert get_speculative_model(model) is spec_model


def test_runner_without_speculative_worker():
    model = SimpleNamespace(spec_worker=None)
    assert get_speculative_model(model).spec_worker is None


def test_executor_publishes_draft_history_after_updating_requests():
    events = []
    executor = object.__new__(PyExecutor)
    executor.sampler = SimpleNamespace(
        update_requests=lambda state, resource_manager: events.append("update_requests")
    )
    update = SimpleNamespace(publish=lambda: events.append("publish"))
    state = SimpleNamespace(requests=[], nonfinite_requests=[], draft_history_update=update)
    executor._update_requests(state)
    assert events == ["update_requests", "publish"]
    assert state.draft_history_update is None


@pytest.mark.parametrize("has_cp_helix", [False, True])
@pytest.mark.parametrize("window", [2048, None])
def test_disagg_gen_init_sets_draft_history_for_long_prompts(monkeypatch, has_cp_helix, window):
    page_size = 64
    prompt_len = 8192
    num_blocks = prompt_len // page_size
    cache = SimpleNamespace(is_active=True, capacity=0, num_blocks=0, history_length=0)

    def _resize(cap, hist_len):
        cache.capacity = cap
        cache.history_length = hist_len
        width = page_size * (4 if has_cp_helix else 1)
        cache.num_blocks = (cap + width - 1) // width
        return True

    cache.resize = _resize

    manager = _manager(window=window, capacity=0)
    manager.kv_cache_map = {7: cache}
    manager.enable_block_reuse = False
    manager._has_cp_helix = has_cp_helix
    manager.num_extra_kv_tokens = 0
    manager.tokens_per_block = page_size
    manager.max_blocks_per_seq = num_blocks // (4 if has_cp_helix else 1) + 2
    manager._helix_cp_size = 4 if has_cp_helix else 1
    manager._draft_cp_size = 1
    manager._stream = None
    manager._disagg_receive_ready = {}
    manager._fill_fresh_kv_pages = lambda req_id: None
    manager._log_window_crossing = lambda *args, **kwargs: None

    def _prep_ctx(req):
        # Mirrors prepare_context_cache calling _init_draft_history_after_resume
        # before resize when num_committed_tokens == 0.
        manager.draft_history[req.py_request_id] = StandaloneDraftHistory(0, 0)
        return 0

    manager.prepare_context_cache = _prep_ctx

    class _FakeEvent:
        def record(self, stream):
            self.stream = stream

    monkeypatch.setattr(kvm2.torch.cuda, "Event", _FakeEvent)
    monkeypatch.setattr(kvm2, "get_draft_token_length", lambda req: 0)

    req = SimpleNamespace(
        py_request_id=7,
        prompt_len=prompt_len // 4 if has_cp_helix else prompt_len,
        total_input_len_cp=prompt_len,
        is_first_context_chunk=True,
    )
    assert manager._prepare_disagg_gen_init_cache(req) is True

    expected_valid = prompt_len if window is None else min(prompt_len, window)
    assert manager.get_draft_history(7) == StandaloneDraftHistory(expected_valid, prompt_len)

    # Evicted draft pages before (prompt_len - window) are BAD_PAGE_INDEX;
    # get_draft_block_indices must validate only from history_start onward.
    evicted = 0 if window is None else (prompt_len - window) // page_size
    pages = [kvm2.BAD_PAGE_INDEX] * evicted + list(range(100, 100 + num_blocks - evicted))
    monkeypatch.setattr(manager, "get_batch_cache_indices", lambda *args, **kwargs: [pages])
    if has_cp_helix:
        manager.layer_offsets = {61: 0}

        def convert(indices, mode):
            assert mode == kvm2.PageIndexMode.SHARED
            return pages

        manager.impl = SimpleNamespace(get_page_index_converter=lambda *args: convert)
        monkeypatch.setattr(
            manager, "get_batch_cache_indices", lambda *a, **kw: [[0] * cache.num_blocks]
        )
    assert manager.get_draft_block_indices([7]) == [pages]
    table = KVCacheManagerV2.get_draft_block_table(manager, [7])
    assert table.shape[1] == manager.max_blocks_per_seq * (4 if has_cp_helix else 1)
    pages[-1] = kvm2.BAD_PAGE_INDEX
    with pytest.raises(ValueError, match="missing pages"):
        manager.get_draft_block_indices([7])


@pytest.mark.parametrize("length", [0, 5, 16])
def test_windowed_restore_readback_keeps_valid_history(length):
    manager = _manager(window=16)
    manager.set_draft_history(7, length, 40)
    worker = DFlashWorker(DFlashDecodingConfig(max_draft_len=3), Mapping())
    worker._ctx_kv_manager = manager
    worker._history_window = 16
    worker._max_ctx = 100
    worker._dummy_slot = 1
    worker._graph_dummy_id_floor = 1000
    worker._req_to_slot = {7: 0}
    worker._ctx_len_host = [0, 0]
    worker._ctx_len = torch.zeros(2, dtype=torch.long)
    worker._ctx_position_offset = torch.zeros(2, dtype=torch.long)
    worker._managed_snapshot_slots = torch.zeros(2, dtype=torch.long)
    worker._assign_slot = lambda *args: 0
    worker._rebuild_batch_to_slot = lambda *args: None
    worker._write_ctx_len = lambda updates: worker._ctx_len.copy_(
        torch.tensor([updates.get(0, 0), 0])
    )
    worker._prepare_managed_history([7])
    worker.snapshot_managed_draft_history().issue().publish()
    assert manager.get_draft_history(7) == StandaloneDraftHistory(length, 40)


def test_restore_rejects_a_missing_required_page(monkeypatch):
    manager = _manager(window=16)
    del manager.get_draft_block_table
    manager.tokens_per_block = 8
    manager.max_blocks_per_seq = 6
    manager._helix_cp_size = manager._draft_cp_size = 1
    manager.kv_cache_map[7].num_blocks = 6
    manager._standalone_draft_layer_ids = (61,)
    pages = [kvm2.BAD_PAGE_INDEX] * 4 + [5, 6]
    monkeypatch.setattr(manager, "get_batch_cache_indices", lambda *a, **kw: [pages])
    metadata = {"valid_length": 16, "position": 40, "layout": manager.get_draft_transfer_identity()}
    with pytest.raises(ValueError, match="missing pages"):
        manager.restore_draft_history(7, metadata)
    assert manager.get_draft_history(7) is None


@pytest.mark.parametrize("dummy", [False, True])
def test_draft_table_keeps_real_positions_and_compacts_warmup(monkeypatch, dummy):
    manager = _manager(window=8)
    del manager.get_draft_block_table
    manager.tokens_per_block = 8
    manager.max_blocks_per_seq = 4
    manager._helix_cp_size = manager._draft_cp_size = 1
    manager.kv_cache_map[7].num_blocks = 4
    manager.set_draft_history(7, 8, 24)
    if dummy:
        manager._draft_dummy_request_ids.add(7)
    monkeypatch.setattr(
        manager,
        "get_batch_cache_indices",
        lambda *a, **kw: [[kvm2.BAD_PAGE_INDEX, kvm2.BAD_PAGE_INDEX, 5, 6]],
    )
    table = manager.get_draft_block_table([7])
    assert table[0].tolist() == (
        [5, 6, 0, 0] if dummy else [kvm2.BAD_PAGE_INDEX, kvm2.BAD_PAGE_INDEX, 5, 6]
    )


@pytest.mark.parametrize("draft_cp", [1, 4])
def test_draft_quota_uses_the_combined_helix_token_cap(draft_cp):
    manager = _manager(window=16)
    manager._draft_layer_sizes = (8,)
    manager._standalone_draft_reserve = 8
    manager._helix_cp_size, manager._draft_cp_size = 4, draft_cp
    manager._has_cp_helix = True
    manager.tokens_per_block = 32
    manager._ledger_tokens_per_block = 128
    manager.max_num_tokens = 128
    manager._generation_kv_capacity_headroom = 8
    manager._get_generation_request_capacity = lambda: 2
    manager._get_runtime_cache_size_layer_components = lambda: ([], [])
    manager.enable_swa_scratch_reuse = False
    manager.layer_specs = None
    manager._get_runtime_cache_size_scratch_group_keys = lambda: None
    for capacity in (256, 1024):
        assert manager._get_draft_quota_from_max_tokens(
            capacity
        ) == manager._get_quota_from_max_tokens(capacity)
