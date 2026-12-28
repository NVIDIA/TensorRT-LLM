# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""Tests for KV cache budget splitting between target and draft managers."""

import math
from collections.abc import Callable
from functools import partialmethod
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
from test_common.host_cache_manager import make_host_cache_manager
from test_common.interface_checks import mock_target
from transformers import PretrainedConfig

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.pyexecutor import numa_pinned
from tensorrt_llm._torch.pyexecutor._util import (
    _STANDALONE_DRAFT_TOKENS_PER_BLOCK,
    CacheCost,
    KvCacheCreator,
    torch_mem_safety_margin,
)
from tensorrt_llm._torch.pyexecutor.config_utils import uses_vswa_kv_cache_layout
from tensorrt_llm._torch.pyexecutor.kv_cache import remote_donor
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheManager
from tensorrt_llm._torch.speculative.interface import SpeculativeDecodingMode
from tensorrt_llm.bindings.internal.batch_manager import CacheType
from tensorrt_llm.llmapi.llm_args import (
    DFlashDecodingConfig,
    DSparkDecodingConfig,
    Eagle3DecodingConfig,
    KvCacheConfig,
    MTPDecodingConfig,
    RemoteCacheConfig,
)
from tensorrt_llm.mapping import CpType, Mapping

pytestmark = pytest.mark.cpu_only


GB = 1 << 30

# Budgets that back an offload tier reserved in full at manager construction.
OFFLOAD_TIER_BUDGET_ATTRS = ("host_cache_size", "disk_cache_size")


def _record_token_cost(side_effect: Callable[..., object]):
    return mock_target(
        "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2:KVCacheManagerV2.get_cache_size_per_token"
    )(
        patch.object(
            KVCacheManagerV2, "get_cache_size_per_token", autospec=True, side_effect=side_effect
        )
    )


def _record_request_cost(side_effect: Callable[..., object]):
    return mock_target(
        "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2:KVCacheManagerV2.get_cache_bytes_per_request"
    )(
        patch.object(
            KVCacheManagerV2, "get_cache_bytes_per_request", autospec=True, side_effect=side_effect
        )
    )


def _budget_creator(
    kv_cache_config: KvCacheConfig,
    *,
    mapping: Mapping,
    max_num_tokens: int,
    max_seq_len: int,
    max_batch_size: int = 1,
    manager_cls: type = KVCacheManagerV2,
    target_model_config: object = None,
    draft_config: object = None,
    speculative_config: object = None,
    is_disagg: bool = False,
) -> KvCacheCreator:
    """Initialize the creator with the cache manager selected by the test."""
    with patch.object(KvCacheCreator, "_get_model_kv_cache_manager_cls", return_value=manager_cls):
        return KvCacheCreator(
            model_engine=SimpleNamespace(
                model=SimpleNamespace(model_config=target_model_config),
                cuda_graph_batch_sizes=[],
                cuda_graph_padding_enabled=False,
            ),
            mapping=mapping,
            net_max_seq_len=max_seq_len,
            kv_connector_manager=None,
            max_num_tokens=max_num_tokens,
            max_beam_width=1,
            tokens_per_block=64,
            max_seq_len=max_seq_len,
            max_batch_size=max_batch_size,
            kv_cache_config=kv_cache_config,
            llm_args=SimpleNamespace(
                cache_transceiver_config=None,
                disable_overlap_scheduler=False,
                enable_locality_domains=False,
                kv_cache_compression_config=None,
                sleep_config=None,
            ),
            speculative_config=speculative_config,
            sparse_attention_config=None,
            profiling_stage_data=None,
            is_disagg=is_disagg,
            draft_config=draft_config,
        )


def _make_creator(
    max_gpu_total_bytes: int,
    host_cache_size=None,
    disk_cache_size: int | None = None,
    disk_cache_path: str | None = None,
    total_kv_per_token: int = 100,
    target_kv_per_token: int = 80,
    total_kv_intercept: int = 0,
    target_kv_intercept: int = 0,
) -> KvCacheCreator:
    """Minimal KvCacheCreator for budget-split helpers.

    ``*_intercept`` model the affine fixed cost (e.g. mamba SSM state) that a
    manager pays per batch regardless of token count. The draft mock receives
    the component-wise ``total - target`` values directly.
    """
    c = _budget_creator(
        KvCacheConfig(
            max_gpu_total_bytes=max_gpu_total_bytes,
            host_cache_size=host_cache_size,
            disk_cache_size=disk_cache_size,
            disk_cache_path=disk_cache_path,
        ),
        mapping=Mapping(),
        max_num_tokens=0,
        max_seq_len=1024,
        manager_cls=KVCacheManager,
    )
    c._model_engine = Mock(
        model=Mock(runtime_hooks=None), cuda_graph_batch_sizes=[], cuda_graph_padding_enabled=False
    )

    c._kv_cache_manager_cls = Mock()
    c._is_kv_cache_manager_v2 = False
    c._kv_cache_manager_cls.get_cache_size_per_token = Mock(
        return_value=(target_kv_per_token, target_kv_intercept)
    )

    c._get_kv_size_per_token = Mock(
        return_value=CacheCost(
            slope=total_kv_per_token,
            intercept=total_kv_intercept,
        )
    )
    c._should_create_separate_draft_kv_cache = Mock(return_value=True)
    c._get_draft_cache_cost = Mock(
        return_value=CacheCost(
            slope=total_kv_per_token - target_kv_per_token,
            intercept=total_kv_intercept - target_kv_intercept,
        )
    )
    return c


class TestSplitGpuBudgetForDraft:
    @pytest.mark.parametrize(
        "long_window, max_batch_size", [(32768, 2048), (32768, 1), (131072, 1)]
    )
    def test_native_full_target_cost_preserves_draft_capacity(
        self, long_window, max_batch_size
    ) -> None:
        """Bounded full layers must not reserve saturated windows or starve the draft."""
        max_seq_len = 131072
        target_layer_bytes = 1024
        draft_layer_bytes = 512
        # Include 25% slack above the full history plus native SWA window cost.
        single_request_bytes = (
            12 * (max_seq_len + 128) * target_layer_bytes + max_seq_len * draft_layer_bytes
        )
        total_budget = single_request_bytes * 5 // 4 if max_batch_size == 1 else 10 * GB
        c = _make_creator(max_gpu_total_bytes=total_budget)
        del c._get_draft_cache_cost
        c._kv_cache_config.enable_block_reuse = False
        c._kv_cache_config.max_attention_window = [128, long_window]
        c._kv_cache_manager_cls = KVCacheManagerV2
        c._is_kv_cache_manager_v2 = True
        c._max_seq_len = max_seq_len
        c._max_batch_size = max_batch_size
        c._max_num_tokens = 8192
        c._mapping = Mapping(world_size=2, tp_size=2)
        c._speculative_config = SimpleNamespace(
            spec_dec_mode=SpeculativeDecodingMode.EAGLE3_ONE_MODEL,
            max_draft_len=3,
            max_total_draft_tokens=3,
            tokens_per_gen_step=4,
            use_dynamic_tree=False,
            _use_shared_kv_cache=False,
        )
        target_model_config = SimpleNamespace(
            is_encoder_decoder=False,
            quant_config=None,
            pretrained_config=SimpleNamespace(
                num_hidden_layers=24,
                hidden_size=2880,
                num_attention_heads=64,
                num_key_value_heads=8,
                head_dim=64,
                layer_types=["sliding_attention", "full_attention"] * 12,
            ),
            get_num_attention_layers=lambda: 24,
        )
        draft_model_config = SimpleNamespace(
            quant_config=None,
            sparse_attention_config=None,
            pretrained_config=SimpleNamespace(
                num_hidden_layers=1,
                hidden_size=2880,
                num_attention_heads=64,
                num_key_value_heads=4,
                head_dim=64,
            ),
        )
        c._model_engine.model.model_config = target_model_config
        c._get_effective_draft_config = Mock(return_value=draft_model_config)
        c._get_num_draft_layers = Mock(return_value=1)

        target, draft = c._split_kv_cache_budget_for_draft("max_gpu_total_bytes")
        assert draft is not None
        assert target.max_gpu_total_bytes > 0
        assert draft.max_gpu_total_bytes > 0
        if max_batch_size == 1:
            # A necessary capacity bound, not just an assertion of the split formula.
            # Counting native SWA in the slope instead would fail this bound.
            assert draft.max_gpu_total_bytes >= max_seq_len * draft_layer_bytes
            assert target.max_gpu_total_bytes >= 12 * (max_seq_len + 128) * target_layer_bytes
        assert target.max_gpu_total_bytes + draft.max_gpu_total_bytes == total_budget
        assert c._kv_cache_config.max_gpu_total_bytes == total_budget
        assert c._kv_cache_config.max_attention_window == [128, long_window]

    @pytest.mark.parametrize(
        "mode",
        [
            SpeculativeDecodingMode.DRAFT_TARGET_ONE_MODEL,
            SpeculativeDecodingMode.MTP_EAGLE_ONE_MODEL,
        ],
        ids=["external_draft_target", "eagle3_mtp"],
    )
    def test_one_model_draft_cost_uses_derived_kv_config(
        self,
        mocker,
        mode,
    ) -> None:
        class DraftModelConfig:
            mapping: Mock
            quant_config = None
            sparse_attention_config = None
            pretrained_config = SimpleNamespace(
                num_hidden_layers=1,
                hidden_size=32,
                num_attention_heads=4,
                num_key_value_heads=2,
                sliding_window=512,
                layer_types=["sliding_attention"],
            )

            def get_num_attention_layers(self):
                return 1

        target_kv_config = KvCacheConfig(
            enable_block_reuse=False,
            max_attention_window=[16384],
        )

        target_model_config = SimpleNamespace(is_encoder_decoder=False)
        draft_model_config = DraftModelConfig()
        draft_kv_configs = []

        original_get_cache_size_per_token = KVCacheManagerV2.get_cache_size_per_token

        def get_cache_size_per_token(model_config, *args, **kwargs):
            if model_config is target_model_config:
                return 10
            draft_kv_configs.append(kwargs["kv_cache_config"])
            return original_get_cache_size_per_token(model_config, *args, **kwargs)

        mapping = Mapping()
        draft_model_config.mapping = mapping
        creator = _budget_creator(
            target_kv_config,
            mapping=mapping,
            max_num_tokens=128,
            max_seq_len=16384,
            manager_cls=KVCacheManagerV2,
            target_model_config=target_model_config,
            draft_config=draft_model_config,
            speculative_config=SimpleNamespace(
                spec_dec_mode=mode,
                max_draft_len=1,
                max_total_draft_tokens=0,
                tokens_per_gen_step=1,
                use_dynamic_tree=False,
                _use_shared_kv_cache=False,
            ),
        )
        creator._should_create_separate_draft_kv_cache = Mock(return_value=True)
        creator._get_effective_draft_config = Mock(return_value=draft_model_config)
        creator._get_num_draft_layers = Mock(return_value=1)
        get_manager_cls = mocker.patch(
            "tensorrt_llm._torch.pyexecutor._util.get_kv_cache_manager_cls",
            return_value=KVCacheManagerV2,
        )

        # The draft layer stores 64 bytes/token in a fixed 512-token window.
        # Generation retains one additional 64-token boundary block and the
        # 128-token context budget consumes two more blocks.
        # Leaking the target's 16K window would instead count it as 64 bytes/token.
        with _record_token_cost(get_cache_size_per_token):
            cost = creator._get_kv_size_per_token()
        usable_slots = 11
        configured_slots = math.ceil(usable_slots / float(np.float32(0.95)))
        assert cost == CacheCost(slope=10, intercept=configured_slots * 64 * 64)
        assert len(draft_kv_configs) == 1
        draft_kv_config = draft_kv_configs[0]
        assert draft_kv_config.max_attention_window == [512]
        assert target_kv_config.max_attention_window == [16384]
        assert get_manager_cls.call_args.args[1] is draft_kv_config

    def test_target_cost_uses_derived_layer_type_windows(self, mocker) -> None:
        """A target with a mixed sliding/full `layer_types` schedule on
        KVCacheManagerV2 is costed from the same derived per-layer windows
        `_create_kv_cache_manager` builds it with: its three sliding layers
        become a fixed per-request cost and only the full layer is charged per
        token, so the split matches the manager's pools. Without the derivation
        the target counted four full layers per token and no fixed cost."""

        class TargetModelConfig:
            quant_config = None
            is_encoder_decoder = False
            pretrained_config = SimpleNamespace(
                num_hidden_layers=4,
                hidden_size=1024,
                num_attention_heads=8,
                num_key_value_heads=8,
                sliding_window=512,
                layer_types=[
                    "sliding_attention",
                    "sliding_attention",
                    "full_attention",
                    "sliding_attention",
                ],
            )

            def get_num_attention_layers(self) -> int:
                return 4

        class DraftModelConfig:
            """A one-layer full-attention draft head without window metadata."""

            mapping: Mock

            quant_config = None
            sparse_attention_config = None
            pretrained_config = SimpleNamespace(
                num_hidden_layers=1,
                hidden_size=1024,
                num_attention_heads=8,
                num_key_value_heads=8,
            )

            def get_num_attention_layers(self) -> int:
                return 1

        target_model_config = TargetModelConfig()
        draft_model_config = DraftModelConfig()
        # Block reuse off: with it on, the estimator also extends every sliding
        # window by the one-model draft's prompt lookahead, a separate charge
        # covered in test_kv_cache_estimation.py; this test is about the windows.
        target_kv_config = KvCacheConfig(enable_block_reuse=False)
        mode = Mock()
        mode.is_external_drafter.return_value = False
        # A Mock's truthy return would send get_num_extra_kv_tokens down the
        # one-engine arm; this test's config is a drafter outside the engine.
        mode.use_one_engine.return_value = False
        # A truthy DFlash or DSpark check would route costing through the shared
        # target and drafter cache path.
        mode.is_dflash.return_value = False
        mode.is_dspark.return_value = False
        costed_windows: list[tuple[object, list[int] | None]] = []

        original_get_cache_size_per_token = KVCacheManagerV2.get_cache_size_per_token

        def get_cache_size_per_token(
            model_config: object, *args: object, **kwargs: object
        ) -> tuple[int, int]:
            costed_windows.append((model_config, kwargs["kv_cache_config"].max_attention_window))
            return original_get_cache_size_per_token(model_config, *args, **kwargs)

        max_batch_size = 2
        mapping = Mapping()
        draft_model_config.mapping = mapping
        # Keep generation headroom at one token to isolate the window math.
        creator = _budget_creator(
            target_kv_config,
            mapping=mapping,
            max_num_tokens=128,
            max_seq_len=16384,
            max_batch_size=max_batch_size,
            manager_cls=KVCacheManagerV2,
            target_model_config=target_model_config,
            draft_config=draft_model_config,
            speculative_config=SimpleNamespace(
                spec_dec_mode=mode,
                max_total_draft_tokens=0,
                max_draft_len=0,
                tokens_per_gen_step=1,
            ),
        )
        creator._should_create_separate_draft_kv_cache = Mock(return_value=True)
        creator._get_effective_draft_config = Mock(return_value=draft_model_config)
        creator._get_num_draft_layers = Mock(return_value=1)

        # Both target and draft estimates must pass through the recording manager.
        mocker.patch(
            "tensorrt_llm._torch.pyexecutor._util.get_kv_cache_manager_cls",
            autospec=True,
            return_value=KVCacheManagerV2,
        )

        with _record_token_cost(get_cache_size_per_token):
            target_kv, draft_kv = creator._get_target_and_draft_cache_costs()

        # K and V, 8 heads x 128 dims, bf16.
        layer_bytes_per_token = 2 * 8 * 128 * 2
        # Each sliding layer retains page-granular window blocks per request:
        # a 512-token window with one headroom token spans
        # ceil((512 + 1 - 2) / 64) + 1 = 9 blocks = 576 tokens. Context
        # additionally retains each sliding layer for the in-flight token
        # batch (max_num_tokens).
        window_tokens = (math.ceil((512 + 1 - 2) / 64) + 1) * 64
        sliding_bytes_per_request = 3 * window_tokens * layer_bytes_per_token
        context_batch_bytes = 3 * layer_bytes_per_token * creator._max_num_tokens
        assert target_kv == CacheCost(
            slope=layer_bytes_per_token,
            intercept=sliding_bytes_per_request * max_batch_size + context_batch_bytes,
        )
        assert draft_kv == CacheCost(slope=layer_bytes_per_token, intercept=0)
        target_windows = [
            windows
            for model_config, windows in costed_windows
            if model_config is target_model_config
        ]
        assert target_windows and all(
            windows == [512, 512, 16384, 512] for windows in target_windows
        )
        draft_windows = [
            windows
            for model_config, windows in costed_windows
            if model_config is draft_model_config
        ]
        assert draft_windows == [None]
        # The creator's own config is left untouched.
        assert target_kv_config.max_attention_window is None

    def test_target_cost_projects_derived_windows_onto_the_rank_layers(self) -> None:
        """On a pipeline rank other than the first, the static cost model reads
        the derived per-layer windows through the rank's global layer ids, as
        the runtime manager does. Global windows [S, S, F, S] on the second of
        two PP ranks (layers 2 and 3) cost one full layer per token and one
        sliding window per request; a local 0..N-1 read would have costed the
        rank as two sliding layers and no per-token bytes."""

        class TargetModelConfig:
            quant_config = None
            is_encoder_decoder = False
            pretrained_config = SimpleNamespace(
                num_hidden_layers=4,
                hidden_size=1024,
                num_attention_heads=8,
                num_key_value_heads=8,
                sliding_window=512,
                layer_types=[
                    "sliding_attention",
                    "sliding_attention",
                    "full_attention",
                    "sliding_attention",
                ],
            )

            def get_num_attention_layers(self) -> int:
                return 4

        target_model_config = TargetModelConfig()
        costed_windows: list[list[int] | None] = []

        original_get_cache_size_per_token = KVCacheManagerV2.get_cache_size_per_token

        def get_cache_size_per_token(
            model_config: object, *args: object, **kwargs: object
        ) -> tuple[int, int]:
            costed_windows.append(kwargs["kv_cache_config"].max_attention_window)
            return original_get_cache_size_per_token(model_config, *args, **kwargs)

        max_batch_size = 2
        # The second of two pipeline ranks holds global layers 2 and 3.
        mapping = Mapping(world_size=2, pp_size=2, rank=1)
        creator = _budget_creator(
            KvCacheConfig(),
            mapping=mapping,
            max_num_tokens=128,
            max_seq_len=16384,
            max_batch_size=max_batch_size,
        )

        with _record_token_cost(get_cache_size_per_token):
            target_kv = creator._per_manager_cache_cost(KVCacheManagerV2, target_model_config)

        # K and V, 8 heads x 128 dims, bf16.
        layer_bytes_per_token = 2 * 8 * 128 * 2
        # The rank's one sliding layer retains ceil((512 + 1 - 2) / 64) + 1 = 9
        # blocks = 576 tokens per request, plus the context charge for the
        # in-flight token batch (max_num_tokens).
        window_tokens = (math.ceil((512 + 1 - 2) / 64) + 1) * 64
        assert target_kv == CacheCost(
            slope=layer_bytes_per_token,
            intercept=window_tokens * layer_bytes_per_token * max_batch_size
            + layer_bytes_per_token * creator._max_num_tokens,
        )
        # The cost model receives the global list; the projection onto the
        # rank's layers happens inside the manager's static estimator.
        assert costed_windows == [[512, 512, 16384, 512]]

    def test_v1_mixed_draft_build_uses_original_max_seq_len(self, mocker):
        c = _make_creator(max_gpu_total_bytes=10 * GB)
        original_max_seq_len = 16384
        c._max_seq_len = original_max_seq_len
        c._skip_est = False
        c._is_kv_cache_manager_v2 = False
        c._is_encoder_decoder = Mock(return_value=False)
        c._kv_connector_manager = None
        c._is_disagg = False
        c._disable_overlap_scheduler = False
        c._max_num_tokens = 8192
        c._max_beam_width = 1
        c._execution_stream = None
        c._enable_kv_cache_stats = Mock(return_value=False)
        c._fp8_ctx_mla_kv_len_cap = None
        c._should_create_separate_draft_kv_cache = Mock(return_value=True)
        c._speculative_config = Mock()
        c._speculative_config.spec_dec_mode.is_external_drafter.return_value = True

        draft_pretrained_config = SimpleNamespace(
            num_hidden_layers=2,
            sliding_window=4096,
            layer_types=["sliding_attention", "full_attention"],
            torch_dtype=None,
        )
        effective_draft_config = SimpleNamespace(
            pretrained_config=draft_pretrained_config,
            sparse_attention_config=None,
        )
        c._get_effective_draft_config = Mock(return_value=effective_draft_config)
        c._get_num_draft_layers = Mock(return_value=2)
        c._model_engine.model.model_config.pretrained_config.num_hidden_layers = 40
        # The drafter declares no KV pool dtype (a bare Mock attribute is not a torch.dtype).
        c._model_engine.model.draft_model.draft_kv_dtype = None

        target_manager = Mock()

        def create_target_manager(*_args, **_kwargs):
            c._max_seq_len = 4096
            return target_manager

        c._create_kv_cache_manager = Mock(side_effect=create_target_manager)
        mocker.patch(
            "tensorrt_llm._torch.pyexecutor._util.get_kv_cache_manager_cls", return_value=Mock
        )
        create_manager = mocker.patch(
            "tensorrt_llm._torch.pyexecutor._util._create_kv_cache_manager", return_value=Mock()
        )

        resources = {}
        c.build_managers(resources)

        draft_kwargs = create_manager.call_args.kwargs
        assert draft_kwargs["max_seq_len"] == original_max_seq_len
        assert draft_kwargs["kv_cache_config"].max_attention_window == [4096, 16384]
        assert uses_vswa_kv_cache_layout(draft_kwargs["kv_cache_config"].max_attention_window)

    @pytest.mark.parametrize(
        ("windows", "expected"),
        [([4096, 16384], True), ([-2147483647, 16384], False)],
    )
    def test_vswa_detection_excludes_recurrent_state_windows(self, windows, expected):
        assert uses_vswa_kv_cache_layout(windows) is expected

    def test_gpu_budget_split_proportionally(self):
        total_gpu = 10 * GB
        c = _make_creator(
            max_gpu_total_bytes=total_gpu,
            total_kv_per_token=100,
            target_kv_per_token=80,
        )

        target_config, draft_config = c._split_kv_cache_budget_for_draft("max_gpu_total_bytes")

        assert draft_config is not None
        assert target_config.max_gpu_total_bytes == 8 * GB
        assert draft_config.max_gpu_total_bytes == 2 * GB
        assert target_config.host_cache_size is None
        assert c._kv_cache_config.max_gpu_total_bytes == total_gpu
        assert c._kv_cache_config.host_cache_size is None

    def test_returns_none_when_no_gpu_budget(self):
        c = _make_creator(max_gpu_total_bytes=0)

        target_config, draft_config = c._split_kv_cache_budget_for_draft("max_gpu_total_bytes")

        assert target_config is c._kv_cache_config
        assert draft_config is None

    def test_returns_none_when_draft_kv_zero(self):
        c = _make_creator(
            max_gpu_total_bytes=10 * GB,
            total_kv_per_token=100,
            target_kv_per_token=100,
        )

        target_config, draft_config = c._split_kv_cache_budget_for_draft("max_gpu_total_bytes")

        assert target_config is c._kv_cache_config
        assert draft_config is None

    def test_fixed_only_draft_uses_manager_estimated_quota(self):
        total_gpu = 10 * GB
        configured_bytes = 2_561 * 327_680
        c = _make_creator(
            max_gpu_total_bytes=total_gpu,
            total_kv_per_token=80,
            target_kv_per_token=80,
            total_kv_intercept=configured_bytes,
            target_kv_intercept=0,
        )

        target_config, draft_config = c._split_kv_cache_budget_for_draft("max_gpu_total_bytes")

        assert draft_config is not None
        assert draft_config.max_gpu_total_bytes == configured_bytes
        assert target_config.max_gpu_total_bytes + draft_config.max_gpu_total_bytes == total_gpu

    @pytest.mark.parametrize(
        ("total_gpu", "expected_target", "expected_draft"),
        [(500, 300, 200), (1_000, 800, 200)],
        ids=["exact_fixed_cost", "spare_budget"],
    )
    def test_both_managers_can_be_fixed_only(self, total_gpu, expected_target, expected_draft):
        c = _make_creator(
            max_gpu_total_bytes=total_gpu,
            total_kv_per_token=0,
            target_kv_per_token=0,
            total_kv_intercept=500,
            target_kv_intercept=300,
        )

        target_config, draft_config = c._split_kv_cache_budget_for_draft("max_gpu_total_bytes")

        assert draft_config is not None
        assert target_config.max_gpu_total_bytes == expected_target
        assert draft_config.max_gpu_total_bytes == expected_draft

    def test_target_can_be_fixed_only(self):
        c = _make_creator(
            max_gpu_total_bytes=1_000,
            total_kv_per_token=20,
            target_kv_per_token=0,
            total_kv_intercept=300,
            target_kv_intercept=300,
        )

        target_config, draft_config = c._split_kv_cache_budget_for_draft("max_gpu_total_bytes")

        assert draft_config is not None
        assert target_config.max_gpu_total_bytes == 300
        assert draft_config.max_gpu_total_bytes == 700

    def test_exact_fixed_budget_rejects_a_linear_manager(self):
        c = _make_creator(
            max_gpu_total_bytes=200,
            total_kv_per_token=80,
            target_kv_per_token=80,
            total_kv_intercept=200,
        )

        with pytest.raises(RuntimeError, match="GPU budget"):
            c._split_kv_cache_budget_for_draft("max_gpu_total_bytes")


@pytest.mark.parametrize("heads,local_heads", [(8, 4), (1, 1)])
def test_ulysses_kv_budget_matches_allocated_heads(heads: int, local_heads: int) -> None:
    mapping = Mapping(world_size=2, cp_size=2, cp_config={"cp_type": CpType.ULYSSES})
    model_config = ModelConfig(
        mapping=mapping,
        pretrained_config=PretrainedConfig(
            num_hidden_layers=1,
            hidden_size=1024,
            num_attention_heads=8,
            num_key_value_heads=heads,
            head_dim=128,
        ),
    )
    manager = make_host_cache_manager(
        mapping=mapping, num_kv_heads=heads, cache_type=CacheType.SELF
    )
    expected = 2 * local_heads * 128 * 2  # K and V in FP16
    assert manager.num_kv_heads_per_layer == [local_heads]
    assert manager.get_cache_bytes_per_token() == expected
    assert KVCacheManager.get_cache_size_per_token(model_config, mapping, num_layers=1) == expected
    cost, _ = KVCacheManagerV2.get_cache_size_per_token(
        model_config, mapping, num_layers=1, tokens_per_block=32
    )
    assert cost == expected


@pytest.mark.parametrize("pp_size,rank,local_heads", [(1, 0, [1, 4]), (2, 0, [1]), (2, 2, [4])])
def test_ulysses_kv_budget_matches_pipeline_stage(
    pp_size: int, rank: int, local_heads: list[int]
) -> None:
    mapping = Mapping(
        world_size=2 * pp_size,
        rank=rank,
        pp_size=pp_size,
        cp_size=2,
        cp_config={"cp_type": CpType.ULYSSES},
    )
    heads: list[int | None] = [1, 8]
    model_config = ModelConfig(
        mapping=mapping,
        pretrained_config=PretrainedConfig(
            num_hidden_layers=len(heads),
            hidden_size=1024,
            num_attention_heads=8,
            num_key_value_heads=heads,
            head_dim=128,
        ),
    )
    manager = make_host_cache_manager(
        mapping=mapping, num_kv_heads=heads, cache_type=CacheType.SELF
    )
    assert manager.num_kv_heads_per_layer == local_heads
    expected = manager.get_cache_bytes_per_token()
    assert expected == sum(local_heads) * 128 * 2 * 2  # K and V in FP16
    assert KVCacheManager.get_cache_size_per_token(model_config, mapping) == expected
    cost, _ = KVCacheManagerV2.get_cache_size_per_token(model_config, mapping, tokens_per_block=32)
    assert cost == expected


def test_helix_attention_dp_draft_cost_uses_the_drafter_shard(mocker):
    """Kimi K3 helix_a2a: a GQA drafter is built head-TP over the CP group.

    Its KV must be charged at that shard (1 of 16 KV heads per rank), the same
    mapping the draft manager is allocated with, not at the attention-DP
    repurposed mapping, which would charge all 16 heads on every rank.
    """
    cp = 16
    helix = Mapping(
        world_size=cp,
        rank=3,
        tp_size=1,
        cp_size=cp,
        cp_config={"cp_type": CpType.HELIX},
        enable_attention_dp=True,
    )
    drafter_mapping = helix.repurpose_helix_cp_to_tp()
    drafter_mapping.enable_attention_dp = False

    draft_model_config = ModelConfig(
        mapping=drafter_mapping,
        pretrained_config=PretrainedConfig(
            num_hidden_layers=5,
            hidden_size=7168,
            num_attention_heads=64,
            num_key_value_heads=16,
            head_dim=64,
            torch_dtype=None,
        ),
    )

    target_model_config = SimpleNamespace(
        is_encoder_decoder=False, pretrained_config=SimpleNamespace()
    )
    seen = []

    original_get_cache_size_per_token = KVCacheManagerV2.get_cache_size_per_token

    def get_cache_size_per_token(model_config, *args, **kwargs):
        if model_config is target_model_config:
            return 0
        seen.append((args, kwargs))
        return original_get_cache_size_per_token(model_config, *args, **kwargs)

    c = _budget_creator(
        KvCacheConfig(),
        mapping=helix,
        max_num_tokens=8192,
        max_seq_len=16384,
        manager_cls=KVCacheManagerV2,
        target_model_config=target_model_config,
        draft_config=draft_model_config,
        speculative_config=DSparkDecodingConfig(max_draft_len=7),
        is_disagg=True,
    )
    c._is_encoder_decoder = Mock(return_value=False)
    c._should_create_separate_draft_kv_cache = Mock(return_value=True)
    c._get_num_draft_layers = Mock(return_value=5)
    mocker.patch(
        "tensorrt_llm._torch.pyexecutor._util.get_kv_cache_manager_cls",
        return_value=KVCacheManagerV2,
    )

    with _record_token_cost(get_cache_size_per_token):
        cost = c._get_kv_size_per_token()

    assert len(seen) == 1
    args, kwargs = seen[0]
    # _create_one_model_draft_kv_cache_manager allocates with this same mapping
    # (test_one_model_draft_kv_uses_the_drafter_mapping_under_helix).
    assert args[0] is drafter_mapping
    sharded, _ = KVCacheManagerV2.get_cache_size_per_token(
        draft_model_config, drafter_mapping, *args[1:], **kwargs
    )
    replicated, _ = KVCacheManagerV2.get_cache_size_per_token(
        draft_model_config, helix.repurpose_helix_cp_to_tp(), *args[1:], **kwargs
    )
    assert replicated == 16 * sharded
    # Helix charges the draft per rank-local target token: x cp.
    assert cost.slope == cp * sharded


class TestSplitHostCacheBudgetForDraft:
    def test_host_budget_split_proportionally(self):
        total_gpu = 10 * GB
        total_host = 20 * GB
        c = _make_creator(
            max_gpu_total_bytes=total_gpu,
            host_cache_size=total_host,
            total_kv_per_token=100,
            target_kv_per_token=80,
        )

        target_config, draft_config = c._split_kv_cache_budget_for_draft("host_cache_size")

        assert draft_config is not None
        assert target_config.host_cache_size == 16 * GB
        assert draft_config.host_cache_size == 4 * GB
        assert target_config.max_gpu_total_bytes == total_gpu
        assert c._kv_cache_config.host_cache_size == total_host
        assert c._kv_cache_config.max_gpu_total_bytes == total_gpu

    def test_host_budget_not_doubled(self):
        """Regression: both managers used to receive the full host_cache_size."""
        total_host = 20 * GB
        c = _make_creator(
            max_gpu_total_bytes=10 * GB,
            host_cache_size=total_host,
            total_kv_per_token=100,
            target_kv_per_token=80,
        )

        target_config, draft_config = c._split_kv_cache_budget_for_draft("host_cache_size")

        assert draft_config is not None
        assert (target_config.host_cache_size + draft_config.host_cache_size) == total_host

    def test_host_split_without_gpu_budget_uses_slope_ratio(self):
        """V1 non-VSWA: host split must not depend on max_gpu_total_bytes."""
        total_host = 20 * GB
        c = _make_creator(
            max_gpu_total_bytes=0,
            host_cache_size=total_host,
            total_kv_per_token=100,
            target_kv_per_token=80,
        )

        target_config, draft_config = c._split_kv_cache_budget_for_draft("host_cache_size")

        assert draft_config is not None
        assert target_config.host_cache_size == 16 * GB
        assert draft_config.host_cache_size == 4 * GB

    def test_host_split_merges_into_existing_draft_config(self):
        total_gpu = 10 * GB
        total_host = 20 * GB
        c = _make_creator(
            max_gpu_total_bytes=total_gpu,
            host_cache_size=total_host,
            total_kv_per_token=100,
            target_kv_per_token=80,
        )

        target_config, draft_config = c._split_kv_cache_budget_for_draft("max_gpu_total_bytes")
        target_config, draft_config = c._split_kv_cache_budget_for_draft(
            "host_cache_size", target_config, draft_config
        )

        assert draft_config is not None
        assert draft_config.max_gpu_total_bytes == 2 * GB
        assert target_config.max_gpu_total_bytes == 8 * GB
        assert draft_config.host_cache_size == 4 * GB
        assert target_config.host_cache_size == 16 * GB
        assert c._kv_cache_config.max_gpu_total_bytes == total_gpu
        assert c._kv_cache_config.host_cache_size == total_host

    def test_host_split_after_gpu_split_is_unaffected_by_target_only_gpu_budget(self):
        """Regression: host split used to read max_gpu_total_bytes (already
        overridden to target's share by the prior GPU split) instead of the
        host budget, producing a skewed ratio. Now host split uses the host
        budget directly and stays proportional to the cache costs."""
        total_gpu = 10 * GB
        total_host = 20 * GB
        c = _make_creator(
            max_gpu_total_bytes=total_gpu,
            host_cache_size=total_host,
            total_kv_per_token=100,
            target_kv_per_token=80,
        )

        target_config, draft_config = c._split_kv_cache_budget_for_draft("max_gpu_total_bytes")
        target_config, draft_config = c._split_kv_cache_budget_for_draft(
            "host_cache_size", target_config, draft_config
        )

        assert draft_config is not None
        assert target_config.host_cache_size == 16 * GB
        assert draft_config.host_cache_size == 4 * GB

    def test_no_host_cache_leaves_none(self):
        c = _make_creator(
            max_gpu_total_bytes=10 * GB,
            host_cache_size=None,
            total_kv_per_token=100,
            target_kv_per_token=80,
        )

        target_config, draft_config = c._split_kv_cache_budget_for_draft("host_cache_size")

        assert target_config is c._kv_cache_config
        assert draft_config is None

    def test_zero_host_cache_unchanged(self):
        c = _make_creator(
            max_gpu_total_bytes=10 * GB,
            host_cache_size=0,
            total_kv_per_token=100,
            target_kv_per_token=80,
        )

        target_config, draft_config = c._split_kv_cache_budget_for_draft("host_cache_size")

        assert target_config is c._kv_cache_config
        assert draft_config is None

    @pytest.mark.parametrize("target_frac", [0.5, 0.75, 0.9, 0.95])
    def test_various_ratios(self, target_frac):
        total_host = 20 * GB
        total_kv = 1000
        target_kv = int(total_kv * target_frac)

        c = _make_creator(
            max_gpu_total_bytes=10 * GB,
            host_cache_size=total_host,
            total_kv_per_token=total_kv,
            target_kv_per_token=target_kv,
        )

        target_config, draft_config = c._split_kv_cache_budget_for_draft("host_cache_size")

        assert draft_config is not None
        assert (target_config.host_cache_size + draft_config.host_cache_size) == total_host

    def test_budgets_sum_to_original_with_gpu_and_host(self):
        total_gpu = 15 * GB
        total_host = 30 * GB
        c = _make_creator(
            max_gpu_total_bytes=total_gpu,
            host_cache_size=total_host,
            total_kv_per_token=1000,
            target_kv_per_token=700,
        )

        target_config, draft_config = c._split_kv_cache_budget_for_draft("max_gpu_total_bytes")
        target_config, draft_config = c._split_kv_cache_budget_for_draft(
            "host_cache_size", target_config, draft_config
        )

        assert draft_config is not None
        assert (target_config.max_gpu_total_bytes + draft_config.max_gpu_total_bytes) == total_gpu
        assert (target_config.host_cache_size + draft_config.host_cache_size) == total_host
        assert c._kv_cache_config.max_gpu_total_bytes == total_gpu
        assert c._kv_cache_config.host_cache_size == total_host


class TestSplitDiskCacheBudgetForDraft:
    def test_disk_budget_split_proportionally(self, tmp_path):
        total_disk = 20 * GB
        c = _make_creator(
            max_gpu_total_bytes=10 * GB,
            disk_cache_size=total_disk,
            disk_cache_path=str(tmp_path),
            total_kv_per_token=100,
            target_kv_per_token=80,
        )

        target_config, draft_config = c._split_kv_cache_budget_for_draft("disk_cache_size")

        assert draft_config is not None
        assert target_config.disk_cache_size == 16 * GB
        assert draft_config.disk_cache_size == 4 * GB
        # Both managers write into the same folder; only the quota differs.
        assert draft_config.disk_cache_path == str(tmp_path)
        assert c._kv_cache_config.disk_cache_size == total_disk

    def test_no_disk_cache_leaves_none(self):
        c = _make_creator(max_gpu_total_bytes=10 * GB)

        target_config, draft_config = c._split_kv_cache_budget_for_draft("disk_cache_size")

        assert target_config is c._kv_cache_config
        assert draft_config is None


class TestHostSplitIgnoresGpuFixedCost:
    """The fixed cost models GPU-resident state and is not host memory."""

    def test_host_split_proportional_despite_large_intercept(self):
        total_host = 10 * GB
        c = _make_creator(
            max_gpu_total_bytes=0,
            host_cache_size=total_host,
            total_kv_per_token=100,
            target_kv_per_token=80,
            total_kv_intercept=50 * GB,
        )

        target_config, draft_config = c._split_kv_cache_budget_for_draft("host_cache_size")

        assert draft_config is not None
        assert target_config.host_cache_size == 8 * GB
        assert draft_config.host_cache_size == 2 * GB

    def test_host_split_sums_to_original_despite_large_intercept(self):
        total_host = 20 * GB
        c = _make_creator(
            max_gpu_total_bytes=0,
            host_cache_size=total_host,
            total_kv_per_token=100,
            target_kv_per_token=80,
            total_kv_intercept=100 * GB,
        )

        target_config, draft_config = c._split_kv_cache_budget_for_draft("host_cache_size")

        assert draft_config is not None
        assert (target_config.host_cache_size + draft_config.host_cache_size) == total_host


class TestGpuSplitChargesFixedCost:
    """``max_gpu_total_bytes`` carries the GPU-resident fixed cost."""

    def test_gpu_split_subtracts_intercept(self):
        total_gpu = 10 * GB
        c = _make_creator(
            max_gpu_total_bytes=total_gpu,
            total_kv_per_token=100,
            target_kv_per_token=80,
            total_kv_intercept=5 * GB,
            target_kv_intercept=0,
        )

        target_config, draft_config = c._split_kv_cache_budget_for_draft("max_gpu_total_bytes")

        assert draft_config is not None
        assert draft_config.max_gpu_total_bytes == 6 * GB
        assert target_config.max_gpu_total_bytes == 4 * GB

    def test_gpu_split_infeasible_raises(self):
        """A GPU budget too small for fixed cost must fail fast."""
        c = _make_creator(
            max_gpu_total_bytes=1 * GB,
            total_kv_per_token=100,
            target_kv_per_token=80,
            total_kv_intercept=2 * GB,
        )

        with pytest.raises(RuntimeError, match="GPU budget"):
            c._split_kv_cache_budget_for_draft("max_gpu_total_bytes")

    def test_gpu_raise_does_not_block_subsequent_host_split(self):
        total_host = 10 * GB
        c = _make_creator(
            max_gpu_total_bytes=0,
            host_cache_size=total_host,
            total_kv_per_token=100,
            target_kv_per_token=80,
            total_kv_intercept=2 * GB,
        )

        target_config, draft_config = c._split_kv_cache_budget_for_draft("host_cache_size")

        assert draft_config is not None
        assert target_config.host_cache_size == 8 * GB
        assert draft_config.host_cache_size == 2 * GB


class TestBuildManagersBudgetGates:
    """Which splits build_managers applies, as opposed to how they divide."""

    @staticmethod
    def _make_build_creator(
        total_offload: int, total_gpu: int, disk_path: str | None = None
    ) -> KvCacheCreator:
        """Creator whose host and disk tiers both carry total_offload."""
        c = _make_creator(
            max_gpu_total_bytes=total_gpu,
            host_cache_size=total_offload,
            disk_cache_size=total_offload,
            disk_cache_path=disk_path,
            total_kv_per_token=100,
            target_kv_per_token=80,
        )
        c._skip_est = False
        c._kv_connector_manager = None
        c._is_kv_cache_manager_v2 = True
        # build_managers carries this onto the real manager, not the probes.
        c._fp8_ctx_mla_kv_len_cap = None
        c._model_engine.model.model_config.is_encoder_decoder = False
        c._should_create_separate_draft_kv_cache = Mock(return_value=True)
        c._needs_gpu_kv_cache_budget_split = Mock(return_value=True)
        c._create_kv_cache_manager = Mock(return_value=Mock())
        c._create_one_model_draft_kv_cache_manager = Mock(return_value=Mock())
        return c

    @staticmethod
    def _configs_passed_to_managers(c: KvCacheCreator):
        return (
            c._create_kv_cache_manager.call_args.kwargs["kv_cache_config_override"],
            c._create_one_model_draft_kv_cache_manager.call_args.kwargs["kv_cache_config_override"],
        )

    @pytest.mark.parametrize("budget_attr", OFFLOAD_TIER_BUDGET_ATTRS)
    @pytest.mark.parametrize("estimating_kv_cache", [False, True])
    def test_no_manager_receives_a_full_offload_budget(
        self, budget_attr, estimating_kv_cache, tmp_path
    ):
        """No manager may be handed a whole offload tier, estimating or not.

        Each one reserves what it is given, so two full-budget managers make a
        run need twice the configured host memory or disk space.
        """
        total_offload = 20 * GB
        c = self._make_build_creator(total_offload, total_gpu=10 * GB, disk_path=str(tmp_path))

        c.build_managers({}, estimating_kv_cache=estimating_kv_cache)

        target_config, draft_config = self._configs_passed_to_managers(c)
        assert getattr(target_config, budget_attr) != total_offload
        assert getattr(draft_config, budget_attr) != total_offload

    @pytest.mark.parametrize("budget_attr", OFFLOAD_TIER_BUDGET_ATTRS)
    def test_offload_budget_is_split_between_target_and_draft(self, budget_attr, tmp_path):
        total_offload = 20 * GB
        c = self._make_build_creator(total_offload, total_gpu=10 * GB, disk_path=str(tmp_path))

        c.build_managers({}, estimating_kv_cache=False)

        target_config, draft_config = self._configs_passed_to_managers(c)
        target_share = getattr(target_config, budget_attr)
        draft_share = getattr(draft_config, budget_attr)
        assert target_share + draft_share == total_offload
        assert draft_share < total_offload

    @pytest.mark.parametrize("budget_attr", OFFLOAD_TIER_BUDGET_ATTRS)
    def test_estimation_managers_drop_explicit_offload_tiers(self, budget_attr, tmp_path):
        """An explicit offload tier would reserve capacity a probe cannot fill."""
        c = self._make_build_creator(20 * GB, total_gpu=10 * GB, disk_path=str(tmp_path))

        c.build_managers({}, estimating_kv_cache=True)

        target_config, draft_config = self._configs_passed_to_managers(c)
        assert getattr(target_config, budget_attr) is None
        assert getattr(draft_config, budget_attr) is None

    @pytest.mark.parametrize("accepts", [True, False], ids=["keeps_lower_tiers", "other"])
    def test_estimation_managers_get_no_host_tier_beside_a_connector_that_keeps_it(
        self, accepts, tmp_path
    ):
        c = self._make_build_creator(20 * GB, total_gpu=10 * GB, disk_path=str(tmp_path))
        c._kv_cache_config = c._kv_cache_config.model_copy(update={"host_cache_size": None})
        c._kv_connector_manager = SimpleNamespace(accepts_cache_tiers_below_gpu=accepts)

        c.build_managers({}, estimating_kv_cache=True)

        target_config, draft_config = self._configs_passed_to_managers(c)
        for config in (target_config, draft_config):
            assert config.host_cache_size == (0 if accepts else None)
        # The user's config is untouched.
        assert c._kv_cache_config.host_cache_size is None

    @pytest.mark.parametrize("estimating_kv_cache", [False, True])
    def test_only_final_managers_get_the_remote_config(
        self, estimating_kv_cache, tmp_path, monkeypatch
    ):
        """A probe neither claims remote memory nor donates. The final draft manager gets the config for its host
        tier sizing only (TestRemoteLevelOwnership)."""

        monkeypatch.setattr(
            remote_donor,
            "start_donation",
            (Mock()),
        )
        monkeypatch.setattr(torch.cuda, "current_device", (lambda: 0))
        c = self._make_build_creator(20 * GB, total_gpu=10 * GB, disk_path=str(tmp_path))
        c._kv_cache_config = KvCacheConfig(
            max_gpu_total_bytes=10 * GB,
            host_cache_size=20 * GB,
            remote_cache_config={
                "directory": str(tmp_path),
                "level": {"size": 4 * GB},
                "donor": {"size": 4 * GB},
            },
        )

        c.build_managers({}, estimating_kv_cache=estimating_kv_cache)

        for config in self._configs_passed_to_managers(c):
            assert (config.remote_cache_config is None) == estimating_kv_cache

    def _gen_style_donation(
        self,
        tmp_path,
        monkeypatch,
        *,
        host_cache_size: int | None = 0,
        host_cache_bind_to_gpu_numa_node: bool = False,
        recorded_kwargs: list[dict] | None = None,
    ):
        """A donation-only (GEN-style) creator whose donation start and manager constructions are recorded in order."""

        events = []
        donor = Mock()

        def fake_start_donation(config, device, **kwargs):
            if recorded_kwargs is not None:
                recorded_kwargs.append(kwargs)
            events.append("donation")
            return donor

        monkeypatch.setattr(
            remote_donor,
            "start_donation",
            fake_start_donation,
        )
        monkeypatch.setattr(torch.cuda, "current_device", (lambda: 0))
        c = self._make_build_creator(20 * GB, total_gpu=10 * GB, disk_path=str(tmp_path))
        c._kv_cache_config = KvCacheConfig(
            max_gpu_total_bytes=10 * GB,
            host_cache_size=host_cache_size,
            host_cache_bind_to_gpu_numa_node=host_cache_bind_to_gpu_numa_node,
            remote_cache_config={"directory": str(tmp_path), "donor": {"size": 4 * GB}},
        )
        c._create_kv_cache_manager.side_effect = lambda *args, **kwargs: (
            events.append(("target", kwargs["remote_donor"])) or Mock()
        )
        return c, donor, events

    def test_donation_starts_before_the_estimation_and_moves_to_the_final_manager(
        self, tmp_path, monkeypatch
    ):
        """Clients wait for donors, so the donation must not wait for the estimation's warmup.

        It starts before the estimation probe exists, survives the probe's teardown and goes to the final target
        manager, which owns it from then on: one donation per rank, never closed in between."""
        c, donor, events = self._gen_style_donation(tmp_path, monkeypatch)
        resources = {}

        c.build_managers(resources, estimating_kv_cache=True)
        assert events == ["donation", ("target", None)]
        c.teardown_managers(resources)
        c.build_managers(resources, estimating_kv_cache=False)

        assert events == ["donation", ("target", None), ("target", donor)]
        # The draft only waits for the target's donation (TestRemoteLevelOwnership); the target owns it.
        assert c._create_one_model_draft_kv_cache_manager.call_args.kwargs["remote_donor"] is donor
        assert c._remote_donor is None
        c.close_remote_donor()
        donor.close.assert_not_called()

    def test_a_failed_draft_build_shuts_the_target_down(self, tmp_path, monkeypatch):
        """Nothing holds the target manager until build_managers returns, so its donation would leak."""
        c, donor, _ = self._gen_style_donation(tmp_path, monkeypatch)
        targets = []
        c._create_kv_cache_manager.side_effect = lambda *args, **kwargs: (
            targets.append(Mock()) or targets[-1]
        )
        c._create_one_model_draft_kv_cache_manager.side_effect = RuntimeError("draft OOM")
        resources = {}

        with pytest.raises(RuntimeError, match="draft OOM"):
            c.build_managers(resources, estimating_kv_cache=False)

        targets[-1].shutdown.assert_called_once_with()
        assert resources == {}

    @staticmethod
    def _published_donor(directory: str):
        """A real donation published in `directory` by a transport that allocates nothing."""

        class PublishingTransport(remote_donor.DonorTransport):
            kind = "test"

            def start(self, donor: remote_donor.RemoteMemDonor) -> None:
                donor._publish([], ["segment 0 1"], "test")

        donor = remote_donor.RemoteMemDonor(
            directory, 1 << 30, PublishingTransport(), chunk_bytes=1 << 30
        )
        donor.start()
        return donor

    @staticmethod
    def _target_owning(donor):
        """A final target manager that owns `donor`, with the real shutdown()."""
        target = make_host_cache_manager()
        target._remote_donor = donor
        target._shutdown_caches = Mock()
        return target

    @pytest.mark.parametrize("estimation", [True, False], ids=["estimation", "no_estimation"])
    def test_a_failed_draft_build_marks_the_targets_donation(
        self, estimation, tmp_path, monkeypatch
    ):
        """Peers waiting for expected_num_donors stop at the failure marker; an unmarked withdrawal makes them wait the
        full donor_wait_timeout_s. Without the estimation the target starts the donation itself."""

        directory = str(tmp_path / "rendezvous")
        remote_donor.ensure_rendezvous_directory(directory)
        early = self._published_donor(directory) if estimation else None
        monkeypatch.setattr(
            remote_donor,
            "start_donation",
            (lambda config, device, **kwargs: early),
        )
        monkeypatch.setattr(torch.cuda, "current_device", (lambda: 0))
        c = self._make_build_creator(20 * GB, total_gpu=10 * GB, disk_path=str(tmp_path))
        c._skip_est = not estimation
        c.configure_kv_cache_capacity = Mock()
        c._kv_cache_config = KvCacheConfig(
            max_gpu_total_bytes=10 * GB,
            host_cache_size=0,
            remote_cache_config={"directory": directory, "donor": {"size": 1 << 30}},
        )
        c._create_kv_cache_manager.side_effect = lambda estimating, **kwargs: (
            Mock()
            if estimating
            else self._target_owning(kwargs["remote_donor"] or self._published_donor(directory))
        )
        resources = {}
        if estimation:
            c.build_managers(resources, estimating_kv_cache=True)
            resources.clear()  # the probe's teardown
        c._create_one_model_draft_kv_cache_manager.side_effect = RuntimeError("draft OOM")

        with pytest.raises(RuntimeError, match="draft OOM"):
            c.build_managers(resources, estimating_kv_cache=False)

        published, failed = remote_donor.scan_donors(directory)
        assert published == []
        assert len(failed) == 1 and "draft OOM" in failed[0]["error"]
        c.close_remote_donor(
            RuntimeError("creator cleanup")
        )  # the creator's failure path marks nothing twice
        assert len(remote_donor.scan_donors(directory)[1]) == 1
        assert "draft OOM" in remote_donor.scan_donors(directory)[1][0]["error"]

    def test_without_estimation_the_draft_waits_for_the_targets_own_donation(
        self, tmp_path, monkeypatch
    ):
        """Skipping the estimation (TRTLLM_SKIP_KV_CACHE_ESTIMATION, sparse-offload decode workers), the target starts
        the donation itself; a separate draft that does not get it charges the donation a second time."""
        c, _, _ = self._gen_style_donation(tmp_path, monkeypatch)
        c._skip_est = True
        c.configure_kv_cache_capacity = Mock()
        own = Mock()
        c._create_kv_cache_manager.side_effect = lambda *args, **kwargs: SimpleNamespace(
            remote_donor=own
        )

        c.build_managers({}, estimating_kv_cache=False)

        assert c._create_one_model_draft_kv_cache_manager.call_args.kwargs["remote_donor"] is own
        error = RuntimeError("rebind failed")
        c.close_remote_donor(error)  # a later startup failure still marks it
        own.close.assert_called_once_with(error)

    def test_the_cross_manager_waits_for_the_targets_donation(self, tmp_path):
        """Without the estimation (always for encoder-decoder) the target starts its donation in the background. The
        cross manager sizes its automatic host tier from free host memory, so it waits for the donation first."""
        c = self._make_build_creator(20 * GB, total_gpu=10 * GB, disk_path=str(tmp_path))
        events = []
        donor = Mock()
        donor.wait_started.side_effect = lambda: events.append("donation placed")
        c._create_cross_kv_cache_manager = Mock(
            side_effect=lambda *args, **kwargs: events.append("cross manager") or Mock()
        )
        config = KvCacheConfig(max_gpu_total_bytes=10 * GB)

        c._build_secondary_managers(False, 1024, False, config, None, config, None, donor)

        assert events == ["donation placed", "cross manager"]
        donor.close.assert_not_called()  # the target owns it

    def test_cross_manager_neither_claims_nor_donates(self, tmp_path):
        """The self-attention manager owns the rank's remote level and donation; a cross manager with the config would
        donate and claim a second time."""
        c = self._make_build_creator(20 * GB, total_gpu=10 * GB, disk_path=str(tmp_path))
        c._kv_cache_config = KvCacheConfig(
            max_gpu_total_bytes=10 * GB,
            cross_kv_cache_fraction=0.5,
            remote_cache_config={
                "directory": str(tmp_path),
                "level": {"size": 4 * GB},
                "donor": {"size": 4 * GB},
            },
        )
        self_config, cross_config = c._split_kv_cache_budget_for_cross()
        assert self_config.remote_cache_config is not None
        assert cross_config.remote_cache_config is None

    def test_donation_is_placed_before_the_estimation_takes_host_memory(
        self, tmp_path, monkeypatch
    ):
        """A GEN node of two 176 GiB fabric donates (xb2): the second one fits at the default 24 GiB reserve only
        before the estimation takes 44 GiB of the node's host memory; started after it, it is 44 GiB short."""
        import contextlib

        from tensorrt_llm._torch.pyexecutor.kv_cache import host_memory

        node_gib = 176.0 + 176.0 + 24.0
        room = {0: node_gib - 176.0}  # the co-located rank's donation is placed already

        def place(n_chunks):
            def create(node):
                room[node] -= 1.0
                return object()

            handles, _ = host_memory.place_chunks(
                n_chunks,
                [0],
                create,
                chunk_gib=1.0,
                reserve_gib=24.0,
                node_lock=lambda node: contextlib.nullcontext(True),
                meminfo=lambda node: {"MemFree": room[node]},
                compact=Mock(),
                contiguous=lambda node: 0.0,
                sleep=lambda seconds: None,
                clock=lambda: 0.0,
            )
            return len(handles)

        placed = []
        monkeypatch.setattr(
            remote_donor,
            "start_donation",
            (lambda config, device, **kwargs: placed.append(place(176)) or Mock()),
        )
        monkeypatch.setattr(torch.cuda, "current_device", (lambda: 0))
        c = self._make_build_creator(20 * GB, total_gpu=10 * GB, disk_path=str(tmp_path))
        c._kv_cache_config = KvCacheConfig(
            max_gpu_total_bytes=10 * GB,
            host_cache_size=0,
            remote_cache_config={"directory": str(tmp_path), "donor": {"size": 176 * GB}},
        )

        def manager(*args, **kwargs):
            if args[0]:  # the estimation probe and its warmup
                room[0] -= 44.0
            return Mock()

        c._create_kv_cache_manager.side_effect = manager
        resources = {}
        c.build_managers(resources, estimating_kv_cache=True)
        c.teardown_managers(resources)
        c.build_managers(resources, estimating_kv_cache=False)

        assert placed == [176]
        # The same donation placed after the estimation comes up 44 GiB short.
        room[0] = node_gib - 176.0 - 44.0
        assert place(176) == 132

    def test_donation_no_manager_took_over_is_closed(self, tmp_path, monkeypatch):
        c, donor, _ = self._gen_style_donation(tmp_path, monkeypatch)
        c.build_managers({}, estimating_kv_cache=True)

        error = RuntimeError("warmup failed")
        c.close_remote_donor(error)

        donor.close.assert_called_once_with(error)
        assert c._remote_donor is None

    def test_the_estimation_probe_waits_for_the_donation_to_be_placed(self, tmp_path, monkeypatch):
        """The donation starts on a thread; the probe and its warmup take host memory only once it is placed."""
        c, donor, events = self._gen_style_donation(tmp_path, monkeypatch)
        donor.wait_started.side_effect = lambda: events.append("placed")

        c.build_managers({}, estimating_kv_cache=True)

        assert events == ["donation", "placed", ("target", None)]

    def test_a_failure_after_the_hand_over_still_marks_the_donation(self, tmp_path, monkeypatch):
        """Once the final target manager owns the donation, a later startup failure (rebind_resources) still leaves its
        failure marker: the manager's shutdown alone would withdraw it unmarked."""
        c, donor, _ = self._gen_style_donation(tmp_path, monkeypatch)
        resources = {}
        c.build_managers(resources, estimating_kv_cache=True)
        c.teardown_managers(resources)
        c.build_managers(resources, estimating_kv_cache=False)
        assert c._remote_donor is None

        error = RuntimeError("rebind failed")
        c.close_remote_donor(error)

        donor.close.assert_called_once_with(error)
        c.close_remote_donor(error)  # once only
        donor.close.assert_called_once_with(error)

    def test_without_estimation_the_manager_starts_the_donation(self, tmp_path, monkeypatch):
        c, _, events = self._gen_style_donation(tmp_path, monkeypatch)

        c.build_managers({}, estimating_kv_cache=False)

        assert events == [("target", None)]

    @pytest.mark.parametrize(
        "bind_host_tier, host_cache_size, expected_prefer",
        [
            (True, 0, True),
            (True, None, False),
            (True, 20 * GB, False),
            (False, 20 * GB, True),
        ],
    )
    def test_early_donation_respects_strict_host_tier_binding(
        self,
        bind_host_tier: bool,
        host_cache_size: int | None,
        expected_prefer: bool,
        tmp_path,
        monkeypatch,
    ) -> None:
        recorded_kwargs: list[dict] = []
        c, _, _ = self._gen_style_donation(
            tmp_path,
            monkeypatch,
            host_cache_size=host_cache_size,
            host_cache_bind_to_gpu_numa_node=bind_host_tier,
            recorded_kwargs=recorded_kwargs,
        )

        c.build_managers({}, estimating_kv_cache=True)

        assert recorded_kwargs == [{"prefer_gpu_numa_node": expected_prefer}]

    def test_gpu_budget_split_stays_skipped_during_estimation(self, tmp_path):
        """Estimation sizes GPU pools from max_tokens, so it keeps the budget whole."""
        c = self._make_build_creator(20 * GB, total_gpu=10 * GB, disk_path=str(tmp_path))

        c.build_managers({}, estimating_kv_cache=True)

        target_config, _ = self._configs_passed_to_managers(c)
        assert target_config.max_gpu_total_bytes == 10 * GB
        c._needs_gpu_kv_cache_budget_split.assert_not_called()


@pytest.mark.parametrize("enabled, pin_memory", [(False, False), (True, False), (True, True)])
def test_v2_host_page_table_numa_allocation(enabled: bool, pin_memory: bool) -> None:
    from tensorrt_llm._torch.pyexecutor.kv_cache import kv_cache_manager_v2

    init = partialmethod(
        KVCacheManagerV2.__init__, numa_local_pinned_buffers=enabled, max_beam_width=2
    )
    with patch.object(KVCacheManagerV2, "__init__", init):
        manager = make_host_cache_manager()
    manager.num_pools = 1
    manager._pool_layer_ids_by_role = {(0, kv_cache_manager_v2.Role.KEY): 0}
    shape = (1, 6, 2, manager.max_blocks_per_seq)
    placed = torch.ones(shape, dtype=torch.int32)
    empty = torch.empty

    with (
        patch.object(kv_cache_manager_v2, "prefer_pinned", return_value=pin_memory),
        # Keep the auxiliary scale and offset tensors pageable on a CPU-only host.
        patch.object(
            torch,
            "empty",
            side_effect=lambda *args, **kw: empty(*args, **kw | {"pin_memory": False}),
        ),
        patch.object(numa_pinned, "_local_tensor", return_value=placed) as allocate,
        patch.object(manager.impl, "get_page_index_scale", return_value=1),
        patch.object(manager, "_build_pool_mapping_tensors", return_value=(None, None)),
        patch.object(manager, "_prepare_page_table_materializer"),
        patch.object(
            numa_pinned, "numa_pinned_zeros", wraps=numa_pinned.numa_pinned_zeros
        ) as zeros,
    ):
        manager._prepare_page_table_tensor(index_mapper_capacity=3)

    table = manager.host_kv_cache_block_offsets
    if enabled:
        zeros.assert_called_once_with(
            *shape, dtype=torch.int32, pin_memory=pin_memory, enabled=True
        )
    else:
        zeros.assert_not_called()
    if enabled and pin_memory:
        allocate.assert_called_once_with(shape, torch.int32, None)
        assert table is placed
    else:
        allocate.assert_not_called()
    assert table.shape == shape
    assert table.device.type == "cpu" and table.dtype == torch.int32
    assert not table.count_nonzero()


class TestRemoteLevelOwnership:
    """One claim and one donation per rank: the target manager makes both, a separate draft manager neither.

    A draft that claimed too would take a second ``cache_size`` from donors sized for one per rank.
    """

    @staticmethod
    def _add_remote_level(
        is_draft, tmp_path, monkeypatch, transport="nixl", *, donation_prefers_gpu_node: bool = True
    ):
        from tensorrt_llm._torch.pyexecutor.kv_cache import kv_cache_manager_v2

        transport_cls = Mock(options_from=remote_donor.DONOR_TRANSPORTS[transport].options_from)
        monkeypatch.setitem(remote_donor.DONOR_TRANSPORTS, transport, transport_cls)
        donor_cls = Mock()
        donor_cls.transport_cls = transport_cls
        monkeypatch.setattr(
            remote_donor,
            "RemoteMemDonor",
            (donor_cls),
        )
        monkeypatch.setattr(
            kv_cache_manager_v2,
            "RemoteCacheTierConfig",
            (Mock()),
        )
        monkeypatch.setattr(kv_cache_manager_v2.torch.cuda, "current_device", lambda: 0)
        manager = make_host_cache_manager()
        manager.is_draft = is_draft
        manager._donation_prefers_gpu_node = donation_prefers_gpu_node
        config = RemoteCacheConfig(
            directory=str(tmp_path),
            level={"size": 4 * GB},
            donor={"size": 4 * GB},
            transport={"kind": transport},
        )
        tiers = []
        manager._add_remote_level(config, tiers)
        return manager, tiers, donor_cls

    def test_target_claims_and_donates(self, tmp_path, monkeypatch):
        manager, tiers, donor_cls = self._add_remote_level(False, tmp_path, monkeypatch)
        assert len(tiers) == 1
        donor_cls.assert_called_once()
        assert donor_cls.call_args.kwargs["prefer_gpu_numa_node"] is True
        manager._remote_donor.start_in_background.assert_called_once_with()

    def test_strict_host_tier_disables_donation_gpu_numa_preference(
        self, tmp_path, monkeypatch
    ) -> None:
        _, _, donor_cls = self._add_remote_level(
            False, tmp_path, monkeypatch, donation_prefers_gpu_node=False
        )
        donor_cls.assert_called_once()
        assert donor_cls.call_args.kwargs["prefer_gpu_numa_node"] is False

    @pytest.mark.parametrize(
        "transport, options",
        [
            ("nixl", {"ucx_devices": None}),
            ("fabric", {"reserve_bytes": 24 * GB, "compact_host_memory": False}),
        ],
    )
    def test_each_donor_gets_its_transport_options(self, transport, options, tmp_path, monkeypatch):
        _, _, donor_cls = self._add_remote_level(False, tmp_path, monkeypatch, transport)
        # The transport is made from its own options, apart from the donation it reaches.
        donor_cls.transport_cls.assert_called_once_with(**options)
        assert donor_cls.call_args.args[2] is donor_cls.transport_cls.return_value

    def test_target_takes_over_a_donation_started_before_it(self, tmp_path, monkeypatch):
        from tensorrt_llm._torch.pyexecutor.kv_cache import kv_cache_manager_v2

        start_donation = Mock()
        monkeypatch.setattr(
            remote_donor,
            "start_donation",
            (start_donation),
        )
        monkeypatch.setattr(
            kv_cache_manager_v2,
            "RemoteCacheTierConfig",
            (Mock()),
        )
        early = Mock()
        manager = make_host_cache_manager()
        manager._remote_donor = early
        config = RemoteCacheConfig(
            directory=str(tmp_path), level={"size": 4 * GB}, donor={"size": 4 * GB}
        )
        tiers = []
        manager._add_remote_level(config, tiers)
        start_donation.assert_not_called()
        assert manager._remote_donor is early
        assert len(tiers) == 1

    def test_draft_neither_claims_nor_donates(self, tmp_path, monkeypatch):
        manager, tiers, donor_cls = self._add_remote_level(True, tmp_path, monkeypatch)
        assert tiers == []
        donor_cls.assert_not_called()
        assert manager._remote_donor is None


class TestExternalDrafterKvDtype:
    """The draft budget must be charged at the dtype the draft pool is ALLOCATED in.

    ``kv_cache_config.dtype: fp8`` stamps the target's fp8 KV algo onto an
    external drafter's ModelConfig, but the drafter keeps a bf16 pool. The
    allocation path dropped the inherited algo; the cost path did not, so the
    split charged 2880 B/token for a pool costing 5760 and handed the draft
    manager half the tokens the target got.

    The GEN worker then died in ``_prepare_draft_resources`` at ~50% target
    utilization, fatal to every rank: the capacity scheduler admits on the target
    pool alone.
    """

    # MLA drafter: kv_lora_rank 512 + qk_rope_head_dim 64 = 576, kv_factor 1,
    # 5 layers. These are the numbers from the run that exposed the bug.
    DRAFT_LAYERS = 5
    HEAD_DIM = 576
    FP8_SLOPE = DRAFT_LAYERS * HEAD_DIM  # 2880 -- what the split wrongly charged
    BF16_SLOPE = FP8_SLOPE * 2  # 5760 -- what the pool actually costs

    def _creator(self, mocker, fixture_request: pytest.FixtureRequest, draft_quant_config):
        class DraftModelConfig:
            mapping: Mock
            quant_config = draft_quant_config
            sparse_attention_config = None
            pretrained_config = SimpleNamespace(
                num_hidden_layers=TestExternalDrafterKvDtype.DRAFT_LAYERS,
                hidden_size=32,
                num_attention_heads=4,
                num_key_value_heads=1,
                kv_lora_rank=512,
                qk_rope_head_dim=64,
                torch_dtype=None,
            )

            def get_num_attention_layers(self):
                return TestExternalDrafterKvDtype.DRAFT_LAYERS

        # pretrained_config is read on the target (non-draft) cost path by
        # _derive_v2_layer_type_attention_windows. Empty on purpose: with no
        # layer_types it returns None, so the single-window default stands and
        # this test keeps measuring only the draft dtype.
        target_model_config = SimpleNamespace(
            is_encoder_decoder=False, pretrained_config=SimpleNamespace()
        )
        draft_model_config = DraftModelConfig()
        seen_draft_model_configs = []

        original_get_cache_size_per_token = KVCacheManagerV2.get_cache_size_per_token

        def get_cache_size_per_token(model_config, *args, **kwargs):
            if model_config is target_model_config:
                return 0
            seen_draft_model_configs.append(model_config)
            return original_get_cache_size_per_token(model_config, *args, **kwargs)

        mapping = Mapping(enable_attention_dp=True)
        draft_model_config.mapping = mapping
        c = _budget_creator(
            KvCacheConfig(dtype="fp8"),
            mapping=mapping,
            max_num_tokens=8192,
            max_seq_len=16384,
            manager_cls=KVCacheManagerV2,
            target_model_config=target_model_config,
            draft_config=draft_model_config,
            speculative_config=DSparkDecodingConfig(max_draft_len=4),
            is_disagg=True,
        )
        c._is_encoder_decoder = Mock(return_value=False)
        c._should_create_separate_draft_kv_cache = Mock(return_value=True)
        c._get_num_draft_layers = Mock(return_value=self.DRAFT_LAYERS)
        mocker.patch(
            "tensorrt_llm._torch.pyexecutor._util.get_kv_cache_manager_cls",
            return_value=KVCacheManagerV2,
        )
        recorder = _record_token_cost(get_cache_size_per_token)
        recorder.start()
        fixture_request.addfinalizer(recorder.stop)
        return c, draft_model_config, seen_draft_model_configs

    def test_inherited_fp8_kv_algo_is_dropped_from_the_draft_cost(
        self, mocker, request: pytest.FixtureRequest
    ):
        from tensorrt_llm.models.modeling_utils import QuantConfig
        from tensorrt_llm.quantization.mode import QuantAlgo

        # What the args-level kv_cache_config.dtype sync puts on the drafter.
        inherited = QuantConfig(kv_cache_quant_algo=QuantAlgo.FP8)
        assert inherited.quant_mode.has_fp8_kv_cache()
        c, draft_model_config, seen = self._creator(mocker, request, inherited)

        cost = c._get_kv_size_per_token()

        # The draft pool is bf16, so the split must charge bf16 bytes/token.
        assert cost.slope == self.BF16_SLOPE, (
            f"draft charged {cost.slope} B/token; the bf16 pool costs "
            f"{self.BF16_SLOPE}. Charging {self.FP8_SLOPE} gives the draft "
            f"manager half the tokens the target gets."
        )
        assert len(seen) == 1
        assert not seen[0].quant_config.quant_mode.has_fp8_kv_cache()
        # Both cached_property caches must be invalidated, or the
        # draft_kv_config.dtype guard in the allocation path silently no-ops.
        assert not seen[0].quant_config.layer_quant_mode.has_fp8_kv_cache()
        # The drafter's own ModelConfig must not be mutated in place.
        assert draft_model_config.quant_config is inherited
        assert inherited.quant_mode.has_fp8_kv_cache()

    def test_inherited_nvfp4_kv_algo_is_dropped_from_the_draft_cost(
        self, mocker, request: pytest.FixtureRequest
    ):
        """An NVFP4 target's KV algo must not reach a standalone drafter's pool.

        The drafter reads a BF16 pool; an NVFP4 pool sends it to the context
        arena that is dense in max_seq_len.
        """
        from tensorrt_llm.models.modeling_utils import QuantConfig
        from tensorrt_llm.quantization.mode import QuantAlgo

        inherited = QuantConfig(kv_cache_quant_algo=QuantAlgo.NVFP4)
        assert inherited.quant_mode.has_fp4_kv_cache()
        c, draft_model_config, seen = self._creator(mocker, request, inherited)

        cost = c._get_kv_size_per_token()

        assert cost.slope == self.BF16_SLOPE
        assert len(seen) == 1
        assert not seen[0].quant_config.quant_mode.has_fp4_kv_cache()
        assert not seen[0].quant_config.layer_quant_mode.has_fp4_kv_cache()
        assert not c._get_draft_kv_model_config().quant_config.quant_mode.has_fp4_kv_cache()
        assert draft_model_config.quant_config is inherited
        assert inherited.quant_mode.has_fp4_kv_cache()

    def test_cost_and_allocation_paths_agree(self, mocker, request: pytest.FixtureRequest):
        """Both call sites must resolve the draft config through one helper."""
        from tensorrt_llm.models.modeling_utils import QuantConfig
        from tensorrt_llm.quantization.mode import QuantAlgo

        c, _, seen = self._creator(mocker, request, QuantConfig(kv_cache_quant_algo=QuantAlgo.FP8))
        c._get_kv_size_per_token()

        allocation_config = c._get_draft_kv_model_config()
        assert (
            seen[0].quant_config.quant_mode.has_fp8_kv_cache()
            == allocation_config.quant_config.quant_mode.has_fp8_kv_cache()
        )

    def test_non_external_drafter_is_untouched(self, mocker, request: pytest.FixtureRequest):
        """MTP/Eagle3 share the target's layout, so nothing is neutralized."""
        from tensorrt_llm.models.modeling_utils import QuantConfig
        from tensorrt_llm.quantization.mode import QuantAlgo

        inherited = QuantConfig(kv_cache_quant_algo=QuantAlgo.FP8)
        c, draft_model_config, _ = self._creator(mocker, request, inherited)
        # A real non-external config, not a patched predicate:
        # MTP_EAGLE_ONE_MODEL shares the target's KV layout, exactly the case
        # this asserts is untouched. Swapped whole rather than by assigning
        # spec_dec_mode, which MTPDecodingConfig derives from
        # num_nextn_predict_layers and does not accept being set.
        c._speculative_config = MTPDecodingConfig(num_nextn_predict_layers=1, max_draft_len=4)
        assert c._speculative_config.spec_dec_mode == SpeculativeDecodingMode.MTP_EAGLE_ONE_MODEL

        assert c._get_draft_kv_model_config() is draft_model_config


class TestStandaloneDrafterPageSize:
    """A standalone drafter's pool keeps the target's page size only where its kernels accept it.

    The target's tokens_per_block is whatever its attention backend or the
    deployment config chose (FP4 MLA forces 128), and the drafter's block-decode
    kernels need not accept it: trtllm-gen MLA decode takes 32 or 64 only. The
    pool keeps a target page size every drafter kernel accepts and is built with
    the drafter's page size otherwise, and the budget split must charge the same
    one, since per-request quotas round up to whole pages.
    """

    KEPT_AND_REPLACED = [(64, 64), (128, _STANDALONE_DRAFT_TOKENS_PER_BLOCK)]

    def _creator(self, mocker, fixture_request: pytest.FixtureRequest, target_tokens_per_block):
        from tensorrt_llm.models.modeling_utils import QuantConfig

        c, draft_model_config, _ = TestExternalDrafterKvDtype()._creator(
            mocker, fixture_request, QuantConfig()
        )
        c._tokens_per_block = target_tokens_per_block
        # Read by the draft manager-class resolution on both the cost and the
        # allocation path; the resolution itself is not under test here.
        c._cache_transceiver_config = None
        c._max_beam_width = 1
        c._validate_or_fallback_kv_cache_manager_v2 = Mock(side_effect=lambda cls, *_: cls)
        return c, draft_model_config

    @pytest.mark.parametrize(
        "spec_config",
        [DSparkDecodingConfig(max_draft_len=4), DFlashDecodingConfig(max_draft_len=4)],
        ids=["dspark", "dflash"],
    )
    @pytest.mark.parametrize(
        "target_tokens_per_block, draft_tokens_per_block",
        [
            (64, 64),
            (32, 32),
            (128, _STANDALONE_DRAFT_TOKENS_PER_BLOCK),
            (16, _STANDALONE_DRAFT_TOKENS_PER_BLOCK),
        ],
    )
    def test_standalone_drafter_keeps_a_target_page_size_its_kernels_accept(
        self,
        mocker,
        request: pytest.FixtureRequest,
        spec_config,
        target_tokens_per_block,
        draft_tokens_per_block,
    ):
        c, _ = self._creator(mocker, request, target_tokens_per_block)
        c._speculative_config = spec_config
        assert c._get_draft_tokens_per_block() == draft_tokens_per_block

    @pytest.mark.parametrize(
        "spec_config",
        [
            MTPDecodingConfig(num_nextn_predict_layers=1, max_draft_len=4),
            Eagle3DecodingConfig(max_draft_len=4, speculative_model="draft-model"),
        ],
        ids=["mtp", "eagle3"],
    )
    @pytest.mark.parametrize("target_tokens_per_block", [64, 128])
    def test_draft_layers_of_the_target_keep_the_target_page_size(
        self, mocker, request: pytest.FixtureRequest, spec_config, target_tokens_per_block
    ):
        """MTP/Eagle3 draft layers run on the target's attention metadata."""
        c, _ = self._creator(mocker, request, target_tokens_per_block)
        c._speculative_config = spec_config
        assert c._get_draft_tokens_per_block() == target_tokens_per_block

    @pytest.mark.parametrize("target_tokens_per_block, draft_tokens_per_block", KEPT_AND_REPLACED)
    def test_cost_charges_the_draft_page_size(
        self,
        mocker,
        request: pytest.FixtureRequest,
        target_tokens_per_block,
        draft_tokens_per_block,
    ):
        c, _ = self._creator(mocker, request, target_tokens_per_block)
        # The recorder installed by _creator already tracks these calls.
        size_recorder = cast(Mock, KVCacheManagerV2.get_cache_size_per_token)
        bytes_spy = mocker.spy(KVCacheManagerV2, "get_cache_bytes_per_request")
        quota_spy = mocker.spy(KVCacheManagerV2, "get_cache_quota_per_request")

        c._get_draft_cache_cost(
            c._kv_cache_config,
            use_separate_draft_kv_cache=True,
            include_request_cost=True,
        )

        for spy in (size_recorder, bytes_spy, quota_spy):
            assert spy.call_count == 1, spy
            assert spy.call_args.kwargs["tokens_per_block"] == draft_tokens_per_block, spy

    @pytest.mark.parametrize("target_tokens_per_block, draft_tokens_per_block", KEPT_AND_REPLACED)
    def test_allocation_uses_the_page_size_the_cost_charged(
        self,
        mocker,
        request: pytest.FixtureRequest,
        target_tokens_per_block,
        draft_tokens_per_block,
    ):
        c, draft_model_config = self._creator(mocker, request, target_tokens_per_block)
        draft_model_config.sparse_attention_config = None
        c._model_engine.max_cuda_graph_batch_size = 1
        c._skip_est = False
        c._enable_kv_cache_stats = Mock(return_value=False)
        c._execution_stream = None
        c._kv_connector_manager = None
        c._disable_overlap_scheduler = False
        c._joint_kv_cache_reuse = False
        create = mocker.patch("tensorrt_llm._torch.pyexecutor._util._create_kv_cache_manager")
        size_recorder = cast(Mock, KVCacheManagerV2.get_cache_size_per_token)

        c._create_one_model_draft_kv_cache_manager(c._max_seq_len)
        c._get_kv_size_per_token()

        assert create.call_count == 1
        allocated = create.call_args.kwargs["tokens_per_block"]
        assert allocated == draft_tokens_per_block
        assert size_recorder.call_args.kwargs["tokens_per_block"] == allocated


@pytest.mark.parametrize(
    "cp_type,tp,cp,attention_dp,local_tp,shards",
    [
        (CpType.ULYSSES, 2, 2, False, False, 4),
        (CpType.RING, 2, 2, False, False, 2),
        (CpType.HELIX, 2, 2, False, False, 4),
        (CpType.HELIX, 2, 2, True, False, 1),
        (CpType.HELIX, 1, 2, True, False, 2),
        (CpType.HELIX, 2, 2, True, True, 2),
        (None, 2, 1, True, False, 1),
        (None, 2, 1, False, False, 2),
    ],
)
def test_recurrent_state_budget_per_rank(
    cp_type: CpType | None, tp: int, cp: int, attention_dp: bool, local_tp: bool, shards: int
) -> None:
    """The per-rank state budget must account for all shards of one request."""
    from tensorrt_llm._torch.pyexecutor.config_utils import MambaKVCacheParams

    params = MambaKVCacheParams(
        state_size=8,
        conv_kernel=4,
        num_heads=4,
        n_groups=4,
        head_dim=8,
        mamba_layer_mask=[True],
        target_full_attention_layer_mask=[False],
        num_mamba_layers=1,
        num_draft_layers=0,
        dtype=torch.float16,
        mamba_ssm_cache_dtype=None,
    )
    mapping = Mapping(
        world_size=tp * cp,
        tp_size=tp,
        cp_size=cp,
        cp_config={"cp_type": cp_type} if cp_type else None,
        enable_attention_dp=attention_dp,
        helix_adp_local_tp=local_tp,
    )
    assert params.get_states_bytes_per_layer(mapping) * shards == params.get_states_bytes_per_layer(
        Mapping()
    )


class TestInt8RecurrentStatePool:
    """Target-declared recurrent storage reaches validation and memory budgeting."""

    @staticmethod
    def _encoded_target(dtype=None, shape=(260, 128), encoding="test"):
        """A target declaring Qwen3.8-27B's packed storage (260x128 bytes per head).
        Built here: shared code and its tests do not import a target."""
        import torch

        from tensorrt_llm._torch.models.modeling_utils import resolve_recurrent_state_spec
        from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager.common import MambaRole

        target_dtype = torch.int8 if dtype is None else dtype

        @staticmethod
        def get_recurrent_state_spec(pretrained_config, *, quant_config=None):
            spec = resolve_recurrent_state_spec(pretrained_config, quant_config=quant_config)
            if spec is None:
                return None
            return spec.with_plane_storage(
                MambaRole.SSM_STATE,
                per_shard_shape=shape,
                dtype=target_dtype,
                encoding=encoding,
            )

        return type("Target", (), {"get_recurrent_state_spec": get_recurrent_state_spec})

    def test_budget_counts_the_int8_pool_bytes(self) -> None:
        """Qwen3.8-27B's Gated-DeltaNet geometry: 48 value heads of 128x128, 16 key heads."""
        import torch

        from tensorrt_llm._torch.pyexecutor.config_utils import MambaKVCacheParams

        def params(ssm_dtype, storage_shape=None, encoding=None):
            return MambaKVCacheParams(
                state_size=128,
                conv_kernel=4,
                num_heads=48,
                n_groups=16,
                head_dim=128,
                mamba_layer_mask=[True],
                target_full_attention_layer_mask=[False],
                num_mamba_layers=1,
                num_draft_layers=0,
                dtype=torch.bfloat16,
                mamba_ssm_cache_dtype=ssm_dtype,
                ssm_state_encoding=encoding,
                ssm_state_storage_shape=storage_shape,
            )

        conv_bytes = (48 * 128 + 2 * 16 * 128) * (4 - 1) * 2
        mapping = Mapping()
        int8 = params(torch.int8, (260, 128), "test").get_states_bytes_per_layer(mapping)
        assert int8 == conv_bytes + 48 * 260 * 128
        # Twice the bytes of an int8 state plus 4 bytes per row: the bf16 pool's size plus
        # the scales.
        bf16 = params(torch.bfloat16).get_states_bytes_per_layer(mapping)
        assert int8 - bf16 == 48 * 128 * 4
        # A generic int8 tensor does not imply the target's int16-code layout.
        assert params(torch.int8).get_states_bytes_per_layer(mapping) == (
            conv_bytes + 48 * 128 * 128
        )
        for dtype in (torch.float16, torch.float32):
            assert params(dtype).get_states_bytes_per_layer(mapping) == (
                conv_bytes + 48 * 128 * 128 * dtype.itemsize
            )

    @staticmethod
    def _model_config(target):
        import torch

        return SimpleNamespace(
            pretrained_config=SimpleNamespace(
                architectures=["Qwen3_5ForCausalLM"],
                model_type="qwen3_5_text",
                num_hidden_layers=2,
                layer_types=["linear_attention", "full_attention"],
                linear_num_key_heads=16,
                linear_num_value_heads=48,
                linear_key_head_dim=128,
                linear_value_head_dim=128,
                linear_conv_kernel_dim=4,
                torch_dtype=torch.bfloat16,
            ),
            torch_dtype=torch.bfloat16,
            modeling_v2_target=target,
            quant_config=SimpleNamespace(),
        )

    def test_int8_is_refused_without_a_modeling_v2_target(self) -> None:
        from tensorrt_llm._torch.pyexecutor.model_loader import (
            validate_and_set_mamba_ssm_cache_dtype,
        )

        config = self._model_config(target=None)
        with pytest.raises(ValueError, match="declare an encoded recurrent-state plane"):
            validate_and_set_mamba_ssm_cache_dtype(config, "int8")
        assert getattr(config.quant_config, "mamba_ssm_cache_dtype", None) is None
        # Other dtypes are unaffected.
        validate_and_set_mamba_ssm_cache_dtype(config, "bfloat16")

    @pytest.mark.parametrize(
        "target",
        [
            type("UnrelatedTarget", (), {}),
            type(
                "DecliningTarget",
                (),
                {
                    "get_recurrent_state_spec": staticmethod(
                        lambda pretrained_config, *, quant_config=None: None
                    )
                },
            ),
        ],
    )
    def test_int8_is_refused_for_an_unsupported_target(self, target) -> None:
        from tensorrt_llm._torch.pyexecutor.model_loader import (
            validate_and_set_mamba_ssm_cache_dtype,
        )

        with pytest.raises(ValueError, match="declare an encoded recurrent-state plane"):
            validate_and_set_mamba_ssm_cache_dtype(self._model_config(target), "int8")

    def test_int8_is_accepted_when_the_selected_target_declares_encoding(self) -> None:
        import torch

        from tensorrt_llm._torch.models.modeling_utils import get_model_config_recurrent_state_spec
        from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager.common import MambaRole
        from tensorrt_llm._torch.pyexecutor.model_loader import (
            validate_and_set_mamba_ssm_cache_dtype,
        )

        config = self._model_config(target=self._encoded_target())
        validate_and_set_mamba_ssm_cache_dtype(config, "int8")
        assert config.quant_config.mamba_ssm_cache_dtype == torch.int8
        spec = get_model_config_recurrent_state_spec(config)
        assert spec is not None
        ssm_plane = spec.planes_for_role(MambaRole.SSM_STATE)[0]
        assert ssm_plane.dtype == torch.int8
        assert ssm_plane.shape == (48, 260, 128)
        assert ssm_plane.logical_shape == (48, 128, 128)
        assert ssm_plane.encoding == "test"

    def test_loader_accepts_a_frozen_model_config(self) -> None:
        """`ModelConfig.from_pretrained` returns a frozen config, and the layer-wise
        benchmarks' `Runner.create_kv_cache_manager` passes it straight to the loader."""
        import torch

        from tensorrt_llm._torch.model_config import ModelConfig
        from tensorrt_llm._torch.pyexecutor.model_loader import (
            validate_and_set_mamba_ssm_cache_dtype,
        )

        config = ModelConfig(
            pretrained_config=SimpleNamespace(model_type="qwen3_next", torch_dtype=torch.bfloat16)
        )
        config._frozen = True
        validate_and_set_mamba_ssm_cache_dtype(config, "auto")
        assert config.quant_config.mamba_ssm_cache_dtype == torch.bfloat16
        validate_and_set_mamba_ssm_cache_dtype(config, "float32")
        assert config.quant_config.mamba_ssm_cache_dtype == torch.float32

    def test_loader_rejects_a_declaration_with_the_wrong_storage_dtype(self) -> None:
        import torch

        from tensorrt_llm._torch.pyexecutor.model_loader import (
            validate_and_set_mamba_ssm_cache_dtype,
        )

        target = self._encoded_target(dtype=torch.float32)
        config = self._model_config(target)
        config.quant_config.mamba_ssm_cache_dtype = torch.float32
        with pytest.raises(ValueError, match="plane dtype"):
            validate_and_set_mamba_ssm_cache_dtype(config, "int8")
        assert config.quant_config.mamba_ssm_cache_dtype == torch.float32

    def test_the_legacy_python_manager_refuses_int8(self) -> None:
        """Only the V2 hybrid manager lays out the int8 pool; the guard runs before any
        allocation."""
        import torch

        from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager import (
            PythonMambaCacheManager,
        )

        with pytest.raises(NotImplementedError, match="only by the V2 Mamba cache manager"):
            PythonMambaCacheManager(
                d_state=128,
                d_conv=4,
                num_heads=48,
                n_groups=16,
                head_dim=128,
                num_layers=1,
                max_batch_size=1,
                spec_state_size=0,
                mapping=Mapping(),
                dtype=torch.bfloat16,
                ssm_cache_dtype=torch.int8,
            )


def _v2_model_config(num_layers=24, layer_types=None, sliding_window=None):
    """Minimal model config the V2 static estimators accept."""
    pretrained = SimpleNamespace(
        num_hidden_layers=num_layers,
        hidden_size=2880,
        num_attention_heads=64,
        num_key_value_heads=8,
        head_dim=64,
    )
    if layer_types is not None:
        pretrained.layer_types = layer_types
    if sliding_window is not None:
        pretrained.sliding_window = sliding_window
    return SimpleNamespace(
        is_encoder_decoder=False,
        quant_config=None,
        pretrained_config=pretrained,
        get_num_attention_layers=lambda: num_layers,
    )


def _v2_mapping():
    return Mapping(world_size=2, tp_size=2)


class TestCacheBytesPerRequest:
    """KVCacheManagerV2.get_cache_bytes_per_request estimates per-request spend."""

    # kv_factor(2) * head_dim(64) * kv heads(8) / tp(2) * 2 bytes (no quant)
    LAYER_BYTES = 1024
    TPB = 64
    MSL = 65536

    @staticmethod
    def _window_tokens(window, headroom, tpb=64):
        return (math.ceil((window + headroom - 2) / tpb) + 1) * tpb

    @staticmethod
    def _full_tokens(msl, headroom, tpb=64):
        return math.ceil((msl + headroom) / tpb) * tpb

    def _call(self, model_config, **kwargs):
        args = dict(
            tokens_per_block=self.TPB,
            kv_cache_config=KvCacheConfig(enable_block_reuse=False),
            max_seq_len=self.MSL,
            spec_config=None,
        )
        args.update(kwargs)
        return KVCacheManagerV2.get_cache_bytes_per_request(model_config, _v2_mapping(), **args)

    def test_explicit_windows_are_intercept_covered(self):
        """Configured windows are charged as fixed per-request retention in
        the affine intercept (``get_cache_size_per_token``), which the budget
        split reserves up front. The slope-funded estimate must not count
        that retention again: only the growing full-attention layers remain."""
        from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
            BASE_GENERATION_TOKEN_COUNT,
        )

        bytes_per_request = self._call(
            _v2_model_config(),
            kv_cache_config=KvCacheConfig(
                enable_block_reuse=False, max_attention_window=[128, self.MSL]
            ),
        )
        headroom = BASE_GENERATION_TOKEN_COUNT
        expected = 12 * self.LAYER_BYTES * self._full_tokens(self.MSL, headroom)
        assert bytes_per_request == expected

    def test_fully_window_covered_target_reports_zero(self):
        """Every layer windowed and intercept-covered: the target spends
        nothing per request from the slope budget. Zero is a valid weight,
        not a decline."""
        bytes_per_request = self._call(
            _v2_model_config(),
            kv_cache_config=KvCacheConfig(enable_block_reuse=False, max_attention_window=[128]),
        )
        assert bytes_per_request == 0

    def test_windows_derive_from_layer_types_like_runtime_creation(self):
        """No config windows, but the model schedule bounds runtime retention."""
        from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
            BASE_GENERATION_TOKEN_COUNT,
        )

        bytes_per_request = self._call(
            _v2_model_config(
                layer_types=["sliding_attention", "full_attention"] * 12,
                sliding_window=512,
            )
        )
        headroom = BASE_GENERATION_TOKEN_COUNT
        expected = 12 * self.LAYER_BYTES * self._window_tokens(512, headroom) + (
            12 * self.LAYER_BYTES * self._full_tokens(self.MSL, headroom)
        )
        assert bytes_per_request == expected

    def test_draft_mirrors_are_budgeted_full_length(self):
        """The drafter's own windows must not bound the estimate: every draft
        mirror is reserved at the request's full context length."""
        from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
            BASE_GENERATION_TOKEN_COUNT,
        )

        bytes_per_request = self._call(
            _v2_model_config(
                layer_types=["sliding_attention", "full_attention"] * 12,
                sliding_window=512,
            ),
            is_draft=True,
        )
        headroom = BASE_GENERATION_TOKEN_COUNT
        expected = 24 * self.LAYER_BYTES * self._full_tokens(self.MSL, headroom)
        assert bytes_per_request == expected

    def test_draft_subtracts_intercept_covered_window_retention(self):
        """A draft with configured windows still mirrors full-length, but its
        affine intercept already reserves the windowed retention; only the
        growth beyond the window is slope-funded."""
        from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
            BASE_GENERATION_TOKEN_COUNT,
        )

        bytes_per_request = self._call(
            _v2_model_config(),
            kv_cache_config=KvCacheConfig(
                enable_block_reuse=False, max_attention_window=[128, self.MSL]
            ),
            is_draft=True,
        )
        headroom = BASE_GENERATION_TOKEN_COUNT
        full = self._full_tokens(self.MSL, headroom)
        expected = 12 * self.LAYER_BYTES * (full - self._window_tokens(128, headroom)) + (
            12 * self.LAYER_BYTES * full
        )
        assert bytes_per_request == expected

    def test_uniform_full_attention_declines(self):
        """Per-request spend proportional to the slope reports None so the
        split keeps its per-token weighting."""
        assert self._call(_v2_model_config()) is None

    def test_unknown_max_seq_len_declines(self):
        assert (
            self._call(
                _v2_model_config(
                    layer_types=["sliding_attention", "full_attention"] * 12,
                    sliding_window=512,
                ),
                max_seq_len=None,
            )
            is None
        )

    def test_hybrid_attention_layer_subset_declines(self):
        """Hybrid recurrent/attention models (e.g. a MambaHybridCacheManagerV2
        target) decline before touching the pp partition: the static component
        helper has no hybrid layer mask, so its attention-only layer count
        cannot be distributed over the full-model partition."""
        model_config = _v2_model_config(
            layer_types=["sliding_attention", "full_attention"] * 12,
            sliding_window=512,
        )
        # 12 attention layers among 24 hidden layers.
        model_config.get_num_attention_layers = lambda: 12
        mapping = _v2_mapping()
        # An explicit pp_partition posture: distributing a layer count that
        # does not sum to the partition raises. The decline must come first.
        mapping.pp_layers = Mock(side_effect=ValueError)
        assert (
            KVCacheManagerV2.get_cache_bytes_per_request(
                model_config,
                mapping,
                tokens_per_block=self.TPB,
                kv_cache_config=KvCacheConfig(enable_block_reuse=False),
                max_seq_len=self.MSL,
                spec_config=None,
            )
            is None
        )


class TestCacheQuotaPerRequest:
    """get_cache_quota_per_request mirrors the allocator's one-request floor."""

    TPB = 64
    MSL = 65536

    def _call(self, model_config, **kwargs):
        args = dict(
            num_layers=1,
            tokens_per_block=self.TPB,
            kv_cache_config=KvCacheConfig(enable_block_reuse=False, avg_seq_len=8192),
            max_seq_len=self.MSL,
            spec_config=None,
            is_draft=True,
        )
        args.update(kwargs)
        return KVCacheManagerV2.get_cache_quota_per_request(model_config, _v2_mapping(), **args)

    def test_floor_includes_resume_headroom_and_granularity(self):
        """One 1024 B/token draft mirror at 65536 tokens pins 64.0625 MiB of
        usable pages, but the allocator scales the slot floor by
        1 / float32(0.95) (1025 -> 1079 blocks, 67.4375 MiB) and rounds the
        pool up to the 2 MiB allocation granularity: it insists on 68 MiB."""
        assert self._call(_v2_model_config(num_layers=1)) == 68 * (1 << 20)

    @pytest.mark.parametrize(
        "num_key_value_heads",
        [3, [2, 4]],
        ids=["scalar-kv-heads", "per-layer-kv-heads"],
    )
    def test_head_count_representation_preserves_quota_floor(
        self, num_key_value_heads: int | list[int]
    ) -> None:
        mapping = Mapping(world_size=2, tp_size=2)
        model_config = ModelConfig(
            mapping=mapping,
            pretrained_config=PretrainedConfig(
                num_hidden_layers=2,
                hidden_size=512,
                num_attention_heads=8,
                num_key_value_heads=num_key_value_heads,
                head_dim=64,
            ),
        )
        assert KVCacheManagerV2.get_cache_quota_per_request(
            model_config,
            mapping,
            num_layers=2,
            tokens_per_block=self.TPB,
            kv_cache_config=KvCacheConfig(enable_block_reuse=False, avg_seq_len=8192),
            max_seq_len=self.MSL,
            is_draft=True,
        ) == 52 * (1 << 20)

    def test_declines_without_runtime_constraints(self):
        """No avg_seq_len (or an explicit pool_ratio) means the runtime builds
        no capacity constraints, so there is no allocator floor to reserve."""
        assert (
            self._call(
                _v2_model_config(num_layers=1),
                kv_cache_config=KvCacheConfig(enable_block_reuse=False),
            )
            is None
        )
        assert (
            self._call(
                _v2_model_config(num_layers=1),
                kv_cache_config=KvCacheConfig(
                    enable_block_reuse=False, avg_seq_len=8192, pool_ratio=[1.0]
                ),
            )
            is None
        )

    def test_unknown_max_seq_len_declines(self):
        assert self._call(_v2_model_config(num_layers=1), max_seq_len=None) is None


class TestPerRequestWeightedSplit:
    """The GPU budget split weighs managers by per-request spend when known."""

    def _creator(self, total, *, target, draft, max_batch_size=1 << 20):
        c = _make_creator(
            max_gpu_total_bytes=total,
            total_kv_per_token=target.slope + draft.slope,
            target_kv_per_token=target.slope,
        )
        c._max_batch_size = max_batch_size
        c._kv_cache_manager_cls.get_cache_size_per_token = Mock(
            return_value=(target.slope, target.intercept)
        )
        c._kv_cache_manager_cls.get_cache_bytes_per_request = Mock(
            return_value=target.bytes_per_request
        )
        c._kv_cache_manager_cls.get_cache_quota_per_request = Mock(
            return_value=target.quota_per_request
        )
        c._get_draft_cache_cost = Mock(return_value=draft)
        return c

    def test_per_request_weighting_overrides_slope_split(self):
        c = self._creator(
            1_000,
            target=CacheCost(slope=80, bytes_per_request=400),
            draft=CacheCost(slope=20, bytes_per_request=600),
        )

        target_config, draft_config = c._split_kv_cache_budget_for_draft("max_gpu_total_bytes")

        # Slope weighting would give the draft 200; per-request spend says the
        # draft pool empties three times as fast per request.
        assert draft_config.max_gpu_total_bytes == 600
        assert target_config.max_gpu_total_bytes == 400

    def test_draft_share_capped_at_max_batch_size_mirrors(self):
        c = self._creator(
            1_000,
            target=CacheCost(slope=80, bytes_per_request=400),
            draft=CacheCost(slope=20, bytes_per_request=300),
            max_batch_size=1,
        )

        target_config, draft_config = c._split_kv_cache_budget_for_draft("max_gpu_total_bytes")

        # Weighted share would be 1000 * 300 // 700 = 428, but the pool can
        # never hold more than max_batch_size full-length mirrors.
        assert draft_config.max_gpu_total_bytes == 300
        assert target_config.max_gpu_total_bytes == 700

    def test_cap_uses_allocator_quota_per_mirror(self):
        """At batch size 1 a 64.0625 MiB usable mirror estimate must be capped
        at the 68 MiB quota the allocator enforces for one request (slot floor
        scaled by 1/0.95, pool rounded to the 2 MiB granularity). Capping at
        the usable bytes hands the 3.9 MiB difference to the target, and the
        allocator then raises the draft pool past the split's assignment."""
        mirror_bytes = 67_174_400  # 64.0625 MiB of usable mirror pages
        mirror_quota = 71_303_168  # 68 MiB allocator floor for one mirror
        c = self._creator(
            10 * GB,
            target=CacheCost(slope=80, bytes_per_request=10 * GB),
            draft=CacheCost(
                slope=20, bytes_per_request=mirror_bytes, quota_per_request=mirror_quota
            ),
            max_batch_size=1,
        )

        target_config, draft_config = c._split_kv_cache_budget_for_draft("max_gpu_total_bytes")

        assert draft_config.max_gpu_total_bytes == mirror_quota
        assert target_config.max_gpu_total_bytes == 10 * GB - mirror_quota

    def test_draft_share_floored_at_allocator_minimum(self):
        """A weighted share below the one-request allocator floor is raised to
        it: the allocator takes that much at construction regardless of the
        split, so a smaller assignment silently overcommits the target."""
        c = self._creator(
            1_000,
            target=CacheCost(slope=80, bytes_per_request=900),
            draft=CacheCost(slope=20, bytes_per_request=100, quota_per_request=300),
        )

        target_config, draft_config = c._split_kv_cache_budget_for_draft("max_gpu_total_bytes")

        # Weighted share would be 1000 * 100 // 1000 = 100.
        assert draft_config.max_gpu_total_bytes == 300
        assert target_config.max_gpu_total_bytes == 700

    def test_floor_exceeding_slope_budget_is_infeasible(self):
        """The floor must never push the target below its intercept. If even
        one mirror's allocator quota does not fit after both intercepts, the
        allocator will overrun the budget regardless of the split, so the GPU
        split fails fast exactly like an unfundable fixed cost."""
        c = self._creator(
            1_000,
            target=CacheCost(slope=80, intercept=400, bytes_per_request=900),
            draft=CacheCost(slope=20, bytes_per_request=100, quota_per_request=700),
        )

        # The slope budget is 1000 - 400 = 600, below the 700-byte one-mirror
        # quota. Flooring anyway would hand the draft 700 and the target 300,
        # below its 400-byte intercept.
        with pytest.raises(RuntimeError, match="insufficient"):
            c._split_kv_cache_budget_for_draft("max_gpu_total_bytes")

    def test_draft_gpu_budget_cap_moves_the_excess_to_the_target(self, monkeypatch):
        """TLLM_DRAFT_KV_GPU_BUDGET_GIB caps the draft's GPU share (above its
        intercept) and hands the rest of the budget to the target."""
        monkeypatch.setenv("TLLM_DRAFT_KV_GPU_BUDGET_GIB", "1.5")
        c = self._creator(
            10 * GB,
            target=CacheCost(slope=80, intercept=GB, bytes_per_request=GB),
            draft=CacheCost(slope=20, intercept=GB // 2, bytes_per_request=GB),
        )

        target_config, draft_config = c._split_kv_cache_budget_for_draft("max_gpu_total_bytes")

        assert draft_config.max_gpu_total_bytes == GB // 2 + 3 * GB // 2
        assert target_config.max_gpu_total_bytes == 10 * GB - 2 * GB

    def test_draft_gpu_budget_cap_keeps_the_allocator_floor(self, monkeypatch):
        """The cap never goes below the draft's one-request allocator quota."""
        monkeypatch.setenv("TLLM_DRAFT_KV_GPU_BUDGET_GIB", "0.5")
        c = self._creator(
            10 * GB,
            target=CacheCost(slope=80, bytes_per_request=GB),
            draft=CacheCost(slope=20, bytes_per_request=GB, quota_per_request=2 * GB),
        )

        target_config, draft_config = c._split_kv_cache_budget_for_draft("max_gpu_total_bytes")

        assert draft_config.max_gpu_total_bytes == 2 * GB
        assert target_config.max_gpu_total_bytes == 8 * GB

    @pytest.mark.parametrize(
        "value, match",
        [
            ("abc", "must be a number"),
            ("0", "must be positive"),
            ("-1", "must be positive"),
            ("nan", "must be positive"),
        ],
    )
    def test_draft_gpu_budget_cap_rejects_invalid_values(self, monkeypatch, value, match):
        """A malformed or non-positive cap fails with the variable's name instead
        of leaving the draft a zero or negative slope budget."""
        monkeypatch.setenv("TLLM_DRAFT_KV_GPU_BUDGET_GIB", value)
        c = self._creator(
            10 * GB,
            target=CacheCost(slope=80, bytes_per_request=GB),
            draft=CacheCost(slope=20, bytes_per_request=GB),
        )

        with pytest.raises(ValueError, match=f"TLLM_DRAFT_KV_GPU_BUDGET_GIB {match}"):
            c._split_kv_cache_budget_for_draft("max_gpu_total_bytes")

    def test_draft_gpu_budget_cap_ignores_offload_budgets(self, monkeypatch):
        """The cap applies to the GPU budget only."""
        monkeypatch.setenv("TLLM_DRAFT_KV_GPU_BUDGET_GIB", "0")
        c = _make_creator(max_gpu_total_bytes=1_000, host_cache_size=1_000)

        target_config, draft_config = c._split_kv_cache_budget_for_draft("host_cache_size")

        assert draft_config.host_cache_size == 200
        assert target_config.host_cache_size == 800

    def test_fully_covered_target_weight_hands_slope_budget_to_draft(self):
        """A target whose entire retention is intercept-funded reports a zero
        slope-funded weight: the draft takes the remainder, still capped at
        max_batch_size mirrors."""
        c = self._creator(
            1_000,
            target=CacheCost(slope=80, bytes_per_request=0),
            draft=CacheCost(slope=20, bytes_per_request=100),
            max_batch_size=3,
        )

        target_config, draft_config = c._split_kv_cache_budget_for_draft("max_gpu_total_bytes")

        assert draft_config.max_gpu_total_bytes == 300
        assert target_config.max_gpu_total_bytes == 700

    def test_missing_request_cost_falls_back_to_slope_weighting(self):
        c = self._creator(
            10 * GB,
            target=CacheCost(slope=80),
            draft=CacheCost(slope=20, bytes_per_request=600),
        )
        c._kv_cache_manager_cls.get_cache_bytes_per_request = Mock(return_value=None)

        target_config, draft_config = c._split_kv_cache_budget_for_draft("max_gpu_total_bytes")

        assert target_config.max_gpu_total_bytes == 8 * GB
        assert draft_config.max_gpu_total_bytes == 2 * GB

    def test_offload_budget_keeps_slope_weighting(self):
        """Only the GPU pool caps live concurrency; offload tiers keep the
        per-token proportional split."""
        c = self._creator(
            0,
            target=CacheCost(slope=80, bytes_per_request=400),
            draft=CacheCost(slope=20, bytes_per_request=600),
        )
        c._kv_cache_config.max_gpu_total_bytes = 0
        c._kv_cache_config.host_cache_size = 1_000

        target_config, draft_config = c._split_kv_cache_budget_for_draft("host_cache_size")

        assert target_config.host_cache_size == 800
        assert draft_config.host_cache_size == 200

    def test_vswa_target_with_full_length_draft_mirrors_end_to_end(self, mocker):
        """A windowed target + full-length draft mirrors through the full split.

        The creator derives the layer_types windows into the config, so the
        affine costing charges the sliding layers' retention as fixed
        per-request cost in the intercept, which the split reserves up front.
        The per-request weights therefore count only slope-funded growth
        (slope times the block-rounded full sequence for both managers), and
        the split admits the same worst-case request count in both pools.
        """
        recorded = {}

        original_get_cache_size_per_token = KVCacheManagerV2.get_cache_size_per_token
        original_get_cache_bytes_per_request = KVCacheManagerV2.get_cache_bytes_per_request

        def get_cache_size_per_token(model_config, mapping, *args, **kwargs):
            key = "draft_token" if kwargs.get("is_draft") else "target_token"
            recorded[key] = original_get_cache_size_per_token(
                model_config, mapping, *args, **kwargs
            )
            return recorded[key]

        def get_cache_bytes_per_request(model_config, mapping, *args, **kwargs):
            key = "draft_req" if kwargs.get("is_draft") else "target_req"
            recorded[key] = original_get_cache_bytes_per_request(
                model_config, mapping, *args, **kwargs
            )
            return recorded[key]

        max_seq_len = 65536
        total_budget = 40 * GB
        c = _make_creator(max_gpu_total_bytes=total_budget)
        del c._get_draft_cache_cost
        c._kv_cache_config.enable_block_reuse = False
        # No max_attention_window override: like the measured posture, the
        # windows exist only in the model's layer_types schedule. Both the
        # affine costing (via _derive_v2_layer_type_attention_windows) and the
        # per-request estimate derive them from there.
        c._kv_cache_manager_cls = KVCacheManagerV2
        c._max_seq_len = max_seq_len
        c._max_batch_size = 256
        c._max_num_tokens = 8192
        c._max_beam_width = 1
        c._mapping = _v2_mapping()
        c._speculative_config = SimpleNamespace(
            spec_dec_mode=SpeculativeDecodingMode.EAGLE3_ONE_MODEL,
            max_draft_len=3,
            max_total_draft_tokens=3,
            tokens_per_gen_step=4,
            use_dynamic_tree=False,
            _use_shared_kv_cache=False,
        )
        c._model_engine.model.model_config = SimpleNamespace(
            is_encoder_decoder=False,
            quant_config=None,
            pretrained_config=SimpleNamespace(
                num_hidden_layers=24,
                hidden_size=2880,
                num_attention_heads=64,
                num_key_value_heads=8,
                head_dim=64,
                layer_types=["sliding_attention", "full_attention"] * 12,
                sliding_window=2048,
            ),
            get_num_attention_layers=lambda: 24,
        )
        c._get_effective_draft_config = Mock(
            return_value=SimpleNamespace(
                quant_config=None,
                sparse_attention_config=None,
                pretrained_config=SimpleNamespace(
                    num_hidden_layers=1,
                    hidden_size=2880,
                    num_attention_heads=64,
                    num_key_value_heads=4,
                    head_dim=64,
                ),
            )
        )
        c._get_num_draft_layers = Mock(return_value=1)
        # The draft manager class is resolved from the draft config via
        # get_kv_cache_manager_cls; route it through the recorder too.
        mocker.patch(
            "tensorrt_llm._torch.pyexecutor._util.get_kv_cache_manager_cls",
            autospec=True,
            return_value=KVCacheManagerV2,
        )

        with (
            _record_token_cost(get_cache_size_per_token),
            _record_request_cost(get_cache_bytes_per_request),
        ):
            target_config, draft_config = c._split_kv_cache_budget_for_draft("max_gpu_total_bytes")

        assert draft_config is not None
        assert target_config.max_gpu_total_bytes + draft_config.max_gpu_total_bytes == total_budget

        target_req = recorded["target_req"]
        draft_req = recorded["draft_req"]
        assert target_req is not None and draft_req is not None
        target_slope, target_intercept = recorded["target_token"]
        draft_slope, draft_intercept = recorded["draft_token"]
        slope_budget = total_budget - target_intercept - draft_intercept
        expected_draft_share = min(
            slope_budget * draft_req // (target_req + draft_req),
            c._max_batch_size * draft_req,
        )
        assert draft_config.max_gpu_total_bytes == draft_intercept + expected_draft_share

        # The sliding layers' retention lives in target_intercept (reserved up
        # front), not in the weights: both per-request weights are exactly the
        # slope-funded growth, slope times the shared block-rounded full
        # sequence. Counting the intercept-funded retention again in
        # target_req would shrink the draft share below equal admission (the
        # double-count this test pins down).
        full_tokens = draft_req // draft_slope
        assert draft_req == draft_slope * full_tokens
        assert target_req == target_slope * full_tokens
        target_requests = (target_config.max_gpu_total_bytes - target_intercept) // target_req
        draft_requests = (draft_config.max_gpu_total_bytes - draft_intercept) // draft_req
        assert abs(target_requests - draft_requests) <= 1

    def test_static_vswa_target_split_equalizes_admitted_requests(self, mocker):
        """23 sliding (8K window) + 1 full target layer, statically configured
        windows, one-layer full-length draft mirrors.

        The target intercept reserves the sliding retention for max_batch_size
        requests before the remainder is weighted. With both slope-funded
        per-request costs at one full-length layer (64.0625 MiB), the draft's
        fair share of a ~3.98 GiB remainder is half: 1.99 GiB, 31 full-length
        mirrors, matching the 31 requests the target's half admits. Counting
        the already-reserved sliding retention again in the target weight
        would hand the draft only ~0.81 GiB (12 mirrors) while the matching
        surplus idles in the target pool.
        """
        recorded = {}

        original_get_cache_size_per_token = KVCacheManagerV2.get_cache_size_per_token
        original_get_cache_bytes_per_request = KVCacheManagerV2.get_cache_bytes_per_request

        def get_cache_size_per_token(model_config, mapping, *args, **kwargs):
            key = "draft_token" if kwargs.get("is_draft") else "target_token"
            recorded[key] = original_get_cache_size_per_token(
                model_config, mapping, *args, **kwargs
            )
            return recorded[key]

        def get_cache_bytes_per_request(model_config, mapping, *args, **kwargs):
            key = "draft_req" if kwargs.get("is_draft") else "target_req"
            recorded[key] = original_get_cache_bytes_per_request(
                model_config, mapping, *args, **kwargs
            )
            return recorded[key]

        max_seq_len = 65536
        mirror_bytes = 67_174_400  # 1025 blocks * 64 tokens * 1024 B/token
        slope_budget = 4_273_000_000
        c = _make_creator(max_gpu_total_bytes=0)
        del c._get_draft_cache_cost
        c._kv_cache_config.enable_block_reuse = False
        c._kv_cache_config.max_attention_window = [8192] * 23 + [max_seq_len]
        c._kv_cache_manager_cls = KVCacheManagerV2
        c._max_seq_len = max_seq_len
        c._max_batch_size = 64
        c._max_num_tokens = 8192
        c._max_beam_width = 1
        c._mapping = _v2_mapping()
        c._speculative_config = SimpleNamespace(
            spec_dec_mode=SpeculativeDecodingMode.EAGLE3_ONE_MODEL,
            max_draft_len=3,
            max_total_draft_tokens=3,
            tokens_per_gen_step=4,
            use_dynamic_tree=False,
            _use_shared_kv_cache=False,
        )
        target_model_config = SimpleNamespace(
            is_encoder_decoder=False,
            quant_config=None,
            pretrained_config=SimpleNamespace(
                num_hidden_layers=24,
                hidden_size=2880,
                num_attention_heads=64,
                num_key_value_heads=8,
                head_dim=64,
            ),
            get_num_attention_layers=lambda: 24,
        )
        c._model_engine.model.model_config = target_model_config
        c._get_effective_draft_config = Mock(
            return_value=SimpleNamespace(
                quant_config=None,
                sparse_attention_config=None,
                pretrained_config=SimpleNamespace(
                    num_hidden_layers=1,
                    hidden_size=2880,
                    num_attention_heads=64,
                    num_key_value_heads=8,
                    head_dim=64,
                ),
            )
        )
        c._get_num_draft_layers = Mock(return_value=1)
        mocker.patch(
            "tensorrt_llm._torch.pyexecutor._util.get_kv_cache_manager_cls",
            autospec=True,
            return_value=KVCacheManagerV2,
        )
        # Size the budget so exactly slope_budget remains after the reserved
        # intercepts (the draft is a plain full-attention layer: intercept 0).
        _, target_intercept = KVCacheManagerV2.get_cache_size_per_token(
            (target_model_config),
            _v2_mapping(),
            tokens_per_block=64,
            max_seq_len=max_seq_len,
            max_batch_size=c._max_batch_size,
            max_num_tokens=c._max_num_tokens,
            kv_cache_config=c._kv_cache_config,
            spec_config=c._speculative_config,
        )
        total_budget = target_intercept + slope_budget
        c._kv_cache_config.max_gpu_total_bytes = total_budget

        with (
            _record_token_cost(get_cache_size_per_token),
            _record_request_cost(get_cache_bytes_per_request),
        ):
            target_config, draft_config = c._split_kv_cache_budget_for_draft("max_gpu_total_bytes")

        assert target_config.max_gpu_total_bytes + draft_config.max_gpu_total_bytes == total_budget
        _, draft_intercept = recorded["draft_token"]
        assert draft_intercept == 0
        # Both slope-funded per-request costs are one full-length 1024 B/token
        # layer: the target's 23 sliding windows are intercept-covered.
        assert recorded["draft_req"] == mirror_bytes
        assert recorded["target_req"] == mirror_bytes
        assert draft_config.max_gpu_total_bytes == slope_budget // 2
        draft_requests = draft_config.max_gpu_total_bytes // mirror_bytes
        target_requests = (target_config.max_gpu_total_bytes - target_intercept) // mirror_bytes
        assert draft_requests == 31
        assert target_requests == 31


class TestGraphCaptureConcurrencyWarning:
    """Every real build warns when admitted decode concurrency outruns the
    range covered by captured CUDA graphs.

    Coverage: with padding, up to the largest capture; without, only the
    dense {1..n} prefix (a ragged batch must match a capture exactly).
    """

    # The default no-padding capture set for max_batch_size=256:
    # every batch in 1..32 is exactly captured, above that only sparse sizes.
    NO_PADDING_SIZES_256 = list(range(1, 32)) + [32, 64, 128, 256]

    def _creator(self, *, capture_sizes, padding, total=1_000, max_batch_size=100):
        # The scheduler max_batch_size is the admissible-concurrency ceiling
        # the check sees.
        c = _make_creator(max_gpu_total_bytes=total)
        c._max_batch_size = max_batch_size
        c._model_engine.cuda_graph_batch_sizes = capture_sizes
        c._model_engine.cuda_graph_padding_enabled = padding
        return c

    def _warnings(self, mocker, c):
        from tensorrt_llm._torch.pyexecutor import _util

        warning = mocker.patch.object(_util.logger, "warning")
        c._warn_if_admitted_concurrency_outruns_graph_capture()
        return [
            call.args[0]
            for call in warning.call_args_list
            if "captured CUDA graphs" in call.args[0]
        ]

    def test_warns_when_admitted_concurrency_outruns_capture(self, mocker):
        # max_batch_size admits 100 concurrent decode requests, far above
        # the dense 32-batch coverage (100 > 1.5 * 32).
        c = self._creator(capture_sizes=list(range(1, 33)), padding=False)

        messages = self._warnings(mocker, c)

        assert len(messages) == 1
        # The warning must name the remedies and the actual coverage limit.
        assert "cuda_graph_config.max_batch_size" in messages[0]
        assert "cuda_graph_config.batch_sizes" in messages[0]
        assert "cuda_graph_config.enable_padding" in messages[0]
        assert "lower max_batch_size" in messages[0]
        assert "~100" in messages[0]
        assert "up to 32" in messages[0]

    def test_raising_capture_max_without_padding_still_warns(self, mocker):
        # The measured trap: capturing up to 256 with padding off leaves a
        # ragged 86-request decode batch eager, because only {1..32} is
        # densely covered. Raising max_batch_size alone is not a remedy.
        c = self._creator(capture_sizes=self.NO_PADDING_SIZES_256, padding=False)

        messages = self._warnings(mocker, c)

        assert len(messages) == 1
        assert "up to 32" in messages[0]
        assert "largest capture 256" in messages[0]

    def test_no_warning_when_padded_capture_covers_admitted_batch(self, mocker):
        # Same 100-request ceiling; padding rounds any batch up to a
        # captured size, so coverage extends to the largest capture (256).
        c = self._creator(capture_sizes=self.NO_PADDING_SIZES_256, padding=True)

        assert self._warnings(mocker, c) == []

    def test_no_warning_when_scheduler_caps_below_capture(self, mocker):
        # max_batch_size 32 bounds admission at the covered range, so
        # nothing runs eager.
        c = self._creator(capture_sizes=list(range(1, 33)), padding=False, max_batch_size=32)

        assert self._warnings(mocker, c) == []

    def test_no_warning_at_the_warn_factor_boundary(self, mocker):
        # 48 == 1.5 * 32 sits exactly on the threshold; the check warns only
        # strictly above it.
        c = self._creator(capture_sizes=list(range(1, 33)), padding=False, max_batch_size=48)

        assert self._warnings(mocker, c) == []

    def test_warns_one_past_the_warn_factor_boundary(self, mocker):
        # 49 > 1.5 * 32 is the smallest ceiling that trips the warning.
        c = self._creator(capture_sizes=list(range(1, 33)), padding=False, max_batch_size=49)

        messages = self._warnings(mocker, c)

        assert len(messages) == 1
        assert "~49" in messages[0]
        assert "up to 32" in messages[0]

    def test_no_warning_when_graphs_disabled(self, mocker):
        # An empty capture set means no CUDA graphs: all-eager decode is a
        # deliberate posture, not an unnoticed fall-off.
        c = self._creator(capture_sizes=[], padding=False)

        assert self._warnings(mocker, c) == []

    def test_no_warning_when_engine_does_not_expose_capture_set(self, mocker):
        # A Mock (or absent) attribute must not trigger or crash the check.
        c = self._creator(capture_sizes=list(range(1, 33)), padding=False)
        c._model_engine = Mock()

        assert self._warnings(mocker, c) == []

    def _build(self, mocker, tmp_path, *, draft: bool, estimating: bool):
        c = TestBuildManagersBudgetGates._make_build_creator(
            20 * GB, total_gpu=10 * GB, disk_path=str(tmp_path)
        )
        if not draft:
            c._should_create_separate_draft_kv_cache = Mock(return_value=False)
        check = mocker.patch.object(c, "_warn_if_admitted_concurrency_outruns_graph_capture")
        c.build_managers({}, estimating_kv_cache=estimating)
        return check

    def test_build_managers_checks_coverage_without_a_draft(self, mocker, tmp_path):
        check = self._build(mocker, tmp_path, draft=False, estimating=False)
        check.assert_called_once_with()

    def test_build_managers_checks_coverage_with_a_draft(self, mocker, tmp_path):
        check = self._build(mocker, tmp_path, draft=True, estimating=False)
        check.assert_called_once_with()

    def test_estimation_build_skips_coverage_check(self, mocker, tmp_path):
        # Estimation managers are throwaway probes; the real build that
        # follows runs the check.
        check = self._build(mocker, tmp_path, draft=True, estimating=True)
        check.assert_not_called()


def test_standalone_draft_mirror_window_counts_the_slot_trail(monkeypatch):
    """The funded window matches the manager's retention: reuse backoff, then the slot trail."""
    import tensorrt_llm._torch.pyexecutor._util as util_mod
    import tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 as kvcm

    creator = object.__new__(KvCacheCreator)
    creator._max_seq_len = 65536
    creator._speculative_config = object()
    windows = [4096, 2048]
    creator._get_draft_max_attention_window = lambda max_seq_len, config: list(windows)
    monkeypatch.setattr(util_mod, "draft_prompt_lookahead", lambda config: 7)

    def _trail(config, *, is_draft, tokens_per_block):
        assert is_draft is True and tokens_per_block == 64
        return 64

    monkeypatch.setattr(kvcm, "_draft_slot_trail_tokens", _trail)
    config = SimpleNamespace(enable_block_reuse=True)
    expected = max(
        kvcm._extend_swa_windows_for_reuse(
            kvcm._extend_swa_windows_for_reuse(windows, 7, 65536),
            64,
            65536,
        )
    )
    assert creator._standalone_draft_mirror_window(config, 64) == expected
    # A window the trail pushes to max_seq_len is a full-context layer.
    creator._max_seq_len = 4096 + 64 + 7
    assert creator._standalone_draft_mirror_window(config, 64) is None


def test_standalone_draft_per_token_cost_keeps_the_quota_floor():
    """The standalone drafter's slope is costed without windows and with the per-request
    estimates, so the allocator's one-request quota floor still bounds the draft share; the
    per-request spend estimate is dropped, as the pool is funded from the slope alone."""
    creator = object.__new__(KvCacheCreator)
    calls = []

    def _cost(manager_cls, model_config, kv_cache_config, **kwargs):
        calls.append((kv_cache_config, kwargs))
        return CacheCost(slope=10, bytes_per_request=5, quota_per_request=77)

    creator._per_manager_cache_cost = _cost
    config = KvCacheConfig(enable_block_reuse=False, max_attention_window=[4096])
    cost = creator._standalone_draft_per_token_cost(
        KVCacheManagerV2, object(), config, mapping=None, tokens_per_block=32
    )
    assert cost == CacheCost(slope=10, quota_per_request=77)
    ((costed_config, kwargs),) = calls
    assert costed_config.max_attention_window is None
    assert kwargs == dict(
        mapping=None, tokens_per_block=32, is_draft=True, include_request_cost=True
    )


@pytest.mark.parametrize(("trims", "pages"), [(False, 16 * 162), (True, 12 * 37 + 256)])
def test_trimmed_draft_mirrors_are_funded_for_their_window(monkeypatch, trims, pages):
    """A context server trims idle mirrors to their window: it funds 3/4 of the admissible mirrors
    for the window alone plus two in-flight chunks, instead of a chunk per mirror."""
    import tensorrt_llm._torch.pyexecutor._util as util_mod
    import tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 as kvcm

    creator = object.__new__(KvCacheCreator)
    creator._speculative_config = None
    creator._draft_kv_opt_ins = {}
    creator._max_batch_size, creator._mapping, creator._is_disagg = 8, None, True
    creator._disable_overlap_scheduler, creator._gen_preemption_headroom = False, 0
    creator._max_num_tokens, creator._max_seq_len = 8192, 131072
    creator._standalone_draft_mirror_window = lambda config, tokens_per_block: 2048
    creator._trims_idle_draft_mirrors = lambda: trims
    monkeypatch.setattr(kvcm, "_get_generation_kv_capacity", lambda *args, **kwargs: (0, 16))
    monkeypatch.setattr(kvcm, "_compute_index_mapper_capacity", lambda *args, **kwargs: (16, 0))
    monkeypatch.setattr(util_mod, "disagg_gen_prefetch_leases", lambda **kwargs: 0)
    config = SimpleNamespace(enable_block_reuse=False, max_util_for_resume=1.0)
    cost = creator._standalone_draft_pool_cost(CacheCost(slope=2), config, 64)
    assert cost == CacheCost(slope=0, intercept=pages * 64 * 2)


@pytest.mark.parametrize(("context_server", "budget_gib"), [(False, 75), (True, 60)])
def test_context_server_keeps_its_free_memory_floor(context_server, budget_gib):
    creator = object.__new__(KvCacheCreator)
    creator._get_kv_size_per_token = lambda: 1
    creator._kv_cache_config = KvCacheConfig(context_server_free_gpu_memory_bytes=40 * GB)
    creator._is_context_server = lambda: context_server
    before, budget = creator._cal_max_memory(20 * GB, 120 * GB, 0.75, 0)
    assert (before, budget) == (100 * GB, budget_gib * GB)


def test_context_server_floor_that_leaves_no_kv_memory_is_refused():
    creator = object.__new__(KvCacheCreator)
    creator._get_kv_size_per_token = lambda: 1
    creator._kv_cache_config = KvCacheConfig(context_server_free_gpu_memory_bytes=100 * GB)
    creator._is_context_server = lambda: True
    with pytest.raises(ValueError, match="leaves no GPU memory"):
        creator._cal_max_memory(20 * GB, 120 * GB, 0.75, 0)
    # A zero fraction leaves no budget either, even when the floor itself fits.
    creator._kv_cache_config = KvCacheConfig(
        context_server_free_gpu_memory_bytes=40 * GB, free_gpu_memory_fraction=0.0
    )
    with pytest.raises(ValueError, match="leaves no GPU memory"):
        creator._cal_max_memory(20 * GB, 120 * GB, 0.0, 0)


@pytest.mark.parametrize(
    ("model_margin", "context_server", "expected"),
    [(None, False, None), (None, True, 4 * GB), (8 * GB, True, 8 * GB)],
)
def test_context_server_raises_the_torch_margin(model_margin, context_server, expected):
    config = KvCacheConfig(context_server_torch_memory_margin_bytes=4 * GB)
    assert torch_mem_safety_margin(model_margin, config, context_server) == expected


def _floor_creator():
    creator = object.__new__(KvCacheCreator)
    creator._kv_cache_config = KvCacheConfig(context_server_free_gpu_memory_bytes=40 * GB)
    creator._is_context_server = lambda: True
    creator._mapping = None
    return creator


@pytest.mark.parametrize("local_fails", [True, False])
def test_context_server_floor_fails_every_rank_on_a_draft_split_one_rank_cannot_fund(
    monkeypatch, local_fails
):
    """Under the floor each rank's budget follows its own free memory: a draft
    split only one rank cannot fund fails every rank before the managers'
    collectives."""
    import tensorrt_llm._torch.pyexecutor._util as util_mod
    from tensorrt_llm._errors import ResourceError

    creator = _floor_creator()
    target = KvCacheConfig(max_gpu_total_bytes=GB)

    def split(attr, target_config, draft_config):
        if local_fails:
            raise ResourceError("insufficient after the combined fixed cost")
        return target_config, draft_config

    creator._split_kv_cache_budget_for_draft = split
    votes = []
    monkeypatch.setattr(
        util_mod, "_any_rank_failed", lambda failed, mapping: votes.append(failed) or True
    )
    match = "combined fixed cost" if local_fails else "on another rank"
    with pytest.raises(ResourceError, match=match):
        creator._split_gpu_budget_for_draft(target, None)
    assert votes == [local_fails]


@pytest.mark.parametrize("outcome", ["zero_target", "zero_draft", "bad_setting"])
def test_context_server_floor_votes_on_a_zero_share_and_a_settings_error(monkeypatch, outcome):
    """A zero-byte share is no byte limit at all, and a settings check that a
    budget-dependent branch reaches on some ranks only must vote too."""
    import tensorrt_llm._torch.pyexecutor._util as util_mod
    from tensorrt_llm._errors import ResourceError

    creator = _floor_creator()
    target = KvCacheConfig(max_gpu_total_bytes=GB)

    def split(attr, target_config, draft_config):
        if outcome == "bad_setting":
            raise ValueError("TLLM_DRAFT_KV_GPU_BUDGET_GIB must be positive")
        shares = (0, GB) if outcome == "zero_target" else (GB, 0)
        return (
            target_config.model_copy(update={"max_gpu_total_bytes": shares[0]}),
            target_config.model_copy(update={"max_gpu_total_bytes": shares[1]}),
        )

    creator._split_kv_cache_budget_for_draft = split
    votes = []
    monkeypatch.setattr(
        util_mod, "_any_rank_failed", lambda failed, mapping: votes.append(failed) or failed
    )
    error = ValueError if outcome == "bad_setting" else ResourceError
    with pytest.raises(error):
        creator._split_gpu_budget_for_draft(target, None)
    assert votes == [True]


@pytest.mark.parametrize(
    ("actual", "peer_failed", "refused"),
    [
        (4 * GB + (2 << 20), False, False),
        # Within the physical limit's 8 MiB unit, not the tier quota's 2 MiB one.
        (4 * GB + (4 << 20), False, True),
        (5 * GB, False, True),
        (4 * GB, True, True),
    ],
)
def test_context_server_floor_refuses_a_pool_raised_to_the_allocator_minimum(
    monkeypatch, actual, peer_failed, refused
):
    """The native allocator raises a quota below its minimum to that minimum;
    under the floor that would take memory the floor keeps free."""
    import tensorrt_llm._torch.pyexecutor._util as util_mod
    import tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 as kvcm
    from tensorrt_llm._errors import ResourceError

    creator = _floor_creator()
    manager = object.__new__(KVCacheManagerV2)
    manager.gpu_pool_byte_limit = 4 * GB + 1
    manager.kv_cache_manager_py_config = SimpleNamespace(cache_tiers=[SimpleNamespace(quota=GB)])
    manager.impl = SimpleNamespace(get_quota=lambda level: actual)
    monkeypatch.setattr(
        kvcm, "_gpu_alloc_granularity", lambda quota: (8 << 20) if quota > 2 * GB else (2 << 20)
    )
    monkeypatch.setattr(util_mod, "_any_rank_failed", lambda failed, mapping: failed or peer_failed)
    if refused:
        with pytest.raises(ResourceError, match="need at minimum"):
            creator._check_kv_floor_quota(manager, None)
    else:
        creator._check_kv_floor_quota(manager, None)
    # Without the floor nothing is checked.
    creator._is_context_server = lambda: False
    creator._check_kv_floor_quota(manager, None)


@pytest.mark.parametrize(
    ("shares", "peer_failed", "refused"),
    [((3 * GB, GB), False, False), ((4 * GB, 0), False, True), ((3 * GB, GB), True, True)],
)
def test_context_server_floor_refuses_a_zero_byte_cross_share(
    monkeypatch, shares, peer_failed, refused
):
    """Zero sets no byte limit: a cross pool rounded down to zero bytes would
    size itself from max_tokens alone, outside the floor's budget."""
    import tensorrt_llm._torch.pyexecutor._util as util_mod
    from tensorrt_llm._errors import ResourceError

    creator = _floor_creator()
    creator._kv_cache_config = KvCacheConfig(
        context_server_free_gpu_memory_bytes=40 * GB, max_gpu_total_bytes=4 * GB
    )
    monkeypatch.setattr(util_mod, "_any_rank_failed", lambda failed, mapping: failed or peer_failed)
    configs = [KvCacheConfig(max_gpu_total_bytes=share) for share in shares]
    if refused:
        with pytest.raises(ResourceError, match="zero-byte pool"):
            creator._check_kv_floor_shares(*configs)
    else:
        creator._check_kv_floor_shares(*configs)
