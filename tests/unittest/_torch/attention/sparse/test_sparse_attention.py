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

"""Tests for algorithm-independent sparse attention framework plumbing.

Kernel-specific regression coverage lives in dedicated modules such as
``test_sparse_mqa_gqa.py``. This file verifies how sparse algorithms register
hooks and pass predictions through ``SparseRuntimeParams``.
"""

from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from tensorrt_llm._torch.attention.backends.interface import (
    AttentionBackend,
    AttentionForwardArgs,
    AttentionInputType,
)
from tensorrt_llm._torch.attention.backends.layer_config import AttentionLayerConfig
from tensorrt_llm._torch.attention.backends.sparse.hooks import (
    AttentionSparseHooks,
    MLASparseHooks,
    get_sparse_attention_hooks,
    get_sparse_mla_hooks,
    has_sparse_mla_hooks,
    prepare_sparse_runtime_params,
    register_attention_sparse_hooks,
    register_mla_sparse_hooks,
)
from tensorrt_llm._torch.attention.backends.sparse.params import (
    BlockSparseForwardInputs,
    SparseBackendForwardArgs,
    SparseParams,
    SparseRuntimeParams,
)
from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttention, TrtllmAttentionMetadata
from tensorrt_llm._torch.attention.mla import MLA

pytestmark = pytest.mark.cpu_only


class _StubSparseParams(SparseParams):
    """Minimal sparse parameters for framework-level tests."""

    algorithm: str = "test_sparse"

    @property
    def indices_block_size(self) -> int:
        return 1


def _layer_config(sparse_params: SparseParams | None) -> AttentionLayerConfig:
    return AttentionLayerConfig(
        layer_idx=0, num_heads=1, num_kv_heads=1, head_dim=4, sparse_params=sparse_params
    )


class _StaticPredictionAttention(TrtllmAttention):
    """Backend stub that returns predetermined sparse predictions."""

    _sparse_kv_indices: torch.Tensor
    _sparse_kv_offsets: torch.Tensor
    _sparse_attn_indices: torch.Tensor
    _sparse_attn_offsets: torch.Tensor | None

    def sparse_kv_predict(self, q, k, metadata, forward_args: AttentionForwardArgs):
        return self._sparse_kv_indices, self._sparse_kv_offsets

    def sparse_attn_predict(self, q, k, metadata, forward_args: AttentionForwardArgs):
        return self._sparse_attn_indices, self._sparse_attn_offsets


def test_prepare_sparse_runtime_params_from_predictions() -> None:
    attention = _StaticPredictionAttention.__new__(_StaticPredictionAttention)
    attention.attn_layer_config = _layer_config(_StubSparseParams())
    attention._sparse_kv_indices = torch.tensor([1], dtype=torch.int32)
    attention._sparse_kv_offsets = torch.tensor([0, 1], dtype=torch.int32)
    attention._sparse_attn_indices = torch.tensor([2], dtype=torch.int32)
    attention._sparse_attn_offsets = None
    forward_args = AttentionForwardArgs()

    runtime_params = prepare_sparse_runtime_params(
        attention, torch.empty(0), None, None, None, forward_args
    )

    assert runtime_params.sparse_kv_indices is attention._sparse_kv_indices
    assert runtime_params.sparse_kv_offsets is attention._sparse_kv_offsets
    assert runtime_params.sparse_attn_indices is attention._sparse_attn_indices
    assert runtime_params.sparse_attn_offsets is None
    assert runtime_params.sparse_attn_indices_block_size == 1
    assert runtime_params is forward_args.sparse_runtime_params


@pytest.mark.cpu_only
def test_metadata_v2_copied_methods_do_not_capture_the_v1_class() -> None:
    """Zero-argument super() requires an instance of the class that defined the method."""
    import inspect

    from tensorrt_llm._torch.attention.metadata import csa2, minimax_m3

    for source, target in (
        (csa2.CSA2TrtllmMetadata, csa2.CSA2Metadata),
        (minimax_m3.MiniMaxM3AttentionMetadata, minimax_m3.MiniMaxM3TritonMetadata),
        (minimax_m3.MiniMaxM3MsaSparseAttentionMetadata, minimax_m3.MiniMaxM3MsaMetadata),
    ):
        for name, member in vars(target).items():
            if vars(source).get(name) is not member:
                continue
            if isinstance(member, property):
                functions = (member.fget, member.fset, member.fdel)
            elif isinstance(member, (classmethod, staticmethod)):
                functions = (member.__func__,)
            else:
                functions = (member,)
            for function in functions:
                if not callable(function):
                    continue
                original = inspect.unwrap(function)
                if inspect.isfunction(original):
                    assert "__class__" not in original.__code__.co_freevars, original.__qualname__


def test_sparse_attn_hook_registration() -> None:
    hook_module = ModuleType("sparse_attn_hook_registration")
    hook_module.sparse_params = _StubSparseParams()

    assert not has_sparse_mla_hooks(None)
    assert not has_sparse_mla_hooks("skip_softmax")
    assert not has_sparse_mla_hooks("unregistered_mla_algorithm")
    assert has_sparse_mla_hooks("dsa")
    assert has_sparse_mla_hooks("deepseek_v4")

    hook_module.sparse_params.algorithm = "dsa"
    dsa_hooks = get_sparse_mla_hooks(hook_module)
    assert isinstance(dsa_hooks, MLASparseHooks)
    assert dsa_hooks.mqa_rope_append
    assert dsa_hooks.need_absorption
    assert get_sparse_attention_hooks(hook_module) is None

    hook_module.sparse_params.algorithm = "deepseek_v4"
    dsv4_hooks = get_sparse_mla_hooks(hook_module)
    assert isinstance(dsv4_hooks, MLASparseHooks)
    assert not dsv4_hooks.mqa_rope_append
    assert not dsv4_hooks.need_absorption

    hook_module.sparse_params.algorithm = "rocket"
    rocket_hooks = get_sparse_attention_hooks(hook_module)
    assert isinstance(rocket_hooks, AttentionSparseHooks)
    assert get_sparse_mla_hooks(hook_module) is None

    register_mla_sparse_hooks("test_mla_hooks", type(dsa_hooks))
    assert has_sparse_mla_hooks("test_mla_hooks")
    hook_module.sparse_params.algorithm = "test_mla_hooks"
    assert isinstance(get_sparse_mla_hooks(hook_module), type(dsa_hooks))
    assert get_sparse_mla_hooks(hook_module) is not get_sparse_mla_hooks(hook_module)

    register_attention_sparse_hooks("test_attention_hooks", type(rocket_hooks))
    hook_module.sparse_params.algorithm = "test_attention_hooks"
    assert isinstance(get_sparse_attention_hooks(hook_module), type(rocket_hooks))
    assert get_sparse_attention_hooks(hook_module) is not get_sparse_attention_hooks(hook_module)


def test_mla_backend_only_forward_uses_default_path() -> None:
    backend_only_module = ModuleType("backend_only_sparse_attention")
    backend_only_module.sparse_params = _StubSparseParams()
    backend_only_module.sparse_params.algorithm = "skip_softmax"
    hooks = get_sparse_mla_hooks(backend_only_module)
    assert hooks is None

    mla = MLA.__new__(MLA)
    torch.nn.Module.__init__(mla)
    mla.sparse_attn_hooks = hooks
    default_forward = Mock()
    mla._forward_impl = default_forward
    hidden_states = torch.empty(0)
    attn_output = [torch.empty(0)]

    MLA.forward_impl(mla, None, hidden_states, None, attn_output)

    default_forward.assert_called_once_with(
        None,
        hidden_states,
        None,
        attn_output[0],
        latent_cache_gen=None,
    )


@pytest.mark.parametrize(
    "sparse_params", [None, _StubSparseParams()], ids=["dense_backend", "sparse_backend"]
)
def test_prepare_sparse_runtime_params_without_predictions(sparse_params) -> None:
    attention = TrtllmAttention.__new__(TrtllmAttention)
    attention.attn_layer_config = _layer_config(sparse_params)

    forward_args = AttentionForwardArgs()
    runtime_params = prepare_sparse_runtime_params(
        attention, torch.empty(0), None, None, None, forward_args
    )

    assert runtime_params is forward_args.sparse_runtime_params
    assert runtime_params == SparseRuntimeParams()

    caller_kv_lens = torch.tensor([3], dtype=torch.int32)
    populated = SparseRuntimeParams(
        sparse_kv_indices=torch.tensor([1], dtype=torch.int32),
        sparse_attn_indices_block_size=1,
        sparse_attn_kv_lens=caller_kv_lens,
    )
    cleared = prepare_sparse_runtime_params(
        attention,
        torch.empty(0),
        None,
        None,
        None,
        AttentionForwardArgs(sparse_runtime_params=populated),
    )
    assert cleared is populated
    assert cleared.sparse_kv_indices is None
    assert cleared.sparse_attn_indices_block_size == 0
    assert cleared.sparse_attn_kv_lens is caller_kv_lens


def test_prepare_sparse_runtime_params_runs_index_hooks_once() -> None:
    attention = _StaticPredictionAttention.__new__(_StaticPredictionAttention)
    attention.attn_layer_config = _layer_config(_StubSparseParams())
    sparse_kv_indices = torch.tensor([1], dtype=torch.int32)
    sparse_kv_offsets = torch.tensor([0, 1], dtype=torch.int32)
    sparse_attn_indices = torch.tensor([2], dtype=torch.int32)
    sparse_attn_offsets = torch.tensor([0, 1], dtype=torch.int32)
    attention.sparse_kv_predict = Mock(return_value=(sparse_kv_indices, sparse_kv_offsets))
    attention.sparse_attn_predict = Mock(return_value=(sparse_attn_indices, sparse_attn_offsets))
    q = torch.empty((1, 4))
    k = torch.empty((1, 4))
    v = torch.empty((1, 4))
    metadata = Mock()
    caller_kv_lens = torch.tensor([3])
    forward_args = AttentionForwardArgs(
        sparse_runtime_params=SparseRuntimeParams(sparse_attn_kv_lens=caller_kv_lens)
    )

    runtime_params = prepare_sparse_runtime_params(attention, q, k, v, metadata, forward_args)

    assert isinstance(runtime_params, SparseRuntimeParams)
    assert runtime_params.block_sparse_inputs is None
    assert runtime_params.sparse_kv_indices is sparse_kv_indices
    assert runtime_params.sparse_kv_offsets is sparse_kv_offsets
    assert runtime_params.sparse_attn_indices is sparse_attn_indices
    assert runtime_params.sparse_attn_offsets is sparse_attn_offsets
    assert runtime_params.sparse_attn_indices_block_size == 1
    assert runtime_params.sparse_attn_kv_lens is caller_kv_lens
    attention.sparse_kv_predict.assert_called_once_with(q, k, metadata, forward_args)
    attention.sparse_attn_predict.assert_called_once_with(q, k, metadata, forward_args)


def test_prepare_sparse_runtime_params_schedules_skip_softmax_thresholds() -> None:
    from tensorrt_llm._torch.attention.backends.sparse.skip_softmax import (
        SkipSoftmaxParams,
        SkipSoftmaxScheduler,
    )

    attention = TrtllmAttention.__new__(TrtllmAttention)
    scheduler = SkipSoftmaxScheduler(
        threshold_scale_factor_prefill=0.25,
        threshold_scale_factor_decode=0.5,
        disabled_until_timestep=0.6,
    )
    attention.attn_layer_config = _layer_config(SkipSoftmaxParams(scheduler=scheduler))
    # A resolved phase must bypass the timestep read. A meta tensor fails on .item().
    for timestep, phase, expected in (
        (torch.tensor(0.75), None, (0.0, 0.0)),
        (torch.tensor(0.5), None, (0.25, 0.5)),
        (torch.empty((), device="meta"), 1, (0.25, 0.5)),
    ):
        forward_args = AttentionForwardArgs(timestep=timestep, sparse_attn_phase=phase)
        params = forward_args.sparse_runtime_params
        params.threshold_scale_factor_prefill = 1.0
        params.threshold_scale_factor_decode = 1.0
        with patch.object(
            scheduler, "resolve_thresholds", wraps=scheduler.resolve_thresholds
        ) as resolve:
            result = prepare_sparse_runtime_params(
                attention, torch.empty(0), None, None, None, forward_args
            )
        resolve.assert_called_once_with(timestep=timestep, graph_phase=phase)
        assert result is params
        assert (
            params.threshold_scale_factor_prefill,
            params.threshold_scale_factor_decode,
        ) == expected


def _make_block_sparse_inputs() -> BlockSparseForwardInputs:
    return BlockSparseForwardInputs(
        q_block_size=64,
        kv_block_size=64,
        exact_block_bits=torch.zeros((1, 1), dtype=torch.int32),
    )


def test_block_sparse_attn_predict_hands_through_backend_args() -> None:
    attention = TrtllmAttention.__new__(TrtllmAttention)
    attention.attn_layer_config = _layer_config(None)
    block_sparse_inputs = _make_block_sparse_inputs()
    forward_args = AttentionForwardArgs(
        sparse_backend_args=SparseBackendForwardArgs(block_sparse_inputs=block_sparse_inputs)
    )

    runtime_params = prepare_sparse_runtime_params(
        attention, torch.empty(0), None, None, None, forward_args
    )

    assert runtime_params.block_sparse_inputs is block_sparse_inputs
    assert runtime_params == SparseRuntimeParams(block_sparse_inputs=block_sparse_inputs)


def test_block_sparse_attn_predict_override_composes_with_index_predictors() -> None:
    attention = _StaticPredictionAttention.__new__(_StaticPredictionAttention)
    attention.attn_layer_config = _layer_config(_StubSparseParams())
    sparse_attn_indices = torch.tensor([2], dtype=torch.int32)
    sparse_attn_offsets = torch.tensor([0, 1], dtype=torch.int32)
    attention.sparse_kv_predict = Mock(return_value=(None, None))
    attention.sparse_attn_predict = Mock(return_value=(sparse_attn_indices, sparse_attn_offsets))
    block_sparse_inputs = _make_block_sparse_inputs()
    attention.block_sparse_attn_predict = Mock(return_value=block_sparse_inputs)
    q = torch.empty((1, 4))
    k = torch.empty((1, 4))
    v = torch.empty((1, 4))
    metadata = Mock()
    forward_args = AttentionForwardArgs()

    runtime_params = prepare_sparse_runtime_params(attention, q, k, v, metadata, forward_args)

    assert runtime_params.block_sparse_inputs is block_sparse_inputs
    assert runtime_params.sparse_attn_indices is sparse_attn_indices
    assert runtime_params.sparse_attn_indices_block_size == 1
    attention.block_sparse_attn_predict.assert_called_once_with(q, k, v, metadata, forward_args)


def test_attention_forward_args_default_to_empty_sparse_runtime_params() -> None:
    assert AttentionForwardArgs().sparse_runtime_params == SparseRuntimeParams()


class _StopAfterShapeValidation(Exception):
    pass


def _make_sparse_prediction_forward_backend() -> TrtllmAttention:
    attention = TrtllmAttention.__new__(TrtllmAttention)
    attention.attn_layer_config = _layer_config(None)
    attention.attn_layer_config.local_layer_idx = 1
    attention._ensure_rope_table_size = Mock(side_effect=_StopAfterShapeValidation)
    return attention


def _make_sparse_prediction_forward_metadata() -> TrtllmAttentionMetadata:
    metadata = object.__new__(TrtllmAttentionMetadata)
    seq_lens = torch.tensor([2], dtype=torch.int32)
    metadata._seq_lens = seq_lens
    metadata._seq_lens_kv = seq_lens
    metadata._seq_lens_cuda = None
    metadata.kv_cache_manager = None
    metadata._max_seq_len_storage = 4
    metadata.use_paged_context_fmha = False
    metadata.cu_q_seqlens = None
    metadata.cu_kv_seqlens = None
    metadata.enable_flash_mla = False
    metadata.spec_bl_tree_first_sparse_mask_offset_kv = None
    metadata.kv_lens_cuda_runtime = torch.tensor([2], dtype=torch.int32)
    metadata.kv_lens_runtime = torch.tensor([2], dtype=torch.int32)
    metadata.prompt_lens_cuda_runtime = torch.tensor([2], dtype=torch.int32)
    metadata.prompt_lens_cpu_runtime = torch.tensor([2], dtype=torch.int32)
    metadata.host_request_types_runtime = torch.tensor([0], dtype=torch.int32)
    return metadata


def test_forward_materializes_dynamic_block_sparse_prediction_before_shape_validation() -> None:
    attention = _make_sparse_prediction_forward_backend()
    predictions = (_make_block_sparse_inputs(), None)
    attention.block_sparse_attn_predict = Mock(side_effect=predictions)
    q = torch.empty((2, 4))
    k = torch.empty_like(q)
    v = torch.empty_like(q)
    metadata = _make_sparse_prediction_forward_metadata()

    for expected in predictions:
        forward_args = AttentionForwardArgs(
            output=torch.empty_like(q),
            attention_input_type=AttentionInputType.context_only,
        )
        params = forward_args.sparse_runtime_params
        with pytest.raises(_StopAfterShapeValidation):
            attention.forward(q, k, v, metadata, forward_args)
        assert forward_args.sparse_runtime_params is params
        assert params.block_sparse_inputs is expected

    assert attention.block_sparse_attn_predict.call_count == 2
    assert attention._ensure_rope_table_size.call_count == 2


@pytest.mark.parametrize("has_block_sparse_inputs", [False, True])
def test_forward_assigns_prepared_sparse_runtime_params(
    has_block_sparse_inputs: bool,
) -> None:
    attention = _make_sparse_prediction_forward_backend()
    block_sparse_inputs = _make_block_sparse_inputs() if has_block_sparse_inputs else None
    kv_lens = torch.tensor([7])
    caller_params = SparseRuntimeParams(
        sparse_kv_indices=torch.tensor([1], dtype=torch.int32), sparse_attn_kv_lens=kv_lens
    )
    q = torch.empty((2, 4))
    forward_args = AttentionForwardArgs(
        output=torch.empty_like(q),
        attention_input_type=AttentionInputType.context_only,
        sparse_backend_args=SparseBackendForwardArgs(block_sparse_inputs=block_sparse_inputs),
        sparse_runtime_params=caller_params,
    )
    with pytest.raises(_StopAfterShapeValidation):
        attention.forward(
            q,
            torch.empty_like(q),
            torch.empty_like(q),
            _make_sparse_prediction_forward_metadata(),
            forward_args,
        )

    assert forward_args.sparse_runtime_params is caller_params
    assert caller_params.sparse_kv_indices is None
    assert caller_params.sparse_attn_kv_lens is kv_lens
    assert caller_params.block_sparse_inputs is block_sparse_inputs


@pytest.mark.parametrize("backend_name", ["FLASHINFER", "unknown"])
def test_sparse_attention_backend_fallback_does_not_redispatch(
    backend_name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tensorrt_llm._torch.attention.backends import utils as attention_backend_utils
    from tensorrt_llm._torch.attention.backends.sparse.skip_softmax import SkipSoftmaxParams

    monkeypatch.setattr(attention_backend_utils, "IS_FLASHINFER_AVAILABLE", False)

    with patch.object(
        attention_backend_utils,
        "get_trtllm_sparse_attn_attention_backend",
    ) as trtllm_sparse_resolver:
        backend = attention_backend_utils.get_attention_backend(
            backend_name, sparse_params=SkipSoftmaxParams()
        )

    assert backend is TrtllmAttention
    trtllm_sparse_resolver.assert_not_called()


@pytest.mark.parametrize(
    "use_kv_cache_manager_v2", [True, pytest.param(False, marks=pytest.mark.post_merge)]
)
def test_skip_softmax_uses_the_dense_kv_cache_manager(use_kv_cache_manager_v2: bool) -> None:
    from tensorrt_llm._torch.attention.backends.sparse import get_sparse_attn_kv_cache_manager
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheManager
    from tensorrt_llm.llmapi.llm_args import SkipSoftmaxAttentionConfig

    manager_cls = get_sparse_attn_kv_cache_manager(
        SkipSoftmaxAttentionConfig(threshold_scale_factor=1000.0),
        use_kv_cache_manager_v2=use_kv_cache_manager_v2,
    )

    assert manager_cls is (KVCacheManagerV2 if use_kv_cache_manager_v2 else KVCacheManager)


def test_only_skip_softmax_keeps_the_dense_kv_cache() -> None:
    """Manager selection keys off the class flag, which is not a user-facing field."""
    from typing import get_args

    from tensorrt_llm.llmapi.llm_args import SkipSoftmaxAttentionConfig, SparseAttentionConfig

    config_classes = get_args(get_args(SparseAttentionConfig)[0])

    assert {cls for cls in config_classes if cls.uses_dense_kv_cache} == {
        SkipSoftmaxAttentionConfig
    }
    assert "uses_dense_kv_cache" not in SkipSoftmaxAttentionConfig.model_fields


@pytest.mark.parametrize(
    "use_kv_cache_manager_v2,variable_geometry",
    [
        (True, False),
        (True, True),
        pytest.param(False, False, marks=pytest.mark.post_merge),
        (False, True),
    ],
)
def test_skip_softmax_model_selects_its_dense_kv_cache_manager(
    use_kv_cache_manager_v2: bool, variable_geometry: bool
) -> None:
    """Variable per-layer KV geometry needs V2 even when V1 is requested."""
    from tensorrt_llm._torch.model_config import KVCacheLayerSpec
    from tensorrt_llm._torch.pyexecutor._util import get_kv_cache_manager_cls
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheManager
    from tensorrt_llm.llmapi.llm_args import KvCacheConfig, SkipSoftmaxAttentionConfig

    head_dims = (256, 512) if variable_geometry else (256, 256)
    layer_specs = tuple(
        KVCacheLayerSpec(head_dim=head_dim, num_kv_heads=2, num_q_heads=8) for head_dim in head_dims
    )
    kv_cache_config = KvCacheConfig(use_kv_cache_manager_v2=use_kv_cache_manager_v2)

    def select(sparse_attention_config):
        model_config = SimpleNamespace(
            pretrained_config=SimpleNamespace(
                architectures=["LlamaForCausalLM"], num_hidden_layers=len(head_dims)
            ),
            sparse_attention_config=sparse_attention_config,
            kv_cache_layer_specs=layer_specs,
        )
        return get_kv_cache_manager_cls(model_config, kv_cache_config)

    selected = select(SkipSoftmaxAttentionConfig(threshold_scale_factor=1000.0))

    assert selected is select(None)
    assert selected is (
        KVCacheManagerV2 if use_kv_cache_manager_v2 or variable_geometry else KVCacheManager
    )


@pytest.mark.parametrize(
    ("config_cls", "use_v2", "hybrid_manager_name", "model_declares_manager", "expected_name"),
    [
        ("SkipSoftmaxAttentionConfig", True, None, False, "KVCacheManagerV2"),
        pytest.param(
            "SkipSoftmaxAttentionConfig",
            False,
            None,
            False,
            "KVCacheManager",
            marks=pytest.mark.post_merge,
        ),
        (
            "SkipSoftmaxAttentionConfig",
            True,
            "KimiK3HybridCacheManager",
            False,
            "KimiK3HybridCacheManager",
        ),
        (
            "QSASparseAttentionConfig",
            True,
            "MambaHybridCacheManagerV2",
            False,
            "Qwen4ExpHybridCacheManager",
        ),
        (
            "QSASparseAttentionConfig",
            True,
            "Qwen4ExpHybridCacheManager",
            False,
            "Qwen4ExpHybridCacheManager",
        ),
        ("DeepSeekSparseAttentionConfig", True, None, False, "DSACacheManagerV2"),
        pytest.param(
            "DeepSeekSparseAttentionConfig",
            False,
            None,
            False,
            "DSACacheManager",
            marks=pytest.mark.post_merge,
        ),
        (
            "DeepSeekSparseAttentionConfig",
            True,
            "KimiK3HybridCacheManager",
            True,
            "KimiK3HybridCacheManager",
        ),
    ],
    ids=[
        "skip_softmax_non_hybrid_v2",
        "skip_softmax_non_hybrid_v1",
        "skip_softmax_hybrid_v2",
        "qsa_hybrid_base_v2",
        "qsa_hybrid_qwen4_v2",
        "dsa_non_hybrid_v2",
        "dsa_non_hybrid_v1",
        "dsa_hybrid_declared_v2",
    ],
)
def test_resolve_sparse_attn_kv_cache_manager_valid_routes(
    config_cls: str,
    use_v2: bool,
    hybrid_manager_name: str | None,
    model_declares_manager: bool,
    expected_name: str,
) -> None:
    """Resolve sparse KV cache managers for valid non-hybrid and hybrid combinations."""
    from tensorrt_llm._torch.attention.backends.sparse import resolve_sparse_attn_kv_cache_manager
    from tensorrt_llm._torch.attention.backends.sparse.dsa import DSACacheManager, DSACacheManagerV2
    from tensorrt_llm._torch.modules.kimi_kda.cache_manager import KimiK3HybridCacheManager
    from tensorrt_llm._torch.modules.qwen4_exp.cache_manager import Qwen4ExpHybridCacheManager
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager import (
        MambaHybridCacheManagerV2,
    )
    from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheManager
    from tensorrt_llm.llmapi import llm_args

    managers: dict[str, type] = {
        "KVCacheManager": KVCacheManager,
        "KVCacheManagerV2": KVCacheManagerV2,
        "MambaHybridCacheManagerV2": MambaHybridCacheManagerV2,
        "KimiK3HybridCacheManager": KimiK3HybridCacheManager,
        "Qwen4ExpHybridCacheManager": Qwen4ExpHybridCacheManager,
        "DSACacheManager": DSACacheManager,
        "DSACacheManagerV2": DSACacheManagerV2,
    }
    sparse_cfg = getattr(llm_args, config_cls)()
    hybrid_cls = managers[hybrid_manager_name] if hybrid_manager_name is not None else None

    resolved = resolve_sparse_attn_kv_cache_manager(
        sparse_cfg,
        use_kv_cache_manager_v2=use_v2,
        hybrid_manager_cls=hybrid_cls,
        model_declares_manager=model_declares_manager,
    )
    assert resolved is managers[expected_name]


@pytest.mark.parametrize(
    ("config_cls", "use_v2", "hybrid_manager_name", "model_declares_manager", "error_pattern"),
    [
        (
            "SkipSoftmaxAttentionConfig",
            False,
            "KimiK3HybridCacheManager",
            False,
            "resolve hybrid V1 managers through get_kv_cache_manager_cls",
        ),
        (
            "QSASparseAttentionConfig",
            False,
            "MambaHybridCacheManagerV2",
            False,
            "QSA with hybrid .* requires use_kv_cache_manager_v2=True",
        ),
        (
            "QSASparseAttentionConfig",
            True,
            None,
            False,
            "QSA sparse attention requires a hybrid .* at least one recurrent layer",
        ),
        (
            "QSASparseAttentionConfig",
            False,
            None,
            False,
            "QSA sparse attention requires a hybrid .* at least one recurrent layer",
        ),
        (
            "QSASparseAttentionConfig",
            True,
            "KimiK3HybridCacheManager",
            False,
            "requires Qwen4ExpHybridCacheManager, which is incompatible with KimiK3HybridCacheManager",
        ),
        (
            "DeepSeekSparseAttentionConfig",
            False,
            "KimiK3HybridCacheManager",
            True,
            "DSA with hybrid .* requires use_kv_cache_manager_v2=True",
        ),
        (
            "DeepSeekSparseAttentionConfig",
            True,
            "KimiK3HybridCacheManager",
            False,
            "'dsa' is not supported with hybrid",
        ),
        (
            "CSA2SparseAttentionConfig",
            True,
            "KimiK3HybridCacheManager",
            False,
            "'csa2' is not supported with hybrid",
        ),
        (
            "CSA2SparseAttentionConfig",
            True,
            "KimiK3HybridCacheManager",
            True,
            "'csa2' is not supported with hybrid",
        ),
        (
            "RocketSparseAttentionConfig",
            True,
            "KimiK3HybridCacheManager",
            False,
            "'rocket' is not supported with hybrid",
        ),
        (
            "RocketSparseAttentionConfig",
            True,
            "KimiK3HybridCacheManager",
            True,
            "'rocket' is not supported with hybrid",
        ),
        (
            "DeepSeekV4SparseAttentionConfig",
            True,
            "KimiK3HybridCacheManager",
            False,
            "'deepseek_v4' is not supported with hybrid",
        ),
        (
            "DeepSeekV4SparseAttentionConfig",
            True,
            "KimiK3HybridCacheManager",
            True,
            "'deepseek_v4' is not supported with hybrid",
        ),
        (
            "MiniMaxM3SparseAttentionConfig",
            True,
            "KimiK3HybridCacheManager",
            False,
            "'minimax_m3' is not supported with hybrid",
        ),
        (
            "MiniMaxM3SparseAttentionConfig",
            True,
            "KimiK3HybridCacheManager",
            True,
            "'minimax_m3' is not supported with hybrid",
        ),
    ],
    ids=[
        "skip_softmax_hybrid_v1",
        "qsa_hybrid_v1",
        "qsa_non_hybrid_v2",
        "qsa_non_hybrid_v1",
        "qsa_incompatible_family",
        "dsa_hybrid_v1",
        "dsa_hybrid_undeclared",
        "csa2_hybrid_undeclared",
        "csa2_hybrid_declared",
        "rocket_hybrid_undeclared",
        "rocket_hybrid_declared",
        "deepseek_v4_hybrid_undeclared",
        "deepseek_v4_hybrid_declared",
        "minimax_m3_hybrid_undeclared",
        "minimax_m3_hybrid_declared",
    ],
)
def test_resolve_sparse_attn_kv_cache_manager_rejects_invalid_routes(
    config_cls: str,
    use_v2: bool,
    hybrid_manager_name: str | None,
    model_declares_manager: bool,
    error_pattern: str,
) -> None:
    """Reject unsupported sparse and hybrid KV cache manager combinations."""
    from tensorrt_llm._torch.attention.backends.sparse import resolve_sparse_attn_kv_cache_manager
    from tensorrt_llm._torch.modules.kimi_kda.cache_manager import KimiK3HybridCacheManager
    from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager import (
        MambaHybridCacheManagerV2,
    )
    from tensorrt_llm.llmapi import llm_args

    managers: dict[str, type] = {
        "MambaHybridCacheManagerV2": MambaHybridCacheManagerV2,
        "KimiK3HybridCacheManager": KimiK3HybridCacheManager,
    }
    sparse_cfg = getattr(llm_args, config_cls)()
    hybrid_cls = managers[hybrid_manager_name] if hybrid_manager_name is not None else None

    with pytest.raises(ValueError, match=error_pattern):
        resolve_sparse_attn_kv_cache_manager(
            sparse_cfg,
            use_kv_cache_manager_v2=use_v2,
            hybrid_manager_cls=hybrid_cls,
            model_declares_manager=model_declares_manager,
        )


@pytest.mark.parametrize("backend_name", ["FLASHINFER", "unknown"])
def test_trtllm_fallback_without_sparse_params_remains_dense(
    backend_name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tensorrt_llm._torch.attention.backends import utils as attention_backend_utils

    monkeypatch.setattr(attention_backend_utils, "IS_FLASHINFER_AVAILABLE", False)

    assert attention_backend_utils.get_attention_backend(backend_name) is TrtllmAttention


class _NoBlockSizeSparseParams(SparseParams):
    algorithm: str = "no_block_size"


class _ConfiguredSparseBackend(AttentionBackend):
    def __init__(
        self,
        sparse_params: SparseParams | None,
        kv_prediction: tuple[torch.Tensor | None, torch.Tensor | None] = (None, None),
        attn_prediction: tuple[torch.Tensor | None, torch.Tensor | None] = (None, None),
        block_sparse_inputs: BlockSparseForwardInputs | None = None,
    ) -> None:
        super().__init__(layer_idx=0, num_heads=1, head_dim=64)
        self.attn_layer_config = _layer_config(sparse_params)
        self.kv_prediction = kv_prediction
        self.attn_prediction = attn_prediction
        self.block_sparse_inputs = block_sparse_inputs

    def sparse_kv_predict(self, q, k, metadata, forward_args: AttentionForwardArgs):
        return self.kv_prediction

    def sparse_attn_predict(self, q, k, metadata, forward_args: AttentionForwardArgs):
        return self.attn_prediction

    def block_sparse_attn_predict(self, q, k, v, metadata, forward_args: AttentionForwardArgs):
        return self.block_sparse_inputs


@pytest.mark.cpu_only
def test_prepare_sparse_runtime_params_reuses_unchanged_and_requires_block_size() -> None:
    kv_lens = torch.tensor([3])
    base = SparseRuntimeParams(
        sparse_attn_kv_lens=kv_lens,
        aux_kv_cache_pool_ptr=42,
        max_num_ctas_per_seq_kv=8,
        threshold_scale_factor_prefill=0.25,
        threshold_scale_factor_decode=0.5,
    )
    forward_args = AttentionForwardArgs(sparse_runtime_params=base)

    unchanged_backend = _ConfiguredSparseBackend(_StubSparseParams())
    empty_args = AttentionForwardArgs()
    reused = prepare_sparse_runtime_params(
        unchanged_backend, torch.empty(0), None, None, None, empty_args
    )
    assert reused is empty_args.sparse_runtime_params

    attn_indices = torch.tensor([2], dtype=torch.int32)
    predicting_backend = _ConfiguredSparseBackend(
        _StubSparseParams(), attn_prediction=(attn_indices, None)
    )
    updated = prepare_sparse_runtime_params(
        predicting_backend, torch.empty(0), None, None, None, forward_args
    )
    assert updated is base
    assert updated.sparse_attn_indices is attn_indices
    assert updated.sparse_attn_indices_block_size == 1
    assert updated.sparse_attn_kv_lens is kv_lens
    assert updated.aux_kv_cache_pool_ptr == 42
    assert updated.max_num_ctas_per_seq_kv == 8
    assert updated.threshold_scale_factor_prefill == 0.25
    assert updated.threshold_scale_factor_decode == 0.5

    missing_block_size_backend = _ConfiguredSparseBackend(
        _NoBlockSizeSparseParams(), attn_prediction=(attn_indices, None)
    )
    with pytest.raises(AttributeError, match="indices_block_size"):
        prepare_sparse_runtime_params(
            missing_block_size_backend, torch.empty(0), None, None, None, AttentionForwardArgs()
        )
