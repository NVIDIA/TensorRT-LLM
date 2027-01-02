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

from contextlib import nullcontext
from types import MethodType
from typing import cast
from unittest.mock import Mock, patch

import pytest
import torch
from fmha_test_utils import FakeAttention, native_batch, native_forward_args

from tensorrt_llm._torch.attention.backends.fmha import phased
from tensorrt_llm._torch.attention.backends.fmha.fallback import NATIVE_FMHA_LIBS, FallbackFmha
from tensorrt_llm._torch.attention.backends.fmha.interface import Fmha, FmhaPhase
from tensorrt_llm._torch.attention.backends.fmha.phased import PhasedFmha
from tensorrt_llm._torch.attention.backends.fmha.registry import FMHA_LIBS
from tensorrt_llm._torch.attention.backends.interface import (
    AttentionForwardArgs,
    AttentionInputType,
    CustomAttentionMask,
    MLAParams,
)
from tensorrt_llm._torch.attention.backends.layer_config import AttentionLayerConfig
from tensorrt_llm._torch.attention.backends.sparse.params import (
    BlockSparseForwardInputs,
    SparseRuntimeParams,
)
from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttention, TrtllmAttentionMetadata


class _MinimalFmha(Fmha):
    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor | None,
        v: torch.Tensor | None,
        metadata: TrtllmAttentionMetadata,
        forward_args: AttentionForwardArgs,
    ) -> None:
        pass


_NEEDS_GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@pytest.mark.post_merge
@_NEEDS_GPU
@pytest.mark.parametrize(
    "overrides,expected",
    [
        ({}, True),
        ({"update_kv_cache": False}, False),
        ({"is_fused_qkv": False}, False),
        ({"attention_mask": CustomAttentionMask.CUSTOM}, False),
    ],
    ids=["fused", "no_kv_update", "separate_qkv", "custom_mask"],
)
def test_fallback_support_follows_native_input_requirements(overrides, expected) -> None:
    with native_batch(torch.bfloat16, num_contexts=1, num_generations=1) as (attn, metadata, qkv):
        forward_args = native_forward_args(attn, metadata, qkv, **overrides)
        assert (
            FallbackFmha(attn.attn_layer_config).is_supported(
                qkv, None, None, metadata, forward_args
            )
            is expected
        )


@pytest.mark.post_merge
@_NEEDS_GPU
@pytest.mark.parametrize("library", ["fallback", "fmha_v2"])
def test_native_selection_admits_read_only_q_only_context(library: str) -> None:
    """Selected Q-only context matches fused attention and leaves cached K/V untouched."""
    with native_batch(
        torch.bfloat16,
        num_contexts=1,
        num_generations=0,
        head_dim=72 if library == "fmha_v2" else 64,
        chunked_prefill=True,
    ) as (
        attn,
        metadata,
        qkv,
    ):
        q = qkv[:, : attn.num_heads * attn.head_dim].contiguous()
        forward_args = native_forward_args(
            attn,
            metadata,
            q,
            is_fused_qkv=False,
            update_kv_cache=False,
            attention_input_type=AttentionInputType.context_only,
        )
        fmha_cls = FallbackFmha if library == "fallback" else FMHA_LIBS[library]
        fmha = fmha_cls(attn.attn_layer_config)
        reference_args = native_forward_args(
            attn, metadata, qkv, attention_input_type=AttentionInputType.context_only
        )
        fmha.forward(qkv, None, None, metadata, reference_args)
        manager = metadata.kv_cache_manager
        assert manager is not None
        pool = manager.get_buffers(0)
        assert pool is not None
        before = pool.view(torch.uint8).clone()
        assert fmha.is_supported(q, None, None, metadata, forward_args)
        fmha.forward(q, None, None, metadata, forward_args)
        torch.testing.assert_close(forward_args.output, reference_args.output, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(pool.view(torch.uint8), before, rtol=0, atol=0)


@pytest.mark.post_merge
@_NEEDS_GPU
@pytest.mark.parametrize(
    "invalid",
    [
        "cache_update",
        "fused_qkv",
        "key_input",
        "value_input",
        "query_width",
        "query_rank",
        "no_paged_context",
        "kv_cache_block_offsets",
        "host_kv_cache_pool_pointers",
        "host_kv_cache_pool_mapping",
        "generation",
        "mixed_batch",
    ],
)
def test_native_selection_rejects_invalid_read_only_q_only_context(
    monkeypatch: pytest.MonkeyPatch, invalid: str
) -> None:
    """Admission rejects malformed read-only calls before constructing or launching an op."""
    with native_batch(torch.bfloat16, num_contexts=1, num_generations=0, chunked_prefill=True) as (
        attn,
        metadata,
        qkv,
    ):
        q = qkv[:, : attn.num_heads * attn.head_dim].contiguous()
        forward_args = native_forward_args(
            attn,
            metadata,
            q,
            is_fused_qkv=False,
            update_kv_cache=False,
            attention_input_type=AttentionInputType.context_only,
        )
        fmha = FallbackFmha(attn.attn_layer_config)
        params = fmha.context_params(
            q, None, None, metadata, forward_args, metadata.effective_workspace, 0, 8, 8
        )
        if invalid == "cache_update":
            forward_args.update_kv_cache = True
        elif invalid == "fused_qkv":
            forward_args.is_fused_qkv = True
        elif invalid == "key_input":
            params.key_input = q
        elif invalid == "value_input":
            params.value_input = q
        elif invalid == "query_width":
            params.query_input = q[:, :-1].contiguous()
        elif invalid == "query_rank":
            params.query_input = q.flatten()
        elif invalid == "no_paged_context":
            metadata.use_paged_context_fmha = False
        elif invalid == "mixed_batch":
            params.num_gen_tokens = 1
        elif invalid.startswith("host_kv_cache_pool_"):
            monkeypatch.setattr(type(metadata), invalid, property(lambda self: None))
        elif invalid == "kv_cache_block_offsets":
            metadata.kv_cache_block_offsets = None
        assert not fmha.is_phase_supported(params, is_gen=invalid == "generation")


@pytest.mark.post_merge
@_NEEDS_GPU
@pytest.mark.parametrize("mode", ["separate", "cross", "sage"])
def test_fallback_admits_separate_qkv_only_for_cross_and_sage(mode: str) -> None:
    with native_batch(torch.bfloat16, num_contexts=1, num_generations=1) as (attn, metadata, qkv):
        q_size = attn.num_heads * attn.head_dim
        kv_size = attn.num_kv_heads * attn.head_dim
        q, k, v = (t.contiguous() for t in qkv.split([q_size, kv_size, kv_size], dim=-1))
        sage = (
            {
                "sage_attn_num_elts_per_blk_q": 1,
                "sage_attn_num_elts_per_blk_k": 16,
                "sage_attn_num_elts_per_blk_v": 1,
            }
            if mode == "sage"
            else {}
        )
        forward_args = native_forward_args(attn, metadata, qkv, is_fused_qkv=False, **sage)
        cross = (
            patch.object(type(metadata), "is_cross", property(lambda self: True))
            if mode == "cross"
            else nullcontext()
        )
        with cross:
            supported = FallbackFmha(attn.attn_layer_config).is_supported(
                q, k, v, metadata, forward_args
            )
        assert supported is (mode != "separate")


@pytest.mark.cpu_only
@pytest.mark.parametrize("is_mla", [False, True], ids=["mha", "mla"])
def test_native_libraries_serve_the_phases_they_run(is_mla: bool) -> None:
    libs = {
        name: cast(type[PhasedFmha], FMHA_LIBS[name])
        for name in ("trtllm_gen", "flash_mla", "xqa", "fmha_v2", "mmha", "unfused")
    }
    served = {
        name: (lib.serves(is_mla, False), lib.serves(is_mla, True)) for name, lib in libs.items()
    }
    if is_mla:
        assert served == {
            "trtllm_gen": (True, True),
            "flash_mla": (False, True),
            "xqa": (False, True),
            "fmha_v2": (True, True),
            "mmha": (False, False),
            "unfused": (False, False),
        }
    else:
        assert served == {
            "trtllm_gen": (True, True),
            "flash_mla": (False, False),
            "xqa": (False, True),
            "fmha_v2": (True, True),
            "mmha": (False, True),
            "unfused": (True, False),
        }
    assert FallbackFmha.serves(is_mla, False) and FallbackFmha.serves(is_mla, True)


@pytest.mark.cpu_only
def test_only_primts_block_sparse_adds_back_the_sage_v_mean() -> None:
    """With ``TLLM_FMHA_LIBS=trtllm_gen`` (or any list without it) a V-smoothing call has no library."""
    assert [name for name, lib in FMHA_LIBS.items() if lib.supports_sage_smooth_v] == [
        "prims_ts_block_sparse"
    ]


@pytest.mark.post_merge
@_NEEDS_GPU
@pytest.mark.parametrize("fmha_cls", NATIVE_FMHA_LIBS, ids=lambda cls: cls.__name__)
def test_native_libraries_decline_sage_v_smoothing(fmha_cls) -> None:
    with native_batch(torch.bfloat16, num_contexts=1, num_generations=1) as (attn, metadata, qkv):
        forward_args = native_forward_args(attn, metadata, qkv, sage_attn_smooth_v=True)
        assert not fmha_cls(attn.attn_layer_config).is_supported(
            qkv, None, None, metadata, forward_args
        )


@pytest.mark.post_merge
@_NEEDS_GPU
def test_fallback_rejects_raw_fp8_input() -> None:
    with native_batch(torch.bfloat16, num_contexts=1, num_generations=1) as (attn, metadata, qkv):
        forward_args = native_forward_args(attn, metadata, qkv)
        q = qkv.to(torch.float8_e4m3fn)
        assert not FallbackFmha(attn.attn_layer_config).is_supported(
            q, None, None, metadata, forward_args
        )


@pytest.mark.cpu_only
@pytest.mark.parametrize("initial_fused_qkv", [False, True])
@pytest.mark.parametrize(
    "input_type,sparse",
    [
        (AttentionInputType.context_only, False),
        (AttentionInputType.context_only, True),
        (AttentionInputType.generation_only, False),
    ],
)
def test_mla_forward_clears_fused_qkv_before_fmha_selection(
    monkeypatch: pytest.MonkeyPatch,
    input_type: AttentionInputType,
    sparse: bool,
    initial_fused_qkv: bool,
) -> None:
    sparse_params = SparseRuntimeParams(
        sparse_attn_indices=torch.zeros(1, dtype=torch.int32) if sparse else None
    )
    monkeypatch.setattr(
        "tensorrt_llm._torch.attention.backends.trtllm.prepare_sparse_runtime_params",
        lambda *args: sparse_params,
    )
    attn = Mock(spec=TrtllmAttention)
    mla = MLAParams(kv_lora_rank=8, qk_nope_head_dim=4, qk_rope_head_dim=2)
    attn.attn_layer_config = AttentionLayerConfig(
        layer_idx=0, num_heads=2, num_kv_heads=1, head_dim=10, mla_params=mla
    )
    attn.print_skip_softmax_stat = False
    attn._ensure_rope_table_size = Mock()
    attn._attention_partitions = MethodType(TrtllmAttention._attention_partitions, attn)
    fmha = Mock()
    attn._fmha_manager = Mock()
    attn._fmha_manager.select.return_value = fmha

    metadata = Mock(spec=TrtllmAttentionMetadata)
    metadata.token_major_gen_view.return_value = None
    metadata.presented_token_major.return_value = nullcontext()
    metadata.is_cross = False
    metadata.enable_flash_mla = False
    metadata.spec_bl_tree_first_sparse_mask_offset_kv = None
    metadata.spec_decoding_bl_tree_mask = None
    metadata.max_context_q_len_override = None
    metadata.kv_cache_manager = None
    metadata.locality_domain_enabled = False
    lengths = torch.ones(1, dtype=torch.int32)
    metadata.kv_lens_cuda_runtime = lengths
    metadata.kv_lens_runtime = lengths
    metadata.prompt_lens_cuda_runtime = lengths
    metadata.prompt_lens_cpu_runtime = lengths
    metadata.host_request_types_runtime = lengths
    metadata.max_seq_len = 8

    has_kv = input_type == AttentionInputType.context_only and not sparse
    q_head_dim = (mla.qk_nope_head_dim if has_kv else mla.kv_lora_rank) + mla.qk_rope_head_dim
    q = torch.empty((1, attn.attn_layer_config.num_heads * q_head_dim))
    k = torch.empty_like(q) if has_kv else None
    v = torch.empty_like(q) if has_kv else None
    forward_args = AttentionForwardArgs(
        output=torch.empty_like(q),
        attention_input_type=input_type,
        is_fused_qkv=initial_fused_qkv,
    )

    output = TrtllmAttention.forward(attn, q, k, v, metadata, forward_args)

    metadata.presented_token_major.assert_called_once_with(None)
    attn._fmha_manager.select.assert_called_once_with(
        attn.attn_layer_config, q, k, v, metadata, forward_args
    )
    fmha.forward.assert_called_once_with(q, k, v, metadata, forward_args)
    assert forward_args.sparse_runtime_params is sparse_params
    assert not forward_args.is_fused_qkv
    assert forward_args.update_kv_cache
    assert output is forward_args.output


@pytest.mark.cpu_only
@pytest.mark.parametrize("fmha_cls", FMHA_LIBS.values(), ids=FMHA_LIBS.keys())
@pytest.mark.parametrize("threshold", [0.0, 0.1])
@pytest.mark.parametrize("implementation_available", [False, True])
def test_availability_checks_capabilities_before_implementation(
    fmha_cls: type[Fmha],
    threshold: float,
    implementation_available: bool,
) -> None:
    attn = cast(AttentionLayerConfig, FakeAttention())
    attn.skip_correction_threshold = threshold
    capability_supported = threshold == 0.0 or fmha_cls in NATIVE_FMHA_LIBS

    with patch.object(fmha_cls, "_is_available", return_value=implementation_available) as hook:
        assert fmha_cls.is_available(attn) is (capability_supported and implementation_available)
        if capability_supported:
            hook.assert_called_once_with(attn)
        else:
            hook.assert_not_called()


@pytest.mark.cpu_only
@pytest.mark.parametrize("phase", [None, FmhaPhase.CONTEXT, FmhaPhase.GENERATION])
@pytest.mark.parametrize("supported", [False, True])
def test_support_forwards_request_and_phase(phase: FmhaPhase | None, supported: bool) -> None:
    attn = cast(AttentionLayerConfig, FakeAttention())
    fmha = _MinimalFmha(attn)
    q, k, v = (torch.empty((2, 4)) for _ in range(3))
    metadata = Mock(spec=TrtllmAttentionMetadata)
    forward_args = AttentionForwardArgs()

    with patch.object(fmha, "_is_supported", return_value=supported) as hook:
        assert fmha.is_supported(q, k, v, metadata, forward_args, phase=phase) is supported
        hook.assert_called_once_with(q, k, v, metadata, forward_args, phase=phase)


@pytest.mark.cpu_only
def test_default_hooks_accept_requests() -> None:
    attn = cast(AttentionLayerConfig, FakeAttention())
    fmha = _MinimalFmha(attn)

    assert _MinimalFmha.is_available(attn)
    assert fmha.is_supported(
        torch.empty((2, 4)), None, None, Mock(spec=TrtllmAttentionMetadata), AttentionForwardArgs()
    )


@pytest.mark.cpu_only
def test_inherited_availability_hook_uses_subclass_capabilities() -> None:
    class _SkipCorrectionFmha(_MinimalFmha):
        supports_skip_correction = True

        @classmethod
        def _is_available(cls, attn: AttentionLayerConfig) -> bool:
            return super()._is_available(attn)

    attn = cast(AttentionLayerConfig, FakeAttention())
    attn.skip_correction_threshold = 0.1

    assert not _MinimalFmha.is_available(attn)
    assert _SkipCorrectionFmha.is_available(attn)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("capability", "request_args"),
    [
        (
            "supports_block_sparse_inputs",
            {
                "sparse_runtime_params": SparseRuntimeParams(
                    block_sparse_inputs=BlockSparseForwardInputs(
                        q_block_size=64,
                        kv_block_size=64,
                        exact_block_bits=torch.zeros((1, 1, 1, 1), dtype=torch.int32),
                    )
                )
            },
        ),
        ("supports_per_tensor_fp8", {"qk_fp8_per_tensor": True}),
        ("supports_per_tensor_fp8", {"v_fp8_per_tensor": True}),
        ("supports_sage_smooth_v", {"sage_attn_smooth_v": True}),
        (
            "supports_variable_window",
            {
                "variable_window_token_starts": torch.zeros(1, dtype=torch.int32),
                "variable_window_token_ends": torch.zeros(1, dtype=torch.int32),
            },
        ),
    ],
)
@pytest.mark.parametrize("requested", [False, True])
@pytest.mark.parametrize("supported", [False, True])
def test_support_checks_capabilities_before_implementation(
    capability: str, request_args: dict, requested: bool, supported: bool
) -> None:
    _CapableFmha = type("_CapableFmha", (_MinimalFmha,), {capability: True})

    attn = cast(AttentionLayerConfig, FakeAttention())
    q, k, v = (torch.empty((2, 4)) for _ in range(3))
    metadata = Mock(spec=TrtllmAttentionMetadata)
    forward_args = AttentionForwardArgs(**request_args) if requested else AttentionForwardArgs()

    for fmha in (_MinimalFmha(attn), _CapableFmha(attn)):
        capability_supported = not requested or getattr(fmha, capability)
        with patch.object(fmha, "_is_supported", return_value=supported) as hook:
            assert fmha.is_supported(q, k, v, metadata, forward_args) is (
                capability_supported and supported
            )
            if capability_supported:
                hook.assert_called_once_with(q, k, v, metadata, forward_args, phase=None)
            else:
                hook.assert_not_called()


@pytest.mark.cpu_only
def test_variable_window_gate_allows_generation_phase() -> None:
    attn = cast(AttentionLayerConfig, FakeAttention())
    fmha = _MinimalFmha(attn)
    q = torch.empty((2, 4))
    metadata = Mock(spec=TrtllmAttentionMetadata)
    forward_args = AttentionForwardArgs(
        variable_window_token_starts=torch.zeros(1, dtype=torch.int32),
        variable_window_token_ends=torch.zeros(1, dtype=torch.int32),
    )

    assert not fmha.is_supported(q, None, None, metadata, forward_args, phase=FmhaPhase.CONTEXT)
    assert fmha.is_supported(q, None, None, metadata, forward_args, phase=FmhaPhase.GENERATION)
    assert not FMHA_LIBS["fmha_v2"].supports_variable_window
    assert not FMHA_LIBS["unfused"].supports_variable_window
    assert FMHA_LIBS["trtllm_gen"].supports_variable_window


@pytest.mark.cpu_only
def test_native_libraries_filter_static_sm_availability(monkeypatch: pytest.MonkeyPatch) -> None:
    from tensorrt_llm._torch.attention.backends.fmha import flash_mla, fmha_v2, trtllm_gen, xqa

    attn = FakeAttention()
    attn.head_dim = 128
    monkeypatch.setattr(trtllm_gen, "is_sm_100f", lambda: True)
    monkeypatch.setattr(fmha_v2, "is_sm_100f", lambda: True)
    monkeypatch.setattr(xqa, "is_sm_100f", lambda: True)
    monkeypatch.setattr(flash_mla, "get_sm_version", lambda: 100)
    assert trtllm_gen.TrtllmGenFmha.is_available(cast(AttentionLayerConfig, attn))
    assert not fmha_v2.FmhaV2Fmha.is_available(cast(AttentionLayerConfig, attn))
    assert not xqa.XqaFmha.is_available(cast(AttentionLayerConfig, attn))
    assert not flash_mla.FlashMlaFmha.is_available(cast(AttentionLayerConfig, attn))

    attn.head_dim = 72
    assert fmha_v2.FmhaV2Fmha.is_available(cast(AttentionLayerConfig, attn))

    monkeypatch.setattr(trtllm_gen, "is_sm_100f", lambda: False)
    monkeypatch.setattr(fmha_v2, "is_sm_100f", lambda: False)
    monkeypatch.setattr(xqa, "is_sm_100f", lambda: False)
    monkeypatch.setattr(flash_mla, "get_sm_version", lambda: 90)
    assert not trtllm_gen.TrtllmGenFmha.is_available(cast(AttentionLayerConfig, attn))
    assert fmha_v2.FmhaV2Fmha.is_available(cast(AttentionLayerConfig, attn))
    assert xqa.XqaFmha.is_available(cast(AttentionLayerConfig, attn))


@pytest.mark.cpu_only
def test_metadata_host_len_caches_reuse_and_invalidate(monkeypatch: pytest.MonkeyPatch) -> None:
    """Host max-length reductions are cached across layers and invalidated on updates or view swaps."""
    from tensorrt_llm._torch.attention.backends import trtllm as trtllm_backend

    host_max = Mock(wraps=phased._host_max)
    monkeypatch.setattr(trtllm_backend, "_host_max", host_max)

    metadata = TrtllmAttentionMetadata.__new__(TrtllmAttentionMetadata)
    metadata._num_contexts = 2
    metadata._num_generations = 2
    metadata.enable_flash_mla = False
    metadata.fp4_mla_state = None
    metadata.mixed_precision_staging = None
    metadata.enable_ragged_verification = False
    metadata.locality_domain_enabled = False
    metadata.locality_domain_cute_dsl_mla_split_plans = None
    metadata.max_num_requests = 4
    metadata.max_num_sequences = 4
    metadata.kv_cache_block_offsets = None
    prompt = torch.tensor([3, 5, 1, 1], dtype=torch.int32)
    kv = torch.tensor([3, 6, 9, 12], dtype=torch.int32)
    metadata._bind_runtime_views(
        kv_lens_cuda=kv,
        kv_lens=kv,
        prompt_lens_cuda=prompt,
        prompt_lens_cpu=prompt,
        host_request_types=torch.tensor([0, 0, 1, 1], dtype=torch.int32),
    )

    assert metadata.context_max_lens() == (5, 6)
    assert metadata.context_max_lens() == (5, 6)
    assert host_max.call_count == 2

    assert metadata.generation_max_kv_len() == 12
    assert metadata.generation_max_kv_len() == 12
    assert host_max.call_count == 3

    # In-place update followed by lifecycle invalidation recomputes the maxima.
    kv[1] = 8
    kv[3] = 15
    metadata.on_update_kv_lens()
    assert metadata.context_max_lens() == (5, 8)
    assert metadata.generation_max_kv_len() == 15
    assert host_max.call_count == 6

    # Equal-size tensor swap at fixed counts must miss the tensor-identity cache.
    prompt2 = torch.tensor([4, 7, 1, 1], dtype=torch.int32)
    kv2 = torch.tensor([4, 10, 11, 17], dtype=torch.int32)
    metadata.prompt_lens_cpu_runtime = prompt2
    metadata.kv_lens_runtime = kv2
    assert metadata.context_max_lens() == (7, 10)
    assert metadata.generation_max_kv_len() == 17

    # Changing num_contexts with the exact same tensors must recompute both slices.
    metadata._num_contexts = 1
    metadata._num_generations = 3
    assert metadata.context_max_lens() == (4, 4)
    assert metadata.generation_max_kv_len() == 17
    metadata._num_contexts = 2
    metadata._num_generations = 2
    metadata.prompt_lens_cpu_runtime = prompt
    metadata.kv_lens_runtime = kv
    assert metadata.context_max_lens() == (5, 8)
    assert metadata.generation_max_kv_len() == 15

    # Every lifecycle invalidation method must clear stale maxima after in-place writes.
    metadata.draft_replay_swapped_attrs = {}
    metadata.kv_cache_manager = None
    metadata.is_cuda_graph = False
    metadata.use_spec_decoding = False
    metadata.is_spec_decoding_enabled = False
    metadata.is_spec_dec_tree = False
    metadata.is_spec_dec_dynamic_tree = False
    metadata.spec_decoding_position_offsets = None
    metadata.spec_decoding_packed_mask = None
    metadata.spec_decoding_generation_lengths = None
    metadata.spec_decoding_use = None
    metadata._saved_tensors = {}
    metadata.enable_context_mla_with_cached_kv = False
    monkeypatch.setattr(trtllm_backend, "get_sm_version", lambda: 90)
    lifecycle_steps = [
        lambda: metadata._bind_runtime_views(
            kv_lens_cuda=kv,
            kv_lens=kv,
            prompt_lens_cuda=prompt,
            prompt_lens_cpu=prompt,
            host_request_types=torch.tensor([0, 0, 1, 1], dtype=torch.int32),
        ),
        lambda: metadata.update_for_spec_dec(),
        lambda: metadata.restore_from_spec_dec(),
        lambda: metadata.swap_for_draft("mixed_precision_staging", None),
        lambda: metadata.restore_draft_swaps(),
        lambda: metadata.update_spec_dec_param(
            batch_size=4,
            is_spec_decoding_enabled=False,
            is_spec_dec_tree=False,
            is_spec_dec_dynamic_tree=False,
            max_draft_len=0,
            max_total_draft_tokens=0,
        ),
    ]
    for step_idx, invalidate in enumerate(lifecycle_steps, start=1):
        new_ctx_max = 10 + step_idx
        new_gen_max = 20 + step_idx
        kv[1] = new_ctx_max
        kv[3] = new_gen_max
        invalidate()
        assert metadata.context_max_lens() == (5, new_ctx_max)
        assert metadata.generation_max_kv_len() == new_gen_max

    # Cached TokenMajorGenView is reused across layers so presented_token_major hits the cache.
    metadata.enable_ragged_verification = True
    metadata.ragged_verify_lens = torch.tensor([1, 1], dtype=torch.int32)
    metadata._attn_num_rows = 4
    metadata.attn_row_kv_lens_cuda = torch.tensor([3, 8, 19, 20], dtype=torch.int32)
    metadata.attn_row_kv_lens_host = torch.tensor([3, 8, 19, 20], dtype=torch.int32)
    metadata.attn_row_prompt_lens_cpu = torch.tensor([3, 5, 1, 1], dtype=torch.int32)
    metadata.attn_row_prompt_lens_cuda = torch.tensor([3, 5, 1, 1], dtype=torch.int32)
    metadata.attn_row_request_types_host = torch.tensor([0, 0, 1, 1], dtype=torch.int32)
    metadata.attn_row_block_offsets = torch.zeros((1, 4, 2, 4), dtype=torch.int32)
    metadata._seq_lens = torch.tensor([3, 5, 1, 1], dtype=torch.int32)
    metadata.kv_lens_cuda = kv.clone()
    metadata.attn_row_req_idx_cuda = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
    metadata.attn_row_kv_correction_cuda = torch.zeros(4, dtype=torch.int32)
    view_a = metadata.token_major_gen_view()
    view_b = metadata.token_major_gen_view()
    assert view_a is not None and view_a is view_b
    calls_before_tm = host_max.call_count
    with metadata.presented_token_major(view_a):
        assert metadata.generation_max_kv_len() == 20
    with metadata.presented_token_major(view_b):
        assert metadata.generation_max_kv_len() == 20
    assert host_max.call_count == calls_before_tm + 1
    metadata.on_update_kv_lens()
    view_c = metadata.token_major_gen_view()
    assert view_c is not None and view_c is not view_a
    metadata.enable_ragged_verification = False
    metadata.ragged_verify_lens = None
    metadata._attn_num_rows = 0

    # Multi-layer PhasedFmha.forward() reuses cached reductions across layers.
    class _CountingPhasedFmha(PhasedFmha):
        REQUIRES_PAGED_KV = False
        NEEDS_BLOCK_EXTENT = False

        def run_context(self, params) -> None:
            pass

        def run_generation(self, params) -> None:
            pass

    attn_l0 = FakeAttention()
    attn_l1 = FakeAttention()
    fmha_l0 = _CountingPhasedFmha(cast(AttentionLayerConfig, attn_l0))
    fmha_l1 = _CountingPhasedFmha(cast(AttentionLayerConfig, attn_l1))
    metadata._num_contexts = 2
    metadata._num_generations = 2
    metadata._num_ctx_tokens = 8
    metadata.cache_indirection = None
    metadata.beam_width = 1
    metadata.cross = None
    metadata.workspace = torch.empty(0, dtype=torch.int8)
    metadata.cuda_graph_workspace = None
    metadata.kv_lens_runtime = kv
    metadata.prompt_lens_cpu_runtime = prompt
    metadata.on_update_kv_lens()
    q_mixed = torch.empty((10, (attn_l0.num_heads + 2 * attn_l0.num_kv_heads) * attn_l0.head_dim))
    fwd_mixed = AttentionForwardArgs(
        output=torch.empty((10, attn_l0.num_heads * attn_l0.head_dim)),
        is_fused_qkv=True,
        attention_window_size=64,
        attention_input_type=AttentionInputType.mixed,
    )
    calls_before_fmha = host_max.call_count
    fmha_l0.forward(q_mixed, None, None, metadata, fwd_mixed)
    fmha_l1.forward(q_mixed, None, None, metadata, fwd_mixed)
    # 2 reductions for context (prompt + kv) + 1 for generation across both layers combined.
    assert host_max.call_count == calls_before_fmha + 3

    # Steady decode advances kv_lens_runtime in place without calling prepare().
    metadata._num_contexts = 0
    metadata._num_generations = 2
    metadata.mamba_metadata = None
    metadata._seq_lens = torch.tensor([1, 1], dtype=torch.int32)
    steady_kv = torch.tensor([9, 12], dtype=torch.int32)
    metadata.kv_lens = steady_kv.clone()
    metadata.kv_lens_cuda = steady_kv.clone()
    metadata.host_total_kv_lens = torch.zeros(2, dtype=torch.int64)
    metadata._bind_runtime_views(
        kv_lens_cuda=metadata.kv_lens_cuda,
        kv_lens=steady_kv,
        prompt_lens_cuda=prompt[:2],
        prompt_lens_cpu=prompt[:2],
        host_request_types=torch.tensor([1, 1], dtype=torch.int32),
    )
    calls_before = host_max.call_count
    assert metadata.generation_max_kv_len() == 12
    assert metadata.generation_max_kv_len() == 12
    assert host_max.call_count == calls_before + 1
    metadata.prepare_steady_gen_step(2, refresh_block_offsets=False)
    assert metadata.generation_max_kv_len() == 13
    assert host_max.call_count == calls_before + 2

    # Encoder CUDA graph replay updates _seq_lens in place and invalidates cached maxima.
    metadata._num_contexts = 2
    metadata._num_generations = 0
    enc_lens = torch.tensor([4, 6], dtype=torch.int32)
    metadata._seq_lens = enc_lens
    metadata._bind_runtime_views(
        kv_lens_cuda=enc_lens,
        kv_lens=enc_lens,
        prompt_lens_cuda=enc_lens,
        prompt_lens_cpu=enc_lens,
        host_request_types=torch.tensor([0, 0], dtype=torch.int32),
    )
    assert metadata.context_max_lens() == (6, 6)
    metadata.prepare_encoder_cuda_graph_replay([5, 9], padded_num_tokens=14)
    assert metadata.context_max_lens() == (9, 9)


@pytest.mark.cpu_only
@pytest.mark.parametrize("separate_kv", [False, True], ids=["fused_qkv", "separate_kv"])
def test_context_params_skips_host_sum_for_fused_qkv(
    monkeypatch: pytest.MonkeyPatch, separate_kv: bool
) -> None:
    """Fused QKV calls do not run the separate-KV host length sum."""
    attn = FakeAttention()
    attn.num_heads = 2
    fmha = PhasedFmha(cast(AttentionLayerConfig, attn))
    host_sum = Mock(wraps=phased._host_sum)
    monkeypatch.setattr(phased, "_host_sum", host_sum)
    metadata = Mock(spec=TrtllmAttentionMetadata)
    metadata.num_contexts = 2
    metadata.num_ctx_tokens = 8
    metadata.kv_lens_runtime = torch.tensor([3, 6], dtype=torch.int32)
    metadata.kv_lens_cuda_runtime = metadata.kv_lens_runtime.clone()
    metadata.prompt_lens_cuda_runtime = torch.tensor([3, 5], dtype=torch.int32)
    metadata.cache_indirection = None
    metadata.beam_width = 1
    metadata.tokens_per_block = 32
    metadata.is_cross = False
    q_heads = attn.num_heads if separate_kv else attn.num_heads + 2 * attn.num_kv_heads
    q = torch.randn(metadata.num_ctx_tokens, q_heads * attn.head_dim)
    k, v = (
        (torch.randn(9, attn.num_kv_heads * attn.head_dim) for _ in range(2))
        if separate_kv
        else (None, None)
    )
    forward_args = AttentionForwardArgs(
        output=torch.empty(metadata.num_ctx_tokens, attn.num_heads * attn.head_dim),
        is_fused_qkv=not separate_kv,
        attention_window_size=64,
    )

    params = fmha.context_params(
        q, k, v, metadata, forward_args, torch.empty(0, dtype=torch.int8), 0, 5, 6
    )

    if separate_kv:
        host_sum.assert_called_once_with(metadata.kv_lens_runtime, 0, 2)
        assert params.key_input is k and params.value_input is v
    else:
        host_sum.assert_not_called()
        assert params.key_input is None and params.value_input is None
