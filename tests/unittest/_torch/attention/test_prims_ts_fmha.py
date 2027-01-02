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

import math
from collections.abc import Callable, Iterator
from dataclasses import MISSING, asdict, fields, replace
from types import SimpleNamespace
from unittest.mock import Mock, create_autospec

import pytest
import torch
from packaging.version import Version

import tensorrt_llm._torch.attention.backends.fmha.prims_ts as prims_ts_module
import tensorrt_llm._torch.attention.backends.fmha.utils as fmha_utils
import tensorrt_llm._torch.attention.backends.prims_ts as prims_ts_package
import tensorrt_llm._torch.attention.backends.prims_ts.context as prims_context_module
import tensorrt_llm._torch.attention.backends.prims_ts.decode as prims_decode_module
import tensorrt_llm._torch.attention.backends.prims_ts.mla_decode as prims_mla_module
from tensorrt_llm._torch.attention.backends.fmha.fallback import NATIVE_FMHA_LIBS
from tensorrt_llm._torch.attention.backends.fmha.interface import FmhaPhase
from tensorrt_llm._torch.attention.backends.fmha.phased import FmhaParams
from tensorrt_llm._torch.attention.backends.fmha.prims_ts import PrimsTSFmha
from tensorrt_llm._torch.attention.backends.fmha.prims_ts_mla_warmup import _ScaleKind
from tensorrt_llm._torch.attention.backends.fmha.registry import get_enabled_fmha_lib_classes
from tensorrt_llm._torch.attention.backends.interface import (
    AttentionForwardArgs,
    AttentionInputType,
    AttentionMetadata,
    PredefinedAttentionMask,
)
from tensorrt_llm._torch.attention.backends.sparse.dsa.cache_manager import (
    DSACacheManager,
    DSACacheManagerV2,
)
from tensorrt_llm._torch.attention.backends.sparse.params import SparseRuntimeParams
from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttention
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
    KVCacheLayerOwner,
    KVCacheLayerSpec,
    KVCacheManagerV2,
    Role,
)
from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheManager
from tensorrt_llm.bindings import DataType
from tensorrt_llm.bindings.internal.batch_manager import CacheType
from tensorrt_llm.llmapi.llm_args import KvCacheConfig
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.quantization.mode import QuantMode


@pytest.fixture(autouse=True)
def _reset_workspace_size_caches() -> Iterator[None]:
    prims_ts_module._get_cached_workspace_size_functions.cache_clear()
    yield
    prims_ts_module._get_cached_workspace_size_functions.cache_clear()


class _TensorSpec:
    """Minimal tensor-like object for the pure support predicate."""

    def __init__(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        *,
        device: str = "cuda",
        contiguous: bool = True,
    ) -> None:
        self.shape = shape
        self.dtype = dtype
        self.device = torch.device(device)
        self.ndim = len(shape)
        self._contiguous = contiguous

    def is_contiguous(self) -> bool:
        return self._contiguous

    def numel(self) -> int:
        return math.prod(self.shape)

    def element_size(self) -> int:
        return self.dtype.itemsize

    def stride(self, dim: int) -> int:
        if dim == 1:
            return 1
        return self.shape[1] if self._contiguous else self.shape[1] * 2


class _Attention:
    _ensure_rope_table_size: Mock
    get_local_layer_idx: Callable[[AttentionMetadata], int]
    out_head_size = TrtllmAttention.out_head_size

    def __init__(
        self,
        *,
        head_dim: int = 128,
        is_mla: bool = False,
        num_heads: int = 8,
        num_kv_heads: int | None = None,
    ) -> None:
        self.num_heads = num_heads
        self.num_kv_heads = (1 if is_mla else 2) if num_kv_heads is None else num_kv_heads
        self.head_dim = head_dim
        self.is_mla_enable = is_mla
        self.kv_lora_rank = 512 if is_mla else None
        self.qk_rope_head_dim = 64 if is_mla else None
        self.qk_nope_head_dim = 128 if is_mla else None
        self.v_head_dim = 128 if is_mla else None
        self.rope_append = True
        self.predicted_tokens_per_seq = 1
        self.sparse_params = None
        self.skip_correction_threshold = 0.0
        self.position_embedding_type = 0
        self.quant_mode = 0
        self.q_scaling = 1.0
        self.attention_chunk_size = 0
        self.rope_dim = head_dim
        self.layer_idx = 3
        self.local_layer_idx = 0
        self.rope_params = SimpleNamespace(
            dim=head_dim,
            theta=10000.0,
            scale_type=0,
            scale=1.0,
            max_positions=4096,
        )
        self.rotary_inv_freq = None
        self.rotary_cos_sin = None


def _make_v1_manager(*, mla_kv_cache_residual_dim: int = 0, **attributes: object) -> KVCacheManager:
    if mla_kv_cache_residual_dim:
        manager = object.__new__(DSACacheManager)
        manager.mla_kv_cache_residual_dim = mla_kv_cache_residual_dim
    else:
        manager = object.__new__(KVCacheManager)
    for name, value in attributes.items():
        setattr(manager, name, value)
    return manager


def _make_v2_manager(
    *, mla_kv_cache_residual_dim: int = 0, **attributes: object
) -> KVCacheManagerV2:
    if mla_kv_cache_residual_dim:
        manager = object.__new__(DSACacheManagerV2)
        manager.mla_kv_cache_residual_dim = mla_kv_cache_residual_dim
    else:
        manager = object.__new__(KVCacheManagerV2)
    manager._use_per_layer_page_tables = False
    manager.layer_offsets = {3: 0}
    for name, value in attributes.items():
        setattr(manager, name, value)
    return manager


PRE_MERGE_CELLS = {
    "test_supported_matrix": lambda params: params["case"].get("use_kv_cache_v2", False),
    "test_unsupported_matrix_falls_through": lambda params: params["case"].get(
        "use_kv_cache_v2", False
    ),
}


def _support_result(
    *,
    attention_input_type: AttentionInputType,
    head_dim: int = 128,
    num_heads: int = 8,
    num_kv_heads: int | None = None,
    dtype: torch.dtype = torch.bfloat16,
    output_dtype: torch.dtype | None = None,
    kv_dtype: DataType | None = None,
    quant_mode: QuantMode = QuantMode(0),
    mla_fp8_inputs: dict | None = None,
    tokens_per_block: int = 32,
    is_mla: bool = False,
    is_fused_qkv: bool | None = None,
    has_separate_kv: bool = False,
    has_paged_cache: bool = True,
    is_cross: bool = False,
    beam_width: int = 1,
    use_spec_decoding: bool = False,
    is_spec_dec_tree: bool = False,
    query_width: int = 1,
    query_lens: list[int] | None = None,
    helix: bool = False,
    helix_spec_valid: bool = False,
    kv_lens_override: list[int] | None = None,
    metadata_overrides: dict | None = None,
    forward_overrides: dict | None = None,
    has_attention_sinks: bool = False,
    has_relative_attention_bias: bool = False,
    has_sparse_attention: bool = False,
    has_sparse_runtime_metadata: bool = False,
    position_embedding_type: int = 0,
    kv_lora_rank: int | None = None,
    qk_rope_head_dim: int | None = None,
    qk_nope_head_dim: int | None = None,
    v_head_dim: int | None = None,
    mla_kv_cache_residual_dim: int = 0,
    has_output: bool = True,
    attention_window_size: int = 128,
    attention_chunk_size: int = 0,
    max_seq_len: int = 128,
    kv_layout: str = "HND",
    num_kv_cache_pools: int = 1,
    use_kv_cache_v2: bool = False,
    enable_swa_scratch_reuse: bool = False,
    phase: FmhaPhase | None = None,
) -> tuple[bool, str]:
    attn = _Attention(
        head_dim=head_dim,
        is_mla=is_mla,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
    )
    if is_fused_qkv is None:
        is_fused_qkv = not is_mla
    attn.position_embedding_type = position_embedding_type
    attn.quant_mode = quant_mode
    attn.attention_chunk_size = attention_chunk_size
    if has_sparse_attention:
        attn.sparse_params = SimpleNamespace(algorithm="mqa_gqa")
    if kv_lora_rank is not None:
        attn.kv_lora_rank = kv_lora_rank
    if qk_rope_head_dim is not None:
        attn.qk_rope_head_dim = qk_rope_head_dim
    if qk_nope_head_dim is not None:
        attn.qk_nope_head_dim = qk_nope_head_dim
    if v_head_dim is not None:
        attn.v_head_dim = v_head_dim

    output_dtype = dtype if output_dtype is None else output_dtype
    if kv_dtype is None:
        kv_dtype = DataType.BF16 if dtype == torch.bfloat16 else DataType.HALF
    q_width = attn.num_heads * head_dim
    if is_fused_qkv and not is_mla:
        q_width += 2 * attn.num_kv_heads * head_dim
    num_tokens = 4 * query_width
    q = _TensorSpec((num_tokens, q_width), dtype)
    mla_context = is_mla and attention_input_type == AttentionInputType.context_only
    output_width = attn.num_heads * (
        attn.v_head_dim if mla_context else 512 if is_mla else head_dim
    )
    forward_args = AttentionForwardArgs(
        output=_TensorSpec((num_tokens, output_width), output_dtype) if has_output else None,
        attention_input_type=attention_input_type,
        attention_mask=PredefinedAttentionMask.CAUSAL,
        attention_window_size=attention_window_size,
        attention_sinks=torch.empty(1) if has_attention_sinks else None,
        relative_attention_bias=torch.empty(1) if has_relative_attention_bias else None,
        is_fused_qkv=is_fused_qkv,
    )
    if quant_mode.has_fp8_kv_cache():
        forward_args.kv_scale_orig_quant = _TensorSpec((1,), torch.float32)
        forward_args.kv_scale_quant_orig = _TensorSpec((1,), torch.float32)
    if is_mla and quant_mode.has_fp8_kv_cache():
        forward_args.quant_q_buffer = _TensorSpec(q.shape, torch.uint8)
        forward_args.bmm1_scale = _TensorSpec((2,), torch.float32)
        forward_args.bmm2_scale = _TensorSpec((1,), torch.float32)
    if mla_fp8_inputs is not None:
        forward_args = replace(forward_args, **mla_fp8_inputs)
    if helix:
        forward_args.softmax_stats_tensor = _TensorSpec(
            (num_tokens, attn.num_heads, 2), torch.float32
        )
    if forward_overrides is not None:
        forward_args = replace(forward_args, **forward_overrides)
    if has_sparse_runtime_metadata:
        forward_args.sparse_runtime_params = SparseRuntimeParams(sparse_kv_indices=torch.empty(1))
    if attention_input_type == AttentionInputType.context_only:
        num_contexts, num_generations, num_ctx_tokens = 1, 0, 4
        kv_lens = [4]
    elif attention_input_type == AttentionInputType.generation_only:
        num_contexts, num_generations, num_ctx_tokens = 0, 4, 0
        kv_lens = [min(length, max_seq_len) for length in (128, 96, 64, 32)]
    else:
        num_contexts, num_generations, num_ctx_tokens = 1, 1, 3
        kv_lens = [3, 128]
    if use_kv_cache_v2:
        kv_cache_manager = _make_v2_manager(
            mla_kv_cache_residual_dim=mla_kv_cache_residual_dim,
            dtype=kv_dtype,
            impl=SimpleNamespace(get_page_index_upper_bound=lambda *args: 128),
            enable_swa_scratch_reuse=enable_swa_scratch_reuse,
            num_local_layers=1,
            num_pools=num_kv_cache_pools,
            kv_offset=torch.full((num_kv_cache_pools,), 128, dtype=torch.int32),
        )
    else:
        kv_cache_manager = _make_v1_manager(
            mla_kv_cache_residual_dim=mla_kv_cache_residual_dim,
            dtype=kv_dtype,
            impl=SimpleNamespace(),
            num_local_layers=1,
            num_pools=num_kv_cache_pools,
            host_kv_cache_block_offsets=torch.tensor(
                [[[[0], [128]]]],
                dtype=torch.int32,
            ),
        )
    metadata = SimpleNamespace(
        helix_position_offsets=_TensorSpec((num_tokens,), torch.int32) if helix else None,
        helix_context_local_slots=None,
        helix_kv_bounds=None,
        helix_global_kv_lens=_TensorSpec((num_generations,), torch.int32) if helix else None,
        _helix_spec_tokens_valid=helix_spec_valid,
        num_sparse_topk=0,
        use_spec_decoding=use_spec_decoding,
        is_spec_dec_tree=is_spec_dec_tree,
        is_spec_dec_dynamic_tree=False,
        is_spec_decoding_enabled=use_spec_decoding,
        kv_cache_block_offsets=torch.empty(
            num_contexts + num_generations, 2, math.ceil(max_seq_len / tokens_per_block)
        )
        if has_paged_cache
        else None,
        host_kv_cache_pool_pointers=torch.empty(1),
        host_kv_cache_pool_mapping=torch.zeros((1, 2), dtype=torch.int32),
        kv_cache_manager=kv_cache_manager,
        is_cross=is_cross,
        beam_width=beam_width,
        tokens_per_block=tokens_per_block,
        kv_layout=kv_layout,
        num_contexts=num_contexts,
        num_generations=num_generations,
        num_ctx_tokens=num_ctx_tokens,
        kv_lens_runtime=torch.tensor(
            kv_lens_override if kv_lens_override is not None else kv_lens, dtype=torch.int32
        ),
        seq_lens=torch.tensor(
            query_lens
            if query_lens is not None
            else [query_width] * (num_contexts + num_generations),
            dtype=torch.int32,
        ),
        max_seq_len=max_seq_len,
    )
    if metadata_overrides is not None:
        for name, value in metadata_overrides.items():
            setattr(metadata, name, value)
    fmha = PrimsTSFmha(attn)
    k = _TensorSpec((4, attn.num_kv_heads * head_dim), dtype) if has_separate_kv else None
    v = (
        _TensorSpec(
            (4, attn.num_kv_heads * (attn.v_head_dim if mla_context else head_dim)),
            dtype,
            contiguous=not mla_context,
        )
        if has_separate_kv
        else None
    )
    return fmha._is_supported_with_reason(
        q,
        k,
        v,
        attn,
        metadata,
        forward_args,
        phase=phase,
    )


@pytest.mark.post_merge
@pytest.mark.cpu_only
@pytest.mark.parametrize("fp8", [False, True])
@pytest.mark.parametrize(
    "head_dim,v_head_dim,num_heads", [(128, 128, 6), (192, 128, 96), (256, 256, 12)]
)
def test_supports_mla_context(num_heads: int, fp8: bool, head_dim: int, v_head_dim: int) -> None:
    supported, reason = _support_result(
        attention_input_type=AttentionInputType.context_only,
        head_dim=head_dim,
        qk_nope_head_dim=head_dim - 64,
        v_head_dim=v_head_dim,
        is_mla=True,
        num_heads=num_heads,
        num_kv_heads=num_heads,
        has_separate_kv=True,
        is_fused_qkv=False,
        kv_dtype=DataType.FP8 if fp8 else DataType.BF16,
        quant_mode=QuantMode.from_description(use_fp8_kv_cache=fp8),
    )
    assert supported, reason


@pytest.mark.post_merge
@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "overrides,expected_reason",
    [
        ({"head_dim": 192, "v_head_dim": 256}, "supports QK/V"),
        ({"head_dim": 256, "v_head_dim": 128}, "supports QK/V"),
        ({"head_dim": 64, "v_head_dim": 64}, "supports QK/V"),
        ({"qk_nope_head_dim": 64}, "non-RoPE plus RoPE"),
        ({"kv_lora_rank": 256}, "cache preparation requires"),
        ({"qk_rope_head_dim": 32}, "cache preparation requires"),
    ],
)
def test_mla_context_rejects_unsupported_geometry(overrides: dict, expected_reason: str) -> None:
    args = dict(
        attention_input_type=AttentionInputType.context_only,
        head_dim=192,
        is_mla=True,
        num_heads=6,
        num_kv_heads=6,
        has_separate_kv=True,
        is_fused_qkv=False,
    )
    args.update(overrides)
    supported, reason = _support_result(**args)
    assert not supported
    assert expected_reason in reason


@pytest.mark.post_merge
@pytest.mark.cpu_only
@pytest.mark.parametrize("fp8", [False, True])
@pytest.mark.parametrize(
    "mask,store_stats,kv_len,spec_flags,helix",
    [
        (PredefinedAttentionMask.CAUSAL, False, 4, (True, False), True),
        (PredefinedAttentionMask.CAUSAL, True, 4, (False, True), True),
        (PredefinedAttentionMask.FULL, True, 4, (True, True), False),
        (PredefinedAttentionMask.FULL, True, 0, (True, True), True),
    ],
    ids=["fresh-helix-mixed", "final-chunk", "cached-chunk", "empty-cached-chunk"],
)
def test_supports_linear_mla_context(
    fp8: bool,
    spec_flags: tuple[bool, bool],
    mask: PredefinedAttentionMask,
    store_stats: bool,
    kv_len: int,
    helix: bool,
) -> None:
    num_heads = 12 if helix else 96
    supported, reason = _support_result(
        attention_input_type=AttentionInputType.context_only,
        head_dim=192,
        is_mla=True,
        num_heads=num_heads,
        num_kv_heads=num_heads,
        has_separate_kv=True,
        tokens_per_block=128,
        kv_dtype=DataType.FP8 if fp8 else DataType.BF16,
        quant_mode=QuantMode.from_description(use_fp8_kv_cache=fp8),
        helix=helix,
        metadata_overrides={
            "is_spec_decoding_enabled": spec_flags[0],
            "use_spec_decoding": spec_flags[1],
            "helix_context_local_slots": _TensorSpec((4,), torch.int32) if helix else None,
            "num_contexts": 3 if helix else 1,
            "num_generations": 5 if helix else 0,
        },
        forward_overrides={
            "attention_mask": mask,
            "softmax_stats_tensor": _TensorSpec((4, num_heads, 2), torch.float32)
            if store_stats
            else None,
        },
        # A generation request can own no KV on this rank, independently of context work.
        kv_lens_override=[kv_len] * 3 + [64, 64, 64, 64, 0] if helix else [kv_len],
    )
    assert supported, reason


@pytest.mark.post_merge
@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "overrides,expected_reason",
    [
        ({"is_spec_dec_tree": True}, "tree speculative"),
        ({"metadata_overrides": {"is_spec_dec_dynamic_tree": True}}, "tree speculative"),
        ({"forward_overrides": {"attention_mask_data": torch.empty(1)}}, "custom attention"),
        ({"helix": True}, "Helix parallelism"),
        (
            {
                "helix": True,
                "metadata_overrides": {"helix_context_local_slots": torch.empty(4)},
                "forward_overrides": {"latent_cache": torch.empty(4, 576)},
            },
            "Helix parallelism",
        ),
        (
            {
                "helix": True,
                "metadata_overrides": {"helix_context_local_slots": torch.empty(4)},
                "attention_input_type": AttentionInputType.mixed,
            },
            "Helix parallelism",
        ),
        ({"attention_input_type": AttentionInputType.mixed}, "speculative decoding"),
        (
            {
                "is_mla": False,
                "head_dim": 128,
                "num_kv_heads": 96,
                "is_fused_qkv": True,
                "has_separate_kv": False,
            },
            "speculative decoding",
        ),
        (
            {
                "kv_lens_override": [0, 64],
                "metadata_overrides": {"num_generations": 1},
                "forward_overrides": {
                    "attention_mask": PredefinedAttentionMask.FULL,
                    "softmax_stats_tensor": None,
                },
            },
            "at least one KV",
        ),
        (
            {"kv_lens_override": [129, 0], "metadata_overrides": {"num_generations": 1}},
            "configured maximum sequence length",
        ),
        (
            {"kv_lens_override": [4], "metadata_overrides": {"num_generations": 1}},
            "host KV lengths",
        ),
    ],
)
def test_rejects_unsupported_linear_mla_context(overrides: dict, expected_reason: str) -> None:
    args = dict(
        attention_input_type=AttentionInputType.context_only,
        head_dim=192,
        is_mla=True,
        num_heads=96,
        num_kv_heads=96,
        has_separate_kv=True,
        tokens_per_block=128,
        use_spec_decoding=True,
    )
    args.update(overrides)
    supported, reason = _support_result(**args)
    assert not supported
    assert expected_reason in reason


@pytest.mark.post_merge
@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "query_width,helix,page_size",
    [
        (1, False, 32),
        (1, True, 128),
        (6, False, 32),
        (6, True, 128),
        (8, False, 128),
        (8, True, 32),
    ],
)
def test_supports_uniform_linear_fp8_mla(query_width: int, helix: bool, page_size: int) -> None:
    supported, reason = _support_result(
        attention_input_type=AttentionInputType.generation_only,
        head_dim=576,
        is_mla=True,
        quant_mode=QuantMode.FP8_KV_CACHE,
        kv_dtype=DataType.FP8,
        use_spec_decoding=True,
        query_width=query_width,
        tokens_per_block=page_size,
        helix=helix,
        helix_spec_valid=query_width > 1,
        query_lens=[1] + [query_width] * 4 if helix else None,
        metadata_overrides={"num_contexts": 1, "num_ctx_tokens": 1} if helix else None,
        kv_lens_override=[129, 0, 0, 32, 64] if helix else None,
    )
    assert supported, reason


@pytest.mark.post_merge
@pytest.mark.cpu_only
def test_mla_generation_rejects_ragged_query_lengths() -> None:
    with pytest.raises(ValueError, match="fixed-query PrimTS MLA.*uniform per-request"):
        _support_result(
            attention_input_type=AttentionInputType.generation_only,
            head_dim=576,
            is_mla=True,
            quant_mode=QuantMode.FP8_KV_CACHE,
            kv_dtype=DataType.FP8,
            use_spec_decoding=True,
            query_width=6,
            query_lens=[1, 11, 6, 6],
        )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "query_lens,num_gen_tokens,expected",
    [
        (torch.tensor([3, 6, 6]), 12, True),
        (torch.tensor([3, 5, 7]), 12, False),
        (torch.tensor([3, 6, 6]), 11, False),
        (torch.tensor([3, 6, 6]), 0, False),
        (torch.tensor([3, 6]), 12, False),
        (torch.tensor([[3, 6, 6]]), 12, False),
        (torch.empty(3, device="meta", dtype=torch.int32), 12, False),
        (None, 12, False),
    ],
)
def test_generation_query_uniformity_uses_only_cpu_metadata(
    monkeypatch: pytest.MonkeyPatch,
    query_lens: torch.Tensor | None,
    num_gen_tokens: int,
    expected: bool,
) -> None:
    metadata = SimpleNamespace(num_contexts=1, num_generations=2, seq_lens=query_lens)
    device_read = Mock(side_effect=AssertionError("unexpected device read"))
    for name in ("cpu", "item", "to"):
        monkeypatch.setattr(torch.Tensor, name, device_read)
    assert (
        prims_ts_module._has_uniform_generation_query_lengths(metadata, num_gen_tokens) is expected
    )
    device_read.assert_not_called()


@pytest.mark.post_merge
@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "overrides,expected_reason",
    [
        ({"is_spec_dec_tree": True}, "tree speculative"),
        ({"metadata_overrides": {"is_spec_dec_dynamic_tree": True}}, "tree speculative"),
        ({"forward_overrides": {"attention_mask_data": torch.empty(1)}}, "custom attention"),
        ({"helix_spec_valid": False}, "prepared global lengths"),
        ({"forward_overrides": {"softmax_stats_tensor": None}}, "requires softmax statistics"),
        (
            {
                "forward_overrides": {
                    "softmax_stats_tensor": _TensorSpec((24, 8, 2), torch.bfloat16)
                }
            },
            "contiguous FP32",
        ),
        (
            {"metadata_overrides": {"helix_global_kv_lens": _TensorSpec((4,), torch.int64)}},
            "int32 global KV lengths",
        ),
        (
            {"metadata_overrides": {"helix_global_kv_lens": _TensorSpec((3,), torch.int32)}},
            "int32 global KV lengths",
        ),
        (
            {
                "metadata_overrides": {
                    "helix_global_kv_lens": _TensorSpec((4,), torch.int32, device="cpu")
                }
            },
            "int32 global KV lengths",
        ),
        (
            {
                "metadata_overrides": {
                    "helix_global_kv_lens": _TensorSpec((4,), torch.int32, contiguous=False)
                }
            },
            "int32 global KV lengths",
        ),
        (
            {"forward_overrides": {"attention_mask": PredefinedAttentionMask.FULL}},
            "requires a causal mask",
        ),
        ({"helix": False, "kv_lens_override": [0, 32, 64, 96]}, "at least one KV"),
        ({"mla_kv_cache_residual_dim": 64}, "full FP8 KV cache"),
    ],
)
def test_rejects_unsupported_mla_verification_layouts(
    overrides: dict, expected_reason: str
) -> None:
    args = dict(
        attention_input_type=AttentionInputType.generation_only,
        head_dim=576,
        is_mla=True,
        quant_mode=QuantMode.FP8_KV_CACHE,
        kv_dtype=DataType.FP8,
        use_spec_decoding=True,
        query_width=6,
        helix=True,
        helix_spec_valid=True,
    )
    args.update(overrides)
    supported, reason = _support_result(**args)
    assert not supported
    assert expected_reason in reason


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "case",
    [
        {
            "attention_input_type": AttentionInputType.context_only,
            "head_dim": 128,
        },
        {
            "attention_input_type": AttentionInputType.mixed,
            "head_dim": 256,
            "dtype": torch.float16,
        },
        {
            "attention_input_type": AttentionInputType.generation_only,
            "head_dim": 64,
            "dtype": torch.float16,
        },
        {
            "attention_input_type": AttentionInputType.generation_only,
            "head_dim": 576,
            "is_mla": True,
            "num_heads": 128,
        },
        {
            "attention_input_type": AttentionInputType.context_only,
            "num_kv_cache_pools": 2,
            "use_kv_cache_v2": True,
        },
        {
            "attention_input_type": AttentionInputType.context_only,
            "num_heads": 64,
            "num_kv_heads": 1,
        },
    ],
    ids=[
        "context",
        "mixed",
        "generation",
        "mla-generation",
        "v2-multi-pool",
        "context-gqa-ratio-over-32",
    ],
)
def test_supported_matrix(case: dict) -> None:
    supported, reason = _support_result(**case)

    assert supported, reason


@pytest.mark.cpu_only
@pytest.mark.parametrize("phase", list(AttentionInputType))
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("use_v2", [pytest.param(False, marks=pytest.mark.post_merge), True])
def test_fp8_standard_supported(phase, dtype, use_v2) -> None:
    supported, reason = _support_result(
        attention_input_type=phase,
        dtype=dtype,
        kv_dtype=DataType.FP8,
        quant_mode=QuantMode.FP8_KV_CACHE,
        use_kv_cache_v2=use_v2,
    )
    assert supported, reason


@pytest.mark.cpu_only
@pytest.mark.parametrize("num_heads", [6, 12, 64, 96, 128])
@pytest.mark.parametrize(
    "use_kv_cache_v2", [pytest.param(False, marks=pytest.mark.post_merge), True]
)
@pytest.mark.parametrize("tokens_per_block", [16, 32, 64, 128])
@pytest.mark.parametrize("max_seq_len", [64, 128], ids=["short-kv", "regular-kv"])
def test_fp8_mla_supported(
    num_heads: int, use_kv_cache_v2: bool, tokens_per_block: int, max_seq_len: int
) -> None:
    supported, reason = _support_result(
        attention_input_type=AttentionInputType.generation_only,
        head_dim=576,
        is_mla=True,
        num_heads=num_heads,
        quant_mode=QuantMode.FP8_KV_CACHE,
        kv_dtype=DataType.FP8,
        use_kv_cache_v2=use_kv_cache_v2,
        tokens_per_block=tokens_per_block,
        max_seq_len=max_seq_len,
    )
    assert supported, reason


@pytest.mark.cpu_only
@pytest.mark.post_merge
@pytest.mark.parametrize(
    ("overrides", "expected_reason"),
    [
        ({"quant_mode": QuantMode.INT8_KV_CACHE}, "only FP8 E4M3 KV-cache quantization"),
        ({"quant_mode": QuantMode.NVFP4_KV_CACHE}, "only FP8 E4M3 KV-cache quantization"),
        (
            {"quant_mode": QuantMode.FP8_KV_CACHE | QuantMode.INT8_KV_CACHE},
            "only FP8 E4M3 KV-cache quantization",
        ),
        ({"kv_dtype": DataType.BF16}, "FP8 E4M3 KV cache"),
        ({"quant_mode": QuantMode(0)}, "query and KV-cache dtypes"),
        ({"dtype": torch.float16}, "BF16 query input and output"),
        ({"output_dtype": torch.float8_e4m3fn}, "output dtype must match"),
        ({"has_separate_kv": True}, "MLA decode requires query-only input"),
        ({"is_fused_qkv": True}, "MLA decode requires query-only input"),
        ({"attention_input_type": AttentionInputType.context_only}, "MLA context supports QK/V"),
        ({"attention_input_type": AttentionInputType.mixed}, "dispatched separately"),
        ({"is_spec_dec_tree": True}, "tree speculative decoding"),
        ({"has_sparse_attention": True}, "sparse attention"),
    ],
)
def test_fp8_mla_unsupported(overrides: dict, expected_reason: str) -> None:
    case = dict(
        attention_input_type=AttentionInputType.generation_only,
        head_dim=576,
        is_mla=True,
        quant_mode=QuantMode.FP8_KV_CACHE,
        kv_dtype=DataType.FP8,
    )
    case.update(overrides)
    supported, reason = _support_result(**case)
    assert not supported
    assert expected_reason in reason


@pytest.mark.cpu_only
@pytest.mark.post_merge
@pytest.mark.parametrize(
    ("name", "buffer"),
    [
        ("quant_q_buffer", None),
        ("quant_q_buffer", _TensorSpec((4, 8 * 576), torch.bfloat16)),
        ("quant_q_buffer", _TensorSpec((1,), torch.uint8)),
        ("quant_q_buffer", _TensorSpec((4, 8 * 576), torch.uint8, device="cpu")),
        ("quant_q_buffer", _TensorSpec((4, 8 * 576), torch.uint8, contiguous=False)),
        ("bmm1_scale", None),
        ("bmm1_scale", _TensorSpec((2,), torch.float16)),
        ("bmm1_scale", _TensorSpec((2,), torch.float32, device="cpu")),
        ("bmm1_scale", _TensorSpec((2,), torch.float32, contiguous=False)),
        ("bmm2_scale", None),
        ("bmm2_scale", _TensorSpec((0,), torch.float32)),
    ],
)
def test_fp8_mla_requires_preprocessed_buffers(name: str, buffer: _TensorSpec | None) -> None:
    supported, reason = _support_result(
        attention_input_type=AttentionInputType.generation_only,
        head_dim=576,
        is_mla=True,
        quant_mode=QuantMode.FP8_KV_CACHE,
        kv_dtype=DataType.FP8,
        mla_fp8_inputs={name: buffer},
    )
    assert not supported
    assert name in reason


@pytest.mark.cpu_only
@pytest.mark.post_merge
@pytest.mark.parametrize("phase", [FmhaPhase.CONTEXT, FmhaPhase.GENERATION])
def test_phase_support_check_preserves_whole_request_semantics(phase: FmhaPhase) -> None:
    supported, reason = _support_result(
        attention_input_type=AttentionInputType.mixed,
        head_dim=64,
        phase=phase,
    )

    assert not supported
    assert "context head dimension" in reason

    supported, reason = _support_result(
        attention_input_type=AttentionInputType.mixed,
        kv_lens_override=[3, 0],
        phase=phase,
    )
    assert not supported
    assert "at least one KV" in reason


@pytest.mark.cpu_only
def test_fp8_support_uses_layer_storage_dtype() -> None:
    manager = _make_v2_manager(
        dtype=DataType.BF16,
        layer_specs=(SimpleNamespace(dtype=DataType.FP8),),
        enable_swa_scratch_reuse=False,
        kv_offset=torch.tensor([128], dtype=torch.int32),
    )
    supported, reason = _support_result(
        attention_input_type=AttentionInputType.mixed,
        quant_mode=QuantMode.FP8_KV_CACHE,
        metadata_overrides={"kv_cache_manager": manager},
    )
    assert supported, reason


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "selection,sm,is_mla,input_type,kernel_supported,expected",
    [
        (None, 107, True, AttentionInputType.generation_only, True, True),
        (None, 107, True, AttentionInputType.generation_only, False, False),
        (None, 100, True, AttentionInputType.generation_only, True, False),
        (None, 103, True, AttentionInputType.generation_only, True, False),
        (None, 90, True, AttentionInputType.generation_only, True, False),
        (None, 107, True, AttentionInputType.context_only, True, False),
        (None, 107, True, AttentionInputType.mixed, True, False),
        (None, 107, False, AttentionInputType.generation_only, True, False),
        (" + prims_ts ", 100, False, AttentionInputType.context_only, True, True),
        ("prims_ts", 103, True, AttentionInputType.context_only, True, True),
        ("prims_ts,fallback", 107, True, AttentionInputType.generation_only, False, False),
    ],
)
def test_is_supported_applies_perf_policy_and_forwards_phase(
    monkeypatch: pytest.MonkeyPatch,
    selection: str | None,
    sm: int,
    is_mla: bool,
    input_type: AttentionInputType,
    kernel_supported: bool,
    expected: bool,
) -> None:
    if selection is None:
        monkeypatch.delenv("TLLM_FMHA_LIBS", raising=False)
    else:
        monkeypatch.setenv("TLLM_FMHA_LIBS", selection)
    attn = _Attention(is_mla=is_mla)
    fmha = PrimsTSFmha(attn)
    support_check = Mock(return_value=(kernel_supported, ""))
    monkeypatch.setattr(prims_ts_module, "get_sm_version", lambda: sm)
    monkeypatch.setattr(fmha, "_is_supported_with_reason", support_check)
    q = Mock(spec=torch.Tensor)
    metadata = SimpleNamespace()
    forward_args = AttentionForwardArgs(attention_input_type=input_type)

    assert (
        fmha.is_supported(
            q,
            None,
            None,
            metadata,
            forward_args,
            phase=FmhaPhase.GENERATION,
        )
        is expected
    )
    if expected or not kernel_supported:
        support_check.assert_called_once_with(
            q,
            None,
            None,
            attn,
            metadata,
            forward_args,
            phase=FmhaPhase.GENERATION,
        )
    else:
        support_check.assert_not_called()


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("case", "expected_reason"),
    [
        (
            {"attention_input_type": AttentionInputType.context_only, "head_dim": 64},
            "context head dimension",
        ),
        (
            {"attention_input_type": AttentionInputType.generation_only, "head_dim": 96},
            "decode head dimension",
        ),
        (
            {"attention_input_type": AttentionInputType.context_only, "tokens_per_block": 8},
            "page size",
        ),
        (
            {
                "attention_input_type": AttentionInputType.context_only,
                "has_paged_cache": False,
            },
            "paged KV-cache block offsets",
        ),
        (
            {
                "attention_input_type": AttentionInputType.context_only,
                "is_fused_qkv": False,
                "has_separate_kv": True,
            },
            "only fused QKV",
        ),
        (
            {"attention_input_type": AttentionInputType.context_only, "is_cross": True},
            "cross attention",
        ),
        (
            {
                "attention_input_type": AttentionInputType.context_only,
                "has_sparse_attention": True,
            },
            "sparse attention",
        ),
        (
            {
                "attention_input_type": AttentionInputType.context_only,
                "has_sparse_runtime_metadata": True,
            },
            "sparse attention metadata",
        ),
        (
            {
                "attention_input_type": AttentionInputType.generation_only,
                "use_spec_decoding": True,
            },
            "speculative decoding",
        ),
        (
            {
                "attention_input_type": AttentionInputType.generation_only,
                "is_spec_dec_tree": True,
                "use_spec_decoding": True,
            },
            "speculative decoding",
        ),
        (
            {
                "attention_input_type": AttentionInputType.context_only,
                "has_attention_sinks": True,
            },
            "attention sinks",
        ),
        (
            {
                "attention_input_type": AttentionInputType.context_only,
                "has_relative_attention_bias": True,
            },
            "relative attention bias",
        ),
        (
            {"attention_input_type": AttentionInputType.generation_only, "beam_width": 2},
            "beam search",
        ),
        (
            {
                "attention_input_type": AttentionInputType.context_only,
                "position_embedding_type": 4,
            },
            "position embedding type",
        ),
        (
            {
                "attention_input_type": AttentionInputType.context_only,
                "kv_dtype": DataType.HALF,
            },
            "query and KV-cache dtypes",
        ),
        (
            {
                "attention_input_type": AttentionInputType.context_only,
                "output_dtype": torch.float16,
            },
            "output dtype must match",
        ),
        (
            {"attention_input_type": AttentionInputType.context_only, "has_output": False},
            "output tensor",
        ),
        (
            {
                "attention_input_type": AttentionInputType.context_only,
                "num_heads": 7,
                "num_kv_heads": 2,
            },
            "divisible",
        ),
        (
            {
                "attention_input_type": AttentionInputType.generation_only,
                "num_heads": 64,
                "num_kv_heads": 1,
            },
            "GQA ratio",
        ),
        (
            {
                "attention_input_type": AttentionInputType.generation_only,
                "dtype": torch.float8_e4m3fn,
                "kv_dtype": DataType.FP8,
            },
            "query dtype",
        ),
        (
            {
                "attention_input_type": AttentionInputType.context_only,
                "head_dim": 576,
                "is_mla": True,
            },
            "MLA context supports QK/V",
        ),
        (
            {
                "attention_input_type": AttentionInputType.generation_only,
                "head_dim": 576,
                "is_mla": True,
                "kv_lora_rank": 256,
            },
            "kv_lora_rank=512",
        ),
        (
            {
                "attention_input_type": AttentionInputType.generation_only,
                "head_dim": 576,
                "is_mla": True,
                "qk_rope_head_dim": 32,
            },
            "qk_rope_head_dim=64",
        ),
        (
            {
                "attention_input_type": AttentionInputType.generation_only,
                "head_dim": 576,
                "is_mla": True,
                "num_heads": 129,
            },
            "at most 128 local query heads",
        ),
        (
            {
                "attention_input_type": AttentionInputType.generation_only,
                "head_dim": 640,
                "is_mla": True,
            },
            "latent plus RoPE dimensions",
        ),
        (
            {
                "attention_input_type": AttentionInputType.context_only,
                "attention_window_size": 64,
            },
            "cyclic TRT-LLM page tables",
        ),
        (
            {
                "attention_input_type": AttentionInputType.context_only,
                "attention_window_size": 1,
            },
            "cyclic TRT-LLM page tables",
        ),
        (
            {
                "attention_input_type": AttentionInputType.context_only,
                "attention_chunk_size": 64,
            },
            "chunked context attention",
        ),
        (
            {
                "attention_input_type": AttentionInputType.context_only,
                "kv_layout": "NHD",
            },
            "HND KV-cache layout",
        ),
        (
            {
                "attention_input_type": AttentionInputType.context_only,
                "num_kv_cache_pools": 2,
            },
            "V1 with multiple memory pools",
        ),
        (
            {
                "attention_input_type": AttentionInputType.context_only,
                "use_kv_cache_v2": True,
                "enable_swa_scratch_reuse": True,
            },
            "V2 SWA scratch reuse",
        ),
    ],
    ids=[
        "context-head-dim",
        "generation-head-dim",
        "page-size",
        "no-paged-cache",
        "separate-qkv",
        "cross",
        "sparse",
        "sparse-runtime-metadata",
        "spec-decode",
        "tree-mask",
        "sinks",
        "relative-bias",
        "beam-search",
        "alibi",
        "kv-dtype-mismatch",
        "output-dtype-mismatch",
        "missing-output",
        "heads-not-divisible",
        "generation-head-ratio",
        "fp8",
        "mla-context",
        "mla-kv-rank",
        "mla-rope-dim",
        "mla-too-many-heads",
        "mla-head-dim",
        "sliding-window",
        "one-token-window",
        "chunked-context",
        "nhd-cache",
        "v1-multi-pool",
        "v2-swa-scratch-reuse",
    ],
)
def test_unsupported_matrix_falls_through(case: dict, expected_reason: str) -> None:
    supported, reason = _support_result(**case)

    assert not supported
    assert expected_reason in reason


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("sm", "compiler_version", "is_mla", "expected"),
    [
        (100, "13.3", False, True),
        (103, "13.3", False, True),
        (100, "13.4", False, True),
        (100, "13.2", False, False),
        (107, "13.3", False, True),
        (107, "13.2", False, False),
        (107, "13.3", True, True),
        (100, "13.3", True, True),
        (120, "13.3", False, False),
    ],
)
def test_static_availability_gate(
    monkeypatch: pytest.MonkeyPatch,
    sm: int,
    compiler_version: str,
    is_mla: bool,
    expected: bool,
) -> None:
    target_version = Mock(
        side_effect=lambda *, min_version: Version(compiler_version) >= Version(min_version)
    )
    cutlass = SimpleNamespace(target_version=target_version)

    def import_cutlass_module(module_name: str) -> object:
        if module_name == "cutlass":
            return cutlass
        assert module_name == "cutlass.experimental.task_scheduling"
        return object()

    monkeypatch.setattr(prims_ts_module, "get_sm_version", lambda: sm)
    monkeypatch.setattr(prims_ts_module, "import_module", import_cutlass_module)
    monkeypatch.setattr(PrimsTSFmha, "_missing_fused_nanobind_ops", staticmethod(lambda: []))

    assert PrimsTSFmha.is_available(_Attention(is_mla=is_mla)) is expected
    if sm in (100, 103, 107):
        target_version.assert_called_once_with(min_version="13.3")
    else:
        target_version.assert_not_called()


@pytest.mark.cpu_only
def test_static_availability_gate_fails_closed_when_compiler_query_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cutlass = SimpleNamespace(target_version=Mock(side_effect=RuntimeError("query failed")))
    monkeypatch.setattr(prims_ts_module, "get_sm_version", lambda: 100)
    monkeypatch.setattr(
        prims_ts_module,
        "import_module",
        lambda module_name: cutlass if module_name == "cutlass" else object(),
    )
    monkeypatch.setattr(PrimsTSFmha, "_missing_fused_nanobind_ops", staticmethod(lambda: []))

    assert not PrimsTSFmha.is_available(_Attention())
    cutlass.target_version.assert_called_once_with(min_version="13.3")


@pytest.mark.cpu_only
def test_unsupported_cutlass_compiler_excludes_prims_ts_from_fmha_selection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target_version = Mock(
        side_effect=lambda *, min_version: Version("13.2") >= Version(min_version)
    )
    cutlass = SimpleNamespace(target_version=target_version)
    monkeypatch.setenv("TLLM_FMHA_LIBS", "prims_ts,fallback")
    monkeypatch.setattr(prims_ts_module, "get_sm_version", lambda: 100)
    monkeypatch.setattr(
        prims_ts_module,
        "import_module",
        lambda module_name: cutlass if module_name == "cutlass" else object(),
    )
    monkeypatch.setattr(PrimsTSFmha, "_missing_fused_nanobind_ops", staticmethod(lambda: []))

    available_classes = [
        fmha_cls
        for fmha_cls in get_enabled_fmha_lib_classes()
        if fmha_cls.is_available(_Attention())
    ]

    assert available_classes
    assert all(fmha_cls in NATIVE_FMHA_LIBS for fmha_cls in available_classes)
    target_version.assert_called_once_with(min_version="13.3")


@pytest.mark.cpu_only
def test_v2_total_page_bound_is_not_expanded() -> None:
    attn = _Attention()
    fmha = PrimsTSFmha(attn)
    get_page_index_upper_bound = Mock(return_value=4096)
    metadata = SimpleNamespace(
        kv_cache_manager=_make_v2_manager(
            impl=SimpleNamespace(get_page_index_upper_bound=get_page_index_upper_bound)
        )
    )

    assert fmha._get_total_num_blocks(metadata) == 4096
    assert get_page_index_upper_bound.call_args.args[0] == 0


@pytest.mark.cpu_only
@pytest.mark.post_merge
@pytest.mark.parametrize("is_mla", [False, True], ids=["standard", "mla"])
def test_v1_total_page_bound_excludes_slots_before_selected_layer(is_mla: bool) -> None:
    attn = _Attention(is_mla=is_mla)
    attn.local_layer_idx = 3
    fmha = PrimsTSFmha(attn)
    metadata = SimpleNamespace(
        kv_cache_manager=_make_v1_manager(
            impl=SimpleNamespace(
                get_primary_pool_data=lambda _: torch.empty(64, dtype=torch.uint8)
            ),
        ),
        host_kv_cache_pool_mapping=torch.tensor(
            [[0, 0], [0, 1], [0, 2], [0, 3]], dtype=torch.int32
        ),
    )

    kv_factor = 1 if is_mla else 2
    assert fmha._get_total_num_blocks(metadata) == 64 * 4 * kv_factor - 3 * kv_factor


@pytest.mark.cpu_only
def test_kv_page_offset_uses_v2_manager_displacement() -> None:
    attn = _Attention()
    fmha = PrimsTSFmha(attn)
    metadata = SimpleNamespace(
        kv_cache_manager=_make_v2_manager(
            impl=SimpleNamespace(get_page_index_upper_bound=lambda *args: 128),
            kv_offset=torch.tensor([0, 128]),
        ),
        host_kv_cache_pool_mapping=torch.tensor([[1, 0]], dtype=torch.int32),
    )

    assert (
        fmha_utils.get_kv_page_offset(
            fmha.attn,
            metadata,
            0,
            cache=fmha._kv_page_offset_cache,
        )
        == 128
    )


@pytest.mark.cpu_only
@pytest.mark.post_merge
def test_kv_page_offset_is_inferred_from_v1_host_tables() -> None:
    attn = _Attention()
    fmha = PrimsTSFmha(attn)
    host_offsets = torch.tensor(
        [[[[0, 1, 2], [64, 65, 66]], [[3, 4, 5], [67, 68, 69]]]],
        dtype=torch.int32,
    )
    metadata = SimpleNamespace(
        kv_cache_manager=_make_v1_manager(
            impl=SimpleNamespace(),
            host_kv_cache_block_offsets=host_offsets,
        ),
        host_kv_cache_pool_mapping=torch.tensor([[0, 0]], dtype=torch.int32),
    )

    assert (
        fmha_utils.get_kv_page_offset(
            fmha.attn,
            metadata,
            1,
            cache=fmha._kv_page_offset_cache,
        )
        == 64
    )


@pytest.mark.cpu_only
def test_fixed_block_tables_are_zero_copy_plane_zero_view() -> None:
    block_tables = torch.tensor(
        [
            [[10, 11, 12], [110, 111, 112]],
            [[20, 21, 22], [120, 121, 122]],
            [[30, 31, 32], [130, 131, 132]],
        ],
        dtype=torch.int32,
    )
    attn = _Attention()
    fmha = PrimsTSFmha(attn)

    actual = fmha._get_fixed_block_tables(block_tables, 2)

    assert actual.shape == (2, 3)
    assert actual.stride() == (6, 1)
    assert actual.data_ptr() == block_tables.data_ptr()
    torch.testing.assert_close(
        actual,
        torch.tensor([[10, 11, 12], [20, 21, 22]], dtype=torch.int32),
    )

    block_tables[1, 0, 2] = 99
    block_tables[:, 1].add_(1000)

    torch.testing.assert_close(
        actual,
        torch.tensor([[10, 11, 12], [20, 21, 99]], dtype=torch.int32),
    )


@pytest.mark.cpu_only
def test_sequence_lengths_are_live_source_view() -> None:
    attn = _Attention()
    fmha = PrimsTSFmha(attn)
    sequence_lengths = torch.tensor([0, 33, 64, 96], dtype=torch.int32)[1:]

    actual = fmha._get_sequence_lengths(sequence_lengths, 2)

    assert actual.shape == (2,)
    assert actual.stride() == (1,)
    assert actual.data_ptr() == sequence_lengths.data_ptr()
    sequence_lengths[1] = 65
    torch.testing.assert_close(actual, torch.tensor([33, 65], dtype=torch.int32))


def test_kv_page_offset_uses_layer_converters_in_a_shared_group(
    request: pytest.FixtureRequest,
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("V2 block tables require CUDA")
    attn = _Attention()
    attn.layer_idx = attn.local_layer_idx = 1
    bf16 = KVCacheLayerSpec(
        global_layer_id=0,
        owner=KVCacheLayerOwner.TARGET,
        dtype=DataType.BF16,
        num_kv_heads=attn.num_kv_heads,
        head_dim=attn.head_dim,
        buffer_roles=(Role.KEY, Role.VALUE),
    )
    manager = KVCacheManagerV2(
        KvCacheConfig(max_gpu_total_bytes=16 << 20, host_cache_size=0, enable_block_reuse=False),
        CacheType.SELF,
        num_layers=2,
        num_kv_heads=attn.num_kv_heads,
        head_dim=attn.head_dim,
        tokens_per_block=32,
        max_seq_len=128,
        max_batch_size=1,
        mapping=Mapping(),
        dtype=bf16.dtype,
        layer_specs=[bf16, replace(bf16, global_layer_id=1, dtype=DataType.FP8)],
    )
    request.addfinalizer(manager.shutdown)
    assert manager.num_pools == 1 and manager.num_attention_op_pools == 2
    requests = manager.add_dummy_requests([0], [1])
    assert requests
    request.addfinalizer(lambda: manager.free_resources(requests[0]))
    tables = torch.empty((2, 1, 2, manager.max_blocks_per_seq), dtype=torch.int32, device="cuda")
    manager.copy_batch_block_offsets(tables, [0], beam_width=1, num_contexts=1, num_seqs=1)
    k_page, v_page = tables[1, 0, :, 0].tolist()
    assert 0 <= k_page < v_page
    metadata = SimpleNamespace(
        kv_cache_manager=manager,
        host_kv_cache_pool_mapping=manager.kv_cache_pool_mapping,
    )
    assert fmha_utils.get_kv_page_offset(attn, metadata, 0) == v_page - k_page


@pytest.mark.cpu_only
def test_mla_non_fp8_has_no_token_scaled_workspace_reservation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TLLM_FMHA_LIBS", "prims_ts")
    monkeypatch.setattr("tensorrt_llm._torch.attention.backends.trtllm.get_sm_version", lambda: 100)
    config = SimpleNamespace(
        model_type="deepseek_v3",
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        qk_nope_head_dim=128,
        v_head_dim=128,
        num_attention_heads=16,
    )
    model_config = SimpleNamespace(
        pretrained_config=config,
        quant_config=SimpleNamespace(quant_mode=QuantMode(0)),
        sparse_attention_config=None,
    )
    mapping = Mapping(world_size=2, tp_size=2, enable_attention_dp=True)
    assert TrtllmAttention.runtime_workspace_bytes_per_token(model_config, mapping) == 0


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "fp8,mask,store_softmax_stats,head_dim,v_head_dim,num_heads",
    [
        (False, PredefinedAttentionMask.CAUSAL, False, 128, 128, 6),
        (False, PredefinedAttentionMask.CAUSAL, True, 192, 128, 96),
        (False, PredefinedAttentionMask.FULL, False, 256, 256, 6),
        (False, PredefinedAttentionMask.FULL, True, 192, 128, 96),
        (True, PredefinedAttentionMask.CAUSAL, False, 192, 128, 6),
        (True, PredefinedAttentionMask.CAUSAL, True, 256, 256, 96),
        (True, PredefinedAttentionMask.FULL, False, 192, 128, 96),
        (True, PredefinedAttentionMask.FULL, True, 128, 128, 6),
    ],
)
def test_mla_context_wrapper_reuses_plan_and_updates_chunk_offsets(
    monkeypatch: pytest.MonkeyPatch,
    num_heads: int,
    fp8: bool,
    mask: PredefinedAttentionMask,
    store_softmax_stats: bool,
    head_dim: int,
    v_head_dim: int,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    attn = _Attention(head_dim=head_dim, is_mla=True, num_heads=num_heads, num_kv_heads=num_heads)
    attn.qk_nope_head_dim = head_dim - 64
    attn.v_head_dim = v_head_dim
    attn.quant_mode = QuantMode.from_description(use_fp8_kv_cache=fp8)
    attn._ensure_rope_table_size = Mock()
    attn.get_local_layer_idx = lambda _meta: 0
    attn.rotary_cos_sin = torch.empty(1)
    fmha = PrimsTSFmha(attn)
    q = torch.empty(5, num_heads * head_dim, dtype=torch.bfloat16)
    k = torch.empty(9, num_heads * head_dim, dtype=q.dtype)
    kv_width = num_heads * (attn.qk_nope_head_dim + v_head_dim)
    v = torch.empty(9, kv_width, dtype=q.dtype)[:, num_heads * attn.qk_nope_head_dim :]
    qo_indptr = torch.tensor([0, 2, 5], dtype=torch.int32)
    q_lens = torch.tensor([2, 3], dtype=torch.int32)
    kv_lens = torch.tensor([4, 5], dtype=torch.int32)
    output = torch.empty(5, num_heads, v_head_dim, dtype=q.dtype)
    stats = torch.empty(5, num_heads, 2) if store_softmax_stats else None
    helix = store_softmax_stats
    meta = SimpleNamespace(
        helix_position_offsets=torch.empty(5, dtype=torch.int32) if helix else None,
        helix_context_local_slots=torch.empty(5, dtype=torch.int32) if helix else None,
        mla_prepare_ctx_cu_seqlens=lambda: qo_indptr,
        seq_lens=q_lens,
        kv_lens_runtime=kv_lens,
        max_seq_len=4096,
        kv_cache_block_offsets=torch.empty(2, 2, 64, dtype=torch.int32),
        host_kv_cache_pool_pointers=torch.empty(1),
        host_kv_cache_pool_mapping=torch.zeros(1, 2, dtype=torch.int32),
        is_spec_decoding_enabled=True,
        use_spec_decoding=True,
    )
    workspace = torch.empty(fmha._mla_context_workspace_layout(q, k, 2)[1], dtype=torch.uint8)
    params = FmhaParams(
        attn=attn,
        meta=meta,
        fwd=AttentionForwardArgs(
            attention_input_type=AttentionInputType.context_only,
            attention_mask=mask,
            softmax_stats_tensor=stats,
            is_fused_qkv=False,
        ),
        workspace=workspace,
        query_input=q,
        key_input=k,
        value_input=v,
        output=output,
        sequence_lengths=torch.tensor([4, 5], dtype=torch.int32),
        batch_size=2,
        input_seq_length=3,
        max_past_kv_length=7,
        tokens_per_block=128,
        cyclic_attention_window_size=4096,
    )
    native_preprocess = Mock()
    monkeypatch.setattr(torch.ops.trtllm, "mla_context_preprocess", native_preprocess)
    wrapper = create_autospec(prims_context_module.BatchPrefillTSWrapper, instance=True)
    factory = Mock(return_value=wrapper)
    monkeypatch.setattr(prims_context_module, "BatchPrefillTSWrapper", factory)
    fmha.run_mla_context(params)
    first_kv_offsets = wrapper.run.call_args.args[4].clone()
    params.sequence_lengths.copy_(torch.tensor([3, 6], dtype=torch.int32))
    qo_indptr.copy_(torch.tensor([0, 3, 5], dtype=torch.int32))
    q_lens.copy_(torch.tensor([3, 2], dtype=torch.int32))
    kv_lens.copy_(torch.tensor([3, 6], dtype=torch.int32))
    fmha.run_mla_context(params)
    assert factory.call_count == wrapper.plan.call_count == 1
    causal = mask == PredefinedAttentionMask.CAUSAL
    assert wrapper.plan.call_args.kwargs["has_q_offset"] is causal
    assert len(fmha._mla_context_plan_profiles) == 1
    profile = next(iter(fmha._mla_context_plan_profiles))
    recorded = asdict(profile)
    recorded.pop("window_left")
    expected = dict(wrapper.plan.call_args.kwargs)
    if fp8:
        expected.update(softmax_scale=_ScaleKind.DEVICE, output_scale=_ScaleKind.DEVICE)
    assert recorded == expected
    assert native_preprocess.call_count == wrapper.run.call_count == 2
    assert native_preprocess.call_args.args[3] is None
    torch.testing.assert_close(first_kv_offsets, torch.tensor([0, 4, 9], dtype=torch.int32))
    torch.testing.assert_close(
        wrapper.run.call_args.args[4], torch.tensor([0, 3, 9], dtype=torch.int32)
    )
    assert wrapper.run.call_args.args[3] is qo_indptr
    lse = wrapper.run.call_args.kwargs["lse"]
    assert params.fwd.softmax_stats_is_lse is store_softmax_stats
    if store_softmax_stats:
        assert lse.shape == (5, num_heads)
        assert lse.data_ptr() == stats.data_ptr()
    else:
        assert lse is None
    assert wrapper.run.call_args.kwargs["out"] is output
    assert wrapper.run.call_args.args[1].shape == (9, num_heads, head_dim)
    assert wrapper.run.call_args.args[2].shape == (9, num_heads, v_head_dim)
    layout, workspace_bytes = fmha._mla_context_workspace_layout(q, k, 2)
    assert ("v" in layout) is fp8
    processed_v = wrapper.run.call_args.args[2]
    if fp8:
        assert processed_v.is_contiguous()
        assert processed_v.data_ptr() != v.data_ptr()
    else:
        assert processed_v.data_ptr() == v.data_ptr()
        assert processed_v.stride() == (v.stride(0), v_head_dim, 1)
        assert native_preprocess.call_args.args[-3] is v
        longer_k = torch.empty(17, num_heads * head_dim, dtype=q.dtype)
        assert fmha._mla_context_workspace_layout(q, longer_k, 2)[1] == workspace_bytes
    assert wrapper.plan.call_args.kwargs["head_dim"] == head_dim
    assert wrapper.plan.call_args.kwargs["head_dim_vo"] == v_head_dim
    assert wrapper.plan.call_args.kwargs["lse_mode"] == ("base2" if store_softmax_stats else "none")
    assert wrapper.plan.call_args.kwargs["max_q_len"] == (256 if head_dim == 192 else 4)
    assert wrapper.plan.call_args.kwargs["max_kv_len"] == (128 if head_dim == 192 else 8)
    processed_dtype = torch.float8_e4m3fn if fp8 else q.dtype
    for name in ("q_dtype", "k_dtype", "v_dtype"):
        assert wrapper.plan.call_args.kwargs[name] == processed_dtype
    for tensor in wrapper.run.call_args.args[:3]:
        assert tensor.dtype == processed_dtype
    assert wrapper.plan.call_args.kwargs["mask_type"] == (
        "causal" if mask == PredefinedAttentionMask.CAUSAL else "dense"
    )
    for preprocess_call, run_call in zip(
        native_preprocess.call_args_list, wrapper.run.call_args_list, strict=True
    ):
        bmm1_scale, bmm2_scale = preprocess_call.args[-2:]
        softmax_scale = run_call.kwargs["softmax_scale"]
        output_scale = run_call.kwargs["output_scale"]
        if fp8:
            assert softmax_scale.shape == (1,)
            assert softmax_scale.data_ptr() == bmm1_scale.data_ptr()
            assert output_scale.data_ptr() == bmm2_scale.data_ptr()
            for name, runtime_scale in (
                ("softmax_scale", softmax_scale),
                ("output_scale", output_scale),
            ):
                planned_scale = wrapper.plan.call_args.kwargs[name]
                assert planned_scale.shape == runtime_scale.shape
                assert planned_scale.dtype == runtime_scale.dtype
                assert planned_scale.device == runtime_scale.device
                assert planned_scale.untyped_storage().data_ptr() != workspace.data_ptr()
                assert planned_scale.untyped_storage().nbytes() == runtime_scale.element_size()
        else:
            assert softmax_scale == pytest.approx(fmha._get_bmm1_scale(attn))
            assert output_scale == 1.0
    assert wrapper.run.call_args.kwargs["validate"] is False

    # Different live lengths within a bucket reuse its plan; crossing either
    # query or KV capacity must select a new plan with the corresponding bound.
    params.input_seq_length = 4
    params.max_past_kv_length = 8
    fmha.run_mla_context(params)
    assert factory.call_count == wrapper.plan.call_count == 1
    params.input_seq_length = 257 if head_dim == 192 else 5
    fmha.run_mla_context(params)
    assert factory.call_count == wrapper.plan.call_count == 2
    assert wrapper.plan.call_args.kwargs["max_q_len"] == (512 if head_dim == 192 else 8)
    params.max_past_kv_length = 129 if head_dim == 192 else 9
    fmha.run_mla_context(params)
    assert factory.call_count == wrapper.plan.call_count == 3
    assert wrapper.plan.call_args.kwargs["max_kv_len"] == (256 if head_dim == 192 else 16)
    assert wrapper.plan.call_args.kwargs["packed_query"] is True

    # The Q offset is part of the plan key. Within one capacity bucket, equal host
    # Q and KV lengths take a zero-offset causal plan, and both plans are reused.
    def run_with_kv_lengths(lengths: list[int]) -> None:
        kv_lens.copy_(torch.tensor(lengths, dtype=torch.int32))
        params.sequence_lengths.copy_(kv_lens)
        fmha.run_mla_context(params)

    plans = factory.call_count
    run_with_kv_lengths([3, 2])
    if causal:
        assert factory.call_count == plans + 1
        assert wrapper.plan.call_args.kwargs["has_q_offset"] is False
    run_with_kv_lengths([3, 6])
    run_with_kv_lengths([3, 2])
    assert factory.call_count == wrapper.plan.call_count == plans + causal
    assert {key[-1] for key in fmha._mla_context_wrappers} == ({False, True} if causal else {False})

    if helix:
        # A reused plan must not bypass the owner-prepared context contract.
        params.fwd.latent_cache = torch.empty(5, 576)
        with pytest.raises(AssertionError, match="owner-prepared Q/K/V"):
            fmha.run_mla_context(params)
        assert native_preprocess.call_count == wrapper.run.call_count == 8


@pytest.mark.cpu_only
@pytest.mark.parametrize("fp8", [False, True])
def test_mla_context_single_request_kv_indptr_and_workspace_replacement(
    monkeypatch: pytest.MonkeyPatch, fp8: bool
) -> None:
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    num_heads, head_dim, v_head_dim = 6, 192, 128
    attn = _Attention(head_dim=head_dim, is_mla=True, num_heads=num_heads, num_kv_heads=num_heads)
    attn.qk_nope_head_dim = head_dim - 64
    attn.v_head_dim = v_head_dim
    attn.quant_mode = QuantMode.from_description(use_fp8_kv_cache=fp8)
    attn._ensure_rope_table_size = Mock()
    attn.get_local_layer_idx = lambda _meta: 0
    attn.rotary_cos_sin = torch.empty(1)
    fmha = PrimsTSFmha(attn)
    q = torch.empty(4, num_heads * head_dim, dtype=torch.bfloat16)
    k = torch.empty(9, num_heads * head_dim, dtype=q.dtype)
    kv_width = num_heads * (attn.qk_nope_head_dim + v_head_dim)
    v = torch.empty(9, kv_width, dtype=q.dtype)[:, num_heads * attn.qk_nope_head_dim :]
    meta = SimpleNamespace(
        helix_position_offsets=None,
        helix_context_local_slots=None,
        mla_prepare_ctx_cu_seqlens=lambda: torch.tensor([0, 4], dtype=torch.int32),
        seq_lens=torch.tensor([4], dtype=torch.int32),
        kv_lens_runtime=torch.tensor([9], dtype=torch.int32),
        max_seq_len=4096,
        kv_cache_block_offsets=torch.empty(1, 2, 64, dtype=torch.int32),
        host_kv_cache_pool_pointers=torch.empty(1),
        host_kv_cache_pool_mapping=torch.zeros(1, 2, dtype=torch.int32),
        is_spec_decoding_enabled=False,
        use_spec_decoding=False,
    )
    workspace_bytes = fmha._mla_context_workspace_layout(q, k, 1)[1]
    params = FmhaParams(
        attn=attn,
        meta=meta,
        fwd=AttentionForwardArgs(
            attention_input_type=AttentionInputType.context_only,
            attention_mask=PredefinedAttentionMask.CAUSAL,
            is_fused_qkv=False,
        ),
        workspace=torch.empty(workspace_bytes, dtype=torch.uint8),
        query_input=q,
        key_input=k,
        value_input=v,
        output=torch.empty(4, num_heads, v_head_dim, dtype=q.dtype),
        sequence_lengths=torch.tensor([9], dtype=torch.int32),
        batch_size=1,
        input_seq_length=4,
        max_past_kv_length=9,
        tokens_per_block=128,
        cyclic_attention_window_size=4096,
    )
    monkeypatch.setattr(torch.ops.trtllm, "mla_context_preprocess", Mock())
    wrapper = create_autospec(prims_context_module.BatchPrefillTSWrapper, instance=True)
    monkeypatch.setattr(prims_context_module, "BatchPrefillTSWrapper", Mock(return_value=wrapper))

    # One request's KV indptr is [0, kv_len], rebuilt from each call's live length.
    fmha.run_mla_context(params)
    torch.testing.assert_close(wrapper.run.call_args.args[4], torch.tensor([0, 9]).int())
    params.sequence_lengths.copy_(torch.tensor([7], dtype=torch.int32))
    fmha.run_mla_context(params)
    torch.testing.assert_close(wrapper.run.call_args.args[4], torch.tensor([0, 7]).int())

    # A replaced workspace at the same operand shapes gets views into the new one.
    params.workspace = torch.empty(workspace_bytes, dtype=torch.uint8)
    fmha.run_mla_context(params)
    run_args = wrapper.run.call_args.args
    staged = [run_args[4]] + list(run_args[:3] if fp8 else ())
    start = params.workspace.data_ptr()
    for tensor in staged:
        assert start <= tensor.data_ptr() < start + workspace_bytes
    assert len(fmha._mla_context_buffer_views) == 1

    # The test switch turns on the wrapper's per-request validation.
    assert wrapper.run.call_args.kwargs["validate"] is False
    monkeypatch.setenv("TLLM_PRIMS_TS_VALIDATE_MLA_CONTEXT", "1")
    fmha.run_mla_context(params)
    assert wrapper.run.call_args.kwargs["validate"] is True


@pytest.mark.cpu_only
@pytest.mark.parametrize("input_type", [AttentionInputType.context_only, AttentionInputType.mixed])
def test_mla_context_rejects_unprepared_helix_execution(input_type: AttentionInputType) -> None:
    attn = _Attention(head_dim=192, is_mla=True)
    params = FmhaParams(
        attn=attn,
        meta=SimpleNamespace(
            helix_position_offsets=torch.empty(1),
            helix_context_local_slots=None
            if input_type == AttentionInputType.context_only
            else torch.empty(1),
        ),
        fwd=AttentionForwardArgs(attention_input_type=input_type),
        workspace=torch.empty(0),
    )
    with pytest.raises(AssertionError, match="owner-prepared Q/K/V"):
        PrimsTSFmha(attn).run_mla_context(params)


@pytest.mark.cpu_only
@pytest.mark.post_merge
@pytest.mark.parametrize("fp8", [False, True], ids=["bf16", "fp8"])
def test_context_wrapper_plans_once_and_reads_live_fixed_metadata(
    monkeypatch: pytest.MonkeyPatch,
    fp8: bool,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    attn = _Attention()
    attn.quant_mode = QuantMode.FP8_KV_CACHE if fp8 else QuantMode(0)
    kernel_dtype = torch.float8_e4m3fn if fp8 else torch.bfloat16
    bmm1 = torch.tensor([0.125, 0.125 * math.log2(math.e)])
    bmm2 = torch.tensor([0.75])
    fmha = PrimsTSFmha(attn)
    fmha._multi_processor_count = 120
    q_processed = torch.empty((3, attn.num_heads, attn.head_dim), dtype=torch.bfloat16)
    kv_pool = torch.empty((12, attn.num_kv_heads, 32, attn.head_dim), dtype=kernel_dtype)
    block_tables = torch.tensor(
        [
            [[0, 1, 2, 3], [6, 7, 8, 9]],
            [[2, 3, 4, 5], [8, 9, 10, 11]],
        ],
        dtype=torch.int32,
    )
    cu_q_seqlens = torch.tensor([0, 1, 3], dtype=torch.int32)
    cu_kv_seqlens = torch.tensor([0, 7, 18], dtype=torch.int32)
    fmha_workspace = torch.empty(0, dtype=torch.uint8)
    context_preprocess = Mock(
        return_value=(
            q_processed,
            kv_pool,
            block_tables,
            None,
            bmm1,
            bmm2,
            fmha_workspace,
            cu_q_seqlens,
            cu_kv_seqlens,
            2,
            64,
            -1,
        )
    )
    context_postprocess = Mock()
    wrapper = create_autospec(prims_context_module.BatchPrefillPagedTSWrapper, instance=True)
    wrapper_factory = Mock(return_value=wrapper)
    monkeypatch.setattr(
        prims_ts_module.thop,
        "trtllm_gen_context_preprocess",
        context_preprocess,
    )
    monkeypatch.setattr(
        prims_ts_module.thop,
        "trtllm_gen_context_postprocess",
        context_postprocess,
    )
    monkeypatch.setattr(
        prims_context_module,
        "BatchPrefillPagedTSWrapper",
        wrapper_factory,
    )

    host_block_offsets = torch.tensor(
        [
            [
                [[0, 1, 2, 3], [6, 7, 8, 9]],
                [[2, 3, 4, 5], [8, 9, 10, 11]],
                [[4, 5, 0, 0], [10, 11, 0, 0]],
            ]
        ],
        dtype=torch.int32,
    )
    metadata = SimpleNamespace(
        kv_cache_block_offsets=torch.empty((3, 2, 4), dtype=torch.int32),
        host_kv_cache_pool_pointers=torch.tensor([1234], dtype=torch.int64),
        host_kv_cache_pool_mapping=torch.tensor([[0, 0]], dtype=torch.int32),
        kv_cache_manager=_make_v1_manager(
            impl=SimpleNamespace(),
            host_kv_cache_block_offsets=host_block_offsets,
        ),
        kv_lens_runtime=torch.tensor([7, 33, 64], dtype=torch.int32),
        max_context_length=8,
        max_seq_len=128,
    )
    output = torch.empty((3, attn.num_heads, attn.head_dim), dtype=torch.bfloat16)
    forward_args = AttentionForwardArgs(
        output=output,
        attention_input_type=AttentionInputType.context_only,
        attention_window_size=64,
        is_fused_qkv=True,
    )
    params = FmhaParams(
        attn=attn,
        meta=metadata,
        fwd=forward_args,
        workspace=torch.empty(32, dtype=torch.uint8),
        qkv_input=torch.empty(
            (3, (attn.num_heads + 2 * attn.num_kv_heads) * attn.head_dim),
            dtype=torch.bfloat16,
        ),
        output=output,
        sequence_lengths=torch.tensor([33, 64], dtype=torch.int32),
        context_lengths=torch.tensor([1, 2], dtype=torch.int32),
        input_seq_length=2,
        max_past_kv_length=64,
        max_attention_window_size=64,
        cyclic_attention_window_size=64,
        num_tokens=3,
        seq_offset=1,
        tokens_per_block=32,
        kv_factor=2,
        total_num_blocks=24,
        batch_size=2,
    )

    fmha.run_context(params)

    wrapper_factory.assert_called_once_with(kv_layout="HND")
    wrapper.plan.assert_called_once()
    plan_args = wrapper.plan.call_args.args
    plan_kwargs = wrapper.plan.call_args.kwargs
    assert plan_args == ()
    assert plan_kwargs == {
        "device": q_processed.device,
        "batch_size": 2,
        "max_q_len": 8,
        "max_kv_len": 128,
        "num_qo_heads": attn.num_heads,
        "num_kv_heads": attn.num_kv_heads,
        "head_dim": attn.head_dim,
        "q_dtype": kernel_dtype,
        "k_dtype": kernel_dtype,
        "v_dtype": kernel_dtype,
        "out_dtype": torch.bfloat16,
        "page_size": 32,
        "mask_type": "causal",
        "window_left": -1,
        "softmax_scale": bmm1[:1] if fp8 else pytest.approx(1.0 / math.sqrt(attn.head_dim)),
        "output_scale": bmm2[:1] if fp8 else 1.0,
        "paged_v_tail_is_zero": True,
    }
    wrapper.run.assert_called_once()
    run_args = wrapper.run.call_args.args
    run_kwargs = wrapper.run.call_args.kwargs
    assert run_args[0].data_ptr() == q_processed.data_ptr()
    assert run_args[0].dtype == kernel_dtype
    assert context_preprocess.call_args.args[35] is fp8
    assert context_postprocess.call_args.args[32] is fp8
    if fp8:
        assert run_kwargs["softmax_scale"].data_ptr() == bmm1.data_ptr()
        assert run_kwargs["output_scale"].data_ptr() == bmm2.data_ptr()
    k_cache, v_cache = run_args[1], run_args[2]
    assert k_cache.shape == v_cache.shape == (6, attn.num_kv_heads, 32, attn.head_dim)
    assert v_cache.storage_offset() - k_cache.storage_offset() == 6 * math.prod(kv_pool.shape[1:])
    fixed_block_tables = run_kwargs["block_tables"]
    seq_lens_kv = run_kwargs["seq_lens_kv"]
    first_metadata_ptrs = (
        run_args[3].data_ptr(),
        fixed_block_tables.data_ptr(),
        seq_lens_kv.data_ptr(),
    )
    assert run_kwargs["out"] is output
    assert run_kwargs["validate"] is False
    assert run_args[3] is cu_q_seqlens
    torch.testing.assert_close(seq_lens_kv, torch.tensor([33, 64], dtype=torch.int32))
    assert seq_lens_kv.data_ptr() == params.sequence_lengths.data_ptr()
    assert fixed_block_tables.shape == (2, 4)
    assert fixed_block_tables.stride() == (8, 1)
    assert fixed_block_tables.data_ptr() == block_tables.data_ptr()
    torch.testing.assert_close(
        fixed_block_tables,
        torch.tensor([[0, 1, 2, 3], [2, 3, 4, 5]], dtype=torch.int32),
    )
    context_preprocess.assert_called_once()
    context_postprocess.assert_called_once()
    assert context_preprocess.call_args.kwargs["skip_fmha_workspace"] is True
    assert context_postprocess.call_args.kwargs["skip_fmha_workspace"] is True

    block_tables[:, 0].add_(1)
    block_tables[:, 1].add_(100)
    params.sequence_lengths.copy_(torch.tensor([64, 33], dtype=torch.int32))
    cu_kv_seqlens.copy_(torch.tensor([0, 4, 9], dtype=torch.int32))
    fmha.run_context(params)

    wrapper_factory.assert_called_once_with(kv_layout="HND")
    wrapper.plan.assert_called_once()
    assert wrapper.run.call_count == 2
    second_run_args = wrapper.run.call_args.args
    second_run_kwargs = wrapper.run.call_args.kwargs
    assert (
        second_run_args[3].data_ptr(),
        second_run_kwargs["block_tables"].data_ptr(),
        second_run_kwargs["seq_lens_kv"].data_ptr(),
    ) == first_metadata_ptrs
    torch.testing.assert_close(
        second_run_kwargs["seq_lens_kv"],
        torch.tensor([64, 33], dtype=torch.int32),
    )
    torch.testing.assert_close(
        second_run_kwargs["block_tables"],
        torch.tensor([[1, 2, 3, 4], [3, 4, 5, 6]], dtype=torch.int32),
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    (
        "use_split_kv",
        "use_separate_reduction_kernel",
        "use_cluster_smem_reduction",
        "requires_control_reset",
    ),
    (
        pytest.param(False, False, False, False, id="direct"),
        pytest.param(True, False, False, True, id="fused-global-reduction"),
        pytest.param(True, True, False, False, id="separate-reduction"),
        pytest.param(True, False, True, False, id="cluster-smem-reduction"),
    ),
)
@pytest.mark.parametrize("fp8", [False, True], ids=["bf16", "fp8"])
def test_generation_wrapper_plans_once_and_reads_live_fixed_metadata(
    monkeypatch: pytest.MonkeyPatch,
    fp8: bool,
    use_split_kv: bool,
    use_separate_reduction_kernel: bool,
    use_cluster_smem_reduction: bool,
    requires_control_reset: bool,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    attn = _Attention()
    attn.quant_mode = QuantMode.FP8_KV_CACHE if fp8 else QuantMode(0)
    kernel_dtype = torch.float8_e4m3fn if fp8 else torch.bfloat16
    bmm1 = torch.tensor([0.125, 0.125 * math.log2(math.e)])
    bmm2 = torch.tensor([0.75])
    fmha = PrimsTSFmha(attn)
    fmha._multi_processor_count = 120
    fmha._decode_workspace_offset_bytes = 0
    fmha._decode_workspace_required_bytes = 64
    fmha_workspace = torch.empty(0, dtype=torch.uint8)
    q_processed = torch.empty((2, attn.num_heads, attn.head_dim), dtype=torch.bfloat16)
    kv_pool = torch.empty((12, attn.num_kv_heads, 32, attn.head_dim), dtype=kernel_dtype)
    block_tables = torch.tensor(
        [
            [[0, 1, 2, 3], [6, 7, 8, 9]],
            [[2, 3, 4, 5], [8, 9, 10, 11]],
        ],
        dtype=torch.int32,
    )
    workspace = torch.full((64,), 7, dtype=torch.uint8)
    split_kv_counter = workspace[32:40].view(torch.int32)
    generation_preprocess = Mock(
        return_value=(
            q_processed,
            kv_pool,
            block_tables,
            None,
            bmm1,
            bmm2,
            fmha_workspace,
            None,
            1,
            64,
            15,
            False,
        )
    )
    wrapper = create_autospec(prims_decode_module.BatchDecodePagedTSWrapper, instance=True)
    wrapper.plan_state = SimpleNamespace(
        policy=(
            ("use_split_kv", use_split_kv),
            ("use_separate_reduction_kernel", use_separate_reduction_kernel),
            ("use_cluster_smem_reduction", use_cluster_smem_reduction),
        ),
        workspace=SimpleNamespace(split_kv_counter=split_kv_counter),
    )
    wrapper_factory = Mock(return_value=wrapper)
    monkeypatch.setattr(
        prims_ts_module.thop,
        "trtllm_gen_generation_preprocess",
        generation_preprocess,
    )
    monkeypatch.setattr(
        prims_ts_package,
        "get_prims_ts_batch_decode_workspace_size",
        Mock(return_value=64),
    )
    monkeypatch.setattr(
        prims_decode_module,
        "BatchDecodePagedTSWrapper",
        wrapper_factory,
    )

    get_page_index_upper_bound = Mock(return_value=12)
    metadata = SimpleNamespace(
        beam_width=1,
        kv_cache_block_offsets=torch.empty((2, 2, 4), dtype=torch.int32),
        host_kv_cache_pool_pointers=torch.tensor([1234], dtype=torch.int64),
        host_kv_cache_pool_mapping=torch.tensor([[0, 0]], dtype=torch.int32),
        kv_cache_manager=_make_v2_manager(
            impl=SimpleNamespace(get_page_index_upper_bound=get_page_index_upper_bound),
            kv_offset=torch.tensor([6], dtype=torch.int32),
        ),
    )
    total_num_blocks = fmha._get_total_num_blocks(metadata)
    output = torch.empty((2, attn.num_heads, attn.head_dim), dtype=torch.bfloat16)
    forward_args = AttentionForwardArgs(
        output=output,
        attention_input_type=AttentionInputType.generation_only,
        attention_window_size=64,
        is_fused_qkv=True,
    )
    sequence_lengths = torch.tensor([0, 33, 64], dtype=torch.int32)[1:]
    assert sequence_lengths.data_ptr() % 16 != 0
    params = FmhaParams(
        attn=attn,
        meta=metadata,
        fwd=forward_args,
        workspace=workspace,
        qkv_input=torch.empty(
            (2, (attn.num_heads + 2 * attn.num_kv_heads) * attn.head_dim),
            dtype=torch.bfloat16,
        ),
        output=output,
        sequence_lengths=sequence_lengths,
        input_seq_length=1,
        max_past_kv_length=64,
        max_attention_window_size=64,
        cyclic_attention_window_size=64,
        num_tokens=2,
        seq_offset=1,
        tokens_per_block=32,
        kv_factor=2,
        total_num_blocks=total_num_blocks,
        batch_size=2,
        num_requests=2,
    )

    fmha.run_generation(params)

    wrapper_factory.assert_called_once_with(kv_layout="HND")
    wrapper.plan.assert_called_once()
    plan_args = wrapper.plan.call_args.args
    plan_kwargs = wrapper.plan.call_args.kwargs
    assert plan_args == (
        params.workspace.device,
        2,
        attn.num_heads,
        attn.num_kv_heads,
        attn.head_dim,
        32,
        128,
    )
    decode_workspace = plan_kwargs["workspace_buffer"]
    assert decode_workspace.data_ptr() == params.workspace.data_ptr()
    assert decode_workspace.numel() == 64
    assert {key: value for key, value in plan_kwargs.items() if key != "workspace_buffer"} == {
        "max_q_len": 1,
        "packed_query": False,
        "softmax_scale": bmm1[:1] if fp8 else fmha._get_bmm1_scale(attn),
        "output_scale": bmm2[:1] if fp8 else 1.0,
        "q_dtype": kernel_dtype,
        "kv_dtype": kernel_dtype,
        "out_dtype": torch.bfloat16,
        "mask_type": "causal",
        "window_left": 15,
    }
    assert fmha._decode_wrappers[2] is wrapper
    wrapper.run.assert_called_once()
    run_args = wrapper.run.call_args.args
    run_kwargs = wrapper.run.call_args.kwargs
    assert run_args[0].shape == (2, attn.num_heads, attn.head_dim)
    assert run_args[0].data_ptr() == q_processed.data_ptr()
    assert run_args[0].dtype == kernel_dtype
    assert generation_preprocess.call_args.args[35] is fp8
    if fp8:
        assert run_kwargs["softmax_scale"].data_ptr() == bmm1.data_ptr()
        assert run_kwargs["output_scale"].data_ptr() == bmm2.data_ptr()
    else:
        assert run_kwargs["softmax_scale"] == pytest.approx(1.0 / math.sqrt(attn.head_dim))
        assert run_kwargs["output_scale"] == 1.0
    k_cache, v_cache = run_args[1]
    assert k_cache.shape == v_cache.shape == (6, attn.num_kv_heads, 32, attn.head_dim)
    assert v_cache.storage_offset() - k_cache.storage_offset() == 6 * math.prod(kv_pool.shape[1:])
    assert run_args[2].data_ptr() == params.sequence_lengths.data_ptr()
    fixed_block_tables = run_kwargs["block_tables"]
    assert fixed_block_tables.shape == (2, 4)
    assert fixed_block_tables.stride() == (8, 1)
    assert fixed_block_tables.data_ptr() == block_tables.data_ptr()
    torch.testing.assert_close(
        fixed_block_tables,
        torch.tensor([[0, 1, 2, 3], [2, 3, 4, 5]], dtype=torch.int32),
    )
    assert run_kwargs["out"].shape == (2, attn.num_heads, attn.head_dim)
    assert run_kwargs["out"].data_ptr() == output.data_ptr()
    assert run_kwargs["validate"] is False
    if requires_control_reset:
        assert torch.count_nonzero(split_kv_counter) == 0
    else:
        torch.testing.assert_close(
            split_kv_counter,
            torch.full_like(split_kv_counter, 0x07070707),
        )
    torch.testing.assert_close(params.workspace[:32], torch.full((32,), 7, dtype=torch.uint8))
    torch.testing.assert_close(params.workspace[40:], torch.full((24,), 7, dtype=torch.uint8))
    preprocess_args = generation_preprocess.call_args.args
    assert preprocess_args[15] == params.seq_offset
    assert preprocess_args[39] == total_num_blocks
    assert generation_preprocess.call_args.kwargs["skip_fmha_workspace"] is True
    get_page_index_upper_bound.assert_called_once()

    block_tables[:, 0].add_(20)
    block_tables[:, 1].add_(200)
    sequence_lengths.add_(1)
    params.workspace.fill_(9)
    fmha.run_generation(params)

    wrapper_factory.assert_called_once_with(kv_layout="HND")
    wrapper.plan.assert_called_once()
    assert wrapper.run.call_count == 2
    second_run_kwargs = wrapper.run.call_args.kwargs
    assert second_run_kwargs["block_tables"].data_ptr() == block_tables.data_ptr()
    assert second_run_kwargs["block_tables"].stride() == (8, 1)
    torch.testing.assert_close(
        second_run_kwargs["block_tables"],
        torch.tensor([[20, 21, 22, 23], [22, 23, 24, 25]], dtype=torch.int32),
    )
    torch.testing.assert_close(run_args[2], torch.tensor([34, 65], dtype=torch.int32))
    if requires_control_reset:
        assert torch.count_nonzero(split_kv_counter) == 0
    else:
        torch.testing.assert_close(
            split_kv_counter,
            torch.full_like(split_kv_counter, 0x09090909),
        )
    torch.testing.assert_close(params.workspace[:32], torch.full((32,), 9, dtype=torch.uint8))
    torch.testing.assert_close(params.workspace[40:], torch.full((24,), 9, dtype=torch.uint8))


@pytest.mark.cpu_only
def test_decode_layer_adapters_bind_the_same_shared_workspace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    wrappers = [
        create_autospec(prims_decode_module.BatchDecodePagedTSWrapper, instance=True)
        for _ in range(2)
    ]
    wrapper_factory = Mock(side_effect=wrappers)
    monkeypatch.setattr(
        prims_decode_module,
        "BatchDecodePagedTSWrapper",
        wrapper_factory,
    )
    attentions = [_Attention(), _Attention()]
    layers = [PrimsTSFmha(attn) for attn in attentions]
    shared_workspace = torch.empty(64, dtype=torch.uint8)

    def get_wrapper(layer: PrimsTSFmha) -> object:
        return layer._get_or_plan_decode_wrapper(
            shared_workspace,
            batch_size=2,
            num_qo_heads=8,
            num_kv_heads=2,
            head_dim=128,
            page_size=32,
            seq_len_q=1,
            max_kv_len=64,
            q_dtype=torch.bfloat16,
            kv_dtype=torch.bfloat16,
            output_dtype=torch.bfloat16,
            mask_type="causal",
            window_left=-1,
        )

    first_results = [get_wrapper(layer) for layer in layers]
    second_results = [get_wrapper(layer) for layer in layers]

    assert first_results == second_results == wrappers
    assert wrapper_factory.call_count == 2
    for wrapper in wrappers:
        wrapper.plan.assert_called_once()
        assert wrapper.plan.call_args.kwargs["workspace_buffer"] is shared_workspace


@pytest.mark.cpu_only
def test_context_wrapper_cache_plans_each_batch_once_and_reuses_a_b_a(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    wrappers = [Mock(), Mock()]
    wrapper_factory = Mock(side_effect=wrappers)
    monkeypatch.setattr(
        prims_context_module,
        "BatchPrefillPagedTSWrapper",
        wrapper_factory,
    )
    attn = _Attention()
    fmha = PrimsTSFmha(attn)
    k_cache = torch.empty((8, 2, 32, 128), dtype=torch.bfloat16)
    v_cache = torch.empty_like(k_cache)

    def get_wrapper(batch_size: int) -> object:
        q = torch.empty((batch_size, 8, 128), dtype=torch.bfloat16)
        return fmha._get_or_plan_context_wrapper(
            q,
            k_cache,
            v_cache,
            batch_size=batch_size,
            max_q_len=128,
            max_kv_len=256,
            page_size=32,
            mask_type="causal",
            window_left=-1,
            softmax_scale=1.0 / math.sqrt(128),
            output_dtype=torch.bfloat16,
        )

    first_a = get_wrapper(1)
    profile_b = get_wrapper(2)
    second_a = get_wrapper(1)

    assert first_a is second_a is wrappers[0]
    assert profile_b is wrappers[1]
    assert wrapper_factory.call_count == 2
    for wrapper in wrappers:
        wrapper.plan.assert_called_once()
    assert set(fmha._context_wrappers) == {1, 2}


@pytest.mark.cpu_only
def test_decode_wrapper_cache_plans_each_batch_once_and_reuses_a_b_a(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    wrappers = [
        create_autospec(prims_decode_module.BatchDecodePagedTSWrapper, instance=True)
        for _ in range(2)
    ]
    wrapper_factory = Mock(side_effect=wrappers)
    monkeypatch.setattr(
        prims_decode_module,
        "BatchDecodePagedTSWrapper",
        wrapper_factory,
    )
    attn = _Attention()
    fmha = PrimsTSFmha(attn)
    workspace = torch.empty(64, dtype=torch.uint8)

    def get_wrapper(batch_size: int) -> object:
        return fmha._get_or_plan_decode_wrapper(
            workspace,
            batch_size=batch_size,
            num_qo_heads=8,
            num_kv_heads=2,
            head_dim=128,
            page_size=32,
            seq_len_q=1,
            max_kv_len=256,
            q_dtype=torch.bfloat16,
            kv_dtype=torch.bfloat16,
            output_dtype=torch.bfloat16,
            mask_type="causal",
            window_left=-1,
        )

    first_a = get_wrapper(1)
    profile_b = get_wrapper(2)
    second_a = get_wrapper(1)

    assert first_a is second_a is wrappers[0]
    assert profile_b is wrappers[1]
    assert wrapper_factory.call_count == 2
    for wrapper in wrappers:
        wrapper.plan.assert_called_once()
    assert set(fmha._decode_wrappers) == {1, 2}


@pytest.mark.cpu_only
def test_workspace_allocation_change_invalidates_only_workspace_bound_wrappers() -> None:
    attn = _Attention()
    fmha = PrimsTSFmha(attn)
    first_workspace = torch.empty(32, dtype=torch.uint8)
    fmha._update_workspace_allocation(first_workspace)
    fmha._context_wrappers[1] = Mock()
    fmha._decode_wrappers[1] = Mock()
    fmha._mla_decode_wrappers[(1, 1)] = Mock()
    fmha._mla_context_buffer_views[((1,), (1,), 1, 0)] = {}
    fmha._mla_context_buffer_base = (first_workspace.data_ptr(), first_workspace.numel())

    second_workspace = torch.empty(64, dtype=torch.uint8)
    fmha._update_workspace_allocation(second_workspace)

    assert set(fmha._context_wrappers) == {1}
    assert fmha._decode_wrappers == {}
    assert fmha._mla_decode_wrappers == {}
    assert not fmha._mla_context_buffer_views
    assert fmha._mla_context_buffer_base is None


def _views_inside(buffers: dict[str, torch.Tensor], workspace: torch.Tensor) -> bool:
    start = workspace.data_ptr()
    end = start + workspace.numel() * workspace.element_size()
    return all(
        start <= view.data_ptr() and view.data_ptr() + view.numel() * view.element_size() <= end
        for view in buffers.values()
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize("fp8", [False, True])
def test_mla_context_view_cache_stays_bounded(fp8: bool) -> None:
    attn = _Attention(head_dim=192, is_mla=True, num_heads=6, num_kv_heads=6)
    attn.qk_nope_head_dim = 128
    attn.v_head_dim = 128
    attn.quant_mode = QuantMode.from_description(use_fp8_kv_cache=fp8)
    fmha = PrimsTSFmha(attn)
    k = torch.empty(64, 6 * 192, dtype=torch.bfloat16)
    largest = torch.empty(100, 6 * 192, dtype=torch.bfloat16)
    workspace = torch.empty(fmha._mla_context_workspace_layout(largest, k, 2)[1], dtype=torch.uint8)

    for rows in range(1, 101):
        q = torch.empty(rows, 6 * 192, dtype=torch.bfloat16)
        assert _views_inside(fmha._mla_context_buffers(workspace, q, k, 2), workspace)
    assert len(fmha._mla_context_buffer_views) == prims_ts_module._MLA_CONTEXT_VIEW_CACHE_ENTRIES

    # The most recent shape stays cached; a replaced workspace drops every view.
    assert fmha._mla_context_buffers(workspace, largest, k, 2) is fmha._mla_context_buffers(
        workspace, largest, k, 2
    )
    replacement = torch.empty_like(workspace)
    buffers = fmha._mla_context_buffers(replacement, largest, k, 2)
    assert _views_inside(buffers, replacement)
    assert len(fmha._mla_context_buffer_views) == 1


def _plan_state_with(state_type: type, **values: object) -> object:
    """A ``state_type`` plan state holding ``values``, with None in its other required fields."""
    required = {
        field.name: None
        for field in fields(state_type)
        if field.default is MISSING and field.default_factory is MISSING
    }
    return state_type(**{**required, **values})


def test_workspace_grown_in_place_rebinds_the_cached_decode_plans(monkeypatch) -> None:
    """A workspace grown in place (a later CUDA graph warmup shape resized the same tensor) keeps
    every cached decode plan: its views are bound again on the new allocation without planning, a
    standard decode's at the tail its batch reserves and an MLA decode's on the whole workspace.
    This is safe inside a capture, which then finds each shape the warmup-only pass planned. A plan
    whose scratch no longer fits is dropped."""
    from tensorrt_llm._torch.attention.backends.prims_ts.variants.decode import (
        launch as decode_launch,
    )
    from tensorrt_llm._torch.attention.backends.prims_ts.variants.decode.plan import DecodePlanState
    from tensorrt_llm._torch.attention.backends.prims_ts.variants.mla_decode import (
        MLADecodePlanState,
    )
    from tensorrt_llm._torch.attention.backends.prims_ts.variants.mla_decode import (
        launch as mla_launch,
    )

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    decode_layout = decode_launch.make_decode_workspace_layout(
        ((2, 4), (2,), (4,)), torch.bfloat16, use_separate_reduction_kernel=False
    )
    mla_layout = mla_launch.make_mla_workspace_layout(64, 1, 1, include_lse=False)
    scratch = decode_layout.total_bytes
    # Sizes off the 32-byte grid, so the tail's offset rounds down to it.
    before, after = max(scratch, mla_layout.total_bytes) + 100, 3 * scratch + 1000
    attn = _Attention()
    fmha = PrimsTSFmha(attn)
    workspace = torch.empty(before, dtype=torch.uint8)
    fmha._update_workspace_allocation(workspace)
    tail = workspace[(before - scratch) // 32 * 32 :][:scratch]
    decode = Mock()
    decode.plan_state = _plan_state_with(
        DecodePlanState,
        device=workspace.device,
        workspace_buffer=tail,
        workspace_layout=decode_layout,
        workspace=decode_launch.bind_decode_workspace(tail, decode_layout),
    )
    mla = Mock()
    mla.plan_state = _plan_state_with(
        MLADecodePlanState,
        device=workspace.device,
        workspace_buffer=workspace,
        workspace_layout=mla_layout,
        workspace_views=mla_launch.bind_mla_workspace(workspace, mla_layout),
    )
    fmha._decode_wrappers[4] = decode
    fmha._mla_decode_wrappers[(4, 1)] = mla

    workspace.resize_(after)
    fmha._update_workspace_allocation(workspace)

    decode.plan.assert_not_called()
    mla.plan.assert_not_called()
    assert fmha._decode_wrappers == {4: decode}
    assert fmha._mla_decode_wrappers == {(4, 1): mla}
    tail = workspace[(after - scratch) // 32 * 32 :][:scratch]
    assert tail.numel() == scratch
    state = decode.plan_state
    assert (state.workspace_buffer.data_ptr(), state.workspace_buffer.numel()) == (
        tail.data_ptr(),
        scratch,
    )
    views = decode_launch.bind_decode_workspace(tail, decode_layout)
    assert state.workspace.partial_o.data_ptr() == views.partial_o.data_ptr()
    assert state.workspace.split_kv_counter.data_ptr() == views.split_kv_counter.data_ptr()
    state = mla.plan_state
    assert (state.workspace_buffer.data_ptr(), state.workspace_buffer.numel()) == (
        workspace.data_ptr(),
        after,
    )
    assert state.workspace_views.kernel_workspace.data_ptr() == workspace.data_ptr()

    workspace.resize_(16)
    fmha._update_workspace_allocation(workspace)
    assert fmha._decode_wrappers == {}
    assert fmha._mla_decode_wrappers == {}


def _get_test_mla_wrapper(
    fmha: PrimsTSFmha,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    workspace_buffer: torch.Tensor,
    *,
    mask_type: str = "causal",
    query_width: int = 1,
    store_softmax_stats: bool = False,
    cp_world: int = 1,
) -> object:
    return fmha._get_or_plan_mla_decode_wrapper(
        workspace_buffer,
        batch_size=int(block_tables.shape[0]),
        num_heads=4,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        page_size=32,
        max_q_len=query_width,
        max_kv_len=block_tables.shape[-1] * 32,
        q_dtype=torch.bfloat16,
        kv_dtype=torch.bfloat16,
        output_dtype=torch.bfloat16,
        mask_type=mask_type,
        lse_mode="base2" if store_softmax_stats else "none",
        cp_world=cp_world,
        cp_interleave_size=32 if cp_world > 1 else 1,
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize("fp8", [False, True], ids=["bf16", "fp8"])
@pytest.mark.parametrize(
    "query_width,helix_mode,page_size",
    [
        (1, "none", 32),
        (6, "none", 128),
        (8, "none", 32),
        (1, "single", 128),
        (1, "token", 32),
        (6, "token", 128),
        (8, "token", 32),
    ],
)
def test_mla_eager_wrapper_plans_once_and_reads_live_fixed_metadata(
    monkeypatch: pytest.MonkeyPatch,
    fp8: bool,
    page_size: int,
    query_width: int,
    helix_mode: str,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    attn = _Attention(head_dim=576, is_mla=True, num_heads=4)
    attn.quant_mode = QuantMode.FP8_KV_CACHE if fp8 else QuantMode(0)
    fmha = PrimsTSFmha(attn)
    kernel_dtype = torch.float8_e4m3fn if fp8 else torch.bfloat16
    kv_cache = torch.empty((20, 1, page_size, 576), dtype=kernel_dtype)
    block_tables = torch.tensor(
        [
            [[0, 1, 2], [10, 11, 12]],
            [[3, 4, 5], [13, 14, 15]],
        ],
        dtype=torch.int32,
    )
    build_metadata = Mock(return_value=(kv_cache, block_tables, None))
    wrapper = create_autospec(prims_mla_module.BatchMLADecodePagedTSWrapper, instance=True)
    wrapper_factory = Mock(return_value=wrapper)
    monkeypatch.setattr(
        prims_ts_module.thop,
        "build_trtllm_gen_kv_cache_metadata",
        build_metadata,
    )
    monkeypatch.setattr(
        prims_ts_package,
        "get_prims_ts_batch_mla_decode_workspace_size",
        Mock(return_value=64),
    )
    monkeypatch.setattr(
        prims_mla_module,
        "BatchMLADecodePagedTSWrapper",
        wrapper_factory,
    )

    num_tokens = 2 * query_width
    helix = helix_mode != "none"
    # Include unused capacity to catch accidental context/padded-row offsets.
    global_lengths = torch.tensor(
        [page_size - 1, 2 * page_size] + [999] * 4,
        dtype=torch.int32,
    )
    stats = torch.empty((num_tokens, attn.num_heads, 2), dtype=torch.float32) if helix else None
    metadata = SimpleNamespace(
        is_cuda_graph=False,
        helix_position_offsets=torch.empty(num_tokens, dtype=torch.int32) if helix else None,
        _helix_spec_tokens_valid=helix_mode == "token",
        helix_kv_bounds=None,
        helix_global_kv_lens=global_lengths,
        mapping=SimpleNamespace(cp_size=2, cp_rank=1),
        tokens_per_block=page_size,
        beam_width=1,
        kv_cache_block_offsets=torch.empty((2, 2, 3), dtype=torch.int32),
        host_kv_cache_pool_pointers=torch.tensor([1234], dtype=torch.int64),
        host_kv_cache_pool_mapping=torch.tensor([[0, 0]], dtype=torch.int32),
    )
    output = torch.empty((num_tokens, attn.num_heads, 512), dtype=torch.bfloat16)
    forward_args = AttentionForwardArgs(
        output=output,
        attention_input_type=AttentionInputType.generation_only,
        attention_window_size=64,
        quant_q_buffer=torch.zeros(num_tokens * attn.num_heads * 576 + 16, dtype=torch.uint8)
        if fp8
        else None,
        bmm1_scale=torch.tensor([0.125, 0.125 * math.log2(math.e)]) if fp8 else None,
        bmm2_scale=torch.tensor([2.0]) if fp8 else None,
        softmax_stats_tensor=stats,
    )
    all_sequence_lengths = torch.tensor(
        [999, 999, 0, page_size] if helix else [999, 999, page_size + 1, page_size * 2],
        dtype=torch.int32,
    )
    sequence_lengths = all_sequence_lengths[2:]
    params = FmhaParams(
        attn=attn,
        meta=metadata,
        fwd=forward_args,
        workspace=torch.empty(64, dtype=torch.uint8),
        query_input=torch.empty((num_tokens, attn.num_heads * 576), dtype=torch.bfloat16),
        output=output,
        sequence_lengths=sequence_lengths,
        input_seq_length=query_width,
        max_past_kv_length=64,
        max_attention_window_size=64,
        cyclic_attention_window_size=64,
        num_tokens=num_tokens,
        seq_offset=2,
        tokens_per_block=page_size,
        kv_factor=1,
        total_num_blocks=20,
        batch_size=2,
        num_requests=2,
    )

    fmha.run_mla_generation(params)

    wrapper_factory.assert_called_once_with()
    wrapper.plan.assert_called_once()
    plan_kwargs = wrapper.plan.call_args.kwargs
    workspace_buffer = plan_kwargs["workspace_buffer"]
    assert workspace_buffer.data_ptr() == params.workspace.data_ptr()
    assert workspace_buffer.numel() == 64
    assert {key: value for key, value in plan_kwargs.items() if key != "workspace_buffer"} == {
        "device": params.workspace.device,
        "batch_size": 2,
        "num_qo_heads": attn.num_heads,
        "kv_lora_rank": 512,
        "qk_rope_head_dim": 64,
        "page_size": page_size,
        "max_kv_len": 3 * page_size,
        "max_q_len": query_width,
        "packed_query": False,
        "q_dtype": kernel_dtype,
        "kv_dtype": kernel_dtype,
        "out_dtype": torch.bfloat16,
        "mask_type": "causal",
        "lse_mode": "base2" if helix else "none",
        "cp_world": 2 if helix else 1,
        "cp_interleave_size": page_size if helix else 1,
        "zero_empty_rows": False,
    }
    wrapper.run.assert_called_once()
    run_args = wrapper.run.call_args.args
    run_kwargs = wrapper.run.call_args.kwargs
    assert run_args[0].shape == (2, query_width, attn.num_heads, 576)
    query_buffer = forward_args.quant_q_buffer if fp8 else params.query_input
    assert run_args[0].data_ptr() == query_buffer.data_ptr()
    assert run_args[0].dtype == kernel_dtype
    assert run_args[1] is kv_cache
    assert run_kwargs["block_tables"].shape == (2, 3)
    assert run_kwargs["block_tables"].stride() == (6, 1)
    assert run_kwargs["block_tables"].data_ptr() == block_tables.data_ptr()
    torch.testing.assert_close(
        run_kwargs["block_tables"],
        torch.tensor([[0, 1, 2], [3, 4, 5]], dtype=torch.int32),
    )
    expected_lengths = global_lengths[:2] if helix else sequence_lengths
    assert run_kwargs["seq_lens_kv"].data_ptr() == expected_lengths.data_ptr()
    torch.testing.assert_close(run_kwargs["seq_lens_kv"], expected_lengths)
    assert run_kwargs["cp_rank"] == (1 if helix else 0)
    assert "kv_bounds" not in run_kwargs
    assert run_kwargs["out"].shape == (2, query_width, attn.num_heads, 512)
    assert run_kwargs["out"].data_ptr() == output.data_ptr()
    assert run_kwargs["softmax_scale"] == pytest.approx(0.125 if fp8 else 1.0 / math.sqrt(128 + 64))
    assert run_kwargs["output_scale"] == (2.0 if fp8 else 1.0)
    assert run_kwargs["validate"] is False
    if helix:
        assert forward_args.softmax_stats_is_lse
        assert run_kwargs["lse"].shape == (2, query_width, attn.num_heads)
        assert run_kwargs["lse"].data_ptr() == stats.data_ptr()
    else:
        assert not forward_args.softmax_stats_is_lse
        assert run_kwargs["lse"] is None

    block_tables[:, 0].add_(20)
    block_tables[:, 1].add_(200)
    sequence_lengths.add_(1)
    global_lengths[:2].add_(1)
    with monkeypatch.context() as capture_patch:
        capture_patch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        capture_patch.setattr(torch.Tensor, "item", Mock(side_effect=AssertionError("device read")))
        capture_patch.setattr(torch.Tensor, "cpu", Mock(side_effect=AssertionError("device read")))
        fmha.run_mla_generation(params)

    wrapper_factory.assert_called_once_with()
    wrapper.plan.assert_called_once()
    assert wrapper.run.call_count == 2
    run_kwargs = wrapper.run.call_args.kwargs
    assert run_kwargs["block_tables"].data_ptr() == block_tables.data_ptr()
    assert run_kwargs["block_tables"].stride() == (6, 1)
    torch.testing.assert_close(
        run_kwargs["block_tables"],
        torch.tensor([[20, 21, 22], [23, 24, 25]], dtype=torch.int32),
    )
    assert run_kwargs["seq_lens_kv"].data_ptr() == expected_lengths.data_ptr()
    torch.testing.assert_close(run_kwargs["seq_lens_kv"], expected_lengths)
    assert fmha._mla_decode_wrappers[(2, query_width)] is wrapper
    assert len(fmha._mla_decode_plan_profiles) == 1
    assert asdict(next(iter(fmha._mla_decode_plan_profiles))) == {
        key: value
        for key, value in plan_kwargs.items()
        if key not in ("workspace_buffer", "zero_empty_rows")
    }


@pytest.mark.cpu_only
@pytest.mark.parametrize("buffer_dtype", [torch.uint8, torch.float8_e4m3fn])
def test_mla_fp8_inputs_reuse_scales_without_device_reads(
    monkeypatch: pytest.MonkeyPatch, buffer_dtype: torch.dtype
) -> None:
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    fmha = PrimsTSFmha(_Attention(head_dim=576, is_mla=True))
    q = torch.empty((2, 8 * 576), dtype=torch.bfloat16)
    quant_q = torch.arange(q.numel() + 16, dtype=torch.int32).to(torch.uint8).view(buffer_dtype)
    fwd = AttentionForwardArgs(
        quant_q_buffer=quant_q,
        bmm1_scale=torch.tensor([0.125, 0.125 * math.log2(math.e)]),
        bmm2_scale=torch.tensor([2.0]),
    )
    query, bmm1, bmm2 = fmha._get_mla_fp8_inputs(q, fwd)
    assert query.dtype == torch.float8_e4m3fn
    assert query.numel() == q.numel()
    assert query.data_ptr() == quant_q.data_ptr()
    torch.testing.assert_close(query.view(torch.uint8), quant_q.view(torch.uint8)[: q.numel()])
    assert (bmm1, bmm2) == (0.125, 2.0)

    # Each request gets fresh preprocessing buffers with the same layer-static
    # scale values. Neither eager reuse nor capture may read those values again.
    fwd = replace(
        fwd,
        quant_q_buffer=quant_q.clone(),
        bmm1_scale=fwd.bmm1_scale.clone(),
        bmm2_scale=fwd.bmm2_scale.clone(),
    )
    device_read = Mock(side_effect=AssertionError("unexpected device scalar read"))
    monkeypatch.setattr(torch.Tensor, "item", device_read)
    for capturing in (False, True):
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", Mock(return_value=capturing))
        query, bmm1, bmm2 = fmha._get_mla_fp8_inputs(q, fwd)
        assert query.data_ptr() == fwd.quant_q_buffer.data_ptr()
        assert (bmm1, bmm2) == (0.125, 2.0)
    device_read.assert_not_called()

    fmha._mla_fp8_scales = None
    with pytest.raises(RuntimeError, match="scales must be cached before CUDA graph capture"):
        fmha._get_mla_fp8_inputs(q, fwd)
    device_read.assert_not_called()


@pytest.mark.cpu_only
@pytest.mark.parametrize("scale_name", ["bmm1_scale", "bmm2_scale"])
@pytest.mark.parametrize("value", [0.0, -1.0, float("nan"), float("inf")])
def test_mla_fp8_rejects_invalid_scales(
    monkeypatch: pytest.MonkeyPatch, scale_name: str, value: float
) -> None:
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    fmha = PrimsTSFmha(_Attention(head_dim=576, is_mla=True))
    q = torch.empty((1, 8 * 576), dtype=torch.bfloat16)
    fwd = AttentionForwardArgs(
        quant_q_buffer=torch.empty(q.shape, dtype=torch.uint8),
        bmm1_scale=torch.ones(2),
        bmm2_scale=torch.ones(1),
    )
    fwd = replace(fwd, **{scale_name: torch.tensor([value])})
    with pytest.raises(RuntimeError, match="scales must be finite and positive"):
        fmha._get_mla_fp8_inputs(q, fwd)
    assert fmha._mla_fp8_scales is None


@pytest.mark.cpu_only
def test_mla_wrapper_cache_plans_each_batch_once_and_reuses_a_b_a(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    attn = _Attention(head_dim=576, is_mla=True, num_heads=4)
    fmha = PrimsTSFmha(attn)
    wrappers = [
        create_autospec(prims_mla_module.BatchMLADecodePagedTSWrapper, instance=True)
        for _ in range(2)
    ]
    wrapper_factory = Mock(side_effect=wrappers)
    monkeypatch.setattr(
        prims_mla_module,
        "BatchMLADecodePagedTSWrapper",
        wrapper_factory,
    )
    block_tables = torch.tensor([[0, 1, 2], [3, 4, 5]], dtype=torch.int32)
    seq_lens = torch.tensor([33, 64], dtype=torch.int32)
    workspace = torch.empty(64, dtype=torch.uint8)

    first = _get_test_mla_wrapper(fmha, block_tables, seq_lens, workspace)
    cached_first = _get_test_mla_wrapper(fmha, block_tables, seq_lens, workspace)
    block_pointer_hit = _get_test_mla_wrapper(
        fmha,
        block_tables.clone(),
        seq_lens,
        workspace,
    )
    seq_pointer_hit = _get_test_mla_wrapper(
        fmha,
        block_tables,
        seq_lens.clone(),
        workspace,
    )
    profile_b = _get_test_mla_wrapper(
        fmha,
        block_tables[:1],
        seq_lens[:1],
        workspace,
    )
    profile_a_again = _get_test_mla_wrapper(
        fmha,
        block_tables,
        seq_lens,
        workspace,
    )

    assert all(
        result is wrappers[0]
        for result in (
            first,
            cached_first,
            block_pointer_hit,
            seq_pointer_hit,
            profile_a_again,
        )
    )
    assert profile_b is wrappers[1]
    assert wrapper_factory.call_count == 2
    for wrapper in wrappers:
        wrapper.plan.assert_called_once()
        assert wrapper.plan.call_args.kwargs["workspace_buffer"] is workspace
    assert fmha._mla_decode_wrappers[(2, 1)] is wrappers[0]
    assert fmha._mla_decode_wrappers[(1, 1)] is wrappers[1]
    profiles = fmha._mla_decode_plan_profiles.copy()
    assert {profile.batch_size for profile in profiles} == {1, 2}
    fmha._update_workspace_allocation(workspace)
    assert not fmha._mla_decode_wrappers
    assert fmha._mla_decode_plan_profiles == profiles


@pytest.mark.cpu_only
def test_mla_wrapper_capture_uses_cached_plan_and_rejects_plan_miss(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    capturing = False
    monkeypatch.setattr(
        torch.cuda,
        "is_current_stream_capturing",
        lambda: capturing,
    )
    wrapper = create_autospec(prims_mla_module.BatchMLADecodePagedTSWrapper, instance=True)
    wrapper_factory = Mock(return_value=wrapper)
    monkeypatch.setattr(
        prims_mla_module,
        "BatchMLADecodePagedTSWrapper",
        wrapper_factory,
    )
    attn = _Attention(head_dim=576, is_mla=True, num_heads=4)
    fmha = PrimsTSFmha(attn)
    block_tables = torch.tensor([[0, 1, 2]], dtype=torch.int32)
    seq_lens = torch.tensor([33], dtype=torch.int32)
    workspace = torch.empty(64, dtype=torch.uint8)
    planned = _get_test_mla_wrapper(fmha, block_tables, seq_lens, workspace)
    capturing = True

    cached = _get_test_mla_wrapper(fmha, block_tables, seq_lens, workspace)
    with pytest.raises(RuntimeError, match="must be planned before CUDA graph capture"):
        _get_test_mla_wrapper(
            fmha,
            torch.tensor([[0, 1, 2], [3, 4, 5]], dtype=torch.int32),
            torch.tensor([33, 64], dtype=torch.int32),
            workspace,
        )

    assert cached is planned is wrapper
    wrapper_factory.assert_called_once_with()
    wrapper.plan.assert_called_once()


@pytest.mark.cpu_only
@pytest.mark.parametrize("helix", [False, True])
def test_mla_wrapper_cache_separates_query_widths(
    monkeypatch: pytest.MonkeyPatch,
    helix: bool,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    wrapper_factory = Mock(side_effect=lambda: Mock())
    monkeypatch.setattr(prims_mla_module, "BatchMLADecodePagedTSWrapper", wrapper_factory)
    fmha = PrimsTSFmha(_Attention(head_dim=576, is_mla=True, num_heads=4))
    block_tables = torch.zeros((2, 3), dtype=torch.int32)
    seq_lens = torch.tensor([33, 64], dtype=torch.int32)
    workspace = torch.empty(64, dtype=torch.uint8)
    widths = (1, 6, 8)
    planned = []
    for query_width in widths:
        planned.append(
            _get_test_mla_wrapper(
                fmha,
                block_tables,
                seq_lens,
                workspace,
                query_width=query_width,
                store_softmax_stats=helix,
                cp_world=2 if helix else 1,
            )
        )
    assert wrapper_factory.call_count == len(widths)
    assert len({id(wrapper) for wrapper in planned}) == len(widths)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    for query_width, wrapper in zip(reversed(widths), reversed(planned)):
        assert (
            _get_test_mla_wrapper(
                fmha,
                block_tables,
                seq_lens,
                workspace,
                query_width=query_width,
                store_softmax_stats=helix,
                cp_world=2 if helix else 1,
            )
            is wrapper
        )
        wrapper.plan.assert_called_once()


@pytest.mark.cpu_only
@pytest.mark.parametrize("is_cuda_graph", [False, True], ids=["eager", "cuda-graph"])
def test_mla_wrapper_receives_v2_bound_and_shared_workspace(
    monkeypatch: pytest.MonkeyPatch,
    is_cuda_graph: bool,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    attn = _Attention(head_dim=576, is_mla=True, num_heads=4)
    fmha = PrimsTSFmha(attn)
    kv_cache = torch.empty((20, 1, 32, 576), dtype=torch.bfloat16)
    block_tables = torch.tensor(
        [
            [[0, 1, 2], [10, 11, 12]],
            [[3, 4, 5], [13, 14, 15]],
        ],
        dtype=torch.int32,
    )
    build_metadata = Mock(return_value=(kv_cache, block_tables, None))
    wrapper = create_autospec(prims_mla_module.BatchMLADecodePagedTSWrapper, instance=True)
    wrapper_factory = Mock(return_value=wrapper)
    monkeypatch.setattr(
        prims_ts_module.thop,
        "build_trtllm_gen_kv_cache_metadata",
        build_metadata,
    )
    monkeypatch.setattr(
        prims_ts_package,
        "get_prims_ts_batch_mla_decode_workspace_size",
        Mock(return_value=96),
    )
    monkeypatch.setattr(
        prims_mla_module,
        "BatchMLADecodePagedTSWrapper",
        wrapper_factory,
    )

    get_page_index_upper_bound = Mock(return_value=20)
    metadata = SimpleNamespace(
        is_cuda_graph=is_cuda_graph,
        helix_position_offsets=None,
        beam_width=1,
        kv_cache_block_offsets=torch.empty((2, 2, 3), dtype=torch.int32),
        host_kv_cache_pool_pointers=torch.tensor([1234], dtype=torch.int64),
        host_kv_cache_pool_mapping=torch.tensor([[0, 0]], dtype=torch.int32),
        kv_cache_manager=_make_v2_manager(
            impl=SimpleNamespace(get_page_index_upper_bound=get_page_index_upper_bound)
        ),
    )
    total_num_blocks = fmha._get_total_num_blocks(metadata)
    output = torch.empty((2, attn.num_heads, 512), dtype=torch.bfloat16)
    forward_args = AttentionForwardArgs(
        output=output,
        attention_input_type=AttentionInputType.generation_only,
        attention_window_size=64,
    )
    sequence_lengths = torch.tensor([0, 33, 64], dtype=torch.int32)[1:]
    assert sequence_lengths.data_ptr() % 16 != 0
    params = FmhaParams(
        attn=attn,
        meta=metadata,
        fwd=forward_args,
        workspace=torch.empty(96, dtype=torch.uint8),
        query_input=torch.empty((2, attn.num_heads * 576), dtype=torch.bfloat16),
        output=output,
        sequence_lengths=sequence_lengths,
        input_seq_length=1,
        max_past_kv_length=64,
        max_attention_window_size=64,
        cyclic_attention_window_size=64,
        num_tokens=2,
        seq_offset=2,
        tokens_per_block=32,
        kv_factor=1,
        total_num_blocks=total_num_blocks,
        batch_size=2,
        num_requests=2,
    )

    fmha.run_mla_generation(params)

    wrapper_factory.assert_called_once_with()
    wrapper.plan.assert_called_once()
    plan_kwargs = wrapper.plan.call_args.kwargs
    assert plan_kwargs["device"] == params.workspace.device
    assert plan_kwargs["batch_size"] == 2
    assert plan_kwargs["num_qo_heads"] == attn.num_heads
    assert plan_kwargs["kv_lora_rank"] == 512
    assert plan_kwargs["qk_rope_head_dim"] == 64
    assert plan_kwargs["page_size"] == 32
    assert plan_kwargs["max_kv_len"] == 96
    assert plan_kwargs["packed_query"] is False
    assert plan_kwargs["workspace_buffer"].data_ptr() == params.workspace.data_ptr()
    assert plan_kwargs["workspace_buffer"].numel() == 96
    wrapper.run.assert_called_once()
    run_args = wrapper.run.call_args.args
    run_kwargs = wrapper.run.call_args.kwargs
    assert run_args[0].shape == (2, 1, attn.num_heads, 576)
    assert run_args[0].data_ptr() == params.query_input.data_ptr()
    assert run_args[1] is kv_cache
    torch.testing.assert_close(
        run_kwargs["block_tables"],
        torch.tensor([[0, 1, 2], [3, 4, 5]], dtype=torch.int32),
    )
    assert run_kwargs["block_tables"].shape == (2, 3)
    assert run_kwargs["block_tables"].stride() == (6, 1)
    assert run_kwargs["block_tables"].data_ptr() == block_tables.data_ptr()
    torch.testing.assert_close(run_kwargs["seq_lens_kv"], params.sequence_lengths)
    assert run_kwargs["seq_lens_kv"].data_ptr() == params.sequence_lengths.data_ptr()
    assert run_kwargs["out"].shape == (2, 1, attn.num_heads, 512)
    assert run_kwargs["out"].data_ptr() == output.data_ptr()
    assert run_kwargs["softmax_scale"] == pytest.approx(1.0 / math.sqrt(128 + 64))
    assert run_kwargs["output_scale"] == 1.0
    assert run_kwargs["validate"] is False
    builder_args = build_metadata.call_args.args
    assert builder_args[8] == total_num_blocks
    assert builder_args[10] == params.seq_offset
    assert builder_args[11] == 2
    assert builder_args[12] == torch.bfloat16
    get_page_index_upper_bound.assert_called_once()


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "is_cuda_graph,fp8,query_width,with_stats,helix",
    [
        (False, False, 1, False, False),
        (True, False, 6, True, True),
        (True, True, 1, False, True),
        (False, True, 8, True, False),
    ],
)
def test_mla_prepare_workspace_sizes_caller_owned_workspace(
    monkeypatch: pytest.MonkeyPatch,
    is_cuda_graph: bool,
    fp8: bool,
    query_width: int,
    with_stats: bool,
    helix: bool,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    workspace_size = Mock(return_value=48)
    monkeypatch.setattr(
        prims_ts_package,
        "get_prims_ts_batch_mla_decode_workspace_size",
        workspace_size,
    )
    attn = _Attention(head_dim=576, is_mla=True, num_heads=4)
    attn.quant_mode = QuantMode.FP8_KV_CACHE if fp8 else QuantMode(0)
    fmha = PrimsTSFmha(attn)
    fmha._multi_processor_count = 1
    q = torch.empty((2 * query_width, attn.num_heads * 576), dtype=torch.bfloat16)
    metadata = SimpleNamespace(
        is_cuda_graph=is_cuda_graph,
        helix_position_offsets=torch.empty(2 * query_width, dtype=torch.int32) if helix else None,
        mapping=SimpleNamespace(cp_size=2, cp_rank=1),
        kv_cache_block_offsets=torch.empty((2, 2, 3), dtype=torch.int32),
        max_num_requests=2,
        num_contexts=0,
        num_generations=2,
        num_ctx_tokens=0,
        tokens_per_block=32,
        kv_lens_runtime=torch.tensor([33, 64], dtype=torch.int32),
    )
    output = torch.empty((2 * query_width, attn.num_heads * 512), dtype=torch.bfloat16)
    forward_args = AttentionForwardArgs(
        output=output,
        attention_input_type=AttentionInputType.generation_only,
        attention_window_size=96,
        softmax_stats_tensor=torch.empty((2 * query_width, attn.num_heads, 2), dtype=torch.float32)
        if with_stats
        else None,
    )

    workspace = torch.empty(0, dtype=torch.uint8)
    fmha.prepare_workspace(
        q,
        None,
        None,
        metadata,
        forward_args,
        workspace,
    )

    workspace_size.assert_called_once()
    kernel_dtype = torch.float8_e4m3fn if fp8 else torch.bfloat16
    assert workspace_size.call_args.kwargs["q_dtype"] == kernel_dtype
    assert workspace_size.call_args.kwargs["kv_dtype"] == kernel_dtype
    assert workspace_size.call_args.kwargs["out_dtype"] == torch.bfloat16
    assert workspace_size.call_args.kwargs["max_q_len"] == query_width
    assert "store_softmax_stats" not in workspace_size.call_args.kwargs
    assert workspace_size.call_args.kwargs["cp_world"] == (2 if helix else 1)
    assert workspace_size.call_args.kwargs["cp_interleave_size"] == (32 if helix else 1)
    assert workspace_size.call_args.kwargs["validate"] is False
    assert workspace.numel() == 48


@pytest.mark.cpu_only
def test_mla_prepare_workspace_preserves_cached_wrappers_with_stable_allocation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    stream = Mock()
    monkeypatch.setattr(torch.cuda, "current_stream", Mock(return_value=stream))
    workspace_size = Mock(return_value=48)
    monkeypatch.setattr(
        prims_ts_package,
        "get_prims_ts_batch_mla_decode_workspace_size",
        workspace_size,
    )
    attn = _Attention(head_dim=576, is_mla=True, num_heads=4)
    fmha = PrimsTSFmha(attn)
    fmha._multi_processor_count = 1
    workspace = torch.empty(48, dtype=torch.uint8)
    fmha._update_workspace_allocation(workspace)
    wrapper = Mock()
    fmha._mla_decode_wrappers[(2, 1)] = wrapper
    q = torch.empty((2, attn.num_heads * 576), dtype=torch.bfloat16)
    metadata = SimpleNamespace(
        is_cuda_graph=True,
        helix_position_offsets=None,
        kv_cache_block_offsets=torch.empty((2, 2, 3), dtype=torch.int32),
        max_num_requests=2,
        num_contexts=0,
        num_generations=2,
        num_ctx_tokens=0,
        tokens_per_block=32,
        kv_lens_runtime=torch.tensor([33, 64], dtype=torch.int32),
    )
    output = torch.empty((2, attn.num_heads * 512), dtype=torch.bfloat16)
    forward_args = AttentionForwardArgs(
        output=output,
        attention_input_type=AttentionInputType.generation_only,
        attention_window_size=96,
    )
    fmha.prepare_workspace(q, None, None, metadata, forward_args, workspace)
    fmha.prepare_workspace(q.clone(), None, None, metadata, forward_args, workspace)

    stream.synchronize.assert_not_called()
    assert fmha._mla_decode_wrappers[(2, 1)] is wrapper
    assert workspace.numel() == 48
    workspace_size.assert_called_once()


@pytest.mark.cpu_only
def test_mla_caller_workspace_grows_across_plan_profiles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    required_bytes = iter((32, 64))
    monkeypatch.setattr(
        prims_ts_package,
        "get_prims_ts_batch_mla_decode_workspace_size",
        lambda *args, **kwargs: next(required_bytes),
    )
    attn = _Attention(head_dim=576, is_mla=True, num_heads=4)
    fmha = PrimsTSFmha(attn)
    fmha._multi_processor_count = 1
    q = torch.empty((2, attn.num_heads * 576), dtype=torch.bfloat16)
    metadata = SimpleNamespace(
        is_cuda_graph=False,
        helix_position_offsets=None,
        kv_cache_block_offsets=torch.empty((2, 2, 3), dtype=torch.int32),
        max_num_requests=2,
        num_contexts=0,
        num_generations=2,
        num_ctx_tokens=0,
        tokens_per_block=32,
        kv_lens_runtime=torch.tensor([33, 64], dtype=torch.int32),
    )
    forward_args = AttentionForwardArgs(
        output=torch.empty((2, attn.num_heads * 512), dtype=torch.bfloat16),
        attention_input_type=AttentionInputType.generation_only,
        attention_window_size=96,
    )
    workspace = torch.empty(0, dtype=torch.uint8)

    fmha.prepare_workspace(q, None, None, metadata, forward_args, workspace)
    assert workspace.numel() == 32

    metadata.kv_cache_block_offsets = torch.empty((2, 2, 6), dtype=torch.int32)
    fmha.prepare_workspace(q, None, None, metadata, forward_args, workspace)

    assert workspace.numel() == 64


@pytest.mark.cpu_only
@pytest.mark.parametrize("fp8,with_stats", [(False, False), (True, False), (True, True)])
def test_mla_workspace_size_cache_tracks_request_geometry(
    monkeypatch: pytest.MonkeyPatch, fp8: bool, with_stats: bool
) -> None:
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    workspace_size = Mock(
        side_effect=lambda batch, heads, latent, rope, page, capacity, **kwargs: (
            32 * batch * kwargs["max_q_len"] + capacity
        )
    )
    monkeypatch.setattr(
        prims_ts_package, "get_prims_ts_batch_mla_decode_workspace_size", workspace_size
    )
    attn = _Attention(head_dim=576, is_mla=True, num_heads=4)
    attn.quant_mode = QuantMode.FP8_KV_CACHE if fp8 else QuantMode(0)
    fmha = PrimsTSFmha(attn)
    fmha._multi_processor_count = 1
    metadata = SimpleNamespace(
        is_cuda_graph=False,
        helix_position_offsets=None,
        kv_cache_block_offsets=torch.empty((4, 2, 3), dtype=torch.int32),
        max_num_requests=4,
        max_num_tokens=32,
        num_contexts=0,
        num_generations=2,
        num_ctx_tokens=0,
        tokens_per_block=32,
    )
    workspace = torch.empty(0, dtype=torch.uint8)
    q = forward_args = None
    for index, (batch, query_width) in enumerate(((2, 1), (2, 6), (4, 8), (2, 1))):
        metadata.num_generations = batch
        metadata.max_num_requests = 4 * (index + 1)
        metadata.max_num_tokens = 32 * (index + 1)
        metadata.is_cuda_graph = bool(index % 2)
        q = torch.empty((batch * query_width, attn.num_heads * 576), dtype=torch.bfloat16)
        forward_args = AttentionForwardArgs(
            output=torch.empty((batch * query_width, attn.num_heads * 512), dtype=q.dtype),
            attention_input_type=AttentionInputType.generation_only,
            softmax_stats_tensor=torch.empty((batch * query_width, attn.num_heads, 2))
            if with_stats
            else None,
        )
        fmha.prepare_workspace(q, None, None, metadata, forward_args, workspace)
        assert workspace.numel() >= 32 * batch * query_width + 96

    assert workspace_size.call_count == 3
    assert all(call.kwargs["validate"] is False for call in workspace_size.call_args_list)
    assert all(call.kwargs["cp_world"] == 1 for call in workspace_size.call_args_list)
    assert all(call.kwargs["cp_interleave_size"] == 1 for call in workspace_size.call_args_list)
    assert q is not None and forward_args is not None
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    fmha.prepare_workspace(q, None, None, metadata, forward_args, workspace)
    assert workspace_size.call_count == 3

    other_layer = PrimsTSFmha(attn)
    other_layer._multi_processor_count = 1
    other_layer.prepare_workspace(q, None, None, metadata, forward_args, workspace)
    assert workspace_size.call_count == 3

    # A larger table invalidates capacity-bound plans even when existing scratch
    # already fits, so pointer stability does not conceal a changed plan bound.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    previous_pointer = workspace.data_ptr()
    fmha._mla_decode_wrappers[(2, 1)] = Mock()
    fmha._mla_decode_plan_profiles.add(object())
    metadata.kv_cache_block_offsets = torch.empty((4, 2, 6), dtype=torch.int32)
    fmha.prepare_workspace(q, None, None, metadata, forward_args, workspace)
    assert workspace_size.call_count == 4
    assert workspace_size.call_args.args[5] == 192
    assert fmha._mla_decode_wrappers == {}
    assert fmha._mla_decode_plan_profiles == set()
    assert workspace.data_ptr() == previous_pointer

    metadata.kv_cache_block_offsets = torch.empty((4, 2, 64), dtype=torch.int32)
    fmha.prepare_workspace(q, None, None, metadata, forward_args, workspace)
    assert workspace_size.call_count == 5
    assert workspace_size.call_args.args[5] == 2048
    assert workspace.numel() == 32 * 2 + 2048


@pytest.mark.cpu_only
def test_mla_workspace_size_cache_preserves_allocation_checks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    workspace_size = Mock(return_value=48)
    monkeypatch.setattr(
        prims_ts_package, "get_prims_ts_batch_mla_decode_workspace_size", workspace_size
    )
    attn = _Attention(head_dim=576, is_mla=True, num_heads=4)
    fmha = PrimsTSFmha(attn)
    fmha._multi_processor_count = 1
    metadata = SimpleNamespace(
        helix_position_offsets=None,
        kv_cache_block_offsets=torch.empty((2, 2, 3), dtype=torch.int32),
        num_contexts=0,
        num_generations=2,
        num_ctx_tokens=0,
        tokens_per_block=32,
    )
    q = torch.empty((12, attn.num_heads * 576), dtype=torch.bfloat16)
    forward_args = AttentionForwardArgs(
        output=torch.empty((12, attn.num_heads * 512), dtype=q.dtype),
        attention_input_type=AttentionInputType.generation_only,
    )
    first_workspace = torch.empty(0, dtype=torch.uint8)
    fmha.prepare_workspace(q, None, None, metadata, forward_args, first_workspace)
    fmha._mla_decode_wrappers[(2, 6)] = Mock()
    context_wrapper = Mock()
    fmha._context_wrappers[2] = context_wrapper

    second_workspace = torch.empty(48, dtype=torch.uint8)
    assert second_workspace.data_ptr() != first_workspace.data_ptr()
    fmha.prepare_workspace(q, None, None, metadata, forward_args, second_workspace)
    workspace_size.assert_called_once()
    assert fmha._mla_decode_wrappers == {}
    assert fmha._context_wrappers[2] is context_wrapper

    too_small = torch.empty(16, dtype=torch.uint8)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="must be sized before CUDA graph capture"):
        fmha.prepare_workspace(q, None, None, metadata, forward_args, too_small)
    workspace_size.assert_called_once()
    assert too_small.numel() == 16

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    fmha.prepare_workspace(q, None, None, metadata, forward_args, too_small)
    workspace_size.assert_called_once()
    assert too_small.numel() == 48


@pytest.mark.cpu_only
@pytest.mark.parametrize("fp8", [False, True], ids=["bf16", "fp8"])
def test_mla_context_workspace_tracks_each_chunk_without_decode_size_cache(
    monkeypatch: pytest.MonkeyPatch, fp8: bool
) -> None:
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    workspace_size = Mock(side_effect=AssertionError("context must not use decode sizing"))
    monkeypatch.setattr(
        prims_ts_package, "get_prims_ts_batch_mla_decode_workspace_size", workspace_size
    )
    attn = _Attention(head_dim=192, is_mla=True, num_heads=4)
    attn.quant_mode = QuantMode.FP8_KV_CACHE if fp8 else QuantMode(0)
    fmha = PrimsTSFmha(attn)
    fmha._multi_processor_count = 1
    metadata = SimpleNamespace(
        kv_cache_block_offsets=torch.empty((2, 2, 8), dtype=torch.int32),
        num_contexts=2,
        num_generations=0,
        num_ctx_tokens=8,
        tokens_per_block=32,
    )
    workspace = torch.empty(0, dtype=torch.uint8)
    for q_tokens, kv_tokens in ((8, 8), (16, 32)):
        metadata.num_ctx_tokens = q_tokens
        q = torch.empty((q_tokens, attn.num_heads * 192), dtype=torch.bfloat16)
        k = torch.empty((kv_tokens, attn.num_heads * 192), dtype=q.dtype)
        forward_args = AttentionForwardArgs(
            output=torch.empty((q_tokens, attn.num_heads * 128), dtype=q.dtype),
            attention_input_type=AttentionInputType.context_only,
        )
        expected_bytes = fmha._mla_context_workspace_layout(q, k, 2)[1]
        fmha.prepare_workspace(q, k, None, metadata, forward_args, workspace)
        assert workspace.numel() == expected_bytes
    workspace_size.assert_not_called()
    assert prims_ts_module._get_cached_workspace_size_functions.cache_info().currsize == 0


@pytest.mark.cpu_only
@pytest.mark.parametrize("fp8", [False, True])
def test_decode_prepare_workspace_reserves_tail_after_compact_preprocessing(
    monkeypatch: pytest.MonkeyPatch,
    fp8: bool,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        prims_ts_module.thop,
        "get_trtllm_gen_generation_workspace_layout",
        lambda *args, **kwargs: {"total_size": 64},
    )
    workspace_size = Mock(return_value=48)
    monkeypatch.setattr(
        prims_ts_package,
        "get_prims_ts_batch_decode_workspace_size",
        workspace_size,
    )
    attn = _Attention()
    attn.quant_mode = QuantMode.FP8_KV_CACHE if fp8 else QuantMode(0)
    fmha = PrimsTSFmha(attn)
    fmha._multi_processor_count = 1
    metadata = SimpleNamespace(
        kv_cache_block_offsets=torch.empty((2, 2, 4), dtype=torch.int32),
        max_num_requests=2,
        num_contexts=0,
        num_generations=2,
        num_ctx_tokens=0,
        tokens_per_block=32,
    )
    forward_args = AttentionForwardArgs(
        output=torch.empty((2, 8 * 128), dtype=torch.bfloat16),
        attention_input_type=AttentionInputType.generation_only,
        attention_window_size=128,
    )
    workspace = torch.empty(0, dtype=torch.uint8)

    fmha.prepare_workspace(
        torch.empty((2, 12 * 128), dtype=torch.bfloat16),
        None,
        None,
        metadata,
        forward_args,
        workspace,
    )

    assert fmha._decode_workspace_offset_bytes == 64
    assert fmha._decode_workspace_required_bytes == 48
    assert workspace.numel() == 112
    decode_workspace = fmha._get_decode_workspace(workspace)
    assert decode_workspace.data_ptr() == workspace.data_ptr() + 64
    assert decode_workspace.numel() == 48

    expected_dtype = torch.float8_e4m3fn if fp8 else torch.bfloat16
    assert workspace_size.call_args.kwargs["q_dtype"] == expected_dtype
    assert workspace_size.call_args.kwargs["kv_dtype"] == expected_dtype
    assert workspace_size.call_args.kwargs["out_dtype"] == torch.bfloat16
    assert workspace_size.call_args.kwargs["validate"] is False

    for layer in (fmha, PrimsTSFmha(attn)):
        layer._multi_processor_count = 1
        layer.prepare_workspace(
            torch.empty((2, 12 * 128), dtype=torch.bfloat16),
            None,
            None,
            metadata,
            forward_args,
            workspace,
        )
    workspace_size.assert_called_once()


@pytest.mark.cpu_only
def test_decode_workspace_tail_is_stable_across_mixed_context_layouts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    context_layout = Mock(
        side_effect=(
            {"total_size": 64},
            {"total_size": 320},
        )
    )
    monkeypatch.setattr(
        prims_ts_module.thop,
        "get_trtllm_gen_context_workspace_layout",
        context_layout,
    )
    monkeypatch.setattr(
        prims_ts_module.thop,
        "get_trtllm_gen_generation_workspace_layout",
        lambda *args, **kwargs: {"total_size": 64},
    )
    monkeypatch.setattr(
        prims_ts_package,
        "get_prims_ts_batch_decode_workspace_size",
        lambda *args, **kwargs: 48,
    )
    attn = _Attention()
    fmha = PrimsTSFmha(attn)
    fmha._multi_processor_count = 1
    metadata = SimpleNamespace(
        kv_cache_block_offsets=torch.empty((4, 2, 4), dtype=torch.int32),
        max_num_requests=4,
        num_contexts=2,
        num_generations=2,
        num_ctx_tokens=4,
        tokens_per_block=32,
    )
    forward_args = AttentionForwardArgs(
        output=torch.empty((6, 8 * 128), dtype=torch.bfloat16),
        attention_input_type=AttentionInputType.mixed,
        attention_window_size=128,
    )
    q = torch.empty((6, 12 * 128), dtype=torch.bfloat16)
    workspace = torch.empty(1024, dtype=torch.uint8)

    fmha.prepare_workspace(q, None, None, metadata, forward_args, workspace)
    first_workspace = fmha._get_decode_workspace(workspace)
    cached_wrapper = Mock()
    fmha._decode_wrappers[2] = cached_wrapper

    fmha.prepare_workspace(q, None, None, metadata, forward_args, workspace)
    second_workspace = fmha._get_decode_workspace(workspace)

    assert context_layout.call_count == 2
    assert fmha._decode_wrappers[2] is cached_wrapper
    assert fmha._decode_workspace_offset_bytes == 960
    assert first_workspace.data_ptr() == second_workspace.data_ptr()
    assert first_workspace.numel() == second_workspace.numel() == 48


@pytest.mark.cpu_only
def test_workspace_cannot_grow_during_capture(monkeypatch: pytest.MonkeyPatch) -> None:
    attn = _Attention()
    fmha = PrimsTSFmha(attn)
    fmha._multi_processor_count = 1
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(
        prims_ts_module.thop,
        "get_trtllm_gen_generation_workspace_layout",
        lambda *args, **kwargs: {"total_size": 32},
    )
    monkeypatch.setattr(
        prims_ts_package,
        "get_prims_ts_batch_decode_workspace_size",
        lambda *args, **kwargs: 32,
    )
    metadata = SimpleNamespace(
        kv_cache_block_offsets=torch.empty((2, 2, 4), dtype=torch.int32),
        max_num_requests=2,
        num_contexts=0,
        num_generations=2,
        num_ctx_tokens=0,
        tokens_per_block=32,
        kv_lens_runtime=torch.tensor([64, 96], dtype=torch.int32),
    )
    forward_args = AttentionForwardArgs(
        output=torch.empty((2, 8 * 128), dtype=torch.bfloat16),
        attention_input_type=AttentionInputType.generation_only,
        attention_window_size=128,
    )

    with pytest.raises(
        RuntimeError,
        match="PrimTS caller workspace must be sized before CUDA graph capture",
    ):
        fmha.prepare_workspace(
            torch.empty((2, 12 * 128), dtype=torch.bfloat16),
            None,
            None,
            metadata,
            forward_args,
            torch.empty(16, dtype=torch.uint8),
        )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "input_type,is_mla,is_fused_qkv,has_kv",
    [
        (input_type, False, is_fused_qkv, has_kv)
        for input_type in AttentionInputType
        for is_fused_qkv, has_kv in [(True, False), (False, True), (False, False)]
    ]
    + [
        (AttentionInputType.context_only, True, False, True),
        (AttentionInputType.context_only, True, False, False),
        (AttentionInputType.generation_only, True, False, False),
    ],
)
def test_phased_forward_routes_query_and_qkv_by_phase(
    monkeypatch: pytest.MonkeyPatch,
    input_type: AttentionInputType,
    is_mla: bool,
    is_fused_qkv: bool,
    has_kv: bool,
) -> None:
    attn = _Attention(is_mla=is_mla)
    fmha = PrimsTSFmha(attn)
    context_calls = []
    generation_calls = []
    run_context = Mock(side_effect=lambda params: context_calls.append(replace(params)))
    run_generation = Mock(side_effect=lambda params: generation_calls.append(replace(params)))
    monkeypatch.setattr(fmha, "prepare_workspace", Mock())
    monkeypatch.setattr(fmha, "run_mla_context" if is_mla else "run_context", run_context)
    monkeypatch.setattr(fmha, "run_mla_generation" if is_mla else "run_generation", run_generation)

    num_tokens = {
        AttentionInputType.mixed: 5,
        AttentionInputType.context_only: 3,
        AttentionInputType.generation_only: 2,
    }[input_type]
    if is_mla:
        q_size = attn.num_heads * (192 if has_kv else 576)
    else:
        q_size = (attn.num_heads + (2 * attn.num_kv_heads if is_fused_qkv else 0)) * attn.head_dim
    q = torch.arange(num_tokens * q_size, dtype=torch.float32).view(num_tokens, q_size)
    num_kv_tokens = num_tokens + 7 if is_mla and has_kv else num_tokens
    k = torch.randn((num_kv_tokens, attn.num_kv_heads * attn.head_dim)) if has_kv else None
    v = torch.randn_like(k) if k is not None else None
    out_head_size = (
        fmha.generation_out_head_size
        if input_type == AttentionInputType.generation_only
        else fmha.context_out_head_size
    )
    output = torch.empty((num_tokens, attn.num_heads * out_head_size))
    metadata = SimpleNamespace(
        kv_cache_block_offsets=torch.empty(1),
        effective_workspace=torch.empty(0, dtype=torch.int8),
        num_contexts=1,
        num_ctx_tokens=3,
        num_generations=2,
        cache_indirection=None,
        beam_width=1,
        tokens_per_block=32,
        kv_lens_cuda_runtime=torch.tensor([3, 65, 97], dtype=torch.int32),
        kv_lens_runtime=torch.tensor([3, 65, 97], dtype=torch.int32),
        prompt_lens_cuda_runtime=torch.tensor([3, 1, 1], dtype=torch.int32),
        prompt_lens_cpu_runtime=torch.tensor([3, 1, 1], dtype=torch.int32),
        is_spec_decoding_enabled=False,
        is_cross=False,
        kv_cache_manager=None,
    )
    forward_args = AttentionForwardArgs(
        output=output,
        attention_input_type=input_type,
        attention_window_size=128,
        is_fused_qkv=is_fused_qkv,
        update_kv_cache=is_mla or is_fused_qkv or has_kv,
    )

    fmha.forward(q, k, v, metadata, forward_args)

    if input_type == AttentionInputType.generation_only:
        run_context.assert_not_called()
    else:
        run_context.assert_called_once()
        context_params = context_calls[0]
        assert context_params.num_tokens == 3
        assert context_params.seq_offset == 0
        assert context_params.token_offset == 0
        assert context_params.batch_size == 1
        assert context_params.num_requests == 1

    if input_type == AttentionInputType.context_only:
        run_generation.assert_not_called()
    else:
        run_generation.assert_called_once()
        generation_params = generation_calls[0]
        assert generation_params.num_tokens == 2
        assert generation_params.seq_offset == 1
        assert generation_params.token_offset == (
            3 if input_type == AttentionInputType.mixed else 0
        )
        assert generation_params.batch_size == 2
        assert generation_params.num_requests == 2

    for params in context_calls + generation_calls:
        token_slice = slice(params.token_offset, params.token_offset + params.num_tokens)
        if is_fused_qkv:
            phase_input = params.qkv_input
            assert params.query_input is None
        else:
            phase_input = params.query_input
            assert params.qkv_input is None
        torch.testing.assert_close(phase_input, q[token_slice])
        assert phase_input.data_ptr() == q[token_slice].data_ptr()
        if has_kv:
            if is_mla:
                assert params.key_input is k
                assert params.value_input is v
            else:
                torch.testing.assert_close(params.key_input, k[token_slice])
                torch.testing.assert_close(params.value_input, v[token_slice])
        else:
            assert params.key_input is None
            assert params.value_input is None
        assert params.output.shape == (params.num_tokens, attn.num_heads, out_head_size)
        assert params.output.data_ptr() == output[token_slice].data_ptr()


@pytest.mark.cpu_only
def test_cache_free_context_plans_contiguous_wrapper_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """The cache-free context path plans one contiguous wrapper per shape and reuses it."""
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    attn = _Attention()
    fmha = PrimsTSFmha(attn)
    wrapper = Mock()
    wrapper_factory = Mock(return_value=wrapper)
    monkeypatch.setattr(prims_context_module, "BatchPrefillTSWrapper", wrapper_factory)
    batch_size, seq_len = 2, 16
    q = torch.empty((batch_size * seq_len, attn.num_heads * attn.head_dim), dtype=torch.bfloat16)
    k = torch.empty((batch_size * seq_len, attn.num_kv_heads * attn.head_dim), dtype=torch.bfloat16)
    v = torch.empty_like(k)
    output = torch.empty(
        (batch_size * seq_len, attn.num_heads * attn.head_dim), dtype=torch.bfloat16
    )
    metadata = SimpleNamespace(
        kv_cache_manager=None,
        num_contexts=batch_size,
        num_generations=0,
        max_seq_len=seq_len,
        prompt_lens_cpu_runtime=torch.full((batch_size,), seq_len, dtype=torch.int32),
    )
    forward_args = AttentionForwardArgs(
        output=output,
        attention_input_type=AttentionInputType.context_only,
        attention_mask=PredefinedAttentionMask.FULL,
    )

    fmha.forward(q, k, v, metadata, forward_args)
    fmha.forward(q, k, v, metadata, forward_args)

    wrapper_factory.assert_called_once_with()
    wrapper.plan.assert_called_once()
    plan_kwargs = wrapper.plan.call_args.kwargs
    assert plan_kwargs["batch_size"] == batch_size
    assert plan_kwargs["max_q_len"] == plan_kwargs["max_kv_len"] == seq_len
    assert (
        plan_kwargs["q_dtype"] == plan_kwargs["k_dtype"] == plan_kwargs["v_dtype"] == torch.bfloat16
    )
    assert plan_kwargs["mask_type"] == "dense"
    assert wrapper.run.call_count == 2
    run_args, run_kwargs = wrapper.run.call_args
    assert tuple(run_args[0].shape) == (batch_size, seq_len, attn.num_heads, attn.head_dim)
    assert tuple(run_args[2].shape) == (batch_size, seq_len, attn.num_kv_heads, attn.head_dim)
    assert run_args[0].data_ptr() == q.data_ptr()
    assert run_args[2].data_ptr() == v.data_ptr()
    assert run_kwargs["out"].data_ptr() == output.data_ptr()
    assert run_kwargs["softmax_scale"] == fmha._get_bmm1_scale(attn)
    assert run_kwargs["output_scale"] == 1.0


@pytest.mark.cpu_only
@pytest.mark.parametrize("seq_len_kv", [256, 257, 512, 513])
def test_prims_ts_decode_task_manager_builds_schedule_without_gpu(seq_len_kv: int) -> None:
    pytest.importorskip("cutlass.experimental.task_scheduling")
    from cutlass.experimental.task_scheduling.task_manager import TaskManager

    from tensorrt_llm._torch.attention.backends.prims_ts.variants.decode.kernel.kernel import (
        build_decode_task_manager,
    )
    from tensorrt_llm._torch.attention.backends.prims_ts.variants.decode.kernel.selection import (
        make_decode_config,
    )

    cfg = make_decode_config(headdim=128)

    task_manager = build_decode_task_manager(
        cfg,
        seq_len_kv=seq_len_kv,
        batch_size=1,
        num_heads_kv=1,
        verbose=False,
        exhaustive_deadlock_race_check=False,
    )

    assert isinstance(task_manager, TaskManager)
    tile = int(cfg.tile_size_kv)
    assert tile > 0
    expected_kv_tiles = -(-seq_len_kv // tile)
    assert cfg.total_kv_tiles == expected_kv_tiles
