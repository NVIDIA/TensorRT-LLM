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

import inspect
from types import SimpleNamespace

import pytest
import torch
from fmha_test_utils import FakeAttention

from tensorrt_llm._torch.attention.backends.fmha import flashinfer_trtllm_gen
from tensorrt_llm._torch.attention.backends.fmha.flashinfer_trtllm_gen import (
    FlashInferTrtllmGenFmha,
    _get_workspace_size,
)
from tensorrt_llm._torch.attention.backends.fmha.interface import FmhaPhase
from tensorrt_llm._torch.attention.backends.interface import (
    AttentionForwardArgs,
    AttentionInputType,
    CustomAttentionMask,
    PredefinedAttentionMask,
)
from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.cache_manager import (
    MiniMaxM3KVCacheManagerV2,
)
from tensorrt_llm.bindings import DataType
from tensorrt_llm.quantization.mode import QuantMode

pytestmark = pytest.mark.cpu_only

_FLASHINFER_TRTLLM_GEN_MODULE = "tensorrt_llm._torch.attention.backends.fmha.flashinfer_trtllm_gen"


def test_flashinfer_fp8_mode_remains_implementation_local() -> None:
    attn = FakeAttention()
    attn.quant_mode = int(QuantMode.from_description(use_fp8_kv_cache=True))
    fmha = FlashInferTrtllmGenFmha(attn)
    output = torch.empty(1, dtype=torch.bfloat16)

    assert fmha._use_fp8_context_fmha(output, AttentionInputType.context_only)
    assert fmha._use_fp8_context_fmha(output, AttentionInputType.mixed)
    assert not fmha._use_fp8_context_fmha(output, AttentionInputType.generation_only)


def test_fp8_context_fmha_follows_a_later_quant_mode_change() -> None:
    """The KV-cache flags follow the layer's current quant_mode, not the one at construction."""
    attn = FakeAttention()
    attn.quant_mode = int(QuantMode.from_description(use_fp8_kv_cache=True))
    fmha = FlashInferTrtllmGenFmha(attn)
    output = torch.empty(1, dtype=torch.bfloat16)
    assert fmha._use_fp8_context_fmha(output, AttentionInputType.mixed)

    attn.quant_mode = 0
    assert not fmha._use_fp8_context_fmha(output, AttentionInputType.mixed)
    assert fmha._use_fp8_context_fmha(
        torch.empty(1, dtype=torch.float8_e4m3fn), AttentionInputType.mixed
    )

    attn.quant_mode = QuantMode.NVFP4_KV_CACHE
    assert fmha._use_fp8_context_fmha(output, AttentionInputType.generation_only)

    # A QuantMode value and its int give the same flags.
    attn.quant_mode = QuantMode.from_description(use_fp8_kv_cache=True)
    assert fmha._use_fp8_context_fmha(output, AttentionInputType.mixed)
    assert not fmha._use_fp8_context_fmha(output, AttentionInputType.generation_only)


@pytest.mark.parametrize("input_type", list(AttentionInputType))
@pytest.mark.parametrize("fp8_kv", [False, True])
def test_prepare_workspace_sizes_the_workspace_for_the_call(
    monkeypatch: pytest.MonkeyPatch, input_type: AttentionInputType, fp8_kv: bool
) -> None:
    """prepare_workspace passes each sizing input in its parameter's position."""
    attn = FakeAttention()
    attn.num_heads, attn.num_kv_heads, attn.head_dim, attn.rope_dim = 8, 2, 64, 32
    attn.quant_mode = int(QuantMode.from_description(use_fp8_kv_cache=fp8_kv))
    fmha = FlashInferTrtllmGenFmha(attn)
    fmha._multi_processor_count = 4
    sizes = []

    def get_workspace_size(*args) -> int:
        sizes.append(inspect.signature(_get_workspace_size.__wrapped__).bind(*args).arguments)
        return 4096

    monkeypatch.setattr(flashinfer_trtllm_gen, "_get_workspace_size", get_workspace_size)
    num_tokens, num_ctx_tokens = 300, 290
    metadata = SimpleNamespace(
        max_num_sequences=12,
        max_num_requests=6,
        max_context_length=256,
        num_ctx_tokens=num_ctx_tokens,
        is_cuda_graph=False,
    )
    q = torch.empty((num_tokens, 4), dtype=torch.bfloat16)
    workspace = torch.empty(0, dtype=torch.uint8)
    forward_args = AttentionForwardArgs(
        attention_input_type=input_type, output=torch.empty((num_tokens, 4), dtype=torch.bfloat16)
    )
    fmha.prepare_workspace(q, None, None, metadata, forward_args, workspace)

    is_gen_only = input_type == AttentionInputType.generation_only
    num_gen_tokens = num_tokens if is_gen_only else num_tokens - num_ctx_tokens
    assert sizes == [
        {
            "dtype": torch.bfloat16,
            "num_tokens": 300,
            "num_gen_tokens": max(num_gen_tokens, 12),
            "num_heads": 8,
            "num_kv_heads": 2,
            "head_size": 64,
            "max_num_requests": 12,
            "rotary_embedding_dim": 32,
            "fp8_context_fmha": fp8_kv and not is_gen_only,
        }
    ]
    assert workspace.numel() == 4096


@pytest.mark.parametrize(
    "num_contexts,num_generations,dtype,expect_fallback",
    [
        (1, 0, torch.bfloat16, True),
        (4, 0, torch.bfloat16, True),
        (5, 0, torch.bfloat16, False),
        (1, 1, torch.bfloat16, False),
        (2, 9, torch.bfloat16, False),
        (2, 19, torch.bfloat16, False),
        (2, 38, torch.bfloat16, False),
        (4, 1, torch.bfloat16, False),
        (0, 1, torch.bfloat16, False),
        (1, 0, torch.float16, False),
    ],
)
@pytest.mark.parametrize("page_size,paged_context", [(32, False), (128, True)])
def test_small_context_fallback_preserves_mixed_batch_generation(
    monkeypatch: pytest.MonkeyPatch,
    num_contexts: int,
    num_generations: int,
    dtype: torch.dtype,
    expect_fallback: bool,
    page_size: int,
    paged_context: bool,
) -> None:
    monkeypatch.setattr(f"{_FLASHINFER_TRTLLM_GEN_MODULE}.get_sm_version", lambda: 100)
    attn = FakeAttention()
    attn.head_dim = 256
    attn.sparse_params = None
    attn.position_embedding_type = 0
    fmha = FlashInferTrtllmGenFmha(attn)
    manager = object.__new__(MiniMaxM3KVCacheManagerV2)
    manager.dtype = None
    manager._use_per_layer_page_tables = False
    manager.trtllm_gen_extra_tokens_per_block = frozenset({128})
    manager.impl = SimpleNamespace(get_page_index_upper_bound=lambda *args: 32)
    metadata = SimpleNamespace(
        num_contexts=num_contexts,
        num_generations=num_generations,
        helix_position_offsets=None,
        num_sparse_topk=0,
        use_spec_decoding=False,
        kv_cache_block_offsets=object(),
        kv_cache_manager=manager,
        tokens_per_block=page_size,
        use_paged_context_fmha=paged_context,
        is_cross=False,
        beam_width=1,
    )
    if num_contexts == 0:
        input_type = AttentionInputType.generation_only
        phases = (None, FmhaPhase.GENERATION)
    elif num_generations == 0:
        input_type = AttentionInputType.context_only
        phases = (None, FmhaPhase.CONTEXT)
    else:
        input_type = AttentionInputType.mixed
        phases = (None, FmhaPhase.CONTEXT, FmhaPhase.GENERATION)
    num_tokens = num_contexts + num_generations
    q = torch.empty((num_tokens, 3 * attn.head_dim), dtype=dtype)
    forward_args = AttentionForwardArgs(
        output=torch.empty((num_tokens, attn.head_dim), dtype=dtype),
        attention_input_type=input_type,
        is_fused_qkv=True,
    )

    expect_fallback = expect_fallback and not (paged_context and page_size == 128)
    for phase in phases:
        supported, reason = fmha._is_supported_with_reason(
            q, None, None, attn, metadata, forward_args, phase=phase
        )
        assert supported is not expect_fallback, reason
        if expect_fallback:
            assert "small-batch BF16 context attention" in reason


@pytest.mark.parametrize("kv_cache_dtype", [DataType.FP8, DataType.NVFP4])
@pytest.mark.parametrize(
    "attention_mask", [PredefinedAttentionMask.CAUSAL, CustomAttentionMask.CUSTOM]
)
@pytest.mark.parametrize(
    "dtype,sm_version",
    [(torch.bfloat16, 100), (torch.float16, 103)],
    ids=["small_bf16_batch", "sm103_fp16"],
)
def test_flashinfer_quantized_kv_context_avoids_fp16_bf16_fallback(
    monkeypatch: pytest.MonkeyPatch,
    kv_cache_dtype: DataType,
    dtype: torch.dtype,
    sm_version: int,
    attention_mask: PredefinedAttentionMask | CustomAttentionMask,
) -> None:
    monkeypatch.setattr(
        "tensorrt_llm._torch.attention.backends.fmha.flashinfer_trtllm_gen.get_sm_version",
        lambda: sm_version,
    )
    fmha = object.__new__(FlashInferTrtllmGenFmha)
    fmha.kv_factor = 2
    monkeypatch.setattr(fmha, "_get_total_num_blocks", lambda _: 0)
    attn = SimpleNamespace(
        is_mla_enable=False,
        sparse_params=None,
        position_embedding_type=0,
        head_dim=256,
        num_heads=32,
        num_kv_heads=2,
    )
    q_hidden_size = attn.num_heads * attn.head_dim
    qkv_hidden_size = q_hidden_size + 2 * attn.num_kv_heads * attn.head_dim
    q = torch.empty((1, qkv_hidden_size), dtype=dtype)
    metadata = SimpleNamespace(
        num_contexts=1,
        helix_position_offsets=None,
        num_sparse_topk=0,
        use_spec_decoding=False,
        is_spec_dec_tree=False,
        kv_cache_block_offsets=object(),
        kv_cache_manager=SimpleNamespace(dtype=kv_cache_dtype),
        is_cross=False,
        is_spec_decoding_enabled=False,
        tokens_per_block=64,
        beam_width=1,
    )
    forward_args = AttentionForwardArgs(
        output=torch.empty((1, q_hidden_size), dtype=dtype),
        attention_input_type=AttentionInputType.context_only,
        is_fused_qkv=True,
        update_kv_cache=True,
        attention_mask=attention_mask,
    )

    for phase in (None, FmhaPhase.CONTEXT):
        supported, reason = fmha._is_supported_with_reason(
            q,
            None,
            None,
            attn,
            metadata,
            forward_args,
            phase=phase,
        )

        if attention_mask == CustomAttentionMask.CUSTOM:
            assert not supported
            assert "custom mask" in reason
        else:
            assert supported, reason
            assert reason == ""


@pytest.mark.parametrize(
    "sm_version,expected",
    [(90, False), (100, True), (103, True), (107, True), (120, False)],
)
def test_flashinfer_availability_by_sm(
    monkeypatch: pytest.MonkeyPatch,
    sm_version: int,
    expected: bool,
) -> None:
    monkeypatch.setattr(f"{_FLASHINFER_TRTLLM_GEN_MODULE}.IS_FLASHINFER_AVAILABLE", True)
    monkeypatch.setattr(
        FlashInferTrtllmGenFmha, "_missing_fused_nanobind_ops", staticmethod(lambda: [])
    )
    monkeypatch.setattr(f"{_FLASHINFER_TRTLLM_GEN_MODULE}.get_sm_version", lambda: sm_version)
    attn = FakeAttention()
    attn.sparse_params = None

    assert FlashInferTrtllmGenFmha._is_available(attn) is expected


@pytest.mark.parametrize(
    "input_type",
    [AttentionInputType.context_only, AttentionInputType.generation_only],
    ids=["context", "generation"],
)
@pytest.mark.parametrize(
    "sm_version,tokens_per_block,extra_tokens_per_block,expected",
    [
        (107, 128, frozenset({128}), True),
        (107, 32, frozenset({128}), False),
        (107, 32, frozenset(), False),
        (103, 32, frozenset(), True),
        (103, 128, frozenset({128}), True),
    ],
    ids=[
        "sm107_extra_page_size",
        "sm107_default_page_size_with_extra",
        "sm107_default_page_size",
        "sm103_default_page_size",
        "sm103_extra_page_size",
    ],
)
def test_sm107_serves_only_extra_page_sizes(
    monkeypatch: pytest.MonkeyPatch,
    input_type: AttentionInputType,
    sm_version: int,
    tokens_per_block: int,
    extra_tokens_per_block: frozenset,
    expected: bool,
) -> None:
    """FP8-KV GQA 16:1 head-128 paged attention, the MiniMax-M3 Eagle3 draft layer shape."""
    monkeypatch.setattr(f"{_FLASHINFER_TRTLLM_GEN_MODULE}.get_sm_version", lambda: sm_version)
    fmha = object.__new__(FlashInferTrtllmGenFmha)
    fmha.kv_factor = 2
    monkeypatch.setattr(fmha, "_get_total_num_blocks", lambda _: 0)
    attn = SimpleNamespace(
        is_mla_enable=False,
        sparse_params=None,
        position_embedding_type=0,
        head_dim=128,
        num_heads=16,
        num_kv_heads=1,
    )
    is_context = input_type == AttentionInputType.context_only
    num_tokens = 4
    q_hidden_size = attn.num_heads * attn.head_dim
    qkv_hidden_size = q_hidden_size + 2 * attn.num_kv_heads * attn.head_dim
    q = torch.empty((num_tokens, qkv_hidden_size), dtype=torch.bfloat16)
    metadata = SimpleNamespace(
        num_contexts=1 if is_context else 0,
        num_generations=0 if is_context else 1,
        helix_position_offsets=None,
        num_sparse_topk=0,
        use_spec_decoding=False,
        is_spec_dec_tree=False,
        kv_cache_block_offsets=object(),
        kv_cache_manager=SimpleNamespace(
            dtype=DataType.FP8,
            trtllm_gen_extra_tokens_per_block=extra_tokens_per_block,
        ),
        is_cross=False,
        is_spec_decoding_enabled=False,
        tokens_per_block=tokens_per_block,
        beam_width=1,
    )
    forward_args = AttentionForwardArgs(
        output=torch.empty((num_tokens, q_hidden_size), dtype=torch.bfloat16),
        attention_input_type=input_type,
        is_fused_qkv=True,
        update_kv_cache=True,
    )

    phase = FmhaPhase.CONTEXT if is_context else FmhaPhase.GENERATION
    for requested_phase in (None, phase):
        supported, reason = fmha._is_supported_with_reason(
            q, None, None, attn, metadata, forward_args, phase=requested_phase
        )
        assert supported is expected, reason
        if not expected:
            assert "SM107" in reason
