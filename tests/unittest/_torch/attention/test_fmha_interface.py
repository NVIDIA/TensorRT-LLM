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
from types import MethodType, SimpleNamespace
from typing import Callable, Optional, cast
from unittest.mock import Mock, patch

import pytest
import torch
from fmha_test_utils import FakeAttention, native_batch, native_forward_args

from tensorrt_llm._torch.attention.backends import trtllm as trtllm_backend
from tensorrt_llm._torch.attention.backends.fmha import phased
from tensorrt_llm._torch.attention.backends.fmha.fallback import NATIVE_FMHA_LIBS, FallbackFmha
from tensorrt_llm._torch.attention.backends.fmha.flashinfer_trtllm_gen import (
    FlashInferTrtllmGenFmha,
)
from tensorrt_llm._torch.attention.backends.fmha.fmha_v2 import FmhaV2Fmha
from tensorrt_llm._torch.attention.backends.fmha.interface import Fmha, FmhaPhase
from tensorrt_llm._torch.attention.backends.fmha.phased import FmhaParams, PhasedFmha
from tensorrt_llm._torch.attention.backends.fmha.registry import FMHA_LIBS
from tensorrt_llm._torch.attention.backends.fmha.trtllm_gen import TrtllmGenFmha
from tensorrt_llm._torch.attention.backends.interface import (
    AttentionForwardArgs,
    AttentionInputType,
    CustomAttentionMask,
)
from tensorrt_llm._torch.attention.backends.sparse.params import (
    BlockSparseForwardInputs,
    SparseRuntimeParams,
)
from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttention, TrtllmAttentionMetadata
from tensorrt_llm._utils import is_sm_100f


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
        assert FallbackFmha(attn).is_supported(qkv, None, None, metadata, forward_args) is expected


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
            supported = FallbackFmha(attn).is_supported(q, k, v, metadata, forward_args)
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


@_NEEDS_GPU
@pytest.mark.parametrize("fmha_cls", NATIVE_FMHA_LIBS, ids=lambda cls: cls.__name__)
def test_native_libraries_decline_sage_v_smoothing(fmha_cls) -> None:
    with native_batch(torch.bfloat16, num_contexts=1, num_generations=1) as (attn, metadata, qkv):
        forward_args = native_forward_args(attn, metadata, qkv, sage_attn_smooth_v=True)
        assert not fmha_cls(attn).is_supported(qkv, None, None, metadata, forward_args)


@_NEEDS_GPU
def test_fallback_rejects_raw_fp8_input() -> None:
    with native_batch(torch.bfloat16, num_contexts=1, num_generations=1) as (attn, metadata, qkv):
        forward_args = native_forward_args(attn, metadata, qkv)
        q = qkv.to(torch.float8_e4m3fn)
        assert not FallbackFmha(attn).is_supported(q, None, None, metadata, forward_args)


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
    attn.sparse_params = None
    attn.is_mla_enable = True
    attn.num_heads = 2
    attn.kv_lora_rank = 8
    attn.qk_nope_head_dim = 4
    attn.qk_rope_head_dim = 2
    attn.print_skip_softmax_stat = False
    attn.cache_context_plan = False
    attn.kv_scale_orig_quant = None
    attn.kv_scale_quant_orig = None
    attn.get_local_layer_idx.return_value = 0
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
    q_head_dim = (attn.qk_nope_head_dim if has_kv else attn.kv_lora_rank) + attn.qk_rope_head_dim
    q = torch.empty((1, attn.num_heads * q_head_dim))
    k = torch.empty_like(q) if has_kv else None
    v = torch.empty_like(q) if has_kv else None
    forward_args = AttentionForwardArgs(
        output=torch.empty_like(q),
        attention_input_type=input_type,
        is_fused_qkv=initial_fused_qkv,
    )

    output = TrtllmAttention.forward(attn, q, k, v, metadata, forward_args)

    metadata.presented_token_major.assert_called_once_with(None)
    attn._fmha_manager.select.assert_called_once_with(attn, q, k, v, metadata, forward_args)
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
    attn = cast(TrtllmAttention, FakeAttention())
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
    attn = cast(TrtllmAttention, FakeAttention())
    fmha = _MinimalFmha(attn)
    q, k, v = (torch.empty((2, 4)) for _ in range(3))
    metadata = Mock(spec=TrtllmAttentionMetadata)
    forward_args = AttentionForwardArgs()

    with patch.object(fmha, "_is_supported", return_value=supported) as hook:
        assert fmha.is_supported(q, k, v, metadata, forward_args, phase=phase) is supported
        hook.assert_called_once_with(q, k, v, metadata, forward_args, phase=phase)


@pytest.mark.cpu_only
def test_default_hooks_accept_requests() -> None:
    attn = cast(TrtllmAttention, FakeAttention())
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
        def _is_available(cls, attn: TrtllmAttention) -> bool:
            return super()._is_available(attn)

    attn = cast(TrtllmAttention, FakeAttention())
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

    attn = cast(TrtllmAttention, FakeAttention())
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
    attn = cast(TrtllmAttention, FakeAttention())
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
    assert trtllm_gen.TrtllmGenFmha.is_available(cast(TrtllmAttention, attn))
    assert not fmha_v2.FmhaV2Fmha.is_available(cast(TrtllmAttention, attn))
    assert not xqa.XqaFmha.is_available(cast(TrtllmAttention, attn))
    assert not flash_mla.FlashMlaFmha.is_available(cast(TrtllmAttention, attn))

    attn.head_dim = 72
    assert fmha_v2.FmhaV2Fmha.is_available(cast(TrtllmAttention, attn))

    monkeypatch.setattr(trtllm_gen, "is_sm_100f", lambda: False)
    monkeypatch.setattr(fmha_v2, "is_sm_100f", lambda: False)
    monkeypatch.setattr(xqa, "is_sm_100f", lambda: False)
    monkeypatch.setattr(flash_mla, "get_sm_version", lambda: 90)
    assert not trtllm_gen.TrtllmGenFmha.is_available(cast(TrtllmAttention, attn))
    assert fmha_v2.FmhaV2Fmha.is_available(cast(TrtllmAttention, attn))
    assert xqa.XqaFmha.is_available(cast(TrtllmAttention, attn))


# KV-pool bound that _RecordingContextFmha reports (the same for every layer by default).
_TOTAL_NUM_BLOCKS = 7


def _same_bound(layer_idx: int) -> int:
    return _TOTAL_NUM_BLOCKS


class _RecordingContextFmha(PhasedFmha):
    """Records the host calls of a library instead of running kernels.

    It records the context-phase calls of TrtllmAttention's context plan and the regular path's
    forward(), and reports the KV-pool bound ``bound(layer_idx)`` whenever it is read.
    """

    def __init__(
        self,
        attn: TrtllmAttention,
        events: list[tuple],
        bound: Callable[[int], int] = _same_bound,
    ) -> None:
        super().__init__(attn)
        self.events = events
        self.bound = bound

    def prepare_workspace(
        self,
        q: torch.Tensor,
        k: Optional[torch.Tensor],
        v: Optional[torch.Tensor],
        metadata: TrtllmAttentionMetadata,
        forward_args: AttentionForwardArgs,
        workspace: torch.Tensor,
    ) -> None:
        self.events.append(("prepare", self.attn.layer_idx))

    def _get_total_num_blocks(self, meta: TrtllmAttentionMetadata) -> int:
        self.events.append(("total_num_blocks", self.attn.layer_idx))
        return self.bound(self.attn.layer_idx)

    def context_params(
        self,
        q: torch.Tensor,
        k: Optional[torch.Tensor],
        v: Optional[torch.Tensor],
        metadata: TrtllmAttentionMetadata,
        forward_args: AttentionForwardArgs,
        workspace: torch.Tensor,
        total_num_blocks: int,
        max_q_len: int,
        max_kv_len: int,
        num_gen_tokens: int = 0,
    ) -> FmhaParams:
        # The recorded subset of the FmhaParams fields that run_context reads.
        return cast(
            FmhaParams,
            SimpleNamespace(
                layer_idx=self.attn.layer_idx,
                output=forward_args.output,
                total_num_blocks=total_num_blocks,
                max_q_len=max_q_len,
                max_kv_len=max_kv_len,
            ),
        )

    def run_context(self, params: FmhaParams) -> None:
        self.events.append(("run_context", params))

    def forward(
        self,
        q: torch.Tensor,
        k: Optional[torch.Tensor],
        v: Optional[torch.Tensor],
        metadata: TrtllmAttentionMetadata,
        forward_args: AttentionForwardArgs,
    ) -> None:
        self.events.append(("forward", self.attn.layer_idx, forward_args.output))


class _RecordingTrtllmGenFmha(_RecordingContextFmha, TrtllmGenFmha):
    pass


class _RecordingFlashInferTrtllmGenFmha(_RecordingContextFmha, FlashInferTrtllmGenFmha):
    pass


class _RecordingFmhaV2Fmha(_RecordingContextFmha, FmhaV2Fmha):
    """A library the context plan does not serve."""


def _context_plan_layer(
    fmha_cls: type[_RecordingContextFmha],
    events: list[tuple],
    layer_idx: int = 0,
    bound: Callable[[int], int] = _same_bound,
) -> tuple[TrtllmAttention, _RecordingContextFmha]:
    """A TrtllmAttention layer that caches context plans, whose FMHA manager selects one fmha_cls instance."""
    attn = Mock(spec=TrtllmAttention)
    attn.layer_idx = layer_idx
    attn.local_layer_idx = None
    attn.get_local_layer_idx.return_value = layer_idx
    attn.num_heads = 2
    attn.num_kv_heads = 1
    attn.head_dim = 4
    attn.is_mla_enable = False
    attn.sparse_params = None
    attn.print_skip_softmax_stat = False
    attn.cache_context_plan = True
    attn.kv_scale_orig_quant = None
    attn.kv_scale_quant_orig = None
    attn._context_plan_layer_key = (fmha_cls, attn.num_heads, attn.num_kv_heads, attn.head_dim)
    attn._context_plan_fmha = None
    attn._context_plan_fmha_owner = None
    attn._context_plan_counter_rows = 0
    attn._ensure_rope_table_size = Mock()
    attn._quantize_sage_inputs.return_value = None
    attn.out_head_size.return_value = attn.head_dim
    for name in (
        "_run_context_plan",
        "_is_plain_context_call",
        "_context_plan_sig",
        "_context_plan_matches",
        "_build_context_plan",
        "_context_plan_fmha_for",
    ):
        setattr(attn, name, MethodType(getattr(TrtllmAttention, name), attn))
    attn.create_output = Mock(wraps=MethodType(TrtllmAttention.create_output, attn))
    fmha = fmha_cls(attn, events, bound)
    attn._fmha_manager = Mock()
    attn._fmha_manager.fmha_libs = [fmha]
    attn._fmha_manager.select.return_value = fmha
    return cast(TrtllmAttention, attn), fmha


def _context_only_metadata(
    prompt_lens: tuple[int, ...] = (3, 5), kv_lens: tuple[int, ...] = (3, 6)
) -> TrtllmAttentionMetadata:
    """Metadata of a context-only step over a KV cache (a cached prefix of kv - prompt tokens per request)."""
    metadata = Mock(spec=TrtllmAttentionMetadata)
    prompt = torch.tensor(prompt_lens, dtype=torch.int32)
    kv = torch.tensor(kv_lens, dtype=torch.int32)
    metadata.num_contexts = len(prompt_lens)
    metadata.num_generations = 0
    metadata.num_ctx_tokens = sum(prompt_lens)
    metadata.is_cross = False
    metadata.prompt_lens_cpu_runtime = prompt
    metadata.prompt_lens_cuda_runtime = prompt.clone()
    metadata.kv_lens_runtime = kv
    metadata.kv_lens_cuda_runtime = kv.clone()
    metadata.host_request_types_runtime = torch.zeros_like(prompt)
    metadata.kv_cache_block_offsets = torch.zeros(1, dtype=torch.int32)
    metadata.host_kv_cache_pool_pointers = torch.zeros(1, dtype=torch.int64)
    metadata.effective_workspace = torch.empty(0, dtype=torch.int8)
    metadata.kv_cache_manager = Mock(max_attention_window_vec=[64, 64, 64])
    metadata.cu_q_seqlens = None
    metadata.cu_kv_seqlens = None
    metadata.beam_width = 1
    metadata.max_context_q_len_override = None
    metadata.spec_decoding_bl_tree_mask = None
    metadata.spec_bl_tree_first_sparse_mask_offset_kv = None
    metadata.helix_position_offsets = None
    metadata.enable_flash_mla = False
    metadata.max_num_sequences = 4
    metadata.max_num_requests = 4
    metadata.locality_domain_enabled = False
    metadata.is_cuda_graph = False
    metadata.workspace_reclaimable = True
    metadata.max_seq_len = 64
    metadata.zero_fill_attention_output = False
    metadata.use_paged_context_fmha = False
    metadata.context_plan = None
    metadata.presented_token_major.return_value = nullcontext()
    return metadata


def _fused_qkv(metadata: TrtllmAttentionMetadata) -> torch.Tensor:
    # Rows of a (num_heads=2, num_kv_heads=1, head_dim=4) _context_plan_layer.
    return torch.randn(metadata.num_ctx_tokens, (2 + 2 * 1) * 4)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "fmha_cls",
    [_RecordingTrtllmGenFmha, _RecordingFlashInferTrtllmGenFmha],
    ids=["trtllm_gen", "flashinfer_trtllm_gen"],
)
def test_context_plan_serves_every_layer_of_a_context_only_step(
    fmha_cls: type[_RecordingContextFmha],
) -> None:
    """One selection per step; every layer, called without an output, allocates one and runs the context kernel.

    Only a library that needs the KV-pool bound reads it.
    """
    events: list[tuple] = []
    layers = [_context_plan_layer(fmha_cls, events, layer_idx) for layer_idx in range(3)]
    metadata = _context_only_metadata()
    q = _fused_qkv(metadata)

    outputs = []
    for attn, _ in layers:
        forward_args = AttentionForwardArgs(attention_input_type=AttentionInputType.context_only)
        output = TrtllmAttention.forward(attn, q, None, None, metadata, forward_args)
        assert output is forward_args.output
        assert output.shape == (metadata.num_ctx_tokens, attn.num_heads * attn.head_dim)
        assert output.dtype == q.dtype
        attn.create_output.assert_called_once()
        assert attn.create_output.call_args.kwargs["is_quantize_output"] is False
        assert attn.create_output.call_args.kwargs["is_gen_only"] is False
        outputs.append(output)

    assert [attn._fmha_manager.select.call_count for attn, _ in layers] == [1, 0, 0]
    assert metadata.context_plan.fmha_cls is fmha_cls
    # Each layer prepares its own library instance once.
    assert [e for e in events if e[0] == "prepare"] == [("prepare", i) for i in range(3)]
    assert not [e for e in events if e[0] == "forward"]
    runs = [e[1] for e in events if e[0] == "run_context"]
    assert [params.layer_idx for params in runs] == [0, 1, 2]
    assert all(params.output is output for params, output in zip(runs, outputs))
    assert {(params.max_q_len, params.max_kv_len) for params in runs} == {(5, 6)}
    block_reads = [e[1] for e in events if e[0] == "total_num_blocks"]
    if fmha_cls.NEEDS_BLOCK_EXTENT:
        assert {params.total_num_blocks for params in runs} == {_TOTAL_NUM_BLOCKS}
        # Plan build, then the per-layer check of the KV-pool bound.
        assert block_reads == [0, 0, 1, 2]
    else:
        assert {params.total_num_blocks for params in runs} == {0}
        assert block_reads == []


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "case",
    [
        "mixed_batch",
        "quantized_output",
        "no_kv_cache",
        "no_block_offsets",
        "beam_search",
        "context_q_len_override",
        "spec_dec_tree_mask",
        "spec_dec_sparse_mask_offsets",
        "helix",
        "flash_mla",
    ],
)
def test_context_plan_does_not_allocate_for_calls_it_cannot_serve(case: str) -> None:
    events: list[tuple] = []
    attn, _ = _context_plan_layer(_RecordingTrtllmGenFmha, events)
    metadata = _context_only_metadata()
    forward_args = AttentionForwardArgs()
    if case == "mixed_batch":
        metadata.num_generations = 1
    elif case == "quantized_output":
        forward_args.out_scale = torch.ones(1)
    elif case == "no_kv_cache":
        metadata.kv_cache_manager = None
    elif case == "no_block_offsets":
        metadata.kv_cache_block_offsets = None
    elif case == "beam_search":
        metadata.beam_width = 2
    elif case == "context_q_len_override":
        metadata.max_context_q_len_override = 4
    elif case == "spec_dec_tree_mask":
        metadata.spec_decoding_bl_tree_mask = torch.zeros(1, dtype=torch.int32)
    elif case == "spec_dec_sparse_mask_offsets":
        metadata.spec_bl_tree_first_sparse_mask_offset_kv = torch.zeros(1, dtype=torch.int32)
    elif case == "helix":
        metadata.helix_position_offsets = torch.zeros(1, dtype=torch.int32)
    else:
        metadata.enable_flash_mla = True

    assert not attn._run_context_plan(_fused_qkv(metadata), None, None, metadata, forward_args)

    assert forward_args.output is None
    attn.create_output.assert_not_called()
    attn._fmha_manager.select.assert_not_called()
    assert metadata.context_plan is None
    assert events == []


@pytest.mark.cpu_only
@pytest.mark.parametrize("case", ["locality_domains", "uncovered_library"])
def test_declined_context_plan_hands_its_output_to_the_regular_path(
    monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """A call the plan declines after allocating its output runs on the regular path with that output.

    The locality-domain check sees the allocated output (it does not split a call without one).
    """
    events: list[tuple] = []
    fmha_cls = _RecordingFmhaV2Fmha if case == "uncovered_library" else _RecordingTrtllmGenFmha
    attn, _ = _context_plan_layer(fmha_cls, events)
    attn._attention_partitions = lambda q, k, v, metadata, forward_args: iter(
        [(q, k, v, forward_args)]
    )
    monkeypatch.setattr(
        trtllm_backend, "prepare_sparse_runtime_params", lambda *args: SparseRuntimeParams()
    )
    split_outputs = []
    if case == "locality_domains":

        def split(attn, metadata, forward_args) -> bool:
            split_outputs.append(forward_args.output)
            return forward_args.output is not None

        monkeypatch.setattr(trtllm_backend, "_locality_domain_attention_enabled", split)
    metadata = _context_only_metadata()
    forward_args = AttentionForwardArgs(attention_input_type=AttentionInputType.context_only)

    output = TrtllmAttention.forward(attn, _fused_qkv(metadata), None, None, metadata, forward_args)

    attn.create_output.assert_called_once()
    assert output is forward_args.output
    assert events == [("forward", 0, output)]
    if case == "locality_domains":
        assert split_outputs and split_outputs[0] is output
        assert metadata.context_plan is None
        attn._fmha_manager.select.assert_called_once()
    else:
        assert metadata.context_plan.fmha_cls is None
        assert attn._fmha_manager.select.call_count == 2


@pytest.mark.cpu_only
def test_context_plan_is_rebuilt_when_the_step_state_changes() -> None:
    events: list[tuple] = []
    attn, _ = _context_plan_layer(_RecordingTrtllmGenFmha, events)
    metadata = _context_only_metadata()
    q = _fused_qkv(metadata)

    def run() -> trtllm_backend._ContextPlan:
        forward_args = AttentionForwardArgs(attention_input_type=AttentionInputType.context_only)
        assert attn._run_context_plan(q, None, None, metadata, forward_args)
        return metadata.context_plan

    first = run()
    assert run() is first
    assert attn._fmha_manager.select.call_count == 1

    # TrtllmAttentionMetadata drops the plan when the lengths or the batch can change.
    metadata.context_plan = None
    second = run()
    assert second is not first
    assert attn._fmha_manager.select.call_count == 2

    # A plan bound to replaced length tensors is not reused.
    metadata.kv_lens_runtime = torch.tensor([3, 9], dtype=torch.int32)
    third = run()
    assert third is not second
    assert attn._fmha_manager.select.call_count == 3
    assert third.max_kv_len == 9
    assert [e[1].max_kv_len for e in events if e[0] == "run_context"] == [6, 6, 6, 9]


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "fmha_cls",
    [_RecordingTrtllmGenFmha, _RecordingFlashInferTrtllmGenFmha],
    ids=["trtllm_gen", "flashinfer_trtllm_gen"],
)
def test_context_plan_follows_the_kv_pool_bound_of_each_layer(
    fmha_cls: type[_RecordingContextFmha],
) -> None:
    """A library that needs a block extent selects again for a layer with another KV-pool bound."""
    events: list[tuple] = []
    layers = [
        _context_plan_layer(
            fmha_cls, events, layer_idx, bound=lambda layer_idx: _TOTAL_NUM_BLOCKS - layer_idx
        )
        for layer_idx in range(3)
    ]
    metadata = _context_only_metadata()
    q = _fused_qkv(metadata)

    for attn, _ in layers:
        forward_args = AttentionForwardArgs(attention_input_type=AttentionInputType.context_only)
        assert attn._run_context_plan(q, None, None, metadata, forward_args)

    runs = [e[1] for e in events if e[0] == "run_context"]
    selections = [attn._fmha_manager.select.call_count for attn, _ in layers]
    if fmha_cls.NEEDS_BLOCK_EXTENT:
        assert selections == [1, 1, 1]
        assert [params.total_num_blocks for params in runs] == [7, 6, 5]
        assert metadata.context_plan.total_num_blocks == 5
    else:
        assert selections == [1, 0, 0]
        assert [params.total_num_blocks for params in runs] == [0, 0, 0]
        assert not [e for e in events if e[0] == "total_num_blocks"]


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("fmha_classes", "enabled"),
    [
        ((TrtllmGenFmha, FmhaV2Fmha), True),
        ((FlashInferTrtllmGenFmha,), True),
        ((FmhaV2Fmha, FallbackFmha), False),
    ],
    ids=["trtllm_gen", "flashinfer_trtllm_gen", "no_planned_library"],
)
def test_context_plan_is_enabled_only_with_a_library_it_serves(
    monkeypatch: pytest.MonkeyPatch, fmha_classes: tuple[type[Fmha], ...], enabled: bool
) -> None:
    """A layer whose FMHA manager holds no library the plan serves never tries the plan."""
    attn = TrtllmAttention.__new__(TrtllmAttention)
    attn._cache_context_plan_requested = True
    for name, value in dict(
        num_heads=2,
        num_kv_heads=1,
        head_dim=4,
        rope_params=SimpleNamespace(dim=0),
        quant_mode=0,
        position_embedding_type=None,
        attention_chunk_size=None,
        q_scaling=1.0,
        kv_cache_dtype=None,
        _fmha_libs=None,
        _use_fmha_libs_env=True,
    ).items():
        setattr(attn, name, value)
    monkeypatch.setattr(TrtllmAttention, "_set_layer_quant_config", lambda self, config: None)
    monkeypatch.setattr(
        trtllm_backend,
        "FmhaManager",
        lambda attn, **kwargs: SimpleNamespace(
            fmha_libs=[cls.__new__(cls) for cls in fmha_classes]
        ),
    )

    attn.update_quant_config(None)

    assert attn.cache_context_plan is enabled
    assert bool(attn._context_plan_layer_key) is enabled


@pytest.mark.cpu_only
@pytest.mark.parametrize("separate_kv", [False, True], ids=["fused_qkv", "separate_kv"])
def test_context_params_read_kv_lengths_only_for_separate_kv(
    monkeypatch: pytest.MonkeyPatch, separate_kv: bool
) -> None:
    """The host sum of the KV lengths only sizes separate K / V rows."""
    attn = FakeAttention()
    attn.num_heads = 2
    fmha = TrtllmGenFmha(cast(TrtllmAttention, attn))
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
    # Separate K / V span the full KV (cached prefix included): 3 + 6 rows.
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
        assert params.query_input is q and params.qkv_input is None
    else:
        host_sum.assert_not_called()
        assert params.key_input is None and params.value_input is None
        assert params.qkv_input is q and params.query_input is None
    assert params.num_tokens == metadata.num_ctx_tokens
    assert params.max_past_kv_length == 6


@pytest.mark.skipif(
    not torch.cuda.is_available() or not is_sm_100f(), reason="needs an SM100-family GPU"
)
@pytest.mark.parametrize(
    ("fmha_lib", "fmha_cls", "num_contexts"),
    [("trtllm_gen", TrtllmGenFmha, 2), ("flashinfer_trtllm_gen", FlashInferTrtllmGenFmha, 5)],
    ids=["trtllm_gen", "flashinfer_trtllm_gen"],
)
@pytest.mark.parametrize("cached_tokens", [0, 40], ids=["fresh", "cached_prefix"])
def test_context_plan_output_matches_the_regular_path(
    monkeypatch: pytest.MonkeyPatch,
    fmha_lib: str,
    fmha_cls: type[PhasedFmha],
    num_contexts: int,
    cached_tokens: int,
) -> None:
    """Layers on the step's context plan write the outputs and KV cache the regular path writes.

    The second layer runs on the plan the first one built, without selecting a library, unless its
    library needs a block extent: the layers' KV-pool bounds differ, so that layer selects again.
    """
    monkeypatch.setenv("TLLM_FMHA_LIBS", fmha_lib)
    num_layers = 2
    with native_batch(
        torch.bfloat16,
        num_contexts=num_contexts,
        num_generations=0,
        chunked_prefill=cached_tokens > 0,
        num_layers=num_layers,
        cached_tokens=cached_tokens,
    ) as (attn, metadata, qkv):
        manager = metadata.kv_cache_manager
        pools = [manager.get_buffers(layer_idx) for layer_idx in range(num_layers)]
        # The cached prefixes the context chunks attend to.
        for pool in pools:
            pool.copy_(torch.randn_like(pool, dtype=torch.float32))
        initial = [pool.clone() for pool in pools]
        layer_qkv = [qkv] + [torch.randn_like(qkv) for _ in range(num_layers - 1)]

        def run(cache_context_plan: bool) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
            for pool, values in zip(pools, initial):
                pool.copy_(values)
            outputs = []
            for layer_idx, layer_input in enumerate(layer_qkv):
                layer = TrtllmAttention(
                    layer_idx=layer_idx,
                    num_heads=attn.num_heads,
                    head_dim=attn.head_dim,
                    num_kv_heads=attn.num_kv_heads,
                    cache_context_plan=cache_context_plan,
                )
                assert layer.cache_context_plan is cache_context_plan
                plan = metadata.context_plan
                select = Mock(wraps=layer._fmha_manager.select)
                monkeypatch.setattr(layer._fmha_manager, "select", select)
                outputs.append(
                    layer.forward(layer_input.clone(), None, None, metadata, AttentionForwardArgs())
                )
                if cache_context_plan:
                    assert metadata.context_plan.fmha_cls is fmha_cls
                    if layer_idx > 0 and not fmha_cls.NEEDS_BLOCK_EXTENT:
                        assert metadata.context_plan is plan
                        select.assert_not_called()
                    elif layer_idx > 0:
                        assert metadata.context_plan is not plan
                        select.assert_called_once()
            return outputs, [pool.clone() for pool in pools]

        expected_outputs, expected_pools = run(cache_context_plan=False)
        assert metadata.context_plan is None
        actual_outputs, actual_pools = run(cache_context_plan=True)

        for actual, expected in zip(actual_outputs, expected_outputs):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        for actual, expected in zip(actual_pools, expected_pools):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
