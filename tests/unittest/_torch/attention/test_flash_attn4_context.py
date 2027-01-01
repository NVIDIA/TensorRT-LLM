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

"""Small B300 correctness and fallback checks for packed BF16 vision attention."""

from itertools import accumulate
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock

import pytest
import torch

from tensorrt_llm._torch.attention.backends.fmha import flash_attn4_context
from tensorrt_llm._torch.attention.backends.fmha.flash_attn4_context import FlashAttn4ContextFmha
from tensorrt_llm._torch.attention.backends.fmha.manager import FmhaManager
from tensorrt_llm._torch.attention.backends.interface import (
    AttentionForwardArgs,
    AttentionInputType,
    PredefinedAttentionMask,
)
from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttention, TrtllmAttentionMetadata
from tensorrt_llm._torch.models.modeling_multimodal_encoder import prepare_encoder_attn_metadata

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="FlashAttention-4 vision context requires B300",
)


def _case(
    packed: bool, q_scaling: float = 1.0, lengths: list[int] | None = None
) -> tuple[
    TrtllmAttention,
    FlashAttn4ContextFmha,
    TrtllmAttentionMetadata,
    AttentionForwardArgs,
    tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None],
    tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    torch.Tensor,
]:
    # Cover one and two Q stages, same-length runs and empty segments.
    heads, dim = 16, 72
    if lengths is None:
        lengths = [8, 8, 13, 0, 196, 196, 257, 0]
    tokens, width = sum(lengths), heads * dim
    owner = TrtllmAttention(
        layer_idx=0,
        num_heads=heads,
        head_dim=dim,
        num_kv_heads=heads,
        q_scaling=q_scaling,
        use_fmha_libs_env=False,
    )
    assert FlashAttn4ContextFmha.is_available(owner)
    fmha = FlashAttn4ContextFmha(owner)
    generator = torch.Generator(device="cuda").manual_seed(42)
    raw = torch.randn(
        tokens + 3, 3 * width + 8, dtype=torch.bfloat16, device="cuda", generator=generator
    )
    qkv = raw[:, : 3 * width]
    q, k, v = qkv.split(width, dim=-1)
    if not packed:
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    output = torch.full((tokens + 3, width), float("nan"), dtype=q.dtype, device=q.device)
    args = AttentionForwardArgs(
        attention_input_type=AttentionInputType.context_only,
        attention_mask=PredefinedAttentionMask.FULL,
        output=output,
    )
    metadata = SimpleNamespace(
        num_contexts=len(lengths),
        num_generations=0,
        num_tokens=tokens,
        num_ctx_tokens=tokens,
        seq_lens=torch.tensor(lengths, dtype=torch.int32),
        cu_q_seqlens=torch.tensor(
            list(accumulate(lengths, initial=0)), dtype=torch.int32, device="cuda"
        ),
        fmha_step_caches={},
        is_cuda_graph=False,
        kv_cache_manager=None,
        kv_cache_params=None,
        use_spec_decoding=False,
    )
    operands = (qkv, None, None) if packed else (q, k, v)
    return owner, fmha, cast(TrtllmAttentionMetadata, metadata), args, operands, (q, k, v), output


@pytest.mark.parametrize(
    "packed,q_scaling,lengths,offsets",
    [
        (True, 1.0, None, True),
        (False, 1.7, None, True),
        (True, 1.0, [8, 8], True),
        (True, 1.0, [8, 8, 13], False),
        pytest.param(True, 1.0, [1024, 1024], True, id="dense-long"),
        # With one query head per KV head on SM103, FA4 b19 changes Q stages
        # when the longest segment exceeds the 128-row tile.
        pytest.param(False, 1.0, [64, 128], True, id="varlen-max-128"),
        pytest.param(False, 1.0, [64, 129], True, id="varlen-max-129"),
        pytest.param(True, 1.0, [64] * 15 + [1024], True, id="varlen-skewed"),
    ],
)
def test_context_segments_match_reference(
    packed: bool,
    q_scaling: float,
    lengths: list[int] | None,
    offsets: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owner, fmha, metadata, args, operands, qkv, storage = _case(packed, q_scaling, lengths)
    if not offsets:
        metadata.cu_q_seqlens = None
    fwd = flash_attn4_context.fa4_forward()
    assert fwd is not None
    run = Mock(wraps=fwd)
    monkeypatch.setattr(flash_attn4_context, "fa4_forward", lambda: run)
    assert fmha.is_supported(*operands, metadata, args)
    fmha.forward(*operands, metadata, args)
    run.assert_called_once()
    first = run.call_args.kwargs
    assert first["out"].data_ptr() == storage.data_ptr()
    assert metadata.seq_lens is not None
    segments = metadata.seq_lens.tolist()
    if len(set(segments)) > 1:
        assert first["out"].shape == (sum(segments), 16, 72)
        cu = first["cu_seqlens_q"]
        assert cu is first["cu_seqlens_k"]
        assert first["max_seqlen_q"] == first["max_seqlen_k"] == max(segments)
        if offsets:
            assert cu is metadata.cu_q_seqlens
        else:
            assert metadata.cu_q_seqlens is None
            assert cu.tolist() == list(accumulate(segments, initial=0))
            # The next layer shares the offsets without updating the encoder's own fields.
            next_layer = FlashAttn4ContextFmha(owner)
            next_layer.forward(*operands, metadata, args)
            assert run.call_count == 2
            assert run.call_args.kwargs["cu_seqlens_q"] is cu
    else:
        assert "cu_seqlens_q" not in first
        assert first["out"].shape == (len(segments), segments[0], 16, 72)
    offset = 0
    for length in segments:
        if not length:
            continue
        rows = slice(offset, offset + length)
        q, k, v = (x[rows].view(length, 16, 72).transpose(0, 1).float() for x in qkv)
        probabilities = (q @ k.transpose(-1, -2) / (72**0.5 * q_scaling)).softmax(-1)
        reference = (probabilities @ v).transpose(0, 1).reshape(length, -1)
        torch.testing.assert_close(storage[rows].float(), reference, atol=0.02, rtol=0.02)
        offset += length
    assert torch.isnan(storage[metadata.num_tokens :]).all()
    assert fmha.attn is owner


@pytest.mark.parametrize(
    "unsupported",
    ["graph", "cache", "causal", "quantized", "gate", "strided_output", "offset", "misaligned_q"],
)
def test_context_declines_unsupported_requests(unsupported: str) -> None:
    owner, fmha, metadata, args, operands, _, output = _case(True)
    manager = FmhaManager(owner, [FlashAttn4ContextFmha], use_fmha_libs_env=False)
    assert manager.select(owner, *operands, metadata, args) is not None
    assert fmha.is_supported(*operands, metadata, args)
    if unsupported == "graph":
        metadata.is_cuda_graph = True
    elif unsupported == "cache":
        metadata.kv_cache_manager = object()
    elif unsupported == "causal":
        args.attention_mask = PredefinedAttentionMask.CAUSAL
    elif unsupported == "quantized":
        args.out_scale = torch.ones((), device="cuda")
    elif unsupported == "gate":
        args.output_gate = torch.empty_like(output)
    elif unsupported == "offset":
        raw = torch.empty(output.numel() + 1, device=output.device, dtype=output.dtype)
        args.output = raw[1:].view_as(output)
    elif unsupported == "misaligned_q":
        q = operands[0]
        raw = torch.empty(q.numel() + 1, device=q.device, dtype=q.dtype)
        operands = (raw[1:].view_as(q), None, None)
    else:
        padded = torch.empty(
            (metadata.num_tokens, output.shape[1] + 4), device="cuda", dtype=output.dtype
        )
        args.output = padded[:, : output.shape[1]]
    assert not fmha.is_supported(*operands, metadata, args)
    assert manager.select(owner, *operands, metadata, args) is None
    assert fmha.attn is owner


def test_selection_tracks_vision_layout_and_outputs() -> None:
    """Keep optional outputs, input alignment and row strides separate in the selection cache."""
    owner, _, metadata, args, (q, k, v), _, _ = _case(False)
    assert k is not None and v is not None
    manager = FmhaManager(owner, [FlashAttn4ContextFmha], use_fmha_libs_env=False)
    stats = torch.empty((metadata.num_tokens, owner.num_heads, 2), device="cuda")
    shifted = torch.empty(k.numel() + 1, dtype=k.dtype, device=k.device)[1:].view_as(k)
    padded = torch.empty((v.shape[0], v.shape[1] + 1), dtype=v.dtype, device=v.device)
    for key, value, output in (
        (k, v, None),
        (k, v, stats),
        (shifted, v, None),
        (k, padded[:, :-1], None),
        (k, v, None),
    ):
        args.softmax_stats_tensor = output
        selected = manager.select(owner, q, key, value, metadata, args)
        assert isinstance(selected, FlashAttn4ContextFmha) == (
            key is k and value is v and output is None
        )


@torch.inference_mode()
def test_full_window_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run the encoder metadata through the backend that resolves the default window."""
    monkeypatch.setenv("TLLM_FMHA_LIBS", "+flash_attn4_context")
    attention = TrtllmAttention(layer_idx=0, num_heads=16, num_kv_heads=16, head_dim=72)
    assert FlashAttn4ContextFmha.is_available(attention)
    monkeypatch.setenv("TLLM_FMHA_LIBS", "-flash_attn4_context")
    baseline = TrtllmAttention(layer_idx=0, num_heads=16, num_kv_heads=16, head_dim=72)
    lengths = [8, 13]
    metadata = TrtllmAttentionMetadata(max_num_requests=8, max_num_tokens=32, kv_cache_manager=None)
    prepare_encoder_attn_metadata(lengths, metadata, max_seq_len=32)
    qkv = torch.randn(
        sum(lengths),
        3 * 16 * 72,
        dtype=torch.bfloat16,
        device="cuda",
        generator=torch.Generator(device="cuda").manual_seed(42),
    )
    used: list[int | None] = []
    forward = FlashAttn4ContextFmha.forward

    def record_dispatch(
        self: FlashAttn4ContextFmha,
        q: torch.Tensor,
        k: torch.Tensor | None,
        v: torch.Tensor | None,
        metadata: TrtllmAttentionMetadata,
        forward_args: AttentionForwardArgs,
    ) -> None:
        used.append(forward_args.attention_window_size)
        forward(self, q, k, v, metadata, forward_args)

    monkeypatch.setattr(FlashAttn4ContextFmha, "forward", record_dispatch)
    fwd = flash_attn4_context.fa4_forward()
    assert fwd is not None
    run = Mock(wraps=fwd)
    monkeypatch.setattr(flash_attn4_context, "fa4_forward", lambda: run)
    cu = metadata.cu_q_seqlens
    assert cu is not None and cu.is_cuda
    reference = baseline.forward(
        qkv,
        None,
        None,
        metadata,
        forward_args=AttentionForwardArgs(attention_mask=PredefinedAttentionMask.FULL),
    )
    run.assert_not_called()
    for window, expected in ((None, [32]), (4, [32]), (None, [32, 32])):
        run.reset_mock()
        output = attention.forward(
            qkv,
            None,
            None,
            metadata,
            forward_args=AttentionForwardArgs(
                attention_mask=PredefinedAttentionMask.FULL, attention_window_size=window
            ),
        )
        assert isinstance(output, torch.Tensor)
        assert output.shape == (sum(lengths), 16 * 72)
        assert used == expected
        if window is None:
            run.assert_called_once()
            kwargs = run.call_args.kwargs
            assert kwargs["cu_seqlens_q"] is kwargs["cu_seqlens_k"] is cu
            torch.testing.assert_close(output, reference, atol=0.02, rtol=0.02)
        else:
            run.assert_not_called()
