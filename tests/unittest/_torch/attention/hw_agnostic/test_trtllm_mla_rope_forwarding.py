# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttention

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize("helix_spec_tokens_valid", [False, True])
def test_mla_rope_generation_forwards_kernel_controls(helix_spec_tokens_valid: bool) -> None:
    metadata = SimpleNamespace(
        kv_cache_manager=object(),
        max_seq_len=1024,
        helix_position_offsets=object(),
        helix_is_inactive_rank=object(),
        _helix_spec_tokens_valid=helix_spec_tokens_valid,
        helix_local_slots=object(),
    )
    dispatch = Mock()
    attention = SimpleNamespace(
        attn_layer_config=SimpleNamespace(mla_params=object()),
        uses_fp4_mla_attention=False,
        _ensure_rope_table_size=Mock(),
        presented_token_major_for=Mock(return_value=nullcontext()),
        _mla_rope_generation_impl=dispatch,
    )
    tensors = [object() for _ in range(9)]
    weight, scale = object(), object()
    controls = dict(
        kv_norm_weight=weight,
        kv_norm_eps=1e-5,
        precomputed_cu_seqlens=True,
        precomputed_fmha_scheduler=True,
        kv_only=True,
        kv_done_elsewhere=False,
        quant_scale_qkv=scale,
        q_rope_applied=True,
    )
    call_fused_q, call_q_pe, call_latent_cache = tensors[:3]
    (
        call_cu_q_seqlens,
        call_cu_kv_seqlens,
        call_fmha_scheduler_counter,
        call_mla_bmm1_scale,
        call_mla_bmm2_scale,
        call_quant_q_buffer,
    ) = tensors[3:]
    TrtllmAttention.mla_rope_generation(
        attention,
        call_fused_q,
        call_q_pe,
        call_latent_cache,
        metadata,
        call_cu_q_seqlens,
        call_cu_kv_seqlens,
        call_fmha_scheduler_counter,
        call_mla_bmm1_scale,
        call_mla_bmm2_scale,
        call_quant_q_buffer,
        **controls,
    )
    attention._ensure_rope_table_size.assert_called_once_with(1024)
    attention.presented_token_major_for.assert_called_once_with(metadata)
    dispatch.assert_called_once()
    assert dispatch.call_args.args[0] is metadata
    assert dispatch.call_args.args[1:10] == tuple(tensors)
    helix_tensor_params = [metadata.helix_position_offsets, metadata.helix_is_inactive_rank]
    if helix_spec_tokens_valid:
        helix_tensor_params.append(metadata.helix_local_slots)
    assert dispatch.call_args.args[11] == helix_tensor_params
    assert dispatch.call_args.args[-len(controls) :] == tuple(controls.values())
