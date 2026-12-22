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
"""Compare the host inputs of bound and ordinary native attention calls."""

from unittest.mock import patch

import pytest
import torch

from tensorrt_llm._torch.attention.backends.fmha import fallback
from tensorrt_llm._torch.attention.backends.fmha.phased import FmhaParams
from tensorrt_llm._torch.modeling_v2.catalog.attention.thop_attention import thop_attention

pytestmark = pytest.mark.cpu_only


def _arguments(past: int, mixed: bool = False) -> dict:
    lengths = torch.tensor([2, 1] if mixed else [2], dtype=torch.int32)
    cached = torch.tensor([past, 7] if mixed else [past], dtype=torch.int32)
    return dict(
        k=None,
        v=None,
        output_sf=None,
        workspace=torch.empty(16, dtype=torch.uint8),
        sequence_length=cached + lengths,
        host_past_key_value_lengths=cached,
        host_total_kv_lens=torch.tensor([past + 2, 8 if mixed else 0], dtype=torch.int32),
        context_lengths=lengths,
        host_context_lengths=lengths,
        host_request_types=torch.arange(len(lengths), dtype=torch.int32),
        max_context_q_len_override=None,
        kv_cache_block_offsets=None,
        host_kv_cache_pool_pointers=None,
        host_kv_cache_pool_mapping=None,
        cache_indirection=None,
        kv_scale_orig_quant=None,
        kv_scale_quant_orig=None,
        out_scale=None,
        rotary_inv_freq=None,
        rotary_cos_sin=None,
        latent_cache=None,
        q_pe=None,
        block_ids_per_seq=None,
        attention_sinks=None,
        is_fused_qkv=True,
        update_kv_cache=True,
        predicted_tokens_per_seq=1,
        num_heads=1,
        num_kv_heads=1,
        head_size=64,
        tokens_per_block=32,
        max_num_requests=len(lengths),
        max_context_length=32,
        max_seq_len=64,
        attention_window_size=16,
        beam_width=1,
        mask_type=1,
        quant_mode=0,
        q_scaling=1.0,
        position_embedding_type=0,
        rope_dim=0,
        rope_base=10000.0,
        rope_scale_type=0,
        rope_scale=1.0,
        rope_short_m_scale=1.0,
        rope_long_m_scale=1.0,
        rope_max_positions=64,
        rope_original_max_positions=64,
        use_paged_context_fmha=True,
        attention_input_type=0,
        is_mla_enable=False,
        chunked_prefill_buffer_batch_size=1,
        q_lora_rank=None,
        kv_lora_rank=None,
        qk_nope_head_dim=None,
        qk_rope_head_dim=None,
        v_head_dim=None,
        rope_append=None,
        mrope_rotary_cos_sin=None,
        mrope_position_deltas=None,
        helix_position_offsets=None,
        helix_is_inactive_rank=None,
        attention_chunk_size=None,
        softmax_stats_tensor=None,
        is_spec_decoding_enabled=False,
        use_spec_decoding=False,
        is_spec_dec_tree=False,
        spec_decoding_generation_lengths=None,
        spec_decoding_position_offsets=None,
        spec_decoding_packed_mask=None,
        spec_decoding_bl_tree_mask_offset=None,
        spec_decoding_bl_tree_mask=None,
        spec_bl_tree_first_sparse_mask_offset_kv=None,
        sparse_kv_indices=None,
        sparse_kv_offsets=None,
        sparse_attn_indices=None,
        sparse_attn_offsets=None,
        sparse_attn_indices_block_size=0,
        num_contexts=1,
        num_ctx_tokens=2,
    )


def test_bound_context_rebinds_layer_and_views() -> None:
    calls = []
    snapshots = []

    def run(params: FmhaParams) -> None:
        q, out = params.qkv_input, params.output
        assert q is not None and out is not None and params.fwd.output is not None
        assert params.attn.get_local_layer_idx(params.meta) == params.attn.layer_idx
        assert params.attn.layer_idx == params.local_layer_idx
        assert params.fwd.output.data_ptr() == out.data_ptr()
        snapshots.append(
            (
                params.local_layer_idx,
                params.input_seq_length,
                params.max_past_kv_length,
                params.max_attention_window_size,
                params.cyclic_attention_window_size,
                params.token_offset,
                params.num_tokens,
                params.num_gen_tokens,
                params.batch_size,
                params.num_requests,
                q.data_ptr(),
                q.stride(),
                out.stride(),
            )
        )
        out.copy_(q[:, :64] + params.local_layer_idx)
        calls.append(params)

    with patch.object(fallback.thop, "run_context", run):
        for past in (0, 5):
            args = _arguments(past)
            bound = thop_attention.bind_context(**args)
            for layer in (0, 2):
                q = torch.full((3, 192), layer + 1.0)[1:]
                out = torch.full((3, 64), -1.0)
                expected = out.clone()
                thop_attention(q=q, output=expected[1:], local_layer_idx=layer, **args)
                view = out[1:]
                assert bound(q, view, layer) is view
                assert snapshots[-1] == snapshots[-2]
                torch.testing.assert_close(out, expected, rtol=0, atol=0)
                assert out[0].eq(-1).all()
                assert calls[-1].max_past_kv_length == past
                assert calls[-1].qkv_input is calls[-1].output is calls[-1].fwd.output is None
            assert calls[-3] is calls[-1]
        assert calls[1] is not calls[-1]


def test_bound_context_keeps_mixed_phases_and_checks_limits() -> None:
    calls = []

    def run(params: FmhaParams) -> None:
        calls.append((params.local_layer_idx, params.seq_offset, params.num_tokens))

    q, output = torch.empty(3, 192), torch.empty(3, 64)
    with (
        patch.object(fallback.thop, "run_context", run),
        patch.object(fallback.thop, "run_generation", run),
    ):
        bound = thop_attention.bind_context(**_arguments(3, mixed=True))
        bound(q, output, 1)
        bound(q, output, 2)
        assert calls == [(1, 0, 2), (1, 1, 1), (2, 0, 2), (2, 1, 1)]
        args = _arguments(5)
        args["max_context_q_len_override"] = 4
        with pytest.raises(ValueError, match="max_context_q_len_override"):
            thop_attention.bind_context(**args)(q[:2], output[:2], 1)
