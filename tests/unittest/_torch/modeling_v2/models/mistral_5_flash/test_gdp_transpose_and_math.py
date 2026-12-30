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
"""CPU numerical tests for GDP transpose, wide residual, router, ReLU2, and Pixtral patch merge."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.decoder import (
    Fp32LogitsProcessor,
    Mistral5FlashDecoder,
    _resolve_tp_allreduce_strategy,
    clamped_relu2,
    sigmoid_logit_bias_routing,
    transpose_gdp_head_householder,
    wide_residual_read,
    wide_residual_write,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.vision import (
    projector_gelu,
    unfold_patch_merge,
)


@pytest.mark.cpu_only
@pytest.mark.parametrize("tp_size", [1, 2, 4, 8])
def test_gdp_head_householder_transpose_matches_reference(tp_size: int) -> None:
    H, M, D, hidden = 40, 3, 128, 16
    torch.manual_seed(7)
    wk = torch.randn(H * M * D, hidden, dtype=torch.bfloat16)
    k_conv = torch.randn(H * M * D, 4, dtype=torch.bfloat16)
    w_beta = torch.randn(H * M, hidden, dtype=torch.bfloat16)

    heads_per_rank = H // tp_size
    for tp_rank in range(tp_size):
        h0 = tp_rank * heads_per_rank
        h1 = h0 + heads_per_rank

        got_wk = transpose_gdp_head_householder(wk, H, M, tp_rank=tp_rank, tp_size=tp_size)
        ref_wk = (
            wk.view(H, M, D, hidden)[h0:h1]
            .transpose(0, 1)
            .contiguous()
            .view(M * heads_per_rank * D, hidden)
        )
        assert torch.equal(got_wk, ref_wk)

        got_conv = transpose_gdp_head_householder(k_conv, H, M, tp_rank=tp_rank, tp_size=tp_size)
        ref_conv = (
            k_conv.view(H, M, D, 4)[h0:h1]
            .transpose(0, 1)
            .contiguous()
            .view(M * heads_per_rank * D, 4)
        )
        assert torch.equal(got_conv, ref_conv)

        got_beta = transpose_gdp_head_householder(w_beta, H, M, tp_rank=tp_rank, tp_size=tp_size)
        ref_beta = (
            w_beta.view(H, M, hidden)[h0:h1]
            .transpose(0, 1)
            .contiguous()
            .view(M * heads_per_rank, hidden)
        )
        assert torch.equal(got_beta, ref_beta)


@pytest.mark.cpu_only
def test_wide_residual_read_and_write_fp32() -> None:
    torch.manual_seed(11)
    streams = torch.randn(5, 3, 16, dtype=torch.float32)
    update = torch.randn(5, 16, dtype=torch.bfloat16)
    read_logit = torch.tensor([-0.5, 0.25, 1.0], dtype=torch.bfloat16)
    write_logit = torch.tensor([0.3, -1.2, 0.7], dtype=torch.bfloat16)
    retain_logit = torch.tensor([2.0, -0.5, 0.0], dtype=torch.bfloat16)

    got_read = wide_residual_read(streams, read_logit, out_dtype=torch.bfloat16)
    expected_read = (
        (streams * torch.sigmoid(read_logit.float()).view(1, 3, 1)).sum(dim=1).to(torch.bfloat16)
    )
    assert got_read.dtype == torch.bfloat16
    assert torch.equal(got_read, expected_read)

    got_streams = wide_residual_write(streams, update, write_logit, retain_logit, max_forget=0.1)
    retain = 1.0 - 0.1 * torch.sigmoid(-retain_logit.float())
    write = 2.0 * torch.sigmoid(write_logit.float())
    expected_streams = streams * retain.view(1, 3, 1) + update.float().unsqueeze(1) * write.view(
        1, 3, 1
    )
    assert got_streams.dtype == torch.float32
    assert torch.allclose(got_streams, expected_streams, atol=1e-6, rtol=1e-6)


@pytest.mark.cpu_only
def test_sigmoid_logit_bias_routing_matches_reference() -> None:
    torch.manual_seed(19)
    logits = torch.randn(8, 512, dtype=torch.bfloat16)
    bias = torch.randn(512, dtype=torch.float32) * 0.5
    indices, weights = sigmoid_logit_bias_routing(
        logits, bias, topk=10, routed_scale=3.16, bias_space="logit"
    )
    assert indices.shape == (8, 10)
    assert indices.dtype == torch.int32
    assert weights.shape == (8, 10)
    assert weights.dtype == torch.float32

    ref_logits = logits.float()
    ref_probs = torch.sigmoid(ref_logits)
    _, ref_idx = torch.topk(ref_logits + bias, k=10, dim=-1)
    ref_sel = ref_probs.gather(-1, ref_idx)
    ref_w = ref_sel / ref_sel.sum(dim=-1, keepdim=True) * 3.16

    assert torch.equal(indices, ref_idx.to(torch.int32))
    assert torch.allclose(weights, ref_w, atol=1e-6, rtol=1e-6)
    assert torch.allclose(weights.sum(dim=-1), torch.full((8,), 3.16), atol=1e-5)


@pytest.mark.cpu_only
def test_clamped_relu2_matches_bf16_rounding() -> None:
    x = torch.tensor([-20.0, -1.0, 0.0, 2.5, 16.0, 100.0], dtype=torch.bfloat16)
    got = clamped_relu2(x, clamp_value=16.0)
    expected = (16.0 * torch.tanh(x.float() / 16.0)).to(torch.bfloat16).relu().square()
    assert got.dtype == torch.bfloat16
    assert torch.equal(got, expected)
    assert float(got[0]) == 0.0
    assert float(got[-1]) == pytest.approx(256.0, rel=1e-2)


@pytest.mark.cpu_only
def test_patch_merger_channel_major_unfold_and_gelu_tanh() -> None:
    """Verify Pixtral PatchMerger channel-major (C, merge, merge) flatten order."""
    grid_h, grid_w, hidden, merge = 4, 6, 8, 2
    torch.manual_seed(23)
    features = torch.randn(grid_h * grid_w, hidden, dtype=torch.bfloat16)
    got = unfold_patch_merge(features, grid_h, grid_w, merge)
    assert got.shape == ((grid_h // merge) * (grid_w // merge), hidden * merge * merge)

    # Explicit reference: for each 2x2 tile, channel is outer and (tile_row, tile_col) is inner.
    grid = features.view(grid_h, grid_w, hidden)
    tiles = []
    for br in range(0, grid_h, merge):
        for bc in range(0, grid_w, merge):
            tile = grid[br : br + merge, bc : bc + merge, :]  # [merge, merge, C]
            # Channel-major order: [C, merge, merge] flattened.
            tiles.append(tile.permute(2, 0, 1).reshape(-1))
    ref = torch.stack(tiles, dim=0)
    assert torch.equal(got, ref)

    # Verify projector GELU uses tanh approximation (gelu_pytorch_tanh).
    y = projector_gelu(got, tanh_approximate=True)
    assert torch.equal(y, F.gelu(got, approximate="tanh"))


@pytest.mark.cpu_only
def test_fp32_logits_processor() -> None:
    torch.manual_seed(29)
    hidden = torch.randn(4, 32, dtype=torch.bfloat16)
    weight = torch.randn(64, 32, dtype=torch.bfloat16)
    lm_head = SimpleNamespace(weight=weight, mapping=None, gather_output=False)
    processor = Fp32LogitsProcessor()
    logits = processor(hidden, lm_head, attn_metadata=None, return_context_logits=True)
    assert logits.dtype == torch.float32
    assert torch.allclose(logits, F.linear(hidden.float(), weight.float()), atol=1e-6)


@pytest.mark.cpu_only
def test_fp32_logits_processor_empty_batch_fast_path() -> None:
    """Empty (0, H) hidden states return empty FP32 logits without casting lm_head.weight."""

    class _NoFloatWeight:
        shape = (64, 32)

        def float(self) -> torch.Tensor:
            raise AssertionError("weight.float() must not be called on empty hidden_states")

    processor = Fp32LogitsProcessor()
    empty_hidden = torch.empty((0, 32), dtype=torch.bfloat16)

    # Idle ADP rank (dep4): unsharded vocab, returns (0, 64) FP32 without touching attn_metadata.
    dep4_lm_head = SimpleNamespace(
        weight=_NoFloatWeight(),
        mapping=SimpleNamespace(tp_size=4, enable_attention_dp=True),
        gather_output=False,
    )
    dep4_meta = SimpleNamespace(seq_lens_cuda=torch.empty((0,), dtype=torch.int32), num_seqs=0)
    dep4_out = processor(
        empty_hidden, dep4_lm_head, attn_metadata=dep4_meta, return_context_logits=False
    )
    assert dep4_out.shape == (0, 64)
    assert dep4_out.dtype == torch.float32

    # TP4 gathered head with empty batch: returns full gathered vocab width (0, 256) FP32.
    tp4_lm_head = SimpleNamespace(
        weight=_NoFloatWeight(),
        mapping=SimpleNamespace(tp_size=4, enable_attention_dp=False),
        gather_output=True,
    )
    tp4_out = processor(empty_hidden, tp4_lm_head, attn_metadata=None, return_context_logits=True)
    assert tp4_out.shape == (0, 256)
    assert tp4_out.dtype == torch.float32

    # Non-empty hidden_states reduced to 0 rows by num_seqs=0 also skips weight.float().
    nonempty_hidden = torch.randn((3, 32), dtype=torch.bfloat16)
    zero_seq_meta = SimpleNamespace(
        seq_lens_cuda=torch.tensor([1, 2], dtype=torch.int32), num_seqs=0
    )
    zero_seq_out = processor(
        nonempty_hidden, dep4_lm_head, attn_metadata=zero_seq_meta, return_context_logits=False
    )
    assert zero_seq_out.shape == (0, 64)
    assert zero_seq_out.dtype == torch.float32


@pytest.mark.cpu_only
def test_decoder_dp_sizes_uses_tp_group_and_validates() -> None:
    fake_decoder = SimpleNamespace(
        _tp_group=[0, 1, 2, 3],
        mapping=SimpleNamespace(tp_rank=2),
    )
    assert Mistral5FlashDecoder._dp_sizes(fake_decoder, None, 5) == [0, 0, 5, 0]
    assert Mistral5FlashDecoder._dp_sizes(fake_decoder, [3, 0, 5, 1], 5) == [3, 0, 5, 1]
    assert Mistral5FlashDecoder._dp_sizes(fake_decoder, [0, 0, 0, 0], 0) == [0, 0, 0, 0]

    with pytest.raises(ValueError, match="tp_group size 4"):
        Mistral5FlashDecoder._dp_sizes(fake_decoder, [3, 5], 5)
    with pytest.raises(ValueError, match="rank 2 holds 5 rows"):
        Mistral5FlashDecoder._dp_sizes(fake_decoder, [3, 0, 4, 1], 5)


@pytest.mark.cpu_only
def test_tp_allreduce_strategy_selection_2x4_mnnvl_vs_nccl(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """2x4 multi-node TP selects MNNVL when MNNVLAllReduce.is_mnnvl is True, else NCCL."""
    from tensorrt_llm._torch.distributed.ops import MNNVLAllReduce
    from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash import decoder as dec_mod
    from tensorrt_llm.functional import AllReduceStrategy
    from tensorrt_llm.mapping import Mapping

    mapping_2x4 = Mapping(
        world_size=8,
        rank=0,
        gpus_per_node=4,
        tp_size=8,
        moe_tp_size=8,
        moe_ep_size=1,
        enable_attention_dp=False,
    )
    mapping_1x4 = Mapping(
        world_size=4,
        rank=0,
        gpus_per_node=4,
        tp_size=4,
        moe_tp_size=4,
        moe_ep_size=1,
        enable_attention_dp=False,
    )

    is_mnnvl_calls: list[tuple[int, torch.dtype]] = []

    def _mnnvl_true(mapping, dtype, explicitly_requested=False):
        del explicitly_requested
        is_mnnvl_calls.append((mapping.tp_size, dtype))
        return True

    def _mnnvl_false(mapping, dtype, explicitly_requested=False):
        del explicitly_requested
        is_mnnvl_calls.append((mapping.tp_size, dtype))
        return False

    # 2x4 GB300 NVL72 (is_mnnvl=True): AUTO and MNNVL both select MNNVL.
    monkeypatch.setattr(MNNVLAllReduce, "is_mnnvl", staticmethod(_mnnvl_true))
    assert _resolve_tp_allreduce_strategy(AllReduceStrategy.AUTO, mapping_2x4) == (
        AllReduceStrategy.MNNVL,
        True,
    )
    assert _resolve_tp_allreduce_strategy("MNNVL", mapping_2x4) == (
        AllReduceStrategy.MNNVL,
        True,
    )
    assert is_mnnvl_calls == [(8, torch.bfloat16), (8, torch.bfloat16)]

    # 2x4 non-MNNVL (is_mnnvl=False): AUTO and MNNVL fall back to NCCL.
    is_mnnvl_calls.clear()
    monkeypatch.setattr(MNNVLAllReduce, "is_mnnvl", staticmethod(_mnnvl_false))
    assert _resolve_tp_allreduce_strategy(AllReduceStrategy.AUTO, mapping_2x4) == (
        AllReduceStrategy.NCCL,
        False,
    )
    assert _resolve_tp_allreduce_strategy(AllReduceStrategy.MNNVL, mapping_2x4) == (
        AllReduceStrategy.NCCL,
        False,
    )

    # Explicit NCCL on 2x4 bypasses is_mnnvl probe and selects NCCL directly.
    is_mnnvl_calls.clear()
    assert _resolve_tp_allreduce_strategy(AllReduceStrategy.NCCL, mapping_2x4) == (
        AllReduceStrategy.NCCL,
        False,
    )
    assert is_mnnvl_calls == []

    # Single-node 1x4 AUTO keeps AUTO without MNNVL.
    assert _resolve_tp_allreduce_strategy(AllReduceStrategy.AUTO, mapping_1x4) == (
        AllReduceStrategy.AUTO,
        False,
    )

    # Verify tp_reduce invokes _mnnvl_allreduce and falls back cleanly when it returns None.
    x = torch.ones((2, 8), dtype=torch.bfloat16)
    fallback_calls: list[torch.Tensor] = []
    monkeypatch.setattr(
        dec_mod,
        "allreduce",
        lambda tensor, **_kw: (fallback_calls.append(tensor), tensor * 3.0)[1],
    )
    mnnvl_dec = SimpleNamespace(
        tp_size=8,
        _mnnvl_allreduce=lambda tensor, _params: tensor * 2.0,
        _allreduce_args={},
    )
    assert torch.equal(Mistral5FlashDecoder.tp_reduce(mnnvl_dec, x), x * 2.0)
    assert fallback_calls == []

    mnnvl_fallback_dec = SimpleNamespace(
        tp_size=8,
        _mnnvl_allreduce=lambda _tensor, _params: None,
        _allreduce_args={},
    )
    assert torch.equal(Mistral5FlashDecoder.tp_reduce(mnnvl_fallback_dec, x), x * 3.0)
    assert len(fallback_calls) == 1


@pytest.mark.cpu_only
def test_decoder_528b_fp8_main_layer_vs_bf16_mtp_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Main attention layers route to 528-B FP8 sparse-MQA while MTP and BF16 stay on thop_attention."""
    from tensorrt_llm._torch.configs.mistral_5_flash import Mistral5FlashConfig
    from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash import decoder as dec_mod
    from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.ops.attention import (
        fp8_dsa_indexer as idx_mod,
    )
    from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.ops.attention.sparse_mqa_fp8 import (
        FP8_ROW_BYTES,
    )
    from tensorrt_llm.mapping import Mapping

    cfg = Mistral5FlashConfig(
        hidden_size=64,
        intermediate_size=128,
        vocab_size=256,
        hybrid_layer_pattern="-*E",
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=256,
        index_n_heads=8,
        index_head_dim=128,
        index_topk=8,
        gdp_num_heads=4,
        gdp_num_groups=2,
        gdp_head_dim=16,
        gdp_key_head_dim=16,
        gdp_num_householder=3,
        gdp_conv_kernel=4,
        n_routed_experts=4,
        num_experts_per_tok=2,
        moe_latent_size=32,
        moe_intermediate_size=64,
        n_shared_experts=1,
        moe_shared_expert_intermediate_size=64,
        mtp_num_hidden_layers=1,
        num_nextn_predict_layers=3,
        mtp_depth=3,
        vision_config=None,
    )
    model_config = SimpleNamespace(
        pretrained_config=cfg,
        mapping=Mapping(world_size=1, rank=0, tp_size=1, moe_tp_size=1, moe_ep_size=1),
        torch_dtype=torch.bfloat16,
        spec_config=SimpleNamespace(num_nextn_predict_layers=3),
    )
    decoder = Mistral5FlashDecoder(model_config)
    assert decoder.mtp_enabled is True and decoder.mtp_depth == 3

    torch.manual_seed(17)
    with torch.no_grad():
        for param in decoder.w.values():
            if param.is_floating_point():
                param.copy_(torch.randn_like(param) * 0.05)

    thop_calls: list[int] = []
    monkeypatch.setattr(
        dec_mod,
        "thop_attention",
        lambda *, q, output, local_layer_idx, **_kw: (
            thop_calls.append(int(local_layer_idx)),
            output.zero_(),
        )[1],
    )

    seen_workspaces: list[object] = []
    real_indexer = idx_mod.run_fp8_dsa_indexer

    def _spy_indexer(*args, **kwargs):
        seen_workspaces.append(kwargs.get("decode_logits_workspace"))
        return real_indexer(*args, **kwargs)

    monkeypatch.setattr(idx_mod, "run_fp8_dsa_indexer", _spy_indexer)

    tokens_per_block = 8
    num_blocks = 8
    fp8_kv_pool = torch.zeros((num_blocks, tokens_per_block, FP8_ROW_BYTES), dtype=torch.uint8)
    idx_k_fp8 = torch.zeros((num_blocks, tokens_per_block, 128), dtype=torch.float8_e4m3fn)
    idx_k_scales = torch.zeros((num_blocks, tokens_per_block), dtype=torch.float32)

    class _FakeKvMgr:
        def __init__(self, *, use_fp8: bool) -> None:
            self.use_fp8_sparse_mqa = use_fp8
            self.tokens_per_block = tokens_per_block
            self.layer_offsets = {1: 0, 2: 1}
            self.index_scales = [1]

        def get_index_k_buffers(self, layer_idx: int):
            del layer_idx
            return idx_k_fp8, idx_k_scales

        def get_sparse_mqa_fp8_kv_buffer(self, layer_idx: int):
            if not self.use_fp8_sparse_mqa or layer_idx == 2:
                return None
            return fp8_kv_pool

    def _make_meta(
        kv_mgr: _FakeKvMgr,
        *,
        seq_lens: list[int],
        kv_lens: list[int],
        num_contexts: int,
        block_table: torch.Tensor,
        max_seq_len: int,
    ):
        num_seqs = len(seq_lens)
        # 4D kv_cache_block_offsets [pool=1, B, 2, max_blocks] with slot_scale=1.
        offsets = torch.zeros((1, num_seqs, 2, block_table.shape[1]), dtype=torch.int32)
        offsets[0, :, 0, :] = block_table
        pool_map = torch.tensor([[0, 0], [0, 1]], dtype=torch.int32)
        seq_t = torch.tensor(seq_lens, dtype=torch.int32)
        kv_t = torch.tensor(kv_lens, dtype=torch.int32)
        return SimpleNamespace(
            kv_cache_manager=kv_mgr,
            num_seqs=num_seqs,
            num_contexts=num_contexts,
            seq_lens=seq_t,
            seq_lens_cuda=seq_t,
            kv_lens=kv_t,
            kv_lens_runtime=kv_t,
            kv_lens_cuda=kv_t,
            kv_lens_cuda_runtime=kv_t,
            block_table=block_table,
            kv_cache_block_offsets=offsets,
            host_kv_cache_pool_mapping=pool_map,
            tokens_per_block=tokens_per_block,
            max_seq_len=max_seq_len,
        )

    kv_fp8 = _FakeKvMgr(use_fp8=True)
    bt_single = torch.tensor([[0, 1, 2, 3]], dtype=torch.int32)

    # 1. Main layer (layer_idx=1) dense prefill (seq_len=6 <= index_topk=8) -> 528-B FP8 path.
    x_dense = torch.randn((6, cfg.hidden_size), dtype=torch.bfloat16)
    meta_dense = _make_meta(
        kv_fp8, seq_lens=[6], kv_lens=[6], num_contexts=1, block_table=bt_single, max_seq_len=32
    )
    step_dense = {"num_ctx_tokens": 6, "num_contexts": 1, "tokens_per_block": tokens_per_block}
    out_dense, topk_dense = decoder._run_attention(
        1, "l1_", x_dense, x_dense, step_dense, meta_dense, max_kv_len=6
    )
    assert thop_calls == []
    assert topk_dense is None
    assert out_dense.shape == (6, cfg.hidden_size) and torch.isfinite(out_dense).all()
    assert int(fp8_kv_pool[0, :6].sum()) > 0
    assert decoder._fp8_prefill_bf16_ws is not None
    assert decoder._fp8_prefill_bf16_ws.shape == (6, 1, 2 * cfg.head_dim)

    # 2. Main layer sparse chunked prefill (kv_len=12 > index_topk=8) exceeding workspace cap ->
    #    seamless direct FP8 fallback (workspace does not grow past cap, thop_attention uncalled).
    decoder._fp8_prefill_ws_max_rows = 4
    x_sparse = torch.randn((6, cfg.hidden_size), dtype=torch.bfloat16)
    meta_sparse = _make_meta(
        kv_fp8, seq_lens=[6], kv_lens=[12], num_contexts=1, block_table=bt_single, max_seq_len=32
    )
    step_sparse = {"num_ctx_tokens": 6, "num_contexts": 1, "tokens_per_block": tokens_per_block}
    out_sparse, topk_sparse = decoder._run_attention(
        1, "l1_", x_sparse, x_sparse, step_sparse, meta_sparse, max_kv_len=12
    )
    assert thop_calls == []
    assert topk_sparse is not None and topk_sparse.shape == (6, cfg.index_topk)
    assert out_sparse.shape == (6, cfg.hidden_size) and torch.isfinite(out_sparse).all()
    assert decoder._fp8_prefill_bf16_ws.shape[0] == 6  # Unchanged (<= cap fallback triggered)

    # 3. Main layer pure decode (n_ctx=0, sparse) -> 528-B FP8 path without thop_attention.
    x_dec = torch.randn((1, cfg.hidden_size), dtype=torch.bfloat16)
    meta_dec = _make_meta(
        kv_fp8, seq_lens=[1], kv_lens=[13], num_contexts=0, block_table=bt_single, max_seq_len=32
    )
    step_dec = {"num_ctx_tokens": 0, "num_contexts": 0, "tokens_per_block": tokens_per_block}
    out_dec, topk_dec = decoder._run_attention(
        1, "l1_", x_dec, x_dec, step_dec, meta_dec, max_kv_len=13
    )
    assert thop_calls == []
    assert topk_dec is not None and topk_dec.shape == (1, cfg.index_topk)
    assert out_dec.shape == (1, cfg.hidden_size) and torch.isfinite(out_dec).all()

    # 4. Main layer mixed prefill + decode (req0: ctx 4/4, req1: gen 1/14) -> 528-B FP8 path.
    bt_mixed = torch.tensor([[4, 5, 6, 7], [0, 1, 2, 3]], dtype=torch.int32)
    x_mix = torch.randn((5, cfg.hidden_size), dtype=torch.bfloat16)
    meta_mix = _make_meta(
        kv_fp8,
        seq_lens=[4, 1],
        kv_lens=[4, 14],
        num_contexts=1,
        block_table=bt_mixed,
        max_seq_len=32,
    )
    step_mix = {"num_ctx_tokens": 4, "num_contexts": 1, "tokens_per_block": tokens_per_block}
    out_mix, topk_mix = decoder._run_attention(
        1, "l1_", x_mix, x_mix, step_mix, meta_mix, max_kv_len=14
    )
    assert thop_calls == []
    assert topk_mix is not None and topk_mix.shape == (5, cfg.index_topk)
    assert out_mix.shape == (5, cfg.hidden_size) and torch.isfinite(out_mix).all()

    # 5. MTP layer (layer_idx=2) in FP8 mode returns None buffer -> stays on BF16 thop_attention!
    out_mtp, _ = decoder._run_attention(
        2, "mtp_", x_dense, x_dense, step_dense, meta_dense, max_kv_len=6
    )
    assert thop_calls == [1]
    assert out_mtp.shape == (6, cfg.hidden_size)

    # 6. Main layer in BF16 mode (use_fp8_sparse_mqa=False) -> stays on thop_attention!
    kv_bf16 = _FakeKvMgr(use_fp8=False)
    meta_bf16 = _make_meta(
        kv_bf16, seq_lens=[6], kv_lens=[6], num_contexts=1, block_table=bt_single, max_seq_len=32
    )
    decoder._run_attention(1, "l1_", x_dense, x_dense, step_dense, meta_bf16, max_kv_len=6)
    assert thop_calls == [1, 0]

    # Every indexer call received the exact same shared DecodeLogitsWorkspace instance.
    assert len(seen_workspaces) == 6
    assert all(ws is decoder._indexer_decode_workspace for ws in seen_workspaces)


@pytest.mark.cpu_only
def test_decoder_validate_env_checks_attention_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    """TRTLLM_MODELING_V2_VALIDATE=1 enables cached attention metadata contract validation."""
    from tensorrt_llm._torch.configs.mistral_5_flash import Mistral5FlashConfig
    from tensorrt_llm._torch.modeling_v2 import MODELING_V2_VALIDATE_ENV
    from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.ops.attention.sparse_mqa_fp8 import (
        FP8_ROW_BYTES,
    )
    from tensorrt_llm.mapping import Mapping

    cfg = Mistral5FlashConfig(
        hidden_size=64,
        intermediate_size=128,
        vocab_size=256,
        hybrid_layer_pattern="M-*E",
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=256,
        index_n_heads=8,
        index_head_dim=128,
        index_topk=8,
        gdp_num_heads=4,
        gdp_num_groups=2,
        gdp_head_dim=16,
        gdp_key_head_dim=16,
        gdp_num_householder=3,
        gdp_conv_kernel=4,
        n_routed_experts=4,
        num_experts_per_tok=2,
        moe_latent_size=32,
        moe_intermediate_size=64,
        n_shared_experts=1,
        moe_shared_expert_intermediate_size=64,
        mtp_num_hidden_layers=1,
        num_nextn_predict_layers=1,
        mtp_depth=1,
        vision_config=None,
    )
    model_config = SimpleNamespace(
        pretrained_config=cfg,
        mapping=Mapping(world_size=1, rank=0, tp_size=1, moe_tp_size=1, moe_ep_size=1),
        torch_dtype=torch.bfloat16,
        spec_config=SimpleNamespace(num_nextn_predict_layers=1),
    )

    monkeypatch.delenv(MODELING_V2_VALIDATE_ENV, raising=False)
    dec_off = Mistral5FlashDecoder(model_config)
    assert dec_off._validate_step_contract is False

    monkeypatch.setenv(MODELING_V2_VALIDATE_ENV, "1")
    dec_on = Mistral5FlashDecoder(model_config)
    assert dec_on._validate_step_contract is True

    # Delete the env var after init to confirm the flag is cached rather than polled per step.
    monkeypatch.delenv(MODELING_V2_VALIDATE_ENV, raising=False)
    assert dec_on._validate_step_contract is True

    # Disabled decoder skips validation even if forward receives invalid metadata for 0 rows.
    empty_ids = torch.empty((0,), dtype=torch.int32)
    out_off = dec_off.forward(None, input_ids=empty_ids)
    assert out_off.shape == (0, cfg.hidden_size)

    # Enabled decoder validates metadata on forward and rejects missing metadata immediately.
    with pytest.raises(ValueError, match="attn_metadata must not be None"):
        dec_on.forward(None, input_ids=empty_ids)

    fp8_pool = torch.zeros((4, 8, FP8_ROW_BYTES), dtype=torch.uint8)
    idx_k = torch.zeros((4, 8, 128), dtype=torch.float8_e4m3fn)
    idx_s = torch.zeros((4, 8), dtype=torch.float32)

    class _KvMgr:
        def __init__(
            self,
            *,
            use_fp8: bool = True,
            index_scales: list[int] | None = None,
            bad_fp8_buf: torch.Tensor | None = None,
            fp8_on_mtp: bool = False,
        ) -> None:
            self.use_fp8_sparse_mqa = use_fp8
            self.tokens_per_block = 8
            self.layer_offsets = {2: 0, 3: 1}
            self.index_scales = [1] if index_scales is None else index_scales
            self._bad_fp8_buf = bad_fp8_buf
            self._fp8_on_mtp = fp8_on_mtp

        def get_index_k_buffers(self, layer_idx: int):
            del layer_idx
            return idx_k, idx_s

        def get_sparse_mqa_fp8_kv_buffer(self, layer_idx: int):
            if not self.use_fp8_sparse_mqa:
                return None
            if layer_idx == 3 and not self._fp8_on_mtp:
                return None
            return self._bad_fp8_buf if self._bad_fp8_buf is not None else fp8_pool

    def _meta(**overrides):
        base = dict(
            kv_cache_manager=_KvMgr(),
            num_seqs=1,
            num_contexts=1,
            num_ctx_tokens=4,
            seq_lens=torch.tensor([4], dtype=torch.int32),
            kv_lens=torch.tensor([4], dtype=torch.int32),
            tokens_per_block=8,
            max_seq_len=32,
            num_sparse_topk=cfg.index_topk,
            mamba_metadata=SimpleNamespace(state_indices=torch.tensor([0], dtype=torch.int32)),
        )
        base.update(overrides)
        return SimpleNamespace(**base)

    # Valid metadata passes for both active and 0-row steps.
    dec_on.validate_attention_metadata(_meta(), rows=4)
    dec_on.validate_attention_metadata(
        _meta(
            num_seqs=0,
            num_contexts=0,
            num_ctx_tokens=0,
            seq_lens=torch.empty((0,), dtype=torch.int32),
            kv_lens=torch.empty((0,), dtype=torch.int32),
        ),
        rows=0,
    )

    with pytest.raises(ValueError, match="Context-only batch"):
        dec_on.validate_attention_metadata(_meta(), rows=5)
    with pytest.raises(ValueError, match=r"sum\(attn_metadata\.seq_lens"):
        dec_on.validate_attention_metadata(_meta(num_ctx_tokens=5), rows=5)
    with pytest.raises(ValueError, match="smaller than seq_lens"):
        dec_on.validate_attention_metadata(
            _meta(kv_lens=torch.tensor([2], dtype=torch.int32)), rows=4
        )
    with pytest.raises(ValueError, match="out of range"):
        dec_on.validate_attention_metadata(
            _meta(kv_lens=torch.tensor([64], dtype=torch.int32)), rows=4
        )
    with pytest.raises(ValueError, match="num_sparse_topk"):
        dec_on.validate_attention_metadata(_meta(num_sparse_topk=16), rows=4)
    with pytest.raises(ValueError, match=r"index_scales.*must be positive"):
        dec_on.validate_attention_metadata(_meta(kv_cache_manager=_KvMgr(index_scales=[0])), rows=4)
    with pytest.raises(ValueError, match="3D uint8"):
        dec_on.validate_attention_metadata(
            _meta(kv_cache_manager=_KvMgr(bad_fp8_buf=torch.zeros((4, 8, 64), dtype=torch.uint8))),
            rows=4,
        )
    with pytest.raises(ValueError, match="BF16 KV cache"):
        dec_on.validate_attention_metadata(_meta(kv_cache_manager=_KvMgr(fp8_on_mtp=True)), rows=4)
    with pytest.raises(ValueError, match=r"mamba_metadata\.state_indices"):
        dec_on.validate_attention_metadata(_meta(mamba_metadata=None), rows=4)


@pytest.mark.cpu_only
def test_mtp_draft_layer_attention_dp_zero_row_peer_active(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Idle ADP rank with active peers joins the MTP MoE collective without running attention."""
    from tensorrt_llm._torch.configs.mistral_5_flash import Mistral5FlashConfig
    from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash import decoder as dec_mod
    from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mtp import DraftLayer
    from tensorrt_llm.mapping import Mapping

    moe_calls: list[tuple[str, tuple[int, ...], list[int] | None]] = []

    class _MockCore:
        attn_dp = True
        w: dict[str, torch.Tensor] = {}

        def _dp_sizes(self, all_rank_num_tokens, rows: int) -> list[int]:
            assert rows == 0
            return list(all_rank_num_tokens)

        def _run_attention(self, *args, **kwargs):
            raise AssertionError("attention must not run on an idle 0-row ADP rank")

        def _run_moe(
            self,
            prefix: str,
            moe_in: torch.Tensor,
            shared_in: torch.Tensor,
            dp_sizes: list[int] | None,
        ) -> torch.Tensor:
            assert moe_in is shared_in
            moe_calls.append((prefix, tuple(moe_in.shape), dp_sizes))
            return moe_in

    draft = DraftLayer(_MockCore(), logits_processor=None)
    embed = torch.zeros((16, 32), dtype=torch.bfloat16)
    empty_ids = torch.empty((0,), dtype=torch.int32)
    empty_hidden = torch.empty((0, 32), dtype=torch.bfloat16)

    # Active peer on rank 1 -> idle rank 0 must call _run_moe("mtp_", ..., [0, 4]).
    out_active = draft(
        embed_tokens=embed,
        all_rank_num_tokens=[0, 4],
        input_ids=empty_ids,
        hidden_states=empty_hidden,
        attn_metadata=None,
    )
    assert out_active.shape == (0, 32)
    assert moe_calls == [("mtp_", (0, 32), [0, 4])]

    # No active peers -> idle rank skips MoE collective entirely.
    moe_calls.clear()
    out_idle = draft(
        embed_tokens=embed,
        all_rank_num_tokens=[0, 0],
        input_ids=empty_ids,
        hidden_states=empty_hidden,
        attn_metadata=None,
    )
    assert out_idle.shape == (0, 32)
    assert moe_calls == []

    # End-to-end check with a real Mistral5FlashDecoder (attn_dp=True) and mocked collectives.
    cfg = Mistral5FlashConfig(
        hidden_size=64,
        intermediate_size=128,
        vocab_size=256,
        hybrid_layer_pattern="-*E",
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=256,
        index_n_heads=8,
        index_head_dim=128,
        index_topk=8,
        gdp_num_heads=4,
        gdp_num_groups=2,
        gdp_head_dim=16,
        gdp_key_head_dim=16,
        gdp_num_householder=3,
        gdp_conv_kernel=4,
        n_routed_experts=4,
        num_experts_per_tok=2,
        moe_latent_size=32,
        moe_intermediate_size=64,
        n_shared_experts=1,
        moe_shared_expert_intermediate_size=64,
        mtp_num_hidden_layers=1,
        num_nextn_predict_layers=1,
        mtp_depth=1,
        vision_config=None,
    )
    mapping = Mapping(
        world_size=2,
        rank=0,
        gpus_per_node=2,
        tp_size=2,
        moe_ep_size=2,
        moe_tp_size=1,
        enable_attention_dp=True,
    )
    from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.ops.moe.mxfp4_clamped_relu2 import (
        pack_mxfp4_expert_weights,
    )

    decoder = Mistral5FlashDecoder(
        SimpleNamespace(
            pretrained_config=cfg,
            mapping=mapping,
            torch_dtype=torch.bfloat16,
            spec_config=SimpleNamespace(num_nextn_predict_layers=1),
        )
    )
    for key in ("mtp_router", "mtp_router_bias", "mtp_fc1_latent", "embed"):
        decoder.w[key].data.zero_()
    decoder.packed_experts["mtp_"] = pack_mxfp4_expert_weights(
        w1_u8=torch.zeros(
            (decoder.local_experts, cfg.moe_intermediate_size, cfg.moe_latent_size // 2),
            dtype=torch.uint8,
        ),
        w1_scale_u8=torch.full(
            (decoder.local_experts, cfg.moe_intermediate_size, cfg.moe_latent_size // 32),
            127,
            dtype=torch.uint8,
        ),
        w2_u8=torch.zeros(
            (decoder.local_experts, cfg.moe_latent_size, cfg.moe_intermediate_size // 2),
            dtype=torch.uint8,
        ),
        w2_scale_u8=torch.full(
            (decoder.local_experts, cfg.moe_latent_size, cfg.moe_intermediate_size // 32),
            127,
            dtype=torch.uint8,
        ),
        tp_rank=decoder.moe_tp_rank,
        tp_size=decoder.moe_tp_size,
    )
    collective_events: list[tuple[str, tuple[int, ...], list[int] | None]] = []

    def _fake_allgather(tensor: torch.Tensor, sizes: list[int] | None, tp_group, process_group):
        del tp_group, process_group
        collective_events.append(("allgather", tuple(tensor.shape), list(sizes) if sizes else None))
        total = sum(sizes) if sizes is not None else tensor.shape[0]
        return torch.zeros((total, tensor.shape[1]), dtype=tensor.dtype, device=tensor.device)

    def _fake_reducescatter(tensor: torch.Tensor, sizes: list[int] | None, tp_group, process_group):
        del tp_group, process_group
        collective_events.append(
            ("reducescatter", tuple(tensor.shape), list(sizes) if sizes else None)
        )
        local = sizes[0] if sizes is not None else tensor.shape[0]
        return torch.empty((local, tensor.shape[1]), dtype=tensor.dtype, device=tensor.device)

    monkeypatch.setattr(dec_mod, "allgather", _fake_allgather)
    monkeypatch.setattr(dec_mod, "reducescatter", _fake_reducescatter)

    real_draft = DraftLayer(decoder, logits_processor=None)
    empty_dec_hidden = torch.empty((0, cfg.hidden_size), dtype=torch.bfloat16)
    res = real_draft(
        embed_tokens=decoder.w["embed"],
        all_rank_num_tokens=[0, 3],
        input_ids=empty_ids,
        hidden_states=empty_dec_hidden,
        attn_metadata=None,
    )
    assert res.shape == (0, cfg.hidden_size)
    assert [ev[0] for ev in collective_events] == [
        "allgather",
        "allgather",
        "allgather",
        "reducescatter",
    ]
    assert all(ev[2] == [0, 3] for ev in collective_events)
