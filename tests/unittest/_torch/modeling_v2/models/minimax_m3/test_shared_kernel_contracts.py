# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from contextlib import nullcontext
from unittest.mock import Mock

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.native import family_ops


@pytest.mark.cpu_only
@pytest.mark.parametrize("qlen", [1, 2])
@pytest.mark.parametrize("own_reducer", [False, True])
def test_full_context_plan_runs_primts_runtime_contract_on_cpu(
    monkeypatch: pytest.MonkeyPatch,
    qlen: int,
    own_reducer: bool,
) -> None:
    """Exercise plan construction and runtime operands without CUDA kernels."""
    from tensorrt_llm._torch.attention.backends.prims_ts import decode as tsdec
    from tensorrt_llm._torch.attention.backends.prims_ts.kernels.fmha_decode import (
        fmha_decode_config,
    )
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp2.ops import (
        m3_fullctx_decode,
    )

    def compiled_main(
        query: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        key_scales: torch.Tensor | None,
        value_scales: torch.Tensor | None,
        output: torch.Tensor,
        *runtime_args: object,
    ) -> None:
        """Stand in for the compiled attention kernel."""
        assert query.is_contiguous()
        assert query.shape == (qlen, plan.GEOMETRY.heads, plan.GEOMETRY.head_dim)
        torch.testing.assert_close(query.float(), expected_query, rtol=0, atol=0)
        output.fill_(1.0)

    def compiled_reducer(output: torch.Tensor, *runtime_args: object) -> None:
        """Make the standalone reducer's output observable."""
        assert not own_reducer
        output.add_(2.0)

    def owned_reducer(
        partial_o: torch.Tensor,
        partial_stats: torch.Tensor,
        reducer_sequence_lengths: torch.Tensor,
        output: torch.Tensor,
        *reducer_args: object,
    ) -> None:
        """Require the plan's split-buffer storage and layout at the native merge."""
        assert own_reducer
        torch.testing.assert_close(reducer_sequence_lengths, sequence_lengths, rtol=0, atol=0)
        assert reducer_args == (
            plan.qlen,
            plan.q_tokens_per_cta,
            plan.tile_kv,
            plan.insts_kv,
            plan.causal,
            plan.pdl,
        )
        for actual_buffer, workspace_buffer in (
            (partial_o, plan.workspace.partial_o),
            (partial_stats, plan.workspace.partial_stats),
        ):
            assert actual_buffer.data_ptr() == workspace_buffer.data_ptr()
            assert actual_buffer.shape == workspace_buffer.shape
            assert actual_buffer.stride() == workspace_buffer.stride()
        output.fill_(3.0)

    main_kernel = Mock(side_effect=compiled_main)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(
        fmha_decode_config, "get_max_active_clusters_for_cluster_size", lambda cluster_size: 1
    )
    monkeypatch.setattr(tsdec, "_get_compiled_decode", lambda spec: (main_kernel, compiled_reducer))
    monkeypatch.setattr(
        family_ops(), "minimax_m3_sm107_tp2_fullctx_reduce", owned_reducer, raising=False
    )
    plan = m3_fullctx_decode.FullCtxPlan(
        torch.device("cpu", 0),
        qlen=qlen,
        nreq=1,
        max_kv_len=1 << 20,
        recipe={
            "splits": 2,
            "config": {"tile_size_q": 32, "groups_tokens_heads_q": True} if qlen > 1 else {},
        },
        own_reducer=own_reducer,
        pdl=False,
    )
    geometry = plan.GEOMETRY
    assert plan.tile_kv != plan.insts_kv
    finite_value_bits = torch.cat(
        (torch.arange(1, 127, dtype=torch.uint8), torch.arange(129, 255, dtype=torch.uint8))
    )
    head_offsets = torch.arange(2 * geometry.heads).unsqueeze(-1)
    feature_offsets = torch.arange(geometry.head_dim)
    query_bits = finite_value_bits[(head_offsets + feature_offsets) % finite_value_bits.numel()]
    token_sign_bits = torch.arange(qlen, dtype=torch.uint8).view(-1, 1, 1) * 128
    query_values = (query_bits.unsqueeze(0) ^ token_sign_bits).view(torch.float8_e4m3fn)
    query = query_values[:, ::2]
    expected_query = query.float().clone()
    key_pages = torch.zeros(1, geometry.kv_heads, geometry.page, geometry.head_dim).to(
        torch.float8_e4m3fn
    )
    value_pages = torch.zeros_like(key_pages)
    block_table = torch.zeros(1, 1, dtype=torch.int32)
    sequence_lengths = torch.tensor([geometry.page], dtype=torch.int32)
    output = torch.zeros(query.shape, dtype=torch.bfloat16)

    plan.run(query, key_pages, value_pages, block_table, sequence_lengths, 1.0, output)

    main_kernel.assert_called()
    torch.testing.assert_close(output, torch.full_like(output, 3.0))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA binding validation required")
@pytest.mark.parametrize("geometry", [(0, 64, 1), (1, 0, 1), (1, 64, 0), (1 << 32, 64, 1)])
@pytest.mark.parametrize("tp", [2, 4, 8])
def test_full_context_reduce_rejects_invalid_geometry(geometry, tp):
    partial = torch.zeros(1, 1, 1, 1, 128, device="cuda", dtype=torch.bfloat16)
    stats = torch.zeros(1, 1, 1, 1, device="cuda")
    lens = torch.ones(1, device="cuda", dtype=torch.int32)
    out = torch.empty(1, 128, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="producer geometry"):
        prefix = "sm107_tp2" if tp == 2 else f"sm107tp{tp}"
        getattr(family_ops(), f"minimax_m3_{prefix}_fullctx_reduce")(
            partial, stats, lens, out, 1, *geometry, True, False
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA binding validation required")
@pytest.mark.parametrize(
    "undersized", ["src_new", "slots", "ids", "draft_ids", "pos_off", "kv_off"]
)
# The one-warp form is registered at TP8 only (the oracle of the in-kernel tail the TP8 draft step runs).
@pytest.mark.parametrize("tp,one_warp", [(4, False), (8, False), (8, True)])
def test_fold_tail_rejects_undersized_buffers(one_warp, undersized, tp):
    def ints(*shape):
        return torch.zeros(*shape, device="cuda", dtype=torch.int32)

    args = dict(
        ctrl=ints(1),
        slots=torch.arange(2, device="cuda", dtype=torch.int64),
        rows=2,
        src_new=ints(2, 1),
        dst_new=ints(2, 1),
        src_next=ints(2, 2),
        dst_next=ints(2, 2),
        src_draft=ints(2, 1),
        dst_draft=ints(2, 1),
        src_lens=ints(2),
        dst_lens=ints(2),
        ids=ints(4),
        draft_ids=ints(2),
        pos_off=ints(4),
        kv_off=ints(2),
        tokens_per_step=2,
    )
    args[undersized] = args[undersized][:1]
    suffix = "_one_warp" if one_warp else ""
    op = getattr(family_ops(), f"minimax_m3_sm107_tp{tp}_fold_tail{suffix}")
    with pytest.raises(RuntimeError, match="must hold rows|staging outputs"):
        op(**args)
