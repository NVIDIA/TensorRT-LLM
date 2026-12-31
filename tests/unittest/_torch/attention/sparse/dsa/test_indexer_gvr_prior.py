# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise prior-state ownership through the actual indexer forward path."""

from types import MethodType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from tensorrt_llm._torch.attention.backends.sparse.dsa.indexer import Indexer
from tensorrt_llm._torch.modules.top_k import _MAX_RADIX_BLOCKS_PER_ROW, TopK, TopKImplementation


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"),
        ),
    ],
)
def test_update_gvr_prior_from_prefill_uses_device_lengths(device: str) -> None:
    """Seed the last prefill row using lengths on the selections' device."""
    top_k = TopK(2, decode_implementation=TopKImplementation.CUTE_DSL_GVR, gvr_self_sampling=False)
    prefill_indices = torch.tensor([[0, 1], [2, 3], [4, 5]], dtype=torch.int32, device=device)
    prior_indices = torch.zeros(3, 2, dtype=torch.int32, device=device)

    # Production passes the device seq_lens twin so the row gather stays async.
    top_k.update_gvr_prior_from_prefill(
        prefill_indices,
        torch.tensor([2, 1], dtype=torch.int32, device=device),
        prior_indices,
        request_offset=1,
    )

    assert prior_indices.tolist() == [[0, 0], [2, 3], [4, 5]]
    assert top_k.needs_gvr_prior


@pytest.mark.parametrize(
    "implementation,self_sampling",
    [
        (TopKImplementation.CUDA_RADIX, False),
        (TopKImplementation.CUTE_DSL_RADIX, False),
        (TopKImplementation.CUTE_DSL_GVR, True),
        (TopKImplementation.CUTE_DSL_GVR, False),
    ],
)
@pytest.mark.parametrize("phase", ["prefill", "decode", "mixed", "split_prefill", "split_decode"])
@pytest.mark.parametrize("next_n", [1, 4])
def test_indexer_forward_uses_prior_only_for_temporal_gvr(
    implementation: TopKImplementation, self_sampling: bool, phase: str, next_n: int
) -> None:
    """Preserve prior ownership and pass the device lengths through each phase."""
    topk = 2
    top_k = TopK(topk, decode_implementation=implementation, gvr_self_sampling=self_sampling)
    num_contexts = 0 if phase == "decode" else 2
    num_generations = 0 if phase == "prefill" else 2
    num_ctx_tokens = 5 if num_contexts else 0
    num_gen_tokens = num_generations * next_n
    total_tokens = num_ctx_tokens + num_gen_tokens
    is_generation = {"split_prefill": False, "split_decode": True}.get(phase)
    has_prefill = num_contexts > 0 and is_generation is not True
    has_decode = num_generations > 0 and is_generation is not False
    input_tokens = (
        total_tokens
        if is_generation is None
        else (num_gen_tokens if is_generation else num_ctx_tokens)
    )
    cache_manager = SimpleNamespace(
        quant_block_size=128,
        layer_offsets={7: 1},
        get_indexer_k_cache_buffers=Mock(return_value=torch.empty(0)),
    )
    workspace = torch.zeros(4, dtype=torch.int32) if self_sampling and next_n == 4 else None
    metadata = SimpleNamespace(
        gvr_workspace=workspace,
        kv_cache_manager=cache_manager,
        num_contexts=num_contexts,
        num_generations=num_generations,
        num_ctx_tokens=num_ctx_tokens,
        num_tokens=total_tokens,
        seq_lens=torch.tensor(([2, 3] if num_contexts else []) + [next_n] * num_generations),
        cuda_graph_buffers={},
        is_cuda_graph=False,
        is_ragged_verify=False,
        ragged_row_kv_lens=Mock(return_value=None),
        get_empty=lambda buffers, shape, **kwargs: torch.full(shape, -1, dtype=torch.int32),
        skip_indexer_for_ctx_reqs=False,
        skip_indexer_for_gen_reqs=False,
        indexer_prefill_chunks=None,
        num_ctx_kv_tokens=16,
        cu_seqlen_ks=torch.zeros(num_ctx_tokens, dtype=torch.int32),
        cu_seqlen_ke=torch.full((num_ctx_tokens,), 16, dtype=torch.int32),
        use_expanded_buffers_for_mtp=False,
        kv_lens_cuda_2d=torch.full((num_generations, next_n), 16, dtype=torch.int32),
        indexer_k_cache_block_offsets=torch.empty((num_contexts + num_generations, 1)),
        scheduler_metadata_buffer=None,
        scheduler_metadata_buffer_full_next_n=None,
        get_indexer_max_seq_len=lambda: 524288 if workspace is not None else 16,
        kv_lens_cuda_runtime=torch.full((num_contexts + num_generations,), 16),
        gen_indexer_kv_lens_cuda_runtime=torch.full((num_generations,), 16),
        kv_lens_row_reorder=None,
        # The native CUDA Radix decode path asserts the caller-owned aux
        # workspaces are present before handing them to TopK.
        radix_aux_indices=torch.empty(
            (num_generations or 1, _MAX_RADIX_BLOCKS_PER_ROW, topk), dtype=torch.int32
        ),
        radix_aux_logits=torch.empty(
            (num_generations or 1, _MAX_RADIX_BLOCKS_PER_ROW, topk), dtype=torch.float32
        ),
    )
    # Keep distinct storage so the caller test catches use of the host twin.
    metadata.seq_lens_cuda = metadata.seq_lens.clone()
    # Radix fallback and self-sampling deliberately have no prior attribute.
    # The raw heuristic option remains True, as in the SM107 failure.
    if top_k.needs_gvr_prior:
        metadata.gvr_prior_indices = torch.full(
            (2, num_contexts + num_generations, topk), -99, dtype=torch.int32
        )

    def logits(q: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
        return torch.ones((q.shape[0], 16))

    def selections(rows: int) -> torch.Tensor:
        return torch.arange(rows * topk, dtype=torch.int32).reshape(rows, topk)

    def decode(
        scores: torch.Tensor,
        sequence_lengths: torch.Tensor,
        scan_lengths: torch.Tensor,
        row_kv_lens: torch.Tensor | None,
        output: torch.Tensor,
        n: int,
        max_seq_len: int,
        extra: dict[str, torch.Tensor | bool | None] | None,
        radix_aux_indices: torch.Tensor | None,
        radix_aux_logits: torch.Tensor | None,
    ) -> torch.Tensor:
        if top_k.needs_gvr_prior:
            assert extra is not None
            prior = extra["gvr_prior_indices"]
            assert isinstance(prior, torch.Tensor)
            assert prior.shape == (num_generations, topk)
            assert prior.data_ptr() == metadata.gvr_prior_indices[1].data_ptr()
            assert torch.all(prior == -99)
        elif workspace is not None:
            assert extra is not None
            assert extra["gvr_workspace"] is workspace
            assert extra["gvr_adaptive_split"] is True
            assert "gvr_prior_indices" not in extra
        else:
            assert extra is None
        assert row_kv_lens is None
        assert n == next_n
        output.copy_(selections(num_gen_tokens))
        return output

    def prefill(
        scores: torch.Tensor,
        starts: torch.Tensor,
        ends: torch.Tensor,
        output: torch.Tensor,
        k: int,
    ) -> None:
        output.copy_(selections(num_ctx_tokens))

    indexer = SimpleNamespace(
        top_k=top_k,
        index_topk=topk,
        layer_idx=7,
        _enable_heuristic_topk=True,
        _use_self_sampling_topk=self_sampling,
        # The GVR emission closed loop has its own coverage; this test only
        # pins prior ownership, so keep emission off.
        use_gvr_emission=False,
        mtp_index_share=False,
        use_fp4=False,
        use_cute_dsl_paged_mqa_logits=False,
        _call_mqa_logits=logits,
        _call_paged_mqa_logits=Mock(return_value=torch.ones((num_gen_tokens, 16))),
        aux_stream=None,
    )
    indexer.forward_prepared = MethodType(Indexer.forward_prepared, indexer)
    indexer._copy_reused_topk = MethodType(Indexer._copy_reused_topk, indexer)
    indexer._fill_decode_topk = MethodType(Indexer._fill_decode_topk, indexer)
    indexer._store_mtp_shared_rows = MethodType(Indexer._store_mtp_shared_rows, indexer)
    with (
        patch.object(
            top_k, "update_gvr_prior_from_prefill", wraps=top_k.update_gvr_prior_from_prefill
        ) as seed_call,
        patch.object(top_k, "_forward_decode", side_effect=decode) as decode_call,
        patch.object(torch.ops.trtllm, "indexer_topk_prefill", side_effect=prefill),
    ):
        result = Indexer.sparse_attn_indexer(
            indexer,
            metadata,
            torch.empty((input_tokens, 2)),
            torch.empty((input_tokens, 1, 2)),
            torch.empty((16, 2)),
            torch.empty(16),
            torch.empty(input_tokens),
            is_generation=is_generation,
        )
    assert decode_call.call_count == int(has_decode)
    # The indexer seeds unconditionally after prefill; TopK itself is the one
    # that drops the update when the implementation keeps no prior, so the call
    # count tracks prefill alone and the prior contents assert the ownership.
    assert seed_call.call_count == int(has_prefill)
    if seed_call.called:
        assert seed_call.call_args.args[1].data_ptr() == metadata.seq_lens_cuda.data_ptr()
    token_offset = num_ctx_tokens if is_generation is None else 0
    if has_prefill:
        torch.testing.assert_close(result[:num_ctx_tokens], selections(num_ctx_tokens))
    if has_decode:
        torch.testing.assert_close(result[token_offset:], selections(num_gen_tokens))
    if top_k.needs_gvr_prior:
        expected = torch.full_like(metadata.gvr_prior_indices, -99)
        if has_prefill:
            expected[1, num_generations:] = selections(num_ctx_tokens)[[1, 4]]
        if has_decode:
            expected[1, :num_generations] = selections(num_gen_tokens)[next_n - 1 :: next_n]
        torch.testing.assert_close(metadata.gvr_prior_indices, expected)


@pytest.mark.parametrize("batch_size", [1, 8])
@pytest.mark.parametrize("next_n", [1, 4])
@pytest.mark.parametrize("score_width", [8192, 262144])
def test_self_sampling_gpu_exactness_and_graph_replay(
    batch_size: int, next_n: int, score_width: int
) -> None:
    from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
    from tensorrt_llm._utils import get_sm_version

    if (
        not torch.cuda.is_available()
        or not IS_CUTLASS_DSL_AVAILABLE
        or get_sm_version() not in (100, 103, 107)
    ):
        pytest.skip("Self-sampling GVR requires datacenter Blackwell or Rubin and CuTe DSL")

    topk = 512
    compress_ratio = 4
    rows = batch_size * next_n
    generator = torch.Generator(device="cuda").manual_seed(42)
    scores = torch.randn((rows, score_width), generator=generator, device="cuda")
    lengths = score_width * compress_ratio - 68 * torch.arange(
        batch_size, dtype=torch.int32, device="cuda"
    )
    row_ids = torch.arange(rows, device="cuda")
    valid_columns = (lengths[row_ids // next_n] - next_n + row_ids % next_n + 1) // compress_ratio
    valid = torch.arange(score_width, device="cuda")[None, :] < valid_columns[:, None]
    # Invalid tail values must never enter the result.
    scores.masked_fill_(~valid, 1.0e6)
    output = torch.empty((rows, topk), dtype=torch.int32, device="cuda")
    top_k = TopK(
        topk,
        decode_implementation=TopKImplementation.CUTE_DSL_GVR,
        compress_ratio=compress_ratio,
        gvr_self_sampling=True,
    )
    assert not top_k.needs_gvr_prior

    def run() -> None:
        top_k(
            scores,
            output,
            is_prefill=False,
            sequence_lengths=lengths,
            scan_lengths=lengths // compress_ratio,
            next_n=next_n,
            max_seq_len=score_width,
        )

    def check_result() -> None:
        assert torch.all((output >= 0) & (output < valid_columns[:, None]))
        sorted_indices = output.sort(dim=-1).values
        assert torch.all(sorted_indices[:, 1:] != sorted_indices[:, :-1])
        actual = scores.gather(1, output.long()).sort(dim=-1, descending=True).values
        expected = scores.masked_fill(~valid, float("-inf")).topk(topk, dim=-1).values
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    run()
    torch.cuda.synchronize()
    check_result()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    output.fill_(-1)
    graph.replay()
    torch.cuda.synchronize()
    check_result()


@pytest.mark.parametrize(
    "case",
    [
        "fused_done",
        "fused_not_done",
        "helix",
        "shared_topk",
        "offload",
        "mixed_precision",
        "ragged_verify",
        "mtp_share",
        "context_only",
        "temporal_gvr",
    ],
)
def test_dsa_predict_fuses_gvr_remap_and_guards_unsafe_paths(case: str) -> None:
    """Fuse page-table remap in DSA decode only when safe, and fall back if not completed."""
    from tensorrt_llm._torch.attention.backends.interface import AttentionInputType
    from tensorrt_llm._torch.attention.backends.sparse.dsa.backend import DSATrtllmAttention
    from tensorrt_llm._torch.attention.backends.sparse.dsa.metadata import (
        DSAtrtllmAttentionMetadata,
    )

    is_gen = case != "context_only"
    req_idx_gen = torch.tensor([0, 1], dtype=torch.int32)
    block_table_gen = torch.tensor([[3, 5], [7, 9]], dtype=torch.int32)
    # Non-square (2 x 3) indices catch accidental row/width swaps in single-layer fallback.
    fused_out = torch.tensor([[100, 101, 102], [200, 201, 202]], dtype=torch.int32)
    remapped_out = torch.tensor([[300, 301, 302], [400, 401, 402]], dtype=torch.int32)
    offload_out = torch.tensor([[500, 501, 502], [600, 601, 602]], dtype=torch.int32)
    seen_remap: list[dict | None] = []

    if case == "helix":
        # Mirror kimi_k31 Helix wrapper signature, which does not accept gvr_remap.
        def _forward_from_projected(_md, _q, _inter, is_generation=None):
            seen_remap.append(None)
            return fused_out
    else:

        def _forward_from_projected(_md, _q, _inter, is_generation=None, gvr_remap=None):
            seen_remap.append(gvr_remap)
            if gvr_remap is not None and case == "fused_done":
                gvr_remap["done"] = True
            return fused_out

    top_k = TopK(
        3,
        decode_implementation=TopKImplementation.CUTE_DSL_GVR,
        gvr_self_sampling=(case != "temporal_gvr"),
    )
    kv_manager = SimpleNamespace(
        tokens_per_block=64,
        get_primary_pool=lambda _layer: torch.empty(1, dtype=torch.bfloat16),
        get_primary_pool_page_index_params=Mock(return_value=(3, 2)),
        mixed_precision_low_dtype=torch.bfloat16,
        mixed_precision_high_dtype=torch.bfloat16,
    )
    metadata = SimpleNamespace(
        kv_cache_manager=kv_manager,
        num_ctx_tokens=0 if is_gen else 2,
        num_tokens=2,
        num_generations=2 if is_gen else 0,
        shared_topk_indices=(
            torch.zeros((2, 3), dtype=torch.int32) if case == "shared_topk" else None
        ),
        enable_helix=(case == "helix"),
        skip_shared_topk_copy=Mock(return_value=False),
        has_mixed_precision_high_rows=(case == "mixed_precision"),
        is_ragged_verify=(case == "ragged_verify"),
        skip_indexer_for_gen_reqs=False,
        in_mtp_draft_loop=(case == "mtp_share"),
        req_idx_per_token=req_idx_gen,
        _ensure_pool_view_cached=Mock(),
        _cached_tokens_per_block=64,
        _cached_req_idx_gen=req_idx_gen,
        _cached_block_table_gen=block_table_gen,
        nvfp4_mla_context_fp8_scratch=None,
        enable_gvr_topk=True,
        use_self_sampling_topk=True,
        sparse_mla_topk=2048,
        _use_self_sampling_topk=True,
        _indexer_top_k=2048,
        _indexer_compress_ratio=1,
        get_indexer_max_seq_len=Mock(return_value=131072),
        sparse_metadata_params=SimpleNamespace(
            use_cute_dsl_paged_mqa_logits=True,
            enable_kv_cache_offload=(case == "offload"),
        ),
        use_cute_dsl_paged_mqa_logits=True,
        num_sms=148,
        gvr_workspace=None,
    )
    use_real_remap = case in ("fused_done", "fused_not_done")
    backend = SimpleNamespace(
        indexer=SimpleNamespace(
            top_k=top_k,
            _use_self_sampling_topk=True,
            mtp_index_share=(case == "mtp_share"),
            forward_from_projected=_forward_from_projected,
        ),
        get_local_layer_idx=Mock(return_value=5),
        sparse_params=SimpleNamespace(enable_kv_cache_offload=(case == "offload")),
        _remap_topk_to_global=(
            (lambda *a, **kw: DSATrtllmAttention._remap_topk_to_global(backend, *a, **kw))
            if use_real_remap
            else Mock(return_value=remapped_out)
        ),
        _sparse_offload_arena_indices=Mock(return_value=offload_out),
    )

    fwd_args = SimpleNamespace(
        attention_input_type=(
            AttentionInputType.generation_only if is_gen else AttentionInputType.context_only
        ),
        sparse_backend_args=SimpleNamespace(indexer_intermediates=[]),
    )
    with (
        patch(
            "tensorrt_llm._torch.attention.backends.sparse.dsa.backend.mixed_precision_high_row_indices",
            return_value=remapped_out,
        ),
        patch(
            "tensorrt_llm._torch.attention.backends.sparse.dsa.backend._GROUP_REMAP",
            False,
        ),
        patch(
            "tensorrt_llm._torch.attention.backends.sparse.dsa.backend.transform_local_topk_and_prepare_pool_view",
            return_value=(remapped_out, None),
        ) as legacy_transform,
        patch.object(
            torch.ops.trtllm, "convert_req_index_to_global", return_value=remapped_out
        ) as native_convert,
    ):
        out, extra = DSATrtllmAttention.sparse_attn_predict(
            backend,
            torch.empty((2, 1)),
            None,
            metadata,
            fwd_args,
        )

    assert extra is None
    if case in ("fused_done", "fused_not_done"):
        assert len(seen_remap) == 1 and seen_remap[0] is not None
        rm = seen_remap[0]
        assert rm["req_id"] is req_idx_gen
        assert rm["block_table"] is block_table_gen
        assert rm["block_size"] == 64
        assert rm["stride_factor"] == 192
        assert rm["layer_id"] == 2
        assert rm["fused_only"] is True
        assert metadata._ensure_pool_view_cached.call_count == 1
        kv_manager.get_primary_pool_page_index_params.assert_called_once_with(5)
        legacy_transform.assert_not_called()
        if case == "fused_done":
            native_convert.assert_not_called()
            assert out is fused_out
        else:
            native_convert.assert_called_once_with(
                req_idx_gen, block_table_gen, fused_out, 64, 3, 192, 2
            )
            assert native_convert.call_args.args[2] is fused_out
            assert out is remapped_out
    elif case == "offload":
        assert seen_remap == [None]
        backend._sparse_offload_arena_indices.assert_called_once_with(fused_out, metadata, fwd_args)
        assert backend._sparse_offload_arena_indices.call_args.args[0] is fused_out
        assert out is offload_out
    else:
        assert seen_remap == [None]
        backend._remap_topk_to_global.assert_called_once_with(fused_out, metadata, is_gen)
        assert backend._remap_topk_to_global.call_args.args[0] is fused_out
        if case == "shared_topk":
            assert torch.equal(metadata.shared_topk_indices, fused_out)
        assert out is remapped_out

    # Verify warmup_selfsampling_topk also warms fused remap when safe and skips Helix.
    if case in ("fused_done", "helix", "shared_topk", "offload"):
        ss_host = "tensorrt_llm._torch.kernels.blackwell.top_k.gvr_topk_decode_self_sampling_host"
        with (
            patch(
                "tensorrt_llm._torch.attention.backends.sparse.dsa.metadata.IS_CUTLASS_DSL_AVAILABLE",
                True,
            ),
            patch(
                "tensorrt_llm._torch.attention.backends.sparse.dsa.metadata.get_sm_version",
                return_value=100,
            ),
            patch(f"{ss_host}.warmup_prefill"),
            patch(f"{ss_host}.warmup_varlen") as warmup_varlen,
        ):
            DSAtrtllmAttentionMetadata.warmup_selfsampling_topk(
                metadata, next_n=8, batch_sizes=[12]
            )
        remap_calls = [c for c in warmup_varlen.call_args_list if "remap_block_size" in c.kwargs]
        if case == "fused_done":
            assert len(remap_calls) == 1
            assert remap_calls[0].kwargs["remap_block_size"] == 64
        else:
            assert len(remap_calls) == 0
        assert warmup_varlen.call_count == len(remap_calls) + 1
        # <= 256K never opts into adaptive_split.
        assert all("adaptive_split" not in c.kwargs for c in warmup_varlen.call_args_list)


def test_indexer_forward_from_projected_csa2_and_dsa_fused_remap() -> None:
    """Omitting gvr_remap keeps CSA2 inherited calls working; real DSA wrapper forwards identity."""
    from tensorrt_llm._torch.attention.backends.interface import AttentionInputType
    from tensorrt_llm._torch.attention.backends.sparse.dsa.backend import DSATrtllmAttention
    from tensorrt_llm._torch.attention.backends.sparse.dsa.indexer import Indexer
    from tensorrt_llm._torch.attention.backends.sparse.dsa.metadata import (
        DSAtrtllmAttentionMetadata,
    )

    q_fp8 = torch.zeros((2, 4))
    k_fp8 = torch.zeros((2, 4))
    k_scale = torch.zeros((2,))
    weights = torch.zeros((2, 1))
    q_scale = torch.zeros((2,))
    intermediates = [q_fp8, k_fp8, k_scale, weights, q_scale]
    hidden = torch.zeros((2, 4))

    # Subclass like CSA2Indexer whose sparse_attn_indexer does not accept gvr_remap.
    csa2_seen: list[tuple] = []

    class _CSA2Like(Indexer):
        def __init__(self):
            pass

        def sparse_attn_indexer(
            self,
            metadata,
            hidden_states,
            q_fp8,
            k_fp8,
            k_scale,
            weights,
            q_scale=None,
            is_generation=None,
        ):
            csa2_seen.append((is_generation, q_fp8.shape[0]))
            return torch.zeros((q_fp8.shape[0], 3), dtype=torch.int32)

    csa2_md = SimpleNamespace(num_ctx_tokens=0, num_tokens=2)
    csa2_out = _CSA2Like().forward_from_projected(csa2_md, hidden, intermediates)
    assert csa2_out.shape == (2, 3)
    assert csa2_seen == [(None, 2)]

    # Real Indexer.forward_from_projected under DSATrtllmAttention forwards the exact descriptor.
    req_idx_gen = torch.tensor([0, 1], dtype=torch.int32)
    block_table_gen = torch.tensor([[3, 5], [7, 9]], dtype=torch.int32)
    fused_out = torch.tensor([[10, 11, 12], [20, 21, 22]], dtype=torch.int32)
    seen_desc: list[dict | None] = []

    class _RealWrapperIndexer(Indexer):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self._use_self_sampling_topk = True
            self.mtp_index_share = False
            self.top_k = TopK(
                3, decode_implementation=TopKImplementation.CUTE_DSL_GVR, gvr_self_sampling=True
            )

        def sparse_attn_indexer(
            self,
            metadata,
            hidden_states,
            q_fp8,
            k_fp8,
            k_scale,
            weights,
            q_scale=None,
            is_generation=None,
            gvr_remap=None,
        ):
            seen_desc.append(gvr_remap)
            assert gvr_remap is not None
            gvr_remap["done"] = True
            return fused_out

    kv_manager = SimpleNamespace(
        tokens_per_block=64,
        get_primary_pool=lambda _layer: torch.empty(1, dtype=torch.bfloat16),
        get_primary_pool_page_index_params=Mock(return_value=(3, 2)),
        mixed_precision_low_dtype=torch.bfloat16,
        mixed_precision_high_dtype=torch.bfloat16,
    )
    metadata = SimpleNamespace(
        kv_cache_manager=kv_manager,
        num_ctx_tokens=0,
        num_tokens=2,
        num_generations=2,
        shared_topk_indices=None,
        enable_helix=False,
        has_mixed_precision_high_rows=False,
        is_ragged_verify=False,
        skip_indexer_for_gen_reqs=False,
        in_mtp_draft_loop=False,
        _ensure_pool_view_cached=Mock(),
        _cached_tokens_per_block=64,
        _cached_req_idx_gen=req_idx_gen,
        _cached_block_table_gen=block_table_gen,
        enable_gvr_topk=True,
        use_self_sampling_topk=True,
        sparse_mla_topk=2048,
        _indexer_compress_ratio=1,
        get_indexer_max_seq_len=Mock(return_value=524288),
        sparse_metadata_params=SimpleNamespace(
            use_cute_dsl_paged_mqa_logits=True, enable_kv_cache_offload=False
        ),
        use_cute_dsl_paged_mqa_logits=True,
        gvr_workspace=torch.zeros(4, dtype=torch.int32),
    )
    backend = SimpleNamespace(
        indexer=_RealWrapperIndexer(),
        get_local_layer_idx=Mock(return_value=5),
        sparse_params=SimpleNamespace(enable_kv_cache_offload=False),
        _remap_topk_to_global=Mock(),
    )
    fwd_args = SimpleNamespace(
        attention_input_type=AttentionInputType.generation_only,
        sparse_backend_args=SimpleNamespace(indexer_intermediates=intermediates),
    )
    out, extra = DSATrtllmAttention.sparse_attn_predict(backend, hidden, None, metadata, fwd_args)
    assert extra is None
    assert out is fused_out
    assert len(seen_desc) == 1 and seen_desc[0] is not None
    assert seen_desc[0]["req_id"] is req_idx_gen
    assert seen_desc[0]["block_table"] is block_table_gen
    assert seen_desc[0]["done"] is True
    kv_manager.get_primary_pool_page_index_params.assert_called_once_with(5)
    backend._remap_topk_to_global.assert_not_called()

    # >256K warmup passes explicit adaptive_split=True.
    ss_host = "tensorrt_llm._torch.kernels.blackwell.top_k.gvr_topk_decode_self_sampling_host"
    with (
        patch(
            "tensorrt_llm._torch.attention.backends.sparse.dsa.metadata.IS_CUTLASS_DSL_AVAILABLE",
            True,
        ),
        patch(
            "tensorrt_llm._torch.attention.backends.sparse.dsa.metadata.get_sm_version",
            return_value=100,
        ),
        patch(f"{ss_host}.warmup_prefill"),
        patch(f"{ss_host}.warmup_varlen") as warmup_varlen,
    ):
        DSAtrtllmAttentionMetadata.warmup_selfsampling_topk(metadata, next_n=8, batch_sizes=[12])
    assert len(warmup_varlen.call_args_list) == 2
    assert all(c.kwargs.get("adaptive_split") is True for c in warmup_varlen.call_args_list)
