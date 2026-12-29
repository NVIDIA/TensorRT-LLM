# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CSA2 module, configuration, checkpoint projections and native compressor contracts."""

from __future__ import annotations

import weakref
from collections import Counter
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import pytest
import torch
import torch.nn.functional as F
from pydantic import TypeAdapter
from torch import nn
from utils.util import skip_blackwell_geforce

from tensorrt_llm._torch.attention.backends.sparse.csa2.backend import _fused_context_supported
from tensorrt_llm._torch.attention.backends.sparse.csa2.cache_manager import CSA2CacheManager
from tensorrt_llm._torch.attention.backends.sparse.csa2.params import (
    CSA2Layout,
    CSA2Mode,
    CSA2Params,
    csa2_prims_ts_unsupported_reason,
    resolve_swa_cache_format,
    select_csa2_backend,
)
from tensorrt_llm._torch.attention.backends.sparse.csa2.quantization import (
    read_index_rows,
    row_bytes,
)
from tensorrt_llm._torch.attention.backends.sparse.csa2.weights import load_attention_weights
from tensorrt_llm._torch.attention.backends.sparse.registry import get_sparse_attn_kv_cache_manager
from tensorrt_llm._torch.utils import MxFp8QuantizedTensor
from tensorrt_llm.llmapi.llm_args import CSA2SparseAttentionConfig, SparseAttentionConfig

from ._utils import (
    _assert_fp8_close,
    _precompile_csa2_plans,
    _prims_ts_precompile_worker_budget,
    _selected_module_params,
)

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.backends.interface import (
        AttentionForwardArgs,
        AttentionInputType,
    )
    from tensorrt_llm._torch.attention.backends.sparse.csa2.backend import CSA2TrtllmAttention
    from tensorrt_llm._torch.attention.backends.sparse.csa2.module import DeepseekV41Attention
    from tensorrt_llm._torch.distributed import AllReduceStrategy
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest
    from tensorrt_llm.mapping import Mapping

skip_pre_blackwell = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() < (10, 0),
    reason="This test requires Blackwell or newer",
)
skip_no_fused_context = pytest.mark.skipif(
    not torch.cuda.is_available() or not _fused_context_supported(torch.cuda.current_device()),
    reason="The fused CSA2 context kernel requires an SM100-family GPU",
)


@pytest.fixture(scope="module", autouse=True)
def _precompile_module_prims_ts_kernels(request: pytest.FixtureRequest) -> None:
    if _prims_ts_precompile_worker_budget() < 2:
        return
    selected = _selected_module_params(request)
    plans: list[tuple[int, int, dict[str, object], bool]] = []
    if any(
        params.get("implementation") == "prims_ts"
        for params in selected.get("test_module_composed_flash_helper", ())
    ):
        for main_fmt in ("main", "main_fp8"):
            plans.append(
                (
                    8,
                    8,
                    dict(
                        max_extra_topk=2,
                        swa_cache_format="swa",
                        main_cache_format=main_fmt,
                        valid_prefix=True,
                        raw_selections=False,
                    ),
                    False,
                )
            )
        plans.append(
            (
                8,
                8,
                dict(
                    max_extra_topk=2,
                    swa_cache_format="swa",
                    valid_prefix=False,
                    raw_selections=True,
                ),
                False,
            )
        )
    if (
        any(
            params.get("implementation") == "prims_ts"
            for params in selected.get("test_module_ordinary_fp8_publication_and_attention", ())
        )
        or "test_prims_ts_decode_unit_scale_query_matches_bf16" in selected
    ):
        for main_fmt in ("main", "main_fp8"):
            plans.append(
                (
                    8,
                    8,
                    dict(
                        max_extra_topk=2,
                        swa_cache_format="swa_fp8",
                        main_cache_format=main_fmt,
                        valid_prefix=True,
                        raw_selections=False,
                    ),
                    False,
                )
            )
        plans.append(
            (
                8,
                8,
                dict(
                    max_extra_topk=2,
                    swa_cache_format="swa_fp8",
                    valid_prefix=False,
                    raw_selections=True,
                ),
                False,
            )
        )
    if "test_prims_ts_early_selection_resolves_swa_slots_first" in selected:
        for raw in (False, True):
            plans.append(
                (
                    8,
                    8,
                    dict(
                        max_extra_topk=0,
                        swa_cache_format="swa_fp8",
                        valid_prefix=not raw,
                        raw_selections=raw,
                    ),
                    False,
                )
            )
    if "test_prims_ts_context_reads_projected_unit_scale_query" in selected:
        plans.append(
            (
                8192,
                64,
                dict(max_extra_topk=0, swa_cache_format="swa", valid_prefix=True, output_groups=8),
                False,
            )
        )
        plans.append(
            (
                8192,
                64,
                dict(
                    max_extra_topk=512,
                    swa_cache_format="swa",
                    main_cache_format="main_fp8",
                    valid_prefix=True,
                    output_groups=8,
                ),
                False,
            )
        )
    if "test_prims_ts_context_offers_mxfp8_output_only_to_plans_that_write_it" in selected:
        plans.append(
            (8192, 16, dict(max_extra_topk=0, swa_cache_format="swa", valid_prefix=True), False)
        )
        plans.append(
            (
                8192,
                16,
                dict(
                    max_extra_topk=512,
                    swa_cache_format="swa",
                    main_cache_format="main_fp8",
                    valid_prefix=True,
                ),
                False,
            )
        )
    if (
        "test_prims_ts_context_runs_fused_kernel" in selected
        or "test_prims_ts_reuse_layer_reads_its_owners_main_bank" in selected
    ):
        plans.append(
            (
                8192,
                64,
                dict(
                    max_extra_topk=0,
                    swa_cache_format="swa_fp8",
                    valid_prefix=True,
                    output_groups=8,
                ),
                False,
            )
        )
        plans.append(
            (
                8192,
                64,
                dict(
                    max_extra_topk=512,
                    swa_cache_format="swa_fp8",
                    main_cache_format="main_fp8",
                    valid_prefix=True,
                    output_groups=8,
                ),
                False,
            )
        )
    _precompile_csa2_plans(plans)


def _rotate(x, positions, cos_sin, inverse=False):
    values = x.float().clone()
    rope_dim = cos_sin.shape[-1] * 2
    cos = cos_sin[positions.long(), 0].unsqueeze(1)
    sin = cos_sin[positions.long(), 1].unsqueeze(1)
    if inverse:
        sin = -sin
    even = values[..., -rope_dim::2].clone()
    odd = values[..., -rope_dim + 1 :: 2].clone()
    values[..., -rope_dim::2] = even * cos - odd * sin
    values[..., -rope_dim + 1 :: 2] = odd * cos + even * sin
    return values.to(x.dtype)


def _norm(x, weight, eps):
    return F.rms_norm(x.float(), (x.shape[-1],), weight.float(), eps).to(x.dtype)


@pytest.mark.cpu_only
# flash_mla and flashinfer share the module-side helper dispatch; one Flash case suffices.
@pytest.mark.parametrize("implementation", ["trtllm", "flashinfer", "prims_ts"])
@pytest.mark.parametrize(
    "contexts,generations", [(263, 257), (263, 0), (0, 257)], ids=["mixed", "context", "generation"]
)
@torch.inference_mode()
def test_module_sends_whole_context_and_generation_phases(
    monkeypatch: pytest.MonkeyPatch, implementation: str, contexts: int, generations: int
) -> None:
    """Exercise module orchestration and real publication/slicing, without FMHA."""
    from tensorrt_llm._torch.attention.backends.interface import AttentionInputType
    from tensorrt_llm._torch.attention.backends.sparse.csa2.backend import (
        CSA2FlashInfer,
        CSA2TrtllmAttention,
    )
    from tensorrt_llm._torch.attention.backends.sparse.csa2.module import DeepseekV41Attention
    from tensorrt_llm._torch.attention.backends.sparse.csa2.params import CSA2Params
    from tensorrt_llm._torch.attention.backends.sparse.csa2.prims_ts import CSA2PrimsTS

    count = contexts + generations
    hidden = (torch.arange(count * 512).reshape(count, 512) % 31 - 15).bfloat16()
    positions = torch.cat((torch.arange(contexts), torch.arange(generations) + 1024)).int()
    row_ids = torch.arange(count, dtype=torch.int64)
    layout = CSA2Layout((1,), (0,), (0,), index_topk=1)
    published, calls, index_calls, entered = [], [], [], []
    phase_outputs = []

    def write_swa(layer, slots, values, transform=None):
        torch.testing.assert_close(slots, row_ids, atol=0, rtol=0)
        torch.testing.assert_close(values, hidden, atol=0, rtol=0)
        published.append(("swa", layer))

    def write_global(layer, slots, main, index, main_transform=None, index_transform=None):
        torch.testing.assert_close(slots, row_ids, atol=0, rtol=0)
        torch.testing.assert_close(main, hidden, atol=0, rtol=0)
        torch.testing.assert_close(index, hidden[:, :128], atol=0, rtol=0)
        published.append(("global", layer))

    def write_layer_rows(
        layer,
        slots,
        values,
        transform=None,
        *,
        global_rows=None,
        index_q=None,
        release_after_wait=False,
    ):
        write_swa(layer, slots, values, transform)
        if global_rows is not None:
            write_global(*global_rows)
        return None

    manager = SimpleNamespace(
        swa_cache_format="swa",
        write_layer_rows=write_layer_rows,
        get_swa_buffer=lambda layer: torch.empty(count, 528, dtype=torch.uint8),
        get_main_buffer=lambda layer: torch.empty(count, 288, dtype=torch.uint8),
    )
    source = SimpleNamespace(
        num_ctx_tokens=contexts,
        csa2_precomputed_kv_layers=set(),
        kv_cache_manager=manager,
        csa2_swa_write_slots={0: row_ids},
        csa2_main_write_slots={0: row_ids},
        csa2_swa_indices={0: row_ids[:, None]},
        csa2_visible_lengths={0: row_ids + 1},
        csa2_kv_sources={0: 0},
        csa2_global_page_tables={0: torch.arange((count + 127) // 128).int().reshape(1, -1)},
        csa2_global_page_sizes={0: 128},
        csa2_global_max_positions={0: count},
        csa2_token_requests=torch.zeros(count, dtype=torch.int64),
        csa2_indices={},
        get_compression_batch=lambda layer: None,
        get_compressed_positions=lambda layer: positions,
        global_source_gather_indices=lambda layer, local, global_hidden=None: None,
        select_global_source=lambda layer, local, global_hidden: local,
        enter_layer=lambda layer: entered.append(layer.layer_idx),
    )

    def phase_metadata(
        query,
        extra_width,
        query_start,
        *,
        staging_dtype,
        layer_idx=None,
        kv_input_mode,
        stage_shared_context,
    ):
        stop = query_start + query.shape[0]
        assert stop <= (contexts if query_start < contexts else count)
        assert kv_input_mode == ("packed" if implementation == "prims_ts" else "staged")
        # Without the fused context kernel, PrimTS context tiles stay packed.
        assert not stage_shared_context
        torch.testing.assert_close(query.flatten(1), hidden[query_start:stop], atol=0, rtol=0)
        return SimpleNamespace(
            num_contexts=int(query_start < contexts),
            num_tokens=query.shape[0],
            num_query_heads=1,
            kv_input_mode=kv_input_mode,
            _csa2_device=query.device,
            **(
                {"swa_pool": torch.empty(0, dtype=staging_dtype)}
                if kv_input_mode == "staged"
                else {}
            ),
        )

    def map_indices(layer, start, end, logical, *, visible_lengths):
        torch.testing.assert_close(logical[:, 0], row_ids[start:end], atol=0, rtol=0)
        torch.testing.assert_close(visible_lengths, row_ids[start:end] + 1, atol=0, rtol=0)
        return logical

    source.get_query_tile_metadata = phase_metadata
    source.global_slot_tile = map_indices

    def indexer(state, start, end):
        index_calls.append((start, end))
        torch.testing.assert_close(state.index_q.flatten(), positions.float(), atol=0, rtol=0)
        source.csa2_indices[0] = row_ids[:, None]

    backend = SimpleNamespace(
        swa_cache_format="swa",
        compute_backend=implementation,
        sparse_params=CSA2Params(layout=layout, compute_backend=implementation),
        staging_dtype=torch.bfloat16,
        kv_input_mode="packed" if implementation == "prims_ts" else "staged",
        native_fp8=False,
        fused_context=False,
        fused_decode=False,
        gen_fmha_serves=lambda *args: False,
        direct_decode_applies=lambda *args: False,
        layer_idx=0,
        num_heads=1,
        indexer=indexer,
    )
    backend._native_slot_mapping = lambda logical: CSA2TrtllmAttention._native_slot_mapping(
        backend,
        logical,
    )
    backend.query_tile_metadata = lambda *args, **kwargs: (
        CSA2TrtllmAttention.query_tile_metadata(backend, *args, **kwargs)
    )
    backend.runs_fused_context = lambda metadata: CSA2TrtllmAttention.runs_fused_context(
        backend, metadata
    )
    backend.publish_layer_rows = lambda state, **kwargs: CSA2TrtllmAttention.publish_layer_rows(
        backend,
        state,
        **kwargs,
    )
    backend._resolve_sparse_inputs = lambda count, args, **kwargs: (
        CSA2TrtllmAttention._resolve_sparse_inputs(
            backend,
            count,
            args,
            **kwargs,
        )
    )

    def compute(query, k, v, metadata, *, forward_args):
        start = forward_args.sparse_backend_args.query_start
        calls.append((forward_args.attention_input_type, start, query.shape[0]))
        selected = CSA2TrtllmAttention.prepare_sparse_inputs(
            backend,
            query,
            metadata,
            forward_args,
        )
        assert (selected.main_mapping is not None) == (implementation == "prims_ts")
        if implementation == "prims_ts":
            assert selected.main_mapping[0] is source.csa2_global_page_tables[0]
            assert selected.topk_indices.data_ptr() == source.csa2_indices[0][start:].data_ptr()
        torch.testing.assert_close(
            selected.swa_indices[:, 0], row_ids[start : start + query.shape[0]], atol=0, rtol=0
        )
        # Providers write directly into one contiguous module-owned allocation.
        target = forward_args.output
        assert target.shape == query.shape and target.is_contiguous()
        assert target.device == query.device and target.dtype == query.dtype
        assert target.storage_offset() == start * query.shape[1]
        assert target.untyped_storage().nbytes() == hidden.numel() * hidden.element_size()
        if phase_outputs:
            assert (
                target.untyped_storage().data_ptr() == phase_outputs[0].untyped_storage().data_ptr()
            )
        phase_outputs.append(target)
        target.copy_(query + (selected.topk_indices.remainder(7) + 1).to(query.dtype))
        # Ignore provider return values: output ownership is carried by the args.
        return None

    def unexpected_native(*args: object, **kwargs: object) -> None:
        pytest.fail("Compute helper fell through to native forward")

    def helper_compute(
        phase: AttentionInputType,
        query: torch.Tensor,
        metadata: SimpleNamespace,
        args: AttentionForwardArgs,
    ) -> None:
        assert args.attention_input_type == phase
        return compute(query, None, None, metadata, forward_args=args)

    backend.forward = compute if implementation == "trtllm" else unexpected_native
    model = DeepseekV41Attention.__new__(DeepseekV41Attention)
    nn.Module.__init__(model)
    model.layout, model.layer, model.backend = layout, layout.layer(0), backend
    model.aux_stream = None
    model.num_heads_tp, model.qk_head_dim, model.eps = 1, 512, 1e-6
    model.wq_a = model.wq_b = model.wkv = nn.Identity()
    model.compressor = nn.Identity()
    model.q_norm = model.kv_norm = nn.Identity()
    # Decode steps project through the identity modules above, not the fused small-M GEMM.
    model._lowm_qkv_projection = False
    # Neox RoPE keeps the explicit norm / RoPE calls this test patches out of the cache writes.
    model.rotary_emb = SimpleNamespace(is_neox=True)
    model.attn_sink = torch.zeros(1)
    helper_type = {"flashinfer": CSA2FlashInfer, "prims_ts": CSA2PrimsTS}.get(implementation)
    model._compute_helper = None
    if helper_type is not None:
        # The provider's capabilities, with this test's attention in place of its kernels.
        model._compute_helper = helper_type.__new__(helper_type)
        model._compute_helper.forward_context = lambda query, metadata, args: helper_compute(
            AttentionInputType.context_only, query, metadata, args
        )
        model._compute_helper.forward_generation = lambda query, metadata, args: helper_compute(
            AttentionInputType.generation_only, query, metadata, args
        )
    model._rope = lambda values, position, heads: values
    model._project_index_q = lambda qr, position: (position.float().reshape(-1, 1, 1), None)
    model._prepare_auxiliary = (
        lambda local, global_hidden, batch, position, skip_global, global_source_indices=None: (
            torch.ones(count, 1),
            global_hidden,
            global_hidden[:, :128],
        )
    )
    model._project_output = lambda output, position, inverse_rope_applied, rotated_back, **kwargs: (
        output.flatten(1)
    )
    assert model.supports_row_split is (implementation in ("trtllm", "prims_ts"))
    actual = model(hidden, positions, source)
    expected = hidden + (row_ids[:, None].remainder(7) + 1).to(hidden.dtype)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert actual.data_ptr() == phase_outputs[0].data_ptr()
    assert calls == [
        (phase, start, rows)
        for phase, start, rows in (
            (AttentionInputType.context_only, 0, contexts),
            (AttentionInputType.generation_only, contexts, generations),
        )
        if rows
    ]
    assert published == [("swa", 0), ("global", 0)]
    assert index_calls == [(0, count)] and entered == [0]
    if not model.supports_row_split:
        return
    # The decoder pass's eager break sends the same phases through the same provider entry.
    calls.clear()
    phase_outputs.clear()
    published.clear()
    index_calls.clear()
    model._prepare_global = lambda local, global_hidden, batch, position: (
        global_hidden,
        global_hidden[:, :128],
    )
    model.global_transforms = lambda position: (None, None)
    attended = torch.empty_like(hidden)
    model.attend_rows(
        hidden,
        positions,
        hidden.view(count, 1, 512),
        hidden,
        positions.float().reshape(-1, 1, 1),
        None,
        torch.ones(count, 1),
        attended,
        source,
        count,
    )
    torch.testing.assert_close(attended, expected, atol=0, rtol=0)
    assert calls == [
        (phase, start, rows)
        for phase, start, rows in (
            (AttentionInputType.context_only, 0, contexts),
            (AttentionInputType.generation_only, contexts, generations),
        )
        if rows
    ]
    assert published == [("swa", 0), ("global", 0)]
    assert index_calls == [(0, count)]


@pytest.fixture
def module_cache(request):
    from tensorrt_llm._torch.attention.backends.sparse.csa2.cache_manager import CSA2CacheManager
    from tensorrt_llm._torch.attention.backends.sparse.csa2.params import CSA2Layout
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest
    from tensorrt_llm.bindings import DataType, SamplingConfig
    from tensorrt_llm.bindings.internal.batch_manager import CacheType
    from tensorrt_llm.llmapi.llm_args import KvCacheConfig
    from tensorrt_llm.mapping import Mapping

    params = getattr(request, "param", 2)
    compress_ratio, kv_cache_dtype = params if isinstance(params, tuple) else (params, "fp8_ds_mla")
    # Ratio 0 makes the single layer SWA-only, without global KV or index sources.
    sources = () if compress_ratio == 0 else (0,)
    manager = CSA2CacheManager(
        KvCacheConfig(
            enable_block_reuse=False,
            max_gpu_total_bytes=128 << 20,
            enable_swa_scratch_reuse=True,
            dtype=kv_cache_dtype,
        ),
        CacheType.SELFKONLY,
        num_layers=1,
        tokens_per_block=128,
        max_seq_len=128,
        max_batch_size=1,
        max_input_len=4,
        max_num_tokens=8,
        mapping=Mapping(),
        dtype=DataType.BF16,
        vocab_size=128,
        layout=CSA2Layout((compress_ratio,), sources, sources, index_topk=2, window_size=4),
    )
    request = LlmRequest(
        request_id=41,
        max_new_tokens=4,
        input_tokens=[1, 2, 3, 4],
        sampling_config=SamplingConfig(),
        is_streaming=False,
    )
    assert manager.prepare_context(request)
    assert manager.resize_context(request, request.context_chunk_size)
    manager._stream.synchronize()
    yield manager, request
    manager.free_resources(request)
    manager.shutdown()


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
@pytest.mark.parametrize("module_cache", [1, 2], indirect=True)
def test_ced_owner_is_written_once_before_narrowed_query(monkeypatch, module_cache):
    from tensorrt_llm._torch.attention.backends.interface import (
        PositionalEmbeddingParams,
        RopeParams,
    )
    from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import CSA2TrtllmMetadata
    from tensorrt_llm._torch.attention.backends.sparse.csa2.module import DeepseekV41Attention
    from tensorrt_llm._torch.metadata import KVCacheParams
    from tensorrt_llm.functional import PositionEmbeddingType

    manager, request = module_cache
    metadata = CSA2TrtllmMetadata(max_num_requests=1, max_num_tokens=8, kv_cache_manager=manager)
    metadata.request_ids = [request.py_request_id]
    metadata.num_contexts = 1
    metadata.prompt_lens = [4]
    metadata.seq_lens = torch.tensor([4], dtype=torch.int32)
    metadata.kv_cache_params = KVCacheParams(use_cache=True, num_cached_tokens_per_seq=[0])
    metadata.prepare()
    metadata.begin_model_forward()
    torch.manual_seed(4126)
    with torch.device("cuda"):
        model = DeepseekV41Attention(
            manager.layout,
            0,
            PositionalEmbeddingParams(
                type=PositionEmbeddingType.rope_gptj,
                rope=RopeParams(dim=64, theta=160000, max_positions=8),
                is_neox=False,
            ),
            hidden_size=32,
            num_heads=8,
            head_dim=512,
            q_lora_rank=32,
            o_lora_rank=16,
            num_groups=2,
            index_heads=2,
        )
        for name, parameter in model.named_parameters():
            parameter.fill_(1) if name.endswith("norm.weight") else parameter.normal_(std=0.1)
        hidden = torch.randn(4, 32, dtype=torch.bfloat16)
        manager.get_swa_buffer(0).zero_()
    writes = []
    writer = manager.write_global

    def record_write(*args):
        writes.append(args[0])
        return writer(*args)

    monkeypatch.setattr(manager, "write_global", record_write)
    model.prepare_global_cache(hidden, metadata)
    assert writes == [0]
    expected_main = manager.get_main_buffer(0).clone()
    expected_index = manager.get_index_pages(0).clone()
    with pytest.raises(ValueError, match="already precomputed"):
        model.prepare_global_cache(hidden, metadata)

    def unexpected_projection(*args, **kwargs):
        raise AssertionError("Narrowed CED query projected the encoder global cache again")

    monkeypatch.setattr(model.compressor, "forward", unexpected_projection)
    monkeypatch.setattr(model.index_wk, "forward", unexpected_projection)
    metadata.seq_lens = torch.tensor([1], dtype=torch.int32)
    metadata.prompt_lens = [1]
    metadata.kv_cache_params = KVCacheParams(use_cache=True, num_cached_tokens_per_seq=[3])
    metadata.prepare()
    metadata._ensure_swa_slots()  # As entering the layer does.
    actual = model(hidden[-1:], metadata.csa2_positions, metadata)
    torch.cuda.synchronize()
    assert actual.shape == (1, 32) and torch.isfinite(actual).all()
    assert writes == [0]
    torch.testing.assert_close(manager.get_main_buffer(0), expected_main, rtol=0, atol=0)
    torch.testing.assert_close(manager.get_index_pages(0), expected_index, rtol=0, atol=0)


@torch.inference_mode()
def _check_ratio2_module_partial_groups(
    monkeypatch: pytest.MonkeyPatch,
    module_cache: tuple[CSA2CacheManager, LlmRequest],
    overlap: bool,
    implementation: str,
) -> None:
    if implementation == "prims_ts" and torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
        (10, 7),
    ):
        pytest.skip("CSA2 PrimTS requires SM100, SM103 or SM107")
    if implementation == "trtllm":
        from tensorrt_llm._utils import is_sm_100f

        if not is_sm_100f():
            pytest.skip("CSA2 trtllm-gen requires an SM100-family GPU")

    from tensorrt_llm._torch.attention.backends.interface import (
        PositionalEmbeddingParams,
        RopeParams,
    )
    from tensorrt_llm._torch.attention.backends.sparse.csa2.backend import CSA2TrtllmAttention
    from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import CSA2TrtllmMetadata
    from tensorrt_llm._torch.attention.backends.sparse.csa2.module import DeepseekV41Attention
    from tensorrt_llm._torch.attention.backends.sparse.csa2.quantization import (
        pack_rows,
        unpack_rows,
    )
    from tensorrt_llm._torch.metadata import KVCacheParams
    from tensorrt_llm.functional import PositionEmbeddingType

    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    monkeypatch.setattr(
        "tensorrt_llm._torch.attention.backends.sparse.csa2.module.do_multi_stream", lambda: overlap
    )
    torch.manual_seed(818)
    manager, request = module_cache
    layout = manager.layout
    metadata = CSA2TrtllmMetadata(max_num_requests=1, max_num_tokens=8, kv_cache_manager=manager)
    metadata.request_ids = [request.py_request_id]
    metadata.num_contexts = 1
    metadata.prompt_lens = [4]
    with torch.device("cuda"):
        model = DeepseekV41Attention(
            layout,
            0,
            PositionalEmbeddingParams(
                type=PositionEmbeddingType.rope_gptj,
                rope=RopeParams(dim=64, theta=160000, max_positions=8),
                is_neox=False,
            ),
            hidden_size=32,
            num_heads=8,
            head_dim=512,
            q_lora_rank=32,
            o_lora_rank=16,
            num_groups=2,
            index_heads=2,
            compute_backend=implementation,
            kv_cache_dtype="fp8" if manager.swa_cache_format == "swa_fp8" else "auto",
            aux_stream=torch.cuda.Stream() if overlap else None,
        )
        for name, parameter in model.named_parameters():
            if name.endswith("norm.weight"):
                parameter.fill_(1)
            else:
                parameter.normal_(std=0.1)
        hidden = torch.randn(4, 32, dtype=torch.bfloat16)
        for pool in (
            manager.get_swa_buffer(0),
            manager.get_main_buffer(0),
            manager.get_index_pages(0),
        ):
            pool.zero_()

    preparation_calls = []
    assert isinstance(model.backend, CSA2TrtllmAttention)
    original_prepare = model.backend.prepare_sparse_inputs

    def record_prepare(*args, **kwargs):
        preparation_calls.append(args[0].shape[0])
        return original_prepare(*args, **kwargs)

    monkeypatch.setattr(model.backend, "prepare_sparse_inputs", record_prepare)
    if implementation != "trtllm":
        from tensorrt_llm._torch.attention.backends.fmha.fallback import NATIVE_FMHA_LIBS

        def unexpected_native(*args, **kwargs):
            pytest.fail("Module compute helper fell through to native attention")

        for native_cls in NATIVE_FMHA_LIBS:
            monkeypatch.setattr(native_cls, "forward", unexpected_native)
        assert model._compute_helper is not None
        assert not model.backend.native_fp8 and not model.backend.fused_context
    else:
        assert model._compute_helper is None
    native_rope = torch.ops.trtllm.mla_rope_inplace
    rope_rows = []

    def record_rope_rows(x, *args):
        # Observe the dispatch contract without replacing any CUDA math.
        rope_rows.append(x.shape[0])
        return native_rope(x, *args)

    monkeypatch.setattr(torch.ops.trtllm, "mla_rope_inplace", record_rope_rows)
    compressor = model.compressor
    cos_sin = model.rotary_emb.rotary_cos_sin
    for token in range(4):
        rope_rows.clear()
        completed = (token + 1) // 2
        new_rows = (token + 1) % 2 == 0
        metadata.seq_lens = torch.tensor([1], dtype=torch.int32, device="cpu")
        metadata.kv_cache_params = KVCacheParams(use_cache=True, num_cached_tokens_per_seq=[token])
        metadata.prepare()
        positions = metadata.csa2_positions
        assert metadata.get_compression_batch(0).cu_compressed_lengths.tolist() == [
            0,
            int(new_rows),
        ]
        assert metadata.get_compression_batch(0).output_rows == 1
        old_main = manager.get_main_buffer(0).clone()
        old_index = manager.get_index_pages(0).clone()
        # Fixed-capacity runtime padding does not generate an empty latent,
        # so exercise the zero-grid guard explicitly while recording native calls.
        empty = hidden.new_empty((0, 1, 512))
        assert model._rope(empty, positions[:0], 1) is empty
        assert not rope_rows
        actual = model(hidden[token : token + 1], positions, metadata)
        torch.cuda.synchronize()
        # Numerics alone can miss an empty native dispatch if a runtime/kernel
        # handles it as a no-op or clears its launch error in a later call.
        assert all(rows > 0 for rows in rope_rows), "Empty rows reached native RoPE"
        assert torch.isfinite(actual).all()
        if not new_rows:
            torch.testing.assert_close(manager.get_main_buffer(0), old_main, atol=0, rtol=0)
            torch.testing.assert_close(manager.get_index_pages(0), old_index, atol=0, rtol=0)

        prefix_positions = torch.arange(token + 1, device="cuda", dtype=torch.int32)
        qr = _norm(
            F.linear(hidden[token : token + 1], model.wq_a.weight), model.q_norm.weight, model.eps
        )
        q = _rotate(F.linear(qr, model.wq_b.weight).reshape(1, 8, 512), positions, cos_sin)
        swa = _norm(
            F.linear(hidden[: token + 1], model.wkv.weight), model.kv_norm.weight, model.eps
        )
        swa = _rotate(swa.unsqueeze(1), prefix_positions, cos_sin).squeeze(1)
        selected = (
            swa.float().clamp(-448, 448).to(torch.float8_e4m3fn).bfloat16()
            if manager.swa_cache_format == "swa_fp8"
            else unpack_rows(pack_rows(swa, "swa"), 512, "swa")
        )
        if completed:
            source = hidden[: completed * 2]
            values, gates = (
                part.reshape(completed, 2, 512)
                for part in F.linear(source, compressor.wkv_gate.weight).float().split(512, dim=-1)
            )
            latent = (values * gates.softmax(1)).sum(1).bfloat16()
            latent = _norm(latent, compressor.norm.weight, model.eps)
            group_positions = torch.arange(completed, device="cuda", dtype=torch.int32) * 2
            main = _rotate(latent.unsqueeze(1), group_positions, cos_sin).squeeze(1)
            main = unpack_rows(pack_rows(main, "main"), 512, "main")
            selected = torch.cat((selected, main))
        # All visible global positions fit in top-k, so this reference needs
        # no indexer implementation. Quantization is covered independently.
        scores = torch.einsum("qhd,kd->qhk", q.float(), selected.float()) * 512**-0.5
        probs = torch.cat((scores, model.attn_sink[None, :, None]), -1).softmax(-1)[..., :-1]
        output = torch.einsum("qhk,kd->qhd", probs, selected.float()).bfloat16()
        output = _rotate(output, positions, cos_sin, inverse=True).reshape(1, 2, -1)
        projected = torch.einsum("qgd,grd->qgr", output, model.o_a_proj).flatten(1)
        expected = F.linear(projected, model.o_b_proj.weight)
        if implementation == "prims_ts" or (
            implementation == "trtllm" and model.backend.native_fp8
        ):
            _assert_fp8_close(actual, expected)
        else:
            torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.02)
        assert len(preparation_calls) == token + 1


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("overlap", [False, True])
def test_ratio2_module_partial_groups(
    monkeypatch: pytest.MonkeyPatch,
    module_cache: tuple[CSA2CacheManager, LlmRequest],
    overlap: bool,
) -> None:
    _check_ratio2_module_partial_groups(monkeypatch, module_cache, overlap, "trtllm")


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "implementation",
    [pytest.param("flash_mla", marks=skip_blackwell_geforce), "flashinfer", "prims_ts"],
)
def test_module_composed_flash_helper(
    monkeypatch: pytest.MonkeyPatch,
    module_cache: tuple[CSA2CacheManager, LlmRequest],
    implementation: str,
) -> None:
    _check_ratio2_module_partial_groups(monkeypatch, module_cache, False, implementation)


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("module_cache", [pytest.param((2, "fp8"), id="fp8")], indirect=True)
@pytest.mark.parametrize("implementation", ["trtllm", "prims_ts"])
def test_module_ordinary_fp8_publication_and_attention(
    monkeypatch: pytest.MonkeyPatch,
    module_cache: tuple[CSA2CacheManager, LlmRequest],
    implementation: str,
) -> None:
    """The module writes footer-free SWA and reads it alongside unchanged NVFP4 MAIN."""
    manager, _ = module_cache
    assert manager.swa_cache_format == "swa_fp8"
    assert manager.get_swa_buffer(0).shape[1] == 512
    assert manager.get_main_buffer(0).shape[1] == 288
    _check_ratio2_module_partial_groups(monkeypatch, module_cache, False, implementation)


def _native_model(
    *,
    grouped_block: int = 32,
    fused: bool = False,
    aux_stream: torch.cuda.Stream | None = None,
    layout: CSA2Layout | None = None,
    attention_heads: int = 8,
    projection_quantization: str = "mxfp8",
    sparse_options: dict[str, bool | str] | None = None,
    mapping: Mapping | None = None,
    num_groups: int = 2,
    q_lora_rank: int = 128,
    allreduce_strategy: AllReduceStrategy | None = None,
    kv_cache_dtype: str = "auto",
    layer_idx: int = 0,
    max_positions: int = 32,
    hidden_size: int = 128,
) -> tuple[DeepseekV41Attention, dict[str, torch.Tensor]]:
    from tensorrt_llm._torch.attention.backends.interface import (
        PositionalEmbeddingParams,
        RopeParams,
    )
    from tensorrt_llm._torch.attention.backends.sparse.csa2.module import DeepseekV41Attention
    from tensorrt_llm._torch.attention.backends.sparse.csa2.params import CSA2Layout, CSA2Params
    from tensorrt_llm.functional import PositionEmbeddingType

    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7)):
        pytest.skip("Native MXFP8 projections require SM100/SM103/SM107")
    layout = layout or CSA2Layout((1,), (0,), (0,), index_topk=32)
    options = {"compute_backend": "trtllm", "fuse_index_q": fused}
    options.update(sparse_options or {})
    with torch.device("cuda"):
        model = DeepseekV41Attention(
            layout,
            layer_idx,
            PositionalEmbeddingParams(
                type=PositionEmbeddingType.rope_gptj,
                rope=RopeParams(dim=64, theta=160000, max_positions=max_positions),
                is_neox=False,
            ),
            hidden_size=hidden_size,
            num_heads=attention_heads,
            q_lora_rank=q_lora_rank,
            o_lora_rank=128,
            num_groups=num_groups,
            index_heads=32,
            mapping=mapping,
            sparse_params=CSA2Params(layout=layout, **options),
            projection_quantization=projection_quantization,
            kv_cache_dtype=kv_cache_dtype,
            aux_stream=aux_stream,
            **(
                {"allreduce_strategy": allreduce_strategy} if allreduce_strategy is not None else {}
            ),
        )
    aliases = {
        "o_a_proj": "wo_a.weight",
        "o_b_proj.weight": "wo_b.weight",
        "index_wq_b.weight": "indexer.wq_b.weight",
        "index_weights_proj.weight": "indexer.weights_proj.weight",
        "index_wk.weight": "indexer.wk.weight",
        "index_k_norm.weight": "indexer.k_norm.weight",
    }
    weights = {}
    for name, parameter in model.named_parameters():
        if name.endswith(".weight_scale"):
            continue
        key = aliases.get(name, name)
        shape = (
            (model.num_groups * model.o_lora_rank, parameter.shape[-1])
            if name == "o_a_proj"
            else parameter.shape
        )
        if name in ("wq_b.weight", "attn_sink"):
            shape = (parameter.shape[0] * model.mapping.tp_size, *parameter.shape[1:])
        elif name == "o_b_proj.weight":
            shape = (parameter.shape[0], parameter.shape[1] * model.mapping.tp_size)
        if name in (
            "wq_a.weight",
            "wq_b.weight",
            "wkv.weight",
            "index_wq_b.weight",
            "o_b_proj.weight",
            "o_a_proj",
        ):
            weights[key] = torch.randn(*shape, device="cuda").to(torch.float8_e4m3fn)
            block = grouped_block if name == "o_a_proj" else 32
            weights[key.removesuffix("weight") + "weight_scale_inv"] = torch.full(
                ((shape[0] + block - 1) // block, (shape[1] + block - 1) // block),
                123,
                dtype=torch.uint8,
                device="cuda",
            )
        elif name.endswith("norm.weight"):
            weights[key] = torch.ones_like(parameter)
        else:
            weights[key] = torch.randn(shape, device=parameter.device, dtype=parameter.dtype) * 0.1
    model.load_hf_weights(weights)
    return model, weights


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
# Slicing is disabled under attention DP, so a nonzero rank proves full weights load;
# BF16 and MXFP8 take different weight-loading paths.
@pytest.mark.parametrize("rank,quantization", [(0, "bf16"), (7, "mxfp8")])
def test_attention_dp_loads_full_projection_weights(rank, quantization):
    from tensorrt_llm.mapping import Mapping

    mapping = Mapping(world_size=8, tp_size=8, rank=rank, enable_attention_dp=True)
    model, weights = _native_model(mapping=mapping, projection_quantization=quantization)
    reference, _ = _native_model(projection_quantization=quantization)
    reference.load_hf_weights(weights)
    assert mapping.tp_size == 8 and mapping.pp_size == 1
    assert model.mapping.tp_size == 1 and model.mapping.tp_rank == 0
    assert model.num_heads_tp == reference.num_heads_tp == 8
    assert model.n_local_groups == reference.n_local_groups == 2
    for name, expected in reference.named_parameters():
        actual = dict(model.named_parameters())[name]
        torch.testing.assert_close(actual.float(), expected.float(), atol=0, rtol=0)
    hidden = torch.randn(5, 128, device="cuda", dtype=torch.bfloat16)
    torch.testing.assert_close(model.wq_b(hidden), reference.wq_b(hidden), atol=0, rtol=0)
    projected = torch.randn(5, 256, device="cuda", dtype=torch.bfloat16)
    torch.testing.assert_close(
        model.o_b_proj(projected), reference.o_b_proj(projected), atol=0, rtol=0
    )


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("q_lora_rank", [128, 1280])
@torch.inference_mode()
def test_native_mxfp8_projection_checkpoint_and_atomic_load(monkeypatch, q_lora_rank):
    from tensorrt_llm._torch.modules.mxfp8_utils import dequant_mxfp8_weight, quant_bf16_to_mxfp8

    torch.manual_seed(943)
    model, weights = _native_model(q_lora_rank=q_lora_rank)
    # The MXFP8 fused projection; small steps otherwise take the small-M kernel.
    model._small_m_projection = False
    calls = []
    native = torch.ops.trtllm.mxfp8_mxfp8_gemm

    def gemm(*args, **kwargs):
        calls.append(tuple(args[2].shape))
        return native(*args, **kwargs)

    monkeypatch.setattr(torch.ops.trtllm, "mxfp8_mxfp8_gemm", gemm)
    x = torch.randn(7, 128, dtype=torch.bfloat16, device="cuda")
    actual = model.wq_a(x)
    data, scale = quant_bf16_to_mxfp8(x)
    reference_input = dequant_mxfp8_weight(data, scale)
    reference_weight = weights["wq_a.weight"].float() / 16
    expected = F.linear(reference_input, reference_weight).bfloat16()
    assert calls == [(q_lora_rank, 128)]
    torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.02)
    torch.testing.assert_close(
        model.wq_a.weight.view(torch.uint8),
        weights["wq_a.weight"].view(torch.uint8),
        atol=0,
        rtol=0,
    )
    old = {name: value.clone() for name, value in model.named_parameters()}
    invalid = dict(weights)
    invalid["indexer.weights_proj.weight"] = torch.empty(1, device="cuda")
    with pytest.raises(ValueError, match="shape mismatch"):
        model.load_hf_weights(invalid)
    for name, parameter in model.named_parameters():
        actual_bytes = (
            parameter.view(torch.uint8) if parameter.dtype == torch.float8_e4m3fn else parameter
        )
        expected_bytes = (
            old[name].view(torch.uint8) if parameter.dtype == torch.float8_e4m3fn else old[name]
        )
        torch.testing.assert_close(actual_bytes, expected_bytes, atol=0, rtol=0)

    from tensorrt_llm._torch.modules.linear import (
        flashinfer_mxfp8_autotune,
        flashinfer_mxfp8_decode_graph_capture,
    )

    for linear in (model.wq_a, model.wq_b, model.wkv):
        linear.quant_method.tune_mxfp8_backends = True
    with flashinfer_mxfp8_decode_graph_capture():
        with flashinfer_mxfp8_autotune():
            model._project_query_and_swa(x, decode_only=True)
            model._fuse_qkv_projection = False
            model._project_query_and_swa(x, decode_only=True)
            model.wkv(x)
            model._fuse_qkv_projection = True
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outputs = model._project_query_and_swa(x, decode_only=True)
        for _ in range(2):
            x.normal_()
            graph.replay()
            model._fuse_qkv_projection = False
            qr, q, _ = model._project_query_and_swa(x, decode_only=True)
            swa = model.wkv(x)
            model._fuse_qkv_projection = True
            torch.testing.assert_close(outputs[0], qr, atol=0, rtol=1 / 128)
            # The small-M Q-B kernel reads BF16 activations, the plain path MXFP8 ones.
            torch.testing.assert_close(outputs[1], q, atol=5e-2 * q.abs().max().item(), rtol=0)
            torch.testing.assert_close(outputs[2], swa, atol=0, rtol=0)
        # A caller's MXFP8 copy of the input (the mHC boundary's) replaces the quantize launch.
        assert model.takes_mxfp8_input
        prequantized = MxFp8QuantizedTensor(
            *torch.ops.trtllm.mxfp8_quantize(x, True), is_sf_swizzled=True
        )
        given = model._project_query_and_swa(x, decode_only=True, prequantized=prequantized)
        for got, want in zip(given, model._project_query_and_swa(x, decode_only=True)):
            torch.testing.assert_close(got, want, atol=0, rtol=0)

    # Reloading must refresh the packed projection as well as the original weights.
    weights["wkv.weight"] = torch.zeros_like(weights["wkv.weight"])
    model.load_hf_weights(weights)
    assert not bool(model._fused_qkv_weight[q_lora_rank:].view(torch.uint8).any())
    graph.replay()
    torch.testing.assert_close(outputs[2], torch.zeros_like(outputs[2]), atol=0, rtol=0)


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("lowm_qkv", [False, True])
@pytest.mark.parametrize("rows", [6])
@torch.inference_mode()
def test_decode_graph_query_projections_match_unfused(monkeypatch, rows, lowm_qkv):
    """Decode-graph query/SWA, Q and index-Q projections (index Q with its RoPE) on the small-M
    kernel, with and without the fused Q-A and KV projection on it, match the plain path at the
    model's shapes (hidden 5120, 8 heads, 32 index heads)."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import module as csa2_module
    from tensorrt_llm._torch.autotuner import AutoTuner
    from tensorrt_llm._torch.modules import low_m_gemm
    from tensorrt_llm._torch.modules.linear import (
        flashinfer_mxfp8_autotune,
        flashinfer_mxfp8_decode_graph_capture,
    )
    from tensorrt_llm._utils import get_sm_version

    # The BF16 index query, which the cache write packs.
    monkeypatch.setattr(
        csa2_module.DeepseekV41Attention, "_packs_index_q", lambda self, rows, positions: False
    )
    torch.manual_seed(946)
    model, _ = _native_model(q_lora_rank=1280, hidden_size=5120)
    model._lowm_qkv_projection = lowm_qkv
    with flashinfer_mxfp8_decode_graph_capture():
        if not model._lowm_projects(model.wq_b, rows):
            pytest.skip("The small-M kernel runs on SM100/SM103")
        assert model._lowm_projects(model.index_wq_b, rows)
        assert model._lowm_projects_qkv(rows) == lowm_qkv
    x = torch.randn(rows, 5120, dtype=torch.bfloat16, device="cuda")
    positions = torch.randint(0, 32, (rows,), dtype=torch.int32, device="cuda")
    mma_options = {}
    lowm_linear = low_m_gemm.mxfp8_lowm_linear

    def record_mma_options(x, weight, *args, **kwargs):
        mma_options[id(weight)] = kwargs.get("mma_options")
        return lowm_linear(x, weight, *args, **kwargs)

    def plain():
        qr = model.q_norm(model.wq_a(x))
        index_q = model.index_wq_b(qr).reshape(rows, model.index_heads, -1)
        return qr, model.wq_b(qr), model._rope(index_q, positions, model.index_heads), model.wkv(x)

    for linear in (model.wq_a, model.wq_b, model.wkv, model.index_wq_b):
        linear.quant_method.tune_mxfp8_backends = True
    AutoTuner.get().clear_cache()
    with flashinfer_mxfp8_decode_graph_capture():
        # The mHC boundary's MXFP8 copy of the rows is requested only when the GEMM reads it.
        assert model.takes_mxfp8_input
        assert model.takes_mxfp8_input_for(rows) != lowm_qkv
        with flashinfer_mxfp8_autotune():
            model._project_query_and_swa(x, decode_only=True)
            plain()
        graph = torch.cuda.CUDAGraph()
        monkeypatch.setattr(low_m_gemm, "mxfp8_lowm_linear", record_mma_options)
        with torch.cuda.graph(graph):
            qr, q, swa = model._project_query_and_swa(x, decode_only=True)
            index_q, _ = model._project_index_q(qr, positions)
    expected_mma = (True, False) if get_sm_version() == 107 else None
    assert mma_options[id(model.wq_b.weight)] == expected_mma
    if lowm_qkv:
        assert mma_options[id(model._fused_qkv_weight)] == expected_mma
    x.normal_()
    graph.replay()
    expected_qr, expected_q, expected_index_q, expected_swa = plain()
    # BF16 versus MXFP8 activations.
    for actual, expected in (
        (qr, expected_qr),
        (swa, expected_swa),
        (q, expected_q),
        (index_q, expected_index_q),
    ):
        torch.testing.assert_close(
            actual.reshape(expected.shape).float(),
            expected.float(),
            rtol=0,
            atol=5e-2 * expected.abs().max().item(),
        )


def test_sm107_query_mma_options_at_decode_boundary(monkeypatch: pytest.MonkeyPatch) -> None:
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import module

    monkeypatch.setattr(module, "get_sm_version", lambda: 107)
    for shape in ((1792, 5120), (4096, 1280)):
        weight = torch.empty(shape, device="meta")
        assert module._lowm_query_mma_options(weight, 0) is None
        assert module._lowm_query_mma_options(weight, 8) == (True, False)
        assert module._lowm_query_mma_options(weight, 9) is None
    assert module._lowm_query_mma_options(torch.empty((8192, 1280), device="meta"), 8) is None
    monkeypatch.setattr(module, "get_sm_version", lambda: 103)
    assert module._lowm_query_mma_options(torch.empty((4096, 1280), device="meta"), 8) is None


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("rows", [6, 16])
@torch.inference_mode()
def test_decode_graph_q_b_normalizes_without_indexer(monkeypatch, rows):
    """Without an indexer, a decode-graph small step leaves the Q norm to the small-M Q-B kernel:
    no separate norm runs, no normalized latent is returned, and Q matches the plain path."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import projection
    from tensorrt_llm._torch.attention.backends.sparse.csa2.params import CSA2Layout
    from tensorrt_llm._torch.autotuner import AutoTuner
    from tensorrt_llm._torch.modules.linear import (
        flashinfer_mxfp8_autotune,
        flashinfer_mxfp8_decode_graph_capture,
    )

    torch.manual_seed(951)
    model, _ = _native_model(
        layout=CSA2Layout((0,), (), (), index_topk=32), q_lora_rank=1280, hidden_size=5120
    )
    assert model.layer.mode == CSA2Mode.SWA
    with flashinfer_mxfp8_decode_graph_capture():
        if not model._lowm_projects(model.wq_b, rows):
            pytest.skip("The small-M kernel runs on SM100/SM103")
    x = torch.randn(rows, 5120, dtype=torch.bfloat16, device="cuda")
    for linear in (model.wq_a, model.wq_b, model.wkv):
        linear.quant_method.tune_mxfp8_backends = True
    AutoTuner.get().clear_cache()
    norms = []
    norm = projection.rms_norm_mxfp8

    def record_norm(
        x: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        *,
        prefetch: tuple[torch.Tensor, ...] = (),
        normalized: bool = True,
        quantize: bool = True,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        norms.append(1)
        return norm(x, weight, eps, prefetch=prefetch, normalized=normalized, quantize=quantize)

    monkeypatch.setattr(projection, "rms_norm_mxfp8", record_norm)
    with flashinfer_mxfp8_decode_graph_capture():
        with flashinfer_mxfp8_autotune():
            model._project_query_and_swa(x, decode_only=True)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            qr, q, _ = model._project_query_and_swa(x, decode_only=True)
    assert qr is None and not norms
    x.normal_()
    graph.replay()
    expected = model.wq_b(model.q_norm(model.wq_a(x)))
    # BF16 versus MXFP8 activations.
    torch.testing.assert_close(
        q.float(), expected.float(), rtol=0, atol=5e-2 * expected.abs().max().item()
    )


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "block,path",
    [(32, "native"), (128, "fp8_bmm"), (128, "small_m"), (128, "mxfp8"), (128, "mxfp8_latent")],
)
@torch.inference_mode()
def test_native_grouped_output_paths_and_replay(monkeypatch, block, path):
    torch.manual_seed(944)
    model, weights = _native_model(grouped_block=block)
    # SM103 runs the stored 32-block scales on the MXFP8 O-A paths as they are.
    stored_mxfp8 = block == 32 and torch.cuda.get_device_capability() == (10, 3)
    assert (model._o_a_mxfp8_scale is not None) == (block == 128 or stored_mxfp8)
    model._small_m_projection = path == "small_m"
    if path == "fp8_bmm":
        model._o_a_mxfp8_scale = None
    # Without a TP reduction O-B takes the latent quantized by the O-A epilogue.
    model.o_b_proj.reduce_output = path != "mxfp8_latent"
    bmm_op = (
        "cute_dsl_fp8_bmm_rubin"
        if torch.cuda.get_device_capability() == (10, 7)
        else "cute_dsl_fp8_bmm_blackwell"
    )
    names = ("mxfp8_mxfp8_gemm", "fused_inv_rope_fp8_quant_vllm_port", bmm_op)
    calls = []
    for name in names:
        original = getattr(torch.ops.trtllm, name)

        def wrapped(*args, _name=name, _original=original, **kwargs):
            calls.append(_name)
            return _original(*args, **kwargs)

        monkeypatch.setattr(torch.ops.trtllm, name, wrapped)
    values = torch.randn(3, 8, 512, device="cuda", dtype=torch.bfloat16)
    positions = torch.tensor([1, 5, 11], dtype=torch.int32, device="cuda")
    for _ in range(3):
        model._project_output(values.clone(), positions)
    if path in ("small_m", "mxfp8", "mxfp8_latent") or stored_mxfp8:
        assert "fused_inv_rope_fp8_quant_vllm_port" not in calls
        assert bmm_op not in calls
    elif block == 128:
        assert "fused_inv_rope_fp8_quant_vllm_port" in calls
        assert bmm_op in calls
        # The fused context kernel's FP8 projection input replaces the separate quantizer exactly.
        prequantized = torch.ops.trtllm.fused_inv_rope_fp8_quant_vllm_port(
            values,
            positions,
            model.inverse_rotary_emb.rotary_cos_sin,
            2,
            4,
            448,
            64,
            128,
            model.inverse_rotary_emb.is_neox,
        )
        torch.testing.assert_close(
            model._project_output(values.clone(), positions, prequantized=prequantized),
            model._project_output(values.clone(), positions),
            atol=0,
            rtol=0,
        )
    else:
        assert "fused_inv_rope_fp8_quant_vllm_port" not in calls
        assert len(calls) == 9  # two grouped GEMMs plus O-B each time
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = model._project_output(values.clone(), positions)
    for sign in (1.0, -1.0):
        values.mul_(sign)
        positions.add_(1)
        graph.replay()
        eager = model._project_output(values.clone(), positions)
        torch.testing.assert_close(captured, eager, atol=0, rtol=0)
        # A coarse independent BF16 oracle catches wrong groups/RoPE; exact
        # matched-precision native replay is checked above.
        rotated = _rotate(values, positions, model.rotary_emb.rotary_cos_sin, inverse=True)
        o_a = (weights["wo_a.weight"].float() / 16).reshape(2, 128, 2048)
        latent = torch.einsum("qgd,grd->qgr", rotated.float().reshape(3, 2, 2048), o_a).flatten(1)
        reference = F.linear(latent, weights["wo_b.weight"].float() / 16)
        error = (captured.float() - reference).norm() / reference.norm().clamp_min(1e-6)
        assert error < 0.12


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("path", ["mxfp8", "small_m"])
@torch.inference_mode()
def test_stored_block32_o_a_matches_dequantized_checkpoint(monkeypatch, path):
    """O-A reads the stored E4M3 weights with their 32x32 UE8M0 scales: every 32-row band of the
    latent matches the dequantized checkpoint, including one 2**-27 below the rest of its 128-row
    tile, which a 128x128 requantization flushes to zero."""
    from tensorrt_llm._torch.modules.linear import flashinfer_mxfp8_decode_graph_capture

    if torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("SM103 runs the stored 32-block O-A on the MXFP8 paths")
    torch.manual_seed(1017)
    model, weights = _native_model(grouped_block=32)
    codes = torch.randint(
        118, 128, weights["wo_a.weight_scale_inv"].shape, dtype=torch.uint8, device="cuda"
    )
    codes[0] = 100
    weights["wo_a.weight_scale_inv"] = codes
    model.load_hf_weights(weights)
    assert not model._o_a_fp8_block128 and model._o_a_mxfp8_scale is not None
    # O-B takes the BF16 latent, which the identity hands back.
    model.o_b_proj.reduce_output = True
    monkeypatch.setattr(model, "_o_b", lambda latent: latent)
    monkeypatch.setattr(model, "_lowm_projects", lambda linear, rows: False)
    model._small_m_projection = path == "small_m"
    rows = 6
    values = torch.randn(rows, 8, 512, device="cuda", dtype=torch.bfloat16)
    positions = torch.randint(0, 32, (rows,), dtype=torch.int32, device="cuda")
    if path == "small_m":
        with flashinfer_mxfp8_decode_graph_capture():
            assert model._small_m_o_a_fits(values.flatten(1), positions)
            latent = model._project_output(values.clone(), positions)
    else:
        latent = model._project_output(values.clone(), positions)
    scale = torch.exp2(codes.float() - 127).repeat_interleave(32, 0).repeat_interleave(32, 1)
    o_a = (weights["wo_a.weight"].float() * scale).reshape(2, 128, 2048)
    rotated = _rotate(values, positions, model.rotary_emb.rotary_cos_sin, inverse=True)
    expected = torch.einsum("qgd,grd->qgr", rotated.float().reshape(rows, 2, 2048), o_a)
    latent = latent.float().reshape(rows, 2, 128)
    # BF16 activations on the small-M kernel, MXFP8 activations on the grouped GEMM.
    tolerance = 1e-2 if path == "small_m" else 6e-2
    for band in range(8):
        columns = slice(band % 4 * 32, band % 4 * 32 + 32)
        got, want = latent[:, band // 4, columns], expected[:, band // 4, columns]
        assert (got - want).norm() <= tolerance * want.norm(), band


@pytest.mark.parametrize("offset", [-1, 7], ids=["below", "above"])
@torch.inference_mode()
def test_grouped_mxfp8_output_o_b_cute_gemm(monkeypatch, offset):
    """From the dense O-B threshold on, the MXFP8 output projection's O-B is the CuTe GEMM,
    byte for byte."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import projection
    from tensorrt_llm._torch.attention.backends.sparse.csa2.module import _DENSE_O_B_MIN_ROWS
    from tensorrt_llm._torch.attention.backends.sparse.csa2.projection import native_mxfp8_gemm

    rows = _DENSE_O_B_MIN_ROWS + offset
    torch.manual_seed(947)
    model, _ = _native_model(grouped_block=128, hidden_size=256)
    # Without a TP reduction O-B takes the latent quantized by the O-A epilogue.
    model.o_b_proj.reduce_output = False
    calls = []
    original = projection.dense_mxfp8_gemm

    def dense(*args, **kwargs):
        calls.append(args[0].shape[0])
        return original(*args, **kwargs)

    monkeypatch.setattr(projection, "dense_mxfp8_gemm", dense)
    values = torch.randn(rows, 8 * 512, device="cuda", dtype=torch.bfloat16)
    positions = torch.randint(0, 32, (rows,), device="cuda", dtype=torch.int32)
    projected = model._project_output_mxfp8(values, positions)
    assert calls == ([rows] if offset >= 0 else [])
    latent = projection.grouped_output_mxfp8(
        values,
        positions,
        model.inverse_rotary_emb.rotary_cos_sin,
        model.o_a_proj,
        model._o_a_mxfp8_scale,
        model._fp8_alpha,
        quantize_output=True,
    )
    assert torch.equal(projected, native_mxfp8_gemm(model.o_b_proj, *latent))
    # The CuTe O-B writes into the caller's buffer; the native GEMM returns its own.
    out = torch.empty_like(projected)
    into = model._project_output_mxfp8(values, positions, out=out)
    assert (into.data_ptr() == out.data_ptr()) == (offset >= 0)
    assert torch.equal(into, projected)


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_native_reload_preserves_pointers_and_rejects_non_pow2_oa_scale():
    """Reloading native CSA2 MXFP8 weights preserves graph-captured buffer pointers and
    rejects non-power-of-two O-A block-128 scales before mutating any parameter."""
    torch.manual_seed(944)
    model, weights = _native_model(grouped_block=128)
    assert model._fused_qkv_weight is not None
    assert model._fused_qkv_scale is not None
    assert model._o_a_mxfp8_scale is not None
    ptrs = (
        model._fused_qkv_weight.data_ptr(),
        model._fused_qkv_scale.data_ptr(),
        model.o_a_proj_scale.data_ptr(),
        model._o_a_mxfp8_scale.data_ptr(),
    )

    updated = {k: v.clone() for k, v in weights.items()}
    for k, v in updated.items():
        if k.endswith("weight_scale_inv"):
            updated[k] = torch.full_like(v, 124)
        elif v.dtype == torch.float8_e4m3fn:
            updated[k] = torch.randn_like(v.float()).to(torch.float8_e4m3fn)
    model.load_hf_weights(updated)
    assert (
        model._fused_qkv_weight.data_ptr(),
        model._fused_qkv_scale.data_ptr(),
        model.o_a_proj_scale.data_ptr(),
        model._o_a_mxfp8_scale.data_ptr(),
    ) == ptrs

    ref, _ = _native_model(grouped_block=128)
    ref.load_hf_weights(updated)
    assert torch.equal(model._fused_qkv_weight, ref._fused_qkv_weight)
    assert torch.equal(model._fused_qkv_scale, ref._fused_qkv_scale)
    assert torch.equal(model.o_a_proj_scale, ref.o_a_proj_scale)
    assert torch.equal(model._o_a_mxfp8_scale, ref._o_a_mxfp8_scale)

    bad = {k: v.clone() for k, v in updated.items()}
    bad["wo_a.weight_scale_inv"] = torch.full(
        updated["wo_a.weight_scale_inv"].shape, 1.5, dtype=torch.float32, device="cuda"
    )
    bad["wo_a.weight"] = torch.zeros_like(updated["wo_a.weight"])
    with pytest.raises(ValueError, match="non-power-of-two"):
        model.load_hf_weights(bad)
    assert (
        model._fused_qkv_weight.data_ptr(),
        model._fused_qkv_scale.data_ptr(),
        model.o_a_proj_scale.data_ptr(),
        model._o_a_mxfp8_scale.data_ptr(),
    ) == ptrs
    assert torch.equal(model.o_a_proj, ref.o_a_proj)
    assert torch.equal(model.o_a_proj_scale, ref.o_a_proj_scale)
    assert torch.equal(model._o_a_mxfp8_scale, ref._o_a_mxfp8_scale)


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_fused_native_index_q_and_graph(monkeypatch):
    from tensorrt_llm._torch.attention.backends.sparse.csa2.quantization import (
        pack_rows,
        unpack_rows,
    )

    torch.manual_seed(945)
    model, _ = _native_model(fused=True)
    qr = torch.randn(7, 128, device="cuda", dtype=torch.bfloat16)
    qr *= torch.tensor([1e-7, 1e-4, 0.1, 1.0], device="cuda").repeat_interleave(32)
    # Diagonal projection removes reduction-rounding ambiguity while unequal
    # 32-channel blocks make a wrong 128-channel activation quantum observable.
    model.index_wq_b.weight.copy_(
        torch.eye(128, device="cuda").repeat(32, 1).to(torch.float8_e4m3fn)
    )
    positions = torch.zeros(7, device="cuda", dtype=torch.int32)
    unfused = model._rope(model.index_wq_b(qr).reshape(7, 32, 128), positions, 32)
    reference = unpack_rows(pack_rows(unfused, "index"), 128, "index")
    monkeypatch.setattr(
        model.index_wq_b,
        "forward",
        lambda *args: pytest.fail("Fused index Q must not call unfused Linear.forward"),
    )
    for _ in range(3):
        data, scales = model._project_index_q(qr, positions)
    assert data.shape == (7, 32, 64) and scales.shape == (7, 32)
    rows = torch.cat(
        (data.view(torch.uint8), scales.contiguous().view(torch.uint8).reshape(7, 32, 4)), dim=-1
    )
    actual = unpack_rows(rows, 128, "index")
    torch.testing.assert_close(actual, reference, atol=0, rtol=0)
    native = torch.ops.trtllm.cute_dsl_fp8_indexer_q_gemm_rope_fp4_blackwell
    arguments = (
        qr,
        model.index_wq_b.weight,
        model.index_wq_b.weight_scale,
        positions,
        model.rotary_emb.rotary_cos_sin.view(-1, 64),
        model._fp8_alpha,
    )
    default_data, default_scales = native(*arguments)
    assert "activation_quantization_block_size" not in str(native.default._schema)
    # The nonuniform input makes default V4 128-block quantization observably
    # different from the explicit CSA2 32-block contract.
    assert not torch.equal(default_data.view(torch.uint8).reshape_as(data), data.view(torch.uint8))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        data, scales = model._project_index_q(qr, positions)
    qr.neg_()
    positions.add_(1)
    graph.replay()
    expected_data, expected_scales = model._project_index_q(qr, positions)
    torch.testing.assert_close(
        data.view(torch.uint8), expected_data.view(torch.uint8), atol=0, rtol=0
    )
    torch.testing.assert_close(scales, expected_scales, atol=0, rtol=0)


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_native_module_auxiliary_stream_and_graph(monkeypatch, module_cache):
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import module as csa2_module
    from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import CSA2TrtllmMetadata
    from tensorrt_llm._torch.metadata import KVCacheParams

    torch.manual_seed(946)
    manager, request = module_cache
    stream = torch.cuda.Stream()
    model, _ = _native_model(aux_stream=stream, layout=manager.layout)
    enabled = [True]
    monkeypatch.setattr(
        "tensorrt_llm._torch.attention.backends.sparse.csa2.module.do_multi_stream",
        lambda: enabled[0],
    )
    side_streams = []
    side_stream = csa2_module.csa2_side_stream
    monkeypatch.setattr(
        csa2_module,
        "csa2_side_stream",
        lambda device, index=0: side_streams.append(index) or side_stream(device, index),
    )
    metadata = CSA2TrtllmMetadata(max_num_requests=1, max_num_tokens=8, kv_cache_manager=manager)
    metadata.request_ids = [request.py_request_id]
    metadata.num_contexts = 1
    metadata.prompt_lens = [4]
    metadata.seq_lens = torch.tensor([1], dtype=torch.int32, device="cpu")
    hidden = torch.randn(1, 128, device="cuda", dtype=torch.bfloat16)
    # Persist the first half of the compressor group, then repeatedly replace
    # its second half while comparing identical cache/history state.
    metadata.kv_cache_params = KVCacheParams(use_cache=True, num_cached_tokens_per_seq=[0])
    metadata.prepare()
    model(hidden, metadata.csa2_positions, metadata)
    # A forward with context tokens keeps its index weights on the auxiliary stream.
    assert not side_streams
    enabled[0] = False
    metadata.kv_cache_params = KVCacheParams(use_cache=True, num_cached_tokens_per_seq=[1])
    metadata.num_contexts = 0
    metadata.is_cuda_graph = True
    metadata.prepare()
    positions = metadata.csa2_positions
    hidden.normal_()

    def run():
        metadata.reset_routing()
        return model(hidden, positions, metadata)

    serial = run()
    enabled[0] = True
    for _ in range(3):
        parallel = run()
    torch.testing.assert_close(parallel, serial, atol=0, rtol=0)
    # Index weights and paged descriptors each take a side stream in forwards without context.
    assert set(side_streams) == {0, 1}
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run()
    for sign in (-1.0, 1.0):
        hidden.mul_(sign)
        graph.replay()
        actual = captured.clone()
        enabled[0] = False
        expected = run()
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        enabled[0] = True
    torch.cuda.synchronize()

    # Advancing decode positions, overlapped first (no forward wrote their rows yet) with the
    # descriptor stream held back, then serially: a cache write that read a step's SWA slots
    # before their refresh would land on the previous step's row.
    from tensorrt_llm._torch.attention.backends.sparse.csa2.indexer import CSA2Indexer

    prepare_descriptors = CSA2Indexer.prepare_paged_descriptors

    def delayed_descriptors(self, *args):
        torch.cuda._sleep(1 << 26)
        prepare_descriptors(self, *args)

    monkeypatch.setattr(CSA2Indexer, "prepare_paged_descriptors", delayed_descriptors)
    steps = [(cached, torch.randn_like(hidden)) for cached in (2, 3)]
    outputs = {}
    for overlap in (True, False):
        enabled[0] = overlap
        for cached, step_hidden in steps:
            metadata.kv_cache_params = KVCacheParams(
                use_cache=True, num_cached_tokens_per_seq=[cached]
            )
            metadata.prepare()
            metadata.reset_routing()
            output = model(step_hidden, metadata.csa2_positions, metadata).clone()
            outputs.setdefault(cached, []).append(output)
    for cached, (parallel, serial) in outputs.items():
        torch.testing.assert_close(parallel, serial, atol=0, rtol=0, msg=f"{cached} cached tokens")


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_index_query_pack_publishes_rows_beside_index_chain(monkeypatch, module_cache):
    """A direct-decode step whose index-query projection packs the queries (cache rows published on a
    side stream) leaves the cache bytes, selections and output of the cache write's packing."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import cache_manager
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import module as csa2_module
    from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import CSA2TrtllmMetadata
    from tensorrt_llm._torch.metadata import KVCacheParams
    from tensorrt_llm._torch.modules.linear import (
        flashinfer_mxfp8_autotune,
        flashinfer_mxfp8_decode_graph_capture,
    )

    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("The packing projection runs on SM100/SM103")
    torch.manual_seed(951)
    manager, request = module_cache
    model, _ = _native_model(
        aux_stream=torch.cuda.Stream(), layout=manager.layout, kv_cache_dtype="fp8_ds_mla"
    )
    for linear in (model.wq_a, model.wq_b, model.wkv):
        linear.quant_method.tune_mxfp8_backends = True
    monkeypatch.setattr(csa2_module, "do_multi_stream", lambda: True)
    side_streams = []
    side_stream = csa2_module.csa2_side_stream
    monkeypatch.setattr(
        csa2_module,
        "csa2_side_stream",
        lambda device, index=0: side_streams.append(index) or side_stream(device, index),
    )
    packed_queries = []
    store = cache_manager.store_layer_rows
    monkeypatch.setattr(
        cache_manager,
        "store_layer_rows",
        lambda *args, index_q=None, **kwargs: packed_queries.append(index_q is not None)
        or store(*args, index_q=index_q, **kwargs),
    )
    metadata = CSA2TrtllmMetadata(max_num_requests=1, max_num_tokens=8, kv_cache_manager=manager)
    metadata.request_ids = [request.py_request_id]
    metadata.num_contexts = 1
    metadata.prompt_lens = [4]
    metadata.seq_lens = torch.tensor([1], dtype=torch.int32, device="cpu")
    hidden = torch.randn(1, 128, device="cuda", dtype=torch.bfloat16)
    metadata.kv_cache_params = KVCacheParams(use_cache=True, num_cached_tokens_per_seq=[0])
    metadata.prepare()
    model(hidden, metadata.csa2_positions, metadata)
    metadata.kv_cache_params = KVCacheParams(use_cache=True, num_cached_tokens_per_seq=[1])
    metadata.num_contexts = 0
    metadata.is_cuda_graph = True
    metadata.prepare()
    positions = metadata.csa2_positions
    pools = (manager.get_swa_buffer(0), manager.get_main_buffer(0), manager.get_index_pages(0))
    torch.cuda.synchronize()
    base = [pool.clone() for pool in pools]

    packs_index_q = csa2_module.DeepseekV41Attention._packs_index_q

    def run(pack):
        monkeypatch.setattr(
            csa2_module.DeepseekV41Attention,
            "_packs_index_q",
            packs_index_q if pack else (lambda self, rows, positions: False),
        )
        for pool, saved in zip(pools, base):
            pool.copy_(saved)
        metadata.reset_routing()
        return model(hidden, positions, metadata)

    def observe(output):
        torch.cuda.synchronize()
        return [output.clone(), metadata.csa2_indices[0].clone(), *(p.clone() for p in pools)]

    with flashinfer_mxfp8_decode_graph_capture():
        with flashinfer_mxfp8_autotune():
            run(True)
        for _ in range(2):
            hidden.normal_()
            side_streams.clear()
            packed_queries.clear()
            expected = observe(run(False))
            assert packed_queries == [True] and 4 not in side_streams
            side_streams.clear()
            packed_queries.clear()
            actual = observe(run(True))
            assert packed_queries == [False] and 4 in side_streams
            for got, want in zip(actual, expected):
                assert torch.equal(got, want)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = run(True)
        for sign in (-1.0, 1.0):
            hidden.mul_(sign)
            for pool, saved in zip(pools, base):
                pool.copy_(saved)
            graph.replay()
            actual = observe(captured)
            expected = observe(run(False))
            for got, want in zip(actual, expected):
                assert torch.equal(got, want)
    torch.cuda.synchronize()


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("module_cache", [2], indirect=True)
@pytest.mark.parametrize("overlap", [True])
@torch.inference_mode()
def test_small_step_query_amax_word_decode_and_graph(monkeypatch, module_cache, overlap):
    """A small step's query RoPE raises Q's amax word; staging waits for it only to finalize."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import kernel
    from tensorrt_llm._torch.attention.backends.sparse.csa2.backend import CSA2TrtllmAttention
    from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import CSA2TrtllmMetadata
    from tensorrt_llm._torch.metadata import KVCacheParams
    from tensorrt_llm._torch.modules.linear import (
        flashinfer_mxfp8_autotune,
        flashinfer_mxfp8_decode_graph_capture,
    )

    # FP8 staging path: keep the direct decode, which takes <= 16-row generation tiles, out.
    monkeypatch.setattr(
        CSA2TrtllmAttention,
        "direct_decode_serves",
        lambda *args: False,
    )
    torch.manual_seed(949)
    manager, request = module_cache
    model, _ = _native_model(
        aux_stream=torch.cuda.Stream() if overlap else None,
        layout=manager.layout,
        kv_cache_dtype="fp8_ds_mla",
    )
    assert model.backend.native_fp8
    for linear in (model.wq_a, model.wq_b, model.wkv):
        linear.quant_method.tune_mxfp8_backends = True
    monkeypatch.setattr(
        "tensorrt_llm._torch.attention.backends.sparse.csa2.module.do_multi_stream", lambda: overlap
    )
    words = []
    original = kernel.derive_stage_kv_scales

    def spy(*args, **kwargs):
        words.append(kwargs.get("q_word") is not None)
        return original(*args, **kwargs)

    monkeypatch.setattr(kernel, "derive_stage_kv_scales", spy)
    metadata = CSA2TrtllmMetadata(max_num_requests=1, max_num_tokens=8, kv_cache_manager=manager)
    metadata.request_ids = [request.py_request_id]
    metadata.num_contexts = 1
    metadata.prompt_lens = [4]
    metadata.seq_lens = torch.tensor([1], dtype=torch.int32, device="cpu")
    hidden = torch.randn(1, 128, device="cuda", dtype=torch.bfloat16)
    metadata.kv_cache_params = KVCacheParams(use_cache=True, num_cached_tokens_per_seq=[0])
    metadata.prepare()
    model(hidden, metadata.csa2_positions, metadata)
    metadata.kv_cache_params = KVCacheParams(use_cache=True, num_cached_tokens_per_seq=[1])
    metadata.num_contexts = 0
    metadata.is_cuda_graph = True
    metadata.prepare()
    positions = metadata.csa2_positions

    def run(word):
        monkeypatch.setattr(model, "_stages_native_fp8_generation", lambda attn_metadata: word)
        metadata.reset_routing()
        return model(hidden, positions, metadata)

    with flashinfer_mxfp8_decode_graph_capture():
        with flashinfer_mxfp8_autotune():
            run(False)
        for _ in range(2):
            hidden.normal_()
            words.clear()
            expected = run(False)
            assert words == [False]
            words.clear()
            actual = run(True)
            assert words == [True]
            assert model._fp8_q_word.item() == 0
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = run(True)
        for sign in (-1.0, 1.0):
            hidden.mul_(sign)
            graph.replay()
            actual = captured.clone()
            expected = run(False)
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.cuda.synchronize()


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "overlap,module_cache",
    [(True, 0), (False, 2), pytest.param(False, (2, "fp8"), id="False-2-fp8")],
    indirect=["module_cache"],
)
@torch.inference_mode()
def test_fp8_query_projection_decode_and_graph(monkeypatch, module_cache, overlap):
    """Decode Q projected straight to E4M3 matches staging's own BF16 Q quantization.

    An overlapped SWA step reduces the selected rows before waiting for Q-B and waits only
    to finalize the staging scale; the native staging launch rescales the E4M3 Q itself.
    Overlapped steps normalize Q on the QKV-A stream and run only Q-B on the auxiliary one.
    """
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import (
        kernel,
        projection,
        query_projection,
    )
    from tensorrt_llm._torch.attention.backends.sparse.csa2.backend import CSA2TrtllmAttention
    from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import CSA2TrtllmMetadata
    from tensorrt_llm._torch.metadata import KVCacheParams
    from tensorrt_llm._torch.modules.linear import (
        flashinfer_mxfp8_autotune,
        flashinfer_mxfp8_decode_graph_capture,
    )
    from tensorrt_llm._torch.modules.multi_stream_utils import private_stream

    # FP8 staging path: keep the direct decode, which takes <= 16-row generation tiles, out.
    monkeypatch.setattr(
        CSA2TrtllmAttention,
        "direct_decode_serves",
        lambda *args: False,
    )
    torch.manual_seed(948)
    manager, request = module_cache
    model, _ = _native_model(
        aux_stream=torch.cuda.Stream() if overlap else None,
        layout=manager.layout,
        kv_cache_dtype="fp8" if manager.swa_cache_format == "swa_fp8" else "fp8_ds_mla",
    )
    assert model.backend.native_fp8
    assert model.backend.swa_cache_format == manager.swa_cache_format
    model._fp8_q_min_tokens = 1
    # The BF16 comparison Q comes from the same MXFP8 GEMM, not the small-M kernel.
    monkeypatch.setattr(model, "_lowm_projects", lambda linear, rows: False)
    for linear in (model.wq_a, model.wq_b, model.wkv):
        linear.quant_method.tune_mxfp8_backends = True
    for owner in ("module", "backend"):
        monkeypatch.setattr(
            f"tensorrt_llm._torch.attention.backends.sparse.csa2.{owner}.do_multi_stream",
            lambda: overlap,
        )
    calls = []
    streams = []
    query_streams = []
    for owner, name in (
        (query_projection, "fp8_query_gemm"),
        (kernel, "quantize_stage_query"),
        (query_projection, "rescale_fp8_query"),
        (projection, "rms_norm_mxfp8"),
    ):

        def spy(*args, _original=getattr(owner, name), _name=name, **kwargs):
            stream = torch.cuda.current_stream().cuda_stream
            if _name in ("fp8_query_gemm", "rms_norm_mxfp8"):
                query_streams.append((_name, stream))
            else:
                streams.append(stream)
            if _name != "rms_norm_mxfp8":
                calls.append(_name)
            return _original(*args, **kwargs)

        monkeypatch.setattr(owner, name, spy)
    side = private_stream(torch.cuda.current_device(), "csa2_query").cuda_stream
    late = []
    derive = kernel.derive_stage_kv_scales

    def derive_spy(*args, **kwargs):
        late.append(kwargs.get("q_ready") is not None)
        return derive(*args, **kwargs)

    monkeypatch.setattr(kernel, "derive_stage_kv_scales", derive_spy)
    metadata = CSA2TrtllmMetadata(max_num_requests=1, max_num_tokens=8, kv_cache_manager=manager)
    metadata.request_ids = [request.py_request_id]
    metadata.num_contexts = 1
    metadata.prompt_lens = [4]
    metadata.seq_lens = torch.tensor([1], dtype=torch.int32, device="cpu")
    hidden = torch.randn(1, 128, device="cuda", dtype=torch.bfloat16)
    metadata.kv_cache_params = KVCacheParams(use_cache=True, num_cached_tokens_per_seq=[0])
    metadata.prepare()
    model(hidden, metadata.csa2_positions, metadata)
    metadata.kv_cache_params = KVCacheParams(use_cache=True, num_cached_tokens_per_seq=[1])
    metadata.num_contexts = 0
    metadata.is_cuda_graph = True
    metadata.prepare()
    positions = metadata.csa2_positions

    def run(fp8_query):
        model._fp8_q_projection = fp8_query
        metadata.reset_routing()
        return model(hidden, positions, metadata)

    with flashinfer_mxfp8_decode_graph_capture():
        with flashinfer_mxfp8_autotune():
            run(False)
        for _ in range(2):
            hidden.normal_()
            calls.clear()
            streams.clear()
            expected = run(False)
            assert calls == ["quantize_stage_query"]
            calls.clear()
            late.clear()
            query_streams.clear()
            actual = run(True)
            assert calls == ["fp8_query_gemm"]
            assert late == [overlap and model.layer.mode == CSA2Mode.SWA]
            # Under multi-stream graphs Q's quantization runs on the side stream beside the row
            # staging.
            current = torch.cuda.current_stream().cuda_stream
            assert streams == [side if overlap else current]
            # The Q norm stays on the QKV-A stream and only Q-B runs on the auxiliary one.
            auxiliary = model.aux_stream.cuda_stream if overlap else current
            assert query_streams == [("rms_norm_mxfp8", current), ("fp8_query_gemm", auxiliary)]
            assert model._fp8_q_word.item() == 0
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = run(True)
        for sign in (-1.0, 1.0):
            hidden.mul_(sign)
            graph.replay()
            actual = captured.clone()
            expected = run(False)
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.cuda.synchronize()


class _RecordingEvent:
    """A CUDA event that reports each record before recording it."""

    def __init__(self, event: torch.cuda.Event, on_record) -> None:
        self._event = event
        self._on_record = on_record

    def record(self, *args, **kwargs):
        self._on_record()
        return self._event.record(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._event, name)


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("module_cache", [pytest.param((0, "fp8"), id="swa-fp8")], indirect=True)
@torch.inference_mode()
def test_prims_ts_early_selection_resolves_swa_slots_first(monkeypatch, module_cache):
    """An overlapped PrimTS SWA decode resolves this forward's SWA slots before the event its
    side-stream compaction waits on, so the compaction never reads the previous step's slots.

    The layer is SWA-only, as the released layout's first layer is: no earlier layer has
    resolved the slots in this forward. The overlapped step matches the serial one bitwise.
    """
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import module as csa2_module
    from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import CSA2TrtllmMetadata
    from tensorrt_llm._torch.metadata import KVCacheParams

    torch.manual_seed(1818)
    manager, request = module_cache
    model, _ = _native_model(
        aux_stream=torch.cuda.Stream(),
        layout=manager.layout,
        kv_cache_dtype="fp8",
        sparse_options={"compute_backend": "prims_ts"},
    )
    assert model.layer.mode == CSA2Mode.SWA and model._compute_helper is not None
    overlap = [False]
    monkeypatch.setattr(csa2_module, "do_multi_stream", lambda: overlap[0])
    metadata = CSA2TrtllmMetadata(max_num_requests=1, max_num_tokens=8, kv_cache_manager=manager)
    metadata.request_ids = [request.py_request_id]
    metadata.num_contexts = 1
    metadata.prompt_lens = [4]
    metadata.seq_lens = torch.tensor([1], dtype=torch.int32, device="cpu")
    hidden = torch.randn(1, 128, device="cuda", dtype=torch.bfloat16)
    metadata.kv_cache_params = KVCacheParams(use_cache=True, num_cached_tokens_per_seq=[0])
    metadata.prepare()
    model(hidden, metadata.csa2_positions, metadata)
    metadata.kv_cache_params = KVCacheParams(use_cache=True, num_cached_tokens_per_seq=[1])
    metadata.num_contexts = 0
    metadata.prepare()
    positions = metadata.csa2_positions
    resolved_at_record = []
    model._selection_start = _RecordingEvent(
        model._selection_start,
        lambda: resolved_at_record.append(getattr(metadata, "_csa2_swa_resolved", None)),
    )

    def run(multi_stream: bool) -> torch.Tensor:
        overlap[0] = multi_stream
        metadata.reset_routing()
        return model(hidden, positions, metadata).clone()

    expected = run(False)
    assert resolved_at_record == []
    actual = run(True)
    torch.cuda.synchronize()
    assert resolved_at_record == [True]
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("overlap", [False, True])
@torch.inference_mode()
def test_native_module_fixed_context_graph(monkeypatch, module_cache, overlap):
    from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import CSA2TrtllmMetadata
    from tensorrt_llm._torch.metadata import KVCacheParams

    torch.manual_seed(947)
    manager, request = module_cache
    model, _ = _native_model(
        aux_stream=torch.cuda.Stream() if overlap else None, layout=manager.layout
    )
    monkeypatch.setattr(
        "tensorrt_llm._torch.attention.backends.sparse.csa2.module.do_multi_stream", lambda: overlap
    )
    metadata = CSA2TrtllmMetadata(max_num_requests=1, max_num_tokens=8, kv_cache_manager=manager)
    metadata.request_ids = [request.py_request_id]
    metadata.num_contexts = 1
    metadata.prompt_lens = [4]
    metadata.seq_lens = torch.tensor([4], dtype=torch.int32, device="cpu")
    metadata.kv_cache_params = KVCacheParams(use_cache=True, num_cached_tokens_per_seq=[0])
    metadata.prepare()
    positions = metadata.csa2_positions
    hidden = torch.randn(4, 128, device="cuda", dtype=torch.bfloat16)
    phases = []
    original = model.backend.forward

    def observe(*args, **kwargs):
        phases.append(args[3].num_contexts)
        return original(*args, **kwargs)

    monkeypatch.setattr(model.backend, "forward", observe)

    def run():
        metadata.reset_routing()
        return model(hidden, positions, metadata)

    baseline = run()
    assert phases[-1] == 1
    metadata.is_cuda_graph = True
    for _ in range(3):
        warmup = run()
    assert phases[-1] == 0
    torch.testing.assert_close(warmup, baseline, atol=0.03, rtol=0.03)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run()
    for sign in (-1.0, 1.0):
        hidden.mul_(sign)
        graph.replay()
        actual = captured.clone()
        expected = run()
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.cuda.synchronize()


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("tokens", [17, 64])
@torch.inference_mode()
def test_large_index_q_uses_unfused_native_path(monkeypatch, tokens):
    torch.manual_seed(948)
    model, _ = _native_model(fused=True)
    qr = torch.randn(tokens, 128, device="cuda", dtype=torch.bfloat16)
    positions = torch.arange(tokens, device="cuda", dtype=torch.int32) % 16
    expected = model._rope(model.index_wq_b(qr).reshape(tokens, 32, 128), positions, 32)
    monkeypatch.setattr(
        "tensorrt_llm._torch.attention.backends.sparse.csa2.kernel.csa2_indexer_q_gemm_rope_fp4",
        lambda *args: pytest.fail("Large prefill must not force many small-M fused launches"),
    )
    actual, scales = model._project_index_q(qr, positions)
    assert scales is None
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_sm103_context_index_rope_pack(monkeypatch: pytest.MonkeyPatch) -> None:
    """The context indexer must see exactly the bytes from MLA RoPE and separate packing."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import projection
    from tensorrt_llm._torch.attention.backends.sparse.csa2.quantization import (
        pack_index_queries_split,
    )
    from tensorrt_llm._torch.attention.backends.sparse.csa2.sm103_support import sm103_aux_supported

    if not sm103_aux_supported():
        pytest.skip("Requires SM103 auxiliary kernels")
    model, _ = _native_model()
    rows = 8192
    q = torch.randn(rows, 32, 128, device="cuda", dtype=torch.bfloat16)
    positions = torch.arange(rows, dtype=torch.int32, device="cuda") % 32
    # Isolate the epilogue from the GEMM and exercise its production dispatch.
    monkeypatch.setattr(projection, "mxfp8_linear_quantized", lambda *args: q)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        data, scales = model._project_index_q((q, q), positions)
    assert scales is not None
    positions.add_(7).remainder_(32)
    q[0, 0, :32] = 0
    q[1, 0, 64] = torch.nan
    q[2, 0, :32] = torch.finfo(torch.bfloat16).tiny
    q[3, 0, :32] = torch.finfo(torch.bfloat16).max
    # BF16 2^-127 multiplied by 2^126 must survive FTZ as E2M1 0.5.
    q[4, 0, :32].view(torch.int16).fill_(0x0040)
    graph.replay()
    assert data[4, 0, :16].eq(0x11).all() and scales[4, 0, 0] == 1
    rotated = model._rope(q.clone(), positions, 32)
    reference = pack_index_queries_split(rotated)
    assert torch.equal(data, reference[0])
    assert torch.equal(scales.view(torch.uint8), reference[1].view(torch.uint8))

    # Separate RoPE rotates its input in place. Give each fallback the original projection.
    monkeypatch.setattr(projection, "mxfp8_linear_quantized", lambda *args: q.clone())
    for disabled in (False, True):
        with monkeypatch.context() as mp:
            if disabled:
                mp.setenv("TRTLLM_CSA2_DISABLE_SM103_INDEXER", "1")
            mp.setattr(
                torch.ops.trtllm,
                "csa2_index_rope_pack_sm103",
                (lambda *args: pytest.fail("disabled SM103 index packing")) if disabled else None,
            )
            fallback, scales = model._project_index_q((q, q), positions)
            assert scales is None
            assert torch.equal(fallback.view(torch.uint8), rotated.view(torch.uint8))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_sm103_prefill_uses_mhc_mxfp8(monkeypatch: pytest.MonkeyPatch) -> None:
    """Compare the mHC producer and the fused projection with the separate prefill quantizer."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import module
    from tensorrt_llm._torch.attention.backends.sparse.csa2.sm103_support import is_sm103_device
    from tensorrt_llm._torch.modules import linear
    from tensorrt_llm._torch.modules.mhc import mhc_cuda

    monkeypatch.setenv("FORCE_DETERMINISTIC", "0")
    monkeypatch.setenv("FORCE_MHC_KERNEL_DETERMINISTIC", "0")
    if not is_sm103_device() or mhc_cuda._get_mega_mhc() is None:
        pytest.skip("Requires SM103 and mega_mhc")
    model, _ = _native_model(hidden_size=5120, q_lora_rank=1280)
    rows, hidden = 8193, 5120
    residual = torch.randn(rows, 4, hidden, device="cuda", dtype=torch.bfloat16)
    with monkeypatch.context() as mp:
        mp.setattr(linear, "IS_FLASHINFER_MXFP8_CUTE_DSL_AVAILABLE", False)
        assert not model.takes_mxfp8_prefill_input(residual)
    if not linear.IS_FLASHINFER_MXFP8_CUTE_DSL_AVAILABLE:
        pytest.skip("Requires FlashInfer CuTe DSL quantization")
    assert model.takes_mxfp8_prefill_input(residual)
    assert not model.takes_mxfp8_prefill_input(residual[:8191])
    with monkeypatch.context() as mp:
        mp.setenv("TRTLLM_CSA2_DISABLE_SM103_INDEXER", "1")
        assert not model.takes_mxfp8_prefill_input(residual)
    x = residual[:, 0].contiguous()
    mix = torch.full((rows, 4), 0.25, device="cuda")
    args = (
        x,
        residual,
        mix,
        torch.full((rows, 4, 4), 0.25, device="cuda"),
        torch.randn(24, 4 * hidden, device="cuda") * 0.01,
        torch.ones(3, device="cuda"),
        torch.zeros(24, device="cuda"),
        4,
        hidden,
        1e-6,
        1e-6,
        1e-6,
        2.0,
        20,
    )
    norm = torch.randn(hidden, device="cuda", dtype=torch.bfloat16)
    norm[:32] = 0
    for i, exponent in enumerate((-126, -124, -121, -120, -119, -118, -117, -116, -40), 1):
        norm[32 * i : 32 * (i + 1)] = 2.0**exponent
    baseline = mhc_cuda.mhc_fused_hc(*args, norm_weight=norm, norm_eps=1e-6, pre_mix_ext=mix)
    result = mhc_cuda.mhc_fused_hc(
        *args, norm_weight=norm, norm_eps=1e-6, pre_mix_ext=mix, mxfp8=True
    )
    for got, want in zip(result[:-1], baseline, strict=True):
        assert torch.equal(got.view(torch.uint8), want.view(torch.uint8))
    normalized, pair = result[3], result[-1]
    assert pair is not None
    ref = module.mxfp8_quantize_activation(baseline[3])
    expected = model._project_query_and_swa(baseline[3], decode_only=False)
    supplied = module.MhcPrefillInput(pair)
    monkeypatch.setattr(
        module, "mxfp8_quantize_activation", lambda x: pytest.fail("unexpected BF16 requantization")
    )
    actual = model._project_query_and_swa(normalized, decode_only=False, prequantized=supplied)
    assert supplied.pair is None
    assert torch.equal(pair[0].view(torch.uint8), ref[0].view(torch.uint8))
    assert torch.equal(pair[1].flatten(), ref[1].flatten())
    for got, want in zip(actual, expected, strict=True):
        assert torch.equal(got.view(torch.uint8), want.view(torch.uint8))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_sm103_context_ob_bands(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each O-B schedule must reuse the caller output and preserve all BF16 bits under replay."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import projection
    from tensorrt_llm._torch.attention.backends.sparse.csa2.sm103_support import is_sm103_device

    if not is_sm103_device():
        pytest.skip("Requires SM103")
    weight = torch.randn(5120, 8192, dtype=torch.bfloat16, device="cuda")
    w, sf = torch.ops.trtllm.mxfp8_quantize(weight, True)
    linear = SimpleNamespace(
        weight=w,
        weight_scale=sf.flatten(),
        dtype=weight.dtype,
        quant_method=SimpleNamespace(needs_native_autotune=False),
        _mxfp8_alpha=torch.ones(1, device="cuda"),
    )
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        # An ordinary O-B warmup must also prepare the short schedule for capture.
        x = torch.randn(3841, 8192, dtype=weight.dtype, device="cuda")
        q, s = torch.ops.trtllm.mxfp8_quantize(x, True)
        projection.dense_or_native_mxfp8_gemm(linear, q, s)
        assert projection.dense_mxfp8_gemm_compiled(x.device, 5120, 8192, 3585)
        for rows in (3584, 3585, 3840, 3841):
            schedule = projection._dense_schedule(x.device, 5120, 8192, rows)
            assert schedule[1] == ((2, 1) if rows in (3585, 3840) else (2, 2))
            q, s = torch.ops.trtllm.mxfp8_quantize(x[:rows], True)
            out = x.new_empty(rows, 5120)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                actual = projection.dense_or_native_mxfp8_gemm(linear, q, s, out=out)
            assert actual.data_ptr() == out.data_ptr()
            q.view(torch.uint8).bitwise_xor_(128)
            out.fill_(torch.nan)
            graph.replay()
            with monkeypatch.context() as mp:
                mp.setenv("TRTLLM_CSA2_DISABLE_SM103_INDEXER", "1")
                ref = projection.dense_or_native_mxfp8_gemm(linear, q, s)
            assert torch.equal(out.view(torch.int16), ref.view(torch.int16))


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("ratio", [1, 2])
@torch.inference_mode()
def test_fused_compression_step_matches_native(monkeypatch, ratio):
    """Steps of two requests through the one-launch compression leave the paged state the native
    kernel leaves and match its latents and index K."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2.compressor import (
        CSA2CompressionBatch,
        CSA2Compressor,
    )

    torch.manual_seed(2604)
    hidden, width, page_size, pages = 256, 512, 4, 16
    with torch.device("cuda"):
        compressor = CSA2Compressor(hidden, width, ratio, 1e-6)
        index_wk = nn.Linear(width, 128, bias=False, dtype=torch.bfloat16)
        for parameter in (*compressor.parameters(), *index_wk.parameters()):
            parameter.normal_(std=0.05)
        compressor.norm.weight.normal_(1.0, 0.2)
        native = (
            torch.randn(pages, page_size, width),
            torch.randn(pages, page_size, width),
        )
        fused = native[0].clone(), native[1].clone()
        kv_pages, score_pages = (torch.randperm(pages).int().view(2, 8) for _ in range(2))

    def ints(values):
        return torch.tensor(values, device="cuda", dtype=torch.int32)

    fuses = CSA2Compressor._fuses
    starts = [0, 0]
    # Odd and even starts: windows of two new positions and windows completing a cached one.
    for lengths in ((3, 1), (1, 5), (2, 2), (6, 3), (1, 1)):
        x = torch.randn(sum(lengths), hidden, device="cuda", dtype=torch.bfloat16)
        ends = [start + length for start, length in zip(starts, lengths)]
        windows = [end // 2 - start // 2 for start, end in zip(starts, ends)]

        def batch(pools: tuple[torch.Tensor, torch.Tensor]):
            if ratio == 1:
                return None
            return CSA2CompressionBatch(
                *pools,
                kv_pages,
                score_pages,
                ints(ends),
                ints(starts),
                ints([0, lengths[0], sum(lengths)]),
                ints([0, windows[0], sum(windows)]),
                sum(lengths),
                page_size,
                max(-(-length // 2) for length in lengths),
            )

        monkeypatch.setattr(
            CSA2Compressor,
            "_fuses",
            lambda *args: False,
        )
        latent_ref, index_ref = compressor.project(x, batch(native), index_wk)
        monkeypatch.setattr(
            CSA2Compressor,
            "_fuses",
            fuses,
        )
        assert compressor._fuses(x, batch(fused), index_wk.weight)
        latent, index_k = compressor.project(x, batch(fused), index_wk)
        for pool, pool_ref in zip(fused, native):
            torch.testing.assert_close(pool, pool_ref, atol=0, rtol=0)
        # The norm's parallel FP32 reduction can move a value across one BF16 boundary.
        torch.testing.assert_close(latent, latent_ref, atol=0, rtol=1 / 128)
        torch.testing.assert_close(index_k, index_wk(latent), atol=1e-3, rtol=1 / 128)
        starts = ends


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("rows", [6, 64])
@torch.inference_mode()
def test_decode_index_source_projections_match_cublas(monkeypatch, rows):
    """Decode-graph steps of up to 64 rows run the compressor and index head-weight projections on
    the small-M kernel and match the cuBLAS projections to BF16 rounding; other forwards keep
    cuBLAS."""
    from tensorrt_llm._torch.modules import low_m_gemm
    from tensorrt_llm._torch.modules.linear import flashinfer_mxfp8_decode_graph_capture

    if not low_m_gemm.lowm_fp8_supported():
        pytest.skip("The small-M kernel runs on SM100/SM103")
    torch.manual_seed(2605)
    model, _ = _native_model(q_lora_rank=1280, hidden_size=5120)
    calls = []
    lowm = low_m_gemm.bf16_lowm_linear

    def spy(x, weight, *args, **kwargs):
        calls.append(tuple(weight.shape))
        return lowm(x, weight, *args, **kwargs)

    monkeypatch.setattr(low_m_gemm, "bf16_lowm_linear", spy)
    x = torch.randn(rows, 5120, device="cuda", dtype=torch.bfloat16)

    def project():
        latent, index_k = model.compressor.project(x, None, model.index_wk)
        return latent, index_k, model._project_index_weights(x)

    project()
    assert not calls
    with flashinfer_mxfp8_decode_graph_capture():
        latent, index_k, weights = project()
    small_m = set(calls)
    calls.clear()
    expected_latent = model.compressor.norm(model.compressor.wkv(x))
    expected_index_k = model.index_wk(expected_latent)
    expected_weights = model.index_weights_proj(x).float() * model._index_weight_scale
    assert not calls
    assert small_m == {
        tuple(model.compressor.wkv.weight.shape),
        tuple(model.index_weights_proj.weight.shape),
    }
    # FP32 sums in another order than cuBLAS's, each rounded once to BF16.
    for actual, expected in (
        (latent, expected_latent),
        (index_k, expected_index_k),
        (weights, expected_weights),
    ):
        torch.testing.assert_close(
            actual.float(), expected.float(), rtol=0, atol=1e-2 * expected.abs().max().item()
        )


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("width", [128, 512, 1280])
@torch.inference_mode()
def test_rms_norm_native_single_rounding(monkeypatch, width):
    from tensorrt_llm._torch import custom_ops
    from tensorrt_llm._torch.modules.rms_norm import RMSNorm

    calls = []
    original = custom_ops.flashinfer_rmsnorm

    def native(*args):
        calls.append(tuple(args[0].shape))
        return original(*args)

    monkeypatch.setattr(custom_ops, "flashinfer_rmsnorm", native)
    x = torch.tensor([1.0, 2.0], device="cuda", dtype=torch.bfloat16).repeat(3, width // 2)
    weight = torch.linspace(0.3, 2.1, width, device="cuda").bfloat16()
    norm = RMSNorm(hidden_size=width, eps=1e-20, dtype=torch.bfloat16).cuda()
    norm.weight.data.copy_(weight)
    normalized = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-20)
    expected = (normalized * weight.float()).bfloat16()
    extra_rounding = normalized.bfloat16() * weight
    assert bool((extra_rounding != expected).any())
    actual = norm(x)
    assert calls == [(3, width)]
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.manual_seed(949)
    x.normal_()
    reference = (
        x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-20) * weight.float()
    ).bfloat16()
    # Parallel FP32 reduction/rsqrt can move a value across one BF16 boundary.
    torch.testing.assert_close(norm(x), reference, atol=0, rtol=1 / 128)
    if width == 1280 and torch.cuda.get_device_capability() in ((10, 0), (10, 3)):
        from tensorrt_llm._torch.attention.backends.sparse.csa2.projection import rms_norm_mxfp8

        for values in (x, torch.zeros_like(x), x.repeat(1, 2)[:, :width]):
            normalized, quantized, scales = rms_norm_mxfp8(values, weight, 1e-20)
            torch.testing.assert_close(normalized, norm(values), atol=0, rtol=1 / 128)
            ref_quantized, ref_scales = torch.ops.trtllm.mxfp8_quantize(normalized, True)
            torch.testing.assert_close(
                quantized.view(torch.uint8), ref_quantized.view(torch.uint8), atol=0, rtol=0
            )
            rows = torch.arange(3, device="cuda")[:, None]
            blocks = torch.arange(width // 32, device="cuda")[None, :]
            offsets = blocks // 4 * 512 + rows * 16 + blocks % 4
            torch.testing.assert_close(scales[offsets], ref_scales[offsets], atol=0, rtol=0)


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("quantization,block", [("bf16", 32), ("mxfp8", 32), ("mxfp8", 128)])
@torch.inference_mode()
def test_packed_output_inverse_rope_module_and_graph(
    monkeypatch, module_cache, quantization, block
):
    if torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("SM100 packed attention")

    from dataclasses import replace

    from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import CSA2TrtllmMetadata
    from tensorrt_llm._torch.metadata import KVCacheParams

    torch.manual_seed(950)
    manager, request = module_cache
    model, _ = _native_model(
        layout=manager.layout,
        attention_heads=16,
        projection_quantization=quantization,
        grouped_block=block,
        sparse_options={"use_packed_sparse_attention": True, "fuse_packed_output_rope": True},
    )
    metadata = CSA2TrtllmMetadata(max_num_requests=1, max_num_tokens=8, kv_cache_manager=manager)
    metadata.request_ids = [request.py_request_id]
    metadata.num_contexts = 1
    metadata.prompt_lens = [4]
    metadata.seq_lens = torch.tensor([4], dtype=torch.int32, device="cpu")
    metadata.kv_cache_params = KVCacheParams(use_cache=True, num_cached_tokens_per_seq=[0])
    metadata.is_cuda_graph = True
    metadata.prepare()
    hidden = torch.randn(4, 128, device="cuda", dtype=torch.bfloat16)
    positions = metadata.csa2_positions
    inverse_calls = []
    native_rope = torch.ops.trtllm.mla_rope_inplace

    def observe_rope(x, *args):
        if args[5]:
            inverse_calls.append(x.shape)
        return native_rope(x, *args)

    monkeypatch.setattr(torch.ops.trtllm, "mla_rope_inplace", observe_rope)
    projected = []
    original_projection = model._project_output

    def observe_projection(*args, **kwargs):
        projected.append(kwargs.get("inverse_rope_applied", False))
        return original_projection(*args, **kwargs)

    monkeypatch.setattr(model, "_project_output", observe_projection)

    def run():
        metadata.reset_routing()
        return model(hidden, positions, metadata)

    enabled = model.backend.sparse_params
    model.backend.sparse_params = replace(enabled, fuse_packed_output_rope=False)
    baseline = run()
    assert projected[-1] is False
    model.backend.sparse_params = enabled
    inverse_calls.clear()
    for _ in range(3):
        actual = run()
    expected_fusion = not (quantization == "mxfp8" and block == 128)
    assert projected[-1] == expected_fusion
    assert not inverse_calls  # reducer rotates, or grouped128 fused quantizer owns rotation
    torch.testing.assert_close(actual, baseline, atol=0.02, rtol=0.02)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run()
    for sign in (-1.0, 1.0):
        hidden.mul_(sign)
        graph.replay()
        actual = captured.clone()
        expected = run()
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.cuda.synchronize()


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("quantization", ["bf16", "mxfp8"])
@torch.inference_mode()
def test_two_rank_module_projection_parity(monkeypatch, quantization):
    from tensorrt_llm._torch.attention.backends.sparse.csa2.cache_manager import CSA2CacheManager
    from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import CSA2TrtllmMetadata
    from tensorrt_llm._torch.attention.backends.sparse.csa2.params import CSA2Layout
    from tensorrt_llm._torch.metadata import KVCacheParams
    from tensorrt_llm._torch.nccl_window_tensor_scope import nccl_window_tensor_scope
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest
    from tensorrt_llm._utils import mpi_rank, mpi_world_size
    from tensorrt_llm.bindings import DataType, SamplingConfig
    from tensorrt_llm.bindings.internal.batch_manager import CacheType
    from tensorrt_llm.llmapi.llm_args import KvCacheConfig
    from tensorrt_llm.mapping import Mapping

    if mpi_world_size() != 2:
        pytest.skip("Requires exactly two MPI ranks, each bound to its own GPU")
    torch.manual_seed(951)
    layout = CSA2Layout((1,), (0,), (0,), index_topk=32, window_size=4)
    tp_mapping = Mapping(world_size=2, rank=mpi_rank(), tp_size=2)
    model, checkpoint = _native_model(
        layout=layout,
        attention_heads=16,
        num_groups=4,
        mapping=tp_mapping,
        projection_quantization=quantization,
    )
    reference, _ = _native_model(
        layout=layout,
        attention_heads=16,
        num_groups=4,
        mapping=Mapping(),
        projection_quantization=quantization,
    )
    reference.load_hf_weights(checkpoint)
    assert model.wq_b.out_features * 2 == reference.wq_b.out_features
    assert model.o_b_proj.in_features * 2 == reference.o_b_proj.in_features
    assert model.o_b_proj.all_reduce is not None
    reductions = []
    native_reduce = model.o_b_proj.all_reduce.forward

    def observe_reduction(*args, **kwargs):
        reductions.append(args[0].shape)
        return native_reduce(*args, **kwargs)

    monkeypatch.setattr(model.o_b_proj.all_reduce, "forward", observe_reduction)
    generator = torch.Generator(device="cuda").manual_seed(952)
    hidden = torch.randn(3, 128, device="cuda", dtype=torch.bfloat16, generator=generator)
    resources = []

    def fresh_metadata(mapping):
        manager = CSA2CacheManager(
            KvCacheConfig(
                enable_block_reuse=False,
                max_gpu_total_bytes=128 << 20,
                enable_swa_scratch_reuse=True,
                dtype="fp8_ds_mla",
            ),
            CacheType.SELFKONLY,
            num_layers=1,
            tokens_per_block=128,
            max_seq_len=128,
            max_batch_size=1,
            max_input_len=3,
            max_num_tokens=3,
            mapping=mapping,
            dtype=DataType.BF16,
            vocab_size=128,
            layout=layout,
        )
        assert not manager._encoder_replay_enabled
        request = LlmRequest(
            request_id=953,
            max_new_tokens=1,
            input_tokens=[1, 2, 3],
            sampling_config=SamplingConfig(),
            is_streaming=False,
        )
        resources.append((manager, request))
        assert manager.prepare_context(request)
        assert manager.resize_context(request, request.context_chunk_size)
        manager._stream.synchronize()
        metadata = CSA2TrtllmMetadata(
            max_num_requests=1, max_num_tokens=3, kv_cache_manager=manager
        )
        metadata.request_ids = [request.py_request_id]
        metadata.seq_lens = torch.tensor([3], dtype=torch.int32, device="cpu")
        metadata.num_contexts = 1
        metadata.prompt_lens = [3]
        metadata.kv_cache_params = KVCacheParams(use_cache=True, num_cached_tokens_per_seq=[0])
        metadata.prepare()
        return metadata

    try:
        tp_metadata = fresh_metadata(tp_mapping)
        reference_metadata = fresh_metadata(Mapping())
        # The eager TP=2 O-B all-reduce may return an NCCL window tensor, whose
        # lease must end at a scope rather than at its tensor destructor.
        with nccl_window_tensor_scope(hidden):
            # Both ranks execute both calls, including any shared startup/tuning
            # collectives. The reference has replicated heads and no TP reduction.
            actual = model(hidden, tp_metadata.csa2_positions, tp_metadata)
            expected = reference(hidden, reference_metadata.csa2_positions, reference_metadata)
            torch.cuda.synchronize()
            assert reductions == [torch.Size([3, 128])]
            # Each TP shard rounds its O-B accumulation to BF16 before summation;
            # the reference rounds once after a full-width accumulation.
            torch.testing.assert_close(actual, expected, atol=0.04, rtol=0.04)
    finally:
        for manager, request in resources:
            manager.free_resources(request)
            manager.shutdown()


@pytest.fixture
def replay_module_factory(monkeypatch):
    from tensorrt_llm._torch.attention.backends.interface import (
        PositionalEmbeddingParams,
        RopeParams,
    )
    from tensorrt_llm._torch.attention.backends.sparse.csa2.cache_manager import CSA2CacheManager
    from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import CSA2TrtllmMetadata
    from tensorrt_llm._torch.attention.backends.sparse.csa2.module import DeepseekV41Attention
    from tensorrt_llm._torch.attention.backends.sparse.csa2.params import CSA2Layout
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest
    from tensorrt_llm._utils import is_sm_100f
    from tensorrt_llm.bindings import DataType, SamplingConfig
    from tensorrt_llm.bindings.internal.batch_manager import CacheType
    from tensorrt_llm.functional import PositionEmbeddingType
    from tensorrt_llm.llmapi.llm_args import KvCacheConfig
    from tensorrt_llm.mapping import Mapping

    # The replay checks compare with a BF16 reference of the native provider's attention;
    # PrimTS's E4M3 attention has its own accuracy tests. Only SM100-family GPUs default to
    # PrimTS; the others keep their default provider.
    if is_sm_100f():
        monkeypatch.setenv("TRTLLM_CSA2_COMPUTE_BACKEND", "trtllm")
    resources = []

    def create(ratio, input_length=8):
        layout = CSA2Layout((ratio,), (0,), (0,), index_topk=16, window_size=4)
        manager = CSA2CacheManager(
            KvCacheConfig(
                enable_block_reuse=False,
                max_gpu_total_bytes=128 << 20,
                enable_swa_scratch_reuse=True,
                dtype="fp8_ds_mla",
            ),
            CacheType.SELFKONLY,
            num_layers=1,
            tokens_per_block=128,
            max_seq_len=128,
            max_batch_size=1,
            max_input_len=16,
            max_num_tokens=16,
            mapping=Mapping(),
            dtype=DataType.BF16,
            vocab_size=128,
            layout=layout,
        )
        request = LlmRequest(
            request_id=954,
            max_new_tokens=8,
            input_tokens=list(range(input_length)),
            sampling_config=SamplingConfig(),
            is_streaming=False,
        )
        resources.append((manager, request))
        assert manager.prepare_context(request)
        assert manager.resize_context(request, request.context_chunk_size)
        manager._stream.synchronize()
        metadata = CSA2TrtllmMetadata(
            max_num_requests=1, max_num_tokens=16, kv_cache_manager=manager
        )
        metadata.request_ids = [request.py_request_id]
        metadata.num_contexts = 1
        metadata.prompt_lens = [input_length]
        with torch.device("cuda"):
            model = DeepseekV41Attention(
                layout,
                0,
                PositionalEmbeddingParams(
                    type=PositionEmbeddingType.rope_gptj,
                    rope=RopeParams(dim=64, theta=160000, max_positions=128),
                    is_neox=False,
                ),
                hidden_size=32,
                num_heads=8,
                q_lora_rank=32,
                o_lora_rank=16,
                num_groups=2,
                index_heads=8,
            )
            for name, parameter in model.named_parameters():
                parameter.fill_(1) if name.endswith("norm.weight") else parameter.normal_(std=0.1)
            if ratio == 2:
                # Equal gates isolate replay boundary/state restoration from
                # softmax rounding (nonuniform gates have separate coverage).
                model.compressor.wkv_gate.weight[512:].zero_()
            hidden = torch.randn(input_length + 1, 32, dtype=torch.bfloat16)
        return model, manager, metadata, hidden

    yield create
    for manager, request in resources:
        manager.free_resources(request)
        manager.shutdown()


def _prepare_replay_step(metadata, start, end, cached=None, decoder=False):
    from tensorrt_llm._torch.metadata import KVCacheParams

    metadata.seq_lens = torch.tensor([end - start], dtype=torch.int32, device="cpu")
    metadata.kv_cache_params = KVCacheParams(use_cache=True, num_cached_tokens_per_seq=[start])
    if cached is not None:
        metadata.set_swa_bounded_replay([cached], decoder=decoder)
    metadata.prepare()


def _reference_global_rows(model, source, first_position):
    from tensorrt_llm._torch.attention.backends.sparse.csa2.quantization import (
        pack_rows,
        unpack_rows,
    )

    ratio = model.layer.compress_ratio
    if ratio == 2:
        complete = source.shape[0] // 2
        values, gates = (
            part[: complete * 2].reshape(complete, 2, 512)
            for part in model.compressor.wkv_gate(source).float().split(512, dim=-1)
        )
        projected = (values * gates.softmax(1)).sum(1).bfloat16()
    else:
        projected = model.compressor.wkv(source)
    latent = _norm(projected, model.compressor.norm.weight, model.eps)
    positions = (
        torch.arange(latent.shape[0], device="cuda", dtype=torch.int32) * ratio + first_position
    )
    rotated = _rotate(latent.unsqueeze(1), positions, model.rotary_emb.rotary_cos_sin).squeeze(1)
    return unpack_rows(pack_rows(rotated, "main"), 512, "main")


def _reference_bounded_output(model, hidden, positions, global_rows):
    from tensorrt_llm._torch.attention.backends.sparse.csa2.quantization import (
        pack_rows,
        unpack_rows,
    )

    qrank = _norm(F.linear(hidden, model.wq_a.weight), model.q_norm.weight, model.eps)
    query = _rotate(
        F.linear(qrank, model.wq_b.weight).reshape(-1, 8, 512),
        positions,
        model.rotary_emb.rotary_cos_sin,
    )
    swa = _norm(F.linear(hidden, model.wkv.weight), model.kv_norm.weight, model.eps)
    swa = _rotate(swa.unsqueeze(1), positions, model.rotary_emb.rotary_cos_sin).squeeze(1)
    swa = unpack_rows(pack_rows(swa, "swa"), 512, "swa")
    outputs = []
    for row, position in enumerate(positions.tolist()):
        visible = (position + 1) // model.layer.compress_ratio
        selected = torch.cat((swa[max(0, row - 3) : row + 1], global_rows[:visible]))
        scores = torch.einsum("hd,kd->hk", query[row].float(), selected.float()) * 512**-0.5
        probs = torch.cat((scores, model.attn_sink[:, None]), -1).softmax(-1)[..., :-1]
        outputs.append(torch.einsum("hk,kd->hd", probs, selected.float()).bfloat16())
    output = _rotate(torch.stack(outputs), positions, model.rotary_emb.rotary_cos_sin, inverse=True)
    latent = torch.einsum("qgd,grd->qgr", output.reshape(-1, 2, 2048), model.o_a_proj).flatten(1)
    return F.linear(latent, model.o_b_proj.weight)


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_encoder_bounded_replay_preserves_global_and_truncates_swa(
    monkeypatch, replay_module_factory
):
    from tensorrt_llm._torch.attention.backends.sparse.csa2.cache_manager import CSA2CacheRole
    from tensorrt_llm._torch.attention.backends.sparse.csa2.quantization import unpack_rows

    torch.manual_seed(955)
    model, manager, metadata, hidden = replay_module_factory(2)
    _prepare_replay_step(metadata, 0, 5)
    model(hidden[:5], metadata.csa2_positions, metadata)
    old_slots = metadata.csa2_main_write_slots[0]
    old_slots = old_slots[old_slots >= 0].clone()
    old_main = manager.get_main_buffer(0)[old_slots].clone()
    old_index = read_index_rows(manager.get_index_pages(0), old_slots).clone()
    manager.get_swa_buffer(0).fill_(255)
    for role in (CSA2CacheRole.COMPRESSOR_KV, CSA2CacheRole.COMPRESSOR_SCORE):
        manager.get_buffers(0, role).fill_(float("nan"))
    replay = hidden[1:8].clone()
    replay[:4].add_(0.125)  # model-layer replay inputs may be approximate
    seen = []
    project = model.compressor.project

    def observe(x, batch, index_wk):
        seen.append(x.clone())
        return project(x, batch, index_wk)

    monkeypatch.setattr(model.compressor, "project", observe)
    _prepare_replay_step(metadata, 1, 8, cached=5)
    actual = model(replay, metadata.csa2_positions, metadata)
    assert len(seen) == 1 and seen[0].shape[0] == 4
    torch.testing.assert_close(seen[0], replay[3:], atol=0, rtol=0)
    torch.testing.assert_close(manager.get_main_buffer(0)[old_slots], old_main, atol=0, rtol=0)
    torch.testing.assert_close(
        read_index_rows(manager.get_index_pages(0), old_slots), old_index, atol=0, rtol=0
    )
    assert int((metadata.csa2_swa_indices[0][0] >= 0).sum()) == 1
    expected_global = torch.cat(
        (unpack_rows(old_main, 512, "main"), _reference_global_rows(model, replay[3:], 4))
    )
    expected = _reference_bounded_output(model, replay, metadata.csa2_positions, expected_global)
    torch.testing.assert_close(actual, expected, atol=0.03, rtol=0.03)


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "ratio,cached,decoder", [(1, 5, False), (2, 4, False), (2, 5, False), (1, 5, True)]
)
@torch.inference_mode()
def test_pure_replay_skips_global_projection_and_restores_odd_state(
    monkeypatch, replay_module_factory, ratio, cached, decoder
):
    from dataclasses import replace

    from tensorrt_llm._torch.attention.backends.sparse.csa2.cache_manager import CSA2CacheRole
    from tensorrt_llm._torch.attention.backends.sparse.csa2.quantization import (
        pack_rows,
        unpack_rows,
    )

    torch.manual_seed(956)
    model, manager, metadata, hidden = replay_module_factory(ratio)
    _prepare_replay_step(metadata, 0, cached)
    model(hidden[:cached], metadata.csa2_positions, metadata)
    slots = metadata.csa2_main_write_slots[0]
    slots = slots[slots >= 0].clone()
    old_main = manager.get_main_buffer(0)[slots].clone()
    old_index = read_index_rows(manager.get_index_pages(0), slots).clone()
    manager.get_swa_buffer(0).fill_(255)
    if ratio == 2:
        for role in (CSA2CacheRole.COMPRESSOR_KV, CSA2CacheRole.COMPRESSOR_SCORE):
            manager.get_buffers(0, role).fill_(float("nan"))
    # Decoder replay starts at its bounded-replay window, not at the SWA window.
    start = manager.get_swa_replay_ranges([cached], decoder=decoder)[0][0]
    replay = hidden[start:cached].clone().add_(0.125)
    counts = []
    projection = model.compressor.wkv_gate if ratio == 2 else model.compressor.wkv
    forward = projection.forward

    def observe(x):
        counts.append(x.shape[0])
        return forward(x)

    monkeypatch.setattr(projection, "forward", observe)
    _prepare_replay_step(metadata, start, cached, cached=cached, decoder=decoder)
    actual = model(replay, metadata.csa2_positions, metadata)
    assert counts == ([1] if ratio == 2 and cached % 2 and not decoder else [])
    torch.testing.assert_close(manager.get_main_buffer(0)[slots], old_main, atol=0, rtol=0)
    torch.testing.assert_close(
        read_index_rows(manager.get_index_pages(0), slots), old_index, atol=0, rtol=0
    )
    assert bool((metadata.csa2_main_write_slots[0] < 0).all())
    expected = _reference_bounded_output(
        model, replay, metadata.csa2_positions, unpack_rows(old_main, 512, "main")
    )
    torch.testing.assert_close(actual, expected, atol=0.03, rtol=0.03)
    if ratio == 2 and cached % 2:
        _prepare_replay_step(metadata, cached, cached + 1)
        batch = metadata.get_compression_batch(0)
        page, offset = divmod(cached - 1, batch.page_size)
        tail = replay[-1:]
        expected_kv, expected_score = (
            part[0]
            for part in F.linear(tail, model.compressor.wkv_gate.weight).float().split(512, -1)
        )
        torch.testing.assert_close(
            batch.kv_state[batch.kv_page_table[0, page], offset], expected_kv, atol=0, rtol=0
        )
        torch.testing.assert_close(
            batch.score_state[batch.score_page_table[0, page], offset],
            expected_score,
            atol=0,
            rtol=0,
        )

        # Seed an independent continuation with only the expected raw tail.
        # Matching the one-token arithmetic avoids FP4 threshold flips from
        # independently quantizing a two-token GEMM reference.
        reference_batch = replace(
            batch,
            kv_state=torch.full_like(batch.kv_state[:1], float("nan")),
            score_state=torch.full_like(batch.score_state[:1], float("nan")),
            kv_page_table=torch.zeros_like(batch.kv_page_table),
            score_page_table=torch.zeros_like(batch.score_page_table),
        )
        reference_batch.kv_state[0, offset].copy_(expected_kv)
        reference_batch.score_state[0, offset].copy_(expected_score)
        next_hidden = hidden[cached : cached + 1]
        reference_latent = model.compressor(next_hidden, reference_batch)
        reference_position = torch.tensor([cached - 1], dtype=torch.int32, device=tail.device)
        expected_row = pack_rows(
            model._rope(reference_latent.unsqueeze(1), reference_position, 1).squeeze(1), "main"
        )
        model(next_hidden, metadata.csa2_positions, metadata)
        new_slots = metadata.csa2_main_write_slots[0]
        new_slots = new_slots[new_slots >= 0]
        torch.testing.assert_close(
            manager.get_main_buffer(0)[new_slots], expected_row, atol=0, rtol=0
        )


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_bounded_replay_full_module_graph_changes_hit_position(replay_module_factory):
    from tensorrt_llm._torch.attention.backends.sparse.csa2.cache_manager import CSA2CacheRole
    from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import CSA2TrtllmMetadata

    torch.manual_seed(957)
    model, manager, seed_metadata, hidden = replay_module_factory(2, input_length=12)

    def new_metadata(graph=False):
        result = CSA2TrtllmMetadata(max_num_requests=1, max_num_tokens=16, kv_cache_manager=manager)
        result.request_ids = list(seed_metadata.request_ids)
        result.num_contexts = 1
        result.prompt_lens = [12]
        result.is_cuda_graph = graph
        return result

    eager_metadata = new_metadata()
    graph_metadata = new_metadata(graph=True)
    replay_input = torch.empty(7, 32, device="cuda", dtype=torch.bfloat16)

    def seed(cached):
        _prepare_replay_step(seed_metadata, 0, cached)
        model(hidden[:cached], seed_metadata.csa2_positions, seed_metadata)
        slots = seed_metadata.csa2_main_write_slots[0]
        return slots[slots >= 0].clone()

    def drop_local_state():
        manager.get_swa_buffer(0).fill_(255)
        for role in (CSA2CacheRole.COMPRESSOR_KV, CSA2CacheRole.COMPRESSOR_SCORE):
            manager.get_buffers(0, role).fill_(float("nan"))

    def run_graph_body():
        graph_metadata.reset_routing()
        return model(replay_input, graph_metadata.csa2_positions, graph_metadata)

    captured = None
    graph = None
    pointers = None
    for cached in (5, 7):
        start, end = cached - 4, cached + 3
        replay_input.copy_(hidden[start:end])
        replay_input[:4].add_(0.125)
        seed(cached)
        drop_local_state()
        _prepare_replay_step(eager_metadata, start, end, cached=cached)
        expected = model(replay_input, eager_metadata.csa2_positions, eager_metadata).clone()
        # Reset real GLOBAL contents to this hit position's seeded prefix,
        # then remove local state again before executing the captured path.
        slots = seed(cached)
        old_main = manager.get_main_buffer(0)[slots].clone()
        old_index = read_index_rows(manager.get_index_pages(0), slots).clone()
        _prepare_replay_step(graph_metadata, start, end, cached=cached)
        current_pointers = (
            graph_metadata.csa2_positions.data_ptr(),
            graph_metadata.get_compressed_positions(0).data_ptr(),
            graph_metadata.get_compression_batch(0).start_positions.data_ptr(),
        )
        if graph is None:
            for _ in range(3):
                drop_local_state()
                run_graph_body()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured = run_graph_body()
            pointers = current_pointers
        else:
            assert current_pointers == pointers
        drop_local_state()
        graph.replay()
        torch.cuda.synchronize()
        # The oracle uses the same approximate/truncated replay policy,
        # not a full-prefix reconstruction. Context/gen kernels can differ
        # by ordinary BF16 reduction rounding.
        torch.testing.assert_close(captured, expected, atol=0.03, rtol=0.03)
        torch.testing.assert_close(manager.get_main_buffer(0)[slots], old_main, atol=0, rtol=0)
        torch.testing.assert_close(
            read_index_rows(manager.get_index_pages(0), slots), old_index, atol=0, rtol=0
        )


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("strategy", [None, "NCCL"], ids=["default-auto", "explicit-nccl"])
def test_tp_output_projection_uses_requested_allreduce_strategy(strategy):
    from tensorrt_llm._torch.distributed import AllReduceStrategy
    from tensorrt_llm._utils import mpi_rank, mpi_world_size
    from tensorrt_llm.mapping import Mapping

    if mpi_world_size() != 2:
        pytest.skip("Requires two MPI ranks")
    torch.cuda.set_device(mpi_rank())
    requested = None if strategy is None else AllReduceStrategy.NCCL
    model, _ = _native_model(
        fused=False,
        projection_quantization="bf16",
        mapping=Mapping(world_size=2, rank=mpi_rank(), tp_size=2),
        allreduce_strategy=requested,
    )
    assert model.o_b_proj.all_reduce is not None
    assert model.o_b_proj.all_reduce.strategy == (
        AllReduceStrategy.AUTO if requested is None else requested
    )
    assert not model.o_b_proj.use_fused_gemm_allreduce


def test_checkpoint_owned_config_and_cache_factory():
    text = dict(
        compress_ratios=[0, 2, 2, 1],
        kv_source_layer_ids=[1, 3],
        index_source_layer_ids=[1, 2, 3],
        candidate_source_layer_id=3,
        candidate_topk_blocks=4,
        candidate_block_size=8,
        index_topk=16,
        sliding_window=128,
    )
    config = TypeAdapter(SparseAttentionConfig).validate_python({"algorithm": "csa2"})
    assert isinstance(config, CSA2SparseAttentionConfig)
    # The config carries no geometry: only the selector plus runtime knobs, and
    # staging stays unset so the backend decides it from its own support.
    expected = {
        "algorithm": "csa2",
        "use_fp8_staging": None,
        "indexer_max_chunk_size": None,
        "q_split_threshold": 8192,
        "skip_indexer_for_short_seqs": True,
        "use_cute_dsl_topk": True,
        "use_cute_dsl_paged_mqa_logits": False,
        "enable_heuristic_topk": False,
        "use_self_sampling_topk": True,
        "use_gvr_emission": False,
        "enable_mxfp8_splitk": False,
    }
    assert {key: config.model_dump()[key] for key in expected} == expected
    assert not config.needs_separate_short_long_cuda_graphs()
    lowered = config.to_sparse_params(pretrained_config={"text_config": text})
    metadata = config.to_sparse_metadata_params(pretrained_config=SimpleNamespace(**text))
    assert lowered.layout == metadata.layout
    assert lowered.use_fp8_staging is None
    assert not lowered.enable_mxfp8_splitk
    tuned = CSA2SparseAttentionConfig(
        indexer_max_chunk_size=4096,
        q_split_threshold=-1,
        use_cute_dsl_topk=False,
        enable_mxfp8_splitk=True,
    )
    tuned_params = tuned.to_sparse_params(pretrained_config={"text_config": text})
    assert not tuned_params.use_cute_dsl_topk
    assert tuned_params.enable_mxfp8_splitk
    tuned_metadata = tuned.to_sparse_metadata_params(pretrained_config=SimpleNamespace(**text))
    assert (tuned_metadata.indexer_max_chunk_size, tuned_metadata.q_split_threshold) == (4096, -1)
    assert metadata.layout.compress_ratios == (0, 2, 2, 1)
    assert get_sparse_attn_kv_cache_manager(config) is CSA2CacheManager
    assert config.supports_backend("pytorch")
    assert not config.supports_backend("autodeploy")


def test_release_layout():
    layout = CSA2Layout(
        (0, 0) + (2,) * 18 + (1,) * 20 + (0,) * 3,
        (2, 8, 14, 20),
        (2, 8, 14, 20, 24, 28, 32, 36),
        20,
    )
    assert Counter(layout.layer(i).mode for i in range(40)) == {
        CSA2Mode.SWA: 2,
        CSA2Mode.FULL: 4,
        CSA2Mode.REINDEX: 4,
        CSA2Mode.REUSE: 30,
    }
    assert (
        sum(
            (row_bytes(512, "main") + row_bytes(128, "index")) // layout.compress_ratios[i]
            for i in layout.kv_source_layer_ids
        )
        == 890
    )
    assert layout.layer(39).kv_source == 20
    assert layout.layer(39).index_source == 36
    assert layout.layer(40).kv_source is None


@pytest.mark.parametrize(
    "ratios,kv,index,candidate",
    [
        ((2,), (), (), None),
        ((2, 1), (0,), (0,), None),
        ((2,), (0,), (), None),
        ((0,), (0,), (0,), None),
        ((2,), (0,), (0,), 0),
        ((1, 1), (0, 1), (0, 1), 0),
    ],
)
def test_invalid_layout(ratios, kv, index, candidate):
    with pytest.raises(ValueError):
        CSA2Layout(ratios, kv, index, candidate)


# Backend states a CSA2TrtllmAttention can reach (native FP8 staging and the fused decode need
# trtllm-gen without packed attention; PrimTS rejects packed attention and FP8 staging), and the
# provider-dependent module predicates each one gives: row split, direct decode with no and with
# context tokens, native FP8 generation staging, PrimTS small decode step for 4 and 64 rows,
# and the decode FP8 Q request (none, Q only, or Q and amax word) at Q exponent 0 and 1.
_PROVIDER_PREDICATES = {
    ("trtllm", False, False, False): (True, (True, False), False, (False, False), ("none", "none")),
    ("trtllm", False, False, True): (True, (True, False), False, (False, False), ("none", "none")),
    ("trtllm", True, False, False): (True, (True, False), True, (False, False), ("word", "word")),
    ("trtllm", True, False, True): (True, (True, False), False, (False, False), ("q", "q")),
    ("trtllm", False, True, False): (False, (True, False), False, (False, False), ("none", "none")),
    ("prims_ts", False, False, False): (True, (True, False), False, (True, False), ("q", "none")),
    ("flash_mla", False, False, False): (
        False,
        (False, False),
        False,
        (False, False),
        ("none", "none"),
    ),
    ("flash_mla", False, True, False): (
        False,
        (False, False),
        False,
        (False, False),
        ("none", "none"),
    ),
    ("flashinfer", False, False, False): (
        False,
        (False, False),
        False,
        (False, False),
        ("none", "none"),
    ),
}


@pytest.mark.cpu_only
@pytest.mark.parametrize("state", list(_PROVIDER_PREDICATES), ids=lambda s: "-".join(map(str, s)))
def test_module_provider_predicates(monkeypatch: pytest.MonkeyPatch, state: tuple) -> None:
    """The module's provider-dependent choices for every reachable backend state."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import module as csa2_module
    from tensorrt_llm._torch.attention.backends.sparse.csa2.backend import (
        CSA2FlashInfer,
        CSA2FlashMLA,
    )
    from tensorrt_llm._torch.attention.backends.sparse.csa2.module import DeepseekV41Attention
    from tensorrt_llm._torch.attention.backends.sparse.csa2.prims_ts import CSA2PrimsTS

    provider, native_fp8, packed, fused_decode = state
    backend = SimpleNamespace(
        compute_backend=provider,
        native_fp8=native_fp8,
        fused_decode=fused_decode,
        sparse_params=SimpleNamespace(use_packed_sparse_attention=packed),
        direct_decode_serves=lambda *args: True,
        gen_fmha_serves=lambda *args: False,
    )
    helper = {"prims_ts": CSA2PrimsTS, "flash_mla": CSA2FlashMLA, "flashinfer": CSA2FlashInfer}
    model = DeepseekV41Attention.__new__(DeepseekV41Attention)
    nn.Module.__init__(model)
    model.backend = backend
    model._compute_helper = helper[provider](backend) if provider in helper else None
    model.rotary_emb = SimpleNamespace(is_neox=False)
    model.qk_rope_head_dim, model.qk_head_dim, model.num_heads_tp = 64, 512, 32
    model.layer, model.layout = SimpleNamespace(mode=CSA2Mode.FULL), SimpleNamespace(index_topk=512)
    model.attn_sink = torch.zeros(1)
    model._fp8_q_projection, model._fp8_q_min_tokens = True, 32
    model.projection_quantization = "mxfp8"
    model._q_amax_word = lambda device: torch.zeros(1, dtype=torch.int32)
    monkeypatch.setattr(csa2_module, "is_sm_100f", lambda: True)

    decode, context = SimpleNamespace(num_ctx_tokens=0), SimpleNamespace(num_ctx_tokens=4)
    positions = torch.arange(64, dtype=torch.int32)
    device = torch.device("cpu")

    def small_step(rows: int) -> bool:
        q = torch.zeros(rows, 32, 512, dtype=torch.bfloat16)
        return model._prims_ts_small_step(q, positions[:rows], decode)

    def fp8_query(exponent: int) -> str:
        monkeypatch.setattr(csa2_module, "q_fp8_scale_exponent", lambda: exponent)
        hidden = torch.zeros(64, 8, dtype=torch.bfloat16)
        assert model._fp8_query_request(hidden, positions, decode, True) is None
        request = model._fp8_query_request(hidden, positions, decode, False)
        return "none" if request is None else "q" if request.word is None else "word"

    actual = (
        model.supports_row_split,
        (model._direct_decode(4, decode, device), model._direct_decode(4, context, device)),
        model._stages_native_fp8_generation(decode)
        and not model._stages_native_fp8_generation(context),
        (small_step(4), small_step(64)),
        (fp8_query(0), fp8_query(1)),
    )
    assert actual == _PROVIDER_PREDICATES[state]


@pytest.mark.cpu_only
def test_compute_capabilities() -> None:
    """Each provider declares the capabilities the module asks for instead of its name."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2.backend import (
        CSA2FlashInfer,
        CSA2FlashMLA,
    )
    from tensorrt_llm._torch.attention.backends.sparse.csa2.compute import NATIVE_COMPUTE
    from tensorrt_llm._torch.attention.backends.sparse.csa2.prims_ts import CSA2PrimsTS

    names = (
        "supports_row_split",
        "serves_direct_decode",
        "prepares_early_selection",
        "waits_query_ready",
        "reads_e4m3_query",
        "takes_mxfp8_output",
    )
    declared = {
        provider: tuple(getattr(compute, name) for name in names)
        for provider, compute in (
            ("trtllm", NATIVE_COMPUTE),
            ("prims_ts", CSA2PrimsTS(None)),
            ("flash_mla", CSA2FlashMLA()),
            ("flashinfer", CSA2FlashInfer()),
        )
    }
    assert declared == {
        "trtllm": (True, True, False, True, False, False),
        "prims_ts": (True, True, True, True, True, True),
        "flash_mla": (False,) * 6,
        "flashinfer": (False,) * 6,
    }
    device = torch.device("cpu")
    assert not NATIVE_COMPUTE.writes_mxfp8_output(device, 4, 640)
    assert not CSA2FlashInfer().writes_mxfp8_output(device, 4, 640)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "sm,fp8_backend,backend",
    [
        (90, "flash_mla", "flash_mla"),
        (100, "prims_ts", "trtllm"),
        (103, "prims_ts", "trtllm"),
        (107, "prims_ts", "trtllm"),
        (120, "flashinfer", "flashinfer"),
        (121, "flashinfer", "flashinfer"),
    ],
)
def test_hardware_policy(
    monkeypatch: pytest.MonkeyPatch, sm: int, fp8_backend: str, backend: str
) -> None:
    """PrimTS is the SM100/103/107 default only for kv_cache_config.dtype="fp8"."""
    monkeypatch.delenv("TRTLLM_CSA2_COMPUTE_BACKEND", raising=False)
    for kv_cache_dtype in ("auto", "bfloat16", "fp8", "fp8_ds_mla"):
        swa_cache_format = resolve_swa_cache_format(kv_cache_dtype)
        expected = fp8_backend if kv_cache_dtype == "fp8" else backend
        assert select_csa2_backend(sm, swa_cache_format=swa_cache_format) == expected
        assert select_csa2_backend(sm, CSA2Params(), swa_cache_format) == expected
    # Without a known SWA encoding, the default is the provider of the scaled records.
    assert select_csa2_backend(sm) == backend
    assert select_csa2_backend(sm, CSA2Params()) == backend


@pytest.mark.cpu_only
@pytest.mark.parametrize("source", ["internal", "environment"])
@pytest.mark.parametrize("sm", [100, 103, 107])
def test_forced_prims_ts_reads_scaled_swa(
    monkeypatch: pytest.MonkeyPatch, source: str, sm: int
) -> None:
    """The SWA encoding limits only the default: a forced PrimTS also reads scaled records."""
    monkeypatch.setenv("TRTLLM_CSA2_COMPUTE_BACKEND", "prims_ts")
    params = CSA2Params(compute_backend="prims_ts" if source == "internal" else "auto")
    assert select_csa2_backend(sm, params, "swa") == "prims_ts"


@pytest.mark.cpu_only
@pytest.mark.parametrize("sm", [80, 89, 110, 130])
def test_unsupported_hardware(monkeypatch: pytest.MonkeyPatch, sm: int) -> None:
    monkeypatch.delenv("TRTLLM_CSA2_COMPUTE_BACKEND", raising=False)
    with pytest.raises(ValueError, match="unsupported"):
        select_csa2_backend(sm)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "internal,environment,expected",
    [
        ("trtllm", "prims_ts", "trtllm"),
        ("prims_ts", "trtllm", "prims_ts"),
        ("flashinfer", "prims_ts", "flashinfer"),
        ("flash_mla", "invalid", "flash_mla"),
        ("auto", "trtllm", "trtllm"),
        ("auto", "flashinfer", "flashinfer"),
        ("auto", "prims_ts", "prims_ts"),
        ("auto", "auto", "prims_ts"),
        ("auto", None, "prims_ts"),
    ],
)
def test_backend_selector_precedence(
    monkeypatch: pytest.MonkeyPatch,
    internal: str,
    environment: str | None,
    expected: str,
) -> None:
    if environment is None:
        monkeypatch.delenv("TRTLLM_CSA2_COMPUTE_BACKEND", raising=False)
    else:
        monkeypatch.setenv("TRTLLM_CSA2_COMPUTE_BACKEND", environment)
    params = CSA2Params(compute_backend=internal)
    assert select_csa2_backend(100, params, "swa_fp8") == expected
    if internal == "auto":
        assert select_csa2_backend(100, swa_cache_format="swa_fp8") == expected


@pytest.mark.cpu_only
@pytest.mark.parametrize("sm", [100, 103, 107])
def test_unsupported_prims_ts_default_raises(monkeypatch: pytest.MonkeyPatch, sm: int) -> None:
    """Where the hardware default would be PrimTS but this process cannot run it, selection
    raises with the reason and the ways out; an explicit or environment provider is kept, and
    the other KV dtypes never probe."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import params

    monkeypatch.delenv("TRTLLM_CSA2_COMPUTE_BACKEND", raising=False)
    monkeypatch.setattr(params, "csa2_prims_ts_unsupported_reason", lambda: "no task scheduling")
    for args in ((CSA2Params(), "swa_fp8"), (None, "swa_fp8")):
        with pytest.raises(RuntimeError, match="no task scheduling") as error:
            select_csa2_backend(sm, *args)
        assert "fp8_ds_mla" in str(error.value)
        assert "TRTLLM_CSA2_COMPUTE_BACKEND=trtllm" in str(error.value)
    assert select_csa2_backend(sm, CSA2Params(compute_backend="prims_ts"), "swa_fp8") == "prims_ts"
    assert select_csa2_backend(sm, CSA2Params(compute_backend="trtllm"), "swa_fp8") == "trtllm"
    assert select_csa2_backend(sm, CSA2Params(), "swa") == "trtllm"
    assert select_csa2_backend(sm, CSA2Params(use_fp8_staging=True), "swa_fp8") == "trtllm"
    monkeypatch.setenv("TRTLLM_CSA2_COMPUTE_BACKEND", "prims_ts")
    assert select_csa2_backend(sm, CSA2Params(), "swa_fp8") == "prims_ts"
    monkeypatch.setenv("TRTLLM_CSA2_COMPUTE_BACKEND", "trtllm")
    assert select_csa2_backend(sm, CSA2Params(), "swa_fp8") == "trtllm"


@pytest.mark.cpu_only
def test_prims_ts_support_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    """The probe reports a missing device, an unsupported toolchain, and vendored PrimTS
    internals the provider builds on that no longer import or plan, without compiling."""
    from tensorrt_llm._torch.attention.backends.fmha import prims_ts_sparse_mla
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import _prims_ts_packed, params

    probe = params._prims_ts_unsupported_reason.__wrapped__
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert csa2_prims_ts_unsupported_reason() == "CUDA is unavailable"
    toolchain = "nvidia-cutlass-dsl>=4.7 is required."
    monkeypatch.setattr(
        prims_ts_sparse_mla, "get_prims_ts_toolchain_unsupported_reason", lambda: toolchain
    )
    assert probe(0) == toolchain
    monkeypatch.setattr(
        prims_ts_sparse_mla, "get_prims_ts_toolchain_unsupported_reason", lambda: None
    )
    plans = []

    def workspace_size(*args, **kwargs):
        plans.append((args, kwargs))
        return 1

    monkeypatch.setattr(_prims_ts_packed, "get_packed_sparse_mla_workspace_size", workspace_size)
    assert probe(0) is None
    assert plans == [
        ((0, 1, 64), dict(max_topk=128, max_extra_topk=512, swa_cache_format="swa_fp8"))
    ]

    def drifted(*args, **kwargs):
        raise AttributeError("module 'mla_decode' has no attribute '_MLADecodeCompileSpec'")

    monkeypatch.setattr(_prims_ts_packed, "get_packed_sparse_mla_workspace_size", drifted)
    assert "_MLADecodeCompileSpec" in probe(0)


@pytest.mark.cpu_only
@pytest.mark.parametrize("sm", [100, 103, 107])
@pytest.mark.parametrize(
    "option,value",
    [
        ("use_packed_sparse_attention", True),
        ("use_fp8_staging", True),
        # Pinning BF16 staging keeps the native provider: PrimTS would attend in E4M3.
        ("use_fp8_staging", False),
    ],
)
def test_auto_native_only_options(
    monkeypatch: pytest.MonkeyPatch, sm: int, option: str, value: bool
) -> None:
    monkeypatch.setenv("TRTLLM_CSA2_COMPUTE_BACKEND", "auto")
    # On the fp8 KV cache, where PrimTS would otherwise be the default.
    assert select_csa2_backend(sm, CSA2Params(**{option: value}), "swa_fp8") == "trtllm"


@pytest.mark.cpu_only
@pytest.mark.parametrize("source", ["internal", "environment"])
@pytest.mark.parametrize(
    "sm,option,error",
    [
        (
            100,
            "use_packed_sparse_attention",
            "cannot select the separate custom packed attention kernel",
        ),
        (
            103,
            "use_packed_sparse_attention",
            "cannot select the separate custom packed attention kernel",
        ),
        (
            107,
            "use_packed_sparse_attention",
            "cannot select the separate custom packed attention kernel",
        ),
        (100, "use_fp8_staging", "FP8 staging requires trtllm-gen without packed attention"),
        (103, "use_fp8_staging", "FP8 staging requires trtllm-gen without packed attention"),
        (107, "use_fp8_staging", "FP8 staging requires trtllm-gen without packed attention"),
        (100, "no_fp8_staging", r"BF16 staging \(use_fp8_staging=False\) requires trtllm-gen"),
        (103, "no_fp8_staging", r"BF16 staging \(use_fp8_staging=False\) requires trtllm-gen"),
        (107, "no_fp8_staging", r"BF16 staging \(use_fp8_staging=False\) requires trtllm-gen"),
        (90, None, "requires SM100, SM103 or SM107"),
        (110, None, "requires SM100, SM103 or SM107"),
        (120, None, "requires SM100, SM103 or SM107"),
        (121, None, "requires SM100, SM103 or SM107"),
    ],
)
def test_prims_ts_rejects_unsupported_options(
    monkeypatch: pytest.MonkeyPatch, source: str, sm: int, option: str | None, error: str
) -> None:
    monkeypatch.setenv("TRTLLM_CSA2_COMPUTE_BACKEND", "prims_ts")
    options = {
        None: {},
        "no_fp8_staging": {"use_fp8_staging": False},
    }.get(option, {option: True})
    params = CSA2Params(compute_backend="prims_ts" if source == "internal" else "auto", **options)
    with pytest.raises(ValueError, match=error):
        select_csa2_backend(sm, params)


@pytest.mark.cpu_only
@pytest.mark.parametrize("source", ["internal", "environment"])
def test_backend_selector_rejects_unknown_provider(
    monkeypatch: pytest.MonkeyPatch, source: str
) -> None:
    monkeypatch.setenv("TRTLLM_CSA2_COMPUTE_BACKEND", "invalid")
    params = CSA2Params(compute_backend="invalid" if source == "internal" else "auto")
    with pytest.raises(ValueError, match="Unknown CSA2 attention backend: invalid"):
        select_csa2_backend(100, params)


def _reference(kv_score, ratio, dim):
    overlap = ratio == 4
    state_dim = dim * (2 if overlap else 1)
    values, gates = kv_score.split(state_dim, dim=-1)
    outputs = []
    for end in range(ratio, kv_score.shape[0] + 1, ratio):
        if overlap:
            current_values = values[end - ratio : end, dim:]
            current_gates = gates[end - ratio : end, dim:]
            if end > ratio:
                current_values = torch.cat(
                    (values[end - 2 * ratio : end - ratio, :dim], current_values)
                )
                current_gates = torch.cat(
                    (gates[end - 2 * ratio : end - ratio, :dim], current_gates)
                )
        else:
            current_values = values[end - ratio : end]
            current_gates = gates[end - ratio : end]
        outputs.append((current_values * current_gates.softmax(0)).sum(0).bfloat16())
    return torch.stack(outputs)


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("ratio", [2, 4, 128])
@pytest.mark.parametrize("dim", [128, 512])
@pytest.mark.parametrize("decode_tail", [False, True])
def test_native_chunked_compression(ratio, dim, decode_tail):
    torch.manual_seed(732)
    length = 2 * ratio + 3
    state_dim = dim * (2 if ratio == 4 else 1)
    data = torch.randn(length, state_dim * 2, dtype=torch.float32, device="cuda")
    page_size = 32
    pages = (length + page_size - 1) // page_size
    kv = torch.full((pages, page_size, state_dim), float("nan"), device="cuda")
    score = torch.full_like(kv, float("nan"))
    kv_table = torch.randperm(pages, device="cuda").int().unsqueeze(0)
    score_table = torch.randperm(pages, device="cuda").int().unsqueeze(0)
    ape = torch.zeros(ratio, state_dim, device="cuda")
    outputs = []
    start = 0
    for chunk_idx, count in enumerate((ratio - 1, 2, ratio + 2)):
        end = start + count
        num_outputs = end // ratio - start // ratio
        output = torch.empty(num_outputs, dim, dtype=torch.bfloat16, device="cuda")
        lengths = torch.tensor([end], dtype=torch.int32, device="cuda")
        cu_seq = torch.tensor([0, count], dtype=torch.int32, device="cuda")
        cu_comp = torch.tensor([0, num_outputs], dtype=torch.int32, device="cuda")
        chunk = data[start:end].contiguous()
        if decode_tail and chunk_idx > 0:
            torch.ops.trtllm.compressor_paged_kv_compress(
                chunk,
                ape,
                kv,
                score,
                kv_table,
                score_table,
                output,
                lengths,
                cu_seq,
                cu_comp,
                1,
                page_size,
                dim,
                ratio,
                count,
            )
        else:
            starts = torch.tensor([start], dtype=torch.int32, device="cuda")
            torch.ops.trtllm.compressor_prefill_reduction(
                chunk,
                ape,
                kv,
                score,
                kv_table,
                score_table,
                output,
                lengths,
                starts,
                cu_seq,
                cu_comp,
                1,
                page_size,
                dim,
                ratio,
                max(1, num_outputs),
            )
        outputs.append(output)
        start = end
    torch.testing.assert_close(
        torch.cat(outputs), _reference(data, ratio, dim), atol=0.016, rtol=0.008
    )


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_ratio2_native_cuda_graph_changed_partial_state():
    dim, page_size = 512, 32
    kv = torch.zeros(1, page_size, dim, device="cuda")
    score = torch.zeros_like(kv)
    table = torch.zeros(1, 1, dtype=torch.int32, device="cuda")
    ape = torch.zeros(2, dim, device="cuda")
    data = torch.zeros(1, dim * 2, device="cuda")
    output = torch.empty(1, dim, dtype=torch.bfloat16, device="cuda")
    lengths = torch.tensor([2], dtype=torch.int32, device="cuda")
    cu = torch.tensor([0, 1], dtype=torch.int32, device="cuda")

    def run():
        torch.ops.trtllm.compressor_paged_kv_compress(
            data, ape, kv, score, table, table, output, lengths, cu, cu, 1, page_size, dim, 2, 1
        )

    for _ in range(3):
        run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for previous, current in ((2.0, 4.0), (-2.0, 6.0)):
        kv[:, 0].fill_(previous)
        score.zero_()
        data[:, :dim].fill_(current)
        data[:, dim:].zero_()
        graph.replay()
        torch.testing.assert_close(
            output, torch.full_like(output, (previous + current) / 2), atol=0, rtol=0
        )


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("ratio", [1, 2])
def test_compressor_module_pre_rope_latent(ratio):
    from tensorrt_llm._torch.attention.backends.sparse.csa2.compressor import (
        CSA2CompressionBatch,
        CSA2Compressor,
    )

    torch.manual_seed(927)
    model = CSA2Compressor(16, 128, ratio, 1e-20).cuda()
    (model.wkv_gate if ratio == 2 else model.wkv).weight.normal_(std=0.1)
    x = torch.randn(6, 16, dtype=torch.bfloat16, device="cuda")
    with torch.no_grad():
        if ratio == 2:
            values, gates = model.wkv_gate(x).float().reshape(3, 2, 256).split(128, dim=-1)
            projected = (values * gates.softmax(1)).sum(1).bfloat16()
        else:
            projected = model.wkv(x)
        v = projected.float()
        expected = (v * torch.rsqrt(v.square().mean(-1, keepdim=True) + 1e-20)).bfloat16()
        if ratio == 1:
            actual = model(x)
        else:
            state = torch.zeros(1, 32, 128, device="cuda")
            score = torch.zeros_like(state)
            table = torch.zeros(1, 1, dtype=torch.int32, device="cuda")
            chunks = []
            start = 0
            for count in (1, 3, 2):
                end = start + count
                outputs = end // 2 - start // 2
                batch = CSA2CompressionBatch(
                    state,
                    score,
                    table,
                    table,
                    torch.tensor([end], dtype=torch.int32, device="cuda"),
                    torch.tensor([start], dtype=torch.int32, device="cuda"),
                    torch.tensor([0, count], dtype=torch.int32, device="cuda"),
                    torch.tensor([0, outputs], dtype=torch.int32, device="cuda"),
                    outputs,
                    32,
                    max(outputs, 1),
                )
                chunks.append(model(x[start:end], batch))
                start = end
            actual = torch.cat(chunks)
    torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.01)
    if ratio == 2:
        assert "zero_ape" not in dict(model.named_parameters())
        assert model.wkv_gate.weight.dtype == torch.bfloat16


@torch.inference_mode()
def test_sm103_h8_module_forward_mxfp8_and_cuda_graph(monkeypatch: pytest.MonkeyPatch) -> None:
    """Multi-row CSA2 module forward uses fused H8 MXFP8 in eager and CUDA graph replay."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import direct_decode, projection
    from tensorrt_llm._torch.attention.backends.sparse.csa2.cache_manager import CSA2CacheManager
    from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import CSA2TrtllmMetadata
    from tensorrt_llm._torch.attention.backends.sparse.csa2.params import CSA2Layout
    from tensorrt_llm._torch.metadata import KVCacheParams
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest
    from tensorrt_llm.bindings import DataType, SamplingConfig
    from tensorrt_llm.bindings.internal.batch_manager import CacheType
    from tensorrt_llm.llmapi.llm_args import KvCacheConfig
    from tensorrt_llm.mapping import Mapping

    if not torch.cuda.is_available() or not direct_decode.h8_sm103_enabled(
        torch.cuda.current_device()
    ):
        pytest.skip("SM103 H8 sparse decode kernel required")
    rows = 64
    layout = CSA2Layout((0,), (), (), index_topk=512, window_size=128)
    manager = CSA2CacheManager(
        KvCacheConfig(
            enable_block_reuse=False,
            max_gpu_total_bytes=128 << 20,
            enable_swa_scratch_reuse=True,
            dtype="fp8_ds_mla",
        ),
        CacheType.SELFKONLY,
        num_layers=1,
        tokens_per_block=128,
        max_seq_len=128,
        max_batch_size=rows,
        max_input_len=4,
        max_num_tokens=rows,
        mapping=Mapping(),
        dtype=DataType.BF16,
        vocab_size=128,
        layout=layout,
    )
    reqs = [
        LlmRequest(
            request_id=100 + i,
            max_new_tokens=4,
            input_tokens=[1, 2],
            sampling_config=SamplingConfig(),
            is_streaming=False,
        )
        for i in range(rows)
    ]
    try:
        for r in reqs:
            assert manager.prepare_context(r) and manager.resize_context(r, r.context_chunk_size)
        manager._stream.synchronize()
        torch.manual_seed(951)
        model, _ = _native_model(
            grouped_block=128,
            layout=layout,
            attention_heads=8,
            num_groups=1,
            kv_cache_dtype="fp8_ds_mla",
            max_positions=128,
        )
        # Share one cos/sin table as ModelEngine extra_attrs does in production.
        model.inverse_rotary_emb.rotary_cos_sin = model.rotary_emb.rotary_cos_sin
        metadata = CSA2TrtllmMetadata(
            max_num_requests=rows, max_num_tokens=rows, kv_cache_manager=manager
        )
        metadata.request_ids = [r.py_request_id for r in reqs]
        metadata.num_contexts = 0
        metadata.prompt_lens = [2] * rows
        metadata.seq_lens = torch.ones(rows, dtype=torch.int32, device="cpu")
        metadata.kv_cache_params = KVCacheParams(
            use_cache=True, num_cached_tokens_per_seq=[2] * rows
        )
        metadata.is_cuda_graph = True
        metadata.prepare()
        swa_buf = manager.get_swa_buffer(0)
        swa_buf.copy_(torch.randint(1, 60, swa_buf.shape, device="cuda", dtype=torch.uint8))
        swa_base = swa_buf.clone()
        hidden = torch.randn(rows, 128, device="cuda", dtype=torch.bfloat16)
        positions = torch.arange(rows, device="cuda", dtype=torch.int32)
        seen_preq: list[tuple[torch.Tensor, torch.Tensor] | None] = []
        orig_proj = model._project_output_mxfp8
        seen_bf16: list[torch.Tensor] = []

        def rec_proj(
            output: torch.Tensor,
            pos: torch.Tensor,
            prequantized: tuple[torch.Tensor, torch.Tensor] | None = None,
            out: torch.Tensor | None = None,
            **kwargs,
        ):
            seen_preq.append(prequantized)
            if prequantized is None:
                seen_bf16.append(output.clone())
            assert out is None or kwargs.get("streamk_mhc") is None
            return orig_proj(output, pos, prequantized=prequantized, out=out, **kwargs)

        monkeypatch.setattr(model, "_project_output_mxfp8", rec_proj)

        def run(fused: bool, **kwargs) -> torch.Tensor:
            swa_buf.copy_(swa_base)
            metadata.reset_routing()
            with monkeypatch.context() as patch:
                if not fused:
                    patch.setattr(model, "_rope_tables_match", lambda: False)
                return model(hidden, positions, metadata, **kwargs)

        unfused = run(False)
        assert seen_preq[-1] is None and len(seen_bf16) == 1
        ef, es = projection.inverse_rope_mxfp8(
            seen_bf16[-1].flatten(1), positions, model.inverse_rotary_emb.rotary_cos_sin, 1
        )
        fused = run(True)
        preq = seen_preq[-1]
        assert preq is not None
        assert torch.equal(preq[0].view(torch.uint8), ef.view(torch.uint8))
        assert torch.equal(preq[1], es)
        torch.testing.assert_close(fused, unfused, atol=0, rtol=0)
        request = SimpleNamespace(project=lambda _: pytest.fail("out must bypass Stream-K"))
        out = torch.empty_like(fused)
        assert run(True, out=out, streamk_mhc=request) is out
        torch.testing.assert_close(out, fused, atol=0, rtol=0)
        # Warm CUDA graph replay with changing hidden and positions matches unfused bit-for-bit.
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = run(True)
        cg_preq = seen_preq[-1]
        assert cg_preq is not None
        for sign in (-1.0, 1.0):
            hidden.mul_(sign)
            positions.add_(1)
            seen_bf16.clear()
            graph.replay()
            torch.cuda.synchronize()
            got_out, got_f, got_s = captured.clone(), cg_preq[0].clone(), cg_preq[1].clone()
            ref_out = run(False)
            rf, rs = projection.inverse_rope_mxfp8(
                seen_bf16[-1].flatten(1), positions, model.inverse_rotary_emb.rotary_cos_sin, 1
            )
            assert torch.equal(got_f.view(torch.uint8), rf.view(torch.uint8))
            assert torch.equal(got_s, rs)
            torch.testing.assert_close(got_out, ref_out, atol=0, rtol=0)
        # Cold CUDA graph capture falls back cleanly when grouped_output_mxfp8 is not yet compiled.
        empty_cache: dict = {}
        with monkeypatch.context() as patch:
            patch.setattr(projection, "_COMPILED", empty_cache)
            patch.setattr(projection.GroupedOutputMXFP8Runner, "kernel_cache", empty_cache)
            cold_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cold_graph):
                cold_captured = run(True)
            assert seen_preq[-1] is None
            hidden.neg_()
            positions.add_(1)
            cold_graph.replay()
            torch.cuda.synchronize()
            cold_out = cold_captured.clone()
        with monkeypatch.context() as patch:
            patch.setattr(model, "_o_a_mxfp8_scale", None)
            cold_ref = run(False)
        torch.testing.assert_close(cold_out, cold_ref, atol=0, rtol=0)
        assert torch.isfinite(cold_out).all() and cold_out.abs().max().item() > 0
        # Cached uncompiled AutoTuner winner falls back to BF16 during capture even when
        # an alternate tactic is compiled in cache.
        from tensorrt_llm._torch.autotuner import AutoTuner

        groups, rank, depth = model.o_a_proj.shape
        quantize_out = model._o_b_quantizes_mxfp8()
        runner = projection.GroupedOutputMXFP8Runner(quantize_out)
        store = (
            runner.kernel_cache
            if isinstance(runner.kernel_cache, projection.jit_share.SharedKernelCache)
            else projection._COMPILED
        )
        uncached = next(
            i
            for i in projection._valid_grouped_output_tactics(rows, rank, quantize_out)
            if projection._grouped_output_lookup(
                hidden.device.index,
                projection._GROUPED_OUTPUT_TACTICS[i],
                rank,
                depth,
                groups,
                quantize_out,
            )[1]
            not in store
        )
        cache = AutoTuner.get().profiling_cache
        orig_search = cache.search_cache

        def _search_uncached(op_name, *args, **kwargs):
            if op_name == projection.CSA2_GROUPED_OUTPUT_AUTOTUNED_OP:
                return True, None, uncached, None
            return orig_search(op_name, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(cache, "search_cache", _search_uncached)
            uncached_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(uncached_graph):
                uncached_captured = run(True)
            assert seen_preq[-1] is None
            hidden.neg_()
            positions.add_(1)
            uncached_graph.replay()
            torch.cuda.synchronize()
            uncached_out = uncached_captured.clone()
        with monkeypatch.context() as patch:
            patch.setattr(model, "_o_a_mxfp8_scale", None)
            uncached_ref = run(False)
        torch.testing.assert_close(uncached_out, uncached_ref, atol=0, rtol=0)
        assert torch.isfinite(uncached_out).all() and uncached_out.abs().max().item() > 0
    finally:
        for r in reqs:
            manager.free_resources(r)
        manager.shutdown()


def _parameters():
    module = nn.Module()
    module.wq_b = nn.Linear(32, 64, bias=False)
    module.o_a_proj = nn.Parameter(torch.zeros(1, 128, 128))
    module.o_b_proj = nn.Linear(128, 16, bias=False)
    module.attn_sink = nn.Parameter(torch.zeros(4))
    return module


def _weights():
    return {
        "wq_b.weight": torch.arange(128 * 32).reshape(128, 32).float(),
        "wo_a.weight": torch.arange(256 * 128).reshape(256, 128).float(),
        "wo_b.weight": torch.arange(16 * 256).reshape(16, 256).float(),
        "attn_sink": torch.arange(8).float(),
    }


@pytest.mark.parametrize("rank", [0, 1])
def test_weight_sharding_preserves_output_groups(rank):
    module, weights = _parameters(), _weights()
    load_attention_weights(module, weights, "", 2, 128, 2, rank)
    torch.testing.assert_close(
        module.wq_b.weight, weights["wq_b.weight"][rank * 64 : (rank + 1) * 64]
    )
    torch.testing.assert_close(
        module.o_a_proj[0], weights["wo_a.weight"][rank * 128 : (rank + 1) * 128]
    )
    torch.testing.assert_close(
        module.o_b_proj.weight, weights["wo_b.weight"][:, rank * 128 : (rank + 1) * 128]
    )
    torch.testing.assert_close(module.attn_sink, weights["attn_sink"][rank * 4 : (rank + 1) * 4])


@pytest.mark.parametrize("name,dim", [("wq_b.weight", 0), ("attn_sink", 0), ("wo_b.weight", 1)])
def test_oversized_checkpoint_rejected_before_copy(name, dim):
    module, weights = _parameters(), _weights()
    original = {k: p.clone() for k, p in module.named_parameters()}
    weights[name] = torch.cat((weights[name], weights[name]), dim=dim)
    with pytest.raises(ValueError, match="shape mismatch"):
        load_attention_weights(module, weights, "", 2, 128, 2, 0)
    for k, p in module.named_parameters():
        torch.testing.assert_close(p, original[k], atol=0, rtol=0)


@pytest.mark.parametrize("block", [32, 128])
def test_wo_a_fp8_scales(block):
    module, weights = _parameters(), _weights()
    weights["wo_a.weight"] = torch.ones(256, 128).to(torch.float8_e4m3fn)
    scales = (
        torch.arange(256 // block * 128 // block).reshape(256 // block, 128 // block).float() + 1
    )
    weights["wo_a.weight_scale_inv"] = scales
    load_attention_weights(module, weights, "", 2, 128, 2, 1)
    expanded = scales.repeat_interleave(block, 0).repeat_interleave(block, 1)
    torch.testing.assert_close(module.o_a_proj[0], expanded[128:])


def test_invalid_fp8_scale_shape_rejected():
    module, weights = _parameters(), _weights()
    weights["wo_a.weight"] = torch.ones(256, 128).to(torch.float8_e4m3fn)
    weights["wo_a.weight_scale_inv"] = torch.ones(3, 2)
    with pytest.raises(ValueError, match="scale geometry"):
        load_attention_weights(module, weights, "", 2, 128, 2, 0)


@pytest.mark.parametrize("block", [32, 128])
@pytest.mark.parametrize("storage", ["bytes", "float"])
def test_native_scale_expansion_preserves_checkpoint_values(block, storage):
    from tensorrt_llm._torch.attention.backends.sparse.csa2.weights import expand_mxfp8_scales

    exponents = (
        torch.arange((256 // block) * (256 // block)).reshape(256 // block, 256 // block) % 7 - 3
    )
    scales = (
        (exponents + 127).to(torch.uint8) if storage == "bytes" else torch.exp2(exponents.float())
    )
    expanded = expand_mxfp8_scales(scales, (256, 256), block)
    assert expanded.shape == (256, 8)
    actual = torch.exp2(expanded.float() - 127).repeat_interleave(32, 1)
    expected = torch.exp2(exponents.float()).repeat_interleave(block, 0).repeat_interleave(block, 1)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("value", [0.0, -1.0, float("inf"), float("nan"), 1.5])
def test_native_scale_expansion_rejects_lossy_conversion(value):
    from tensorrt_llm._torch.attention.backends.sparse.csa2.weights import expand_mxfp8_scales

    with pytest.raises(ValueError, match="scales"):
        expand_mxfp8_scales(torch.full((1, 1), value), (32, 32), 32)


@pytest.mark.parametrize("block", [32, 128])
@pytest.mark.parametrize("name", ["wq_b.weight", "wo_b.weight"])
def test_dense_fp8_requantized_scale_blocks_preserve_tp_slices(block, name):
    module, weights = _parameters(), _weights()
    shape = weights[name].shape
    weights[name] = torch.ones(shape).to(torch.float8_e4m3fn)
    scale_shape = tuple((dim + block - 1) // block for dim in shape)
    scales = torch.arange(scale_shape[0] * scale_shape[1]).reshape(scale_shape).float() + 1
    weights[name.removesuffix("weight") + "weight_scale_inv"] = scales
    load_attention_weights(module, weights, "", 2, 128, 2, 1)
    expanded = scales.repeat_interleave(block, 0).repeat_interleave(block, 1)[
        : shape[0], : shape[1]
    ]
    if name == "wq_b.weight":
        torch.testing.assert_close(module.wq_b.weight, expanded[64:])
    else:
        torch.testing.assert_close(module.o_b_proj.weight, expanded[:, 128:])


def _swa_hf_config() -> SimpleNamespace:
    return SimpleNamespace(
        model_type="deepseek_v41",
        compress_ratios=(0,),
        kv_source_layer_ids=(),
        index_source_layer_ids=(),
        candidate_source_layer_id=None,
        candidate_topk_blocks=1,
        candidate_block_size=16,
        index_topk=2,
        sliding_window=4,
        hidden_size=32,
        num_attention_heads=8,
        head_dim=512,
        qk_rope_head_dim=64,
        q_lora_rank=32,
        o_lora_rank=16,
        o_groups=2,
        index_n_heads=2,
        index_head_dim=128,
        rms_norm_eps=1e-6,
        rope_theta=160000,
        max_position_embeddings=8,
    )


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_hf_factory_selects_native_fp8_for_both_fp8_cache_spellings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm._torch.attention.backends.sparse.csa2.backend import CSA2TrtllmAttention
    from tensorrt_llm._torch.attention.backends.sparse.csa2.module import DeepseekV41Attention
    from tensorrt_llm._utils import is_sm_100f

    if not is_sm_100f():
        pytest.skip("Native FP8 sparse MLA requires SM100-family")
    monkeypatch.setenv("TRTLLM_CSA2_COMPUTE_BACKEND", "prims_ts")
    config = _swa_hf_config()
    # An explicit native provider takes priority over the environment. Either
    # FP8 spelling stages E4M3 unless staging is explicitly disabled.
    for requested, staging, fp8 in (
        ("fp8", None, True),
        ("fp8_ds_mla", None, True),
        ("auto", None, False),
        ("fp8", True, True),
        ("fp8", False, False),
    ):
        params = CSA2Params(
            layout=CSA2Layout.from_hf_config(config),
            compute_backend="trtllm",
            use_fp8_staging=staging,
        )
        with torch.device("cuda"):
            model = DeepseekV41Attention.from_hf_config(
                config,
                0,
                kv_cache_dtype=requested,
                sparse_params=params,
            )
        assert model.layout.index_heads == config.index_n_heads
        assert model.layout.index_head_dim == config.index_head_dim
        assert isinstance(model.backend, CSA2TrtllmAttention)
        assert model.backend.compute_backend == "trtllm"
        assert model.backend.native_fp8 is fp8
        assert model.backend.swa_cache_format == resolve_swa_cache_format(requested)
        assert model.backend.staging_dtype == (torch.float8_e4m3fn if fp8 else torch.bfloat16)
        assert model.backend.has_fp8_kv_cache == fp8
        assert model._compute_helper is None
        assert model.supports_row_split


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("requested", ["fp8", "fp8_ds_mla"])
@pytest.mark.parametrize("staging", [None, False, True])
@torch.inference_mode()
def test_hf_factory_auto_backend_and_staging(
    monkeypatch: pytest.MonkeyPatch, requested: str, staging: bool | None
) -> None:
    from tensorrt_llm._torch.attention.backends.sparse.csa2.module import DeepseekV41Attention
    from tensorrt_llm._torch.attention.backends.sparse.csa2.prims_ts import CSA2PrimsTS
    from tensorrt_llm._utils import get_sm_version, is_sm_100f

    if not is_sm_100f():
        pytest.skip("CSA2 auto staging comparison requires an SM100-family GPU")
    monkeypatch.delenv("TRTLLM_CSA2_COMPUTE_BACKEND", raising=False)
    config = _swa_hf_config()
    params = (
        None
        if staging is None
        else CSA2Params(layout=CSA2Layout.from_hf_config(config), use_fp8_staging=staging)
    )
    with torch.device("cuda"):
        model = DeepseekV41Attention.from_hf_config(
            config, 0, kv_cache_dtype=requested, sparse_params=params
        )
    # PrimTS is the default only on the fp8 KV cache and without an explicit staging choice.
    prims_ts = get_sm_version() in (100, 103, 107) and staging is None and requested == "fp8"
    fp8 = not prims_ts and staging is not False
    assert model.layout.index_heads == config.index_n_heads
    assert model.layout.index_head_dim == config.index_head_dim
    assert model.backend.compute_backend == ("prims_ts" if prims_ts else "trtllm")
    assert model.backend.kv_input_mode == ("packed" if prims_ts else "staged")
    assert model.backend.native_fp8 is fp8
    assert model.backend.swa_cache_format == resolve_swa_cache_format(requested)
    assert model.backend.staging_dtype == (torch.float8_e4m3fn if fp8 else torch.bfloat16)
    assert model.backend.has_fp8_kv_cache == fp8
    if prims_ts:
        assert isinstance(model._compute_helper, CSA2PrimsTS)
        assert not model.backend.fused_context
        assert model.supports_row_split
    else:
        assert model._compute_helper is None
        assert model.supports_row_split


@pytest.fixture
def fused_context_cache(request):
    """Manager with SWA-only, Full and Reuse layers (index_topk 512) and requests to prefill.

    ``request.param`` is the compression ratio, ``(ratio, kv_cache_dtype)`` or
    ``(ratio, lengths, max_num_tokens)``; the dtype defaults to ``fp8_ds_mla``.
    """
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest
    from tensorrt_llm.bindings import DataType, SamplingConfig
    from tensorrt_llm.bindings.internal.batch_manager import CacheType
    from tensorrt_llm.llmapi.llm_args import KvCacheConfig
    from tensorrt_llm.mapping import Mapping

    params = request.param if isinstance(request.param, tuple) else (request.param,)
    ratio, kv_cache_dtype = params[0], "fp8_ds_mla"
    lengths, max_num_tokens = (2300, 1, 640, 129), 8192
    if len(params) == 2:
        kv_cache_dtype = params[1]
    elif len(params) == 3:
        lengths, max_num_tokens = params[1:]
    layout = CSA2Layout((0, ratio, ratio), (1,), (1,), index_topk=512, window_size=128)
    manager = CSA2CacheManager(
        KvCacheConfig(
            enable_block_reuse=False,
            max_tokens=16384,
            enable_swa_scratch_reuse=True,
            dtype=kv_cache_dtype,
        ),
        CacheType.SELFKONLY,
        layout=layout,
        num_layers=3,
        tokens_per_block=128,
        mapping=Mapping(),
        max_seq_len=4096,
        max_batch_size=len(lengths),
        max_input_len=4096,
        max_num_tokens=max_num_tokens,
        dtype=DataType.BF16,
        vocab_size=1024,
    )
    requests = []
    try:
        for request_id, length in enumerate(lengths, start=21):
            llm_request = LlmRequest(
                request_id=request_id,
                max_new_tokens=4,
                input_tokens=list(range(length)),
                sampling_config=SamplingConfig(),
                is_streaming=False,
            )
            assert manager.prepare_context(llm_request)
            requests.append(llm_request)
            assert manager.resize_context(llm_request, llm_request.context_chunk_size)
        manager._stream.synchronize()
        yield manager, requests
    finally:
        for llm_request in requests:
            manager.free_resources(llm_request)
        manager.shutdown()


def _fused_context_layers(
    layout: CSA2Layout, kv_cache_dtype: str = "fp8_ds_mla"
) -> list[DeepseekV41Attention]:
    from tensorrt_llm._torch.attention.backends.interface import (
        PositionalEmbeddingParams,
        RopeParams,
    )
    from tensorrt_llm._torch.attention.backends.sparse.csa2.module import DeepseekV41Attention
    from tensorrt_llm._torch.attention.backends.sparse.csa2.params import CSA2Params
    from tensorrt_llm.functional import PositionEmbeddingType

    torch.manual_seed(77)
    layers = []
    with torch.device("cuda"):
        for layer_idx in range(len(layout.compress_ratios)):
            model = DeepseekV41Attention(
                layout,
                layer_idx,
                PositionalEmbeddingParams(
                    type=PositionEmbeddingType.rope_gptj,
                    rope=RopeParams(dim=64, theta=160000, max_positions=4096),
                    is_neox=False,
                ),
                hidden_size=128,
                num_heads=64,
                q_lora_rank=128,
                o_lora_rank=128,
                num_groups=8,
                index_heads=32,
                sparse_params=CSA2Params(layout=layout, compute_backend="trtllm"),
                projection_quantization="bf16",
                kv_cache_dtype=kv_cache_dtype,
            )
            for name, parameter in model.named_parameters():
                if name.endswith("norm.weight"):
                    parameter.data.fill_(1.0)
                elif parameter.dtype.is_floating_point:
                    parameter.data.copy_(torch.randn_like(parameter, dtype=torch.float32) * 0.05)
            model.attn_sink.data.normal_()
            layers.append(model)
    return layers


def _prefill_attention(layers, manager, requests, hidden):
    """One prefill forward through every layer on fresh metadata; returns each layer's attention output."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import CSA2TrtllmMetadata
    from tensorrt_llm._torch.metadata import KVCacheParams

    metadata = CSA2TrtllmMetadata(max_num_requests=4, max_num_tokens=8192, kv_cache_manager=manager)
    metadata.request_ids = [request.py_request_id for request in requests]
    metadata.num_contexts = len(requests)
    metadata.prompt_lens = [request.prompt_len for request in requests]
    metadata.seq_lens = torch.tensor(metadata.prompt_lens, dtype=torch.int32)
    metadata.kv_cache_params = KVCacheParams(
        use_cache=True, num_cached_tokens_per_seq=[0] * len(requests)
    )
    metadata.prepare()
    attention = []
    metadata.reset_routing()
    for model in layers:
        project = model._project_output

        def capture(output, positions, **kwargs):
            attention.append(output.clone())
            return project(output, positions, **kwargs)

        model._project_output = capture
        try:
            model(hidden, metadata.csa2_positions, metadata)
        finally:
            del model._project_output
    return attention


@skip_no_fused_context
@pytest.mark.parametrize(
    "fused_context_cache", [1, 2, pytest.param((2, "fp8"), id="2-fp8")], indirect=True
)
@torch.inference_mode()
def test_context_prefill_runs_fused_kernel(monkeypatch, fused_context_cache):
    """A prefill of SWA-only, Full and Reuse layers runs every layer's context tile on the fused
    kernel and matches the trtllm-gen context FMHA."""
    manager, requests = fused_context_cache
    layers = _fused_context_layers(
        manager.layout,
        "fp8" if manager.swa_cache_format == "swa_fp8" else "fp8_ds_mla",
    )
    assert all(model.backend.swa_cache_format == manager.swa_cache_format for model in layers)
    hidden = torch.randn(
        sum(request.prompt_len for request in requests), 128, device="cuda", dtype=torch.bfloat16
    )
    op = torch.ops.trtllm.csa2_sparse_context
    calls = []

    def record(*args, **kwargs):
        calls.append(args[1].shape[0])
        return op(*args, **kwargs)

    monkeypatch.setattr(torch.ops.trtllm, "csa2_sparse_context", record)
    fused = _prefill_attention(layers, manager, requests, hidden)
    assert calls == [hidden.shape[0]] * len(layers)
    for model in layers:
        model.backend.fused_context = False
    reference = _prefill_attention(layers, manager, requests, hidden)
    assert len(calls) == len(layers)
    for actual, expected in zip(fused, reference, strict=True):
        error = (actual.float() - expected.float()).norm() / expected.float().norm()
        assert error <= 1e-3


@pytest.fixture
def long_chunk_cache():
    """Manager with SWA-only and ratio-2 layers and one request prefilled as a single 65536-token chunk."""
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest
    from tensorrt_llm.bindings import DataType, SamplingConfig
    from tensorrt_llm.bindings.internal.batch_manager import CacheType
    from tensorrt_llm.llmapi.llm_args import KvCacheConfig
    from tensorrt_llm.mapping import Mapping

    length = 65536
    layout = CSA2Layout((0, 2, 2), (1,), (1,), index_topk=512, window_size=128)
    manager = CSA2CacheManager(
        KvCacheConfig(
            enable_block_reuse=False,
            max_tokens=length + 1024,
            enable_swa_scratch_reuse=True,
            dtype="fp8_ds_mla",
        ),
        CacheType.SELFKONLY,
        layout=layout,
        num_layers=3,
        tokens_per_block=128,
        mapping=Mapping(),
        max_seq_len=length + 128,
        max_batch_size=1,
        max_input_len=length,
        max_num_tokens=length,
        dtype=DataType.BF16,
        vocab_size=1024,
    )
    llm_request = LlmRequest(
        request_id=31,
        max_new_tokens=4,
        input_tokens=[token % 1024 for token in range(length)],
        sampling_config=SamplingConfig(),
        is_streaming=False,
    )
    assert manager.prepare_context(llm_request)
    assert manager.resize_context(llm_request, llm_request.context_chunk_size)
    manager._stream.synchronize()
    yield manager, llm_request
    manager.free_resources(llm_request)
    manager.shutdown()


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_ratio2_compression_of_a_long_chunk(long_chunk_cache):
    """A 65536-token chunk, more tokens than CUDA grid rows, compresses through its prefill metadata
    like the reference pooling."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2.compressor import CSA2Compressor
    from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import CSA2TrtllmMetadata
    from tensorrt_llm._torch.metadata import KVCacheParams

    manager, request = long_chunk_cache
    length = request.prompt_len
    metadata = CSA2TrtllmMetadata(
        max_num_requests=1, max_num_tokens=length, kv_cache_manager=manager
    )
    metadata.request_ids = [request.py_request_id]
    metadata.num_contexts = 1
    metadata.prompt_lens = [length]
    metadata.seq_lens = torch.tensor([length], dtype=torch.int32)
    metadata.kv_cache_params = KVCacheParams(use_cache=True, num_cached_tokens_per_seq=[0])
    metadata.prepare()
    torch.manual_seed(733)
    with torch.device("cuda"):
        compressor = CSA2Compressor(128, 512, 2, 1e-6)
    compressor.wkv_gate.weight.data.copy_(torch.randn_like(compressor.wkv_gate.weight) * 0.05)
    compressor.norm.weight.data.fill_(1.0)
    hidden = torch.randn(length, 128, device="cuda", dtype=torch.bfloat16)
    latent = compressor(hidden, metadata.get_compression_batch(1))
    expected = compressor.norm(_reference(compressor.wkv_gate(hidden).float(), 2, 512))
    torch.testing.assert_close(latent[: length // 2], expected, atol=0.016, rtol=0.008)
    assert not latent[length // 2 :].any()


def _native_context_layers(
    layout: CSA2Layout,
    kv_cache_dtype: str = "fp8_ds_mla",
    weights: list[dict[str, torch.Tensor]] | None = None,
    sparse_options: dict[str, bool | str] | None = None,
    q_lora_rank: int = 128,
    grouped_block: int = 128,
) -> tuple[list[DeepseekV41Attention], list[dict[str, torch.Tensor]]]:
    """Native MXFP8 layers with 64 heads and grouped O-A (``grouped_block`` scale blocks), one per
    layout layer.

    Returns the layers and their checkpoint weights; ``weights`` loads given ones instead.
    ``sparse_options`` overrides CSA2 parameters, such as the compute backend.
    Default prefill uses deterministic Top-K so output comparisons read the same KV rows.
    """
    from tensorrt_llm._torch.attention.backends.sparse.csa2.backend import CSA2TrtllmAttention
    from tensorrt_llm._torch.attention.backends.sparse.csa2.indexer import CSA2Indexer
    from tensorrt_llm._torch.modules.top_k import TopK

    layers, checkpoints = [], []
    for layer_idx in range(len(layout.compress_ratios)):
        model, checkpoint = _native_model(
            layout=layout,
            layer_idx=layer_idx,
            attention_heads=64,
            num_groups=8,
            grouped_block=grouped_block,
            kv_cache_dtype=kv_cache_dtype,
            max_positions=4096,
            hidden_size=256,
            sparse_options=sparse_options,
            q_lora_rank=q_lora_rank,
        )
        if weights is not None:
            checkpoint = weights[layer_idx]
            model.load_hf_weights(checkpoint)
        if model.layer.mode in (CSA2Mode.FULL, CSA2Mode.REINDEX):
            backend = model.backend
            assert isinstance(backend, CSA2TrtllmAttention)
            indexer = CSA2Indexer(
                layout,
                layer_idx,
                model.index_heads,
                model.index_head_dim,
                options=backend.sparse_params,
            )
            selector = indexer.top_k
            indexer.top_k = TopK(
                selector.top_k,
                prefill_implementation=selector.prefill_implementation,
                decode_implementation=selector.decode_implementation,
                compress_ratio=selector.compress_ratio,
                gvr_self_sampling=selector.gvr_self_sampling,
                gvr_deterministic=True,
                gvr_sorting=selector.gvr_sorting,
                wide_fp32_rows=selector.wide_fp32_rows,
                wide_cta_rows=selector.wide_cta_rows,
                split_long_rows=selector.split_long_rows,
            )
            indexer.narrow_prefill_top_k = None
            backend.indexer = indexer
        layers.append(model)
        checkpoints.append(checkpoint)
    return layers, checkpoints


def _prefill(layers, manager, requests, hidden):
    """One prefill forward through every layer on fresh metadata; returns each layer's output
    and the metadata, which keeps the index Top-K selections (``csa2_indices``)."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import CSA2TrtllmMetadata
    from tensorrt_llm._torch.metadata import KVCacheParams

    metadata = CSA2TrtllmMetadata(
        max_num_requests=manager.max_batch_size,
        max_num_tokens=manager.max_num_tokens,
        kv_cache_manager=manager,
    )
    metadata.request_ids = [request.py_request_id for request in requests]
    metadata.num_contexts = len(requests)
    metadata.prompt_lens = [request.prompt_len for request in requests]
    metadata.seq_lens = torch.tensor(metadata.prompt_lens, dtype=torch.int32)
    metadata.kv_cache_params = KVCacheParams(
        use_cache=True, num_cached_tokens_per_seq=[0] * len(requests)
    )
    metadata.prepare()
    metadata.reset_routing()
    return [model(hidden, metadata.csa2_positions, metadata) for model in layers], metadata


def _prefill_outputs(layers, manager, requests, hidden):
    """One prefill forward through every layer on fresh metadata; returns each layer's output."""
    return _prefill(layers, manager, requests, hidden)[0]


@skip_no_fused_context
@pytest.mark.parametrize("fused_context_cache", [(2, (4096, 2304), 8192)], indirect=True)
@torch.inference_mode()
def test_sm103_context_swa_dispatch(monkeypatch, fused_context_cache):
    """Run two continuations together, then one alone. Only the single request may reuse windows."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import CSA2TrtllmMetadata
    from tensorrt_llm._torch.metadata import KVCacheParams

    manager, requests = fused_context_cache
    model, _ = _native_model(
        layout=manager.layout,
        attention_heads=64,
        num_groups=8,
        grouped_block=128,
        kv_cache_dtype="fp8_ds_mla",
        max_positions=4096,
        hidden_size=256,
    )
    op = torch.ops.trtllm.csa2_sparse_context
    hints = []

    def record(*args, **kwargs):
        hints.append(kwargs.get("full_swa_window", False))
        return op(*args, **kwargs)

    monkeypatch.setattr(torch.ops.trtllm, "csa2_sparse_context", record)
    metadata = CSA2TrtllmMetadata(
        max_num_requests=2, max_num_tokens=manager.max_num_tokens, kv_cache_manager=manager
    )
    for cached, lengths in ((0, [128, 128]), (128, [896, 2176]), (1024, [3072])):
        batch = requests[: len(lengths)]
        metadata.request_ids = [request.py_request_id for request in batch]
        metadata.num_contexts = len(batch)
        metadata.prompt_lens = [request.prompt_len for request in batch]
        metadata.seq_lens = torch.tensor(lengths, dtype=torch.int32)
        metadata.kv_cache_params = KVCacheParams(
            use_cache=True, num_cached_tokens_per_seq=[cached] * len(batch)
        )
        metadata.prepare()
        metadata.reset_routing()
        hidden = torch.randn(sum(lengths), 256, device="cuda", dtype=torch.bfloat16)
        assert torch.isfinite(model(hidden, metadata.csa2_positions, metadata)).all()
    assert hints == [False, False, True]


@skip_no_fused_context
@pytest.mark.parametrize("fused_context_cache", [(2, (3072, 1), 4096)], indirect=True)
@torch.inference_mode()
def test_sm103_context_native_mxfp8_projection(monkeypatch, fused_context_cache):
    """A native block-32 O-A consumes the fused SWA buffers, preserving the original GEMMs."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import gen_fmha

    if not gen_fmha.sm103_engine_supported(torch.cuda.current_device()):
        pytest.skip("Requires the native SM103 CSA2 image")
    manager, requests = fused_context_cache
    model, _ = _native_model(
        layout=manager.layout,
        attention_heads=64,
        num_groups=8,
        kv_cache_dtype="fp8_ds_mla",
        max_positions=4096,
        hidden_size=256,
    )
    hidden = torch.randn(
        sum(request.prompt_len for request in requests), 256, device="cuda", dtype=torch.bfloat16
    )
    calls = []
    project = model._project_grouped_mxfp8

    def record(output, prequantized=None):
        calls.append(prequantized is not None)
        return project(output, prequantized)

    monkeypatch.setattr(model, "_project_grouped_mxfp8", record)
    actual = _prefill_outputs([model], manager, requests, hidden)
    monkeypatch.setattr(gen_fmha, "sm103_engine_supported", lambda _: False)
    # The reference takes the original GEMMs, not SM103's stored-weight O-A paths.
    monkeypatch.setattr(model, "_o_a_mxfp8_scale", None)
    monkeypatch.setattr(model, "_o_a_lowm_scale", None)
    expected = _prefill_outputs([model], manager, requests, hidden)
    assert calls == [True, False]
    # Centered FP32 softmax and the legacy BF16 path can round differently before quantization.
    error = (actual[0].float() - expected[0].float()).norm() / expected[0].float().norm()
    assert error < 1e-3


@skip_no_fused_context
@pytest.mark.parametrize("fused_context_cache", [2], indirect=True)
@pytest.mark.parametrize("kv_magnitude", [1.0, 1024.0])
@torch.inference_mode()
def test_context_query_stays_unit_scale_fp8(monkeypatch, fused_context_cache, kv_magnitude):
    """A context-only prefill on the fused kernel projects Q to unit-scale E4M3 only.

    BMM1 then takes the staged KV scale alone and the KV range is no longer capped by
    Q. With unit staging scales this is byte-identical to the BF16 Q plus fixup path;
    with KV beyond the E4M3 range it is closer to BF16 staging than that path.
    """
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import query_projection

    manager, requests = fused_context_cache
    torch.manual_seed(79)
    layers, weights = _native_context_layers(manager.layout)
    # BF16 staging of the same weights is the higher-precision reference.
    reference_layers, _ = _native_context_layers(manager.layout, "auto", weights)
    for model, reference in zip(layers, reference_layers, strict=True):
        assert (
            cast("CSA2TrtllmAttention", model.backend).fused_context
            and not cast("CSA2TrtllmAttention", reference.backend).native_fp8
        )
        for norm in (model.kv_norm, reference.kv_norm):
            norm.weight.data.fill_(kv_magnitude)
    hidden = torch.randn(
        sum(request.prompt_len for request in requests), 256, device="cuda", dtype=torch.bfloat16
    )
    calls = []
    for name in ("fp8_query_gemm", "query_gemm_rope", "fixup_fp8_query"):

        def spy(*args, _original=getattr(query_projection, name), _name=name, **kwargs):
            calls.append(_name)
            return _original(*args, **kwargs)

        monkeypatch.setattr(query_projection, name, spy)
    unit = _prefill_outputs(layers, manager, requests, hidden)
    assert calls == ["fp8_query_gemm"] * len(layers)
    calls.clear()
    for model in layers:
        model._unit_scale_context_query = False
    scaled = _prefill_outputs(layers, manager, requests, hidden)
    assert calls == ["query_gemm_rope", "fixup_fp8_query"] * len(layers)
    reference = _prefill_outputs(reference_layers, manager, requests, hidden)
    for actual, previous, expected in zip(unit, scaled, reference, strict=True):
        assert torch.isfinite(actual).all()
        if kv_magnitude == 1.0:
            torch.testing.assert_close(actual, previous, atol=0, rtol=0)
        error = (actual.float() - expected.float()).norm() / expected.float().norm()
        previous_error = (previous.float() - expected.float()).norm() / expected.float().norm()
        assert error <= max(previous_error * 1.01, 0.02), (error, previous_error)


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7)),
    reason="CSA2 PrimTS requires SM100, SM103 or SM107",
)
@pytest.mark.parametrize("fused_context_cache", [2], indirect=True)
@torch.inference_mode()
def test_prims_ts_context_reads_projected_unit_scale_query(monkeypatch, fused_context_cache):
    """PrimTS context reads the fused Q-B projection's unit-scale E4M3 Q.

    That Q is the projection's BF16 Q rounded exactly as PrimTS's own quantization rounds
    it, so every way of handing PrimTS this projection's Q gives identical outputs. With only
    the E4M3 Q, PrimTS gets no BF16 Q buffer, and no BF16 output buffer where its plan writes
    the grouped MXFP8 O-A input.
    """
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import (
        _prims_ts_quantization,
        prims_ts,
        query_projection,
    )

    manager, requests = fused_context_cache
    torch.manual_seed(83)
    layers, _ = _native_context_layers(
        manager.layout, sparse_options={"compute_backend": "prims_ts"}
    )
    assert all(
        cast("CSA2TrtllmAttention", model.backend).compute_backend == "prims_ts" for model in layers
    )
    # PrimTS takes the fused context kernel on the fp8 KV cache only, so it attends these
    # fp8_ds_mla context tiles itself.
    assert not any(cast("CSA2TrtllmAttention", model.backend).fused_context for model in layers)
    hidden = torch.randn(
        sum(request.prompt_len for request in requests), 256, device="cuda", dtype=torch.bfloat16
    )
    calls = []
    for owner, name in (
        (query_projection, "fp8_query_gemm"),
        (query_projection, "query_gemm_rope"),
        (_prims_ts_quantization.UnitScaleQuery, "run"),
    ):

        def spy(*args, _original=getattr(owner, name), _name=name, **kwargs):
            calls.append(_name)
            return _original(*args, **kwargs)

        monkeypatch.setattr(owner, name, spy)
    buffers = []
    forward = prims_ts.CSA2PrimsTS._forward_packed

    def record(self, q, metadata, forward_args):
        offered = forward_args.sparse_backend_args.state.output_mxfp8 is not None
        writes = self.writes_mxfp8_output(q.device, metadata.num_tokens, metadata.num_sparse_topk)
        # Only a tile whose plan writes the grouped MXFP8 O-A input is offered its buffers.
        assert writes or not offered
        buffers.append((q.stride(0) == 0, forward_args.output.stride(0) == 0, offered))
        return forward(self, q, metadata, forward_args)

    monkeypatch.setattr(prims_ts.CSA2PrimsTS, "_forward_packed", record)
    # A context-only prefill projects Q to unit-scale E4M3 only, and PrimTS quantizes none.
    unit = _prefill_outputs(layers, manager, requests, hidden)
    assert calls == ["fp8_query_gemm"] * len(layers)
    assert len(buffers) == len(layers) and any(writes for _, _, writes in buffers)
    assert all(
        q_unwritten and out_unwritten == writes for q_unwritten, out_unwritten, writes in buffers
    )
    calls.clear()
    buffers.clear()
    # Writing the BF16 Q as well, the projection hands PrimTS the same E4M3 Q.
    for model in layers:
        model._unit_scale_context_query = False
    both = _prefill_outputs(layers, manager, requests, hidden)
    assert calls == ["query_gemm_rope"] * len(layers)
    # The BF16 Q is now a real buffer; the output still depends only on the MXFP8 plan.
    assert all(
        not q_unwritten and out_unwritten == writes
        for q_unwritten, out_unwritten, writes in buffers
    )
    calls.clear()
    # Ignoring the projected Q, PrimTS rounds that projection's BF16 Q itself.
    monkeypatch.setattr(
        prims_ts.CSA2PrimsTS, "_context_query", staticmethod(lambda q, raw, forward_args: q)
    )
    own = _prefill_outputs(layers, manager, requests, hidden)
    assert calls == ["query_gemm_rope", "run"] * len(layers)
    for actual, written, quantized in zip(unit, both, own, strict=True):
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual, written, atol=0, rtol=0)
        torch.testing.assert_close(actual, quantized, atol=0, rtol=0)


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7)),
    reason="CSA2 PrimTS requires SM100, SM103 or SM107",
)
@pytest.mark.parametrize("fused_context_cache", [2], indirect=True)
@torch.inference_mode()
def test_prims_ts_context_offers_mxfp8_output_only_to_plans_that_write_it(
    monkeypatch, fused_context_cache
):
    """16-head PrimTS context tiles, whose plans cannot write the grouped MXFP8 O-A input, get
    no MXFP8 buffers and write the BF16 output that the O-A projection then reads."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import prims_ts

    manager, requests = fused_context_cache
    torch.manual_seed(89)
    layers = [
        _native_model(
            layout=manager.layout,
            layer_idx=layer_idx,
            attention_heads=16,
            num_groups=2,
            grouped_block=128,
            kv_cache_dtype="fp8_ds_mla",
            max_positions=4096,
            hidden_size=256,
            sparse_options={"compute_backend": "prims_ts"},
        )[0]
        for layer_idx in range(len(manager.layout.compress_ratios))
    ]
    hidden = torch.randn(
        sum(request.prompt_len for request in requests), 256, device="cuda", dtype=torch.bfloat16
    )
    tiles = []
    forward = prims_ts.CSA2PrimsTS._forward_packed

    def record(self, q, metadata, forward_args):
        assert not self.writes_mxfp8_output(q.device, metadata.num_tokens, metadata.num_sparse_topk)
        tiles.append(
            (
                forward_args.sparse_backend_args.state.output_mxfp8,
                forward_args.output.stride(0),
            )
        )
        return forward(self, q, metadata, forward_args)

    monkeypatch.setattr(prims_ts.CSA2PrimsTS, "_forward_packed", record)
    outputs = _prefill_outputs(layers, manager, requests, hidden)
    assert len(tiles) == len(layers)
    assert all(offered is None and stride != 0 for offered, stride in tiles)
    assert all(torch.isfinite(output).all() for output in outputs)


@skip_no_fused_context
@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7)),
    reason="CSA2 PrimTS requires SM100, SM103 or SM107",
)
@pytest.mark.parametrize(
    "fused_context_cache", [pytest.param((2, "fp8"), id="2-fp8")], indirect=True
)
@torch.inference_mode()
def test_prims_ts_context_runs_fused_kernel(monkeypatch, fused_context_cache):
    """A PrimTS prefill of SWA-only, Full and Reuse layers on the fp8 KV cache runs every layer's
    context tile on the native fused context kernel, as the native provider does, and equals its
    outputs bit for bit on every row both select the same KV rows for; PrimTS attends those tiles
    only without that kernel, and then within the fused kernel's error of native BF16 staging
    over the same cache."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import prims_ts

    manager, requests = fused_context_cache
    kv_cache_dtype = "fp8" if manager.swa_cache_format == "swa_fp8" else "fp8_ds_mla"
    torch.manual_seed(89)
    native, weights = _native_context_layers(manager.layout, kv_cache_dtype)
    layers, _ = _native_context_layers(
        manager.layout, kv_cache_dtype, weights, sparse_options={"compute_backend": "prims_ts"}
    )
    for model in layers:
        assert (
            cast("CSA2TrtllmAttention", model.backend).compute_backend == "prims_ts"
            and cast("CSA2TrtllmAttention", model.backend).fused_context
        )
        assert (
            cast("CSA2TrtllmAttention", model.backend).kv_input_mode == "packed"
            and not cast("CSA2TrtllmAttention", model.backend).native_fp8
        )
    hidden = torch.randn(
        sum(request.prompt_len for request in requests), 256, device="cuda", dtype=torch.bfloat16
    )
    op = torch.ops.trtllm.csa2_sparse_context
    calls = []
    swa_hints = []

    def record(*args, **kwargs):
        swa_hints.append(kwargs.get("full_swa_window", False))
        calls.append(args[1].shape[0])
        return op(*args, **kwargs)

    monkeypatch.setattr(torch.ops.trtllm, "csa2_sparse_context", record)
    attended = []
    forward = prims_ts.CSA2PrimsTS._forward_packed

    def record_prims_ts(self, q, metadata, forward_args):
        attended.append(q.shape[0])
        return forward(self, q, metadata, forward_args)

    monkeypatch.setattr(prims_ts.CSA2PrimsTS, "_forward_packed", record_prims_ts)
    expected, native_metadata = _prefill(native, manager, requests, hidden)
    assert calls == [hidden.shape[0]] * len(native)
    assert not any(swa_hints)  # Multiple requests, each starting with an empty window.
    calls.clear()
    actual, prims_metadata = _prefill(layers, manager, requests, hidden)
    assert calls == [hidden.shape[0]] * len(layers) and not attended
    # Rows that select the same KV rows run the same kernel on the same inputs.
    assert native_metadata.csa2_indices.keys() == prims_metadata.csa2_indices.keys()
    tied = torch.zeros(hidden.shape[0], dtype=torch.bool, device=hidden.device)
    for layer, indices in native_metadata.csa2_indices.items():
        tied |= (indices != prims_metadata.csa2_indices[layer]).any(-1)
    assert int(tied.sum()) * 100 <= hidden.shape[0]
    for value, reference in zip(actual, expected, strict=True):
        assert torch.isfinite(value).all()
        torch.testing.assert_close(value[~tied], reference[~tied], atol=0, rtol=0)
    calls.clear()
    for model in layers:
        cast("CSA2TrtllmAttention", model.backend).fused_context = False
    own, own_metadata = _prefill(layers, manager, requests, hidden)
    assert not calls and attended == [hidden.shape[0]] * len(layers)
    bf16, _ = _native_context_layers(
        manager.layout, kv_cache_dtype, weights, sparse_options={"use_fp8_staging": False}
    )
    exact, exact_metadata = _prefill(bf16, manager, requests, hidden)
    same = ~tied
    for layer, indices in native_metadata.csa2_indices.items():
        same &= ~(indices != own_metadata.csa2_indices[layer]).any(-1)
        same &= ~(indices != exact_metadata.csa2_indices[layer]).any(-1)
    assert int(same.sum()) * 100 >= hidden.shape[0] * 98
    for value, reference, truth in zip(own, expected, exact, strict=True):
        assert torch.isfinite(value).all()

        def error(output: torch.Tensor) -> float:
            difference = (output[same] - truth[same]).float().abs().mean()
            return (difference / truth[same].float().abs().mean()).item()

        # About 6% for both FP8 paths on B200; PrimTS's own E4M3 attention is no worse.
        assert error(value) <= 1.25 * error(reference) < 0.1


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7)),
    reason="CSA2 PrimTS requires SM100, SM103 or SM107",
)
@pytest.mark.parametrize(
    "fused_context_cache", [pytest.param((2, "fp8"), id="2-fp8")], indirect=True
)
@torch.inference_mode()
def test_prims_ts_reuse_layer_reads_its_owners_main_bank(monkeypatch, fused_context_cache):
    """An eager PrimTS prefill decodes a KV owner's MAIN rows into the context bank once: its
    Reuse layer reads the rows the owner's Full layer decoded, with the outputs of decoding
    them again."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import _prims_ts_bank, prims_ts

    manager, requests = fused_context_cache
    torch.manual_seed(89)
    layers, _ = _native_context_layers(
        manager.layout, "fp8", sparse_options={"compute_backend": "prims_ts"}
    )
    for model in layers:
        # PrimTS attends the context tiles itself, from the context MAIN bank.
        cast("CSA2TrtllmAttention", model.backend).fused_context = False
    hidden = torch.randn(
        sum(request.prompt_len for request in requests), 256, device="cuda", dtype=torch.bfloat16
    )
    decodes = []
    decode = _prims_ts_bank.decode_main_bank

    def record(pool, plan, bank, marks=None, **kwargs):
        decodes.append(marks is None and not plan.selected_only)
        return decode(pool, plan, bank, marks, **kwargs)

    monkeypatch.setattr(_prims_ts_bank, "decode_main_bank", record)
    shared, shared_metadata = _prefill(layers, manager, requests, hidden)
    # Layer 0 is SWA-only; layer 1 (Full) owns the MAIN rows layer 2 (Reuse) reads.
    assert decodes == [True]
    decodes.clear()
    monkeypatch.setattr(prims_ts.CSA2PrimsTS, "_main_bank_key", staticmethod(lambda *args: None))
    again, again_metadata = _prefill(layers, manager, requests, hidden)
    assert decodes == [True, True]
    # Rows that select the same KV rows in both prefills attend the same operands.
    same = torch.ones(hidden.shape[0], dtype=torch.bool, device=hidden.device)
    for layer, indices in shared_metadata.csa2_indices.items():
        same &= ~(indices != again_metadata.csa2_indices[layer]).any(-1)
    assert int(same.sum()) * 100 >= hidden.shape[0] * 98
    for value, reference in zip(shared, again, strict=True):
        torch.testing.assert_close(value[same], reference[same], atol=0, rtol=0)


@skip_no_fused_context
@pytest.mark.parametrize("fused_context_cache", [(2, (1024,), 1024)], indirect=True)
@torch.inference_mode()
def test_fused_query_rope_prewarm_avoids_first_use_compiles(
    monkeypatch: pytest.MonkeyPatch, fused_context_cache: tuple
) -> None:
    """DecoderWarmup's decode-kernel prewarm compiles query_gemm_rope and _fixup_fp8_query once
    for eligible layers (including the i64 N>=2^31 boundary) and skips ineligible configs."""
    from typing import Any

    import cutlass.cute as cute
    import triton
    from _torch.pyexecutor.engine.runners.decoder.utils import decoder_config, decoder_warmup

    from tensorrt_llm._torch.attention.backends.sparse.csa2 import query_projection

    manager, requests = fused_context_cache
    max_num_tokens = manager.max_num_tokens
    fixup_caches = query_projection._fixup_fp8_query.device_caches
    saved_fixup_caches = {dev: dict(entry[0]) for dev, entry in fixup_caches.items()}
    try:
        torch.manual_seed(79)
        layers, weights = _native_context_layers(manager.layout)
        bf16_layers, _ = _native_context_layers(manager.layout, "auto", weights)
        for model in layers:
            model._unit_scale_context_query = False
        hidden = torch.randn(
            sum(req.prompt_len for req in requests), 256, device="cuda", dtype=torch.bfloat16
        )

        cute_compiles: list[str] = []
        triton_compiles: list[str] = []
        orig_cute_compile = cute.compile
        prev_triton_hook = triton.knobs.runtime.jit_post_compile_hook

        def spy_cute_compile(fn: Any, *args: Any, **kwargs: Any) -> Any:
            cute_compiles.append(getattr(fn, "__qualname__", getattr(fn, "__name__", str(fn))))
            return orig_cute_compile(fn, *args, **kwargs)

        def spy_triton_compile(*args: Any, **kwargs: Any) -> Any:
            fn = kwargs.get("fn")
            triton_compiles.append(
                getattr(fn, "name", getattr(getattr(fn, "fn", fn), "__name__", str(fn)))
            )
            return prev_triton_hook(*args, **kwargs) if prev_triton_hook is not None else None

        monkeypatch.setattr(cute, "compile", spy_cute_compile)
        monkeypatch.setattr(triton.knobs.runtime, "jit_post_compile_hook", spy_triton_compile)

        def run_decode_prewarm(module_layers: list[nn.Module], token_limit: int) -> None:
            warmup = decoder_warmup(
                decoder_config(max_num_tokens=token_limit),
                model=torch.nn.ModuleList(module_layers),
            )
            warmup._prewarm_model_decode_kernels(None)

        monkeypatch.setattr(query_projection, "_COMPILED", {})
        if hasattr(query_projection, "_FIXUP_PREWARMED"):
            monkeypatch.setattr(query_projection, "_FIXUP_PREWARMED", set())
        for entry in fixup_caches.values():
            entry[0].clear()

        run_decode_prewarm(bf16_layers, 2048)
        run_decode_prewarm(layers, 1023)
        assert not any(name.endswith("wrapper_query") for name in cute_compiles), cute_compiles
        assert "_fixup_fp8_query" not in triton_compiles, triton_compiles

        run_decode_prewarm(layers, max_num_tokens)
        assert any(name.endswith("wrapper_query") for name in cute_compiles), cute_compiles
        assert "_fixup_fp8_query" in triton_compiles, triton_compiles
        cute_compiles.clear()
        triton_compiles.clear()

        dispatched: set[str] = set()
        for fn_name in ("query_gemm_rope", "fixup_fp8_query"):

            def spy_dispatch(
                *args: Any,
                _orig: Any = getattr(query_projection, fn_name),
                _name: str = fn_name,
                **kwargs: Any,
            ) -> Any:
                dispatched.add(_name)
                return _orig(*args, **kwargs)

            monkeypatch.setattr(query_projection, fn_name, spy_dispatch)

        _prefill_outputs(layers, manager, requests, hidden)

        assert {"query_gemm_rope", "fixup_fp8_query"}.issubset(dispatched), dispatched
        assert not any(name.endswith("wrapper_query") for name in cute_compiles), cute_compiles
        assert "_fixup_fp8_query" not in triton_compiles, triton_compiles

        tiny_q = torch.zeros((1,), dtype=torch.bfloat16, device="cuda")
        tiny_quant_q = torch.zeros((1,), dtype=torch.float8_e4m3fn, device="cuda")
        unit_scale = torch.ones((1,), dtype=torch.float32, device="cuda")
        query_projection._fixup_fp8_query.warmup(
            tiny_q, tiny_quant_q, unit_scale, 1 << 31, 1024, grid=(1,)
        )
        assert "_fixup_fp8_query" not in triton_compiles, triton_compiles
    finally:
        for dev, entry in fixup_caches.items():
            entry[0].clear()
            if dev in saved_fixup_caches:
                entry[0].update(saved_fixup_caches[dev])


@skip_no_fused_context
@pytest.mark.parametrize(
    "fused_context_cache", [pytest.param((2, "fp8"), id="2-fp8")], indirect=True
)
@torch.inference_mode()
def test_prims_ts_prewarm_covers_fixup_and_grouped_output_mxfp8(
    monkeypatch: pytest.MonkeyPatch, fused_context_cache: tuple
) -> None:
    """DecoderWarmup prewarms _fixup_fp8_query and reachable grouped_output_mxfp8 tactics
    for PrimTS fused-context layers so first mixed steps do not compile inline."""
    from typing import Any

    import cutlass.cute as cute
    import triton
    from _torch.pyexecutor.engine.runners.decoder.utils import decoder_config, decoder_warmup

    from tensorrt_llm import _jit_share as jit_share
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import projection, query_projection
    from tensorrt_llm._torch.attention.backends.sparse.csa2.params import (
        csa2_prims_ts_unsupported_reason,
    )

    reason = csa2_prims_ts_unsupported_reason()
    if reason is not None:
        pytest.skip(reason)

    manager, _ = fused_context_cache
    fixup_caches = query_projection._fixup_fp8_query.device_caches
    saved_fixup_caches = {dev: dict(entry[0]) for dev, entry in fixup_caches.items()}
    try:
        torch.manual_seed(83)
        layers, weights = _native_context_layers(
            manager.layout, "fp8", sparse_options={"compute_backend": "prims_ts"}
        )
        assert not layers[0].backend.native_fp8
        assert layers[0].backend.fused_context
        bf16_layers, _ = _native_context_layers(manager.layout, "auto", weights)

        cute_compiles: list[str] = []
        triton_compiles: list[str] = []
        orig_cute_compile = cute.compile
        prev_triton_hook = triton.knobs.runtime.jit_post_compile_hook

        def spy_cute_compile(fn: Any, *args: Any, **kwargs: Any) -> Any:
            cute_compiles.append(getattr(fn, "__qualname__", getattr(fn, "__name__", str(fn))))
            return orig_cute_compile(fn, *args, **kwargs)

        def spy_triton_compile(*args: Any, **kwargs: Any) -> Any:
            fn = kwargs.get("fn")
            triton_compiles.append(
                getattr(fn, "name", getattr(getattr(fn, "fn", fn), "__name__", str(fn)))
            )
            return prev_triton_hook(*args, **kwargs) if prev_triton_hook is not None else None

        monkeypatch.setattr(cute, "compile", spy_cute_compile)
        monkeypatch.setattr(triton.knobs.runtime, "jit_post_compile_hook", spy_triton_compile)

        def run_decode_prewarm(module_layers: list[nn.Module], token_limit: int) -> None:
            warmup = decoder_warmup(
                decoder_config(max_num_tokens=token_limit),
                model=torch.nn.ModuleList(module_layers),
            )
            warmup._prewarm_model_decode_kernels(None)

        monkeypatch.setattr(query_projection, "_COMPILED", {})
        monkeypatch.setattr(query_projection, "_FIXUP_PREWARMED", set())
        fresh_grouped_cache: dict = {}
        monkeypatch.setattr(projection, "_COMPILED", fresh_grouped_cache)
        monkeypatch.setattr(
            projection.GroupedOutputMXFP8Runner, "kernel_cache", fresh_grouped_cache
        )
        for entry in fixup_caches.values():
            entry[0].clear()

        # Control: layers without FP8/MXFP8 query or O-A fusion compile nothing.
        for layer in bf16_layers:
            layer._o_a_mxfp8_scale = None
        run_decode_prewarm(bf16_layers, 4096)
        assert not cute_compiles and "_fixup_fp8_query" not in triton_compiles

        # PrimTS layers with max_num_tokens=2048 compile low-M and M-major mid-M O-A, plus fixup.
        run_decode_prewarm(layers, 2048)
        assert "_fixup_fp8_query" in triton_compiles, triton_compiles
        mid_count = sum(1 for name in cute_compiles if name.endswith("wrapper_grouped"))
        assert mid_count == 2, cute_compiles
        cute_compiles.clear()
        triton_compiles.clear()

        # Simulate autotuning installing SharedKernelCache, then warm a larger token limit.
        jit_share.share_kernel_caches(
            [projection.GroupedOutputMXFP8Runner(False), projection.GroupedOutputMXFP8Runner(True)]
        )
        assert isinstance(
            projection.GroupedOutputMXFP8Runner.kernel_cache, jit_share.SharedKernelCache
        )

        # Extending to 4096 compiles only the N-major high-M tactic into the shared cache.
        run_decode_prewarm(layers, 4096)
        high_count = sum(1 for name in cute_compiles if name.endswith("wrapper_grouped"))
        assert high_count == 1, cute_compiles
        assert "_fixup_fp8_query" not in triton_compiles, triton_compiles
        assert len(projection.GroupedOutputMXFP8Runner.kernel_cache) == 3
        cute_compiles.clear()
        triton_compiles.clear()

        # Serving-sized mixed outputs (148 and 4096 rows) and fixup run with zero recompiles.
        layer = layers[0]
        out_width = layer.num_heads_tp * layer.qk_head_dim
        for rows in (148, 4096):
            attn_out = torch.randn((rows, out_width), device="cuda", dtype=torch.bfloat16)
            pos = torch.arange(rows, device="cuda", dtype=torch.int32)
            projected = layer._project_output_mxfp8(attn_out, pos)
            assert projected is not None
        query_projection.fixup_fp8_query(
            torch.zeros((256, 512), device="cuda", dtype=torch.bfloat16),
            torch.zeros((256, 512), device="cuda", dtype=torch.float8_e4m3fn),
            torch.ones((1,), device="cuda", dtype=torch.float32),
        )
        assert not any(name.endswith("wrapper_grouped") for name in cute_compiles), cute_compiles
        assert "_fixup_fp8_query" not in triton_compiles, triton_compiles
    finally:
        for dev, entry in fixup_caches.items():
            entry[0].clear()
            if dev in saved_fixup_caches:
                entry[0].update(saved_fixup_caches[dev])


@skip_no_fused_context
@pytest.mark.parametrize("fused_context_cache", [2], indirect=True)
@torch.inference_mode()
def test_context_output_projection_quantizes_o_b_input(monkeypatch, fused_context_cache):
    """The fused context kernel's E4M3 output reaches O-B through one block-128 O-A GEMM whose
    epilogue writes O-B's MXFP8 input, and O-B runs on the persistent CuTe DSL GEMM; the
    outputs equal BF16 O-A, quantization and the native O-B GEMM."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import projection

    manager, requests = fused_context_cache
    torch.manual_seed(83)
    layers, _ = _native_context_layers(manager.layout)
    hidden = torch.randn(
        sum(request.prompt_len for request in requests), 256, device="cuda", dtype=torch.bfloat16
    )
    calls = []
    for name in ("grouped_output_block128_mxfp8", "dense_mxfp8_gemm"):

        def spy(*args, _original=getattr(projection, name), _name=name, **kwargs):
            calls.append((_name, args[0].shape))
            return _original(*args, **kwargs)

        monkeypatch.setattr(projection, name, spy)
    fused = _prefill_outputs(layers, manager, requests, hidden)
    assert calls == [
        ("grouped_output_block128_mxfp8", (8, hidden.shape[0], 8 * 512)),
        ("dense_mxfp8_gemm", (hidden.shape[0], 8 * 128)),
    ] * len(layers)
    calls.clear()
    for model in layers:
        model._fuse_o_a_mxfp8 = False
    separate = _prefill_outputs(layers, manager, requests, hidden)
    assert not calls
    for actual, expected in zip(fused, separate, strict=True):
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@skip_no_fused_context
@pytest.mark.parametrize("fused_context_cache", [2], indirect=True)
@torch.inference_mode()
def test_context_stored_block32_o_a_reads_kernel_mxfp8_input(monkeypatch, fused_context_cache):
    """With the stored 32-block O-A weights, the fused context kernel writes the grouped MXFP8 O-A
    input itself; the layer outputs equal those of its BF16 output through inverse_rope_mxfp8."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import gen_fmha, projection

    if torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("SM103 runs the stored 32-block O-A on the MXFP8 paths")
    manager, requests = fused_context_cache
    torch.manual_seed(91)
    layers, _ = _native_context_layers(manager.layout, grouped_block=32)
    assert all(model._o_a_lowm_scale is not None for model in layers)
    # The SM103 engine's sliding-window tiles take the native block-32 O-A in both runs.
    engine = gen_fmha.sm103_engine_supported(torch.cuda.current_device())
    quantized = [m for m in layers if not (engine and m.layer.mode == CSA2Mode.SWA)]
    hidden = torch.randn(
        sum(request.prompt_len for request in requests), 256, device="cuda", dtype=torch.bfloat16
    )
    calls = []
    quantize = projection.inverse_rope_mxfp8

    def spy(output, *args, **kwargs):
        calls.append(output.shape[0])
        return quantize(output, *args, **kwargs)

    monkeypatch.setattr(projection, "inverse_rope_mxfp8", spy)
    fused = _prefill_outputs(layers, manager, requests, hidden)
    assert not calls
    # Without the small-M codes the kernel writes BF16, which the grouped MXFP8 O-A quantizes.
    for model in layers:
        monkeypatch.setattr(model, "_o_a_lowm_scale", None)
    separate = _prefill_outputs(layers, manager, requests, hidden)
    assert calls == [hidden.shape[0]] * len(quantized)
    for actual, expected in zip(fused, separate, strict=True):
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@skip_no_fused_context
@pytest.mark.parametrize("fused_context_cache", [2], indirect=True)
@torch.inference_mode()
def test_context_o_a_input_workspace_matches_fresh_buffers(monkeypatch, fused_context_cache):
    """The fused context kernel's O-A input lives in one workspace per device and stream, holding
    stale bytes of a larger earlier forward; the layer outputs equal those from fresh buffers."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import module

    manager, requests = fused_context_cache
    torch.manual_seed(89)
    layers, _ = _native_context_layers(manager.layout)
    hidden = torch.randn(
        sum(request.prompt_len for request in requests), 256, device="cuda", dtype=torch.bfloat16
    )
    module._O_A_INPUT_WORKSPACES.clear()
    data, scale = module._o_a_input_buffers(hidden.device, 8, 2 * hidden.shape[0], 4096)
    data.view(torch.uint8).fill_(0x7F)
    scale.fill_(float("nan"))
    shared = _prefill_outputs(layers, manager, requests, hidden)
    assert len(module._O_A_INPUT_WORKSPACES) == 1

    def fresh(device, groups, rows, width):
        return (
            torch.full((groups, rows, width), 0x7F, dtype=torch.uint8, device=device).view(
                torch.float8_e4m3fn
            ),
            torch.full((groups, width // 128, (rows + 3) // 4 * 4), float("nan"), device=device),
        )

    monkeypatch.setattr(module, "_o_a_input_buffers", fresh)
    separate = _prefill_outputs(layers, manager, requests, hidden)
    for actual, expected in zip(shared, separate, strict=True):
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@skip_no_fused_context
@pytest.mark.parametrize("fused_context_cache", [2], indirect=True)
@torch.inference_mode()
def test_context_index_q_reads_mxfp8_latent(monkeypatch, fused_context_cache):
    """The fused context Q projection hands the index-Q projection its MXFP8 latent instead of
    the BF16 one; the index queries are unchanged."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import projection

    manager, requests = fused_context_cache
    torch.manual_seed(85)
    layers, _ = _native_context_layers(manager.layout)
    hidden = torch.randn(
        sum(request.prompt_len for request in requests), 256, device="cuda", dtype=torch.bfloat16
    )
    stored = []
    original = projection.rms_norm_mxfp8

    def spy(*args, **kwargs):
        result = original(*args, **kwargs)
        stored.append(result[0] is not None)
        return result

    monkeypatch.setattr(projection, "rms_norm_mxfp8", spy)
    index_queries = []
    for model in layers:
        project = model._project_index_q

        def capture(qr, positions, _project=project):
            result = _project(qr, positions)
            index_queries.append(None if result[0] is None else result[0].clone())
            return result

        model._project_index_q = capture
    latent = _prefill_outputs(layers, manager, requests, hidden)
    assert stored == [False] * len(layers)
    stored.clear()
    for model in layers:
        model._mxfp8_query_latent = False
    normalized = _prefill_outputs(layers, manager, requests, hidden)
    assert stored == [True] * len(layers)
    half = len(index_queries) // 2
    assert any(query is not None for query in index_queries[:half])
    for actual, expected in zip(index_queries[:half], index_queries[half:], strict=True):
        if expected is None:
            assert actual is None
        else:
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    for actual, expected in zip(latent, normalized, strict=True):
        assert torch.isfinite(actual).all()
        error = (actual.float() - expected.float()).norm() / expected.float().norm()
        assert error <= 1e-2, error


@skip_no_fused_context
@pytest.mark.parametrize(
    "fused_context_cache,kv_cache_dtype",
    [((2, "fp8_ds_mla"), "fp8_ds_mla"), ((2, "fp8"), "fp8")],
    indirect=["fused_context_cache"],
)
@torch.inference_mode()
def test_sm103_context_prefill_fused_swa_publication(
    monkeypatch, fused_context_cache, kv_cache_dtype: str
):
    """On SM103 with q_lora_rank=1280 and latent_mxfp8, SWA/REUSE prefill runs fused 528-byte
    SWA publication for ``fp8_ds_mla`` and routes 512-byte ``fp8`` (``swa_fp8``) rows to the
    regular format-aware writer while keeping Q fusion; every layer enters once and matches
    fallback."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import projection
    from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import CSA2TrtllmMetadata

    if not projection._sm103_norm_quant_supported(torch.device("cuda")):
        pytest.skip("SM103 norm/quant kernels required")

    manager, requests = fused_context_cache
    torch.manual_seed(91)
    layers, _ = _native_context_layers(
        manager.layout, kv_cache_dtype=kv_cache_dtype, q_lora_rank=1280
    )
    hidden = torch.randn(
        sum(request.prompt_len for request in requests), 256, device="cuda", dtype=torch.bfloat16
    )

    entered_layers: list[int] = []
    orig_enter = CSA2TrtllmMetadata.enter_layer

    def spy_enter(self_meta, layer):
        entered_layers.append(layer.layer_idx)
        return orig_enter(self_meta, layer)

    monkeypatch.setattr(CSA2TrtllmMetadata, "enter_layer", spy_enter)
    backend_published: list[int] = []
    for model in layers:
        orig_pub = model.backend.publish_layer_rows

        def spy_pub(state, *args, _orig=orig_pub, _idx=model.layer.layer_idx, **kwargs):
            backend_published.append(_idx)
            return _orig(state, *args, **kwargs)

        model.backend.publish_layer_rows = spy_pub

    # Initialize SWA cache pools with a non-zero sentinel before each run so stale bytes cannot
    # mask missing writes and stray writes to unwritten slots fail exact equality.
    for idx in (0, 2):
        manager.get_swa_buffer(idx).fill_(0xA5)
    # Pass an owned pair through the real forward. The decoder retains the holder during attention.
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import module

    original = layers[0].forward
    refs = []
    holder = module.MhcPrefillInput(module.mxfp8_quantize_activation(hidden))
    assert holder.pair is not None
    refs.extend(weakref.ref(x) for x in holder.pair)

    def with_pair(*args, **kwargs):
        return original(*args, **kwargs, hidden_states_mxfp8=holder)

    def check_release(*args, **kwargs):
        assert holder.pair is None and all(ref() is None for ref in refs)
        return norm(*args, **kwargs)

    norm_name = (
        "fused_qnorm_mxfp8_swa_scatter" if kv_cache_dtype == "fp8_ds_mla" else "rms_norm_mxfp8"
    )
    norm = getattr(projection, norm_name)
    with monkeypatch.context() as mp:
        mp.setattr(layers[0], "forward", with_pair)
        mp.setattr(projection, norm_name, check_release)
        fused_outputs = _prefill_outputs(layers, manager, requests, hidden)
    assert holder.pair is None
    fused_swa_caches = {idx: manager.get_swa_buffer(idx).clone() for idx in range(len(layers))}
    for idx in (0, 2):
        assert (fused_swa_caches[idx] != 0xA5).any()
    # Every layer must be entered exactly once. Layer 0 (SWA-only) and layer 2 (REUSE) publish via
    # fused SM103 scatter only for 528-byte fp8_ds_mla; 512-byte fp8 uses the regular writer once.
    assert entered_layers == [0, 1, 2]
    assert backend_published == ([1] if kv_cache_dtype == "fp8_ds_mla" else [0, 1, 2])

    entered_layers.clear()
    backend_published.clear()
    for idx in (0, 2):
        manager.get_swa_buffer(idx).fill_(0xA5)
    monkeypatch.setattr(projection, "_sm103_norm_quant_supported", lambda device: False)
    fallback_outputs = _prefill_outputs(layers, manager, requests, hidden)
    assert entered_layers == [0, 1, 2]
    assert backend_published == [0, 1, 2]
    for idx in (0, 2):
        assert torch.equal(fused_swa_caches[idx], manager.get_swa_buffer(idx))
    for actual, expected in zip(fused_outputs, fallback_outputs, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def _inverse_rope_reference(output, positions, cos_sin):
    """FP64 GPT-J inverse RoPE of each 512-channel head's last 64 channels."""
    rows = output.shape[0]
    x = output.double().view(rows, -1, 512).clone()
    tail = x[..., 448:].reshape(rows, -1, 32, 2)
    trig = cos_sin.double().view(-1, 2, 32)[positions.long()]
    cosine, sine = trig[:, None, 0, :], trig[:, None, 1, :]
    even, odd = tail[..., 0].clone(), tail[..., 1].clone()
    tail[..., 0], tail[..., 1] = even * cosine + odd * sine, odd * cosine - even * sine
    x[..., 448:] = tail.view(rows, -1, 64)
    return x


def _inverse_rope_o_a_reference(output, positions, cos_sin, weight, scale):
    """FP64 GPT-J inverse RoPE of each head's last 64 channels, then the block-128 O-A."""
    rows = output.shape[0]
    groups, rank, depth = weight.shape
    x = _inverse_rope_reference(output, positions, cos_sin)
    dequant = weight.double() * scale.double().repeat_interleave(128, 1).repeat_interleave(128, 2)
    return torch.einsum("mgd,grd->mgr", x.view(rows, groups, depth), dequant).reshape(rows, -1)


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("rows,groups,heads,split_k", [(6, 1, 8, None), (16, 2, 4, None)])
@torch.inference_mode()
def test_small_m_inverse_rope_o_a_matches_reference(rows, groups, heads, split_k):
    """Fused inverse RoPE + block-128 split-K O-A projection against an FP64 reference."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2.projection import (
        inverse_rope_block128_small_m,
    )

    gen = torch.Generator(device="cuda").manual_seed(rows * 7 + groups)
    rank, depth = 1024, heads * 512
    weight = (torch.randn(groups, rank, depth, device="cuda", generator=gen) * 0.5).to(
        torch.float8_e4m3fn
    )
    scale = torch.rand(groups, rank // 128, depth // 128, device="cuda", generator=gen) * 0.02
    cos_sin = (torch.rand(512, 2, 32, device="cuda", generator=gen) * 2 - 1).contiguous()
    output = torch.randn(rows, groups * depth, device="cuda", dtype=torch.bfloat16, generator=gen)
    positions = torch.randint(0, 512, (rows,), device="cuda", dtype=torch.int32, generator=gen)
    reference = _inverse_rope_o_a_reference(output, positions, cos_sin, weight, scale)
    kwargs = {} if split_k is None else {"split_k": split_k}
    actual = inverse_rope_block128_small_m(
        output, positions, cos_sin, weight, scale, name="test", **kwargs
    )
    assert isinstance(actual, torch.Tensor)
    # One BF16 rounding of the rotated input plus the BF16 output rounding.
    bound = reference.abs() * 2**-7 + 2e-3 * reference.abs().max()
    assert ((actual.double() - reference).abs() <= bound).all()
    again = inverse_rope_block128_small_m(
        output, positions, cos_sin, weight, scale, name="test", **kwargs
    )
    torch.testing.assert_close(again, actual, atol=0, rtol=0)
    # The quantized output is mxfp8_quantize of that BF16 output, scale rows past M zero.
    quantized, scales = inverse_rope_block128_small_m(
        output, positions, cos_sin, weight, scale, name="test_q", quantize_output=True, **kwargs
    )
    expected, expected_scales = torch.ops.trtllm.mxfp8_quantize(actual, True)
    assert torch.equal(quantized.view(torch.uint8), expected.view(torch.uint8))
    blocks = groups * rank // 32
    linear = torch.ops.trtllm.block_scale_interleave_reverse(scales.view(128, blocks))
    reference_scales = torch.ops.trtllm.block_scale_interleave_reverse(
        expected_scales.view(-1, blocks)
    )
    assert torch.equal(linear[:rows], reference_scales[:rows])
    assert not linear[rows:].any()


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "positions_dtype,rows,heads,depth", [(torch.int32, 6, 64, 512), (torch.int64, 1, 8, 512)]
)
@torch.inference_mode()
def test_small_m_rope_matches_cuda_rope(rows, heads, depth, positions_dtype):
    """The small-step query RoPE is bit-identical to mla_rope_inplace, graph capture included."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2.projection import gptj_rope_small_m

    gen = torch.Generator(device="cuda").manual_seed(rows * 31 + heads)
    q = (torch.randn(rows, heads, depth, device="cuda", generator=gen) * 4).to(torch.bfloat16)
    positions = torch.randint(0, 512, (rows,), device="cuda", generator=gen).to(positions_dtype)
    angle = torch.rand(512, 32, device="cuda", generator=gen) * 6.3
    cos_sin = torch.stack((angle.cos(), angle.sin()), dim=1).contiguous()
    expected = q.clone()
    torch.ops.trtllm.mla_rope_inplace(
        expected, positions.int(), cos_sin, heads, depth - 64, 64, False, False
    )
    actual = q.clone()
    gptj_rope_small_m(actual, positions, cos_sin)
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
    graph = torch.cuda.CUDAGraph()
    static = q.clone()
    with torch.cuda.graph(graph):
        gptj_rope_small_m(static, positions, cos_sin)
    static.copy_(q)
    graph.replay()
    assert torch.equal(static.view(torch.int16), expected.view(torch.int16))
    # The word rises to the rotated Q's amax bits and keeps a larger earlier value.
    halves = expected.view(torch.int16).to(torch.int32) & 0x7FFF
    bits = int(halves.max()) << 16
    for start, result in ((0, bits), (bits + (1 << 16), bits + (1 << 16))):
        word = torch.full((1,), start, device="cuda", dtype=torch.int32)
        raised = q.clone()
        gptj_rope_small_m(raised, positions, cos_sin, word)
        assert torch.equal(raised.view(torch.int16), expected.view(torch.int16))
        assert word.item() == result


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("pdl,rows,width", [(True, 6, 5120), (False, 130, 256), (True, 1024, 1280)])
@torch.inference_mode()
def test_mxfp8_quantize_rows_and_prefetch(monkeypatch, rows, width, pdl):
    """Row quantization is mxfp8_quantize byte for byte; L2 prefetches change no output."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import projection

    def _mock_pdl() -> bool:
        return pdl

    monkeypatch.setattr(projection, "_pdl", _mock_pdl)
    gen = torch.Generator(device="cuda").manual_seed(rows * 13 + width)
    x = torch.randn(rows, width, device="cuda", generator=gen) * 4
    x[0, :64] = 0.0
    x[-1, 32:64] *= 2.0**40
    x = x.to(torch.bfloat16)
    weight = (torch.randn(3000, 701, device="cuda", generator=gen) * 0.5).to(torch.float8_e4m3fn)
    scale = torch.randint(0, 255, (5, 99), device="cuda", dtype=torch.uint8, generator=gen)
    expected, expected_scales = torch.ops.trtllm.mxfp8_quantize(x, True)
    for prefetch in ((), (weight,), (weight, scale)):
        quantized, scales = projection.mxfp8_quantize_rows(x, prefetch=prefetch)
        assert torch.equal(quantized.view(torch.uint8), expected.view(torch.uint8))
        assert torch.equal(scales.view(torch.uint8), expected_scales.view(torch.uint8))
    gamma = (torch.rand(width, device="cuda", generator=gen) + 0.5).to(torch.bfloat16)
    reference = projection.rms_norm_mxfp8(x, gamma, 1e-6)
    prefetched = projection.rms_norm_mxfp8(x, gamma, 1e-6, prefetch=(scale, weight))
    for a, b in zip(reference, prefetched):
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
    # Without its BF16 output the kernel quantizes the same values.
    unstored = projection.rms_norm_mxfp8(x, gamma, 1e-6, normalized=False)
    assert unstored[0] is None
    for a, b in zip(reference[1:], unstored[1:]):
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
    with pytest.raises(ValueError):
        projection.mxfp8_quantize_rows(x, prefetch=(weight.t(),))
    graph = torch.cuda.CUDAGraph()
    static = x.clone()
    with torch.cuda.graph(graph):
        captured = projection.mxfp8_quantize_rows(static, prefetch=(weight, scale))
    static.copy_(-x)
    graph.replay()
    expected, expected_scales = torch.ops.trtllm.mxfp8_quantize(-x, True)
    assert torch.equal(captured[0].view(torch.uint8), expected.view(torch.uint8))
    assert torch.equal(captured[1].view(torch.uint8), expected_scales.view(torch.uint8))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_l2_touch_reads_without_writing():
    """The L2 touch only reads its ranges, under graph capture too, and rejects bad ranges."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2.projection import l2_touch

    gen = torch.Generator(device="cuda").manual_seed(5)
    weight = (torch.randn(1024, 4100, device="cuda", generator=gen) * 0.5).to(torch.float8_e4m3fn)
    scale = torch.randint(0, 255, (163840,), device="cuda", dtype=torch.uint8, generator=gen)
    copies = [weight.clone(), scale.clone()]
    sink = torch.zeros(64, dtype=torch.int32, device="cuda")
    l2_touch((weight, scale), sink)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        l2_touch((weight, scale, weight[:3]), sink)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(weight.view(torch.uint8), copies[0].view(torch.uint8))
    assert torch.equal(scale, copies[1])
    with pytest.raises(ValueError):
        l2_touch((weight.t(),), sink)
    with pytest.raises(ValueError):
        l2_touch((scale[:3],), sink)
    with pytest.raises(ValueError):
        l2_touch((weight, weight, weight, weight), sink)


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("rows,groups,heads", [(6, 1, 8), (16, 2, 8)])
@torch.inference_mode()
def test_small_m_warp_mma_o_a_matches_reference(rows, groups, heads):
    """The small-M kernel's grouped O-A (inverse RoPE on load, FP32 power-of-two block
    multipliers) against an FP64 reference, eager and replayed."""
    from tensorrt_llm._torch.modules.low_m_gemm import fp8_grouped_lowm, lowm_fp8_supported

    if not lowm_fp8_supported():
        pytest.skip("The small-M kernel runs on SM100/SM103")
    gen = torch.Generator(device="cuda").manual_seed(rows * 11 + groups)
    rank, depth = 1024, heads * 512
    weight = (torch.randn(groups, rank, depth, device="cuda", generator=gen) * 0.5).to(
        torch.float8_e4m3fn
    )
    exponent = torch.randint(
        -9, -4, (groups, rank // 128, depth // 128), generator=gen, device="cuda"
    )
    scale = torch.exp2(exponent.float())
    cos_sin = (torch.rand(512, 2, 32, device="cuda", generator=gen) * 2 - 1).contiguous()
    output = torch.randn(rows, groups * depth, device="cuda", dtype=torch.bfloat16, generator=gen)
    positions = torch.randint(0, 512, (rows,), device="cuda", dtype=torch.int32, generator=gen)

    def project():
        return fp8_grouped_lowm(
            output,
            weight.view(groups * rank, depth),
            scale.view(groups * rank // 128, depth // 128),
            rank,
            inverse_rope=(positions, cos_sin, 512),
        )

    def check(actual):
        reference = _inverse_rope_o_a_reference(output, positions, cos_sin, weight, scale)
        # One BF16 rounding of the rotated input plus the BF16 output rounding.
        bound = reference.abs() * 2**-7 + 2e-3 * reference.abs().max()
        assert ((actual.double() - reference).abs() <= bound).all()

    check(project())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = project()
    output.normal_(generator=gen)
    graph.replay()
    check(captured)


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("rows", [6, 12])
@torch.inference_mode()
def test_decode_graph_output_projection_matches_plain(rows):
    """Decode-graph O-A -> O-B (the small-M kernel's O-A, its BF16 latent into the small-M O-B)
    matches an FP32 O-A -> O-B, eager and replayed."""
    from tensorrt_llm._torch.modules.linear import flashinfer_mxfp8_decode_graph_capture

    torch.manual_seed(1019 + rows)
    model, weights = _native_model(
        grouped_block=128, hidden_size=5120, num_groups=1, attention_heads=8, q_lora_rank=1280
    )
    output = torch.randn(rows, model.num_heads_tp, 512, device="cuda", dtype=torch.bfloat16)
    positions = torch.randint(0, 32, (rows,), device="cuda", dtype=torch.int32)
    with flashinfer_mxfp8_decode_graph_capture():
        if not (model._lowm_o_a(rows) and model._lowm_projects(model.o_b_proj, rows)):
            pytest.skip("The small-M kernel runs on SM100/SM103")

    def plain():
        reference = _inverse_rope_o_a_reference(
            output.view(rows, -1),
            positions,
            model.inverse_rotary_emb.rotary_cos_sin,
            model.o_a_proj,
            model.o_a_proj_scale,
        )
        return F.linear(reference.float(), weights["wo_b.weight"].float() / 16)

    with flashinfer_mxfp8_decode_graph_capture():
        eager = model._project_output(output.clone(), positions)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = model._project_output(output, positions)
    expected = plain()
    torch.testing.assert_close(
        eager.float(), expected, rtol=0, atol=2e-2 * expected.abs().max().item()
    )
    output.normal_()
    graph.replay()
    expected = plain()
    torch.testing.assert_close(
        captured.float(), expected, rtol=0, atol=2e-2 * expected.abs().max().item()
    )


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "rows,columns,depth",
    # The second runs the N-major schedule of large inputs, at the O-B shape.
    [(1, 256, 128), (16384 + 130, 5120, 8192)],
)
@torch.inference_mode()
def test_dense_mxfp8_gemm_matches_native(rows, columns, depth):
    """The persistent CuTe DSL MXFP8 GEMM equals the native CUTLASS GEMM byte for byte."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2.projection import dense_mxfp8_gemm

    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("MXFP8 CuTe DSL GEMMs require SM100/SM103")
    gen = torch.Generator(device="cuda").manual_seed(rows + columns)
    x = (torch.randn(rows, depth, device="cuda", generator=gen) * 3).to(torch.bfloat16)
    activation, activation_scale = torch.ops.trtllm.mxfp8_quantize(x, True)
    weight = (torch.randn(columns, depth, device="cuda", generator=gen) * 0.5).to(
        torch.float8_e4m3fn
    )
    weight_scale = torch.ops.trtllm.block_scale_interleave(
        torch.randint(
            118, 124, (columns, depth // 32), device="cuda", dtype=torch.uint8, generator=gen
        )
    ).reshape(-1)
    alpha = torch.ones(1, device="cuda")
    actual = dense_mxfp8_gemm(activation, activation_scale.view(-1), weight, weight_scale, alpha)
    expected = torch.ops.trtllm.mxfp8_mxfp8_gemm(
        activation, activation_scale, weight, weight_scale, alpha, torch.bfloat16
    )
    torch.testing.assert_close(actual.view(torch.int16), expected.view(torch.int16), atol=0, rtol=0)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
    reason="SM107 wide-output cluster rule",
)
@pytest.mark.parametrize("rows", [128, 255, 264, 384, 1023])
@torch.inference_mode()
def test_dense_mxfp8_gemm_wide_pair_clusters_keep_the_bytes(rows, monkeypatch):
    """SM107 wide outputs on 2x1 clusters give the 2x2 form's bytes."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import projection
    from tensorrt_llm._torch.modules.mxfp8_swapab import cached_max_active_clusters

    columns, depth = 25600, 6144
    if rows <= 256:
        device = torch.cuda.current_device()
        tiles = columns // 256
        if not (
            tiles <= cached_max_active_clusters(device, 2)
            and (tiles + 1) // 2 > cached_max_active_clusters(device, 4)
        ):
            pytest.skip(
                "on this GPU 2x1 clusters do not take the one-tile WKV in fewer waves than 2x2"
            )
    assert projection._dense_schedule(torch.device("cuda"), columns, depth, rows)[1] == (2, 1)
    gen = torch.Generator(device="cuda").manual_seed(rows)
    x = (torch.randn(rows, depth, device="cuda", generator=gen) * 3).to(torch.bfloat16)
    activation, activation_scale = torch.ops.trtllm.mxfp8_quantize(x, True)
    weight = (torch.randn(columns, depth, device="cuda", generator=gen) * 0.5).to(
        torch.float8_e4m3fn
    )
    weight_scale = torch.ops.trtllm.block_scale_interleave(
        torch.randint(
            118, 124, (columns, depth // 32), device="cuda", dtype=torch.uint8, generator=gen
        )
    ).reshape(-1)
    alpha = torch.ones(1, device="cuda")
    pair = projection.dense_mxfp8_gemm(
        activation, activation_scale.view(-1), weight, weight_scale, alpha
    )
    monkeypatch.setattr(projection, "_DENSE_WIDE_PAIR_ROWS", (0, 0))
    assert projection._dense_schedule(torch.device("cuda"), columns, depth, rows)[1] == (2, 2)
    quad = projection.dense_mxfp8_gemm(
        activation, activation_scale.view(-1), weight, weight_scale, alpha
    )
    assert torch.equal(pair.view(torch.int16), quad.view(torch.int16))


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
    reason="SM107 grouped O-A row bands",
)
@pytest.mark.parametrize("rows", [200, 255, 300, 768, 1020, 1400])
@torch.inference_mode()
def test_grouped_output_mxfp8_sm107_bands(rows):
    """SM107's grouped O-A row bands: the 128x128 band writes the K32 default tile's bytes, the K64 bands differ in
    FP32 summation order only, an early-release launch writes its plain launch's bytes, and a band row replays."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import projection

    groups, rank, depth = projection._SM107_OA_SHAPE
    band = projection._sm107_grouped_output_tactic(rows, groups, rank, depth)
    assert band is not None
    assert band.use_sm107_mma == (not 257 <= rows <= 384)
    assert projection._sm107_grouped_output_tactic(rows, groups, rank // 2, depth) is None
    assert projection._sm107_grouped_output_tactic(500, groups, rank, depth) is None
    gen = torch.Generator(device="cuda").manual_seed(rows * 31)
    weight = (torch.randn(groups, rank, depth, device="cuda", generator=gen) * 0.5).to(
        torch.float8_e4m3fn
    )
    scale = torch.exp2(
        torch.randint(
            -9, -4, (groups, rank // 128, depth // 128), device="cuda", generator=gen
        ).float()
    )
    weight_scale = projection.mxfp8_weight_scale(scale)
    assert weight_scale is not None
    cos_sin = (torch.rand(256, 2, 32, device="cuda", generator=gen) * 2 - 1).contiguous()
    output = torch.randn(rows, groups * depth, device="cuda", dtype=torch.bfloat16, generator=gen)
    positions = torch.randint(0, 256, (rows,), device="cuda", dtype=torch.int32, generator=gen)
    alpha = torch.ones(1, device="cuda")
    quantized, scales = projection.inverse_rope_mxfp8(output, positions, cos_sin, groups)
    k32 = projection._GroupedOutputTactic((256, 128), (2, 1))

    def banded(quantize_output):
        return projection.grouped_output_mxfp8(
            output, positions, cos_sin, weight, weight_scale, alpha,
            quantize_output=quantize_output, prequantized=(quantized, scales), early_release=True,
        )  # fmt: skip

    def reference(quantize_output, tactic=k32):
        return projection._run_grouped_output_mxfp8(
            quantized, scales, weight, weight_scale, alpha,
            quantize_output=quantize_output, tactic=tactic,
        )  # fmt: skip

    got_bf16, ref_bf16 = banded(False), reference(False)
    (got_q, got_sf), (ref_q, ref_sf) = banded(True), reference(True)
    plain_bf16, (plain_q, plain_sf) = reference(False, band), reference(True, band)
    torch.cuda.synchronize()
    assert torch.equal(got_bf16, plain_bf16)
    assert torch.equal(got_q.view(torch.uint8), plain_q.view(torch.uint8))
    assert torch.equal(got_sf, plain_sf)
    if not band.use_sm107_mma:
        assert torch.equal(got_bf16, ref_bf16)
        assert torch.equal(got_q.view(torch.uint8), ref_q.view(torch.uint8))
        assert torch.equal(got_sf, ref_sf)
    else:
        # One BF16 ULP, with a floor for outputs that cancel to near zero (FP32 order error ~ 2^-18 RMS).
        ref32 = ref_bf16.float()
        bound = torch.finfo(torch.bfloat16).eps * ref32.abs() + 1e-4 * ref32.square().mean().sqrt()
        assert ((got_bf16.float() - ref32).abs() <= bound).all()
        assert (got_q.view(torch.uint8) != ref_q.view(torch.uint8)).float().mean() < 1e-3
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replayed = banded(True)
    assert replayed is not None
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(replayed[0].view(torch.uint8), got_q.view(torch.uint8))


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "rows,groups,heads,rank",
    [(1, 1, 1, 128), (1000, 8, 8, 1024)],
)
@torch.inference_mode()
def test_grouped_output_block128_mxfp8_matches_bmm_and_reference(rows, groups, heads, rank):
    """Block-128 O-A with an MXFP8 epilogue: bytes of the blockwise BMM's BF16 output quantized
    by ``mxfp8_quantize``, and within E4M3 rounding of an FP64 reference."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2.projection import (
        grouped_output_block128_mxfp8,
    )
    from tensorrt_llm._torch.attention.mla import _cute_dsl_fp8_bmm_out

    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("Blockwise CuTe DSL GEMMs require SM100/SM103")
    gen = torch.Generator(device="cuda").manual_seed(rows * 7 + rank)
    depth = heads * 512
    padded = (rows + 3) // 4 * 4
    data = (torch.randn(groups, rows, depth, device="cuda", generator=gen) * 100).to(
        torch.float8_e4m3fn
    )
    scale = torch.rand(groups, depth // 128, padded, device="cuda", generator=gen) * 0.01 + 1e-4
    weight = (torch.randn(groups, rank, depth, device="cuda", generator=gen) * 0.5).to(
        torch.float8_e4m3fn
    )
    weight_scale = torch.exp2(
        torch.randint(-10, -5, (groups, rank // 128, depth // 128), device="cuda", generator=gen)
    ).float()
    quantized, quantized_scale = grouped_output_block128_mxfp8(data, scale, weight, weight_scale)
    assert quantized.shape == (rows, groups * rank)
    # A 2x2 cluster also runs tiles past a group's columns when its tile count is odd; the tile
    # order is a schedule only.
    for variant in (
        dict(cluster=(2, 2)),
        dict(raster_along_m=True),
        *([dict(n256=True)] if rank % 256 == 0 else []),
    ):
        paired = grouped_output_block128_mxfp8(data, scale, weight, weight_scale, **variant)
        for actual, expected in zip(paired, (quantized, quantized_scale)):
            assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8)), variant

    latent = torch.empty(rows, groups, rank, device="cuda", dtype=torch.bfloat16)
    _cute_dsl_fp8_bmm_out(data, weight, scale, weight_scale, latent.transpose(0, 1))
    expected, expected_scale = torch.ops.trtllm.mxfp8_quantize(latent.view(rows, -1), True)
    torch.testing.assert_close(
        quantized.view(torch.uint8), expected.view(torch.uint8), atol=0, rtol=0
    )
    sf_rows = (rows + 127) // 128 * 128
    unswizzle = torch.ops.trtllm.block_scale_interleave_reverse
    torch.testing.assert_close(
        unswizzle(quantized_scale.view(sf_rows, -1)),
        unswizzle(expected_scale.view(sf_rows, -1)),
        atol=0,
        rtol=0,
    )

    activation = data.double() * scale[..., :rows].double().transpose(1, 2).repeat_interleave(
        128, 2
    )
    dequant = weight.double() * weight_scale.double().repeat_interleave(128, 1).repeat_interleave(
        128, 2
    )
    reference = torch.einsum("gmd,grd->mgr", activation, dequant).reshape(rows, -1)
    exponent = unswizzle(quantized_scale.view(sf_rows, -1))[:rows].double() - 127
    actual = quantized.double() * torch.exp2(exponent).repeat_interleave(32, 1)
    # BF16 rounding, then E4M3 rounding under a power-of-two block scale.
    bound = (
        reference.abs() * (2**-8 + 2**-4) + torch.exp2(exponent).repeat_interleave(32, 1) * 2**-9
    )
    assert ((actual - reference).abs() <= bound + 1e-5 * reference.abs().max()).all()


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("rows", [4100])
@torch.inference_mode()
def test_grouped_output_n256_matches_block128_at_prefill_rows(rows):
    """The 256x256-tile O-A kernel (the default from 4K rows)
    writes the 256x128 kernel's bytes, over many persistent waves and a partial last M tile."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2.projection import (
        grouped_output_block128_mxfp8,
    )

    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("Blockwise CuTe DSL GEMMs require SM100/SM103")
    gen = torch.Generator(device="cuda").manual_seed(rows)
    groups, rank, depth = 8, 1024, 4096
    data = (torch.randn(groups, rows, depth, device="cuda", generator=gen) * 4).to(
        torch.float8_e4m3fn
    )
    scale = torch.rand(groups, depth // 128, (rows + 3) // 4 * 4, device="cuda", generator=gen)
    weight = (torch.randn(groups, rank, depth, device="cuda", generator=gen) * 0.5).to(
        torch.float8_e4m3fn
    )
    weight_scale = torch.exp2(
        torch.randint(-8, -4, (groups, rank // 128, depth // 128), device="cuda", generator=gen)
    ).float()
    expected = grouped_output_block128_mxfp8(data, scale * 0.01, weight, weight_scale, n256=False)
    actual = grouped_output_block128_mxfp8(data, scale * 0.01, weight, weight_scale, n256=True)
    for got, want in zip(actual, expected):
        assert torch.equal(got.view(torch.uint8), want.view(torch.uint8))


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "rows,groups,heads,rank",
    [(1, 1, 8, 1024), (130, 8, 8, 1024)],
)
@torch.inference_mode()
def test_grouped_output_mxfp8_matches_reference(rows, groups, heads, rank):
    """Inverse-RoPE MXFP8 quantization and the grouped MXFP8 O-A GEMM against FP64."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2.projection import (
        grouped_output_mxfp8,
        inverse_rope_mxfp8,
        mxfp8_weight_scale,
    )

    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("MXFP8 CuTe DSL GEMMs require SM100/SM103")
    gen = torch.Generator(device="cuda").manual_seed(rows * 31 + groups)
    depth = heads * 512
    weight = (torch.randn(groups, rank, depth, device="cuda", generator=gen) * 0.5).to(
        torch.float8_e4m3fn
    )
    exponents = torch.randint(
        -9, -4, (groups, rank // 128, depth // 128), device="cuda", generator=gen
    )
    scale = torch.exp2(exponents.float())
    assert mxfp8_weight_scale(scale * 1.5) is None
    weight_scale = mxfp8_weight_scale(scale)
    cos_sin = (torch.rand(512, 2, 32, device="cuda", generator=gen) * 2 - 1).contiguous()
    output = torch.randn(rows, groups * depth, device="cuda", dtype=torch.bfloat16, generator=gen)
    positions = torch.randint(0, 512, (rows,), device="cuda", dtype=torch.int32, generator=gen)
    reference = _inverse_rope_o_a_reference(output, positions, cos_sin, weight, scale)

    # Each 1x32 block of the rotated output is E4M3 under its power-of-two scale.
    quantized, scales = inverse_rope_mxfp8(output, positions, cos_sin, groups)
    sf_rows = (rows + 127) // 128 * 128
    exponent = torch.stack(
        [
            torch.ops.trtllm.block_scale_interleave_reverse(group.view(sf_rows, depth // 32))[:rows]
            for group in scales.view(groups, -1)
        ]
    )
    block_scale = torch.exp2(exponent.double() - 127).repeat_interleave(32, 2)
    dequantized = quantized.double() * block_scale  # [groups, rows, depth]
    rotated = _inverse_rope_reference(output, positions, cos_sin).view(rows, groups, depth)
    rotated = rotated.transpose(0, 1)
    bound = rotated.abs() * (2**-4 + 2**-8) + block_scale * 2**-10
    assert ((dequantized - rotated).abs() <= bound).all()

    alpha = torch.ones(1, device="cuda")
    actual = grouped_output_mxfp8(output, positions, cos_sin, weight, weight_scale, alpha)
    assert isinstance(actual, torch.Tensor)
    emulated = torch.einsum(
        "gmd,grd->mgr",
        dequantized,
        weight.double() * scale.double().repeat_interleave(128, 1).repeat_interleave(128, 2),
    ).reshape(rows, -1)
    # FP32 accumulation of the quantized operands, rounded to BF16.
    tight = emulated.abs() * 2**-7 + 1e-3 * emulated.abs().max()
    assert ((actual.double() - emulated).abs() <= tight).all()
    assert (actual.double() - reference).abs().max() <= 0.06 * reference.abs().max()

    # The MXFP8 epilogue matches quantizing the BF16 projection afterwards.
    latent, latent_scale = grouped_output_mxfp8(
        output, positions, cos_sin, weight, weight_scale, alpha, quantize_output=True
    )
    expected, expected_scale = torch.ops.trtllm.mxfp8_quantize(actual, True)
    torch.testing.assert_close(latent.view(torch.uint8), expected.view(torch.uint8), atol=0, rtol=0)
    unswizzle = torch.ops.trtllm.block_scale_interleave_reverse
    torch.testing.assert_close(
        unswizzle(latent_scale.view(sf_rows, -1))[:rows],
        unswizzle(expected_scale.view(sf_rows, -1))[:rows],
        atol=0,
        rtol=0,
    )


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("quantize_output", [False, True])
@torch.inference_mode()
def test_grouped_output_mxfp8_tile_orders_match(quantize_output):
    """The grouped MXFP8 O-A writes the same bits in M-major and N-major tile order."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import projection

    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("MXFP8 CuTe DSL GEMMs require SM100/SM103")
    # A context tile past the N-major threshold, with a partial last M tile.
    rows, groups, rank, depth = projection._MXFP8_N_MAJOR_MIN_ROWS + 130, 8, 1024, 4096
    gen = torch.Generator(device="cuda").manual_seed(7)
    weight = (torch.randn(groups, rank, depth, device="cuda", generator=gen) * 0.5).to(
        torch.float8_e4m3fn
    )
    exponents = torch.randint(
        -9, -4, (groups, rank // 128, depth // 128), device="cuda", generator=gen
    )
    weight_scale = projection.mxfp8_weight_scale(torch.exp2(exponents.float()))
    cos_sin = (torch.rand(512, 2, 32, device="cuda", generator=gen) * 2 - 1).contiguous()
    output = torch.randn(rows, groups * depth, device="cuda", dtype=torch.bfloat16, generator=gen)
    positions = torch.randint(0, 512, (rows,), device="cuda", dtype=torch.int32, generator=gen)
    alpha = torch.ones(1, device="cuda")

    def project(raster_along_m):
        result = projection.grouped_output_mxfp8(
            output,
            positions,
            cos_sin,
            weight,
            weight_scale,
            alpha,
            quantize_output=quantize_output,
            raster_along_m=raster_along_m,
        )
        return result if quantize_output else (result,)

    default = project(None)
    for order in (True, False):
        for got, want in zip(project(order), default):
            assert torch.equal(got.view(torch.uint8), want.view(torch.uint8)), order


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("module_cache", [pytest.param((2, "fp8"), id="fp8")], indirect=True)
@torch.inference_mode()
def test_prims_ts_decode_unit_scale_query_matches_bf16(monkeypatch, module_cache):
    """PrimTS decode reading the projection's RoPE'd unit-scale E4M3 Q matches its own quantization.

    The Q-B GEMM writes E4M3 Q straight away; PrimTS then neither applies the query RoPE nor
    quantizes Q itself, and the attention output is bit-identical, eagerly and in a graph.
    """
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import (
        _prims_ts_quantization,
        query_projection,
    )
    from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import CSA2TrtllmMetadata
    from tensorrt_llm._torch.metadata import KVCacheParams
    from tensorrt_llm._torch.modules.linear import (
        flashinfer_mxfp8_autotune,
        flashinfer_mxfp8_decode_graph_capture,
    )

    torch.manual_seed(948)
    manager, request = module_cache
    model, _ = _native_model(
        layout=manager.layout,
        kv_cache_dtype="fp8",
        sparse_options={"compute_backend": "prims_ts"},
    )
    assert model.backend.compute_backend == "prims_ts" and model._compute_helper is not None
    model._fp8_q_min_tokens = 1
    # The BF16 comparison Q comes from the same MXFP8 GEMM, not the small-M kernel.
    monkeypatch.setattr(model, "_lowm_projects", lambda linear, rows: False)
    # Keep this one-row step on PrimTS, as an eight-head Full layer's step is by default.
    serves_direct = model.backend.direct_decode_serves
    monkeypatch.setattr(model.backend, "direct_decode_serves", lambda *args: False)
    for linear in (model.wq_a, model.wq_b, model.wkv):
        linear.quant_method.tune_mxfp8_backends = True
    calls = []
    for owner, name in (
        (query_projection, "fp8_query_gemm"),
        (_prims_ts_quantization.UnitScaleQuery, "run"),
    ):

        def spy(*args, _original=getattr(owner, name), _name=name, **kwargs):
            calls.append(_name)
            return _original(*args, **kwargs)

        monkeypatch.setattr(owner, name, spy)
    metadata = CSA2TrtllmMetadata(max_num_requests=1, max_num_tokens=8, kv_cache_manager=manager)
    metadata.request_ids = [request.py_request_id]
    metadata.num_contexts = 1
    metadata.prompt_lens = [4]
    metadata.seq_lens = torch.tensor([1], dtype=torch.int32, device="cpu")
    hidden = torch.randn(1, 128, device="cuda", dtype=torch.bfloat16)
    metadata.kv_cache_params = KVCacheParams(use_cache=True, num_cached_tokens_per_seq=[0])
    metadata.prepare()
    model(hidden, metadata.csa2_positions, metadata)
    metadata.kv_cache_params = KVCacheParams(use_cache=True, num_cached_tokens_per_seq=[1])
    metadata.num_contexts = 0
    metadata.is_cuda_graph = True
    metadata.prepare()
    positions = metadata.csa2_positions

    def run(fp8_query):
        model._fp8_q_projection = fp8_query
        metadata.reset_routing()
        return model(hidden, positions, metadata)

    with flashinfer_mxfp8_decode_graph_capture():
        with flashinfer_mxfp8_autotune():
            run(False)
        for _ in range(2):
            hidden.normal_()
            calls.clear()
            expected = run(False)
            assert calls == ["run"]
            calls.clear()
            actual = run(True)
            assert calls == ["fp8_query_gemm"]
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = run(True)
        for sign in (-1.0, 1.0):
            hidden.mul_(sign)
            graph.replay()
            actual = captured.clone()
            expected = run(False)
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        # Admitted to the direct decode, the same step attends with the BF16 query and no PrimTS
        # query quantization, whichever Q projection is asked for; it agrees to the E4M3
        # rounding of Q.
        monkeypatch.setattr(model.backend, "direct_decode_serves", serves_direct)
        for fp8_query in (False, True):
            calls.clear()
            direct = run(fp8_query)
            assert calls == []
            error = (direct.float() - expected.float()).abs().mean() / expected.float().abs().mean()
            assert error < 0.05
    torch.cuda.synchronize()


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_inverse_rope_mxfp8_rows_past_int32_offsets():
    """Rows whose element offsets pass 2**31 at 64 heads per rank quantize as they do alone."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2.projection import inverse_rope_mxfp8

    groups, depth, rows = 8, 4096, 65537
    gen = torch.Generator(device="cuda").manual_seed(rows)
    output = torch.zeros(rows, groups * depth, device="cuda", dtype=torch.bfloat16)
    output[-2:] = torch.randn(2, groups * depth, device="cuda", generator=gen).bfloat16()
    positions = torch.randint(0, 512, (rows,), device="cuda", dtype=torch.int32, generator=gen)
    cos_sin = (torch.rand(512, 2, 32, device="cuda", generator=gen) * 2 - 1).contiguous()
    quantized, scales = inverse_rope_mxfp8(output, positions, cos_sin, groups)
    tail, tail_scales = inverse_rope_mxfp8(output[-2:], positions[-2:], cos_sin, groups)
    assert torch.equal(quantized[:, -2:].view(torch.uint8), tail.view(torch.uint8))
    unswizzle = torch.ops.trtllm.block_scale_interleave_reverse
    sf_rows = (rows + 127) // 128 * 128
    for group in range(groups):
        full = unswizzle(scales.view(groups, sf_rows, depth // 32)[group])[rows - 2 : rows]
        alone = unswizzle(tail_scales.view(groups, 128, depth // 32)[group])[:2]
        assert torch.equal(full, alone)


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("kv_cache_dtype", ["fp8", "fp8_ds_mla"])
@torch.inference_mode()
def test_sm103_fused_qnorm_swa_scatter_dispatches_by_pool_encoding(
    monkeypatch: pytest.MonkeyPatch, kv_cache_dtype: str
) -> None:
    """SM103 fused Q-Norm+MXFP8+SWA scatter requires 528-byte ``swa`` rows and returns ``None``
    for 512-byte ``swa_fp8`` pools without invoking the 528-byte C++ op."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import projection
    from tensorrt_llm._torch.attention.backends.sparse.csa2.formats import resolve_swa_cache_format

    swa_format = resolve_swa_cache_format(kv_cache_dtype)
    expected_width = 512 if swa_format == "swa_fp8" else 528
    rows = 128
    combined = torch.randn(rows, 1792, device="cuda", dtype=torch.bfloat16)
    q_norm_w = torch.ones(1280, device="cuda", dtype=torch.bfloat16)
    kv_norm_w = torch.ones(512, device="cuda", dtype=torch.bfloat16)
    positions = torch.arange(rows, device="cuda", dtype=torch.int32)
    cos_sin = torch.zeros(rows, 64, device="cuda", dtype=torch.float32)
    cos_sin[:, :32] = 1.0
    pool_direct = torch.zeros(rows, expected_width, device="cuda", dtype=torch.uint8)
    slots_direct = torch.arange(rows, device="cuda", dtype=torch.int64)
    cpp_calls = []

    def fake_cpp(*args):
        cpp_calls.append(args[7].shape[1])

    with monkeypatch.context() as mp:
        mp.setattr(projection, "_sm103_norm_quant_supported", lambda device: True)
        mp.setattr(
            torch.ops.trtllm, "mhc_fused_qnorm_mxfp8_swa_scatter_sm103", fake_cpp, raising=False
        )
        res = projection.fused_qnorm_mxfp8_swa_scatter(
            combined,
            q_norm_w,
            1e-6,
            kv_norm_w,
            1e-6,
            positions,
            cos_sin,
            pool_direct,
            slots_direct,
        )
    if swa_format == "swa_fp8":
        assert res is None
        assert cpp_calls == []
    else:
        assert res is not None
        assert cpp_calls == [528]


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("rows", [24, 130])
@torch.inference_mode()
def test_grouped_output_mxfp8_fast_epilogue_and_autotuner_bitwise(monkeypatch, rows):
    """AutoTuner-selected grouped O-A MXFP8 tactics with wide_fp8_epi + reclaim_sc match
    bf16->mxfp8_quantize bit for bit and replay in CUDA graphs."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2.projection import (
        GroupedOutputMXFP8Runner,
        grouped_output_mxfp8,
        inverse_rope_mxfp8,
        mxfp8_weight_scale,
    )
    from tensorrt_llm._torch.autotuner import AutoTuner

    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("MXFP8 CuTe DSL GEMMs require SM100/SM103")
    gen = torch.Generator(device="cuda").manual_seed(rows * 17)
    groups, heads, rank = 2, 4, 256
    depth = heads * 512
    weight = (torch.randn(groups, rank, depth, device="cuda", generator=gen) * 0.5).to(
        torch.float8_e4m3fn
    )
    scale = torch.exp2(
        torch.randint(
            -9, -4, (groups, rank // 128, depth // 128), device="cuda", generator=gen
        ).float()
    )
    weight_scale = mxfp8_weight_scale(scale)
    assert weight_scale is not None
    cos_sin = (torch.rand(256, 2, 32, device="cuda", generator=gen) * 2 - 1).contiguous()
    output = torch.randn(rows, groups * depth, device="cuda", dtype=torch.bfloat16, generator=gen)
    positions = torch.randint(0, 256, (rows,), device="cuda", dtype=torch.int32, generator=gen)
    alpha = torch.ones(1, device="cuda")

    bf16_ref = grouped_output_mxfp8(output, positions, cos_sin, weight, weight_scale, alpha)
    expected, expected_scale = torch.ops.trtllm.mxfp8_quantize(bf16_ref, True)
    sf_rows = (rows + 127) // 128 * 128
    unswizzle = torch.ops.trtllm.block_scale_interleave_reverse

    quantized, scales = inverse_rope_mxfp8(output, positions, cos_sin, groups)
    bf16_runner = GroupedOutputMXFP8Runner(quantize_output=False)
    runner = GroupedOutputMXFP8Runner(quantize_output=True)
    runner_inputs = [quantized, scales, weight, weight_scale, alpha]
    bf16_tactics = bf16_runner.get_valid_tactics(runner_inputs, None)
    assert bf16_tactics
    for tactic in bf16_tactics:
        bf16_out = bf16_runner(runner_inputs, tactic=tactic)
        assert torch.equal(bf16_out, bf16_ref), tactic
    tactics = runner.get_valid_tactics(runner_inputs, None)
    assert tactics
    for tactic in tactics:
        latent, latent_scale = runner(runner_inputs, tactic=tactic)
        assert torch.equal(latent.view(torch.uint8), expected.view(torch.uint8)), tactic
        assert torch.equal(
            unswizzle(latent_scale.view(sf_rows, -1))[:rows],
            unswizzle(expected_scale.view(sf_rows, -1))[:rows],
        ), tactic

    # Full AutoTuner selection + CUDA graph replay (assert capture reuses the tuned tactic).
    tuner = AutoTuner()
    monkeypatch.setattr(AutoTuner, "_instance", tuner)
    tuned_q, tuned_sf = grouped_output_mxfp8(
        output,
        positions,
        cos_sin,
        weight,
        weight_scale,
        alpha,
        quantize_output=True,
        prequantized=(quantized, scales),
        tune=True,
    )
    assert torch.equal(tuned_q.view(torch.uint8), expected.view(torch.uint8))
    from tensorrt_llm._torch.attention.backends.sparse.csa2.projection import (
        CSA2_GROUPED_OUTPUT_AUTOTUNED_OP,
        dense_mxfp8_gemm,
    )

    hit, _, tuned_tactic, _ = tuner.profiling_cache.search_cache(
        CSA2_GROUPED_OUTPUT_AUTOTUNED_OP,
        [runner],
        tuple(t.shape for t in runner_inputs),
        runner.tuning_config,
        apply_map_to_tuning_buckets=False,
    )
    assert hit and tuned_tactic != -1
    captured_tactics: list[int] = []
    orig_forward = GroupedOutputMXFP8Runner.forward

    def record_forward(self, inputs, *, tactic=-1):
        captured_tactics.append(tactic)
        return orig_forward(self, inputs, tactic=tactic)

    monkeypatch.setattr(GroupedOutputMXFP8Runner, "forward", record_forward)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        cap_q, cap_sf = grouped_output_mxfp8(
            output,
            positions,
            cos_sin,
            weight,
            weight_scale,
            alpha,
            quantize_output=True,
            prequantized=(quantized, scales),
            tune=False,
        )
    assert captured_tactics == [tuned_tactic]
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(cap_q.view(torch.uint8), expected.view(torch.uint8))
    assert torch.equal(
        unswizzle(cap_sf.view(sf_rows, -1))[:rows],
        unswizzle(expected_scale.view(sf_rows, -1))[:rows],
    )

    # Production call without prequantized must derive matching lookup shapes and hit tuned_tactic.
    captured_tactics.clear()
    prod_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(prod_graph):
        prod_q, prod_sf = grouped_output_mxfp8(
            output,
            positions,
            cos_sin,
            weight,
            weight_scale,
            alpha,
            quantize_output=True,
            tune=False,
        )
    assert captured_tactics == [tuned_tactic]
    prod_graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(prod_q.view(torch.uint8), expected.view(torch.uint8))
    assert torch.equal(
        unswizzle(prod_sf.view(sf_rows, -1))[:rows],
        unswizzle(expected_scale.view(sf_rows, -1))[:rows],
    )

    # Capture-time cache miss must skip inverse_rope_mxfp8 completely instead of recording a
    # discarded inverse-RoPE kernel into the CUDA graph.
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import projection as proj_mod

    empty_cache: dict = {}
    monkeypatch.setattr(proj_mod, "_COMPILED", empty_cache)
    monkeypatch.setattr(GroupedOutputMXFP8Runner, "kernel_cache", empty_cache)
    monkeypatch.setattr(
        proj_mod,
        "inverse_rope_mxfp8",
        lambda *args, **kwargs: pytest.fail(
            "inverse_rope_mxfp8 must not run on capture cache miss"
        ),
    )
    miss_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(miss_graph):
        missed = grouped_output_mxfp8(
            output,
            positions,
            cos_sin,
            weight,
            weight_scale,
            alpha,
            quantize_output=True,
            tune=False,
        )
    assert missed is None

    # Skip-warmup capture fallback: if M=24 compiled a non-default tactic (tid=1) and M=48 enters
    # graph capture with a profiling cache miss (tactic=-1), capture reuses compiled tid=1 cleanly.
    if rows == 24:
        skip_cache: dict = {}
        monkeypatch.setattr(proj_mod, "_COMPILED", skip_cache)
        monkeypatch.setattr(GroupedOutputMXFP8Runner, "kernel_cache", skip_cache)
        monkeypatch.setattr(proj_mod, "inverse_rope_mxfp8", inverse_rope_mxfp8)
        monkeypatch.setattr(AutoTuner, "_instance", AutoTuner())
        runner(runner_inputs, tactic=1)
        out48 = torch.randn(48, groups * depth, device="cuda", dtype=torch.bfloat16, generator=gen)
        pos48 = torch.randint(0, 256, (48,), device="cuda", dtype=torch.int32, generator=gen)
        g48 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g48):
            res48 = grouped_output_mxfp8(
                out48, pos48, cos_sin, weight, weight_scale, alpha, quantize_output=True, tune=False
            )
        assert res48 is not None
        g48.replay()
        torch.cuda.synchronize()
        ref48_bf16 = grouped_output_mxfp8(
            out48, pos48, cos_sin, weight, weight_scale, alpha, quantize_output=False, tune=False
        )
        ref48_q, _ = torch.ops.trtllm.mxfp8_quantize(ref48_bf16, True)
        assert torch.equal(res48[0].view(torch.uint8), ref48_q.view(torch.uint8))

    # Exercise quantized 2x2 cluster + mode-2 PDL tactic (idx=12) at rank=512.
    if rows == 130:
        rank512 = 512
        w512 = (torch.randn(groups, rank512, depth, device="cuda", generator=gen) * 0.5).to(
            torch.float8_e4m3fn
        )
        ws512 = mxfp8_weight_scale(
            torch.exp2(
                torch.randint(
                    -9, -4, (groups, rank512 // 128, depth // 128), device="cuda", generator=gen
                ).float()
            )
        )
        assert ws512 is not None
        monkeypatch.setattr(proj_mod, "inverse_rope_mxfp8", inverse_rope_mxfp8)
        bf16_512 = grouped_output_mxfp8(
            output, positions, cos_sin, w512, ws512, alpha, quantize_output=False, tune=False
        )
        exp512_q, exp512_sf = torch.ops.trtllm.mxfp8_quantize(bf16_512, True)
        inp512 = [quantized, scales, w512, ws512, alpha]
        tactics512 = runner.get_valid_tactics(inp512, None)
        assert 12 in tactics512
        q512, sf512 = runner(inp512, tactic=12)
        assert torch.equal(q512.view(torch.uint8), exp512_q.view(torch.uint8))
        assert torch.equal(
            unswizzle(sf512.view(sf_rows, -1))[:rows],
            unswizzle(exp512_sf.view(sf_rows, -1))[:rows],
        )

    # dense_mxfp8_gemm preserves the 256-column alignment requirement of its (256, 256) tile.
    w_bad = weight[0, :128].contiguous()
    ws_bad = weight_scale.reshape(groups, -1)[0, : 128 * depth // 32].contiguous()
    with pytest.raises(ValueError, match="unsupported input"):
        dense_mxfp8_gemm(
            quantized[0].contiguous(),
            scales.reshape(groups, -1)[0].contiguous(),
            w_bad,
            ws_bad,
            alpha,
        )


@skip_pre_blackwell
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_csa2_mxfp8_splitk_opt_in_controls_all_projections():
    """Split-K stays off by default on wq_a/wkv/o_b_proj and opts all three in only when
    CSA2Params.enable_mxfp8_splitk=True with MXFP8 quantization on SM100/SM103."""
    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("SM100/SM103 only")

    default_model, _ = _native_model(projection_quantization="mxfp8")
    for proj in (default_model.wq_a, default_model.wkv, default_model.o_b_proj):
        assert "cutedsl_splitk" not in proj.mxfp8_allowed_backends

    optin_model, _ = _native_model(
        projection_quantization="mxfp8", sparse_options={"enable_mxfp8_splitk": True}
    )
    for proj in (optin_model.wq_a, optin_model.wkv, optin_model.o_b_proj):
        assert "cutedsl_splitk" in proj.mxfp8_allowed_backends
    assert optin_model.wq_a.mxfp8_allowed_backends == optin_model.wkv.mxfp8_allowed_backends

    bf16_model, _ = _native_model(
        projection_quantization="bf16", sparse_options={"enable_mxfp8_splitk": True}
    )
    for proj in (bf16_model.wq_a, bf16_model.wkv, bf16_model.o_b_proj):
        assert "cutedsl_splitk" not in proj.mxfp8_allowed_backends


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or not getattr(torch.ops.trtllm, "csa2_aux_sm103_supported", lambda: False)(),
    reason="SM103 CSA2 auxiliary kernels required",
)
@torch.inference_mode()
def test_sm103_ratio1_replay_uses_gather_rmsnorm(monkeypatch):
    """Ratio-1 CSA2 owner in bounded replay engages gather_rmsnorm_bf16_d512_sm103."""
    from types import SimpleNamespace

    monkeypatch.delenv("TRTLLM_CSA2_DISABLE_SM103_INDEXER", raising=False)
    torch.manual_seed(1032)
    attn = _native_model(projection_quantization="bf16", max_positions=256)[0].eval()
    # Non-uniform norm weight so substituting the wrong 512-wide weight fails.
    attn.compressor.norm.weight.copy_(
        torch.linspace(0.5, 1.8, 512, device="cuda", dtype=torch.bfloat16)
    )
    hidden, cap, calls = torch.randn(128, 128, device="cuda", dtype=torch.bfloat16), {}, []
    mgr = SimpleNamespace(write_global=lambda o, s, mkv, ik, *_: cap.update(mkv=mkv, ik=ik))

    def mk(m, n):
        ix, p = (
            torch.arange(m - n, m, device="cuda"),
            torch.arange(n, device="cuda", dtype=torch.int32),
        )
        return SimpleNamespace(
            csa2_replay_mode="encoder",
            csa2_global_source_indices={0: ix},
            csa2_precomputed_kv_layers=set(),
            csa2_main_write_slots={0: p.long()},
            csa2_positions=torch.arange(m, device="cuda", dtype=torch.int32),
            get_compression_batch=lambda _: None,
            get_compressed_positions=lambda _: p,
            global_source_gather_indices=lambda o, h, g=None: ix if g is None else None,
            select_global_source=lambda o, h, g=None: h.index_select(0, ix),
            kv_cache_manager=mgr,
        )

    op = "csa2_gather_rmsnorm_bf16_d512_sm103"
    orig = getattr(torch.ops.trtllm, op)
    monkeypatch.setattr(torch.ops.trtllm, op, lambda *a: (calls.append(1), orig(*a))[1])
    attn.prepare_global_cache(hidden, mk(128, 112))
    assert len(calls) == 1
    sm_mkv, sm_ik = cap["mkv"].clone(), cap["ik"].clone()
    with monkeypatch.context() as mp:
        mp.setattr(torch.ops.trtllm, "csa2_aux_sm103_supported", lambda: False)
        attn.prepare_global_cache(hidden, mk(128, 112))
    assert len(calls) == 1
    for a, b, thr, atol, rtol in (
        (sm_mkv, cap["mkv"], 0.99999, 5e-2, 2e-2),
        (sm_ik, cap["ik"], 0.9999, 5e-2, 2e-2),
    ):
        torch.testing.assert_close(a, b, atol=atol, rtol=rtol)
        cos = torch.nn.functional.cosine_similarity(a.float().flatten(), b.float().flatten(), 0)
        assert cos > thr
    # <=64 selected rows preserve decode-sized fused _compress_project.
    fused_calls = []
    orig_fused = attn.compressor._compress_project
    monkeypatch.setattr(
        attn.compressor, "_compress_project", lambda *a: (fused_calls.append(1), orig_fused(*a))[1]
    )
    attn.prepare_global_cache(hidden[:80], mk(80, 56))
    assert len(calls) == 1 and len(fused_calls) == 1
    # Exact 65% threshold without floor rounding: 65/101 (64.36%) falls back, 65/100 (65.0%) runs.
    attn.prepare_global_cache(hidden[:101], mk(101, 65))
    assert len(calls) == 1
    attn.prepare_global_cache(hidden[:100], mk(100, 65))
    assert len(calls) == 2
    # >64 rows but below 65% fraction (80/128 = 62.5%) stays on fallback and matches compressor.
    attn.prepare_global_cache(hidden, mk(128, 80))
    assert len(calls) == 2
    ref_mkv, ref_ik = attn.compressor.project(hidden[-80:], None, attn.index_wk)
    torch.testing.assert_close(cap["mkv"], ref_mkv, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(cap["ik"], ref_ik, atol=2e-2, rtol=2e-2)
    # Full forward() path (overlap off and on) forwards global_source_indices and publishes 112 rows.
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import module as csa2_mod

    pub = {}

    def _cap_backend(q, _k, _v, _md, *, forward_args=None, **_kw):
        st = forward_args.sparse_backend_args.state
        pub["mkv"], pub["ik"] = st.main_kv.clone(), st.index_k.clone()
        forward_args.output.zero_()
        return forward_args.output

    m_fwd = mk(128, 112)
    m_fwd.num_ctx_tokens = 128
    m_fwd.csa2_swa_write_slots = {0: torch.arange(128, device="cuda")}
    m_fwd.csa2_swa_indices = {0: torch.arange(128, device="cuda")[:, None]}
    m_fwd.csa2_visible_lengths = {0: torch.arange(1, 129, device="cuda")}
    m_fwd.csa2_indices = {}
    m_fwd.enter_layer = lambda _l: None
    m_fwd.resolve_swa_slots = lambda: None
    m_fwd.get_query_tile_metadata = lambda q, _ew, query_start, **_kw: SimpleNamespace(
        num_contexts=1, num_tokens=q.shape[0]
    )
    monkeypatch.setattr(attn.backend, "forward", _cap_backend)
    monkeypatch.setattr(attn, "_project_output", lambda out, *_a, **_kw: out.flatten(1)[:, :128])
    for overlap_on in (False, True):
        monkeypatch.setattr(csa2_mod, "do_multi_stream", lambda flag=overlap_on: flag)
        if overlap_on and attn.aux_stream is None:
            monkeypatch.setattr(attn, "aux_stream", torch.cuda.Stream())
            monkeypatch.setattr(attn, "_prepare_start", torch.cuda.Event())
            monkeypatch.setattr(attn, "_prepare_done", torch.cuda.Event())
        pub.clear()
        before = len(calls)
        attn.forward(hidden, m_fwd.csa2_positions, m_fwd)
        assert len(calls) == before + 1
        assert pub["mkv"].shape == (112, 512) and pub["ik"].shape[0] == 112
        torch.testing.assert_close(pub["mkv"], sm_mkv, atol=5e-2, rtol=2e-2)
        torch.testing.assert_close(pub["ik"], sm_ik, atol=5e-2, rtol=2e-2)
    # Auxiliary-stream + CUDA Graph replay of indexed _prepare_auxiliary matches serial output.
    m_aux = mk(128, 112)
    gs, gi = attn._select_global_inputs(hidden, m_aux)
    assert gs is None and gi is not None
    _, s_mkv, s_ik = attn._prepare_auxiliary(
        hidden, gs, None, m_aux.get_compressed_positions(0), global_source_indices=gi
    )
    aux_s = torch.cuda.Stream()
    aux_s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(aux_s):
        hidden.record_stream(aux_s)
        gi.record_stream(aux_s)
        _, a_mkv, a_ik = attn._prepare_auxiliary(
            hidden, gs, None, m_aux.get_compressed_positions(0), global_source_indices=gi
        )
    torch.cuda.current_stream().wait_stream(aux_s)
    assert torch.equal(a_mkv, s_mkv) and torch.equal(a_ik, s_ik)
    cg, h_buf = torch.cuda.CUDAGraph(), hidden.clone()
    with torch.cuda.graph(cg):
        _, g_mkv, g_ik = attn._prepare_auxiliary(
            h_buf, gs, None, m_aux.get_compressed_positions(0), global_source_indices=gi
        )
    h_buf.mul_(-1.5).add_(0.25)
    cg.replay()
    _, exp_mkv, exp_ik = attn._prepare_auxiliary(
        h_buf, gs, None, m_aux.get_compressed_positions(0), global_source_indices=gi
    )
    assert torch.equal(g_mkv, exp_mkv) and torch.equal(g_ik, exp_ik)
