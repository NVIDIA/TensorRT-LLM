# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused CSA2 sparse decode: kernel contract, CUDA graph replay and module generation routing."""

import math

import pytest
import torch

import tensorrt_llm  # noqa: F401  (loads the torch.ops.trtllm library)
from tensorrt_llm._torch.attention.backends.sparse.csa2 import backend as csa2_backend
from tensorrt_llm._torch.attention.backends.sparse.csa2 import gen_fmha, sm103_support
from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import CSA2TrtllmMetadata
from tensorrt_llm._torch.attention.backends.sparse.csa2.params import CSA2Layout, CSA2Mode
from tensorrt_llm._torch.attention.backends.sparse.csa2.quantization import pack_rows, unpack_rows

HEADS = 64
DIM = 512
WINDOW = 128
TOPK = 512
SCALE = DIM**-0.5
# DSpark verification: every generation request carries one target row and five draft rows.
DSPARK_ROWS = 6
DSPARK_MAX_SEQ = 2048


def _fused_available() -> bool:
    return torch.cuda.is_available() and csa2_backend._fused_decode_supported(
        torch.cuda.current_device()
    )


pytestmark = pytest.mark.skipif(
    not _fused_available(), reason="Fused CSA2 decode requires an SM100-family GPU"
)


def _random_rows(count: int, generator: torch.Generator) -> torch.Tensor:
    """BF16 rows with per-channel magnitudes spanning several binades (exercises the group scales)."""
    rows = torch.randn(count, DIM, device="cuda", generator=generator)
    channel_scale = torch.exp2(torch.randint(-3, 5, (DIM,), device="cuda", generator=generator))
    return (rows * channel_scale).bfloat16()


def _pools(swa_rows: int, main_rows: int, seed: int):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    swa_pool = pack_rows(_random_rows(swa_rows, generator), "swa")
    main_pool = pack_rows(_random_rows(main_rows, generator), "main")
    return swa_pool, main_pool


def _reference(q, swa_pool, swa_slots, main_pool, main_slots, sinks, chunk=32):
    """Exact FP32 attention over the dequantized selected rows; invalid rows are excluded."""
    out = torch.empty(q.shape, dtype=torch.float32, device=q.device)
    for start in range(0, q.shape[0], chunk):
        end = min(q.shape[0], start + chunk)
        # Only the chunk's selected rows are dequantized.
        slots = swa_slots[start:end].long()
        valid = (slots >= 0) & (slots < swa_pool.shape[0])
        kv = unpack_rows(swa_pool[slots.clamp(0, swa_pool.shape[0] - 1)], DIM, "swa", torch.float32)
        if main_pool is not None and main_slots is not None:
            main = main_slots[start:end].long()
            main_valid = (main >= 0) & (main < main_pool.shape[0])
            main_kv = main_pool[main.clamp(0, main_pool.shape[0] - 1)]
            kv = torch.cat((kv, unpack_rows(main_kv, DIM, "main", torch.float32)), 1)
            valid = torch.cat((valid, main_valid), 1)
        logits = torch.einsum("mhd,mkd->mhk", q[start:end].float(), kv) * SCALE
        logits.masked_fill_(~valid[:, None, :], -torch.inf)
        sink = sinks[None, :, None].expand(end - start, -1, 1)
        probs = torch.cat((logits, sink), -1).softmax(-1)[..., :-1]
        out[start:end] = torch.einsum("mhk,mkd->mhd", probs.nan_to_num(0.0), kv)
    return out


def _check_close(actual, expected, dead=None):
    """BF16-class agreement: Frobenius error near the BF16 rounding floor, rows aligned."""
    live = torch.ones(actual.shape[0], dtype=torch.bool, device=actual.device)
    if dead is not None and dead.any():
        assert torch.equal(actual[dead], torch.zeros_like(actual[dead])), "dead rows must be zero"
        live = ~dead
    if not live.any():
        return
    actual, expected = actual[live].float(), expected[live]
    assert torch.isfinite(actual).all()
    floor = (expected.bfloat16().float() - expected).norm() / expected.norm()
    error = (actual - expected).norm() / expected.norm()
    assert error <= max(3e-3, 2.5 * floor), (float(error), float(floor))
    cosine = torch.nn.functional.cosine_similarity(actual.flatten(1), expected.flatten(1), dim=-1)
    assert cosine.min() >= 0.9999, float(cosine.min())


def _decode(q, swa_pool, swa_indices, sinks, main_pool=None, main_indices=None, mapping=None):
    output = torch.empty_like(q, dtype=torch.bfloat16)
    table = requests = visible = None
    page_size = max_positions = 0
    if mapping is not None:
        table, page_size, max_positions, requests, visible = mapping
    torch.ops.trtllm.csa2_sparse_decode(
        q,
        swa_pool,
        swa_indices,
        main_pool,
        main_indices,
        table,
        requests,
        visible,
        page_size,
        max_positions,
        sinks,
        SCALE,
        output,
        csa2_backend._fused_decode_workspace(q.device.index),
    )
    return output


def _selections(tokens, swa_rows, main_rows, generator, holes=0.0, dead=0):
    swa = torch.randint(0, swa_rows, (tokens, WINDOW), device="cuda", generator=generator)
    main = torch.randint(0, main_rows, (tokens, TOPK), device="cuda", generator=generator)
    if holes:
        swa.masked_fill_(torch.rand(swa.shape, device="cuda", generator=generator) < holes / 2, -1)
        main.masked_fill_(torch.rand(main.shape, device="cuda", generator=generator) < holes, -1)
    # Rows past the pool are invalid too.
    swa[:, 0] = torch.where(swa[:, 1] % 7 == 0, swa_rows + 3, swa[:, 0])
    dead_rows = torch.zeros(tokens, dtype=torch.bool, device="cuda")
    if dead:
        dead_rows[torch.randperm(tokens, device="cuda", generator=generator)[:dead]] = True
        swa[dead_rows] = -1
        main[dead_rows] = -1
    return swa, main.int(), dead_rows


@pytest.mark.parametrize("batch", [1, 128])
@torch.inference_mode()
def test_fused_decode_matches_fp32_reference(batch):
    tokens = 6 * batch
    generator = torch.Generator(device="cuda").manual_seed(1000 + batch)
    swa_pool, main_pool = _pools(4096, 16384, seed=batch)
    swa, main, dead = _selections(tokens, 4096, 16384, generator, holes=0.1, dead=min(3, tokens))
    q = (torch.randn(tokens, HEADS, DIM, device="cuda", generator=generator) * 0.5).bfloat16()
    sinks = torch.randn(HEADS, device="cuda", generator=generator)
    output = _decode(q, swa_pool, swa, sinks, main_pool, main)
    _check_close(output, _reference(q, swa_pool, swa, main_pool, main, sinks), dead)


def _logical_case(batch, page_size, ratio, generator):
    """Requests with 6 rows each, scattered pages (some missing) and DSpark-like positions."""
    tokens_per_request = 6
    tokens = batch * tokens_per_request
    max_positions = 4096 // ratio
    pages_per_request = max_positions // page_size
    # Requests may share physical pages; the pool stays small at any batch.
    physical_pages = 515
    table = torch.randint(
        0, physical_pages, (batch, pages_per_request), device="cuda", generator=generator
    ).int()
    table.masked_fill_(torch.rand(table.shape, device="cuda", generator=generator) < 0.05, -1)
    requests = torch.arange(batch, device="cuda").repeat_interleave(tokens_per_request)
    # One query row addresses a request the table does not have: all its main rows are invalid.
    requests[-1] = batch
    positions = torch.randint(
        700, 4096 - 8, (batch,), device="cuda", generator=generator
    ).repeat_interleave(tokens_per_request) + torch.arange(
        tokens_per_request, device="cuda"
    ).repeat(batch)
    visible = (positions + 1) // ratio
    # Sorted logical selections padded with -1; some beyond the visible length or the table.
    scores = torch.rand(tokens, max_positions + 64, device="cuda", generator=generator)
    logical = scores.topk(TOPK, dim=1).indices.sort(dim=1).values.int()
    logical.masked_fill_(torch.rand(logical.shape, device="cuda", generator=generator) < 0.05, -1)
    mapping = (table, page_size, max_positions, requests.long(), visible.long())
    slots = CSA2TrtllmMetadata._map_global_slots(
        logical, requests.long(), table, visible.long(), page_size, max_positions
    )
    return tokens, physical_pages * page_size, logical, mapping, slots


def _mixed_batch():
    """Requests whose rows give every CTA two whole tokens and leave a few tokens split across CTAs."""
    return torch.cuda.get_device_properties(0).multi_processor_count // 3 + 1


@pytest.mark.parametrize("ratio", [1, 2])
@torch.inference_mode()
def test_fused_decode_maps_logical_main_selections(ratio):
    """Ratio two pages hold 64 compressed rows and ratio one 128, as in the release layout."""
    page_size = 128 // ratio
    generator = torch.Generator(device="cuda").manual_seed(4000 + ratio)
    tokens, main_rows, logical, mapping, slots = _logical_case(32, page_size, ratio, generator)
    swa_pool, main_pool = _pools(2048, main_rows, seed=10 * ratio)
    swa, _, _ = _selections(tokens, 2048, 16, generator, holes=0.05)
    q = torch.randn(tokens, HEADS, DIM, device="cuda", generator=generator).bfloat16()
    sinks = torch.randn(HEADS, device="cuda", generator=generator)
    mapped = _decode(q, swa_pool, swa, sinks, main_pool, logical, mapping=mapping)
    # In-kernel mapping selects exactly the rows the production mapping resolves.
    physical = _decode(q, swa_pool, swa, sinks, main_pool, slots.int())
    assert torch.equal(mapped, physical)


@torch.inference_mode()
def test_fused_decode_fp8_query():
    """E4M3 Q (whole and split tokens) gives the bytes of its exact BF16 conversion."""
    generator = torch.Generator(device="cuda").manual_seed(6000)
    tokens, main_rows, logical, mapping, _ = _logical_case(_mixed_batch(), 64, 2, generator)
    swa_pool, main_pool = _pools(2048, main_rows, seed=6)
    swa, _, _ = _selections(tokens, 2048, 16, generator, holes=0.05)
    sinks = torch.randn(HEADS, device="cuda", generator=generator)
    q = torch.randn(tokens, HEADS, DIM, device="cuda", generator=generator).to(torch.float8_e4m3fn)
    actual = _decode(q, swa_pool, swa, sinks, main_pool, logical, mapping=mapping)
    expected = _decode(q.bfloat16(), swa_pool, swa, sinks, main_pool, logical, mapping=mapping)
    assert torch.equal(actual, expected)


@torch.inference_mode()
def test_fused_decode_mxfp8_output():
    """The MXFP8 output is inverse_rope_mxfp8 of the BF16 output byte for byte (values and every
    scale, padding rows included), for whole and split tokens."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2.projection import inverse_rope_mxfp8

    generator = torch.Generator(device="cuda").manual_seed(7000)
    tokens, main_rows, logical, mapping, _ = _logical_case(_mixed_batch(), 64, 2, generator)
    swa_pool, main_pool = _pools(2048, main_rows, seed=7)
    swa, _, _ = _selections(tokens, 2048, 16, generator, holes=0.05)
    sinks = torch.randn(HEADS, device="cuda", generator=generator)
    q = torch.randn(tokens, HEADS, DIM, device="cuda", generator=generator).to(torch.float8_e4m3fn)
    positions = torch.randint(0, 4096, (tokens,), device="cuda", generator=generator).int()
    angles = torch.rand(4096, 32, device="cuda", generator=generator) * 6.2832
    cos_sin = torch.cat((angles.cos(), angles.sin()), 1)
    table, page_size, max_positions, requests, visible = mapping
    bf16 = _decode(q, swa_pool, swa, sinks, main_pool, logical, mapping=mapping)
    data, scale = inverse_rope_mxfp8(bf16.flatten(1), positions, cos_sin, 8)
    out = torch.empty_like(data)
    out_scale = torch.full_like(scale, 0x55)
    torch.ops.trtllm.csa2_sparse_decode(
        q,
        swa_pool,
        swa,
        main_pool,
        logical,
        table,
        requests,
        visible,
        page_size,
        max_positions,
        sinks,
        SCALE,
        out,
        csa2_backend._fused_decode_workspace(q.device.index),
        out_scale,
        positions,
        cos_sin,
    )
    assert torch.equal(out.view(torch.uint8), data.view(torch.uint8))
    assert torch.equal(out_scale, scale)


@torch.inference_mode()
def test_fused_decode_graph_replay():
    """Graph replays and eager launches, back to back on changing inputs, agree byte for byte."""
    generator = torch.Generator(device="cuda").manual_seed(5000)
    page_size = 64
    tokens, main_rows, logical, mapping, _ = _logical_case(_mixed_batch(), page_size, 2, generator)
    swa_pool, main_pool = _pools(2048, main_rows, seed=11)
    swa, _, _ = _selections(tokens, 2048, 16, generator, holes=0.05)
    q = torch.randn(tokens, HEADS, DIM, device="cuda", generator=generator).bfloat16()
    sinks = torch.randn(HEADS, device="cuda", generator=generator)
    table, _, max_positions, requests, visible = mapping
    output = torch.empty_like(q)
    workspace = csa2_backend._fused_decode_workspace(q.device.index)

    def run():
        torch.ops.trtllm.csa2_sparse_decode(
            q,
            swa_pool,
            swa,
            main_pool,
            logical,
            table,
            requests,
            visible,
            page_size,
            max_positions,
            sinks,
            SCALE,
            output,
            workspace,
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for step in range(8):
        # New queries, selections and visibility between replays.
        q.normal_(generator=generator)
        swa.copy_(swa.roll(step + 1, dims=1))
        logical.copy_(logical.roll(1, dims=0))
        visible.sub_(step)
        graph.replay()
        replayed = output.clone()
        run()
        assert torch.equal(replayed, output)
    torch.cuda.synchronize()


# --------------------------------------------------------------------------------------------------
# Module generation routing
# --------------------------------------------------------------------------------------------------


def _attention_layers(layout):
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
                    rope=RopeParams(dim=64, theta=160000, max_positions=DSPARK_MAX_SEQ),
                    is_neox=False,
                ),
                hidden_size=128,
                num_heads=HEADS,
                q_lora_rank=128,
                o_lora_rank=128,
                num_groups=8,
                index_heads=32,
                sparse_params=CSA2Params(layout=layout, compute_backend="trtllm"),
                projection_quantization="bf16",
                kv_cache_dtype="fp8_ds_mla",
            )
            for name, parameter in model.named_parameters():
                if name.endswith("norm.weight"):
                    parameter.data.fill_(1.0)
                elif parameter.dtype.is_floating_point:
                    parameter.data.copy_(torch.randn_like(parameter, dtype=torch.float32) * 0.05)
            model.attn_sink.data.normal_()
            layers.append(model)
    return layers


def _forward(layers, metadata, hidden):
    """One packed model forward through every layer; returns each layer's attention output."""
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


def _prepare(metadata, requests, contexts, lengths, cached):
    from tensorrt_llm._torch.metadata import KVCacheParams

    metadata.request_ids = [request.py_request_id for request in requests]
    metadata.num_contexts = contexts
    metadata.prompt_lens = [request.prompt_len for request in requests]
    metadata.seq_lens = torch.tensor(lengths, dtype=torch.int32)
    metadata.kv_cache_params = KVCacheParams(use_cache=True, num_cached_tokens_per_seq=cached)
    metadata.prepare()


def _record_fused_calls(monkeypatch):
    """Record the inputs of every fused decode launch (cloned) for an independent reference."""
    calls = []
    op = torch.ops.trtllm.csa2_sparse_decode

    def recorder(q, swa_pool, swa, main_pool, main, table, requests, visible, *args):
        cloned = [
            None if tensor is None else tensor.clone()
            for tensor in (q, swa_pool, swa, main_pool, main, table, requests, visible)
        ]
        calls.append((*cloned, args[0], args[1], args[2]))
        return op(q, swa_pool, swa, main_pool, main, table, requests, visible, *args)

    monkeypatch.setattr(torch.ops.trtllm, "csa2_sparse_decode", recorder)
    return calls


def _call_reference(call):
    q, swa_pool, swa, main_pool, main, table, requests, visible, page_size, limit, sinks = call
    slots = main
    if table is not None:
        slots = CSA2TrtllmMetadata._map_global_slots(
            main, requests, table, visible, page_size, limit
        )
    return _reference(q, swa_pool, swa, main_pool, slots, sinks)


def _record_references(monkeypatch):
    """The FP32 reference of every eager fused decode launch, taken on its inputs as it launches
    (no cache snapshot outlives the launch)."""
    references = []
    op = torch.ops.trtllm.csa2_sparse_decode

    def recorder(*args):
        references.append(_call_reference(args[:11]))
        return op(*args)

    monkeypatch.setattr(torch.ops.trtllm, "csa2_sparse_decode", recorder)
    return references


def _rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm())


@pytest.fixture
def dspark_cache(request):
    """SWA-only, Full, Reindex and Reuse layers with index_topk 512 and DSpark-style requests.

    Four requests generate DSPARK_ROWS rows each. Their cached prompts reach up
    to three times index_topk visible compressed positions, so the Full and
    Reindex indexers run a real top-k; one short prompt keeps every position.
    A fifth, fresh request supplies the context rows of a mixed iteration.
    """
    from tensorrt_llm._torch.attention.backends.sparse.csa2.cache_manager import CSA2CacheManager
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest
    from tensorrt_llm.bindings import DataType, SamplingConfig
    from tensorrt_llm.bindings.internal.batch_manager import CacheType
    from tensorrt_llm.llmapi.llm_args import DraftTargetDecodingConfig, KvCacheConfig
    from tensorrt_llm.mapping import Mapping

    ratio = request.param
    layout = CSA2Layout((0, ratio, ratio, ratio), (1,), (1, 2), index_topk=TOPK, window_size=WINDOW)
    manager = CSA2CacheManager(
        KvCacheConfig(
            enable_block_reuse=False,
            max_tokens=16384,
            enable_swa_scratch_reuse=True,
            dtype="fp8_ds_mla",
        ),
        CacheType.SELFKONLY,
        layout=layout,
        num_layers=4,
        tokens_per_block=128,
        mapping=Mapping(),
        max_seq_len=DSPARK_MAX_SEQ,
        max_batch_size=5,
        max_input_len=1984,
        max_num_tokens=4096,
        dtype=DataType.BF16,
        vocab_size=1024,
        spec_config=DraftTargetDecodingConfig(
            max_draft_len=DSPARK_ROWS - 1, speculative_model="csa2-fused-decode-test-draft"
        ),
    )
    requests = []
    for request_id, length in zip((21, 22, 23, 24, 25), (1543, 1100, 527, 46, 300)):
        llm_request = LlmRequest(
            request_id=request_id,
            max_new_tokens=16,
            input_tokens=list(range(length)),
            sampling_config=SamplingConfig(),
            is_streaming=False,
        )
        assert manager.prepare_context(llm_request)
        assert manager.resize_context(llm_request, llm_request.context_chunk_size)
        requests.append(llm_request)
    manager._stream.synchronize()
    yield manager, requests
    for llm_request in requests:
        manager.free_resources(llm_request)
    manager.shutdown()


def _dspark_prefill(layers, manager, requests):
    """Prefill the generating requests up to their last DSPARK_ROWS positions."""
    generating = requests[:4]
    cached = [request.prompt_len - DSPARK_ROWS for request in generating]
    metadata = CSA2TrtllmMetadata(max_num_requests=5, max_num_tokens=4096, kv_cache_manager=manager)
    _prepare(metadata, generating, 4, cached, [0] * 4)
    _forward(layers, metadata, torch.randn(sum(cached), 128, device="cuda", dtype=torch.bfloat16))
    return cached


def _dspark_step(manager, requests, cached, mixed, cuda_graph=False):
    """Fresh metadata for one verification step (the fresh request prefills first when mixed)."""
    generating, fresh = requests[:4], requests[4]
    metadata = CSA2TrtllmMetadata(max_num_requests=5, max_num_tokens=4096, kv_cache_manager=manager)
    metadata.is_spec_decoding_enabled = True
    metadata.is_cuda_graph = cuda_graph
    batch = ([fresh] if mixed else []) + generating
    lengths = ([fresh.prompt_len] if mixed else []) + [DSPARK_ROWS] * len(generating)
    _prepare(metadata, batch, int(mixed), lengths, ([0] if mixed else []) + cached)
    return metadata, sum(lengths)


def _check_dspark_selections(calls):
    """The recorded launches carry the index top-k of the Full and Reindex layers."""
    swa, full, reindex, reuse = calls
    assert swa[4] is None
    for call in (full, reindex, reuse):
        # Logical selections, mapped by the kernel through the owner's page table.
        assert call[5] is not None and call[4].shape[1] == TOPK
    logical, visible = full[4].long(), full[7]
    assert (visible > TOPK).any() and (visible < TOPK).any(), visible
    for call in (full, reindex):
        valid = (call[4] >= 0) & (call[4].long() < visible[:, None])
        # Every row selects min(visible, index_topk) distinct visible positions.
        torch.testing.assert_close(valid.sum(1), visible.clamp(max=TOPK), atol=0, rtol=0)
        assert all(
            row[mask].unique().numel() == int(mask.sum()) for row, mask in zip(call[4], valid)
        )
    # The Reindex layer runs its own indexer; the Reuse layer consumes its selections.
    long_rows = visible > TOPK
    assert not torch.equal(reindex[4][long_rows], logical[long_rows].int())
    assert torch.equal(reuse[4], reindex[4])


@pytest.mark.parametrize("dspark_cache", [1, 2], indirect=True)
@torch.inference_mode()
def test_module_dspark_generation_with_reindex(monkeypatch, dspark_cache):
    """DSpark verification rows through Full, Reindex and Reuse layers with a real index top-k."""
    manager, requests = dspark_cache
    layers = _attention_layers(manager.layout)
    assert [model.layer.mode for model in layers] == [
        CSA2Mode.SWA,
        CSA2Mode.FULL,
        CSA2Mode.REINDEX,
        CSA2Mode.REUSE,
    ]
    assert all(model.backend.fused_decode for model in layers)
    cached = _dspark_prefill(layers, manager, requests)
    generation_rows = DSPARK_ROWS * len(cached)
    # Pure verification, then a mixed iteration in which a fresh prompt prefills first.
    for mixed in (False, True):
        metadata, tokens = _dspark_step(manager, requests, cached, mixed)
        step = torch.randn(tokens, 128, device="cuda", dtype=torch.bfloat16)
        calls = _record_fused_calls(monkeypatch)
        fused = _forward(layers, metadata, step)
        monkeypatch.undo()
        assert len(calls) == len(layers)
        assert all(call[0].shape[0] == generation_rows for call in calls)
        _check_dspark_selections(calls)
        # The staged baseline runs the same step on its own metadata.
        staged_metadata, _ = _dspark_step(manager, requests, cached, mixed)
        for model in layers:
            model.backend.fused_decode = False
        staged = _forward(layers, staged_metadata, step)
        for model in layers:
            model.backend.fused_decode = True
        assert any(not key[4] for key in staged_metadata._csa2_query_tiles)
        for layer_idx, (new, old, call) in enumerate(zip(fused, staged, calls)):
            rows = slice(new.shape[0] - generation_rows, new.shape[0])
            torch.testing.assert_close(new[: rows.start], old[: rows.start], atol=0, rtol=0)
            reference = _call_reference(call)
            _check_close(new[rows], reference)
            # Staged attention reads the same keys: only its staging precision differs.
            assert _rel(old[rows], reference) < 0.1, layer_idx
            assert _rel(new[rows], reference) < 0.5 * _rel(old[rows], reference), layer_idx


@pytest.mark.parametrize("dspark_cache", [2], indirect=True)
@torch.inference_mode()
def test_module_dspark_generation_graph(monkeypatch, dspark_cache):
    """A captured verification step: every replayed launch matches FP32 on the inputs it received."""
    manager, requests = dspark_cache
    layers = _attention_layers(manager.layout)
    cached = _dspark_prefill(layers, manager, requests)
    metadata, tokens = _dspark_step(manager, requests, cached, mixed=False, cuda_graph=True)
    hidden = torch.randn(tokens, 128, device="cuda", dtype=torch.bfloat16)
    for _ in range(2):
        _forward(layers, metadata, hidden)
    assert all(key[4] for key in getattr(metadata, "_csa2_query_tiles", {}))
    # Cloned inside the capture, the recorded inputs are refreshed by every replay.
    calls = _record_fused_calls(monkeypatch)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = _forward(layers, metadata, hidden)
    monkeypatch.undo()
    assert len(calls) == len(layers)
    for _ in range(2):
        hidden.normal_()
        graph.replay()
        _check_dspark_selections(calls)
        for output, call in zip(captured, calls):
            _check_close(output, _call_reference(call))
    torch.cuda.synchronize()


@pytest.mark.parametrize("dspark_cache", [2], indirect=True)
@torch.inference_mode()
def test_module_generation_mxfp8_output(monkeypatch, dspark_cache):
    """64-head MXFP8 layers on FP8 staging: the projection's E4M3 Q feeds the kernel, whose MXFP8
    o_a input equals inverse_rope_mxfp8 of the same launch's BF16 output and projects bitwise
    like it."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2.projection import inverse_rope_mxfp8
    from tensorrt_llm._torch.modules.linear import (
        flashinfer_mxfp8_autotune,
        flashinfer_mxfp8_decode_graph_capture,
    )
    from tensorrt_llm._torch.modules.multi_stream_utils import with_multi_stream

    from .test_module import _native_model

    manager, requests = dspark_cache
    layers = []
    for layer_idx in range(len(manager.layout.compress_ratios)):
        model, _ = _native_model(
            grouped_block=128,
            layout=manager.layout,
            attention_heads=HEADS,
            num_groups=8,
            kv_cache_dtype="fp8_ds_mla",
            layer_idx=layer_idx,
            max_positions=DSPARK_MAX_SEQ,
        )
        assert model.backend.fused_decode and model._o_a_mxfp8_scale is not None
        model._fp8_q_min_tokens = 1
        for linear in (model.wq_a, model.wq_b, model.wkv):
            linear.quant_method.tune_mxfp8_backends = True
        layers.append(model)
    cached = _dspark_prefill(layers, manager, requests)
    metadata, tokens = _dspark_step(manager, requests, cached, mixed=False)
    hidden = torch.randn(tokens, 128, device="cuda", dtype=torch.bfloat16)
    calls = []
    op = torch.ops.trtllm.csa2_sparse_decode

    def recorder(*args):
        calls.append(
            [
                arg.clone() if index < 8 and arg is not None else arg
                for index, arg in enumerate(args)
            ]
        )
        return op(*args)

    def step():
        metadata.reset_routing()
        return [model(hidden, metadata.csa2_positions, metadata) for model in layers]

    # Decode steps project as the executor's decode graph warmups do (multi-stream, so the O-A/O-B
    # weights are also prefetched), which is when the Q-B GEMM writes the E4M3 Q.
    with flashinfer_mxfp8_decode_graph_capture(), with_multi_stream(True):
        with flashinfer_mxfp8_autotune():
            step()
        monkeypatch.setattr(torch.ops.trtllm, "csa2_sparse_decode", recorder)
        projected = step()
        monkeypatch.undo()
        assert len(calls) == len(layers)
        for model, actual, call in zip(layers, projected, calls):
            assert len(call) == 17 and call[0].dtype == torch.float8_e4m3fn
            output, workspace, scale, positions, cos_sin = call[12:]
            bf16 = torch.empty(call[0].shape, dtype=torch.bfloat16, device="cuda")
            op(*call[:12], bf16, workspace)
            data, expected_scale = inverse_rope_mxfp8(bf16.flatten(1), positions, cos_sin, 8)
            assert torch.equal(output.view(torch.uint8), data.view(torch.uint8))
            assert torch.equal(scale, expected_scale)
            expected = model._project_output_mxfp8(bf16.flatten(1), metadata.csa2_positions)
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)


# SWA, an index-ratio-2 staging group (Full + two Reuse) and a ratio-1 group (Full + Reuse).
GEN_FMHA_LAYOUT = CSA2Layout(
    (0, 2, 2, 2, 1, 1), (1, 4), (1, 4), index_topk=TOPK, window_size=WINDOW
)
GEN_FMHA_LAYERS = [False, True, True, True, False, False]
# Enough DSpark requests for a decode step of _GEN_FMHA_MIN_ROWS rows.
GEN_FMHA_REQUESTS = -(-csa2_backend._GEN_FMHA_MIN_ROWS // DSPARK_ROWS)
GEN_FMHA_PROMPTS = (1543, 1100, 527, 1300, 300, 900)


@pytest.fixture
def large_decode_cache():
    from tensorrt_llm._torch.attention.backends.sparse.csa2.cache_manager import CSA2CacheManager
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest
    from tensorrt_llm.bindings import DataType, SamplingConfig
    from tensorrt_llm.bindings.internal.batch_manager import CacheType
    from tensorrt_llm.llmapi.llm_args import DraftTargetDecodingConfig, KvCacheConfig
    from tensorrt_llm.mapping import Mapping

    manager = CSA2CacheManager(
        # Every request stays in its context while the step runs: a byte budget that holds all of
        # their SWA rows.
        KvCacheConfig(
            enable_block_reuse=False,
            max_gpu_total_bytes=16 << 30,
            enable_swa_scratch_reuse=False,
            dtype="fp8_ds_mla",
        ),
        CacheType.SELFKONLY,
        layout=GEN_FMHA_LAYOUT,
        num_layers=len(GEN_FMHA_LAYOUT.compress_ratios),
        tokens_per_block=128,
        mapping=Mapping(),
        max_seq_len=DSPARK_MAX_SEQ,
        max_batch_size=GEN_FMHA_REQUESTS,
        max_input_len=max(GEN_FMHA_PROMPTS),
        max_num_tokens=8192,
        dtype=DataType.BF16,
        vocab_size=1024,
        spec_config=DraftTargetDecodingConfig(
            max_draft_len=DSPARK_ROWS - 1, speculative_model="csa2-gen-fmha-test-draft"
        ),
    )
    requests = []
    for index in range(GEN_FMHA_REQUESTS):
        request = LlmRequest(
            request_id=100 + index,
            max_new_tokens=16,
            input_tokens=list(range(GEN_FMHA_PROMPTS[index % len(GEN_FMHA_PROMPTS)])),
            sampling_config=SamplingConfig(),
            is_streaming=False,
        )
        assert manager.prepare_context(request)
        assert manager.resize_context(request, request.context_chunk_size)
        requests.append(request)
    manager._stream.synchronize()
    yield manager, requests
    for request in requests:
        manager.free_resources(request)
    manager.shutdown()


def _large_decode_step(manager, requests, cached, cuda_graph=False):
    metadata = CSA2TrtllmMetadata(
        max_num_requests=len(requests), max_num_tokens=8192, kv_cache_manager=manager
    )
    metadata.is_spec_decoding_enabled = True
    metadata.is_cuda_graph = cuda_graph
    _prepare(metadata, requests, 0, [DSPARK_ROWS] * len(requests), cached)
    return metadata


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or not gen_fmha.gen_fmha_device_supported(torch.cuda.current_device()),
    reason="the gen_fmha core needs sm_103",
)
@torch.inference_mode()
def test_ratio2_group_large_decode_on_gen_fmha(monkeypatch, large_decode_cache):
    """A large decode step: the ratio-2 staging group attends with the gen_fmha core within the staged
    cubin's error, the other layers keep the fused decode, and graph replays equal eager steps."""
    monkeypatch.delenv(sm103_support.DISABLE_SM103_INDEXER_ENV, raising=False)
    manager, requests = large_decode_cache
    layers = _attention_layers(manager.layout)
    assert [model.backend.gen_fmha_layer for model in layers] == GEN_FMHA_LAYERS
    cached = [request.prompt_len - DSPARK_ROWS for request in requests]
    start = 0
    while start < len(requests):
        # Prefill in batches of at most 8192 tokens, up to each request's last DSPARK_ROWS positions.
        end = start
        while end < len(requests) and sum(cached[start : end + 1]) <= 8192:
            end += 1
        metadata = CSA2TrtllmMetadata(
            max_num_requests=end - start, max_num_tokens=8192, kv_cache_manager=manager
        )
        _prepare(metadata, requests[start:end], end - start, cached[start:end], [0] * (end - start))
        tokens = sum(cached[start:end])
        _forward(layers, metadata, torch.randn(tokens, 128, device="cuda", dtype=torch.bfloat16))
        start = end
    rows = DSPARK_ROWS * len(requests)
    assert rows >= csa2_backend._GEN_FMHA_MIN_ROWS
    hidden = torch.randn(rows, 128, device="cuda", dtype=torch.bfloat16)
    cores = []
    core = gen_fmha.gen_sparse_attention

    def record_core(*args, **kwargs):
        cores.append(1)
        return core(*args, **kwargs)

    # The fused decode on every layer gives each layer's exact inputs for the FP32 reference.
    with monkeypatch.context() as patch:
        patch.setattr(csa2_backend, "_GEN_FMHA_MIN_ROWS", 1 << 30)
        references = _record_references(patch)
        fused = _forward(layers, _large_decode_step(manager, requests, cached), hidden)
    assert len(references) == len(layers)
    # The staged native cubin on the same inputs sets the error the core must stay within.
    with monkeypatch.context() as patch:
        patch.setattr(csa2_backend, "_GEN_FMHA_MIN_ROWS", 1 << 30)
        for model in layers:
            patch.setattr(model.backend, "fused_decode", False)
        cubin = _forward(layers, _large_decode_step(manager, requests, cached), hidden)
    monkeypatch.setattr(gen_fmha, "gen_sparse_attention", record_core)
    with monkeypatch.context() as patch:
        kept = []
        op = torch.ops.trtllm.csa2_sparse_decode
        patch.setattr(
            torch.ops.trtllm, "csa2_sparse_decode", lambda *args: kept.append(1) or op(*args)
        )
        mixed = _forward(layers, _large_decode_step(manager, requests, cached), hidden)
    # Only the ratio-2 group leaves the fused decode for the core.
    assert len(cores) == sum(GEN_FMHA_LAYERS) and len(kept) == len(layers) - sum(GEN_FMHA_LAYERS)
    for layer_idx, (output, reference) in enumerate(zip(mixed, references)):
        if not GEN_FMHA_LAYERS[layer_idx]:
            assert torch.equal(output, fused[layer_idx]), layer_idx
            continue
        assert torch.isfinite(output).all(), layer_idx
        error, cubin_error = _rel(output, reference), _rel(cubin[layer_idx], reference)
        assert error <= max(1.25 * cubin_error, 2e-2), (layer_idx, error, cubin_error)
        drift, cubin_drift = (
            _rel(output, fused[layer_idx]),
            _rel(cubin[layer_idx], fused[layer_idx]),
        )
        assert drift <= max(1.25 * cubin_drift, 2e-2), (layer_idx, drift, cubin_drift)

    from tensorrt_llm._torch.kernels.blackwell import utils as blackwell_utils

    # A captured step replays what an eager step of the same inputs computes.
    monkeypatch.setenv("TRTLLM_ENABLE_PDL", "1")
    monkeypatch.setattr(blackwell_utils, "TRTLLM_ENABLE_PDL", True)
    metadata = _large_decode_step(manager, requests, cached, cuda_graph=True)
    for _ in range(2):
        _forward(layers, metadata, hidden)
    cores.clear()
    stage = torch.ops.trtllm.csa2_stage_dequant_sm103
    launches = []

    def record_stage(*args, **kwargs):
        launches.append((kwargs["early_trigger"], kwargs["pdl_wait"]))
        return stage(*args, **kwargs)

    monkeypatch.setattr(torch.ops.trtllm, "csa2_stage_dequant_sm103", record_stage)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = _forward(layers, metadata, hidden)
    assert len(cores) == sum(GEN_FMHA_LAYERS)
    if sm103_support.sm103_indexer_supported(hidden.device):
        assert launches and all(flags == (False, True) for flags in launches)
    for _ in range(2):
        hidden.normal_()
        graph.replay()
        replayed = [output.clone() for output in captured]
        eager = _forward(layers, metadata, hidden)
        for layer_idx, (expected, actual) in enumerate(zip(eager, replayed)):
            assert torch.equal(actual, expected), layer_idx
    torch.cuda.synchronize()


def _sm103_exact_inputs(
    tokens: int, max_keys: int, seed: int
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    gen = torch.Generator(device="cuda").manual_seed(seed)
    bank_rows = max_keys + 64
    q_fp8 = (torch.randn(tokens, HEADS, DIM, device="cuda", generator=gen) * 0.5).to(
        torch.float8_e4m3fn
    )
    bank = (torch.randn(bank_rows, DIM, device="cuda", generator=gen) * 0.5).to(torch.float8_e4m3fn)
    bank[0].zero_()
    spike = bank_rows - 17
    bank[spike] = (q_fp8[0, 0].float() * 4.0).clamp(-448, 448).to(torch.float8_e4m3fn)
    idx = torch.randint(
        1, bank_rows - 32, (tokens, max_keys), device="cuda", generator=gen, dtype=torch.int32
    )
    idx[:, -1] = spike
    # Set after spike so row 10 stays strictly contiguous (1..128) in both swa128 and full2048 (TMA-2D path).
    if max_keys >= 128 and tokens > 10:
        idx[10, :128] = torch.arange(1, 129, device="cuda", dtype=torch.int32)
    lens = torch.full((tokens,), max_keys, device="cuda", dtype=torch.int32)
    for row, k in enumerate((1, 63, 64, 65, 127, 128, 129)):
        if row + 1 < tokens and k <= max_keys:
            lens[row + 1] = k
    bmm1 = torch.tensor([SCALE, SCALE * 1.4426950408889634], device="cuda", dtype=torch.float32)
    bmm2 = torch.ones(1, device="cuda", dtype=torch.float32)
    sinks = torch.randn(HEADS, device="cuda", generator=gen, dtype=torch.float32)
    return bank, q_fp8, idx, lens, bmm1, bmm2, sinks


def _snr_db(actual: torch.Tensor, ref: torch.Tensor) -> float:
    diff = (actual.float() - ref.float()).pow(2).sum().item()
    sig = ref.float().pow(2).sum().item()
    return float("inf") if diff == 0.0 else 10.0 * math.log10(sig / diff)


def _ref_attention_fp32(
    bank: torch.Tensor,
    q: torch.Tensor,
    idx: torch.Tensor,
    lens: torch.Tensor,
    sinks: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent FP32 reference returning continuous-softmax and block-wise online E4M3-P outputs."""
    kv = bank[idx.long()].float()
    scores = torch.einsum("thd,tkd->thk", q.float(), kv) * SCALE
    mask = torch.arange(idx.shape[1], device=q.device)[None, :] < lens[:, None]
    scores = scores.masked_fill(~mask[:, None, :], float("-inf"))
    m_all = scores.max(dim=-1, keepdim=True).values
    p_exact = torch.exp(scores - m_all)
    sink_exact = 0.0 if sinks is None else torch.exp(sinks[None, :, None] - m_all)
    out_fp32 = torch.einsum("thk,tkd->thd", p_exact, kv) / (
        p_exact.sum(-1, keepdim=True) + sink_exact
    )

    # Online 128-key block E4M3-P reference keeping running numerator/denominator in FP32.
    t_cnt, h_cnt, k_cnt = scores.shape
    m_run = torch.full((t_cnt, h_cnt, 1), float("-inf"), device=q.device, dtype=torch.float32)
    l_run = torch.zeros((t_cnt, h_cnt, 1), device=q.device, dtype=torch.float32)
    o_run = torch.zeros((t_cnt, h_cnt, DIM), device=q.device, dtype=torch.float32)
    for k0 in range(0, k_cnt, 128):
        s_blk = scores[:, :, k0 : k0 + 128]
        v_blk = kv[:, k0 : k0 + 128, :]
        m_blk = s_blk.max(dim=-1, keepdim=True).values
        m_new = torch.maximum(m_run, m_blk)
        alpha = torch.where(torch.isfinite(m_run), torch.exp(m_run - m_new), 0.0)
        p_blk = torch.where(
            torch.isfinite(s_blk),
            (torch.exp(s_blk - m_new) * 448.0).to(torch.float8_e4m3fn).float(),
            0.0,
        )
        l_run = l_run * alpha + p_blk.sum(dim=-1, keepdim=True)
        o_run = o_run * alpha + torch.einsum("thk,tkd->thd", p_blk, v_blk)
        m_run = m_new
    sink_e4m3 = 0.0 if sinks is None else 448.0 * torch.exp(sinks[None, :, None] - m_run)
    out_e4m3p = o_run / (l_run + sink_e4m3)
    return out_fp32, out_e4m3p


def _inverse_rope_o_a(o: torch.Tensor, pos: torch.Tensor, cs: torch.Tensor) -> torch.Tensor:
    """An FP32 attention output with each head's last 64 channels rotated back in GPT-J pairs, laid out as the O-A
    input [groups, tokens, 128-channel blocks, 128]."""
    o = o.clone()
    cos, sin = cs[pos.long(), None, :32], cs[pos.long(), None, 32:]
    a, b = o[..., DIM - 64 :: 2].clone(), o[..., DIM - 63 :: 2].clone()
    o[..., DIM - 64 :: 2] = a * cos + b * sin
    o[..., DIM - 63 :: 2] = b * cos - a * sin
    return o.view(o.shape[0], 8, 32, 128).transpose(0, 1)


def _require_sm103_context_mxfp8() -> None:
    if not torch.cuda.is_available() or not gen_fmha.sm103_engine_supported(
        torch.cuda.current_device()
    ):
        pytest.skip("Requires the native SM103 CSA2 image")


@torch.inference_mode()
@pytest.mark.parametrize("tokens", [127, 128])
def test_sm103_context_mxfp8_scale_boundaries(tokens: int) -> None:
    """Zero logit scale still masks padding. Tiny outputs follow the native block-32 quantizer."""
    _require_sm103_context_mxfp8()
    bank, q, idx, lens, bmm1, bmm2, _ = _sm103_exact_inputs(tokens, 128, 520)
    pos = torch.arange(tokens, device="cuda", dtype=torch.int32)
    cs = torch.zeros(tokens, 2, 32, device="cuda")
    cs[:, 0].fill_(1)
    data = torch.empty((8, tokens, 4096), device="cuda", dtype=q.dtype)
    sf = torch.empty(8 * 128 * 128, device="cuda", dtype=torch.uint8)
    ctx = torch.ops.trtllm.csa2_sparse_context
    # All valid scores are zero. The ordinary scale and zero scale must give identical probabilities.
    q.zero_()
    ctx(bank, q, None, idx, lens, bmm1, bmm2, None, data, sf, pos, cs)
    ref_data, ref_sf = data.clone(), sf.clone()
    ctx(bank, q, None, idx, lens, bmm1.zero_(), bmm2, None, data, sf, pos, cs)
    assert torch.equal(data.view(torch.uint8), ref_data.view(torch.uint8))
    assert torch.equal(sf, ref_sf)

    def check_single_key(expected_row: torch.Tensor) -> None:
        expected = expected_row.to(torch.bfloat16).repeat(tokens, 8)
        ref_data, ref_sf = torch.ops.trtllm.mxfp8_quantize(expected, True)
        assert torch.equal(data.view(torch.uint8), ref_data.view(torch.uint8).expand_as(data))
        assert torch.equal(sf.view(8, -1), ref_sf.expand(8, -1))

    idx.fill_(1)
    lens.fill_(1)
    # The sink dominates, but the final scaled value is representable. Compute it in FP64.
    bank[1].fill_(448.0)
    bmm1.copy_(bmm1.new_tensor([2.0, 2.0 * math.log2(math.e)]))
    bmm2.fill_(2.0**110)
    sinks = bmm1.new_full((HEADS,), 90.0)
    ctx(bank, q, None, idx, lens, bmm1, bmm2, sinks, data, sf, pos, cs)
    check_single_key(torch.full((DIM,), 448.0 * 2.0**110 / (1 + math.exp(90)), device="cuda"))

    # Without a sink, a single key returns V even when its scaled logit exceeds 2**27.
    q.fill_(448.0)
    bank[1, 502:].fill_(416.0)
    bmm2.fill_(1.0)
    ctx(bank, q, None, idx, lens, bmm1, bmm2, None, data, sf, pos, cs)
    check_single_key(bank[1])

    # Straddle the UE8M0 code 0/1 and 1/2 boundaries with exactly representable BF16 values.
    values = torch.tensor([0, 1, 3.5, 3.75, 7, 7.5, 8, 16], device="cuda") / 4
    row = values.repeat_interleave(32).repeat(2)
    row[63::32] = -(2.0**-9)  # A subnormal BF16 component in a block with a normal maximum.
    bank[1].copy_(row)
    bmm2.fill_(2.0**-118)
    q.zero_()
    ctx(bank, q, None, idx, lens, bmm1.zero_(), bmm2, None, data, sf, pos, cs)
    check_single_key(row * bmm2)


@torch.inference_mode()
def test_sm103_context_full_pv_reuse() -> None:
    """Reuse both PV completion phases and compare with the BF16-query schedule."""
    _require_sm103_context_mxfp8()
    tokens = (
        2 * torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count + 1
    )
    bank, q, idx, lens, bmm1, bmm2, sinks = _sm103_exact_inputs(tokens, 640, 523)
    pos = torch.arange(tokens, device="cuda", dtype=torch.int32)
    cs = torch.randn(tokens, 2, 32, device="cuda")
    ctx = torch.ops.trtllm.csa2_sparse_context
    data = torch.empty((8, tokens, 4096), device="cuda", dtype=q.dtype)
    sf = torch.empty((8, 32, (tokens + 3) // 4 * 4), device="cuda")
    ref_data, ref_sf = torch.empty_like(data), torch.empty_like(sf)
    unit = torch.ones(1, device="cuda")
    ctx(bank, q.bfloat16(), unit, idx, lens, bmm1, bmm2, sinks, ref_data, ref_sf, pos, cs)
    ctx(bank, q, None, idx, lens, bmm1, bmm2, sinks, data, sf, pos, cs)
    assert torch.equal(data.view(torch.uint8), ref_data.view(torch.uint8))
    assert torch.equal(sf, ref_sf)


@torch.inference_mode()
def test_sm103_context_swa_ring() -> None:
    """Check the sliding window against independent, short launches with the same projection."""
    _require_sm103_context_mxfp8()
    # Reach the first reuse after the 32-query reset on every CTA and exercise scale padding.
    sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    tokens = max(3072, 36 * sms) + 1
    bank, q, idx, lens, bmm1, bmm2, sinks = _sm103_exact_inputs(tokens, 128, 521)
    pos = torch.arange(tokens, device="cuda", dtype=torch.int32)
    gen = torch.Generator(device="cuda").manual_seed(522)
    cs = torch.randn(tokens, 2, 32, device="cuda", generator=gen)
    # Slide through an irregular bank. A changed middle key must invalidate all reuse of that row.
    rows = torch.randint(
        1, bank.size(0), (tokens + 127,), device="cuda", dtype=torch.int32, generator=gen
    )
    rows[127] = idx[0, -1]  # Keep the spiky key in the first sliding window.
    idx.copy_(rows.unfold(0, 128, 1))
    idx[17::37, 70] = -1
    lens[19::43] = 0
    lens[21::47] = 91
    ctx = torch.ops.trtllm.csa2_sparse_context
    data = torch.empty((8, tokens, 4096), device="cuda", dtype=q.dtype)
    scales = torch.empty((8, 32, (tokens + 3) // 4 * 4), device="cuda")
    mx = torch.empty_like(data)
    sf = torch.empty(8 * ((tokens + 127) // 128) * 128 * 128, device="cuda", dtype=torch.uint8)

    def run() -> None:
        args = (bank, q, None, idx, lens, bmm1, bmm2, sinks)
        ctx(*args, data, scales, pos, cs, full_swa_window=True)
        ctx(*args, mx, sf, pos, cs)

    def check() -> None:
        for start in range(0, tokens, 1024):
            stop = min(start + 1024, tokens)
            part = slice(start, stop)
            ref = torch.empty_like(data[:, part])
            scale = torch.empty_like(scales[:, :, start : (stop + 3) // 4 * 4])
            ctx(
                bank,
                q[part],
                None,
                idx[part],
                lens[part],
                bmm1,
                bmm2,
                sinks,
                ref,
                scale,
                pos[part],
                cs,
            )
            assert torch.equal(data[:, part].view(torch.uint8), ref.view(torch.uint8))
            assert torch.equal(scales[:, :, start : start + scale.size(2)], scale)
        # Use the same stable softmax with a separate BF16 output, inverse RoPE and quantizer.
        # Context clamps empty rows to one key. Decode otherwise returns zero for these rows.
        bf16 = torch.empty_like(q, dtype=torch.bfloat16)
        torch.ops.trtllm.csa2_sparse_gen_fmha(
            bank, q, idx, lens.clamp_min(1), bmm1, bmm2, sinks, bf16
        )
        torch.ops.trtllm.mla_rope_inplace(bf16, pos, cs, HEADS, 448, 64, True, False)
        pairs = [
            torch.ops.trtllm.mxfp8_quantize(group.contiguous(), True)
            for group in bf16.view(tokens, 8, 4096).unbind(1)
        ]
        expected = torch.stack([pair[0] for pair in pairs])
        expected_sf = torch.cat([pair[1] for pair in pairs])
        assert torch.equal(mx.view(torch.uint8), expected.view(torch.uint8))
        assert torch.equal(sf, expected_sf)

    run()
    check()
    # Both schedules produce the same bytes. Check the kRing template argument as well.
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        run()
        torch.cuda.synchronize()
    kernels = [event.key for event in prof.key_averages() if "csa2Sm103Swa2EpiKernel" in event.key]
    assert any(",false,true>" in name.replace(" ", "") for name in kernels), kernels
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    idx.copy_(pos[:, None] % 64 + pos[:128] + 1)
    lens.fill_(128)
    graph.replay()
    check()


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or not gen_fmha.gen_fmha_device_supported(torch.cuda.current_device()),
    reason="SM103 exact-softmax Sparse MLA engine required",
)
@pytest.mark.parametrize("max_keys", [128, 2048], ids=["swa128", "full2048"])
@torch.inference_mode()
def test_sm103_exact_softmax_spiky_snr_and_cuda_graph(
    max_keys: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Spiky logits, independent FP32/FP64 references, bank[0]=NaN partial-tile isolation,
    negative bmm1 scale, sink=90 subnormal-gain preservation, RoPE bounds, CuTe fallback stride
    guards, writable-layout validation, FP8/MXFP8 epilogues, and CUDA Graph replay."""
    from types import SimpleNamespace

    from tensorrt_llm._torch.attention.backends.sparse.csa2.projection import inverse_rope_mxfp8

    assert torch.ops.trtllm.csa2_sparse_gen_fmha_supported()
    tokens = 61  # Non-multiple of 4 exercises grouped FP8 scale-padding zeroing.
    bank, q, idx, lens, bmm1, bmm2, sinks = _sm103_exact_inputs(tokens, max_keys, 103 + max_keys)
    q_ref, unit = q.to(torch.bfloat16), torch.ones(1, device="cuda", dtype=torch.float32)
    pos = torch.arange(tokens, device="cuda", dtype=torch.int32)
    ang = pos.float()[:, None] / (
        10000.0 ** (torch.arange(0, 64, 2, device="cuda", dtype=torch.float32) / 64.0)
    )
    cs = torch.cat((ang.cos(), ang.sin()), dim=1).contiguous()
    ctx_op, gen_op = torch.ops.trtllm.csa2_sparse_context, torch.ops.trtllm.csa2_sparse_gen_fmha

    ref = torch.empty(tokens, HEADS, DIM, device="cuda", dtype=torch.bfloat16)
    ctx_out, dec_out = torch.empty_like(ref), torch.empty_like(ref)
    ctx_op(bank, q_ref, unit, idx, lens, bmm1, bmm2, sinks, ref)
    ctx_op(bank, q, None, idx, lens, bmm1, bmm2, sinks, ctx_out)
    gen_op(bank, q, idx, lens, bmm1, bmm2, sinks, dec_out)

    ref_fp8 = torch.empty((8, tokens, 4096), device="cuda", dtype=torch.float8_e4m3fn)
    ref_s = torch.full((8, 32, (tokens + 3) // 4 * 4), -1.0, device="cuda", dtype=torch.float32)
    ctx_fp8, ctx_s = torch.empty_like(ref_fp8), torch.full_like(ref_s, -1.0)
    # Also verify non-overlapping token-major interleaved FP8 output & scale views [T, G, W].T(0, 1).
    ctx_fp8_tm_buf = torch.empty((tokens, 8, 4096), device="cuda", dtype=torch.float8_e4m3fn)
    ctx_s_tm_buf = torch.full(
        (32, 8, (tokens + 3) // 4 * 4), -1.0, device="cuda", dtype=torch.float32
    )
    ctx_fp8_tm = ctx_fp8_tm_buf.transpose(0, 1)
    ctx_s_tm = ctx_s_tm_buf.transpose(0, 1)
    ctx_op(bank, q_ref, unit, idx, lens, bmm1, bmm2, sinks, ref_fp8, ref_s, pos, cs)
    ctx_op(bank, q, None, idx, lens, bmm1, bmm2, sinks, ctx_fp8, ctx_s, pos, cs)
    ctx_op(bank, q, None, idx, lens, bmm1, bmm2, sinks, ctx_fp8_tm, ctx_s_tm, pos, cs)

    mx_out = torch.empty_like(ref_fp8)
    mx_s = torch.full(
        (8 * ((tokens + 127) // 128) * 128 * 128,), 0xFF, device="cuda", dtype=torch.uint8
    )
    dec_lens = lens.clone()
    dec_lens[-1] = 0
    dec_zero = torch.full_like(ref, 7.0)
    gen_op(bank, q, idx, dec_lens, bmm1, bmm2, sinks, dec_zero)
    gen_op(bank, q, idx, dec_lens, bmm1, bmm2, sinks, mx_out, mx_s, pos, cs, True)
    torch.cuda.synchronize()

    # Compare against independent FP32 / block-wise E4M3-P ground truth (including contiguous row 10).
    check_rows = [0, 1, 2, 3, 4, 5, 6, 7, 10]
    ref_fp32, ref_e4m3p = _ref_attention_fp32(
        bank, q[check_rows], idx[check_rows], lens[check_rows], sinks
    )
    assert _snr_db(ctx_out[check_rows], ref_e4m3p) > 45.0
    assert _snr_db(dec_out[check_rows], ref_e4m3p) > 45.0
    assert _snr_db(dec_out[check_rows], ref_fp32) >= _snr_db(ref[check_rows], ref_fp32) - 0.1
    assert _snr_db(ctx_out, ref) > 100.0
    assert _snr_db(dec_out[0], ref[0]) > 100.0  # Spiky needle row bit-exact to exact softmax.
    assert _snr_db(dec_out, ref) > 75.0
    assert (ctx_s[:, :, tokens:] == 0).all()
    assert torch.allclose(ctx_s, ref_s, rtol=1e-2, atol=1e-5)

    def o_a(data: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        return (
            data.float().view(8, tokens, 32, 128) * scale[:, :, :tokens].transpose(1, 2)[..., None]
        )

    def o_a_of_bf16(out: torch.Tensor) -> torch.Tensor:
        quantize = torch.ops.trtllm.fused_inv_rope_fp8_quant_vllm_port
        return o_a(*quantize(out, pos, cs, 8, 8, DIM - 64, 64, 128, False))

    # Each O-A input against a reference under its kernel's rounding rule. E4M3 Q over at most 128 keys takes the
    # SM103 engine, which rounds O to BF16 first: its bytes are the inverse-RoPE FP8 quantizer's of the BF16 output
    # its decode launch writes from the same O. Over more keys E4M3 Q and BF16 Q write the same three-slot bytes.
    ctx_deq, ref_deq = o_a(ctx_fp8, ctx_s), o_a(ref_fp8, ref_s)
    expected = o_a_of_bf16(dec_out) if max_keys <= 128 else ref_deq
    assert _snr_db(ctx_deq[:, 0], expected[:, 0]) > 100.0
    assert _snr_db(ctx_deq, expected) > 100.0
    # The three-slot kernel quantizes FP32 O: as accurate against the FP32 reference as quantizing its BF16 output.
    _, e4m3p = _ref_attention_fp32(bank, q, idx, lens, sinks)
    fp32_o_a, bf16_deq = _inverse_rope_o_a(e4m3p, pos, cs), o_a_of_bf16(ref)
    assert _snr_db(ref_deq[:, 0], fp32_o_a[:, 0]) >= _snr_db(bf16_deq[:, 0], fp32_o_a[:, 0]) - 0.1
    assert _snr_db(ref_deq, fp32_o_a) >= _snr_db(bf16_deq, fp32_o_a) - 0.1
    assert torch.equal(ctx_fp8_tm.view(torch.uint8), ctx_fp8.view(torch.uint8))
    assert torch.equal(ctx_s_tm, ctx_s)

    assert (dec_zero[-1] == 0).all()
    exp_fp8, exp_sf = inverse_rope_mxfp8(dec_zero.flatten(1), pos, cs, 8)
    assert torch.equal(mx_out[:, :-1].view(torch.uint8), exp_fp8[:, :-1].view(torch.uint8))
    assert (mx_out[:, -1].view(torch.uint8) == 0).all() and torch.equal(mx_s, exp_sf)

    # Unselected bank[0] = NaN must not poison partial-tile outputs (padding repeats first live key).
    bank_nan = bank.clone()
    bank_nan[0].view(torch.uint8).fill_(0x7F)  # E4M3 NaN
    ctx_nan = torch.empty_like(ctx_fp8)
    ctx_nan_s = torch.empty_like(ctx_s)
    ctx_op(bank_nan, q, None, idx, lens, bmm1, bmm2, sinks, ctx_nan, ctx_nan_s, pos, cs)
    assert torch.equal(ctx_nan.view(torch.uint8), ctx_fp8.view(torch.uint8))
    assert torch.equal(ctx_nan_s, ctx_s)

    dec_nan = torch.empty_like(dec_out)
    gen_op(bank_nan, q, idx, lens, bmm1, bmm2, sinks, dec_nan)
    torch.cuda.synchronize()
    assert dec_nan.isfinite().all()
    assert torch.equal(dec_nan.view(torch.int16), dec_out.view(torch.int16))

    # One-key large-logit invariant + sink=90 subnormal-gain preservation (BF16 & MXFP8 vs FP64)
    # + large common logit/sink offset.
    q_big = torch.full((1, HEADS, DIM), 448.0, device="cuda", dtype=torch.float8_e4m3fn)
    bank_big = torch.zeros((4, DIM), device="cuda", dtype=torch.float8_e4m3fn)
    bank_big[1, :502] = 448.0
    bank_big[1, 502:] = 416.0
    idx1 = torch.ones((1, 1), device="cuda", dtype=torch.int32)
    lens1 = torch.ones((1,), device="cuda", dtype=torch.int32)
    out1 = torch.empty((1, HEADS, DIM), device="cuda", dtype=torch.bfloat16)
    gen_op(bank_big, q_big, idx1, lens1, bmm1, bmm2, None, out1)

    q_zero = torch.zeros_like(q_big)
    bank_v448 = torch.zeros((4, DIM), device="cuda", dtype=torch.float8_e4m3fn)
    bank_v448[1].fill_(448.0)
    bmm1_unit = torch.tensor([1.0, 1.4426950408889634], device="cuda", dtype=torch.float32)
    sinks_90 = torch.full((HEADS,), 90.0, device="cuda", dtype=torch.float32)
    out_s90 = torch.empty_like(out1)
    mx_s90 = torch.empty((8, 1, 4096), device="cuda", dtype=torch.float8_e4m3fn)
    sf_s90 = torch.empty((8 * 128 * 128,), device="cuda", dtype=torch.uint8)
    gen_op(bank_v448, q_zero, idx1, lens1, bmm1_unit, bmm2, sinks_90, out_s90)
    gen_op(bank_v448, q_zero, idx1, lens1, bmm1_unit, bmm2, sinks_90, mx_s90, sf_s90, pos[:1], cs)
    # Large common logit/sink offset: logit = 1000.0, sink = 1090.0 -> same gap -90.
    q_off = torch.zeros_like(q_big)
    q_off[:, :, 0] = 2.0
    bank_off = bank_v448.clone()
    bank_off[1, 0] = 448.0
    bmm1_off = torch.tensor(
        [1000.0 / 896.0, (1000.0 / 896.0) * 1.4426950408889634], device="cuda", dtype=torch.float32
    )
    sinks_1090 = torch.full((HEADS,), 1090.0, device="cuda", dtype=torch.float32)
    out_s1090 = torch.empty_like(out1)
    gen_op(bank_off, q_off, idx1, lens1, bmm1_off, bmm2, sinks_1090, out_s1090)
    # Huge bmm2 (2^100) + sink = 200*ln(2) -> combines bmm2 exponent with sink gap before exp2Approx (~2^-100).
    bank_v1 = torch.zeros((4, DIM), device="cuda", dtype=torch.float8_e4m3fn)
    bank_v1[1].fill_(1.0)
    bmm2_100 = torch.tensor([2.0**100], device="cuda", dtype=torch.float32)
    sinks_200ln2 = torch.full((HEADS,), 200.0 * math.log(2.0), device="cuda", dtype=torch.float32)
    out_b2_100 = torch.empty_like(out1)
    gen_op(bank_v1, q_zero, idx1, lens1, bmm1_unit, bmm2_100, sinks_200ln2, out_b2_100)
    # Negative bmm2 (-1.0) + sink=75 on max_keys width (exercises both Swa2Epi and HalfRing) with BF16 & MXFP8:
    # boosted oMax must keep |oScale| so non-RoPE blocks get UE8M0 scale byte 19 and E4M3 -384 (0xFC).
    idx_w = torch.ones((1, max_keys), device="cuda", dtype=torch.int32)
    bmm2_neg1 = torch.tensor([-1.0], device="cuda", dtype=torch.float32)
    sinks_75 = torch.full((HEADS,), 75.0, device="cuda", dtype=torch.float32)
    out_s75_neg = torch.empty_like(out1)
    mx_s75_neg = torch.empty_like(mx_s90)
    sf_s75_neg = torch.empty_like(sf_s90)
    gen_op(bank_v448, q_zero, idx_w, lens1, bmm1_unit, bmm2_neg1, sinks_75, out_s75_neg)
    gen_op(
        bank_v448,
        q_zero,
        idx_w,
        lens1,
        bmm1_unit,
        bmm2_neg1,
        sinks_75,
        mx_s75_neg,
        sf_s75_neg,
        pos[:1],
        cs,
    )
    # Observable SM103 vs legacy context dispatch check on swa128: with sink=90 and bmm2=2^110,
    # SM103 produces ~4.76e-4 (>> 1e-12 FP8 scale floor) while legacy BF16-Q overflows exp2 to 0.
    # Initialize outputs & scales with sentinels so a silent no-op write cannot pass.
    bmm2_110 = torch.tensor([2.0**110], device="cuda", dtype=torch.float32)
    ctx_s90_fp8 = torch.full((8, 1, 4096), 0x5A, device="cuda", dtype=torch.uint8).view(
        torch.float8_e4m3fn
    )
    ctx_s90_s = torch.full((8, 32, 4), -1.0, device="cuda", dtype=torch.float32)
    leg_s90_fp8 = torch.full_like(ctx_s90_fp8.view(torch.uint8), 0x5A).view(torch.float8_e4m3fn)
    leg_s90_s = torch.full_like(ctx_s90_s, -1.0)
    ctx_op(
        bank_v448,
        q_zero,
        None,
        idx1,
        lens1,
        bmm1_unit,
        bmm2_110,
        sinks_90,
        ctx_s90_fp8,
        ctx_s90_s,
        pos[:1],
        cs,
    )
    ctx_op(
        bank_v448,
        q_zero.to(torch.bfloat16),
        unit,
        idx1,
        lens1,
        bmm1_unit,
        bmm2_110,
        sinks_90,
        leg_s90_fp8,
        leg_s90_s,
        pos[:1],
        cs,
    )
    # Disjoint interleaved FP8 view ([2, 3, 16384] with strides [49152, 32768, 1]) must succeed,
    # while an overlapping FP8 view ([2, 3, 16384] with strides [40960, 32768, 1]) must be rejected.
    ilv_buf = torch.full((131072,), 0x5A, device="cuda", dtype=torch.uint8).view(
        torch.float8_e4m3fn
    )
    ilv_view = ilv_buf.as_strided((2, 3, 16384), (49152, 32768, 1))
    ilv_s = torch.full((2, 128, 4), -1.0, device="cuda", dtype=torch.float32)
    ilv_ref = torch.empty((2, 3, 16384), device="cuda", dtype=torch.float8_e4m3fn)
    ilv_ref_s = torch.full_like(ilv_s, -1.0)
    ctx_op(bank, q[:3], None, idx[:3], lens[:3], bmm1, bmm2, sinks, ilv_view, ilv_s, pos[:3], cs)
    ctx_op(bank, q[:3], None, idx[:3], lens[:3], bmm1, bmm2, sinks, ilv_ref, ilv_ref_s, pos[:3], cs)

    # Negative logit scale bmm1=[-ln(2), -1] across 2, 65 and 129 live keys (both reduction boundaries).
    # Give key 1 a distinct V=-16 on channels 1..511 (score still 0 via ch 0) so dropping key 128 unambiguously fails.
    bmm1_neg = torch.tensor([-math.log(2.0), -1.0], device="cuda", dtype=torch.float32)
    q_neg = torch.zeros((1, HEADS, DIM), device="cuda", dtype=torch.float8_e4m3fn)
    q_neg[:, :, 0] = 1.0
    bank_neg = torch.zeros((4, DIM), device="cuda", dtype=torch.float8_e4m3fn)
    bank_neg[1, 0] = 0.0
    bank_neg[1, 1:] = -16.0
    bank_neg[2, :] = 1.0
    neg_outs = {}
    for k_live in (2, 65, 129):
        if k_live > max_keys:
            continue
        idx_neg = torch.full((1, max_keys), 2, device="cuda", dtype=torch.int32)
        idx_neg[0, k_live - 1] = 1  # Place raw minimum 0.0 at the last live key across boundaries.
        len_neg = torch.tensor([k_live], device="cuda", dtype=torch.int32)
        out_neg = torch.empty((1, HEADS, DIM), device="cuda", dtype=torch.bfloat16)
        gen_op(bank_neg, q_neg, idx_neg, len_neg, bmm1_neg, bmm2, None, out_neg)
        neg_outs[k_live] = out_neg

    # Out-of-bounds RoPE positions must match explicit row-0 rotation bitwise on BOTH gen_op and legacy BF16-Q ctx_op.
    oob_pos = pos.clone()
    oob_pos[0], oob_pos[1] = -5, tokens + 100
    zero_pos = pos.clone()
    zero_pos[0], zero_pos[1] = 0, 0
    mx_oob, mx_oob_s = torch.empty_like(mx_out), torch.empty_like(mx_s)
    mx_z0, mx_z0_s = torch.empty_like(mx_out), torch.empty_like(mx_s)
    gen_op(bank, q, idx, dec_lens, bmm1, bmm2, sinks, mx_oob, mx_oob_s, oob_pos, cs, False)
    gen_op(bank, q, idx, dec_lens, bmm1, bmm2, sinks, mx_z0, mx_z0_s, zero_pos, cs, False)
    leg_oob_fp8, leg_oob_s = torch.empty_like(ref_fp8), torch.empty_like(ref_s)
    leg_z0_fp8, leg_z0_s = torch.empty_like(ref_fp8), torch.empty_like(ref_s)
    ctx_op(bank, q_ref, unit, idx, lens, bmm1, bmm2, sinks, leg_oob_fp8, leg_oob_s, oob_pos, cs)
    ctx_op(bank, q_ref, unit, idx, lens, bmm1, bmm2, sinks, leg_z0_fp8, leg_z0_s, zero_pos, cs)
    torch.cuda.synchronize()

    assert torch.allclose(out1[0, 0].float(), bank_big[1].float(), atol=1.0, rtol=1e-3)
    exp_s90_val = 448.0 / (1.0 + math.exp(90.0))
    exp_s90_bf16 = torch.full_like(out_s90, exp_s90_val, dtype=torch.bfloat16)
    assert torch.equal(out_s90.view(torch.int16), exp_s90_bf16.view(torch.int16))
    assert torch.equal(out_s1090.view(torch.int16), exp_s90_bf16.view(torch.int16))
    exp_s90_fp8, exp_s90_sf = inverse_rope_mxfp8(exp_s90_bf16.flatten(1), pos[:1], cs, 8)
    assert torch.equal(mx_s90.view(torch.uint8), exp_s90_fp8.view(torch.uint8))
    assert torch.equal(sf_s90, exp_s90_sf)
    exp_b2_100 = torch.full_like(out_b2_100, 2.0**-100, dtype=torch.bfloat16)
    assert torch.equal(out_b2_100.view(torch.int16), exp_b2_100.view(torch.int16))
    exp_s75_neg = torch.full_like(
        out_s75_neg, -448.0 / (1.0 + math.exp(75.0)), dtype=torch.bfloat16
    )
    assert torch.equal(out_s75_neg.view(torch.int16), exp_s75_neg.view(torch.int16))
    exp_s75_fp8, exp_s75_sf = inverse_rope_mxfp8(exp_s75_neg.flatten(1), pos[:1], cs, 8)
    assert torch.equal(mx_s75_neg.view(torch.uint8), exp_s75_fp8.view(torch.uint8))
    assert torch.equal(sf_s75_neg, exp_s75_sf)
    # Pin non-RoPE blocks (channels 0..447 of each head) to scale byte 19 and E4M3 -384 (0xFC).
    assert (mx_s75_neg.view(torch.uint8).view(8, 1, 8, DIM)[:, :, :, :448] == 0xFC).all()
    assert (sf_s75_neg.view(8, 32, 512)[:, :, :4].reshape(8, 8, 16)[:, :, :14] == 19).all()
    exp_ctx_s90 = 448.0 * (2.0**110) / (1.0 + math.exp(90.0))
    ctx_s90_deq = (
        ctx_s90_fp8.float().view(8, 1, 32, 128) * ctx_s90_s[:, :, :1].transpose(1, 2)[..., None]
    )
    assert (ctx_s90_s[:, :, 1:] == 0).all()
    assert torch.allclose(
        ctx_s90_deq, torch.full_like(ctx_s90_deq, exp_ctx_s90), rtol=0.1, atol=1e-6
    )
    assert (leg_s90_fp8.view(torch.uint8) == 0).all() and (leg_s90_s[:, :, 1:] == 0).all()
    assert torch.equal(ilv_view.view(torch.uint8), ilv_ref.view(torch.uint8))
    assert torch.equal(ilv_s, ilv_ref_s)
    ilv_covered = torch.zeros_like(ilv_buf.view(torch.uint8), dtype=torch.bool)
    ilv_covered.as_strided((2, 3, 16384), (49152, 32768, 1)).fill_(True)
    assert (ilv_buf.view(torch.uint8)[~ilv_covered] == 0x5A).all()
    ovl_view = ilv_buf.as_strided((2, 3, 16384), (40960, 32768, 1))
    with pytest.raises(RuntimeError, match="non-overlapping"):
        ctx_op(
            bank, q[:3], None, idx[:3], lens[:3], bmm1, bmm2, sinks, ovl_view, ilv_s, pos[:3], cs
        )

    for k_live, out_neg in neg_outs.items():
        # 1 key with score 0 (weight 1, V=[0, -16...]) and (k_live-1) keys with score 1 (weight 0.5, V=1).
        exp_ch0 = (0.5 * (k_live - 1)) / (1.0 + 0.5 * (k_live - 1))
        exp_rest = (-16.0 + 0.5 * (k_live - 1)) / (1.0 + 0.5 * (k_live - 1))
        assert torch.allclose(
            out_neg[:, :, 0].float(),
            torch.tensor(exp_ch0, device="cuda", dtype=torch.bfloat16).float(),
            atol=4e-3,
            rtol=4e-3,
        )
        assert torch.allclose(
            out_neg[:, :, 1:].float(),
            torch.tensor(exp_rest, device="cuda", dtype=torch.bfloat16).float(),
            atol=4e-3,
            rtol=4e-3,
        )

    assert torch.equal(mx_oob.view(torch.uint8), mx_z0.view(torch.uint8))
    assert torch.equal(mx_oob_s, mx_z0_s)
    assert torch.equal(leg_oob_fp8.view(torch.uint8), leg_z0_fp8.view(torch.uint8))
    assert torch.equal(leg_oob_s, leg_z0_s)

    # Exercise gen_sparse_attention with padded BF16 (stride=32776): works natively, rejected cleanly
    # on CuTe fallback without overwriting output padding or mutating q, and rejects sink/projected_quant_q aliases.
    if max_keys <= 640:
        pad_buf = torch.full((tokens, HEADS * DIM + 8), 11.0, device="cuda", dtype=torch.bfloat16)
        pad_view = pad_buf[:, : HEADS * DIM].view(tokens, HEADS, DIM)
        fake_meta = SimpleNamespace(
            gen_fmha_bank=(bank, 0),
            prepared_indices=idx,
            prepared_lens=lens,
            mla_bmm1_scale=bmm1,
            mla_bmm2_scale=bmm2,
        )
        gen_fmha.gen_sparse_attention(q, fake_meta, sinks, pad_view)
        torch.cuda.synchronize()
        assert torch.equal(pad_view.view(torch.int16), dec_out.view(torch.int16))
        assert (pad_buf[:, HEADS * DIM :] == 11.0).all()

        # Verify backend._forward_gen_fmha rejects sink & projected_quant_q aliases BEFORE calling
        # sparse_attn_predict (so projected_quant_q cannot be rescaled in place), while a non-aliasing
        # control reaches sparse_attn_predict.
        packed_out = torch.empty((tokens, HEADS, DIM), device="cuda", dtype=torch.bfloat16)
        aliased_sinks = packed_out.view(torch.float32).reshape(-1)[:HEADS]
        aliased_proj_q = (
            packed_out.view(torch.uint8)
            .reshape(-1)[: tokens * HEADS * DIM]
            .view(torch.float8_e4m3fn)
            .view(tokens, HEADS, DIM)
        )
        clean_proj_q = q.clone()
        q_bf16_in = q.to(torch.bfloat16)
        fake_backend_meta = SimpleNamespace(
            num_tokens=tokens,
            gen_fmha_bank=(bank, 0),
            prepared_indices=idx,
            prepared_lens=lens,
            mla_bmm1_scale=bmm1,
            mla_bmm2_scale=bmm2,
        )
        backend_stub = SimpleNamespace(num_heads=HEADS)
        staging_calls = 0

        def _forbid_staging(*_a, **_kw):
            nonlocal staging_calls
            staging_calls += 1
            raise AssertionError("sparse_attn_predict must not run on aliased BF16 output")

        backend_stub.sparse_attn_predict = _forbid_staging
        args_sink_alias = SimpleNamespace(
            output=packed_out,
            attention_sinks=aliased_sinks,
            quant_q_buffer=q,
            sparse_backend_args=SimpleNamespace(state=None, projected_quant_q=clean_proj_q),
        )
        with pytest.raises(ValueError, match="alias"):
            csa2_backend.CSA2TrtllmAttention._forward_gen_fmha(
                backend_stub, q_bf16_in, fake_backend_meta, args_sink_alias
            )
        args_proj_alias = SimpleNamespace(
            output=packed_out,
            attention_sinks=sinks,
            quant_q_buffer=q,
            sparse_backend_args=SimpleNamespace(state=None, projected_quant_q=aliased_proj_q),
        )
        with pytest.raises(ValueError, match="alias"):
            csa2_backend.CSA2TrtllmAttention._forward_gen_fmha(
                backend_stub, q_bf16_in, fake_backend_meta, args_proj_alias
            )
        # Padded and misaligned BF16 outputs must also be rejected before staging runs.
        args_padded = SimpleNamespace(
            output=pad_view,
            attention_sinks=sinks,
            quant_q_buffer=q,
            sparse_backend_args=SimpleNamespace(state=None, projected_quant_q=clean_proj_q),
        )
        with pytest.raises(ValueError, match="packed contiguous BF16"):
            csa2_backend.CSA2TrtllmAttention._forward_gen_fmha(
                backend_stub, q_bf16_in, fake_backend_meta, args_padded
            )
        misaligned_buf = torch.empty(
            (tokens * HEADS * DIM + 1,), device="cuda", dtype=torch.bfloat16
        )
        misaligned_out = misaligned_buf[1:].view(tokens, HEADS, DIM)
        args_misaligned = SimpleNamespace(
            output=misaligned_out,
            attention_sinks=sinks,
            quant_q_buffer=q,
            sparse_backend_args=SimpleNamespace(state=None, projected_quant_q=clean_proj_q),
        )
        with pytest.raises(ValueError, match="16-byte aligned"):
            csa2_backend.CSA2TrtllmAttention._forward_gen_fmha(
                backend_stub, q_bf16_in, fake_backend_meta, args_misaligned
            )
        assert staging_calls == 0

        # Non-aliasing control reaches sparse_attn_predict.
        def _record_staging(*_a, **_kw):
            nonlocal staging_calls
            staging_calls += 1
            raise StopIteration("reached_staging")

        backend_stub.sparse_attn_predict = _record_staging
        args_ok = SimpleNamespace(
            output=packed_out,
            attention_sinks=sinks,
            quant_q_buffer=q,
            sparse_backend_args=SimpleNamespace(state=None, projected_quant_q=clean_proj_q),
        )
        with pytest.raises(StopIteration, match="reached_staging"):
            csa2_backend.CSA2TrtllmAttention._forward_gen_fmha(
                backend_stub, q_bf16_in, fake_backend_meta, args_ok
            )
        assert staging_calls == 1

        pad_before = pad_buf.clone()
        q_before = q.clone()
        from tensorrt_llm._torch.attention.kernels.blackwell.sparse_mla import launch_gb300

        cute_calls = 0

        def _forbid_cute(*_a, **_kw):
            nonlocal cute_calls
            cute_calls += 1
            raise AssertionError("invalid operand must fail closed instead of falling back to CuTe")

        empty_rope = torch.empty((0, 64), device="cuda", dtype=torch.float32)
        neg_sinks = sinks._neg_view()
        assert neg_sinks.is_neg()
        strided_lens = torch.stack([lens, lens], dim=1)[:, 0]
        strided_lens_meta = SimpleNamespace(
            gen_fmha_bank=(bank, 0),
            prepared_indices=idx,
            prepared_lens=strided_lens,
            mla_bmm1_scale=bmm1,
            mla_bmm2_scale=bmm2,
        )
        with monkeypatch.context() as mp:
            mp.setattr(launch_gb300, "sparse_mla_attention_gb300", _forbid_cute)
            # Invalid operands on SM103 must fail closed in C++ TORCH_CHECK without touching CuTe.
            with pytest.raises(RuntimeError):
                gen_fmha.gen_sparse_attention(
                    q, fake_meta, sinks, None, (mx_out, mx_s, pos, empty_rope)
                )
            with pytest.raises(ValueError, match="CUDA"):
                gen_fmha.gen_sparse_attention(q, fake_meta, sinks.cpu(), packed_out)
            with pytest.raises(RuntimeError):
                gen_fmha.gen_sparse_attention(q, fake_meta, sinks.to(torch.bfloat16), packed_out)
            with pytest.raises(RuntimeError):
                gen_fmha.gen_sparse_attention(q, strided_lens_meta, sinks, packed_out)
            with pytest.raises(RuntimeError, match="alias"):
                gen_fmha.gen_sparse_attention(
                    q, fake_meta, sinks, None, (q.view(8, tokens, 4096), mx_s, pos, cs)
                )

            # 16B-only out_fp8 aliasing q falls back to CuTe dispatch, where fallback validation
            # must reject it before launching CuTe.
            q_alias_buf = torch.empty(tokens * HEADS * DIM + 32, device="cuda", dtype=torch.uint8)
            q_alias_q = (
                q_alias_buf[: tokens * HEADS * DIM]
                .view(torch.float8_e4m3fn)
                .view(tokens, HEADS, DIM)
            )
            out_fp8_16b_alias = (
                q_alias_buf[16 : 16 + tokens * HEADS * DIM]
                .view(torch.float8_e4m3fn)
                .view(8, tokens, 4096)
            )
            assert out_fp8_16b_alias.data_ptr() % 32 == 16
            with pytest.raises(ValueError, match="alias"):
                gen_fmha.gen_sparse_attention(
                    q_alias_q, fake_meta, sinks, None, (out_fp8_16b_alias, mx_s, pos, cs)
                )

            # Pure CuTe fallback must also reject padded BF16, empty rope_table, negated/CPU sinks,
            # strided lens, and aliased MXFP8 outputs without launching CuTe.
            mp.setattr(gen_fmha, "sm103_engine_supported", lambda _dev: False)
            with pytest.raises(ValueError, match="packed contiguous BF16"):
                gen_fmha.validate_gen_fmha_output(
                    q, tokens, HEADS, pad_view, fake_meta, sinks=sinks
                )
            with pytest.raises(ValueError, match="packed contiguous BF16"):
                gen_fmha.gen_sparse_attention(q, fake_meta, sinks, pad_view)
            with pytest.raises(ValueError, match="rope_table"):
                gen_fmha.gen_sparse_attention(
                    q, fake_meta, sinks, None, (mx_out, mx_s, pos, empty_rope)
                )
            with pytest.raises(ValueError, match="sinks"):
                gen_fmha.gen_sparse_attention(q, fake_meta, neg_sinks, packed_out)
            with pytest.raises(ValueError, match="sinks"):
                gen_fmha.gen_sparse_attention(q, fake_meta, sinks.cpu(), packed_out)
            with pytest.raises(ValueError, match="lengths"):
                gen_fmha.gen_sparse_attention(q, strided_lens_meta, sinks, packed_out)
            with pytest.raises(ValueError, match="alias"):
                gen_fmha.gen_sparse_attention(
                    q, fake_meta, sinks, None, (q.view(8, tokens, 4096), mx_s, pos, cs)
                )
            assert cute_calls == 0
            assert torch.equal(pad_buf.view(torch.int16), pad_before.view(torch.int16))
            assert torch.equal(q.view(torch.uint8), q_before.view(torch.uint8))

        # Valid 16B-only out_fp8 and 4B-only rope_table still dispatch cleanly to CuTe on SM103.
        def _record_cute(*_a, **_kw):
            nonlocal cute_calls
            cute_calls += 1

        with monkeypatch.context() as mp:
            mp.setattr(launch_gb300, "sparse_mla_attention_gb300", _record_cute)
            out_fp8_16b = (
                torch.empty(tokens * HEADS * DIM + 32, device="cuda", dtype=torch.uint8)[
                    16 : 16 + tokens * HEADS * DIM
                ]
                .view(torch.float8_e4m3fn)
                .view(8, tokens, 4096)
            )
            cs_4b = torch.empty(max(cs.numel() + 1, 128), device="cuda", dtype=torch.float32)[
                1 : 1 + cs.numel()
            ].view_as(cs)
            assert out_fp8_16b.data_ptr() % 32 == 16 and cs_4b.data_ptr() % 16 == 4
            gen_fmha.gen_sparse_attention(q, fake_meta, sinks, None, (out_fp8_16b, mx_s, pos, cs))
            gen_fmha.gen_sparse_attention(q, fake_meta, sinks, None, (mx_out, mx_s, pos, cs_4b))
            assert cute_calls == 2

    # Non-writable zero-stride output, aliased output, and empty rope_cos_sin must be rejected.
    with pytest.raises(RuntimeError):
        gen_op(
            bank,
            q,
            idx,
            lens,
            bmm1,
            bmm2,
            sinks,
            torch.empty((1, HEADS, DIM), device="cuda", dtype=torch.bfloat16).expand(
                tokens, HEADS, DIM
            ),
        )
    with pytest.raises(RuntimeError):
        gen_op(
            bank,
            q,
            idx,
            lens,
            bmm1,
            bmm2,
            sinks,
            mx_out,
            mx_s,
            pos,
            torch.empty((0, 64), device="cuda", dtype=torch.float32),
            False,
        )
    with pytest.raises(RuntimeError, match="alias"):
        gen_op(
            bank, q, idx, dec_lens, bmm1, bmm2, sinks, q.view(8, tokens, 4096), mx_s, pos, cs, False
        )

    cg_fp8, cg_s = torch.empty_like(ctx_fp8), torch.empty_like(ctx_s)
    cg_dec, cg_mx, cg_mx_s = (
        torch.empty_like(dec_out),
        torch.empty_like(mx_out),
        torch.empty_like(mx_s),
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        ctx_op(bank, q, None, idx, lens, bmm1, bmm2, sinks, cg_fp8, cg_s, pos, cs)
        gen_op(bank, q, idx, lens, bmm1, bmm2, sinks, cg_dec)
        gen_op(bank, q, idx, dec_lens, bmm1, bmm2, sinks, cg_mx, cg_mx_s, pos, cs, True)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(cg_fp8.view(torch.uint8), ctx_fp8.view(torch.uint8)) and torch.equal(
        cg_s, ctx_s
    )
    assert torch.equal(cg_dec.view(torch.int16), dec_out.view(torch.int16))
    assert torch.equal(cg_mx.view(torch.uint8), mx_out.view(torch.uint8)) and torch.equal(
        cg_mx_s, mx_s
    )


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or not gen_fmha.gen_fmha_device_supported(torch.cuda.current_device()),
    reason="SM103 exact-softmax Sparse MLA engine required",
)
@torch.inference_mode()
def test_sm103_gen_fmha_high_batch_queue_wrap_concurrent_and_pdl_graph() -> None:
    """Verify queue-wrap deadlock freedom (empty runs >= 16 with live tail on the SAME CTA 0),
    concurrent multi-stream BF16+MXFP8 launches, all-empty batches, and high-batch PDL CUDA Graph."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2.projection import inverse_rope_mxfp8

    gen_op = torch.ops.trtllm.csa2_sparse_gen_fmha
    ctx_op = torch.ops.trtllm.csa2_sparse_context
    unit = torch.ones(1, device="cuda", dtype=torch.float32)
    sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count

    # 1. Empty-run coverage on CTA 0:
    #    - 10w non-wrapping case (3*sms < 1536): CTA 0 processes live item 0, empty item 1, live item 2.
    #    - 12w queue-wrap case (22*sms >= 1536): CTA 0 processes live item 0, 19 empty items (wrapping
    #      tokEmpty[16]), and live tail item 20.
    for tokens, tail_tok in ((3 * sms, 2 * sms), (22 * sms, 20 * sms)):
        bank, q, idx, lens, bmm1, bmm2, sinks = _sm103_exact_inputs(tokens, 256, 700 + tokens)
        lens.zero_()
        lens[0] = 64
        lens[tail_tok] = 192
        out = torch.full((tokens, HEADS, DIM), 7.0, device="cuda", dtype=torch.bfloat16)
        gen_op(bank, q, idx, lens, bmm1, bmm2, sinks, out)
        torch.cuda.synchronize()
        ref0 = torch.empty((1, HEADS, DIM), device="cuda", dtype=torch.bfloat16)
        ref_tail = torch.empty_like(ref0)
        ctx_op(bank, q[:1].to(torch.bfloat16), unit, idx[:1], lens[:1], bmm1, bmm2, sinks, ref0)
        ctx_op(
            bank,
            q[tail_tok : tail_tok + 1].to(torch.bfloat16),
            unit,
            idx[tail_tok : tail_tok + 1],
            lens[tail_tok : tail_tok + 1],
            bmm1,
            bmm2,
            sinks,
            ref_tail,
        )
        torch.cuda.synchronize()
        assert (
            _snr_db(out[:1], ref0) > 80.0 and _snr_db(out[tail_tok : tail_tok + 1], ref_tail) > 80.0
        )
        assert (out[1:tail_tok] == 0).all()
        if tail_tok + 1 < tokens:
            assert (out[tail_tok + 1 :] == 0).all()

    # 2. Concurrent overlapping 12w BF16 + MXFP8 launches on separate streams + all-empty batch.
    tokens = 1600
    bank, q, idx, lens, bmm1, bmm2, sinks = _sm103_exact_inputs(tokens, 640, 707)
    lens[::5] = 0
    pos = torch.arange(tokens, device="cuda", dtype=torch.int32)
    ang = pos.float()[:, None] / (
        10000.0 ** (torch.arange(0, 64, 2, device="cuda", dtype=torch.float32) / 64.0)
    )
    cs = torch.cat((ang.cos(), ang.sin()), dim=1).contiguous()
    sf_rows = ((tokens + 127) // 128) * 128
    out_bf16 = torch.full((tokens, HEADS, DIM), 3.0, device="cuda", dtype=torch.bfloat16)
    out_mx = torch.full((8, tokens, 4096), 0x5A, device="cuda", dtype=torch.uint8).view(
        torch.float8_e4m3fn
    )
    out_mx_s = torch.full((8 * sf_rows * 128,), 0xFF, device="cuda", dtype=torch.uint8)
    out_empty = torch.full_like(out_bf16, 9.0)
    s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
    torch.cuda.synchronize()
    with torch.cuda.stream(s1):
        gen_op(bank, q, idx, lens, bmm1, bmm2, sinks, out_bf16, None, None, None, True)
    with torch.cuda.stream(s2):
        gen_op(bank, q, idx, lens, bmm1, bmm2, sinks, out_mx, out_mx_s, pos, cs, True)
    torch.cuda.synchronize()
    gen_op(bank, q, idx, torch.zeros_like(lens), bmm1, bmm2, sinks, out_empty)
    torch.cuda.synchronize()
    assert (out_bf16[::5] == 0).all() and (out_empty == 0).all()
    exp_fp8, exp_sf = inverse_rope_mxfp8(out_bf16.flatten(1), pos, cs, 8)
    nz = lens > 0
    assert torch.equal(out_mx[:, nz].view(torch.uint8), exp_fp8[:, nz].view(torch.uint8))
    assert (out_mx[:, ~nz].view(torch.uint8) == 0).all() and torch.equal(out_mx_s, exp_sf)

    # 3. High-batch (12w) PDL CUDA Graph replay with in-graph input copies and mutated replays
    #    (real early-releasing staging producer -> PDL gen_fmha graph capture is covered end-to-end
    #    by test_ratio2_group_large_decode_on_gen_fmha above).
    cg_out = torch.full_like(out_bf16, 5.0)
    cg_lens_src = lens.clone()
    cg_q_src = q.clone()
    cg_lens_work = torch.zeros_like(lens)
    cg_q_work = torch.zeros_like(q)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        cg_q_work.copy_(cg_q_src)
        cg_lens_work.copy_(cg_lens_src)
        gen_op(
            bank, cg_q_work, idx, cg_lens_work, bmm1, bmm2, sinks, cg_out, None, None, None, True
        )
    cg_lens_src.copy_(
        torch.where((torch.arange(tokens, device="cuda") % 3) == 0, 0, 320).to(torch.int32)
    )
    cg_q_src.copy_((cg_q_src.float() * 0.5).to(torch.float8_e4m3fn))
    graph.replay()
    eager_out = torch.empty_like(cg_out)
    gen_op(bank, cg_q_src, idx, cg_lens_src, bmm1, bmm2, sinks, eager_out, None, None, None, True)
    torch.cuda.synchronize()
    assert torch.equal(cg_out.view(torch.int16), eager_out.view(torch.int16))
