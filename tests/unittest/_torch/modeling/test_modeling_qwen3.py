# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch as mock_patch

import pytest
import torch
from transformers import Qwen3Config
from transformers import Qwen3ForCausalLM as HFQwen3ForCausalLM

from tensorrt_llm._torch.attention.backends.fmha.last_query import LastQueryAttention
from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.models._qwen3_prefill import (
    _grouped_down_projection,
    _plain_bf16_projection,
    _project_kv_prefix,
    _use_qwen3_8b_projections,
)
from tensorrt_llm._torch.models.modeling_qwen3 import Qwen3DecoderLayer, Qwen3ForCausalLM
from tensorrt_llm._torch.models.modeling_utils import get_registered_model_class
from tensorrt_llm._utils import get_sm_version, is_blackwell_datacenter


@pytest.mark.cpu_only
@torch.inference_mode()
def test_qwen3_last_layer_projection_layouts() -> None:
    # Small integers keep every dot product exactly representable in BF16.
    rng = torch.Generator(device="cpu").manual_seed(17)

    def values(rows: int, width: int) -> torch.Tensor:
        return torch.randint(
            -2, 3, (rows, width), device="cpu", generator=rng, dtype=torch.bfloat16
        )

    x = values(7, 16)
    qkv = values(24, 16)
    dense = x @ qkv.T
    for prefix in (5, 7):
        expected = dense.clone()
        expected[:prefix, :16].zero_()
        actual = _project_kv_prefix(x, qkv, prefix, query_width=16)
        assert actual.is_contiguous()
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    # Several rows per group expose incorrect output strides or group ordering.
    down = values(384, 16)
    actual = _grouped_down_projection(x, down)
    assert actual.is_contiguous()
    torch.testing.assert_close(actual, x @ down.T, atol=0, rtol=0)


def _models(monkeypatch, head_dim):
    config = Qwen3Config(
        architectures=["Qwen3ForCausalLM"],
        vocab_size=64,
        hidden_size=2 * head_dim,
        intermediate_size=4 * head_dim,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=head_dim,
        max_position_embeddings=64,
        rope_scaling=None,
        attention_bias=False,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        tie_word_embeddings=False,
        torch_dtype=torch.bfloat16,
    )
    model_class = get_registered_model_class("Qwen3ForCausalLM")
    assert model_class is Qwen3ForCausalLM

    monkeypatch.delenv("TLLM_FMHA_LIBS", raising=False)
    monkeypatch.setenv("TRTLLM_QWEN3_LAST_ROWS", "1")
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(42)
        reference = HFQwen3ForCausalLM(config)
        # pyrefly: ignore [missing-argument]
        reference = reference.to(device="cuda", dtype=torch.bfloat16).eval()
        model = (
            model_class(
                ModelConfig(
                    pretrained_config=config,
                    attn_backend="TRTLLM",
                    max_seq_len=64,
                    max_num_tokens=256,
                )
            )
            .cuda()
            .eval()
        )
        model.load_weights(reference.state_dict())

    assert isinstance(model, Qwen3ForCausalLM)
    assert len(model.model.layers) == 2
    assert all(isinstance(layer, Qwen3DecoderLayer) for layer in model.model.layers)

    return model, reference


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@torch.inference_mode()
def test_qwen3_for_causal_lm_forward(monkeypatch) -> None:
    model, reference = _models(monkeypatch, head_dim=64)
    input_ids = torch.tensor([[1, 7, 11, 13], [1, 17, 19, 23]], device="cuda", dtype=torch.long)
    position_ids = torch.arange(4, device="cuda").repeat(2)
    metadata = TrtllmAttentionMetadata(
        max_num_requests=2,
        max_num_tokens=8,
        num_contexts=2,
        seq_lens=torch.tensor([4, 4], dtype=torch.int32),
        request_ids=[0, 1],
        position_ids=position_ids,
    )
    metadata.max_seq_len = 32
    metadata.prepare()

    actual_logits = model(
        attn_metadata=metadata,
        input_ids=input_ids.flatten(),
        position_ids=position_ids,
        return_context_logits=True,
    )
    reference_logits = reference(input_ids=input_ids, use_cache=False).logits.reshape(8, 64)

    assert actual_logits.shape == (8, 64)
    assert actual_logits.dtype == torch.float32
    assert torch.isfinite(actual_logits).all()
    torch.testing.assert_close(actual_logits, reference_logits.float(), atol=1e-2, rtol=2e-3)

    supported = get_sm_version() == 90 or is_blackwell_datacenter()
    assert model._last_rows_enabled == supported
    if supported:
        _check_last_row_selection(model, input_ids, actual_logits, monkeypatch)


def _check_last_row_selection(model, input_ids, actual_logits, monkeypatch) -> None:
    # Check unequal sequence lengths. The final MLP must read the same
    # rows that the logits processor would select after the final layer.
    model.lm_head.prepare_context_logits_workspace()
    flat_ids = input_ids.flatten().repeat(32)
    row_counts = []

    def record_rows(module, args) -> None:
        row_counts.append(args[0].shape[0])

    def run(lengths: list[int], full: bool = False) -> torch.Tensor:
        positions = torch.cat([torch.arange(n, device="cuda") for n in lengths])
        step = TrtllmAttentionMetadata(
            max_num_requests=4,
            max_num_tokens=256,
            num_contexts=len(lengths),
            seq_lens=torch.tensor(lengths, dtype=torch.int32),
            request_ids=list(range(len(lengths))),
            position_ids=positions,
        )
        step.max_seq_len = 64
        step.prepare()
        return model(
            attn_metadata=step,
            input_ids=flat_ids[: sum(lengths)],
            position_ids=positions,
            return_context_logits=full,
        )

    with model.model.layers[-1].mlp.register_forward_pre_hook(record_rows):
        scores = run([3, 5], full=True)
        packed = run([3, 5])
        single = run([3])
        monkeypatch.setattr(model, "_last_rows_enabled", False)
        baseline = run([3, 5])

    assert row_counts == [8, 2, 1, 8]
    torch.testing.assert_close(packed, baseline, atol=1e-2, rtol=2e-3)
    torch.testing.assert_close(packed, scores[[2, 7]], atol=1e-2, rtol=2e-3)
    torch.testing.assert_close(single, scores[2:3], atol=1e-2, rtol=2e-3)

    # Prefill the second sequence in two pieces. Decode it alongside
    # a new prompt and compare both rows with the full-context logits.
    with _paged_steps(model, batch_size=2) as (_, cached_step):
        monkeypatch.setattr(model, "_last_rows_enabled", True)
        with model.model.layers[-1].mlp.register_forward_pre_hook(record_rows):
            cached_step([1], [2], [0], [2], flat_ids[4:6], [0, 1])
            cached_step([1], [1], [2], [1], flat_ids[6:7], [2])
            mixed = cached_step(
                [0, 1], [4, 1], [0, 3], [4, 3], flat_ids[[0, 1, 2, 3, 7]], [0, 1, 2, 3, 3]
            )
        assert row_counts[-3:] == [1, 1, 2]
        torch.testing.assert_close(mixed, actual_logits[[3, 7]], atol=1e-2, rtol=2e-3)

    # The MLP can use padding internally. Only the retained logits can escape.
    for lengths, rows in (([64, 64], 2), ([64, 64, 1], 129), ([64] * 4, 192)):
        with model.model.layers[-1].mlp.register_forward_pre_hook(record_rows):
            compact = run(lengths)
        assert row_counts[-1] == rows
        scores = run(lengths, full=True)
        last = torch.tensor(lengths, device="cuda").cumsum(0) - 1
        torch.testing.assert_close(compact, scores[last], atol=1e-2, rtol=2e-3)


@contextmanager
def _paged_steps(model, batch_size):
    from tensorrt_llm._torch.attention.backends.interface import AttentionRuntimeFeatures
    from tensorrt_llm._torch.metadata import KVCacheParams
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from tensorrt_llm.bindings import DataType
    from tensorrt_llm.bindings.internal.batch_manager import CacheType
    from tensorrt_llm.llmapi.llm_args import KvCacheConfig
    from tensorrt_llm.mapping import Mapping

    cache = KVCacheManagerV2(
        KvCacheConfig(max_tokens=64 * batch_size, enable_block_reuse=False),
        CacheType.SELF,
        num_layers=2,
        num_kv_heads=1,
        head_dim=model.model_config.pretrained_config.head_dim,
        tokens_per_block=32,
        max_seq_len=64,
        max_batch_size=batch_size,
        mapping=Mapping(world_size=1, tp_size=1, rank=0),
        dtype=DataType.BF16,
    )

    def cached_step(
        reqs, lengths, cached, prompts, ids, positions, contexts=None, *, forward=model
    ):
        step = TrtllmAttentionMetadata(
            seq_lens=torch.tensor(lengths, dtype=torch.int32),
            num_contexts=1 if contexts is None else len(contexts),
            kv_cache_params=KVCacheParams(use_cache=True, num_cached_tokens_per_seq=cached),
            max_num_requests=batch_size,
            max_num_tokens=33,
            kv_cache_manager=cache,
            runtime_features=AttentionRuntimeFeatures(chunked_prefill=True),
            request_ids=reqs,
            prompt_lens=prompts,
        )
        step.prepare()
        return forward(
            attn_metadata=step,
            input_ids=ids,
            context_requests=contexts,
            position_ids=torch.tensor(positions, device="cuda", dtype=torch.int32),
        )

    requests = None
    try:
        requests = cache.add_dummy_requests(list(range(batch_size)), [33] * batch_size)
        assert requests is not None
        _clear_cache(cache)
        yield cache, cached_step
    finally:
        for request in requests or []:
            cache.free_resources(request)
        cache.shutdown()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize(
    ("unfinished", "hidden"),
    [(0, 2304), (2, 2304), (2, 257), (5, 2304)],
    ids=["all-active", "mixed", "scalar-copy", "all-unfinished"],
)
@torch.inference_mode()
def test_append_kv_select_last(unfinished: int, hidden: int) -> None:
    # Several chunks cross page boundaries. The last request appends one
    # decode token to a new page. Physical pages are deliberately shuffled.
    lengths = [19, 3, 18, 5, 1]
    cached = [14, 0, 16, 15, 32]
    pages = [[8, 1, 13], [9, 14, 2], [0, 6, 11], [4, 12, 3], [5, 10, 7]]
    block, heads, dim = 16, 8, 128
    width = 24 * dim
    rng = torch.Generator(device="cpu").manual_seed(42)

    def values(*shape):
        return torch.randn(*shape, device="cpu", dtype=torch.bfloat16, generator=rng)

    qkv = values(sum(lengths), width + 2 * heads * dim)
    residual = values(sum(lengths), hidden)
    expected = values(15, 2, heads, block, dim)
    pool = expected.cuda()

    # Build the CPU reference from each request's starting position. Compare
    # the entire pool, including the cached prefix and all unused slots.
    kv = qkv[:, width:].view(-1, 2, heads, dim)
    for chunk, start, table in zip(kv.split(lengths), cached, pages):
        for position, token_kv in enumerate(chunk, start):
            page, slot = divmod(position, block)
            expected[table[page], :, :, slot, :] = token_kv

    key = 2 * torch.tensor(pages, device="cuda", dtype=torch.int32)
    offsets = torch.stack((key, key + 1), dim=1)
    seq_lens = torch.tensor(lengths, device="cuda", dtype=torch.int32)
    kv_lens = seq_lens + torch.tensor(cached, device="cuda", dtype=torch.int32)
    query, kept = torch.ops.trtllm.append_kv_select_last(
        qkv.cuda(), residual.cuda(), pool, offsets, seq_lens, kv_lens, unfinished
    )

    def last_rows(tensor):
        return torch.stack([chunk[-1] for chunk in tensor.split(lengths)])[unfinished:]

    torch.testing.assert_close(pool.cpu(), expected, atol=0, rtol=0)
    torch.testing.assert_close(query.cpu(), last_rows(qkv[:, :width]), atol=0, rtol=0)
    torch.testing.assert_close(kept.cpu(), last_rows(residual), atol=0, rtol=0)


@pytest.mark.skipif(
    not torch.cuda.is_available() or (get_sm_version() != 90 and not is_blackwell_datacenter()),
    reason="The split prefill graph requires Hopper or a Blackwell data center GPU",
)
@torch.inference_mode()
def test_qwen3_unfinished_context_with_finished_context_and_decode(monkeypatch) -> None:
    model, _ = _models(monkeypatch, head_dim=128)
    ids = torch.tensor([1, 7, 11, 13, 1, 17, 19, 23], device="cuda")
    assert model._split_prefill_graph
    _check_projection_dispatch(model.model.layers[-1].self_attn, monkeypatch)
    with _paged_steps(model, batch_size=3) as (cache, step):
        _check_multiple_finishing_prompts(step, ids)
        _check_mixed_context_decode(model, cache, step, ids, monkeypatch)
        _check_unfinished_page(model, cache, step, ids)


def _check_projection_dispatch(attn, monkeypatch) -> None:
    # Check dispatch with the small model's real linear layer and no 8B weights.
    proj = attn.qkv_proj
    shape = (proj.out_features, proj.in_features)
    x = torch.empty((192, proj.in_features), device="cuda", dtype=torch.bfloat16)
    assert _plain_bf16_projection(proj, x, shape)
    with proj.register_forward_pre_hook(lambda *_: None):
        assert not _plain_bf16_projection(proj, x, shape)
    with proj.register_forward_hook(lambda *_: None):
        assert not _plain_bf16_projection(proj, x, shape)

    with monkeypatch.context() as patch:
        patch.setattr(attn, "layer_idx", 35)
        patch.setattr(attn.pretrained_config, "num_hidden_layers", 36)
        patch.setattr(attn.pretrained_config, "intermediate_size", 12288)
        patch.setattr(attn, "num_heads", 32)
        patch.setattr(attn, "num_key_value_heads", 8)
        x = torch.empty((8, 4096), device="cuda", dtype=torch.bfloat16)
        assert not _use_qwen3_8b_projections(attn, x, 255, 8)
        assert _use_qwen3_8b_projections(attn, x, 256, 8)
        assert not _use_qwen3_8b_projections(attn, x, 256, 9)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            assert not _use_qwen3_8b_projections(attn, x, 256, 8)


def _clear_cache(cache) -> None:
    for layer in range(2):
        cache.get_buffers(layer, kv_layout="HND").zero_()


def _context(request_id: int, size: int, final: bool) -> SimpleNamespace:
    return SimpleNamespace(
        py_request_id=request_id,
        context_current_position=0,
        context_chunk_size=size,
        is_last_context_chunk=final,
        is_dummy=False,
        py_return_context_logits=False,
    )


def _check_scheduler_descriptors(model, metadata, monkeypatch) -> None:
    # Each descriptor must match the packed batch, including the finishing prompt.
    requests = [_context(0, 2, False), _context(1, 3, True)]
    assert model._unfinished_prefix(metadata, requests) == 1
    # An explicit FMHA choice disables prepared queries for a mixed batch.
    with monkeypatch.context() as patch:
        patch.setenv("TLLM_FMHA_LIBS", "-trtllm_gen")
        attn = model.model.layers[-1].self_attn
        assert not LastQueryAttention().prepare(attn.attn, metadata)

    assert model._unfinished_prefix(metadata, requests[:1]) == 0
    for name, value in (
        ("is_dummy", True),
        ("py_return_context_logits", True),
        ("context_current_position", 1),
        ("context_chunk_size", 2),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(requests[1], name, value)
            assert model._unfinished_prefix(metadata, requests) == 0, name

    # A non-final chunk after a finishing prompt is not a packed prefix.
    requests[0].is_last_context_chunk = True
    requests[1].is_last_context_chunk = False
    assert model._unfinished_prefix(metadata, requests) == 0


@contextmanager
def _record_tail_inputs(model):
    last = model.model.layers[-1]
    counts = []
    projection_inputs = []
    head_inputs = []
    with (
        last.self_attn.o_proj.register_forward_pre_hook(
            lambda _, args: projection_inputs.append(args[0].clone())
        ),
        last.mlp.register_forward_pre_hook(lambda _, args: counts.append(args[0].shape[0])),
        model.lm_head.register_forward_pre_hook(lambda _, args: head_inputs.append(args[0])),
    ):
        yield counts, projection_inputs, head_inputs


def _check_mixed_context_decode(model, cache, step, ids, monkeypatch) -> None:
    last = model.model.layers[-1]

    def run(first_id):
        _clear_cache(cache)
        # Request 2 will decode while 0 starts a chunk and 1 finishes.
        step([2], [3], [0], [3], ids[4:7], [0, 1, 2])
        counts = []
        with last.mlp.register_forward_pre_hook(lambda _, args: counts.append(args[0].shape[0])):
            mixed = step(
                [0, 1, 2],
                [2, 3, 1],
                [0, 0, 3],
                [2, 3, 3],
                ids[[0, 1, 4, 5, 6, 7]],
                [0, 1, 0, 1, 2, 3],
                contexts=[_context(first_id, 2, False), _context(1, 3, True)],
            )
        kv = cache.get_buffers(last.layer_idx, kv_layout="HND").clone()
        # Both previous context requests now read the cache written above.
        continued = step([0, 1], [2, 1], [2, 3], [2, 3], ids[[2, 3, 7]], [2, 3, 3])
        return counts, mixed, kv, continued

    # A stale scheduler ID must fall back to selecting every request's last row.
    fallback_counts, fallback, expected_kv, expected_next = run(first_id=2)
    counts, mixed, kv, continued = run(first_id=0)
    assert fallback_counts == [3] and counts == [2]
    assert fallback[0].count_nonzero() and not mixed[0].count_nonzero()
    torch.testing.assert_close(kv, expected_kv, atol=0, rtol=0)
    torch.testing.assert_close(mixed[1:], fallback[1:], atol=1e-2, rtol=2e-3)
    torch.testing.assert_close(continued, expected_next, atol=0, rtol=0)

    # Replay one padded bucket with new chunk decisions for the same packed inputs.
    _clear_cache(cache)
    step([2], [3], [0], [3], ids[4:7], [0, 1, 2])
    inputs = step(
        [0, 1, 2],
        [2, 3, 1],
        [0, 0, 3],
        [2, 3, 3],
        ids[[0, 1, 4, 5, 6, 7, 0, 0]],
        [0, 1, 0, 1, 2, 3, 0, 0],
        contexts=[_context(0, 2, True), _context(1, 3, True)],
        forward=dict,
    )
    _check_scheduler_descriptors(model, inputs["attn_metadata"], monkeypatch)
    _check_chunk_replay(model, inputs, fallback, monkeypatch)
    torch.testing.assert_close(
        cache.get_buffers(last.layer_idx, kv_layout="HND"), expected_kv, atol=0, rtol=0
    )

    # A live pool resize invalidates the non-owning HND view. Simulate
    # its generation bump without depending on the platform's resize API.
    backend = last.self_attn.last_query
    previous_pool = backend._pool
    assert previous_pool is not None
    with monkeypatch.context() as patch:
        patch.setattr(cache, "pool_generation", cache.pool_generation + 1)
        _, refreshed, new_kv, _ = run(first_id=0)
    assert backend._pool is not previous_pool
    torch.testing.assert_close(new_kv, expected_kv, atol=0, rtol=0)
    torch.testing.assert_close(refreshed, mixed, atol=0, rtol=0)


def _check_multiple_finishing_prompts(step, ids) -> None:
    # Two finishing prompts have nonconsecutive last rows. Drop only the
    # unfinished prefix from the gather indices.
    contexts = [_context(0, 2, True), _context(1, 3, True), _context(2, 3, True)]
    prompts = ([0, 1, 2], [2, 3, 3], [0, 0, 0], [2, 3, 3], ids, [0, 1, 0, 1, 2, 0, 1, 2])
    complete = step(*prompts, contexts=contexts)
    contexts[0].is_last_context_chunk = False
    partial = step(*prompts, contexts=contexts)
    assert not partial[0].count_nonzero()
    torch.testing.assert_close(partial[1:], complete[1:], atol=1e-2, rtol=2e-3)


def _check_unfinished_page(model, cache, step, ids) -> None:
    last = model.model.layers[-1]

    # A whole unfinished page must populate the cache even when no
    # query survives. With a decode suffix, only its query survives.
    def full_page(with_decode, final):
        _clear_cache(cache)
        if with_decode:
            step([2], [3], [0], [3], ids[4:7], [0, 1, 2])
        with (
            mock_patch.object(
                torch.ops.trtllm,
                "append_kv_select_last",
                wraps=torch.ops.trtllm.append_kv_select_last,
            ) as append,
            _record_tail_inputs(model) as recorded,
        ):
            output = step(
                [0, 2] if with_decode else [0],
                [32, 1] if with_decode else [32],
                [0, 3] if with_decode else [0],
                [32, 3] if with_decode else [32],
                torch.cat([ids.repeat(4), ids[7:]]) if with_decode else ids.repeat(4),
                list(range(32)) + ([3] if with_decode else []),
                contexts=[_context(0, 32, final)],
            )
        counts, projection_inputs, head_inputs = recorded
        if final:
            append.assert_not_called()
        else:
            append.assert_called_once()
            # On Hopper, generation owns its KV write. Blackwell consumes a prepared query.
            appended = 33 if with_decode and is_blackwell_datacenter() else 32
            assert append.call_args.args[0].shape[0] == appended
            if with_decode:
                (padded,) = projection_inputs
                assert padded.shape[0] == (32 if get_sm_version() == 90 else 16)
                assert padded[0].count_nonzero() and not padded[1:].count_nonzero()
                (hidden,) = head_inputs
                assert hidden.shape[0] == 2 and not hidden[0].count_nonzero()
                assert hidden[1].count_nonzero()
            else:
                assert not projection_inputs and not head_inputs
        kv = cache.get_buffers(last.layer_idx, kv_layout="HND").clone()
        return counts, output, kv

    for with_decode in (False, True):
        _, expected, expected_kv = full_page(with_decode, final=True)
        counts, result, kv = full_page(with_decode, final=False)
        assert counts == ([1] if with_decode else [])
        assert result.shape == expected.shape and not result[0].count_nonzero()
        torch.testing.assert_close(result[1:], expected[1:], atol=1e-2, rtol=2e-3)
        torch.testing.assert_close(kv, expected_kv, atol=0, rtol=0)


def _check_chunk_replay(model, inputs, expected, monkeypatch) -> None:
    import weakref

    from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph_runner import BreakableCUDAGraphRunner
    from tensorrt_llm._torch.utils import model_extra_attrs

    runner = BreakableCUDAGraphRunner(model.model)
    metadata = inputs["attn_metadata"]
    bucket = inputs["input_ids"].shape[0]
    metadata.padded_num_tokens = bucket
    layer_idx = model.model.layers[-1].layer_idx
    pool = metadata.kv_cache_manager.get_buffers(layer_idx, kv_layout="HND")
    before_capture = pool.clone()
    attrs = dict(model.model_config.extra_attrs, attention_metadata=weakref.ref(metadata))

    def outer():
        return model(**inputs)

    def engine_forward():
        return runner.capture_model_body(outer) if runner.is_capturing else outer()

    try:
        with model_extra_attrs(attrs), monkeypatch.context() as patch:
            patch.setattr(model, "_last_rows_enabled", False)
            assert runner.capture(bucket, engine_forward)
            with _record_tail_inputs(model) as recorded:
                dense = runner.execute(bucket, outer)
                patch.setattr(model, "_last_rows_enabled", True)
                complete = runner.execute(bucket, outer)
                inputs["context_requests"][0].is_last_context_chunk = False
                inputs["return_context_logits"] = True
                full = runner.execute(bucket, outer)
                # Clear writes from capture and dense replay before checking native KV.
                pool.copy_(before_capture)
                inputs["return_context_logits"] = False
                mixed = runner.execute(bucket, outer)
            counts, projection_inputs, head_inputs = recorded
            assert [tensor.shape[0] for tensor in projection_inputs] == [6, 6, 6, 6]
            torch.testing.assert_close(projection_inputs[-1], projection_inputs[0], atol=0, rtol=0)
            assert counts == [6, 3, 6, 2]
            assert [tensor.shape[0] for tensor in head_inputs] == [3, 3, 6, 3]
            assert not head_inputs[-1][0].count_nonzero()
            torch.testing.assert_close(
                head_inputs[-1][1:], head_inputs[0][1:], atol=1e-2, rtol=2e-3
            )
            assert full.shape == (6, 64) and not mixed[0].count_nonzero()
            for output in (dense, complete, full[[1, 4, 5]]):
                torch.testing.assert_close(output, expected, atol=1e-2, rtol=2e-3)
            torch.testing.assert_close(mixed[1:], expected[1:], atol=1e-2, rtol=2e-3)
    finally:
        runner.clear()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_qwen3_last_rows_requires_one_output_per_sequence(monkeypatch) -> None:
    can_select = Qwen3ForCausalLM._can_select_last_rows
    metadata = TrtllmAttentionMetadata(
        max_num_requests=2,
        max_num_tokens=8,
        num_contexts=1,
        seq_lens=torch.tensor([4, 1], dtype=torch.int32),
        request_ids=[0, 1],
    )
    assert can_select(metadata)
    for name, value in (
        ("padded_num_tokens", 8),
        ("multi_item_part_lens", [[2, 2], [1]]),
        ("beam_width", 2),
        ("is_cuda_graph", True),
        ("use_spec_decoding", True),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(metadata, name, value)
            assert not can_select(metadata), name

    metadata.seq_lens_kv = torch.tensor([3, 2], dtype=torch.int32)
    assert metadata.is_cross
    assert not can_select(metadata)
    metadata.seq_lens_kv = None
    metadata.seq_lens = torch.tensor([4, 2], dtype=torch.int32)
    assert not can_select(metadata)
    metadata.seq_lens = torch.tensor([1, 1], dtype=torch.int32)
    assert not can_select(metadata)
    metadata.num_contexts = 0
    assert not can_select(metadata)


@pytest.mark.cpu_only
def test_qwen3_hopper_unknown_backend_uses_dense_output() -> None:
    # An unrecognized backend must own all KV writes. No CUDA append is valid here.
    qkv = torch.arange(12, dtype=torch.bfloat16).reshape(3, 4)
    residual = -qkv
    metadata = SimpleNamespace(
        num_ctx_tokens=2,
        num_contexts=1,
        num_generations=1,
        beam_width=1,
        kv_cache_manager=SimpleNamespace(max_attention_window_vec=[16]),
        cu_q_seqlens=None,
        cu_kv_seqlens=None,
    )

    def dense(q, k, v, md, forward_args):
        assert md is metadata and q is qkv and k is v is None
        assert forward_args.is_fused_qkv
        forward_args.output.copy_(q)
        return forward_args.output

    attn = SimpleNamespace(
        get_local_layer_idx=lambda md: 0,
        num_heads=1,
        head_dim=4,
        _fmha_manager=SimpleNamespace(select=lambda *args: object()),
        forward=dense,
    )
    output, kept = LastQueryAttention()._hopper_mixed(attn, metadata, qkv, residual)
    torch.testing.assert_close(output, qkv[2:])
    torch.testing.assert_close(kept, residual[2:])
