# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""End-to-end prompt_embeds tests on the PyTorch backend.

Rows taken from the checkpoint's own input embedding must reproduce the greedy
output of the equivalent token prompt exactly, whichever positions carry them.
"""

import asyncio
import gc
import json
import os
import uuid
import weakref
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import Iterator, List, Optional

import pytest
import torch
from safetensors import safe_open

import tensorrt_llm.llmapi.llm as llm_module
from tensorrt_llm import LLM
from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph_runner import BreakableCUDAGraphRunner
from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.runner import DecoderRunner
from tensorrt_llm.disaggregated_params import DisaggregatedParams, DisaggScheduleStyle
from tensorrt_llm.executor import RequestError
from tensorrt_llm.inputs.prompt_embeds import build_prompt_embeds
from tensorrt_llm.llmapi import (
    CacheTransceiverConfig,
    CapacitySchedulerPolicy,
    CudaGraphConfig,
    KvCacheConfig,
    MambaStateConfig,
    MTPDecodingConfig,
    SchedulerConfig,
    TorchCompileConfig,
)
from tensorrt_llm.sampling_params import SamplingParams

# isort: off
from .model_paths import get_model_path
# isort: on

# Module-scoped LLM instances keep their proxy threads across tests.
pytestmark = pytest.mark.threadleak(enabled=False)

QWEN3 = "Qwen3/Qwen3-0.6B"
QWEN3_5 = "Qwen3.5-4B"  # one MTP layer
TINYLLAMA = "llama-models-v2/TinyLlama-1.1B-Chat-v1.0"

PROMPTS = [
    "The capital of France is",
    "Write a haiku about the ocean. The waves",
    "In 1969, the first humans to walk on the moon were",
]
LONG_PROMPT = " ".join(
    f"Item {i} of the inventory is a {c} box."
    for i, c in enumerate(["red", "green", "blue", "yellow", "black", "white", "orange"] * 4)
)


def _greedy() -> SamplingParams:
    # Fresh per call: generate() fills in model-specific fields such as end_id.
    return SamplingParams(max_tokens=16, temperature=0.0)


def _run(llm: LLM, requests: list, salt: Optional[str] = None) -> List[List[int]]:
    """Generate greedily; a fresh salt keeps every prompt off cached blocks.

    Prefix hits change which kernels run the prompt, which can flip a greedy
    choice between otherwise identical requests.
    """
    outputs = llm.generate(requests, _greedy(), cache_salt=salt or uuid.uuid4().hex)
    return [list(o.outputs[0].token_ids) for o in outputs]


def _embedding_table(model_dir: str, key: str = "model.embed_tokens.weight") -> torch.Tensor:
    """Read the input embedding table ``key`` from the checkpoint."""
    for name in sorted(os.listdir(model_dir)):
        if not name.endswith(".safetensors"):
            continue
        with safe_open(os.path.join(model_dir, name), "pt") as f:
            if key in f.keys():
                return f.get_tensor(key)
    raise FileNotFoundError(f"no {key} under {model_dir}")


def _token_ids(llm: LLM, prompts: List[str]) -> List[List[int]]:
    return [llm.tokenizer.encode(p) for p in prompts]


def _placeholder_request(prompt_ids: List[int], mask: List[bool], table: torch.Tensor) -> dict:
    """Schedule id 0 at masked positions; only the supplied rows carry the prompt there."""
    return {
        "prompt_token_ids": [0 if m else t for t, m in zip(prompt_ids, mask)],
        "prompt_embeds": table[torch.tensor([t for t, m in zip(prompt_ids, mask) if m])],
        "prompt_embeds_mask": mask,
    }


def _max_paused_requests(llm: LLM) -> int:
    """Largest per-iteration paused-request count in the stats drained so far."""
    paused = 0
    for entry in llm.get_stats(timeout=2):
        stats = json.loads(entry) if isinstance(entry, str) else entry
        paused = max(paused, stats["inflightBatchingStats"]["numPausedRequests"])
    return paused


@pytest.fixture(scope="module")
def model_dir() -> str:
    # Engine paths do not depend on the architecture; test_matches_tokens_llama adds a second one.
    path = get_model_path(QWEN3)
    if not os.path.isdir(path):
        pytest.skip(f"{path} not found")
    return path


@pytest.fixture(scope="module")
def llm(model_dir: str) -> Iterator[LLM]:
    with LLM(
        model=model_dir,
        kv_cache_config=KvCacheConfig(free_gpu_memory_fraction=0.3, enable_block_reuse=True),
        max_batch_size=8,
    ) as instance:
        yield instance


@pytest.fixture(scope="module")
def table(model_dir: str) -> torch.Tensor:
    return _embedding_table(model_dir)


MASKS = {
    "prefix": lambda p, n: p < n // 2,
    "suffix": lambda p, n: p >= n // 2,
    "interleaved": lambda p, n: p % 3 != 0,
}


@pytest.mark.parametrize(
    "pattern, preprocess",
    [*((pattern, False) for pattern in ["whole", *MASKS]), ("interleaved", True)],
    ids=["whole", *MASKS, "interleaved_preprocessed"],
)
def test_matches_tokens(llm: LLM, table: torch.Tensor, pattern: str, preprocess: bool) -> None:
    _check_matches_tokens(llm, table, pattern, preprocess)


def test_matches_tokens_llama() -> None:
    model = get_model_path(TINYLLAMA)
    if not os.path.isdir(model):
        pytest.skip(f"{model} not found")
    with LLM(
        model=model, kv_cache_config=KvCacheConfig(free_gpu_memory_fraction=0.3), max_batch_size=8
    ) as llama:
        table = _embedding_table(model)
        for pattern in ["whole", *MASKS]:
            _check_matches_tokens(llama, table, pattern)


def _check_matches_tokens(
    llm: LLM, table: torch.Tensor, pattern: str, preprocess: bool = False
) -> None:
    # The last prompt stays plain, so every batch mixes embedding and token prompts.
    ids = _token_ids(llm, PROMPTS)
    expected = _run(llm, ids)
    if pattern == "whole":
        requests = [{"prompt_embeds": table[torch.tensor(i)]} for i in ids[:-1]]
    else:
        requests = [
            _placeholder_request(i, [MASKS[pattern](p, len(i)) for p in range(len(i))], table)
            for i in ids[:-1]
        ]
    requests.append(ids[-1])
    if preprocess:
        # preprocess() on worker threads, as in a thread-parallel pipeline.
        with ThreadPoolExecutor(max_workers=len(requests)) as pool:
            prepared = list(pool.map(llm.preprocess, requests))
        salt = uuid.uuid4().hex
        futures = [llm.generate_async(p, _greedy(), cache_salt=salt) for p in prepared]
        assert [list(f.result().outputs[0].token_ids) for f in futures] == expected
    else:
        assert _run(llm, requests) == expected


def test_reuse_scoped_to_embeddings(llm: LLM, table: torch.Tensor) -> None:
    ids = _token_ids(llm, [LONG_PROMPT])[0]
    other_ids = _token_ids(llm, [LONG_PROMPT.replace("box", "crate")])[0]
    n = min(len(ids), len(other_ids))
    ids, other_ids = ids[:n], other_ids[:n]
    assert ids != other_ids
    salt = uuid.uuid4().hex
    expected = _run(llm, [ids], salt)[0]
    expected_other = _run(llm, [other_ids], salt)[0]

    # Same placeholder ids as the cached `ids` prompt, different rows: must
    # not reuse that prompt's blocks.
    request = {
        "prompt_token_ids": ids,
        "prompt_embeds": table[torch.tensor(other_ids)],
    }
    first = llm.generate([request], _greedy(), cache_salt=salt)[0]
    assert list(first.outputs[0].token_ids) == expected_other
    assert first.cached_tokens == 0

    # Identical ids and rows reuse every full block, leaving a short final
    # context chunk whose position is an embedding.
    second = llm.generate([request], _greedy(), cache_salt=salt)[0]
    assert list(second.outputs[0].token_ids) == expected_other
    assert second.cached_tokens > 0

    # Same rows under different placeholder ids share keys only up to the
    # first differing id.
    other_placeholders = {**request, "prompt_token_ids": other_ids}
    first_diff = next(p for p, (a, b) in enumerate(zip(ids, other_ids)) if a != b)
    third = llm.generate([other_placeholders], _greedy(), cache_salt=salt)[0]
    assert third.cached_tokens <= first_diff

    # The plain prompt still reuses its own blocks and is unaffected.
    plain = llm.generate([ids], _greedy(), cache_salt=salt)[0]
    assert list(plain.outputs[0].token_ids) == expected
    assert plain.cached_tokens > 0


def test_reuse_shares_plain_prefix(llm: LLM, table: torch.Tensor) -> None:
    # Blocks before the first embedding row are keyed by token ids alone, so
    # they are shared with the plain prompt; later blocks still match only
    # identical rows.
    ids = _token_ids(llm, [LONG_PROMPT])[0]
    salt = uuid.uuid4().hex
    expected = _run(llm, [ids], salt)[0]
    first_embed = len(ids) // 2
    mask = [p >= first_embed for p in range(len(ids))]
    request = _placeholder_request(ids, mask, table)
    shared = llm.generate([request], _greedy(), cache_salt=salt)[0]
    assert list(shared.outputs[0].token_ids) == expected
    assert 0 < shared.cached_tokens <= first_embed
    again = llm.generate([request], _greedy(), cache_salt=salt)[0]
    assert list(again.outputs[0].token_ids) == expected
    assert again.cached_tokens > first_embed


@pytest.mark.post_merge
def test_v1_reuse_scoped_to_embeddings(model_dir: str, table: torch.Tensor) -> None:
    # V1 keys blocks by ids alone; the embedding identity joins the salt.
    with LLM(
        model=model_dir,
        kv_cache_config=KvCacheConfig(
            free_gpu_memory_fraction=0.3, enable_block_reuse=True, use_kv_cache_manager_v2=False
        ),
        max_batch_size=4,
    ) as v1:
        ids = _token_ids(v1, [LONG_PROMPT])[0]
        other_ids = _token_ids(v1, [LONG_PROMPT.replace("box", "crate")])[0]
        n = min(len(ids), len(other_ids))
        ids, other_ids = ids[:n], other_ids[:n]
        salt = uuid.uuid4().hex
        # Same placeholder ids and user salt, two row payloads.
        payloads = [(ids, _run(v1, [ids], salt)[0]), (other_ids, _run(v1, [other_ids])[0])]
        for repeat in (False, True):
            for rows, expected in payloads:
                request = {"prompt_token_ids": ids, "prompt_embeds": table[torch.tensor(rows)]}
                out = v1.generate([request], _greedy(), cache_salt=salt)[0]
                assert list(out.outputs[0].token_ids) == expected
                assert (out.cached_tokens > 0) == repeat


def test_reuse_with_embedding_final_token(llm: LLM, table: torch.Tensor) -> None:
    # A repeated short prompt is cached up to its last token; that one-token
    # final context must not run as a decode row, which embeds the placeholder.
    ids = _token_ids(llm, PROMPTS[1:2])[0]
    salt = uuid.uuid4().hex
    expected = _run(llm, [ids])[0]
    request = {"prompt_embeds": table[torch.tensor(ids)]}
    for repeat in range(3):
        out = llm.generate([request], _greedy(), cache_salt=salt)[0]
        assert list(out.outputs[0].token_ids) == expected
        assert out.cached_tokens == (len(ids) - 1 if repeat else 0)


def test_n_greater_than_one(llm: LLM, table: torch.Tensor, monkeypatch: pytest.MonkeyPatch) -> None:
    # Child requests share the parent's rows.
    monkeypatch.setenv("TLLM_ALLOW_N_GREEDY_DECODING", "1")
    ids = _token_ids(llm, PROMPTS[:1])[0]

    def run(request: object) -> List[List[int]]:
        params = SamplingParams(max_tokens=8, n=2, temperature=0.0)
        out = llm.generate(request, params, cache_salt=uuid.uuid4().hex)
        return [list(o.token_ids) for o in out.outputs]

    expected = run(ids)
    assert len(expected) == 2
    assert run({"prompt_embeds": table[torch.tensor(ids)]}) == expected


def test_rejects_bad_requests(llm: LLM, table: torch.Tensor) -> None:
    ids = _token_ids(llm, PROMPTS[:1])[0]
    rows = table[torch.tensor(ids)]
    with pytest.raises((RequestError, ValueError), match="hidden size"):
        llm.generate({"prompt_embeds": rows[:, :-1]}, _greedy())
    with pytest.raises(ValueError, match="prompt_embeds_mask"):
        llm.generate(
            {
                "prompt_token_ids": ids,
                "prompt_embeds": rows[:2],
                "prompt_embeds_mask": [True] * len(ids),
            },
            _greedy(),
        )
    with pytest.raises(ValueError, match="cannot be combined"):
        llm.generate({"prompt": PROMPTS[0], "prompt_embeds": rows}, _greedy())
    with pytest.raises(ValueError, match="prompt_embeds_mask requires prompt_embeds"):
        llm.preprocess({"prompt_token_ids": ids, "prompt_embeds_mask": [True] * len(ids)})
    encoder = SimpleNamespace(max_seq_len=4096, max_num_tokens=4096, max_batch_size=8)
    encoder.batch_forward = lambda *args, **kwargs: pytest.fail("encode() ran the model")
    encode_only = SimpleNamespace(_encode_only=True, _encoder_executor=encoder)
    with pytest.raises(ValueError, match="not supported by encode"):
        LLM.encode(encode_only, {"prompt_token_ids": ids, "prompt_embeds": rows})
    # The engine keeps serving after rejected requests.
    assert llm.generate(ids, _greedy()).outputs[0].token_ids


def test_chunked_prefill(model_dir: str, table: torch.Tensor) -> None:
    with LLM(
        model=model_dir,
        kv_cache_config=KvCacheConfig(free_gpu_memory_fraction=0.3, enable_block_reuse=False),
        enable_chunked_prefill=True,
        max_num_tokens=64,
        max_batch_size=4,
    ) as chunked:
        ids = _token_ids(chunked, [LONG_PROMPT, PROMPTS[0]])
        assert len(ids[0]) > 2 * 64
        expected = _run(chunked, ids)
        n = len(ids[0])
        mask = [(p // 7) % 2 == 1 for p in range(n)]
        # One run of embedding rows straddles the first chunk boundary.
        assert mask[63] and mask[64]
        requests = [
            _placeholder_request(ids[0], mask, table),
            {"prompt_embeds": table[torch.tensor(ids[1])]},
        ]
        assert _run(chunked, requests) == expected


def test_mtp_drafter_reads_prompt_embeds(monkeypatch: pytest.MonkeyPatch) -> None:
    # The rows are the embeddings of the true ids, at placeholder ids (id 0).
    # The MTP layer's fc input at draft step 0, captured over the context
    # tokens of every pass, then equals the token-id run's. The rows sit at a
    # chunk's start and past the chunk (read through the lookahead token). A
    # request without rows shares the batch. A second run starts after a
    # prefix-cache hit. Block reuse on this hybrid model needs recurrent-state
    # snapshots.
    from tensorrt_llm._torch.models.modeling_qwen3_next import Qwen3NextMTP

    model = get_model_path(QWEN3_5)
    if not os.path.isdir(model):
        pytest.skip(f"{model} not found")
    table = _embedding_table(model, "model.language_model.embed_tokens.weight")
    # The worker runs in this process, so the capture below sees its forwards.
    monkeypatch.setenv("TLLM_WORKER_USE_SINGLE_PROCESS", "1")
    monkeypatch.setenv("TLLM_SPEC_DISABLE_DRAFT_ROW_PICK", "0")
    captured: List[torch.Tensor] = []
    # Context requests in each captured pass.
    num_contexts: List[int] = []
    compact_rows: list[tuple[int, int, int]] = []
    forward = Qwen3NextMTP.forward

    def capture_step0_fc_input(self, *args, **kwargs) -> torch.Tensor:
        attn_metadata = kwargs["attn_metadata"]
        if attn_metadata.num_contexts == 0:
            return forward(self, *args, **kwargs)
        num_ctx_tokens = attn_metadata.num_ctx_tokens
        num_contexts.append(attn_metadata.num_contexts)
        handle = self.fc.register_forward_pre_hook(
            lambda _, fc_args: captured.append(fc_args[0][:num_ctx_tokens].float().cpu())
        )
        try:
            output = forward(self, *args, **kwargs)
        finally:
            handle.remove()
        if num_ctx_tokens > attn_metadata.num_contexts:
            pick_rows = kwargs.get("pick_rows")
            picked = 0 if pick_rows is None else pick_rows.numel()
            compact_rows.append((picked, output.shape[0], attn_metadata.num_seqs))
        return output

    monkeypatch.setattr(Qwen3NextMTP, "forward", capture_step0_fc_input)
    with LLM(
        model=model,
        speculative_config=MTPDecodingConfig(max_draft_len=3),
        kv_cache_config=KvCacheConfig(
            free_gpu_memory_fraction=0.3,
            enable_block_reuse=True,
            mamba_state_config=MambaStateConfig(periodic_snapshot_interval=64),
        ),
        enable_chunked_prefill=True,
        max_num_tokens=64,
        max_batch_size=2,
    ) as llm:
        ids = _token_ids(llm, [LONG_PROMPT, PROMPTS[0]])
        n = len(ids[0])
        assert n > 2 * 64
        mask = [(p // 7) % 2 == 1 for p in range(n)]
        # The second chunk starts on a row and the first chunk's lookahead
        # position (64) takes one.
        assert mask[63] and mask[64]
        embeds = [_placeholder_request(ids[0], mask, table), ids[1]]
        params = SamplingParams(max_tokens=24, temperature=0.0, return_perf_metrics=True)

        def assert_same_acceptance(want: object, got: object) -> None:
            accepted = [
                o.request_perf_metrics.speculative_decoding.total_accepted_draft_tokens
                for o in (want, got)
            ]
            assert accepted[0] > 0 and accepted[1] == accepted[0], accepted

        def step0_fc_inputs(requests: list, salt: str) -> tuple[torch.Tensor, list[int], list]:
            captured.clear()
            num_contexts.clear()
            compact_rows.clear()
            outputs = llm.generate(requests, params, cache_salt=salt)
            cached = [output.cached_tokens for output in outputs]
            # Step 0 keeps one row per request, including generation requests in a mixed batch.
            if not any(cached):
                assert compact_rows
            for picked, returned, batch in compact_rows:
                assert picked == returned == batch, compact_rows
            # Every context token not served from the cache reaches step 0.
            assert sum(t.shape[0] for t in captured) == sum(map(len, ids)) - sum(cached)
            return torch.cat(captured), cached, [output.outputs[0] for output in outputs]

        for run in range(2):
            # The second run reuses the first one's blocks, so its context
            # starts past the cached prefix.
            expected, expected_cached, want = step0_fc_inputs(ids, "ids")
            actual, cached, got = step0_fc_inputs(embeds, "embeds")
            if run == 0:
                # One pass holds both requests' context tokens. After the
                # prefix hit their short remainders may run apart.
                assert 2 in num_contexts, num_contexts
            assert cached == expected_cached, run
            assert (cached[0] > 0) == (run == 1), cached
            torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)
            # The batch mixes a request with rows and one without.
            for w, g in zip(want, got, strict=True):
                assert len(w.token_ids) > 0
                assert list(g.token_ids) == list(w.token_ids), run
                assert_same_acceptance(w, g)
        # The drafts the rows produce leave the greedy output and the accepted
        # draft count on the token-id path, also when streaming. n=2 children
        # share the parent's rows.
        monkeypatch.setenv("TLLM_ALLOW_N_GREEDY_DECODING", "1")

        def greedy(request: object, n: int = 1, streaming: bool = False) -> list:
            params = SamplingParams(max_tokens=24, n=n, temperature=0.0, return_perf_metrics=True)
            result = llm.generate_async(
                request, params, streaming=streaming, cache_salt=uuid.uuid4().hex
            )
            seen = [list(item.outputs[0].token_ids) for item in result]
            if streaming:
                # Tokens arrive over several responses, each extending the last.
                assert all(a == b[: len(a)] for a, b in zip(seen, seen[1:])), seen
                assert any(0 < len(a) < len(seen[-1]) for a in seen), seen
            assert result.finished and len(result.outputs) == n
            return result.outputs

        (want,) = greedy(ids[0])
        assert len(want.token_ids) > 0
        for streaming in (False, True):
            (got,) = greedy(embeds[0], streaming=streaming)
            assert len(got.token_ids) == len(want.token_ids), streaming
            for step, pair in enumerate(zip(want.token_ids, got.token_ids, strict=True)):
                assert pair[0] == pair[1], (streaming, step, pair)
            assert_same_acceptance(want, got)
        want = greedy(ids[0], n=2)
        got = greedy(embeds[0], n=2)
        for w, g in zip(want, got, strict=True):
            assert len(w.token_ids) > 0
            assert list(g.token_ids) == list(w.token_ids)
            assert_same_acceptance(w, g)


@pytest.mark.gpu2
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs 2 GPUs")
@pytest.mark.parametrize("tp_size, pp_size", [(2, 1), (1, 2)], ids=["tp2", "pp2"])
def test_multi_gpu(model_dir: str, table: torch.Tensor, tp_size: int, pp_size: int) -> None:
    # Chunked prefill sends rows to the other TP rank in several passes.
    with LLM(
        model=model_dir,
        kv_cache_config=KvCacheConfig(free_gpu_memory_fraction=0.3, enable_block_reuse=True),
        tensor_parallel_size=tp_size,
        pipeline_parallel_size=pp_size,
        enable_chunked_prefill=True,
        max_num_tokens=64,
        max_batch_size=4,
    ) as parallel:
        ids = _token_ids(parallel, PROMPTS + [LONG_PROMPT])
        assert len(ids[3]) > 2 * 64
        expected = _run(parallel, ids)
        requests = [
            _placeholder_request(ids[0], [p % 2 == 1 for p in range(len(ids[0]))], table),
            {"prompt_embeds": table[torch.tensor(ids[1])]},
            ids[2],
            _placeholder_request(ids[3], [(p // 7) % 2 == 1 for p in range(len(ids[3]))], table),
        ]
        assert _run(parallel, requests) == expected


@pytest.mark.gpu2
@pytest.mark.post_merge
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs 2 GPUs")
def test_mtp_tp2() -> None:
    # TP rank 1 receives the rows from rank 0 for the target and the drafter.
    # The rows sit at a chunk's start and at the lookahead position, batched
    # with a plain request. Tokens and accepted drafts equal the token-id run's.
    model = get_model_path(QWEN3_5)
    if not os.path.isdir(model):
        pytest.skip(f"{model} not found")
    table = _embedding_table(model, "model.language_model.embed_tokens.weight")
    with LLM(
        model=model,
        speculative_config=MTPDecodingConfig(max_draft_len=3),
        kv_cache_config=KvCacheConfig(free_gpu_memory_fraction=0.3, enable_block_reuse=False),
        tensor_parallel_size=2,
        enable_chunked_prefill=True,
        max_num_tokens=64,
        max_batch_size=2,
    ) as llm:
        ids = _token_ids(llm, [LONG_PROMPT, PROMPTS[0]])
        mask = [(p // 7) % 2 == 1 for p in range(len(ids[0]))]
        assert len(ids[0]) > 2 * 64 and mask[63] and mask[64]
        params = SamplingParams(max_tokens=24, temperature=0.0, return_perf_metrics=True)
        want, got = (
            [o.outputs[0] for o in llm.generate(requests, params, cache_salt=uuid.uuid4().hex)]
            for requests in (ids, [_placeholder_request(ids[0], mask, table), ids[1]])
        )
        for w, g in zip(want, got, strict=True):
            accepted = [
                o.request_perf_metrics.speculative_decoding.total_accepted_draft_tokens
                for o in (w, g)
            ]
            assert len(w.token_ids) > 0 and list(g.token_ids) == list(w.token_ids)
            assert accepted[0] > 0 and accepted[1] == accepted[0], accepted


@pytest.mark.parametrize("host_cache_size", [None, 0], ids=["host_tier", "recompute"])
def test_preemption_with_graphs_and_compile(
    model_dir: str, table: torch.Tensor, host_cache_size: Optional[int]
) -> None:
    # Without a host tier a preempted request recomputes its context, rows included.
    _check_preemption(model_dir, table, tp_size=1, host_cache_size=host_cache_size)


@pytest.mark.gpu2
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs 2 GPUs")
def test_preemption_multi_gpu(model_dir: str, table: torch.Tensor) -> None:
    # Every TP rank must preempt the same requests, though only rank 0 holds the rows.
    _check_preemption(model_dir, table, tp_size=2)


def _check_preemption(
    model_dir: str, table: torch.Tensor, tp_size: int, host_cache_size: Optional[int] = None
) -> None:
    # A small KV pool under MAX_UTILIZATION suspends running requests; their
    # context, embedding rows included, must come back intact. CUDA graphs and
    # torch.compile stay on for passes without embedding rows.
    with LLM(
        model=model_dir,
        tensor_parallel_size=tp_size,
        kv_cache_config=KvCacheConfig(
            max_tokens=640, enable_block_reuse=False, host_cache_size=host_cache_size
        ),
        scheduler_config=SchedulerConfig(
            capacity_scheduler_policy=CapacitySchedulerPolicy.MAX_UTILIZATION
        ),
        cuda_graph_config=CudaGraphConfig(batch_sizes=[1, 2, 4]),
        torch_compile_config=TorchCompileConfig(),
        enable_iter_perf_stats=True,
        max_batch_size=4,
    ) as pressured:
        base = _token_ids(pressured, [LONG_PROMPT])[0][:200]
        ids = [base[: 200 - 7 * i] for i in range(4)]
        params = SamplingParams(max_tokens=96, temperature=0.0)
        expected = [list(o.outputs[0].token_ids) for o in pressured.generate(ids, params)]
        _max_paused_requests(pressured)
        requests = [
            _placeholder_request(prompt_ids, [p % 3 == 1 for p in range(len(prompt_ids))], table)
            for prompt_ids in ids
        ]
        got = [list(o.outputs[0].token_ids) for o in pressured.generate(requests, params)]
        assert _max_paused_requests(pressured) > 0, "no request was preempted"
        assert got == expected


# A handoff that stalls before its KV transfer starts fails here, not at the CI timeout.
HANDOFF_TIMEOUT = 300


def _disagg_engine(model: str) -> LLM:
    """An engine for either disaggregated role, keying transferred blocks by rows."""
    return LLM(
        model=model,
        kv_cache_config=KvCacheConfig(
            max_tokens=4096, enable_block_reuse=True, use_kv_cache_manager_v2=True
        ),
        cache_transceiver_config=CacheTransceiverConfig(
            backend="NIXL", transceiver_runtime="PYTHON"
        ),
        disable_overlap_scheduler=True,
        max_batch_size=4,
    )


@pytest.fixture(scope="module")
def disagg_engines() -> Iterator[tuple[LLM, LLM]]:
    """A context and a generation engine on one GPU, shared by the handoff tests."""
    model = get_model_path(QWEN3)
    if not os.path.isdir(model):
        pytest.skip(f"{model} not found")
    with _disagg_engine(model) as ctx, _disagg_engine(model) as gen:
        yield ctx, gen


_GENERATION_FIRST_IDS = iter(range(1 << 40, (1 << 40) + 1000))


def _generation_first(
    ctx: LLM, gen: LLM, context_prompt: dict, gen_prompt: dict, params: SamplingParams, salt: str
) -> tuple:
    """Submit a generation_first handoff, generation leg first; return both legs' futures."""
    rid = next(_GENERATION_FIRST_IDS)
    style = DisaggScheduleStyle.GENERATION_FIRST
    endpoint = ctx._executor.get_disaggregated_params()["ctx_info_endpoint"][0]
    generation = gen.generate_async(
        gen_prompt,
        sampling_params=params,
        disaggregated_params=DisaggregatedParams(
            request_type="generation_only",
            ctx_request_id=rid,
            disagg_request_id=rid,
            schedule_style=style,
            ctx_info_endpoint=endpoint,
        ),
        cache_salt=salt,
    )
    context = ctx.generate_async(
        context_prompt,
        sampling_params=SamplingParams(max_tokens=1, temperature=0.0, logprobs=params.logprobs),
        disaggregated_params=DisaggregatedParams(
            request_type="context_only", disagg_request_id=rid, schedule_style=style
        ),
        cache_salt=salt,
    )
    return context, generation


def test_disaggregated_handoff(disagg_engines: tuple[LLM, LLM]) -> None:
    # Context and generation engines share one GPU; both key the transferred
    # blocks by the embedding identity.
    ctx, gen = disagg_engines
    table = _embedding_table(get_model_path(QWEN3))
    ids = _token_ids(ctx, [LONG_PROMPT])[0]
    mask = [p % 3 == 1 for p in range(len(ids))]
    request = _placeholder_request(ids, mask, table)
    other = {**request, "prompt_embeds": request["prompt_embeds"] * 1.5}
    salt = uuid.uuid4().hex

    def handoff(req: dict) -> tuple[List[int], int]:
        first = ctx.generate_async(
            req,
            sampling_params=SamplingParams(max_tokens=1, temperature=0.0),
            disaggregated_params=DisaggregatedParams(request_type="context_only"),
            cache_salt=salt,
        ).result(timeout=HANDOFF_TIMEOUT)
        params = first.disaggregated_params
        # The context result hands off the rows' identity, not the rows.
        identity = params.prompt_embeds
        assert identity is not None and identity.embeds is None and not identity.prefillable
        params.request_type = "generation_only"
        # The generation request takes the rows' identity from the context result.
        gen_request = {"prompt_token_ids": req["prompt_token_ids"]}
        out = gen.generate_async(
            gen_request, sampling_params=_greedy(), disaggregated_params=params, cache_salt=salt
        ).result(timeout=HANDOFF_TIMEOUT)
        return list(out.outputs[0].token_ids), out.cached_tokens

    assert handoff(request) == (_run(ctx, [ids])[0], 0)
    tokens, cached = handoff(request)
    assert tokens == _run(ctx, [ids])[0] and cached > mask.index(True)
    tokens, cached = handoff(other)
    assert tokens == _run(ctx, [other])[0] and cached <= mask.index(True)
    # Rows differing from the context request's, or added to a plain one.
    for context_prompt, gen_prompt in ((request, other), ({"prompt_token_ids": ids}, request)):
        params = (
            ctx.generate_async(
                context_prompt,
                sampling_params=SamplingParams(max_tokens=1),
                disaggregated_params=DisaggregatedParams(request_type="context_only"),
            )
            .result(timeout=HANDOFF_TIMEOUT)
            .disaggregated_params
        )
        params.request_type = "generation_only"
        with pytest.raises(ValueError, match="must match"):
            gen.generate_async(gen_prompt, sampling_params=_greedy(), disaggregated_params=params)


def test_generation_first_handoff(disagg_engines: tuple[LLM, LLM]) -> None:
    # The generation request reaches its worker before the context request, so
    # each side carries its own rows' identity; the context worker compares
    # them before writing and fails both legs when they differ.
    ctx, gen = disagg_engines
    table = _embedding_table(get_model_path(QWEN3))
    ids = _token_ids(ctx, [LONG_PROMPT])[0]
    mask = [p % 3 == 1 for p in range(len(ids))]
    request = _placeholder_request(ids, mask, table)
    other = {**request, "prompt_embeds": request["prompt_embeds"] * 1.5}
    plain = {"prompt_token_ids": ids}
    salt = uuid.uuid4().hex

    def handoff(context_prompt: dict, gen_prompt: dict) -> tuple[List[int], int]:
        context, generation = _generation_first(
            ctx, gen, context_prompt, gen_prompt, _greedy(), salt
        )
        context.result(timeout=HANDOFF_TIMEOUT)
        out = generation.result(timeout=HANDOFF_TIMEOUT)
        return list(out.outputs[0].token_ids), out.cached_tokens

    assert handoff(request, request)[0] == _run(ctx, [request])[0]
    assert handoff(plain, plain)[0] == _run(ctx, [ids])[0]
    # Rows differing from the context request's, added, or left out.
    for context_prompt, gen_prompt in ((request, other), (plain, request), (request, plain)):
        context, generation = _generation_first(
            ctx, gen, context_prompt, gen_prompt, _greedy(), salt
        )
        with pytest.raises(RequestError, match="kv cache transfer for generation requests"):
            generation.result(timeout=HANDOFF_TIMEOUT)
        with pytest.raises(RequestError, match="kv cache transfer"):
            context.result(timeout=HANDOFF_TIMEOUT)
    # The refused handoffs left both engines serving, and the generation
    # worker kept no blocks under the refused rows' keys.
    tokens, cached = handoff(other, other)
    assert tokens == _run(ctx, [other])[0] and cached <= mask.index(True)
    tokens, cached = handoff(request, request)
    assert tokens == _run(ctx, [request])[0] and cached > mask.index(True)


@pytest.mark.parametrize("max_tokens", [1, 4])
def test_generation_first_first_token_logprobs(
    disagg_engines: tuple[LLM, LLM], max_tokens: int
) -> None:
    # The first token's logprobs ride the auxiliary transfer, so a
    # generation_first handoff reports every token's logprobs as aggregate
    # serving does, including a completion that ends on the first token.
    ctx, gen = disagg_engines
    prompt = {"prompt_token_ids": _token_ids(ctx, [PROMPTS[0]])[0]}

    def params() -> SamplingParams:
        return SamplingParams(max_tokens=max_tokens, temperature=0.0, logprobs=2)

    expected = ctx.generate([prompt], params(), cache_salt=uuid.uuid4().hex)[0].outputs[0]
    context, generation = _generation_first(ctx, gen, prompt, prompt, params(), uuid.uuid4().hex)
    context.result(timeout=HANDOFF_TIMEOUT)
    output = generation.result(timeout=HANDOFF_TIMEOUT).outputs[0]
    assert output.token_ids == expected.token_ids
    assert len(output.logprobs) == len(expected.logprobs) == max_tokens
    for got, want in zip(output.logprobs, expected.logprobs):
        assert isinstance(got, dict) and isinstance(want, dict)
        assert list(got) == list(want)
        for token, logprob in want.items():
            assert got[token].rank == logprob.rank
            assert got[token].logprob == pytest.approx(logprob.logprob, abs=1e-2)

    # The auxiliary transfer carries no generation logits, so either leg asking
    # for them is refused before it reaches the transceiver.
    style = DisaggScheduleStyle.GENERATION_FIRST
    endpoint = ctx._executor.get_disaggregated_params()["ctx_info_endpoint"][0]
    logits = SamplingParams(max_tokens=2, return_generation_logits=True)
    for engine, disagg in (
        (ctx, DisaggregatedParams(request_type="context_only", schedule_style=style)),
        (
            gen,
            DisaggregatedParams(
                request_type="generation_only",
                ctx_request_id=next(_GENERATION_FIRST_IDS),
                schedule_style=style,
                ctx_info_endpoint=endpoint,
            ),
        ),
    ):
        with pytest.raises(RequestError, match="return_generation_logits"):
            engine.generate_async(
                prompt, sampling_params=logits, disaggregated_params=disagg
            ).result(timeout=HANDOFF_TIMEOUT)


# Two MTP engines take most of a pre-merge stage's per-test budget; post-merge only.
@pytest.mark.post_merge
def test_mtp_disaggregated_handoff() -> None:
    # One-model MTP-Eagle runs on both legs of a context_first and a
    # generation_first handoff, with the non-overlap scheduler. The rows equal
    # the embeddings of the true ids. Greedy tokens and the accepted draft
    # count then equal the token-id handoff's. The engines live inside the
    # test so their threads start and stop within it.
    model = get_model_path(QWEN3_5)
    if not os.path.isdir(model):
        pytest.skip(f"{model} not found")
    table = _embedding_table(model, "model.language_model.embed_tokens.weight")

    def engine() -> LLM:
        return LLM(
            model=model,
            speculative_config=MTPDecodingConfig(max_draft_len=3),
            kv_cache_config=KvCacheConfig(
                max_tokens=4096, enable_block_reuse=False, use_kv_cache_manager_v2=True
            ),
            cache_transceiver_config=CacheTransceiverConfig(
                backend="NIXL", transceiver_runtime="PYTHON"
            ),
            disable_overlap_scheduler=True,
            max_batch_size=4,
        )

    params = SamplingParams(max_tokens=24, temperature=0.0, return_perf_metrics=True)

    def context_first(ctx: LLM, gen: LLM, request: dict) -> llm_module.RequestOutput:
        first = ctx.generate_async(
            request,
            sampling_params=SamplingParams(max_tokens=1, temperature=0.0),
            disaggregated_params=DisaggregatedParams(request_type="context_only"),
        ).result(timeout=HANDOFF_TIMEOUT)
        disagg = first.disaggregated_params
        disagg.request_type = "generation_only"
        return gen.generate_async(
            {"prompt_token_ids": request["prompt_token_ids"]},
            sampling_params=params,
            disaggregated_params=disagg,
        ).result(timeout=HANDOFF_TIMEOUT)

    def generation_first(ctx: LLM, gen: LLM, request: dict) -> llm_module.RequestOutput:
        context, generation = _generation_first(
            ctx, gen, request, request, params, uuid.uuid4().hex
        )
        context.result(timeout=HANDOFF_TIMEOUT)
        return generation.result(timeout=HANDOFF_TIMEOUT)

    with engine() as ctx, engine() as gen:
        ids = _token_ids(ctx, [LONG_PROMPT])[0]
        mask = [(p // 7) % 2 == 1 for p in range(len(ids))]
        request = _placeholder_request(ids, mask, table)
        for handoff in (context_first, generation_first):
            want = handoff(ctx, gen, {"prompt_token_ids": ids})
            got = handoff(ctx, gen, request)
            accepted = [
                o.outputs[0].request_perf_metrics.speculative_decoding.total_accepted_draft_tokens
                for o in (want, got)
            ]
            assert len(want.outputs[0].token_ids) > 0, handoff.__name__
            assert list(got.outputs[0].token_ids) == list(want.outputs[0].token_ids), (
                handoff.__name__
            )
            assert accepted[0] > 0 and accepted[1] == accepted[0], (handoff.__name__, accepted)


@pytest.mark.parametrize("model_dtype", [torch.float16, torch.bfloat16, None])
def test_rows_staged_in_model_dtype(model_dtype: Optional[torch.dtype]) -> None:
    # Rows of every caller dtype upload in the model dtype, so a mixed batch is
    # not promoted; float32 rows at the model dtype's limit stay finite. A
    # checkpoint that names no dtype runs in bfloat16.
    from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.inputs import (
        DecoderInputPreparer,
        HostLists,
    )

    staged_dtype = model_dtype or torch.bfloat16
    limit = torch.finfo(staged_dtype).max
    caller_rows = [
        torch.tensor([[limit, -limit, 1 / 3, 0.1]], dtype=torch.float32),
        torch.tensor([[0.1, 0.2, 0.3, 0.4], [1.5, -2.5, 3.5, 4.5]], dtype=torch.bfloat16),
        torch.tensor([[-0.1, 0.7, 1e-3, 2.0]], dtype=torch.float16),
    ]
    snapshots = [build_prompt_embeds(None, rows)[1] for rows in caller_rows]
    host = SimpleNamespace(
        prompt_embeds_num_rows=sum(pe.num_rows for pe in snapshots),
        lists=HostLists(
            prompt_embeds_src_rows=[(pe, 0, pe.num_rows) for pe in snapshots],
            prompt_embeds_dst_rows=[pe.positions for pe in snapshots],
        ),
    )
    preparer = SimpleNamespace(
        _config=SimpleNamespace(dtype=model_dtype), mapping=SimpleNamespace(tp_size=1, tp_rank=0)
    )
    (_, rows), draft_rows = DecoderInputPreparer._ship_prompt_embeds(preparer, host)
    assert draft_rows is None
    assert rows.dtype == staged_dtype
    assert torch.equal(rows.cpu(), torch.cat([r.to(staged_dtype) for r in caller_rows]))
    assert bool(torch.isfinite(rows).all())


def test_cancel_releases_worker_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    # Cancelling an active request (n=2: the children share its rows) and one
    # still queued behind it frees the rows the worker owns. The worker runs in
    # this process, so the test can hold weak references to them.
    model = get_model_path(QWEN3)
    if not os.path.isdir(model):
        pytest.skip(f"{model} not found")
    table = _embedding_table(model)
    monkeypatch.setenv("TLLM_WORKER_USE_SINGLE_PROCESS", "1")
    monkeypatch.setenv("TLLM_ALLOW_N_GREEDY_DECODING", "1")
    owned_rows = []

    def build_and_track(*args, **kwargs) -> tuple:
        prompt_token_ids, prompt_embeds = build_prompt_embeds(*args, **kwargs)
        owned_rows.append(weakref.ref(prompt_embeds.embeds))
        return prompt_token_ids, prompt_embeds

    monkeypatch.setattr(llm_module, "build_prompt_embeds", build_and_track)
    # Two slots: the n=2 request fills both, so the second one waits in the queue.
    with LLM(
        model=model,
        kv_cache_config=KvCacheConfig(free_gpu_memory_fraction=0.3),
        max_batch_size=2,
    ) as llm:
        ids = _token_ids(llm, PROMPTS[:1])[0]
        request = {"prompt_embeds": table[torch.tensor(ids)]}

        def params(n: int) -> SamplingParams:
            return SamplingParams(max_tokens=1000, n=n, temperature=0.0, end_id=-1)

        async def run() -> None:
            active = llm.generate_async(request, sampling_params=params(2), streaming=True)
            stream = active.__aiter__()
            await stream.__anext__()
            queued = llm.generate_async(request, sampling_params=params(1), streaming=True)
            for _ in range(4):
                await stream.__anext__()
            assert not queued.outputs[0].token_ids
            # The client keeps only the identity; the worker still owns both payloads.
            assert active._generation_request.prompt_embeds.embeds is None
            assert all(ref() is not None for ref in owned_rows)
            # Abort the queued request first so it is cancelled before admission.
            for result in (queued, active):
                result.abort()
                outputs = [output async for output in result]
                assert outputs[-1].outputs[0].finish_reason == "cancelled"

        # A cancellation that never ends the streams fails here instead of hanging.
        asyncio.run(asyncio.wait_for(run(), timeout=300))
        assert len(owned_rows) == 2
        # A later request runs to completion, so the executor has moved past both.
        assert llm.generate(ids, _greedy()).outputs[0].token_ids
        gc.collect()
        assert all(ref() is None for ref in owned_rows)


@pytest.mark.parametrize("backend", ["piecewise", "breakable"])
def test_prefill_cuda_graph(
    model_dir: str, table: torch.Tensor, backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Passes with embedding rows run eagerly; plain prefills replay graphs
    # before and after them. The worker runs in this process, so the test
    # counts graph replays per context pass.
    monkeypatch.setenv("TLLM_WORKER_USE_SINGLE_PROCESS", "1")
    replays = [0]
    for owner in (torch.cuda.CUDAGraph, BreakableCUDAGraphRunner):

        def counted(self, *args, _replay=owner.replay, **kwargs):
            replays[0] += 1
            return _replay(self, *args, **kwargs)

        monkeypatch.setattr(owner, "replay", counted)
    passes = []  # (carries embedding rows, graph replays) per context pass
    forward_step = DecoderRunner._forward_step

    def recorded(self, inputs: dict, **kwargs) -> dict:
        has_rows, before = "prompt_embeds_overlay" in inputs, replays[0]
        outputs = forward_step(self, inputs, **kwargs)
        if not kwargs.get("is_dummy") and inputs["attn_metadata"].num_contexts:
            passes.append((has_rows, replays[0] - before))
        return outputs

    monkeypatch.setattr(DecoderRunner, "_forward_step", recorded)
    with LLM(
        model=model_dir,
        kv_cache_config=KvCacheConfig(free_gpu_memory_fraction=0.3, enable_block_reuse=False),
        prefill_cuda_graph_backend=backend,
        torch_compile_config=TorchCompileConfig() if backend == "piecewise" else None,
        max_batch_size=4,
    ) as graphs:
        ids = _token_ids(graphs, PROMPTS)
        mixed_requests = [ids[0], {"prompt_embeds": table[torch.tensor(ids[1])]}, ids[2]]
        per_run, first_logprobs = [], []
        for requests in (ids, mixed_requests, ids):
            passes.clear()
            outputs = graphs.generate(
                requests,
                SamplingParams(max_tokens=1, temperature=0.0, logprobs=5),
                cache_salt=uuid.uuid4().hex,
            )
            per_run.append(list(passes))
            first_logprobs.append(
                [{t: lp.logprob for t, lp in o.outputs[0].logprobs[0].items()} for o in outputs]
            )
    # Greedy tokens are not compared: with the worker in this process, plain piecewise
    # replays flip near-tie choices from run to run. First-token logprobs come from the
    # context pass; plain prompts alone already move them by up to 0.1 between the first
    # breakable run and later ones, while a wrong row moves them by whole units.
    for before, mixed_lp, after in zip(*first_logprobs):
        for other in (mixed_lp, after):
            shared = before.keys() & other.keys()
            assert len(shared) >= 3
            assert max(abs(before[t] - other[t]) for t in shared) < 0.25
    plain_before, mixed, plain_after = per_run
    assert any(count for _, count in plain_before)
    assert any(has_rows for has_rows, _ in mixed)
    assert all(count == 0 for has_rows, count in mixed if has_rows)
    assert any(count for _, count in plain_after)


@pytest.mark.post_merge
def test_mtp_lookahead_row_chunk_replays_prefill_graph(monkeypatch: pytest.MonkeyPatch) -> None:
    # This test uses MTP-Eagle and breakable prefill graphs. A chunk whose only
    # embedding row is the drafter's lookahead row (the next chunk's first
    # position) still replays its graph. The drafter's step-0 fc input for
    # that chunk equals the token-id run's. Both runs replay that chunk, so the
    # comparison does not mix graph and eager numerics.
    from tensorrt_llm._torch.models.modeling_qwen3_next import Qwen3NextMTP

    model = get_model_path(QWEN3_5)
    if not os.path.isdir(model):
        pytest.skip(f"{model} not found")
    table = _embedding_table(model, "model.language_model.embed_tokens.weight")
    monkeypatch.setenv("TLLM_WORKER_USE_SINGLE_PROCESS", "1")
    captured: List[torch.Tensor] = []
    replays: List[int] = []
    # Replays before each chunk's drafter forward, which follows its target forward.
    replays_at_draft: List[int] = []
    forward = Qwen3NextMTP.forward
    replay = BreakableCUDAGraphRunner.replay

    def capture_step0_fc_input(self, *args, **kwargs) -> torch.Tensor:
        attn_metadata = kwargs["attn_metadata"]
        if attn_metadata.num_contexts == 0:
            return forward(self, *args, **kwargs)
        num_ctx_tokens = attn_metadata.num_ctx_tokens
        replays_at_draft.append(len(replays))
        handle = self.fc.register_forward_pre_hook(
            lambda _, fc_args: captured.append(fc_args[0][:num_ctx_tokens].float().cpu())
        )
        try:
            return forward(self, *args, **kwargs)
        finally:
            handle.remove()

    def count_replay(self, num_tokens: int) -> object:
        replays.append(num_tokens)
        return replay(self, num_tokens)

    monkeypatch.setattr(Qwen3NextMTP, "forward", capture_step0_fc_input)
    monkeypatch.setattr(BreakableCUDAGraphRunner, "replay", count_replay)
    with LLM(
        model=model,
        speculative_config=MTPDecodingConfig(max_draft_len=3),
        kv_cache_config=KvCacheConfig(free_gpu_memory_fraction=0.3, enable_block_reuse=False),
        enable_chunked_prefill=True,
        max_num_tokens=64,
        max_batch_size=1,
        prefill_cuda_graph_backend="breakable",
        prefill_capture_num_tokens=[64],
    ) as llm:
        (ids,) = _token_ids(llm, [LONG_PROMPT])
        num_chunks = (len(ids) + 63) // 64
        assert num_chunks > 2
        # Chunk 0 carries only the lookahead row (64); chunk 1 carries target rows.
        request = _placeholder_request(ids, [64 <= p < 71 for p in range(len(ids))], table)

        def run(prompt: object) -> tuple[torch.Tensor, List[bool]]:
            captured.clear()
            replays.clear()
            replays_at_draft.clear()
            llm.generate([prompt], SamplingParams(max_tokens=4, temperature=0.0))
            assert len(captured) == num_chunks
            counts = [b - a for a, b in zip([0] + replays_at_draft, replays_at_draft)]
            assert all(count in (0, 1) for count in counts), counts
            return captured[0], [count == 1 for count in counts]

        want, want_replayed = run(ids)
        got, got_replayed = run(request)
        # Every token-id chunk replays; with rows only chunk 1 runs eager.
        assert all(want_replayed), want_replayed
        assert got_replayed == [i != 1 for i in range(num_chunks)], got_replayed
        torch.testing.assert_close(got, want, atol=2e-2, rtol=2e-2)
