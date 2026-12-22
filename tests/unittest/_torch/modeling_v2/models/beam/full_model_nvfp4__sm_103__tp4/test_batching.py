# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Batched engine steps of the Beam attention contract: request spans, rejections and rows.

The native runtime orders a step's requests contexts first, then generations; each request
has its own cached prefix and KV length. ``check_batch_metadata`` must return each request's
``(past, new tokens)`` from the prepared metadata and reject a step whose rows or requests
disagree; ``check_metadata`` keeps the one-request contract. Needs one CUDA device (a small KVCacheManagerV2); no
model files.
"""

from __future__ import annotations

import contextlib
import subprocess
import sys
import types
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.attention.backends.interface import AttentionRuntimeFeatures
from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
from tensorrt_llm._torch.metadata import KVCacheParams
from tensorrt_llm._torch.modeling_v2.models.beam import _attention
from tensorrt_llm._torch.modeling_v2.models.beam._tp4.component_bf16 import _check_ids
from tensorrt_llm._torch.modeling_v2.models.beam.full_model_nvfp4__sm_103__tp4.model import (  # noqa: E501
    BeamFullModelNvfp4Sm103Tp4,
)
from tensorrt_llm._torch.modeling_v2.models.beam.full_model_nvfp4__sm_103__tp4.modeling import (  # noqa: E501
    ModelingV2BeamFullModelNvfp4Sm103Tp4,
    VerifyTarget,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.resource_manager import CacheTypeCpp, DataType
from tensorrt_llm.llmapi.llm_args import KvCacheConfig
from tensorrt_llm.mapping import Mapping

KV_HEADS, HEAD_DIM, TOKENS_PER_BLOCK, MAX_SEQ_LEN = 2, 128, 32, 4096
#: (cached tokens, new tokens) per request: two contexts (fresh, after a cached prefix) and
#: two generation requests at different depths.
CONTEXTS = ((0, 40), (64, 20))
GENERATIONS = ((100, 1), (7, 1))


@contextlib.contextmanager
def prepared_step(contexts, generations, *, cache_reuse=True):
    """A one-layer BF16 KVCacheManagerV2 and prepared metadata for one engine step."""
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    requests = list(contexts) + list(generations)
    mgr = KVCacheManagerV2(
        KvCacheConfig(max_tokens=64 * TOKENS_PER_BLOCK * len(requests), enable_block_reuse=False),
        CacheTypeCpp.SELF,
        num_layers=1,
        num_kv_heads=KV_HEADS,
        head_dim=HEAD_DIM,
        tokens_per_block=TOKENS_PER_BLOCK,
        max_seq_len=MAX_SEQ_LEN,
        max_batch_size=len(requests),
        mapping=Mapping(world_size=1, tp_size=1, rank=0),
        dtype=DataType.BF16,
    )
    try:
        request_ids = list(range(1, len(requests) + 1))
        mgr.add_dummy_requests(request_ids, token_nums=[past + n for past, n in requests])
        md = TrtllmAttentionMetadata(
            max_num_requests=len(requests),
            max_num_tokens=8192,
            kv_cache_manager=mgr,
            num_contexts=len(contexts),
            kv_cache_params=KVCacheParams(
                use_cache=True, num_cached_tokens_per_seq=[past for past, _ in requests]
            ),
            seq_lens=torch.tensor([n for _, n in requests], dtype=torch.int),
            request_ids=request_ids,
            # The engine's context length of a context request is its new tokens (this chunk).
            prompt_lens=[n for _, n in contexts] + [past + n for past, n in generations],
            runtime_features=AttentionRuntimeFeatures(cache_reuse=cache_reuse),
        )
        md.prepare()
        yield md
    finally:
        mgr.shutdown()


def _spans(md, num_tokens):
    return _attention.check_batch_metadata(
        md, num_tokens, layer_idx=0, num_kv_heads=KV_HEADS, head_dim=HEAD_DIM
    )


def test_mixed_step_spans():
    requests = list(CONTEXTS) + list(GENERATIONS)
    with prepared_step(CONTEXTS, GENERATIONS) as md:
        assert _spans(md, sum(n for _, n in requests)) == requests


def test_generation_only_step_spans():
    with prepared_step((), GENERATIONS) as md:
        assert _spans(md, len(GENERATIONS)) == list(GENERATIONS)


def test_one_request_contract_is_kept():
    with prepared_step(CONTEXTS[1:], ()) as md:
        past = _attention.check_metadata(
            md, CONTEXTS[1][1], layer_idx=0, num_kv_heads=KV_HEADS, head_dim=HEAD_DIM
        )
        assert past == CONTEXTS[1][0]
    with prepared_step(CONTEXTS, GENERATIONS) as md:
        with pytest.raises(ValueError, match="one request per call"):
            _attention.check_metadata(md, 62, layer_idx=0, num_kv_heads=KV_HEADS, head_dim=HEAD_DIM)


@pytest.mark.parametrize("num_tokens", [61, 63, 1])
def test_rows_must_be_the_requests_new_tokens(num_tokens):
    with prepared_step(CONTEXTS, GENERATIONS) as md:
        with pytest.raises(ValueError, match="do not fill"):
            _spans(md, num_tokens)


def test_cached_prefix_needs_paged_context_fmha():
    with prepared_step(CONTEXTS, GENERATIONS, cache_reuse=False) as md:
        with pytest.raises(ValueError, match="paged-context FMHA"):
            _spans(md, 62)


def test_generation_request_appends_one_token():
    with prepared_step(CONTEXTS, ((100, 2),)) as md:
        with pytest.raises(ValueError, match="exactly one token"):
            _spans(md, 62)


def test_unheld_layer_is_rejected():
    with prepared_step(CONTEXTS, GENERATIONS) as md:
        with pytest.raises(ValueError, match="does not hold logical layer 3"):
            _attention.check_batch_metadata(
                md, 62, layer_idx=3, num_kv_heads=KV_HEADS, head_dim=HEAD_DIM
            )


REQUESTS = list(CONTEXTS) + list(GENERATIONS)
NUM_TOKENS = sum(n for _, n in REQUESTS)


def _call_state(diagnostics, manager_checks):
    """The per-call state of the full model that ``check_call`` reads (no weights)."""
    state = SimpleNamespace(
        max_tokens=8192,
        device=torch.device("cuda", torch.cuda.current_device()),
        local_kv_heads=KV_HEADS,
        head_dim=HEAD_DIM,
        kv_cache_dtype=DataType.BF16,
        diagnostics=diagnostics,
        _checked_manager=None,
        check_cache_manager=manager_checks.append,
    )
    state._check_positions = types.MethodType(BeamFullModelNvfp4Sm103Tp4._check_positions, state)
    return state


def _call_inputs():
    ids = torch.zeros(NUM_TOKENS, dtype=torch.int64, device="cuda")
    positions = torch.cat([torch.arange(p, p + n) for p, n in REQUESTS]).cuda()
    return ids, positions


check_call = BeamFullModelNvfp4Sm103Tp4.check_call


@pytest.mark.parametrize("diagnostics", [False, True], ids=["off", "on"])
def test_call_returns_spans_and_compares_positions_in_diagnostic_mode_only(diagnostics):
    with prepared_step(CONTEXTS, GENERATIONS) as md:
        state = _call_state(diagnostics, [])
        ids, positions = _call_inputs()
        flat, flat_positions, spans = check_call(state, ids.view(1, -1), positions, md)
        assert spans == REQUESTS
        assert torch.equal(flat, ids) and torch.equal(flat_positions, positions)
        shifted = positions + 1
        if diagnostics:
            with pytest.raises(ValueError, match="request 0 .* its positions are"):
                check_call(state, ids, shifted, md)
        else:
            _, flat_positions, spans = check_call(state, ids, shifted, md)
            assert spans == REQUESTS and torch.equal(flat_positions, shifted)


#: (cached tokens, rows) of speculative verification requests: the pending token and seven
#: proposals each.
VERIFY = ((100, 8), (37, 8), (9, 8))


def test_diagnostic_positions_follow_the_device_kv_lengths():
    """Under the overlap scheduler the host prepares a step assuming every proposal of the
    previous one was accepted, and the engine corrects the device KV lengths and positions
    before the forward. The diagnostic check reads the device lengths: corrected positions
    pass, positions at the host's uncorrected offsets fail, and the host spans keep stating
    the uncorrected value."""
    with prepared_step((), VERIFY) as md:
        state = _call_state(True, [])
        rejected = torch.tensor([0, 7, 3], device="cuda", dtype=md.kv_lens_cuda.dtype)
        md.kv_lens_cuda[: len(VERIFY)] -= rejected  # what preprocess_inputs applies in place
        corrected = torch.cat(
            [torch.arange(p - int(r), p - int(r) + n) for (p, n), r in zip(VERIFY, rejected.cpu())]
        ).cuda()
        ids = torch.zeros(corrected.numel(), dtype=torch.int64, device="cuda")
        _, _, spans = check_call(state, ids, corrected, md, generation_rows=8)
        assert spans == list(VERIFY)
        host_positions = torch.cat([torch.arange(p, p + n) for p, n in VERIFY]).cuda()
        with pytest.raises(ValueError, match="request 1 .* after 30 cached tokens"):
            check_call(state, ids, host_positions, md, generation_rows=8)


def test_diagnostic_mode_refuses_cuda_graph_capture():
    with prepared_step(CONTEXTS, GENERATIONS) as md:
        state = _call_state(True, [])
        ids, positions = _call_inputs()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with pytest.raises(RuntimeError, match="runs eagerly only"):
            with torch.cuda.graph(graph):
                check_call(state, ids, positions, md)


VOCAB = 151936


def test_token_ids_are_range_checked_on_the_host_for_direct_calls():
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    ids = torch.tensor([0, 5, VOCAB - 1], device="cuda")
    _check_ids(ids, VOCAB, ids.device, 16)
    for bad in (-1, VOCAB):
        with pytest.raises(ValueError, match=r"must be in \[0, 151936\)"):
            _check_ids(torch.tensor([3, bad], device="cuda"), VOCAB, ids.device, 16)


def test_engine_token_ids_are_asserted_on_the_device_without_reading_back():
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    ids = torch.tensor([0, 5, VOCAB - 1], device="cuda")
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        _check_ids(ids, VOCAB, ids.device, 16, values_on_host=False)
        with pytest.raises(RuntimeError):  # the host check reads the device back
            _check_ids(ids, VOCAB, ids.device, 16)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    static = ids.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _check_ids(static, VOCAB, static.device, 16, values_on_host=False)
    static.copy_(torch.tensor([7, 8, 9], device="cuda"))
    graph.replay()
    torch.cuda.synchronize()


_DEVICE_ASSERT_CHILD = """
import importlib
import torch
target = "tensorrt_llm._torch.modeling_v2.models.beam._tp4"
check_ids = importlib.import_module(target + ".component_bf16")._check_ids
ids = torch.tensor([3, {bad}], device="cuda")
check_ids(ids, {vocab}, ids.device, 16, values_on_host=False)
torch.cuda.synchronize()
print("NOT-REJECTED")
"""


@pytest.mark.parametrize("bad", [-1, VOCAB])
def test_out_of_range_engine_token_id_fails_the_device_assertion(bad):
    """The device assertion poisons its CUDA context, so it runs in a child process."""
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    child = subprocess.run(
        [sys.executable, "-c", _DEVICE_ASSERT_CHILD.format(bad=bad, vocab=VOCAB)],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert child.returncode != 0, child.stdout
    assert "NOT-REJECTED" not in child.stdout
    assert "token ids must be in [0, 151936)" in child.stderr or "assert" in child.stderr.lower()


_CAPTURED_DEVICE_ASSERT_CHILD = """
import importlib
import torch
target = "tensorrt_llm._torch.modeling_v2.models.beam._tp4"
check_ids = importlib.import_module(target + ".component_bf16")._check_ids
static = torch.tensor([3, 4], device="cuda")
graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph):
    check_ids(static, {vocab}, static.device, 16, values_on_host=False)
graph.replay()
torch.cuda.synchronize()
print("VALID-REPLAYED", flush=True)
static.copy_(torch.tensor([3, {bad}], device="cuda"))
graph.replay()
torch.cuda.synchronize()
print("NOT-REJECTED", flush=True)
"""


@pytest.mark.parametrize("bad", [-1, VOCAB])
def test_out_of_range_engine_token_id_fails_the_assertion_in_a_captured_replay(bad):
    """The engine path's check is captured once and fires on a replay whose ids are invalid.

    Graph replay runs no Python: a captured forward's only id check is the device assertion.
    A valid replay completes first; replaying the same graph with an out-of-range id in its
    static input must fail. The assertion poisons the CUDA context, so it runs in a child.
    """
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    child = subprocess.run(
        [sys.executable, "-c", _CAPTURED_DEVICE_ASSERT_CHILD.format(bad=bad, vocab=VOCAB)],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert "VALID-REPLAYED" in child.stdout, child.stderr[-2000:]
    assert child.returncode != 0, child.stdout
    assert "NOT-REJECTED" not in child.stdout
    assert "token ids must be in [0, 151936)" in child.stderr or "assert" in child.stderr.lower()


@pytest.mark.parametrize("diagnostics", [False, True], ids=["off", "on"])
@pytest.mark.parametrize(
    "fault,match",
    [
        ("ids_dtype", "torch.int64"),
        ("ids_shape", r"\[T\] or \[1, T\]"),
        ("rows", "do not fill"),
        ("positions_float", "integer tensor"),
        ("positions_count", "integer tensor"),
        ("positions_device", "integer tensor"),
        ("generation_rows", "exactly 2 tokens"),
        ("extra_kv_tokens", "extra KV tokens"),
        ("no_manager", "needs a KV cache manager"),
    ],
)
def test_call_rejects_malformed_required_inputs_in_every_mode(diagnostics, fault, match):
    with prepared_step(CONTEXTS, GENERATIONS) as md:
        state = _call_state(diagnostics, [])
        ids, positions = _call_inputs()
        kwargs = {}
        if fault == "ids_dtype":
            ids = ids.to(torch.int32)
        elif fault == "ids_shape":
            ids = ids.view(2, -1)
        elif fault == "rows":
            ids, positions = ids[:-1], positions[:-1]
        elif fault == "positions_float":
            positions = positions.float()
        elif fault == "positions_count":
            positions = positions[:-1]
        elif fault == "positions_device":
            positions = positions.cpu()
        elif fault == "generation_rows":
            kwargs["generation_rows"] = 2
        elif fault == "extra_kv_tokens":
            kwargs["extra_kv_tokens"] = 6
        else:
            md.kv_cache_manager = None
        with pytest.raises(ValueError, match=match):
            check_call(state, ids, positions, md, **kwargs)


def test_cache_manager_geometry_is_checked_once_per_manager():
    checks = []
    with prepared_step(CONTEXTS, GENERATIONS) as md:
        state = _call_state(False, checks)
        ids, positions = _call_inputs()
        for _ in range(3):
            check_call(state, ids, positions, md)
        assert checks == [md.kv_cache_manager]
    with prepared_step(CONTEXTS, GENERATIONS) as md:
        check_call(state, ids, positions, md)
        assert len(checks) == 2 and checks[-1] is md.kv_cache_manager


def test_rejected_cache_manager_is_checked_again():
    def reject(manager):
        raise ValueError("the KV cache manager must hold logical layers 0..51")

    with prepared_step(CONTEXTS, GENERATIONS) as md:
        state = _call_state(False, [])
        state.check_cache_manager = reject
        ids, positions = _call_inputs()
        for _ in range(2):
            with pytest.raises(ValueError, match="must hold logical layers"):
                check_call(state, ids, positions, md)
        assert state._checked_manager is None


@pytest.mark.parametrize(
    "contexts, spans, order, dtype, use_hook, reuse",
    [
        (1, [(0, 3), (7, 1), (8, 1)], [2, 4, 3], torch.int32, True, False),
        (0, [(3, 1), (7, 1), (8, 1)], [2, 0, 1], torch.int64, False, False),
        (0, [(3, 2), (7, 2)], [0, 1, 2, 3], torch.int32, True, True),
    ],
)
def test_verification_logits_follow_engine_order_without_reordering_hidden(
    contexts, spans, order, dtype, use_hook, reuse
):
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    ids = torch.arange(sum(n for _, n in spans), device="cuda")
    model = BeamFullModelNvfp4Sm103Tp4
    norm_inputs = []

    def norm(x):
        norm_inputs.append(x)
        return x

    state = SimpleNamespace(
        device=ids.device,
        diagnostics=False,
        _check_usable=lambda: None,
        check_call=lambda *a, **kw: (ids, None, spans),
        embed=lambda tokens, **kw: tokens[:, None].float(),
        block=lambda layer, x, *a, **kw: x,
        final_norm=norm,
        head=lambda x: x + 10,
    )
    state._select_rows = types.MethodType(model._select_rows, state)
    state._check_gather_ids = types.MethodType(model._check_gather_ids, state)
    verify = VerifyTarget(types.MethodType(model.forward, state))
    verify.traced.add("batched")
    width = spans[-1][1]
    spec = SimpleNamespace(
        runtime_draft_len=width - 1,
        runtime_tokens_per_gen_step=width,
        num_generations=len(spans) - contexts,
        maybe_capture_hidden_states=lambda *args: None,
        gather_ids=torch.tensor(order, dtype=dtype, device=ids.device),
        skip_verify_row_gather=use_hook
        and ModelingV2BeamFullModelNvfp4Sm103Tp4.runtime_hooks.skip_verify_row_gather,
    )
    attention = SimpleNamespace(num_contexts=contexts, num_seqs=len(spans))
    logits, hidden = verify.forward(attention, ids, ids, spec, extra_kv_tokens=0)
    assert torch.equal(logits[:, 0], ids[order].float() + 10)
    assert torch.equal(hidden[:, 0], ids.float())
    assert (norm_inputs[0] is hidden) == reuse


@pytest.mark.parametrize("diagnostics", [False, True], ids=["off", "on"])
def test_gather_id_values_are_compared_in_diagnostic_mode_only(diagnostics):
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    state = SimpleNamespace(
        device=torch.device("cuda", torch.cuda.current_device()), diagnostics=diagnostics
    )
    rows = [3, 4, 5]
    check = BeamFullModelNvfp4Sm103Tp4._check_gather_ids
    check(state, torch.tensor(rows, device="cuda"), rows)
    with pytest.raises(ValueError, match="gathers logits rows"):
        check(state, torch.tensor(rows[:2], device="cuda"), rows)
    with pytest.raises(ValueError, match="gathers logits rows"):
        check(state, torch.tensor(rows), rows)
    with pytest.raises(ValueError, match="int32 or int64"):
        check(state, torch.tensor(rows, device="cuda", dtype=torch.bool), rows)
    wrong = torch.tensor([3, 5, 4], device="cuda")
    if diagnostics:
        with pytest.raises(ValueError, match="need the rows"):
            check(state, wrong, rows)
    else:
        check(state, wrong, rows)
