# SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Philox seed/offset uploads of a sampled one-model step, merged by the copy plan."""

import types
from typing import Optional

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.msa.copy_plan import msa_copy_plan
from tensorrt_llm._torch.pyexecutor import device_copy
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
from tensorrt_llm._torch.speculative.interface import (
    OneModelSamplingParams,
    SpecMetadata,
    SpeculativeDecodingMode,
)
from tensorrt_llm.sampling_params import LogprobMode

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
    pytest.mark.skipif(
        not (torch.cuda.is_available() and hasattr(torch.ops.trtllm, "step_inputs_scatter")),
        reason="torch.ops.trtllm.step_inputs_scatter is not registered",
    ),
]

MAX_DRAFT_LEN = 3
ROWS_PER_REQUEST = MAX_DRAFT_LEN + 1


def _meta() -> SpecMetadata:
    meta = SpecMetadata(
        max_num_requests=4, max_draft_len=MAX_DRAFT_LEN, max_total_draft_tokens=MAX_DRAFT_LEN
    )
    # A sampled batch: an all-greedy one uploads nothing.
    meta.is_all_greedy_sample = False
    return meta


def _request(slot: int, seed: Optional[int]) -> types.SimpleNamespace:
    return types.SimpleNamespace(
        state=LlmRequestState.GENERATION_IN_PROGRESS,
        py_seq_slot=slot,
        py_decoding_iter=0,
        py_request_id=slot,
        sampling_config=types.SimpleNamespace(seed=seed),
        py_spec_sampling_params=OneModelSamplingParams(
            temperature=0.7,
            top_k=torch.iinfo(torch.int32).max,
            top_p=0.9,
            min_p=0.0,
            is_greedy=False,
            # top_p=0.9 is not temperature-only sampling.
            is_temperature_only=False,
            seed=seed,
        ),
    )


def _populate(meta: SpecMetadata) -> None:
    requests = [_request(2, seed=1234), _request(0, seed=None)]
    normalized = [(0.7, 0, 0.9, 0.0, ROWS_PER_REQUEST) for _ in requests]
    meta._populate_request_rng_state(requests, normalized)


def _rng_state(meta: SpecMetadata) -> dict[str, torch.Tensor]:
    return {
        name: getattr(meta, name).clone()
        for name in ("request_seeds", "request_offsets", "seeds", "offsets")
    }


def test_packed_uploads_land_at_the_flush_with_the_plain_values() -> None:
    plain = _meta()
    _populate(plain)
    expected = _rng_state(plain)
    assert expected["seeds"].any()

    packed = _meta()
    pack = device_copy.DeviceCopier(
        msa_copy_plan(merge_rng=True), torch.device("cuda", torch.cuda.current_device())
    )
    with device_copy.active(pack):
        device_copy.begin()
        _populate(packed)
        before_flush = _rng_state(packed)
        device_copy.flush()
    after_flush = _rng_state(packed)

    for name, tensor in expected.items():
        assert torch.equal(after_flush[name], tensor), name
    # Staged, not copied: the buffers still hold their zero init until the flush.
    assert not torch.equal(before_flush["seeds"], expected["seeds"])


def test_graph_replay_reads_the_current_philox_window() -> None:
    plain, packed = _meta(), _meta()
    requests = [_request(2, seed=1234), _request(0, seed=None)]
    requests[0].py_return_log_probs = True
    requests[0].py_logprobs_mode = LogprobMode.RAW
    # The first sampler allocation sets the worker seed. Start in reverse order so
    # the slot IDs and logprob divisors change on both replays.
    with torch.random.fork_rng():
        for meta in (plain, packed):
            meta.spec_dec_mode = SpeculativeDecodingMode.DSPARK
            meta.runtime_draft_len = MAX_DRAFT_LEN
            meta.use_rejection_sampling = True
            meta.vocab_size = 32
            meta.populate_sampling_params_for_one_model(requests[::-1])
    plan = msa_copy_plan(in_graph=True, parallel_scatter=True, early_copy=True, merge_rng=True)
    copier = device_copy.DeviceCopier(plan, torch.device("cuda", torch.cuda.current_device()))
    graph = torch.cuda.CUDAGraph()
    assert packed.batch_slot_ids is not None and plain.batch_slot_ids is not None
    assert (
        packed.request_logprob_divisors is not None and plain.request_logprob_divisors is not None
    )
    torch.cuda.synchronize()
    with device_copy.active(copier), torch.cuda.graph(graph):
        assert device_copy.capture_prologue() is copier
        observed = _rng_state(packed)
        observed["batch_slot_ids"] = packed.batch_slot_ids[: len(requests)].clone()
        observed["request_logprob_divisors"] = packed.request_logprob_divisors.clone()

    previous_offset = 0
    for seeded_row, batch in enumerate((requests, requests[::-1])):
        plain.populate_sampling_params_for_one_model(batch)
        expected = _rng_state(plain)
        expected["batch_slot_ids"] = plain.batch_slot_ids[: len(batch)]
        expected["request_logprob_divisors"] = plain.request_logprob_divisors
        offset = expected["request_offsets"][seeded_row].item()
        assert offset > previous_offset
        previous_offset = offset
        with device_copy.active(copier):
            device_copy.begin()
            packed.populate_sampling_params_for_one_model(batch)
            # An eager slot-ID upload would also flush the four Philox copies.
            for name in observed:
                assert copier.writes_pending(getattr(packed, name)), name
            device_copy.flush(in_graph=True)
        assert copier._pack is not None
        assert copier._pack.ghost[:16].view(torch.int64).tolist() == [len(observed), 0]
        graph.replay()
        copier.on_graph_replay()
        for name, tensor in expected.items():
            assert torch.equal(observed[name], tensor), name


def test_logprob_divisors_clear_retired_rows_and_retry_after_discard() -> None:
    meta = _meta()
    meta.prepare_logprob_buffers()
    dst = meta.request_logprob_divisors
    assert dst is not None
    copier = device_copy.DeviceCopier(msa_copy_plan(merge_rng=True), dst.device)
    with device_copy.active(copier):
        for values, count in [((1.0, 2.0, 3.0), 3), ((4.0,), 3), (None, 4)]:
            meta._logprob_state[1] = values
            device_copy.begin()
            meta._populate_logprob_params()
            assert copier._pack is not None
            assert copier._pack.h2d[0][2] == count * dst.element_size()
            device_copy.flush()
            rows = list(values or ())
            assert dst.tolist() == rows + [0.0] * (4 - len(rows))

        meta._logprob_state[1] = (7.0, 8.0)
        device_copy.begin()
        meta._populate_logprob_params()
        device_copy.discard()
        device_copy.begin()
        meta._populate_logprob_params()
        assert copier.writes_pending(dst)
        device_copy.flush()
        assert dst.tolist() == [7.0, 8.0, 0.0, 0.0]


def test_without_an_open_pack_the_uploads_are_plain_copies() -> None:
    plain = _meta()
    _populate(plain)
    expected = _rng_state(plain)
    assert expected["seeds"].any()

    packed = _meta()
    copier = device_copy.DeviceCopier(
        msa_copy_plan(merge_rng=True), torch.device("cuda", torch.cuda.current_device())
    )
    with device_copy.active(copier):
        _populate(packed)

    actual = _rng_state(packed)
    # The seeded request is batch row 0.
    assert actual["request_seeds"][0].item() == 1234
    for name, tensor in actual.items():
        assert torch.equal(tensor, expected[name]), name
