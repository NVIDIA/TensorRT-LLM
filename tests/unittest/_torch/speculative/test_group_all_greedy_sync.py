# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for the group-synchronized ``is_all_greedy_sample`` override.

Under ADP + LM-head TP with rejection sampling, the greedy-vs-advanced path
choice gates group collectives, so the model engine all-gathers the per-rank
flags and stores the group AND in ``SpecMetadata.group_all_greedy_sample``;
``_scan_one_model_sampling`` must then re-apply it on every rescan (populate
runs after the CUDA graph key is built and would otherwise resurrect the
rank-local value).

These tests call ``_scan_one_model_sampling`` unbound on a SimpleNamespace
stand-in, mirroring test_rejection_buffers_guard.py, so no GPU or full
SpecMetadata construction is needed.
"""

import itertools
import types

from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
from tensorrt_llm._torch.speculative.interface import SpecMetadata

_request_ids = itertools.count()


def _fake_request(temperature=None, top_k=None, top_p=None, min_p=None, slot=0):
    return types.SimpleNamespace(
        sampling_config=types.SimpleNamespace(
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            min_p=min_p,
            seed=None,
        ),
        state=LlmRequestState.GENERATION_IN_PROGRESS,
        py_seq_slot=slot,
        py_spec_sampling_params=None,
        py_logits_post_processors=None,
        py_request_id=next(_request_ids),
    )


def _fake_meta(group_all_greedy_sample=None):
    meta = types.SimpleNamespace(
        runtime_draft_len=2,
        is_ragged_verify=False,
        dummy_slot_row=0,
        spec_dec_mode=types.SimpleNamespace(use_one_engine=lambda: True),
        group_all_greedy_sample=group_all_greedy_sample,
        group_all_temperature_only=None,
        samples_from_vocab_shards=False,
        temperature_only_graphs=False,
        greedy_graphs=True,
        shard_temperature_only_graphs=True,
        _sampling_scan_cache=None,
        _logprob_state=[None, None],
    )
    # update_is_all_greedy_sample dispatches through self, so the stand-in needs the
    # method bound to itself -- calling the unbound SpecMetadata function with a plain
    # namespace is not enough.
    meta._scan_one_model_sampling = lambda requests: SpecMetadata._scan_one_model_sampling(
        meta, requests
    )
    return meta


def _scan(meta, requests):
    return SpecMetadata._scan_one_model_sampling(meta, requests)


def _refresh(meta, requests):
    return SpecMetadata.update_is_all_greedy_sample(meta, requests)


def test_local_value_used_when_no_group_sync():
    meta = _fake_meta(group_all_greedy_sample=None)
    _scan(meta, [_fake_request(), _fake_request()])
    assert meta.is_all_greedy_sample is True

    _scan(meta, [_fake_request(), _fake_request(temperature=0.8)])
    assert meta.is_all_greedy_sample is False


def test_group_override_pulls_greedy_rank_onto_advanced_path():
    # This rank's batch is all-greedy, but another rank in the LM-head-TP
    # group has a sampling request: the group AND (False) must win so the
    # whole group takes the advanced path together.
    meta = _fake_meta(group_all_greedy_sample=False)
    _scan(meta, [_fake_request(), _fake_request()])
    assert meta.is_all_greedy_sample is False


def test_group_override_survives_rescan():
    # populate_sampling_params_for_one_model rescans after the CUDA graph key
    # is built; the override must keep applying so the key, the buffers, and
    # the worker branches all agree.
    meta = _fake_meta(group_all_greedy_sample=False)
    for _ in range(3):
        _scan(meta, [_fake_request()])
        assert meta.is_all_greedy_sample is False


def test_group_override_true_keeps_greedy():
    meta = _fake_meta(group_all_greedy_sample=True)
    _scan(meta, [_fake_request()])
    assert meta.is_all_greedy_sample is True


def test_refresh_discards_warmup_group_value_for_real_request():
    meta = _fake_meta()

    # Model warmup carries no sampling parameters and is synchronized as an
    # all-greedy group decision.
    warmup = _fake_request()
    warmup.state = LlmRequestState.CONTEXT_INIT
    _scan(meta, [warmup])
    assert meta.is_all_greedy_sample is True
    meta.group_all_greedy_sample = True

    # The first real request requires rejection sampling. Refresh must derive
    # its local non-greedy value without reapplying the warmup decision; the
    # model engine synchronizes a fresh group value immediately afterwards.
    real_request = _fake_request(temperature=0.7, top_k=50, top_p=0.9)
    _refresh(meta, [real_request])

    assert meta.group_all_greedy_sample is None
    assert meta.is_all_greedy_sample is False
