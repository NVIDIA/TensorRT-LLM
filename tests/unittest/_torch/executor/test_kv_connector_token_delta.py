# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests: TRTLLM_KV_CONNECTOR_TOKEN_DELTA reports the same RequestData without re-reading a context prompt."""

from tensorrt_llm._torch.pyexecutor.connectors import kv_cache_connector as K
from tensorrt_llm.bindings import LlmRequestState


class _Req:
    def __init__(self, prompt, chunk):
        self.request_id = 7
        self._tokens = list(prompt)
        self.state = LlmRequestState.CONTEXT_INIT
        self.context_current_position = 0
        self.context_chunk_size = chunk
        self.kv_cache_retention_config = None
        self.cache_salt = None
        self.get_tokens_calls = 0
        self.py_draft_tokens = None

    @property
    def context_remaining_length(self):
        return len(self._tokens) - self.context_current_position

    def get_tokens(self, beam):
        self.get_tokens_calls += 1
        return list(self._tokens)

    def get_num_tokens(self, beam):
        return len(self._tokens)


class _Kv:  # a V1-style manager (the V2 isinstance check is False): cache indices grow with the chunks
    def __init__(self):
        self.pages = []

    def get_cache_indices(self, req):
        return list(self.pages)

    def commit_and_get_block_hashes(self, req):
        return []


def _run(delta, monkeypatch):
    monkeypatch.setattr(K, "_TOKEN_DELTA", delta)
    req, kv = _Req(range(1000, 1100), chunk=32), _Kv()
    out_req = K.KvCacheConnectorSchedulerOutputRequest()
    seen = []
    while req.context_remaining_length > 0:
        kv.pages.extend(range(len(kv.pages), len(kv.pages) + 1))
        d = out_req.update_and_build_data(req, kv)
        seen.append(
            (list(d.new_tokens), list(d.new_block_ids), d.computed_position, d.num_scheduled_tokens)
        )
        req.context_current_position += min(req.context_chunk_size, req.context_remaining_length)
    return seen, req.get_tokens_calls


def test_token_delta_same_output_one_prompt_read(monkeypatch):
    base, base_reads = _run(False, monkeypatch)
    delta, delta_reads = _run(True, monkeypatch)
    assert delta == base
    assert base_reads == 4 and delta_reads == 1


def test_token_delta_rereads_when_tokens_grow(monkeypatch):
    monkeypatch.setattr(K, "_TOKEN_DELTA", True)
    req, kv = _Req(range(10), chunk=32), _Kv()
    out_req = K.KvCacheConnectorSchedulerOutputRequest()
    out_req.update_and_build_data(req, kv)
    req._tokens.append(99)  # a generated token: length changes, so the list is read again
    req.state = LlmRequestState.GENERATION_IN_PROGRESS
    d = out_req.update_and_build_data(req, kv)
    assert list(d.new_tokens) == [99] and req.get_tokens_calls == 2
