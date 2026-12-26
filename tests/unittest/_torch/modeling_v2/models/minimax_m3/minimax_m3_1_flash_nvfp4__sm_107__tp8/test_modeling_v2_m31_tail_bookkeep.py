# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""M3DSparkWorker's tail-bookkeeping ``_rng_state_per_request`` override must match the engine's in-tree
SpecWorkerBase rows bit for bit inside ``torch.cuda.graph``. It imports the sm_107 target's dspark module and needs
CUDA."""

import importlib
import types

import pytest
import torch

from tensorrt_llm._torch.modeling_v2._native import NoTarget
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
from tensorrt_llm._torch.speculative import interface
from tensorrt_llm.llmapi.llm_args import AdvancedSamplingMode

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
    reason="imports the sm_107 target's worker; CUDA buffers",
)

K = 7
# (temperature, top_k, top_p, min_p, seed): unseeded, int64-edge seed, a uint64 seed (negative as int64).
REQUESTS = [
    (0.7, 0, 0.9, 0.0, None),
    (1.3, 17, 0.5, 0.05, (1 << 63) - 1),
    (0.25, 3, 1.0, 0.2, (1 << 64) - 1),
]


def _meta(on: bool):
    meta = interface.SpecMetadata(
        max_num_requests=8,
        max_draft_len=K,
        max_total_draft_tokens=K,
        spec_dec_mode=interface.SpeculativeDecodingMode.DSPARK,
    )
    meta.runtime_draft_len = K
    meta.advanced_sampling_mode = AdvancedSamplingMode.NO_TOPK
    meta.use_rejection_sampling = True
    meta.vocab_size = meta.draft_vocab_size = 64
    meta.tail_bookkeep = on
    return meta


def _populate(meta, params) -> None:
    temperature, top_k, top_p, min_p, seed = params
    request = types.SimpleNamespace(
        sampling_config=types.SimpleNamespace(
            temperature=temperature, top_k=top_k, top_p=top_p, min_p=min_p, seed=seed
        ),
        state=LlmRequestState.GENERATION_IN_PROGRESS,
        py_seq_slot=3,
        py_request_id=7,
        py_decoding_iter=0,
        py_spec_sampling_params=None,
    )
    meta.populate_sampling_params_for_one_model([request])
    assert not meta.is_all_greedy_sample


def _rows(rng, worker, meta):
    """The accept row, then the draft block's rows."""
    accept = rng(worker, meta, 0, 1, slot=meta.rng_accept_slot)
    return accept + rng(worker, meta, 0, 1, repeat=K, slot=meta.rng_draft_slot(0))


def test_rng_rows_in_a_cuda_graph_match_the_in_tree_rows():
    """Captured on the first request's populate, replayed after each later one (same buffers, new values)."""
    try:
        module = "tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp8.dspark"
        worker_cls = importlib.import_module(module).M3DSparkWorker
    except NoTarget as exc:
        pytest.skip(str(exc))
    worker = object.__new__(worker_cls)  # the override reads only these fields
    worker.mapping = types.SimpleNamespace(enable_attention_dp=False, tp_size=1, tp_rank=0)
    worker._d2t = None
    worker.force_num_accepted_tokens = 0.0
    on, off = _meta(True), _meta(False)
    _populate(on, REQUESTS[0])
    _populate(off, REQUESTS[0])

    def step():
        worker._tailbk_win = None  # the forward's reset
        return _rows(type(worker)._rng_state_per_request, worker, on)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        step()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = step()
    for params in REQUESTS[1:]:
        _populate(on, params)
        _populate(off, params)
        graph.replay()
        want = _rows(interface.SpecWorkerBase._rng_state_per_request, worker, off)
        torch.cuda.synchronize()
        assert captured and len(captured) == len(want), params
        for got, ref in zip(captured, want, strict=True):
            assert got.dtype == ref.dtype == torch.int64 and got.is_contiguous(), params
            assert torch.equal(got, ref), f"{params}: {got.tolist()} vs {ref.tolist()}"
