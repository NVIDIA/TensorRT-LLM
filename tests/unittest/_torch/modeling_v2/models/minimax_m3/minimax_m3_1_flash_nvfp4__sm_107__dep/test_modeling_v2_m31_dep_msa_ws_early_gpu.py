# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DEP_MSA_WS_EARLY on a GPU: the side-stream build of the decode reader's history scheduler gives the reader the
workspace the in-place build gives, eagerly and under graph replay, and a forward no reader takes it in still joins.
DEP_PAD_EARLY rides the same fork: the pad masks and the LC2 length copy built there are the in-place ones, every
replay, and the first LC2 call after the reader's join keeps PDL."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__dep import (  # noqa: E501
    msa_ws_early,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.msa.kernels import nvfp4_index_k

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

TILES = 1408


class _Metadata:
    """The MSA metadata's workspace cache (``msa_nvfp4_decode_workspace``) over its corrected lengths."""

    def __init__(self, rows):
        self.num_seqs, self.num_contexts = rows, 0
        self.msa_worst_case_max_k_tiles = TILES
        self.msa_seq_lens_cuda = torch.randint(
            1, 178_000, (rows,), device="cuda", dtype=torch.int32
        )
        self._msa_nvfp4_decode_ws = None
        self.builds = 0

    def msa_nvfp4_decode_workspace(self, rows, tiles):
        cached = self._msa_nvfp4_decode_ws
        if cached is None or cached[0] != rows or cached[1] != tiles:
            self.builds += 1
            cached = (
                rows,
                tiles,
                nvfp4_index_k.decode_history_workspace(self.msa_seq_lens_cuda[:rows], tiles),
            )
            self._msa_nvfp4_decode_ws = cached
        return cached[2]

    def drop(self):
        self._msa_nvfp4_decode_ws = None


def _expected(metadata):
    return nvfp4_index_k.decode_history_workspace(metadata.msa_seq_lens_cuda, TILES)


@pytest.fixture
def early(monkeypatch):
    model = msa_ws_early.EarlyWorkspace()
    assert model.install(torch.device("cuda", torch.cuda.current_device()))
    return model


def test_the_reader_gets_the_in_place_workspace(early):
    metadata = _Metadata(10)
    early.begin(metadata)
    assert "msa_nvfp4_decode_workspace" in metadata.__dict__ and metadata.builds == 1
    first = metadata.msa_nvfp4_decode_workspace(10, TILES)
    assert "msa_nvfp4_decode_workspace" not in metadata.__dict__
    again = metadata.msa_nvfp4_decode_workspace(10, TILES)
    torch.cuda.synchronize()
    assert first is again and metadata.builds == 1
    assert torch.equal(first, _expected(metadata))
    early.end()


def test_graph_replay_builds_each_replay_from_its_own_lengths(early):
    metadata = _Metadata(10)
    result = {}

    def forward():
        metadata.drop()
        early.begin(metadata)
        # Work the forward does before its first reader, on the main stream.
        result["pre"] = metadata.msa_seq_lens_cuda.float().sum()
        result["ws"] = metadata.msa_nvfp4_decode_workspace(10, TILES).clone()
        early.end()

    forward()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        forward()
    for _ in range(3):
        metadata.msa_seq_lens_cuda.copy_(
            torch.randint(1, 178_000, (10,), device="cuda", dtype=torch.int32)
        )
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(result["ws"], _expected(metadata))


DUMMY = 4095


def _pad_forward(early, metadata, slots, out):
    """A forward head under DEP_PAD_EARLY: fork (scheduler + masks + LC2 copy), main-stream work, the reader's first
    call (the join), then the first LC2 call's length lookup."""
    state = out["state"]
    spec = SimpleNamespace(batch_slot_ids=slots, dummy_slot_row=DUMMY, is_ragged_verify=False)
    rows = metadata.num_seqs * 8

    def extra(main):
        state.begin_early(metadata, spec, rows, early, main)

    assert early.begin(metadata, extra)
    out["pre"] = metadata.msa_seq_lens_cuda.float().sum()
    out["ws"] = metadata.msa_nvfp4_decode_workspace(metadata.num_seqs, TILES).clone()
    lens, launched = state.lc2_seq_lens_launched(metadata.msa_seq_lens_cuda[: metadata.num_seqs])
    out["launched"] = launched
    out["lens"] = lens.clone()
    out["mask"] = state.mask.clone()
    state.end()
    early.end()


def _stock(metadata, slots):
    pad = slots == DUMMY
    return metadata.msa_seq_lens_cuda.masked_fill(pad, 0), pad.repeat_interleave(8).to(torch.uint8)
