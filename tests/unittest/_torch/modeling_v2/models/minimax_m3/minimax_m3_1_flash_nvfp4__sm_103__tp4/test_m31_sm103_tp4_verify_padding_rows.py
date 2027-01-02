# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MiniMax-M3.1-Flash sm_103 tp4 DSpark worker's verify padding rows (`M3DSparkWorker._zero_padding_rows`).

On one sm_103 GPU, each result must equal the engine's `SpecWorkerBase._zero_padding_rows` bit for bit. On the verify
rows of a decode-only uniform step, where the worker's checks pass, the family op zeroes the padding rows in place.
That also holds in a CUDA graph whose padding requests change between replays. Every other call returns the engine's
own result."""

import types

import pytest
import torch

from tensorrt_llm._torch.speculative import interface
from tensorrt_llm._torch.speculative.interface import SpecWorkerBase

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="the verify padding rows run on sm_103",
)

VOCAB = 200064
ROWS = 8  # verify rows of a request
DUMMY = 33  # the padding requests' slot


@pytest.fixture(scope="module")
def worker():
    from tensorrt_llm._torch.modeling_v2._router_index import NoTarget
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.native import family_ops

    try:
        from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__tp4 import (  # noqa: E501
            dspark,
        )
    except NoTarget as exc:
        pytest.skip(str(exc))
    op = getattr(family_ops(), "minimax_m31_zero_padding_rows", None)
    if op is None:
        pytest.skip("this build does not carry minimax_m31_zero_padding_rows")
    # prebuild sets the op at load; the method reads no other worker state, so a bare instance stands in.
    w = object.__new__(dspark.M3DSparkWorker)
    w._zero_rows = op
    return w


@pytest.fixture(autouse=True)
def stock_fills(monkeypatch):
    """The reference is the engine's own fill: no target fill override, no cheap padding rows."""
    monkeypatch.setattr(interface, "_PADDING_FILL_OVERRIDE", None)
    monkeypatch.setattr(interface, "_CHEAP_PADDING_ROWS", False)


def _meta(slots, *, dtype=torch.int64, ragged=False):
    """Spec metadata with the generation requests' slots first; two more entries stand for the unused tail of the
    `max_num_requests` buffer."""
    lens = torch.full((len(slots),), ROWS, dtype=torch.int32, device="cuda")
    return types.SimpleNamespace(
        batch_slot_ids=torch.tensor(list(slots) + [5, 6], dtype=dtype, device="cuda"),
        dummy_slot_row=DUMMY,
        is_ragged_verify=ragged,
        verify_lens=lens if ragged else None,
        total_verify_tokens=len(slots) * ROWS if ragged else None,
    )


def _slots(batch, padding):
    live = list(range(1, batch + 1))
    if padding == "none":
        return live
    if padding == "last":
        return live[:-1] + [DUMMY]
    if padding == "all":
        return [DUMMY] * batch
    return [DUMMY if i % 2 else s for i, s in enumerate(live)]  # "some": every second request


def _logits(slots, seed):
    """Verify logits; a padding request decodes from uninitialized state, so its rows can hold NaN and inf, as here."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(len(slots) * ROWS, VOCAB, generator=g, device="cuda") * 4
    pad = (torch.tensor(slots, device="cuda") == DUMMY).repeat_interleave(ROWS)
    x[pad, 0::3] = float("nan")
    x[pad, 1::3] = float("inf")
    return x


def _bits(t):
    return t.view(torch.int32)


@pytest.mark.parametrize(
    "batch,padding",
    [(1, "none"), (1, "all"), (2, "last"), (4, "some"), (8, "none"), (8, "last"), (8, "some")],
)
def test_verify_rows_zeroed_in_place(worker, batch, padding):
    slots = _slots(batch, padding)
    meta = _meta(slots)
    logits = _logits(slots, seed=batch * 10 + len(padding))
    want = SpecWorkerBase._zero_padding_rows(
        logits.clone(), meta, 0, batch, ROWS, packed_verify=True
    )
    x = logits.clone()
    got = worker._zero_padding_rows(x, meta, 0, batch, ROWS, packed_verify=True)
    assert got.data_ptr() == x.data_ptr()
    assert torch.equal(_bits(got), _bits(want))


def test_in_a_cuda_graph_the_padding_follows_the_slot_ids(worker):
    batch = 4
    meta = _meta([1, 2, 3, 4])
    static = _logits([1, 2, 3, 4], seed=7)
    worker._zero_padding_rows(static, meta, 0, batch, ROWS, packed_verify=True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = worker._zero_padding_rows(static, meta, 0, batch, ROWS, packed_verify=True)
    for slots in ([1, 2, 3, DUMMY], [DUMMY] * batch, [1, DUMMY, 3, DUMMY], [1, 2, 3, 4]):
        meta.batch_slot_ids[:batch].copy_(torch.tensor(slots, device="cuda"))
        fresh = _logits(slots, seed=sum(slots))
        static.copy_(fresh)
        graph.replay()
        want = SpecWorkerBase._zero_padding_rows(fresh, meta, 0, batch, ROWS, packed_verify=True)
        assert torch.equal(_bits(out), _bits(want))


def test_every_other_call_takes_the_engine_path(worker, monkeypatch):
    """The calls the op must not take: draft rows, a context request, ragged verification, cheap padding rows, int32
    slots, row-strided or misaligned logits. Each call here gets the engine's result as a new tensor, the caller's
    logits unchanged."""
    slots = [1, DUMMY, 3, DUMMY]
    logits = _logits(slots, seed=3)

    def check(meta, num_contexts, batch_size, buf=None, **kwargs):
        x = logits.clone() if buf is None else buf.copy_(logits)
        got = worker._zero_padding_rows(x, meta, num_contexts, batch_size, ROWS, **kwargs)
        want = SpecWorkerBase._zero_padding_rows(
            logits.clone(), meta, num_contexts, batch_size, ROWS, **kwargs
        )
        assert got.data_ptr() != x.data_ptr()
        assert torch.equal(_bits(x), _bits(logits))
        assert torch.equal(_bits(got), _bits(want))

    check(_meta(slots), 0, 4)
    check(_meta([9] + slots), 1, 5, packed_verify=True)
    check(_meta(slots, ragged=True), 0, 4, packed_verify=True)
    check(_meta(slots, dtype=torch.int32), 0, 4, packed_verify=True)
    # Rows inside a wider buffer, and rows that start 4 bytes past an aligned address.
    rows = logits.shape[0]
    strided = torch.empty(rows, VOCAB + 4, device="cuda")[:, :VOCAB]
    shifted = torch.empty(rows * VOCAB + 1, device="cuda")[1:].view(rows, VOCAB)
    check(_meta(slots), 0, 4, buf=strided, packed_verify=True)
    check(_meta(slots), 0, 4, buf=shifted, packed_verify=True)
    monkeypatch.setattr(interface, "_CHEAP_PADDING_ROWS", True)
    check(_meta(slots), 0, 4, packed_verify=True)
