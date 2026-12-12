# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Kimi K3.1 fp8_mqa_logits entry (DeepGEMM prefill logits).

On the GPU, each cell is a prefill chunk: per request a cached prefix and new query rows, the
chunk's keys back to back, each row's window its request's causal keys. Only the windows are
compared (the columns outside them hold unspecified values). A scheduled cell passes DeepGEMM's
schedule of the call.
"""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention.prefill_mqa_schedule import (
    _prefill_mqa_schedule,
    prefill_mqa_schedule,
    prewarm_prefill_mqa_schedule,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.fp8_mqa_logits import (  # noqa: E501
    fp8_mqa_logits as op,
)
from tensorrt_llm.deep_gemm import get_mqa_logits_metadata, get_num_sms

__extra_import_path__ = ["../../../..", ".", "../.."]
import _k31_dsa_inputs as inputs  # noqa: E402
from _k31_utils import on_sm, sample_cells  # noqa: E402
from _validating import certifying  # noqa: E402,F401

#: A boundary and a typical cell of ``op.CELLS``.
_CELLS = sample_cells(op.CELLS, size_key=None)[:2]


def _schedule(args: dict) -> torch.Tensor:
    """DeepGEMM's schedule of the call ``args`` describe."""
    return get_mqa_logits_metadata(
        args["cu_seqlen_ks"], args["cu_seqlen_ke"], args["k"].shape[0], args["q"].shape[1]
    )


def _build(spec, seed: int) -> dict:
    gen = torch.Generator().manual_seed(seed)
    ks, ke, num_keys = inputs.chunk_windows(spec["requests"], spec["q_rows"])
    rows = ks.shape[0]
    k, k_scale = inputs.keys(num_keys, spec["data"], gen)
    args = dict(
        q=inputs.queries(rows, spec["data"], gen),
        k=k.cuda(),
        k_scale=k_scale.cuda(),
        weights=inputs.weights(rows, spec["data"], gen),
        cu_seqlen_ks=ks,
        cu_seqlen_ke=ke,
    )
    if spec["scheduled"]:
        args["schedule_meta"] = _schedule(args)
    return args


@inputs.on_sm103
def test_midrange_prefill_schedule_dispatch(monkeypatch) -> None:
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention import dsa_indexer

    if get_num_sms() != 152:
        pytest.skip("requires a full GB300")
    rows, keys = 32, 16384
    args = _build(op.CELLS[0].spec | {"requests": ((keys - rows, rows),)}, 44)
    calls = []

    def schedule(*operands):
        calls.append(operands[2])
        return prefill_mqa_schedule(*operands)

    monkeypatch.setattr(dsa_indexer, "prefill_mqa_schedule", schedule)
    indexer = SimpleNamespace(use_fp4=False, _k31_perf=True, split_midrange_prefill_mqa=False)
    operands = [args[k] for k in ("q", "k", "k_scale", "weights", "cu_seqlen_ks", "cu_seqlen_ke")]
    reference = dsa_indexer.K31Indexer._call_mqa_logits(indexer, *operands)
    assert calls == []
    indexer.split_midrange_prefill_mqa = True
    actual = dsa_indexer.K31Indexer._call_mqa_logits(indexer, *operands)
    assert calls == [keys]
    valid = torch.arange(keys, device=actual.device) < args["cu_seqlen_ke"][:, None]
    assert torch.equal(actual[valid].view(torch.int32), reference[valid].view(torch.int32))


@inputs.on_sm103
@pytest.mark.parametrize("cell", _CELLS, ids=[c.why[:48] for c in _CELLS])
def test_certified_cells(cell, certifying):  # noqa: F811
    certifying(op)
    args = _build(cell.spec, inputs.seed_of(cell))
    out = op(**args)
    ref = op.reference(**args)
    torch.cuda.synchronize()
    window = torch.isfinite(ref)
    if cell.spec["data"] == "int":
        assert torch.equal(out[window], ref[window])
    else:
        kf = args["k"].double() * args["k_scale"].double()[:, None]
        band = inputs.accumulation_band(args["q"], kf, args["weights"], window)
        err = (out.double() - ref.double()).masked_fill(~window, 0).abs()
        assert (err <= band).all(), f"max excess {float((err - band).max()):.3e}"


@on_sm(103)
def test_prefill_schedule_replays_changed_windows():
    """A partial Q block, empty blocks and unaligned packed windows reproduce DeepGEMM's layout."""
    keys = 131_073
    rows = torch.arange(514, dtype=torch.int32, device="cuda")
    starts = (rows // 53) * 1237
    ends = (starts + rows * 17)[1:]
    starts = starts[1:]
    starts[4:8] = ends[4:8] = 0
    sms = get_num_sms()
    prewarm_prefill_mqa_schedule(starts.device, sms)
    compiled = _prefill_mqa_schedule.device_caches[starts.get_device()][0]
    num_compiled = len(compiled)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        schedule = prefill_mqa_schedule(starts, ends, keys, sms)
    graph.replay()
    assert len(compiled) == num_compiled
    assert torch.equal(schedule, get_mqa_logits_metadata(starts, ends, keys, 32))
    starts.zero_()
    ends.fill_(keys)
    graph.replay()
    assert torch.equal(schedule, get_mqa_logits_metadata(starts, ends, keys, 32))
