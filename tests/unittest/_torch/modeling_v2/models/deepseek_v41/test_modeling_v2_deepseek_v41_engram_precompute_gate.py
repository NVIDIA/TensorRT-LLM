# SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Side-stream Engram precompute gate for DeepSeek-V4.1 attention-DP targets.

Eager forwards and wide steps above `_ENGRAM_PRECOMPUTE_MAX_ROWS` skip `_Engram.precompute` so
large group tensors stay on the main stream without cross-stream `record_stream` calls.
Multi-stream forwards within the row cap keep the side-stream overlap.
"""

from __future__ import annotations

import contextlib
import importlib
from types import SimpleNamespace as NS

import pytest
import torch

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget
from tensorrt_llm._torch.modules.multi_stream_utils import with_multi_stream
from tensorrt_llm._torch.utils import AuxStreamType

pytestmark = pytest.mark.cpu_only

_TARGETS = (
    "flash_nvfp4__sm_103__dep.modeling",
    "flash_nvfp4__sm_103__default.attention_dp.core",
)


def _import_target(mod_path: str):
    try:
        return importlib.import_module(
            f"tensorrt_llm._torch.modeling_v2.models.deepseek_v41.{mod_path}"
        )
    except NoTarget as error:
        pytest.skip(str(error))


class _FakeStream:
    def __init__(self, name: str):
        self.name = name
        self.waited_streams: list[_FakeStream] = []
        self.waited_events: list[_FakeEvent] = []

    def wait_stream(self, other: _FakeStream) -> None:
        self.waited_streams.append(other)

    def wait_event(self, event: _FakeEvent) -> None:
        self.waited_events.append(event)


class _FakeEvent:
    def __init__(self):
        self.recorded = False

    def record(self) -> None:
        self.recorded = True


class _FakeTable:
    def __init__(self, local_heads: int, head_dim: int, active_stream: list[_FakeStream]):
        self.shard_heads = True
        self.local_heads = local_heads
        self.head_dim = head_dim
        self._active_stream = active_stream
        self.calls: list[tuple[tuple[int, ...], bool, str]] = []

    def __call__(self, ids: torch.Tensor, background: bool = False) -> torch.Tensor:
        self.calls.append((tuple(ids.shape), background, self._active_stream[0].name))
        base = ids[:, : self.local_heads].to(torch.float32).unsqueeze(-1)
        offsets = torch.arange(self.head_dim, dtype=torch.float32).view(1, 1, -1)
        return (base + offsets * 0.25).to(torch.bfloat16)


def _build_fixture(monkeypatch, module, *, tp_size: int = 8, tp_rank: int = 0):
    caller = _FakeStream("main")
    side = _FakeStream("engram")
    active = [caller]
    recorded: list[tuple[tuple[int, ...], str]] = []
    allgather_calls: list[list[int]] = []

    @contextlib.contextmanager
    def _stream_ctx(s: _FakeStream):
        prev = active[0]
        active[0] = s
        try:
            yield
        finally:
            active[0] = prev

    monkeypatch.setattr(torch.cuda, "current_stream", lambda: active[0])
    monkeypatch.setattr(torch.cuda, "stream", _stream_ctx)
    monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)
    monkeypatch.setattr(
        torch.Tensor,
        "record_stream",
        lambda self, s: recorded.append((tuple(self.shape), getattr(s, "name", str(s)))),
    )

    def _fake_allgather(ids: torch.Tensor, mapping, dim: int, sizes):
        allgather_calls.append(list(sizes))
        total = sum(int(c) for c in sizes)
        cols = ids.shape[1]
        out = torch.arange(total * cols, dtype=ids.dtype).reshape(total, cols)
        start = sum(int(c) for c in sizes[: mapping.tp_rank])
        if ids.shape[0]:
            out[start : start + ids.shape[0]] = ids
        return out

    def _fake_alltoallv(local_flat: torch.Tensor, counts, group_ranks, local_rank: int):
        width = local_flat.shape[1]
        n = int(counts[local_rank])
        start = sum(int(c) for c in counts[:local_rank])
        local_slice = local_flat[start : start + n]
        # Stack one tensor per rank in the exchange group to mimic source-major head shards.
        return torch.stack([local_slice + r for r in range(len(counts))], dim=0).reshape(
            len(counts), n, width
        )

    monkeypatch.setattr(module, "engine_allgather", _fake_allgather)
    monkeypatch.setattr(module, "engine_alltoallv_tokens", _fake_alltoallv)
    monkeypatch.setattr(
        module,
        "csa2_mxfp8_linear",
        lambda emb, wkv, wkv_s, wkv_sw, wkv_alpha: emb,
    )
    monkeypatch.setattr(
        module,
        "engram_gate_fused",
        lambda x, kv, qw, kw, gw, eps: x + kv[:, : x.shape[-1]].unsqueeze(1),
    )

    mapping = NS(enable_attention_dp=True, tp_size=tp_size, tp_rank=tp_rank)
    table = _FakeTable(local_heads=3, head_dim=8, active_stream=active)

    engram = object.__new__(module._Engram)
    torch.nn.Module.__init__(engram)
    engram.mapping = mapping
    engram.hash_index = 0
    engram.group_start = 0
    engram.group_size = tp_size
    engram.group_ranks = list(range(tp_size))
    engram.cols = 3 * tp_size
    engram.head_dim = 8
    engram.hc = 2
    engram.dim = 16
    engram.eps = 1e-6
    engram.table = table
    engram.wkv = None
    engram.wkv_s = None
    engram.wkv_sw = None
    engram.wkv_alpha = None
    engram.q_weight = None
    engram.k_weight = None
    engram.gate_w = torch.ones(1)

    core = object.__new__(module.ModelingV2Core)
    torch.nn.Module.__init__(core)
    core.mapping = mapping
    core.layers = [NS(engram=engram)]
    core.aux_stream_dict = {AuxStreamType.EngramPrecompute: side}

    return NS(
        core=core,
        engram=engram,
        table=table,
        caller=caller,
        side=side,
        recorded=recorded,
        allgather_calls=allgather_calls,
    )


@pytest.mark.parametrize("mod_path", _TARGETS)
@pytest.mark.parametrize("rows_per_rank", [8, 16384])
def test_eager_steps_skip_side_stream_precompute(monkeypatch, mod_path, rows_per_rank):
    """Eager forwards (`do_multi_stream() == False`) never launch side-stream precompute."""
    module = _import_target(mod_path)
    fx = _build_fixture(monkeypatch, module)
    counts = [rows_per_rank] * 8
    engram_ids = torch.zeros((rows_per_rank, 1, fx.engram.cols), dtype=torch.int64)

    with with_multi_stream(False):
        assert fx.core._engram_precompute(engram_ids, NS(all_rank_num_tokens=counts)) is None
        assert fx.engram.precompute(engram_ids[:, 0], counts, fx.side) is None

    assert fx.allgather_calls == []
    assert fx.table.calls == []
    assert fx.recorded == []


@pytest.mark.parametrize("mod_path", _TARGETS)
def test_multi_stream_precompute_respects_row_cap(monkeypatch, mod_path):
    """Multi-stream forwards precompute up to `_ENGRAM_PRECOMPUTE_MAX_ROWS` and skip above it."""
    module = _import_target(mod_path)
    cap = module._ENGRAM_PRECOMPUTE_MAX_ROWS

    # At the exact cap: side-stream precompute runs with record_stream on both tensors.
    fx_at_cap = _build_fixture(monkeypatch, module, tp_size=4, tp_rank=0)
    counts_at_cap = [cap, 0, 0, 0]
    ids_at_cap = torch.zeros((cap, 1, fx_at_cap.engram.cols), dtype=torch.int64)
    with with_multi_stream(True):
        pre = fx_at_cap.core._engram_precompute(ids_at_cap, NS(all_rank_num_tokens=counts_at_cap))
    assert pre is not None and 0 in pre
    local, pre_counts, event = pre[0]
    assert pre_counts == counts_at_cap
    assert event.recorded is True
    assert fx_at_cap.table.calls == [((cap, fx_at_cap.engram.cols), True, "engram")]
    assert fx_at_cap.recorded == [
        ((cap, fx_at_cap.engram.cols), "engram"),
        (tuple(local.shape), "main"),
    ]

    # One row above the cap on a peer rank: even a rank with 4 local tokens skips precompute
    # so every rank stays aligned on collectives and avoids cross-stream record_stream calls.
    fx_over_cap = _build_fixture(monkeypatch, module, tp_size=4, tp_rank=1)
    counts_over_cap = [cap + 1, 4, 0, 0]
    ids_over_cap = torch.zeros((4, 1, fx_over_cap.engram.cols), dtype=torch.int64)
    with with_multi_stream(True):
        assert (
            fx_over_cap.core._engram_precompute(
                ids_over_cap, NS(all_rank_num_tokens=counts_over_cap)
            )
            is None
        )
        assert (
            fx_over_cap.engram.precompute(ids_over_cap[:, 0], counts_over_cap, fx_over_cap.side)
            is None
        )
    assert fx_over_cap.allgather_calls == []
    assert fx_over_cap.table.calls == []
    assert fx_over_cap.recorded == []


@pytest.mark.parametrize("mod_path", _TARGETS)
def test_inline_fallback_matches_precompute_bit_for_bit(monkeypatch, mod_path):
    """Inline main-stream lookup produces the exact bits of precomputed lookup."""
    module = _import_target(mod_path)
    fx = _build_fixture(monkeypatch, module, tp_size=4, tp_rank=1)
    counts = [3, 5, 2, 4]
    ids = torch.arange(5 * fx.engram.cols, dtype=torch.int64).reshape(5, fx.engram.cols)
    x = torch.arange(5 * fx.engram.hc * fx.engram.dim, dtype=torch.bfloat16).reshape(
        5, fx.engram.hc, fx.engram.dim
    )

    with with_multi_stream(True):
        pre = fx.engram.precompute(ids, counts, fx.side)
        assert pre is not None and pre[2] is not None
        assert fx.side.waited_streams == [fx.caller]
        assert not fx.caller.waited_events
        out_pre = fx.engram.forward(x, ids, counts, pre=pre)
        assert fx.caller.waited_events == [pre[2]]
        pre_same = fx.engram.precompute(ids, counts, fx.caller)
        assert pre_same is not None and pre_same[2] is None
        out_same = fx.engram.forward(x, ids, counts, pre=pre_same)

    with with_multi_stream(False):
        out_inline = fx.engram.forward(x, ids, counts, pre=None)

    assert fx.caller.waited_events == [pre[2]]
    assert torch.equal(out_inline, out_pre)
    assert torch.equal(out_same, out_pre)
