# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""SM103 Engram kernel parity and stream ordering."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.models import modeling_deepseekv41 as v41
from tensorrt_llm._torch.modules.engram.adp_exchange import EngramAdpExchange
from tensorrt_llm._torch.modules.engram.functional import engram_sm103_supported
from tensorrt_llm._torch.modules.mhc.mhc_lowm import MoeCombinePlane


@pytest.fixture(autouse=True)
def _require_sm103() -> None:
    if not engram_sm103_supported():
        pytest.skip("Requires native SM103 Engram kernels")


def _inputs(m: int) -> tuple[torch.Tensor, ...]:
    def bf16(*shape: int) -> torch.Tensor:
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16)

    return (
        bf16(m, 4, 5120),
        torch.randn(m, 4, device="cuda"),
        torch.randn(m, 16, device="cuda"),
        bf16(m, 25600),
        torch.randn(4, 5120, device="cuda"),
        torch.randn(m, 4, device="cuda"),
        bf16(5120),
    )


@pytest.mark.parametrize("post", [False, True])
def test_engram_ll_sm103(post: bool) -> None:
    torch.manual_seed(913)
    m = 8
    hidden, pm, cm, *rest = _inputs(m)
    x = torch.randn(m, 5120, device="cuda", dtype=torch.bfloat16) if post else None
    args = (x, hidden, pm if post else None, cm if post else None, *rest)
    op = torch.ops.trtllm.engram_fused_gate_collapse_norm
    out = (torch.empty_like(hidden), torch.empty_like(hidden[:, 0, :]))
    ref = tuple(torch.empty_like(t) for t in out)
    mask = torch.ones(m, device="cuda", dtype=torch.uint8)
    op(*args, *out)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        op(*args, *out)
    hidden.neg_()
    graph.replay()
    # A mask selects the full-size kernel, with every row still active.
    op(*args, *ref, token_mask=mask)
    for actual, expected in zip(out, ref):
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


def test_engram_fp4_fold_sm103() -> None:
    torch.manual_seed(411)
    m = 3
    args = _inputs(m)
    q = torch.randint(256, (m, 6, 2560), dtype=torch.uint8, device="cuda")
    scales = torch.rand(m, 6, 320, dtype=torch.bfloat16, device="cuda")
    ids = torch.arange(6, device="cuda").repeat(m, 1)
    ids[0, 0] = -1
    ids[1, 5] = 6
    scales[ids.remainder(7) == 6] = torch.nan
    shared = torch.randn(m, 5120, dtype=torch.bfloat16, device="cuda")
    fold = MoeCombinePlane(shared, q, ids, 6, fp4_scales=scales)
    assert fold.engram_fp4_inputs(m) is not None
    # All E2M1 codes, including negative zero. Odd columns use the high nibble.
    lut = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device="cuda")
    lut = torch.cat((lut, -lut))
    codes = torch.stack((q & 15, q >> 4), dim=-1).flatten(-2)
    values = lut[codes.long()] * (scales.float() * (1 / 6)).repeat_interleave(16, -1)
    values.masked_fill_(((ids < 0) | (ids >= 6)).unsqueeze(-1), 0)
    reduced = torch.zeros_like(shared, dtype=torch.float32)
    for slot in values.unbind(1):
        reduced += slot
    x = shared + reduced.bfloat16()
    assert torch.equal(fold.finalize(), x)
    mask = torch.tensor([1, 0, 1], device="cuda", dtype=torch.uint8)
    out = (
        torch.empty_like(args[0]),
        torch.empty_like(shared),
        torch.empty_like(shared, dtype=torch.uint8),
        torch.empty(128 * 160, dtype=torch.uint8, device="cuda"),
    )
    ref = tuple(torch.empty_like(t) for t in out)
    op = torch.ops.trtllm.engram_fused_gate_collapse_norm
    op(x, *args, *ref, mask, valid_rows=2)
    op(shared, *args, *out, mask, valid_rows=2, packed=q, scales=scales, experts=ids, num_experts=6)
    for actual, expected in zip(out, ref):
        assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
    with pytest.raises(RuntimeError, match="Invalid Engram FP4"):
        op(shared, *args, *out, packed=q, scales=scales[:, :, :-1], experts=ids, num_experts=6)
    fold.topk_idx = ids.int()
    assert fold.engram_fp4_inputs(m) is None
    assert torch.equal(fold.finalize(), x)
    fold.topk_idx = ids
    fold.is_live = lambda: False
    with pytest.raises(RuntimeError, match="overwritten"):
        fold.engram_fp4_inputs(m)
    with pytest.raises(RuntimeError, match="overwritten"):
        fold.finalize()


def test_engram_side_hash_sm103(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run native hash, push and receive against a one-rank peer buffer."""
    cap = 1024
    size = EngramAdpExchange.buffer_bytes(1, cap, 1, 128, 1, use_sm103=True)
    buf = torch.zeros(size, device="cuda", dtype=torch.uint8)
    ex = EngramAdpExchange(0, 1, [buf.data_ptr()], cap, 1, 128, 1, keepalive=buf, use_sm103=True)
    weight = (
        torch.arange(8, device="cuda")
        .float()
        .view(8, 1)
        .expand(8, 128)
        .to(torch.float8_e4m3fn)
        .contiguous()
    )
    scale = torch.full((8, 4), 127, device="cuda", dtype=torch.uint8)
    table = SimpleNamespace(
        dtype=torch.bfloat16,
        block_size=32,
        mxfp4=False,
        num_local_heads=1,
        head_start=0,
        offsets=torch.zeros(1, device="cuda", dtype=torch.long),
        storage=lambda: (weight, scale),
    )
    stream = torch.cuda.Stream()
    module = SimpleNamespace(
        multi_head_embedding=table,
        stream=stream,
        sync_event=torch.cuda.Event(),
        exchange_start=0,
        exchange_size=1,
        kv_proj=lambda x: x + 1,
    )
    model = v41.DeepseekV41Model.__new__(v41.DeepseekV41Model)
    torch.nn.Module.__init__(model)
    model.layers = [None, SimpleNamespace(engram=module)]
    model._engram_adp_exchange = ex
    model._engram_exchange_layers = (1,)
    caller = torch.cuda.current_stream()
    waits = []
    wait_event = torch.cuda.Stream.wait_event

    def trace_wait(s: torch.cuda.Stream, event: torch.cuda.Event) -> None:
        if s == caller:
            waits.append(event)
        wait_event(s, event)

    monkeypatch.setattr(torch.cuda.Stream, "wait_event", trace_wait)
    for m, maximum, adp in [
        (0, 192, True),
        (192, 192, True),
        (192, 193, True),
        (193, 193, True),
        (8, 8, False),
        (1024, 1024, True),
    ]:
        md = SimpleNamespace(
            mapping=SimpleNamespace(enable_attention_dp=adp),
            num_tokens=m,
            num_ctx_tokens=0,
            all_rank_num_tokens=[m, maximum],
        )
        ids = torch.arange(m, device="cuda").remainder_(8).unsqueeze(-1)
        model._engram_forward_hashes = {1: ids}
        lookup = model._precompute_engram_exchange(1, ids, torch.bfloat16, md)
        assert lookup is not None
        side = adp and maximum <= 192
        assert (lookup.round.hash_done is not None) == side
        embeddings: dict[int, object] = {1: lookup}
        callback = model._engram_after_attention_callback(0, embeddings, md)
        assert (callback is not None) == (adp and m != 1024)
        waits.clear()
        if callback is not None:
            callback()
        assert (ex.hash_done in waits) == side
        module.sync_event.wait(caller)
        result = embeddings[1]
        assert isinstance(result, v41._PrecomputedEngramKV) == (callback is not None and m > 0)
        if isinstance(result, v41._PrecomputedEngramKV):
            actual = result.kv
        else:
            actual = lookup.receive() + 1
        assert torch.equal(actual, (ids + 1).expand(m, 128).bfloat16())


def test_engram_adp_encoder_replay_sm103() -> None:
    """Stage both layers before encoder replay. Its eager breaks only visit Engram layers."""
    rows = 128
    size = EngramAdpExchange.buffer_bytes(1, rows, 1, 128, 2, use_sm103=True)
    buf = torch.zeros(size, device="cuda", dtype=torch.uint8)
    ex = EngramAdpExchange(0, 1, [buf.data_ptr()], rows, 1, 128, 2, keepalive=buf, use_sm103=True)
    model = v41.DeepseekV41Model.__new__(v41.DeepseekV41Model)
    torch.nn.Module.__init__(model)
    model._engram_adp_exchange = ex
    model._engram_exchange_layers = (1, 14)
    model._encoder_pass_graph = object()
    model.layers = [None] * 15
    md = SimpleNamespace(
        mapping=SimpleNamespace(enable_attention_dp=True),
        num_tokens=rows,
        all_rank_num_tokens=[rows] * 4,
        decoder_replay_plan=None,
    )
    assert model._engram_precompute_start_layer(14, md) == 6
    md.decoder_replay_plan = object()
    hashes = {i: torch.zeros((rows, 1), device="cuda", dtype=torch.int64) for i in (1, 14)}
    model._engram_forward_hashes = hashes
    lookups = {}
    for i, ids in hashes.items():
        weight = torch.full((1, 128), i, device="cuda").to(torch.float8_e4m3fn)
        scale = torch.full((1, 4), 127, device="cuda", dtype=torch.uint8)
        table = SimpleNamespace(
            dtype=torch.bfloat16,
            block_size=32,
            mxfp4=False,
            num_local_heads=1,
            head_start=0,
            offsets=torch.zeros(1, device="cuda", dtype=torch.long),
            storage=lambda w=weight, s=scale: (w, s),
        )
        module = SimpleNamespace(
            multi_head_embedding=table,
            stream=torch.cuda.Stream(),
            sync_event=torch.cuda.Event(),
            exchange_start=0,
            exchange_size=1,
        )
        model.layers[i] = SimpleNamespace(engram=module)
        assert model._engram_precompute_start_layer(i, md) == 0
        lookup = model._precompute_engram_exchange(i, ids, torch.bfloat16, md)
        assert lookup is not None and lookup.round.hash_done is None
        lookups[i] = lookup
    assert model._engram_after_attention_callback(0, lookups, md) is None
    for i, lookup in lookups.items():
        model.layers[i].engram.sync_event.wait()
        assert torch.all(lookup.receive() == i)
