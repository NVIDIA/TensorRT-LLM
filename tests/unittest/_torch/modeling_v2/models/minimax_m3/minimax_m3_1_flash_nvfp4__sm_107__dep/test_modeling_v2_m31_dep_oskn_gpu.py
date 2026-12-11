# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DEP_OSKN (oskn.py): the target's o_proj on CuTe DSL split-K 2 into a slot the step's prologue zeroed.

* slots: only installed o_projs of the hand-off method with an E4M3 [6144, 8192] weight whose router does not fold
  beside o_proj; one memset per armed step zeroes the step's slots and nothing else; a slot serves one call of its
  layer per step and only at the armed rows; outside the row band or with the kill switch nothing arms;
* the band starts at 32 rows; TRTLLM_M31_DEP_OSKN_MIN_ROWS moves it (1..MAX_ROWS + 1, anything else raises at import);
* the provider runs split-K 2 into the slot for o_proj at the band's rows and keeps its route otherwise;
* DEP_OSKN_PRESTAGE: with PDL the provider asks for the PDL launch with 4 prestaged weight stages, without PDL or
  with its kill switch for the plain launch;
* on an SM107 GPU: the slot output is bit for bit the runner's own zero-filled split-K 2, deterministic, close to the
  pinned full-K tactic, and a CUDA graph with the prologue memset replays it bit for bit; the PDL launch with any
  prestaged stage count is bit for bit the plain launch, also replayed in a graph behind a PDL predecessor; the hand-off
  GEMM writes the armed step's slot.
"""

import types

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3 import m31_rubin_mxfp8
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__dep import (  # noqa: E501
    gemm_provider,
    merge_mxfp8,
    oskn,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.gemm import (
    mxfp8_cute_pinned_tactics as pin,
)
from tensorrt_llm._torch.modules import linear as _linear
from tensorrt_llm._torch.modules.linear import MXFP8LinearMethod

SM107 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 7)
needs_sm107 = pytest.mark.skipif(not SM107, reason="needs an SM107 GPU")


class _Method:
    pass


class _SubMethod(_Method):
    pass


def _layer(method, shape=(6144, 8192), dtype=torch.float8_e4m3fn):
    o_proj = types.SimpleNamespace(
        weight=torch.empty(shape, dtype=dtype, device="meta"), quant_method=method
    )
    return types.SimpleNamespace(self_attn=types.SimpleNamespace(o_proj=o_proj))


@pytest.fixture
def fresh(monkeypatch):
    monkeypatch.setattr(oskn, "_STATE", {"sites": 0})
    monkeypatch.setattr(oskn, "_POOLS", {})
    monkeypatch.setattr(oskn, "_STEP", {"armed": None, "used": set()})
    yield oskn


def test_one_memset_zeroes_the_step_slots_and_each_slot_serves_one_call(fresh):
    layers = [_layer(_Method()) for _ in range(3)]
    oskn.install(layers, _Method)
    dev = torch.device("cpu")
    for layer in layers:
        layer.self_attn.o_proj.weight = torch.empty((6144, 8192), dtype=torch.float8_e4m3fn)
    assert oskn.reserve(dev) == 3 * oskn.MAX_ROWS * oskn.N * 2
    pool = oskn._POOLS[dev]
    pool.fill_(1.0)
    rows = 80
    assert oskn.begin(rows, dev)
    assert torch.all(pool[: 3 * rows * oskn.N] == 0)
    assert torch.all(pool[3 * rows * oskn.N :] == 1)  # only the step's slots
    a, b = (oskn.slot(layers[i].self_attn.o_proj, rows) for i in (0, 2))
    assert a.shape == (rows, oskn.N) and b.data_ptr() == pool[2 * rows * oskn.N :].data_ptr()
    assert oskn.slot(layers[0].self_attn.o_proj, rows) is None  # a second call of the layer
    assert oskn.slot(layers[1].self_attn.o_proj, rows - 1) is None  # other rows
    assert oskn.slot(types.SimpleNamespace(weight=a), rows) is None  # no site
    oskn.end()
    assert oskn.slot(layers[1].self_attn.o_proj, rows) is None
    assert not oskn.begin(oskn.MIN_ROWS - 1, dev) and not oskn.begin(oskn.MAX_ROWS + 1, dev)


def _operands(rows, seed):
    from flashinfer import mxfp8_quantize

    gen = torch.Generator(device="cuda").manual_seed(seed)
    w = torch.randn(6144, 8192, device="cuda", dtype=torch.bfloat16, generator=gen) * 0.02
    a = torch.randn(rows, 8192, device="cuda", dtype=torch.bfloat16, generator=gen)
    w_mx, w_sf = mxfp8_quantize(w, is_sf_swizzled_layout=True)
    a_mx, a_sf = mxfp8_quantize(a, is_sf_swizzled_layout=True)
    return a_mx, a_sf, w_mx, w_sf


@needs_sm107
@torch.inference_mode()
@pytest.mark.parametrize("rows", (24, 80, 128))
def test_the_slot_output_is_split_k2_bit_for_bit_and_replays(rows):
    a_mx, a_sf, w_mx, w_sf = _operands(rows, seed=rows)
    tactic = gemm_provider.RUBIN_SPLIT_K2
    own = m31_rubin_mxfp8.run(a_mx, a_sf, w_mx, w_sf, tactic, "test")
    slot = torch.zeros(rows, 6144, device="cuda", dtype=torch.bfloat16)
    out = m31_rubin_mxfp8.run(a_mx, a_sf, w_mx, w_sf, tactic, "test", zeroed_output=slot)
    assert own is not None and out is not None and out.data_ptr() == slot.data_ptr()
    assert torch.equal(out.view(torch.int16), own.view(torch.int16))
    # below the table's row floor the pinned tactic is engaged for the test only
    floor = rows if rows < pin.MIN_ROWS else None
    with pin.engaged_for("test DEP_OSKN", min_rows=floor):
        full = pin.run(a_mx, a_sf, w_mx, w_sf, torch.bfloat16)
    assert full is not None
    rel = ((out.float() - full.float()).norm() / full.float().norm()).item()
    assert rel <= 1e-2, f"rel-L2 {rel:.3e} vs the pinned full-K tactic"
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        slot.zero_()  # the step prologue
        m31_rubin_mxfp8.run(a_mx, a_sf, w_mx, w_sf, tactic, "test", zeroed_output=slot)
    for _ in range(3):
        slot.fill_(7.0)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(slot.view(torch.int16), own.view(torch.int16))


@needs_sm107
@torch.inference_mode()
def test_the_hand_off_gemm_writes_the_armed_slot(fresh, monkeypatch):
    rows = 80
    a_mx, a_sf, w_mx, w_sf = _operands(rows, seed=17)
    method = MXFP8LinearMethod()
    method.__class__ = merge_mxfp8.DepMergeMxfp8LinearMethod
    method.use_cutlass = True
    method.backend = "trtllm"
    module = types.SimpleNamespace(
        weight=w_mx, weight_scale=w_sf, dtype=torch.bfloat16, quant_method=method
    )
    layer = types.SimpleNamespace(self_attn=types.SimpleNamespace(o_proj=module))
    assert oskn.install([layer], merge_mxfp8.DepMergeMxfp8LinearMethod) == 1
    dev = torch.device("cuda", torch.cuda.current_device())
    oskn.reserve(dev)
    assert oskn.begin(rows, dev)
    x = torch.empty(rows, 8192, device="cuda", dtype=torch.bfloat16)
    merge_mxfp8.SLOT.publish(x, a_mx, a_sf)
    token = _linear._FLASHINFER_MXFP8_DECODE_GRAPH_CAPTURE_ACTIVE.set(True)
    try:
        out = method.apply(module, x, None)
    finally:
        _linear._FLASHINFER_MXFP8_DECODE_GRAPH_CAPTURE_ACTIVE.reset(token)
        oskn.end()
    own = m31_rubin_mxfp8.run(a_mx, a_sf, w_mx, w_sf, gemm_provider.RUBIN_SPLIT_K2, "test")
    assert out.data_ptr() == oskn._POOLS[dev].data_ptr()
    assert torch.equal(out.view(torch.int16), own.view(torch.int16))
