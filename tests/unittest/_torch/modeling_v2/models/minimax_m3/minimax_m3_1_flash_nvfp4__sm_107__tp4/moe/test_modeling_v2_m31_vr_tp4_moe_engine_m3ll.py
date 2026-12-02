# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TP4_MOE_ENGINE (default on in the sm_107 tp4 target): the reference fused MoE engine (vendored in the
family module minimax_m3/kernels/m3ll) built on the target's m3_moe state, through the ``m3_moe_engine`` entry.

* every tp4 cell of the entry (``CELLS_BY_TP[4]``: 1..8 rows) on the served route pool (served 8-row route sets of a
  capture, forced through the fused router): the routes are the forced ones, ``out`` is within the family band of the
  entry's reference, and the push writes nothing past the rows (the family cells test drives the m3_moe engine, not
  this one);
* the 8-row B2LAG build (lag 6 on the 8-deep fc1_done ring) never hangs on the served route sets with the most
  distinct experts (>= 21: >= 6 groups, the heavy_fc2_only CTAs without FC1 work: the idle-CTA hang shape on m3_moe's
  4-slot ring).
"""

import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.kernels.m3ll import (  # noqa: E501
    tp4_moe_engine as wc,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp4.kernels.m3_moe import (  # noqa: E501
    op as moe_op,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.moe.m3_moe_engine import m3_moe_engine

__extra_import_path__ = ["../../../..", "../../ops/moe"]
from _m31_flash_moe_operands import (  # noqa: E402
    FC2_INPUT_SCALE,
    NUM_EXPERTS,
    SWIGLU_ALPHA,
    SWIGLU_LIMIT,
    experts,
)
from _validating import assert_within_ulp  # noqa: E402

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="requires a CUDA device",
)

H = 6144
I_TP = moe_op.INTER
EMPTY = -(2**31)
ROUTES = json.loads((Path(__file__).resolve().parent / "_m31_tp4wc_routes.json").read_text())[
    "routes"
]
HANG_DEADLINE_S = 120.0

_OURS: dict = {}
_HIS: dict = {}


def _ours(m: int):
    if m not in _OURS:
        dev = torch.device("cuda")
        sms = torch.cuda.get_device_properties(dev).multi_processor_count
        # the engine's base state, as the target builds it for the reference engine: no MOE_HANDOFF tables
        _OURS[m] = moe_op.M3MoeState(
            dev, num_tokens=m, num_ctas=sms - 24, shared=True, handoff=False
        )
    return _OURS[m]


def _reference(m: int, b2lag: bool = True, early_trig: bool = True):
    key = (m, b2lag, early_trig)
    if key not in _HIS:
        _HIS[key] = wc.build_state(
            torch.device("cuda"), _ours(m), b2lag=b2lag, early_trig=early_trig
        )
    return _HIS[key]


def _wide_operands(seed: int):
    """experts()'s layer with the routed experts' block scales over the whole normal E4M3 range (2^-6 .. 2^8) and the
    per-expert alphas rescaled to keep the sums finite: the weight-side block-scale stress."""
    from tensorrt_llm._torch.moe.fused_moe.quantization import NVFP4TRTLLMGenFusedMoEMethod

    base = experts(I_TP)
    gen = torch.Generator(device="cuda").manual_seed(seed)
    e = NUM_EXPERTS
    w31 = torch.randint(
        0, 256, (e, 2 * I_TP, H // 2), dtype=torch.uint8, device="cuda", generator=gen
    )
    w2 = torch.randint(0, 256, (e, H, I_TP // 2), dtype=torch.uint8, device="cuda", generator=gen)
    w31s = torch.randint(
        0x08, 0x78, (e, 2 * I_TP, H // 16), dtype=torch.uint8, device="cuda", generator=gen
    )
    w2s = torch.randint(
        0x08, 0x78, (e, H, I_TP // 16), dtype=torch.uint8, device="cuda", generator=gen
    )
    module = SimpleNamespace(
        w3_w1_weight=w31,
        w2_weight=w2,
        w3_w1_weight_scale=w31s.view(torch.float8_e4m3fn),
        w2_weight_scale=w2s.view(torch.float8_e4m3fn),
        is_gated_activation=True,
        bias=False,
    )
    NVFP4TRTLLMGenFusedMoEMethod()._shuffle_all_experts(module)
    torch.cuda.synchronize()
    fc31_alpha = base.tensors[4] / 64.0
    fc2_alpha = base.tensors[9] / 64.0
    tensors = (
        module.w3_w1_weight,
        module.w3_w1_weight_scale,
        module.w2_weight,
        module.w2_weight_scale,
        fc31_alpha,
        FC2_INPUT_SCALE * fc31_alpha,
        torch.full((e,), SWIGLU_ALPHA, device="cuda"),
        1.0 / fc31_alpha,
        SWIGLU_LIMIT / fc31_alpha,
        fc2_alpha,
    )
    return SimpleNamespace(
        tensors=tensors, shared=base.shared, fc31_input_scale=base.fc31_input_scale
    )


_WIDE = {}


def _operands(wide: bool):
    if not wide:
        return experts(I_TP)
    if "w" not in _WIDE:
        _WIDE["w"] = _wide_operands(20261101)
    return _WIDE["w"]


def _forced_router(ids):
    """Router weight / bias / hidden rows 0..7 that make the fused router pick ``ids`` [M][4] (in that order): token t
    has 1.0 at hidden dim t and 0 at dims 0..7 otherwise; the router reads only dims 0..7, expert ids[t][k] at 8 - k,
    every other expert at -8 (sigmoid gaps far above any rounding)."""
    m = len(ids)
    w = torch.zeros(NUM_EXPERTS, H, dtype=torch.float32, device="cuda")
    w[:, :m] = -8.0
    for t, row in enumerate(ids):
        for k, e in enumerate(row):
            w[e, t] = 8.0 - k
    bias = torch.zeros(NUM_EXPERTS, dtype=torch.float32, device="cuda")
    return w.contiguous(), bias


def _hidden(m: int, seed: int, stress: bool):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(m, H, device="cuda", generator=gen)
    if stress:
        # 2^k on every 16-element activation block past the routing dims, k uniform in [-12, 12]
        k = torch.randint(-12, 13, (m, H // 16), device="cuda", generator=gen).float()
        k[:, 0] = 0
        x = x * torch.exp2(k).repeat_interleave(16, dim=1)
    x[:, :8] = 0.0
    x[torch.arange(m), torch.arange(m)] = 1.0
    return x.to(torch.bfloat16).contiguous()


def _layer(state, ids, wide: bool, builder=None):
    ops = _operands(wide)
    w, bias = _forced_router(ids)
    make = builder or state.layer
    return make(
        *ops.tensors,
        bias,
        router_weight=w,
        fc31_input_scale=ops.fc31_input_scale,
        shared_weights=ops.shared,
    )


def _pushed(engine, hidden, layer, m):
    dev = torch.device("cuda")
    buf = torch.full((2 * 2 * 8 * H // 2,), EMPTY, dtype=torch.int32, device=dev)
    flags = torch.zeros(8 * 8, dtype=torch.int32, device=dev)
    arp = moe_op.ar_push_desc(buf.data_ptr(), flags.data_ptr(), 0, 1, 8, dev)
    engine(hidden, layer, None, arp)
    torch.cuda.synchronize()
    return buf[: m * H // 2].clone(), buf[m * H // 2 : 8 * H // 2].clone()


def _check_cell(m: int, ids, seed: int) -> None:
    ours, ref = _ours(m), _reference(m)
    lo = _layer(ours, ids, False)
    lh = _layer(ref, ids, False, builder=lambda *a, **k: wc.layer(ref, *a, **k))
    hidden = _hidden(m, seed, False)
    out = m3_moe_engine(hidden, lh).clone()
    routes = ref.route_dbg.clone()
    torch.cuda.synchronize()
    # Tolerance: exact; the routes are integer expert ids the forced router picks with sigmoid gaps of >= 1 logit
    # between the chosen and every other expert, far above any rounding of the router GEMV.
    assert torch.equal(
        routes[:, :4].long().sort(dim=1).values,
        torch.tensor(ids, device="cuda").sort(dim=1).values,
    ), f"m={m}: routing differs from the forced routes"
    # The entry's reference over the same operands (the m3_moe layer holds the same weights and router).
    want = m3_moe_engine.reference(hidden, lo)
    # Tolerance: element_ulp=4, rms_ulp=0.5 (bf16 ulps of the row): the family engine band, derived in compare() of
    # ops/moe/test_m31_flash_moe_engine.py: both quantize the same operands with the same recipes and differ in
    # summation order and the PTX approximations, which moves a value by one bf16 ulp or, rarely, one intermediate
    # NVFP4 code (one weight column's share); a misread recipe measured 12 ulps element, 7 RMS.
    assert_within_ulp(out, want, element_ulp=4.0, rms_ulp=0.5)
    _, rest = _pushed(m3_moe_engine, hidden, lh, m)
    # Tolerance: exact; the words past the rows are the EMPTY sentinel, which the push must not overwrite.
    assert bool((rest == EMPTY).all()), "a push beyond the rows"


def _route_rows(r, m):
    return r["ids"][:m]


_TP4_CELLS = m3_moe_engine.CELLS_BY_TP[4]


@pytest.mark.parametrize("cell", _TP4_CELLS, ids=[c.why[:44] for c in _TP4_CELLS])
def test_certified_cells(cell) -> None:
    m = cell.spec["tokens"]
    for j, r in enumerate(ROUTES[:: max(1, len(ROUTES) // 6)]):
        _check_cell(m, _route_rows(r, m), seed=1000 * m + j)


def test_b2lag_ring_never_hangs_on_the_widest_served_routes() -> None:
    """lag 6 with >= 6 groups (>= 21 distinct experts) and m3_moe's heavy_fc2_only CTAs (no FC1 work at 8 rows): the
    idle-CTA hang shape. 64 calls per route set, the whole run under a deadline; a hang exits the process (rc 86)."""
    ref = _reference(8)
    assert moe_op.HEAVY_FC2_ONLY_BY_M[7], "the 8-row plan has CTAs without FC1 work"
    wide = [r for r in ROUTES if r["E"] >= 21]
    assert wide, "the fixture holds >= 21-expert route sets"
    calls = 0
    done = torch.cuda.Event()
    for r in wide:
        layer = _layer(ref, r["ids"], False, builder=lambda *a, **k: wc.layer(ref, *a, **k))
        hidden = _hidden(8, seed=r["step"], stress=False)
        for _ in range(64):
            m3_moe_engine(hidden, layer)
            calls += 1
    done.record()
    t0 = time.monotonic()
    while not done.query():
        if time.monotonic() - t0 > HANG_DEADLINE_S:
            print(
                f"HANG: tp4 moe engine did not finish {calls} calls in {HANG_DEADLINE_S} s",
                flush=True,
            )
            os._exit(86)
        time.sleep(0.05)
    assert calls == 64 * len(wide)
