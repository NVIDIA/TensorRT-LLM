# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MiniMax2 top-4 ahead of the trtllm-gen NVFP4 MoE in the MiniMax-M3.1-Flash sm_103 tp4 ModelCore.

* `m3_front_topk` on each of its cells against its `reference`. The ids are equal, and the weights within one bf16
  ulp, on every row whose top-5 keys are apart. The reference's tanh is torch's, the kernel's libdevice's.
  Equal keys go to the lower expert id.
* A finalized `_routed_experts` call on the rows the op takes gives the same bits as the same call with the op
  switched off. There the runner routes the fp32 logits itself; the correction bias is nonzero.
  Both calls ask the AutoTuner with one key, so both run one GEMM tactic.
* An un-finalized call on those rows keeps its route: the op does not run, and the persistent engine runs where it
  serves.

On one GB300 (sm103) GPU, with random NVFP4 experts in the deployment's shapes.
"""

import importlib
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.autotuner import AutoTuner
from tensorrt_llm._torch.modeling_v2._router_index import NoTarget

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import validating  # noqa: E402 (needs the path declared above)

_TARGET = "tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__tp4"

try:
    mod = importlib.import_module(f"{_TARGET}.modeling")
    front = importlib.import_module(f"{_TARGET}.ops.moe.m3_front_topk")
except NoTarget as exc:
    pytest.skip(str(exc), allow_module_level=True)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="the target's MoE kernels run on GB300 (sm103)",
)

_EXPERTS, _HIDDEN, _INTER = 128, 6144, 768  # every expert on every rank, intermediate 768 per rank


def _logits(rows: int, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    logits = 2.0 * torch.randn(rows, _EXPERTS, device="cuda", generator=g)
    return logits, 0.02 * torch.randn(_EXPERTS, device="cuda", generator=g)


def _same(a: torch.Tensor, b: torch.Tensor) -> bool:
    return (
        a.dtype == b.dtype
        and a.shape == b.shape
        and torch.equal(a.view(torch.int16), b.view(torch.int16))
    )


@pytest.mark.parametrize(
    "cell", front.m3_front_topk.CELLS, ids=[c.why[:40] for c in front.m3_front_topk.CELLS]
)
def test_front_topk_cells(cell):
    op = front.m3_front_topk
    logits, bias = _logits(cell.spec["m"], seed=cell.spec["m"])
    with validating(op):
        ids, wts = op(logits, bias, cell.spec["pdl"])
    ref_ids, ref_wts = op.reference(logits, bias, cell.spec["pdl"])
    keys = (0.5 * torch.tanh(0.5 * logits).double() + 0.5).float() + bias
    top5 = keys.topk(5, dim=1).values
    apart = (top5[:, :-1] - top5[:, 1:]).min(dim=1).values > 4 * torch.finfo(torch.float32).eps
    assert apart.any()
    assert torch.equal(ids[apart], ref_ids[apart])
    torch.testing.assert_close(wts[apart].float(), ref_wts[apart].float(), rtol=2**-7, atol=0)


def test_equal_keys_go_to_the_lower_expert_id():
    ids, wts = front.m3_front_topk(
        torch.zeros(16, _EXPERTS, device="cuda"), torch.zeros(_EXPERTS, device="cuda"), True
    )
    assert ids.tolist() == [[0, 1, 2, 3]] * 16
    assert torch.equal(wts.float(), torch.full((16, 4), 0.5, device="cuda"))


@pytest.fixture(scope="module")
def core():
    """Layer 0's routed experts: random NVFP4 bytes and e4m3 block scales, unit input scales and 0.002 weight scales.

    These are the scalars `_derive_moe` makes of them. The fp32 correction bias is nonzero.
    """
    g = torch.Generator(device="cuda").manual_seed(20261223)

    def u8(shape):
        return torch.randint(0, 256, shape, dtype=torch.uint8, device="cuda", generator=g)

    def e4m3(shape):
        u = torch.rand(shape, device="cuda", generator=g)
        return (0.25 + 1.75 * u).to(torch.float8_e4m3fn)

    ones = torch.ones(_EXPERTS, device="cuda")
    alpha = 0.002 * ones
    moe = SimpleNamespace(
        fc31_input_scale=ones.max().reciprocal(),
        fc31_alpha=alpha,
        fc2_alpha=alpha,
        fc31_scale_c=alpha,
        act_alpha=1.702 * ones,
        act_beta=ones / alpha,
        act_clamp=7.0 * ones / alpha,
    )
    w = {
        "l0_router_bias": 0.02 * torch.randn(_EXPERTS, device="cuda", generator=g),
        "l0_e_w31": u8((_EXPERTS, 2 * _INTER, _HIDDEN // 2)),
        "l0_e_s31": e4m3((_EXPERTS, 2 * _INTER, _HIDDEN // 16)),
        "l0_e_w2": u8((_EXPERTS, _HIDDEN, _INTER // 2)),
        "l0_e_s2": e4m3((_EXPERTS, _HIDDEN, _INTER // 16)),
    }
    state = mod._engine_state(torch.device("cuda"))
    return SimpleNamespace(
        moe=[moe],
        w=w,
        num_experts=_EXPERTS,
        top_k=4,
        moe_inter=_INTER,
        routed_scaling_factor=2.0,
        max_num_tokens=8192,
        use_pdl=True,
        oai_engine_state=lambda device: state,
    )


def _moe_inputs(core, rows: int):
    g = torch.Generator(device="cuda").manual_seed(rows)
    x = torch.randn(rows, _HIDDEN, device="cuda", generator=g).to(torch.bfloat16)
    logits = 2.0 * torch.randn(rows, _EXPERTS, device="cuda", generator=g)
    xq, xsf = mod.fp4_quantize(x, core.moe[0].fc31_input_scale, 16, False, False)
    return xq, xsf, logits


def _spy(monkeypatch, owner, name: str, calls: list, key):
    real = getattr(owner, name)

    def spy(*args, **kwargs):
        out = real(*args, **kwargs)
        calls.append(key(out) if callable(key) else key)
        return out

    monkeypatch.setattr(owner, name, spy)


@pytest.mark.parametrize("rows", [16, 24, 48])
def test_finalized_prerouted_moe_equals_the_runner_routing(monkeypatch, core, rows):
    assert mod.MOE_FRONT_TOPK.covers(rows)
    xq, xsf, logits = _moe_inputs(core, rows)
    calls, keys = [], []
    _spy(monkeypatch, mod, "m3_front_topk", calls, "m3_front_topk")
    tuner = AutoTuner.get()
    choose_one = tuner.choose_one

    def spy_choose_one(op, runners, config, inputs, **kwargs):
        keys.append((op, runners[0].unique_id(), [None if t is None else t.shape for t in inputs]))
        return choose_one(op, runners, config, inputs, **kwargs)

    monkeypatch.setattr(tuner, "choose_one", spy_choose_one)
    ours = mod._routed_experts(core, 0, xq, xsf, logits, True)
    assert calls == ["m3_front_topk"]
    off = mod.RowRange("m3_front_topk_off", frozenset(), None, lambda spec: ())
    monkeypatch.setattr(mod, "MOE_FRONT_TOPK", off)
    want = mod._routed_experts(core, 0, xq, xsf, logits, True)
    assert calls == ["m3_front_topk"]
    assert _same(ours, want)
    assert len(keys) == 2 and keys[0] == keys[1]


@pytest.mark.parametrize("rows", [16, 24, 48])
def test_unfinalized_moe_keeps_its_route(monkeypatch, core, rows):
    assert mod.MOE_FRONT_TOPK.covers(rows)
    xq, xsf, logits = _moe_inputs(core, rows)
    calls = []
    _spy(monkeypatch, mod, "m3_front_topk", calls, "m3_front_topk")
    _spy(monkeypatch, mod._decode_moe, "minimax2_engine_serves", calls, lambda ok: ("serves", ok))
    _spy(monkeypatch, mod._decode_moe, "run_minimax2_engine", calls, "engine")
    outs = mod._routed_experts(core, 0, xq, xsf, logits, False)
    assert "m3_front_topk" not in calls
    assert calls[0][0] == "serves"
    assert calls[1:] == (["engine"] if calls[0][1] else [])
    assert len(outs) == 3 and outs[1].numel() == rows * 4
