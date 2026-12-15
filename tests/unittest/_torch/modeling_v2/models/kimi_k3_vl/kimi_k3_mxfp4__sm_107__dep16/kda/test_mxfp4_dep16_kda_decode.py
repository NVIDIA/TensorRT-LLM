# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test of the KDA decode op: every cell of ``kda_decode.CELLS`` at Kimi K3's 96 heads, with the KDA layer's input
views (the [q | k | v | g] GEMM rows, the beta columns of the [f_a | b] GEMM, scattered slots of the live pools),
against the op's FP32 reference (output, state rows, conv windows). Every FGS build must also give the default build's
bits. Two more tests cover what a cell cannot: an FGS consumer whose inputs land while it runs, and the producer's
-0.0 mapping."""

import zlib

import pytest
import torch

pytest.importorskip("cutlass")

from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.kimi_k3_mxfp4__sm_107__dep16.kernels.kda.fused_decode import (  # noqa: E501, E402
    pack_conv_weight,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.kimi_k3_mxfp4__sm_107__dep16.ops.kda.kda_decode import (  # noqa: E501, E402
    HEAD_DIM,
    HEADS,
    kda_decode,
)

__extra_import_path__ = ["../../../.."]
from _validating import validating  # noqa: E402

D, H = HEAD_DIM, HEADS
DIM = H * D
BFA = 224  # [f_a (128) | b (96)]
LOWER_BOUND = -5.0
EPS = 1e-5
SCALE = D**-0.5
NEG_ZERO = -0x8000


def _driven_here() -> bool:
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability()
    return f"sm_{major}{minor}" in {arch.value for arch in kda_decode.ARCHS}


pytestmark = pytest.mark.skipif(not _driven_here(), reason="kda_decode.ARCHS")


def _padded(t: torch.Tensor, pad: int) -> torch.Tensor:
    """A copy of ``t`` whose slot stride is padded by ``pad`` elements (the V2 manager's slot padding)."""
    rows = torch.zeros(t.shape[0], t[0].numel() + pad, dtype=t.dtype, device=t.device)
    view = rows[:, : t[0].numel()].view(t.shape)
    view.copy_(t)
    return view


def _canonical(*tensors: torch.Tensor) -> None:
    """Map -0.0 to +0.0: an FGS consumer reads a chunk that starts with -0.0 as not yet written."""
    for t in tensors:
        bits = t.view(torch.int16)
        bits.copy_(torch.where(bits == NEG_ZERO, 0, bits))


class _Step:
    """One decode step's inputs: the views the KDA layer passes and the live pools."""

    def __init__(self, spec: dict, seed: int):
        rows = spec["rows"]
        gen = torch.Generator(device="cuda").manual_seed(seed)

        def randn(*shape, scale=1.0, dtype=torch.bfloat16):
            return (torch.randn(*shape, device="cuda", generator=gen) * scale).to(dtype)

        self.rows = rows
        slots_total = rows + 6
        self.qkvg = randn(rows, 4 * DIM)
        self.bfa = randn(rows, BFA, scale=2.0)
        self.g = randn(rows, DIM, scale=2.0)
        _canonical(self.qkvg, self.bfa, self.g)
        self.conv_weight = pack_conv_weight(*(randn(4, DIM, scale=0.4) for _ in range(3)))
        self.A_log = torch.log(torch.rand(H, device="cuda", generator=gen) * 15 + 1)
        self.dt_bias = torch.rand(DIM, device="cuda", generator=gen) * 4.6 - 6.9
        self.norm_w = 1.0 + 0.2 * torch.randn(D, device="cuda", generator=gen)
        self.conv = _padded(randn(slots_total, 3 * DIM, 3), spec.get("conv_pad", 0))
        self.state = _padded(
            torch.randn(slots_total, H, D, D, device="cuda", generator=gen) * 0.05,
            spec.get("state_pad", 0),
        )
        slots = torch.randperm(slots_total, device="cuda", generator=gen)[:rows]
        if not (slots == 0).any():
            slots[0] = 0
        if spec.get("negative_slots"):
            slots[1::2] = -1
        self.slots = slots.to(torch.int32).contiguous()

    def args(self, conv, state, out):
        return (
            self.qkvg[:, : 3 * DIM],
            self.conv_weight,
            conv,
            self.g,
            self.bfa[:, D:BFA],
            self.A_log,
            self.dt_bias,
            self.slots,
            state,
            self.qkvg[:, 3 * DIM :].unflatten(-1, (H, D)),
            self.norm_w,
            out,
        )


def _build_kwargs(spec: dict) -> dict:
    """The FGS arguments the KDA layer passes for the cell's build (``modeling._core_sync_kwargs`` and
    ``_core_kwargs``)."""
    build = spec["build"]
    if build == "default":
        return {}
    kwargs = dict(fgs_producer=True, fgs_tma_store=spec["tma_store"])
    if build in ("chain", "persistent"):
        kwargs.update(fgs_consumer=True, fgs_input_check=spec["input_check"])
    if build == "persistent":
        sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
        split, span = 3, H // 3
        order = [
            h
            for part in (range(70), range(70, H))
            for h in sorted(part, key=lambda h: (h % span, h // span))
        ]
        kwargs.update(
            fgs_head_group=split,
            fgs_head_order=torch.tensor(order, dtype=torch.int32, device="cuda"),
            fgs_smem_carveout=100,
            fgs_persistent=True,
            fgs_ctas=4 * sms,
            fgs_prefetch_next=True,
            fgs_late_gate=True,
        )
    return kwargs


def _run(step: _Step, op=kda_decode, **kwargs):
    conv, state = step.conv.clone(), step.state.clone()
    # -0.0 everywhere: the producer builds must cover every chunk.
    out = torch.full((step.rows, H, D), -0.0, dtype=torch.bfloat16, device="cuda")
    result = op(
        *step.args(conv, state, out),
        lower_bound=LOWER_BOUND,
        norm_eps=EPS,
        scale=SCALE,
        **kwargs,
    )
    return result, conv, state


def _rel(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return (
        (actual.double() - expected.double()).norm() / expected.double().norm().clamp_min(1e-30)
    ).item()


@pytest.mark.parametrize("cell", kda_decode.CELLS, ids=[c.why for c in kda_decode.CELLS])
@torch.no_grad()
def test_certified_cells(cell) -> None:
    spec = cell.spec
    step = _Step(spec, zlib.crc32(cell.why.encode()) % 2**31)
    kwargs = _build_kwargs(spec)
    with validating(kda_decode):
        out, conv, state = _run(step, **kwargs)
    ref, conv_ref, state_ref = _run(step, kda_decode.reference, **kwargs)
    # FP32 accumulation on both sides; the kernel's fast-math SiLU, sigmoid and exp and one BF16 rounding of the
    # output stay well below these bands.
    assert _rel(out, ref) < 1e-2
    assert _rel(state, state_ref) < 1e-4
    # The window update copies raw inputs: bit for bit.
    assert torch.equal(conv, conv_ref)
    if spec.get("negative_slots"):
        dead = step.slots < 0
        assert (out[dead] == 0).all()
    if kwargs:
        default, conv_default, state_default = _run(step)
        assert torch.equal(out, default)
        assert torch.equal(state, state_default) and torch.equal(conv, conv_default)
        assert not (out.view(torch.int16) == NEG_ZERO).any()


@pytest.mark.parametrize("input_check", ["tma", "sw"])
@torch.no_grad()
def test_fgs_consumer_reads_inputs_that_land_while_it_runs(input_check: str) -> None:
    """qkvg, g and bfa start as -0.0 and another stream writes them after a delay; one row (96 CTAs) leaves SMs free
    for the writer. Whether the consumer saw a sentinel depends on scheduling, so only the result is checked."""
    step = _Step(dict(rows=1), seed=3)
    ref, conv_ref, state_ref = _run(step)
    final = (step.qkvg.clone(), step.g.clone(), step.bfa.clone())
    kwargs = dict(fgs_consumer=True, fgs_input_check=input_check)
    _run(step, **kwargs)
    for buf in (step.qkvg, step.g, step.bfa):
        buf.fill_(-0.0)
    writer = torch.cuda.Stream()
    writer.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(writer):
        for buf, value in zip((step.g, step.bfa, step.qkvg), (final[1], final[2], final[0])):
            torch.cuda._sleep(100_000)
            buf.copy_(value)
    out, conv, state = _run(step, **kwargs)
    torch.cuda.synchronize()
    assert torch.equal(out, ref)
    assert torch.equal(state, state_ref) and torch.equal(conv, conv_ref)


@torch.no_grad()
def test_fgs_producer_stores_no_negative_zero() -> None:
    """Zero state and v with q < 0 make o = -0.0, which the default build stores; the producer stores +0.0."""
    step = _Step(dict(rows=4), seed=9)
    step.conv.zero_()
    step.state.zero_()
    step.qkvg[:, :DIM] = -step.qkvg[:, :DIM].abs() - 0.5
    step.qkvg[:, 2 * DIM : 3 * DIM] = 0
    step.norm_w = torch.tensor([1.0, -1.0, -1e-41, -1e-30], device="cuda").repeat(D // 4)
    ref, _, _ = _run(step)
    assert (ref.view(torch.int16) == NEG_ZERO).any()
    for tma_store in (True, False):
        out, _, _ = _run(step, fgs_producer=True, fgs_tma_store=tma_store)
        assert torch.equal(out, ref)
        assert not (out.view(torch.int16) == NEG_ZERO).any()
