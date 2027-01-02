# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The fused rowwise shared-expert MLP against its reference, and bit for bit against its ops."""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell, true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.decoder import (
    ShortcutDecoder,
    bind_projection,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.mxfp8__sm_90__default.kernels.mlp import (
    rowwise_relu2_quant,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.mxfp8__sm_90__default.mlp import (
    fp8_rowwise_relu2_mlp,
    mlp_plan,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.mxfp8__sm_90__default.modeling import (
    Mxfp8Sm90Decoder,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.mxfp8__sm_90__default.ops import (
    Fp8RowwiseProjection,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.mxfp8__sm_90__default.relu2 import (
    clamped_relu2_table,
    relu2_table,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.mxfp8__sm_90__default.w8a8 import (
    _sm_count,
    fp8_rowwise_mm,
    rowwise_plan,
    rowwise_rows,
)

__extra_import_path__ = ["../../.."]
from _validating import certifying  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="the W8A8 kernels target SM90",
)

_CLAMP = 16.0
#: Relative RMS of the MLP against its reference. The reference quantizes the input of each
#: projection itself. Its up output can be one BF16 bit apart from the kernel's. The E4M3 code
#: of that element of the down input can then round the other way, by 2**-3 of its value.
#: The eight cells measured 1.3e-3 to 7.5e-3 on an H100; the band is 2.7 times that.
_MLP_REL_RMS = 2e-2
#: A skipped or misplaced row stands out against the row norm of the reference.
_ROW_REL_ERROR = 0.1


def _bits(t: torch.Tensor) -> torch.Tensor:
    view = {
        torch.bfloat16: torch.int16,
        torch.float32: torch.int32,
        torch.float8_e4m3fn: torch.uint8,
    }
    return t.contiguous().view(view[t.dtype])


def _same_bits(actual: torch.Tensor, expected: torch.Tensor) -> bool:
    assert actual.dtype == expected.dtype and actual.shape == expected.shape
    return torch.equal(_bits(actual), _bits(expected))


def _rowwise_weight(n: int, k: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The construction of test_w8a8_ops.py: E4M3 rows near 64, power-of-two row scales."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    padded = rowwise_rows(n)
    weight = torch.zeros((padded, k), dtype=torch.float8_e4m3fn, device="cuda")
    weight[:n] = (torch.randn((n, k), generator=gen, device="cuda") * 64).to(torch.float8_e4m3fn)
    exponents = torch.randint(-3, 1, (n,), generator=gen, device="cuda").float()
    scales = torch.ones((1, padded), dtype=torch.float32, device="cuda")
    scales[0, :n] = torch.exp2(exponents) / (64 * k**0.5)
    return weight, scales


@pytest.fixture(scope="module")
def table() -> torch.Tensor:
    return relu2_table(torch.device("cuda"), _CLAMP)


def _case(spec: dict) -> SimpleNamespace:
    rows, up, k, down = spec["rows"], spec["up"], spec["k"], spec["down"]
    gen = torch.Generator(device="cuda").manual_seed(13 + rows + up)
    # A spread of magnitudes sends some up outputs past the clamp of the relu2.
    x = (torch.randn((rows, k), generator=gen, device="cuda") * 4).bfloat16()
    if spec.get("edges"):
        # Row 0 sits below the per-token floor: zero up outputs, an all-zero relu2 row whose
        # scale is the floor itself. Row 1 is large, so its relu2 saturates at the clamp.
        x[0] = 2.0**-30
        x[1] *= 64
    up_w, up_s = _rowwise_weight(up, k, seed=19 + rows)
    down_w, down_s = _rowwise_weight(down, up, seed=29 + rows)
    return SimpleNamespace(rows=rows, x=x, up=(up_w, up_s, up), down=(down_w, down_s, down), k=k)


def _ops(x: torch.Tensor, case: SimpleNamespace, table: torch.Tensor) -> torch.Tensor:
    """The chain of three ops that runs where ``mlp_plan`` refuses the fused path."""
    h = fp8_rowwise_mm(x, *case.up)
    h = clamped_relu2_table(h, _CLAMP, table)
    return fp8_rowwise_mm(h, *case.down)


def _rel_rms(actual: torch.Tensor, expected: torch.Tensor) -> float:
    error = (actual.float() - expected.float()).pow(2).mean().sqrt()
    return float(error / expected.float().pow(2).mean().sqrt().clamp_min(1e-9))


@pytest.mark.parametrize("cell", fp8_rowwise_relu2_mlp.CELLS, ids=lambda c: c.why)
def test_fp8_rowwise_relu2_mlp_cells(
    cell: Cell,
    table: torch.Tensor,
    certifying: Callable[..., None],  # noqa: F811
    record_property: Callable[[str, object], None],
) -> None:
    s = cell.spec
    case = _case(s)
    sms = _sm_count(case.x.device)
    plan = mlp_plan(case.rows, s["up"], case.k, s["down"], sms)
    if sms == 132:
        assert (plan is not None) == s["fused"], "the CELLS name their path for 132 SMs"
    args = (case.x, *case.up, *case.down, _CLAMP, table)
    certifying(fp8_rowwise_relu2_mlp)
    actual = fp8_rowwise_relu2_mlp(*args)
    again = fp8_rowwise_relu2_mlp(*args)
    expected = _ops(case.x, case, table)
    # The entry's own reference runs before any check, so a failed check fails the cell instead
    # of leaving `certifying` without its reference at teardown.
    with true_fp32_matmul():
        reference = fp8_rowwise_relu2_mlp.reference(*args)
    torch.cuda.synchronize()
    assert actual.shape == (case.rows, s["down"]) and actual.dtype == torch.bfloat16
    assert actual.is_contiguous()
    assert _same_bits(again, actual), "no kernel uses atomics"
    assert _same_bits(actual, expected), "the bits of fp8_rowwise_mm, relu2 table, fp8_rowwise_mm"
    if s.get("edges"):
        assert not actual[0].any()
    if plan is not None:
        # The fused middle gives the E4M3 rows and scales of the down projection's own
        # quantization of the relu2 table output.
        q_x, x_scales = torch.ops.tensorrt_llm.vectorized_per_token_fp8_quant(case.x)
        _, splits = rowwise_plan(case.rows, s["up"], case.k, sms)
        q_h, h_scales = rowwise_relu2_quant(
            q_x, x_scales.view(-1), case.up[0], case.up[1].view(-1), s["up"], splits, table
        )
        h = clamped_relu2_table(fp8_rowwise_mm(case.x, *case.up), _CLAMP, table)
        q_ref, s_ref = torch.ops.tensorrt_llm.vectorized_per_token_fp8_quant(h)
        assert _same_bits(q_h, q_ref) and _same_bits(h_scales, s_ref.view(-1))
        if s.get("edges"):
            assert not q_h[0].float().any() and h_scales[0] > 0
    rel_rms = _rel_rms(actual, reference)
    record_property("rel_rms_vs_reference", rel_rms)
    assert rel_rms <= _MLP_REL_RMS, rel_rms
    row_error = (actual.float() - reference.float()).norm(dim=1)
    row_norm = reference.float().norm(dim=1)
    assert bool((row_error <= _ROW_REL_ERROR * row_norm + 1e-6).all()), "every row is computed"


@pytest.mark.parametrize("rows", [7, 2048], ids=["fused", "prefill runs the ops"])
def test_decoder_mlp_keeps_the_bits_of_the_family_mlp(rows: int) -> None:
    """The decoder's shared-expert MLP on bound TP4 projections, fused or not, against the family.

    The family _mlp runs on the same projections.
    """
    case = _case(dict(rows=rows, up=1792, k=5632, down=5632))
    up = bind_projection(Fp8RowwiseProjection(*case.up))
    down = bind_projection(Fp8RowwiseProjection(*case.down))
    # A decoder with one shared-expert view, bound as build_layer_views binds it on a GPU.
    core = object.__new__(Mxfp8Sm90Decoder)
    core.relu2 = relu2_table(torch.device("cuda"), _CLAMP)
    core.clamp = _CLAMP
    core.mtp_enabled, core.is_last_pp = False, True
    core._adapted_mm = lambda x, w, name, layer, lora, quantized=None: w(x)
    core._layers = [{"shared_up": up, "shared_down": down}]
    Mxfp8Sm90Decoder._bind_rowwise_mlps(core)
    assert id(up) in core._rowwise_pairs

    def reduce(t: torch.Tensor) -> torch.Tensor:
        return t

    actual = Mxfp8Sm90Decoder._mlp(core, case.x, up, down, reduce)
    expected = ShortcutDecoder._mlp(core, case.x, up, down, reduce)
    torch.cuda.synchronize()
    assert _same_bits(actual, expected)
