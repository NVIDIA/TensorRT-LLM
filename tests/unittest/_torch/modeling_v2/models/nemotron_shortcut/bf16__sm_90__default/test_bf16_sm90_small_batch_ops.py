# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reference coverage for the BF16 ops of the Hopper target.

The inputs are small integers and the weights hold a few entries per row, mostly
0.5, 1 or 2. Every product and partial sum is then exact in FP32, so each kernel
must match its reference bit for bit, whatever its accumulation order. Most
output columns of a row differ, so most swapped columns, experts or slots change
the result.

Other values make each rounding step visible. The FP32 router output gets a
weight of 2**-9, which BF16 cannot hold next to an integer. The expert clamp of
16 keeps tanh in its unsaturated range, and the routing weights are not powers
of two. One expert cell holds a NaN, which must reach the output as in PyTorch.

The tests at the end check the ops that the target's decoder binds at load. They also
check the chunked GDP prefill recurrence that the decoder binds, on prefill steps of the
target's deployments.
"""

from collections.abc import Callable
from typing import Any

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell, true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import decoder as dec_mod
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.bf16__sm_90__default import (
    modeling as bf16_modeling,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.bf16__sm_90__default.modeling import (
    Bf16Sm90Decoder,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.bf16__sm_90__default.ops.gemm.small_m_projection import (  # noqa: E501
    bf16_small_m_projection,
    prepare_small_m_projection,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.bf16__sm_90__default.ops.moe.small_batch_experts import (  # noqa: E501
    SMALL_BATCH_MAX_TOKENS,
    bf16_small_batch_experts,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.decoder import ShortcutDecoder
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.gdp import pack_substeps
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.moe import _ACT_ROWS
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.attention.index_topk_rows_sm90 import (  # noqa: E501
    index_topk_rows_sm90,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.gemm.grouped_mm_sm90 import (
    grouped_mm_sm90,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.ssm.causal_conv_verify import (
    causal_conv_verify,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.ssm.gdp import gdp_recurrent
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.ssm.gdp_chunk_prefill import (
    RECURRENT_ROWS,
    gdp_chunk_prefill,
)

__extra_import_path__ = ["../../..", "../ops/ssm"]
# The shared op test: its inputs (`_case`), its band of the chunked form against the FP32
# recurrence and the check of that band (`_assert_close`).
import test_gdp_chunk_prefill as shared_chunk  # noqa: E402
from _validating import certifying  # noqa: E402,F401

hopper = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="the Hopper BF16 small-batch kernels target SM90",
)

# Rank-local shapes of the H200 BF16 deployment with attention TP8 and the experts split by
# column (MoE TP8), a layout that routing admits. The expert counts are cut to keep the tests
# small; the kernels tile tokens, widths and K, not experts.
PROJECTION_TARGET_CELLS = {
    "tp8": (
        Cell(why="qkv of one decode token", spec=dict(m=1, n=1536, k=5632)),
        Cell(why="qkv with MTP-4 verify rows", spec=dict(m=5, n=1536, k=5632)),
        Cell(why="GDP input with MTP-4 verify rows", spec=dict(m=5, n=3860, k=5632)),
        Cell(why="GDP output with MTP-4 verify rows", spec=dict(m=5, n=5632, k=320)),
        Cell(
            why="shared-expert down projection with MTP-4 verify rows",
            spec=dict(m=5, n=5632, k=896),
        ),
        Cell(why="MLP up projection with MTP-4 verify rows", spec=dict(m=5, n=2816, k=5632)),
    ),
}
EXPERT_TARGET_CELLS = {
    "tp8": (
        Cell(
            why="MTP-4 verify rows of one request, intermediate width 7168 / 8",
            spec=dict(tokens=5, topk=10, local=16, ep_size=1, ep_rank=0, hidden=1536, inter=896),
        ),
    ),
}


def _cells(own: tuple[Cell, ...], targets: dict[str, tuple[Cell, ...]]) -> list[Cell]:
    return [*own, *(cell for cells in targets.values() for cell in cells)]


def _sparse_rows(
    rows: int, cols: int, per_row: int, values: tuple[float, ...], shift: int = 0
) -> torch.Tensor:
    """A `[rows, cols]` BF16 matrix with `per_row` distinct entries per row across its columns."""
    out = torch.zeros((rows, cols), dtype=torch.bfloat16, device="cuda")
    row = torch.arange(rows, device="cuda")
    for j in range(per_row):
        col = (row * 37 + row // 7 * 11 + shift * 13 + j * (cols // per_row) + j) % cols
        out[row, col] = values[j % len(values)]
    return out


def _small_ints(rows: int, cols: int) -> torch.Tensor:
    """Integers in [-4, 4] without a short period along the columns."""
    row = torch.arange(rows, device="cuda")[:, None]
    col = torch.arange(cols, device="cuda")[None, :]
    return ((row * 5 + col * 3 + col // 7 + col // 64) % 9 - 4).to(torch.bfloat16)


def _projection_case(spec: dict) -> tuple[torch.Tensor, torch.Tensor, torch.dtype | None]:
    m, n, k = spec["m"], spec["n"], spec["k"]
    out_dtype = spec.get("out_dtype")
    x = _small_ints(m, k)
    if spec.get("row_pad"):
        x = F.pad(x, (0, spec["row_pad"]))[:, :k]
    if spec.get("offset"):
        storage = torch.empty(m * k + spec["offset"], dtype=x.dtype, device=x.device)
        x = storage[spec["offset"] :].view(m, k).copy_(x)
    # With a weight of 2**-9, an FP32 output that went through BF16 loses its low bits.
    last = 2.0 if out_dtype is None else 2.0**-9
    weight = _sparse_rows(n, k, 8, (1.0, -2.0, 0.5, 2.0, -1.0, -0.5, 1.0, last))
    return x, weight, out_dtype


def _experts_case(spec: dict) -> tuple[tuple, dict]:
    tokens, topk, local = spec["tokens"], spec["topk"], spec["local"]
    hidden, inter = spec["hidden"], spec["inter"]
    num_experts = local * spec["ep_size"]
    token = torch.arange(tokens, device="cuda")[:, None]
    slot = torch.arange(topk, device="cuda")[None, :]
    ep_rank = spec["ep_rank"]
    # A stride of num_experts // topk keeps the experts of one token distinct.
    ids = ((token * 3 + slot * max(1, num_experts // topk)) % num_experts).to(torch.int32)
    if spec.get("padding_rows"):
        ids[-spec["padding_rows"] :] = -1
    # Weights that are not powers of two make the BF16 rounding of the weighted activation
    # visible. With this rounding, the step that applies the weight also becomes visible.
    weight_values = torch.tensor((0.75, 0.375, 1.25, 0.625), device="cuda")
    scores = weight_values[(token * 3 + slot) % len(weight_values)].float()
    x = _small_ints(tokens, hidden)
    # Each expert places its entries differently, so a slot that reads the wrong expert
    # changes the result. Three entries per row keep every partial sum exact in FP32.
    up = torch.stack([_sparse_rows(inter, hidden, 3, (1.0, -1.0, 2.0), e) for e in range(local)])
    down = torch.stack([_sparse_rows(hidden, inter, 3, (1.0, -1.0, 1.0), e) for e in range(local)])
    if spec.get("nan"):
        # The first local expert holds a NaN, and the last token, a padding row, is all NaN.
        up[0, 0, 0] = float("nan")
        x[-1] = float("nan")
    # The up projections lie in [-16, 16], so the default clamp of 16 keeps tanh unsaturated.
    clamp = spec.get("clamp", 16.0)
    args = (x, ids.contiguous(), scores.contiguous(), up, down, ep_rank, clamp)
    bounds = ("max_tokens", "act_rows")
    return args, {key: spec[key] for key in bounds if key in spec}


@hopper
@pytest.mark.parametrize(
    "cell",
    _cells(bf16_small_m_projection.CELLS, PROJECTION_TARGET_CELLS),
    ids=lambda c: c.why,
)
def test_small_m_projection_cells(cell: Cell, certifying: Callable[..., None]) -> None:  # noqa: F811
    x, weight, out_dtype = _projection_case(cell.spec)
    # PDL changes how the K-split kernels launch, not what they compute; the cells use the default.
    prepare_small_m_projection(*weight.shape, use_pdl=True)
    certifying(bf16_small_m_projection)
    actual = bf16_small_m_projection(x, weight, use_pdl=True, out_dtype=out_dtype)
    with true_fp32_matmul():
        expected = bf16_small_m_projection.reference(x, weight, use_pdl=True, out_dtype=out_dtype)
    assert actual.dtype == (out_dtype or torch.bfloat16)
    assert torch.equal(actual, expected)
    if out_dtype == torch.float32:
        # The data must tell the FP32 result apart from one rounded to BF16 on the way.
        assert not torch.equal(expected, expected.bfloat16().float())


@hopper
@pytest.mark.parametrize(
    "cell",
    _cells(bf16_small_batch_experts.CELLS, EXPERT_TARGET_CELLS),
    ids=lambda c: c.why,
)
def test_small_batch_experts_cells(cell: Cell, certifying: Callable[..., None]) -> None:  # noqa: F811
    args, kwargs = _experts_case(cell.spec)
    certifying(bf16_small_batch_experts)
    actual = bf16_small_batch_experts(*args, **kwargs)
    with true_fp32_matmul():
        expected = bf16_small_batch_experts.reference(*args, **kwargs)
    assert actual.dtype == torch.float32
    # NaN is unequal to itself: compare the NaN positions, then the values elsewhere.
    assert torch.equal(actual.isnan(), expected.isnan())
    assert torch.equal(actual.nan_to_num(), expected.nan_to_num())
    assert bool(expected.isnan().any()) == bool(cell.spec.get("nan"))


@pytest.mark.cpu_only
def test_empty_batches_keep_their_output_shape() -> None:
    weight = torch.zeros((48, 64), dtype=torch.bfloat16)
    x = torch.zeros((0, 64), dtype=torch.bfloat16)
    assert bf16_small_m_projection(x, weight, use_pdl=True).shape == (0, 48)
    out_fp32 = bf16_small_m_projection(x, weight, use_pdl=True, out_dtype=torch.float32)
    assert out_fp32.dtype == torch.float32
    up = torch.zeros((2, 128, 64), dtype=torch.bfloat16)
    down = torch.zeros((2, 64, 128), dtype=torch.bfloat16)
    ids = torch.zeros((0, 2), dtype=torch.int32)
    out = bf16_small_batch_experts(x, ids, ids.float(), up, down, 0, 16.0)
    assert out.shape == (0, 64) and out.dtype == torch.float32


@pytest.mark.cpu_only
def test_layouts_that_read_the_wrong_elements_are_rejected() -> None:
    x = torch.zeros((2, 64), dtype=torch.bfloat16)
    weight = torch.zeros((48, 64), dtype=torch.bfloat16)
    bf16_small_m_projection.is_valid(x, weight, use_pdl=True)
    for bad in (
        torch.zeros((64, 48), dtype=torch.bfloat16).t(),  # column-major
        torch.zeros(48 * 64 + 1, dtype=torch.bfloat16)[1:].view(48, 64),  # 2-byte offset
        torch.zeros((48, 32), dtype=torch.bfloat16),  # K mismatch
    ):
        with pytest.raises(ValueError):
            bf16_small_m_projection.is_valid(x, bad, use_pdl=True)

    ids = torch.zeros((2, 2), dtype=torch.int32)
    scores = torch.ones((2, 2))
    up = torch.zeros((2, 128, 64), dtype=torch.bfloat16)
    down = torch.zeros((2, 64, 128), dtype=torch.bfloat16)
    bf16_small_batch_experts.is_valid(x, ids, scores, up, down, 0, 16.0)
    for bad_up, bad_down in (
        (torch.zeros((2, 64, 128), dtype=torch.bfloat16).transpose(1, 2), down),
        (up, torch.zeros((2, 128, 64), dtype=torch.bfloat16)),
    ):
        with pytest.raises(ValueError):
            bf16_small_batch_experts.is_valid(x, ids, scores, bad_up, bad_down, 0, 16.0)
    # Routing that is not [tokens, topk] in both tensors gives tokens the wrong slots.
    for bad_ids, bad_scores in (
        (torch.zeros((2, 2, 2), dtype=torch.int32), torch.ones((2, 2, 2))),
        (torch.zeros(2, dtype=torch.int32), torch.ones(2)),
        (ids, torch.ones((2, 3))),
    ):
        with pytest.raises(ValueError):
            bf16_small_batch_experts.is_valid(x, bad_ids, bad_scores, up, down, 0, 16.0)


@pytest.mark.cpu_only
def test_steps_above_the_token_bounds_keep_the_activation_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Above `max_tokens`, the op runs `moe.grouped_experts` with the `act_rows` of the call."""
    # MV2-EXCEPTION(unit-test): act_rows bounds the activation temporaries and does not change the
    # result, so the reference test cannot see it. This test checks that the op passes it on.
    bounds: list[int | None] = []

    def grouped_experts(x: torch.Tensor, *args, act_rows: int | None = None) -> torch.Tensor:
        bounds.append(act_rows)
        return x.float()

    monkeypatch.setattr(
        f"{type(bf16_small_batch_experts).__module__}.grouped_experts", grouped_experts
    )
    x = torch.zeros((33, 256), dtype=torch.bfloat16)
    ids = torch.zeros((33, 2), dtype=torch.int32)
    up = torch.zeros((2, 128, 256), dtype=torch.bfloat16)
    down = torch.zeros((2, 256, 128), dtype=torch.bfloat16)
    for act_rows in (None, 16):
        bf16_small_batch_experts(
            x, ids, ids.float(), up, down, 0, 16.0, max_tokens=32, act_rows=act_rows
        )
    assert bounds == [None, 16]


# Prefill steps of the served deployment on one rank, packed as `_prefill` packs them. They have
# the checkpoint's GDP geometry (3 Householder updates, 128 key and 64 value columns) and the
# FP32 state pool. A rank of 8-way tensor parallelism holds 5 of the 40 heads. Each step has more
# than RECURRENT_ROWS rows, so the bound op runs in chunks. The prompts are short to keep the
# FP32 reference fast.
CHUNK_PREFILL_TARGET_CELLS = (
    Cell(
        why="rank of 8-way tensor parallelism: a resumed 150-token chunk, a new 37-token prompt",
        # A fixed input seed, so that the inputs do not follow the wording of `why`.
        seed=2196881902,
        spec=dict(lengths=(150, 37), heads=5, resumed=(True, False), m=3, dk=128, dv=64),
    ),
    Cell(
        why="rank of 8-way tensor parallelism: a new 300-token prompt",
        # A fixed input seed, so that the inputs do not follow the wording of `why`.
        seed=2387348554,
        spec=dict(lengths=(300,), heads=5, resumed=(False,), m=3, dk=128, dv=64),
    ),
)


@hopper
@pytest.mark.parametrize("cell", CHUNK_PREFILL_TARGET_CELLS, ids=lambda c: c.why)
def test_bound_prefill_recurrence_stays_in_the_shared_band_on_an_fp32_pool(cell: Cell) -> None:
    """The prefill recurrence the decoder binds runs these steps in chunks. Its outputs and final
    FP32 states stay within the shared op test's band of the FP32 recurrence. They also stay
    within that band of the family default `gdp_recurrent`. The inputs are the shared test's."""
    bound = Bf16Sm90Decoder.gdp_prefill_recurrence
    *args, state, slots, bounds = shared_chunk._case(cell, "cuda")
    assert state.dtype == torch.float32 and args[0].shape[1] > RECURRENT_ROWS
    expected_state, actual_state, recurrent_state = state.clone(), state.clone(), state.clone()
    expected = bound.reference(*args, expected_state, slots, bounds)
    actual = bound(*args, actual_state, slots, bounds)
    recurrent = gdp_recurrent(*args, recurrent_state, slots, bounds)

    def kept(out: torch.Tensor) -> torch.Tensor:
        # Only the last substep of a token reads its query.
        return out.unflatten(1, (-1, cell.spec["m"]))[:, :, -1]

    # The chunked form rounds differently from `gdp_recurrent`, so its outputs on these fixed cells
    # differ from those of the recurrence. This tells the two forms apart on these inputs only. The
    # bands below are the contract of the bound op.
    assert not torch.equal(kept(actual), kept(recurrent))
    output_band = (shared_chunk.OUTPUT_RTOL, shared_chunk.OUTPUT_ATOL, shared_chunk.OUTPUT_RMS)
    state_band = (shared_chunk.STATE_RTOL, shared_chunk.STATE_ATOL, shared_chunk.STATE_RMS)
    for out, final in ((expected, expected_state), (recurrent, recurrent_state)):
        shared_chunk._assert_close(kept(actual), kept(out), *output_band)
        shared_chunk._assert_close(actual_state[slots], final[slots], *state_band)


def _load_decoder(monkeypatch: pytest.MonkeyPatch, *, batch_invariant: bool, ep_size: int) -> Any:
    """A target decoder with one BF16 projection and one expert bank, as its load builds the
    views. The family MoE views stand in for the views of a loaded checkpoint."""
    dense = torch.arange(48 * 64, dtype=torch.float32).reshape(48, 64).remainder(7).bfloat16()
    bank = torch.zeros((2, 128, 64), dtype=torch.bfloat16)
    base_views = {"experts_up": bank, "experts_down": bank.transpose(1, 2).contiguous()}
    monkeypatch.setattr(ShortcutDecoder, "_moe_views", lambda self, prefix: dict(base_views))
    decoder = Bf16Sm90Decoder.__new__(Bf16Sm90Decoder)
    torch.nn.Module.__init__(decoder)
    decoder.w = torch.nn.ParameterDict(
        {
            "l0_up": torch.nn.Parameter(dense, requires_grad=False),
            "l0_experts_up": torch.nn.Parameter(bank, requires_grad=False),
        }
    )
    decoder.batch_invariant = batch_invariant
    decoder.moe_ep_size = ep_size
    return decoder


@pytest.mark.cpu_only
def test_target_binds_the_small_m_projection_at_load(monkeypatch: pytest.MonkeyPatch) -> None:
    """Outside FORCE_DETERMINISTIC=1 each projection matrix runs the small-M op with the PDL
    setting of the decoder's load; under it, the family projection runs.

    Decoders that one process loads after each other with opposite settings keep their own
    values.
    """
    calls: list[tuple[torch.Tensor, bool, Any]] = []

    def small_m(x: torch.Tensor, weight: torch.Tensor, *, use_pdl: bool, out_dtype=None):
        calls.append((weight, use_pdl, out_dtype))
        return x.new_zeros(x.shape[0], weight.shape[0], dtype=out_dtype or x.dtype)

    def cpu_mm(x: torch.Tensor, w: torch.Tensor, *, out_dtype=None) -> torch.Tensor:
        return (x.float() @ w.float()).to(out_dtype or x.dtype)

    monkeypatch.setattr(bf16_modeling, "bf16_small_m_projection", small_m)
    monkeypatch.setattr(dec_mod, "cublas_mm", cpu_mm)
    x = torch.ones((3, 64), dtype=torch.bfloat16)
    for order in (("1", "0", "1"), ("0", "1", "0")):
        decoders = []
        for setting in order:
            monkeypatch.setenv("TRTLLM_ENABLE_PDL", setting)
            decoders.append(_load_decoder(monkeypatch, batch_invariant=False, ep_size=1))
            decoders[-1]._matrix_view("l0_up")(x, out_dtype=torch.float32)
        # A view built after the variable changed keeps the setting of its decoder's load.
        for decoder in decoders:
            decoder._matrix_view("l0_up")(x)
        assert [(w is d.w["l0_up"], pdl) for (w, pdl, _), d in zip(calls, decoders * 2)] == [
            (True, setting == "1") for setting in order * 2
        ]
        assert [dtype for *_, dtype in calls] == [torch.float32] * 3 + [None] * 3
        calls.clear()
    decoder = _load_decoder(monkeypatch, batch_invariant=False, ep_size=1)
    # An expert bank keeps its weight; the expert view reads it.
    assert decoder._matrix_view("l0_experts_up") is decoder.w["l0_experts_up"]

    decoder = _load_decoder(monkeypatch, batch_invariant=True, ep_size=1)
    out = decoder._matrix_view("l0_up")(x)
    assert not calls
    assert torch.equal(out, (x.float() @ decoder.w["l0_up"].float().t()).bfloat16())


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("batch_invariant", "ep_size", "path"),
    ((False, 1, "small_batch"), (False, 8, "family"), (True, 1, "family")),
    ids=("ep1", "ep8", "force-deterministic"),
)
def test_target_binds_the_small_batch_experts_with_the_activation_bound(
    monkeypatch: pytest.MonkeyPatch, batch_invariant: bool, ep_size: int, path: str
) -> None:
    """With an MoE expert-parallel size of 1 and outside FORCE_DETERMINISTIC=1, the routed experts
    run the small-batch op with the family's bound of the activation rows. The op picks its
    kernels by token count, so a step above its GEMV bound also runs the op. Other expert-parallel
    sizes and FORCE_DETERMINISTIC=1 run the family view, with the same bound."""
    tokens = SMALL_BATCH_MAX_TOKENS + 1
    runs: list[tuple[str, dict[str, Any]]] = []

    def small_batch(x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        runs.append(("small_batch", kwargs))
        return x.float()

    def family(x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        runs.append(("family", kwargs))
        return x.float()

    monkeypatch.setattr(bf16_modeling, "bf16_small_batch_experts", small_batch)
    # The layer views bind the experts that the decoder module names at load.
    monkeypatch.setattr(dec_mod, "grouped_experts", family)
    decoder = _load_decoder(monkeypatch, batch_invariant=batch_invariant, ep_size=ep_size)
    views = decoder._moe_views("l0_")
    x = torch.zeros(tokens, 64, dtype=torch.bfloat16)
    ids, weights = torch.zeros(tokens, 2, dtype=torch.int32), torch.ones(tokens, 2)
    views["expert_op"](x, ids, weights, views["experts_up"], views["experts_down"], 0, 16.0)
    if path == "small_batch":
        bounds = {"max_tokens": SMALL_BATCH_MAX_TOKENS, "act_rows": _ACT_ROWS}
        assert runs == [("small_batch", bounds)]
    else:
        gemm = {"mm_fn": grouped_mm_sm90} if batch_invariant else {}
        assert runs == [("family", {**gemm, "act_rows": _ACT_ROWS})]


@pytest.mark.cpu_only
def test_target_binds_three_family_options() -> None:
    """The decoder binds the SM90 index top-k, verify convolution and chunked prefill ops, and
    keeps the family's prefill layout. The instance reads each op unbound."""
    decoder = object.__new__(Bf16Sm90Decoder)
    assert decoder.index_topk_op is index_topk_rows_sm90
    assert decoder.gdp_verify_conv is causal_conv_verify
    assert decoder.gdp_prefill_recurrence is gdp_chunk_prefill
    assert decoder.gdp_prefill_pack is pack_substeps
