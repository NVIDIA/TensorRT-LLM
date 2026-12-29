# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU tests for the ergo_mxfp4_experts entry and its weight-layout helpers."""

import zlib
from collections.abc import Callable
from dataclasses import replace
from functools import cache

import pytest
import torch

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.catalog._op import Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.catalog.quantization.mxfp8_quantize import mxfp8_quantize
from tensorrt_llm._torch.modeling_v2.models.ergo.kernels.routed_experts import DecodeExpertPlan
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.moe.ergo_mxfp4_experts import (
    dequantize_mxfp4,
    kernel_scales,
    kernel_weights,
)
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.moe.ergo_mxfp4_experts import (
    ergo_mxfp4_experts as op,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402,F401

assert torch.cuda.is_available(), "ergo_mxfp4_experts requires a CUDA device"
pytestmark = pytest.mark.skipif(
    torch.cuda.get_device_capability() != (10, 3),
    reason="certified on sm_103",
)

# Ergo's rms_norm_eps.
EPS = 1e-12
BF16 = torch.bfloat16
# The engine's switch, as a ModelCore reads it at load: `TRTLLM_ENABLE_PDL=0` runs every cell
# without programmatic dependent launch.
PDL = get_env_enable_pdl()
# The model's routed_scaling_factor, 2 * sqrt(2): what a token's weights sum to.
ROUTED_SCALE = 2.8284271247461903

# The kernel requantizes FC1's activation to MXFP8 before FC2; `reference` keeps it in fp32.
# E4M3 keeps three mantissa bits, so a rounded activation is off by up to 1/16 of its power
# of two. FC2 over random weights is a random-sign sum of those activations and inherits
# their relative error whole. Modelled in torch on these weights (round the fp32 activation
# to E4M3 under one power-of-two scale per 32 values, then the same FC2): relative L2 0.026,
# lowest per-token cosine 0.9995. That is the worst case for this gap: on the checkpoint,
# where FC2's sum is not random, the entry's note records 1.4% and cosine 0.9997.
# The gates are about twice the model: relative L2 0.05, cosine 0.998 (relative L2 0.063).
# A structural mistake is far outside both: a wrong row shuffle or a wrong expert leaves the
# two uncorrelated, and one dropped route of a token's two or three is tens of percent.
MAX_REL_L2 = 0.05
MIN_COSINE = 0.998

# UE8M0 exponents of the random weights, chosen so the intermediate values are of order one
# for unit-RMS inputs. A random E2M1 code has RMS 2.9, so FC1 over 8192 inputs is about
# 265 * 2^e and FC2 over 4096 squared activations about 430 * 2^e.
FC1_EXPONENT = -8
FC2_EXPONENT = -9
WEIGHT_SEED = 1234

# How many of a token's top_k routes are this rank's, cycled over the tokens. With 8 of 256
# experts chosen and a quarter of them local, the mean is 2 and a token can have none. The EP8
# and EP16 cells run the same pattern, denser than uniform routing gives a rank of 32 or 16
# experts (a mean of 1 and of 0.5).
LOCAL_ROUTES = (2, 1, 0, 3, 2, 8, 1, 2)

# E2M1 by 4-bit code: bit 3 is the sign, bits 0-2 pick the magnitude.
E2M1_MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)

# The model's shape on an EP4 rank, as the entry's first cell carries it.
MODEL = {k: op.CELLS[0].spec[k] for k in ("hidden", "intermediate", "experts", "local", "top_k")}

# The exchange cells need eight ranks: `_ergo_packed_norm_context_experts_rank_job.py` runs them.
LOCAL_CELLS = tuple(c for c in op.CELLS if "exchange_rows" not in c.spec)


def _seed(text: str) -> int:
    return zlib.crc32(text.encode()) % 2**31


def _mxfp4(g, experts: int, rows: int, k: int, exponent: int):
    """Random checkpoint-layout MXFP4: packed E2M1 pairs `[E, rows, K / 2]` and UE8M0 scale
    bytes `[E, rows, K / 32]` within one binade of `2^exponent`."""
    packed = torch.randint(
        0, 256, (experts, rows, k // 2), generator=g, dtype=torch.uint8, device="cuda"
    )
    scales = torch.randint(
        127 + exponent - 1,
        127 + exponent + 2,
        (experts, rows, k // 32),
        generator=g,
        dtype=torch.uint8,
        device="cuda",
    )
    return packed, scales


def _weights(local: int, inter: int, hidden: int):
    """One rank's experts in both layouts: (checkpoint, kernel), each (fc1_w, fc1_s, fc2_w, fc2_s)."""
    g = torch.Generator(device="cuda").manual_seed(WEIGHT_SEED)
    up, up_s = _mxfp4(g, local, inter, hidden, FC1_EXPONENT)
    down, down_s = _mxfp4(g, local, hidden, inter, FC2_EXPONENT)
    kernel = (kernel_weights(up), kernel_scales(up_s), kernel_weights(down), kernel_scales(down_s))
    return (up, up_s, down, down_s), kernel


@pytest.fixture(scope="module")
def expert_weights():
    """Random experts per shape, built once for the module: at the model's shape the two
    layouts of 64 experts are about 4.6 GB."""
    built = {}

    def get(local: int, inter: int, hidden: int):
        key = (local, inter, hidden)
        if key not in built:
            built[key] = _weights(*key)
        return built[key]

    yield get
    built.clear()
    torch.cuda.empty_cache()


def _routing(g, tokens, experts, top_k, local, offset, local_routes):
    """Distinct global expert ids per token, a known number of them on this rank and in a
    random order, with positive weights that sum to the routed scaling factor."""
    inside = torch.arange(offset, offset + local)
    outside = torch.cat([torch.arange(0, offset), torch.arange(offset + local, experts)])
    ids = torch.empty(tokens, top_k, dtype=torch.long)
    for t in range(tokens):
        n = local_routes[t % len(local_routes)]
        row = torch.cat(
            [
                inside[torch.randperm(local, generator=g)[:n]],
                outside[torch.randperm(experts - local, generator=g)[: top_k - n]],
            ]
        )
        ids[t] = row[torch.randperm(top_k, generator=g)]
    weights = torch.rand(tokens, top_k, generator=g) + 0.1
    weights = weights / weights.sum(-1, keepdim=True) * ROUTED_SCALE
    return ids.to(torch.int32).cuda(), weights.float().cuda()


def _args(spec, seed, weights, rank=1, local_routes=LOCAL_ROUTES, out_dtype=BF16, append=False):
    """One call as (arguments of `__call__`, arguments of `reference`).

    The two differ in the weight layout only: `__call__` takes the kernel layout,
    `reference` the checkpoint layout it dequantizes. `rank` picks the expert window.
    The sums come in `out_dtype`, bf16 as the ModelCore asks for them. With `append`, random
    `[T, H]` rows in `out_dtype` ride behind the sums.
    """
    local, hidden, inter = spec["local"], spec["hidden"], spec["intermediate"]
    experts, top_k, tokens = spec["experts"], spec["top_k"], spec["tokens"]
    offset = rank * local
    checkpoint, kernel = weights(local, inter, hidden)
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(tokens, hidden, generator=g, device="cuda").to(torch.bfloat16)
    norm_scale = 1.0 + 0.2 * torch.randn(local, hidden, generator=g, device="cuda")
    ids, route_weights = _routing(
        torch.Generator().manual_seed(seed), tokens, experts, top_k, local, offset, local_routes
    )
    scale_ones = torch.ones(local, dtype=torch.float32, device="cuda")
    behind = (
        torch.randn(tokens, hidden, generator=g, device="cuda").to(out_dtype) if append else None
    )
    tail = [
        scale_ones,
        norm_scale,
        experts,
        top_k,
        inter,
        offset,
        local,
        EPS,
        out_dtype,
        behind,
        PDL,
    ]
    return [x, ids, route_weights, *kernel, *tail], [x, ids, route_weights, *checkpoint, *tail]


def _has_local_route(args) -> torch.Tensor:
    """`[T]` bool: whether a token has at least one route in this rank's window."""
    ids, offset, local = args[1].long(), args[12], args[13]
    return ((ids >= offset) & (ids < offset + local)).any(-1)


def _gap(out: torch.Tensor, ref: torch.Tensor):
    """(relative L2 over the whole output, lowest cosine over the rows `ref` is nonzero on)."""
    o, r = out.double(), ref.double()
    rel = ((o - r).norm() / r.norm().clamp_min(1e-30)).item()
    live = r.norm(dim=-1) > 0
    if not live.any():
        return rel, 1.0
    return rel, torch.nn.functional.cosine_similarity(o[live], r[live], dim=-1).min().item()


def _check(out: torch.Tensor, ref: torch.Tensor, call_args, label: str) -> None:
    """The sums `out` `[T, H]` against the reference's, both in bf16."""
    tokens, hidden = call_args[0].shape
    assert out.shape == (tokens, hidden) and out.dtype == BF16
    out, ref = out.float(), ref.float()
    assert torch.isfinite(out).all(), "an uninitialized kernel row reached the output"
    live = _has_local_route(call_args)
    # A token none of whose experts are this rank's contributes nothing, exactly.
    assert torch.count_nonzero(out[~live]) == 0
    assert torch.count_nonzero(ref[~live]) == 0
    assert (out[live].abs().amax(-1) > 0).all()
    rel, cos = _gap(out, ref)
    print(f"\n  {label}: relative L2 {rel:.4f}, lowest cosine {cos:.5f}")
    assert rel < MAX_REL_L2, f"relative L2 {rel:.4f}"
    assert cos > MIN_COSINE, f"lowest per-token cosine {cos:.5f}"


@pytest.fixture(scope="module")
def expert_plans() -> Callable[..., DecodeExpertPlan]:
    device = torch.device("cuda", torch.cuda.current_device())

    @cache
    def plan(
        local: int, balanced_rows: int | None, short_rows: int, preload_ids: bool = False
    ) -> DecodeExpertPlan:
        return DecodeExpertPlan.build(
            device,
            local,
            enable_pdl=PDL,
            balanced_rows=balanced_rows,
            short_rows=short_rows,
            preload_ids=preload_ids,
        )

    return plan


@pytest.mark.parametrize("cell", LOCAL_CELLS, ids=[c.why[:48] for c in LOCAL_CELLS])
def test_certified_cells(
    cell: Cell,
    certifying: Callable[[OpWrapper], None],  # noqa: F811
    expert_weights: Callable,
    expert_plans: Callable[[int, int | None, int], DecodeExpertPlan],
) -> None:
    """Each cell under inference mode, as the engine runs every forward.

    The pattern of `LOCAL_ROUTES` gives every cell of three tokens or more a token with no
    route on the rank, whose row has to be exactly zero.
    """
    certifying(op)
    spec = cell.spec
    tokens = spec["tokens"]
    call_args, ref_args = _args(
        spec,
        _seed(cell.why),
        expert_weights,
        rank=spec["rank"],
        local_routes=spec.get("local_routes", LOCAL_ROUTES),
        append=spec["append"],
    )
    plan = None
    inputs = call_args[0]
    if spec.get("fused"):
        plan = expert_plans(spec["local"], spec.get("balanced_rows"), spec.get("short_rows", 0))
    elif spec.get("prefill"):
        plan = replace(expert_plans(spec["local"], None, 0), prefill=True)
        inputs = mxfp8_quantize.reference(inputs, False)
        ref_args[0] = inputs
    ref = op.reference(*ref_args)
    with torch.inference_mode():
        out = op(inputs, *call_args[1:], decode_plan=plan)
    if plan is not None:
        # The next launch of the plan, such as a graph replay, starts from zeroed counters.
        assert not plan.counters.any()
        assert plan.queue is None or not plan.queue.any()
    assert out.shape[0] == (2 * tokens if spec["append"] else tokens)
    if spec["append"]:
        # One message: the sums, and the shared expert's rows copied behind them bit for bit.
        behind = call_args[16]
        assert torch.equal(out[tokens:], behind), "the appended rows are copied as they are"
        assert torch.equal(ref[tokens:], behind)
    _check(out[:tokens], ref[:tokens], call_args, cell.why[:48])


# MV2-EXCEPTION(unit-test): preloading the route ids promises the same sums bit for bit
@pytest.mark.parametrize("tokens", [9, 27, 36, 45, 72, 90])
def test_preloaded_route_ids_match(
    tokens: int, expert_weights, expert_plans: Callable[..., DecodeExpertPlan]
) -> None:
    """Launches that load every route id in one round before the tile tables return the same sums
    bit for bit on the balanced, short and small launchers."""
    spec = dict(MODEL, tokens=tokens, local=48)
    call_args, _ = _args(
        spec, _seed(f"preload {tokens}"), expert_weights, rank=0, local_routes=(5, 2, 7, 1, 6, 3)
    )
    balanced = 90 if tokens > 36 else None
    short = 27 if tokens <= 27 else 0
    outs = []
    for preload in (False, True):
        plan = expert_plans(48, balanced, short, preload)
        with torch.inference_mode():
            outs.append(op(*call_args, decode_plan=plan))
        torch.cuda.synchronize()
        assert not plan.counters.any()
        assert plan.queue is None or not plan.queue.any()
    assert torch.equal(outs[0], outs[1])


def test_step_with_no_local_route_is_all_zero(expert_weights) -> None:
    """One decode token whose experts are all on other ranks: the kernel is called with no
    route to run. With uniform routing that is about one decode step in ten on a given rank.

    Run on rank 0, whose window starts at expert id 0.
    """
    spec = dict(MODEL, tokens=1)
    call_args, ref_args = _args(spec, 19, expert_weights, rank=0, local_routes=(0,))
    assert not _has_local_route(call_args).any()
    out = op(*call_args)
    assert out.shape == (1, spec["hidden"]) and out.dtype == BF16
    assert torch.count_nonzero(out) == 0
    assert torch.count_nonzero(op.reference(*ref_args)) == 0


def test_dequantize_mxfp4_hand_built() -> None:
    """Value `2j` is the low nibble of byte `j`, value `2j + 1` the high nibble, and scale
    byte `s` multiplies its 32 values by `2^(s - 127)`."""
    # Two bytes spelled out: 0x21 holds codes 1 then 2 (0.5, 1.0); 0x9F holds codes 15 then 9
    # (-6.0, -0.5). The scale byte 128 doubles them.
    packed = torch.zeros(1, 16, dtype=torch.uint8, device="cuda")
    packed[0, 0], packed[0, 1] = 0x21, 0x9F
    scales = torch.tensor([[128]], dtype=torch.uint8, device="cuda")
    assert dequantize_mxfp4(packed, scales)[0, :4].tolist() == [1.0, 2.0, -12.0, -1.0]

    # Two rows of K = 64 covering every code, with a different scale per 32-value block.
    codes = [
        [*range(16), *reversed(range(16)), *range(8, 16), *range(8), *range(16)],
        [(3 * i + 1) % 16 for i in range(64)],
    ]
    scale_bytes = [[127, 130], [124, 117]]
    packed = torch.tensor(
        [[row[2 * j] | (row[2 * j + 1] << 4) for j in range(32)] for row in codes],
        dtype=torch.uint8,
        device="cuda",
    )
    scales = torch.tensor(scale_bytes, dtype=torch.uint8, device="cuda")
    want = torch.tensor(
        [
            [
                (-1.0 if code & 8 else 1.0)
                * E2M1_MAGNITUDES[code & 7]
                * 2.0 ** (scale_bytes[r][i // 32] - 127)
                for i, code in enumerate(row)
            ]
            for r, row in enumerate(codes)
        ],
        dtype=torch.float32,
        device="cuda",
    )
    got = dequantize_mxfp4(packed, scales)
    assert got.dtype == torch.float32 and got.shape == (2, 64)
    assert torch.equal(got, want)
    # Leading dimensions pass through: the expert stack is [E, rows, K / 2].
    assert torch.equal(dequantize_mxfp4(packed[None], scales[None]), want[None])


def test_kernel_weights_is_flashinfer_row_shuffle_per_expert() -> None:
    from flashinfer import shuffle_matrix_a

    g = torch.Generator(device="cuda").manual_seed(29)
    packed = torch.randint(0, 256, (3, 256, 64), generator=g, dtype=torch.uint8, device="cuda")
    out = kernel_weights(packed)
    assert out.shape == packed.shape and out.dtype == torch.uint8 and out.is_contiguous()
    for e in range(packed.shape[0]):
        assert torch.equal(out[e], shuffle_matrix_a(packed[e].contiguous(), 128))

    # A row shuffle and nothing else: tag every row with its index and read the order back.
    tags = torch.arange(256, dtype=torch.uint8, device="cuda").view(1, 256, 1)
    order = kernel_weights(tags.expand(3, 256, 64).contiguous())
    assert (order == order[:, :, :1]).all(), "a row's bytes stay together"
    assert torch.equal(
        order[:, :, 0].long().sort(-1).values, torch.arange(256, device="cuda").expand(3, 256)
    ), "every row appears once"
    assert torch.equal(order[0], order[1]) and torch.equal(order[0], order[2])


def _tiny_args():
    """Valid arguments at a toy shape, for the guard only: nothing here reaches the kernel."""
    local, hidden, inter, experts, top_k = 2, 64, 32, 8, 2
    x = torch.zeros(3, hidden, dtype=torch.bfloat16, device="cuda")
    ids = torch.zeros(3, top_k, dtype=torch.int32, device="cuda")
    weights = torch.ones(3, top_k, dtype=torch.float32, device="cuda")
    fc1_w = torch.zeros(local, inter, hidden // 2, dtype=torch.uint8, device="cuda")
    fc1_s = torch.zeros(local, inter, hidden // 32, dtype=torch.uint8, device="cuda")
    fc2_w = torch.zeros(local, hidden, inter // 2, dtype=torch.uint8, device="cuda")
    fc2_s = torch.zeros(local, hidden, inter // 32, dtype=torch.uint8, device="cuda")
    scale_ones = torch.ones(local, dtype=torch.float32, device="cuda")
    norm_scale = torch.ones(local, hidden, dtype=torch.float32, device="cuda")
    return [x, ids, weights, fc1_w, fc1_s, fc2_w, fc2_s, scale_ones, norm_scale] + [
        experts,
        top_k,
        inter,
        0,
        local,
        EPS,
        torch.float32,
        None,
        PDL,
    ]


@pytest.mark.parametrize(
    "case",
    [
        "fp32_x",
        "int64_ids",
        "gated_fc1_rows",
        "norm_scale_all_experts",
        "append_in_another_dtype",
    ],
)
def test_guard(case) -> None:
    """`is_valid` is called directly, not through a guarded op call: a guard that wrongly
    admitted one of these would hand the kernel toy weights."""
    args = _tiny_args()
    op.is_valid(*args)
    match = None
    if case == "fp32_x":
        args[0], match = args[0].float(), "bf16"
    elif case == "int64_ids":
        args[1] = args[1].long()
    elif case == "gated_fc1_rows":
        # A gated expert's FC1 has 2 I rows; these experts have I.
        args[3], match = torch.cat([args[3], args[3]], dim=1), "I rows"
    elif case == "norm_scale_all_experts":
        # The scales of all 8 experts instead of this rank's window of 2.
        args[8], match = torch.ones(8, 64, device="cuda"), "window"
    else:
        # The rows behind the sums are copied as they are, so they must be in the output dtype.
        args[16], match = torch.zeros(3, 64, dtype=torch.bfloat16, device="cuda"), "output dtype"
    with pytest.raises(AssertionError, match=match):
        op.is_valid(*args)
