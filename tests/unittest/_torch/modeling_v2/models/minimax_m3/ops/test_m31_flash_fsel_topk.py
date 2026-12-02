# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the family ``ops/m3_fsel_topk`` entry (FSEL top-16 select,
``mv2_minimax_m3::minimax_m3_sm107tp4_fsel_topk``) of the MiniMax-M3.1-Flash sm_107 tp2, tp4 and tp8 targets: the
table equals the select contract's reference, as a set and in order, on every certified cell, and on what the targets
run that the cells do not declare: mixed / tied / clustered / edge rows across the 6-, 16- and 18-key bodies, both
score layouts (block-major and row-contiguous), and the long-context decode rows 1..8 and the bound + 1 through the
targets' adapter (``fsel_select_blocks``) at their launch (PDL, trigger phase 0, variant 6)."""

import zlib

import pytest
import torch

import tensorrt_llm  # noqa: F401
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops import m3_fsel_topk as fsel
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.m3_fsel_topk import TOPK
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.m3_fsel_topk import m3_fsel_topk as op

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
    reason="the sm_107 targets run on SM107 only",
)

# Valid-block counts on every path: <= 16 (copied), the 6-, 16- and 18-key bodies and their edges, past the row
# (clamped, no local forcing), and zero / negative (CUDA-graph padding rows).
_MIXED_VALID = (
    0,
    5,
    16,
    17,
    200,
    1536,
    1537,
    4096,
    4097,
    4224,
    8192,
    8193,
    9000,
    1,
    300,
    6000,
    129,
    3000,
    -3,
)


def _scores(spec, g):
    nb, tq, h = spec["num_blocks"], spec["total_q"], spec["num_kv_heads"]
    s = torch.randn(h, nb, tq, generator=g, device="cuda", dtype=torch.float32)
    kind = spec["scores"]
    if kind == "ties":
        # Even tokens: a flat row with ten winners (thousands tie at the 16th-largest score: pool overflow, the radix
        # fallback's mass-tie path). Odd tokens: a coarse grid (ties broken by block index).
        s[:, :, 0::2] = 0.25
        winners = torch.randint(0, nb, (h, 10, tq), generator=g, device="cuda")
        s[:, :, 0::2].scatter_(1, winners[:, :, 0::2], 3.0)
        s[:, :, 1::2] = (s[:, :, 1::2] * 2).round() / 2
    elif kind == "clustered":
        # The top scores in one contiguous run of blocks (one warp's lanes): the witness pool's worst case.
        start = int(torch.randint(0, max(1, nb - 64), (1,), generator=g, device="cuda"))
        s[:, start : start + 48, :] += 6.0
    elif kind == "edges":
        s[:, 3::40, :] = -0.0
        s[:, 4::40, :] = 0.0
        s[:, 5::41, :] = 1e-40
        s[:, 6::43, :] = -1e-40
        s[:, 9::97, :] = 1e28
        s[:, 10::89, :] = -1e28
    elif kind == "nonfinite":
        s[:, 7::50, :] = float("inf")
        s[:, 11::70, :] = float("nan")
        s[:, :, 1::2] = float("-inf")
        s[:, 0:5, 1::2] = 1.0
    return s


def _valid(spec, g):
    tq, nb = spec["total_q"], spec["num_blocks"]
    if spec["valid"] == "mixed":
        vals = [_MIXED_VALID[i % len(_MIXED_VALID)] for i in range(tq)]
    elif spec["valid"] == "c1_150k":
        # 1 request x total_q query rows ending at 150,000 tokens, 128-token blocks.
        vals = [(150000 - tq + t + 1 + 127) // 128 for t in range(tq)]
    else:
        vals = (nb - torch.randint(0, 12, (tq,), generator=g, device="cuda")).tolist()
        vals[0] = nb
    return torch.tensor(vals, dtype=torch.int32, device="cuda")


def _case(spec, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    scores = _scores(spec, g)
    nvb = _valid(spec, g)
    out = torch.empty(
        spec["num_kv_heads"], spec["total_q"], TOPK, dtype=torch.int32, device="cuda"
    ).permute(1, 0, 2)
    return scores, nvb, out


_M3 = dict(num_kv_heads=1, init_blocks=0, local_blocks=1)

# (id, how the op is launched, spec or layout parameters, seed)
CASES = [
    (f"cell: {c.why[:40]}", "cell", c.spec, zlib.crc32(c.why.encode()) % 2**31) for c in op.CELLS
]
# Mixed rows on all three bodies, with tied / clustered / edge scores, at the PDL launch.
CASES += [
    (
        f"mixed rows, {kind} scores, {nb} blocks",
        "pdl",
        dict(num_blocks=nb, total_q=len(_MIXED_VALID), valid="mixed", scores=kind, **_M3),
        nb,
    )
    for kind in ("random", "ties", "clustered", "edges")
    for nb in (129, 8193, 9216)
]
# The scorer's block-major layout (block stride = total_q) and the row-contiguous one (block stride 1).
CASES += [
    (f"{layout} layout, {valid} valid blocks", layout, dict(valid=valid), valid)
    for layout in ("kv_blocks_q", "kv_q_blocks")
    for valid in (17, 1172, 1537, 4097, 9216)
]
# A 1M-token cache's 8193-block scores, 150K-token rows, at every row count the targets dispatch to FSEL (1..8) and at
# the bound + 1 (the targets run their DSL select there; the op itself stays exact), through the targets' adapter.
CASES += [
    (
        f"long context, {tq} rows, seed {seed}",
        "adapter",
        dict(num_blocks=8193, total_q=tq, valid="c1_150k", scores="random", **_M3),
        seed,
    )
    for tq in (1, 8, 9)
    for seed in (11, 12, 13)
]


@pytest.mark.parametrize("name,launch,spec,seed", CASES, ids=[c[0] for c in CASES])
def test_certified_cells(name, launch, spec, seed) -> None:
    """The op's table equals the reference (set and order: both are ascending ids, -1 tail)."""
    if launch in ("kv_blocks_q", "kv_q_blocks"):
        valid = spec["valid"]
        g = torch.Generator(device="cuda").manual_seed(seed)
        scores = torch.randn(1, max(valid, 129), 8, generator=g, device="cuda")
        if launch == "kv_q_blocks":
            scores = scores.permute(0, 2, 1).contiguous().permute(0, 2, 1)
        nvb = torch.tensor([valid - (t % 2) for t in range(8)], dtype=torch.int32, device="cuda")
        out = torch.empty(1, 8, TOPK, dtype=torch.int32, device="cuda").permute(1, 0, 2)
        init_blocks, local_blocks = 0, 1
        op(scores, nvb, out, init_blocks, local_blocks, True)
    else:
        scores, nvb, out = _case(spec, seed)
        init_blocks, local_blocks = spec["init_blocks"], spec["local_blocks"]
        if launch == "cell":
            op(scores, nvb, out, init_blocks, local_blocks)
        elif launch == "pdl":
            op(scores, nvb, out, init_blocks, local_blocks, True)
        else:
            out = fsel.fsel_select_blocks(
                scores,
                n_valid_blocks=nvb,
                init_blocks=init_blocks,
                local_blocks=local_blocks,
                use_pdl=True,
                trigger_phase=0,
                variant=fsel.VARIANT,
            )
            assert out is not None, "the adapter declined a shape inside the op's range"
    ref = op.reference(scores, nvb, out, init_blocks, local_blocks)
    # Tolerance: exact. The op computes nothing on the scores (its input, compared as given), so no selection hinges on
    # a near-tie at some tolerance; ties are broken by the lower block id in the op and the reference alike.
    assert torch.equal(out, ref), (
        f"{name}: the FSEL table differs from the select contract's reference"
    )
