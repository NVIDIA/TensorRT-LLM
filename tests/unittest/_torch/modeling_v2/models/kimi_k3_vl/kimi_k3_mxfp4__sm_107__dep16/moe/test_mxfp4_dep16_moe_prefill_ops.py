# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU tests of the prefill MoE ops on their cells: the pinned-tactic TRTLLM-Gen W4A8 runner bitwise against the
catalog runner with its autotuned tactic, and the two MXFP4 packing ops of the expert loader against their
references (byte permutations: bit-identity is their contract)."""

import zlib

import pytest
import torch

pytest.importorskip("cutlass")

from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.kimi_k3_mxfp4__sm_107__dep16.ops.moe import (  # noqa: E501, E402
    mxfp4_expert_pack as pack,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.kimi_k3_mxfp4__sm_107__dep16.ops.moe.w4a8_moe_runner import (  # noqa: E501, E402
    HIDDEN,
    NUM_EXPERTS,
    TOP_K,
    k3_w4a8_moe_runner,
)

__extra_import_path__ = ["../../../..", "."]
from _moe_inputs import GATE_CAP, LINEAR_CAP, generator, sm107  # noqa: E402
from _validating import validating  # noqa: E402

pytestmark = sm107()


def _runner_args(spec: dict, gen: torch.Generator) -> tuple:
    """One rank's random prepared operands (any bytes are valid MXFP4 / UE8M0; scale exponents 2^-9..2^-4 keep the
    outputs finite) and distinct top-16 ids over the 896 experts, the rank owning local experts ``[0, local)``."""
    rows, local, inter = spec["rows"], spec["local"], spec["inter"]

    def nib(*shape):
        return torch.randint(0, 256, shape, generator=gen, device="cuda", dtype=torch.uint8)

    def sf(*shape):
        return torch.randint(118, 124, shape, generator=gen, device="cuda", dtype=torch.uint8)

    x = (torch.randn(rows, HIDDEN, generator=gen, device="cuda") * 2).to(torch.bfloat16)
    xq, xsf = torch.ops.trtllm.mxfp8_quantize(x, False, alignment=32)
    ids = torch.argsort(torch.rand(rows, NUM_EXPERTS, generator=gen, device="cuda"), dim=1)[
        :, :TOP_K
    ]
    w = torch.rand(rows, TOP_K, generator=gen, device="cuda") + 0.5
    w = (w / w.sum(1, keepdim=True)).to(torch.bfloat16)
    return (
        xq,
        xsf.view(rows, -1),
        ids.to(torch.int32).contiguous(),
        w.contiguous(),
        nib(local, 2 * inter, HIDDEN // 2),
        sf(local, 2 * inter, HIDDEN // 32),
        torch.full((local,), GATE_CAP, dtype=torch.float32, device="cuda"),
        torch.full((local,), LINEAR_CAP, dtype=torch.float32, device="cuda"),
        nib(local, HIDDEN, inter // 2),
        sf(local, HIDDEN, inter // 32),
        inter,
        inter,
        0,
        local,
        spec["tactic"],
    )


@pytest.mark.parametrize(
    "cell", k3_w4a8_moe_runner.CELLS, ids=[c.why[:44] for c in k3_w4a8_moe_runner.CELLS]
)
def test_w4a8_moe_runner_cells(cell) -> None:
    args = _runner_args(cell.spec, generator(zlib.crc32(cell.why.encode())))
    with validating(k3_w4a8_moe_runner):
        out = k3_w4a8_moe_runner(*args)
    ref = k3_w4a8_moe_runner.reference(*args)
    assert out.shape == (cell.spec["rows"], HIDDEN) and out.dtype is torch.bfloat16
    assert torch.isfinite(ref.float()).all()
    # A tactic changes the token tiling and the CTA schedule, not the per-expert K order: exact.
    assert torch.equal(out.view(torch.int16), ref.view(torch.int16)), "pinned tactic is not bitwise"


@pytest.mark.parametrize(
    "cell", pack.k3_shuffle_matrix.CELLS, ids=[c.why[:60] for c in pack.k3_shuffle_matrix.CELLS]
)
def test_shuffle_matrix_cells(cell) -> None:
    spec = cell.spec
    gen = generator(zlib.crc32(cell.why.encode()))
    x = torch.randint(
        0, 256, (spec["rows"], spec["cols"]), generator=gen, dtype=torch.uint8, device="cuda"
    )
    if spec["kind"] == "w31":
        indices = pack._w3_w1_permute_indices(x, num_elts_per_sf=spec["sf"])
    else:
        indices = pack._w2_permute_indices(x, num_elts_per_sf=spec["sf"])
    with validating(pack.k3_shuffle_matrix):
        out = pack.k3_shuffle_matrix(x, indices)
    assert torch.equal(out, pack.k3_shuffle_matrix.reference(x, indices))
    # The permutation moves rows: identity indices would pass the comparison above too.
    assert not torch.equal(indices.cpu(), torch.arange(spec["rows"]))


@pytest.mark.parametrize(
    "cell",
    pack.k3_block_scale_interleave.CELLS,
    ids=[c.why[:60] for c in pack.k3_block_scale_interleave.CELLS],
)
def test_block_scale_interleave_cells(cell) -> None:
    spec = cell.spec
    gen = generator(zlib.crc32(cell.why.encode()))
    x = torch.randint(
        0, 256, (spec["rows"], spec["cols"]), generator=gen, dtype=torch.uint8, device="cuda"
    )
    with validating(pack.k3_block_scale_interleave):
        out = pack.k3_block_scale_interleave(x)
    assert torch.equal(out, pack.k3_block_scale_interleave.reference(x))
