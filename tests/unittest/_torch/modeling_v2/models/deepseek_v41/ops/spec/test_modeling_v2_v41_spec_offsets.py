# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""`v41_spec_offsets` (RuntimeHooks.spec_offsets_op): the overlap scheduler's two speculative step corrections in one
launch, bit for bit the in-place adds; other layouts are declined."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.spec.spec_offsets import (
    v41_spec_offsets as op,
)

if (
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() != (10, 7)
    or not op.available()
):
    pytest.skip("v41_spec_offsets requires an SM107 build of the op", allow_module_level=True)

I32 = torch.iinfo(torch.int32)


def _inputs(tokens, seqs, seed, wrap=False):
    g = torch.Generator(device="cuda").manual_seed(seed)
    lo, hi = (I32.min, I32.max) if wrap else (0, 1 << 20)
    pos = torch.randint(lo, hi, (tokens,), generator=g, device="cuda", dtype=torch.int32)
    kv = torch.randint(lo, hi, (seqs,), generator=g, device="cuda", dtype=torch.int32)
    pos_off = torch.randint(
        -8 if not wrap else lo,
        8 if not wrap else hi,
        (tokens,),
        generator=g,
        device="cuda",
        dtype=torch.int32,
    )
    kv_off = torch.randint(
        -8 if not wrap else lo,
        8 if not wrap else hi,
        (seqs,),
        generator=g,
        device="cuda",
        dtype=torch.int32,
    )
    if wrap:
        pos[:2], pos_off[:2] = I32.max, 1  # overflow wraps, as the ATen add does
        kv[:1], kv_off[:1] = I32.min, -1
    return pos, pos_off, kv, kv_off


CELLS = [c.spec for c in op.CELLS] + [
    dict(tokens=1, seqs=1),
    dict(tokens=300, seqs=75),
    dict(tokens=4, seqs=0),
]


@pytest.mark.parametrize("spec", CELLS, ids=lambda s: "-".join(f"{k}{v}" for k, v in s.items()))
def test_bitwise_aten_adds(spec) -> None:
    for trial in range(3):
        pos, pos_off, kv, kv_off = _inputs(
            spec["tokens"], spec["seqs"], 97 * trial + spec["tokens"], spec.get("wrap", False)
        )
        ref_pos, ref_kv = pos.clone(), kv.clone()
        op.reference(ref_pos, pos_off, ref_kv, kv_off)
        assert op(pos, pos_off, kv, kv_off) is True
        torch.cuda.synchronize()
        assert torch.equal(pos, ref_pos) and torch.equal(kv, ref_kv), f"trial {trial}"


@pytest.mark.parametrize(
    "bad",
    ["int64", "strided", "length", "2d"],
)
def test_declines_other_layouts_without_writing(bad) -> None:
    pos, pos_off, kv, kv_off = _inputs(8, 2, 3)
    if bad == "int64":
        kv = kv.long()
    elif bad == "strided":
        pos = torch.zeros(16, dtype=torch.int32, device="cuda")[::2]
    elif bad == "length":
        pos_off = pos_off[:7]
    else:
        pos = pos.view(2, 4)
    before = (pos.clone(), kv.clone())
    assert op(pos, pos_off, kv, kv_off) is False
    torch.cuda.synchronize()
    assert torch.equal(pos, before[0]) and torch.equal(kv, before[1])
