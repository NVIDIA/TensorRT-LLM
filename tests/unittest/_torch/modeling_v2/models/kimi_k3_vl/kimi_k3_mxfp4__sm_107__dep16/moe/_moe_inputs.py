# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Operands of the Kimi K3 MXFP4 dep16 MoE op tests: random checkpoint-layout MXFP4 experts packed into the
TRTLLM-Gen layout the kernels read, MXFP8 rows, top-16 routings, and their FP32 dequantized values."""

from __future__ import annotations

from typing import Dict, List, Tuple

import pytest
import torch

HIDDEN = 3584
INTER = 3072
TOP_K = 16
NUM_EXPERTS = 896
SF_VEC = 32
#: Kimi K3's SiTU caps (activation_situ_beta, activation_situ_linear_beta).
GATE_CAP, LINEAR_CAP = 4.0, 25.0


def sm107() -> pytest.MarkDecorator:
    """The mark of a single-GPU op test: it runs on sm_107, where the ops are certified."""
    return pytest.mark.skipif(
        not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
        reason="certified on sm_107",
    )


def generator(seed: int) -> torch.Generator:
    return torch.Generator(device="cuda").manual_seed(seed % 2**31)


def dequant_mxfp8(q: torch.Tensor, sf: torch.Tensor) -> torch.Tensor:
    """FP32 values of E4M3 ``q [r, c]`` with linear UE8M0 ``sf [r, c / 32]``."""
    return q.float() * torch.exp2(sf.float() - 127.0).repeat_interleave(SF_VEC, 1)


def mxfp8_rows(
    rows: int, gen: torch.Generator, cols: int = HIDDEN
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Random E4M3 ``[rows, cols]`` (no -0, no NaN) with UE8M0 scales in 2^-4..2^0."""
    q = (
        torch.randn(rows, cols, generator=gen, device="cuda")
        .clamp(-200, 200)
        .to(torch.float8_e4m3fn)
    )
    bits = q.view(torch.uint8)
    q = torch.where(bits == 0x80, torch.zeros_like(bits), bits).view(torch.float8_e4m3fn)
    sf = torch.randint(
        123, 128, (rows, cols // SF_VEC), generator=gen, device="cuda", dtype=torch.uint8
    )
    return q, sf


class Experts:
    """``local`` random checkpoint experts (``w1`` gate / ``w3`` up ``[3072, 1792]`` + ``[3072, 112]`` scales, ``w2``
    ``[3584, 1536]`` + ``[3584, 96]``) and their slots in the TRTLLM-Gen layout (``ExpertWeights``); ``checkpoint``
    is the unpacked form the ops' references take."""

    def __init__(self, local: int, slot_start: int, seed: int):
        from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.kimi_k3_mxfp4__sm_107__dep16.kernels.moe.plan import (  # noqa: E501
            ExpertWeights,
        )
        from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.kimi_k3_mxfp4__sm_107__dep16.ops.moe import (  # noqa: E501
            mxfp4_expert_pack as pack,
        )

        gen = generator(seed)
        self.local, self.slot_start = local, slot_start

        def nib(*shape):
            return torch.randint(0, 256, shape, generator=gen, device="cuda", dtype=torch.uint8)

        def sf(*shape):
            return torch.randint(118, 124, shape, generator=gen, device="cuda", dtype=torch.uint8)

        self.ckpt: List[Dict[str, torch.Tensor]] = []
        shapes = pack.expert_weight_shapes(local, INTER, HIDDEN, 1)
        dst = {
            name: torch.empty(s, dtype=torch.uint8, device="cuda")
            for name, s in shapes._asdict().items()
        }
        loaded = set()
        for slot in range(local):
            w = dict(
                w1_weight=nib(INTER, HIDDEN // 2),
                w1_weight_scale=sf(INTER, HIDDEN // SF_VEC),
                w3_weight=nib(INTER, HIDDEN // 2),
                w3_weight_scale=sf(INTER, HIDDEN // SF_VEC),
                w2_weight=nib(HIDDEN, INTER // 2),
                w2_weight_scale=sf(HIDDEN, INTER // SF_VEC),
            )
            self.ckpt.append(w)
            pack.load_packed_mxfp4_expert(
                dst["w3_w1_weight"],
                dst["w3_w1_weight_scale"],
                dst["w2_weight"],
                dst["w2_weight_scale"],
                slot,
                loaded,
                intermediate_size=INTER,
                moe_tp_size=1,
                moe_tp_rank=0,
                **w,
            )
        self.packed = dst
        self.weights = ExpertWeights(
            dst["w3_w1_weight"],
            dst["w3_w1_weight_scale"],
            dst["w2_weight"],
            dst["w2_weight_scale"],
            slot_start,
            local,
            GATE_CAP,
            LINEAR_CAP,
        )
        self.checkpoint = pack.CheckpointExperts(self.ckpt, GATE_CAP, LINEAR_CAP)


def random_routing(
    rows: int, gen: torch.Generator, unused_every: int = 0
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Distinct top-16 int32 ids over the 896 experts and positive BF16 weights summing to about 1; with
    ``unused_every`` every such row is an unused receive slot (ids -1)."""
    ids = torch.argsort(torch.rand(rows, NUM_EXPERTS, generator=gen, device="cuda"), dim=1)[
        :, :TOP_K
    ]
    ids = ids.to(torch.int32)
    if unused_every:
        ids[::unused_every] = -1
    w = torch.rand(rows, TOP_K, generator=gen, device="cuda") + 0.5
    return ids.contiguous(), (w / w.sum(1, keepdim=True)).to(torch.bfloat16).contiguous()


def assert_mxfp8_close(q: torch.Tensor, sf: torch.Tensor, ref: torch.Tensor, what: str) -> None:
    """``(q, sf)`` is the MXFP8 quantization of FP32 ``ref`` up to the rounding of the values it was computed from:
    every element within one E4M3 step of the reference value (a block may take the neighbouring scale), and at
    least 98 % of the elements on the reference's own E4M3 grid point."""
    got = dequant_mxfp8(q, sf)
    assert bool(torch.isfinite(got).all() and torch.isfinite(ref).all()), f"{what}: not finite"
    blocks = ref.abs().view(ref.shape[0], -1, SF_VEC).amax(-1)
    floor = (blocks / 448.0 * 2.0**-6).repeat_interleave(SF_VEC, 1)
    err = (got - ref).abs()
    bad = err > 0.126 * ref.abs() + floor
    assert not bool(bad.any()), f"{what}: {int(bad.sum())} elements off by more than one E4M3 step"
    exact = (err <= 0.0626 * ref.abs() + floor).float().mean().item()
    assert exact >= 0.98, (
        f"{what}: only {exact:.4f} of the elements round to the reference's grid point"
    )
