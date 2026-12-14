# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A decode step's routed experts over 128-row intermediate blocks, in one launch of 4- or 8-CTA
clusters (`native_ops.fp8_block_moe_tpb`, CUDA C++ in the family's `csrc/fp8BlockMoeTpb.cu`).

An expert's intermediate is 128-row blocks (Qwen3.8-Flash-Next's 640 five, Qwen4-35B-A3B's 512
four) and its activation needs nothing outside a block, so the routed experts are dealt by blocks
over the four tep4 ranks: expert e's block b lives on rank (e + b) % 4, and each rank returns its
partial for the TP sum after the layer. A cluster runs a block's FC1 -> activation -> FC2, sharing
the FC1 outputs through distributed shared memory; partials are summed in cluster order
(deterministic). The kernel compiles for the checkpoints in `GEOMETRIES`; the operands' widths pick one.

Operands (`BlockExperts`), block-major, a rank's `blocks` as the loader lays them out
(`weights._block_experts`, blocks dealt by `block_ids`), H the hidden size:
`w1 [blocks, 256, H]` e4m3 (rows: the block's 128 up rows, then its 128 gate rows),
`s1 [blocks, 2, H / 128]` fp32, `w2 [blocks, H, 128]` e4m3 (the block's 128 down_proj columns),
`s2 [blocks, H / 128]` fp32 (Qwen3.8-Flash-Next: 640 blocks, H 2560; Qwen4-35B-A3B: 256, 2048).
"""

from __future__ import annotations

import functools
from typing import NamedTuple

import torch

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2._native import load_family_ops
from tensorrt_llm._torch.modeling_v2.catalog._op import Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.archs import SERVED_ARCHS
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.moe.renorm_moe_routing_op import (
    renorm_moe_routing_op,
)

from .fp8_block_scale_moe_runner__cached_dispatch import dequantize_block_weight, requantize_1x128

# torch.ops.mv2_qwen4_exp, the family's shared native code (csrc/fp8BlockMoeTpb*).
native_ops = load_family_ops(__name__)

RANKS = 4
MAX_ROWS = 8
#: Intermediate columns of one work item of the folded shared-expert slice (`SharedBlocks`).
SHARED_ITEM_COLS = 32


class Geometry(NamedTuple):
    """A checkpoint's sizes the kernel compiles for (`csrc/fp8BlockMoeTpb.h`'s `TpbGeometry`)."""

    hidden: int
    experts: int
    top_k: int
    inter: int
    shared_inter: int

    @property
    def expert_blocks(self) -> int:
        """128-row intermediate blocks an expert has."""
        return self.inter // 128

    @property
    def blocks(self) -> int:
        """Blocks a rank holds (tep4 round robin: experts * expert_blocks / 4)."""
        return self.experts * self.expert_blocks // RANKS

    @property
    def shared_items(self) -> int:
        """Work items of a rank's shared-expert slice (its TP4 share in 32 columns)."""
        return self.shared_inter // RANKS // SHARED_ITEM_COLS


QWEN38_FLASH = Geometry(hidden=2560, experts=512, top_k=10, inter=640, shared_inter=640)
QWEN4_A3B = Geometry(hidden=2048, experts=256, top_k=8, inter=512, shared_inter=512)
#: The compiled geometries by (hidden, experts).
GEOMETRIES = {(g.hidden, g.experts): g for g in (QWEN38_FLASH, QWEN4_A3B)}


def geometry_of(hidden: int, experts: int) -> Geometry:
    """The compiled geometry of (hidden, experts); a KeyError names the ones there are."""
    g = GEOMETRIES.get((hidden, experts))
    if g is None:
        raise KeyError(
            f"no TPB geometry for hidden {hidden}, {experts} experts: {sorted(GEOMETRIES)}"
        )
    return g


class BlockExperts(NamedTuple):
    """One MoE layer's routed experts at this rank, block-major (see the module docstring)."""

    w1: torch.Tensor
    s1: torch.Tensor
    w2: torch.Tensor
    s2: torch.Tensor
    rank: int


class SharedBlocks(NamedTuple):
    """This rank's TP4 slice of the bf16 shared expert, folded into the launch (3..8 rows): `x` the
    MoE site's `[T, H]` bf16 rows, `gu` `[items, 64, H]` the slice's gate / up rows (item sb = columns
    `[w rank + 32 sb, +32)`, w = shared_inter / 4, as 8 groups of 4 columns, each `[gate 4 ; up 4]`),
    `gl` the `[H]` gate-logit row, `dn` `[items, H, 32]` the slice's down_proj columns (the loader's
    `tpb_sh_gu` / `tpb_sh_dn`; items = `Geometry.shared_items`)."""

    x: torch.Tensor
    gu: torch.Tensor
    gl: torch.Tensor
    dn: torch.Tensor


def block_ids(rank: int, geometry: Geometry = QWEN38_FLASH) -> tuple[list[int], list[int]]:
    """(expert, block) of each of a rank's `geometry.blocks` blocks: j < experts is expert j's block
    (rank - j) % 4; with five blocks an expert, j >= experts is expert 4 (j - experts) + rank's block 4."""
    n, last = geometry.experts, geometry.expert_blocks - 1
    experts = [j if j < n else 4 * (j - n) + rank for j in range(geometry.blocks)]
    blocks = [(rank - j) % RANKS if j < n else last for j in range(geometry.blocks)]
    return experts, blocks


_WORKSPACE: dict = {}


def _workspace(device: torch.device) -> torch.Tensor:
    index = device.index if device.index is not None else torch.cuda.current_device()
    ws = _WORKSPACE.get(index)
    if ws is None:
        nbytes = native_ops.fp8_block_moe_tpb_workspace_bytes()
        ws = torch.zeros(nbytes, dtype=torch.uint8, device=torch.device("cuda", index))
        _WORKSPACE[index] = ws
    return ws


@functools.cache
def _pdl(device_index: int) -> bool:
    return get_env_enable_pdl() and torch.cuda.get_device_capability(device_index)[0] >= 9


def _cells():
    qwen38 = (
        Cell(
            why="decode routed experts at 1 row, round-robin blocks of tep4 rank 0",
            spec=dict(rows=1, rank=0, capture=False, shared=False, geometry="qwen38"),
        ),
        Cell(
            why="decode routed experts at 8 rows, round-robin blocks of tep4 rank 3",
            spec=dict(rows=8, rank=3, capture=False, shared=False, geometry="qwen38"),
        ),
        Cell(
            why="captured decode routed experts at 3 rows, round-robin blocks, replayed twice",
            spec=dict(rows=3, rank=2, capture=True, shared=False, geometry="qwen38"),
        ),
        Cell(
            why="captured decode routed + folded shared expert at 6 rows, tep4 rank 1, replayed twice",
            spec=dict(rows=6, rank=1, capture=True, shared=True, geometry="qwen38"),
        ),
    )
    # Qwen4-35B-A3B's four blocks an expert: one block of every expert a rank, 8-CTA clusters at
    # its MTP draft step's row and 4-CTA clusters (with and without the folded shared expert) at
    # its 3..8-row decode and MTP-3 verify steps.
    qwen4 = tuple(
        Cell(
            why=f"Qwen4-35B-A3B decode routed{' + folded shared' if shared else ''} experts at "
            f"{r} rows, tep4 rank {rank}" + (", captured and replayed twice" if capture else ""),
            spec=dict(rows=r, rank=rank, capture=capture, shared=shared, geometry="qwen4"),
        )
        for r, rank, capture, shared in (
            (1, 1, False, False),
            (4, 3, True, False),
            (4, 2, True, True),
            (8, 0, False, False),
            (8, 1, False, True),
        )
    )
    return qwen38 + qwen4


class MoeTpbDecode(OpWrapper):
    """`partial = moe_tpb_decode(logits, xq, xsf, blocks, shared=None)`.

    `logits` `[T, E]` bf16 (the front end's), `xq` `[T, H]` e4m3 and `xsf` `[H / 128, >= T]` fp32 its
    1x128 scales transposed (`moe_front_router_quant`'s), `blocks` this rank's `BlockExperts`, `shared`
    this rank's slice of the shared expert to fold in (`SharedBlocks`, 3..8 rows). (H, E) is one of
    `GEOMETRIES`, which also fixes the top-k. Returns the `[T, H]` bf16 partial of this rank's blocks:
    the ranks' partials sum to the layer's routed experts (plus `sigmoid(gate logit) * shared` with
    `shared`)."""

    ARCHS = SERVED_ARCHS
    CELLS: tuple[Cell, ...] = _cells()

    note = """
    Source: `torch_ext::fp8BlockMoeTpb` (`csrc/fp8BlockMoeTpbOp.cpp`, kernel in
    `csrc/fp8BlockMoeTpb.cu`). The clusters' partials meet through counters in the op's
    per-device workspace, so calls on one device must not overlap in time. PDL per
    `TRTLLM_ENABLE_PDL` on sm_90+.
    """

    def __call__(self, logits, xq, xsf, blocks: BlockExperts, shared: SharedBlocks | None = None):
        extra = {}
        if shared is not None:
            extra.update(sh_x=shared.x, sh_gu=shared.gu, sh_gl=shared.gl, sh_dn=shared.dn)
        return native_ops.fp8_block_moe_tpb(
            logits,
            xq,
            xsf,
            blocks.w1,
            blocks.s1,
            blocks.w2,
            blocks.s2,
            int(blocks.rank),
            _workspace(logits.device),
            _pdl(logits.device.index),
            top_k=geometry_of(xq.shape[1], logits.shape[1]).top_k,
            **extra,
        )

    def reference(self, logits, xq, xsf, blocks: BlockExperts, shared: SharedBlocks | None = None):
        """The runner reference's arithmetic over this rank's blocks of `renorm_moe_routing_op`'s
        routing, fp32, rounded once; with `shared`, plus `sigmoid(gate logit) * slice`."""
        routed = self._routed(logits, xq, xsf, blocks)
        if shared is None:
            return routed.to(torch.bfloat16)
        scale, part = shared_reference(shared)
        return (routed + scale * part).to(torch.bfloat16)

    @staticmethod
    def _routed(logits, xq, xsf, blocks: BlockExperts):
        g = geometry_of(xq.shape[1], logits.shape[1])
        ids, w = renorm_moe_routing_op(logits, topk=g.top_k, output_dtype=torch.bfloat16)
        T = xq.shape[0]
        nb = g.hidden // 128
        act_in = (
            xq.float().reshape(T, nb, 128) * xsf[:, :T].t().reshape(T, nb, 1).float()
        ).reshape(T, g.hidden)
        out = torch.zeros(T, g.hidden, dtype=torch.float32, device=xq.device)
        experts, _ = block_ids(blocks.rank, g)
        by_expert: dict[int, list[int]] = {}
        for j, e in enumerate(experts):
            by_expert.setdefault(e, []).append(j)
        for e in torch.unique(ids).tolist():
            tok, slot = (ids.long() == e).nonzero(as_tuple=True)
            for j in by_expert.get(e, []):
                w1 = dequantize_block_weight(blocks.w1[j], blocks.s1[j])
                y1 = requantize_1x128(act_in[tok] @ w1.t())
                act = requantize_1x128(torch.nn.functional.silu(y1[:, 128:]) * y1[:, :128])
                w2 = dequantize_block_weight(blocks.w2[j], blocks.s2[j].view(-1, 1))
                out.index_add_(0, tok, (act @ w2.t()) * w[tok, slot].float().unsqueeze(1))
        return out

    def is_valid(self, logits, xq, xsf, blocks: BlockExperts, shared: SharedBlocks | None = None):
        rows = logits.shape[0]
        assert logits.dtype == torch.bfloat16 and logits.is_contiguous(), logits.dtype
        assert logits.dim() == 2 and xq.dim() == 2, (tuple(logits.shape), tuple(xq.shape))
        g = geometry_of(xq.shape[1], logits.shape[1])
        H, B = g.hidden, g.blocks
        assert 1 <= rows <= MAX_ROWS, tuple(logits.shape)
        assert xq.dtype == torch.float8_e4m3fn and tuple(xq.shape) == (rows, H)
        assert xq.is_contiguous()
        assert xsf.dtype == torch.float32 and xsf.shape[0] == H // 128 and xsf.shape[1] >= rows
        assert xsf.stride(1) == 1, "xsf is read as [H / 128, stride] with unit column stride"
        assert tuple(blocks.w1.shape) == (B, 256, H) and blocks.w1.is_contiguous()
        assert tuple(blocks.s1.shape) == (B, 2, H // 128) and blocks.s1.is_contiguous()
        assert tuple(blocks.w2.shape) == (B, H, 128) and blocks.w2.is_contiguous()
        assert tuple(blocks.s2.shape) == (B, H // 128) and blocks.s2.is_contiguous()
        assert 0 <= blocks.rank < RANKS, blocks.rank
        if shared is not None:
            assert 3 <= rows <= MAX_ROWS, rows
            assert shared.x.dtype == torch.bfloat16 and tuple(shared.x.shape) == (rows, H)
            assert shared.x.is_contiguous()
            assert shared.gu.dtype == torch.bfloat16 and tuple(shared.gu.shape) == (
                g.shared_items,
                64,
                H,
            )
            assert shared.gl.dtype == torch.bfloat16 and shared.gl.numel() == H
            assert shared.dn.dtype == torch.bfloat16 and tuple(shared.dn.shape) == (
                g.shared_items,
                H,
                SHARED_ITEM_COLS,
            )
            assert (
                shared.gu.is_contiguous()
                and shared.gl.is_contiguous()
                and shared.dn.is_contiguous()
            )


def shared_reference(shared: SharedBlocks) -> tuple[torch.Tensor, torch.Tensor]:
    """`(sigmoid(gate logit) [T, 1], slice [T, H])` in fp32 with the unfused path's bf16 roundings
    (the gate|up GEMM's outputs, `silu_and_mul_rows`' activation); the slice summed over the ranks
    is the shared expert's output before its bf16 rounding."""
    x = shared.x.float()
    items, _, hidden = shared.gu.shape
    gu = shared.gu.float().reshape(items, 8, 2, 4, hidden)
    gate = gu[:, :, 0].reshape(-1, hidden)
    up = gu[:, :, 1].reshape(-1, hidden)
    g = (x @ gate.t()).to(torch.bfloat16).float()
    u = (x @ up.t()).to(torch.bfloat16).float()
    logit = (x @ shared.gl.float().reshape(hidden, 1)).to(torch.bfloat16).float()
    act = (torch.nn.functional.silu(g) * u).to(torch.bfloat16).float()
    dn = shared.dn.float().permute(1, 0, 2).reshape(hidden, -1)
    return torch.sigmoid(logit), act @ dn.t()


moe_tpb_decode = MoeTpbDecode()
