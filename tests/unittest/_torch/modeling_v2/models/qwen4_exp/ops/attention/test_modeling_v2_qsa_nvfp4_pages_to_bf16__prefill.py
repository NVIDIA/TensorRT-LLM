# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the `qsa_nvfp4_pages_to_bf16__prefill` listed-page NVFP4 widening op."""

import math
import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention import (
    qsa_paged_sparse_gqa_nvfp4 as _gqa,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention.qsa_nvfp4_pages_to_bf16__prefill import (  # noqa: E501
    qsa_nvfp4_pages_to_bf16 as op,
)

__extra_import_path__ = ["../../../.."]
from _cells import certified_cells  # noqa: E402 — needs the path declared above
from _validating import certifying  # noqa: E402,F401

assert torch.cuda.is_available(), "qsa_nvfp4_pages_to_bf16__prefill requires a CUDA device"

DEV = "cuda"
SCRATCH_FILL = 0x7FC1  # a bf16 NaN
TABLE_FILL = -7


def _build(spec, seed):
    gen = torch.Generator(device=DEV).manual_seed(seed)
    tpb, kv, d = spec["tokens_per_block"], spec["kv_heads"], spec["head_dim"]
    counts = [math.ceil(n / tpb) for n in spec["kv_lens"]]
    gen_rows = spec.get("gen_rows", 0)
    needed = sum(counts) + 7 + gen_rows
    pool_pages = needed + 5
    role_pages, layer = spec["slot_pages"], spec["layer"]
    data = torch.randint(
        0, 256, (pool_pages, role_pages, kv, tpb, d // 2), generator=gen, device=DEV
    ).to(torch.uint8)
    scales = torch.randint(
        0x08, 0x31, (pool_pages, role_pages, kv, tpb, d // 16), generator=gen, device=DEV
    ).to(torch.uint8)
    width, slots_total = spec["width"], spec["slots"]
    table = torch.full((slots_total, width), -1, dtype=torch.int32, device=DEV)
    order = torch.randperm(slots_total, generator=torch.Generator().manual_seed(seed))
    slots, others = order[: len(counts)], order[len(counts) :]
    page_ids = torch.randperm(pool_pages, generator=gen, device=DEV).to(torch.int32)
    cursor = 0
    for slot, count in zip(slots.tolist(), counts):
        table[slot, :count] = page_ids[cursor : cursor + count]
        cursor += count
    for slot in others[:gen_rows].tolist():
        table[slot, 0] = page_ids[cursor]
        cursor += 1
    if spec["holes"]:
        first = slots[0].item()
        table[first, 1] = -1
        table[first, 2] = pool_pages + 3
    if spec.get("all_rows", False):
        listed_map = dict(zip(slots.tolist(), counts))
        slots = torch.arange(slots_total)
        counts = [listed_map.get(s, 0) for s in range(slots_total)]
    counts_t = torch.tensor(counts, dtype=torch.int64, device=DEV)
    listed = int(counts_t.sum())
    out_shape = (listed, kv, tpb, d)
    return dict(
        k_cache=data[:, 2 * layer],
        v_cache=data[:, 2 * layer + 1],
        k_scale_cache=scales[:, 2 * layer],
        v_scale_cache=scales[:, 2 * layer + 1],
        kv_scale_quant_orig=torch.tensor(
            [1.0, spec["global_k"], spec["global_v"]], dtype=torch.float32, device=DEV
        ),
        block_table=table,
        slots=slots.to(DEV, torch.int32),
        counts=counts_t,
        offsets=torch.cumsum(counts_t, 0) - counts_t,
        table=torch.full_like(table, TABLE_FILL),
        k_out=torch.full(out_shape, SCRATCH_FILL, dtype=torch.int16, device=DEV).view(
            torch.bfloat16
        ),
        v_out=torch.full(out_shape, SCRATCH_FILL, dtype=torch.int16, device=DEV).view(
            torch.bfloat16
        ),
    )


def _bitwise(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.dtype == torch.bfloat16:
        a, b = a.view(torch.int16), b.view(torch.int16)
    return a.shape == b.shape and torch.equal(a, b)


TARGET_CELLS: dict[str, tuple[Cell, ...]] = {
    "qwen4_exp/qwen4_35b_a3b_fp8__sm_103__default": (
        Cell(
            why="Qwen4 FP8 tp1 NVFP4-KV context: 160-row table with 8192 and 30000 token requests",
            spec=dict(
                kv_heads=2,
                head_dim=256,
                tokens_per_block=32,
                width=8196,
                slots=160,
                slot_pages=2,
                layer=0,
                holes=False,
                global_k=1.0,
                global_v=1.0,
                all_rows=True,
                gen_rows=16,
                kv_lens=(30000, 8192),
            ),
        ),
    ),
}

CELLS = certified_cells(op, TARGET_CELLS)


@pytest.mark.parametrize("cell", CELLS, ids=[c.why[:44] for c in CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811 -- fixture by name
    certifying(op)
    args = _build(cell.spec, zlib.crc32(cell.why.encode()))
    ref = op.reference(**{k: v.clone() if torch.is_tensor(v) else v for k, v in args.items()})
    out = op(**args)
    for name, got, want in zip(("k_out", "v_out", "table"), out, ref):
        assert _bitwise(got, want), f"{name} differs from the reference"
    assert not bool(out[0].isnan().any()) and not bool(out[1].isnan().any())
    listed_rows = torch.zeros_like(args["block_table"], dtype=torch.bool)
    for slot, count in zip(args["slots"].tolist(), args["counts"].tolist()):
        listed_rows[slot, :count] = True
    assert bool((out[2][~listed_rows] == TABLE_FILL).all())


def test_every_code_and_scale_bitwise() -> None:
    """Every `(e2m1 code, e4m3 scale code)` pair widens to the exact single-rounded bf16 product."""
    tpb, kv, d = 32, 2, 256
    codes = torch.arange(16, dtype=torch.uint8, device=DEV)
    scale_codes = [c for c in range(256) if c & 0x7F != 0x7F]
    byte_values = (codes[:, None] | (codes[None, :] << 4)).reshape(-1)
    magnitudes = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
    lut = torch.tensor([*magnitudes, *(-x for x in magnitudes)], dtype=torch.float64, device=DEV)
    for g_k, g_v in ((1.0, 1.0), (0.37, 2.5)):
        pages = len(scale_codes)
        data = byte_values.repeat(kv * tpb * (d // 2) // 256).reshape(1, kv, tpb, d // 2)
        data = data.expand(pages, -1, -1, -1).contiguous()
        sf = torch.tensor(scale_codes, dtype=torch.uint8, device=DEV)
        sf = sf[:, None, None, None].expand(pages, kv, tpb, d // 16).contiguous()
        table = torch.arange(pages, dtype=torch.int32, device=DEV)[None, :]
        globals_ = torch.tensor([1.0, g_k, g_v], dtype=torch.float32, device=DEV)
        k_out = torch.empty((pages, kv, tpb, d), dtype=torch.bfloat16, device=DEV)
        v_out = torch.empty_like(k_out)
        one = torch.ones(1, dtype=torch.int64, device=DEV)
        k_out, v_out, _ = op(
            data,
            data,
            sf,
            sf,
            globals_,
            table,
            torch.zeros(1, dtype=torch.int32, device=DEV),
            one * pages,
            one * 0,
            torch.full_like(table, -1),
            k_out,
            v_out,
        )
        scale = torch.tensor(scale_codes, dtype=torch.uint8, device=DEV).view(torch.float8_e4m3fn)
        lo, hi = lut[(data & 15).long()], lut[(data >> 4).long()]
        values = torch.stack([lo, hi], dim=-1).reshape(pages, kv, tpb, d)
        for got, g in ((k_out, g_k), (v_out, g_v)):
            sg = (scale.float() * torch.tensor(g, dtype=torch.float32, device=DEV)).double()
            want = (values * sg[:, None, None, None]).float().to(torch.bfloat16)
            assert torch.equal(got.view(torch.int16), want.view(torch.int16))


def test_scratch_matches_sparse_gqa_nvfp4_dequantize() -> None:
    spec = op.CELLS[4].spec
    args = _build({**spec, "global_k": 0.37, "global_v": 2.5}, 11)
    k_out, v_out, _ = op(**args)
    tpb = spec["tokens_per_block"]
    for slot, count, base in zip(
        args["slots"].tolist(), args["counts"].tolist(), args["offsets"].tolist()
    ):
        pages = args["block_table"][slot, :count].long()
        tokens = torch.arange(tpb, device=DEV)[None, :].expand(count, -1)
        for got, data, scales, index, grouped in (
            (k_out, args["k_cache"], args["k_scale_cache"], 1, False),
            (v_out, args["v_cache"], args["v_scale_cache"], 2, True),
        ):
            want = _gqa._dequantize_tokens(
                data,
                scales,
                pages[:, None].expand(-1, tpb),
                tokens,
                args["kv_scale_quant_orig"][index],
                grouped,
            )
            want = want.transpose(1, 2).to(torch.bfloat16)
            assert _bitwise(got[base : base + count], want)
