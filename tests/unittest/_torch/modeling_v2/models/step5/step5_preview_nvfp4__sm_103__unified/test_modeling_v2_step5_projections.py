# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Step-5 projection, residual, and token layout reference comparisons."""

from collections.abc import Callable

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell, OpWrapper, true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.models.step5.step5_preview_nvfp4__sm_103__unified.ops import (
    elementwise as ew,
)
from tensorrt_llm._torch.modeling_v2.models.step5.step5_preview_nvfp4__sm_103__unified.ops.linear import (
    step5_bf16_mm,
)

__extra_import_path__ = ["../../.."]
from _validating import certifying  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="Step-5 projections require Blackwell SM10x",
)
_Certify = Callable[[OpWrapper], None]


def _rng(cell: Cell) -> torch.Generator:
    return torch.Generator(device="cuda").manual_seed(cell.seed_base())


def _rand(gen: torch.Generator, *shape: int, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    return torch.randn(shape, device="cuda", generator=gen, dtype=dtype)


def _angles(gen: torch.Generator, width: int) -> tuple[torch.Tensor, torch.Tensor]:
    angle = _rand(gen, 32, width // 2, dtype=torch.float32)
    return torch.cat((angle.cos(), angle.sin()), dim=-1), torch.arange(
        9, device="cuda", dtype=torch.int32
    ) * 3


def test_bf16_projection(certifying: _Certify) -> None:  # noqa: F811
    op = step5_bf16_mm
    certifying(op)
    for cell in op.CELLS:
        spec = cell.spec
        gen = _rng(cell)
        rows, n, k, dtype = spec["rows"], spec["n"], spec["k"], spec["dtype"]
        x, weight = _rand(gen, rows, k), _rand(gen, n, k).t()
        out = torch.empty((rows, n), device="cuda", dtype=dtype) if rows == 257 else None
        actual = op(x, weight, dtype, out=out)
        if out is not None:
            assert actual is out
        with true_fp32_matmul():
            ref = op.reference(x, weight, dtype)
        torch.testing.assert_close(
            actual, ref, atol=0.05 if dtype == torch.float32 else 0.02, rtol=0.01
        )


def test_qkv_norm_rope(certifying: _Certify) -> None:  # noqa: F811
    op = ew.triton_qkv_qk_norm_rope_pad
    certifying(op)
    rows, heads = 9, 16
    n = (heads + 2) * 192 + heads
    for cell in op.CELLS:
        gen = _rng(cell)
        width, paged = cell.spec["width"], cell.spec["paged"]
        proj = _rand(gen, rows, n if paged else n + 1540)[:, :n]
        weights = [_rand(gen, 192, dtype=torch.float32) * 0.1 for _ in range(2)]
        args = (proj, *weights, *_angles(gen, width))
        scratch = proj.new_full((rows, (heads + 2) * 256), 7)
        expected = scratch.clone()
        pool = proj.new_full((4, 2, 1, 16, 256 if width == 192 else 192), -7)
        wanted = pool.clone()
        pages = torch.tensor([3, 3, 3, 2, 2, 2, 0, 0, -1], device="cuda", dtype=torch.int32)
        direct = op(
            *args,
            scratch,
            heads,
            1,
            write_pad_zero=True,
            paged_kv=(pool[:, 0], pool[:, 1], pages) if paged else None,
        )
        assert direct == op.reference(
            *args,
            expected,
            heads,
            1,
            write_pad_zero=True,
            paged_kv=(wanted[:, 0], wanted[:, 1], pages) if paged else None,
        )
        cols = heads * 256 if paged else (heads + 2) * 256
        torch.testing.assert_close(scratch[:, :cols], expected[:, :cols], atol=0.02, rtol=0.01)
        torch.testing.assert_close(pool, wanted, atol=0.02, rtol=0.01)
        assert torch.equal(pool[:, 1], wanted[:, 1])


def test_gate_slice(certifying: _Certify) -> None:  # noqa: F811
    op = ew.triton_gate_slice_out
    certifying(op)
    for cell in op.CELLS:
        gen, rows = _rng(cell), cell.spec["rows"]
        args = (_rand(gen, rows, 16 * 256), _rand(gen, rows, 48)[:, -16:], 16)
        torch.testing.assert_close(op(*args), op.reference(*args), atol=0.02, rtol=0.01)


def test_index_qk_norm_rope(certifying: _Certify) -> None:  # noqa: F811
    op = ew.triton_index_qk_norm_rope_weights
    certifying(op)
    for cell in op.CELLS:
        gen = _rng(cell)
        args = (
            _rand(gen, 9, 1556)[:, 16:],
            _rand(gen, 256) * 0.1,
            _rand(gen, 256),
            _rand(gen, 256) * 0.1,
            *_angles(gen, cell.spec["width"]),
            4,
        )
        actual = op(*args, round_norm_bf16=cell.spec["rounded"])
        ref = op.reference(*args, round_norm_bf16=cell.spec["rounded"])
        torch.testing.assert_close(actual[:2], ref[:2], atol=0.02, rtol=0.01)
        torch.testing.assert_close(actual[2:], ref[2:], atol=0, rtol=0)


def test_residual_rms_norm(certifying: _Certify) -> None:  # noqa: F811
    op = ew.triton_add_zero_centred_rmsnorm
    certifying(op)
    for cell in op.CELLS:
        gen = _rng(cell)
        delta = _rand(gen, 9, 4096)
        shared = _rand(gen, 9, 4096) if cell.spec["shared"] else None
        weight = _rand(gen, 4096, dtype=torch.float32) * 0.1
        residual = _rand(gen, 9, 4096, dtype=torch.float32)
        expected = residual.clone()
        y = op(delta, residual, weight, shared=shared)
        ref = op.reference(delta, expected, weight, shared=shared)
        torch.testing.assert_close(residual, expected, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(y, ref, atol=0.02, rtol=0.01)


def _dep(cell: Cell) -> tuple[torch.Tensor, ...]:
    gen, rows = _rng(cell), cell.spec["rows"]
    return (
        torch.randint(256, (rows, 2048), device="cuda", generator=gen, dtype=torch.uint8),
        torch.randint(256, (rows * 256,), device="cuda", generator=gen, dtype=torch.uint8),
        torch.randint(352, (rows, 8), device="cuda", generator=gen, dtype=torch.int32),
        _rand(gen, rows, 8, dtype=torch.float32),
    )


def test_pack_dep(certifying: _Certify) -> None:  # noqa: F811
    op = ew.triton_pack_dep_fp4_tokens
    certifying(op)
    for cell in op.CELLS:
        args = _dep(cell)
        assert torch.equal(op(*args), op.reference(*args))


def test_unpack_dep(certifying: _Certify) -> None:  # noqa: F811
    op = ew.triton_unpack_dep_fp4_tokens
    certifying(op)
    for cell in op.CELLS:
        packed = ew.triton_pack_dep_fp4_tokens(*_dep(cell))
        torch.testing.assert_close(op(packed), op.reference(packed), atol=0, rtol=0)
