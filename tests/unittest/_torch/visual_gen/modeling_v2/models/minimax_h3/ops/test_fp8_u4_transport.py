# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU contract tests for MiniMax-H3 static-FP8 four-GPU Ulysses transport ops."""

from __future__ import annotations

import ast
import math
import unittest
from pathlib import Path
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.cpu_only

REPO = Path(__file__).resolve().parents[8]
OPS_DIR = REPO / "tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/ops"


class FP8QDQLinearMethod:
    def get_static_input_scale(self, module):
        if module.input_scale is not None and not module.force_dynamic_quantization:
            return module.input_scale
        return None


class _FakeUnquantMethod:
    pass


class _FakeScale:
    def __init__(
        self,
        value: float,
        *,
        dtype="fp32",
        numel: int = 1,
        is_cuda: bool = True,
        ptr: int = 1024,
        version: int = 0,
    ):
        self.value = value
        self.dtype = dtype
        self._numel = numel
        self.is_cuda = is_cuda
        self._ptr = ptr
        self._version = version

    def numel(self) -> int:
        return self._numel

    def data_ptr(self) -> int:
        return self._ptr

    def __gt__(self, other):
        return SimpleNamespace(all=lambda: self.value > other)


class _FakeTensor:
    def __init__(self, shape, *, dtype="bf16", is_cuda=True, stride_last=1):
        self.shape = tuple(shape)
        self.ndim = len(self.shape)
        self.dtype = dtype
        self.is_cuda = is_cuda
        self._stride_last = stride_last

    def stride(self, dim):
        assert dim == -1
        return self._stride_last

    def view(self, *shape):
        return _FakeTensor(shape, dtype=self.dtype, is_cuda=self.is_cuda)

    def flatten(self, start_dim):
        head = self.shape[:start_dim]
        tail = 1
        for d in self.shape[start_dim:]:
            tail *= d
        return _FakeTensor((*head, tail), dtype=self.dtype, is_cuda=self.is_cuda)


def _load_output_exchange_namespace():
    path = OPS_DIR / "fp8_u4_output_exchange.py"
    tree = ast.parse(path.read_text())
    keep_names = {
        "_ULYSSES_SIZE",
        "_LOCAL_HEADS",
        "_HEAD_DIM",
        "_LOCAL_WIDTH",
        "_FULL_WIDTH",
        "_CHUNK_COLS",
        "_NUM_CHUNKS",
        "static_fp8_output_scale",
        "unpack_u4_output",
        "exchange_fp8_output",
        "exchange_prequantized_fp8_output",
        "exchange_bf16_output",
    }
    body = [
        node
        for node in tree.body
        if (isinstance(node, ast.FunctionDef) and node.name in keep_names)
        or (
            isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id in keep_names for t in node.targets)
        )
    ]
    ns = {
        "torch": SimpleNamespace(
            Tensor=object,
            bfloat16="bf16",
            float32="fp32",
            float8_e4m3fn="fp8",
            uint8="u8",
        ),
    }
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"), ns)
    return ns


def _make_linear(
    *,
    quant_method=None,
    use_v2_linear: bool = False,
    has_fp8_qdq: bool = True,
    dtype="bf16",
    all_reduce=None,
    weight_shape=(5376, 7168),
    scale=None,
    force_dynamic=False,
):
    if scale is None:
        scale = _FakeScale(0.25)
    if use_v2_linear:
        return SimpleNamespace(
            has_fp8_qdq=has_fp8_qdq,
            dtype=dtype,
            all_reduce=all_reduce,
            weight=_FakeTensor(weight_shape, dtype="fp8"),
            input_scale=scale,
            force_dynamic_quantization=force_dynamic,
        )
    if quant_method is None:
        quant_method = FP8QDQLinearMethod()
    return SimpleNamespace(
        quant_method=quant_method,
        dtype=dtype,
        all_reduce=all_reduce,
        weight=_FakeTensor(weight_shape, dtype="fp8"),
        input_scale=scale,
        force_dynamic_quantization=force_dynamic,
    )


class TestFp8U4OutputExchangeContracts(unittest.TestCase):
    def setUp(self):
        self.out_ns = _load_output_exchange_namespace()

    def test_static_fp8_output_scale_accepts_valid_static_linear(self):
        linear = _make_linear()
        self.assertIs(self.out_ns["static_fp8_output_scale"](linear), linear.input_scale)
        v2_linear = _make_linear(use_v2_linear=True)
        self.assertIs(self.out_ns["static_fp8_output_scale"](v2_linear), v2_linear.input_scale)

    def test_static_fp8_output_scale_rejects_unqualified_linears(self):
        cases = {
            "unquantized_method": _make_linear(quant_method=_FakeUnquantMethod()),
            "subclass_method": _make_linear(quant_method=type("SubFP8", (FP8QDQLinearMethod,), {})()),
            "v2_unquantized": _make_linear(use_v2_linear=True, has_fp8_qdq=False),
            "v2_force_dynamic": _make_linear(use_v2_linear=True, force_dynamic=True),
            "wrong_dtype_none": _make_linear(dtype=None),
            "wrong_dtype_fp16": _make_linear(dtype="fp16"),
            "tp_all_reduce": _make_linear(all_reduce=object()),
            "wrong_in_features": _make_linear(weight_shape=(5376, 4096)),
            "force_dynamic": _make_linear(force_dynamic=True),
            "non_fp32_scale": _make_linear(scale=_FakeScale(0.25, dtype="bf16")),
            "non_scalar_scale": _make_linear(scale=_FakeScale(0.25, numel=2)),
            "cpu_scale": _make_linear(scale=_FakeScale(0.25, is_cuda=False)),
        }
        for name, linear in cases.items():
            with self.subTest(case=name):
                self.assertIsNone(self.out_ns["static_fp8_output_scale"](linear))

    def test_unpack_and_exchange_reject_bad_shapes(self):
        with self.assertRaises(ValueError):
            self.out_ns["unpack_u4_output"](_FakeTensor((2, 4, 1792), dtype="u8"))
        with self.assertRaises(ValueError):
            self.out_ns["unpack_u4_output"](_FakeTensor((4, 4, 1024), dtype="u8"))
        with self.assertRaises(ValueError):
            self.out_ns["exchange_fp8_output"](
                _FakeTensor((1, 13, 14, 128), dtype="bf16"),
                _FakeScale(1.0),
                None,
            )
        with self.assertRaises(ValueError):
            self.out_ns["exchange_prequantized_fp8_output"](
                _FakeTensor((1, 16, 14, 128), dtype="bf16"),
                None,
            )
        with self.assertRaises(ValueError):
            self.out_ns["exchange_bf16_output"](
                _FakeTensor((1, 16, 14, 128), dtype="fp8"),
                None,
            )

    def test_scratch_caches_are_bounded_o1_per_device_and_stream(self):
        qkv_path = OPS_DIR / "fp8_u4_qkv_exchange.py"
        tree = ast.parse(qkv_path.read_text())
        keep = {
            "_LOG2E",
            "_QK_STATIC_DESCALE_128",
            "_U4_SCRATCH",
            "_QKSTATIC_SCRATCH",
            "_stream_key",
            "_get_u4_scratch",
            "_get_qkstatic_scratch",
        }
        body = [
            node
            for node in tree.body
            if (isinstance(node, ast.FunctionDef) and node.name in keep)
            or (
                isinstance(node, (ast.Assign, ast.AnnAssign))
                and (
                    (
                        isinstance(node, ast.AnnAssign)
                        and isinstance(node.target, ast.Name)
                        and node.target.id in keep
                    )
                    or (
                        isinstance(node, ast.Assign)
                        and any(isinstance(t, ast.Name) and t.id in keep for t in node.targets)
                    )
                )
            )
        ]
        stream_holder = {"id": 101}
        ns = {
            "math": math,
            "torch": SimpleNamespace(
                device=object,
                Tensor=object,
                bfloat16="BF16",
                float8_e4m3fn="FP8",
                int32="I32",
                float32="F32",
                uint8="U8",
                empty=lambda shape, dtype=None, device=None: (shape, dtype),
                tensor=lambda vals, dtype=None, device=None: (tuple(vals), dtype),
                cuda=SimpleNamespace(
                    current_stream=lambda dev: SimpleNamespace(cuda_stream=stream_holder["id"])
                ),
            ),
            "triton": SimpleNamespace(cdiv=lambda a, b: (a + b - 1) // b),
        }
        exec(compile(ast.Module(body=body, type_ignores=[]), str(qkv_path), "exec"), ns)

        class _FakeDev:
            type = "cuda"

        dev = _FakeDev()
        s1 = ns["_get_u4_scratch"](100, 1, dev)
        s2 = ns["_get_u4_scratch"](200, 1, dev)
        self.assertEqual(len(ns["_U4_SCRATCH"]), 1)
        self.assertIsNot(s1, s2)
        q1 = ns["_get_qkstatic_scratch"](100, dev)
        q2 = ns["_get_qkstatic_scratch"](200, dev)
        self.assertEqual(len(ns["_QKSTATIC_SCRATCH"]), 1)
        self.assertIsNot(q1, q2)
        stream_holder["id"] = 202
        q3 = ns["_get_qkstatic_scratch"](200, dev)
        self.assertEqual(len(ns["_QKSTATIC_SCRATCH"]), 2)
        self.assertIsNot(q2, q3)


if __name__ == "__main__":
    unittest.main()
