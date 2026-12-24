# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU regression checks for OCP MX UE8M0 reciprocals in Kimi K3 ULL kernels."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import struct
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_only

_REPO = Path(__file__).resolve().parents[7]
_FAMILY = _REPO / "tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl"
_PRIMITIVES = _FAMILY / "kernels/k3r_common/ull/primitives.py"
_EXPERTS_RUBIN = _FAMILY / "kernels/k3r_moe/ull/experts_rubin.py"
_SOURCE_JSON = _FAMILY / "kernels/SOURCE.json"


class _Uint32(int):
    """32-bit unsigned integer shim that matches CuTe DSL Uint32 arithmetic."""

    def __new__(cls, value):
        return super().__new__(cls, int(value) & 0xFFFFFFFF)

    def __lshift__(self, shift):
        return _Uint32(int(self) << int(shift))


class _Int32(int):
    """32-bit signed integer shim that matches CuTe DSL Int32 arithmetic."""

    def __new__(cls, value):
        masked = int(value) & 0xFFFFFFFF
        if masked >= 0x80000000:
            masked -= 0x100000000
        return super().__new__(cls, masked)


def _float32(value) -> float:
    return struct.unpack("<f", struct.pack("<f", float(value)))[0]


def _bits_float(bits) -> float:
    return struct.unpack("<f", struct.pack("<I", int(_Uint32(bits))))[0]


def _float_to_u32(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", value))[0]


def _select_u32(cond, a, b) -> _Uint32:
    return _Uint32(a) if int(_Uint32(cond)) != 0 else _Uint32(b)


def _load_jit_function(path: Path, name: str):
    """Compile and return a single ``@cute.jit`` function with pure-Python scalar shims."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    target = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name
    )
    fn_node = ast.FunctionDef(
        name=target.name,
        args=target.args,
        body=target.body,
        decorator_list=[],
        returns=target.returns,
        type_comment=target.type_comment,
    )
    module = ast.fix_missing_locations(ast.Module(body=[fn_node], type_ignores=[]))
    namespace = {
        "Int32": _Int32,
        "Uint32": _Uint32,
        "Float32": _float32,
        "bits_float": _bits_float,
        "select_u32": _select_u32,
    }
    exec(compile(module, str(path), "exec"), namespace)
    return namespace[name]


@pytest.mark.parametrize(
    ("path", "func_name"),
    [
        (_PRIMITIVES, "mx_rescale"),
        (_EXPERTS_RUBIN, "mx_rescale_select"),
    ],
)
def test_mx_rescale_preserves_subnormal_and_handles_nan_code(path: Path, func_name: str):
    """Verify every UE8M0 code in 0..255, including scale 254 (2^-127) and scale 255 (NaN)."""
    fn = _load_jit_function(path, func_name)

    for scale in range(254):
        got = fn(_Int32(scale))
        expected_bits = (254 - scale) << 23
        assert _float_to_u32(got) == expected_bits
        assert got == math.ldexp(1.0, 127 - scale)

    got_254 = fn(_Int32(254))
    assert _float_to_u32(got_254) == 0x00400000
    assert got_254 == math.ldexp(1.0, -127)
    assert math.isclose(3.0e38 * got_254, 3.0e38 / (2.0**127), rel_tol=1e-6)
    assert math.isinf(float("inf") * got_254)

    got_255 = fn(_Int32(255))
    assert _float_to_u32(got_255) == 0x00000000
    assert got_255 == 0.0


def test_mx_rescale_and_select_match_for_all_ue8m0_codes():
    """Verify that the branchless select helper matches ``mx_rescale`` bit-for-bit."""
    mx_rescale = _load_jit_function(_PRIMITIVES, "mx_rescale")
    mx_rescale_select = _load_jit_function(_EXPERTS_RUBIN, "mx_rescale_select")
    for scale in range(256):
        assert _float_to_u32(mx_rescale(_Int32(scale))) == _float_to_u32(
            mx_rescale_select(_Int32(scale))
        )


def test_source_manifest_digests_match_modified_ull_kernels():
    """Verify that ``kernels/SOURCE.json`` records the current digests of both ULL files."""
    files = json.loads(_SOURCE_JSON.read_text(encoding="utf-8"))["files"]
    for rel in (
        "kernels/k3r_common/ull/primitives.py",
        "kernels/k3r_moe/ull/experts_rubin.py",
    ):
        digest = hashlib.sha256((_FAMILY / rel).read_bytes()).hexdigest()
        assert files[rel]["sha256"] == digest
