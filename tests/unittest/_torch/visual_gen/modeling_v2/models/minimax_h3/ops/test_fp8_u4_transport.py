# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU contract tests for MiniMax-H3 static-FP8 four-GPU Ulysses transport ops."""

from __future__ import annotations

import ast
import math
import unittest
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

REPO = Path(__file__).resolve().parents[8]
OPS_DIR = REPO / "tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/ops"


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
    has_fp8_qdq: bool = True,
    has_static_input_scale: bool = True,
    dtype="bf16",
    all_reduce=None,
    weight_shape=(5376, 7168),
    scale=None,
    force_dynamic=False,
):
    if scale is None:
        scale = _FakeScale(0.25)
    return SimpleNamespace(
        has_fp8_qdq=has_fp8_qdq,
        has_static_input_scale=has_static_input_scale,
        dtype=dtype,
        all_reduce=all_reduce,
        weight=_FakeTensor(weight_shape, dtype="fp8"),
        input_scale=scale,
        force_dynamic_quantization=force_dynamic,
    )


@pytest.mark.cpu_only
class TestFp8U4OutputExchangeContracts(unittest.TestCase):
    def setUp(self):
        self.out_ns = _load_output_exchange_namespace()

    def test_static_fp8_output_scale_accepts_valid_static_linear(self):
        linear = _make_linear()
        self.assertIs(self.out_ns["static_fp8_output_scale"](linear), linear.input_scale)

    def test_static_fp8_output_scale_rejects_unqualified_linears(self):
        cases = {
            "unquantized": _make_linear(has_fp8_qdq=False),
            "dynamic_fp8_without_static_scale": _make_linear(has_static_input_scale=False),
            "force_dynamic": _make_linear(force_dynamic=True),
            "wrong_dtype_none": _make_linear(dtype=None),
            "wrong_dtype_fp16": _make_linear(dtype="fp16"),
            "tp_all_reduce": _make_linear(all_reduce=object()),
            "wrong_in_features": _make_linear(weight_shape=(5376, 4096)),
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
            "_stream_key",
            "U4QkvWorkspace",
        }
        body = [
            node
            for node in tree.body
            if (isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in keep)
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
        workspace = ns["U4QkvWorkspace"]()
        other = ns["U4QkvWorkspace"]()
        s1 = workspace.dynamic(100, 1, dev)
        s2 = workspace.dynamic(200, 1, dev)
        self.assertEqual(len(workspace._dynamic), 1)
        self.assertIsNot(s1, s2)
        q1 = workspace.static(100, dev)
        q2 = workspace.static(200, dev)
        self.assertEqual(len(workspace._static), 1)
        self.assertIsNot(q1, q2)
        stream_holder["id"] = 202
        q3 = workspace.static(200, dev)
        self.assertEqual(len(workspace._static), 2)
        self.assertIsNot(q2, q3)
        self.assertIsNot(other.static(200, dev), q3)
        workspace.cleanup()
        self.assertEqual(workspace._dynamic, {})
        self.assertEqual(workspace._static, {})
        with self.assertRaisesRegex(RuntimeError, "released"):
            workspace.static(200, dev)
        self.assertEqual(len(other._static), 1)
        other.cleanup()

    def test_v2_linear_sets_has_static_input_scale_only_when_checkpoint_provides_one(self):
        proj_path = (
            REPO
            / "tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/components/projection_weights.py"
        )
        src = proj_path.read_text()
        self.assertIn("module.has_static_input_scale = bool(inputs)", src)
        # Dynamic FP8 Linear without calibrated input_scale keeps has_static_input_scale=False:
        dyn_linear = _make_linear(has_static_input_scale=False)
        self.assertIsNone(self.out_ns["static_fp8_output_scale"](dyn_linear))
        # Pre-quantized FP8 Linear with calibrated input_scale sets has_static_input_scale=True:
        static_linear = _make_linear(has_static_input_scale=True)
        self.assertIs(
            self.out_ns["static_fp8_output_scale"](static_linear), static_linear.input_scale
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_quantize_static_fp8_and_unpack_u4_output_match_reference() -> None:
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.ops.fp8_u4_output_exchange import (
        quantize_static_fp8,
        unpack_u4_output,
    )

    torch.manual_seed(19)
    x = torch.randn((5, 1792), device="cuda", dtype=torch.bfloat16)
    scale = torch.tensor([0.125], device="cuda", dtype=torch.float32)
    actual = quantize_static_fp8(x, scale)
    expected = (x.float() * scale.reciprocal()).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))

    recv_bf16 = torch.arange(4 * 5 * 1792, device="cuda", dtype=torch.bfloat16).reshape(4, 5, 1792)
    unpacked_bf16 = unpack_u4_output(recv_bf16)
    expected_bf16 = recv_bf16.permute(1, 0, 2).contiguous().view(1, 5, 7168)
    assert torch.equal(unpacked_bf16, expected_bf16)


def _check_u4_transport_worker(rank: int, init_method: str) -> None:
    torch.cuda.set_device(rank)
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.ops.fp8_qkv import fp8_qkv
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.ops.fp8_u4_output_exchange import (
        exchange_bf16_output,
        exchange_prequantized_fp8_output,
        ulysses_fp8_output_exchange,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.ops.fp8_u4_qkv_exchange import (
        _QK_STATIC_DESCALE_128,
        U4QkvWorkspace,
        pack_qkstatic_u4,
        qk_norm_rope_pack_qkv,
        ulysses_fp8_qkv_pack,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.ops.rope import (
        apply_minimax_h3_qk_norm_rope_bf16,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.ops.ulysses_packed_fp8 import (
        ulysses_packed_fp8_all_to_all,
    )

    dist.init_process_group(
        "nccl", rank=rank, world_size=4, init_method=init_method, timeout=timedelta(seconds=90)
    )
    workspace = U4QkvWorkspace()
    try:
        rows, valid_rows = 5, 3
        per_rank_qkv = []
        for source in range(4):
            gen = torch.Generator(device="cuda").manual_seed(100 + source)
            q = torch.randn(
                (1, rows, 56, 128), device=rank, dtype=torch.bfloat16, generator=gen
            ) * (source + 1)
            k = torch.randn(
                (1, rows, 56, 128), device=rank, dtype=torch.bfloat16, generator=gen
            ) * (source + 1)
            v = torch.randn(
                (1, rows, 56, 128), device=rank, dtype=torch.bfloat16, generator=gen
            ) * (source + 1)
            # Padded rows carry large values that must not set the global amax.
            q[:, valid_rows:] = 1000.0
            k[:, valid_rows:] = 1000.0
            v[:, valid_rows:] = 1000.0
            per_rank_qkv.append((q, k, v))

        q, k, v = per_rank_qkv[rank]
        send, descales = ulysses_fp8_qkv_pack(q, k, v, valid_rows, dist.group.WORLD)
        ref_send, ref_descales = ulysses_fp8_qkv_pack.reference(per_rank_qkv, valid_rows, rank)
        assert send.shape == (4, rows, 3, 14, 128) and send.dtype == torch.float8_e4m3fn
        assert torch.equal(descales, ref_descales)
        assert torch.equal(
            send[:, :valid_rows].view(torch.uint8), ref_send[:, :valid_rows].view(torch.uint8)
        )
        # Packed QKV send buffer feeds directly into ulysses_packed_fp8_all_to_all:
        exchanged_qkv = ulysses_packed_fp8_all_to_all(send, dist.group.WORLD)
        all_sends = [torch.empty_like(send) for _ in range(4)]
        dist.all_gather(all_sends, send)
        expected_qkv = ulysses_packed_fp8_all_to_all.reference(all_sends, rank)
        for out_t, ref_t in zip(exchanged_qkv, expected_qkv):
            assert torch.equal(out_t.view(torch.uint8), ref_t.view(torch.uint8))

        # Uneven valid_rows across ranks (including valid_rows=0 on rank 3):
        uneven_valid = [3, 2, 1, 0]
        send_u, descales_u = ulysses_fp8_qkv_pack(q, k, v, uneven_valid[rank], dist.group.WORLD)
        ref_send_u, ref_descales_u = ulysses_fp8_qkv_pack.reference(
            per_rank_qkv, uneven_valid, rank
        )
        assert torch.equal(descales_u, ref_descales_u)
        assert torch.equal(
            send_u[:, : uneven_valid[rank]].view(torch.uint8),
            ref_send_u[:, : uneven_valid[rank]].view(torch.uint8),
        )

        # All-zero valid_rows produces the scale floor:
        _, descales_zero = ulysses_fp8_qkv_pack(q, k, v, 0, dist.group.WORLD)
        _, ref_descales_zero = ulysses_fp8_qkv_pack.reference(per_rank_qkv, 0, rank)
        assert torch.equal(descales_zero, ref_descales_zero)

        # Fused QK-norm + RoPE + pack matches unfused reference + pack_qkv:
        gen = torch.Generator(device="cuda").manual_seed(200)
        wq = (1.0 + 0.1 * torch.randn(128, device=rank, generator=gen)).bfloat16()
        wk = (1.0 + 0.1 * torch.randn(128, device=rank, generator=gen)).bfloat16()
        theta = torch.randn((rows, 48), device=rank, generator=gen).repeat(1, 2)
        cos, sin = theta.cos().bfloat16(), theta.sin().bfloat16()
        per_rank_raw = []
        per_rank_normed = []
        for source in range(4):
            sgen = torch.Generator(device="cuda").manual_seed(300 + source)
            raw = torch.randn(
                (1, rows, 3 * 56 * 128), device=rank, dtype=torch.bfloat16, generator=sgen
            ) * (source + 1)
            raw[:, valid_rows:] = 500.0
            per_rank_raw.append(raw)
            qn, kn = apply_minimax_h3_qk_norm_rope_bf16.reference(
                raw, wq, wk, cos, sin, 1e-6, 56, 128
            )
            vn = raw[..., 2 * 56 * 128 :]
            per_rank_normed.append(
                (qn.view(1, rows, 56, 128), kn.view(1, rows, 56, 128), vn.view(1, rows, 56, 128))
            )
        fused_send, fused_descales = qk_norm_rope_pack_qkv(
            per_rank_raw[rank],
            wq,
            wk,
            cos,
            sin,
            1e-6,
            valid_rows,
            dist.group.WORLD,
            workspace=workspace,
        )
        expected_send, expected_descales = ulysses_fp8_qkv_pack.reference(
            per_rank_normed, valid_rows, rank
        )
        torch.testing.assert_close(fused_descales, expected_descales, rtol=1e-2, atol=1e-4)
        assert fused_send.shape == expected_send.shape == (4, rows, 3, 14, 128)
        for plane in range(3):
            actual_plane = fused_send[:, :valid_rows, plane].float() * fused_descales[plane]
            ref_plane = expected_send[:, :valid_rows, plane].float() * expected_descales[plane]
            torch.testing.assert_close(actual_plane, ref_plane, rtol=0.05, atol=0.05)

        # Static Q/K + dynamic V pack (pack_qkstatic_u4) matches reference on the same static grid:
        static_send, static_descales = pack_qkstatic_u4(
            per_rank_raw[rank],
            wq,
            wk,
            cos,
            sin,
            1e-6,
            valid_rows,
            dist.group.WORLD,
            workspace=workspace,
        )
        assert (
            static_send.shape == (4, rows, 3, 14, 128) and static_send.dtype == torch.float8_e4m3fn
        )
        expected_static = torch.tensor(
            [_QK_STATIC_DESCALE_128, _QK_STATIC_DESCALE_128], device=rank
        )
        torch.testing.assert_close(static_descales[:2], expected_static)
        torch.testing.assert_close(static_descales[2], expected_descales[2], rtol=1e-2, atol=1e-4)
        ref_static_send, _ = fp8_qkv.reference(
            per_rank_raw[rank],
            wq,
            wk,
            cos,
            sin,
            static_descales,
            1e-6,
            56,
            128,
            valid_len=torch.tensor([valid_rows], device=rank, dtype=torch.int32),
            ulysses=4,
            scale_mode="qkstatic",
        )
        for plane in range(2):
            actual_codes = static_send[:, :valid_rows, plane]
            ref_codes = ref_static_send[:, :valid_rows, plane]
            torch.testing.assert_close(
                actual_codes.float(), ref_codes.float(), rtol=0.15, atol=0.125
            )
            got, ref = actual_codes.view(torch.uint8).int(), ref_codes.view(torch.uint8).int()
            got_m, ref_m = got & 0x7F, ref & 0x7F
            same_sign = (got & 0x80) == (ref & 0x80)
            one_step = ((got_m - ref_m).abs() <= 1) & same_sign
            zero_and_smallest = (torch.minimum(got_m, ref_m) == 0) & (
                torch.maximum(got_m, ref_m) <= 1
            )
            assert bool((one_step | zero_and_smallest).all())
        assert torch.equal(
            static_send[:, :valid_rows, 2].view(torch.uint8),
            expected_send[:, :valid_rows, 2].view(torch.uint8),
        )

        # Output exchange (static FP8, prequantized FP8, and BF16):
        per_rank_out = []
        for source in range(4):
            ogen = torch.Generator(device="cuda").manual_seed(400 + source)
            out = (
                torch.randn(
                    (1, 4 * rows, 14, 128), device=rank, dtype=torch.bfloat16, generator=ogen
                )
                * 0.5
            )
            per_rank_out.append(out)
        scale = torch.tensor([0.25], device=rank, dtype=torch.float32)
        actual_fp8 = ulysses_fp8_output_exchange(per_rank_out[rank], scale, dist.group.WORLD)
        expected_fp8 = ulysses_fp8_output_exchange.reference(per_rank_out, scale, rank)
        assert actual_fp8.shape == (1, rows, 7168) and actual_fp8.dtype == torch.float8_e4m3fn
        assert torch.equal(actual_fp8.view(torch.uint8), expected_fp8.view(torch.uint8))

        preq_in = (
            (per_rank_out[rank].float() * scale.reciprocal())
            .clamp(-448.0, 448.0)
            .to(torch.float8_e4m3fn)
        )
        actual_preq = exchange_prequantized_fp8_output(preq_in, dist.group.WORLD)
        assert torch.equal(actual_preq.view(torch.uint8), expected_fp8.view(torch.uint8))

        actual_bf16 = exchange_bf16_output(per_rank_out[rank], dist.group.WORLD)
        expected_bf16 = torch.cat(
            [src.chunk(4, dim=1)[rank] for src in per_rank_out], dim=2
        ).flatten(2)
        assert torch.equal(actual_bf16, expected_bf16)
    finally:
        workspace.cleanup()
        dist.destroy_process_group()


@pytest.mark.no_xdist
def test_u4_fp8_qkv_pack_and_output_exchange(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if torch.cuda.device_count() < 4:
        pytest.skip("U4 FP8 transport requires 4 GPUs")
    monkeypatch.setenv("TLLM_DISABLE_MPI", "1")
    mp.spawn(
        _check_u4_transport_worker,
        args=((tmp_path / "rendezvous").as_uri(),),
        nprocs=4,
    )


if __name__ == "__main__":
    unittest.main()
