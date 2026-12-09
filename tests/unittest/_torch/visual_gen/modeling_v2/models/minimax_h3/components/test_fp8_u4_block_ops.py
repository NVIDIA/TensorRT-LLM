# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.activation.swiglu import swiglu
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components import (
    fp8_u4_block_ops as block_ops,
)


class _HarnessBlock(block_ops.Fp8UlyssesMlpMixin):
    def __init__(self) -> None:
        torch.nn.Module.__init__(self)

    def forward(
        self,
        hidden: torch.Tensor,
        normalized: torch.Tensor,
        mod: torch.Tensor,
        indices: torch.Tensor,
    ) -> torch.Tensor:
        return self._forward_mlp_residual(hidden, normalized, mod, indices)


@pytest.mark.cpu_only
@pytest.mark.parametrize("precision,compiling", [(None, True), ("bf16", False), ("fp8", True)])
def test_forward_falls_back_to_stock(monkeypatch, precision, compiling):
    block = _HarnessBlock()
    block._u4_ffn_precision = precision
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: compiling)
    observed = []

    class _StubFFN(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            observed.append(x)
            return x * 2.0

    block.ff = _StubFFN()
    hidden = torch.ones((1, 4, 3), dtype=torch.bfloat16)
    normalized = torch.full((1, 4, 3), 2.0, dtype=torch.bfloat16)
    mod = torch.zeros((2, 18), dtype=torch.bfloat16)
    mod[0, 15:18] = 0.5
    mod[1, 15:18] = 1.5
    indices = torch.tensor([0, 1, 0, 1], dtype=torch.int64)
    with torch.inference_mode():
        actual = block(hidden, normalized, mod, indices)
    assert len(observed) == 1 and observed[0].shape == (4, 3)
    expected = hidden + mod[:, 15:18].index_select(0, indices) * (normalized * 2.0)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.cpu_only
@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_initialize_returns_before_loading_kernels_on_non_sm107(monkeypatch, device):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (10, 3))
    transformer = SimpleNamespace(
        proj_out=SimpleNamespace(weight=SimpleNamespace(device=torch.device(device)))
    )
    block_ops.initialize_block_ops(transformer)


@pytest.mark.cpu_only
def test_initialize_block_ops_mixed_whole_block_gate(monkeypatch):
    probed = []
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (10, 7))

    def make_transformer(dtypes):
        dev = SimpleNamespace(type="cuda", index=0)
        blocks = [
            SimpleNamespace(
                ff=SimpleNamespace(down_proj=SimpleNamespace(weight=SimpleNamespace(dtype=d)))
            )
            for d in dtypes
        ]
        return SimpleNamespace(
            proj_out=SimpleNamespace(weight=SimpleNamespace(device=dev)),
            transformer_blocks=blocks,
        )

    real_import = __import__

    def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
        if "fp8_u1" in name or (fromlist and "fp8_u1" in fromlist):
            probed.append(name)
            raise ImportError("stop after gate")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr("builtins.__import__", fake_import)

    for rejected in (
        [torch.float8_e4m3fn] * 50,
        [torch.bfloat16] * 50,
        [torch.float8_e4m3fn] * 49 + [torch.float16],
        [torch.float8_e4m3fn] * 25 + [torch.bfloat16] * 24,
    ):
        probed.clear()
        block_ops.initialize_block_ops(make_transformer(rejected))
        assert probed == []

    probed.clear()
    mixed = [torch.bfloat16 if i in (0, 5, 10) else torch.float8_e4m3fn for i in range(50)]
    block_ops.initialize_block_ops(make_transformer(mixed))
    assert len(probed) == 1


@pytest.mark.cpu_only
def test_eligible_requires_static_input_scale_on_fp8_linears():
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.linear import (
        Linear,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.ops.fp8_u4_output_exchange import (
        static_fp8_output_scale,
    )
    from tensorrt_llm.models.modeling_utils import QuantConfig
    from tensorrt_llm.quantization.mode import QuantAlgo

    quant = QuantConfig(quant_algo=QuantAlgo.FP8)
    dyn_cfg = SimpleNamespace(quant_config=quant, dynamic_weight_quant=True)
    static_cfg = SimpleNamespace(quant_config=quant, dynamic_weight_quant=False)

    # Dynamic FP8 Linear: input_scale is None and has_static_input_scale is False.
    dyn_linear = Linear(7168, 64, bias=False, dtype=torch.bfloat16, quant_config=quant)
    assert not dyn_linear.has_static_input_scale
    assert static_fp8_output_scale(dyn_linear) is None

    # Static FP8 Linear without calibrated input_scale in checkpoint:
    static_linear = Linear(7168, 64, bias=False, dtype=torch.bfloat16, quant_config=quant)
    weights = {
        "proj.weight": torch.zeros((64, 7168), dtype=torch.float8_e4m3fn),
        "proj.weight_scale": torch.tensor(0.5, dtype=torch.float32),
    }
    assert static_linear.load_checkpoint("proj", weights, static_cfg) == []
    assert not static_linear.has_static_input_scale
    assert static_fp8_output_scale(static_linear) is None

    # Static FP8 Linear with calibrated input_scale in checkpoint:
    weights["proj.input_scale"] = torch.tensor(0.25, dtype=torch.float32)
    assert static_linear.load_checkpoint("proj", weights, static_cfg) == []
    assert static_linear.has_static_input_scale
    assert static_linear.input_scale.shape == ()
    del dyn_cfg

    dev = torch.device("cpu")

    class _AlignedTensor:
        def __init__(self, shape, dtype):
            self.shape = shape
            self.dtype = dtype
            self.device = dev
            self.ndim = len(shape)

        def is_contiguous(self):
            return True

        def data_ptr(self):
            return 256

        def numel(self):
            return 1

    def make_fp8_linear(has_static: bool):
        return SimpleNamespace(
            weight=_AlignedTensor((28672, 5376), torch.float8_e4m3fn),
            tp_size=1,
            bias=None,
            has_fp8_qdq=True,
            has_static_input_scale=has_static,
            force_dynamic_quantization=False,
            input_scale=_AlignedTensor((), torch.float32),
            weight_scale=_AlignedTensor((), torch.float32),
        )

    gate_static = make_fp8_linear(True)
    down_static = make_fp8_linear(True)
    down_static.weight = _AlignedTensor((5376, 14336), torch.float8_e4m3fn)
    block = SimpleNamespace(
        _fused_adaln=True,
        adaln_proj=SimpleNamespace(
            linear=SimpleNamespace(weight=SimpleNamespace(dtype=torch.bfloat16))
        ),
        ff=SimpleNamespace(gate_up_proj=gate_static, down_proj=down_static),
    )
    assert block_ops._eligible(block, torch.float8_e4m3fn, dev)

    # Dynamic FP8 Linear (has_static_input_scale=False) must be rejected:
    gate_dyn = make_fp8_linear(False)
    block.ff.gate_up_proj = gate_dyn
    assert not block_ops._eligible(block, torch.float8_e4m3fn, dev)


@pytest.mark.cpu_only
def test_fp8_fused_ffn_normalizes_scalar_scales_for_gate_up_and_down(monkeypatch):
    import sys
    import types

    block = _HarnessBlock()
    block._u4_ffn_precision = "fp8"
    block._u4_packed_gate_up = torch.zeros((28672, 5376), dtype=torch.uint8)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    monkeypatch.setattr(block_ops, "_supported_shard", lambda *a: True)
    monkeypatch.setattr(block_ops, "_aligned_token_indices", lambda idx: idx)

    gate_shapes = []
    down_shapes = []

    def fake_gate_up(codes, packed, s_in, s_w, s_out):
        gate_shapes.append((s_in.shape, s_w.shape, s_out.shape))
        return torch.zeros((codes.shape[0], 14336), dtype=torch.uint8)

    def fake_down(act, w, s_in, s_w, hidden, mod, idx):
        down_shapes.append((s_in.shape, s_w.shape))
        return hidden

    fake_ops = types.SimpleNamespace(gate_up=fake_gate_up, down=fake_down)
    monkeypatch.setitem(
        sys.modules,
        "tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.ops.fp8_u1",
        fake_ops,
    )
    import tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.ops as ops_pkg

    monkeypatch.setattr(ops_pkg, "fp8_u1", fake_ops, raising=False)
    monkeypatch.setattr(
        torch.ops.tensorrt_llm,
        "static_quantize_e4m3_per_tensor",
        lambda x, s: (torch.zeros_like(x, dtype=torch.uint8), s),
        raising=False,
    )

    block.ff = SimpleNamespace(
        gate_up_proj=SimpleNamespace(
            input_scale=torch.tensor(0.01, dtype=torch.float32),
            weight_scale=torch.tensor(0.02, dtype=torch.float32),
        ),
        down_proj=SimpleNamespace(
            weight=torch.zeros((5376, 14336), dtype=torch.uint8),
            input_scale=torch.tensor(0.03, dtype=torch.float32),
            weight_scale=torch.tensor(0.04, dtype=torch.float32),
        ),
    )
    hidden = torch.zeros((1, 4, 5376), dtype=torch.bfloat16)
    mod = torch.zeros((2, 6 * 5376), dtype=torch.bfloat16)
    indices = torch.zeros(4, dtype=torch.int64)
    with torch.inference_mode():
        out = block(hidden, hidden, mod, indices)
    assert out is hidden
    assert gate_shapes == [((1,), (1,), (1,))]
    assert down_shapes == [((1,), (1,))]


def _require_sm107():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7):
        pytest.skip("requires a CUDA device with SM107")


class _Projection(torch.nn.Module):
    def __init__(self, weight: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("weight", weight)
        self.register_buffer("input_scale", torch.full((), 0.01, device="cuda"))
        self.register_buffer("weight_scale", torch.full((), 0.02, device="cuda"))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.weight.dtype == torch.bfloat16:
            return F.linear(x, self.weight)
        if x.dtype == torch.bfloat16:
            x, _ = torch.ops.tensorrt_llm.static_quantize_e4m3_per_tensor(x, self.input_scale)
        return torch.ops.trtllm.cublas_scaled_mm(
            x,
            self.weight.t(),
            scale_a=self.input_scale,
            scale_b=self.weight_scale,
            bias=None,
            out_dtype=torch.bfloat16,
        )


class _FFN(torch.nn.Module):
    swiglu_limit = None
    swiglu_alpha = None
    swiglu_beta = None

    def __init__(self, precision: str, generator: torch.Generator) -> None:
        super().__init__()
        if precision == "bf16":
            dtype = torch.bfloat16
            scale = 0.01
        else:
            dtype = torch.float8_e4m3fn
            scale = 0.5
        gate_w = torch.randn(
            (28672, 5376), dtype=torch.bfloat16, device="cuda", generator=generator
        )
        down_w = torch.randn(
            (5376, 14336), dtype=torch.bfloat16, device="cuda", generator=generator
        )
        self.gate_up_proj = _Projection(gate_w.mul_(scale).to(dtype))
        self.down_proj = _Projection(down_w.mul_(scale).to(dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        projected = self.gate_up_proj(x)
        scale = (
            None if projected.dtype == self.down_proj.weight.dtype else self.down_proj.input_scale
        )
        return self.down_proj(swiglu(projected, scale))


@pytest.mark.parametrize("precision,rows,padding", [("fp8", 9543, 3), ("bf16", 9455, 0)])
def test_compiled_ffn_matches_stock_bits_and_checks_shape_fallback(
    monkeypatch, precision, rows, padding
):
    _require_sm107()
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.kernels import (
        fp8_u1_gate_up_swiglu as gate_up_swiglu,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.kernels import (
        fp8_u1_projection_residual as projection_residual,
    )

    generator = torch.Generator(device="cuda").manual_seed(7423)
    block = _HarnessBlock().cuda().eval()
    block.ff = _FFN(precision, generator)
    device = block.ff.gate_up_proj.weight.device
    device_index = device.index
    bf16 = precision == "bf16"
    gate_up_swiglu._get_compiled(device_index, bf16=bf16)
    projection_residual.compile_kernel(
        device_index,
        5376,
        14336,
        projection_residual.DOWN_GATE,
        torch.bfloat16,
        torch.int64,
        bf16=bf16,
    )
    if bf16:
        block._u4_bf16_unit = torch.ones(1, dtype=torch.float32, device=device)
    else:
        block._u4_packed_gate_up = gate_up_swiglu.pack_weight(block.ff.gate_up_proj.weight)

    def data(shape):
        return torch.randn(shape, dtype=torch.bfloat16, device=device, generator=generator).mul_(
            0.125
        )

    hidden, normalized = data((1, rows, 5376)), data((1, rows, 5376))
    modulation = data((2, 32256))
    full_indices = torch.arange(4 * rows, dtype=torch.int64, device=device) % 2
    indices = full_indices[3 * rows :]
    assert indices.data_ptr() % 16 == 8
    if padding:
        indices[-padding:] = 0
    compiled = torch.compile(block, dynamic=False, fullgraph=True)
    with torch.inference_mode():
        block._u4_ffn_precision = None
        stock = compiled(hidden, normalized, modulation, indices)
        short_stock = compiled(hidden[:, :5], normalized[:, :5], modulation, indices[:5])
        block._u4_ffn_precision = precision
        fused = compiled(hidden, normalized, modulation, indices)
        short = compiled(hidden[:, :5], normalized[:, :5], modulation, indices[:5])
    assert torch.equal(fused.view(torch.int16), stock.view(torch.int16))
    assert torch.equal(short.view(torch.int16), short_stock.view(torch.int16))

    counts = {"gate": 0, "down": 0}
    for name, cache in (
        ("gate", gate_up_swiglu._compiled),
        ("down", projection_residual._compiled),
    ):
        for key, launch in list(cache.items()):

            def count(*args, name=name, launch=launch):
                counts[name] += 1
                return launch(*args)

            monkeypatch.setitem(cache, key, count)
    with torch.inference_mode():
        compiled(hidden, normalized, modulation, indices)
        assert counts == {"gate": 1, "down": 1}
        compiled(hidden[:, :5], normalized[:, :5], modulation, indices[:5])
        assert counts == {"gate": 1, "down": 1}
