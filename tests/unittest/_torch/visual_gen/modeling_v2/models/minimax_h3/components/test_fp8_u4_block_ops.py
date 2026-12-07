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

    def _forward_mlp_residual(
        self,
        hidden: torch.Tensor,
        normalized: torch.Tensor,
        mod: torch.Tensor,
        indices: torch.Tensor,
    ) -> torch.Tensor:
        return super()._forward_mlp_residual(hidden, normalized, mod, indices)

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
    result = torch.zeros((1, 4, 3), dtype=torch.bfloat16)
    observed = []

    def stock(self, hidden_states, norm_hidden_states, mod, adaln_indices):
        observed.append((hidden_states, norm_hidden_states, mod, adaln_indices))
        return result

    monkeypatch.setattr(
        block_ops.MiniMaxH3TransformerBlock, "_forward_mlp_residual", stock, raising=False
    )
    args = (
        torch.empty_like(result),
        torch.empty_like(result),
        torch.empty(1, 18, dtype=torch.bfloat16),
        torch.zeros(4, dtype=torch.int64),
    )
    with torch.inference_mode():
        assert block(*args) is result
    assert len(observed) == 1 and all(x is y for x, y in zip(observed[0], args, strict=True))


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
        scale = None if projected.dtype == self.down_proj.weight.dtype else self.down_proj.input_scale
        return self.down_proj(swiglu(projected, scale))


@pytest.mark.parametrize("precision,rows,padding", [("fp8", 9543, 3), ("bf16", 9455, 0)])
def test_compiled_ffn_matches_stock_bits_and_checks_shape_fallback(
    monkeypatch, precision, rows, padding
):
    _require_sm107()
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.kernels import (
        fp8_u1_gate_up_swiglu as gate_up_swiglu,
        fp8_u1_projection_residual as projection_residual,
    )

    def stock_residual(self, hidden_states, norm_hidden_states, mod, adaln_indices):
        ff_out = self.ff(norm_hidden_states.reshape(-1, 5376)).reshape_as(norm_hidden_states)
        gate = mod[:, 5 * 5376 : 6 * 5376].index_select(0, adaln_indices)
        return hidden_states + gate * ff_out

    monkeypatch.setattr(
        block_ops.MiniMaxH3TransformerBlock,
        "_forward_mlp_residual",
        stock_residual,
        raising=False,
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
