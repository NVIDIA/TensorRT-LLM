# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import pytest
import torch
import torch.nn.functional as F
import triton
from utils.util import getSMVersion

import tensorrt_llm._torch.modules.mamba.layernorm_gated as layernorm_gated
from tensorrt_llm._torch.modules.mamba.layernorm_gated import RMSNorm
from tensorrt_llm._torch.utils import Fp4QuantizedTensor, unswizzle_sf
from tensorrt_llm.math_utils import ceil_div, pad_up


def fused_gated_rmsnorm_quant_available():
    """Check if the fused_gated_rmsnorm_quant op is available."""
    return hasattr(torch.ops, "trtllm") and hasattr(torch.ops.trtllm, "fused_gated_rmsnorm_quant")


skip_no_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA required for RMSNorm triton kernels",
)

skip_unless_nvfp4_kernel = pytest.mark.skipif(
    getSMVersion() < 100 or not fused_gated_rmsnorm_quant_available(),
    reason="Requires SM100+ (Blackwell) and trtllm.fused_gated_rmsnorm_quant op",
)


def reference_rmsnorm_gated(
    x: torch.Tensor,
    weight: torch.Tensor,
    z: torch.Tensor | None = None,
    eps: float = 1e-5,
    norm_before_gate: bool = True,
    group_size: int | None = None,
) -> torch.Tensor:
    """Reference implementation of gated RMSNorm."""

    def silu(t):
        return t * torch.sigmoid(t)

    if z is None:
        if group_size is None or group_size == x.shape[-1]:
            variance = x.pow(2).mean(-1, keepdim=True)
            x_norm = x * torch.rsqrt(variance + eps)
            return weight * x_norm
        else:
            hidden_size = x.shape[-1]
            num_groups = hidden_size // group_size
            x_reshaped = x.reshape(*x.shape[:-1], num_groups, group_size)
            variance = x_reshaped.pow(2).mean(-1, keepdim=True)
            x_norm = x_reshaped * torch.rsqrt(variance + eps)
            x_norm = x_norm.reshape(*x.shape[:-1], hidden_size)
            return weight * x_norm
    else:
        z_activated = silu(z)
        if norm_before_gate:
            if group_size is None or group_size == x.shape[-1]:
                variance = x.pow(2).mean(-1, keepdim=True)
                x_norm = x * torch.rsqrt(variance + eps)
            else:
                hidden_size = x.shape[-1]
                num_groups = hidden_size // group_size
                x_reshaped = x.reshape(*x.shape[:-1], num_groups, group_size)
                variance = x_reshaped.pow(2).mean(-1, keepdim=True)
                x_norm = x_reshaped * torch.rsqrt(variance + eps)
                x_norm = x_norm.reshape(*x.shape[:-1], hidden_size)
            return weight * x_norm * z_activated
        else:
            x_gated = x * z_activated
            if group_size is None or group_size == x.shape[-1]:
                variance = x_gated.pow(2).mean(-1, keepdim=True)
                x_norm = x_gated * torch.rsqrt(variance + eps)
            else:
                hidden_size = x.shape[-1]
                num_groups = hidden_size // group_size
                x_reshaped = x_gated.reshape(*x.shape[:-1], num_groups, group_size)
                variance = x_reshaped.pow(2).mean(-1, keepdim=True)
                x_norm = x_reshaped * torch.rsqrt(variance + eps)
                x_norm = x_norm.reshape(*x.shape[:-1], hidden_size)
            return weight * x_norm


@skip_no_cuda
class TestRMSNormBasic:
    def test_basic_rmsnorm(self):
        hidden_size = 2048
        batch_size = 4
        device = "cuda"
        dtype = torch.float16

        torch.manual_seed(0)
        norm = RMSNorm(hidden_size, eps=1e-5).to(device).to(dtype)
        torch.nn.init.normal_(norm.weight, mean=1.0, std=0.1)
        x = torch.randn(batch_size, hidden_size, device=device, dtype=dtype)
        output = norm(x)

        assert output.shape == x.shape
        assert output.dtype == dtype
        assert not torch.isnan(output).any()

    def test_gated_rmsnorm(self):
        hidden_size = 2048
        batch_size = 4
        device = "cuda"
        dtype = torch.float16

        torch.manual_seed(1)
        norm = RMSNorm(hidden_size, eps=1e-5, norm_before_gate=True).to(device).to(dtype)
        torch.nn.init.normal_(norm.weight, mean=1.0, std=0.1)
        x = torch.randn(batch_size, hidden_size, device=device, dtype=dtype)
        z = torch.randn(batch_size, hidden_size, device=device, dtype=dtype)
        output = norm(x, z=z)

        assert output.shape == x.shape
        assert output.dtype == dtype
        assert not torch.isnan(output).any()

    def test_compare_with_reference(self):
        hidden_size = 2048
        batch_size = 4
        group_size = 1024
        device = "cuda"
        dtype = torch.float16
        eps = 1e-5

        torch.manual_seed(2)
        norm = (
            RMSNorm(hidden_size, eps=eps, norm_before_gate=False, group_size=group_size)
            .to(device)
            .to(dtype)
        )
        torch.nn.init.normal_(norm.weight, mean=1.0, std=0.1)
        x = torch.randn(batch_size, hidden_size, device=device, dtype=dtype)
        z = torch.randn(batch_size, hidden_size, device=device, dtype=dtype)

        output_triton = norm(x, z=z)
        output_ref = reference_rmsnorm_gated(
            x, norm.weight, z, eps=eps, norm_before_gate=False, group_size=group_size
        )

        torch.testing.assert_close(output_triton, output_ref, rtol=1e-2, atol=1e-2)

    @pytest.mark.parametrize("scale", [32.0, 0.13])
    def test_fp8_matches_separate_static_quantization(self, scale):
        hidden_size = 128
        batch_size = 32
        device = "cuda"
        dtype = torch.bfloat16

        torch.manual_seed(3)
        norm = RMSNorm(hidden_size, eps=1e-6, norm_before_gate=True).to(device).to(dtype)
        torch.nn.init.normal_(norm.weight, mean=1.0, std=0.1)
        x = torch.randn(batch_size, hidden_size, device=device, dtype=dtype)
        z = torch.randn(batch_size, hidden_size, device=device, dtype=dtype)
        fp8_scale = torch.tensor(scale, device=device, dtype=torch.float32)

        bf16_output = norm(x, z=z)
        expected, _ = torch.ops.tensorrt_llm.static_quantize_e4m3_per_tensor(bf16_output, fp8_scale)
        norm.fp8_scale = fp8_scale
        actual = norm(x, z=z)

        assert actual.dtype == torch.float8_e4m3fn
        assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))

    @pytest.mark.parametrize("group_size", [None, 64])
    @pytest.mark.parametrize("with_gate", [False, True])
    def test_delta_weight_matches_explicit_offset(self, group_size, with_gate):
        hidden_size = 128
        device = "cuda"
        dtype = torch.bfloat16

        torch.manual_seed(4)
        stored_weight = torch.randn(hidden_size, device=device, dtype=dtype) * 0.1
        x = torch.randn(16, hidden_size, device=device, dtype=dtype)
        z = torch.randn_like(x) if with_gate else None
        plain = RMSNorm(
            hidden_size,
            eps=1e-6,
            group_size=group_size,
            weight_is_delta=False,
        ).to(device=device, dtype=dtype)
        delta = RMSNorm(
            hidden_size,
            eps=1e-6,
            group_size=group_size,
            weight_is_delta=True,
        ).to(device=device, dtype=dtype)
        plain.weight.data.copy_(stored_weight)
        delta.weight.data.copy_(stored_weight)

        plain_output = plain(x, z=z)
        delta_output = delta(x, z=z)
        plain_reference = reference_rmsnorm_gated(
            x,
            stored_weight,
            z,
            eps=1e-6,
            group_size=group_size,
        )
        delta_reference = reference_rmsnorm_gated(
            x,
            stored_weight + 1,
            z,
            eps=1e-6,
            group_size=group_size,
        )

        torch.testing.assert_close(plain_output, plain_reference, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(delta_output, delta_reference, rtol=1e-2, atol=1e-2)
        assert not torch.allclose(plain_output, delta_output, rtol=1e-2, atol=1e-2)

    @pytest.mark.parametrize("scale", [32.0, 0.13])
    @pytest.mark.parametrize("num_tokens,heads,N", [(64, 8, 128), (33, 4, 512)])
    @pytest.mark.parametrize("gate_activation", ["silu", "sigmoid"])
    def test_token_major_fp8_matches_separate_static_quantization(
        self, scale, num_tokens, heads, N, gate_activation
    ):
        """Both the multi-row (N<=256) and generic-fallback (N>256) paths of
        rms_norm_gated_token_major must quantize identically to norm-then-
        static-quantize."""
        from tensorrt_llm._torch.modules.mamba.layernorm_gated import rms_norm_gated_token_major

        device = "cuda"
        dtype = torch.bfloat16

        torch.manual_seed(3)
        M = num_tokens * heads
        x = torch.randn(M, N, device=device, dtype=dtype)
        weight = torch.randn(N, device=device, dtype=dtype) * 0.1 + 1.0
        wide = torch.randn(num_tokens, heads * N + 256, device=device, dtype=dtype)
        z = wide[:, 256:].view(num_tokens, heads, N)
        fp8_scale = torch.tensor(scale, device=device, dtype=torch.float32)

        bf16_output = rms_norm_gated_token_major(
            x, z, weight, 1e-6, gate_activation=gate_activation
        )
        expected, _ = torch.ops.tensorrt_llm.static_quantize_e4m3_per_tensor(bf16_output, fp8_scale)
        actual = rms_norm_gated_token_major(
            x,
            z,
            weight,
            1e-6,
            fp8_scale=fp8_scale,
            gate_activation=gate_activation,
        )

        assert actual.dtype == torch.float8_e4m3fn
        assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))

    @pytest.mark.skipif(getSMVersion() < 90, reason="PDL requires SM90+")
    @pytest.mark.parametrize("num_tokens,heads,N", [(1, 47, 128), (7, 8, 256), (2048, 48, 128)])
    def test_token_major_pdl_launch_is_bitwise_invariant(
        self, num_tokens: int, heads: int, N: int
    ) -> None:
        """Enabling PDL must not change any output bit."""
        device = "cuda"
        dtype = torch.bfloat16
        torch.manual_seed(11)
        num_rows = num_tokens * heads
        x = torch.randn(num_rows, N, device=device, dtype=dtype)
        weight = torch.randn(N, device=device, dtype=dtype) * 0.1 + 1.0
        wide = torch.randn(num_tokens, heads * N + 128, device=device, dtype=dtype)
        z = wide[:, 128:].view(num_tokens, heads, N)

        outputs = {}
        for launch_with_pdl in (False, True):
            output = torch.empty_like(x)
            layernorm_gated._rms_norm_gated_fwd_multirow_kernel[
                (triton.cdiv(num_rows, layernorm_gated._MULTIROW_ROWS),)
            ](
                x,
                output,
                weight,
                z,
                None,
                None,
                x.stride(0),
                output.stride(0),
                z.stride(0),
                num_rows,
                1e-6,
                N=N,
                ROWS=layernorm_gated._MULTIROW_ROWS,
                HEADS_PER_TOK=heads,
                GATE_SIGMOID=True,
                WEIGHT_IS_DELTA=False,
                LAUNCH_WITH_PDL=launch_with_pdl,
                num_warps=layernorm_gated._MULTIROW_NUM_WARPS,
                launch_pdl=launch_with_pdl,
            )
            outputs[launch_with_pdl] = output

        assert torch.equal(outputs[True], outputs[False])

    @pytest.mark.parametrize("gate_activation", ["silu", "sigmoid"])
    @pytest.mark.parametrize("with_fp8", [False, True])
    def test_token_major_groups_launch_is_bitwise_invariant(
        self, gate_activation: str, with_fp8: bool
    ) -> None:
        """From _MULTIROW_GROUPS_MIN_ROWS rows a program runs _MULTIROW_GROUPS
        4-row tiles; every output bit must equal the one-tile-per-program launch,
        including a partial last group."""
        from tensorrt_llm._torch.modules.mamba.layernorm_gated import rms_norm_gated_token_major

        device = "cuda"
        dtype = torch.bfloat16
        heads, N = 24, 256
        assert layernorm_gated._multirow_rows(N, dtype.itemsize) == layernorm_gated._MULTIROW_ROWS
        rows_per_program = layernorm_gated._MULTIROW_ROWS * layernorm_gated._MULTIROW_GROUPS
        num_tokens = (
            triton.cdiv(layernorm_gated._MULTIROW_GROUPS_MIN_ROWS, heads * rows_per_program)
            * rows_per_program
            + 3
        )
        num_rows = num_tokens * heads
        assert layernorm_gated._MULTIROW_GROUPS > 1
        assert num_rows >= layernorm_gated._MULTIROW_GROUPS_MIN_ROWS
        assert num_rows % rows_per_program != 0
        torch.manual_seed(5)
        x = torch.randn(num_rows, N, device=device, dtype=dtype)
        weight = torch.randn(N, device=device, dtype=dtype) * 0.1 + 1.0
        wide = torch.randn(num_tokens, heads * N + 128, device=device, dtype=dtype)
        z = wide[:, 128:].view(num_tokens, heads, N)
        fp8_scale = torch.tensor(0.13, device=device, dtype=torch.float32) if with_fp8 else None

        actual = rms_norm_gated_token_major(
            x, z, weight, 1e-6, fp8_scale=fp8_scale, gate_activation=gate_activation
        )
        expected = torch.empty_like(actual)
        layernorm_gated._rms_norm_gated_fwd_multirow_kernel[
            (triton.cdiv(num_rows, layernorm_gated._MULTIROW_ROWS),)
        ](
            x,
            expected,
            weight,
            z,
            None,
            fp8_scale,
            x.stride(0),
            expected.stride(0),
            z.stride(0),
            num_rows,
            1e-6,
            N=N,
            ROWS=layernorm_gated._MULTIROW_ROWS,
            HEADS_PER_TOK=heads,
            GATE_SIGMOID=gate_activation == "sigmoid",
            WEIGHT_IS_DELTA=False,
            LAUNCH_WITH_PDL=False,
            GROUPS=1,
            num_warps=layernorm_gated._MULTIROW_NUM_WARPS,
        )

        assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))

    @pytest.mark.parametrize("layout", ["dense", "aligned", "sliced"])
    @pytest.mark.parametrize("heads,N", [(1, 128), (6, 128), (6, 256)])
    def test_multirow_kernel_reuses_the_compiled_variant_across_batches(
        self, heads: int, N: int, layout: str
    ) -> None:
        """No row count compiles a new variant of the multi-row kernel after warmup.

        Serving sees row counts that warmup did not run, so a variant keyed on
        the rows (M on == 1 and % 16, EVEN, or PDL chosen from the grid) would
        compile mid-serving. heads=1 is the RMSNorm module path (SiLU gate),
        heads=6 the token-major path (sigmoid gate). N=128 runs 8-row tiles;
        N=256 runs 4-row tiles, several per program for the largest
        token-major inputs.

        ``layout`` gives the gate whole (dense) or as a column slice of a wider
        projection whose row stride is a multiple of 16 (aligned) or not
        (sliced). Sliced also makes x a column slice on the module path, so a
        one-token batch, which PyTorch views with dense strides, keys other
        variants.
        """
        from _torch.helpers import triton_num_compiled

        kernel = layernorm_gated._rms_norm_gated_fwd_multirow_kernel
        while isinstance(kernel, triton.runtime.Heuristics):
            kernel = kernel.fn  # the compiled variants live on the inner JITFunction

        def clear_compiled() -> None:
            # Start from no compiled variants, as a server process does, so that
            # those of earlier runs cannot stand in for the ones warmup compiles.
            for cache in getattr(kernel, "device_caches", {}).values():
                cache[0].clear()
            layernorm_gated._multirow_variants_with_siblings.clear()

        device = "cuda"
        dtype = torch.bfloat16
        eps = 1e-6
        torch.manual_seed(12)
        weight = torch.randn(N, device=device, dtype=dtype) * 0.1 + 1.0
        norm = RMSNorm(N, eps=eps).to(device=device, dtype=dtype)
        norm.weight.data.copy_(weight)

        pad = {"dense": 0, "aligned": 128, "sliced": 24}[layout]

        def check(num_tokens: int) -> None:
            if layout == "sliced" and heads == 1:
                x = torch.randn(num_tokens, N + pad, device=device, dtype=dtype)[:, pad:]
            else:
                x = torch.randn(num_tokens * heads, N, device=device, dtype=dtype)
            wide = torch.randn(num_tokens, heads * N + pad, device=device, dtype=dtype)
            z = wide[:, pad:].view(num_tokens, heads, N)
            if heads == 1:
                out = norm(x, z=z.reshape(num_tokens, N))
                gate = F.silu(z.reshape(-1, N).float())
            else:
                out = layernorm_gated.rms_norm_gated_token_major(
                    x, z, weight, eps, gate_activation="sigmoid"
                )
                gate = torch.sigmoid(z.reshape(-1, N).float())
            xf = x.float()
            ref = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * weight.float() * gate
            torch.testing.assert_close(out, ref.to(dtype), rtol=1e-2, atol=1e-2)

        # Warmups: one batch per tile count, as a warmup's decode and largest
        # prefill batches would run, and where the largest prefill runs grouped
        # tiles, that prefill alone, as for a model whose decode fuses the norm
        # into another kernel.
        warmups = [[4096]]
        grouped = []
        if heads > 1:
            min_tokens = triton.cdiv(layernorm_gated._MULTIROW_GROUPS_MIN_ROWS, heads)
            warmups = [[4096, min_tokens], [min_tokens]]
            grouped = [min_tokens + 1, min_tokens + 5]
        for warmup in warmups:
            clear_compiled()
            for num_tokens in warmup:
                check(num_tokens)
            compiled = triton_num_compiled(kernel)
            # Then one token, row counts that are multiples of 16 and of the
            # tile or neither, grids below and above one wave of programs, and
            # grouped tiles with and without a partial last group.
            for num_tokens in (1, 2, 3, 16, 17, 64, 100, 333, 1000, 4095, *grouped):
                check(num_tokens)
            assert triton_num_compiled(kernel) == compiled, f"warmup {warmup}"

    @pytest.mark.parametrize(
        "N,dtype,expected_rows",
        [
            (128, torch.bfloat16, 8),
            (128, torch.float16, 8),
            (64, torch.bfloat16, 16),
            (256, torch.bfloat16, 4),
            (128, torch.float32, 4),
            (64, torch.float32, 8),
            (32, torch.bfloat16, 32),
            (16, torch.bfloat16, 4),
        ],
    )
    def test_multirow_rows_per_tile(self, N: int, dtype: torch.dtype, expected_rows: int) -> None:
        """Tiles are tall enough for whole 16-byte loads of x and z, and at least 4 rows."""
        assert layernorm_gated._multirow_rows(N, dtype.itemsize) == expected_rows

    def test_taller_tiles_start_at_the_row_threshold(self) -> None:
        """Inputs with fewer than _MULTIROW_TALL_MIN_ROWS rows keep 4-row tiles."""
        threshold = layernorm_gated._MULTIROW_TALL_MIN_ROWS
        x = torch.empty(threshold, 128, device="cuda", dtype=torch.bfloat16)
        for num_rows, rows in ((threshold - 1, layernorm_gated._MULTIROW_ROWS), (threshold, 8)):
            tile = layernorm_gated._multirow_tile(x[:num_rows], num_rows, 128, True)
            assert tile["ROWS"] == rows

    @pytest.mark.parametrize(
        "N,dtype",
        [
            (32, torch.bfloat16),
            (64, torch.bfloat16),
            (128, torch.bfloat16),
            (128, torch.float16),
            (64, torch.float32),
        ],
    )
    @pytest.mark.parametrize("x_pad", [0, 16, 8])
    def test_taller_tiles_give_the_4_row_tile_bits(
        self, N: int, dtype: torch.dtype, x_pad: int
    ) -> None:
        """Taller tiles add each row in the 4-row tile's order, so both entry points give its
        output bits, for x rows that are 16-byte aligned (pad 0 and 16) or not (pad 8)."""
        from tensorrt_llm._torch.modules.mamba.layernorm_gated import rms_norm_gated_token_major

        device = "cuda"
        heads = 4
        num_tokens = triton.cdiv(layernorm_gated._MULTIROW_TALL_MIN_ROWS, heads) + 7
        num_rows = heads * num_tokens
        assert layernorm_gated._multirow_rows(N, dtype.itemsize) > layernorm_gated._MULTIROW_ROWS
        torch.manual_seed(17)
        # Magnitudes over a wide range, so that another addition order changes the rounding.
        shape = (num_rows, N + x_pad)
        x = torch.randn(shape, device=device) * torch.exp(1.5 * torch.randn(shape, device=device))
        x = x.to(dtype)[:, :N]
        weight = (torch.rand(N, device=device) + 0.5).to(dtype)
        wide = torch.randn(num_tokens, heads * N + 64, device=device, dtype=dtype)
        z = wide[:, 64:].view(num_tokens, heads, N)

        expected = torch.empty(num_rows, N, device=device, dtype=dtype)
        layernorm_gated._rms_norm_gated_fwd_multirow_kernel[
            (triton.cdiv(num_rows, layernorm_gated._MULTIROW_ROWS),)
        ](
            x,
            expected,
            weight,
            z,
            None,
            None,
            x.stride(0),
            expected.stride(0),
            z.stride(0),
            num_rows,
            1e-6,
            N=N,
            ROWS=layernorm_gated._MULTIROW_ROWS,
            HEADS_PER_TOK=heads,
            GATE_SIGMOID=False,
            WEIGHT_IS_DELTA=False,
            LAUNCH_WITH_PDL=False,
            CONTIG=x.stride(0) == N,
            num_warps=layernorm_gated._MULTIROW_NUM_WARPS,
        )
        actual = rms_norm_gated_token_major(x, z, weight, 1e-6)
        assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
        dense, _, _ = layernorm_gated._layer_norm_fwd(
            x, weight, None, 1e-6, z=z.reshape(-1, N), is_rms_norm=True
        )
        assert torch.equal(dense.view(torch.uint8), expected.view(torch.uint8))

    @pytest.mark.parametrize(
        "N,dtype",
        [
            (64, torch.bfloat16),
            (128, torch.bfloat16),
            (128, torch.float16),
            (128, torch.float32),
            (256, torch.bfloat16),
        ],
    )
    def test_row_output_does_not_depend_on_launch_size(self, N: int, dtype: torch.dtype) -> None:
        """A row gets the same output bits launched alone or with enough other rows
        to pass the grouping threshold, on both entry points."""
        from tensorrt_llm._torch.modules.mamba.layernorm_gated import rms_norm_gated_token_major

        device = "cuda"
        heads = 16
        num_tokens = layernorm_gated._MULTIROW_GROUPS_MIN_ROWS // heads + 5
        torch.manual_seed(7)
        x = torch.randn(num_tokens * heads, N, device=device, dtype=dtype)
        weight = torch.rand(N, device=device, dtype=dtype) + 0.5
        wide = torch.randn(num_tokens, heads * N + 64, device=device, dtype=dtype)
        z = wide[:, 64:].view(num_tokens, heads, N)

        large = rms_norm_gated_token_major(x, z, weight, 1e-6)
        for tokens in (1, 3):
            small = rms_norm_gated_token_major(x[: tokens * heads], z[:tokens], weight, 1e-6)
            assert torch.equal(small, large[: tokens * heads])
        z_rows = z.reshape(-1, N)
        dense, _, _ = layernorm_gated._layer_norm_fwd(
            x, weight, None, 1e-6, z=z_rows.contiguous(), is_rms_norm=True
        )
        assert torch.equal(dense, large)
        expected = reference_rmsnorm_gated(x.float(), weight.float(), z_rows.float(), eps=1e-6)
        tol = 1e-5 if dtype == torch.float32 else 1e-2
        torch.testing.assert_close(large, expected.to(dtype), rtol=tol, atol=tol)

    @pytest.mark.parametrize("N,heads,num_tokens", [(64, 3, 5), (128, 3, 3)])
    def test_token_major_partial_tile_matches_reference(
        self, N: int, heads: int, num_tokens: int
    ) -> None:
        """A token-major launch whose row count is not a multiple of the tile height
        computes every row, reading z through its token stride."""
        from tensorrt_llm._torch.modules.mamba.layernorm_gated import rms_norm_gated_token_major

        device = "cuda"
        dtype = torch.bfloat16
        num_rows = num_tokens * heads
        assert num_rows % layernorm_gated._multirow_rows(N, dtype.itemsize) != 0
        torch.manual_seed(11)
        x = torch.randn(num_rows, N, device=device, dtype=dtype)
        weight = torch.rand(N, device=device, dtype=dtype) + 0.5
        wide = torch.randn(num_tokens, heads * N + 64, device=device, dtype=dtype)
        z = wide[:, 64:].view(num_tokens, heads, N)

        actual = rms_norm_gated_token_major(x, z, weight, 1e-6)
        expected = reference_rmsnorm_gated(
            x.float(), weight.float(), z.reshape(-1, N).float(), eps=1e-6
        )
        torch.testing.assert_close(actual, expected.to(dtype), rtol=1e-2, atol=1e-2)

    @pytest.mark.parametrize("num_tokens", [256, 257])
    @pytest.mark.parametrize("N", [64, 128, 256])
    def test_strided_rows_match_contiguous(self, N: int, num_tokens: int) -> None:
        """x and output rows with padded strides, with and without a partial last tile,
        give the contiguous launch's bits on both entry points and leave the padding
        untouched."""
        from tensorrt_llm._torch.modules.mamba.layernorm_gated import rms_norm_gated_token_major

        device = "cuda"
        dtype = torch.bfloat16
        heads, pad = 3, 32
        num_rows = num_tokens * heads
        tile = layernorm_gated._multirow_rows(N, dtype.itemsize)
        torch.manual_seed(13)
        x = torch.randn(num_rows, N + pad, device=device, dtype=dtype)[:, pad:]
        weight = torch.rand(N, device=device, dtype=dtype) + 0.5
        wide = torch.randn(num_tokens, heads * N + pad, device=device, dtype=dtype)
        z = wide[:, pad:].view(num_tokens, heads, N)
        z_rows = z.reshape(-1, N)
        expected, _, _ = layernorm_gated._layer_norm_fwd(
            x.contiguous(), weight, None, 1e-6, z=z_rows, is_rms_norm=True
        )

        guarded = torch.full((num_rows + tile, N + pad), 7.0, device=device, dtype=dtype)
        layernorm_gated._layer_norm_fwd(
            x, weight, None, 1e-6, z=z_rows, out=guarded[:num_rows, :N], is_rms_norm=True
        )
        assert torch.equal(guarded[:num_rows, :N], expected)
        guarded[:num_rows, :N] = 7.0
        assert torch.all(guarded == 7.0)
        assert torch.equal(rms_norm_gated_token_major(x, z, weight, 1e-6), expected)

    @pytest.mark.parametrize("N,extra_rows", [(128, 3), (128, 4), (64, 8)])
    def test_dense_launch_writes_no_row_past_the_end(self, N: int, extra_rows: int) -> None:
        """Row counts that are not a multiple of the tile height must not write past the output."""
        device = "cuda"
        dtype = torch.bfloat16
        tile = layernorm_gated._multirow_rows(N, dtype.itemsize)
        num_rows = 1024 * tile + extra_rows
        torch.manual_seed(5)
        x = torch.randn(num_rows, N, device=device, dtype=dtype)
        z = torch.randn(num_rows, N, device=device, dtype=dtype)
        weight = torch.rand(N, device=device, dtype=dtype) + 0.5
        guarded = torch.full((num_rows + tile, N), 7.0, device=device, dtype=dtype)

        layernorm_gated._layer_norm_fwd(
            x, weight, None, 1e-6, z=z, out=guarded[:num_rows], is_rms_norm=True
        )
        assert torch.all(guarded[num_rows:] == 7.0)
        expected = reference_rmsnorm_gated(x.float(), weight.float(), z.float(), eps=1e-6)
        torch.testing.assert_close(guarded[:num_rows], expected.to(dtype), rtol=1e-2, atol=1e-2)


@skip_no_cuda
class TestRMSNormNVFP4:
    @skip_unless_nvfp4_kernel
    def test_nvfp4_error_handling(self):
        hidden_size = 2048
        batch_size = 4
        device = "cuda"
        dtype = torch.float16

        norm = (
            RMSNorm(hidden_size, eps=1e-5, is_nvfp4=True, norm_before_gate=False)
            .to(device)
            .to(dtype)
        )
        x = torch.randn(batch_size, hidden_size, device=device, dtype=dtype)
        z = torch.randn(batch_size, hidden_size, device=device, dtype=dtype)

        with pytest.raises(ValueError, match="nvfp4_scale"):
            norm(x, z=z)

    @skip_unless_nvfp4_kernel
    def test_nvfp4_cuda_kernel(self):
        hidden_size = 2048
        batch_size = 4
        group_size = 1024
        device = "cuda"
        dtype = torch.float16

        norm = (
            RMSNorm(
                hidden_size, eps=1e-5, is_nvfp4=True, norm_before_gate=False, group_size=group_size
            )
            .to(device)
            .to(dtype)
        )
        norm.nvfp4_scale = torch.randn(1, device=device, dtype=torch.float32).abs()

        x = torch.randn(batch_size, hidden_size, device=device, dtype=dtype)
        z = torch.randn(batch_size, hidden_size, device=device, dtype=dtype)
        output = norm(x, z=z)

        assert isinstance(output, Fp4QuantizedTensor)
        assert output.fp4_tensor.dtype == torch.uint8
        assert output.is_sf_swizzled is True
        assert output.fp4_tensor.shape == (batch_size, hidden_size // 2)
        assert not torch.isnan(output.scaling_factor).any()
        assert not torch.isinf(output.scaling_factor).any()

    @skip_unless_nvfp4_kernel
    def test_nvfp4_fallback_to_triton(self):
        hidden_size = 2048
        batch_size = 4
        device = "cuda"
        dtype = torch.float16

        norm = (
            RMSNorm(hidden_size, eps=1e-5, is_nvfp4=True, norm_before_gate=True)
            .to(device)
            .to(dtype)
        )
        norm.nvfp4_scale = torch.randn(1, device=device, dtype=torch.float32).abs()
        x = torch.randn(batch_size, hidden_size, device=device, dtype=dtype)
        output = norm(x)

        assert isinstance(output, torch.Tensor)
        assert not isinstance(output, Fp4QuantizedTensor)
        assert output.shape == x.shape
        assert output.dtype == dtype


@skip_no_cuda
class TestRMSNormCUDAvsTriton:
    @skip_unless_nvfp4_kernel
    def test_cuda_triton_fp4_comparison(self):
        """Compare fused CUDA kernel (norm+FP4) vs Triton norm + separate fp4_quantize."""
        hidden_size = 2048
        batch_size = 4
        group_size = 1024
        device = "cuda"
        dtype = torch.float16
        eps = 1e-5
        sf_vec_size = 16

        torch.manual_seed(42)
        x = torch.randn(batch_size, hidden_size, device=device, dtype=dtype)
        z = torch.randn(batch_size, hidden_size, device=device, dtype=dtype)
        weight = torch.empty(hidden_size, device=device, dtype=dtype)
        torch.nn.init.normal_(weight, mean=1.0, std=0.1)

        # Compute sf_scale from the reference normalized output
        ref_normed = reference_rmsnorm_gated(
            x,
            weight,
            z,
            eps=eps,
            norm_before_gate=False,
            group_size=group_size,
        )
        sf_scale = (ref_normed.abs().amax().float() / (6.0 * 448.0)).view(1).to(device)

        # Path 1: Fused CUDA kernel (gated RMSNorm + FP4 quantization)
        norm_cuda = (
            RMSNorm(
                hidden_size, eps=eps, is_nvfp4=True, norm_before_gate=False, group_size=group_size
            )
            .to(device)
            .to(dtype)
        )
        norm_cuda.weight.data.copy_(weight)
        norm_cuda.nvfp4_scale = sf_scale

        # Path 2: Triton norm (full-precision) + separate fp4_quantize
        norm_triton = (
            RMSNorm(
                hidden_size, eps=eps, is_nvfp4=False, norm_before_gate=False, group_size=group_size
            )
            .to(device)
            .to(dtype)
        )
        norm_triton.weight.data.copy_(norm_cuda.weight.data)

        output_cuda_fp4 = norm_cuda(x, z=z)
        output_triton = norm_triton(x, z=z)

        assert isinstance(output_cuda_fp4, Fp4QuantizedTensor)
        assert isinstance(output_triton, torch.Tensor)

        # Quantize the Triton output with the same NVFP4 scheme
        fp4_separate, sf_separate = torch.ops.trtllm.fp4_quantize(
            output_triton.contiguous(),
            sf_scale,
            sf_vec_size,
            False,
            True,  # use_ue8m0=False, is_sf_swizzled_layout=True
        )

        # Compare FP4 packed values (byte-level)
        fp4_match_rate = (output_cuda_fp4.fp4_tensor == fp4_separate).float().mean().item()
        assert fp4_match_rate >= 0.99, f"FP4 packed values match rate {fp4_match_rate:.4f} < 0.99"

        # Compare scale factors: unswizzle with padded dimensions, then
        # slice the valid [batch_size, num_sf_cols] portion
        padded_rows = pad_up(batch_size, 128)
        num_sf_cols = ceil_div(hidden_size, sf_vec_size)
        padded_cols = pad_up(num_sf_cols, 4) * sf_vec_size

        cuda_sf_unswizzled = unswizzle_sf(
            output_cuda_fp4.scaling_factor, padded_rows, padded_cols, sf_vec_size
        )[:batch_size, :num_sf_cols]
        triton_sf_unswizzled = unswizzle_sf(sf_separate, padded_rows, padded_cols, sf_vec_size)[
            :batch_size, :num_sf_cols
        ]

        sf_match_rate = (cuda_sf_unswizzled == triton_sf_unswizzled).float().mean().item()
        assert sf_match_rate >= 0.99, f"Scale factor match rate {sf_match_rate:.4f} < 0.99"

    def test_triton_vs_reference(self):
        hidden_size = 2048
        batch_size = 4
        group_size = 1024
        device = "cuda"
        dtype = torch.float16
        eps = 1e-5

        torch.manual_seed(123)
        x = torch.randn(batch_size, hidden_size, device=device, dtype=dtype)
        z = torch.randn(batch_size, hidden_size, device=device, dtype=dtype)

        weight = torch.ones(hidden_size, device=device, dtype=dtype)
        output_ref = reference_rmsnorm_gated(
            x, weight, z, eps=eps, norm_before_gate=False, group_size=group_size
        )

        norm_triton = (
            RMSNorm(
                hidden_size, eps=eps, is_nvfp4=False, norm_before_gate=False, group_size=group_size
            )
            .to(device)
            .to(dtype)
        )
        norm_triton.weight.data.copy_(weight)
        output_triton = norm_triton(x, z=z)

        torch.testing.assert_close(output_triton, output_ref, rtol=1e-2, atol=1e-2)


@skip_no_cuda
@pytest.mark.no_xdist
def test_layer_norm_row_offset_past_int32():
    """(M - 1) * stride_row = 131087 * 16384 passes INT32_MAX: the last rows of
    X and Y are read and written at int64 offsets."""
    M, N = 131088, 16384
    free, _ = torch.cuda.mem_get_info()
    if free < 10e9:
        pytest.skip(f"needs 10 GB of free GPU memory, {free / 1e9:.1f} GB free")
    torch.manual_seed(0)
    x = torch.randn(M, N, dtype=torch.bfloat16, device="cuda")
    weight = torch.randn(N, dtype=torch.bfloat16, device="cuda")
    bias = torch.randn(N, dtype=torch.bfloat16, device="cuda")
    out, _, _ = layernorm_gated._layer_norm_fwd(x, weight, bias, 1e-6)
    expected = F.layer_norm(x[-4:].float(), (N,), weight.float(), bias.float(), 1e-6)
    torch.testing.assert_close(out[-4:].float(), expected, rtol=2e-2, atol=2e-2)
