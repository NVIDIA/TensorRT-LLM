# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
from dataclasses import dataclass

import pytest
import torch
from utils.util import getSMVersion

from tensorrt_llm._torch.autotuner import (AutoTuner, AutoTunerProfilingCache,
                                           AutoTunerStatistics, autotune)
from tensorrt_llm.quantization.utils.fp4_utils import shuffle_matrix_a

# TODO: add test for fp4


def _isolate_autotuner_cache(monkeypatch: pytest.MonkeyPatch) -> AutoTuner:
    tuner = AutoTuner.get()
    monkeypatch.setattr(tuner, "profiling_cache", AutoTunerProfilingCache())
    monkeypatch.setattr(tuner, "_keys_profiled_in_process", set())
    monkeypatch.setattr(tuner, "_primed_cached_tactics", set())
    if hasattr(tuner, "_pool_build_keys"):
        monkeypatch.setattr(tuner, "_pool_build_keys", set())
    monkeypatch.setattr(tuner, "stats", AutoTunerStatistics())
    monkeypatch.setattr(tuner, "nvmmh_config", None)
    return tuner


@dataclass(frozen=True)
class BatchedGemmTestCase:
    b: int
    m: int
    n: int
    k: int
    dtype_c: torch.dtype
    low_latency: bool
    tile_size: int
    use_deep_seek_fp8: bool = False


def bmm_deep_seek_fp8_reference(
    B: int,
    M: int,
    N: int,
    K: int,
    a: torch.Tensor,
    b: torch.Tensor,
    dq_sf_a: torch.Tensor,
    dq_sf_b: torch.Tensor,
    tile_size: int,
) -> torch.Tensor:
    sf_a = dq_sf_a.reshape(K // tile_size, B,
                           M).permute(1, 2, 0).repeat_interleave(tile_size,
                                                                 dim=2)
    sf_b = dq_sf_b.repeat_interleave(tile_size,
                                     dim=1).repeat_interleave(tile_size, dim=2)
    return torch.bmm(a * sf_a, (b * sf_b).transpose(1, 2))


def fp8_bmm_reference(a_fp8: torch.Tensor, b_fp8: torch.Tensor,
                      dq_sf_a: torch.Tensor, dq_sf_b: torch.Tensor,
                      global_dq_a: torch.Tensor, global_dq_b: torch.Tensor,
                      dtype_c: torch.dtype,
                      use_deep_seek_fp8: bool) -> torch.Tensor:
    b, m, k = a_fp8.shape
    n = b_fp8.shape[1]
    quantization_tile_size = 128
    assert b_fp8.shape[2] == k
    assert k % quantization_tile_size == 0
    assert n % quantization_tile_size == 0

    a_fp8_host = a_fp8.clone().to(torch.float32).cpu()
    b_fp8_host = b_fp8.clone().to(torch.float32).cpu()

    if use_deep_seek_fp8:
        dq_sf_a_host = dq_sf_a.cpu()
        dq_sf_b_host = dq_sf_b.cpu()
        if dtype_c not in [torch.float16, torch.bfloat16, torch.float8_e4m3fn]:
            raise NotImplementedError

        c_fp32 = bmm_deep_seek_fp8_reference(
            b,
            m,
            n,
            k,
            a_fp8_host,
            b_fp8_host,
            dq_sf_a_host,
            dq_sf_b_host,
            quantization_tile_size,
        )
    else:
        scaling_factor_host = (global_dq_a.view(b, 1, 1) *
                               global_dq_b.view(b, 1, 1)).cpu()
        c_fp8fp8 = torch.bmm(a_fp8_host, b_fp8_host.transpose(1, 2))
        c_fp8fp8 *= scaling_factor_host
        c_fp32 = c_fp8fp8

    if dtype_c == torch.float8_e4m3fn:
        if use_deep_seek_fp8:
            return quant_ds_fp8(c_fp32, activations=True)
        else:
            return quant_fp8(c_fp32)
    return c_fp32


def quant_ds_fp8(x_fp32: torch.Tensor,
                 activations: bool) -> tuple[torch.Tensor, torch.Tensor]:
    # Get tensor dimensions
    b, m, k = x_fp32.shape
    assert k % 128 == 0
    E4M3_MAX = 448.0

    if activations:
        blocks = x_fp32.view(b, m, k // 128, 128)
        amax = blocks.abs().amax(dim=-1)  # (b, m, k // 128)
        scaled = blocks * (E4M3_MAX / amax.unsqueeze(-1))
        dq_sfs = (amax / E4M3_MAX).permute(2, 0, 1).contiguous()
        return scaled.view(b, m, k).to(torch.float8_e4m3fn), dq_sfs

    m_pad = (-m) % 128
    padded = (torch.nn.functional.pad(x_fp32,
                                      (0, 0, 0, m_pad)) if m_pad else x_fp32)
    num_m_blocks = padded.shape[1] // 128
    blocks = padded.view(b, num_m_blocks, 128, k // 128, 128)
    amax = blocks.abs().amax(dim=(2, 4))  # (b, num_m_blocks, k // 128)
    scaled = blocks * (E4M3_MAX / amax[:, :, None, :, None])
    x_fp8 = scaled.view(b, num_m_blocks * 128,
                        k)[:, :m, :].contiguous().to(torch.float8_e4m3fn)
    return x_fp8, (amax / E4M3_MAX).contiguous()


def quant_fp8(x_fp32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # Get batch size
    b = x_fp32.shape[0]
    amax = x_fp32.abs().amax(dim=(1, 2))

    # Calculate scales
    E4M3_MAX = 448.0
    scale = amax / E4M3_MAX

    # Scale and convert to fp8, broadcasting the scale across m,k dimensions
    x_fp8 = (x_fp32 / scale.view(b, 1, 1)).to(torch.float8_e4m3fn)

    return x_fp8, scale


_ALL_TEST_CASES = [
    pytest.param(
        BatchedGemmTestCase(b=4,
                            m=8,
                            n=256,
                            k=512,
                            dtype_c=torch.float8_e4m3fn,
                            use_deep_seek_fp8=False,
                            low_latency=True,
                            tile_size=8),
        id="num_batches_4_8x256x512_ll_e4m3_ts8",
    ),
    pytest.param(
        BatchedGemmTestCase(b=4,
                            m=128,
                            n=256,
                            k=512,
                            dtype_c=torch.float8_e4m3fn,
                            use_deep_seek_fp8=True,
                            low_latency=True,
                            tile_size=8),
        id="num_batches_4_128x256x512_ll_e4m3_ds_ts8",
    ),
    pytest.param(
        BatchedGemmTestCase(b=4,
                            m=128,
                            n=256,
                            k=512,
                            dtype_c=torch.bfloat16,
                            use_deep_seek_fp8=False,
                            low_latency=True,
                            tile_size=8),
        id="num_batches_4_128x256x512_ll_bf16_ts8",
    ),
    pytest.param(
        BatchedGemmTestCase(b=4,
                            m=128,
                            n=256,
                            k=512,
                            dtype_c=torch.bfloat16,
                            use_deep_seek_fp8=True,
                            low_latency=True,
                            tile_size=8),
        id="num_batches_4_128x256x512_ll_bf16_ds_ts8",
    ),
    pytest.param(
        BatchedGemmTestCase(b=4,
                            m=2,
                            n=128,
                            k=512,
                            dtype_c=torch.float8_e4m3fn,
                            use_deep_seek_fp8=True,
                            low_latency=True,
                            tile_size=8),
        id="num_batches_4_128x2x512_ll_e4m3_ds_ts8",
    ),
]

_AUTOTUNE_TEST_CASES = [
    _ALL_TEST_CASES[2],  # per-tensor FP8 -> BF16
    _ALL_TEST_CASES[3],  # DeepSeek block-scale FP8 -> BF16
]


@pytest.mark.skipif(
    getSMVersion() not in [100],
    reason=
    "The kernel is only supported with compute capability 100. Current compute capability is %d."
    % getSMVersion(),
)
class TestFP8BatchedGemmTRTLLMGen:

    def _run_case(self,
                  test_case: BatchedGemmTestCase,
                  *,
                  use_autotune: bool = False,
                  monkeypatch: pytest.MonkeyPatch | None = None) -> None:
        torch.random.manual_seed(42)

        b = test_case.b
        m = test_case.m
        n = test_case.n
        k = test_case.k
        use_deep_seek_fp8 = test_case.use_deep_seek_fp8
        dtype_c = test_case.dtype_c
        low_latency = test_case.low_latency
        tile_size = test_case.tile_size

        a_fp32 = torch.randn((b, m, k), device="cuda", dtype=torch.float32)
        b_fp32 = torch.randn((b, n, k), device="cuda", dtype=torch.float32)
        # Pad to the tile size. It is needed for the TRT-LLM Gen BMM input requirements.
        if m % tile_size:
            tiled_shape = ((m + tile_size - 1) // tile_size) * tile_size
            a_fp32 = torch.nn.functional.pad(a_fp32, (0, 0, 0, tiled_shape - m),
                                             "constant", 0)
        m_padded = ((m + tile_size - 1) // tile_size) * tile_size

        dq_sf_a = None
        dq_sf_b = None
        global_dq_a = None
        global_dq_b = None
        out_global_scaling_factor = None

        if use_deep_seek_fp8:
            a_fp8, dq_sf_a = quant_ds_fp8(a_fp32, activations=True)
            dq_sf_a = dq_sf_a.reshape(k // 128, -1).contiguous()
            b_fp8, dq_sf_b = quant_ds_fp8(b_fp32, activations=False)
            dq_sf_b = dq_sf_b.contiguous()
        else:
            a_fp8, global_dq_a = quant_fp8(a_fp32)
            b_fp8, global_dq_b = quant_fp8(b_fp32)
            out_global_scaling_factor = global_dq_a * global_dq_b

        # Compute reference batched matrix multiplication
        output = fp8_bmm_reference(a_fp8, b_fp8, dq_sf_a, dq_sf_b, global_dq_a,
                                   global_dq_b, dtype_c, use_deep_seek_fp8)

        c_dq_sf_ref = None
        if dtype_c == torch.float8_e4m3fn:
            if use_deep_seek_fp8:
                c_ref, c_dq_sf_ref = output
                c_dq_sf_ref = c_dq_sf_ref.reshape(n // 128, -1)
            else:
                c_ref, c_scale = output
                out_global_scaling_factor /= c_scale.cuda()
        else:
            c_ref = output

        epilogue_tile_m = 64 if use_deep_seek_fp8 else 128
        if low_latency and not use_deep_seek_fp8:
            b_fp8_shuffled = []
            for bi in range(b):
                b_fp8_shuffled.append(
                    shuffle_matrix_a(b_fp8[bi].view(torch.uint8).clone(),
                                     epilogue_tile_m))

            # Stack weights for all experts
            b_fp8 = torch.stack(b_fp8_shuffled).view(torch.float8_e4m3fn)

        if not use_deep_seek_fp8:
            out_global_scaling_factor = out_global_scaling_factor.contiguous(
            ).to(torch.float32)

        def call_op():
            return torch.ops.trtllm.fp8_batched_gemm_trtllmgen(
                a_fp8.contiguous(),
                b_fp8.contiguous(),
                tile_size=tile_size,
                epilogue_tile_m=epilogue_tile_m,
                use_deep_seek_fp8=use_deep_seek_fp8,
                low_latency=low_latency,
                out_dtype=dtype_c,
                dq_sfs_a=dq_sf_a,
                dq_sfs_b=dq_sf_b,
                scale_c=out_global_scaling_factor)

        if use_autotune:
            assert monkeypatch is not None
            tuner = _isolate_autotuner_cache(monkeypatch)
            with autotune(skip_dynamic_tuning_buckets=True):
                c_tuned, c_dq_sf_tuned = call_op()
            assert len(tuner.profiling_cache) > 0
            assert not any(tuner.stats.failed_profiling_count.values())
            c_actual, c_dq_sf = call_op()
            torch.testing.assert_close(c_actual, c_tuned, rtol=0, atol=0)
            if c_dq_sf is not None:
                torch.testing.assert_close(c_dq_sf,
                                           c_dq_sf_tuned,
                                           rtol=0,
                                           atol=0)
        else:
            c_actual, c_dq_sf = call_op()

        c_actual = c_actual.detach().cpu()
        c_ref = c_ref.detach().cpu()

        torch.testing.assert_close(c_actual.to(torch.float32)[:, :m],
                                   c_ref.to(torch.float32)[:, :m],
                                   atol=1e-2,
                                   rtol=1e-2)
        if use_deep_seek_fp8 and dtype_c == torch.float8_e4m3fn:
            c_dq_sf = c_dq_sf.detach().cpu()
            for bi in range(b):
                torch.testing.assert_close(
                    c_dq_sf[:,
                            bi * m_padded:bi * m_padded + m].to(torch.float32),
                    c_dq_sf_ref[:, bi * m_padded:bi * m_padded + m].to(
                        torch.float32),
                    atol=1e-2,
                    rtol=1e-2)

    @pytest.mark.parametrize("test_case", _ALL_TEST_CASES)
    def test_thop(self, test_case: BatchedGemmTestCase) -> None:
        self._run_case(test_case, use_autotune=False)

    @pytest.mark.parametrize("test_case", _AUTOTUNE_TEST_CASES)
    def test_autotuned_thop(self, test_case: BatchedGemmTestCase,
                            monkeypatch: pytest.MonkeyPatch) -> None:
        self._run_case(test_case, use_autotune=True, monkeypatch=monkeypatch)
