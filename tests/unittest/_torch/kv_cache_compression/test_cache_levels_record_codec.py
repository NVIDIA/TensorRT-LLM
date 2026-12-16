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
"""The page formats of the low-precision GPU level, byte for byte: GLM-5.2's 352-byte record of a 576-byte FP8
latent and DeepSeek-V4's 288-byte record of a 512-byte FP8 compressed row hold main's NVFP4 quantization
(``fp4_quantize``, global scale 1) of the FP8 values; they decode to the E4M3 value of each NVFP4 value, which a
numpy reference computes here from the documented layout alone."""

import numpy as np
import pytest
import torch
from _torch.pyexecutor.kv_cache.cache_levels_helpers import encode_dsv4_records, encode_records

import tensorrt_llm  # noqa: F401  (registers torch.ops.trtllm)
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.read import records

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10,
    reason="main's NVFP4 kernels need an SM100-family GPU",
)

E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def e4m3_to_float(code: np.ndarray) -> np.ndarray:
    code = code.astype(np.int64)
    exponent, mantissa = (code >> 3) & 0xF, code & 0x7
    magnitude = np.where(
        exponent == 0, mantissa / 512.0, (1.0 + mantissa / 8.0) * np.exp2(exponent - 7.0)
    )
    return np.where(code & 0x80, -magnitude, magnitude)


def float_to_e4m3(value: np.ndarray) -> np.ndarray:
    """Nearest E4M3 byte, ties to the even mantissa, saturating at 448; keeps the sign of zero."""
    value = np.asarray(value, dtype=np.float64)
    magnitude = np.abs(value)
    code = np.zeros(value.shape, dtype=np.int64)
    small = magnitude < 2.0**-6
    code[small] = np.rint(magnitude[small] * 512.0).astype(np.int64)
    mantissa, exponent = np.frexp(magnitude[~small])
    field = np.rint((mantissa * 2.0 - 1.0) * 8.0).astype(np.int64)
    code[~small] = np.minimum(((exponent.astype(np.int64) + 6) << 3) + field, 0x7E)
    return (code | (np.signbit(value).astype(np.int64) << 7)).astype(np.uint8)


def dequantize(packed: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """E2M1 pairs ``[rows, k / 2]`` (low nibble first) and E4M3 scales ``[rows, k / 16]`` -> FP8 bytes ``[rows, k]``."""
    nibbles = np.stack([packed & 0xF, packed >> 4], axis=-1).reshape(
        packed.shape[0], scales.shape[1], 16
    )
    values = np.where(nibbles & 8, -E2M1[nibbles & 7], E2M1[nibbles & 7])
    return float_to_e4m3(values * e4m3_to_float(scales)[..., None]).reshape(packed.shape[0], -1)


def random_fp8_rows(rows: int, width: int, seed: int) -> torch.Tensor:
    """FP8 rows whose blocks of 16 span most of the E4M3 range (no block scale rounds to 0; that case is tested on
    its own), without negative zeros and NaN codes."""
    rng = np.random.default_rng(seed)
    values = rng.standard_normal((rows, width // 16, 16)) * np.exp2(
        rng.uniform(-4.0, 7.0, (rows, width // 16, 1))
    )
    codes = float_to_e4m3(values).reshape(rows, width)
    codes[codes == 0x80] = 0
    return torch.from_numpy(codes).cuda()


def latent_rows(rows: int, seed: int) -> torch.Tensor:
    """GLM-5.2 latents ``[rows, 576]``: 512 NoPE values and 64 RoPE bytes."""
    return torch.cat([random_fp8_rows(rows, 512, seed), random_fp8_rows(rows, 64, seed + 100)], 1)


def mains_nvfp4(rows: torch.Tensor) -> tuple:
    """Main's NVFP4 quantizer on the exact BF16 values of FP8 rows: (packed E2M1 bytes, E4M3 block scales)."""
    packed, scales = torch.ops.trtllm.fp4_quantize(
        rows.view(torch.float8_e4m3fn).to(torch.bfloat16),
        torch.ones(1, dtype=torch.float32, device=rows.device),
        16,
        False,
        False,
    )
    return packed.view(torch.uint8).view(rows.shape[0], -1), scales.view(torch.uint8).view(
        rows.shape[0], -1
    )


def test_a_glm52_record_is_mains_nvfp4_of_the_nope_part_and_keeps_the_rope_bytes():
    latent = latent_rows(256, 1)
    record = encode_records(latent)
    assert record.shape == (256, records.RECORD_BYTES) == (256, 352)
    packed, scales = mains_nvfp4(latent[:, :512].contiguous())
    assert torch.equal(record[:, :256], packed)
    assert torch.equal(record[:, 256:320], latent[:, 512:])  # the RoPE part passes unchanged
    # The scale of block b is at byte 8 * (b % 4) + b // 4 of the scale part.
    order = [8 * (b % 4) + b // 4 for b in range(32)]
    assert torch.equal(record[:, 320:][:, order], scales[:, :32])


def test_a_glm52_record_decodes_to_the_e4m3_of_its_nvfp4_values():
    latent = latent_rows(512, 2)
    record = encode_records(latent)
    decoded = records.decode_records(record).cpu().numpy()
    host = record.cpu().numpy()
    order = [8 * (b % 4) + b // 4 for b in range(32)]
    assert np.array_equal(decoded[:, :512], dequantize(host[:, :256], host[:, 320:][:, order]))
    assert np.array_equal(decoded[:, 512:], host[:, 256:320])


def test_a_deepseek_v4_record_is_mains_nvfp4_of_the_row():
    rows = random_fp8_rows(256, 512, 3)
    record = encode_dsv4_records(rows)
    assert record.shape == (256, records.DSV4_RECORD_BYTES) == (256, 288)
    packed, scales = mains_nvfp4(rows)
    assert torch.equal(record[:, :256], packed) and torch.equal(record[:, 256:], scales[:, :32])
    host = record.cpu().numpy()
    assert np.array_equal(
        records.decode_dsv4_records(record).cpu().numpy(), dequantize(host[:, :256], host[:, 256:])
    )


def test_zero_negative_zero_and_nan_codes_are_stored_as_zero():
    rows = random_fp8_rows(4, 512, 5)
    rows[0] = 0x00
    rows[1] = 0x80  # negative zeros
    rows[2, :16] = 0x7F  # a NaN code in a block of its own
    rows[3, :16] = (
        0x01  # the smallest subnormal: the block scale rounds to 0, the block reads back as zeros
    )
    decoded = records.decode_dsv4_records(encode_dsv4_records(rows)).cpu().numpy()
    assert (decoded[0] == 0).all() and (decoded[1] == 0).all()
    assert (decoded[2, :16] == 0).all() and (decoded[3, :16] == 0).all()
    assert np.array_equal(
        decoded[2, 16:], dequantize(*[x.cpu().numpy() for x in mains_nvfp4(rows[2:3])])[0, 16:]
    )
