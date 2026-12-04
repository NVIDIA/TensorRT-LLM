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
"""``TRTLLM_MLA_ROPE_HADAMARD=1``: the MLA RoPE kernels store the RoPE part of Q and K in a mixed basis.

The kernels read the switch once per process, so the kernel runs in two child processes on the same
inputs, one with the switch unset and one with it set, and this process compares what they wrote.
The child with the switch set also checks that every other place that applies the MLA RoPE rejects
the switch, and that MLA attention still matches the references of ``test_attention_mla`` and of the
DSA sparse MLA test, which know nothing of the mixing, with BF16 and FP8 KV caches.
"""

import os
import subprocess
import sys
from pathlib import Path
from unittest import mock

import pytest
import torch
from utils.util import skip_pre_blackwell

LATENT_DIM = 512
ROPE_DIM = 64
NOPE_HEAD_DIM = 128
NUM_HEADS = 4
TOKENS_PER_BLOCK = 64
# A fresh context and one after cached tokens, each spanning several blocks.
CACHED_LENS = (0, TOKENS_PER_BLOCK + 1)
INPUT_LENS = (TOKENS_PER_BLOCK + 7, 2 * TOKENS_PER_BLOCK + 5)
# The fp8rope record: 256 B of E2M1 NoPE, the 64 RoPE values as E4M3, then the 32 NoPE block scales.
RECORD_RESIDUAL_DIM = 2 * ROPE_DIM
RECORD_BYTES = (LATENT_DIM + ROPE_DIM + RECORD_RESIDUAL_DIM) // 2
RECORD_ROPE = slice(LATENT_DIM // 2, LATENT_DIM // 2 + ROPE_DIM)

SWITCH = "TRTLLM_MLA_ROPE_HADAMARD"
UNITTEST_ROOT = Path(__file__).resolve().parents[2]


def mixing_matrix() -> torch.Tensor:
    """The matrix the switch applies to the 64 rotated RoPE coordinates of a head (row vectors times
    its transpose): an 8 x 8 Hadamard matrix scaled by 1 / sqrt(8) over coordinates {j, j + 8, ...}."""
    index = range(8)
    hadamard = torch.tensor(
        [[(-1.0) ** bin(a & b).count("1") for b in index] for a in index], dtype=torch.float64
    )
    return torch.kron(hadamard, torch.eye(8, dtype=torch.float64)) / 8**0.5


def _rope_table(num_positions: int) -> torch.Tensor:
    """`[positions, ROPE_DIM, 2]` (cos, sin) of the GPT-J pairs; the kernels read the first half."""
    inv_freq = 10000.0 ** (-torch.arange(0, ROPE_DIM, 2, dtype=torch.float64) / ROPE_DIM)
    angles = torch.arange(num_positions, dtype=torch.float64)[:, None] * inv_freq
    table = torch.stack((angles.cos(), angles.sin()), dim=-1).repeat(1, 2, 1)
    return table.to(device="cuda", dtype=torch.float32).contiguous()


def _block_offsets() -> tuple[torch.Tensor, int, list[int]]:
    """The page table of the requests (pages handed out in reverse), the page count and the lengths."""
    totals = [cached + new for cached, new in zip(CACHED_LENS, INPUT_LENS)]
    max_blocks = -(-max(totals) // TOKENS_PER_BLOCK)
    num_blocks = len(INPUT_LENS) * max_blocks + 1
    block_offsets = (
        torch.arange(1, num_blocks, dtype=torch.int32, device="cuda")
        .flip(0)
        .view(1, len(INPUT_LENS), 1, max_blocks)
        .repeat(1, 1, 2, 1)
    )
    return block_offsets, num_blocks, totals


def _append(
    q: torch.Tensor, latent: torch.Tensor, cos_sin: torch.Tensor, lora_size: int = LATENT_DIM
) -> dict:
    """Run the context append kernel into an fp8rope NVFP4 record cache and return what it wrote."""
    from tensorrt_llm.quantization import QuantMode

    block_offsets, num_blocks, totals = _block_offsets()
    storage_dim = lora_size + ROPE_DIM + RECORD_RESIDUAL_DIM
    data = torch.zeros(
        (num_blocks, TOKENS_PER_BLOCK, storage_dim // 2), dtype=torch.uint8, device="cuda"
    )
    scales = torch.zeros(
        (num_blocks, TOKENS_PER_BLOCK, storage_dim // 16), dtype=torch.uint8, device="cuda"
    )
    q_out, latent_out = q.clone(), latent.clone()
    torch.ops.trtllm.mla_rope_append_paged_kv_assign_q(
        q_out,
        latent_out,
        len(INPUT_LENS),
        torch.tensor([0, CACHED_LENS[0], sum(CACHED_LENS)], dtype=torch.int64, device="cuda"),
        torch.tensor([0, totals[0], sum(totals)], dtype=torch.int64, device="cuda"),
        max(INPUT_LENS),
        cos_sin,
        NUM_HEADS,
        NOPE_HEAD_DIM,
        ROPE_DIM,
        lora_size,
        block_offsets,
        torch.tensor([[[data.data_ptr(), scales.data_ptr()], [0, 0]]], dtype=torch.int64),
        torch.tensor([[0, 0]], dtype=torch.int32),
        torch.tensor([1.0], dtype=torch.float32, device="cuda"),
        RECORD_RESIDUAL_DIM,
        0,
        TOKENS_PER_BLOCK,
        max(totals),
        1,
        int(QuantMode.NVFP4_KV_CACHE),
        None,
    )
    torch.cuda.synchronize()
    # The records of the appended tokens, in input order.
    offsets = block_offsets[0, :, 0].cpu()
    records = [
        data[offsets[request, position // TOKENS_PER_BLOCK], position % TOKENS_PER_BLOCK]
        for request, (cached, total) in enumerate(zip(CACHED_LENS, totals))
        for position in range(cached, total)
    ]
    return {"q": q_out.cpu(), "latent": latent_out.cpu(), "records": torch.stack(records).cpu()}


def _append_fp32(q: torch.Tensor, latent: torch.Tensor, cos_sin: torch.Tensor) -> None:
    """Run the context append kernel on FP32 inputs into an unquantized FP32 cache."""
    block_offsets, num_blocks, totals = _block_offsets()
    data = torch.zeros(
        (num_blocks, TOKENS_PER_BLOCK, LATENT_DIM + ROPE_DIM), dtype=torch.float32, device="cuda"
    )
    torch.ops.trtllm.mla_rope_append_paged_kv_assign_q(
        q.float(),
        latent.float(),
        len(INPUT_LENS),
        torch.tensor([0, CACHED_LENS[0], sum(CACHED_LENS)], dtype=torch.int64, device="cuda"),
        torch.tensor([0, totals[0], sum(totals)], dtype=torch.int64, device="cuda"),
        max(INPUT_LENS),
        cos_sin,
        NUM_HEADS,
        NOPE_HEAD_DIM,
        ROPE_DIM,
        LATENT_DIM,
        block_offsets,
        torch.tensor([[[data.data_ptr(), 0], [0, 0]]], dtype=torch.int64),
        torch.tensor([[0, 0]], dtype=torch.int32),
        None,
        0,
        0,
        TOKENS_PER_BLOCK,
        max(totals),
        1,
        0,
        None,
    )


def _mla_layer(attn_backend: str, kv_cache_dtype: str = "auto", fp4_kv_cache: bool = False):
    """A one-layer MLA module of a 512 + 64 latent, without weights, on ``attn_backend``."""
    from tensorrt_llm._torch.attention.backends.interface import (
        PositionalEmbeddingParams,
        RopeParams,
    )
    from tensorrt_llm._torch.attention.mla import MLA
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm.functional import PositionEmbeddingType
    from tensorrt_llm.models.modeling_utils import QuantConfig
    from tensorrt_llm.quantization.mode import QuantAlgo

    quant_config = QuantConfig(kv_cache_quant_algo=QuantAlgo.NVFP4 if fp4_kv_cache else None)
    config = ModelConfig(
        attn_backend=attn_backend, quant_config=quant_config, skip_create_weights_in_init=True
    )
    config.extra_attrs["kv_cache_dtype"] = kv_cache_dtype
    return MLA(
        hidden_size=1024,
        num_attention_heads=NUM_HEADS,
        num_key_value_heads=NUM_HEADS,
        qk_nope_head_dim=NOPE_HEAD_DIM,
        qk_rope_head_dim=ROPE_DIM,
        v_head_dim=NOPE_HEAD_DIM,
        q_lora_rank=256,
        kv_lora_rank=LATENT_DIM,
        predicted_tokens_per_seq=1,
        max_position_embeddings=1024,
        bias=False,
        pos_embd_params=PositionalEmbeddingParams(
            type=PositionEmbeddingType.rope_gptj,
            rope=RopeParams(dim=ROPE_DIM, theta=10000.0, max_positions=1024),
        ),
        layer_idx=0,
        dtype=torch.bfloat16,
        config=config,
    )


def _rejection(call) -> str:
    """The error ``call`` raises, or "" when it runs."""
    try:
        call()
    except RuntimeError as error:
        return str(error)
    torch.cuda.synchronize()
    return ""


def _child(out_path: str) -> None:
    """Run the kernels on fixed inputs and save their outputs (and, with the switch set, the checks
    that need it)."""
    num_tokens = sum(INPUT_LENS)
    generator = torch.Generator(device="cuda").manual_seed(0)
    q = torch.randn(
        num_tokens,
        NUM_HEADS * (NOPE_HEAD_DIM + ROPE_DIM),
        device="cuda",
        generator=generator,
        dtype=torch.bfloat16,
    )
    latent = torch.randn(
        num_tokens, LATENT_DIM + ROPE_DIM, device="cuda", generator=generator, dtype=torch.bfloat16
    )
    cos_sin = _rope_table(max(c + n for c, n in zip(CACHED_LENS, INPUT_LENS)))
    result = {"q_in": q.cpu(), "latent_in": latent.cpu(), **_append(q, latent, cos_sin)}
    if os.environ.get(SWITCH) == "1":
        positions = torch.arange(num_tokens, dtype=torch.int32, device="cuda")
        inplace_table = torch.zeros(num_tokens, 2, ROPE_DIM // 2, device="cuda")
        result["rejected"] = {
            "mla_rope_inplace": _rejection(
                lambda: torch.ops.trtllm.mla_rope_inplace(
                    q.view(num_tokens, NUM_HEADS, -1).clone(),
                    positions,
                    inplace_table,
                    NUM_HEADS,
                    NOPE_HEAD_DIM,
                    ROPE_DIM,
                    False,
                    False,
                )
            ),
            "448 + 64 latent": _rejection(
                lambda: _append(q, latent[:, ROPE_DIM:].contiguous(), cos_sin, lora_size=448)
            ),
            "FP32 inputs": _rejection(lambda: _append_fp32(q, latent, cos_sin)),
            # Backends that apply the MLA RoPE outside the mixing kernels.
            "VANILLA backend": _rejection(lambda: _mla_layer("VANILLA")),
            "FLASHINFER backend": _rejection(lambda: _mla_layer("FLASHINFER")),
            "fp8_ds_mla KV cache": _rejection(lambda: _mla_layer("TRTLLM", "fp8_ds_mla")),
            "dense FP4 MLA": _rejection(
                lambda: _mla_layer("TRTLLM", fp4_kv_cache=True).create_weights()
            ),
        }
        # The mixed-precision high pool rotates the generation tokens' k_pe itself.
        from tensorrt_llm._torch.attention.backends.sparse.mixed_precision_high_rows import (
            store_mixed_precision_high_rows,
        )

        result["rejected"]["mixed-precision high pool"] = _rejection(
            lambda: store_mixed_precision_high_rows(
                mock.Mock(), mock.Mock(), latent, positions, is_generation=True
            )
        )
        # Fresh context and generation (with and without MTP) of a full MLA layer against the
        # reference attention of test_attention_mla, which knows nothing of the mixing, with every
        # KV cache dtype that test runs on this GPU (FP8 where it runs it).
        from _torch.attention.test_attention_mla import (
            Scenario,
            kv_cache_dtype_list,
            test_attention_mla,
            tokens_per_block,
        )

        for kv_cache_dtype in kv_cache_dtype_list:
            for generation_seq_len_q in (1, 4):
                test_attention_mla(
                    Scenario(
                        kv_cache_dtype=kv_cache_dtype, kv_cache_tokens_per_block=tokens_per_block
                    ),
                    [100, 300, 20, 10],
                    generation_seq_len_q,
                    10,
                    True,
                )
        # The DSA sparse MLA layer (context, then sparse generation with and without MTP) against
        # its golden, the Vanilla backend that rotates in Python, with BF16 and FP8 KV caches.
        from _torch.attention.sparse.dsa.test_dsa_sparse_mla import scenarios as dsa_scenarios
        from _torch.attention.sparse.dsa.test_dsa_sparse_mla import test_sparse_attention_mla

        for scenario in dsa_scenarios:
            for generation_seq_len_q in (1, 4):
                test_sparse_attention_mla(scenario, [160], 128, generation_seq_len_q, 2)
    torch.save(result, out_path)


def _run_child(out_path: Path, switch: bool) -> dict:
    env = dict(os.environ)
    env.pop(SWITCH, None)
    if switch:
        env[SWITCH] = "1"
    env["TLLM_LOG_LEVEL"] = "INFO"
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(UNITTEST_ROOT), env.get("PYTHONPATH"))))
    process = subprocess.run(
        [sys.executable, __file__, str(out_path)],
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
    )
    assert process.returncode == 0, process.stdout[-4000:] + process.stderr[-4000:]
    result = torch.load(out_path)
    result["log"] = process.stdout + process.stderr
    return result


def _relative(error: torch.Tensor, reference: torch.Tensor) -> float:
    return float(error.double().norm() / reference.double().norm())


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "value, enabled",
    [(None, False), ("0", False), ("true", False), ("1", True)],
    ids=["unset", "0", "true", "1"],
)
def test_mla_rope_hadamard_switch_is_read_once(monkeypatch, value, enabled):
    """Only ``1`` turns the switch on, and later changes of the environment are not seen: the
    kernels keep the value they read first, so the Python checks must keep the same one."""
    from tensorrt_llm._torch.attention.mla_rope_hadamard import mla_rope_hadamard_enabled

    mla_rope_hadamard_enabled.cache_clear()
    try:
        if value is None:
            monkeypatch.delenv(SWITCH, raising=False)
        else:
            monkeypatch.setenv(SWITCH, value)
        assert mla_rope_hadamard_enabled() is enabled
        monkeypatch.setenv(SWITCH, "0" if enabled else "1")
        assert mla_rope_hadamard_enabled() is enabled
    finally:
        mla_rope_hadamard_enabled.cache_clear()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@skip_pre_blackwell
def test_mla_rope_hadamard(tmp_path):
    off = _run_child(tmp_path / "off.pt", switch=False)
    on = _run_child(tmp_path / "on.pt", switch=True)
    assert "MLA RoPE mixing is on" in on["log"]
    assert "MLA RoPE mixing is on" not in off["log"]
    for key in ("q_in", "latent_in"):
        assert torch.equal(off[key], on[key]), key

    matrix = mixing_matrix()
    q_off = off["q"].view(-1, NUM_HEADS, NOPE_HEAD_DIM + ROPE_DIM).double()
    q_on = on["q"].view(-1, NUM_HEADS, NOPE_HEAD_DIM + ROPE_DIM).double()
    k_off, k_on = off["latent"].double(), on["latent"].double()
    # The NoPE parts and the NoPE half of the records are not touched.
    assert torch.equal(q_on[..., :NOPE_HEAD_DIM], q_off[..., :NOPE_HEAD_DIM])
    assert torch.equal(k_on[:, :LATENT_DIM], k_off[:, :LATENT_DIM])
    rope_bytes = torch.zeros(RECORD_BYTES, dtype=torch.bool)
    rope_bytes[RECORD_ROPE] = True
    assert torch.equal(on["records"][:, ~rope_bytes], off["records"][:, ~rope_bytes])
    # The rotated RoPE parts of Q and K are multiplied by the mixing matrix, up to BF16 rounding.
    q_expected = q_off[..., NOPE_HEAD_DIM:] @ matrix.T
    k_expected = k_off[:, LATENT_DIM:] @ matrix.T
    assert _relative(q_on[..., NOPE_HEAD_DIM:] - q_expected, q_expected) < 1e-2
    assert _relative(k_on[:, LATENT_DIM:] - k_expected, k_expected) < 1e-2
    assert _relative(q_on[..., NOPE_HEAD_DIM:] - q_off[..., NOPE_HEAD_DIM:], q_expected) > 0.5
    # The record holds the E4M3 rounding of the K RoPE part the kernel returned.
    for result in (off, on):
        stored = result["records"][:, RECORD_ROPE].contiguous().view(torch.float8_e4m3fn)
        expected = result["latent"][:, LATENT_DIM:].float().to(torch.float8_e4m3fn)
        assert torch.equal(stored.float(), expected.float())

    for kernel, message in on["rejected"].items():
        assert SWITCH in message, f"{kernel} ran with {SWITCH}=1"


if __name__ == "__main__":
    _child(sys.argv[1])
