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

The kernels read the switch once per process. This process runs them with the switch unset, a child
process runs them on the same inputs with it set, and the test compares what they wrote: the context
append kernel (into an NVFP4 ``fp8rope`` record cache, for a fresh and a cached-prefix request) and
the generation kernel (into an unquantized cache, with and without MTP), each with BF16 and FP16
inputs, multiply the rotated RoPE part of Q and K by the mixing matrix and leave everything else
alone. For BF16 inputs the child also appends into an NVFP4 cache in the ``residual`` layout, and its
reader returns the mixed K.

The child also checks that the paths in ``REFUSALS`` refuse the switch, each naming what it refused
(the fused kv-norm kernels, which need the DeepSeek-V4 layout, are not run), and that MLA attention
still matches the references of ``test_attention_mla`` and of the DSA sparse MLA test, which know
nothing of the mixing. With the generation kernel pinned to the matrix, a context kernel that stored
K in another basis fails those references.
"""

import os
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Callable
from unittest import mock

import pytest
import torch
from utils.util import skip_pre_blackwell

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.backends.interface import AttentionBackend
    from tensorrt_llm._torch.attention.mla import MLA

LATENT_DIM = 512
ROPE_DIM = 64
NOPE_HEAD_DIM = 128
NUM_HEADS = 4
TOKENS_PER_BLOCK = 64
# A fresh context and one after cached tokens, each spanning several blocks.
CACHED_LENS = (0, TOKENS_PER_BLOCK + 1)
INPUT_LENS = (TOKENS_PER_BLOCK + 7, 2 * TOKENS_PER_BLOCK + 5)
# Generation: the tokens before the new ones, the first ending at a page boundary.
GEN_CACHED_LENS = (TOKENS_PER_BLOCK - 1, 2 * TOKENS_PER_BLOCK + 3)
GEN_TOKENS_PER_SEQ = (1, 4)
# Positions the RoPE table covers, enough for the append and the generation kernels.
ROPE_POSITIONS = max(GEN_CACHED_LENS) + max(GEN_TOKENS_PER_SEQ) + max(INPUT_LENS) + 1
# The input dtypes the mixing covers.
INPUT_DTYPES = {"BF16": torch.bfloat16, "FP16": torch.float16}
# The fp8rope record: 256 B of E2M1 NoPE, the 64 RoPE values as E4M3, then the 32 NoPE block scales.
RECORD_RESIDUAL_DIM = 2 * ROPE_DIM
RECORD_BYTES = (LATENT_DIM + ROPE_DIM + RECORD_RESIDUAL_DIM) // 2
RECORD_ROPE = slice(LATENT_DIM // 2, LATENT_DIM // 2 + ROPE_DIM)
# The residual layout: the RoPE part as a main and a residual E2M1 code, block scales in the scale pool.
RESIDUAL_LAYOUT_DIM = ROPE_DIM

SWITCH = "TRTLLM_MLA_ROPE_HADAMARD"
UNITTEST_ROOT = Path(__file__).resolve().parents[2]
# What each refusal of the child calls and a part of the message it has to raise.
REFUSALS = {
    "in-place MLA RoPE kernel": "in-place MLA RoPE kernel",
    "448 + 64 latent": "needs a 512 + 64 MLA latent",
    "FP32 inputs": "needs BF16 or FP16 MLA inputs",
    "generation with q_rope_applied": "generation RoPE kernel rotates both Q and K",
    "MLA on VANILLA": "MLA on the VanillaAttention attention backend",
    "MLA on FLASHINFER": "MLA on the FlashInferAttention attention backend",
    "MLA with the fp8_ds_mla cache": "MLA with the fp8_ds_mla KV cache",
    "dense FP4 MLA": "dense FP4 MLA",
    "mixed-precision cache with DSA, at load": "mixed_nvfp4_fp8 KV cache with dsa sparse attention",
    "mixed-precision high pool": "the high pool of a mixed-precision KV cache",
}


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


def _page_table(totals: list[int]) -> tuple[torch.Tensor, int]:
    """Block offsets of requests with ``totals`` tokens (pages handed out in reverse) and the page
    count of the pool, page 0 unused."""
    max_blocks = -(-max(totals) // TOKENS_PER_BLOCK)
    num_blocks = len(totals) * max_blocks + 1
    block_offsets = (
        torch.arange(1, num_blocks, dtype=torch.int32, device="cuda")
        .flip(0)
        .view(1, len(totals), 1, max_blocks)
        .repeat(1, 1, 2, 1)
    )
    return block_offsets, num_blocks


def _pool_row(block_offsets: torch.Tensor, request: int, position: int) -> int:
    """The row a token at ``position`` of ``request`` occupies in a pool, counted over all pages."""
    page = block_offsets[0, request, 0, position // TOKENS_PER_BLOCK].item()
    return page * TOKENS_PER_BLOCK + position % TOKENS_PER_BLOCK


def _cache_row(
    data: torch.Tensor, block_offsets: torch.Tensor, request: int, position: int
) -> torch.Tensor:
    """The row a token at ``position`` of ``request`` occupies in the pool ``data``."""
    return data.flatten(0, 1)[_pool_row(block_offsets, request, position)]


def _read_residual_rows(data: torch.Tensor, scales: torch.Tensor, rows: list[int]) -> torch.Tensor:
    """Pool rows ``rows`` of an NVFP4 cache in the ``residual`` layout, as its reader dequantizes them
    to E4M3: ``[len(rows), LATENT_DIM + ROPE_DIM]``."""
    num_pool_rows = data.shape[0] * data.shape[1]
    indices = torch.tensor(rows, dtype=torch.int32, device="cuda").view(-1, 1)
    out = torch.empty(
        (len(rows), 1, LATENT_DIM + ROPE_DIM), dtype=torch.float8_e4m3fn, device="cuda"
    )
    torch.ops.trtllm.nvfp4_mla_kv_cache_gather_direct(
        data.view(num_pool_rows, -1),
        scales.view(torch.float8_e4m3fn).view(num_pool_rows, -1),
        indices,
        out,
        torch.ones(1, dtype=torch.float32, device="cuda"),
        RESIDUAL_LAYOUT_DIM,
        num_pool_rows,
    )
    return out[:, 0]


def _append(
    q: torch.Tensor,
    latent: torch.Tensor,
    cos_sin: torch.Tensor,
    *,
    lora_size: int = LATENT_DIM,
    residual_dim: int | None = RECORD_RESIDUAL_DIM,
) -> dict[str, torch.Tensor]:
    """Run the context append kernel and return Q and the latent rows as it left them, and what the
    NVFP4 cache holds for the appended tokens: with ``RECORD_RESIDUAL_DIM`` the ``fp8rope`` records it
    wrote (``records``), with ``RESIDUAL_LAYOUT_DIM`` the ``residual`` layout rows as its reader
    returns them (``read``). With ``residual_dim=None`` the cache is unquantized, in the inputs'
    dtype."""
    from tensorrt_llm.quantization import QuantMode

    totals = [cached + new for cached, new in zip(CACHED_LENS, INPUT_LENS)]
    block_offsets, num_blocks = _page_table(totals)
    if residual_dim is not None:
        storage_dim = lora_size + ROPE_DIM + residual_dim
        data = torch.zeros(
            (num_blocks, TOKENS_PER_BLOCK, storage_dim // 2), dtype=torch.uint8, device="cuda"
        )
        scales = torch.zeros(
            (num_blocks, TOKENS_PER_BLOCK, storage_dim // 16), dtype=torch.uint8, device="cuda"
        )
        pools = [[data.data_ptr(), scales.data_ptr()], [0, 0]]
        quant = {
            "kv_scale_orig_quant": torch.tensor([1.0], dtype=torch.float32, device="cuda"),
            "residual_dim": residual_dim,
            "quant_mode": int(QuantMode.NVFP4_KV_CACHE),
        }
    else:
        data = torch.zeros(
            (num_blocks, TOKENS_PER_BLOCK, lora_size + ROPE_DIM), dtype=q.dtype, device="cuda"
        )
        scales = None
        pools = [[data.data_ptr(), 0], [0, 0]]
        quant = {"kv_scale_orig_quant": None, "residual_dim": 0, "quant_mode": 0}
    q_out, latent_out = q.clone(), latent.clone()
    torch.ops.trtllm.mla_rope_append_paged_kv_assign_q(
        q=q_out,
        latent_cache=latent_out,
        num_contexts=len(INPUT_LENS),
        cu_ctx_cached_kv_lens=torch.tensor(
            [0, CACHED_LENS[0], sum(CACHED_LENS)], dtype=torch.int64, device="cuda"
        ),
        cu_seq_lens=torch.tensor([0, totals[0], sum(totals)], dtype=torch.int64, device="cuda"),
        max_input_uncached_seq_len=max(INPUT_LENS),
        cos_sin_cache=cos_sin,
        head_num=NUM_HEADS,
        nope_size=NOPE_HEAD_DIM,
        rope_size=ROPE_DIM,
        lora_size=lora_size,
        kv_cache_block_offsets=block_offsets,
        host_kv_cache_pool_pointers=torch.tensor([pools], dtype=torch.int64),
        host_kv_cache_pool_mapping=torch.tensor([[0, 0]], dtype=torch.int32),
        layer_idx=0,
        tokens_per_block=TOKENS_PER_BLOCK,
        attention_window_size=max(totals),
        beam_width=1,
        **quant,
    )
    torch.cuda.synchronize()
    result = {"q": q_out.cpu(), "latent": latent_out.cpu()}
    appended = [
        (request, position)
        for request, (cached, total) in enumerate(zip(CACHED_LENS, totals))
        for position in range(cached, total)
    ]
    if residual_dim == RECORD_RESIDUAL_DIM:
        result["records"] = torch.stack(
            [_cache_row(data, block_offsets, *token) for token in appended]
        ).cpu()
    elif residual_dim == RESIDUAL_LAYOUT_DIM:
        assert scales is not None
        rows = [_pool_row(block_offsets, *token) for token in appended]
        result["read"] = _read_residual_rows(data, scales, rows).cpu()
    return result


def _generate(
    fused_q: torch.Tensor,
    q_pe: torch.Tensor,
    latent: torch.Tensor,
    cos_sin: torch.Tensor,
    tokens_per_seq: int,
    q_rope_applied: bool = False,
) -> dict[str, torch.Tensor]:
    """Run the generation kernel into an unquantized cache in the inputs' dtype: ``tokens_per_seq``
    new tokens for each request, after ``GEN_CACHED_LENS`` tokens. Returns fused_q as the kernel
    left it (the rotated Q in its tail) and the appended latent rows."""
    totals = [cached + tokens_per_seq for cached in GEN_CACHED_LENS]
    block_offsets, num_blocks = _page_table(totals)
    data = torch.zeros(
        (num_blocks, TOKENS_PER_BLOCK, LATENT_DIM + ROPE_DIM), dtype=latent.dtype, device="cuda"
    )
    num_seqs = len(GEN_CACHED_LENS)
    fused_q_out = fused_q.clone()
    torch.ops.trtllm.mla_rope_generation(
        fused_q=fused_q_out,
        q_pe=q_pe,
        latent_cache=latent,
        rotary_cos_sin=cos_sin,
        cu_q_seqlens=torch.empty(num_seqs + 1, dtype=torch.int32, device="cuda"),
        cu_kv_seqlens=torch.empty(num_seqs + 1, dtype=torch.int32, device="cuda"),
        fmha_scheduler_counter=torch.empty(1, dtype=torch.uint32, device="cuda"),
        mla_bmm1_scale=None,
        mla_bmm2_scale=None,
        quant_q_buffer=None,
        sequence_length=torch.tensor(totals, dtype=torch.int32, device="cuda"),
        host_past_key_value_lengths=torch.tensor(totals, dtype=torch.int32),
        host_context_lengths=torch.tensor(GEN_CACHED_LENS, dtype=torch.int32),
        num_contexts=0,
        kv_cache_block_offsets=block_offsets,
        host_kv_cache_pool_pointers=torch.tensor(
            [[[data.data_ptr(), 0], [0, 0]]], dtype=torch.int64
        ),
        host_kv_cache_pool_mapping=torch.tensor([[0, 0]], dtype=torch.int32),
        kv_scale_orig_quant=None,
        kv_scale_quant_orig=None,
        kv_cache_scale_orig_quant=None,
        out_scale=None,
        block_ids_per_seq=None,
        helix_tensor_params=[None, None],
        predicted_tokens_per_seq=tokens_per_seq,
        layer_idx=0,
        num_heads=NUM_HEADS,
        num_kv_heads=1,
        head_size=LATENT_DIM + ROPE_DIM,
        residual_dim=0,
        tokens_per_block=TOKENS_PER_BLOCK,
        attention_window_size=max(totals),
        beam_width=1,
        quant_mode=0,
        q_scaling=1.0,
        q_lora_rank=1536,
        kv_lora_rank=LATENT_DIM,
        qk_nope_head_dim=NOPE_HEAD_DIM,
        qk_rope_head_dim=ROPE_DIM,
        v_head_dim=LATENT_DIM,
        rope_append=True,
        q_rope_applied=q_rope_applied,
    )
    torch.cuda.synchronize()
    rows = [
        _cache_row(data, block_offsets, request, position)
        for request, total in enumerate(totals)
        for position in range(total - tokens_per_seq, total)
    ]
    return {"fused_q": fused_q_out.cpu(), "latent": torch.stack(rows).cpu()}


def _kernel_outputs(dtype: torch.dtype) -> dict:
    """What the append and generation kernels write for fixed ``dtype`` inputs, under this process's
    switch."""
    generator = torch.Generator(device="cuda").manual_seed(0)

    def randn(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, device="cuda", generator=generator, dtype=dtype)

    num_tokens = sum(INPUT_LENS)
    q = randn(num_tokens, NUM_HEADS * (NOPE_HEAD_DIM + ROPE_DIM))
    latent = randn(num_tokens, LATENT_DIM + ROPE_DIM)
    cos_sin = _rope_table(ROPE_POSITIONS)
    result = {"q_in": q.cpu(), "latent_in": latent.cpu(), **_append(q, latent, cos_sin)}
    for tokens_per_seq in GEN_TOKENS_PER_SEQ:
        rows = len(GEN_CACHED_LENS) * tokens_per_seq
        fused_q = randn(rows, NUM_HEADS, LATENT_DIM + ROPE_DIM)
        # A strided view of a packed Q, as the MLA module hands it over.
        q_pe = randn(rows, NUM_HEADS, NOPE_HEAD_DIM + ROPE_DIM)[..., NOPE_HEAD_DIM:]
        result[f"generation_{tokens_per_seq}"] = {
            "fused_q_in": fused_q.cpu(),
            **_generate(fused_q, q_pe, randn(rows, LATENT_DIM + ROPE_DIM), cos_sin, tokens_per_seq),
        }
    return result


def _mla_layer(
    attn_backend: str, kv_cache_dtype: str = "auto", fp4_kv_cache: bool = False
) -> "MLA":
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


def _mla_backend(kv_lora_rank: int, rope_append: bool) -> "AttentionBackend":
    """The TRTLLM generation backend of an MLA layer with a ``kv_lora_rank`` + 64 latent."""
    from tensorrt_llm._torch.attention.backends.interface import (
        PositionalEmbeddingParams,
        RopeParams,
    )
    from tensorrt_llm._torch.attention.backends.utils import create_attention
    from tensorrt_llm.functional import PositionEmbeddingType

    return create_attention(
        "TRTLLM",
        0,
        NUM_HEADS,
        head_dim=kv_lora_rank + ROPE_DIM,
        num_kv_heads=1,
        pos_embd_params=PositionalEmbeddingParams(
            type=PositionEmbeddingType.rope_gptj,
            rope=RopeParams(dim=ROPE_DIM, theta=10000.0, max_positions=1024),
        ),
        is_mla_enable=True,
        q_lora_rank=256,
        kv_lora_rank=kv_lora_rank,
        qk_nope_head_dim=NOPE_HEAD_DIM,
        qk_rope_head_dim=ROPE_DIM,
        v_head_dim=kv_lora_rank,
        rope_append=rope_append,
        dtype=torch.bfloat16,
    )


def _rejection(call: Callable[[], object]) -> str:
    """The error ``call`` raises, or "" when it runs."""
    try:
        call()
    except RuntimeError as error:
        return str(error)
    torch.cuda.synchronize()
    return ""


def _child(out_path: str) -> None:
    """With the switch set: the kernels' outputs, the refusals, and the reference comparisons."""
    from tensorrt_llm._torch.attention.mla_rope_hadamard import mla_rope_hadamard_enabled

    result = {"kernels": {name: _kernel_outputs(dtype) for name, dtype in INPUT_DTYPES.items()}}
    # The BF16 inputs of the kernel checks, appended into the residual layout and read back.
    bf16 = result["kernels"]["BF16"]
    result["residual_layout_read"] = _append(
        bf16["q_in"].cuda(),
        bf16["latent_in"].cuda(),
        _rope_table(ROPE_POSITIONS),
        residual_dim=RESIDUAL_LAYOUT_DIM,
    )["read"]
    # The kernels have read the switch; nothing reads the environment again.
    os.environ[SWITCH] = "0"
    mla_rope_hadamard_enabled.cache_clear()
    result["read_once"] = mla_rope_hadamard_enabled()

    from tensorrt_llm._torch.attention.backends.sparse.mixed_precision_high_rows import (
        store_mixed_precision_high_rows,
    )
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.pyexecutor.model_loader import validate_and_set_kv_cache_quant
    from tensorrt_llm.llmapi.llm_args import DeepSeekSparseAttentionConfig
    from tensorrt_llm.models.modeling_utils import QuantConfig

    num_tokens = sum(INPUT_LENS)
    generator = torch.Generator(device="cuda").manual_seed(1)
    q = torch.randn(
        num_tokens, NUM_HEADS * (NOPE_HEAD_DIM + ROPE_DIM), device="cuda", generator=generator
    ).to(torch.bfloat16)
    latent = torch.randn(num_tokens, LATENT_DIM + ROPE_DIM, device="cuda", generator=generator).to(
        torch.bfloat16
    )
    cos_sin = _rope_table(ROPE_POSITIONS)
    positions = torch.arange(num_tokens, dtype=torch.int32, device="cuda")
    rows = len(GEN_CACHED_LENS)
    calls = {
        "in-place MLA RoPE kernel": lambda: torch.ops.trtllm.mla_rope_inplace(
            data=q.view(num_tokens, NUM_HEADS, -1).clone(),
            position_ids=positions,
            cos_sin_cache=torch.zeros(num_tokens, 2, ROPE_DIM // 2, device="cuda"),
            num_heads=NUM_HEADS,
            nope_dim=NOPE_HEAD_DIM,
            rope_dim=ROPE_DIM,
            inverse=False,
            is_neox=False,
        ),
        "448 + 64 latent": lambda: _append(
            q, latent[:, ROPE_DIM:].contiguous(), cos_sin, lora_size=448
        ),
        "FP32 inputs": lambda: _append(q.float(), latent.float(), cos_sin, residual_dim=None),
        "generation with q_rope_applied": lambda: _generate(
            q.new_zeros(rows, NUM_HEADS, LATENT_DIM + ROPE_DIM),
            q.new_zeros(rows, NUM_HEADS, ROPE_DIM),
            latent[:rows],
            cos_sin,
            tokens_per_seq=1,
            q_rope_applied=True,
        ),
        "MLA on VANILLA": lambda: _mla_layer("VANILLA"),
        "MLA on FLASHINFER": lambda: _mla_layer("FLASHINFER"),
        "MLA with the fp8_ds_mla cache": lambda: _mla_layer("TRTLLM", "fp8_ds_mla"),
        "dense FP4 MLA": lambda: _mla_layer("TRTLLM", fp4_kv_cache=True).create_weights(),
        "mixed-precision cache with DSA, at load": lambda: validate_and_set_kv_cache_quant(
            ModelConfig(
                quant_config=QuantConfig(),
                sparse_attention_config=DeepSeekSparseAttentionConfig(index_head_dim=128),
            ),
            "mixed_nvfp4_fp8",
        ),
        "mixed-precision high pool": lambda: store_mixed_precision_high_rows(
            mock.Mock(), mock.Mock(), latent, positions, is_generation=True
        ),
    }
    assert calls.keys() == REFUSALS.keys()
    result["rejected"] = {what: _rejection(call) for what, call in calls.items()}
    # The layers the switch is meant for build, and their backends say they mix.
    result["accepted"] = _rejection(lambda: _mla_layer("TRTLLM"))
    result["backend_mixes"] = {
        (lora, rope_append): _mla_backend(lora, rope_append).supports_mla_rope_mixing()
        for lora, rope_append in ((LATENT_DIM, True), (448, False))
    }

    # Fresh context and generation (with and without MTP) of a full MLA layer against the
    # reference attention of test_attention_mla, with every KV cache dtype that test runs on this
    # GPU (FP8 where it does).
    from _torch.attention.test_attention_mla import (
        Scenario,
        kv_cache_dtype_list,
        test_attention_mla,
        tokens_per_block,
    )

    for kv_cache_dtype in kv_cache_dtype_list:
        for generation_seq_len_q in GEN_TOKENS_PER_SEQ:
            test_attention_mla(
                scenario=Scenario(
                    kv_cache_dtype=kv_cache_dtype, kv_cache_tokens_per_block=tokens_per_block
                ),
                context_sequence_lengths=[100, 300, 20, 10],
                generation_seq_len_q=generation_seq_len_q,
                num_generation_steps=10,
                v2_kv_cache=True,
            )
    # The DSA sparse MLA layer (context, then sparse generation with and without MTP) against its
    # golden, the Vanilla backend that rotates in Python, with BF16 and FP8 KV caches.
    from _torch.attention.sparse.dsa.test_dsa_sparse_mla import scenarios as dsa_scenarios
    from _torch.attention.sparse.dsa.test_dsa_sparse_mla import test_sparse_attention_mla

    for scenario in dsa_scenarios:
        for generation_seq_len_q in GEN_TOKENS_PER_SEQ:
            test_sparse_attention_mla(
                scenario=scenario,
                context_sequence_lengths=[160],
                sparse_topk=128,
                generation_seq_len_q=generation_seq_len_q,
                num_generation_steps=2,
            )
    torch.save(result, out_path)


def _run_child(out_path: Path) -> dict:
    """``_child`` in a process with the switch set; its results and its log."""
    env = dict(os.environ)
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


def _assert_mixed(on: torch.Tensor, off: torch.Tensor, what: str) -> None:
    """``on`` is ``off`` times the mixing matrix, up to 16-bit rounding, and differs from ``off``."""
    expected = off.double() @ mixing_matrix().T
    assert _relative(on - expected, expected) < 1e-2, what
    assert _relative(on.double() - off.double(), expected) > 0.5, f"{what}: not mixed"


def _check_kernels(off: dict, on: dict, inputs: str) -> None:
    """What the kernels wrote for ``inputs`` inputs without (``off``) and with (``on``) the switch:
    the rotated RoPE parts of Q and K are mixed, everything else is the same."""
    # The context append kernel: the NoPE parts and the NoPE half of the records are not touched.
    what = f"{inputs} inputs, append kernel"
    for key in ("q_in", "latent_in"):
        assert torch.equal(off[key], on[key]), f"{what}, {key}"
    q_off = off["q"].view(-1, NUM_HEADS, NOPE_HEAD_DIM + ROPE_DIM)
    q_on = on["q"].view(-1, NUM_HEADS, NOPE_HEAD_DIM + ROPE_DIM)
    assert torch.equal(q_on[..., :NOPE_HEAD_DIM], q_off[..., :NOPE_HEAD_DIM]), what
    assert torch.equal(on["latent"][:, :LATENT_DIM], off["latent"][:, :LATENT_DIM]), what
    rope_bytes = torch.zeros(RECORD_BYTES, dtype=torch.bool)
    rope_bytes[RECORD_ROPE] = True
    assert torch.equal(on["records"][:, ~rope_bytes], off["records"][:, ~rope_bytes]), what
    # The rotated RoPE parts of Q and K are multiplied by the mixing matrix.
    _assert_mixed(q_on[..., NOPE_HEAD_DIM:], q_off[..., NOPE_HEAD_DIM:], f"{what}, Q")
    _assert_mixed(on["latent"][:, LATENT_DIM:], off["latent"][:, LATENT_DIM:], f"{what}, K")
    # The record holds the E4M3 rounding of the K RoPE part the kernel returned.
    for result in (off, on):
        stored = result["records"][:, RECORD_ROPE].contiguous().view(torch.float8_e4m3fn)
        expected = result["latent"][:, LATENT_DIM:].float().to(torch.float8_e4m3fn)
        assert torch.equal(stored.float(), expected.float()), f"{what}, records"

    # The generation kernel: the rotated Q in fused_q's tail and the appended K are mixed, the
    # absorbed Q in fused_q's head and the latent NoPE part are not touched.
    for tokens_per_seq in GEN_TOKENS_PER_SEQ:
        gen_off, gen_on = off[f"generation_{tokens_per_seq}"], on[f"generation_{tokens_per_seq}"]
        what = f"{inputs} inputs, generation kernel, {tokens_per_seq} token(s) per sequence"
        assert torch.equal(gen_on["fused_q_in"], gen_off["fused_q_in"]), what
        for gen in (gen_off, gen_on):
            assert torch.equal(
                gen["fused_q"][..., :LATENT_DIM], gen["fused_q_in"][..., :LATENT_DIM]
            ), what
        assert torch.equal(gen_on["latent"][:, :LATENT_DIM], gen_off["latent"][:, :LATENT_DIM]), (
            what
        )
        _assert_mixed(
            gen_on["fused_q"][..., LATENT_DIM:], gen_off["fused_q"][..., LATENT_DIM:], f"{what}, Q"
        )
        _assert_mixed(
            gen_on["latent"][:, LATENT_DIM:], gen_off["latent"][:, LATENT_DIM:], f"{what}, K"
        )


def _check_residual_layout(off: dict, read: torch.Tensor) -> None:
    """The ``residual`` layout read of the BF16 inputs (``read``) holds the RoPE part of K that the
    kernel returned without the switch (``off``) times the mixing matrix, up to the NVFP4 and E4M3
    rounding."""
    what = "BF16 inputs, append kernel, residual layout"
    k_off = off["latent"][:, LATENT_DIM:].double()
    expected = (k_off @ mixing_matrix().T).float().to(torch.float8_e4m3fn).float()
    unmixed = k_off.float().to(torch.float8_e4m3fn).float()
    stored = read[:, LATENT_DIM:].float()
    # The main and residual E2M1 codes and the E4M3 read leave about 2.5% on N(0, 1) inputs; the
    # unmixed K is about 140% away.
    assert _relative(stored - expected, expected) < 0.06, what
    assert _relative(stored - unmixed, expected) > 0.5, f"{what}: not mixed"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@skip_pre_blackwell
def test_mla_rope_hadamard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tensorrt_llm._torch.attention.mla_rope_hadamard import mla_rope_hadamard_enabled

    if os.environ.get(SWITCH) is not None:
        pytest.skip(f"{SWITCH} is set in the test environment")
    off = {name: _kernel_outputs(dtype) for name, dtype in INPUT_DTYPES.items()}
    # Read once: setting the variable now changes nothing in this process.
    monkeypatch.setenv(SWITCH, "1")
    mla_rope_hadamard_enabled.cache_clear()
    assert not mla_rope_hadamard_enabled()
    monkeypatch.delenv(SWITCH)
    on = _run_child(tmp_path / "on.pt")
    assert "MLA RoPE mixing is on" in on["log"]
    assert on["read_once"], "the switch was read again after the environment changed"

    for inputs in INPUT_DTYPES:
        _check_kernels(off[inputs], on["kernels"][inputs], inputs)
    _check_residual_layout(off["BF16"], on["residual_layout_read"])

    # Every path that cannot mix refuses the switch and names what it refused.
    for what, fragment in REFUSALS.items():
        message = on["rejected"][what]
        assert SWITCH in message and fragment in message, f"{what}: {message!r}"
    assert on["accepted"] == "", on["accepted"]
    assert on["backend_mixes"] == {(LATENT_DIM, True): True, (448, False): False}


if __name__ == "__main__":
    _child(sys.argv[1])
