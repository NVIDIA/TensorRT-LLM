# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DFlash RoPE table vs the runtime position ceiling.

With max_ctx == max_position_embeddings the drafter reads positions up to
max_ctx + block_size - 1 (dflash_position_ceiling); the config-sized table must be
grown to the published ceiling, keeping every existing row bit for bit.
"""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.attention.backends.interface import RopeParams
from tensorrt_llm._torch.attention.rotary_embedding import RotaryEmbedding
from tensorrt_llm._torch.models.modeling_dflash import DFlashForCausalLM
from tensorrt_llm._torch.speculative.dflash import dflash_position_ceiling

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

HEAD_DIM = 64
MAX_POS = 1024
BLOCK = 8
DRAFT_LEN = 7


def _drafter(num_layers: int = 2) -> DFlashForCausalLM:
    """A DFlashForCausalLM shell holding only what the RoPE path reads."""
    params = RopeParams(dim=HEAD_DIM, theta=500000.0, max_positions=MAX_POS)
    shared = RotaryEmbedding(params, head_dim=HEAD_DIM, is_neox=True)
    layers = [
        SimpleNamespace(
            self_attn=SimpleNamespace(rotary_emb=shared, pos_embd_params=None, head_dim=HEAD_DIM)
        )
        for _ in range(num_layers)
    ]
    m = DFlashForCausalLM.__new__(DFlashForCausalLM)
    object.__setattr__(m, "model", SimpleNamespace(layers=layers))
    object.__setattr__(m, "config", SimpleNamespace(torch_dtype=torch.bfloat16))
    m._rope_initialized = False
    m._rotary_cos_sin = None
    m._cos_sin_cache_fp32 = None
    m._validate_uniform_rope = lambda: None
    return m


def test_ceiling_grows_table_exactly():
    m = _drafter()
    m._runtime_position_ceiling = dflash_position_ceiling(MAX_POS, BLOCK, DRAFT_LEN)
    assert m._runtime_position_ceiling == MAX_POS + BLOCK
    original = m.model.layers[0].self_attn.rotary_emb.rotary_cos_sin.clone()
    m._init_rope()
    table = m._rotary_cos_sin
    assert table.shape[0] == MAX_POS + BLOCK
    assert torch.equal(table[:MAX_POS], original)
    reference = RotaryEmbedding(
        RopeParams(dim=HEAD_DIM, theta=500000.0, max_positions=MAX_POS + BLOCK),
        head_dim=HEAD_DIM,
        is_neox=True,
    ).rotary_cos_sin
    assert torch.equal(table, reference.to(table.dtype))
    # Every layer that shared the old table now points at the grown one (no second copy kept).
    for layer in m.model.layers:
        assert layer.self_attn.rotary_emb.rotary_cos_sin is table
        assert layer.self_attn.rotary_emb.max_positions == MAX_POS + BLOCK
    # The positions that used to fall off the table now resolve.
    cos, sin = m._get_rope_cos_sin(torch.tensor([[MAX_POS + BLOCK - 1]], device="cuda"))
    torch.cuda.synchronize()
    assert cos.shape[-1] == HEAD_DIM // 2 and sin.shape[-1] == HEAD_DIM // 2


def test_no_ceiling_keeps_config_table():
    m = _drafter()
    m._runtime_position_ceiling = None
    m._init_rope()
    assert m._rotary_cos_sin.shape[0] == MAX_POS


def test_ceiling_raised_after_init_regrows_and_resets_fp32_cache():
    m = _drafter()
    m._runtime_position_ceiling = None
    m._init_rope()
    first = m._get_cos_sin_cache()
    assert first.shape[0] == MAX_POS
    m._runtime_position_ceiling = MAX_POS + 3 * BLOCK
    regrown = m._get_cos_sin_cache()
    assert regrown.shape[0] == MAX_POS + 3 * BLOCK
    assert torch.equal(regrown[:MAX_POS], first)
