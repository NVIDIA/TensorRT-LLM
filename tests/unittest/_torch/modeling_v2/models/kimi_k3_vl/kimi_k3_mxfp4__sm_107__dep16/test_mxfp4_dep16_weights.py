# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the dep16 weight loader on small synthetic tensors: the safetensors slice reader, the MLA Q-A / KV-A
fusion and KV-B split, and the A_log padding check."""

from __future__ import annotations

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.kimi_k3_mxfp4__sm_107__dep16 import weights

pytestmark = pytest.mark.cpu_only

_HEADS, _NOPE, _V, _KV_LORA, _Q_LORA, _ROPE, _HIDDEN = 2, 3, 4, 5, 6, 2, 8
_KDA_HEADS, _KDA_HEAD_DIM = 4, 6


def _buffer(nbytes: int) -> torch.Tensor:
    return torch.empty(nbytes, dtype=torch.uint8)


def test_read_safetensors_slices(tmp_path):
    a = torch.arange(12, dtype=torch.float32).view(3, 4)
    b = -torch.arange(10, dtype=torch.float32)
    path = str(tmp_path / "shard.safetensors")
    # The file keeps same-dtype tensors in name order: the 2 MiB a_gap puts a and b in two read ranges.
    save_file({"a": a, "a_gap": torch.zeros(1 << 19), "b": b, "c": a.bfloat16()}, path)
    tensors = weights.read_safetensors_slices(path, ["b", "a", "missing"], _buffer)
    assert sorted(tensors) == ["a", "b"]
    torch.testing.assert_close(tensors["a"], a, rtol=0, atol=0)
    torch.testing.assert_close(tensors["b"], b, rtol=0, atol=0)

    save_file({"d": torch.zeros(2, dtype=torch.float64)}, path)
    assert weights.read_safetensors_slices(path, ["d"], _buffer) is None


def _llm() -> nn.Module:
    kda = nn.Module()
    kda.is_kda = True
    kda.linear_attn = nn.Module()
    kda.linear_attn.A_log = nn.Parameter(torch.empty(_KDA_HEADS), requires_grad=False)

    mixer = nn.Module()
    mixer.num_heads_tp = _HEADS
    mixer.qk_nope_head_dim = _NOPE
    mixer.v_head_dim = _V
    mixer.kv_lora_rank = _KV_LORA
    mixer.q_lora_rank = _Q_LORA
    mixer.qk_rope_head_dim = _ROPE
    mixer.hidden_size = _HIDDEN
    mixer.kv_a_proj_with_mqa = nn.Linear(_HIDDEN, _Q_LORA + _KV_LORA + _ROPE, bias=False)
    mixer.kv_b_proj = nn.Linear(_KV_LORA, _HEADS * (_NOPE + _V), bias=False)
    mixer.k_b_proj_trans = nn.Parameter(torch.empty(_HEADS, _KV_LORA, _NOPE), requires_grad=False)
    mixer.v_b_proj = nn.Parameter(torch.empty(_HEADS, _V, _KV_LORA), requires_grad=False)
    mla = nn.Module()
    mla.is_kda = False
    mla.self_attn = nn.Module()
    mla.self_attn.mixer = mixer

    llm = nn.Module()
    llm.model = nn.Module()
    llm.model.layers = nn.ModuleList([kda, mla])
    return llm


def _checkpoint(a_log: torch.Tensor) -> dict:
    return {
        "model.layers.0.self_attn.A_log": a_log,
        "model.layers.1.self_attn.q_a_proj.weight": torch.randn(_Q_LORA, _HIDDEN),
        "model.layers.1.self_attn.kv_a_proj_with_mqa.weight": torch.randn(
            _KV_LORA + _ROPE, _HIDDEN
        ),
        "model.layers.1.self_attn.kv_b_proj.weight": torch.randn(_HEADS * (_NOPE + _V), _KV_LORA),
    }


def _load(llm: nn.Module, ckpt: dict) -> None:
    name_map, expected_keys, _ = weights.checkpoint_name_plan(llm, "")
    assert expected_keys == set(ckpt)
    weights._load_trunk_params(llm, ckpt, weights.trunk_parameters(llm), name_map)


def test_mla_projections_and_padded_a_log():
    llm = _llm()
    a_log = torch.randn(_KDA_HEADS)
    ckpt = _checkpoint(torch.cat((a_log, torch.zeros(_KDA_HEAD_DIM - _KDA_HEADS))))
    _load(llm, ckpt)

    torch.testing.assert_close(llm.model.layers[0].linear_attn.A_log.data, a_log, rtol=0, atol=0)
    mixer = llm.model.layers[1].self_attn.mixer
    fused_a = torch.cat(
        (
            ckpt["model.layers.1.self_attn.q_a_proj.weight"],
            ckpt["model.layers.1.self_attn.kv_a_proj_with_mqa.weight"],
        )
    )
    torch.testing.assert_close(mixer.kv_a_proj_with_mqa.weight.data, fused_a, rtol=0, atol=0)

    # The checkpoint interleaves [K | V] rows per head; the runtime keeps [all K | all V].
    kv_b = ckpt["model.layers.1.self_attn.kv_b_proj.weight"].view(_HEADS, _NOPE + _V, _KV_LORA)
    k, v = kv_b[:, :_NOPE], kv_b[:, _NOPE:]
    expected = torch.cat((k.reshape(-1, _KV_LORA), v.reshape(-1, _KV_LORA)))
    torch.testing.assert_close(mixer.kv_b_proj.weight.data, expected, rtol=0, atol=0)
    torch.testing.assert_close(mixer.k_b_proj_trans.data, k.transpose(1, 2), rtol=0, atol=0)
    torch.testing.assert_close(mixer.v_b_proj.data, v, rtol=0, atol=0)
    assert mixer.v_b_proj.data_ptr() == mixer.kv_b_proj.weight[_HEADS * _NOPE :].data_ptr()


@pytest.mark.parametrize(
    "a_log, reason",
    [
        (torch.tensor([1.0, 2.0, 3.0, 4.0, 0.0, 5.0]), "zero padding"),
        (torch.ones(_KDA_HEADS - 1), "< param"),
    ],
    ids=["nonzero tail", "short"],
)
def test_a_log_padding_rejects(a_log, reason):
    with pytest.raises(ValueError, match=reason):
        _load(_llm(), _checkpoint(a_log))


def test_mla_projection_shapes_are_checked():
    ckpt = _checkpoint(torch.zeros(_KDA_HEADS))
    ckpt["model.layers.1.self_attn.q_a_proj.weight"] = torch.randn(_Q_LORA + 1, _HIDDEN)
    with pytest.raises(ValueError, match="Q-A/KV-A shapes"):
        _load(_llm(), ckpt)
