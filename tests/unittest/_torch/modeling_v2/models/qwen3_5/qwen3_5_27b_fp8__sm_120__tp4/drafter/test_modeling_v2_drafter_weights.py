# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-rank sharding of the DFlash drafter loader: the four ranks' slices tile the checkpoint tensors exactly.

Runs on a small synthetic checkpoint (CPU) and, when the Qwen3.6-27B DFlash checkpoint is present
(``QWEN36_DFLASH_PATH``, default /models/Qwen3.6-27B-DFlash), on layers 0 and 4 of the real one.
"""

import json
import os

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_5_27b_fp8__sm_120__tp4.drafter import config as C
from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_5_27b_fp8__sm_120__tp4.drafter import weights as W

from ._synthetic import HF_CONFIG, checkpoint

CKPT = os.environ.get("QWEN36_DFLASH_PATH", "/models/Qwen3.6-27B-DFlash")
TP = 4


def _tiles(full, dims, per_rank):
    h, d = dims.hidden, dims.head_dim
    for l in range(dims.layers):
        p = f"layers.{l}."
        a = p + "self_attn."
        qkv = [r[a + "qkv_proj.weight"] for r in per_rank]
        qs, ks = dims.q_size, dims.kv_size
        assert torch.equal(torch.cat([x[:qs] for x in qkv]), full[a + "q_proj.weight"])
        assert torch.equal(torch.cat([x[qs : qs + ks] for x in qkv]), full[a + "k_proj.weight"])
        assert torch.equal(torch.cat([x[qs + ks :] for x in qkv]), full[a + "v_proj.weight"])
        assert torch.equal(torch.cat([r[a + "o_proj.weight"] for r in per_rank], dim=1), full[a + "o_proj.weight"])
        i = dims.inter_tp
        assert torch.equal(torch.cat([r[p + "mlp.gate_up_proj.weight"][:i] for r in per_rank]), full[p + "mlp.gate_proj.weight"])
        assert torch.equal(torch.cat([r[p + "mlp.gate_up_proj.weight"][i:] for r in per_rank]), full[p + "mlp.up_proj.weight"])
        assert torch.equal(torch.cat([r[p + "mlp.down_proj.weight"] for r in per_rank], dim=1), full[p + "mlp.down_proj.weight"])
        for name in ("input_layernorm", "post_attention_layernorm", "self_attn.q_norm", "self_attn.k_norm"):
            for r in per_rank:
                assert torch.equal(r[p + name + ".weight"], full[p + name + ".weight"])
    for r in per_rank:
        for name in ("fc.weight", "hidden_norm.weight", "norm.weight"):
            assert torch.equal(r[name], full[name])


def test_synthetic_tiles_the_checkpoint():
    full = checkpoint()
    dims = C.DrafterDims.from_config(HF_CONFIG, TP)
    per_rank = [W.load_rank_weights(W.DictReader(full), dims, r) for r in range(TP)]
    _tiles(full, dims, per_rank)


def test_manifest_matches_loaded_shapes():
    dims = C.DrafterDims.from_config(HF_CONFIG, 2)
    got = W.load_rank_weights(W.DictReader(checkpoint()), dims, 1)
    assert {k: (tuple(v.shape), v.dtype) for k, v in got.items()} == W.weight_manifest(dims)


def test_unread_checkpoint_tensor_is_refused():
    full = checkpoint()
    full["layers.0.self_attn.unknown.weight"] = torch.zeros(1, dtype=torch.bfloat16)
    dims = C.DrafterDims.from_config(HF_CONFIG, 1)
    with pytest.raises(ValueError, match="does not read"):
        W.load_rank_weights(W.DictReader(full), dims, 0)


def test_tp_that_does_not_split_is_refused():
    with pytest.raises(ValueError, match="does not split"):
        C.DrafterDims.from_config(HF_CONFIG, 8)  # 4 KV heads over 8 ranks


def test_layer_masks():
    dims = C.DrafterDims.from_config(HF_CONFIG, 1)
    assert dims.layer_windows == ((47, 47), (47, 47), (-1, -1))
    assert dims.layer_causal == (True, True, False)


@pytest.mark.skipif(not os.path.isfile(os.path.join(CKPT, "model.safetensors")), reason="DFlash checkpoint not found")
def test_real_checkpoint_dims_and_tiles():
    with open(os.path.join(CKPT, "config.json")) as f:
        cfg = json.load(f)
    dims = C.DrafterDims.from_config(cfg, TP)
    assert (dims.heads_tp, dims.kv_heads_tp, dims.inter_tp, dims.fc_in) == (8, 2, 4352, 25600)
    assert dims.target_layer_ids == (1, 16, 31, 46, 61) and dims.mask_token_id == 248070
    assert dims.layer_windows == ((2047, 2047),) * 4 + ((-1, -1),)
    reader = W.CheckpointReader(CKPT)
    ranks = [dict(W.iter_rank_weights(reader, dims, r)) for r in range(TP)]
    full = {k: reader.read(k) for k in reader.keys() if k.startswith(("layers.0.", "layers.4.")) or k in ("fc.weight", "hidden_norm.weight", "norm.weight")}
    one = C.DrafterDims.from_config({**cfg, "num_hidden_layers": 1, "layer_types": ["full_attention"]}, TP)
    del one
    for l in (0, 4):
        sub = {k: v for k, v in full.items() if k.startswith(f"layers.{l}.") or "." not in k.replace(".weight", "")}
        per = [{k: v for k, v in r.items() if k.startswith(f"layers.{l}.") or k in ("fc.weight", "hidden_norm.weight", "norm.weight")} for r in ranks]
        _tiles_layer(sub, dims, per, l)


def _tiles_layer(full, dims, per_rank, l):
    p = f"layers.{l}."
    a = p + "self_attn."
    qs, ks, i = dims.q_size, dims.kv_size, dims.inter_tp
    assert torch.equal(torch.cat([r[a + "qkv_proj.weight"][:qs] for r in per_rank]), full[a + "q_proj.weight"])
    assert torch.equal(torch.cat([r[a + "qkv_proj.weight"][qs : qs + ks] for r in per_rank]), full[a + "k_proj.weight"])
    assert torch.equal(torch.cat([r[a + "qkv_proj.weight"][qs + ks :] for r in per_rank]), full[a + "v_proj.weight"])
    assert torch.equal(torch.cat([r[a + "o_proj.weight"] for r in per_rank], dim=1), full[a + "o_proj.weight"])
    assert torch.equal(torch.cat([r[p + "mlp.gate_up_proj.weight"][:i] for r in per_rank]), full[p + "mlp.gate_proj.weight"])
    assert torch.equal(torch.cat([r[p + "mlp.gate_up_proj.weight"][i:] for r in per_rank]), full[p + "mlp.up_proj.weight"])
    assert torch.equal(torch.cat([r[p + "mlp.down_proj.weight"] for r in per_rank], dim=1), full[p + "mlp.down_proj.weight"])
