# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-rank sharding of the DFlash drafter loader: the four ranks' slices tile the checkpoint tensors exactly.

Runs on a small synthetic checkpoint (CPU) and, when the Qwen3.6-27B DFlash checkpoint is present
(``QWEN36_DFLASH_PATH``, else ``Qwen3.6-27B-DFlash`` under ``LLM_MODELS_ROOT``), on its first and
last layer.
"""

import json
import os

import pytest
import torch
from utils.llm_data import llm_models_root

from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_5_27b_fp8__sm_120__tp4.drafter import (
    config as C,
)
from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_5_27b_fp8__sm_120__tp4.drafter import (
    weights as W,
)

from ._synthetic import HF_CONFIG, checkpoint


def _checkpoint_path():
    """``QWEN36_DFLASH_PATH``, else the checkpoint under ``LLM_MODELS_ROOT``; None when neither is set."""
    override = os.environ.get("QWEN36_DFLASH_PATH")
    if override:
        return override
    root = llm_models_root()
    return None if root is None else str(root / "Qwen3.6-27B-DFlash")


CKPT = _checkpoint_path()
TP = 4
_GLOBAL = ("fc.weight", "hidden_norm.weight", "norm.weight")


def _tile_layer(full, dims, per_rank, li):
    p = f"layers.{li}."
    a = p + "self_attn."
    qs, ks, i = dims.q_size, dims.kv_size, dims.inter_tp
    cat = lambda t, dim=0: torch.cat(t, dim=dim)  # noqa: E731
    assert torch.equal(
        cat([r[a + "qkv_proj.weight"][:qs] for r in per_rank]), full[a + "q_proj.weight"]
    )
    assert torch.equal(
        cat([r[a + "qkv_proj.weight"][qs : qs + ks] for r in per_rank]), full[a + "k_proj.weight"]
    )
    assert torch.equal(
        cat([r[a + "qkv_proj.weight"][qs + ks :] for r in per_rank]), full[a + "v_proj.weight"]
    )
    assert torch.equal(
        cat([r[a + "o_proj.weight"] for r in per_rank], 1), full[a + "o_proj.weight"]
    )
    assert torch.equal(
        cat([r[p + "mlp.gate_up_proj.weight"][:i] for r in per_rank]),
        full[p + "mlp.gate_proj.weight"],
    )
    assert torch.equal(
        cat([r[p + "mlp.gate_up_proj.weight"][i:] for r in per_rank]),
        full[p + "mlp.up_proj.weight"],
    )
    assert torch.equal(
        cat([r[p + "mlp.down_proj.weight"] for r in per_rank], 1), full[p + "mlp.down_proj.weight"]
    )
    for name in (
        "input_layernorm",
        "post_attention_layernorm",
        "self_attn.q_norm",
        "self_attn.k_norm",
    ):
        for r in per_rank:
            assert torch.equal(r[p + name + ".weight"], full[p + name + ".weight"])


def test_synthetic_tiles_the_checkpoint():
    full = checkpoint()
    dims = C.DrafterDims.from_config(HF_CONFIG, TP)
    per_rank = [W.load_rank_weights(W.DictReader(full), dims, r) for r in range(TP)]
    for li in range(dims.layers):
        _tile_layer(full, dims, per_rank, li)
    for r in per_rank:
        for name in _GLOBAL:
            assert torch.equal(r[name], full[name])


def test_indexed_shards_load_like_the_in_memory_checkpoint(tmp_path):
    """Two safetensors shards and an index: every rank's slices equal those read from memory. A row-sliced
    (q_proj) and a column-sliced (o_proj) tensor sit in different files, so a wrong shard mapping or a wrong
    slice of either kind shows."""
    from safetensors.torch import save_file

    full = checkpoint()
    dims = C.DrafterDims.from_config(HF_CONFIG, TP)
    first = {k: v for k, v in full.items() if not k.endswith("o_proj.weight") and "mlp" not in k}
    second = {k: v for k, v in full.items() if k not in first}
    assert any(k.endswith("q_proj.weight") for k in first)
    assert any(k.endswith("o_proj.weight") for k in second)
    save_file(first, str(tmp_path / "model-00001-of-00002.safetensors"))
    save_file(second, str(tmp_path / "model-00002-of-00002.safetensors"))
    weight_map = {k: "model-00001-of-00002.safetensors" for k in first}
    weight_map.update({k: "model-00002-of-00002.safetensors" for k in second})
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    reader = W.CheckpointReader(str(tmp_path))
    assert set(reader.keys()) == set(full)
    for rank in range(TP):
        want = W.load_rank_weights(W.DictReader(full), dims, rank)
        got = W.load_rank_weights(reader, dims, rank)
        assert got.keys() == want.keys()
        for name in want:
            assert torch.equal(got[name], want[name]), (rank, name)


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


def _has_checkpoint() -> bool:
    """Either supported layout: one ``model.safetensors``, or an index with its shards."""
    if CKPT is None:
        return False
    return os.path.isfile(os.path.join(CKPT, "model.safetensors")) or os.path.isfile(
        os.path.join(CKPT, "model.safetensors.index.json")
    )


class _OnlyLayers:
    """A reader that serves layers 0 and 4 and an empty tensor for every other name, so a rank that is only
    compared on those layers does not read the rest of the checkpoint."""

    def __init__(self, reader):
        self._reader = reader

    def read(self, key, rows=None, cols=None):
        if key.startswith(("layers.0.", "layers.4.")):
            return self._reader.read(key, rows=rows, cols=cols)
        return torch.empty(0)


@pytest.mark.skipif(not _has_checkpoint(), reason="DFlash checkpoint not found")
def test_real_checkpoint_dims_and_tiles():
    with open(os.path.join(CKPT, "config.json")) as f:
        cfg = json.load(f)
    dims = C.DrafterDims.from_config(cfg, TP)
    assert (dims.heads_tp, dims.kv_heads_tp, dims.inter_tp, dims.fc_in) == (8, 2, 4352, 25600)
    assert dims.target_layer_ids == (1, 16, 31, 46, 61) and dims.mask_token_id == 248070
    assert dims.layer_windows == ((2047, 2047),) * 4 + ((-1, -1),)
    assert dims.layer_causal == (True,) * 4 + (False,)
    reader = W.CheckpointReader(CKPT)
    # Rank 0 loads every tensor for the manifest; the other ranks read only the two layers that are compared.
    per_rank = [dict(W.iter_rank_weights(reader, dims, 0))]
    per_rank += [dict(W.iter_rank_weights(_OnlyLayers(reader), dims, r)) for r in range(1, TP)]
    assert {k: (tuple(v.shape), v.dtype) for k, v in per_rank[0].items()} == W.weight_manifest(dims)
    full = {k: reader.read(k) for k in reader.keys() if k.startswith(("layers.0.", "layers.4."))}
    for li in (0, 4):
        _tile_layer(full, dims, per_rank, li)
