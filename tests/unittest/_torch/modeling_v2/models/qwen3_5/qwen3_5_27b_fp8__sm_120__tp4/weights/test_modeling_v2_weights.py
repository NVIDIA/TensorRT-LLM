# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-rank sharding of the Qwen3.6-27B-FP8 weight loader.

Layers 0 (Gated-DeltaNet), 3 (full attention), the MTP layer and the global tensors are
reconstructed for all four ranks, each test loading only the layer or the globals it inspects (the
2.5 GiB embedding table is read once per test, not per rank and per case); the ranks' slices must tile the
checkpoint tensors exactly. Set ``QWEN36_FP8_FULL_LOAD=1`` (with a CUDA device) to also load every
layer for rank 0 (about 9 GB on the GPU).
"""

import dataclasses
import itertools
import json
import os

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_5_27b_fp8__sm_120__tp4 import weights as W
from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_5_27b_fp8__sm_120__tp4.ops.gemm import (
    fp8_block_scale_mm as fp8mm,
)
from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_5_27b_fp8__sm_120__tp4.options import (
    Sm120Tp4Options,
)

CKPT = os.environ.get("QWEN36_FP8_PATH", "/models/Qwen3.6-27B-FP8")
TP = 4
_LM = "model.language_model"


@pytest.fixture(scope="module")
def reader():
    if not os.path.isfile(os.path.join(CKPT, "model.safetensors.index.json")):
        pytest.skip("Qwen3.6-27B-FP8 checkpoint not found")
    return W.CheckpointReader(CKPT)


@pytest.fixture(scope="module")
def dims(reader):
    with open(os.path.join(CKPT, "config.json")) as f:
        cfg = json.load(f)
    return W.Qwen35Dims.from_config(cfg, TP)


def _small(dims):
    """Layers 0..3: three Gated-DeltaNet layers and one full-attention layer."""
    assert dims.is_attn[:4] == (False, False, False, True)
    return dataclasses.replace(dims, num_layers=4, is_attn=dims.is_attn[:4])


def _layer_ranks(reader, dims, layer, options, finalize=False, mtp=False):
    """The weights of one layer (or the MTP layer) for all four ranks: nothing else is read."""
    ckpt = "mtp.layers.0" if mtp else f"{_LM}.layers.{layer}"
    out = "mtp.layers.0" if mtp else f"layers.{layer}"
    is_attn = True if mtp else dims.is_attn[layer]
    return [
        dict(
            W._layer_weights(
                W._Tracked(reader), dims, ckpt, out, is_attn, r, options, DEV, finalize
            )
        )
        for r in range(TP)
    ]


def _globals(reader, dims, rank):
    """``embed_tokens``, ``norm`` and ``lm_head`` of ``rank``: the first three tensors the loader yields."""
    return dict(
        itertools.islice(
            W.iter_rank_weights(
                reader, _small(dims), rank, Sm120Tp4Options(keep_fp8_qkvz=False), DEV, True, False
            ),
            3,
        )
    )


DEV = "cuda" if torch.cuda.is_available() else "cpu"


def _cat(ranks, name, dim=0):
    return torch.cat([r[name].cpu() for r in ranks], dim=dim)


def _full(reader, key, **kw):
    return reader.read(key, **kw)


def _same(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype, (a.shape, b.shape, a.dtype, b.dtype)
    assert torch.equal(
        a.view(torch.uint8) if a.dtype == W.e4m3 else a,
        b.view(torch.uint8) if b.dtype == W.e4m3 else b,
    )


def _fp8_tiles(reader, ranks, name, ckpt_keys, dim):
    """`name` of every rank, concatenated along `dim`, equals the checkpoint's `ckpt_keys`
    tensors (weight and scale; scale in fp32) concatenated per rank in order."""
    w = _cat(ranks, f"{name}.weight", dim)
    s = _cat(ranks, f"{name}.weight_scale", dim)
    return w, s


def test_global_tensors(reader, dims):
    heads = []
    table = _full(reader, f"{_LM}.embed_tokens.weight")
    for rank in range(TP):
        g = _globals(reader, dims, rank)
        # vocab-sharded like the LM head: rank r owns ids [r * vocab / tp, (r + 1) * vocab / tp)
        assert g["embed_tokens.weight"].shape == (dims.vocab // TP, dims.hidden)
        _same(
            g["embed_tokens.weight"].cpu(),
            table[rank * dims.vocab_r : (rank + 1) * dims.vocab_r],
        )
        if rank == 3:
            _same(g["norm.weight"].cpu(), _full(reader, f"{_LM}.norm.weight"))
        assert g["lm_head.weight"].shape == (dims.vocab // TP, dims.hidden)
        heads.append(g["lm_head.weight"].cpu())
        del g
    _same(torch.cat(heads), _full(reader, "lm_head.weight"))


@pytest.mark.parametrize("layer", [0, 3])
def test_mlp_tiles_checkpoint(reader, dims, layer):
    ranks = _layer_ranks(reader, dims, layer, Sm120Tp4Options(keep_fp8_qkvz=False))
    p, n = f"{_LM}.layers.{layer}.mlp", dims.inter_r
    # Each rank holds [gate_r ; up_r]; collect the gate and up halves across ranks.
    gate = torch.cat([r[f"layers.{layer}.mlp.gate_up.weight"][:n].cpu() for r in ranks])
    up = torch.cat([r[f"layers.{layer}.mlp.gate_up.weight"][n:].cpu() for r in ranks])
    _same(gate, _full(reader, f"{p}.gate_proj.weight"))
    _same(up, _full(reader, f"{p}.up_proj.weight"))
    sg = torch.cat([r[f"layers.{layer}.mlp.gate_up.weight_scale"][: n // 128].cpu() for r in ranks])
    su = torch.cat([r[f"layers.{layer}.mlp.gate_up.weight_scale"][n // 128 :].cpu() for r in ranks])
    assert torch.equal(sg, _full(reader, f"{p}.gate_proj.weight_scale_inv").float())
    assert torch.equal(su, _full(reader, f"{p}.up_proj.weight_scale_inv").float())
    _same(_cat(ranks, f"layers.{layer}.mlp.down.weight", 1), _full(reader, f"{p}.down_proj.weight"))
    assert torch.equal(
        _cat(ranks, f"layers.{layer}.mlp.down.weight_scale", 1),
        _full(reader, f"{p}.down_proj.weight_scale_inv").float(),
    )


def test_gdn_layer_tiles_checkpoint(reader, dims):
    d = dims
    # keep_fp8_qkvz: the FP8 bytes and fp32 block scales of [q ; k ; v ; z] tile the checkpoint.
    ranks = _layer_ranks(reader, dims, 0, Sm120Tp4Options(keep_fp8_qkvz=True))
    la = f"{_LM}.layers.0.linear_attn"
    base = "layers.0.linear_attn"
    parts = {"q": (0, d.lk), "k": (d.lk, d.lk), "v": (2 * d.lk, d.lv), "z": (2 * d.lk + d.lv, d.lv)}
    got = {
        k: (
            torch.cat([r[f"{base}.in_proj_qkvz.weight"][o : o + n].cpu() for r in ranks]),
            torch.cat(
                [
                    r[f"{base}.in_proj_qkvz.weight_scale"][o // 128 : (o + n) // 128].cpu()
                    for r in ranks
                ]
            ),
        )
        for k, (o, n) in parts.items()
    }
    qkv_w = _full(reader, f"{la}.in_proj_qkv.weight")
    qkv_s = _full(reader, f"{la}.in_proj_qkv.weight_scale_inv").float()
    fk, fv = d.lin_k_heads * d.lin_k_dim, d.lin_v_heads * d.lin_v_dim
    for k, lo, hi in (("q", 0, fk), ("k", fk, 2 * fk), ("v", 2 * fk, 2 * fk + fv)):
        _same(got[k][0], qkv_w[lo:hi])
        assert torch.equal(got[k][1], qkv_s[lo // 128 : hi // 128])
    _same(got["z"][0], _full(reader, f"{la}.in_proj_z.weight"))
    assert torch.equal(got["z"][1], _full(reader, f"{la}.in_proj_z.weight_scale_inv").float())

    # conv1d rows [q ; k ; v] per rank tile conv1d.
    conv = _full(reader, f"{la}.conv1d.weight")
    for k, lo, hi in (("q", 0, fk), ("k", fk, 2 * fk), ("v", 2 * fk, 2 * fk + fv)):
        o, n = {"q": (0, d.lk), "k": (d.lk, d.lk), "v": (2 * d.lk, d.lv)}[k]
        _same(torch.cat([r[f"{base}.conv1d.weight"][o : o + n].cpu() for r in ranks]), conv[lo:hi])

    # in_proj_ba rows [b ; a], A_log, dt_bias split by value head.
    h = d.vheads
    _same(
        torch.cat([r[f"{base}.in_proj_ba.weight"][:h].cpu() for r in ranks]),
        _full(reader, f"{la}.in_proj_b.weight"),
    )
    _same(
        torch.cat([r[f"{base}.in_proj_ba.weight"][h:].cpu() for r in ranks]),
        _full(reader, f"{la}.in_proj_a.weight"),
    )
    _same(_cat(ranks, f"{base}.A_log"), _full(reader, f"{la}.A_log"))
    _same(_cat(ranks, f"{base}.dt_bias"), _full(reader, f"{la}.dt_bias"))
    _same(ranks[2][f"{base}.norm.weight"].cpu(), _full(reader, f"{la}.norm.weight"))
    _same(_cat(ranks, f"{base}.out_proj.weight", 1), _full(reader, f"{la}.out_proj.weight"))
    assert torch.equal(
        _cat(ranks, f"{base}.out_proj.weight_scale", 1),
        _full(reader, f"{la}.out_proj.weight_scale_inv").float(),
    )


def _block_dequant(weight, scale, block=128):
    """fp32 ``weight * scale`` block by block, written out directly (independent of the loader's helper)."""
    out = torch.empty(weight.shape, dtype=torch.float32)
    for i in range(scale.shape[0]):
        for j in range(scale.shape[1]):
            rows, cols = slice(i * block, (i + 1) * block), slice(j * block, (j + 1) * block)
            out[rows, cols] = weight[rows, cols].float() * scale[i, j]
    return out


def test_qkvz_without_keep_fp8_is_bf16_dequant(reader, dims):
    """Rank 1's default (bf16) in_proj_qkvz is [q; k; v; z], each the dequantized checkpoint slice."""
    d = dims
    rank1 = _layer_ranks(reader, dims, 0, Sm120Tp4Options(keep_fp8_qkvz=False))[1]
    w = rank1["layers.0.linear_attn.in_proj_qkvz.weight"]
    assert w.dtype == torch.bfloat16 and w.shape == (2 * d.lk + 2 * d.lv, d.hidden)
    assert "layers.0.linear_attn.in_proj_qkvz.weight_scale" not in rank1
    la = f"{_LM}.layers.0.linear_attn"
    fk = d.lin_k_heads * d.lin_k_dim
    # (checkpoint tensor, first row of the tensor this rank takes, rows, offset in the rank's [q; k; v; z])
    parts = (
        ("in_proj_qkv", 1 * d.lk, d.lk, 0),
        ("in_proj_qkv", fk + 1 * d.lk, d.lk, d.lk),
        ("in_proj_qkv", 2 * fk + 1 * d.lv, d.lv, 2 * d.lk),
        ("in_proj_z", 1 * d.lv, d.lv, 2 * d.lk + d.lv),
    )
    for name, row, n, off in parts:
        ck = reader.read(f"{la}.{name}.weight", slice(row, row + n))
        sc = reader.read(
            f"{la}.{name}.weight_scale_inv", slice(row // 128, (row + n) // 128)
        ).float()
        assert sc.shape[1] >= 2 and not torch.equal(sc[:, 0], sc[:, 1]), (
            "two column blocks need different scales"
        )
        ref = _block_dequant(ck, sc).to(torch.bfloat16)
        assert torch.equal(w[off : off + n].cpu(), ref), (name, row)


def test_attention_layer_tiles_checkpoint(reader, dims):
    d = dims
    ranks = _layer_ranks(reader, dims, 3, Sm120Tp4Options(keep_fp8_qkvz=False))
    a, base = f"{_LM}.layers.3.self_attn", "layers.3.self_attn"
    name = f"{base}.qkv_proj.weight"
    for key, o, n in (
        ("q_proj", 0, d.q_rows),
        ("k_proj", d.q_rows, d.kv_rows),
        ("v_proj", d.q_rows + d.kv_rows, d.kv_rows),
    ):
        _same(
            torch.cat([r[name][o : o + n].cpu() for r in ranks]), _full(reader, f"{a}.{key}.weight")
        )
        assert torch.equal(
            torch.cat([r[f"{name}_scale"][o // 128 : (o + n) // 128].cpu() for r in ranks]),
            _full(reader, f"{a}.{key}.weight_scale_inv").float(),
        )
    _same(_cat(ranks, f"{base}.o_proj.weight", 1), _full(reader, f"{a}.o_proj.weight"))
    assert torch.equal(
        _cat(ranks, f"{base}.o_proj.weight_scale", 1),
        _full(reader, f"{a}.o_proj.weight_scale_inv").float(),
    )
    _same(ranks[0][f"{base}.q_norm.weight"].cpu(), _full(reader, f"{a}.q_norm.weight"))
    _same(ranks[0][f"{base}.k_norm.weight"].cpu(), _full(reader, f"{a}.k_norm.weight"))
    assert d.q_heads // TP == 6 and d.kv_heads // TP == 1


def test_mtp_tiles_checkpoint(reader, dims):
    ranks = _layer_ranks(reader, dims, 0, Sm120Tp4Options(keep_fp8_qkvz=False), mtp=True)
    # The replicated MTP tensors follow the layers in the loader's order: no layers, one rank.
    only_mtp = dataclasses.replace(dims, num_layers=0, is_attn=())
    tail = dict(
        itertools.islice(
            W.iter_rank_weights(
                reader, only_mtp, 1, Sm120Tp4Options(keep_fp8_qkvz=False), DEV, True, False
            ),
            3,
            None,
        )
    )
    _same(tail["mtp.fc.weight"].cpu(), _full(reader, "mtp.fc.weight"))
    for nm in ("pre_fc_norm_embedding", "pre_fc_norm_hidden", "norm"):
        _same(tail[f"mtp.{nm}.weight"].cpu(), _full(reader, f"mtp.{nm}.weight"))
    a = "mtp.layers.0.self_attn"
    _same(
        _cat(ranks, "mtp.layers.0.self_attn.o_proj.weight", 1), _full(reader, f"{a}.o_proj.weight")
    )
    assert torch.equal(
        _cat(ranks, "mtp.layers.0.self_attn.o_proj.weight_scale", 1),
        _full(reader, f"{a}.o_proj.weight_scale_inv").float(),
    )
    gate = torch.cat([r["mtp.layers.0.mlp.gate_up.weight"][: dims.inter_r].cpu() for r in ranks])
    _same(gate, _full(reader, "mtp.layers.0.mlp.gate_proj.weight"))


@pytest.mark.parametrize("keep", [False, True])
def test_manifest_matches_loaded(reader, dims, keep):
    opts = Sm120Tp4Options(keep_fp8_qkvz=keep)
    small = _small(dims)
    for finalize in (False, True):
        if finalize and not torch.cuda.is_available():
            continue
        got = dict(W.iter_rank_weights(reader, small, 2, opts, DEV, True, finalize))
        want = W.weight_manifest(small, opts, True, finalize)
        assert set(got) == set(want)
        for k, (shape, dt) in want.items():
            assert got[k].dtype == dt, k
            if shape is not None:
                assert tuple(got[k].shape) == shape, k


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs SM120")
def test_resmoothed_weights_stay_close(reader, dims):
    if torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("SM120 only")
    from tensorrt_llm.quantization.utils.fp8_utils import inverse_transform_sf

    # Resmoothing writes in place, so the raw and the finalized tensors are loaded separately, and only the
    # layers holding the three projections compared (rank 3): no embedding, no other layer.
    def load(layer, finalize):
        return dict(
            W._layer_weights(
                W._Tracked(reader),
                dims,
                f"{_LM}.layers.{layer}",
                f"layers.{layer}",
                dims.is_attn[layer],
                3,
                Sm120Tp4Options(keep_fp8_qkvz=False),
                "cuda",
                finalize,
            )
        )

    for layer, names in (
        (3, ("layers.3.self_attn.qkv_proj", "layers.3.mlp.gate_up")),
        (0, ("layers.0.mlp.down",)),
    ):
        raw, fin = load(layer, False), load(layer, True)
        for name in names:
            w0, s0 = raw[f"{name}.weight"], raw[f"{name}.weight_scale"]
            w1 = fin[f"{name}.weight"]
            s1 = inverse_transform_sf(fin[f"{name}.weight_scale"], *w1.shape)
            # Power-of-two scales.
            assert torch.equal(torch.log2(s1).round().exp2(), s1), name
            a, b = fp8mm.dequantize_weight(w0, s0), fp8mm.dequantize_weight(w1, s1)
            rel = ((a - b).pow(2).mean() / a.pow(2).mean()).sqrt().item()
            assert rel < 0.05, (name, rel)


@pytest.mark.skipif(
    os.environ.get("QWEN36_FP8_FULL_LOAD") != "1" or not torch.cuda.is_available(),
    reason="set QWEN36_FP8_FULL_LOAD=1 and provide a CUDA device",
)
@pytest.mark.parametrize("keep", [False, True])
def test_full_load_rank0(reader, dims, keep):
    out = W.load_rank_weights(reader, dims, 0, Sm120Tp4Options(keep_fp8_qkvz=keep), "cuda")
    assert len(out) == len(W.weight_manifest(dims, Sm120Tp4Options(keep_fp8_qkvz=keep)))
    print("GiB", sum(t.numel() * t.element_size() for t in out.values()) / 2**30)


def _tiny_dims_and_checkpoint(tp=1):
    """No layers: the globals only, for a group of ``tp`` ranks. Needs no checkpoint and no GPU."""
    dims = W.Qwen35Dims(
        hidden=16,
        inter=128,
        vocab=8,
        num_layers=0,
        is_attn=(),
        q_heads=1,
        kv_heads=1,
        head_dim=128,
        lin_k_heads=1,
        lin_v_heads=1,
        lin_k_dim=128,
        lin_v_dim=128,
        conv_kernel=4,
        tp=tp,
        has_mtp=False,
    )
    g = torch.Generator().manual_seed(0)

    def rnd(*shape):
        return torch.randn(*shape, generator=g).to(torch.bfloat16)

    ckpt = {
        f"{_LM}.embed_tokens.weight": rnd(8, 16),
        f"{_LM}.norm.weight": rnd(16),
        "lm_head.weight": rnd(8, 16),
    }
    return dims, ckpt


def test_unread_language_model_key_is_refused_and_vision_keys_are_not():
    dims, ckpt = _tiny_dims_and_checkpoint()
    ckpt["model.visual.blocks.0.attn.qkv.weight"] = torch.zeros(2, 2, dtype=torch.bfloat16)
    out = W.load_rank_weights(W.DictReader(ckpt), dims, 0, device="cpu")  # the control: accepted
    assert set(out) == {"embed_tokens.weight", "norm.weight", "lm_head.weight"}
    ckpt[f"{_LM}.layers.0.mlp.unknown_proj.weight"] = torch.zeros(2, 2, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="unknown_proj"):
        W.load_rank_weights(W.DictReader(ckpt), dims, 0, device="cpu")


def test_default_options_keep_qkvz_in_fp8(reader, dims):
    """The default options keep the q/k/v/z projection FP8 with block scales; keep_fp8_qkvz=False gives bf16."""
    default = _layer_ranks(reader, dims, 0, Sm120Tp4Options())[1]
    assert default["layers.0.linear_attn.in_proj_qkvz.weight"].dtype == torch.float8_e4m3fn
    assert "layers.0.linear_attn.in_proj_qkvz.weight_scale" in default


@pytest.mark.cpu_only
def test_embedding_is_sharded_by_vocabulary_like_the_lm_head():
    """Two ranks of a tiny group: each loads its half of the rows of the embedding table (and of the LM head),
    the halves tile the checkpoint table, and the manifest declares the shard shape."""
    dims, ckpt = _tiny_dims_and_checkpoint(tp=2)
    manifest = W.weight_manifest(dims, Sm120Tp4Options(), include_mtp=False)
    assert manifest["embed_tokens.weight"][0] == (4, 16) == manifest["lm_head.weight"][0]
    table = ckpt[f"{_LM}.embed_tokens.weight"]
    shards = []
    for rank in range(2):
        out = W.load_rank_weights(W.DictReader(ckpt), dims, rank, device="cpu")
        shard = out["embed_tokens.weight"]
        assert shard.shape == (4, 16)
        assert torch.equal(shard, table[rank * 4 : (rank + 1) * 4])
        shards.append(shard)
    assert torch.equal(torch.cat(shards), table)
