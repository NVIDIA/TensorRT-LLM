# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-rank sharding of the Qwen3.6-27B-FP8 weight loader.

Layers 0 (Gated-DeltaNet), 3 (full attention), the MTP layer and the global tensors are
loaded for all four ranks; the ranks' slices must tile the checkpoint tensors exactly.
Set ``QWEN36_FP8_FULL_LOAD=1`` to also load every layer for rank 0 (about 9 GB on the GPU).
"""

import dataclasses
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
pytestmark = pytest.mark.skipif(
    not os.path.isfile(os.path.join(CKPT, "model.safetensors.index.json")),
    reason="Qwen3.6-27B-FP8 checkpoint not found",
)
TP = 4
_LM = "model.language_model"


@pytest.fixture(scope="module")
def reader():
    return W.CheckpointReader(CKPT)


@pytest.fixture(scope="module")
def dims():
    with open(os.path.join(CKPT, "config.json")) as f:
        cfg = json.load(f)
    return W.Qwen35Dims.from_config(cfg, TP)


def _small(dims):
    """Layers 0..3: three Gated-DeltaNet layers and one full-attention layer."""
    assert dims.is_attn[:4] == (False, False, False, True)
    return dataclasses.replace(dims, num_layers=4, is_attn=dims.is_attn[:4])


def _all_ranks(reader, dims, options, finalize, device):
    return [
        dict(W.iter_rank_weights(reader, _small(dims), r, options, device, True, finalize))
        for r in range(TP)
    ]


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
    ranks = _all_ranks(reader, dims, Sm120Tp4Options(), False, DEV)
    _same(ranks[0]["embed_tokens.weight"].cpu(), _full(reader, f"{_LM}.embed_tokens.weight"))
    _same(ranks[3]["norm.weight"].cpu(), _full(reader, f"{_LM}.norm.weight"))
    _same(_cat(ranks, "lm_head.weight"), _full(reader, "lm_head.weight"))
    for r in ranks:
        assert r["lm_head.weight"].shape == (dims.vocab // TP, dims.hidden)


@pytest.mark.parametrize("layer", [0, 3])
def test_mlp_tiles_checkpoint(reader, dims, layer):
    ranks = _all_ranks(reader, dims, Sm120Tp4Options(), False, DEV)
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
    ranks = _all_ranks(reader, dims, Sm120Tp4Options(keep_fp8_qkvz=True), False, DEV)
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


def test_default_qkvz_is_bf16_dequant(reader, dims):
    d = dims
    ranks = _all_ranks(reader, dims, Sm120Tp4Options(), False, DEV)
    w = ranks[1]["layers.0.linear_attn.in_proj_qkvz.weight"]
    assert w.dtype == torch.bfloat16 and w.shape == (2 * d.lk + 2 * d.lv, d.hidden)
    assert "layers.0.linear_attn.in_proj_qkvz.weight_scale" not in ranks[1]
    la = f"{_LM}.layers.0.linear_attn"
    z = reader.read(f"{la}.in_proj_z.weight", slice(1 * d.lv, 2 * d.lv))
    zs = reader.read(
        f"{la}.in_proj_z.weight_scale_inv", slice(1 * d.lv // 128, 2 * d.lv // 128)
    ).float()
    ref = fp8mm.dequantize_weight(z.to(DEV), zs.to(DEV)).to(torch.bfloat16)
    assert torch.equal(w[2 * d.lk + d.lv :].cpu(), ref.cpu())


def test_attention_layer_tiles_checkpoint(reader, dims):
    d = dims
    ranks = _all_ranks(reader, dims, Sm120Tp4Options(), False, DEV)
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
    _same(ranks[0][f"{base}.q_norm.weight"].cpu(), _full(reader, f"{a}.q_norm.weight"))
    _same(ranks[0][f"{base}.k_norm.weight"].cpu(), _full(reader, f"{a}.k_norm.weight"))
    assert d.q_heads // TP == 6 and d.kv_heads // TP == 1


def test_mtp_tiles_checkpoint(reader, dims):
    ranks = _all_ranks(reader, dims, Sm120Tp4Options(), False, DEV)
    _same(ranks[1]["mtp.fc.weight"].cpu(), _full(reader, "mtp.fc.weight"))
    for nm in ("pre_fc_norm_embedding", "pre_fc_norm_hidden", "norm"):
        _same(ranks[2][f"mtp.{nm}.weight"].cpu(), _full(reader, f"mtp.{nm}.weight"))
    a = "mtp.layers.0.self_attn"
    _same(
        _cat(ranks, "mtp.layers.0.self_attn.o_proj.weight", 1), _full(reader, f"{a}.o_proj.weight")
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
    raw = dict(W.iter_rank_weights(reader, _small(dims), 3, Sm120Tp4Options(), "cuda", True, False))
    fin = dict(W.iter_rank_weights(reader, _small(dims), 3, Sm120Tp4Options(), "cuda", True, True))
    from tensorrt_llm.quantization.utils.fp8_utils import inverse_transform_sf

    for name in ("layers.3.self_attn.qkv_proj", "layers.0.mlp.down", "layers.3.mlp.gate_up"):
        w0, s0 = raw[f"{name}.weight"], raw[f"{name}.weight_scale"]
        w1 = fin[f"{name}.weight"]
        s1 = inverse_transform_sf(fin[f"{name}.weight_scale"], *w1.shape)
        # Power-of-two scales.
        assert torch.equal(torch.log2(s1).round().exp2(), s1), name
        a, b = fp8mm.dequantize_weight(w0, s0), fp8mm.dequantize_weight(w1, s1)
        rel = ((a - b).pow(2).mean() / a.pow(2).mean()).sqrt().item()
        assert rel < 0.05, (name, rel)


@pytest.mark.skipif(
    os.environ.get("QWEN36_FP8_FULL_LOAD") != "1", reason="set QWEN36_FP8_FULL_LOAD=1"
)
@pytest.mark.parametrize("keep", [False, True])
def test_full_load_rank0(reader, dims, keep):
    out = W.load_rank_weights(reader, dims, 0, Sm120Tp4Options(keep_fp8_qkvz=keep), "cuda")
    assert len(out) == len(W.weight_manifest(dims, Sm120Tp4Options(keep_fp8_qkvz=keep)))
    print("GiB", sum(t.numel() * t.element_size() for t in out.values()) / 2**30)
