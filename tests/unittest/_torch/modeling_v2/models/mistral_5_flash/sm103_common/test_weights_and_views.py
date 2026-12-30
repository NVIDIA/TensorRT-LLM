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
"""CPU unit tests for SM103-shared checkpoint I/O, LayerView precomputes, and FP32 logits."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from tensorrt_llm._torch.configs.mistral_5_flash import (
    Mistral5FlashConfig,
    Mistral5FlashVisionConfig,
)
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash import decoder as default_decoder_mod
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.decoder import (
    Fp32LogitsProcessor,
    Mistral5FlashDecoder,
    wide_residual_read,
    wide_residual_write,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mtp import DraftModel
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_10x__default.weights import (
    build_checkpoint_manifest as default_build_manifest,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_10x__default.weights import (
    load_mistral_5_flash_weights,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__dep.modeling import (
    Mistral5FlashSm103DepDecoder,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__dep.multimodal import (
    Mistral5FlashMxfp4Sm103DepForConditionalGenerationV2,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__tep.modeling import (
    Mistral5FlashMxfp4Sm103TepForCausalLM,
    Mistral5FlashSm103TepDecoder,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__tep.multimodal import (
    Mistral5FlashMxfp4Sm103TepForConditionalGenerationV2,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.ops.moe.mxfp4_clamped_relu2 import (
    run_mxfp4_clamped_relu2_moe,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common import (
    checkpoint_io as sm103_ckpt,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common import (
    layer_views as sm103_views,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common import mtp as sm103_mtp_mod
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.checkpoint_io import (
    build_checkpoint_manifest,
    load_sm103_checkpoint,
    load_sm103_weights,
    validate_checkpoint_keys,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.layer_views import (
    BlockKind,
    precompute_neg_exp_a_log,
    precompute_wide_connection_factors,
    wide_residual_read_with_factors,
    wide_residual_write_with_factors,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.logits import (
    Sm103Fp32LogitsProcessor,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.mtp import Sm103DraftModel
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.vision import (
    VISION_WEIGHT_PREFIXES,
    extract_vision_weights,
)
from tensorrt_llm._torch.models.checkpoints.model_hooks import walk_full_post_load
from tensorrt_llm.functional import AllReduceStrategy
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.cpu_only


def _tiny_vision_config() -> Mistral5FlashVisionConfig:
    return Mistral5FlashVisionConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        head_dim=8,
        patch_size=14,
        spatial_merge_size=2,
        image_size=28,
        adapter_bias=True,
    )


def _tiny_config(
    *,
    with_mtp: bool = True,
    with_vision: bool = False,
    moe_intermediate_size: int = 64,
) -> Mistral5FlashConfig:
    return Mistral5FlashConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=64,
        hybrid_layer_pattern="M-*EME",
        gdp_num_heads=4,
        gdp_num_groups=4,
        gdp_num_householder=3,
        gdp_head_dim=16,
        gdp_key_head_dim=32,
        gdp_conv_kernel=4,
        wide_residual_num_streams=3,
        index_topk=16,
        index_n_heads=2,
        index_head_dim=16,
        n_routed_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=moe_intermediate_size,
        n_shared_experts=1,
        moe_shared_expert_intermediate_size=64,
        moe_latent_size=32,
        mtp_num_hidden_layers=1 if with_mtp else 0,
        num_nextn_predict_layers=3 if with_mtp else 0,
        mtp_depth=3 if with_mtp else 0,
        vision_config=_tiny_vision_config() if with_vision else None,
        torch_dtype=torch.bfloat16,
    )


def _synthetic_weights(
    cfg: Mistral5FlashConfig,
    *,
    seed: int = 0,
    include_vision: bool = False,
    well_conditioned_mxfp4: bool = False,
) -> dict[str, torch.Tensor]:
    manifest = build_checkpoint_manifest(
        cfg,
        include_vision=include_vision and cfg.vision_config is not None,
        include_mtp=cfg.mtp_num_hidden_layers > 0,
    )
    dtype_map = {"BF16": torch.bfloat16, "F32": torch.float32, "U8": torch.uint8}
    gen = torch.Generator(device="cpu").manual_seed(seed)
    tensors: dict[str, torch.Tensor] = {}
    for key in sorted(manifest):
        spec = manifest[key]
        dt = dtype_map[spec.dtype]
        if dt == torch.uint8:
            if well_conditioned_mxfp4:
                if key.endswith("weight_scale"):
                    tensors[key] = torch.full(spec.shape, 125, dtype=torch.uint8)
                else:
                    tensors[key] = torch.randint(
                        0, 16, spec.shape, generator=gen, dtype=torch.uint8
                    )
            else:
                tensors[key] = torch.randint(0, 128, spec.shape, generator=gen, dtype=torch.uint8)
        else:
            tensors[key] = torch.randn(spec.shape, generator=gen, dtype=dt) * 0.05
    return tensors


def _write_sharded_checkpoint(weights: dict[str, torch.Tensor], directory: Path) -> None:
    """Write decoder weights across 2 shards and optional vision weights in a 3rd shard."""
    decoder_keys = sorted(k for k in weights if not k.startswith(VISION_WEIGHT_PREFIXES))
    vision_keys = sorted(k for k in weights if k.startswith(VISION_WEIGHT_PREFIXES))
    num_shards = 3 if vision_keys else 2
    shard_names = [f"model-{i + 1:05d}-of-{num_shards:05d}.safetensors" for i in range(num_shards)]
    buckets: dict[str, dict[str, torch.Tensor]] = {name: {} for name in shard_names}
    weight_map: dict[str, str] = {}
    for idx, key in enumerate(decoder_keys):
        shard = shard_names[idx % 2]
        buckets[shard][key] = weights[key]
        weight_map[key] = shard
    for key in vision_keys:
        shard = shard_names[2]
        buckets[shard][key] = weights[key]
        weight_map[key] = shard
    for name, shard_tensors in buckets.items():
        save_file(shard_tensors, str(directory / name))
    (directory / "consolidated.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map})
    )


def _make_causal_lm_model_cfg(
    cfg: Mistral5FlashConfig,
    mapping: Mapping,
    *,
    disable_mm_encoder: bool = False,
    spec_config: object | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        pretrained_config=cfg,
        mapping=mapping,
        torch_dtype=torch.bfloat16,
        spec_config=spec_config,
        disable_mm_encoder=disable_mm_encoder,
        allreduce_strategy=AllReduceStrategy.NCCL,
        quant_config=None,
        quant_config_dict=None,
        lm_head_gather_output=True,
        lm_head_output_dtype=None,
    )


def _assert_packed_experts_equal(got: object, ref: object, prefix: str) -> None:
    assert torch.equal(got.w1_weight, ref.w1_weight), f"{prefix} w1_weight mismatch"
    assert torch.equal(got.w1_scale_mma, ref.w1_scale_mma), f"{prefix} w1_scale_mma mismatch"
    assert torch.equal(got.w2_weight, ref.w2_weight), f"{prefix} w2_weight mismatch"
    assert torch.equal(got.w2_scale_mma, ref.w2_scale_mma), f"{prefix} w2_scale_mma mismatch"
    assert torch.equal(got.alpha, ref.alpha), f"{prefix} alpha mismatch"
    assert got.num_local_experts == ref.num_local_experts
    assert got.hidden_size == ref.hidden_size
    assert got.intermediate_size_local == ref.intermediate_size_local
    assert got.intermediate_size_full == ref.intermediate_size_full
    assert got.hidden_size_padded == ref.hidden_size_padded
    assert got.intermediate_size_padded == ref.intermediate_size_padded
    assert got.tp_rank == ref.tp_rank
    assert got.tp_size == ref.tp_size


def test_sm103_manifest_matches_default_manifest_exactly() -> None:
    cfg = Mistral5FlashConfig(vision_config=Mistral5FlashVisionConfig())
    sm103_manifest = build_checkpoint_manifest(cfg, include_vision=True, include_mtp=True)
    default_manifest = default_build_manifest(cfg, include_vision=True, include_mtp=True)

    assert set(sm103_manifest.keys()) == set(default_manifest.keys())
    assert len(sm103_manifest) == 77432
    for key, spec in sm103_manifest.items():
        ref = default_manifest[key]
        assert spec.shape == ref.shape and spec.dtype == ref.dtype

    consumed, skipped = validate_checkpoint_keys(
        cfg, set(sm103_manifest.keys()), disable_mm_encoder=True, require_mtp=True
    )
    assert len(consumed) == 77156
    assert len(skipped) == 276


def test_precomputed_wide_residual_and_gdp_decay_match_baseline_math() -> None:
    torch.manual_seed(17)
    streams = torch.randn(6, 3, 32, dtype=torch.float32)
    update = torch.randn(6, 32, dtype=torch.bfloat16)
    read_logit = torch.tensor([-0.7, 0.2, 1.3], dtype=torch.float32)
    write_logit = torch.tensor([0.4, -0.9, 0.6], dtype=torch.float32)
    retain_logit = torch.tensor([1.5, -0.3, 0.1], dtype=torch.float32)

    conn = precompute_wide_connection_factors(read_logit, write_logit, retain_logit, max_forget=0.1)
    got_read = wide_residual_read_with_factors(streams, conn.read_w, out_dtype=torch.bfloat16)
    ref_read = wide_residual_read(streams, read_logit, out_dtype=torch.bfloat16)
    assert torch.equal(got_read, ref_read)

    got_streams = wide_residual_write_with_factors(streams, update, conn.write_w, conn.retain_w)
    ref_streams = wide_residual_write(streams, update, write_logit, retain_logit, max_forget=0.1)
    assert torch.equal(got_streams, ref_streams)

    a_log = torch.randn(10, dtype=torch.float32)
    assert torch.equal(precompute_neg_exp_a_log(a_log), -a_log.float().exp())


def test_post_load_weights_is_idempotent_and_builds_flat_views() -> None:
    cfg = _tiny_config(with_mtp=True)
    mapping = Mapping(
        world_size=2,
        rank=0,
        gpus_per_node=2,
        tp_size=2,
        pp_size=1,
        moe_ep_size=2,
        moe_tp_size=1,
        enable_attention_dp=False,
    )
    model_cfg = SimpleNamespace(
        pretrained_config=cfg,
        mapping=mapping,
        torch_dtype=torch.bfloat16,
        spec_config=object(),
        disable_mm_encoder=False,
        allreduce_strategy=AllReduceStrategy.NCCL,
    )
    decoder = Mistral5FlashSm103TepDecoder(model_cfg)
    lm_head = SimpleNamespace(weight=nn.Parameter(torch.empty(32, 32, dtype=torch.bfloat16)))
    causal_lm = SimpleNamespace(model=decoder, lm_head=lm_head, model_config=model_cfg)

    weights = _synthetic_weights(cfg, seed=5)
    load_sm103_weights(causal_lm, weights)
    decoder.post_load_weights()

    assert len(decoder.layer_views) == len(cfg.block_types)
    assert [v.kind for v in decoder.layer_views] == list(cfg.block_types)
    assert decoder.mtp_view is not None
    assert decoder.readout_w is not None
    assert decoder._prefill is not None and decoder._decode is not None

    # Idempotence: repeated post_load_weights() preserves existing views and precomputed tensors.
    first_views = decoder.layer_views
    first_mtp = decoder.mtp_view
    first_readout = decoder.readout_w
    decoder.post_load_weights()
    assert decoder.layer_views is first_views
    assert decoder.mtp_view is first_mtp
    assert decoder.readout_w is first_readout

    # Verify precomputed GDP neg_exp_a_log and wide-residual factors match loaded parameters.
    gdp_view = decoder.layer_views[0]
    assert gdp_view.kind == BlockKind.GDP and gdp_view.gdp is not None
    assert torch.equal(gdp_view.gdp.neg_exp_a_log, -decoder.w["l0_gdp_a_log"].float().exp())
    assert gdp_view.res_conn is not None
    assert torch.equal(
        gdp_view.res_conn.read_w,
        torch.sigmoid(decoder.w["l0_res_read"].float()).view(1, -1, 1),
    )


def test_sm103_checkpoint_streaming_matches_in_memory_weights(tmp_path: Path) -> None:
    cfg = _tiny_config(with_mtp=True)
    weights = _synthetic_weights(cfg, seed=9)
    shard_a = tmp_path / "model-00001-of-00002.safetensors"
    shard_b = tmp_path / "model-00002-of-00002.safetensors"
    keys = sorted(weights.keys())
    mid = len(keys) // 2
    save_file({k: weights[k] for k in keys[:mid]}, str(shard_a))
    save_file({k: weights[k] for k in keys[mid:]}, str(shard_b))
    index = {
        "weight_map": {
            **{k: shard_a.name for k in keys[:mid]},
            **{k: shard_b.name for k in keys[mid:]},
        }
    }
    (tmp_path / "consolidated.safetensors.index.json").write_text(json.dumps(index))

    mapping = Mapping(
        world_size=1,
        rank=0,
        gpus_per_node=1,
        tp_size=1,
        pp_size=1,
        moe_ep_size=1,
        moe_tp_size=1,
        enable_attention_dp=False,
    )
    model_cfg = _make_causal_lm_model_cfg(cfg, mapping)
    m_mem = Mistral5FlashMxfp4Sm103TepForCausalLM(model_cfg)
    m_disk = Mistral5FlashMxfp4Sm103TepForCausalLM(model_cfg)
    assert m_mem.lm_head.weight.dtype == torch.bfloat16
    assert m_disk.lm_head.weight.dtype == torch.bfloat16

    load_sm103_weights(m_mem, weights)
    load_sm103_checkpoint(m_disk, tmp_path)

    for name, param in m_mem.model.w.items():
        assert torch.equal(param, m_disk.model.w[name]), f"Mismatch on parameter {name}"
    assert torch.equal(m_mem.lm_head.weight, m_disk.lm_head.weight)


def test_sm103_fp32_logits_processor_matches_baseline() -> None:
    torch.manual_seed(31)
    hidden = torch.randn(4, 32, dtype=torch.bfloat16)
    weight = torch.randn(64, 32, dtype=torch.bfloat16)
    lm_head = SimpleNamespace(weight=weight, mapping=None, gather_output=False)

    sm103_proc = Sm103Fp32LogitsProcessor()
    base_proc = Fp32LogitsProcessor()
    got = sm103_proc(hidden, lm_head, attn_metadata=None, return_context_logits=True)
    ref = base_proc(hidden, lm_head, attn_metadata=None, return_context_logits=True)
    assert got.dtype == torch.float32
    assert torch.equal(got, ref)


@pytest.mark.parametrize(
    ("layout", "enable_attention_dp", "moe_ep_size", "moe_tp_size"),
    [
        ("tep4", False, 4, 1),
        ("tp4", False, 1, 4),
        ("dep4", True, 4, 1),
    ],
    ids=["tep4", "tp4", "dep4"],
)
def test_multi_rank_tp4_weight_sharding_parity_vs_default(
    layout: str,
    enable_attention_dp: bool,
    moe_ep_size: int,
    moe_tp_size: int,
) -> None:
    """Verify every rank 0..3 of SM103 TEP4/TP4/DEP4 matches ``mxfp4__sm_10x__default``."""
    del layout
    # moe_intermediate_size=128 keeps per-rank inter_local=32 divisible by MX_BLOCK_SIZE for TP4.
    cfg = _tiny_config(with_mtp=True, moe_intermediate_size=128)
    weights = _synthetic_weights(cfg, seed=101)
    sm103_decoder_cls = (
        Mistral5FlashSm103DepDecoder if enable_attention_dp else Mistral5FlashSm103TepDecoder
    )

    for rank in range(4):
        mapping = Mapping(
            world_size=4,
            rank=rank,
            gpus_per_node=4,
            tp_size=4,
            pp_size=1,
            moe_ep_size=moe_ep_size,
            moe_tp_size=moe_tp_size,
            enable_attention_dp=enable_attention_dp,
        )
        model_cfg = _make_causal_lm_model_cfg(cfg, mapping, spec_config=object())
        local_vocab = cfg.vocab_size if enable_attention_dp else cfg.vocab_size // mapping.tp_size

        ref_dec = Mistral5FlashDecoder(model_cfg)
        ref_lm_head = SimpleNamespace(
            weight=nn.Parameter(torch.empty(local_vocab, cfg.hidden_size, dtype=torch.bfloat16))
        )
        ref_causal = SimpleNamespace(model=ref_dec, lm_head=ref_lm_head, model_config=model_cfg)

        sm103_dec = sm103_decoder_cls(model_cfg)
        sm103_lm_head = SimpleNamespace(
            weight=nn.Parameter(torch.empty(local_vocab, cfg.hidden_size, dtype=torch.bfloat16))
        )
        sm103_causal = SimpleNamespace(
            model=sm103_dec, lm_head=sm103_lm_head, model_config=model_cfg
        )

        load_mistral_5_flash_weights(ref_causal, weights)
        load_sm103_weights(sm103_causal, weights)

        assert torch.equal(sm103_lm_head.weight, ref_lm_head.weight), (
            f"rank {rank} lm_head mismatch"
        )
        assert set(sm103_dec.w.keys()) == set(ref_dec.w.keys())
        for name in sorted(ref_dec.w):
            got_t, ref_t = sm103_dec.w[name], ref_dec.w[name]
            assert got_t.dtype == ref_t.dtype, f"rank {rank} dtype mismatch on {name}"
            assert torch.equal(got_t, ref_t), f"rank {rank} tensor mismatch on {name}"

        assert set(sm103_dec.packed_experts.keys()) == set(ref_dec.packed_experts.keys())
        for prefix in sorted(ref_dec.packed_experts):
            _assert_packed_experts_equal(
                sm103_dec.packed_experts[prefix],
                ref_dec.packed_experts[prefix],
                f"rank={rank} {prefix}",
            )


@pytest.mark.parametrize(
    ("vlm_cls", "enable_attention_dp"),
    [
        (Mistral5FlashMxfp4Sm103TepForConditionalGenerationV2, False),
        (Mistral5FlashMxfp4Sm103DepForConditionalGenerationV2, True),
    ],
    ids=["tep_vlm", "dep_vlm"],
)
@pytest.mark.parametrize("disable_mm_encoder", [False, True], ids=["mm_enabled", "mm_disabled"])
def test_vlm_load_checkpoint_and_walk_full_post_load_idempotency(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    vlm_cls: type,
    enable_attention_dp: bool,
    disable_mm_encoder: bool,
) -> None:
    """Verify VLM ``load_checkpoint`` vision handling and ``walk_full_post_load`` + reload invalidation."""
    cfg = _tiny_config(with_mtp=False, with_vision=True)
    weights_a = _synthetic_weights(cfg, seed=21, include_vision=True)
    weights_b = _synthetic_weights(cfg, seed=22, include_vision=True)

    ckpt_a = tmp_path / "ckpt_a"
    ckpt_b = tmp_path / "ckpt_b"
    ckpt_a.mkdir()
    ckpt_b.mkdir()
    _write_sharded_checkpoint(weights_a, ckpt_a)
    _write_sharded_checkpoint(weights_b, ckpt_b)

    mapping = Mapping(
        world_size=1,
        rank=0,
        gpus_per_node=1,
        tp_size=1,
        pp_size=1,
        moe_ep_size=1,
        moe_tp_size=1,
        enable_attention_dp=enable_attention_dp,
    )
    model_cfg = ModelConfig(
        pretrained_config=cfg,
        mapping=mapping,
        disable_mm_encoder=disable_mm_encoder,
        allreduce_strategy=AllReduceStrategy.NCCL,
    )
    monkeypatch.setattr(sm103_ckpt, "_local_shard_comm", lambda _decoder: None)
    monkeypatch.setattr(sm103_ckpt, "_global_shard_comm", lambda _decoder: None)

    vlm = vlm_cls(model_cfg)
    assert vlm.lm_head.weight.dtype == torch.bfloat16
    if disable_mm_encoder:
        assert "vision" not in vlm.mm_encoders
    else:
        assert "vision" in vlm.mm_encoders

    vlm.load_checkpoint(str(ckpt_a))
    if not disable_mm_encoder:
        got_vis = vlm.mm_encoders["vision"].w
        vis_device = next(iter(got_vis.values())).device
        expected_vis = extract_vision_weights(
            {k: v for k, v in weights_a.items() if k.startswith(VISION_WEIGHT_PREFIXES)},
            num_layers=cfg.vision_config.num_hidden_layers,
            device=vis_device,
            dtype=torch.bfloat16,
        )
        assert set(got_vis.keys()) == set(expected_vis.keys())
        for name, ref_tensor in expected_vis.items():
            assert torch.equal(got_vis[name], ref_tensor), f"Vision tensor mismatch on {name}"

    # walk_full_post_load visits both self.llm and self.llm.model; second visit is idempotent.
    decoder = vlm.llm.model
    walk_full_post_load(vlm)
    views_after_first = decoder.layer_views
    readout_after_first = decoder.readout_w
    neg_exp_a = decoder.layer_views[0].gdp.neg_exp_a_log.clone()
    read_w_a = decoder.layer_views[0].res_conn.read_w.clone()

    walk_full_post_load(vlm)
    assert decoder.layer_views is views_after_first
    assert decoder.readout_w is readout_after_first

    # Reloading fresh weights invalidates derived views so walk_full_post_load rebuilds them.
    vlm.load_checkpoint(str(ckpt_b))
    assert decoder._derived_ready is False
    walk_full_post_load(vlm)
    assert decoder._derived_ready is True
    assert decoder.layer_views is not views_after_first
    assert not torch.equal(decoder.layer_views[0].gdp.neg_exp_a_log, neg_exp_a)
    assert not torch.equal(decoder.layer_views[0].res_conn.read_w, read_w_a)
    assert torch.equal(
        decoder.layer_views[0].gdp.neg_exp_a_log,
        -decoder.w["l0_gdp_a_log"].float().exp(),
    )
    assert torch.equal(
        decoder.readout_w,
        torch.sigmoid(decoder.w["readout"].float()).view(1, -1, 1),
    )


def _deterministic_cpu_mqa(qkv: torch.Tensor, *, heads_q: int, head_dim: int) -> torch.Tensor:
    num_tokens = qkv.shape[0]
    q_dim = heads_q * head_dim
    q = qkv[:, :q_dim].reshape(num_tokens, heads_q, head_dim).float()
    k = qkv[:, q_dim : q_dim + head_dim].float()
    v = qkv[:, q_dim + head_dim : q_dim + 2 * head_dim].float()
    scores = torch.einsum("qhd,kd->qhk", q, k) * (head_dim**-0.5)
    mask = torch.triu(torch.ones((num_tokens, num_tokens), dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(mask[:, None, :], float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    return torch.einsum("qhk,kd->qhd", probs, v).reshape(num_tokens, q_dim).to(qkv.dtype)


def test_sm103_draft_layer_and_model_forward_parity_vs_default_mtp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ``Sm103DraftModel``/``Sm103DraftLayer`` matches ``mtp.py`` on active and idle ranks."""
    cfg = _tiny_config(with_mtp=True)
    weights = _synthetic_weights(cfg, seed=55, well_conditioned_mxfp4=True)

    # 1. Active rows forward numerical parity (single-rank TEP).
    mapping_active = Mapping(
        world_size=1,
        rank=0,
        gpus_per_node=1,
        tp_size=1,
        pp_size=1,
        moe_ep_size=1,
        moe_tp_size=1,
        enable_attention_dp=False,
    )
    model_cfg = _make_causal_lm_model_cfg(cfg, mapping_active, spec_config=object())

    ref_dec = Mistral5FlashDecoder(model_cfg)
    sm103_dec = Mistral5FlashSm103TepDecoder(model_cfg)
    ref_lm_head = SimpleNamespace(
        weight=nn.Parameter(torch.empty(cfg.vocab_size, cfg.hidden_size, dtype=torch.bfloat16))
    )
    sm103_lm_head = SimpleNamespace(
        weight=nn.Parameter(torch.empty(cfg.vocab_size, cfg.hidden_size, dtype=torch.bfloat16))
    )
    load_mistral_5_flash_weights(
        SimpleNamespace(model=ref_dec, lm_head=ref_lm_head, model_config=model_cfg), weights
    )
    load_sm103_weights(
        SimpleNamespace(model=sm103_dec, lm_head=sm103_lm_head, model_config=model_cfg), weights
    )
    sm103_dec.post_load_weights()

    ref_draft = DraftModel(ref_dec, ref_lm_head, Fp32LogitsProcessor())
    sm103_draft = Sm103DraftModel(sm103_dec, sm103_lm_head, Sm103Fp32LogitsProcessor())
    assert torch.equal(sm103_draft.embed_tokens, ref_draft.embed_tokens)

    monkeypatch.setattr(
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.attention_metadata.attention_step_args",
        lambda md, *, n_rows, decode=False: {"num_ctx_tokens": 0 if decode else n_rows},
    )
    monkeypatch.setattr(
        sm103_mtp_mod,
        "attention_step_args",
        lambda md, *, n_rows, decode=False: {"num_ctx_tokens": 0 if decode else n_rows},
    )

    def _ref_run_attn(self, layer_idx, prefix, x_norm, raw_hidden, step_args, md, **kw):
        del raw_hidden, step_args, md, kw
        assert layer_idx == self.num_layers and prefix == "mtp_"
        qkv = torch.nn.functional.linear(x_norm, self.w[f"{prefix}qkv"])
        out = _deterministic_cpu_mqa(qkv, heads_q=self.heads_q, head_dim=self.head_dim)
        return self.tp_reduce(torch.nn.functional.linear(out, self.w[f"{prefix}o"])), None

    def _sm103_run_attn(self, layer_idx, attn, x_norm, raw_hidden, step_args, md, **kw):
        del raw_hidden, step_args, md, kw
        assert layer_idx == self.num_layers
        qkv = torch.nn.functional.linear(x_norm, attn.qkv)
        out = _deterministic_cpu_mqa(qkv, heads_q=self.heads_q, head_dim=self.head_dim)
        return self._reduce_mixer(torch.nn.functional.linear(out, attn.o)), None

    def _cpu_ref_moe(*args, **kwargs):
        kwargs["backend"] = "ref"
        return run_mxfp4_clamped_relu2_moe(*args, **kwargs)

    monkeypatch.setattr(default_decoder_mod.Mistral5FlashDecoder, "_run_attention", _ref_run_attn)
    monkeypatch.setattr(sm103_views.Sm103BaseDecoder, "_run_attention_view", _sm103_run_attn)
    monkeypatch.setattr(
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.ops.moe.mxfp4_clamped_relu2.run_mxfp4_clamped_relu2_moe",
        _cpu_ref_moe,
    )
    monkeypatch.setattr(sm103_views, "run_mxfp4_clamped_relu2_moe", _cpu_ref_moe)

    torch.manual_seed(66)
    input_ids = torch.tensor([3, 11, 19], dtype=torch.int32)
    hidden = torch.randn(3, cfg.hidden_size, dtype=torch.bfloat16)
    seq_lens = torch.ones(3, dtype=torch.int32)
    kv_lens = torch.full((3,), 6, dtype=torch.int32)
    md = SimpleNamespace(
        num_seqs=3,
        num_contexts=0,
        num_ctx_tokens=0,
        max_seq_len=32,
        seq_lens=seq_lens,
        seq_lens_cuda=seq_lens,
        kv_lens_runtime=kv_lens,
        kv_lens_cuda_runtime=kv_lens,
    )

    ref_out = ref_draft.mtp_layers[0](
        embed_tokens=ref_draft.embed_tokens,
        all_rank_num_tokens=None,
        input_ids=input_ids,
        hidden_states=hidden,
        attn_metadata=md,
    )
    got_out = sm103_draft.mtp_layers[0](
        embed_tokens=sm103_draft.embed_tokens,
        all_rank_num_tokens=None,
        input_ids=input_ids,
        hidden_states=hidden,
        attn_metadata=md,
    )
    assert got_out.shape == ref_out.shape == (3, cfg.hidden_size)
    torch.testing.assert_close(got_out, ref_out, atol=1e-5, rtol=1e-5)

    # 2. Idle ADP rank (rows == 0, peer_active == True) participates in MTP MoE collectives.
    mapping_idle = Mapping(
        world_size=2,
        rank=0,
        gpus_per_node=2,
        tp_size=2,
        pp_size=1,
        moe_ep_size=2,
        moe_tp_size=1,
        enable_attention_dp=True,
    )
    dep_cfg = _make_causal_lm_model_cfg(cfg, mapping_idle, spec_config=object())
    ref_dep_dec = Mistral5FlashDecoder(dep_cfg)
    sm103_dep_dec = Mistral5FlashSm103DepDecoder(dep_cfg)
    dep_lm_head_ref = SimpleNamespace(
        weight=nn.Parameter(torch.empty(cfg.vocab_size, cfg.hidden_size, dtype=torch.bfloat16))
    )
    dep_lm_head_sm103 = SimpleNamespace(
        weight=nn.Parameter(torch.empty(cfg.vocab_size, cfg.hidden_size, dtype=torch.bfloat16))
    )
    load_mistral_5_flash_weights(
        SimpleNamespace(model=ref_dep_dec, lm_head=dep_lm_head_ref, model_config=dep_cfg), weights
    )
    load_sm103_weights(
        SimpleNamespace(model=sm103_dep_dec, lm_head=dep_lm_head_sm103, model_config=dep_cfg),
        weights,
    )
    sm103_dep_dec.post_load_weights()

    ref_moe_calls: list[tuple[str, int, list[int] | None]] = []
    sm103_moe_calls: list[tuple[str, int, list[int] | None]] = []

    def _spy_ref_moe(prefix, routed_in, shared_in, dp_sizes):
        del shared_in
        ref_moe_calls.append((prefix, routed_in.shape[0], dp_sizes))
        return routed_in

    def _spy_sm103_moe(moe, routed_in, shared_in, dp_sizes):
        del shared_in
        sm103_moe_calls.append((moe.prefix, routed_in.shape[0], dp_sizes))
        return routed_in

    monkeypatch.setattr(ref_dep_dec, "_run_moe", _spy_ref_moe)
    monkeypatch.setattr(sm103_dep_dec, "_run_moe_view", _spy_sm103_moe)

    empty_ids = torch.empty((0,), dtype=torch.int32)
    empty_hidden = torch.empty((0, cfg.hidden_size), dtype=torch.bfloat16)
    empty_md = SimpleNamespace(
        num_seqs=0, num_contexts=0, num_ctx_tokens=0, max_seq_len=32, seq_lens=None
    )

    ref_idle_draft = DraftModel(ref_dep_dec, dep_lm_head_ref, Fp32LogitsProcessor())
    sm103_idle_draft = Sm103DraftModel(sm103_dep_dec, dep_lm_head_sm103, Sm103Fp32LogitsProcessor())

    ref_idle_out = ref_idle_draft.mtp_layers[0](
        embed_tokens=ref_idle_draft.embed_tokens,
        all_rank_num_tokens=[0, 2],
        input_ids=empty_ids,
        hidden_states=empty_hidden,
        attn_metadata=empty_md,
    )
    got_idle_out = sm103_idle_draft.mtp_layers[0](
        embed_tokens=sm103_idle_draft.embed_tokens,
        all_rank_num_tokens=[0, 2],
        input_ids=empty_ids,
        hidden_states=empty_hidden,
        attn_metadata=empty_md,
    )
    assert ref_idle_out.shape == got_idle_out.shape == (0, cfg.hidden_size)
    assert sm103_moe_calls == ref_moe_calls == [("mtp_", 0, [0, 2])]
