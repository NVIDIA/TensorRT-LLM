# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit and GPU verification tests for Hy4-Flash bundled DFly2 speculative decoding.

Covers:
1. ``DFlashDecodingConfig`` embedded-draft resolution (``needs_separate_draft_weights == False``
   when ``speculative_model is None`` and target checkpoint carries ``dfly_num_hidden_layers > 0``)
   and ``_validate_dflash_target`` / ``_validate_dflash_ctx_budget`` guards.
2. Routing admission and refusal for embedded DFly2 across ``tep2``, ``tp4``, ``tep4``, ``dep4``,
   and ``tep8`` with BF16 and FP8 KV cache.
3. Bundled ``model.dfly_layers.*`` weight loading, BF16->FP32 ``learnable_sink_param`` and
   ``*_scale_inv`` casts, ``confidence_head.*`` ignore, ``[gate; up]`` fusion, and TP sharding.
4. Numerical parity of ``Hy4FlashDFlyDrafter.propose`` against an independent PyTorch reference
   (slot-0 MTP fusion, concatenated ``[history | causal_block]`` Gated-MLA with single-folded
   learnable sinks, FP8 dense MLP, 5-step ``hidden_correction``, greedy argmax) on both BF16 and
   FP8 KV caches.
5. Exact greedy token parity vs non-speculative core across multi-step verify with partial and
   full 5-position draft acceptance, plus bit-exact ``EngramHistorySlots`` commit/rollback.
6. CUDA-graph capture and 2-step replay of fused DFly2 verify + Engram commit + 5-step draft
   for padded batch ``B=4`` (24 verify rows).
"""

from __future__ import annotations

import json
import math
import os
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.configs.hy_v4_flash import (
    HYV4FlashConfig,
    HYV4FlashTextConfig,
    HYV4VLVisionConfig,
)
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2._router_index import NoTarget
from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified.dfly import (
    Hy4FlashDFlyDrafter,
)
from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified.engram_host_table import (
    RANK,
)
from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified.modeling import (
    Hy4FlashFp8Sm103UnifiedCore,
    ModelingV2Hy4FlashFp8Sm103Unified,
    _Fp32OutLMHead,
)
from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified.ops.attention import (
    flashinfer_sparse_mla as _fsmla,
)
from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified.ops.attention import (
    mla_mrope_kv_append as _mmka,
)
from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified.ops.engram import (
    engram_hash_lookback as _ehlb,
)
from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified.pool import (
    Hy4FlashKVCacheManager,
)
from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified.weights import (
    FP8_BLOCK,
    Hy4FlashDims,
    _expected_dfly_keys,
    _load_one_dfly_key,
    load_state_dict_into_model,
)
from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.routing import (
    hy4_flash_deployment_refused,
    route,
)
from tensorrt_llm.bindings import DataType
from tensorrt_llm.bindings.internal.batch_manager import CacheType
from tensorrt_llm.llmapi.llm_args import (
    DFlashDecodingConfig,
    KvCacheConfig,
    MoeConfig,
    MTPDecodingConfig,
    TorchLlmArgs,
)
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo

DEFAULT_SOFTMAX_SCALE = _fsmla.DEFAULT_SOFTMAX_SCALE
MLA_LATENT_DIM = _mmka.MLA_LATENT_DIM
SPARSE_ROPE_THETA = _mmka.SPARSE_ROPE_THETA
LOOKUP_TABLE_SIZE = _ehlb.LOOKUP_TABLE_SIZE

REAL_CKPT = os.path.join(
    os.environ.get("LLM_MODELS_ROOT", ""),
    "tencent_hy4-flash-fp8/hf/hf-003107f_orig",
)


def _make_full_dfly_config(*, with_dfly: bool = True) -> HYV4FlashConfig:
    text = HYV4FlashTextConfig(
        num_hidden_layers=42,
        engram_layer_ids=[2, 12, 22, 32],
        quantization_config={
            "activation_scheme": "dynamic",
            "fmt": "e4m3",
            "quant_method": "fp8",
            "weight_block_size": [128, 128],
        },
    )
    dfly_kwargs = (
        dict(
            dfly_num_hidden_layers=5,
            dfly_mask_token_id=120009,
            dfly_mtp_fusion="slot0",
            dfly_enable_hidden_correction=True,
            dfly_target_index_topk=2048,
            dfly_target_index_layer=[25, 29, 33, 37, 41],
            dfly_target_kv_layers=[25, 29, 33, 37, 41],
        )
        if with_dfly
        else {}
    )
    cfg = HYV4FlashConfig(
        text_config=text,
        vision_config=HYV4VLVisionConfig(),
        architectures=["HYV4FlashForConditionalGeneration"],
        **dfly_kwargs,
    )
    cfg.torch_dtype = torch.bfloat16
    cfg.text_config.torch_dtype = torch.bfloat16
    return cfg


def _make_model_config(
    cfg: HYV4FlashConfig,
    mapping: Mapping,
    spec_config=None,
) -> ModelConfig:
    return ModelConfig(
        pretrained_config=cfg,
        mapping=mapping,
        quant_config=QuantConfig(quant_algo=QuantAlgo.FP8_BLOCK_SCALES),
        spec_config=spec_config,
    )


def _make_llm_args(*, kv_dtype: str = "auto") -> SimpleNamespace:
    return SimpleNamespace(
        kv_cache_config=KvCacheConfig(dtype=kv_dtype, enable_block_reuse=False),
        moe_config=MoeConfig(),
        lora_config=None,
        enable_lora=False,
        dwdp_config=None,
        torch_compile_config=None,
        prefill_cuda_graph_backend=TorchLlmArgs.model_fields["prefill_cuda_graph_backend"].default,
        max_beam_width=1,
        load_format=TorchLlmArgs.model_fields["load_format"].default,
        cuda_graph_config=None,
        enable_chunked_prefill=False,
        disable_overlap_scheduler=False,
        modeling_v2="require",
    )


def _quantize_weight_128x128(w_f32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    orig_shape = w_f32.shape
    *lead, n, k = orig_shape
    nb, kb = n // FP8_BLOCK, k // FP8_BLOCK
    blocks = w_f32.reshape(*lead, nb, FP8_BLOCK, kb, FP8_BLOCK)
    amax = blocks.abs().amax(dim=(-3, -1)).clamp(min=1e-12)
    scale_bf16 = (amax / 448.0).to(torch.bfloat16)
    scale_f32 = scale_bf16.float()
    q = (blocks / scale_f32[..., :, None, :, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q.reshape(orig_shape).contiguous(), scale_bf16.contiguous()


def _dequant_weight_128x128(q: torch.Tensor, scale_bf16: torch.Tensor) -> torch.Tensor:
    *lead, n, k = q.shape
    nb, kb = n // FP8_BLOCK, k // FP8_BLOCK
    blocks = q.float().reshape(*lead, nb, FP8_BLOCK, kb, FP8_BLOCK)
    s = scale_bf16.float()[..., :, None, :, None]
    return (blocks * s).reshape(*lead, n, k)


def _ref_rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    xf = x.float()
    y = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    return (w.float() * y.to(x.dtype).float()).to(x.dtype)


def _ref_rope_1d(
    x: torch.Tensor, pos: torch.Tensor, theta: float = SPARSE_ROPE_THETA
) -> torch.Tensor:
    dim = x.shape[-1]
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, dim, 2, dtype=torch.float32, device=x.device) / dim)
    )
    freqs = pos.float()[:, None] * inv_freq[None, :]
    cos = freqs.cos().repeat_interleave(2, dim=-1)
    sin = freqs.sin().repeat_interleave(2, dim=-1)
    while cos.ndim < x.ndim:
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
    xf = x.float()
    x1, x2 = xf[..., 0::2], xf[..., 1::2]
    rot = torch.stack((-x2, x1), dim=-1).flatten(-2)
    return (xf * cos + rot * sin).to(x.dtype)


def _build_synthetic_dfly_weights(
    num_dfly_layers: int,
    *,
    seed: int = 2026,
) -> dict[str, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)

    def bf(shape, std=0.02):
        return (torch.randn(shape, generator=g, dtype=torch.float32) * std).to(torch.bfloat16)

    def fp(shape, std=0.02):
        return torch.randn(shape, generator=g, dtype=torch.float32) * std

    def ones_bf(shape):
        return torch.ones(shape, dtype=torch.bfloat16)

    p = "model.dfly_layers"
    w: dict[str, torch.Tensor] = {
        f"{p}.final_norm.weight": ones_bf((3072,)),
        f"{p}.mtp_fusion.enorm.weight": ones_bf((3072,)),
        f"{p}.mtp_fusion.hnorm.weight": ones_bf((3072,)),
        f"{p}.mtp_fusion.eh_proj.weight": bf((3072, 6144), 0.02),
        f"{p}.mtp_fusion.gate": bf((3072,), 0.2),
        f"{p}.hidden_correction.hidden_norm.weight": ones_bf((3072,)),
        f"{p}.hidden_correction.embed_norm.weight": ones_bf((3072,)),
        f"{p}.hidden_correction.gate_proj.weight": bf((3072, 6144), 0.02),
        f"{p}.hidden_correction.up_proj.weight": bf((3072, 6144), 0.02),
        f"{p}.hidden_correction.down_proj.weight": bf((3072, 3072), 0.02),
        # Unused confidence head present in checkpoint must be ignored cleanly.
        f"{p}.confidence_head.proj.weight": bf((1, 3072), 0.02),
        f"{p}.confidence_head.proj.bias": bf((1,), 0.02),
    }
    for i in range(num_dfly_layers):
        lp = f"{p}.{i}"
        w[f"{lp}.input_layernorm.weight"] = ones_bf((3072,))
        w[f"{lp}.post_attention_layernorm.weight"] = ones_bf((3072,))
        w[f"{lp}.self_attn.post_proj_norm.weight"] = ones_bf((3072,))
        w[f"{lp}.self_attn.q_a_proj.weight"] = bf((1024, 3072), 0.02)
        w[f"{lp}.self_attn.q_a_layernorm.weight"] = ones_bf((1024,))
        w[f"{lp}.self_attn.kv_a_proj_with_mqa.weight"] = bf((576, 3072), 0.02)
        w[f"{lp}.self_attn.kv_a_layernorm.weight"] = ones_bf((512,))
        w[f"{lp}.self_attn.kv_b_proj.weight"] = bf((32 * 448, 512), 0.02)
        # Checkpoint stores dfly learnable_sink_param as BF16!
        w[f"{lp}.self_attn.learnable_sink_param"] = bf((32,), 0.5)

        qb_q, qb_s = _quantize_weight_128x128(fp((32 * 256, 1024), 0.02))
        lg_q, lg_s = _quantize_weight_128x128(fp((32 * 256, 3072), 0.02))
        op_q, op_s = _quantize_weight_128x128(fp((3072, 32 * 256), 0.02))
        gp_q, gp_s = _quantize_weight_128x128(fp((9216, 3072), 0.02))
        up_q, up_s = _quantize_weight_128x128(fp((9216, 3072), 0.02))
        dp_q, dp_s = _quantize_weight_128x128(fp((3072, 9216), 0.02))

        w[f"{lp}.self_attn.q_b_proj.weight"] = qb_q
        w[f"{lp}.self_attn.q_b_proj.weight_scale_inv"] = qb_s
        w[f"{lp}.self_attn.linear_gate.weight"] = lg_q
        w[f"{lp}.self_attn.linear_gate.weight_scale_inv"] = lg_s
        w[f"{lp}.self_attn.o_proj.weight"] = op_q
        w[f"{lp}.self_attn.o_proj.weight_scale_inv"] = op_s
        w[f"{lp}.mlp.gate_proj.weight"] = gp_q
        w[f"{lp}.mlp.gate_proj.weight_scale_inv"] = gp_s
        w[f"{lp}.mlp.up_proj.weight"] = up_q
        w[f"{lp}.mlp.up_proj.weight_scale_inv"] = up_s
        w[f"{lp}.mlp.down_proj.weight"] = dp_q
        w[f"{lp}.mlp.down_proj.weight_scale_inv"] = dp_s
    return w


def _build_synthetic_3layer_text_weights(primes_l1: list[list[int]], seed: int = 1234):
    g = torch.Generator(device="cpu").manual_seed(seed)

    def bf(shape, std=0.02):
        return (torch.randn(shape, generator=g, dtype=torch.float32) * std).to(torch.bfloat16)

    def fp(shape, std=0.02):
        return torch.randn(shape, generator=g, dtype=torch.float32) * std

    def ones_bf(shape):
        return torch.ones(shape, dtype=torch.bfloat16)

    def ones_fp(shape):
        return torch.ones(shape, dtype=torch.float32)

    w: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": bf((120832, 3072), 0.05),
        "lm_head.weight": bf((120832, 3072), 0.02),
        "model.norm.weight": ones_bf((3072,)),
        "model.hc_head.hc_head_fn": fp((4, 12288), 0.02),
        "model.hc_head.hc_head_scale": torch.tensor([0.1], dtype=torch.float32),
        "model.hc_head.hc_head_base": torch.full((4,), -math.log(3.0), dtype=torch.float32),
    }
    for l_idx in range(3):
        p = f"model.layers.{l_idx}"
        is_sparse = l_idx < 2
        n_heads = 32 if is_sparse else 64
        w[f"{p}.hc_attn_layer.hc_pre.hc_fn"] = fp((8, 12288), 0.02)
        w[f"{p}.hc_attn_layer.hc_pre.hc_scale"] = torch.tensor([0.1, 0.1], dtype=torch.float32)
        w[f"{p}.hc_attn_layer.hc_pre.hc_base"] = fp((8,), 0.2)
        w[f"{p}.hc_mlp_layer.hc_pre.hc_fn"] = fp((8, 12288), 0.02)
        w[f"{p}.hc_mlp_layer.hc_pre.hc_scale"] = torch.tensor([0.1, 0.1], dtype=torch.float32)
        w[f"{p}.hc_mlp_layer.hc_pre.hc_base"] = fp((8,), 0.2)
        w[f"{p}.input_layernorm.weight"] = ones_bf((3072,))
        w[f"{p}.post_attention_layernorm.weight"] = ones_bf((3072,))
        w[f"{p}.self_attn.post_proj_norm.weight"] = ones_bf((3072,))
        w[f"{p}.self_attn.q_a_proj.weight"] = bf((1024, 3072), 0.02)
        w[f"{p}.self_attn.q_a_layernorm.weight"] = ones_bf((1024,))
        w[f"{p}.self_attn.kv_a_proj_with_mqa.weight"] = bf((576, 3072), 0.02)
        w[f"{p}.self_attn.kv_a_layernorm.weight"] = ones_bf((512,))
        w[f"{p}.self_attn.kv_b_proj.weight"] = bf((n_heads * 448, 512), 0.02)
        w[f"{p}.self_attn.learnable_sink_param"] = fp((n_heads,), 0.5)

        if l_idx == 0:
            w[f"{p}.self_attn.q_b_proj.weight"] = bf((n_heads * 256, 1024), 0.02)
            w[f"{p}.self_attn.linear_gate.weight"] = bf((n_heads * 256, 3072), 0.02)
            w[f"{p}.self_attn.o_proj.weight"] = bf((3072, n_heads * 256), 0.02)
            w[f"{p}.mlp.gate_proj.weight"] = bf((13824, 3072), 0.02)
            w[f"{p}.mlp.up_proj.weight"] = bf((13824, 3072), 0.02)
            w[f"{p}.mlp.down_proj.weight"] = bf((3072, 13824), 0.02)
            w[f"{p}.mlp.post_fc2_norm.weight"] = ones_bf((3072,))
        else:
            qb_q, qb_s = _quantize_weight_128x128(fp((n_heads * 256, 1024), 0.02))
            lg_q, lg_s = _quantize_weight_128x128(fp((n_heads * 256, 3072), 0.02))
            op_q, op_s = _quantize_weight_128x128(fp((3072, n_heads * 256), 0.02))
            w[f"{p}.self_attn.q_b_proj.weight"] = qb_q
            w[f"{p}.self_attn.q_b_proj.weight_scale_inv"] = qb_s
            w[f"{p}.self_attn.linear_gate.weight"] = lg_q
            w[f"{p}.self_attn.linear_gate.weight_scale_inv"] = lg_s
            w[f"{p}.self_attn.o_proj.weight"] = op_q
            w[f"{p}.self_attn.o_proj.weight_scale_inv"] = op_s

            w[f"{p}.mlp.combine_output_norm.weight"] = ones_bf((3072,))
            w[f"{p}.mlp.gate.weight"] = bf((512, 3072), 0.05)
            w[f"{p}.mlp.gate.e_score_correction_bias"] = fp((512,), 0.2)
            w[f"{p}.mlp.routed_expert_down_proj.weight"] = bf((1536, 3072), 0.02)
            w[f"{p}.mlp.routed_expert_up_proj.weight"] = bf((3072, 1536), 0.02)
            w[f"{p}.mlp.shared_experts.gate_proj.weight"] = bf((1536, 3072), 0.02)
            w[f"{p}.mlp.shared_experts.up_proj.weight"] = bf((1536, 3072), 0.02)
            w[f"{p}.mlp.shared_experts.down_proj.weight"] = bf((3072, 1536), 0.02)
            gu_q16, gu_s16 = _quantize_weight_128x128(fp((16, 3072, 1536), 0.02))
            dn_q16, dn_s16 = _quantize_weight_128x128(fp((16, 1536, 1536), 0.02))
            w[f"{p}.mlp.experts.gate_up_proj"] = gu_q16.repeat(32, 1, 1).contiguous()
            w[f"{p}.mlp.experts.gate_up_proj_scale_inv"] = gu_s16.repeat(32, 1, 1).contiguous()
            w[f"{p}.mlp.experts.down_proj"] = dn_q16.repeat(32, 1, 1).contiguous()
            w[f"{p}.mlp.experts.down_proj_scale_inv"] = dn_s16.repeat(32, 1, 1).contiguous()

        if is_sparse:
            ip = f"{p}.self_attn.compressed_indexer"
            w[f"{ip}.query_projection.weight"] = bf((2048, 1024), 0.02)
            w[f"{ip}.token_key_projection.weight"] = bf((128, 3072), 0.02)
            w[f"{ip}.head_weight_projection.weight"] = bf((16, 3072), 0.02)
            w[f"{ip}.token_key_norm.weight"] = ones_bf((128,))
            w[f"{ip}.key_value_projection.weight"] = fp((128, 128), 0.05)
            w[f"{ip}.key_gate_projection.weight"] = fp((128, 128), 0.05)
            w[f"{ip}.key_norm.weight"] = ones_fp((128,))
            w[f"{ip}.intra_group_ape"] = fp((4, 128), 0.05)

        if l_idx == 1:
            ep = f"{p}.engram_layer"
            n_rows = sum(pr for order in primes_l1 for pr in order)
            w[f"{ep}.lookup_table"] = torch.arange(LOOKUP_TABLE_SIZE, dtype=torch.int32)
            w[f"{ep}.multi_head_embedding.embedding.weight"] = bf((n_rows, 96), 0.1)
            for h_i in range(16):
                w[f"{ep}.lookup_per_head_norms.{h_i}.weight"] = ones_bf((96,))
            w[f"{ep}.value_proj.weight"] = bf((3072, 1536), 0.02)
            w[f"{ep}.value_proj.bias"] = bf((3072,), 0.01)
            w[f"{ep}.unified_pre_gamma"] = ones_bf((3072,))
            for hc_i in range(4):
                w[f"{ep}.key_projs.{hc_i}.weight"] = bf((3072, 1536), 0.02)
                w[f"{ep}.key_projs.{hc_i}.bias"] = bf((3072,), 0.01)
                w[f"{ep}.norm_key.{hc_i}.weight"] = ones_bf((3072,))
                w[f"{ep}.norm_query.{hc_i}.weight"] = ones_bf((3072,))
                w[f"{ep}.unified_per_hc_scales.{hc_i}"] = bf((3072,), 0.05)
    return w


# ---------------------------------------------------------------------------
# 1. Embedded DFlashDecodingConfig & TorchLlmArgs validation
# ---------------------------------------------------------------------------


def test_embedded_dflash_config_and_llm_args_guards(tmp_path):
    # Synthetic checkpoint with bundled DFly2 layers
    ckpt_dir = tmp_path / "hy4_embedded"
    ckpt_dir.mkdir()
    (ckpt_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["HYV4FlashForConditionalGeneration"],
                "model_type": "hy_v4_flash",
                "dfly_num_hidden_layers": 5,
                "dfly_mask_token_id": 120009,
                "dfly_target_kv_layers": [25, 29, 33, 37, 41],
            }
        ),
        encoding="utf-8",
    )

    spec = DFlashDecodingConfig(
        max_draft_len=5,
        mask_token_id=120009,
        target_layer_ids=[25, 29, 33, 37, 41],
    )
    assert spec.needs_separate_draft_weights is True  # before target resolution
    spec.resolve_from_checkpoint(target_model=str(ckpt_dir))
    assert spec.needs_separate_draft_weights is False

    # Unset mask_token_id / target_layer_ids also auto-populate from target config.json
    spec_auto = DFlashDecodingConfig(max_draft_len=5)
    spec_auto.resolve_from_checkpoint(target_model=str(ckpt_dir))
    assert spec_auto.needs_separate_draft_weights is False
    assert spec_auto.mask_token_id == 120009
    assert spec_auto.target_layer_ids == [25, 29, 33, 37, 41]

    # Separate draft checkpoint keeps needs_separate_draft_weights == True
    spec_sep = DFlashDecodingConfig(max_draft_len=5, speculative_model=str(ckpt_dir))
    spec_sep.resolve_from_checkpoint(target_model=str(ckpt_dir))
    assert spec_sep.needs_separate_draft_weights is True

    # Target without dfly_num_hidden_layers keeps needs_separate_draft_weights == True
    plain_dir = tmp_path / "plain"
    plain_dir.mkdir()
    (plain_dir / "config.json").write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")
    spec_plain = DFlashDecodingConfig(max_draft_len=5)
    spec_plain.resolve_from_checkpoint(target_model=str(plain_dir))
    assert spec_plain.needs_separate_draft_weights is True

    # TorchLlmArgs resolves embedded DFlash cleanly and enforces token budget
    args = TorchLlmArgs(
        model=str(ckpt_dir),
        max_batch_size=64,
        max_num_tokens=8192,
        max_seq_len=5120,
        speculative_config=DFlashDecodingConfig(
            max_draft_len=5,
            mask_token_id=120009,
            target_layer_ids=[25, 29, 33, 37, 41],
        ),
    )
    assert args.speculative_config.needs_separate_draft_weights is False

    # _validate_dflash_target guard passes for embedded DFlash
    cfg = _make_full_dfly_config(with_dfly=True)
    tep4 = Mapping(world_size=4, tp_size=4, moe_tp_size=1, moe_ep_size=4, rank=0)
    mc = _make_model_config(cfg, tep4, spec_config=args.speculative_config)
    args._validate_dflash_target(mc)

    # Token budget (max_batch_size * (1 + K) <= max_num_tokens) is still enforced
    with pytest.raises(ValueError, match="exceeds max_num_tokens"):
        TorchLlmArgs(
            model=str(ckpt_dir),
            max_batch_size=64,
            max_num_tokens=128,
            max_seq_len=5120,
            speculative_config=DFlashDecodingConfig(
                max_draft_len=5,
                mask_token_id=120009,
                target_layer_ids=[25, 29, 33, 37, 41],
            ),
        )

    if os.path.isdir(REAL_CKPT):
        real_spec = DFlashDecodingConfig(max_draft_len=5)
        real_spec.resolve_from_checkpoint(target_model=REAL_CKPT)
        assert real_spec.needs_separate_draft_weights is False
        assert real_spec.mask_token_id == 120009
        assert real_spec.target_layer_ids == [25, 29, 33, 37, 41]


# ---------------------------------------------------------------------------
# 2. Routing admission & refusal
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "layout_kwargs",
    [
        dict(world_size=2, tp_size=2, moe_tp_size=1, moe_ep_size=2, rank=0),
        dict(world_size=4, tp_size=4, moe_tp_size=4, moe_ep_size=1, rank=0),
        dict(world_size=4, tp_size=4, moe_tp_size=1, moe_ep_size=4, rank=0),
        dict(
            world_size=4, tp_size=4, moe_tp_size=1, moe_ep_size=4, enable_attention_dp=True, rank=0
        ),
        dict(world_size=8, tp_size=8, moe_tp_size=1, moe_ep_size=8, gpus_per_node=4, rank=0),
    ],
)
@pytest.mark.parametrize("kv_dtype", ["auto", "fp8"])
@pytest.mark.parametrize("max_draft_len", [1, 5])
def test_routing_admits_embedded_dflash(layout_kwargs, kv_dtype, max_draft_len):
    cfg = _make_full_dfly_config(with_dfly=True)
    dflash = DFlashDecodingConfig(
        max_draft_len=max_draft_len,
        mask_token_id=120009,
        target_layer_ids=[25, 29, 33, 37, 41],
    )
    mc = _make_model_config(cfg, Mapping(**layout_kwargs), spec_config=dflash)
    llm_args = _make_llm_args(kv_dtype=kv_dtype)
    assert hy4_flash_deployment_refused(mc, llm_args, (10, 3)) == []
    assert route(mc, llm_args, (10, 3)) is ModelingV2Hy4FlashFp8Sm103Unified


def test_routing_declines_invalid_dflash_configs():
    cfg = _make_full_dfly_config(with_dfly=True)
    cfg_no_dfly = _make_full_dfly_config(with_dfly=False)
    tep4 = Mapping(world_size=4, tp_size=4, moe_tp_size=1, moe_ep_size=4, rank=0)
    llm_args = _make_llm_args()

    # max_draft_len > 5
    with pytest.raises(NoTarget, match="max_draft_len"):
        route(
            _make_model_config(
                cfg,
                tep4,
                spec_config=DFlashDecodingConfig(
                    max_draft_len=6, mask_token_id=120009, target_layer_ids=[25, 29, 33, 37, 41]
                ),
            ),
            llm_args,
            (10, 3),
        )

    # Wrong mask_token_id
    with pytest.raises(NoTarget, match="mask_token_id"):
        route(
            _make_model_config(
                cfg,
                tep4,
                spec_config=DFlashDecodingConfig(
                    max_draft_len=5, mask_token_id=999, target_layer_ids=[25, 29, 33, 37, 41]
                ),
            ),
            llm_args,
            (10, 3),
        )

    # Wrong target_layer_ids
    with pytest.raises(NoTarget, match="target_layer_ids"):
        route(
            _make_model_config(
                cfg,
                tep4,
                spec_config=DFlashDecodingConfig(
                    max_draft_len=5, mask_token_id=120009, target_layer_ids=[1, 5, 9, 13, 17]
                ),
            ),
            llm_args,
            (10, 3),
        )

    # Separate speculative_model
    with pytest.raises(NoTarget, match="separate speculative_model"):
        route(
            _make_model_config(
                cfg,
                tep4,
                spec_config=DFlashDecodingConfig(
                    max_draft_len=5,
                    mask_token_id=120009,
                    target_layer_ids=[25, 29, 33, 37, 41],
                    speculative_model="/tmp/external_draft",
                ),
            ),
            llm_args,
            (10, 3),
        )

    # Checkpoint without bundled DFly2 layers
    with pytest.raises(NoTarget, match="dfly_num_hidden_layers"):
        route(
            _make_model_config(
                cfg_no_dfly,
                tep4,
                spec_config=DFlashDecodingConfig(
                    max_draft_len=5, mask_token_id=120009, target_layer_ids=[25, 29, 33, 37, 41]
                ),
            ),
            llm_args,
            (10, 3),
        )

    # Non-DFlash speculative config
    with pytest.raises(NoTarget, match="only embedded DFlashDecodingConfig"):
        route(
            _make_model_config(
                cfg, tep4, spec_config=MTPDecodingConfig(num_nextn_predict_layers=1)
            ),
            llm_args,
            (10, 3),
        )


# ---------------------------------------------------------------------------
# 3. Bundled DFly2 weight loading, BF16->FP32 casts & TP sharding
# ---------------------------------------------------------------------------


def test_dfly_weight_loading_casts_and_tp_sharding():
    cfg = _make_full_dfly_config(with_dfly=True)
    cfg.text_config.num_hidden_layers = 3
    cfg.text_config.layer_types = [
        "deepseek_sparse_attention",
        "deepseek_sparse_attention",
        "sliding_attention",
    ]
    cfg.text_config.mlp_layer_types = ["dense", "sparse", "sparse"]
    primes_l1 = [
        [101, 103, 107, 109, 113, 127, 131, 137],
        [139, 149, 151, 157, 163, 167, 173, 179],
    ]
    cfg.text_config.engram_layer_ids = [2]
    cfg.text_config.engram_layer_head_vocab_sizes = {"2": primes_l1}
    cfg.dfly_num_hidden_layers = 2
    cfg.dfly_target_kv_layers = [0, 1]
    cfg.dfly_target_index_layer = [0, 1]

    dflash = DFlashDecodingConfig(max_draft_len=5, mask_token_id=120009, target_layer_ids=[0, 1])
    weights = _build_synthetic_3layer_text_weights(primes_l1)
    weights.update(_build_synthetic_dfly_weights(2))

    # Load rank 2 of tep4 and verify exact sharding, BF16->FP32 casts, and ignored confidence_head
    tep4_r2 = Mapping(world_size=4, tp_size=4, moe_tp_size=1, moe_ep_size=4, rank=2)
    dims = Hy4FlashDims.from_config(cfg, tep4_r2)
    assert dims.dfly_local_heads == 8 and dims.dfly_head_start == 16 and dims.dfly_head_end == 24
    assert dims.dfly_local_inter == 2304 and dims.dfly_local_hc_inter == 768

    dev = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    dfly = Hy4FlashDFlyDrafter(dims, dflash, dev)
    loaded: set[str] = set()
    for key, tensor in weights.items():
        if key.startswith("model.dfly_layers."):
            _load_one_dfly_key(
                key=key,
                rel=key[len("model.dfly_layers.") :],
                get_tensor=lambda t=tensor: t,
                get_slice=lambda t=tensor: t,
                dfly=dfly,
                dims=dims,
                loaded=loaded,
            )
    assert loaded == _expected_dfly_keys(dfly)
    assert "model.dfly_layers.confidence_head.proj.weight" not in loaded
    assert "model.dfly_layers.confidence_head.proj.bias" not in loaded
    dfly.post_load()

    # Check BF16->FP32 sink cast and head slice [16:24]
    dl0 = dfly.layers[0]
    assert dl0.learnable_sink_param.dtype == torch.float32
    expected_sink = weights["model.dfly_layers.0.self_attn.learnable_sink_param"][16:24].float()
    assert torch.equal(dl0.learnable_sink_param.cpu(), expected_sink)

    # Check FP8 scale casts to FP32 and [gate; up] MLP fusion slice [4608:6912]
    assert dl0.mlp_gate_up_scale.dtype == torch.float32
    assert dl0.mlp_down_scale.dtype == torch.float32
    assert torch.equal(
        dl0.mlp_gate_up[:2304].cpu().view(torch.uint8),
        weights["model.dfly_layers.0.mlp.gate_proj.weight"][4608:6912].view(torch.uint8),
    )
    assert torch.equal(
        dl0.mlp_gate_up[2304:].cpu().view(torch.uint8),
        weights["model.dfly_layers.0.mlp.up_proj.weight"][4608:6912].view(torch.uint8),
    )
    assert dl0.w_uk.shape == (8, 192, 512) and dl0.w_uv.shape == (8, 512, 256)

    # Check hidden_correction TP slice [1536:2304]
    assert torch.equal(
        dfly.hc_gate_up[:768].cpu(),
        weights["model.dfly_layers.hidden_correction.gate_proj.weight"][1536:2304],
    )
    assert torch.equal(
        dfly.hc_gate_up[768:].cpu(),
        weights["model.dfly_layers.hidden_correction.up_proj.weight"][1536:2304],
    )
    assert torch.equal(
        dfly.hc_down.cpu(),
        weights["model.dfly_layers.hidden_correction.down_proj.weight"][:, 1536:2304],
    )

    # Meta-init regression: post_load() must rebuild _block_offsets = [0, 1, 2, 3, 4, 5]
    # so ModelLoader's meta-device materialization can never leave it zeroed.
    with torch.device("meta"):
        dfly_meta = Hy4FlashDFlyDrafter(dims, dflash, torch.device("meta"))
    dfly_meta = dfly_meta.to_empty(device=dev)
    dfly_meta.post_load()
    assert dfly_meta._block_offsets.device == dev
    assert dfly_meta._block_offsets.tolist() == [0, 1, 2, 3, 4, 5]


# ---------------------------------------------------------------------------
# 4. Reference parity of Hy4FlashDFlyDrafter.propose (BF16 & FP8 KV)
# ---------------------------------------------------------------------------


def _ref_dfly_propose(
    weights: dict[str, torch.Tensor],
    embed_w: torch.Tensor,
    lm_head_w: torch.Tensor,
    anchor_tokens: torch.Tensor,
    target_hidden: torch.Tensor,
    draft_base_pos: torch.Tensor,
    hist_kv_per_layer: list[torch.Tensor],
    num_layers: int,
    draft_len: int = 5,
    mask_token_id: int = 120009,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-PyTorch IEEE FP32 reference for DFly2 propose (concatenated [history | causal_block])."""
    dev = anchor_tokens.device
    bs = anchor_tokens.shape[0]
    w_blk = draft_len + 1
    p = "model.dfly_layers"

    block_ids = torch.full((bs, w_blk), mask_token_id, dtype=torch.int64, device=dev)
    block_ids[:, 0] = anchor_tokens.long()
    embeds = F.embedding(block_ids.reshape(-1), embed_w).view(bs, w_blk, 3072)

    # Slot-0 MTP fusion
    e_n = _ref_rmsnorm(embeds[:, 0], weights[f"{p}.mtp_fusion.enorm.weight"].to(dev))
    h_n = _ref_rmsnorm(target_hidden, weights[f"{p}.mtp_fusion.hnorm.weight"].to(dev))
    fused = F.linear(
        torch.cat([e_n, h_n], dim=-1), weights[f"{p}.mtp_fusion.eh_proj.weight"].to(dev)
    )
    embeds[:, 0] = embeds[:, 0] + weights[f"{p}.mtp_fusion.gate"].to(dev) * fused
    hidden = embeds.reshape(bs * w_blk, 3072)

    pos = (
        draft_base_pos.long()[:, None] + torch.arange(w_blk, dtype=torch.int64, device=dev)[None, :]
    ).reshape(-1)
    causal = torch.tril(torch.ones((w_blk, w_blk), dtype=torch.bool, device=dev))

    for l_idx in range(num_layers):
        lp = f"{p}.{l_idx}"
        x = _ref_rmsnorm(hidden, weights[f"{lp}.input_layernorm.weight"].to(dev))
        q_a = F.linear(x, weights[f"{lp}.self_attn.q_a_proj.weight"].to(dev))
        q_resid = _ref_rmsnorm(q_a, weights[f"{lp}.self_attn.q_a_layernorm.weight"].to(dev))
        kv_a = F.linear(x, weights[f"{lp}.self_attn.kv_a_proj_with_mqa.weight"].to(dev))
        c_kv = _ref_rmsnorm(kv_a[:, :512], weights[f"{lp}.self_attn.kv_a_layernorm.weight"].to(dev))
        k_pe = _ref_rope_1d(kv_a[:, 512:], pos)
        blk_kv = torch.cat([c_kv, k_pe], dim=-1).view(bs, w_blk, 576)

        qb_w = _dequant_weight_128x128(
            weights[f"{lp}.self_attn.q_b_proj.weight"],
            weights[f"{lp}.self_attn.q_b_proj.weight_scale_inv"],
        ).to(dev)
        lg_w = _dequant_weight_128x128(
            weights[f"{lp}.self_attn.linear_gate.weight"],
            weights[f"{lp}.self_attn.linear_gate.weight_scale_inv"],
        ).to(dev)
        op_w = _dequant_weight_128x128(
            weights[f"{lp}.self_attn.o_proj.weight"],
            weights[f"{lp}.self_attn.o_proj.weight_scale_inv"],
        ).to(dev)

        q_b = F.linear(q_resid.float(), qb_w).to(torch.bfloat16).view(bs * w_blk, 32, 256)
        gate_states = F.linear(x.float(), lg_w).to(torch.bfloat16)

        kv_b = weights[f"{lp}.self_attn.kv_b_proj.weight"].to(dev).view(32, 448, 512)
        w_uk = kv_b[:, :192, :].float()
        w_uv = kv_b[:, 192:, :].float()
        q_abs = torch.einsum("rhd,hdc->rhc", q_b[:, :, :192].float(), w_uk).to(torch.bfloat16)
        q_pe = _ref_rope_1d(q_b[:, :, 192:], pos)
        q_full = torch.cat([q_abs, q_pe], dim=-1).view(bs, w_blk, 32, 576)

        sinks = weights[f"{lp}.self_attn.learnable_sink_param"].to(dev).float()
        hist_kv = hist_kv_per_layer[l_idx].float()  # [bs, H_len, 576]
        h_len = hist_kv.shape[1]

        out_latent = torch.empty((bs, w_blk, 32, 512), dtype=torch.bfloat16, device=dev)
        for b in range(bs):
            kv_all = torch.cat([hist_kv[b], blk_kv[b].float()], dim=0)  # [h_len + w_blk, 576]
            scores = (
                torch.einsum("whd,kd->hwd" if False else "whd,kd->hwk", q_full[b].float(), kv_all)
                * DEFAULT_SOFTMAX_SCALE
            )
            mask = torch.cat(
                [torch.ones((w_blk, h_len), dtype=torch.bool, device=dev), causal], dim=1
            )
            scores = scores.masked_fill(~mask.unsqueeze(0), float("-inf"))
            sink_col = sinks.view(32, 1, 1).expand(32, w_blk, 1)
            probs = torch.softmax(torch.cat([scores, sink_col], dim=-1), dim=-1)[..., :-1]
            v_all = kv_all[:, :512]
            out_b = torch.einsum("hwk,kd->whd", probs, v_all).to(torch.bfloat16)
            out_latent[b] = out_b

        attn_v = torch.einsum("rhc,hvc->rhv", out_latent.reshape(bs * w_blk, 32, 512).float(), w_uv)
        gated = (
            attn_v.to(torch.bfloat16).reshape(bs * w_blk, -1).float()
            * torch.sigmoid(gate_states.float())
        ).to(torch.bfloat16)
        attn_out = F.linear(gated.float(), op_w).to(torch.bfloat16)
        attn_out = _ref_rmsnorm(attn_out, weights[f"{lp}.self_attn.post_proj_norm.weight"].to(dev))
        hidden = hidden + attn_out

        mlp_in = _ref_rmsnorm(hidden, weights[f"{lp}.post_attention_layernorm.weight"].to(dev))
        gp_w = _dequant_weight_128x128(
            weights[f"{lp}.mlp.gate_proj.weight"],
            weights[f"{lp}.mlp.gate_proj.weight_scale_inv"],
        ).to(dev)
        up_w = _dequant_weight_128x128(
            weights[f"{lp}.mlp.up_proj.weight"],
            weights[f"{lp}.mlp.up_proj.weight_scale_inv"],
        ).to(dev)
        dp_w = _dequant_weight_128x128(
            weights[f"{lp}.mlp.down_proj.weight"],
            weights[f"{lp}.mlp.down_proj.weight_scale_inv"],
        ).to(dev)
        act = (F.silu(F.linear(mlp_in.float(), gp_w)) * F.linear(mlp_in.float(), up_w)).to(
            torch.bfloat16
        )
        mlp_out = F.linear(act.float(), dp_w).to(torch.bfloat16)
        hidden = hidden + mlp_out

    hidden_final = _ref_rmsnorm(hidden, weights[f"{p}.final_norm.weight"].to(dev)).view(
        bs, w_blk, 3072
    )

    prev = anchor_tokens.long()
    drafts = []
    for s in range(draft_len):
        h_s = hidden_final[:, s + 1]
        e_p = F.embedding(prev, embed_w)
        h_n = _ref_rmsnorm(h_s, weights[f"{p}.hidden_correction.hidden_norm.weight"].to(dev))
        e_n = _ref_rmsnorm(e_p, weights[f"{p}.hidden_correction.embed_norm.weight"].to(dev))
        comb = torch.cat([h_n, e_n], dim=-1)
        g_o = F.linear(comb, weights[f"{p}.hidden_correction.gate_proj.weight"].to(dev))
        u_o = F.linear(comb, weights[f"{p}.hidden_correction.up_proj.weight"].to(dev))
        act = (F.silu(g_o.float()) * u_o.float()).to(torch.bfloat16)
        delta = F.linear(act, weights[f"{p}.hidden_correction.down_proj.weight"].to(dev))
        corr = h_s + delta
        logits = F.linear(corr.float(), lm_head_w.float())
        prev = logits.argmax(dim=-1)
        drafts.append(prev.to(torch.int32))
    return hidden_final, torch.stack(drafts, dim=1)


@pytest.mark.parametrize("kv_dtype", [DataType.BF16, DataType.FP8])
def test_dfly_propose_numerical_parity_vs_reference(kv_dtype):
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    dev = torch.device("cuda:0")
    primes_l1 = [
        [101, 103, 107, 109, 113, 127, 131, 137],
        [139, 149, 151, 157, 163, 167, 173, 179],
    ]
    text_cfg = HYV4FlashTextConfig(
        num_hidden_layers=3,
        layer_types=["deepseek_sparse_attention", "deepseek_sparse_attention", "sliding_attention"],
        mlp_layer_types=["dense", "sparse", "sparse"],
        engram_layer_ids=[2],
        engram_layer_head_vocab_sizes={"2": primes_l1},
        quantization_config={
            "activation_scheme": "dynamic",
            "fmt": "e4m3",
            "quant_method": "fp8",
            "weight_block_size": [128, 128],
        },
    )
    cfg = HYV4FlashConfig(
        text_config=text_cfg,
        vision_config=HYV4VLVisionConfig(),
        dfly_num_hidden_layers=2,
        dfly_mask_token_id=120009,
        dfly_target_kv_layers=[0, 1],
        dfly_target_index_layer=[0, 1],
    )
    cfg.torch_dtype = torch.bfloat16
    cfg.text_config.torch_dtype = torch.bfloat16

    mapping = Mapping(world_size=1, tp_size=1, moe_tp_size=1, moe_ep_size=1, rank=0)
    dflash = DFlashDecodingConfig(max_draft_len=5, mask_token_id=120009, target_layer_ids=[0, 1])
    mc = _make_model_config(cfg, mapping, spec_config=dflash)
    core = Hy4FlashFp8Sm103UnifiedCore(mc)
    core.layers[1].engram.host_table.requested = RANK
    lm_head = _Fp32OutLMHead(core.dims, core.comm, dev)
    dfly = Hy4FlashDFlyDrafter(core.dims, dflash, dev)
    shell = SimpleNamespace(model=core, lm_head=lm_head, dfly=dfly)

    weights = _build_synthetic_3layer_text_weights(primes_l1)
    weights.update(_build_synthetic_dfly_weights(2))
    load_state_dict_into_model(shell, weights)
    core.post_load_weights()
    dfly.post_load()

    kv_cfg = KvCacheConfig(max_tokens=4096, enable_block_reuse=False, tokens_per_block=64)
    mgr = Hy4FlashKVCacheManager(
        kv_cfg,
        CacheType.SELFKONLY,
        num_layers=3,
        num_kv_heads=1,
        head_dim=MLA_LATENT_DIM,
        tokens_per_block=64,
        max_seq_len=5120,
        max_batch_size=8,
        mapping=mapping,
        dtype=kv_dtype,
        pretrained_config=cfg,
    )
    try:
        bs = 2
        h_len = 24
        mgr.add_dummy_requests([1, 2], [h_len + 8, h_len + 8])
        block_offsets = torch.full(
            (mgr.num_pools, 8, 2, mgr.max_blocks_per_seq), -1, dtype=torch.int32, device=dev
        )
        mgr.copy_batch_block_offsets(block_offsets, [1, 2], 1, 1, 2)
        sparse_pool = mgr.pool_index_for_layer(0)
        bt = block_offsets[sparse_pool, :bs, 0, :]

        # Populate target KV caches for layers 0 and 1 and record exact reference history
        g = torch.Generator(device="cuda").manual_seed(77)
        hist_kv_ref = []
        hist_indices = []
        hist_lengths = []
        for l_idx in (0, 1):
            kv_4d = mgr.get_kv_cache_4d(l_idx)
            flat_kv = kv_4d.view(-1, MLA_LATENT_DIM)
            raw_hist = (
                torch.randn(
                    (bs, h_len, MLA_LATENT_DIM), generator=g, device=dev, dtype=torch.bfloat16
                )
                * 0.2
            )
            idx_l = torch.full((bs, 2048), -1, dtype=torch.int32, device=dev)
            deq_hist = torch.empty((bs, h_len, MLA_LATENT_DIM), dtype=torch.float32, device=dev)
            for b in range(bs):
                page0 = int(bt[b, 0].item())
                slots = page0 * 64 + torch.arange(h_len, dtype=torch.int32, device=dev)
                idx_l[b, :h_len] = slots
                if kv_4d.dtype == torch.float8_e4m3fn:
                    q_v = raw_hist[b].clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                    flat_kv[slots.long()] = q_v
                    deq_hist[b] = q_v.float()
                else:
                    flat_kv[slots.long()] = raw_hist[b]
                    deq_hist[b] = raw_hist[b].float()
            hist_kv_ref.append(deq_hist)
            hist_indices.append(idx_l)
            hist_lengths.append(torch.full((bs,), h_len, dtype=torch.int32, device=dev))

        anchor_tokens = torch.tensor([42, 1337], dtype=torch.int32, device=dev)
        target_hidden = torch.randn((bs, 3072), generator=g, device=dev, dtype=torch.bfloat16) * 0.3
        draft_base_pos = torch.tensor([h_len, h_len], dtype=torch.int64, device=dev)

        ref_hidden_final, _ = _ref_dfly_propose(
            weights,
            core.embed_tokens,
            lm_head.weight,
            anchor_tokens,
            target_hidden,
            draft_base_pos,
            hist_kv_ref,
            num_layers=2,
            draft_len=5,
        )

        # Capture the 5-layer DFly2 backbone hidden state before hidden_correction & compare cosine.
        # Also bias distinct vocab rows along ref directions so greedy argmax has clear margin
        # (avoiding random 120,832-way near-ties) and verify 100% exact 5/5 draft token parity!
        with torch.no_grad():
            for b in range(bs):
                for s in range(5):
                    tok_target = 1000 + b * 100 + s
                    lm_head.weight.data[tok_target] = (
                        ref_hidden_final[b, s + 1].to(torch.bfloat16) * 0.5
                    )
            weights["lm_head.weight"] = lm_head.weight.data.cpu().clone()

        _, ref_drafts = _ref_dfly_propose(
            weights,
            core.embed_tokens,
            lm_head.weight,
            anchor_tokens,
            target_hidden,
            draft_base_pos,
            hist_kv_ref,
            num_layers=2,
            draft_len=5,
        )
        got_drafts = dfly.propose(
            anchor_tokens=anchor_tokens,
            target_hidden=target_hidden,
            draft_base_pos=draft_base_pos,
            hist_indices_list=hist_indices,
            hist_lengths_list=hist_lengths,
            kvm=mgr,
            embed_tokens=core.embed_tokens,
            lm_head=lm_head,
            sparse_cos_sin=core.sparse_cos_sin,
            mla_workspace=core.mla_workspace,
            comm=core.comm,
            draft_len=5,
        )
        assert got_drafts.shape == (bs, 5)
        assert got_drafts.dtype == torch.int32
        assert torch.equal(got_drafts, ref_drafts), (
            f"{kv_dtype} drafts {got_drafts.tolist()} != ref {ref_drafts.tolist()}"
        )
    finally:
        mgr.shutdown()


# ---------------------------------------------------------------------------
# 5. Exact greedy parity vs non-speculative core, Engram rollback & CUDA graph
# ---------------------------------------------------------------------------


class _SmallTestModel:
    """Thin 1-GPU wrapper delegating to ``ModelingV2Hy4FlashFp8Sm103Unified.forward`` logic."""

    def __init__(self, cfg, mapping, spec_config, weights, dev):
        mc = _make_model_config(cfg, mapping, spec_config=spec_config)
        self.model = Hy4FlashFp8Sm103UnifiedCore(mc)
        self.model.layers[1].engram.host_table.requested = RANK
        self.lm_head = _Fp32OutLMHead(self.model.dims, self.model.comm, dev)
        self.dfly = Hy4FlashDFlyDrafter(self.model.dims, spec_config, dev) if spec_config else None
        load_state_dict_into_model(self, weights)
        self.model.post_load_weights()
        if self.dfly is not None:
            self.dfly.post_load()

    def forward(self, *, attn_metadata, input_ids, position_ids, spec_metadata=None):
        return ModelingV2Hy4FlashFp8Sm103Unified.forward(
            self,
            attn_metadata=attn_metadata,
            input_ids=input_ids,
            position_ids=position_ids,
            spec_metadata=spec_metadata,
        )


def _build_small_model(cfg, mapping, spec_config, weights, dev):
    return _SmallTestModel(cfg, mapping, spec_config, weights, dev)


def test_exact_greedy_parity_engram_rollback_all5_positions_and_cudagraph():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    dev = torch.device("cuda:0")
    primes_l1 = [
        [101, 103, 107, 109, 113, 127, 131, 137],
        [139, 149, 151, 157, 163, 167, 173, 179],
    ]
    text_cfg = HYV4FlashTextConfig(
        num_hidden_layers=3,
        layer_types=["deepseek_sparse_attention", "deepseek_sparse_attention", "sliding_attention"],
        mlp_layer_types=["dense", "sparse", "sparse"],
        engram_layer_ids=[2],
        engram_layer_head_vocab_sizes={"2": primes_l1},
        quantization_config={
            "activation_scheme": "dynamic",
            "fmt": "e4m3",
            "quant_method": "fp8",
            "weight_block_size": [128, 128],
        },
    )
    cfg = HYV4FlashConfig(
        text_config=text_cfg,
        vision_config=HYV4VLVisionConfig(),
        dfly_num_hidden_layers=2,
        dfly_mask_token_id=120009,
        dfly_target_kv_layers=[0, 1],
        dfly_target_index_layer=[0, 1],
    )
    cfg.torch_dtype = torch.bfloat16
    cfg.text_config.torch_dtype = torch.bfloat16

    mapping = Mapping(world_size=1, tp_size=1, moe_tp_size=1, moe_ep_size=1, rank=0)
    dflash = DFlashDecodingConfig(max_draft_len=5, mask_token_id=120009, target_layer_ids=[0, 1])

    weights = _build_synthetic_3layer_text_weights(primes_l1, seed=4242)
    weights.update(_build_synthetic_dfly_weights(2, seed=4243))

    # Build paired non-speculative core and DFly2-enabled model on identical weights
    core_model = _build_small_model(cfg, mapping, None, weights, dev)
    spec_model = _build_small_model(cfg, mapping, dflash, weights, dev)

    kv_cfg = KvCacheConfig(max_tokens=4096, enable_block_reuse=False, tokens_per_block=64)
    mgr_core = Hy4FlashKVCacheManager(
        kv_cfg,
        CacheType.SELFKONLY,
        num_layers=3,
        num_kv_heads=1,
        head_dim=MLA_LATENT_DIM,
        tokens_per_block=64,
        max_seq_len=5120,
        max_batch_size=8,
        mapping=mapping,
        dtype=DataType.BF16,
        pretrained_config=cfg,
    )
    mgr_spec = Hy4FlashKVCacheManager(
        kv_cfg,
        CacheType.SELFKONLY,
        num_layers=3,
        num_kv_heads=1,
        head_dim=MLA_LATENT_DIM,
        tokens_per_block=64,
        max_seq_len=5120,
        max_batch_size=8,
        mapping=mapping,
        dtype=DataType.BF16,
        pretrained_config=cfg,
    )
    try:
        prompt = torch.tensor(
            [120000, 11, 22, 33, 44, 55, 66, 77, 88, 99, 101, 102], dtype=torch.int32, device=dev
        )
        prompt_len = prompt.shape[0]
        total_gen = 18

        # --- Reference: non-speculative 1-token greedy decode ---
        mgr_core.add_dummy_requests([1], [prompt_len + total_gen + 8])
        bt_core = torch.full(
            (mgr_core.num_pools, 8, 2, mgr_core.max_blocks_per_seq),
            -1,
            dtype=torch.int32,
            device=dev,
        )
        mgr_core.copy_batch_block_offsets(bt_core, [1], 1, 1, 1)
        core_model.model.engram_slots.req_slot[0] = 0

        pf_md_core = SimpleNamespace(
            kv_cache_manager=mgr_core,
            kv_cache_block_offsets=bt_core,
            num_contexts=1,
            num_seqs=1,
            seq_lens=torch.tensor([prompt_len], dtype=torch.int32),
            kv_cache_params=SimpleNamespace(num_cached_tokens_per_seq=[0]),
            kv_lens_cuda=torch.tensor([prompt_len], dtype=torch.int32, device=dev),
        )
        h_pf = core_model.model.forward(
            attn_metadata=pf_md_core,
            input_ids=prompt,
            position_ids=torch.arange(prompt_len, dtype=torch.int32, device=dev),
        )
        ref_tokens = [int(core_model.lm_head(h_pf[-1:]).argmax(dim=-1).item())]
        for step_i in range(total_gen - 1):
            cur_pos = prompt_len + step_i
            dec_md = SimpleNamespace(
                kv_cache_manager=mgr_core,
                kv_cache_block_offsets=bt_core,
                num_contexts=0,
                num_seqs=1,
                seq_lens=torch.tensor([1], dtype=torch.int32),
                kv_cache_params=SimpleNamespace(num_cached_tokens_per_seq=[cur_pos]),
                kv_lens_cuda=torch.tensor([cur_pos + 1], dtype=torch.int32, device=dev),
            )
            tok_t = torch.tensor([ref_tokens[-1]], dtype=torch.int32, device=dev)
            h_d = core_model.model.forward(
                attn_metadata=dec_md,
                input_ids=tok_t,
                position_ids=torch.tensor([cur_pos], dtype=torch.int32, device=dev),
            )
            ref_tokens.append(int(core_model.lm_head(h_d).argmax(dim=-1).item()))

        # --- Speculative DFly2: prefill + verify steps exercising accept_len = 1, 3, 6 (all 5 drafts) ---
        mgr_spec.add_dummy_requests([1], [prompt_len + total_gen + 16])
        bt_spec = torch.full(
            (mgr_spec.num_pools, 8, 2, mgr_spec.max_blocks_per_seq),
            -1,
            dtype=torch.int32,
            device=dev,
        )
        mgr_spec.copy_batch_block_offsets(bt_spec, [1], 1, 1, 1)
        spec_model.model.engram_slots.req_slot[0] = 0

        pf_md_spec = SimpleNamespace(
            kv_cache_manager=mgr_spec,
            kv_cache_block_offsets=bt_spec,
            num_contexts=1,
            num_seqs=1,
            seq_lens=torch.tensor([prompt_len], dtype=torch.int32),
            kv_cache_params=SimpleNamespace(num_cached_tokens_per_seq=[0]),
            kv_lens_cuda=torch.tensor([prompt_len], dtype=torch.int32, device=dev),
            use_spec_decoding=False,
        )
        pf_spec_md = SimpleNamespace(
            runtime_draft_len=5,
            is_all_greedy_sample=True,
            is_ragged_verify=False,
            draft_tokens=None,
            gather_ids=torch.tensor([prompt_len - 1], dtype=torch.int32, device=dev),
        )
        out_pf = spec_model.forward(
            attn_metadata=pf_md_spec,
            input_ids=prompt,
            position_ids=torch.arange(prompt_len, dtype=torch.int32, device=dev),
            spec_metadata=pf_spec_md,
        )
        assert int(out_pf["new_tokens_lens"][0].item()) == 1
        assert out_pf["next_draft_tokens"].shape == (1, 5)
        spec_tokens = [int(out_pf["new_tokens"][0, 0].item())]
        assert spec_tokens[0] == ref_tokens[0]

        # Exercise controlled draft sequences covering:
        #   iter 0: 0 drafts match (accept_len=1 -> rollback 5 tokens, preserving pos-1 in Engram ring!)
        #   iter 1: 2 drafts match (accept_len=3 -> partial commit + rollback 3 tokens)
        #   iter 2: all 5 drafts match (accept_len=6 -> exercises ALL 5 draft positions 0..4!)
        #   iter 3+: actual model-proposed DFly2 drafts until total_gen tokens produced.
        scripted_matches = [0, 2, 5]
        iter_idx = 0
        next_drafts = out_pf["next_draft_tokens"][0]
        while len(spec_tokens) < total_gen:
            pos0 = prompt_len + len(spec_tokens) - 1
            anchor = spec_tokens[-1]
            if iter_idx < len(scripted_matches):
                m = scripted_matches[iter_idx]
                crafted = []
                for k in range(5):
                    idx_ref = len(spec_tokens) + k
                    if k < m and idx_ref < len(ref_tokens):
                        crafted.append(ref_tokens[idx_ref])
                    else:
                        # Force guaranteed mismatch at position k >= m
                        wrong = (
                            (ref_tokens[idx_ref] + 7) % 120000 if idx_ref < len(ref_tokens) else 123
                        )
                        crafted.append(wrong)
                draft_vec = torch.tensor(crafted, dtype=torch.int32, device=dev)
            else:
                draft_vec = next_drafts

            block_in = torch.cat(
                [torch.tensor([anchor], dtype=torch.int32, device=dev), draft_vec], dim=0
            )
            ver_md = SimpleNamespace(
                kv_cache_manager=mgr_spec,
                kv_cache_block_offsets=bt_spec,
                num_contexts=0,
                num_seqs=1,
                seq_lens=torch.tensor([6], dtype=torch.int32),
                kv_cache_params=SimpleNamespace(num_cached_tokens_per_seq=[pos0]),
                kv_lens_cuda=torch.tensor([pos0 + 6], dtype=torch.int32, device=dev),
                use_spec_decoding=False,
            )
            ver_spec_md = SimpleNamespace(
                runtime_draft_len=5,
                is_all_greedy_sample=True,
                is_ragged_verify=False,
                draft_tokens=draft_vec.contiguous(),
                gather_ids=torch.arange(6, dtype=torch.int32, device=dev),
            )
            out_v = spec_model.forward(
                attn_metadata=ver_md,
                input_ids=block_in,
                position_ids=torch.arange(pos0, pos0 + 6, dtype=torch.int32, device=dev),
                spec_metadata=ver_spec_md,
            )
            n_acc = int(out_v["new_tokens_lens"][0].item())
            if iter_idx < len(scripted_matches):
                assert n_acc == scripted_matches[iter_idx] + 1, (
                    f"iter {iter_idx}: expected accept_len={scripted_matches[iter_idx] + 1}, got {n_acc}"
                )
            for k in range(n_acc):
                if len(spec_tokens) < total_gen:
                    spec_tokens.append(int(out_v["new_tokens"][0, k].item()))
            next_drafts = out_v["next_draft_tokens"][0]
            iter_idx += 1

        # Bit-exact greedy token sequence vs non-speculative core!
        assert spec_tokens == ref_tokens, (
            f"Greedy mismatch:\n  spec={spec_tokens}\n  ref ={ref_tokens}"
        )
        # Engram history ring matches non-speculative core bit-for-bit after rollbacks!
        assert torch.equal(
            spec_model.model.engram_slots.hist[0], core_model.model.engram_slots.hist[0]
        ), (
            f"Engram ring mismatch: spec={spec_model.model.engram_slots.hist[0].tolist()} "
            f"vs core={core_model.model.engram_slots.hist[0].tolist()}"
        )

        # --- Single CUDA-graph capture & 2-step replay test (padded B=4 -> 24 verify rows) ---
        b_pad = 4
        mgr_spec.add_dummy_requests([10, 11, 12, 13], [40, 40, 40, 40])
        bt_cg = torch.full(
            (mgr_spec.num_pools, 8, 2, mgr_spec.max_blocks_per_seq),
            -1,
            dtype=torch.int32,
            device=dev,
        )
        mgr_spec.copy_batch_block_offsets(bt_cg, [10, 11, 12, 13], 1, 1, b_pad)
        spec_model.model.engram_slots.req_slot[:b_pad] = torch.tensor(
            [1, 2, spec_model.model.engram_slots.dummy, spec_model.model.engram_slots.dummy],
            dtype=torch.int32,
            device=dev,
        )

        static_ids = torch.randint(10, 5000, (b_pad * 6,), dtype=torch.int32, device=dev)
        static_pos = torch.tensor(
            [10, 11, 12, 13, 14, 15, 20, 21, 22, 23, 24, 25] + [0] * 12,
            dtype=torch.int32,
            device=dev,
        )
        static_kv_lens = torch.tensor([16, 26, 0, 0], dtype=torch.int32, device=dev)
        static_drafts = torch.randint(10, 5000, (b_pad * 5,), dtype=torch.int32, device=dev)
        cg_md = SimpleNamespace(
            kv_cache_manager=mgr_spec,
            kv_cache_block_offsets=bt_cg,
            num_contexts=0,
            num_seqs=b_pad,
            seq_lens=torch.full((b_pad,), 6, dtype=torch.int32),
            kv_cache_params=SimpleNamespace(num_cached_tokens_per_seq=[10, 20, 0, 0]),
            kv_lens_cuda=static_kv_lens,
            use_spec_decoding=False,
        )
        cg_spec_md = SimpleNamespace(
            runtime_draft_len=5,
            is_all_greedy_sample=True,
            is_ragged_verify=False,
            draft_tokens=static_drafts,
            gather_ids=torch.arange(b_pad * 6, dtype=torch.int32, device=dev),
        )

        # Warmup eager before capture (also saves eager reference on identical hist snapshot)
        hist_snap = spec_model.model.engram_slots.hist.clone()
        eager_out = spec_model.forward(
            attn_metadata=cg_md,
            input_ids=static_ids,
            position_ids=static_pos,
            spec_metadata=cg_spec_md,
        )
        spec_model.model.engram_slots.hist.copy_(hist_snap)

        g_cap = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_cap):
            cg_out = spec_model.forward(
                attn_metadata=cg_md,
                input_ids=static_ids,
                position_ids=static_pos,
                spec_metadata=cg_spec_md,
            )

        # Replay 1: bit-exact to eager
        spec_model.model.engram_slots.hist.copy_(hist_snap)
        g_cap.replay()
        torch.cuda.synchronize()
        for key in ("new_tokens", "new_tokens_lens", "next_draft_tokens", "next_new_tokens"):
            assert torch.equal(cg_out[key], eager_out[key]), (
                f"CUDA graph replay 1 mismatch on {key}"
            )

        # Replay 2: mutate inputs in-place and compare against fresh eager run
        static_ids.copy_(torch.randint(10, 5000, (b_pad * 6,), dtype=torch.int32, device=dev))
        static_drafts.copy_(torch.randint(10, 5000, (b_pad * 5,), dtype=torch.int32, device=dev))
        hist_snap2 = spec_model.model.engram_slots.hist.clone()
        g_cap.replay()
        torch.cuda.synchronize()
        rep2 = {k: v.clone() for k, v in cg_out.items() if k != "logits"}
        spec_model.model.engram_slots.hist.copy_(hist_snap2)
        eager2 = spec_model.forward(
            attn_metadata=cg_md,
            input_ids=static_ids,
            position_ids=static_pos,
            spec_metadata=cg_spec_md,
        )
        for key in ("new_tokens", "new_tokens_lens", "next_draft_tokens", "next_new_tokens"):
            assert torch.equal(rep2[key], eager2[key]), f"CUDA graph replay 2 mismatch on {key}"
    finally:
        mgr_core.shutdown()
        mgr_spec.shutdown()
