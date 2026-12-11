# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Hy4-Flash core ModelingV2 target (``hy4_flash_fp8__sm_103__unified``).

Verifies:
1. ``HYV4FlashConfig`` loading from the real checkpoint, ``is_mla``, and SWA/sparse window mapping.
2. Routing admissions/declines across ``tep2``, ``tp4``, ``tep4``, ``dep4``, ``tep8``, KV dtypes,
   SM checks, DFlash decline, and ModelingV2 feature contracts.
3. ``EngramHostTable`` (CUDA VMM host-NUMA ``node`` and THP ``mmap`` ``rank`` modes, 0 GB HBM,
   bit-exact to HF ``_fp8_round_trip``).
4. ``Hy4FlashKVCacheManager`` hybrid SWA + sparse MLA pools, ``_extra_buffers_per_layer``
   IndexPool views, contiguous ``[P, 1, 64, 576]`` views, and disagg ``page_table_spec``.
5. Weight sharding & ``[gate; up] -> [up; gate]`` swap across ``tep2/tp4/tep4/dep4/tep8``.
6. Full 3-layer (Layer-0 sparse+dense, Layer-1 sparse+MoE+Engram, Layer-2 SWA+MoE) GPU
   numerical parity vs HF ``modeling_hy_v4_flash.py`` math across prefill, decode, CUDA-graph
   capture/replay with padded rows, and both BF16 and FP8 KV caches.
"""

from __future__ import annotations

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
from tensorrt_llm._torch.modeling_v2._features import (
    ChunkedPrefill,
    DecodeCudaGraph,
    KvCacheBlockReuse,
    MoeLoadBalancer,
    OverlapScheduler,
    PrefillCudaGraph,
)
from tensorrt_llm._torch.modeling_v2._router_index import NoTarget, modeling_v2_resolve
from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified.engram_host_table import (
    NODE,
    RANK,
    EngramHostTable,
)
from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified.modeling import (
    Hy4FlashDecodeTarget,
    Hy4FlashFp8Sm103UnifiedCore,
    Hy4FlashPrefillTarget,
    ModelingV2Hy4FlashFp8Sm103Unified,
    _Fp32OutLMHead,
)
from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified.ops.engram import (
    engram_hash_lookback as _ehlb,
)
from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified.ops.engram import (
    engram_uva_gather_norm as _eugn,
)
from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified.pool import (
    INDEX_BYTES_PER_TOKEN,
    MLA_LATENT_DIM,
    TOKENS_PER_BLOCK,
    Hy4FlashKVCacheManager,
)
from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified.weights import (
    FP8_BLOCK,
    Hy4FlashDims,
    load_state_dict_into_model,
)
from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.routing import (
    hy4_flash_deployment_refused,
    route,
)
from tensorrt_llm._torch.pyexecutor.config_utils import (
    get_layer_attention_window,
    is_mla,
    load_pretrained_config,
    resolve_vocab_size,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import Role
from tensorrt_llm._torch.pyexecutor.kv_cache.page_table import ByHead, Replicated
from tensorrt_llm.bindings import DataType
from tensorrt_llm.bindings.internal.batch_manager import CacheType
from tensorrt_llm.llmapi.llm_args import (
    DFlashDecodingConfig,
    KvCacheConfig,
    MoeConfig,
    MoeLoadBalancerConfig,
    TorchLlmArgs,
)
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo

LOOKUP_TABLE_SIZE = _ehlb.LOOKUP_TABLE_SIZE
PAD_ID = _ehlb.PAD_ID
draw_hash_multipliers = _ehlb.draw_hash_multipliers
quantize_engram_rows_fp8 = _eugn.quantize_engram_rows_fp8

REAL_CKPT = os.path.join(
    os.environ.get("LLM_MODELS_ROOT", ""),
    "tencent_hy4-flash-fp8/hf/hf-003107f_orig",
)


def _make_full_hy4_config() -> HYV4FlashConfig:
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
    cfg = HYV4FlashConfig(
        text_config=text,
        vision_config=HYV4VLVisionConfig(),
        architectures=["HYV4FlashForConditionalGeneration"],
    )
    cfg.torch_dtype = torch.bfloat16
    cfg.text_config.torch_dtype = torch.bfloat16
    return cfg


def _make_model_config(
    cfg: HYV4FlashConfig,
    mapping: Mapping,
    quant_algo: QuantAlgo = QuantAlgo.FP8_BLOCK_SCALES,
    spec_config=None,
) -> ModelConfig:
    return ModelConfig(
        pretrained_config=cfg,
        mapping=mapping,
        quant_config=QuantConfig(quant_algo=quant_algo),
        spec_config=spec_config,
    )


def _make_llm_args(
    *,
    kv_dtype: str = "auto",
    enable_block_reuse: bool = False,
    tokens_per_block: int | None = None,
    moe_load_balancer=None,
    max_beam_width: int = 1,
) -> SimpleNamespace:
    kv_kwargs = {"dtype": kv_dtype, "enable_block_reuse": enable_block_reuse}
    if tokens_per_block is not None:
        kv_kwargs["tokens_per_block"] = tokens_per_block
    kv_cfg = KvCacheConfig(**kv_kwargs)
    moe_cfg = MoeConfig(load_balancer=moe_load_balancer)
    return SimpleNamespace(
        kv_cache_config=kv_cfg,
        moe_config=moe_cfg,
        lora_config=None,
        enable_lora=False,
        dwdp_config=None,
        torch_compile_config=None,
        prefill_cuda_graph_backend=TorchLlmArgs.model_fields["prefill_cuda_graph_backend"].default,
        max_beam_width=max_beam_width,
        load_format=TorchLlmArgs.model_fields["load_format"].default,
        cuda_graph_config=None,
        enable_chunked_prefill=False,
        disable_overlap_scheduler=False,
        modeling_v2="require",
    )


# ---------------------------------------------------------------------------
# 1. Config loading & window mapping
# ---------------------------------------------------------------------------


def test_hy4_flash_config_and_window_mapping():
    cfg = _make_full_hy4_config()
    assert is_mla(cfg) is True
    assert resolve_vocab_size(cfg) == 120832
    sparse_layers = [0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41]
    for i in range(42):
        win = get_layer_attention_window(cfg, i)
        if i in sparse_layers:
            assert win is None, f"sparse layer {i} expected None window, got {win}"
        else:
            assert win == 512, f"SWA layer {i} expected 512 window, got {win}"

    if os.path.isdir(REAL_CKPT):
        real_cfg = load_pretrained_config(REAL_CKPT)
        assert isinstance(real_cfg, HYV4FlashConfig)
        assert is_mla(real_cfg) is True
        assert real_cfg.num_hidden_layers == 42
        assert real_cfg.hidden_size == 3072
        assert real_cfg.vocab_size == 120832
        assert real_cfg.torch_dtype == torch.bfloat16
        assert real_cfg.dfly_num_hidden_layers == 5
        assert real_cfg.dfly_mask_token_id == 120009
        for i in range(42):
            expected_win = None if i in sparse_layers else 512
            assert get_layer_attention_window(real_cfg, i) == expected_win
        mc = ModelConfig.from_pretrained(REAL_CKPT)
        assert mc.quant_config.quant_algo == QuantAlgo.FP8_BLOCK_SCALES


# ---------------------------------------------------------------------------
# 2. Routing & ModelingV2 feature contracts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name,mapping_kwargs",
    [
        ("tep2", dict(world_size=2, tp_size=2, moe_tp_size=1, moe_ep_size=2)),
        ("tp4", dict(world_size=4, tp_size=4, moe_tp_size=4, moe_ep_size=1)),
        ("tep4", dict(world_size=4, tp_size=4, moe_tp_size=1, moe_ep_size=4)),
        (
            "dep4",
            dict(
                world_size=4,
                tp_size=4,
                moe_tp_size=1,
                moe_ep_size=4,
                enable_attention_dp=True,
                enable_lm_head_tp_in_adp=False,
            ),
        ),
        ("tep8", dict(world_size=8, tp_size=8, moe_tp_size=1, moe_ep_size=8, gpus_per_node=4)),
    ],
)
@pytest.mark.parametrize("kv_dtype", ["auto", "fp8"])
def test_routing_admits_all_five_layouts_and_kv_dtypes(name, mapping_kwargs, kv_dtype):
    cfg = _make_full_hy4_config()
    mapping = Mapping(rank=0, **mapping_kwargs)
    mc = _make_model_config(cfg, mapping)
    llm_args = _make_llm_args(kv_dtype=kv_dtype, enable_block_reuse=True)
    cls = route(mc, llm_args, (10, 3))
    assert cls is ModelingV2Hy4FlashFp8Sm103Unified
    assert cls.step_targets == (Hy4FlashPrefillTarget, Hy4FlashDecodeTarget)
    assert cls.get_model_defaults(llm_args) == {"kv_cache_config": {"tokens_per_block": 64}}
    # Basic features (including KvCacheBlockReuse) are served on both step targets.
    assert DecodeCudaGraph.gap(cls, mc, llm_args) is None
    assert ChunkedPrefill.gap(cls, mc, llm_args) is None
    assert OverlapScheduler.gap(cls, mc, llm_args) is None
    assert KvCacheBlockReuse.gap(cls, mc, llm_args) is None
    # Advanced features (EPLB, PrefillCudaGraph) are declined until explicitly added.
    assert not MoeLoadBalancer._serves(Hy4FlashDecodeTarget, SimpleNamespace(mode="static"))
    assert not PrefillCudaGraph._serves(Hy4FlashPrefillTarget, SimpleNamespace(backend="breakable"))


def test_routing_declines_unsupported_deployments():
    cfg = _make_full_hy4_config()
    tep4 = Mapping(world_size=4, tp_size=4, moe_tp_size=1, moe_ep_size=4, rank=0)
    llm_args = _make_llm_args()

    # Wrong SM
    with pytest.raises(NoTarget, match="sm_103"):
        route(_make_model_config(cfg, tep4), llm_args, (10, 0))

    # DFlash declined in core until feature-dflash lands
    dflash = DFlashDecodingConfig(
        max_draft_len=5, mask_token_id=120009, target_layer_ids=[25, 29, 33, 37, 41]
    )
    with pytest.raises(NoTarget, match="feature-dflash"):
        route(_make_model_config(cfg, tep4, spec_config=dflash), llm_args, (10, 3))

    # Unsupported parallel layout (tp1)
    tp1 = Mapping(world_size=1, tp_size=1, rank=0)
    with pytest.raises(NoTarget, match="parallel layout"):
        route(_make_model_config(cfg, tp1), llm_args, (10, 3))

    # dep4 with enable_lm_head_tp_in_adp
    dep4_bad = Mapping(
        world_size=4,
        tp_size=4,
        moe_tp_size=1,
        moe_ep_size=4,
        enable_attention_dp=True,
        enable_lm_head_tp_in_adp=True,
        rank=0,
    )
    with pytest.raises(NoTarget, match="enable_lm_head_tp_in_adp"):
        route(_make_model_config(cfg, dep4_bad), llm_args, (10, 3))

    # Explicit tokens_per_block != 64
    with pytest.raises(NoTarget, match="tokens_per_block"):
        route(_make_model_config(cfg, tep4), _make_llm_args(tokens_per_block=32), (10, 3))

    # EPLB declined
    eplb_args = _make_llm_args(
        moe_load_balancer=MoeLoadBalancerConfig(num_slots=512, layer_updates_per_iter=0)
    )
    with pytest.raises(NoTarget, match="load balancer"):
        route(_make_model_config(cfg, tep4), eplb_args, (10, 3))

    # Wrong quant algo
    with pytest.raises(NoTarget, match="FP8_BLOCK_SCALES"):
        route(_make_model_config(cfg, tep4, quant_algo=QuantAlgo.NVFP4), llm_args, (10, 3))

    # Verify modeling_v2_resolve reaches our family route on this SM_103 GPU
    if torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 3):
        resolved = modeling_v2_resolve(_make_model_config(cfg, tep4), llm_args)
        assert resolved is ModelingV2Hy4FlashFp8Sm103Unified
    assert hy4_flash_deployment_refused(_make_model_config(cfg, tep4), llm_args, (10, 3)) == []


# ---------------------------------------------------------------------------
# 3. EngramHostTable (node VMM + rank THP mmap fallback)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", [NODE, RANK])
def test_engram_host_table_bit_exact_and_zero_hbm(mode):
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    dev = torch.device("cuda:0")
    gen = torch.Generator(device="cpu").manual_seed(42)
    rows, head_dim = 4096, 96
    bf16_src = (torch.randn((rows, head_dim), generator=gen) * 0.5).to(torch.bfloat16)

    ht = EngramHostTable(
        rows=rows,
        head_dim=head_dim,
        device=dev,
        layer_idx=1,
        local_rank=0,
        local_world=1,
        mode=mode,
    )
    try:
        ht.fill_from_bf16(lambda lo, hi: bf16_src[lo:hi])
        assert ht.table is not None and ht.row_scales is not None
        assert ht.table.shape == (rows, head_dim) and ht.table.dtype == torch.float8_e4m3fn
        assert ht.row_scales.shape == (rows,) and ht.row_scales.dtype == torch.float32
        assert ht.resident_on_host(), f"EngramHostTable({mode}) must reside in host memory (0 HBM)"

        # Verify bit-exact parity against quantize_engram_rows_fp8 and HF _fp8_round_trip
        ref_q, ref_s = quantize_engram_rows_fp8(bf16_src.to(dev))
        probe = torch.tensor([0, 17, 1024, rows - 1], dtype=torch.int64, device=dev)
        got_q = ht.table.view(torch.uint8).index_select(0, probe)
        got_s = ht.row_scales.index_select(0, probe)
        assert torch.equal(got_q, ref_q.view(torch.uint8).index_select(0, probe))
        assert torch.equal(got_s, ref_s.index_select(0, probe))

        # HF _fp8_round_trip exact check
        info = torch.finfo(torch.float8_e4m3fn)
        src_p = bf16_src[probe.cpu()].to(dev)
        hf_scale = src_p.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / info.max
        hf_rt = (src_p / hf_scale).clamp(-info.max, info.max).to(torch.float8_e4m3fn).to(
            torch.bfloat16
        ) * hf_scale
        our_rt = (got_q.view(torch.float8_e4m3fn).float() * got_s[:, None]).to(torch.bfloat16)
        assert torch.equal(our_rt, hf_rt)
    finally:
        ht.close()


# ---------------------------------------------------------------------------
# 4. Hy4FlashKVCacheManager hybrid pools + _extra_buffers_per_layer
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kv_dtype", [DataType.BF16, DataType.FP8])
def test_hy4_flash_kv_cache_manager_pools_and_indexpool(kv_dtype):
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    cfg = _make_full_hy4_config()
    mapping = Mapping(world_size=1, tp_size=1, rank=0)
    kv_cfg = KvCacheConfig(
        max_tokens=32768,
        enable_block_reuse=True,
        tokens_per_block=TOKENS_PER_BLOCK,
    )
    mgr = Hy4FlashKVCacheManager(
        kv_cfg,
        CacheType.SELFKONLY,
        num_layers=42,
        num_kv_heads=1,
        head_dim=MLA_LATENT_DIM,
        tokens_per_block=TOKENS_PER_BLOCK,
        max_seq_len=5120,
        max_batch_size=16,
        mapping=mapping,
        dtype=kv_dtype,
        pretrained_config=cfg,
    )
    try:
        assert mgr.is_vswa and mgr.num_pools == 2
        assert len(mgr.sparse_layer_ids) == 12
        assert mgr.get_layer_bytes_per_token(0, Role.INDEX_KEY) == INDEX_BYTES_PER_TOKEN
        assert mgr.get_layer_bytes_per_token(2, Role.INDEX_KEY) == 0

        # Contiguous [P, 1, 64, 576] KV view for every layer
        for l_idx in (0, 1, 2, 5, 41):
            kv_4d = mgr.get_kv_cache_4d(l_idx)
            assert kv_4d.is_contiguous()
            assert kv_4d.shape[1:] == (1, TOKENS_PER_BLOCK, MLA_LATENT_DIM)

        # Zero-copy IndexPool views on all 12 sparse layers with direct scaled indexing (div == 1)
        for l_idx in mgr.sparse_layer_ids:
            raw_k, grp_k, grp_s, grp_pos, div = mgr.get_indexpool_views(l_idx)
            assert div == 1, (
                f"expected direct scaled indexing on sparse layer {l_idx}, got div={div}"
            )
            assert (
                raw_k.dtype == torch.bfloat16
                and raw_k.shape[1:] == (64, 128)
                and raw_k.stride(2) == 1
            )
            assert (
                grp_k.dtype == torch.float8_e4m3fn
                and grp_k.shape[1:] == (16, 128)
                and grp_k.stride(2) == 1
            )
            assert grp_s.dtype == torch.float32 and grp_s.shape[1:] == (16,)
            assert (
                grp_pos.dtype == torch.int32
                and grp_pos.shape[1:] == (16, 3)
                and grp_pos.stride(2) == 1
            )

        # Page table spec supports heterogeneous tep2 -> tep4 NIXL disagg out of the box
        spec = mgr.page_table_spec()
        assert spec.role_layouts[Role.KEY] == ByHead(total=1)
        assert spec.role_layouts[Role.INDEX_KEY] == Replicated()

        # Static cost model includes the 12 sparse IndexPool buffers
        mc = _make_model_config(cfg, mapping)
        slope, _fixed = Hy4FlashKVCacheManager.get_cache_size_per_token(
            mc, mapping, tokens_per_block=TOKENS_PER_BLOCK, kv_cache_config=kv_cfg, max_seq_len=5120
        )
        assert slope >= 12 * INDEX_BYTES_PER_TOKEN
    finally:
        mgr.shutdown()


# ---------------------------------------------------------------------------
# 5. Sharding & [gate; up] -> [up; gate] weight swap checks
# ---------------------------------------------------------------------------


def test_weight_sharding_and_moe_gate_up_swap():
    cfg = _make_full_hy4_config()
    cfg.text_config.num_hidden_layers = 2
    cfg.text_config.layer_types = ["deepseek_sparse_attention", "deepseek_sparse_attention"]
    cfg.text_config.mlp_layer_types = ["dense", "sparse"]
    cfg.text_config.engram_layer_ids = [2]
    cfg.text_config.engram_layer_head_vocab_sizes = {
        "2": [[101, 103, 107, 109, 113, 127, 131, 137], [139, 149, 151, 157, 163, 167, 173, 179]]
    }
    for name, kwargs in (
        ("tep2_r1", dict(world_size=2, tp_size=2, moe_tp_size=1, moe_ep_size=2, rank=1)),
        ("tp4_r2", dict(world_size=4, tp_size=4, moe_tp_size=4, moe_ep_size=1, rank=2)),
        ("tep4_r3", dict(world_size=4, tp_size=4, moe_tp_size=1, moe_ep_size=4, rank=3)),
        (
            "dep4_r1",
            dict(
                world_size=4,
                tp_size=4,
                moe_tp_size=1,
                moe_ep_size=4,
                enable_attention_dp=True,
                rank=1,
            ),
        ),
        (
            "tep8_r5",
            dict(world_size=8, tp_size=8, moe_tp_size=1, moe_ep_size=8, gpus_per_node=4, rank=5),
        ),
    ):
        d = Hy4FlashDims.from_config(cfg, Mapping(**kwargs))
        assert d.local_expert_inter % FP8_BLOCK == 0, name
        assert d.local_heads(0) in (4, 8, 16, 32, 64), name
        assert d.engram_local_heads in (2, 4, 8, 16), name
        if name == "tep8_r5":
            assert d.local_rank == 1 and d.local_world == 4
            assert d.local_num_experts == 64 and d.local_expert_offset == 320
        elif name == "tp4_r2":
            assert d.local_num_experts == 512 and d.local_expert_inter == 384
        elif name == "dep4_r1":
            assert d.attn_tp == 1 and d.vocab_local == 120832 and d.engram_local_heads == 16


# ---------------------------------------------------------------------------
# 6. Full 3-layer GPU numerical parity vs HF modeling_hy_v4_flash.py
# ---------------------------------------------------------------------------


def _quantize_weight_128x128(w_f32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize [N, K] or [E, N, K] FP32 weight to 128x128 FP8 E4M3 + BF16 scale_inv (matching ckpt)."""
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


def _hf_rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    xf = x.float()
    y = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    return (w.float() * y.to(x.dtype).float()).to(x.dtype)


def _hf_apply_rope_1d(x: torch.Tensor, pos: torch.Tensor, theta: float) -> torch.Tensor:
    """HF GPT-J interleaved 1D RoPE in FP32 on last dim (64)."""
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


def _hf_ihc_pre(streams: torch.Tensor, fn: torch.Tensor, scale: torch.Tensor, base: torch.Tensor):
    flat = streams.flatten(1).float()
    rstd = torch.rsqrt(flat.square().mean(dim=-1, keepdim=True) + 1e-5)
    mixes = F.linear(flat, fn.float()) * rstd
    pre_b, post_b = base.float().split(4, dim=-1)
    pre_s, post_s = scale.float().unbind(0)
    pre_l, post_l = mixes.split(4, dim=-1)
    pre = torch.sigmoid(pre_l * pre_s + pre_b) + 1e-6
    post = 2.0 * torch.sigmoid(post_l * post_s + post_b) + 1e-6
    out = (pre.unsqueeze(-1) * streams.float()).sum(dim=1).to(streams.dtype)
    return post, out


def _hf_reference_3layer(
    weights: dict[str, torch.Tensor],
    input_ids: torch.Tensor,
    primes_l1: list[list[int]],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact HF ``HYV4FlashTextModel`` + FP32 ``lm_head`` reference over layers 0, 1, 2."""
    dev = input_ids.device
    t = input_ids.shape[0]
    pos = torch.arange(t, dtype=torch.int64, device=dev)
    x0 = F.embedding(input_ids, weights["model.embed_tokens.weight"].to(dev))
    streams = x0.unsqueeze(1).expand(t, 4, 3072).contiguous()

    # Build HF Engram n-grams for layer 1
    lookup = weights["model.layers.1.engram_layer.lookup_table"].to(dev)
    comp_vocab = int(lookup.max().item()) + 1
    mults = draw_hash_multipliers(comp_vocab, layer_ids=(2,), ngram_size=3, seed=0)[0].to(dev)
    flat_primes = [p for order in primes_l1 for p in order]
    offsets = torch.tensor([0] + flat_primes[:-1], dtype=torch.int64, device=dev).cumsum(0)
    pad_comp = lookup[PAD_ID].long()
    shifted = [input_ids.long()]
    for back in (1, 2):
        prev = F.pad(input_ids.long(), (back, 0), value=PAD_ID)[:t]
        shifted.append(torch.where(pos < back, PAD_ID, prev))
    ple_ids = torch.stack(shifted, dim=-1)  # [T, 3]
    comp = lookup[ple_ids.clamp(0, lookup.shape[0] - 1)].long()
    comp = torch.where((ple_ids >= 0) & (ple_ids < lookup.shape[0]), comp, pad_comp)
    mixed = comp * mults[None, :]
    h2 = (mixed[:, 0] ^ mixed[:, 1])[:, None] % torch.tensor(primes_l1[0], device=dev)
    h3 = (mixed[:, 0] ^ mixed[:, 1] ^ mixed[:, 2])[:, None] % torch.tensor(primes_l1[1], device=dev)
    hash_ids = torch.cat([h2, h3], dim=-1)
    ple_mask = input_ids != PAD_ID

    for l_idx in range(3):
        p = f"model.layers.{l_idx}"
        # Engram on layer 1
        if l_idx == 1:
            ep = f"{p}.engram_layer"
            emb_w = weights[f"{ep}.multi_head_embedding.embedding.weight"].to(dev)
            raw_emb = emb_w[hash_ids + offsets[None, :]]  # [T, 16, 96] bf16
            # _fp8_round_trip
            info = torch.finfo(torch.float8_e4m3fn)
            sc = raw_emb.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / info.max
            rt = (raw_emb / sc).clamp(-info.max, info.max).to(torch.float8_e4m3fn).to(
                torch.bfloat16
            ) * sc
            rt = rt.masked_fill(~ple_mask[:, None, None], 0.0)
            normed_heads = []
            for h_i in range(16):
                nw = weights[f"{ep}.lookup_per_head_norms.{h_i}.weight"].to(dev)
                normed_heads.append(F.rms_norm(rt[:, h_i], (96,), nw, eps=None))
            emb_cat = torch.cat(normed_heads, dim=-1)  # [T, 1536]
            val = F.linear(
                emb_cat,
                weights[f"{ep}.value_proj.weight"].to(dev),
                weights[f"{ep}.value_proj.bias"].to(dev),
            )
            u_gamma = weights[f"{ep}.unified_pre_gamma"].to(dev)
            main_sig = u_gamma * F.rms_norm(val, (3072,), None, eps=None)
            engram_out = []
            for hc_i in range(4):
                k_i = F.linear(
                    emb_cat,
                    weights[f"{ep}.key_projs.{hc_i}.weight"].to(dev),
                    weights[f"{ep}.key_projs.{hc_i}.bias"].to(dev),
                )
                nk = F.rms_norm(
                    k_i, (3072,), weights[f"{ep}.norm_key.{hc_i}.weight"].to(dev), eps=None
                )
                nq = F.rms_norm(
                    streams[:, hc_i],
                    (3072,),
                    weights[f"{ep}.norm_query.{hc_i}.weight"].to(dev),
                    eps=None,
                )
                dot = (nk * nq).sum(dim=-1) * (3072**-0.5)
                gate = torch.sigmoid(dot.abs().clamp_min(1e-6).sqrt() * dot.sign()).unsqueeze(-1)
                branch = weights[f"{ep}.unified_per_hc_scales.{hc_i}"].to(dev) * main_sig
                engram_out.append(gate * main_sig + branch)
            engram_delta = torch.stack(engram_out, dim=1).masked_fill(~ple_mask[:, None, None], 0.0)
            streams = (streams + engram_delta).to(torch.bfloat16)

        # Attn iHC pre
        post_a, h_a = _hf_ihc_pre(
            streams,
            weights[f"{p}.hc_attn_layer.hc_pre.hc_fn"].to(dev),
            weights[f"{p}.hc_attn_layer.hc_pre.hc_scale"].to(dev),
            weights[f"{p}.hc_attn_layer.hc_pre.hc_base"].to(dev),
        )
        h_n = _hf_rmsnorm(h_a, weights[f"{p}.input_layernorm.weight"].to(dev), 1e-5)

        # Gated MLA
        is_sparse = l_idx < 2
        n_heads = 32 if is_sparse else 64
        theta = 1e7 if is_sparse else 1e4
        q_resid = _hf_rmsnorm(
            F.linear(h_n, weights[f"{p}.self_attn.q_a_proj.weight"].to(dev)),
            weights[f"{p}.self_attn.q_a_layernorm.weight"].to(dev),
            1e-5,
        )
        kv_a = F.linear(h_n, weights[f"{p}.self_attn.kv_a_proj_with_mqa.weight"].to(dev))
        c_kv = _hf_rmsnorm(
            kv_a[:, :512], weights[f"{p}.self_attn.kv_a_layernorm.weight"].to(dev), 1e-5
        )
        k_pe = _hf_apply_rope_1d(kv_a[:, 512:], pos, theta)

        if l_idx == 0:
            w_qb = weights[f"{p}.self_attn.q_b_proj.weight"].to(dev)
            w_lg = weights[f"{p}.self_attn.linear_gate.weight"].to(dev)
            w_op = weights[f"{p}.self_attn.o_proj.weight"].to(dev)
        else:
            w_qb = _dequant_weight_128x128(
                weights[f"{p}.self_attn.q_b_proj.weight"].to(dev),
                weights[f"{p}.self_attn.q_b_proj.weight_scale_inv"].to(dev),
            ).to(torch.bfloat16)
            w_lg = _dequant_weight_128x128(
                weights[f"{p}.self_attn.linear_gate.weight"].to(dev),
                weights[f"{p}.self_attn.linear_gate.weight_scale_inv"].to(dev),
            ).to(torch.bfloat16)
            w_op = _dequant_weight_128x128(
                weights[f"{p}.self_attn.o_proj.weight"].to(dev),
                weights[f"{p}.self_attn.o_proj.weight_scale_inv"].to(dev),
            ).to(torch.bfloat16)

        q_b = F.linear(q_resid, w_qb).view(t, n_heads, 256)
        q_nope, q_pe = q_b[:, :, :192], _hf_apply_rope_1d(q_b[:, :, 192:], pos, theta)
        q_full = torch.cat([q_nope, q_pe], dim=-1)  # [T, H, 256]
        kv_b = F.linear(c_kv, weights[f"{p}.self_attn.kv_b_proj.weight"].to(dev)).view(
            t, n_heads, 448
        )
        k_nope, v_states = kv_b[:, :, :192], kv_b[:, :, 192:]
        k_full = torch.cat([k_nope, k_pe[:, None, :].expand(t, n_heads, 64)], dim=-1)

        # Causal attention (t <= 32 << 512 and << 2048, so both SWA and sparse attend all causal keys)
        scores = torch.einsum("qhd,khd->hqk", q_full.float(), k_full.float()) * (256**-0.5)
        causal = torch.triu(torch.ones((t, t), dtype=torch.bool, device=dev), diagonal=1)
        scores = scores.masked_fill(causal[None, :, :], float("-inf"))
        sinks = weights[f"{p}.self_attn.learnable_sink_param"].to(dev).float()
        scores_s = torch.cat([scores, sinks[:, None, None].expand(n_heads, t, 1)], dim=-1)
        probs = torch.softmax(scores_s, dim=-1)[..., :-1]
        attn_out_h = torch.einsum("hqk,khd->qhd", probs, v_states.float()).to(torch.bfloat16)
        gate_states = F.linear(h_n, w_lg).view(t, n_heads, 256)
        attn_gated = (attn_out_h * torch.sigmoid(gate_states)).reshape(t, n_heads * 256)
        attn_proj = F.linear(attn_gated, w_op)
        attn_normed = _hf_rmsnorm(
            attn_proj, weights[f"{p}.self_attn.post_proj_norm.weight"].to(dev), 1e-5
        )
        streams = (post_a.unsqueeze(-1) * attn_normed.float().unsqueeze(1) + streams.float()).to(
            torch.bfloat16
        )

        # MLP iHC pre
        post_m, h_m = _hf_ihc_pre(
            streams,
            weights[f"{p}.hc_mlp_layer.hc_pre.hc_fn"].to(dev),
            weights[f"{p}.hc_mlp_layer.hc_pre.hc_scale"].to(dev),
            weights[f"{p}.hc_mlp_layer.hc_pre.hc_base"].to(dev),
        )
        h_mn = _hf_rmsnorm(h_m, weights[f"{p}.post_attention_layernorm.weight"].to(dev), 1e-5)

        if l_idx == 0:
            g = F.linear(h_mn, weights[f"{p}.mlp.gate_proj.weight"].to(dev))
            u = F.linear(h_mn, weights[f"{p}.mlp.up_proj.weight"].to(dev))
            mlp_o = F.linear(F.silu(g) * u, weights[f"{p}.mlp.down_proj.weight"].to(dev))
            mlp_n = _hf_rmsnorm(mlp_o, weights[f"{p}.mlp.post_fc2_norm.weight"].to(dev), 1e-5)
        else:
            r_logits = F.linear(h_mn.float(), weights[f"{p}.mlp.gate.weight"].to(dev).float())
            r_scores = torch.sigmoid(r_logits)
            r_bias = weights[f"{p}.mlp.gate.e_score_correction_bias"].to(dev).float()
            topk_idx = torch.topk(r_scores + r_bias[None, :], k=16, dim=-1).indices
            topk_w = r_scores.gather(1, topk_idx)
            topk_w = (topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-20)) * 3.998

            r_in = F.linear(h_mn, weights[f"{p}.mlp.routed_expert_down_proj.weight"].to(dev))
            w1_all = _dequant_weight_128x128(
                weights[f"{p}.mlp.experts.gate_up_proj"].to(dev),
                weights[f"{p}.mlp.experts.gate_up_proj_scale_inv"].to(dev),
            )
            w2_all = _dequant_weight_128x128(
                weights[f"{p}.mlp.experts.down_proj"].to(dev),
                weights[f"{p}.mlp.experts.down_proj_scale_inv"].to(dev),
            )
            r_out = torch.zeros_like(r_in, dtype=torch.float32)
            for ti in range(t):
                for slot in range(16):
                    e = int(topk_idx[ti, slot])
                    gu = F.linear(r_in[ti : ti + 1].float(), w1_all[e])
                    gate_e, up_e = gu.chunk(2, dim=-1)
                    gate_e = gate_e.clamp(max=10.0)
                    up_e = up_e.clamp(-10.0, 10.0)
                    y_e = F.linear(F.silu(gate_e) * up_e, w2_all[e])
                    r_out[ti] += topk_w[ti, slot] * y_e[0]
            r_up = F.linear(
                r_out.to(torch.bfloat16), weights[f"{p}.mlp.routed_expert_up_proj.weight"].to(dev)
            )
            sh_g = F.linear(h_mn, weights[f"{p}.mlp.shared_experts.gate_proj.weight"].to(dev))
            sh_u = F.linear(h_mn, weights[f"{p}.mlp.shared_experts.up_proj.weight"].to(dev))
            sh_o = F.linear(
                F.silu(sh_g) * sh_u, weights[f"{p}.mlp.shared_experts.down_proj.weight"].to(dev)
            )
            mlp_n = _hf_rmsnorm(
                r_up + sh_o, weights[f"{p}.mlp.combine_output_norm.weight"].to(dev), 1e-5
            )

        streams = (post_m.unsqueeze(-1) * mlp_n.float().unsqueeze(1) + streams.float()).to(
            torch.bfloat16
        )

    # hc_head + final_norm + fp32 lm_head
    flat = streams.flatten(1).float()
    rstd = torch.rsqrt(flat.square().mean(dim=-1, keepdim=True) + 1e-5)
    mixes = F.linear(flat, weights["model.hc_head.hc_head_fn"].to(dev).float()) * rstd
    pre = (
        torch.sigmoid(
            mixes * weights["model.hc_head.hc_head_scale"].to(dev).float()
            + weights["model.hc_head.hc_head_base"].to(dev).float()
        )
        + 1e-6
    )
    collapsed = (pre.unsqueeze(-1) * streams.float()).sum(dim=1).to(torch.bfloat16)
    final_h = _hf_rmsnorm(collapsed, weights["model.norm.weight"].to(dev), 1e-5)
    logits = F.linear(final_h.float(), weights["lm_head.weight"].to(dev).float())
    return final_h, logits


def _build_synthetic_3layer_weights(primes_l1: list[list[int]]) -> dict[str, torch.Tensor]:
    """Generate a compact 3-layer checkpoint dict exercising every Hy4-Flash block type."""
    gen = torch.Generator(device="cpu").manual_seed(2026)

    def bf(shape, std=0.02):
        return (torch.randn(shape, generator=gen) * std).to(torch.bfloat16)

    def fp(shape, std=0.02):
        return torch.randn(shape, generator=gen, dtype=torch.float32) * std

    def ones_bf(shape):
        return (torch.ones(shape) + 0.05 * torch.randn(shape, generator=gen)).to(torch.bfloat16)

    def ones_fp(shape):
        return torch.ones(shape, dtype=torch.float32) + 0.05 * torch.randn(shape, generator=gen)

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
            # Keep experts compactly structured (block-constant random weights for fast quant)
            gu_small = fp((16, 3072, 1536), 0.02)
            dn_small = fp((16, 1536, 1536), 0.02)
            gu_q16, gu_s16 = _quantize_weight_128x128(gu_small)
            dn_q16, dn_s16 = _quantize_weight_128x128(dn_small)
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


@pytest.mark.parametrize("kv_dtype", [DataType.BF16, DataType.FP8])
def test_3layer_numerical_parity_vs_hf_prefill_decode_and_cudagraph(kv_dtype):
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
    cfg = HYV4FlashConfig(text_config=text_cfg, vision_config=HYV4VLVisionConfig())
    cfg.torch_dtype = torch.bfloat16
    cfg.text_config.torch_dtype = torch.bfloat16

    mapping = Mapping(world_size=1, tp_size=1, moe_tp_size=1, moe_ep_size=1, rank=0)
    mc = _make_model_config(cfg, mapping)
    core = Hy4FlashFp8Sm103UnifiedCore(mc)
    lm_head = _Fp32OutLMHead(core.dims, core.comm, dev)
    shell = SimpleNamespace(model=core, lm_head=lm_head)

    weights = _build_synthetic_3layer_weights(primes_l1)
    # Use private rank mode for synthetic small table
    core.layers[1].engram.host_table.requested = RANK
    load_state_dict_into_model(shell, weights)
    core.post_load_weights()

    kv_cfg = KvCacheConfig(max_tokens=8192, enable_block_reuse=False, tokens_per_block=64)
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
        prompt_ids = torch.tensor(
            [120000, 42, 1337, 9001, 17, 512, 888, 2048, 3071, 99, 100, 101, 102, 103, 104, 105],
            dtype=torch.int32,
            device=dev,
        )
        next_tok = torch.tensor([777], dtype=torch.int32, device=dev)
        full_ids = torch.cat([prompt_ids, next_tok], dim=0)

        # 1. Exact HF reference over all 17 tokens
        ref_h, ref_logits = _hf_reference_3layer(weights, full_ids.long(), primes_l1)

        # 2. Prefill 16 tokens on our ModelCore
        mgr.add_dummy_requests([1], [17])
        block_offsets = torch.full(
            (mgr.num_pools, 8, 2, mgr.max_blocks_per_seq), -1, dtype=torch.int32, device=dev
        )
        mgr.copy_batch_block_offsets(block_offsets, [1], 1, 1, 1)
        core.engram_slots.req_slot[0] = 0

        prefill_md = SimpleNamespace(
            kv_cache_manager=mgr,
            kv_cache_block_offsets=block_offsets,
            num_contexts=1,
            num_seqs=1,
            seq_lens=torch.tensor([16], dtype=torch.int32),
            kv_cache_params=SimpleNamespace(num_cached_tokens_per_seq=[0]),
            kv_lens_cuda=torch.tensor([16], dtype=torch.int32, device=dev),
        )
        pos_prefill = torch.arange(16, dtype=torch.int32, device=dev)
        out_prefill_h = core(prefill_md, input_ids=prompt_ids, position_ids=pos_prefill)
        out_prefill_logits = lm_head(out_prefill_h)

        cos_prefill = F.cosine_similarity(
            out_prefill_h.float().flatten(), ref_h[:16].float().flatten(), dim=0
        ).item()
        cos_logits = F.cosine_similarity(
            out_prefill_logits[-1].float(), ref_logits[15].float(), dim=0
        ).item()
        rel_l2_prefill = (
            (out_prefill_h.float() - ref_h[:16].float()).norm() / ref_h[:16].float().norm()
        ).item()
        min_cos = 0.997 if kv_dtype == DataType.BF16 else 0.994
        max_rel_l2 = 0.08 if kv_dtype == DataType.BF16 else 0.12
        assert cos_prefill > min_cos, f"Prefill hidden cosine {cos_prefill:.6f} <= {min_cos}"
        assert cos_logits > min_cos, f"Prefill logits cosine {cos_logits:.6f} <= {min_cos}"
        assert rel_l2_prefill < max_rel_l2, f"Prefill rel_l2 {rel_l2_prefill:.6f} >= {max_rel_l2}"

        # 3. Decode step (token 16) + CUDA-graph capture/replay with a padded dummy row (B=2)
        decode_ids = torch.tensor([777, 120002], dtype=torch.int32, device=dev)
        decode_pos = torch.tensor([16, 0], dtype=torch.int32, device=dev)
        # Row 0 is active (kv_len=17), row 1 is CUDA-graph padded (kv_len=0 -> kv_pos=-1!)
        kv_lens_dec = torch.tensor([17, 0], dtype=torch.int32, device=dev)
        core.engram_slots.req_slot[0] = 0
        core.engram_slots.req_slot[1] = core.engram_slots.dummy
        decode_md = SimpleNamespace(
            kv_cache_manager=mgr,
            kv_cache_block_offsets=block_offsets,
            num_contexts=0,
            num_seqs=2,
            kv_lens_cuda=kv_lens_dec,
        )
        # Snapshot Engram hist before eager decode so graph replay sees the exact same ring
        hist_snap = core.engram_slots.hist.clone()
        out_dec_eager = core(decode_md, input_ids=decode_ids, position_ids=decode_pos)
        dec_logits = lm_head(out_dec_eager[:1])
        cos_dec = F.cosine_similarity(out_dec_eager[0].float(), ref_h[16].float(), dim=0).item()
        cos_dec_logits = F.cosine_similarity(
            dec_logits[0].float(), ref_logits[16].float(), dim=0
        ).item()
        rel_l2_dec = (
            (out_dec_eager[0].float() - ref_h[16].float()).norm() / ref_h[16].float().norm()
        ).item()
        print(
            f"[parity {kv_dtype}] prefill cos={cos_prefill:.6f} logits_cos={cos_logits:.6f} "
            f"rel_l2={rel_l2_prefill:.5f} | decode cos={cos_dec:.6f} logits_cos={cos_dec_logits:.6f} "
            f"rel_l2={rel_l2_dec:.5f}"
        )
        assert cos_dec > min_cos, f"Decode hidden cosine {cos_dec:.6f} <= {min_cos}"
        assert cos_dec_logits > min_cos, f"Decode logits cosine {cos_dec_logits:.6f} <= {min_cos}"
        assert rel_l2_dec < max_rel_l2, f"Decode rel_l2 {rel_l2_dec:.6f} >= {max_rel_l2}"
        assert not torch.isnan(out_dec_eager).any(), "NaN in padded decode output"

        # CUDA graph capture and bitwise-identical replay on decode B=2 (with padded row 1!)
        stream = torch.cuda.Stream(device=dev)
        stream.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(stream):
            # Warmup on capture stream
            core.engram_slots.hist.copy_(hist_snap)
            _ = core(decode_md, input_ids=decode_ids, position_ids=decode_pos)
        stream.synchronize()

        core.engram_slots.hist.copy_(hist_snap)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out_dec_graph = core(decode_md, input_ids=decode_ids, position_ids=decode_pos)
        stream.synchronize()

        core.engram_slots.hist.copy_(hist_snap)
        with torch.cuda.stream(stream):
            graph.replay()
        stream.synchronize()
        assert torch.equal(out_dec_graph[0], out_dec_eager[0]), (
            "CUDA-graph decode replay diverged from eager decode!"
        )
    finally:
        core.layers[1].engram.host_table.close()
        mgr.shutdown()
