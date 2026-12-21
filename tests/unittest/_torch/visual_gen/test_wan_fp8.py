# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Wan FP8 paths: TRTLLM per-tensor FP8 attention on the trtllm-gen dense FP8 kernels (SM107),
static-FP8 WanBlock fusions against the unfused block (with the FFN residual handoff, the
static-FP8 cross-attention and the output-head modulation), their load-time plans, and the
enable_fp8_lossy_attention knob (CPU).
"""

import json
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modules.linear import Linear, TensorParallelMode

# Importing models applies the pipeline registration decorators.
from tensorrt_llm._torch.visual_gen import models  # noqa: F401
from tensorrt_llm._torch.visual_gen.attention.attention import (
    Attention,
    QKVMode,
    _needs_cudnn_fp8_fallback,
)
from tensorrt_llm._torch.visual_gen.attention.backends import dense_fp8
from tensorrt_llm._torch.visual_gen.attention.backends.cudnn import CuDNNAttention
from tensorrt_llm._torch.visual_gen.attention.backends.utils import create_attention
from tensorrt_llm._torch.visual_gen.attention.backends.vanilla import VanillaAttention
from tensorrt_llm._torch.visual_gen.config import (
    DiffusionModelConfig,
    DiffusionPipelineConfig,
    create_attention_metadata_state,
)
from tensorrt_llm._torch.visual_gen.models.wan.transformer_wan import (
    WanBlock,
    WanFfnResidual,
    WanTransformer3DModel,
    _modulation_kernel_applies,
    load_cross_attention_q_amax,
)
from tensorrt_llm._torch.visual_gen.modules.residual_norm_quant import (
    ResidualNormMode,
    residual_norm_quant,
)
from tensorrt_llm._torch.visual_gen.pipeline_loader import PipelineLoader
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.logger import logger as trtllm_logger
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo
from tensorrt_llm.visual_gen.args import AttentionConfig, QuantAttentionConfig, VisualGenArgs

_FP8_GPU = pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() < 89, reason="static FP8 GEMMs need SM89+"
)

E4M3 = torch.float8_e4m3fn
E4M3_MAX = 448.0
HEADS, HEAD_DIM, FFN = 24, 128, 8192
HIDDEN = HEADS * HEAD_DIM
INPUT_SCALE = 8.0 / E4M3_MAX
WEIGHT_SCALE = 0.1 / E4M3_MAX
# Gates near 1, so an error in any branch shows in the block's update instead of being damped.
TEMB_STD = 1.0


_TRTLLM_FP8 = QuantAttentionConfig(qk_dtype="fp8", v_dtype="fp8")
_SM107_ONLY = pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() != 107,
    reason="TRTLLM dense FP8 attention runs on SM107",
)


def _cosine(a, b):
    """Cosine similarity of two tensors in fp32."""
    return F.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item()


def _rel_l2(a, b):
    """Relative L2 error of a against b in fp32; unlike cosine it sees a uniform scale error."""
    a, b = a.float(), b.float()
    return ((a - b).norm() / b.norm()).item()


def _config(backend, quant_attention, fp8=True):
    """Model config for a small Wan block."""
    config = DiffusionModelConfig(
        pretrained_config=SimpleNamespace(
            num_attention_heads=HEADS,
            attention_head_dim=HEAD_DIM,
            ffn_dim=FFN,
            eps=1e-6,
            cross_attn_norm=True,
        ),
        quant_config=QuantConfig(quant_algo=QuantAlgo.FP8) if fp8 else QuantConfig(),
        attention=AttentionConfig(backend=backend, quant_attention_config=quant_attention),
    )
    config.attention_metadata_state = create_attention_metadata_state()
    return config


def _block(config, seed=0):
    """A WanBlock with seeded weights: blocks built from equal configs and seeds are identical."""
    block = WanBlock(config, _layer_idx=0).cuda()
    g = torch.Generator(device="cuda").manual_seed(seed)

    def randn(shape, scale):
        """Seeded normal tensor on the GPU."""
        return torch.randn(shape, device="cuda", generator=g) * scale

    with torch.no_grad():
        linears = [module for module in block.modules() if isinstance(module, Linear)]
        for idx, module in enumerate(linears):
            w = randn(module.weight.shape, 0.02)
            if module.weight.dtype == E4M3:
                # A distinct input scale per Linear, so using another layer's scale shows up.
                input_scale = INPUT_SCALE * (1.0 + 0.125 * idx)
                module.weight.copy_((w / WEIGHT_SCALE).to(E4M3))
                module.weight_scale.fill_(WEIGHT_SCALE)
                module.input_scale.fill_(input_scale)
                module.inv_input_scale.fill_(1.0 / input_scale)
            else:
                module.weight.copy_(w)
            if module.bias is not None:
                # Biases large enough that dropping, doubling or swapping one is visible.
                module.bias.copy_(randn(module.bias.shape, 0.5))
        for name, p in block.named_parameters():
            if "norm" in name and p.dtype != E4M3:
                p.copy_(
                    1.0 + randn(p.shape, 0.1) if name.endswith("weight") else randn(p.shape, 0.1)
                )
        block.scale_shift_table.copy_(randn(block.scale_shift_table.shape, 0.1))
    for module in block.modules():
        if isinstance(module, Linear):
            module.post_load_weights()
    return block


def _inputs(batch, seq, text_len=64, temb_std=TEMB_STD):
    """Seeded hidden states, text, timestep embedding and RoPE tables."""
    g = torch.Generator(device="cuda").manual_seed(1)
    x = torch.randn(batch, seq, HIDDEN, device="cuda", generator=g).bfloat16()
    text = torch.randn(batch, text_len, HIDDEN, device="cuda", generator=g).bfloat16()
    temb = (torch.randn(batch, 6, HIDDEN, device="cuda", generator=g) * temb_std).bfloat16()
    pos = torch.arange(seq, dtype=torch.float64)
    inv = 1.0 / (10000 ** (torch.arange(0, HEAD_DIM, 2, dtype=torch.float64) / HEAD_DIM))
    angles = torch.outer(pos, inv)
    cos = angles.cos().repeat_interleave(2, dim=-1).float().view(1, seq, 1, HEAD_DIM).cuda()
    sin = angles.sin().repeat_interleave(2, dim=-1).float().view(1, seq, 1, HEAD_DIM).cuda()
    return x, text, temb, cos, sin


@_FP8_GPU
@pytest.mark.parametrize(
    "backend,quant_attention,lossy_attention",
    [
        # VANILLA has neither the deferred rescale nor static FP8 cross-attention, so the lossy
        # setup would rerun the same forward; the BF16 rejection is test_static_fp8_cross_attention_is_off.
        ("VANILLA", None, False),
        pytest.param("TRTLLM", _TRTLLM_FP8, False, marks=_SM107_ONLY),
        pytest.param("TRTLLM", _TRTLLM_FP8, True, marks=_SM107_ONLY),
    ],
)
def test_fused_block_matches_unfused(backend, quant_attention, lossy_attention):
    """The fused FP8 block matches the unfused block, with or without the lossy attention steps
    (lossy_attention is the enable_fp8_lossy_attention setup)."""
    block = _block(_config(backend, quant_attention))
    unfused = _block(_config(backend, quant_attention))
    state_keys = set(block.state_dict())
    assert block.plan_fp8_fusions(lossy_attention=lossy_attention)
    assert block._fp8_block and block.ffn._use_fp8_gelu_fusion
    assert block.attn1._fp8_output == block.attn1._fp8_qkv_producer
    # The lossy deferred attention rescale is off by default; only the planner with the lossy
    # attention steps turns it on.
    dense = getattr(block.attn1.attn, "_dense_fp8", None)
    if dense is not None:
        assert dense.defer_rescale == lossy_attention
        assert not unfused.attn1.attn._dense_fp8.defer_rescale
    # Static-FP8 cross-attention, with the lossy attention steps, where the cross-attention
    # backend has static FP8 I/O (cuDNN FP8).
    assert block.attn2.static_fp8_cross_attention == (
        lossy_attention and block.attn2.attn.accepts_static_fp8_io()
    )
    # Planning registers no new parameters or buffers (the to_out scales stay to_out's own).
    assert set(block.state_dict()) == state_keys

    # Batch 2 gives each batch its own modulation rows; the compile test covers batch 1.
    x, text, temb, cos, sin = _inputs(2, 1560)
    with torch.no_grad():
        fused = block(x, text, temb, cos, sin)
        reference = unfused(x, text, temb, cos, sin)
    assert fused.shape == reference.shape and fused.dtype == torch.bfloat16
    assert _cosine(fused, reference) > 0.999
    # The residual stream dominates the output; compare the block's update itself. With
    # gates near 1, a row kernel or epilogue reading another Linear's scale moves the update
    # well past this bound; only a wrong attn2.to_q scale does not, as norm_q normalizes it.
    update, reference_update = fused.float() - x.float(), reference.float() - x.float()
    assert _cosine(update, reference_update) > 0.99
    assert _rel_l2(update, reference_update) < 0.06


@_FP8_GPU
@pytest.mark.parametrize(
    "backend,quant_attention,fullgraph",
    [
        ("VANILLA", None, True),
        # The TRTLLM FP8 recipe runs cross-attention on cuDNN FP8, whose backend keeps its
        # fused-QKV check outside the graph; the fused block itself traces without breaks.
        pytest.param(
            "TRTLLM",
            _TRTLLM_FP8,
            False,
            marks=_SM107_ONLY,
        ),
    ],
)
def test_fused_block_compiles(backend, quant_attention, fullgraph):
    """The fused FP8 block (with the lossy attention steps) under torch.compile matches eager."""
    block = _block(_config(backend, quant_attention))
    assert block.plan_fp8_fusions(lossy_attention=True)
    x, text, temb, cos, sin = _inputs(1, 1560)
    with torch.no_grad():
        eager = block(x, text, temb, cos, sin)
        compiled = torch.compile(block, fullgraph=fullgraph)(x, text, temb, cos, sin)
    assert compiled.shape == eager.shape
    assert _cosine(compiled, eager) > 0.999


@_FP8_GPU
def test_per_token_temb_takes_the_unfused_path():
    """A per-token timestep embedding falls back to the unfused path."""
    block = _block(_config("VANILLA", None))
    unfused = _block(_config("VANILLA", None))
    assert block.plan_fp8_fusions()
    x, text, temb, cos, sin = _inputs(1, 256)
    temb_per_token = temb[:, None].expand(1, 256, 6, HIDDEN).contiguous()
    with torch.no_grad():
        fused_plan = block(x, text, temb_per_token, cos, sin)
        reference = unfused(x, text, temb_per_token, cos, sin)
    assert _cosine(fused_plan, reference) > 0.999


@_SM107_ONLY
def test_unfused_fallback_runs_the_exact_rescale(monkeypatch):
    """A block planned with the deferred rescale runs the dense FP8 kernels with the deferral on
    its fused path and without it when it falls back to the unfused path."""
    block = _block(_config("TRTLLM", _TRTLLM_FP8))
    assert block.plan_fp8_fusions(lossy_attention=True)
    assert block.attn1.attn._dense_fp8.defer_rescale
    thresholds = []
    fmha = torch.ops.trtllm.fmha_dense_fp8

    def record(*args):
        thresholds.append(args[-1])
        return fmha(*args)

    monkeypatch.setattr(torch.ops.trtllm, "fmha_dense_fp8", record)
    x, text, temb, cos, sin = _inputs(1, 1560)
    temb_per_token = temb[:, None].expand(1, 1560, 6, HIDDEN).contiguous()
    with torch.no_grad():
        block(x, text, temb, cos, sin)
        block(x, text, temb_per_token, cos, sin)
    assert thresholds == [dense_fp8.PREQUANTIZED_SKIP_CORRECTION_LOG2, 0.0]


@_FP8_GPU
@pytest.mark.parametrize(
    "case,blocker",
    [("bf16", "not static FP8"), ("expand_timesteps", "expand_timesteps")],
)
def test_block_is_not_planned(case, blocker):
    """Blocks the fused path does not serve stay unfused and name the reason."""
    config = _config("VANILLA", None, fp8=case != "bf16")
    if case == "expand_timesteps":
        config.pretrained_config.expand_timesteps = True
    block = _block(config)
    assert not block.plan_fp8_fusions(log=True)
    assert not block._fp8_block
    assert any(blocker in reason for reason in block.fp8_fusion_blockers)


@pytest.mark.cpu_only
def test_row_parallel_linear_without_reduction_produces_partial_output(monkeypatch):
    """A ROW tensor-parallel Linear whose reduction a wrapper runs later (token-sharded TP) still
    reports partial outputs, and forward_without_bias rejects it."""
    # A plain MPI-style Mapping: multi-GPU test modules collected in the same session set
    # TLLM_DISABLE_MPI at import, which would make Mapping build a DeviceMesh here.
    monkeypatch.delenv("TLLM_DISABLE_MPI", raising=False)
    linear = Linear(
        256,
        128,
        bias=True,
        dtype=torch.bfloat16,
        mapping=Mapping(world_size=2, tp_size=2, rank=0),
        tensor_parallel_mode=TensorParallelMode.ROW,
        reduce_output=False,
    )
    assert linear.produces_partial_output()
    with pytest.raises(ValueError, match="tensor-parallel"):
        linear.forward_without_bias(torch.zeros(4, 128, dtype=torch.bfloat16))


def _bitwise(a, b):
    assert a.dtype == b.dtype and torch.equal(a, b)


@_FP8_GPU
@pytest.mark.parametrize(
    "backend,quant_attention",
    [
        ("VANILLA", None),
        pytest.param(
            "TRTLLM",
            _TRTLLM_FP8,
            marks=_SM107_ONLY,
        ),
    ],
)
@pytest.mark.parametrize("batch", [1, 2])
def test_ffn_residual_handoff_is_bitwise(backend, quant_attention, batch):
    """The FFN residual applied in the next block's AdaLN1 pass equals its own residual pass."""
    config = _config(backend, quant_attention)
    # Different weights, so a residual applied with the wrong block's bias or gate shows up.
    first, second = _block(config, seed=1), _block(config, seed=2)
    assert first.plan_fp8_fusions(lossy_attention=True)
    assert second.plan_fp8_fusions(lossy_attention=True)
    x, text, temb, cos, sin = _inputs(batch, 1560)
    with torch.no_grad():
        reference = second(first(x, text, temb, cos, sin), text, temb, cos, sin)
        x_pre, residual = first(x, text, temb, cos, sin, defer_ffn_residual=True)
        assert isinstance(residual, WanFfnResidual)
        handed_off = second(x_pre, text, temb, cos, sin, ffn_residual=residual)
    _bitwise(handed_off, reference)


@_FP8_GPU
def test_ffn_residual_reaches_a_block_off_the_fp8_path():
    """A block that does not take the static-FP8 path (per-token temb) applies the residual first."""
    config = _config("VANILLA", None)
    # Different weights, so a residual applied with the wrong block's bias or gate shows up.
    first, second = _block(config, seed=1), _block(config, seed=2)
    assert first.plan_fp8_fusions(lossy_attention=True)
    assert second.plan_fp8_fusions(lossy_attention=True)
    x, text, temb, cos, sin = _inputs(1, 256)
    temb_per_token = temb[:, None].expand(1, 256, 6, HIDDEN).contiguous()
    assert not second.takes_fp8_block_path(temb_per_token, x.shape[0])
    with torch.no_grad():
        x_pre, residual = first(x, text, temb, cos, sin, defer_ffn_residual=True)
        x_full = first(x, text, temb, cos, sin)
        handed_off = second(x_pre, text, temb_per_token, cos, sin, ffn_residual=residual)
        reference = second(x_full, text, temb_per_token, cos, sin)
    _bitwise(handed_off, reference)


@_FP8_GPU
def test_ffn_residual_handoff_compiles():
    """The handoff traces under torch.compile(fullgraph=True) and stays close to eager (the
    compiled graph may round the eager-only ops differently)."""
    config = _config("VANILLA", None)
    # Different weights, so a residual applied with the wrong block's bias or gate shows up.
    first, second = _block(config, seed=1), _block(config, seed=2)
    assert first.plan_fp8_fusions(lossy_attention=True)
    assert second.plan_fp8_fusions(lossy_attention=True)
    x, text, temb, cos, sin = _inputs(1, 1560)

    def two_blocks(first_block, second_block, x):
        x_pre, residual = first_block(x, text, temb, cos, sin, defer_ffn_residual=True)
        return second_block(x_pre, text, temb, cos, sin, ffn_residual=residual)

    with torch.no_grad():
        eager = two_blocks(first, second, x)
        compiled = two_blocks(
            torch.compile(first, fullgraph=True), torch.compile(second, fullgraph=True), x
        )
    assert _cosine(compiled, eager) > 0.999


@_FP8_GPU
@pytest.mark.parametrize("batch", [1, 2])
def test_output_modulation_kernel_matches_eager(batch):
    """The output head's one-pass modulation on the model's chunked [B, 1, D] scale and shift."""
    model = WanTransformer3DModel.__new__(WanTransformer3DModel)
    g = torch.Generator(device="cuda").manual_seed(5)
    x = torch.randn(batch, 3120, HIDDEN, device="cuda", generator=g).bfloat16()
    table = torch.randn(1, 2, HIDDEN, device="cuda", generator=g) * 0.1
    temb = (torch.randn(batch, HIDDEN, device="cuda", generator=g) * 0.1).bfloat16()
    shift, scale = (table + temb.unsqueeze(1)).chunk(2, dim=1)
    assert not scale.reshape(batch, -1).is_contiguous() or batch == 1
    assert _modulation_kernel_applies(x, scale, shift, torch.bfloat16)
    # Per-token rows and non-fp32 modulation keep the eager ops.
    per_token = torch.zeros(batch, x.shape[1], HIDDEN, device="cuda")
    assert not _modulation_kernel_applies(x, per_token, per_token, torch.bfloat16)
    assert not _modulation_kernel_applies(x, scale.bfloat16(), shift, torch.bfloat16)
    # No rows, or modulation on another device, keep the eager ops.
    empty = x[:, :0]
    assert not _modulation_kernel_applies(empty, scale, shift, torch.bfloat16)
    assert not _modulation_kernel_applies(x, scale.cpu(), shift.cpu(), torch.bfloat16)
    fused = model._modulate_output(x, scale, shift, torch.bfloat16)
    _bitwise(fused, (x * (1 + scale) + shift).to(torch.bfloat16))


# ---------------------------------------------------------------------------
# TRTLLM per-tensor FP8 attention on the trtllm-gen dense FP8 kernels.
# ---------------------------------------------------------------------------


def _sdpa(q, k, v):
    """[B, S, H, D] reference in FP32."""
    out = F.scaled_dot_product_attention(*(t.float().transpose(1, 2) for t in (q, k, v)))
    return out.transpose(1, 2)


def _qkv(batch, seq, heads, seed=0):
    """Seeded BF16 [B, S, H, D] Q, K and V."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    return [
        torch.randn(batch, seq, heads, HEAD_DIM, device="cuda", generator=g).bfloat16()
        for _ in range(3)
    ]


def _backend(backend, heads, quant=_TRTLLM_FP8):
    """Attention backend with the given FP8 recipe."""
    return create_attention(
        backend=backend,
        layer_idx=0,
        num_heads=heads,
        head_dim=HEAD_DIM,
        dtype=torch.bfloat16,
        attention_config=AttentionConfig(backend=backend, quant_attention_config=quant),
        attention_metadata_state=create_attention_metadata_state(),
    )


def _model_config(backend, quant=_TRTLLM_FP8, heads=12, fp8_linears=False):
    """Model config for a Wan attention layer, with static-FP8 Linears when ``fp8_linears``."""
    config = DiffusionModelConfig(
        pretrained_config=SimpleNamespace(
            hidden_size=heads * HEAD_DIM,
            num_attention_heads=heads,
            attention_head_dim=HEAD_DIM,
            eps=1e-6,
        ),
        quant_config=QuantConfig(quant_algo=QuantAlgo.FP8) if fp8_linears else QuantConfig(),
        attention=AttentionConfig(backend=backend, quant_attention_config=quant),
    )
    config.attention_metadata_state = create_attention_metadata_state()
    return config


def _wan_self_attention(backend, quant=_TRTLLM_FP8, heads=12, **kwargs):
    """Wan self-attention with fused QKV, QK norm and RoPE and seeded weights."""
    attn = Attention(
        hidden_size=heads * HEAD_DIM,
        num_attention_heads=heads,
        qkv_mode=QKVMode.FUSE_QKV,
        qk_norm=True,
        qk_norm_mode="full",
        fuse_qk_norm_rope=True,
        config=_model_config(backend, quant, heads),
        enable_sequence_parallel=False,
        **kwargs,
    ).cuda()
    g = torch.Generator(device="cuda").manual_seed(7)
    with torch.no_grad():
        for name, p in attn.named_parameters():
            if "norm" in name:
                p.copy_(1.0 + 0.1 * torch.randn(p.shape, device="cuda", generator=g))
            else:
                p.copy_(0.02 * torch.randn(p.shape, device="cuda", generator=g))
    return attn


def _wan_rope(seq):
    """Wan-style [1, S, 1, D] cos/sin tables with interleaved pairs."""
    pos = torch.arange(seq, dtype=torch.float64)
    inv = 1.0 / (10000 ** (torch.arange(0, HEAD_DIM, 2, dtype=torch.float64) / HEAD_DIM))
    angles = torch.outer(pos, inv)
    cos = angles.cos().repeat_interleave(2, dim=-1).float()
    sin = angles.sin().repeat_interleave(2, dim=-1).float()
    return cos.view(1, seq, 1, HEAD_DIM).cuda(), sin.view(1, seq, 1, HEAD_DIM).cuda()


@_SM107_ONLY
@pytest.mark.parametrize("batch,seq,heads", [(1, 1560, 10), (2, 1560, 40)])
def test_bf16_input_matches_sdpa_and_cudnn(batch, seq, heads):
    """BF16 inputs on the dense FP8 kernels match SDPA and cuDNN FP8."""
    trtllm = _backend("TRTLLM", heads)
    assert trtllm._dense_fp8 is not None
    q, k, v = _qkv(batch, seq, heads)
    out = trtllm.forward(q=q, k=k, v=v, batch_size=batch, seq_len=seq)
    assert out.shape == (batch, seq, heads * HEAD_DIM) and out.dtype == torch.bfloat16
    ref = _sdpa(q, k, v).reshape(batch, seq, -1)
    assert _cosine(out, ref) > 0.99
    assert _rel_l2(out, ref) < 0.15

    cudnn = _backend("CUDNN", heads)
    out_cudnn = cudnn.forward(q=q, k=k, v=v, batch_size=batch, seq_len=seq)
    assert _cosine(out, out_cudnn.reshape(batch, seq, -1)) > 0.998


@_SM107_ONLY
@pytest.mark.parametrize("out_fp8", [False, True])
def test_prequantized_matches_sdpa(out_fp8):
    """Prequantized Q/K/V match SDPA with BF16 and e4m3 output."""
    batch, seq, heads = 2, 1560, 40
    trtllm = _backend("TRTLLM", heads)
    assert trtllm.accepts_fp8_qkv()
    # SM107 ships the e4m3-output kernel for head_dim 128.
    assert trtllm.accepts_fp8_qkv(fp8_output=True)
    q, k, v = _qkv(batch, seq, heads, seed=1)
    qk_mul = math.sqrt(math.log2(math.e) / math.sqrt(HEAD_DIM))
    v_descale = (v.float().abs().amax() / E4M3_MAX).reshape(1)
    q8, k8 = ((t.float() * qk_mul).to(E4M3) for t in (q, k))
    v8 = (v.float() / v_descale).to(E4M3)
    ref = _sdpa(q, k, v)
    out_scale = (ref.abs().amax() / E4M3_MAX).reshape(1) if out_fp8 else None

    out = trtllm.forward_fp8(q8, k8, v8, v_descale, batch, seq, out_scale=out_scale)
    assert out.shape == (batch, seq, heads, HEAD_DIM)
    assert out.dtype == (E4M3 if out_fp8 else torch.bfloat16)
    dequant = out.float() * out_scale if out_fp8 else out.float()
    assert _cosine(dequant, ref) > 0.99
    assert _rel_l2(dequant, ref) < 0.15


@_SM107_ONLY
def test_attention_module_uses_fp8_producer():
    """The FP8 QKV producer matches the backend's own quantization and BF16."""
    batch, seq, heads = 2, 1560, 12
    attn = _wan_self_attention("TRTLLM", heads=heads)
    assert attn._fp8_qkv_producer
    hidden = torch.randn(batch, seq, heads * HEAD_DIM, device="cuda").bfloat16()
    freqs = _wan_rope(seq)
    with torch.no_grad():
        out = attn(hidden, freqs=freqs)
        # Same module through the BF16 QK norm + RoPE and the backend's own quantization.
        attn._fp8_qkv_producer = False
        out_backend_quant = attn(hidden, freqs=freqs)
        vanilla = _wan_self_attention("VANILLA", quant=None, heads=heads)
        vanilla.load_state_dict(attn.state_dict())
        out_bf16 = vanilla(hidden, freqs=freqs)
    assert out.shape == out_bf16.shape
    assert _cosine(out, out_backend_quant) > 0.995
    assert _cosine(out, out_bf16) > 0.99


@_SM107_ONLY
def test_attention_module_fp8_producer_under_compile():
    """The FP8 QKV producer under torch.compile matches eager."""
    batch, seq, heads = 1, 1560, 12
    attn = _wan_self_attention("TRTLLM", heads=heads)
    hidden = torch.randn(batch, seq, heads * HEAD_DIM, device="cuda").bfloat16()
    freqs = _wan_rope(seq)
    with torch.no_grad():
        eager = attn(hidden, freqs=freqs)
        compiled = torch.compile(attn, fullgraph=True)(hidden, freqs=freqs)
    torch.testing.assert_close(compiled, eager, rtol=0.02, atol=0.02)
    assert _cosine(compiled, eager) > 0.9999


@_SM107_ONLY
@pytest.mark.parametrize(
    "backend,kwargs",
    [
        ("TRTLLM", {"qk_norm_mode": "per_head"}),
        ("TRTLLM", {"fuse_qk_norm_rope": False}),
        ("CUDNN", {}),
    ],
)
def test_fp8_producer_off(backend, kwargs):
    """Per-head QK norm, unfused QK norm and cuDNN do not use the FP8 producer."""
    defaults = dict(
        qkv_mode=QKVMode.FUSE_QKV, qk_norm=True, qk_norm_mode="full", fuse_qk_norm_rope=True
    )
    defaults.update(kwargs)
    attn = Attention(
        hidden_size=12 * HEAD_DIM,
        num_attention_heads=12,
        config=_model_config(backend),
        enable_sequence_parallel=False,
        **defaults,
    )
    assert not attn._fp8_qkv_producer


@_SM107_ONLY
def test_quant_exclusions_turn_the_fp8_producer_off():
    """An excluded layer has no FP8 producer; an ignored step runs the BF16 backend."""
    batch, seq, heads = 1, 1560, 12
    excluded = _wan_self_attention(
        "TRTLLM",
        quant=_TRTLLM_FP8.model_copy(update={"ignore": ["*attn1*"]}),
        heads=heads,
        module_name="blocks.0.attn1",
    )
    assert not excluded._fp8_qkv_producer

    attn = _wan_self_attention(
        "TRTLLM", quant=_TRTLLM_FP8.model_copy(update={"ignore_steps": [0]}), heads=heads
    )
    assert attn._fp8_qkv_producer
    hidden = torch.randn(batch, seq, heads * HEAD_DIM, device="cuda").bfloat16()
    freqs = _wan_rope(seq)
    with torch.no_grad():
        out_fp8 = attn(hidden, freqs=freqs)
        attn._attention_metadata_state["attention_quant_ignored"] = True
        out_ignored = attn(hidden, freqs=freqs)
        vanilla = _wan_self_attention("VANILLA", quant=None, heads=heads)
        vanilla.load_state_dict(attn.state_dict())
        out_bf16 = vanilla(hidden, freqs=freqs)
    assert _cosine(out_ignored, out_bf16) > 0.9999
    assert _cosine(out_fp8, out_bf16) > 0.99
    assert not torch.equal(out_fp8, out_ignored)


@_SM107_ONLY
def test_cross_attention_runs_on_cudnn_fp8(monkeypatch):
    """Cross-attention with the FP8 recipe runs on cuDNN FP8."""

    def cross_attention():
        """Wan cross-attention layer on the TRTLLM backend."""
        return Attention(
            hidden_size=12 * HEAD_DIM,
            num_attention_heads=12,
            qkv_mode=QKVMode.SEPARATE_QKV,
            qk_norm=True,
            config=_model_config("TRTLLM"),
            enable_sequence_parallel=False,
        )

    attn = cross_attention()
    assert isinstance(attn.attn, CuDNNAttention)
    # cuDNN FP8 does not take key_padding_mask; masked calls go to VANILLA.
    assert isinstance(attn._masked_attn, VanillaAttention)
    # PrimTS on or off, the FP8 producer runs on the dense FP8 kernels, so the routing holds.
    monkeypatch.setenv("TLLM_FMHA_LIBS", "+prims_ts")
    assert isinstance(cross_attention().attn, CuDNNAttention)
    monkeypatch.setenv("TLLM_FMHA_LIBS", "-prims_ts")
    assert isinstance(cross_attention().attn, CuDNNAttention)


@_SM107_ONLY
def test_masked_cross_attention_matches_vanilla():
    """Masked cross-attention under the FP8 recipe runs on VANILLA and matches it."""

    def cross_attention(backend, quant):
        """Wan cross-attention layer with seeded weights."""
        attn = Attention(
            hidden_size=12 * HEAD_DIM,
            num_attention_heads=12,
            qkv_mode=QKVMode.SEPARATE_QKV,
            qk_norm=True,
            config=_model_config(backend, quant),
            enable_sequence_parallel=False,
        ).cuda()
        g = torch.Generator(device="cuda").manual_seed(3)
        with torch.no_grad():
            for name, p in attn.named_parameters():
                scale = 0.1 if "norm" in name else 0.02
                base = 1.0 if "norm" in name else 0.0
                p.copy_(base + scale * torch.randn(p.shape, device="cuda", generator=g))
        return attn

    fp8, vanilla = cross_attention("TRTLLM", _TRTLLM_FP8), cross_attention("VANILLA", None)
    hidden = torch.randn(1, 256, 12 * HEAD_DIM, device="cuda").bfloat16()
    text = torch.randn(1, 64, 12 * HEAD_DIM, device="cuda").bfloat16()
    mask = torch.ones(1, 64, dtype=torch.bool, device="cuda")
    mask[:, 48:] = False
    with torch.no_grad():
        out = fp8(hidden, encoder_hidden_states=text, key_padding_mask=mask)
        expected = vanilla(hidden, encoder_hidden_states=text, key_padding_mask=mask)
    torch.testing.assert_close(out, expected)


@_SM107_ONLY
def test_dense_fp8_needs_the_recipe():
    """Without the FP8 recipe the backend has no dense FP8 path."""
    trtllm = _backend("TRTLLM", 10, quant=None)
    assert trtllm._dense_fp8 is None
    assert not trtllm.accepts_fp8_qkv()


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "sm,sparse,kv_heads", [(100, False, 12), (103, False, 12), (107, True, 12), (107, False, 4)]
)
def test_dense_fp8_unavailable_off_sm107_on_sparse_or_gqa_layers(monkeypatch, sm, sparse, kv_heads):
    """The dense FP8 path serves only MHA layers on SM107, never a sparse (e.g. SkipSoftmax) one."""
    monkeypatch.setattr(dense_fp8, "get_sm_version", lambda: sm)
    created = dense_fp8.DenseFp8Attention.create(
        num_heads=12,
        num_kv_heads=kv_heads,
        head_dim=HEAD_DIM,
        quant_attention_config=_TRTLLM_FP8,
        has_sparse_attention=sparse,
    )
    assert created is None


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "sm,quant,sparse,expected",
    [
        (107, _TRTLLM_FP8, False, True),
        (100, _TRTLLM_FP8, False, False),
        (103, _TRTLLM_FP8, False, False),
        (107, _TRTLLM_FP8, True, False),
        (107, None, False, False),
    ],
)
def test_dense_fp8_routing(monkeypatch, sm, quant, sparse, expected):
    """Cross-attention and context-parallel layers go to cuDNN FP8 exactly when the dense FP8
    kernels serve the recipe: per-tensor FP8, no sparse attention, SM107."""
    monkeypatch.setattr(dense_fp8, "get_sm_version", lambda: sm)
    config = SimpleNamespace(
        quant_attention_config=quant,
        sparse_attention_config=object() if sparse else None,
    )
    assert _needs_cudnn_fp8_fallback(config) is expected


@_SM107_ONLY
def test_prequantized_path_defers_the_output_rescale_only_when_asked():
    """The lossy deferred output rescale is off by default and follows defer_fp8_rescale()."""
    trtllm = _backend("TRTLLM", 40)
    assert trtllm.accepts_fp8_qkv()
    dense = trtllm._dense_fp8
    assert not dense.defer_rescale
    assert trtllm.defer_fp8_rescale(True)
    assert dense.defer_rescale
    assert not trtllm.defer_fp8_rescale(False)
    assert not dense.defer_rescale


def _wan_cross_attention(backend, heads=12, quant=_TRTLLM_FP8, **kwargs):
    """Wan cross-attention with static-FP8 Linears (so to_out takes an e4m3 input) and seeded
    weights."""
    attn = Attention(
        hidden_size=heads * HEAD_DIM,
        num_attention_heads=heads,
        qkv_mode=QKVMode.SEPARATE_QKV,
        qk_norm=True,
        qk_norm_mode="full",
        config=_model_config(backend, quant, heads, fp8_linears=True),
        enable_sequence_parallel=False,
        **kwargs,
    ).cuda()
    g = torch.Generator(device="cuda").manual_seed(9)
    with torch.no_grad():
        for name, p in attn.named_parameters():
            if "norm" in name:
                p.copy_(1.0 + 0.1 * torch.randn(p.shape, device="cuda", generator=g))
            elif p.dtype != E4M3:
                p.copy_(0.02 * torch.randn(p.shape, device="cuda", generator=g))
        for module in attn.modules():
            if isinstance(module, Linear) and module.weight.dtype == E4M3:
                w = 0.02 * torch.randn(module.weight.shape, device="cuda", generator=g)
                module.weight.copy_((w / WEIGHT_SCALE).to(E4M3))
                module.weight_scale.fill_(WEIGHT_SCALE)
                module.input_scale.fill_(INPUT_SCALE)
                module.inv_input_scale.fill_(1.0 / INPUT_SCALE)
    for module in attn.modules():
        if isinstance(module, Linear):
            module.post_load_weights()
    return attn


@_SM107_ONLY
@pytest.mark.parametrize("heads", [24, 40])
@pytest.mark.parametrize("calibrated", [False, True])
def test_static_fp8_cross_attention(heads, calibrated):
    """norm_q + static-scale e4m3 Q in one kernel feeding cuDNN FP8, against the per-call scale,
    with the bound-derived scale or a calibrated maximum."""
    attn = _wan_cross_attention("TRTLLM", heads)
    assert isinstance(attn.attn, CuDNNAttention)
    # Gaussian rows keep |norm_q(q)| near 8; a calibrated maximum of 16 leaves headroom.
    q_amax = 16.0 if calibrated else None
    state_keys = set(attn.state_dict())
    assert attn.enable_fp8_cross_attention(q_amax)
    # Enabling registers no new parameters or buffers (to_out's scale stays to_out's own).
    assert set(attn.state_dict()) == state_keys
    width = heads * HEAD_DIM
    bound = width**0.5 * attn.norm_q.weight.float().abs().max() * (1.0 + 2.0**-8) ** 2
    expected = min(bound.item(), q_amax) if calibrated else bound.item()
    torch.testing.assert_close(attn._fp8_q_descale.item(), expected / E4M3_MAX)

    g = torch.Generator(device="cuda").manual_seed(4)
    x = torch.randn(2, 1560, width, device="cuda", generator=g).bfloat16()
    text = torch.randn(2, 512, width, device="cuda", generator=g).bfloat16()
    with torch.no_grad():
        q, k, v = attn.get_qkv(x, text)
        static = attn.fp8_cross_attention(q, k, v)
        qn, kn = attn.apply_qk_norm(q, k)
        dynamic = attn._attn_impl(qn, kn, v)
    assert static.shape == dynamic.shape
    # to_out is static FP8, so the attention hands it an e4m3 output.
    assert attn._fp8_cross_output and static.dtype == E4M3
    out = static.float() * attn.to_out[0].input_scale
    assert _cosine(out, dynamic) > 0.995
    # The static scale and the fp32 norm weight follow the module across devices.
    attn.cpu()
    assert attn._fp8_q_descale.device.type == attn._fp8_q_norm_weight.device.type == "cpu"


@_SM107_ONLY
def test_static_fp8_cross_attention_edge_cases():
    """A masked call takes the unquantized fallback; an all-zero norm_q weight keeps a finite
    scale, zero Q and a finite output; unusable calibrated maxima are rejected."""
    heads, width = 24, 24 * HEAD_DIM
    attn = _wan_cross_attention("TRTLLM", heads)
    g = torch.Generator(device="cuda").manual_seed(4)
    x = torch.randn(2, 1560, width, device="cuda", generator=g).bfloat16()
    text = torch.randn(2, 64, width, device="cuda", generator=g).bfloat16()
    mask = torch.ones(2, 64, dtype=torch.bool, device="cuda")
    mask[:, 48:] = False

    for bad in (float("inf"), float("nan"), 0.0, -1.0, 1e-38):
        with pytest.raises(ValueError, match="calibrated Q amax"):
            attn.enable_fp8_cross_attention(bad)
        assert not attn.static_fp8_cross_attention

    assert attn.enable_fp8_cross_attention()
    with torch.no_grad():
        q, k, v = attn.get_qkv(x, text)
        masked = attn.fp8_cross_attention(q, k, v, key_padding_mask=mask)
        qn, kn = attn.apply_qk_norm(q, k)
        torch.testing.assert_close(masked, attn._attn_impl(qn, kn, v, key_padding_mask=mask))
    assert masked.dtype == torch.bfloat16

    with torch.no_grad():
        attn.norm_q.weight.zero_()
    assert attn.enable_fp8_cross_attention()
    assert torch.isfinite(attn._fp8_q_inv_scale).all() and attn._fp8_q_descale.item() > 0
    with torch.no_grad():
        q, k, v = attn.get_qkv(x, text)
        _, q8 = residual_norm_quant(
            q,
            ResidualNormMode.RMS_NORM,
            q.shape[1],
            weight=attn._fp8_q_norm_weight,
            eps=float(attn.norm_q.variance_epsilon),
            inv_out_scale=attn._fp8_q_inv_scale,
        )
        assert (q8.float() == 0).all(), "zero Q must stay zero, not NaN"
        static = attn.fp8_cross_attention(q, k, v)
        qn, kn = attn.apply_qk_norm(q, k)
        dynamic = attn._attn_impl(qn, kn, v)
    assert static.dtype == E4M3
    out = static.float() * attn.to_out[0].input_scale
    assert torch.isfinite(out).all()
    assert _cosine(out, dynamic) > 0.995


@_SM107_ONLY
def test_failed_plan_leaves_no_fusion_enabled():
    """A calibrated maximum that enable_fp8_cross_attention rejects fails the plan with the block
    back in its unfused state."""
    block = _block(_config("TRTLLM", _TRTLLM_FP8))
    with pytest.raises(ValueError, match="calibrated Q amax"):
        block.plan_fp8_fusions(lossy_attention=True, cross_attention_q_amax=float("inf"))
    assert not block._fp8_block
    assert not block.ffn._use_fp8_gelu_fusion
    assert not block.attn1._fp8_output
    assert not block.attn2.static_fp8_cross_attention
    for linear in (getattr(block.attn1, "qkv_proj", None), getattr(block.attn2, "to_q", None)):
        assert linear is None or not linear._fp8_fuse_bias


@pytest.mark.parametrize(
    "backend,quant",
    [
        pytest.param("VANILLA", None, marks=_FP8_GPU, id="bf16"),
        pytest.param(
            "TRTLLM",
            _TRTLLM_FP8.model_copy(update={"ignore_steps": [0]}),
            marks=_SM107_ONLY,
            id="ignore_steps",
        ),
        pytest.param(
            "TRTLLM",
            _TRTLLM_FP8.model_copy(update={"ignore": ["*attn2*"]}),
            marks=_SM107_ONLY,
            id="ignore",
        ),
    ],
)
def test_static_fp8_cross_attention_is_off(backend, quant):
    """BF16 cross-attention, and a layer excluded from attention quantization or with steps that
    ignore it, keep the cross-attention without static FP8 Q or output."""
    attn = _wan_cross_attention(backend, 24, quant=quant, module_name="blocks.0.attn2")
    assert not attn.enable_fp8_cross_attention()
    assert not attn.static_fp8_cross_attention
    assert attn._fp8_q_descale is None


# ---------------------------------------------------------------------------
# Wan pipeline_config key enable_fp8_lossy_attention and the load-time block fusion plans.
# ---------------------------------------------------------------------------


@pytest.fixture
def wan_checkpoint(tmp_path: Path) -> str:
    """Only the metadata that pipeline detection and configuration read."""
    (tmp_path / "model_index.json").write_text(
        json.dumps(
            {
                "_class_name": "WanPipeline",
                "transformer": ["diffusers", "WanTransformer3DModel"],
                "vae": ["diffusers", "AutoencoderKLWan"],
            }
        ),
        encoding="utf-8",
    )
    transformer_dir = tmp_path / "transformer"
    transformer_dir.mkdir()
    (transformer_dir / "config.json").write_text(
        json.dumps({"_class_name": "WanTransformer3DModel"}), encoding="utf-8"
    )
    return str(tmp_path)


@pytest.mark.cpu_only
def test_pipeline_config_keys(wan_checkpoint: str) -> None:
    """enable_fp8_lossy_attention defaults off and an override reaches the model config; the
    block fusions follow the checkpoint and take no key."""
    default_args = VisualGenArgs(model=wan_checkpoint)
    loader = PipelineLoader(default_args, device="cpu")
    assert loader._resolve_pipeline_config(wan_checkpoint) == {
        "enable_fp8_block_fusions": None,
        "enable_fp8_lossy_attention": False,
        "fp8_cross_attention_q_amax": "",
    }

    args = VisualGenArgs(model=wan_checkpoint, pipeline_config={"enable_fp8_lossy_attention": True})
    resolved = PipelineLoader(args, device="cpu")._resolve_pipeline_config(wan_checkpoint)
    assert resolved == {
        "enable_fp8_block_fusions": None,
        "enable_fp8_lossy_attention": True,
        "fp8_cross_attention_q_amax": "",
    }
    config = DiffusionPipelineConfig.from_pretrained(
        wan_checkpoint, args=args, pipeline_config=resolved, device="cpu"
    )
    assert config.extra_attrs["enable_fp8_lossy_attention"] is True

    # An explicit value reaches the model config.
    args = VisualGenArgs(model=wan_checkpoint, pipeline_config={"enable_fp8_block_fusions": True})
    resolved = PipelineLoader(args, device="cpu")._resolve_pipeline_config(wan_checkpoint)
    assert resolved["enable_fp8_block_fusions"] is True

    # A quoted "false" is rejected instead of being read as true.
    args = VisualGenArgs(
        model=wan_checkpoint, pipeline_config={"enable_fp8_lossy_attention": "false"}
    )
    with pytest.raises(ValueError, match="must be true or false"):
        PipelineLoader(args, device="cpu")._resolve_pipeline_config(wan_checkpoint)


def _tiny_model(num_layers: int = 2, lossy_attention: bool = False) -> WanTransformer3DModel:
    """A small BF16 Wan transformer on CPU with the lossy-attention key set."""
    heads, head_dim = 2, 128
    config = DiffusionModelConfig(
        pretrained_config=SimpleNamespace(
            attention_head_dim=head_dim,
            cross_attn_norm=True,
            eps=1e-6,
            ffn_dim=512,
            freq_dim=256,
            in_channels=16,
            num_attention_heads=heads,
            num_layers=num_layers,
            out_channels=16,
            patch_size=[1, 2, 2],
            qk_norm="rms_norm_across_heads",
            rope_max_seq_len=1024,
            text_dim=256,
            hidden_size=heads * head_dim,
            torch_dtype="bfloat16",
        ),
        quant_config=QuantConfig(),
        skip_create_weights_in_init=False,
    )
    config.extra_attrs["enable_fp8_lossy_attention"] = lossy_attention
    return WanTransformer3DModel(model_config=config)


@pytest.mark.cpu_only
def test_block_fusions_key_opt_out(monkeypatch) -> None:
    """enable_fp8_block_fusions: false plans no block; unset and true plan every block; other
    values fail the load."""
    planned = []

    def plan(self, log=False, cross_attention_q_amax=None, lossy_attention=False):
        planned.append(lossy_attention)
        return False

    monkeypatch.setattr(WanBlock, "plan_fp8_fusions", plan)
    for value, plans in ((None, True), (True, True), (False, False)):
        planned.clear()
        model = _tiny_model(lossy_attention=True)
        model.model_config.extra_attrs["enable_fp8_block_fusions"] = value
        with patch.object(trtllm_logger, "warning") as warning:
            model.post_load_weights()
        assert bool(planned) is plans
        assert not model._fused_output_modulation
        assert any(
            "is set but enable_fp8_block_fusions" in str(c.args[0]) for c in warning.call_args_list
        ) is (not plans)
    for bad in ("false", 0):
        model.model_config.extra_attrs["enable_fp8_block_fusions"] = bad
        with pytest.raises(ValueError, match="must be true or false"):
            model.post_load_weights()


@pytest.mark.cpu_only
@pytest.mark.parametrize("fuses", [False, True])
@pytest.mark.parametrize("lossy_attention", [False, True])
def test_post_load_weights_always_plans_block_fusions(monkeypatch, fuses, lossy_attention) -> None:
    """post_load_weights plans every block, with the lossy attention steps only when the key is
    on; the key is ignored with a warning when no block fuses."""
    planned = []

    def plan(self, log=False, cross_attention_q_amax=None, lossy_attention=False):
        planned.append(lossy_attention)
        self._fp8_block = fuses
        return fuses

    monkeypatch.setattr(WanBlock, "plan_fp8_fusions", plan)
    model = _tiny_model(lossy_attention=lossy_attention)
    with patch.object(trtllm_logger, "warning") as warning:
        model.post_load_weights()
    # One planning pass per block, with no extra probe.
    assert planned == [lossy_attention] * len(model.blocks)
    ignored = [
        call
        for call in warning.call_args_list
        if "enable_fp8_lossy_attention is set but no Wan block" in str(call.args[0])
    ]
    assert len(ignored) == (1 if lossy_attention and not fuses else 0)


@pytest.mark.cpu_only
def test_output_modulation_follows_the_planned_block_fusions(monkeypatch) -> None:
    """The one-pass output-head modulation runs only with planned block fusions, on GPU tensors."""
    model = _tiny_model()
    model.post_load_weights()  # BF16: no block fuses.
    assert not model._fused_output_modulation
    model = _tiny_model()
    _plan(monkeypatch, model, set())
    assert not model._fused_output_modulation
    _plan(monkeypatch, model, {model.blocks[0]})
    assert model._fused_output_modulation
    # CPU tensors keep the eager ops (the kernel is checked on the GPU by
    # test_output_modulation_kernel_matches_eager).
    x = torch.zeros(2, 8, model.config.hidden_size, dtype=torch.bfloat16)
    per_batch = torch.zeros(2, 1, model.config.hidden_size)
    assert not _modulation_kernel_applies(x, per_batch, per_batch, torch.bfloat16)


def _plan(monkeypatch, model, planned_blocks):
    def plan(self, log=False, cross_attention_q_amax=None, lossy_attention=False):
        self._fp8_block = self in planned_blocks
        return self._fp8_block

    monkeypatch.setattr(WanBlock, "plan_fp8_fusions", plan)
    model.post_load_weights()


@pytest.mark.cpu_only
def test_ffn_residual_handoff_plan(monkeypatch) -> None:
    """Only a planned block followed by a planned block hands its FFN residual off, only for a
    per-batch temb of x's batch, and through torch.compile's wrapper only."""
    model = _tiny_model(num_layers=4)
    blocks = list(model.blocks)
    _plan(monkeypatch, model, {blocks[0], blocks[1], blocks[3]})

    hidden = model.config.hidden_size
    per_batch_temb = torch.zeros(1, 6, hidden)
    per_token_temb = torch.zeros(1, 8, 6, hidden)
    assert model._ffn_residual_handoff(per_batch_temb, 1) == [True, False, False, False]
    assert model._ffn_residual_handoff(per_token_temb, 1) == [False] * 4
    # A temb with another batch than x keeps every block on its own residual pass.
    assert model._ffn_residual_handoff(per_batch_temb, 2) == [False] * 4

    class Compiled(torch.nn.Module):
        def __init__(self, block):
            super().__init__()
            self._orig_mod = block

    class Wrapper(torch.nn.Module):
        pass

    model.blocks = torch.nn.ModuleList([Compiled(blocks[0]), Compiled(blocks[1])])
    assert model._ffn_residual_handoff(per_batch_temb, 1) == [True, False]
    model.blocks = torch.nn.ModuleList([Wrapper(), Compiled(blocks[1])])
    assert model._ffn_residual_handoff(per_batch_temb, 1) == [False, False]


@pytest.mark.cpu_only
def test_transformer_loop_routes_the_ffn_residual(monkeypatch) -> None:
    """The block loop passes each deferred FFN residual to the next block and defers nothing from
    a block whose successor is off the static-FP8 path or from the last block."""
    model = _tiny_model(num_layers=3)
    blocks = list(model.blocks)
    _plan(monkeypatch, model, {blocks[0], blocks[1]})  # fused, fused, unfused
    hidden = model.config.hidden_size
    calls = []
    residuals = {}

    def forward(
        self, x, text, temb, cos, sin, timestep=None, ffn_residual=None, defer_ffn_residual=False
    ):
        idx = blocks.index(self)
        calls.append((idx, ffn_residual, defer_ffn_residual))
        if defer_ffn_residual:
            residuals[idx] = WanFfnResidual(x, None, None)
            return x, residuals[idx]
        return x

    monkeypatch.setattr(WanBlock, "forward", forward)
    with torch.no_grad():
        model(
            torch.zeros(1, 16, 1, 4, 4, dtype=torch.bfloat16),
            torch.tensor([0.5]),
            torch.zeros(1, 8, 256, dtype=torch.bfloat16),
        )
    assert [(idx, defer) for idx, _, defer in calls] == [(0, True), (1, False), (2, False)]
    assert calls[0][1] is None and calls[2][1] is None
    assert calls[1][1] is residuals[0], "block 1 must receive block 0's deferred residual"
    assert model._ffn_residual_handoff(torch.zeros(1, 6, hidden), 1) == [True, False, False]


@pytest.mark.cpu_only
def test_cross_attention_q_amax_file(tmp_path, monkeypatch) -> None:
    """The calibrated Q maxima (times their margin) reach each planned block by module name; a
    missing layer and an empty path leave the bound-derived scale; without
    enable_fp8_lossy_attention the file is unused."""
    assert load_cross_attention_q_amax("") == {}
    both = ["blocks.0.attn2", "blocks.1.attn2"]
    planned, seen = [], {}
    fuses = {"blocks": True}

    def plan(self, log=False, cross_attention_q_amax=None, lossy_attention=False):
        planned.append(self.attn2.module_name)
        self._fp8_block = fuses["blocks"]
        if fuses["blocks"] and lossy_attention:
            self.attn2._fp8_q_descale = torch.ones(1)  # static-FP8 cross-attention is on
        return fuses["blocks"]

    def enable(self, q_amax=None):
        seen[self.module_name] = q_amax
        return True

    monkeypatch.setattr(WanBlock, "plan_fp8_fusions", plan)
    monkeypatch.setattr(Attention, "enable_fp8_cross_attention", enable)

    def assert_unfused(model):
        assert not model._fused_output_modulation
        for block in model.blocks:
            assert not block._fp8_block and not block.attn2.static_fp8_cross_attention

    # Without enable_fp8_lossy_attention the file is not read (a missing file does not fail the
    # load) and a warning says so.
    model = _tiny_model()
    model.model_config.extra_attrs["fp8_cross_attention_q_amax"] = str(tmp_path / "missing.json")
    with patch.object(trtllm_logger, "warning") as warning:
        model.post_load_weights()
    assert planned == both and seen == {}
    assert any(
        "enable_fp8_lossy_attention is off" in str(call.args[0]) for call in warning.call_args_list
    )

    path = tmp_path / "q_amax.json"
    path.write_text(json.dumps({"margin": 1.5, "amax": {"blocks.0.attn2": 4.0}}))
    assert load_cross_attention_q_amax(str(path)) == {"blocks.0.attn2": 6.0}

    # Each block is planned once; the calibrated maximum then reaches the layer it names.
    planned.clear()
    model = _tiny_model(lossy_attention=True)
    model.model_config.extra_attrs["fp8_cross_attention_q_amax"] = str(path)
    model.post_load_weights()
    assert planned == both and seen == {"blocks.0.attn2": 6.0}

    path.write_text(json.dumps({"margin": 0.5, "amax": {}}))
    with pytest.raises(ValueError, match="margin"):
        load_cross_attention_q_amax(str(path))
    path.write_text(json.dumps({"margin": 1.5, "blocks.0.attn2": 4.0}))
    with pytest.raises(ValueError, match="'amax' object"):
        load_cross_attention_q_amax(str(path))
    with pytest.raises(FileNotFoundError):
        load_cross_attention_q_amax(str(tmp_path / "missing.json"))
    # A non-string path is rejected instead of being opened as a file descriptor.
    with pytest.raises(ValueError, match="file path"):
        load_cross_attention_q_amax(True)

    for bad in ({"margin": "1.5", "amax": {}}, {"amax": {"blocks.0.attn2": "4"}}):
        path.write_text(json.dumps(bad))
        with pytest.raises(ValueError, match="number"):
            load_cross_attention_q_amax(str(path))
    # Maxima (times the margin) outside the range that keeps the e4m3 scale and its reciprocal
    # finite: non-positive, too small, or overflowing with the margin.
    for bad in (
        {"amax": {"blocks.0.attn2": -4.0}},
        {"amax": {"blocks.0.attn2": 1e-38}},
        {"margin": 10.0, "amax": {"blocks.0.attn2": 1e308}},
    ):
        path.write_text(json.dumps(bad))
        with pytest.raises(ValueError, match="between"):
            load_cross_attention_q_amax(str(path))
    path.write_text(json.dumps({"amax": {"blocks.0.attn2": 16.0}}))
    assert load_cross_attention_q_amax(str(path)) == {"blocks.0.attn2": 16.0}

    # A name of this transformer that is none of its layers fails the load, after one planning
    # pass per block, and leaves every block unfused.
    path.write_text(json.dumps({"amax": {"blocks.0.attn2": 4.0, "blocks.7.attn2": 4.0}}))
    planned.clear()
    seen.clear()
    with pytest.raises(ValueError, match="blocks.7.attn2"):
        model.post_load_weights()
    assert planned == both and seen == {}
    assert_unfused(model)

    # Names of another transformer match no layer here: the bound scale everywhere, with a warning.
    path.write_text(json.dumps({"amax": {"transformer_2.blocks.0.attn2": 4.0}}))
    monkeypatch.setattr(model.model_config, "component_name", "transformer")
    planned.clear()
    with patch.object(trtllm_logger, "warning") as warning:
        model.post_load_weights()
    assert planned == both and seen == {}
    assert any("match" in str(call.args[0]) for call in warning.call_args_list)

    # A misspelled or unprefixed name belongs to no transformer, so it fails the load here too.
    for bad in ("transformer2.blocks.0.attn2", "blocks.9.attn2"):
        path.write_text(json.dumps({"amax": {bad: 4.0, "transformer_2.blocks.0.attn2": 4.0}}))
        with pytest.raises(ValueError, match="no cross-attention layer"):
            model.post_load_weights()
    model.model_config.extra_attrs["fp8_cross_attention_q_amax"] = None
    model.post_load_weights()  # an empty YAML value is no path
    model.model_config.extra_attrs["fp8_cross_attention_q_amax"] = str(path)

    # The calibration is read only when a block can use it: a missing file is an error for a
    # fusable checkpoint and ignored for one without fusable blocks.
    model = _tiny_model(lossy_attention=True)
    model.model_config.extra_attrs["fp8_cross_attention_q_amax"] = str(tmp_path / "missing.json")
    fuses["blocks"] = False
    planned.clear()
    model.post_load_weights()
    assert planned == both and seen == {}
    fuses["blocks"] = True
    planned.clear()
    with pytest.raises(FileNotFoundError):
        model.post_load_weights()
    assert planned == both
    assert_unfused(model)
