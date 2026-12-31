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
"""Tests for the DeCo-Attention CuTe DSL backend of VisualGen.

``require_deco_kernels`` (conftest.py) skips a test on a GPU without a kernel for its V format
and fails it when the kernel package does not import.
"""

import contextlib
import importlib
import itertools
import math
import multiprocessing

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.attention.backends.interface import PredefinedAttentionMask
from tensorrt_llm._torch.visual_gen.attention.backends import (
    CuTeDSLAttention,
    create_attention,
    get_visual_gen_attention_backend,
)
from tensorrt_llm._torch.visual_gen.attention.backends.cute_dsl import DeCoAttention
from tensorrt_llm._torch.visual_gen.attention.backends.cute_dsl import deco as deco_backend
from tensorrt_llm._torch.visual_gen.attention.backends.utils import (
    get_padding_support,
    get_quant_algorithm,
)
from tensorrt_llm._torch.visual_gen.cute_dsl_kernels.blackwell import deco_attention
from tensorrt_llm._torch.visual_gen.cute_dsl_kernels.blackwell.deco_attention.runtime import num_sms
from tensorrt_llm._torch.visual_gen.utils import Modality, kernel_tags, modality_tags
from tensorrt_llm.visual_gen.args import (
    AttentionConfig,
    BaseQuantAttentionConfig,
    DeCoQuantAttentionConfig,
    QuantAttentionConfig,
    VCQuantAttentionConfig,
)

HEAD_DIM = 128
V_DTYPES = ("fp8", "nvfp4")
# The error, in nats, of a kernel LSE against the FP32 LSE of the scores on rows of nearly
# uniform weights (q_scale 1). The quantization error of the QK scores causes it, after the
# kernels subtract their mean landing bias. Its RMS is from 0.010 to 0.017, its mean is in +-0.006
# and its largest value is below 0.08. With zero scores the LSE is exact.
LSE_RMS_TOLERANCE = 0.03
LSE_BIAS_TOLERANCE = 0.01
LSE_MAX_TOLERANCE = 0.1
# A per-modality key offset concentrates attention onto the tagged keys and reduces cross-key
# averaging of 4-bit NVFP4 QK quantization error.
LSE_TAGGED_MAX_TOLERANCE = 0.2
LSE_ZERO_SCORE_TOLERANCE = 1e-4
LSE_LANDING_BIAS_LOG2 = {
    "fp8": deco_attention.constants.LSE_LANDING_BIAS_LOG2,
    "nvfp4": deco_attention.constants.LSE_LANDING_BIAS_LOG2_NVFP4,
}
# Sequence lengths that no other forward of the process uses, one per request.
_UNSEEN_LENGTHS = itertools.count(2001)
MIN_SEQ_LEN = deco_backend.MIN_SEQ_LEN
MIN_CROSS_SEQ_LEN = deco_backend.MIN_CROSS_SEQ_LEN


@pytest.fixture
def kernel_calls(monkeypatch: pytest.MonkeyPatch) -> list:
    """The shapes of q in the calls of the kernels' ``prepare`` during the test."""
    calls: list = []
    prepare = deco_backend.deco_attention.prepare

    def counting(q, *args, **kwargs):
        calls.append(tuple(q.shape))
        return prepare(q, *args, **kwargs)

    monkeypatch.setattr(deco_backend.deco_attention, "prepare", counting)
    return calls


@pytest.fixture
def kernel_inputs(monkeypatch: pytest.MonkeyPatch) -> list:
    """The rows, valid lengths (``valid_seq_lens`` or ``valid_kv_lens``) and raw Grams passed to
    the kernels' ``prepare`` during the test, newest last."""
    calls: list = []
    prepare = deco_backend.deco_attention.prepare

    def recording(*args, **kwargs):
        lens = kwargs.get("valid_seq_lens")
        if lens is None:
            lens = kwargs.get("valid_kv_lens")
        calls.append((kwargs.get("rows"), lens, kwargs.get("grams")))
        return prepare(*args, **kwargs)

    monkeypatch.setattr(deco_backend.deco_attention, "prepare", recording)
    return calls


@pytest.fixture(autouse=True)
def _kernels_serve_short_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    """Allow small kernel inputs except in tests that restore the dispatch thresholds."""
    monkeypatch.setattr(deco_backend, "MIN_SEQ_LEN", 1)
    monkeypatch.setattr(deco_backend, "MIN_CROSS_SEQ_LEN", 1)


def _backend(num_heads: int, recipe: DeCoQuantAttentionConfig) -> DeCoAttention:
    """A DeCo layer from the factory."""
    attn = create_attention(
        backend="CUTEDSL",
        layer_idx=0,
        num_heads=num_heads,
        head_dim=HEAD_DIM,
        attention_config=AttentionConfig(backend="CUTEDSL", quant_attention_config=recipe),
    )
    assert isinstance(attn, DeCoAttention)
    return attn


def _kernel_recipe(v_dtype: str = "fp8", **overrides) -> DeCoQuantAttentionConfig:
    """Match the standalone kernel's sampling defaults for direct comparisons."""
    return DeCoQuantAttentionConfig(v_dtype=v_dtype, **overrides)


def _random_qkv(
    batch_size: int,
    seq_len: int,
    num_heads: int,
    device: torch.device,
    seed: int = 0,
    q_scale: float = 1.0,
    seq_len_kv: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Normal Q and K, V with a per-channel offset, as [B, S, H, D] bfloat16.

    The scores have standard deviation ``q_scale``: 1 gives nearly uniform attention weights,
    4 gives rows that a few keys dominate. ``seq_len_kv`` gives K and V a length of their own.
    """
    gen = torch.Generator(device=device).manual_seed(seed)
    shape = (batch_size, seq_len, num_heads, HEAD_DIM)
    kv_shape = (batch_size, seq_len_kv or seq_len, num_heads, HEAD_DIM)
    q = torch.randn(shape, generator=gen, device=device) * q_scale
    k = torch.randn(kv_shape, generator=gen, device=device)
    v = torch.randn(kv_shape, generator=gen, device=device)
    v = v + torch.randn((1, 1, num_heads, HEAD_DIM), generator=gen, device=device)
    return q.bfloat16(), k.bfloat16(), v.bfloat16()


def _sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, **kwargs) -> torch.Tensor:
    """FP32 SDPA reference on [B, S, H, D] tensors; K and V with fewer heads than Q are repeated
    for the Q heads of their group."""
    groups = q.shape[2] // k.shape[2]
    k, v = (x.float().repeat_interleave(groups, dim=2) for x in (k, v))
    out = F.scaled_dot_product_attention(
        q.float().transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), **kwargs
    )
    return out.transpose(1, 2)


def _relative_error(out: torch.Tensor, ref: torch.Tensor) -> float:
    return float((out.float() - ref).norm() / ref.norm())


def _decode_transform_record(
    tr_buf: torch.Tensor, rotation: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return `(d_q, d_k, m_safe)` in FP64 from a 1024-byte per-(batch, head) transform record."""
    d_q = tr_buf[..., :256].view(torch.bfloat16).double()
    d_k = tr_buf[..., 256:512].view(torch.bfloat16).double()
    c_rot = tr_buf[..., 512:1024].view(torch.float32).double()
    m_safe = ((c_rot @ rotation.double().mT) / 128.0) / d_k
    return d_q, d_k, m_safe


def _kernels(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    v_dtype: str = "fp8",
    lse: torch.Tensor | None = None,
    **kwargs,
) -> torch.Tensor:
    """The output of the kernel package on a workspace of its own; ``lse`` goes to
    ``attention``, ``kwargs`` go to ``prepare``, and a ``rank``, ``bases``, ``qk`` or
    ``qk_smoothing`` among them size the workspace as well."""
    batch_size, seq_len, num_heads, _ = q.shape
    num_bytes = deco_attention.workspace_size(
        batch_size,
        seq_len,
        num_heads,
        q.device,
        v_dtype,
        kwargs.get("rank"),
        bases=kwargs.get("bases", "shared"),
        qk=kwargs.get("qk"),
        qk_smoothing=kwargs.get("qk_smoothing", False),
        seq_len_kv=k.shape[1],
    )
    workspace = torch.empty(num_bytes, dtype=torch.uint8, device=q.device)
    operands = deco_attention.prepare(q, k, v, workspace, v_dtype, **kwargs)
    return deco_attention.attention(operands, torch.empty_like(q), lse=lse)


def _assert_follows_the_scores(
    out: torch.Tensor, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> None:
    """The error of ``out`` against FP32 SDPA stays below half the error of an attention that
    ignores Q and K (uniform weights) on rows that a few keys dominate."""
    assert torch.isfinite(out).all()
    ref = _sdpa(q, k, v)
    groups = q.shape[2] // k.shape[2]
    uniform_weights = v.float().repeat_interleave(groups, dim=2).mean(dim=1, keepdim=True)
    error = _relative_error(out, ref)
    uniform = _relative_error(uniform_weights.expand_as(ref), ref)
    assert error < max(0.5 * uniform, 0.02), (error, uniform)


def _grams_budget(attn: DeCoAttention, length: int, operand: str) -> int:
    """The visual row budget of the backend's sampling defaults for a sequence of this length."""
    config = attn.quant_attention_config
    rate = config.q_sample_rate if operand == "q" else config.k_sample_rate
    return min(
        length,
        deco_attention.sample_count(
            length,
            attn._rank,
            rate,
            min(deco_attention.constants.MIN_SAMPLE_ROWS, length),
            qk=config.qk_dtype,
        ),
    )


def _split_plan(kernel: str):
    """Return ``split_plan`` of a kernel package of the GPU's family, such as ``tcgen05.fp8pv``."""
    return importlib.import_module(f"{deco_attention.__name__}.{kernel}.launch").split_plan


def _multi_launch_call(device: torch.device, v_dtype: str = "fp8") -> tuple[int, int, int, int]:
    """Return (batch, rows, heads, valid rows) of a call sized from the SM count of the device.

    Its plan, asserted from ``split_plan`` of the kernels:

    * tcgen05: two waves of whole units in the main launch and a tail, a last partial wave. A
      GPU whose kernels have the split launch (``kv_split`` of their tuning) runs the tail
      there, in pieces of the key sequence; the others run it in the main launch. The valid
      rows end in the first tail unit, so the tail has units without a valid query and, where
      it is split, pieces without a valid key.
    * SM120: whole units and a split tail in the attention launch, and more (batch, head) pairs
      than a quarter of the SMs, so the V pass of the preparation is a launch of its own. The
      valid rows end in the first key half of the sequence.
    """
    sms = num_sms(device)
    if deco_attention.target.kernel_family() == "tcgen05":
        seq_len, num_heads = 256 * (sms // 4 + 1), 8
        plan = _split_plan("tcgen05.fp8pv")(seq_len, seq_len, num_heads, 1, sms)
        units, main_units, pieces = plan
        tail_units = units % sms
        assert units >= 2 * sms and tail_units > 0, (plan, sms)
        tuning = importlib.import_module(f"{deco_attention.__name__}.tcgen05.fp8pv.tuning")
        if tuning.tuning().kv_split:
            assert main_units == units - tail_units and pieces > 1, (plan, sms)
        else:
            assert main_units == units and pieces == 1, (plan, sms)
        return 1, seq_len, num_heads, seq_len - 256 * tail_units + 100
    seq_len, num_heads = 3072, sms // 4 + 1
    plan = _split_plan(f"sm120.{v_dtype}pv")(1, seq_len, seq_len, num_heads, sms)
    whole_units, split_units, _ = plan
    assert whole_units > 0 and split_units > 0 and 4 * num_heads > sms, (plan, sms)
    return 1, seq_len, num_heads, seq_len // 2 - 156


def _split_cross_call(device: torch.device, v_dtype: str = "fp8") -> tuple[int, int, int]:
    """Return (query rows, key rows, heads) of a cross-attention call with more keys than
    queries, sized from the SM count of the device.

    Its plan, asserted from ``split_plan`` of the kernels, follows the key sequence:

    * tcgen05: four units of two heads, a partial wave, over nine key tiles. A GPU whose kernels
      have the split launch runs each unit there as two pieces of the key sequence. The query
      sequence alone has three key tiles, too few to split.
    * SM120: fewer units than SMs over 25 key tiles, so the attention launch splits every unit,
      and more (batch, head) pairs than a quarter of the SMs, so the V pass of the preparation
      is a launch of its own over the key sequence. The query sequence alone has two key tiles.
    """
    sms = num_sms(device)
    if deco_attention.target.kernel_family() == "tcgen05":
        seq_len, seq_len_kv, num_heads = 333, 1025, 2
        plan = _split_plan("tcgen05.fp8pv")(seq_len, seq_len_kv, num_heads, 1, sms)
        tuning = importlib.import_module(f"{deco_attention.__name__}.tcgen05.fp8pv.tuning")
        assert plan == ((4, 0, 2) if tuning.tuning().kv_split else (4, 4, 1)), (plan, sms)
        return seq_len, seq_len_kv, num_heads
    seq_len, seq_len_kv, num_heads = 200, 3073, sms // 4 + 1
    plan = _split_plan(f"sm120.{v_dtype}pv")(1, seq_len, seq_len_kv, num_heads, sms)
    whole_units, split_units, _ = plan
    assert whole_units == 0 and split_units == 2 * num_heads and 4 * num_heads > sms, (plan, sms)
    return seq_len, seq_len_kv, num_heads


def test_deco_selection(deco_recipe) -> None:
    """CUTEDSL keeps its dense backend unless the quantization config is that of
    DeCo-Attention, which takes the padding of a call as a key padding mask with the padding of
    every sample behind its tokens."""
    plain = QuantAttentionConfig(qk_dtype="nvfp4")
    assert get_quant_algorithm(None) is None and get_quant_algorithm(plain) == "default"
    assert get_quant_algorithm(deco_recipe()) == "deco_attention"
    assert get_quant_algorithm(VCQuantAttentionConfig()) == "vc_attention"
    assert get_visual_gen_attention_backend("CUTEDSL") is CuTeDSLAttention
    assert (
        get_visual_gen_attention_backend("CUTEDSL", quant_algorithm="deco_attention")
        is DeCoAttention
    )
    # The algorithm selects a class on CUTEDSL only, as the config validator binds it, and
    # VC-Attention runs in the class of its backend.
    assert get_visual_gen_attention_backend(
        "VANILLA", quant_algorithm="deco_attention"
    ) is get_visual_gen_attention_backend("VANILLA")
    assert get_visual_gen_attention_backend(
        "TRTLLM", quant_algorithm="vc_attention"
    ) is get_visual_gen_attention_backend("TRTLLM")
    assert DeCoAttention.support_key_padding_mask()
    assert DeCoAttention.requires_trailing_padding()
    assert not DeCoAttention.support_valid_seq_len()

    # (supports_mask, supports_length, requires_trailing): a quantized FLASHINFER recipe rejects
    # a mask and a quantized TRTLLM recipe the valid prefix, which their classes alone do not say.
    # The configs skip the recipe validator, which binds a recipe to the GPU generation.
    def config(backend: str, quant_attention_config: BaseQuantAttentionConfig | None = None):
        return AttentionConfig.model_construct(
            backend=backend, quant_attention_config=quant_attention_config
        )

    quantized = QuantAttentionConfig(qk_dtype="nvfp4", v_dtype="fp8")
    assert get_padding_support(config("FLASHINFER")) == (True, False, False)
    assert get_padding_support(config("FLASHINFER", quantized)) == (False, False, False)
    assert get_padding_support(config("TRTLLM")) == (False, True, True)
    assert get_padding_support(config("TRTLLM", quantized)) == (False, False, False)
    assert get_padding_support(config("CUTEDSL", deco_recipe())) == (True, False, True)


@pytest.mark.cpu_only
def test_deco_cross_bf16_backend(deco_recipe) -> None:
    """Only a DeCo cross-attention layer needs VANILLA when it skips quantization."""
    from tensorrt_llm._torch.visual_gen.attention.backends.vanilla import VanillaAttention

    for recipe, cross, expected in (
        (deco_recipe(), True, VanillaAttention),
        (deco_recipe(), False, CuTeDSLAttention),
        (QuantAttentionConfig(qk_dtype="nvfp4"), True, CuTeDSLAttention),
        (None, True, CuTeDSLAttention),
    ):
        config = AttentionConfig.model_construct(backend="CUTEDSL", quant_attention_config=recipe)
        backend = create_attention(
            backend="CUTEDSL",
            layer_idx=0,
            num_heads=2,
            head_dim=HEAD_DIM,
            attention_config=config,
            is_cross_attention=cross,
            skip_quantization=True,
        )
        assert type(backend) is expected
        if isinstance(backend, CuTeDSLAttention):
            assert backend.quant_attention_config is None
        assert config.quant_attention_config is recipe


def test_deco_cross_attention_layers(
    require_deco_kernels, deco_recipe, kernel_inputs: list
) -> None:
    """Both projections use DeCo. Masked calls and ignored steps keep the exact key mask."""
    from types import SimpleNamespace

    from tensorrt_llm._torch.visual_gen.attention.attention import Attention, QKVMode
    from tensorrt_llm._torch.visual_gen.config import (
        DiffusionModelConfig,
        create_attention_metadata_state,
    )

    device = require_deco_kernels()
    num_heads, hidden_size = 2, 2 * HEAD_DIM
    config = DiffusionModelConfig(
        pretrained_config=SimpleNamespace(
            hidden_size=hidden_size, num_attention_heads=num_heads, attention_head_dim=HEAD_DIM
        ),
        attention=AttentionConfig(
            backend="CUTEDSL", quant_attention_config=deco_recipe(ignore_steps=[0])
        ),
        attention_metadata_state=create_attention_metadata_state(),
        skip_create_weights_in_init=True,
    )
    assert config.attention_metadata_state is not None

    q, k, v = _random_qkv(1, 256, num_heads, device, q_scale=4.0)
    key_mask = (torch.arange(256, device=device) % 3 != 0)[None]
    query_tags = (torch.arange(256, device=device) % 5 == 0).int()
    reference = _sdpa(q, k, v, attn_mask=key_mask[:, None, None, :]).flatten(2)
    for cross in (
        Attention(hidden_size, num_heads, qkv_mode=QKVMode.SEPARATE_QKV, config=config),
        Attention(hidden_size, num_heads, qkv_mode=QKVMode.FUSE_KV, config=config),
    ):
        assert type(cross.attn) is DeCoAttention
        kernel_inputs.clear()
        assert cross.attn.is_cross_attention
        inputs = q.flatten(2), k.flatten(2), v.flatten(2)
        # Cross-attention requires token_tags and kv_token_tags.
        with pytest.raises(ValueError, match="requires token_tags"):
            cross._attn_impl(*inputs)
        with pytest.raises(ValueError, match="requires kv_token_tags"):
            cross._attn_impl(*inputs, token_tags=query_tags)
        out = cross._attn_impl(*inputs, token_tags=query_tags, kv_token_tags=Modality.VISUAL)
        _assert_follows_the_scores(out.view_as(q), q, k, v)
        # Excluding a step bypasses DeCo. Both paths must preserve holes in the mask.
        for ignored in (False, True):
            config.attention_metadata_state["attention_quant_ignored"] = ignored
            out = cross._attn_impl(
                *inputs,
                key_padding_mask=key_mask,
                token_tags=Modality.VISUAL,
                kv_token_tags=Modality.VISUAL,
            )
            assert _relative_error(out, reference) < 2e-2
        config.attention_metadata_state["attention_quant_ignored"] = False
        assert len(kernel_inputs) == 1
    for self_attention in (
        Attention(hidden_size, num_heads, qkv_mode=QKVMode.FUSE_QKV, config=config),
        Attention(
            hidden_size,
            num_heads,
            qkv_mode=QKVMode.SEPARATE_QKV,
            separate_qkv_is_self_attention=True,
            config=config,
        ),
        Attention(
            hidden_size,
            num_heads,
            qkv_mode=QKVMode.FUSE_KV,
            separate_qkv_is_self_attention=True,
            config=config,
        ),
    ):
        assert type(self_attention.attn) is DeCoAttention
        assert not self_attention.attn.is_cross_attention


def test_deco_layer_construction(require_deco_kernels, deco_recipe, kernel_calls: list) -> None:
    """A layer needs a DeCo-Attention config with a kernel on this GPU (NVFP4 PV: SM120 only)
    and no more compensation channels than its kernels offer. A layer whose head dimension the
    kernels do not take is built and runs all its calls on VANILLA. A layer with grouped K/V
    heads runs on the kernels, which read the K/V head of each Q head in place."""
    device = require_deco_kernels()
    args = dict(num_heads=4, head_dim=HEAD_DIM, quant_attention_config=deco_recipe())
    with pytest.raises(ValueError, match="needs a DeCoQuantAttentionConfig"):
        DeCoAttention(**{**args, "quant_attention_config": QuantAttentionConfig(qk_dtype="nvfp4")})
    if "nvfp4" not in deco_backend.supported_v_dtypes():
        with pytest.raises(ValueError, match="no kernel for v_dtype='nvfp4'"):
            DeCoAttention(**{**args, "quant_attention_config": deco_recipe("nvfp4")})
    max_channels = deco_attention.max_comp_channels()
    default_rank = 64 if torch.cuda.get_device_capability(device) == (10, 7) else 32
    assert deco_attention.default_rank() == default_rank
    assert DeCoAttention(**args)._rank == (default_rank, default_rank)

    # Wide compensation (up to 128 channels) is offered on all tcgen05 GPUs; narrower GPUs reject it.
    wide_args = {**args, "quant_attention_config": deco_recipe(q_channels=64)}
    if max_channels == 64:
        with pytest.raises(ValueError, match="is not offered on"):
            DeCoAttention(**wide_args)
    else:
        assert DeCoAttention(**wide_args)._rank == (64, default_rank)
        assert DeCoAttention(
            **{**args, "quant_attention_config": deco_recipe(q_channels=64, k_channels=64)}
        )._rank == (64, 64)

    if "mxfp8" in deco_backend.supported_qk_dtypes():
        mxf8_default = 32 if torch.cuda.get_device_capability(device) == (10, 7) else 16
        assert deco_attention.default_rank("mxfp8") == mxf8_default
        assert deco_attention.max_comp_channels("mxfp8") == 64
        mxf8_recipe = DeCoQuantAttentionConfig(qk_dtype="mxfp8")
        assert DeCoAttention(**{**args, "quant_attention_config": mxf8_recipe})._rank == (
            mxf8_default,
            mxf8_default,
        )
        mxf8_wide = DeCoQuantAttentionConfig(qk_dtype="mxfp8", q_channels=32, k_channels=32)
        assert DeCoAttention(**{**args, "quant_attention_config": mxf8_wide})._rank == (32, 32)
    else:
        with pytest.raises(ValueError, match="no kernel for qk_dtype='mxfp8'"):
            DeCoAttention(
                **{**args, "quant_attention_config": DeCoQuantAttentionConfig(qk_dtype="mxfp8")}
            )

    for geometry in ({"head_dim": 64}, {"head_dim": 64, "num_kv_heads": 2}):
        attn = DeCoAttention(**{**args, **geometry})
        head_dim, num_kv_heads = attn.head_dim, attn.num_kv_heads

        gen = torch.Generator(device=device).manual_seed(0)
        q = torch.randn((1, 2048, 4, head_dim), generator=gen, device=device).bfloat16()
        k = torch.randn((1, 2048, num_kv_heads, head_dim), generator=gen, device=device).bfloat16()
        v = torch.randn((1, 2048, num_kv_heads, head_dim), generator=gen, device=device).bfloat16()
        out = attn.forward(q, k, v, token_tags=Modality.VISUAL)

        ref = _sdpa(q, k, v, enable_gqa=num_kv_heads != 4)
        assert out.shape == q.shape and _relative_error(out, ref) < 2e-2
        # Both unsupported geometries still implement self-attention padding, including
        # GQA where Q and K/V have different numbers of heads.
        q, k, v = q[:, :128], k[:, :128], v[:, :128]
        valid = 73
        mask = torch.arange(q.shape[1], device=device)[None] < valid
        for tensor in (q, k, v):
            tensor[:, valid:] = float("nan")
        out = attn.forward(q, k, v, key_padding_mask=mask, token_tags=Modality.VISUAL)
        ref = _sdpa(q[:, :valid], k[:, :valid], v[:, :valid], enable_gqa=num_kv_heads != 4)
        assert not out[:, valid:].any()
        assert _relative_error(out[:, :valid], ref) < 2e-2
        with pytest.raises(ValueError, match="key_padding_mask"):
            attn.forward(q, k, v, key_padding_mask=mask[:, :-1], token_tags=Modality.VISUAL)
        assert not kernel_calls

    # Grouped K/V heads run on the kernels, which read each K/V head in place for its Q heads.
    # The output equals that of a layer without grouped heads on the repeated heads, with and
    # without padding and with the Grams of tagged tokens.
    grouped = DeCoAttention(**{**args, "num_kv_heads": 2})
    q, k, v = _random_qkv(1, 2048, 4, device)
    k, v = k[:, :, ::2].contiguous(), v[:, :, ::2].contiguous()
    repeated = [x.repeat_interleave(2, dim=2) for x in (k, v)]
    mask = torch.arange(2048, device=device)[None] < 1000
    tags = (torch.arange(2048, device=device) < 300).int()
    for kwargs in (
        {"token_tags": Modality.VISUAL},
        {"key_padding_mask": mask, "token_tags": Modality.VISUAL},
        {"token_tags": tags},
    ):
        out = grouped.forward(q, k, v, **kwargs)
        repeated_out = DeCoAttention(**args).forward(q, *repeated, **kwargs)
        assert torch.equal(out, repeated_out)
    # The same holds for keys and values of another length, as the generation attention of
    # Cosmos3 passes them: the keys of its text before those of the generated tokens.
    out = grouped.forward(q, k[:, :777], v[:, :777], token_tags=Modality.VISUAL)
    shorter = [x[:, :777] for x in repeated]
    repeated_out = DeCoAttention(**args).forward(q, *shorter, token_tags=Modality.VISUAL)
    assert torch.equal(out, repeated_out)
    assert kernel_calls == [tuple(q.shape)] * 8


def test_deco_default_recipe_reaches_the_kernels(require_deco_kernels, kernel_inputs: list) -> None:
    """The algorithm-only recipe uses FP8 PV and a shared basis, and reaches the kernels with the
    modality-weighted Grams of its sampling defaults."""
    device = require_deco_kernels()
    config = AttentionConfig.model_validate(
        {"backend": "CUTEDSL", "quant_attention_config": {"algorithm": "deco_attention"}}
    )
    recipe = config.quant_attention_config
    assert isinstance(recipe, DeCoQuantAttentionConfig)
    attn = create_attention(
        backend="CUTEDSL", layer_idx=0, num_heads=2, head_dim=HEAD_DIM, attention_config=config
    )
    assert isinstance(attn, DeCoAttention)
    seq_len = MIN_SEQ_LEN
    q, k, v = _random_qkv(1, seq_len, 2, device, q_scale=4.0)
    tags = torch.zeros(seq_len, dtype=torch.int32, device=device)
    tags[-1100:-500] = 1
    tags[-500:] = 2
    valid = seq_len - 64
    mask = torch.arange(seq_len, device=device)[None] < valid
    with pytest.raises(ValueError, match="token_tags must hold"):
        attn.forward(q, k, v, token_tags=tags[:-1])
    actual = attn.forward(q, k, v, token_tags=tags, key_padding_mask=mask)
    rows, lengths, grams = kernel_inputs[-1]
    assert rows is None and lengths.tolist() == [valid]
    expected_grams, expected_k_mean = deco_attention.modality_grams_and_k_mean(
        q,
        k,
        tags,
        mask,
        q_rows=deco_attention.constants.MIN_SAMPLE_ROWS,
        k_rows=deco_attention.constants.MIN_SAMPLE_ROWS,
        visual_weight=deco_attention.constants.VISUAL_WEIGHT,
    )
    torch.testing.assert_close(grams, expected_grams, rtol=0, atol=0)
    expected = _kernels(
        q,
        k,
        v,
        recipe.v_dtype,
        grams=expected_grams,
        bases="shared",
        qk_smoothing=True,
        k_mean=expected_k_mean,
        valid_seq_lens=lengths,
        key_tags=tags,
    )
    assert torch.equal(actual, expected)
    assert not expected[:, valid:].any()
    # CPU integer modality tags produce identical output through the wrapper (shared and separate).
    assert torch.equal(attn.forward(q, k, v, token_tags=tags.cpu(), key_padding_mask=mask), actual)
    assert torch.equal(
        attn.forward(q, k, v, token_tags=Modality.VISUAL, kv_token_tags=tags.cpu()),
        attn.forward(q, k, v, token_tags=Modality.VISUAL, kv_token_tags=tags),
    )


def test_deco_unmasked_draw_matches_a_full_prefix(
    require_deco_kernels, kernel_inputs: list
) -> None:
    """An all-valid mask preserves the default draw, including next to a shorter sample.
    Replaying with a new prefix changes only that sample."""
    device = require_deco_kernels()
    seq_len = MIN_SEQ_LEN
    q, k, v = _random_qkv(2, seq_len, 1, device, q_scale=4.0)
    attn = _backend(1, DeCoQuantAttentionConfig())
    attn.forward(q, k, v, token_tags=Modality.VISUAL)
    rows = kernel_inputs[-1][0]
    assert rows.shape == (1024,)
    order = torch.randperm(seq_len, device=device, generator=torch.Generator(device).manual_seed(0))
    assert torch.equal(rows, order[:1024].int())

    mask = torch.ones(2, seq_len, dtype=torch.bool, device=device)
    full = attn.forward(q, k, v, key_padding_mask=mask, token_tags=Modality.VISUAL)
    assert torch.equal(kernel_inputs[-1][0], rows.expand(2, -1))
    _assert_follows_the_scores(full, q, k, v)
    # The capture must succeed after sixteen other sequence lengths were warmed.
    for other_len in range(seq_len + 1, seq_len + 17):
        deco_attention.inputs._permutation_ranks(other_len, device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = attn.forward(q, k, v, key_padding_mask=mask, token_tags=Modality.VISUAL)

    mask[1, 700:] = False
    shorter = attn.forward(q, k, v, key_padding_mask=mask, token_tags=Modality.VISUAL)
    shorter_rows = kernel_inputs[-1][0]
    expected_short = order[order < 700].repeat(2)[:1024]
    assert torch.equal(shorter_rows[0], rows) and torch.equal(shorter_rows[1], expected_short.int())
    assert torch.equal(shorter[0], full[0]) and not shorter[1, 700:].any()

    graph.replay()
    assert torch.equal(captured, shorter)


def test_deco_temporary_inputs_require_pytorch_graph(require_deco_kernels) -> None:
    """CUDA runtime capture can borrow a static draw. Operations needing temporary buffers
    must fail before recording any work on storage whose lifetime the raw graph cannot track."""
    from cuda.bindings import runtime

    from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.attention.deco_attention import (
        deco_attention as v2_deco_attention,
    )
    from tensorrt_llm._utils import CUASSERT

    device = require_deco_kernels()
    seq_len = 512
    mask = torch.ones(1, seq_len, dtype=torch.bool, device=device)
    tags = torch.zeros(seq_len, dtype=torch.int32, device=device)
    q = torch.ones((1, seq_len, 1, HEAD_DIM), dtype=torch.bfloat16, device=device)
    empty = q[:, :0]
    empty_tags = tags[:0]
    float_q, integer_mask = q.float(), mask.int()
    recipe = DeCoQuantAttentionConfig(q_channels=0, k_channels=0)
    rank_zero = _backend(1, recipe)

    def grams(x: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return deco_attention.modality_grams(
            x, x, labels, None, q_rows=8, k_rows=8, visual_weight=0.7
        )

    calls = (
        lambda: deco_attention.sample_rows(seq_len, device, tokens=mask),
        lambda: deco_attention.sample_rows(0, device),
        lambda: grams(q, tags),
        lambda: grams(empty, empty_tags),
        lambda: rank_zero.forward(
            q, q, q, key_padding_mask=integer_mask, token_tags=Modality.VISUAL
        ),
        lambda: rank_zero.forward(
            float_q, float_q, float_q, key_padding_mask=integer_mask, token_tags=Modality.VISUAL
        ),
        lambda: v2_deco_attention(
            q, q, q, recipe=recipe, key_padding_mask=mask, token_tags=Modality.VISUAL
        ),
    )
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        static = deco_attention.sample_rows(seq_len, device)
        for call in calls:
            call()
        stream.synchronize()
        mode = runtime.cudaStreamCaptureMode.cudaStreamCaptureModeThreadLocal
        CUASSERT(runtime.cudaStreamBeginCapture(stream.cuda_stream, mode))
        try:
            assert deco_attention.sample_rows(seq_len, device) is static
            for call in calls:
                with pytest.raises(RuntimeError, match="torch.cuda.CUDAGraph"):
                    call()
        finally:
            (graph,) = CUASSERT(runtime.cudaStreamEndCapture(stream.cuda_stream))
            _, node_count = CUASSERT(runtime.cudaGraphGetNodes(graph))
            CUASSERT(runtime.cudaGraphDestroy(graph))
    assert node_count == 0


@pytest.mark.parametrize("tagged", [False, True], ids=["untagged", "tagged"])
def test_deco_mask_holes_follow_the_valid_prefix(
    require_deco_kernels, kernel_inputs: list, tagged: bool
) -> None:
    """The attention reads padding as a length. A hole and a true bit in a NaN-filled tail
    must preserve the basis inputs and output of the contiguous prefix of that length."""
    device = require_deco_kernels()
    batch_size, seq_len, heads = 2, 1536, 2
    q, k, v = _random_qkv(batch_size, seq_len, heads, device)
    attn = _backend(heads, DeCoQuantAttentionConfig())
    lengths = torch.tensor([1200, 350], device=device)
    prefix = torch.arange(seq_len, device=device) < lengths[:, None]
    holes = prefix.clone()
    holes[:, 8:24] = False
    holes[:, -16:] = True
    tags = torch.zeros(seq_len, dtype=torch.int32, device=device)
    tags[:64] = 1
    tags[-16:] = 2
    if tagged:
        # The standalone Gram reads the actual mask bits, including the disjoint audio rows.
        raw_grams = deco_attention.modality_grams(
            q, k, tags, holes, q_rows=seq_len, k_rows=seq_len, visual_weight=0.7
        )
        reference = _all_rows_modality_grams(q, k, tags, holes, visual_weight=0.7)
        torch.testing.assert_close(raw_grams.double(), reference, rtol=2e-5, atol=2e-6)
    for x in (q, k, v):
        x.masked_fill_(~prefix[:, :, None, None], float("nan"))
    kwargs = {"token_tags": tags if tagged else Modality.VISUAL}
    expected = attn.forward(q, k, v, key_padding_mask=prefix, **kwargs)
    expected_rows, _, expected_grams = kernel_inputs[-1]
    actual = attn.forward(q, k, v, key_padding_mask=holes, **kwargs)
    rows, counts, grams = kernel_inputs[-1]
    assert counts.tolist() == lengths.tolist()
    if tagged:
        assert rows is None and torch.equal(grams, expected_grams)
    else:
        assert grams is None and torch.equal(rows, expected_rows)
    assert torch.isfinite(actual).all() and not actual[~prefix].any()
    assert torch.equal(actual, expected)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = attn.forward(q, k, v, key_padding_mask=prefix, **kwargs)
    prefix.copy_(holes)
    graph.replay()
    assert torch.equal(captured, expected)


def test_deco_zero_rank_skips_sampling(
    require_deco_kernels, kernel_inputs: list, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With both compensation terms disabled, tags need no sample and padding still applies."""
    device = require_deco_kernels()
    q, k, v = _random_qkv(1, 512, 2, device)
    attn = _backend(2, DeCoQuantAttentionConfig(q_channels=0, k_channels=0))
    tags = torch.arange(512, device=device) % 3
    mask = torch.arange(512, device=device)[None] < 400

    def unexpected_draw(*args, **kwargs) -> None:
        pytest.fail("a zero-rank attention must not draw basis rows")

    monkeypatch.setattr(deco_attention.inputs, "sample_rows", unexpected_draw)
    monkeypatch.setattr(deco_attention.api, "sample_rows", unexpected_draw)
    monkeypatch.setattr(deco_attention.inputs, "modality_grams", unexpected_draw)
    monkeypatch.setattr(deco_attention.inputs, "modality_grams_and_k_mean", unexpected_draw)
    eager = attn.forward(q, k, v, token_tags=tags, key_padding_mask=mask)
    rows, lengths, grams = kernel_inputs[-1]
    assert rows is None and grams is None and lengths.tolist() == [400]
    assert torch.isfinite(eager).all() and not eager[:, 400:].any()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = attn.forward(q, k, v, token_tags=tags, key_padding_mask=mask)
    mask[:, 325:] = False
    graph.replay()
    assert torch.equal(captured, attn.forward(q, k, v, token_tags=tags, key_padding_mask=mask))

    eager_off = deco_attention.run_attention(
        q, k, v, rank=(0, 0), qk_smoothing=False, key_padding_mask=mask, token_tags=tags
    )
    assert torch.isfinite(eager_off).all() and not eager_off[:, 325:].any()
    graph_off = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph_off):
        cap_off = deco_attention.run_attention(
            q, k, v, rank=(0, 0), qk_smoothing=False, key_padding_mask=mask, token_tags=tags
        )
    mask[:, 280:] = False
    graph_off.replay()
    assert torch.equal(
        cap_off,
        deco_attention.run_attention(
            q, k, v, rank=(0, 0), qk_smoothing=False, key_padding_mask=mask, token_tags=tags
        ),
    )

    ws = torch.empty(
        deco_attention.workspace_size(1, 512, 2, device, "fp8", (0, 0), qk_smoothing=True),
        dtype=torch.uint8,
        device=device,
    )
    bad_rows = torch.arange(64, dtype=torch.int32, device=device)
    bad_grams = torch.zeros((2, 1, 2, 128, 128), dtype=torch.float32, device=device)
    bad_km = torch.zeros((1, 2, 128), dtype=torch.float32, device=device)
    with pytest.raises(ValueError, match="no compensation channels and takes no rows"):
        deco_attention.prepare(q, k, v, ws, "fp8", (0, 0), rows=bad_rows, qk_smoothing=True)
    with pytest.raises(ValueError, match="grams requires compensation channels"):
        deco_attention.prepare(
            q, k, v, ws, "fp8", (0, 0), grams=bad_grams, qk_smoothing=True, k_mean=bad_km
        )


@pytest.mark.parametrize("shared_tags", [False, True], ids=["cloned-tags", "shared-tags"])
def test_deco_gram_priority_is_ready_across_streams(
    require_deco_kernels, shared_tags: bool
) -> None:
    """A second stream can use the priority table or cached row order while still in flight."""
    device = require_deco_kernels()
    seq_len = 4096
    tags = torch.arange(seq_len, dtype=torch.int32, device=device) % 3
    q, k, _ = _random_qkv(1, seq_len, 1, device)

    # Shared tags exercise the row-order cache hit's wait_event; cloned tags re-read the table.
    consumer_tags = tags if shared_tags else tags.clone()

    def grams(tags: torch.Tensor) -> torch.Tensor:
        return deco_attention.modality_grams(
            q, k, tags, None, q_rows=64, k_rows=64, visual_weight=0.7
        )

    torch.cuda.synchronize(device)
    producer, consumer = (torch.cuda.Stream(device=device) for _ in range(2))
    # Warm the Gram kernel and the allocations of both streams before delaying the cold table.
    with torch.cuda.stream(producer):
        expected = grams(tags)
    with torch.cuda.stream(consumer):
        grams(consumer_tags)
    torch.cuda.synchronize(device)
    deco_attention.inputs._priorities.cache_clear()
    deco_attention.inputs._row_orders.clear()

    with torch.cuda.stream(producer):
        # The delay keeps the producer's table/order in flight when the consumer asks for it.
        torch.cuda._sleep(400_000_000)
        before_table = producer.record_event()
        first = grams(tags)
    with torch.cuda.stream(consumer):
        other = grams(consumer_tags)
    consumer.synchronize()
    table_started = before_table.query()
    producer.synchronize()
    assert table_started
    assert torch.equal(first, expected) and torch.equal(other, expected)

    if shared_tags:
        # In-place mutation advances the version counter and invalidates the cached row order.
        mutated = tags.clone()
        grams(mutated)
        mutated[:512] = 1
        assert torch.equal(grams(mutated), grams(mutated.clone()))


@pytest.mark.parametrize("v_dtype", V_DTYPES)
@pytest.mark.parametrize(
    "batch_size, seq_len, num_heads, seq_len_kv",
    [
        (1, 1024, 4, None),
        (2, 333, 3, None),
        (1, 1, 1, None),
        (1, 333, 64, 2048),
        (1, 2048, 64, 333),
    ],
    ids=["tiles", "partial_tile", "one_token", "longer_keys", "shorter_keys"],
)
def test_deco_forward_matches_sdpa(
    require_deco_kernels,
    deco_recipe,
    kernel_calls: list,
    v_dtype: str,
    batch_size: int,
    seq_len: int,
    num_heads: int,
    seq_len_kv: int | None,
) -> None:
    """The output follows the scores: its error against FP32 SDPA stays below half the error of
    an attention that ignores Q and K (uniform weights) on rows that a few keys dominate. The
    last two cases have keys and values of another length; with 8 K/V heads for their 64 Q heads,
    more Q and K tiles than SMs, each QK format of the GPU returns the bits of the call on the
    repeated heads."""
    device = require_deco_kernels(v_dtype)
    if min(seq_len, seq_len_kv or seq_len) < deco_attention.min_seq_len(v_dtype):
        pytest.skip(f"The {v_dtype} PV kernel of this GPU takes at least one key tile.")
    q, k, v = _random_qkv(
        batch_size, seq_len, num_heads, device, q_scale=4.0, seq_len_kv=seq_len_kv
    )
    attn = _backend(num_heads, deco_recipe(v_dtype))

    out = attn.forward(q, k, v, token_tags=Modality.VISUAL)

    assert kernel_calls == [tuple(q.shape)]
    assert out.shape == q.shape and out.dtype == torch.bfloat16
    _assert_follows_the_scores(out, q, k, v)
    # A repeated call returns the same bits.
    assert torch.equal(attn.forward(q, k, v, token_tags=Modality.VISUAL), out)
    if seq_len_kv is not None:
        k, v = (x[:, :, ::8].contiguous() for x in (k, v))
        repeated = {name: x.repeat_interleave(8, dim=2) for name, x in (("k", k), ("v", v))}
        for qk in deco_backend.supported_qk_dtypes():
            out = _kernels(q, k, v, v_dtype, qk=qk)
            _assert_follows_the_scores(out, q, k, v)
            assert torch.equal(out, _kernels(q, v_dtype=v_dtype, qk=qk, **repeated))


@pytest.mark.parametrize("v_dtype", V_DTYPES)
@pytest.mark.parametrize(
    "with_lengths, longer_keys",
    [(False, False), (True, False), (False, True), (True, True)],
    ids=["full", "lengths", "longer_keys", "longer_keys_lengths"],
)
def test_deco_whole_units_and_split_tail_follow_the_scores(
    require_deco_kernels, v_dtype: str, with_lengths: bool, longer_keys: bool
) -> None:
    """A call whose plan has whole units and a tail, split where the kernels of the GPU split it
    (``_multi_launch_call``), follows the scores, with and without valid lengths, and a second
    call returns the same bits. So does a cross-attention call whose units are split along a
    key sequence longer than its queries (``_split_cross_call``). It takes ``valid_kv_lens``,
    the valid keys of each sample, and every query row is valid. With lengths the keys after them
    have no influence. With grouped K/V heads each of these calls returns the bits of the call on the
    repeated heads."""
    device = require_deco_kernels(v_dtype)
    seq_len_kv = None
    if longer_keys:
        seq_len, seq_len_kv, num_heads = _split_cross_call(device, v_dtype)
        # With lengths: two samples, one with all its keys valid, one with its first key tiles only.
        batch_size, lengths = (2, [seq_len_kv, 300]) if with_lengths else (1, [None])
    else:
        batch_size, seq_len, num_heads, valid_seq_len = _multi_launch_call(device, v_dtype)
        lengths = [valid_seq_len if with_lengths else None]
    q, k, v = _random_qkv(
        batch_size, seq_len, num_heads, device, q_scale=4.0, seq_len_kv=seq_len_kv
    )
    lens = torch.tensor(lengths, dtype=torch.int32, device=device) if with_lengths else None
    lens_kw = {"valid_kv_lens" if longer_keys else "valid_seq_lens": lens}

    out = _kernels(q, k, v, v_dtype, **lens_kw)

    for sample, n in enumerate(lengths):
        one = slice(sample, sample + 1)
        # In self-attention the rows from the length on are zeros. With keys of another length
        # every row is valid.
        rows = slice(None if longer_keys else n)
        if rows.stop is not None:
            assert not out[one, rows.stop :].any()
        _assert_follows_the_scores(out[one, rows], q[one, rows], k[one, :n], v[one, :n])
    assert torch.equal(_kernels(q, k, v, v_dtype, **lens_kw), out)
    if with_lengths:
        padded_k, padded_v = k.clone(), v.clone()
        for sample, n in enumerate(lengths):
            padded_k[sample, n:] = float("nan")
            padded_v[sample, n:] = float("nan")
        assert torch.equal(_kernels(q, padded_k, padded_v, v_dtype, **lens_kw), out)

    # Grouped K/V heads: K and V hold one head per group of Q heads, which the preparation reads
    # in place for every Q head of the group. Groups of the smallest size that divides the heads,
    # and one group of all heads.
    smallest = min(n for n in range(2, num_heads + 1) if num_heads % n == 0)
    for groups in sorted({smallest, num_heads}):
        k_grouped, v_grouped = (x[:, :, ::groups].contiguous() for x in (k, v))
        k_repeated, v_repeated = (
            x.repeat_interleave(groups, dim=2) for x in (k_grouped, v_grouped)
        )
        out = _kernels(q, k_grouped, v_grouped, v_dtype, **lens_kw)
        repeated_out = _kernels(q, k_repeated, v_repeated, v_dtype, **lens_kw)
        assert torch.equal(out, repeated_out)


@pytest.mark.parametrize("v_dtype", V_DTYPES)
def test_deco_query_lengths_bound_the_rows(require_deco_kernels, v_dtype: str) -> None:
    """``valid_q_lens`` give the valid queries of each sample, alone or with ``valid_kv_lens``,
    for keys longer than, as long as and shorter than the queries. The output rows from the query
    length on are zeros, the valid rows follow the scores on the valid keys, and the queries and
    keys after the lengths have no influence. A sample without valid queries or keys returns
    zeros. The split cross-attention call does the same. The LSE of the rows without a valid
    query or key is -inf, that of the other rows is finite."""
    device = require_deco_kernels(v_dtype)
    cases = [(2, 1024, 4, seq_len_kv) for seq_len_kv in (1536, 1024, 640)]
    split_q, split_kv, split_heads = _split_cross_call(device, v_dtype)
    cases.append((2, split_q, split_heads, split_kv))
    for batch_size, seq_len, num_heads, seq_len_kv in cases:
        q, k, v = _random_qkv(
            batch_size, seq_len, num_heads, device, q_scale=4.0, seq_len_kv=seq_len_kv
        )
        for q_lens, kv_lens in (
            ([seq_len - 77, 130], None),
            ([seq_len - 77, 130], [seq_len_kv, 300]),
            ([0, 130], [seq_len_kv, 300]),
            ([seq_len, 130], [0, 300]),
        ):
            lens = {"valid_q_lens": torch.tensor(q_lens, dtype=torch.int32, device=device)}
            if kv_lens is not None:
                lens["valid_kv_lens"] = torch.tensor(kv_lens, dtype=torch.int32, device=device)
            keys = kv_lens or [seq_len_kv] * batch_size
            padded_q, padded_k, padded_v = q.clone(), k.clone(), v.clone()
            for sample, (n_q, n_kv) in enumerate(zip(q_lens, keys)):
                padded_q[sample, n_q:] = float("nan")
                padded_k[sample, n_kv:] = float("nan")
                padded_v[sample, n_kv:] = float("nan")
            for qk in deco_backend.supported_qk_dtypes():
                for kwargs in ({}, {"qk_smoothing": True}):
                    lse = torch.full(q.shape[:3], float("nan"), dtype=torch.float32, device=device)
                    out = _kernels(q, k, v, v_dtype, lse=lse, qk=qk, **lens, **kwargs)
                    for sample, (n_q, n_kv) in enumerate(zip(q_lens, keys)):
                        one = slice(sample, sample + 1)
                        assert not out[one, n_q:].any()
                        assert (lse[one, n_q:] == -math.inf).all()
                        if n_q and n_kv:
                            _assert_follows_the_scores(
                                out[one, :n_q], q[one, :n_q], k[one, :n_kv], v[one, :n_kv]
                            )
                            assert lse[one, :n_q].isfinite().all()
                        else:
                            assert not out[one].any()
                            assert (lse[one] == -math.inf).all()
                    padded = _kernels(
                        padded_q, padded_k, padded_v, v_dtype, qk=qk, **lens, **kwargs
                    )
                    assert torch.equal(padded, out)


def _scores_lse(q: torch.Tensor, k: torch.Tensor, valid_keys: list) -> torch.Tensor:
    """FP32 natural-log LSE [B, H, SQ] of q k^T / sqrt(D) over the first valid_keys[b] keys of
    each sample, one head at a time."""
    groups = q.shape[2] // k.shape[2]
    lse = torch.empty(q.shape[0], q.shape[2], q.shape[1], device=q.device)
    for b, n in enumerate(valid_keys):
        for h in range(q.shape[2]):
            scores = q[b, :, h].float() @ k[b, :n, h // groups].float().T / HEAD_DIM**0.5
            lse[b, h] = scores.logsumexp(dim=-1)
    return lse


@pytest.mark.parametrize("v_dtype", V_DTYPES)
def test_deco_lse_follows_the_scores(require_deco_kernels, v_dtype: str) -> None:
    """The log2 LSE that ``attention`` writes into ``lse`` [B, SQ, H] matches the FP32 LSE of the
    scores, on the plans of ``_multi_launch_call`` (whole units and a split tail) with and
    without valid lengths, on the split cross-attention call of ``_split_cross_call`` with valid
    key lengths, and with grouped K/V heads. The rows from a valid length on get -inf. With
    ``qk_smoothing`` the LSE is that of the centered K, q k_mean^T / sqrt(D) below. The output
    keeps the bits of a call without ``lse``. A zero Q gives zero scores, so the LSE is log(keys)
    less the landing bias of the kernel, without QK error. Merging two key blocks through
    ``forward_with_lse`` (without smoothing, with per-sample K offsets, and with modality tags)
    matches single-call DeCo error, and padded query rows keep -inf even with NaN Q padding."""
    device = require_deco_kernels(v_dtype)
    batch_size, seq_len, num_heads, valid_seq_len = _multi_launch_call(device, v_dtype)
    split_q, split_kv, split_heads = _split_cross_call(device, v_dtype)
    split_heads_even = max(2, split_heads - split_heads % 2)
    cases = [
        (batch_size, seq_len, num_heads, num_heads, None, None, {}),
        (batch_size, seq_len, num_heads, num_heads, None, [valid_seq_len], {}),
        (2, split_q, split_heads, split_heads, split_kv, [split_kv, 300], {"qk_smoothing": True}),
        (
            2,
            split_q,
            split_heads_even,
            split_heads_even // 2,
            split_kv,
            None,
            {"qk_smoothing": True},
        ),
    ]
    for batch_size, seq_len, num_heads, num_kv_heads, seq_len_kv, lengths, kwargs in cases:
        q, k, v = _random_qkv(batch_size, seq_len, num_heads, device, seq_len_kv=seq_len_kv)
        if num_kv_heads != num_heads:
            k = k[:, :, :num_kv_heads].contiguous()
            v = v[:, :, :num_kv_heads].contiguous()
        seq_len_kv = k.shape[1]
        lens = None if lengths is None else torch.tensor(lengths, dtype=torch.int32, device=device)
        lens_kw = {"valid_kv_lens" if seq_len_kv != seq_len else "valid_seq_lens": lens}
        num_bytes = deco_attention.workspace_size(
            batch_size,
            seq_len,
            num_heads,
            device,
            v_dtype,
            seq_len_kv=seq_len_kv,
            qk_smoothing=bool(kwargs),
        )
        workspace = torch.empty(num_bytes, dtype=torch.uint8, device=device)
        operands = deco_attention.prepare(q, k, v, workspace, v_dtype, **lens_kw, **kwargs)
        out = deco_attention.attention(operands, torch.empty_like(q))
        lse = torch.empty(q.shape[:3], dtype=torch.float32, device=device)
        assert torch.equal(deco_attention.attention(operands, torch.empty_like(q), lse=lse), out)

        lse = lse.transpose(1, 2) * math.log(2.0)
        if kwargs:
            lse = lse + torch.einsum("bshd,bhd->bhs", q.float(), operands.k_mean) / HEAD_DIM**0.5
        keys = lengths or [seq_len_kv] * batch_size
        ref = _scores_lse(q, k, keys)

        zero = deco_attention.prepare(
            torch.zeros_like(q), k, v, workspace, v_dtype, **lens_kw, **kwargs
        )
        lse_zero = torch.empty(q.shape[:3], dtype=torch.float32, device=device)
        deco_attention.attention(zero, torch.empty_like(q), lse=lse_zero)
        lse_zero = lse_zero.transpose(1, 2) * math.log(2.0)
        for b, n in enumerate(keys):
            # In self-attention the rows from the length on are padding.
            rows = n if seq_len_kv == seq_len else seq_len
            assert (lse[b, :, rows:] == -math.inf).all()
            error = lse[b, :, :rows] - ref[b, :, :rows]
            assert error.square().mean().sqrt() < LSE_RMS_TOLERANCE, error.square().mean().sqrt()
            assert error.mean().abs() < LSE_BIAS_TOLERANCE, error.mean()
            assert error.abs().max() < LSE_MAX_TOLERANCE, error.abs().max()
            expected = math.log(n) - LSE_LANDING_BIAS_LOG2[v_dtype] * math.log(2.0)
            zero_error = (lse_zero[b, :, :rows] - expected).abs().max()
            assert zero_error < LSE_ZERO_SCORE_TOLERANCE, zero_error

    # Backend forward_with_lse: merge two key blocks as Ring and Attention2D do.
    batch_size, seq_len, num_heads = 2, 1024, 4
    q, k_base, v = _random_qkv(batch_size, seq_len, num_heads, device)
    k_shifted = k_base.clone()
    gen = torch.Generator(device=device).manual_seed(1)
    for half in (slice(None, seq_len // 2), slice(seq_len // 2, None)):
        offset = torch.randn((batch_size, 1, num_heads, HEAD_DIM), generator=gen, device=device)
        k_shifted[:, half] += (2.0 * offset).bfloat16()
    k_tagged = k_shifted.clone()
    for half in (slice(None, seq_len // 2), slice(seq_len // 2, None)):
        # Distinct offset on the 32 tagged keys so modality_k_mean diverges from m_safe.
        tag_offset = torch.randn((batch_size, 1, num_heads, HEAD_DIM), generator=gen, device=device)
        k_tagged[:, half][:, :32] += tag_offset.bfloat16()
    q_tags = (torch.arange(seq_len, device=device) < 64).int()
    kv_tags = (torch.arange(seq_len // 2, device=device) < 32).int()

    attn = _backend(num_heads, _kernel_recipe(v_dtype))
    for qk_smoothing, tagged in ((False, False), (True, False), (True, True)):
        k = k_tagged if tagged else (k_shifted if qk_smoothing else k_base)
        call_kw = (
            {"token_tags": q_tags, "kv_token_tags": kv_tags}
            if tagged
            else {"token_tags": Modality.VISUAL}
        )
        parts = []
        for half in (slice(None, seq_len // 2), slice(seq_len // 2, None)):
            kh, vh = k[:, half], v[:, half]
            if qk_smoothing:
                out, lse = attn.forward_with_lse(q, kh, vh, **call_kw)
                assert torch.equal(out, attn.forward(q, kh, vh, **call_kw))
            else:
                out, lse = deco_attention.run_attention(
                    q, kh, vh, pv=v_dtype, qk_smoothing=False, shared_sequence=False, with_lse=True
                )
            assert lse.shape == (batch_size, num_heads, seq_len) and lse.dtype == torch.float32
            ref_lse = _scores_lse(q, kh, [seq_len // 2] * batch_size)
            error = lse - ref_lse
            assert error.square().mean().sqrt() < LSE_RMS_TOLERANCE, (qk_smoothing, tagged)
            assert error.mean().abs() < LSE_BIAS_TOLERANCE, (qk_smoothing, tagged)
            max_tol = LSE_TAGGED_MAX_TOLERANCE if tagged else LSE_MAX_TOLERANCE
            assert error.abs().max() < max_tol, (qk_smoothing, tagged)
            parts.append((out.float(), lse.transpose(1, 2)[..., None]))
        (out_a, lse_a), (out_b, lse_b) = parts
        merged = out_a + torch.sigmoid(lse_b - lse_a) * (out_b - out_a)

        ref = _sdpa(q, k, v)
        whole_out = (
            attn.forward(q, k, v, token_tags=Modality.VISUAL)
            if qk_smoothing
            else deco_attention.run_attention(q, k, v, pv=v_dtype, qk_smoothing=False)
        )
        whole = _relative_error(whole_out, ref)
        assert _relative_error(merged, ref) < 1.5 * whole, (
            qk_smoothing,
            tagged,
            _relative_error(merged, ref),
            whole,
        )

    # The padded rows of packed self-attention keep -inf after the K-mean term, also with NaN in
    # their Q, and the padding does not change the other rows.
    attn_smooth = attn
    mask = (torch.arange(seq_len, device=device) < 700)[None].expand(batch_size, -1)
    _, lse = attn_smooth.forward_with_lse(
        q, k_tagged, v, key_padding_mask=mask, token_tags=Modality.VISUAL
    )
    padded_q = q.masked_fill(~mask[:, :, None, None], float("nan"))
    _, padded_lse = attn_smooth.forward_with_lse(
        padded_q, k_tagged, v, key_padding_mask=mask, token_tags=Modality.VISUAL
    )
    assert (padded_lse[:, :, 700:] == -math.inf).all()
    assert torch.equal(padded_lse[:, :, :700], lse[:, :, :700])
    assert lse[:, :, :700].isfinite().all()

    # forward_with_lse enforces the same modality tag contract as forward, including key-only
    # masking when equal-length non-cross calls pass scalar kv_token_tags.
    with pytest.raises(ValueError, match="requires token_tags"):
        attn_smooth.forward_with_lse(q, k_tagged, v)
    with pytest.raises(ValueError, match="Modality.NONE"):
        attn_smooth.forward_with_lse(q, k_tagged, v, token_tags=Modality.NONE)
    with pytest.raises(ValueError, match="different lengths need kv_token_tags"):
        attn_smooth.forward_with_lse(
            q, k_tagged[:, : seq_len // 2], v[:, : seq_len // 2], token_tags=q_tags
        )
    cross_lse = DeCoAttention(
        num_heads=num_heads, quant_attention_config=_kernel_recipe(v_dtype), is_cross_attention=True
    )
    with pytest.raises(ValueError, match="requires kv_token_tags"):
        cross_lse.forward_with_lse(q, k_tagged, v, token_tags=Modality.VISUAL)
    _, key_only_lse = attn_smooth.forward_with_lse(
        q,
        k_tagged,
        v,
        key_padding_mask=mask,
        token_tags=Modality.VISUAL,
        kv_token_tags=Modality.TEXT,
    )
    assert key_only_lse.isfinite().all()
    _, delegated_key_only_lse = attn_smooth.forward_with_lse(
        q.float(),
        k_tagged.float(),
        v.float(),
        key_padding_mask=mask,
        token_tags=Modality.VISUAL,
        kv_token_tags=Modality.TEXT,
    )
    assert delegated_key_only_lse.isfinite().all()
    # Mixed scalar + 1-D tensor tags work on forward_with_lse for both equal and unequal lengths.
    kh, vh = k_tagged[:, : seq_len // 2], v[:, : seq_len // 2]
    for mix_kw in (
        {"token_tags": q_tags, "kv_token_tags": Modality.TEXT},
        {"token_tags": Modality.VISUAL, "kv_token_tags": kv_tags},
    ):
        mix_out, mix_lse = attn_smooth.forward_with_lse(q, kh, vh, **mix_kw)
        assert torch.equal(mix_out, attn_smooth.forward(q, kh, vh, **mix_kw))
        mix_err = mix_lse - _scores_lse(q, kh, [seq_len // 2] * batch_size)
        assert mix_err.square().mean().sqrt() < LSE_RMS_TOLERANCE


@pytest.mark.parametrize("v_dtype", V_DTYPES)
def test_deco_compensation_follows_the_shared_directions(
    require_deco_kernels, v_dtype: str
) -> None:
    """Q and K whose energy sits in 32 directions that every token shares put the quantization
    error of the scores on those directions. The compensation channels, estimated on the sampled
    tokens, remove most of it; a basis estimated on one token cannot, and its error is larger.
    NVFP4 PV adds an error of its own to both outputs, so its two bounds are wider."""
    device = require_deco_kernels(v_dtype)
    num_directions = 32
    q, k, v = _random_qkv(1, 4096, 2, device)
    gen = torch.Generator(device=device).manual_seed(2)
    directions = torch.randn((num_directions, HEAD_DIM), generator=gen, device=device)
    directions = directions / directions.norm(dim=1, keepdim=True)
    shared = []
    for x in (q, k):
        weights = torch.randn((*x.shape[:3], num_directions), generator=gen, device=device)
        shared.append((0.1 * x.float() + 3.0 * weights @ directions).bfloat16())
    q, k = shared
    ref = _sdpa(q, k, v)

    error = _relative_error(_kernels(q, k, v, v_dtype), ref)
    one_token = torch.zeros(64, dtype=torch.int32, device=device)
    error_one_token = _relative_error(_kernels(q, k, v, v_dtype, rows=one_token), ref)

    max_error, max_share = {"fp8": (0.04, 0.5), "nvfp4": (0.07, 0.85)}[v_dtype]
    assert error < max_error
    assert error < max_share * error_one_token


@pytest.mark.parametrize(
    "v_dtype, rank",
    [
        pytest.param("fp8", (0, 48), id="fp8-single-term"),
        pytest.param("fp8", (16, 32), id="fp8-unequal"),
        pytest.param("nvfp4", (48, 16), id="nvfp4-unequal"),
        pytest.param("fp8", (48, 32), id="fp8-80-channels"),
        pytest.param("fp8", (96, 32), id="fp8-128-channels"),
    ],
)
def test_deco_compensation_fields_follow_the_scores(
    require_deco_kernels, v_dtype: str, rank: tuple[int, int]
) -> None:
    """One-sided and unequal compensation splits reach the kernels and follow the SDPA reference."""
    device = require_deco_kernels(v_dtype)
    if sum(rank) > deco_attention.max_comp_channels():
        pytest.skip(f"{sum(rank)} compensation channels have no kernel on this GPU.")
    num_heads = 2
    q, k, v = _random_qkv(1, 1024, num_heads, device, q_scale=4.0)
    recipe = _kernel_recipe(v_dtype, q_channels=rank[0], k_channels=rank[1])
    out = _backend(num_heads, recipe).forward(q, k, v, token_tags=Modality.VISUAL)

    _assert_follows_the_scores(out, q, k, v)
    assert torch.equal(
        out, _kernels(q, k, v, v_dtype, rank=rank, bases="shared", qk_smoothing=True)
    )
    assert not torch.equal(
        out,
        _backend(num_heads, _kernel_recipe(v_dtype)).forward(q, k, v, token_tags=Modality.VISUAL),
    )


def test_deco_sample_rates_and_minimum_set_the_basis_rows(
    require_deco_kernels, deco_recipe, kernel_inputs: list
) -> None:
    """Equal row budgets share a draw, and different budgets get a draw for each operand.
    Each budget uses the configured fraction of the sequence and at least the fixed minimum floor.
    Under a mask every sample draws its rows from its own tokens, and both draws are kept for the
    next call that passes the same mask tensor. With tags these counts give the visual row budgets
    for the Q and K Grams."""
    device = require_deco_kernels()
    batch_size, seq_len, num_heads = 2, 4096, 2
    q, k, v = _random_qkv(batch_size, seq_len, num_heads, device, q_scale=4.0)

    _backend(num_heads, _kernel_recipe()).forward(q, k, v, token_tags=Modality.VISUAL)
    torch.testing.assert_close(kernel_inputs[-1][0], deco_attention.sample_rows(seq_len, device))
    _backend(num_heads, deco_recipe()).forward(q, k, v, token_tags=Modality.VISUAL)
    default_rows = kernel_inputs[-1][0]
    assert isinstance(default_rows, torch.Tensor) and default_rows.shape == (1024,)
    equal_rates = deco_recipe(q_sample_rate=0.5, k_sample_rate=0.5)
    _backend(num_heads, equal_rates).forward(q, k, v, token_tags=Modality.VISUAL)
    equal_rows = kernel_inputs[-1][0]
    assert isinstance(equal_rows, torch.Tensor) and equal_rows.shape == (seq_len // 2,)
    # Keys of another length get a draw over their own length, also with an equal budget.
    cross = _backend(num_heads, deco_recipe())
    cross.forward(q[:, :1024], k[:, :2048], v[:, :2048], token_tags=Modality.VISUAL)
    cross_rows = kernel_inputs[-1][0]
    assert isinstance(cross_rows, tuple) and len(cross_rows) == 2
    for rows, length in zip(cross_rows, (1024, 2048)):
        expected = deco_attention.sample_rows(length, device, cross._rank)
        assert rows.shape == (1024,) and torch.equal(rows, expected)
    assert not torch.equal(*cross_rows)

    num_q_rows, num_k_rows = 1024, seq_len // 2
    attn = _backend(
        num_heads,
        deco_recipe(
            q_sample_rate=1 / 64,
            k_sample_rate=0.5,
        ),
    )
    out = attn.forward(q, k, v, token_tags=Modality.VISUAL)
    rows_q, rows_k = kernel_inputs[-1][0]
    assert rows_q.shape == (num_q_rows,) and rows_k.shape == (num_k_rows,)
    _assert_follows_the_scores(out, q, k, v)

    lengths = torch.tensor([3000, 500], device=device)
    key_padding_mask = torch.arange(seq_len, device=device) < lengths[:, None]
    out = attn.forward(q, k, v, key_padding_mask=key_padding_mask, token_tags=Modality.VISUAL)
    (rows_q, rows_k), valid_seq_lens, grams = kernel_inputs[-1]
    assert grams is None
    assert valid_seq_lens.tolist() == lengths.tolist()
    assert rows_q.shape == (batch_size, num_q_rows) and rows_k.shape == (batch_size, num_k_rows)
    assert (rows_q < lengths[:, None]).all() and (rows_k < lengths[:, None]).all()
    assert not out[~key_padding_mask].any() and torch.isfinite(out).all()
    attn.forward(q, k, v, key_padding_mask=key_padding_mask, token_tags=Modality.VISUAL)
    assert kernel_inputs[-1][0][0] is rows_q and kernel_inputs[-1][0][1] is rows_k

    num_text = 200
    token_tags = torch.zeros(seq_len, dtype=torch.int32, device=device)
    token_tags[:num_text] = 1
    out = attn.forward(q, k, v, token_tags=token_tags, key_padding_mask=key_padding_mask)
    rows, valid_seq_lens, grams = kernel_inputs[-1]
    assert rows is None and valid_seq_lens.tolist() == lengths.tolist()
    expected_grams = deco_attention.modality_grams(
        q,
        k,
        token_tags,
        key_padding_mask,
        q_rows=num_q_rows,
        k_rows=num_k_rows,
        visual_weight=deco_attention.constants.VISUAL_WEIGHT,
    )
    torch.testing.assert_close(grams, expected_grams, rtol=0, atol=0)
    assert not out[~key_padding_mask].any() and torch.isfinite(out).all()


def _spectrum_tokens(
    num_tokens: int, num_heads: int, device: torch.device, seed: int
) -> torch.Tensor:
    """Tokens ``[1, num_tokens, H, 128]`` of a chosen spectrum per head, as bfloat16.

    Token i is direction ``i % 128`` of a random orthonormal set of its head, with a random
    sign: 16 directions of decaying scale, then 112 directions of one scale. Whole rounds of
    the 128 directions give a Gram matrix with 16 distinct leading eigenvalues above a tail
    of nearly equal ones.
    """
    gen = torch.Generator(device=device).manual_seed(seed)
    directions = torch.linalg.qr(
        torch.randn((num_heads, HEAD_DIM, HEAD_DIM), generator=gen, device=device)
    ).Q
    scales = torch.full((HEAD_DIM,), 2.0**-3, device=device)
    scales[:16] = 2.0 ** (-torch.arange(16, device=device) / 8)
    index = torch.arange(num_tokens, device=device) % HEAD_DIM
    signs = torch.randint(0, 2, (num_tokens,), generator=gen, device=device) * 2 - 1
    tokens = (signs * scales[index])[:, None, None] * directions[:, index].transpose(0, 1)
    return tokens[None].bfloat16().contiguous()


def _basis_gaps(
    q: torch.Tensor,
    k: torch.Tensor,
    rows: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    basis: tuple[torch.Tensor, ...],
    terms: list[tuple[float, tuple[int, ...]]],
) -> tuple[float, float]:
    """Hold a basis of the preparation against ``torch.linalg.eigh`` on the same rows.

    * rows: One row set for both operands, or a pair with the Q rows first.
    * Reference: the float64 Gram matrices of the sampled tokens of Q and of K in the rotated
      frame, each over its trace, summed per basis tensor with its weight of Q.
    * terms: Per basis tensor, the weight of Q and the channels of the terms that take its
      leading directions, which are its last rows.

    Returns:
        The largest share of the trace that the leading directions of a term miss against as
        many leading eigenvectors, and the largest deviation of those directions from
        orthonormal rows.
    """
    rotation = deco_attention.inputs.hadamard(q.device).double()
    grams = []
    for x, x_rows in zip((q, k), rows if isinstance(rows, tuple) else (rows, rows)):
        tokens = x[:, x_rows.long()].double().transpose(1, 2) @ rotation
        gram = tokens.transpose(2, 3) @ tokens
        grams.append(gram / gram.diagonal(dim1=2, dim2=3).sum(-1)[..., None, None])
    return _basis_gaps_from_grams(grams, basis, terms)


def _basis_gaps_from_grams(
    grams: list[torch.Tensor],
    basis: tuple[torch.Tensor, ...],
    terms: list[tuple[float, tuple[int, ...]]],
) -> tuple[float, float]:
    """Compare the supplied directions with the principal subspaces of normalized Q and K Grams."""
    share_gap, deviation = 0.0, 0.0
    for directions, (q_weight, channels) in zip(basis, terms, strict=True):
        gram = q_weight * grams[0] + (1.0 - q_weight) * grams[1]
        eigenvalues = torch.linalg.eigvalsh(gram)
        for num_channels in channels:
            leading = directions[:, :, -num_channels:].double()
            span = torch.linalg.qr(leading.transpose(2, 3)).Q
            share = (span.transpose(2, 3) @ gram @ span).diagonal(dim1=2, dim2=3).sum(-1)
            missed = eigenvalues[..., -num_channels:].sum(-1) - share
            share_gap = max(share_gap, float(missed.max()))
            eye = torch.eye(num_channels, dtype=torch.float64, device=gram.device)
            off = leading @ leading.transpose(2, 3) - eye
            deviation = max(deviation, float(off.abs().max()))
    return share_gap, deviation


@pytest.mark.parametrize(
    "rank, bases",
    [(None, "shared"), ((16, 48), "shared"), (None, "separate"), ((96, 32), "shared")],
    ids=["default", "wide_term", "separate_bases", "128_channels"],
)
def test_deco_basis_spans_the_leading_eigenspace(
    require_deco_kernels, rank: tuple[int, int] | None, bases: str
) -> None:
    """The compensation basis of the preparation holds against ``torch.linalg.eigh`` on the
    same rows: the directions of every term are orthonormal and carry the share of the trace
    of as many leading eigenvectors. The rows give a Gram matrix whose nearly equal eigenvalues
    run across the last direction of a term, and then fewer distinct rows than directions. Two
    further cases give each operand its own row set and exceed one Gram part in both kernel
    families. The last calls are cross-attention, with the rows of K in a longer sequence, as a pair
    and as one tensor for both operands."""
    device = require_deco_kernels()
    max_channels = deco_attention.max_comp_channels()
    default = deco_attention.default_rank()
    r_q, r_k = rank or (default, default)
    if r_q + r_k > max_channels:
        pytest.skip(f"{r_q + r_k} compensation channels have no kernel on this GPU.")
    seq_len, num_heads = 2048, 3
    q, k = (_spectrum_tokens(seq_len, num_heads, device, seed) for seed in (0, 1))
    v = _random_qkv(1, seq_len, num_heads, device)[2]
    # Shared bases: one tensor of the equal-weight sum for both terms. Separate bases: the
    # Q-residual term on the Gram matrix of K, the K-residual term on that of Q.
    terms = [(0.0, (r_q,)), (1.0, (r_k,))] if bases == "separate" else [(0.5, (r_q, r_k))]
    num_bytes = deco_attention.workspace_size(
        1, seq_len, num_heads, device, "fp8", rank, bases=bases, seq_len_kv=2 * seq_len
    )
    workspace = torch.empty(num_bytes, dtype=torch.uint8, device=device)
    rounds = torch.arange(3 * HEAD_DIM, dtype=torch.int32, device=device)
    # The last 512 rows favor eight directions, so dropping the final Gram part changes its
    # leading eigenspace on both kernel families.
    full_parts = torch.arange(48 * HEAD_DIM, dtype=torch.int32, device=device) % seq_len
    tail = torch.arange(4 * HEAD_DIM, dtype=torch.int32, device=device) % 8 + (HEAD_DIM - 8)
    many_rows = torch.cat((full_parts, tail))
    for rows in (rounds, rounds % 5, (rounds, rounds[: HEAD_DIM // 2]), many_rows):
        operands = deco_attention.prepare(q, k, v, workspace, "fp8", rank, rows=rows, bases=bases)
        basis = operands.basis if isinstance(operands.basis, tuple) else (operands.basis,)
        share_gap, deviation = _basis_gaps(q, k, rows, basis, terms)
        assert share_gap <= 1e-5 and deviation <= 1e-5, (share_gap, deviation)
    # Cross-attention: the rows of K lie in its own sequence, here past the length of Q.
    k, v = (torch.cat((x, x.flip(1)), dim=1) for x in (k, v))
    rows = (rounds, rounds + seq_len)
    operands = deco_attention.prepare(q, k, v, workspace, "fp8", rank, rows=rows, bases=bases)
    basis = operands.basis if isinstance(operands.basis, tuple) else (operands.basis,)
    share_gap, deviation = _basis_gaps(q, k, rows, basis, terms)
    assert share_gap <= 1e-5 and deviation <= 1e-5, (share_gap, deviation)
    # One row tensor for both operands gives the basis of a pair of equal tensors: K takes its
    # rows past the length of Q, and Q takes its last row for them.
    shared = rounds + (seq_len - HEAD_DIM)
    bases_of_calls = []
    for rows in (shared, (shared, shared.clone())):
        operands = deco_attention.prepare(q, k, v, workspace, "fp8", rank, rows=rows, bases=bases)
        basis = operands.basis if isinstance(operands.basis, tuple) else (operands.basis,)
        bases_of_calls.append([u.clone() for u in basis])
    assert all(torch.equal(a, b) for a, b in zip(*bases_of_calls))


def test_deco_large_caller_draw_follows_the_scores(require_deco_kernels) -> None:
    """A caller's draw of more than 512 rows reaches the later sampling chunks of the
    preparation: two draws that share their first 512 rows and differ in the 513th, an outlier
    row, give different bases. Passing the first basis again restores its attention output."""
    device = require_deco_kernels()
    seq_len = 1024
    q, k, v = _random_qkv(1, seq_len, 2, device, q_scale=4.0)
    gen = torch.Generator(device=device).manual_seed(1)
    perm = torch.randperm(seq_len, generator=gen, device=device)
    rows = perm[:513].to(torch.int32)
    other = torch.cat([perm[:512], perm[513:514]]).to(torch.int32)
    q[:, perm[513]] *= 16  # the row only the second draw samples weighs on the basis
    size = deco_attention.workspace_size(1, seq_len, 2, device, "fp8")
    workspace = torch.empty(size, device=device, dtype=torch.uint8)
    first = deco_attention.prepare(q, k, v, workspace, "fp8", rows=rows)
    assert isinstance(first.basis, torch.Tensor)
    saved_basis = first.basis.clone()
    out = deco_attention.attention(first, torch.empty_like(q))
    second = deco_attention.prepare(q, k, v, workspace, "fp8", rows=other)
    out_other = deco_attention.attention(second, torch.empty_like(q))
    _assert_follows_the_scores(out, q, k, v)
    assert not torch.equal(out, out_other)
    reused = deco_attention.prepare(q, k, v, workspace, "fp8", basis=saved_basis)
    assert torch.equal(deco_attention.attention(reused, torch.empty_like(q)), out)


def _run_on_two_streams(device: torch.device, shape: tuple[int, int, int]) -> None:
    """Run two calls of a shape on two streams, four rounds, and compare with the calls alone."""
    calls = [_random_qkv(*shape, device, seed=seed) for seed in (0, 1)]
    expected = [_kernels(q, k, v) for q, k, v in calls]
    num_bytes = deco_attention.workspace_size(*shape, device, "fp8")
    workspaces = [torch.empty(num_bytes, dtype=torch.uint8, device=device) for _ in calls]
    rounds = 4
    outs = [[torch.full_like(q, float("nan")) for q, _, _ in calls] for _ in range(rounds)]
    streams = [torch.cuda.Stream(device=device) for _ in calls]
    # The inputs and the NaN fills are on the current stream: both streams wait for them.
    for stream in streams:
        stream.wait_stream(torch.cuda.current_stream(device))
    for round_outs in outs:
        for stream, (q, k, v), workspace, out in zip(streams, calls, workspaces, round_outs):
            with torch.cuda.stream(stream):
                deco_attention.attention(deco_attention.prepare(q, k, v, workspace, "fp8"), out)
    torch.cuda.synchronize(device)
    for round_outs in outs:
        for out, want in zip(round_outs, expected):
            assert torch.equal(out, want), f"{shape}: the output differs from the call alone"


def _two_stream_rounds(device_index: int, result) -> None:
    """Run the two-stream rounds of every shape and send True or the failure text."""
    try:
        device = torch.device("cuda", device_index)
        torch.cuda.set_device(device)
        shapes = [(1, 16384, 4)]
        if deco_attention.target.kernel_family() == "tcgen05":
            # The tail of this shape runs in the split launch, whose pieces merge, on a GPU
            # whose kernels have one.
            shapes.append(_multi_launch_call(device)[:3])
        for shape in shapes:
            _run_on_two_streams(device, shape)
        result.send(True)
    except Exception as error:  # noqa: BLE001 - the child reports to the test process
        result.send(f"{type(error).__name__}: {error}")


def test_deco_preparations_on_two_streams_finish(require_deco_kernels) -> None:
    """Two calls with workspaces of their own run their preparations side by side on two
    streams and come back as alone: no CTA of a launch waits for another CTA of its grid, so
    the launches need not be resident together. On the tcgen05 kernels a second shape adds a
    tail, which the split launch runs where the GPU has one: its pieces merge next to the
    launches of the other stream. The rounds run
    in a child process that a hang cannot leave stuck on the device: the test kills it on the
    timeout."""
    device = require_deco_kernels()
    context = multiprocessing.get_context("spawn")
    result, child_end = context.Pipe(duplex=False)
    child = context.Process(target=_two_stream_rounds, args=(device.index, child_end))
    child.start()
    child_end.close()
    # The kernels may compile in the child; the rounds themselves take under a second.
    finished = result.poll(600)
    outcome = result.recv() if finished else None
    child.join(timeout=30 if finished else 0)
    if child.is_alive():
        child.kill()
        child.join()
    assert finished, "the preparations on two streams did not finish"
    assert outcome is True, outcome
    assert child.exitcode == 0


def test_deco_kernel_api_host_checks(
    require_deco_kernels, deco_recipe, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The kernels move q, k, v and out through TMA descriptors and vector stores that assume
    256-byte aligned base addresses: a view into an allocation at an offset of 128 elements is
    served, one at an offset of one or of eight elements is rejected.
    Beside the alignment, the host side resolves its devices: see the checks at the end."""
    device = require_deco_kernels()
    shape = (1, 256, 2, HEAD_DIM)
    q, k, v = _random_qkv(*shape[:3], device)
    expected = _kernels(q, k, v)
    backing = torch.empty(q.numel() + 128, dtype=torch.bfloat16, device=device)

    aligned = backing[128:].view(shape)
    aligned.copy_(q)
    assert torch.equal(_kernels(aligned, k, v), expected)
    out = backing[128:].view(shape)
    num_bytes = deco_attention.workspace_size(*shape[:3], device, "fp8")
    workspace = torch.empty(num_bytes, dtype=torch.uint8, device=device)
    operands = deco_attention.prepare(q, k, v, workspace, "fp8")
    assert torch.equal(deco_attention.attention(operands, out), expected)
    for bad_lse in (
        "not a tensor",
        torch.empty(shape[:3], dtype=torch.bfloat16, device=device),
        torch.empty((shape[0], shape[2], shape[1]), dtype=torch.float32, device=device),
        torch.empty((shape[0], shape[2], shape[1]), dtype=torch.float32, device=device).transpose(
            1, 2
        ),
        torch.empty(shape[:3], dtype=torch.float32, device="cpu"),
    ):
        with pytest.raises(ValueError, match="lse must be"):
            deco_attention.attention(operands, torch.empty_like(q), lse=bad_lse)

    attn = _backend(shape[2], deco_recipe())
    for offset in (1, 8):
        misaligned = backing[offset : offset + q.numel()].view(shape)
        assert misaligned.is_contiguous()
        with pytest.raises(ValueError, match="aligned"):
            deco_attention.prepare(misaligned, k, v, workspace, "fp8")
        with pytest.raises(ValueError, match="aligned"):
            deco_attention.attention(deco_attention.prepare(q, k, v, workspace, "fp8"), misaligned)
        # The backend copies such a view before the kernels.
        misaligned.copy_(q)
        assert torch.equal(
            attn.forward(misaligned, k, v, token_tags=Modality.VISUAL),
            attn.forward(q, k, v, token_tags=Modality.VISUAL),
        )
    with pytest.raises(ValueError, match="empty dimension"):
        deco_attention.prepare(q[:, :0], k[:, :0], v[:, :0], workspace, "fp8")
    # K and V keep the batch of q with a head count that divides that of q. valid_seq_lens is of
    # self-attention, and it excludes valid_kv_lens and valid_q_lens.
    full = torch.full((1,), 128, dtype=torch.int32, device=device)
    with pytest.raises(ValueError, match="one sequence length"):
        deco_attention.prepare(q, k[:, :128], v[:, :128], workspace, "fp8", valid_seq_lens=full)
    for other in ("valid_kv_lens", "valid_q_lens"):
        with pytest.raises(ValueError, match="excludes"):
            deco_attention.prepare(q, k, v, workspace, "fp8", valid_seq_lens=full, **{other: full})
    with pytest.raises(ValueError, match="valid_q_lens must be"):
        deco_attention.prepare(q, k, v, workspace, "fp8", valid_q_lens=full.long())
    with pytest.raises(ValueError, match="batch of q"):
        deco_attention.prepare(q, k.repeat(2, 1, 1, 1), v.repeat(2, 1, 1, 1), workspace, "fp8")
    three_heads = q.repeat(1, 1, 2, 1)[:, :, :3].contiguous()
    with pytest.raises(ValueError, match="head count that divides"):
        deco_attention.prepare(three_heads, k, v, workspace, "fp8")
    # rows and valid_seq_lens are read through descriptors that assume 16-byte addresses: a view at an offset
    # of one element is rejected, not misread.
    ints = torch.zeros(9, dtype=torch.int32, device=device)
    lens = ints[1:2].fill_(shape[1])
    rows = ints[1:9].copy_(torch.arange(8, dtype=torch.int32, device=device))
    with pytest.raises(ValueError, match="aligned"):
        deco_attention.prepare(q, k, v, workspace, "fp8", valid_seq_lens=lens)
    with pytest.raises(ValueError, match="aligned"):
        deco_attention.prepare(q, k, v, workspace, "fp8", rows=rows)
    # The two input Grams require active compensation and their own FP32 layout, away from the workspace.
    grams = torch.empty((2, 1, shape[2], HEAD_DIM, HEAD_DIM), dtype=torch.float32, device=device)
    gram_workspace = torch.empty(
        max(workspace.numel(), grams.nbytes), dtype=torch.uint8, device=device
    )
    inside = gram_workspace[: grams.nbytes].view(grams.dtype).view_as(grams)
    for kwargs, message in (
        (dict(grams=grams, rows=torch.zeros(16, dtype=torch.int32, device=device)), "combined"),
        (
            dict(grams=grams, basis=q.new_empty((1, shape[2], 32, HEAD_DIM), dtype=torch.float32)),
            "combined",
        ),
        (dict(grams=grams, rank=0), "requires compensation channels"),
        (dict(rows=torch.zeros(16, dtype=torch.int32, device=device), rank=0), "takes no rows"),
        (dict(grams=grams[0]), "contiguous FP32 tensor"),
        (dict(grams=grams.to(torch.bfloat16)), "contiguous FP32 tensor"),
        (dict(grams=inside), "overlaps the preparation workspace"),
    ):
        with pytest.raises(ValueError, match=message):
            deco_attention.prepare(q, k, v, gram_workspace, "fp8", **kwargs)

    # The rotation matrix is built on the CPU whatever the default device is, and the SM count of
    # "cuda" is that of the current device, not a value cached under the string.
    from tensorrt_llm._torch.visual_gen.cute_dsl_kernels.blackwell.deco_attention import runtime

    rotation = deco_attention.inputs.hadamard(device).clone()
    deco_attention.inputs.hadamard.cache_clear()
    torch.set_default_device(device)
    try:
        assert torch.equal(deco_attention.inputs.hadamard(device), rotation)
    finally:
        torch.set_default_device("cpu")
    assert runtime.num_sms("cuda") == runtime.num_sms(torch.device("cuda", device.index))
    counts = {0: 10, 1: 20}
    monkeypatch.setattr(runtime, "_num_sms", lambda index: counts[index])
    for index in counts:
        monkeypatch.setattr(torch.cuda, "current_device", lambda index=index: index)
        assert runtime.num_sms("cuda") == counts[index]


def test_deco_tcgen05_large_v_stride(require_deco_kernels) -> None:
    """Permuted tcgen05 V pass uses 64-bit row offsets past 2**31 bytes and matches contiguous V."""
    device = require_deco_kernels("fp8")
    if deco_attention.target.kernel_family() != "tcgen05":
        pytest.skip("64-bit V row-offset gather check applies to tcgen05 kernels.")
    from tensorrt_llm._torch.visual_gen.cute_dsl_kernels.blackwell.deco_attention.tcgen05.fp8pv.v_pass import (
        V_BLOCK,
    )

    num_heads = 2
    min_stride = (2**31 + (V_BLOCK - 1) * 2 - 1) // ((V_BLOCK - 1) * 2)
    align_elems = deco_attention.TENSOR_ALIGNMENT // 2
    stride1 = -(-min_stride // align_elems) * align_elems
    need_elems = (V_BLOCK - 1) * stride1 + num_heads * HEAD_DIM
    need_bytes = need_elems * 2 + (512 << 20)
    free_bytes, _ = torch.cuda.mem_get_info(device)
    if free_bytes <= need_bytes:
        pytest.skip(
            f"Need >{need_bytes >> 20} MiB free GPU memory for large-V-stride check, "
            f"got {free_bytes >> 20} MiB."
        )
    q, k, v = _random_qkv(1, V_BLOCK, num_heads, device)
    v_huge = torch.empty(need_elems, dtype=torch.bfloat16, device=device).as_strided(
        (1, V_BLOCK, num_heads, HEAD_DIM), (V_BLOCK * stride1, stride1, HEAD_DIM, 1)
    )
    v_huge.copy_(v)
    assert torch.equal(_kernels(q, k, v_huge, "fp8"), _kernels(q, k, v, "fp8"))


@pytest.mark.parametrize("v_dtype", V_DTYPES)
def test_deco_reads_the_slices_of_a_fused_projection(
    require_deco_kernels, deco_recipe, v_dtype: str
) -> None:
    """The preparation reads q, k and v in place from a fused QKV projection, whose slices are
    strided over the heads: the bits of contiguous copies, with and without valid lengths, also
    with grouped K/V heads, and the backend hands such slices to the kernels without a copy. A
    slice of another layout is rejected by the kernel API, and the output must be contiguous."""
    device = require_deco_kernels(v_dtype)
    batch_size, seq_len, num_heads = 2, 1024, 3
    gen = torch.Generator(device=device).manual_seed(0)
    fused = torch.randn(
        (batch_size, seq_len, 3 * num_heads, 128), generator=gen, device=device
    ).bfloat16()
    q, k, v = (fused[:, :, i * num_heads : (i + 1) * num_heads] for i in range(3))
    assert not q.is_contiguous() and deco_attention.token_rows(q)
    lens = torch.tensor([1024, 700], dtype=torch.int32, device=device)
    for valid_seq_lens in (None, lens):
        expected = _kernels(
            q.contiguous(), k.contiguous(), v.contiguous(), v_dtype, valid_seq_lens=valid_seq_lens
        )
        assert torch.equal(_kernels(q, k, v, v_dtype, valid_seq_lens=valid_seq_lens), expected)
    # Grouped K/V heads in the fused projection [B, S, Hq + 2 Hkv, 128]: five and sixteen Q heads
    # per K/V head, read in place at the pitch of the projection.
    for groups in (5, 16):
        wide = torch.randn(
            (batch_size, seq_len, (groups + 2) * 2, 128), generator=gen, device=device
        ).bfloat16()
        wide_q, wide_k, wide_v = wide[:, :, : 2 * groups], wide[:, :, -4:-2], wide[:, :, -2:]
        assert deco_attention.token_rows(wide_k) and wide_k.stride(1) == wide_q.stride(1)
        q_c, k_c, v_c = (x.contiguous() for x in (wide_q, wide_k, wide_v))
        for valid_seq_lens in (None, lens):
            expected = _kernels(q_c, k_c, v_c, v_dtype, valid_seq_lens=valid_seq_lens)
            actual = _kernels(wide_q, wide_k, wide_v, v_dtype, valid_seq_lens=valid_seq_lens)
            assert torch.equal(actual, expected)
    attn = _backend(num_heads, deco_recipe(v_dtype))
    contiguous_out = attn.forward(
        q.contiguous(), k.contiguous(), v.contiguous(), token_tags=Modality.VISUAL
    )
    assert torch.equal(attn.forward(q, k, v, token_tags=Modality.VISUAL), contiguous_out)
    num_bytes = deco_attention.workspace_size(batch_size, seq_len, num_heads, device, v_dtype)
    workspace = torch.empty(num_bytes, dtype=torch.uint8, device=device)
    channels_outer = torch.empty((batch_size, 128, num_heads, seq_len), device=device).bfloat16()
    with pytest.raises(ValueError, match="fused projection"):
        deco_attention.prepare(q, k, channels_outer.permute(0, 3, 2, 1), workspace, v_dtype)
    with pytest.raises(ValueError, match="contiguous"):
        deco_attention.attention(deco_attention.prepare(q, k, v, workspace, v_dtype), q)

    if deco_attention.min_seq_len(v_dtype) == 1:
        # A contiguous [B, 1, H, D] view can have an arbitrary sequence stride. A third row
        # makes an incorrect read for the second batch element visible and stays in bounds.
        values = torch.arange(1, 4, device=device, dtype=torch.bfloat16).repeat_interleave(HEAD_DIM)
        dense = values.view(3, 1, 1, HEAD_DIM)[:2]
        single = dense.view(1, 2, 1, HEAD_DIM).transpose(0, 1)
        assert single.is_contiguous() and single.stride(1) != dense.stride(1)
        expected = _kernels(dense, dense, dense, v_dtype, rank=0)
        actual = _kernels(dense, dense, single, v_dtype, rank=0)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("v_dtype", V_DTYPES)
def test_deco_constant_v_comes_back_as_the_constant(require_deco_kernels, v_dtype: str) -> None:
    """A V of one large value in every row has block means of that value and deviations of
    zero; the smoothed V keeps its scaled means finite, and the output is the constant."""
    device = require_deco_kernels(v_dtype)
    q, k, _ = _random_qkv(1, 512, 2, device, q_scale=4.0)
    for value in (2.0**30, -(2.0**32)):
        v = torch.full_like(q, value)
        out = _kernels(q, k, v, v_dtype)
        assert torch.isfinite(out).all()
        torch.testing.assert_close(out, v, rtol=2e-2, atol=0)


def test_deco_call_leaves_no_workspace_behind(require_deco_kernels, deco_recipe) -> None:
    """The workspace of a call comes from the caching allocator and lives for the call: the
    layers of a component hold no buffer between forwards, and calls of other sizes in between
    leave nothing a later call depends on."""
    device = require_deco_kernels()
    batch_size, seq_len, num_heads = 1, 512, 4
    q, k, v = _random_qkv(batch_size, seq_len, num_heads, device)
    first, second = _backend(num_heads, deco_recipe()), _backend(num_heads, deco_recipe())
    out = first.forward(q, k, v, token_tags=Modality.VISUAL)
    others = [_random_qkv(batch_size, n, num_heads, device, seed=1) for n in (200, 1024)]
    # The first call of a sequence length draws its basis rows, which the kernel package keeps.
    for call in others:
        second.forward(*call, token_tags=Modality.VISUAL)
    torch.cuda.synchronize(device)
    allocated = torch.cuda.memory_allocated(device)

    for call in others:
        second.forward(*call, token_tags=Modality.VISUAL)
    assert torch.equal(first.forward(q, k, v, token_tags=Modality.VISUAL), out)
    torch.cuda.synchronize(device)
    assert torch.cuda.memory_allocated(device) == allocated


def test_deco_forward_keeps_its_caller_compiled(require_deco_kernels, deco_recipe) -> None:
    """A torch.compile'd caller keeps its own operations compiled around the backend. The one
    graph break is the call that launches the kernels: a tensor address read in traced code
    would make the compiler give up the whole frame of the caller."""
    import torch._dynamo

    device = require_deco_kernels()
    seq_len, num_heads = 512, 2
    attn = _backend(num_heads, deco_recipe())

    class Caller(torch.nn.Module):
        def forward(self, x, key_padding_mask, token_tags):
            q, k, v = x * 0.5, x * 0.25, x + 1.0
            out = attn.forward(q, k, v, key_padding_mask=key_padding_mask, token_tags=token_tags)
            return out * 2.0

    x = _random_qkv(1, seq_len, num_heads, device)[0]
    key_padding_mask = torch.arange(seq_len, device=device)[None] < 400
    token_tags = torch.zeros(seq_len, dtype=torch.int32, device=device)
    token_tags[300:] = 1
    caller = Caller()
    expected = caller(x, key_padding_mask, token_tags)

    torch._dynamo.reset()
    try:
        explanation = torch._dynamo.explain(caller)(x, key_padding_mask, token_tags)
        assert (explanation.graph_count, explanation.graph_break_count) == (2, 1), (
            explanation.break_reasons
        )
        compiled = torch.compile(caller, backend="eager")
        assert torch.equal(compiled(x, key_padding_mask, token_tags), expected)
    finally:
        torch._dynamo.reset()


def test_deco_delegates_unsupported_calls(
    require_deco_kernels,
    deco_recipe,
    kernel_calls: list,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The layer delegates a causal mask and unsupported dtypes to VANILLA.
    The kernels accept a key padding mask on keys of another length."""
    device = require_deco_kernels()
    num_heads = 2
    q, k, v = _random_qkv(1, 256, num_heads, device)
    attn = _backend(num_heads, deco_recipe())

    # The note names the dtype of K or V when Q is bfloat16. VANILLA takes one dtype for all.
    notes = []
    monkeypatch.setattr(
        deco_backend.logger, "warning_once", lambda message, key=None: notes.append(message)
    )
    with pytest.raises(RuntimeError, match="same dtype"):
        attn.forward(q, k.float(), v.float(), token_tags=Modality.VISUAL)
    assert attn._noted_unquantized

    key_mask = (torch.arange(128, device=device) % 3 != 0)[None]
    out = attn.forward(
        q, k[:, :128], v[:, :128], key_padding_mask=key_mask, token_tags=Modality.VISUAL
    )
    assert out.shape == q.shape
    # The kernels read the key mask of keys of another length as a prefix of its count of keys.
    prefix = (torch.arange(128, device=device) < key_mask.sum())[None]
    assert torch.equal(
        out,
        attn.forward(
            q, k[:, :128], v[:, :128], key_padding_mask=prefix, token_tags=Modality.VISUAL
        ),
    )

    out = attn.forward(
        q, k, v, attention_mask=PredefinedAttentionMask.CAUSAL, token_tags=Modality.VISUAL
    )
    assert _relative_error(out, _sdpa(q, k, v, is_causal=True)) < 2e-2

    out = attn.forward(q.half(), k.half(), v.half(), token_tags=Modality.VISUAL)
    assert out.dtype == torch.float16
    assert _relative_error(out, _sdpa(q, k, v)) < 2e-2

    # A delegated call reads a key padding mask as a prefix of its count of tokens, as the kernels
    # do; the rows after the prefix are zero.
    key_padding_mask = torch.ones(1, 256, dtype=torch.bool, device=device)
    key_padding_mask[:, 100:156] = False
    out = attn.forward(
        q.half(), k.half(), v.half(), key_padding_mask=key_padding_mask, token_tags=Modality.VISUAL
    )
    prefix = torch.arange(256, device=device)[None] < 200
    ref = _sdpa(q, k, v, attn_mask=prefix[:, None, None, :])
    assert not out[~prefix].any()
    assert _relative_error(out[prefix], ref[prefix]) < 2e-2

    # So does a delegated call with keys of another length: a mask with holes reads as the prefix
    # of its count of keys, whatever the padded keys hold, and a sample without valid keys returns
    # zeros.
    holed = torch.ones(2, 128, dtype=torch.bool, device=device)
    holed[0, 10:40] = False
    holed[1] = False
    prefix = torch.arange(128, device=device)[None] < holed.sum(dim=1, keepdim=True)
    q2, k2, v2 = (x.expand(2, -1, -1, -1).half() for x in (q, k[:, :128], v[:, :128]))
    nan_k, nan_v = (x.masked_fill(~prefix[:, :, None, None], float("nan")) for x in (k2, v2))
    out = attn.forward(q2, nan_k, nan_v, key_padding_mask=holed, token_tags=Modality.VISUAL)
    assert torch.equal(
        out, attn.forward(q2, k2, v2, key_padding_mask=prefix, token_tags=Modality.VISUAL)
    )
    ref = _sdpa(q2[:1], k2[:1], v2[:1], attn_mask=prefix[:1, None, None, :])
    assert _relative_error(out[:1], ref) < 2e-2
    assert not out[1].any()

    # Only the two calls with a key mask of keys of another length reach the kernels.
    assert len(kernel_calls) == 2
    # The layer notes once, whatever its later calls are delegated for.
    assert len(notes) == 1 and "torch.float32" in notes[0]

    # Delegated forward_with_lse computes FP32 LSE over the exact keys read by VANILLA:
    # causal rows across LSE_CHUNK_ROWS and LSE_CHUNK_SCORES chunks, padded self-attention,
    # holed/empty cross masks, and grouped K/V heads. Padded query rows and rows without valid
    # keys get -inf.
    lse_seq_len = deco_backend.LSE_CHUNK_ROWS + 300
    pos = torch.arange(lse_seq_len, device=device)
    for case in ("causal", "padded", "cross", "grouped"):
        nh, nkv = (4, 2) if case == "grouped" else (2, 2)
        qf, kf, vf = (x.float() for x in _random_qkv(2, lse_seq_len, nh, device))
        if nkv != nh:
            kf = kf[:, :, :nkv].contiguous()
            vf = vf[:, :, :nkv].contiguous()
        call_kw: dict[str, object] = {"token_tags": Modality.VISUAL}
        if case == "causal":
            layer = _backend(nh, deco_recipe())
            call_kw["attention_mask"] = PredefinedAttentionMask.CAUSAL
            keys = (pos[None, :] <= pos[:, None])[None, None]
            rows = torch.ones(2, lse_seq_len, dtype=torch.bool, device=device)
        elif case == "padded":
            layer = _backend(nh, deco_recipe())
            call_kw["key_padding_mask"] = rows = torch.stack((pos >= 0, pos < 700))
            keys = rows[:, None, None, :]
        elif case == "grouped":
            layer = DeCoAttention(
                num_heads=nh, num_kv_heads=nkv, quant_attention_config=deco_recipe()
            )
            call_kw["key_padding_mask"] = rows = torch.stack((pos >= 0, pos < 700))
            keys = rows[:, None, None, :]
        else:
            layer = DeCoAttention(
                num_heads=nh, quant_attention_config=deco_recipe(), is_cross_attention=True
            )
            mask = torch.stack((pos % 3 != 0, pos < 0))
            call_kw["key_padding_mask"] = mask
            call_kw["kv_token_tags"] = Modality.TEXT
            keys = mask[:, None, None, :]
            rows = mask.any(dim=1, keepdim=True).expand(2, lse_seq_len)
        out, lse = layer.forward_with_lse(qf, kf, vf, **call_kw)
        assert torch.equal(out, layer.forward(qf, kf, vf, **call_kw))
        k_rep = kf.repeat_interleave(nh // nkv, dim=2)
        scores = qf.transpose(1, 2) @ k_rep.permute(0, 2, 3, 1) / HEAD_DIM**0.5
        ref = scores.masked_fill(~keys, -math.inf).logsumexp(dim=-1)
        valid = rows[:, None, :].expand_as(ref)
        assert (lse[~valid] == -math.inf).all()
        torch.testing.assert_close(lse[valid], ref[valid], rtol=0, atol=1e-4)
        if case == "causal":
            with monkeypatch.context() as mp:
                mp.setattr(deco_backend, "LSE_CHUNK_SCORES", 2 * nh * lse_seq_len * 250)
                _, small_lse = layer.forward_with_lse(qf, kf, vf, **call_kw)
            torch.testing.assert_close(small_lse[valid], ref[valid], rtol=0, atol=1e-4)
    assert len(kernel_calls) == 2


def test_deco_delegates_short_calls(
    require_deco_kernels,
    deco_recipe,
    kernel_calls: list,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep short self-attention and small cross-attention on VANILLA."""
    device = require_deco_kernels()
    monkeypatch.setattr(deco_backend, "MIN_SEQ_LEN", MIN_SEQ_LEN)
    assert MIN_SEQ_LEN > 256
    num_heads = 2
    attn = _backend(num_heads, deco_recipe())

    q, k, v = _random_qkv(2, 160, num_heads, device)
    key_padding_mask = torch.ones(2, 160, dtype=torch.bool, device=device)
    key_padding_mask[0, 130:] = False
    ref = _sdpa(q, k, v, attn_mask=key_padding_mask[:, None, None, :])
    # The padded rows hold nothing that reaches the valid rows, NaN included.
    for padding in (None, float("nan")):
        if padding is not None:
            for tensor in (q, k, v):
                tensor[~key_padding_mask] = padding
        out = attn.forward(q, k, v, key_padding_mask=key_padding_mask, token_tags=Modality.VISUAL)
        assert not out[~key_padding_mask].any()
        assert _relative_error(out[key_padding_mask], ref[key_padding_mask]) < 2e-2
    assert not kernel_calls and attn._noted_unquantized

    # The boundary is 8192 rows: one row fewer delegates, that many runs the kernels.
    assert MIN_SEQ_LEN == 8192
    attn.forward(*_random_qkv(1, MIN_SEQ_LEN - 1, num_heads, device), token_tags=Modality.VISUAL)
    assert not kernel_calls
    attn.forward(*_random_qkv(1, MIN_SEQ_LEN, num_heads, device), token_tags=Modality.VISUAL)
    assert kernel_calls == [(1, MIN_SEQ_LEN, num_heads, 128)]


def test_deco_cross_dispatch(
    require_deco_kernels, deco_recipe, kernel_calls: list, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Explicit cross-attention can have equal lengths. Unequal lengths imply cross-attention."""
    device = require_deco_kernels()
    monkeypatch.setattr(deco_backend, "MIN_SEQ_LEN", MIN_SEQ_LEN)
    monkeypatch.setattr(deco_backend, "MIN_CROSS_SEQ_LEN", MIN_CROSS_SEQ_LEN)
    assert MIN_CROSS_SEQ_LEN == 2048
    layer = _backend(2, deco_recipe())
    cross = DeCoAttention(
        num_heads=2, quant_attention_config=deco_recipe(), is_cross_attention=True
    )
    inputs = _random_qkv(1, 2048, 2, device)
    layer.forward(*inputs, token_tags=Modality.VISUAL)
    for sq, sk in ((2047, 8192), (8192, 2047)):
        layer.forward(*_random_qkv(1, sq, 2, device, seq_len_kv=sk), token_tags=Modality.VISUAL)
    assert not kernel_calls
    cross.forward(*inputs, token_tags=Modality.VISUAL, kv_token_tags=Modality.VISUAL)
    for sq, sk in ((2048, 8192), (8192, 2048)):
        layer.forward(*_random_qkv(1, sq, 2, device, seq_len_kv=sk), token_tags=Modality.VISUAL)
    assert kernel_calls == [(1, sq, 2, HEAD_DIM) for sq in (2048, 2048, 8192)]


@pytest.mark.cpu_only
def test_deco_standalone_sample_rows_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sampling on the CPU owns no CUDA target and preserves empty batch shapes."""

    def no_target() -> None:
        pytest.fail("CPU sampling tried to discover a CUDA kernel family")

    monkeypatch.setattr(deco_attention.inputs.target, "family", no_target)
    rows = deco_attention.sample_rows(4, "cpu", rank=32, min_rows=3)
    order = torch.randperm(4, generator=torch.Generator("cpu").manual_seed(0))
    assert torch.equal(rows, order[:3].int())

    mask = torch.empty(2, 0, dtype=torch.bool)
    for extra, shape in (({}, (0,)), ({"tokens": mask}, (2, 3))):
        rows = deco_attention.sample_rows(0, "cpu", rank=32, min_rows=3, **extra)
        assert rows.device.type == "cpu" and rows.dtype == torch.int32
        assert torch.equal(rows, torch.zeros(shape, dtype=torch.int32))

    # Validate kernel_tags resolutions and rejects on CPU without CUDA kernels.
    cpu = torch.device("cpu")
    tags4 = modality_tags((Modality.TEXT, 1), (Modality.VISUAL, 3), device=cpu)
    tags6 = modality_tags((Modality.TEXT, 2), (Modality.VISUAL, 4), device=cpu)
    assert kernel_tags(Modality.VISUAL, None, 4, 4, cpu, cross_attention=False) == (None, None)
    assert kernel_tags(Modality.VISUAL, Modality.TEXT, 4, 6, cpu, cross_attention=False) == (
        None,
        None,
    )
    assert kernel_tags(Modality.VISUAL, Modality.TEXT, 4, 4, cpu, cross_attention=True) == (
        None,
        None,
    )
    # Equal-length non-cross-attention with scalar kv_token_tags preserves key-only masking.
    q_t, kv_t = kernel_tags(Modality.VISUAL, Modality.TEXT, 4, 4, cpu, cross_attention=False)
    assert q_t is not None and kv_t is not None and q_t.shape == kv_t.shape == (4,)
    assert kernel_tags(tags4, None, 4, 4, cpu, cross_attention=False) == (tags4, None)
    q_t, kv_t = kernel_tags(Modality.VISUAL, tags6, 4, 6, cpu, cross_attention=True)
    assert q_t is not None and q_t.tolist() == [0, 0, 0, 0] and kv_t is tags6
    for args, cross, match in (
        ((None, None, 4, 4), False, "requires token_tags"),
        ((Modality.VISUAL, None, 4, 4), True, "requires kv_token_tags"),
        ((Modality.NONE, None, 4, 4), False, "cannot be Modality.NONE"),
        ((Modality.VISUAL, Modality.NONE, 4, 4), True, "cannot be Modality.NONE"),
        ((tags4, None, 4, 6), False, "different lengths need kv_token_tags"),
        ((tags4, None, 5, 5), False, "token_tags must hold 5 tags"),
        ((Modality.VISUAL, tags6, 4, 5), True, "kv_token_tags must hold 5 tags"),
    ):
        with pytest.raises(ValueError, match=match):
            kernel_tags(*args, cpu, cross_attention=cross)
    for bad_count in (-1, True, 1.5, "4"):
        with pytest.raises(ValueError, match="nonnegative integer row count"):
            modality_tags((Modality.VISUAL, bad_count), device=cpu)  # type: ignore[arg-type]


@pytest.mark.cpu_only
def test_deco_key_order_cache_validation_and_inference_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """key_order, prefix_lengths, run_attention routing, and validation work on CPU."""
    from tensorrt_llm._torch.visual_gen.cute_dsl_kernels.blackwell.deco_attention.inputs import (
        check_perm,
        prefix_lengths,
    )

    cpu = torch.device("cpu")
    seq_len, text_len, audio_len, pad_len = 64, 12, 8, 4
    vis_len = seq_len - text_len - audio_len - pad_len
    tags = modality_tags(
        (Modality.TEXT, text_len),
        (Modality.AUDIO, audio_len),
        (Modality.VISUAL, vis_len),
        (Modality.NONE, pad_len),
        device=cpu,
    )
    # Unmasked priority order is deterministic and cached.
    p0 = deco_attention.key_order(seq_len, cpu)
    assert p0.shape == (1, seq_len) and p0.dtype == torch.int32
    assert p0 is deco_attention.key_order(seq_len, cpu)
    assert sorted(p0[0].tolist()) == list(range(seq_len))
    assert p0[0].tolist() != list(range(seq_len))
    assert deco_attention.key_order(0, cpu).shape == (1, 0)
    assert deco_attention.key_order(
        0, cpu, valid_kv_lens=torch.zeros(2, dtype=torch.int32)
    ).shape == (2, 0)

    # Tagged order groups ascending modalities (visual, text, audio) and keeps negative tags last.
    pt = deco_attention.key_order(seq_len, cpu, key_tags=tags)
    assert pt.shape == (1, seq_len)
    assert pt is deco_attention.key_order(seq_len, cpu, key_tags=tags)
    vis_end = vis_len
    txt_end = vis_end + text_len
    aud_end = txt_end + audio_len
    assert sorted(pt[0, :vis_end].tolist()) == list(range(text_len + audio_len, aud_end))
    assert sorted(pt[0, vis_end:txt_end].tolist()) == list(range(text_len))
    assert sorted(pt[0, txt_end:aud_end].tolist()) == list(range(text_len, text_len + audio_len))
    assert pt[0, aud_end:].tolist() == list(range(aud_end, seq_len))

    # In-place mutation bumps the version counter and invalidates key_order and prefix_lengths caches.
    mut_tags = tags.clone()
    pm1 = deco_attention.key_order(seq_len, cpu, key_tags=mut_tags)
    assert pm1 is deco_attention.key_order(seq_len, cpu, key_tags=mut_tags)
    mut_tags[0] = int(Modality.AUDIO)
    pm2 = deco_attention.key_order(seq_len, cpu, key_tags=mut_tags)
    assert pm2 is not pm1 and not torch.equal(pm2, pm1)

    mask = torch.arange(seq_len) < torch.tensor([[seq_len], [40]])
    lens1 = prefix_lengths(mask, cpu)
    assert lens1 is prefix_lengths(mask, cpu)
    assert lens1.tolist() == [seq_len, 40]
    mask[1, 30:] = False
    lens2 = prefix_lengths(mask, cpu)
    assert lens2 is not lens1 and lens2.tolist() == [seq_len, 30]

    # Large int64 valid_kv_lens clamp before narrowing to int32 (both untagged and tagged),
    # and distinct int64 modality tags above INT32_MAX stay ordered without clamping.
    big_len = torch.tensor([4294967296], dtype=torch.int64)
    two_len = torch.tensor([2], dtype=torch.int64)
    two_tags = torch.tensor([1, 0], dtype=torch.int32)
    assert torch.equal(
        deco_attention.key_order(2, cpu, valid_kv_lens=big_len),
        deco_attention.key_order(2, cpu, valid_kv_lens=two_len),
    )
    assert torch.equal(
        deco_attention.key_order(2, cpu, key_tags=two_tags, valid_kv_lens=big_len),
        deco_attention.key_order(2, cpu, key_tags=two_tags, valid_kv_lens=two_len),
    )
    hi_tags = torch.tensor([2147483647, 2147483648], dtype=torch.int64)
    assert deco_attention.key_order(2, cpu, key_tags=hi_tags).tolist() == [[0, 1]]
    assert torch.equal(
        deco_attention.key_order(seq_len, cpu, key_tags=tags.to(torch.int64), valid_kv_lens=lens2),
        deco_attention.key_order(seq_len, cpu, key_tags=tags, valid_kv_lens=lens2),
    )

    # Under inference_mode, an uncached non-inference caller mask produces non-inference lengths
    # so downstream key_order hits its cache across layers; inference-tensor masks bypass safely.
    fresh_mask = mask.clone()
    with torch.inference_mode():
        lens_inf = prefix_lengths(fresh_mask, cpu)
        assert not lens_inf.is_inference()
        assert lens_inf is prefix_lengths(fresh_mask, cpu)
        p_hit1 = deco_attention.key_order(seq_len, cpu, key_tags=tags, valid_kv_lens=lens_inf)
        p_hit2 = deco_attention.key_order(seq_len, cpu, key_tags=tags, valid_kv_lens=lens_inf)
        assert p_hit2 is p_hit1

        inf_mask = torch.ones(2, seq_len, dtype=torch.bool)
        assert inf_mask.is_inference()
        inf_lens1 = prefix_lengths(inf_mask, cpu)
        inf_lens2 = prefix_lengths(inf_mask, cpu)
        assert inf_lens1 is not inf_lens2 and torch.equal(inf_lens1, inf_lens2)

        # MiniMax-H3 sequence sharder keeps version counters under inference_mode so DeCo caches hit.
        from types import SimpleNamespace

        from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.attention_adapters import (
            H3PaddingDelivery,
        )
        from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.sequence_sharder import (
            H3SequenceSharder,
            shard_dit_inputs,
        )

        h3_sharder = H3SequenceSharder(
            SimpleNamespace(seq_size=2, seq_rank=0, seq_group=lambda: object(), ulysses_size=2),
            num_attention_heads=4,
        )
        _, _, _, _, sharded_mask, _, sharded_tags = shard_dit_inputs(
            torch.zeros(1, 5, 4),
            torch.zeros(5, dtype=torch.int64),
            torch.zeros(5, dtype=torch.int64),
            torch.zeros(5, dtype=torch.int32),
            (torch.ones(5, 4), torch.zeros(5, 4)),
            h3_sharder,
            H3PaddingDelivery.MASK,
            requires_trailing_padding=True,
        )
        assert sharded_mask is not None and not sharded_mask.is_inference()
        assert not sharded_tags.is_inference()
        sharded_lens = prefix_lengths(sharded_mask, cpu)
        assert deco_attention.key_order(
            sharded_tags.shape[0], cpu, key_tags=sharded_tags, valid_kv_lens=sharded_lens
        ) is deco_attention.key_order(
            sharded_tags.shape[0], cpu, key_tags=sharded_tags, valid_kv_lens=sharded_lens
        )

    # Validation checks on key_tags, valid_kv_lens, and check_perm.
    for bad_tags in (
        tags[None],
        tags[:-1],
        tags.float(),
        [0] * seq_len,
    ):
        with pytest.raises(ValueError, match="key_tags must be a 1-D integer tensor"):
            deco_attention.key_order(seq_len, cpu, key_tags=bad_tags)  # type: ignore[arg-type]
    for bad_lens in (lens2[None], lens2.float(), [30, 40]):
        with pytest.raises(ValueError, match="valid_kv_lens must be a 1-D integer tensor"):
            deco_attention.key_order(seq_len, cpu, valid_kv_lens=bad_lens)  # type: ignore[arg-type]
    assert check_perm(p0, 3, seq_len, cpu) == 0
    assert check_perm(p_hit1, 2, seq_len, cpu) == seq_len
    misaligned_perm = torch.zeros(seq_len + 1, dtype=torch.int32)[1:].view(1, seq_len)
    for bad_perm in (
        p0[0],
        p0.long(),
        p_hit1.t(),
        torch.zeros((3, seq_len), dtype=torch.int32),
        torch.zeros((1, seq_len - 1), dtype=torch.int32),
        misaligned_perm,
    ):
        with pytest.raises(ValueError, match="perm must be a 16-byte aligned contiguous int32"):
            check_perm(bad_perm, 2, seq_len, cpu)

    # run_attention derives perm via key_order and passes perm (not key_tags) to prepare
    # (self, cross, and unequal-length visual fallback under inference_mode).
    seen_perms: list[torch.Tensor | None] = []
    seen_key_tags: list[torch.Tensor | None] = []
    monkeypatch.setattr(deco_attention, "rank_pair", lambda rank, qk=None: (32, 32))
    monkeypatch.setattr(
        deco_attention, "smoothing_basis_inputs", lambda *a, **kw: (None, None, None)
    )
    monkeypatch.setattr(deco_attention, "workspace_size", lambda *a, **kw: 256)
    monkeypatch.setattr(torch.cuda, "device", lambda _d: contextlib.nullcontext())

    def fake_prepare(q, k, v, workspace, *a, key_tags=None, perm=None, **kw):
        seen_key_tags.append(key_tags)
        seen_perms.append(perm)
        return q

    monkeypatch.setattr(deco_attention, "prepare", fake_prepare)
    monkeypatch.setattr(deco_attention, "attention", lambda operands, out, **kw: out.zero_())
    q_s = torch.zeros(1, 16, 2, HEAD_DIM, dtype=torch.bfloat16)
    k_s = torch.zeros(1, 16, 2, HEAD_DIM, dtype=torch.bfloat16)
    k_x = torch.zeros(1, 24, 2, HEAD_DIM, dtype=torch.bfloat16)
    k_x_inf = torch.zeros(1, 25, 2, HEAD_DIM, dtype=torch.bfloat16)
    t16 = modality_tags((Modality.VISUAL, 16), device=cpu)
    t24 = modality_tags((Modality.TEXT, 24), device=cpu)
    deco_attention.run_attention(q_s, k_s, k_s, token_tags=t16)
    deco_attention.run_attention(
        q_s, k_x, k_x, token_tags=t16, kv_token_tags=t24, shared_sequence=False
    )
    with torch.inference_mode():
        deco_attention.run_attention(q_s, k_x_inf, k_x_inf, token_tags=t16, shared_sequence=False)
    assert seen_key_tags == [None, None, None]
    assert seen_perms[0] is deco_attention.key_order(16, cpu, key_tags=t16)
    assert seen_perms[1] is deco_attention.key_order(24, cpu, key_tags=t24)
    vis25 = modality_tags((Modality.VISUAL, 25), device=cpu)
    assert not vis25.is_inference()
    assert seen_perms[2] is deco_attention.key_order(25, cpu, key_tags=vis25)


def test_deco_standalone_sample_rows(require_deco_kernels) -> None:
    """Standalone callers pass their own draw of rows to the preparation."""
    device = require_deco_kernels()
    for index in range(torch.cuda.device_count()):
        with torch.cuda.device(index):
            cached = modality_tags((Modality.VISUAL, 5), device="cuda")
        assert cached.device == torch.device("cuda", index)
        assert cached is modality_tags((Modality.VISUAL, 5), device=cached.device)
    batch_size, seq_len, num_heads = 1, 4096, 2
    q, k, v = _random_qkv(batch_size, seq_len, num_heads, device, q_scale=4.0)
    num_rows = deco_attention.sample_count(seq_len)
    rows = deco_attention.sample_rows(seq_len, device)
    assert rows.unique().numel() == num_rows

    # The preparation takes a draw of fewer rows than twice its rank and rejects an empty one.
    lens = torch.tensor([seq_len], dtype=torch.int32, device=device)
    for short, valid_seq_lens in ((rows[:16], None), (rows[:16][None], lens)):
        out_short = _kernels(q, k, v, rows=short, valid_seq_lens=valid_seq_lens)
        assert torch.isfinite(out_short).all()
    with pytest.raises(ValueError, match="at least one token"):
        _kernels(q, k, v, rows=rows[:0])

    # A row outside the sequence stands for its nearest token.
    beyond, last = rows.clone(), rows.clone()
    beyond[0], last[0] = seq_len + 5, seq_len - 1
    assert torch.equal(_kernels(q, k, v, rows=beyond), _kernels(q, k, v, rows=last))

    # Without rows, keys of another length get the default draw of their own length.
    cross = q[:, :1024], k[:, :2048], v[:, :2048]
    draws = tuple(deco_attention.sample_rows(length, device) for length in (1024, 2048))
    assert draws[0].shape == draws[1].shape and not torch.equal(*draws)
    assert torch.equal(_kernels(*cross), _kernels(*cross, rows=draws))
    assert not torch.equal(_kernels(*cross), _kernels(*cross, rows=draws[0]))

    # With a mask the rows come from the tokens of the mask; fewer tokens than the draw repeat,
    # and a sample without tokens draws row 0.
    positions = torch.arange(seq_len, device=device)[None]
    for num_tokens in (3500, 50, 0):
        key_padding_mask = positions < num_tokens
        rows = deco_attention.sample_rows(seq_len, device, tokens=key_padding_mask)
        assert rows.shape == (batch_size, num_rows)
        assert int(rows.max()) < max(num_tokens, 1)
        assert rows.unique().numel() == max(min(num_rows, num_tokens), 1)


@pytest.mark.parametrize("v_dtype", V_DTYPES)
def test_deco_prefix_mask_attends_the_prefix(
    require_deco_kernels, kernel_inputs: list, v_dtype: str
) -> None:
    """The tokens of a sample are its first rows and the rows after them padding: the tokens
    attend their own keys only, whatever the padding holds, and the padded rows come back zero."""
    device = require_deco_kernels(v_dtype)
    batch_size, seq_len, num_tokens, num_heads = 2, 1024, 700, 3
    q, k, v = _random_qkv(batch_size, seq_len, num_heads, device, q_scale=4.0)
    attn = _backend(num_heads, _kernel_recipe(v_dtype))

    positions = torch.arange(seq_len, device=device).expand(batch_size, -1)
    prefix_mask = positions < num_tokens
    expected = attn.forward(q, k, v, key_padding_mask=prefix_mask, token_tags=Modality.VISUAL)
    rows = deco_attention.sample_rows(seq_len, device, tokens=prefix_mask)
    torch.testing.assert_close(kernel_inputs[-1][0], rows)

    assert expected.shape == q.shape and expected.dtype == torch.bfloat16
    assert not expected[:, num_tokens:].any()
    prefix = expected[:, :num_tokens]
    tokens = slice(num_tokens)
    _assert_follows_the_scores(prefix, q[:, tokens], k[:, tokens], v[:, tokens])

    full = torch.ones_like(prefix_mask)
    full_out = attn.forward(q, k, v, key_padding_mask=full, token_tags=Modality.VISUAL)
    assert torch.equal(full_out, attn.forward(q, k, v, token_tags=Modality.VISUAL))
    # The token counts follow the content of the mask: a write into the tensor is seen.
    full[:, num_tokens:] = False
    assert torch.equal(
        attn.forward(q, k, v, key_padding_mask=full, token_tags=Modality.VISUAL), expected
    )
    assert kernel_inputs[-1][1].tolist() == [num_tokens] * batch_size

    # Every sample has its own tokens: a shorter sample 0 changes that sample only.
    shorter = prefix_mask.clone()
    shorter[0, 500:] = False
    out = attn.forward(q, k, v, key_padding_mask=shorter, token_tags=Modality.VISUAL)
    assert torch.equal(out[1], expected[1]) and not out[0, 500:].any()
    assert not torch.equal(out[0, :500], expected[0, :500])

    for padding in (0.0, 1e30, float("nan")):
        for tensor in (q, k, v):
            tensor[:, num_tokens:] = padding
        out = attn.forward(q, k, v, key_padding_mask=prefix_mask, token_tags=Modality.VISUAL)
        assert torch.equal(out[:, :num_tokens], prefix)
        assert not out[:, num_tokens:].any()

    # Standalone prepare maps its implicit draw from the padded sequence into each prefix.
    lens = torch.tensor([0, num_tokens], dtype=torch.int32, device=device)
    mapped = deco_attention.sample_rows(seq_len, device) * lens[:, None] // seq_len
    out = _kernels(q, k, v, v_dtype, valid_seq_lens=lens)
    assert torch.equal(out, _kernels(q, k, v, v_dtype, rows=mapped, valid_seq_lens=lens))
    assert not out[0].any()
    assert not out[1, num_tokens:].any()


@pytest.mark.parametrize("v_dtype", V_DTYPES)
def test_deco_skipped_tile_leaves_zero_scales(require_deco_kernels, v_dtype: str) -> None:
    """On SM120 the Q/K pass skips the tiles past the valid length and the encode pass reads the
    provisional scales of every tile: a skipped tile holds zero scales, also on a workspace that
    a longer call wrote before, and the output of the valid tile is that of a fresh workspace."""
    device = require_deco_kernels(v_dtype)
    if deco_attention.target.kernel_family() != "sm120":
        pytest.skip("The provisional scales of the Q/K pass are an SM120 kernel detail.")
    seq_len, num_heads = 256, 1
    q, k, v = _random_qkv(1, seq_len, num_heads, device, q_scale=4.0)
    num_bytes = deco_attention.workspace_size(1, seq_len, num_heads, device, v_dtype)
    workspace = torch.empty(num_bytes, dtype=torch.uint8, device=device)
    lens = torch.tensor([128], dtype=torch.int32, device=device)

    deco_attention.attention(
        deco_attention.prepare(q, k, v, workspace, v_dtype), torch.empty_like(q)
    )
    operands = deco_attention.prepare(q, k, v, workspace, v_dtype, valid_seq_lens=lens)
    out = deco_attention.attention(operands, torch.empty_like(q))

    prov = operands.buffers["prov"].reshape(-1).view(torch.uint8)
    tiles = seq_len // 128
    for side in range(2):
        skipped = (side * tiles + 1) * 3072
        assert not prov[skipped : skipped + 3072].any()
    assert torch.equal(out, _kernels(q, k, v, v_dtype, valid_seq_lens=lens))


def test_deco_batch_stride_past_2_to_the_24_tokens(require_deco_kernels) -> None:
    """A call whose tokens times heads exceed 2^24 addresses its second batch element from its own
    rows: the batch strides of the attention's views are 64-bit products. Short valid lengths
    keep the run quick; the second element's prefix is checked against its own SDPA and must
    differ from the first's."""
    device = require_deco_kernels()
    batch_size, seq_len, num_heads, valid = 2, 419456, 40, 1024
    assert seq_len * num_heads > 2**24
    need = 5 * batch_size * seq_len * num_heads * 128 * 2
    if torch.cuda.get_device_properties(device).total_memory < need:
        pytest.skip("the inputs, the output and the workspace of this call need more memory")
    gen = torch.Generator(device=device).manual_seed(0)
    q, k, v = (
        torch.randn((batch_size, seq_len, num_heads, 128), generator=gen, device=device).bfloat16()
        for _ in range(3)
    )
    q[:, :valid] *= 4
    lens = torch.full((batch_size,), valid, dtype=torch.int32, device=device)
    out = _kernels(q, k, v, valid_seq_lens=lens)
    for b in range(batch_size):
        rows = (slice(b, b + 1), slice(valid))
        _assert_follows_the_scores(out[rows], q[rows], k[rows], v[rows])
    assert not torch.equal(out[0, :valid], out[1, :valid])
    assert not out[:, valid:].any()


def test_deco_sm120_fp8_takes_at_least_one_key_tile(require_deco_kernels) -> None:
    """Default FP8 rejects a sub-tile sequence on SM120. Explicit NVFP4 accepts it and offers
    the extra rescale thresholds."""
    device = require_deco_kernels()
    if deco_attention.target.kernel_family() != "sm120":
        pytest.skip("The limit is that of the SM120 FP8-PV kernel.")
    assert deco_attention.min_seq_len() == deco_attention.min_seq_len("fp8") == 128
    assert deco_attention.min_seq_len("nvfp4") == 1
    assert (
        deco_attention.rescale_thresholds() == deco_attention.rescale_thresholds("fp8") == (4, 0, 2)
    )
    assert deco_attention.rescale_thresholds("nvfp4") == (4, 0, 2, 6, 8)
    num_heads = 2
    q, k, v = _random_qkv(1, 127, num_heads, device)
    with pytest.raises(ValueError, match="at least 128 tokens"):
        deco_attention.workspace_size(1, 127, num_heads, device, "fp8")
    num_bytes = deco_attention.workspace_size(1, 127, num_heads, device, "nvfp4")
    workspace = torch.empty(num_bytes, dtype=torch.uint8, device=device)
    with pytest.raises(ValueError, match="at least 128 tokens"):
        deco_attention.prepare(q, k, v, workspace)
    operands = deco_attention.prepare(q, k, v, workspace, "nvfp4")
    assert operands.pv == "nvfp4"


@pytest.mark.parametrize("v_dtype", V_DTYPES)
def test_deco_rescale_threshold_on_rising_scores(
    require_deco_kernels, monkeypatch: pytest.MonkeyPatch, v_dtype: str
) -> None:
    """Successive key tiles raise the softmax anchor, and each threshold tracks FP32 SDPA.

    Preparation gathers K and V through ``key_order``. It groups valid keys by modality, shuffles
    keys inside each modality, and keeps padded keys in the tail.
    """
    device = require_deco_kernels(v_dtype)
    batch, seq_len, heads = 1, 768, 2
    q, k, v = _random_qkv(batch, seq_len, heads, device)
    q[..., 0] += 4
    # Place rising scores in kernel tile order so each successive 128-key tile raises the anchor.
    order = deco_attention.key_order(seq_len, device)[0]
    rise = torch.empty(seq_len, dtype=k.dtype, device=device)
    rise[order] = (2 * (torch.arange(seq_len, device=device) // 128)).to(k.dtype)
    k[..., 0] += rise[None, :, None]
    ref = _sdpa(q, k, v)
    size = deco_attention.workspace_size(batch, seq_len, heads, device, v_dtype)
    workspace = torch.empty(size, dtype=torch.uint8, device=device)
    operands = deco_attention.prepare(q, k, v, workspace, v_dtype)
    default = deco_attention.attention(operands, torch.empty_like(q))
    changed = False
    for threshold in deco_attention.rescale_thresholds(v_dtype)[1:]:
        out = deco_attention.attention(operands, torch.empty_like(q), rescale_threshold=threshold)
        assert _relative_error(out, ref) < {"fp8": 0.05, "nvfp4": 0.12}[v_dtype]
        changed |= not torch.equal(out, default)
    assert changed

    # Check intra-modal key_order grouping and bit-exact parity against pre-permuted K/V.
    # Valid keys group as visual, text, then audio without mixing; padded keys stay in the tail.
    seq_len, num_heads, num_kv_heads, text_len, audio_len = 1000, 4, 2, 64, 48
    vis_len = seq_len - text_len - audio_len
    gen = torch.Generator(device=device).manual_seed(0)
    q = torch.randn(2, seq_len, num_heads, HEAD_DIM, device=device, generator=gen)
    k, v = (
        torch.randn(2, seq_len, num_kv_heads, HEAD_DIM, device=device, generator=gen)
        for _ in range(2)
    )
    shared = torch.randn(HEAD_DIM, device=device, generator=gen)
    shared /= shared.norm()
    q += 2.0 * shared
    # Dominant text sinks at the front of the sequence must land after the shuffled visual keys.
    k[:, :16] += 12.0 * shared
    q, k, v = (x.to(torch.bfloat16) for x in (q, k, v))
    key_tags = modality_tags(
        (Modality.TEXT, text_len),
        (Modality.AUDIO, audio_len),
        (Modality.VISUAL, vis_len),
        device=device,
    )
    lens = torch.tensor([seq_len, 600], dtype=torch.int32, device=device)

    perm_unmasked = deco_attention.key_order(seq_len, device, key_tags=key_tags)
    assert perm_unmasked.shape == (1, seq_len)
    u_vis = perm_unmasked[0, :vis_len].tolist()
    u_txt = perm_unmasked[0, vis_len : vis_len + text_len].tolist()
    u_aud = perm_unmasked[0, vis_len + text_len :].tolist()
    assert sorted(u_vis) == list(range(text_len + audio_len, seq_len))
    assert sorted(u_txt) == list(range(text_len))
    assert sorted(u_aud) == list(range(text_len, text_len + audio_len))
    # Each modality is randomly ordered internally (not left in caller order).
    assert u_vis != list(range(text_len + audio_len, seq_len))
    assert u_txt != list(range(text_len))
    assert u_aud != list(range(text_len, text_len + audio_len))

    perm_masked = deco_attention.key_order(seq_len, device, key_tags=key_tags, valid_kv_lens=lens)
    assert perm_masked.shape == (2, seq_len)
    assert torch.equal(perm_masked[0], perm_unmasked[0])
    assert perm_masked[1, 600:].tolist() == list(range(600, seq_len))
    m_vis_len = 600 - text_len - audio_len
    m_vis = perm_masked[1, :m_vis_len].tolist()
    m_txt = perm_masked[1, m_vis_len : m_vis_len + text_len].tolist()
    m_aud = perm_masked[1, m_vis_len + text_len : 600].tolist()
    assert sorted(m_vis) == list(range(text_len + audio_len, 600))
    assert m_txt == u_txt
    assert m_aud == u_aud

    identity = torch.arange(seq_len, dtype=torch.int32, device=device)[None].contiguous()
    for qk in deco_attention.qk_formats():
        size = deco_attention.workspace_size(2, seq_len, num_heads, device, v_dtype, qk=qk)
        workspace = torch.empty(size, dtype=torch.uint8, device=device)
        with pytest.raises(ValueError, match="perm and key_tags cannot be combined"):
            deco_attention.prepare(
                q, k, v, workspace, v_dtype, qk=qk, key_tags=key_tags, perm=identity
            )
        operands = deco_attention.prepare(
            q, k, v, workspace, v_dtype, valid_seq_lens=lens, qk=qk, key_tags=key_tags
        )
        out = deco_attention.attention(operands, torch.empty_like(q))
        index = perm_masked[:, :, None, None].long().expand_as(k)
        k_moved, v_moved = (torch.gather(x, 1, index) for x in (k, v))
        moved = deco_attention.prepare(
            q,
            k_moved,
            v_moved,
            workspace.clone(),
            v_dtype,
            valid_seq_lens=lens,
            basis=operands.basis,
            qk=qk,
            perm=identity,
        )
        assert torch.equal(out, deco_attention.attention(moved, torch.empty_like(q))), qk


def test_deco_sm120_nvfp4_split_units_merge_a_padded_half(require_deco_kernels) -> None:
    """The SM120 NVFP4 PV kernel splits the units of a long sequence into two key halves when
    they do not fill the SMs; with a valid length in the second half the merged output of the
    valid rows follows FP32 SDPA, the padded rows are zero, and a second call on the same
    workspace returns the same bits. This uses the direct kernel's separate 48/16 bases."""
    device = require_deco_kernels("nvfp4")
    seq_len, valid_seq_len, num_heads = 3200, 2049, 1
    split_plan = _split_plan("sm120.nvfp4pv")
    full_units, split_units, split_tile = split_plan(
        1, seq_len, seq_len, num_heads, num_sms(device)
    )
    # The split units are the last query tiles: the first of them starts below the valid length, and the valid
    # keys reach past the split point, so the merge of a valid query tile has two non-empty halves.
    assert split_units > 0 and full_units * 128 < valid_seq_len and split_tile * 128 < valid_seq_len
    q, k, v = _random_qkv(1, seq_len, num_heads, device, q_scale=4.0)
    lens = torch.tensor([valid_seq_len], dtype=torch.int32, device=device)
    rank = (48, 16)
    num_bytes = deco_attention.workspace_size(
        1, seq_len, num_heads, device, "nvfp4", rank, bases="separate"
    )
    workspace = torch.empty(num_bytes, dtype=torch.uint8, device=device)

    def run() -> torch.Tensor:
        operands = deco_attention.prepare(
            q, k, v, workspace, "nvfp4", rank, bases="separate", valid_seq_lens=lens
        )
        return deco_attention.attention(operands, torch.empty_like(q))

    out = run()
    assert not out[:, valid_seq_len:].any()
    tokens = slice(valid_seq_len)
    _assert_follows_the_scores(out[:, tokens], q[:, tokens], k[:, tokens], v[:, tokens])
    assert torch.equal(run(), out)


@pytest.mark.parametrize("v_dtype", V_DTYPES)
def test_deco_key_padding_mask_attends_the_tokens(
    require_deco_kernels, deco_recipe, kernel_inputs: list, v_dtype: str
) -> None:
    """With a ``key_padding_mask`` every sample attends its own tokens only and the masked rows
    come back zero. A sample whose mask excludes every row comes back zero, on the kernels and
    on a delegated call, with and without token tags, next to a sample that is served. With keys
    of another length the mask marks the keys alone, and ``kv_token_tags`` tag the keys: such a
    call runs on the kernels with the Grams of the tags of its valid keys."""
    device = require_deco_kernels(v_dtype)
    batch_size, seq_len, num_heads = 2, 1024, 3
    q, k, v = _random_qkv(batch_size, seq_len, num_heads, device, q_scale=4.0)
    attn = _backend(num_heads, deco_recipe(v_dtype))

    # The samples hold different numbers of tokens, each followed by its padding.
    lengths = torch.tensor([717, 600], device=device)
    key_padding_mask = torch.arange(seq_len, device=device) < lengths[:, None]

    out = attn.forward(q, k, v, key_padding_mask=key_padding_mask, token_tags=Modality.VISUAL)

    assert out.shape == q.shape and out.dtype == torch.bfloat16
    assert not out[~key_padding_mask].any()
    assert kernel_inputs[-1][1].tolist() == lengths.tolist()
    ref = _sdpa(q, k, v, attn_mask=key_padding_mask[:, None, None, :])
    for sample in range(batch_size):
        valid = key_padding_mask[sample]
        uniform_weights = v[sample, valid].float().mean(dim=0, keepdim=True)
        uniform_error = _relative_error(
            uniform_weights.expand_as(ref[sample, valid]), ref[sample, valid]
        )
        error = _relative_error(out[sample, valid], ref[sample, valid])
        assert error < max(0.5 * uniform_error, 0.02)

    with pytest.raises(ValueError, match="key_padding_mask"):
        attn.forward(q, k, v, key_padding_mask=key_padding_mask[:, :-1], token_tags=Modality.VISUAL)

    # Sample 0 without tokens, sample 1 with 900.
    empty_sample = torch.ones((batch_size, seq_len), dtype=torch.bool, device=device)
    empty_sample[0] = False
    empty_sample[1, 900:] = False
    token_tags = torch.zeros(seq_len, dtype=torch.int32, device=device)
    token_tags[800:] = 1
    ref = _sdpa(q[1:], k[1:], v[1:], attn_mask=empty_sample[1:, None, None, :])[0, :900]

    for kwargs in ({"token_tags": Modality.VISUAL}, {"token_tags": token_tags}):
        out = attn.forward(q, k, v, key_padding_mask=empty_sample, **kwargs)
        assert not out[0].any() and not out[1, 900:].any()
        assert torch.isfinite(out).all()
        assert _relative_error(out[1, :900], ref) < 0.2
        rows, _, grams = kernel_inputs[-1]
        if isinstance(kwargs["token_tags"], torch.Tensor):
            assert rows is None and not grams[:, 0].any()
        else:
            assert grams is None
            assert rows[1].unique().numel() == 900 and (rows[1] < 900).all()

    out = attn.forward(
        q.half(), k.half(), v.half(), key_padding_mask=empty_sample, token_tags=Modality.VISUAL
    )
    assert not out[0].any() and not out[1, 900:].any()
    assert _relative_error(out[1, :900], ref) < 2e-2

    # The mask is read on the device on every call, in inference mode as well: a write into it
    # between two calls is followed.
    with torch.inference_mode():
        inference_mask = torch.ones((batch_size, seq_len), dtype=torch.bool, device=device)
        attn.forward(q, k, v, key_padding_mask=inference_mask, token_tags=Modality.VISUAL)
        inference_mask[:, 700:] = False
        out = attn.forward(q, k, v, key_padding_mask=inference_mask, token_tags=Modality.VISUAL)
    assert torch.equal(
        out,
        attn.forward(q, k, v, key_padding_mask=inference_mask.clone(), token_tags=Modality.VISUAL),
    )

    # Keys of another length: a key mask, key tags (such as a text prefix ahead of the keys of the
    # generated tokens), query and key tags, and all three with Q/K smoothing.
    seq_len_kv = 1536
    q, k, v = _random_qkv(
        batch_size, seq_len, num_heads, device, q_scale=4.0, seq_len_kv=seq_len_kv
    )
    lengths = torch.tensor([seq_len_kv, 900], dtype=torch.int32, device=device)
    key_mask = torch.arange(seq_len_kv, device=device) < lengths[:, None]
    key_tags = (torch.arange(seq_len_kv, device=device) < 128).int()
    query_tags = (torch.arange(seq_len, device=device) % 7 == 0).int()
    # New layer: the delegated call above set the note of attn.
    attn = _backend(num_heads, deco_recipe(v_dtype))
    both_tags = {"token_tags": query_tags, "kv_token_tags": key_tags}
    for layer, kwargs in (
        (attn, {"key_padding_mask": key_mask, "token_tags": Modality.VISUAL}),
        (attn, {"token_tags": Modality.VISUAL, "kv_token_tags": key_tags}),
        (attn, both_tags),
        (attn, {"key_padding_mask": key_mask, **both_tags}),
    ):
        out = layer.forward(q, k, v, **kwargs)
        assert not layer._noted_unquantized
        rows, valid_lengths, grams = kernel_inputs[-1]
        mask = kwargs.get("key_padding_mask")
        assert valid_lengths is None if mask is None else torch.equal(valid_lengths, lengths)
        if "kv_token_tags" in kwargs:
            assert rows is None
            expected = deco_attention.modality_grams(
                q,
                k,
                None if isinstance(kwargs["token_tags"], Modality) else kwargs["token_tags"],
                mask,
                q_rows=_grams_budget(layer, seq_len, "q"),
                k_rows=_grams_budget(layer, seq_len_kv, "k"),
                visual_weight=0.7,
                kv_token_tags=key_tags,
            )
            assert torch.equal(grams, expected)
        keys = lengths.tolist() if mask is not None else [seq_len_kv] * batch_size
        for sample, n in enumerate(keys):
            one = slice(sample, sample + 1)
            _assert_follows_the_scores(out[one], q[one], k[one, :n], v[one, :n])
    with pytest.raises(ValueError, match="kv_token_tags must hold"):
        attn.forward(q, k, v, token_tags=Modality.VISUAL, kv_token_tags=key_tags[1:])

    # With kv_token_tags the mask marks the keys alone, also when the keys have the length of the
    # queries: every query row of a sample attends its valid keys.
    q, k, v = _random_qkv(batch_size, seq_len, num_heads, device, q_scale=4.0)
    lengths = torch.tensor([seq_len, 300], dtype=torch.int32, device=device)
    key_mask = torch.arange(seq_len, device=device) < lengths[:, None]
    key_tags = (torch.arange(seq_len, device=device) < 128).int()
    for kv_tags in (key_tags, Modality.TEXT):
        out = attn.forward(
            q, k, v, key_padding_mask=key_mask, token_tags=Modality.VISUAL, kv_token_tags=kv_tags
        )
        assert torch.equal(kernel_inputs[-1][1], lengths)
        delegated = attn.forward(
            q.half(),
            k.half(),
            v.half(),
            key_padding_mask=key_mask,
            token_tags=Modality.VISUAL,
            kv_token_tags=kv_tags,
        )
        for sample, n in enumerate(lengths.tolist()):
            one = slice(sample, sample + 1)
            _assert_follows_the_scores(out[one], q[one], k[one, :n], v[one, :n])
            _assert_follows_the_scores(delegated[one], q[one], k[one, :n], v[one, :n])


def _all_rows_modality_grams(
    q: torch.Tensor,
    k: torch.Tensor,
    tags: torch.Tensor,
    mask: torch.Tensor,
    *,
    visual_weight: float,
) -> torch.Tensor:
    """FP64 reference when the visual budget includes every valid visual row."""
    grams = []
    for x in (q, k):
        samples = []
        for tokens, valid in zip(x.double(), mask):
            groups = [tokens[valid & group].transpose(0, 1) for group in (tags == 0, tags > 0)]
            weights = (
                (visual_weight, 1 - visual_weight)
                if all(group.size(1) for group in groups)
                else (1.0, 1.0)
            )
            gram = tokens.new_zeros((tokens.size(1), HEAD_DIM, HEAD_DIM))
            for group, weight in zip(groups, weights):
                if group.size(1):
                    gram += (weight / group.size(1)) * (group.mT @ group)
            samples.append(gram)
        grams.append(torch.stack(samples))
    return torch.stack(grams)


def test_deco_modality_grams_reuse_kernels_across_lengths(require_deco_kernels) -> None:
    """Changing the padded length and its dependent strides reuses each layout's Gram kernel."""
    from _torch.helpers import triton_num_compiled

    device = require_deco_kernels()
    kernel = deco_attention.inputs._modality_gram_kernel

    def run(seq_len: int) -> None:
        q = torch.zeros((2, seq_len, 3, HEAD_DIM), dtype=torch.bfloat16, device=device)[:, :, :2]
        k = q.transpose(1, 2).contiguous().transpose(1, 2)
        tags = torch.arange(seq_len, device=device) % 3
        valid = torch.ones((2, seq_len), dtype=torch.bool, device=device)
        deco_attention.modality_grams(
            q, k, tags, valid, q_rows=seq_len // 2, k_rows=seq_len // 2 + 1, visual_weight=0.7
        )

    run(256)
    compiled = triton_num_compiled(kernel)
    assert compiled > 0
    for seq_len in (257, 288):
        run(seq_len)
    assert triton_num_compiled(kernel) == compiled


def test_deco_h3_visual_sampling_boundary(require_deco_kernels) -> None:
    """Each H3 sample takes its visual budget after masking, and includes all text/audio rows."""
    device = require_deco_kernels()
    seq_len, text, audio = 73512, 126, 810
    budget = seq_len // 64
    tags = torch.zeros(seq_len, device=device, dtype=torch.int32)
    tags[:text] = 1
    tags[text : text + audio] = 2
    # Zero-based rows of the 1,148th through 1,150th visual picks in the H3 L10/S4 hash order.
    last_q, last_k, next_visual = 49001, 40059, 45799
    q = torch.zeros((2, seq_len, 3, HEAD_DIM), device=device, dtype=torch.bfloat16)[:, :, :2]
    q[:, last_q, 0, 0] = 16
    q[:, last_k, 0, 0] = 32
    q[:, next_visual, 0, 0] = 64
    q[:, text - 1, 0, 1] = 16
    q[:, text + audio - 1, 0, 1] = 32
    q[:, :, 1] = 2 * q[:, :, 0]
    # Q is a projection slice; K is stored head-major and takes one additional visual token.
    k = q.transpose(1, 2).contiguous().transpose(1, 2)
    mask = torch.ones((2, seq_len), device=device, dtype=torch.bool)
    mask[1, last_q] = False
    grams = deco_attention.modality_grams(
        q, k, tags, mask, q_rows=budget, k_rows=budget + 1, visual_weight=0.7
    )
    # In sample 1 the hole moves Q's last pick to last_k, and K's to next_visual.
    expected = torch.zeros((2, 2, HEAD_DIM, HEAD_DIM), device=device)
    expected[0, 0, 0, 0] = 0.7 * 16**2 / budget
    expected[0, 1, 0, 0] = 0.7 * 32**2 / budget
    expected[1, 0, 0, 0] = 0.7 * (16**2 + 32**2) / (budget + 1)
    expected[1, 1, 0, 0] = 0.7 * (32**2 + 64**2) / (budget + 1)
    expected[:, :, 1, 1] = 0.3 * (16**2 + 32**2) / (text + audio)
    torch.testing.assert_close(grams, torch.stack((expected, 4 * expected), dim=2))


@pytest.mark.parametrize(
    "bases, visual_weight",
    [("separate", 0.0), ("shared", 1.0), ("separate", 0.25), ("shared", 0.7)],
)
def test_deco_tagged_bases_against_fp64_grams(
    require_deco_kernels, bases: str, visual_weight: float
) -> None:
    """Check a visual weight, the single-group fallback and empty samples against independent
    FP64 Grams and their leading eigenspaces."""
    device = require_deco_kernels()
    batch_size, seq_len, num_heads = 3, 384, 2
    q, k, v = _random_qkv(batch_size, seq_len, num_heads, device)
    rank = (16, 32)
    valid_lengths = torch.tensor([seq_len - 8, 64, 0], dtype=torch.int32, device=device)
    mask = torch.arange(seq_len, device=device) < valid_lengths[:, None]
    tags = torch.zeros(seq_len, dtype=torch.int32, device=device)
    tags[:64] = 1
    tags[-80:] = 2
    tags[200:210] = -1
    workspace_size = deco_attention.workspace_size(
        batch_size, seq_len, num_heads, device, "fp8", rank, bases=bases
    )
    workspace = torch.empty(workspace_size, dtype=torch.uint8, device=device)
    rotation = deco_attention.inputs.hadamard(device).double()
    terms = [(0.0, (rank[0],)), (1.0, (rank[1],))] if bases == "separate" else [(0.5, rank)]
    for modalities in (tags, torch.zeros_like(tags)):
        grams = deco_attention.modality_grams(
            q, k, modalities, mask, q_rows=seq_len, k_rows=seq_len, visual_weight=visual_weight
        )
        expected = _all_rows_modality_grams(q, k, modalities, mask, visual_weight=visual_weight)
        torch.testing.assert_close(grams.double(), expected, rtol=2e-5, atol=2e-6)

        operands = deco_attention.prepare(
            q, k, v, workspace, "fp8", rank, grams=grams, valid_seq_lens=valid_lengths, bases=bases
        )
        out = deco_attention.attention(operands, torch.empty_like(q))
        assert not out[~mask].any() and torch.isfinite(out).all()
        basis = operands.basis if isinstance(operands.basis, tuple) else (operands.basis,)
        # Only the two nonempty samples have defined principal directions.
        rotated = rotation.mT @ expected[:, :2] @ rotation
        traces = rotated.diagonal(dim1=-2, dim2=-1).sum(-1)[..., None, None]
        gaps = _basis_gaps_from_grams(list(rotated / traces), tuple(x[:2] for x in basis), terms)
        assert max(gaps) < 1e-5, gaps

    # Smoothed supplied Grams where modality-weighted s != m_safe, and empty supplied K selection (k_rows=0):
    if visual_weight in (0.25, 0.7):
        ws_sm = torch.empty(
            deco_attention.workspace_size(
                batch_size, seq_len, num_heads, device, "fp8", rank, bases=bases, qk_smoothing=True
            ),
            dtype=torch.uint8,
            device=device,
        )
        k_sm = k.clone()
        ch_off = torch.arange(1, 9, device=device, dtype=torch.bfloat16) * 5.0
        k_sm[:, :64, :, :8] += ch_off
        k_sm[:, 64:, :, :8] += 2.0
        k_sm[:, :8, :, 8:16] += 80.0
        k_sm[:, 8:, :, 8:16] -= 12.0
        grams_sm, km_sm = deco_attention.modality_grams_and_k_mean(
            q, k_sm, tags, mask, q_rows=seq_len, k_rows=seq_len, visual_weight=visual_weight
        )
        ops_sm = deco_attention.prepare(
            q,
            k_sm,
            v,
            ws_sm,
            "fp8",
            rank,
            grams=grams_sm,
            valid_seq_lens=valid_lengths,
            bases=bases,
            qk_smoothing=True,
            k_mean=km_sm,
        )
        d_q, d_k, m_safe = _decode_transform_record(ops_sm.buffers["transform"], rotation)
        assert float((km_sm[0, :, :16].double() - m_safe[0, :, :16]).abs().max()) > 4.0
        # Construct exact FP64 centered-and-scaled reference Grams directly from token rows.
        k_centered = (k_sm.double() - m_safe[:, None]) * d_k[:, None]
        q_scaled = q.double() * d_q[:, None]
        exp_sm = torch.zeros_like(expected[:, :2])
        for b_idx in range(2):
            valid_b = mask[b_idx]
            vis_b = valid_b & (tags == 0)
            txt_b = valid_b & (tags > 0)
            for op_idx, x_op in enumerate((q_scaled[b_idx], k_centered[b_idx])):
                if int(vis_b.sum()) and int(txt_b.sum()):
                    gv = torch.einsum("shc,shd->hcd", x_op[vis_b], x_op[vis_b]) / int(vis_b.sum())
                    gt = torch.einsum("shc,shd->hcd", x_op[txt_b], x_op[txt_b]) / int(txt_b.sum())
                    exp_sm[op_idx, b_idx] = visual_weight * gv + (1.0 - visual_weight) * gt
                else:
                    exp_sm[op_idx, b_idx] = torch.einsum(
                        "shc,shd->hcd", x_op[valid_b], x_op[valid_b]
                    ) / int(valid_b.sum())
        rot_sm = rotation.mT @ exp_sm @ rotation
        tr_sm = rot_sm.diagonal(dim1=-2, dim2=-1).sum(-1)[..., None, None]
        basis_sm = ops_sm.basis if isinstance(ops_sm.basis, tuple) else (ops_sm.basis,)
        gaps_sm = _basis_gaps_from_grams(
            list(rot_sm / tr_sm), tuple(x[:2] for x in basis_sm), terms
        )
        assert max(gaps_sm) < 2e-4, gaps_sm

        # Empty supplied K selection (all-visual tags with k_rows=0) on nonzero constant K must keep Gk == 0.
        if bases == "shared":
            all_vis = torch.zeros_like(tags)
            k_const = torch.full_like(k, 5.0)
            k_const[..., 0] = 17.0
            grams_empty_k, km_empty_k = deco_attention.modality_grams_and_k_mean(
                q, k_const, all_vis, mask, q_rows=seq_len, k_rows=0, visual_weight=visual_weight
            )
            ops_empty_k = deco_attention.prepare(
                q,
                k_const,
                v,
                ws_sm,
                "fp8",
                rank,
                grams=grams_empty_k,
                valid_seq_lens=valid_lengths,
                bases="shared",
                qk_smoothing=True,
                k_mean=km_empty_k,
            )
            d_q_z, _, _ = _decode_transform_record(ops_empty_k.buffers["transform"], rotation)
            q_z = q.double() * d_q_z[:, None]
            exp_q_only = torch.stack(
                [
                    torch.einsum("shc,shd->hcd", q_z[b_idx, mask[b_idx]], q_z[b_idx, mask[b_idx]])
                    / int(mask[b_idx].sum())
                    for b_idx in range(2)
                ]
            )
            rot_q = rotation.mT @ exp_q_only @ rotation
            tr_q = rot_q.diagonal(dim1=-2, dim2=-1).sum(-1)[..., None, None]
            gaps_z = _basis_gaps_from_grams(
                [rot_q / tr_q, torch.zeros_like(rot_q)], (ops_empty_k.basis[:2],), [(1.0, rank)]
            )
            assert max(gaps_z) < 2e-4, gaps_z


def test_deco_key_tags_of_another_length(require_deco_kernels) -> None:
    """kv_token_tags give the keys of another length tags and a draw of their own: with budgets that
    take every row, the Grams and the K mean match FP64 ones of each operand over its own tags."""
    device = require_deco_kernels()
    batch_size, seq_len, seq_len_kv, num_heads = 2, 384, 640, 4
    q, k, _ = _random_qkv(batch_size, seq_len, num_heads, device, seq_len_kv=seq_len_kv)
    k = k[:, :, ::2].contiguous()  # grouped K/V heads
    key_tags = torch.zeros(seq_len_kv, dtype=torch.int32, device=device)
    key_tags[:100] = 1
    key_tags[300:310] = -1
    query_tags = (torch.arange(seq_len, device=device) % 5 == 0).int()
    every_query = torch.ones((batch_size, seq_len), dtype=torch.bool, device=device)
    every_key = torch.ones((batch_size, seq_len_kv), dtype=torch.bool, device=device)
    repeated = k.repeat_interleave(2, dim=2)
    for tags in (None, query_tags):
        grams, k_mean = deco_attention.modality_grams_and_k_mean(
            q,
            k,
            tags,
            None,
            q_rows=seq_len,
            k_rows=seq_len_kv,
            visual_weight=0.7,
            kv_token_tags=key_tags,
        )
        q_tags = torch.zeros_like(query_tags) if tags is None else tags
        expected = torch.stack(
            (
                _all_rows_modality_grams(q, q, q_tags, every_query, visual_weight=0.7)[0],
                _all_rows_modality_grams(
                    repeated, repeated, key_tags, every_key, visual_weight=0.7
                )[1],
            )
        )
        torch.testing.assert_close(grams.double(), expected, rtol=2e-5, atol=2e-6)
        assert torch.equal(
            grams,
            deco_attention.modality_grams(
                q,
                k,
                tags,
                None,
                q_rows=seq_len,
                k_rows=seq_len_kv,
                visual_weight=0.7,
                kv_token_tags=key_tags,
            ),
        )
        # FP64 reference on the repeated heads: the visual keys weigh 0.7 and the text keys 0.3.
        visual, text = (
            repeated.double()[:, rows].mean(dim=1) for rows in (key_tags == 0, key_tags > 0)
        )
        expected_mean = 0.7 * visual + 0.3 * text
        torch.testing.assert_close(k_mean.double(), expected_mean, rtol=2e-5, atol=2e-6)
    with pytest.raises(ValueError, match="SK == SQ without kv_token_tags"):
        deco_attention.modality_grams(q, k, query_tags, None, q_rows=1, k_rows=1, visual_weight=0.7)
    with pytest.raises(ValueError, match="the valid keys"):
        deco_attention.modality_grams(
            q, k, None, every_query, q_rows=1, k_rows=1, visual_weight=0.7, kv_token_tags=key_tags
        )
    with pytest.raises(ValueError, match="kv_token_tags must hold"):
        deco_attention.modality_grams(
            q, k, None, None, q_rows=1, k_rows=1, visual_weight=0.7, kv_token_tags=key_tags[1:]
        )


def test_deco_cross_mask(require_deco_kernels, deco_recipe, kernel_calls: list) -> None:
    """A key mask never drops queries. Masked NaNs and empty samples produce no NaNs."""
    device = require_deco_kernels()
    attn = DeCoAttention(num_heads=2, quant_attention_config=deco_recipe(), is_cross_attention=True)
    q, k, v = _random_qkv(3, 256, 2, device)
    pos = torch.arange(256, device=device)
    mask = torch.stack((pos < 128, pos % 2 == 0, pos < 0))
    ref = _sdpa(q[:2], k[:2], v[:2], attn_mask=mask[:2, None, None, :])
    k, v = (x.masked_fill(~mask[:, :, None, None], float("nan")) for x in (k, v))
    out = attn.forward(
        q, k, v, key_padding_mask=mask, token_tags=Modality.VISUAL, kv_token_tags=Modality.VISUAL
    )
    assert _relative_error(out[:2], ref) < 2e-2
    assert not out[2].any()
    assert not kernel_calls


def test_deco_cross_query_tags(require_deco_kernels, deco_recipe, kernel_inputs: list) -> None:
    """Query tags alone leave keys uniform. Packed self-attention shares token_tags."""
    device = require_deco_kernels()
    attn = _backend(2, deco_recipe())
    q, k, v = _random_qkv(1, 256, 2, device, seq_len_kv=384, q_scale=4.0)
    tags = (torch.arange(256, device=device) % 5 == 0).int()
    cross = DeCoAttention(
        num_heads=2, quant_attention_config=deco_recipe(), is_cross_attention=True
    )
    with pytest.raises(ValueError, match="token_tags must hold"):
        attn.forward(q, k, v, token_tags=tags[1:], kv_token_tags=Modality.VISUAL)
    mask = (torch.arange(384, device=device) < 151)[None]
    for layer, sk, prefix in ((cross, 256, None), (attn, 384, mask)):
        out = layer.forward(
            q,
            k[:, :sk],
            v[:, :sk],
            key_padding_mask=prefix,
            token_tags=tags,
            kv_token_tags=Modality.VISUAL,
        )
        n = sk if prefix is None else 151
        _assert_follows_the_scores(out, q, k[:, :n], v[:, :n])
        _, lengths, grams = kernel_inputs[-1]
        assert lengths is None if prefix is None else torch.equal(lengths, prefix.sum(1))
        keys = k[:, :n].double().transpose(1, 2)
        torch.testing.assert_close(grams[1].double(), keys.mT @ keys / n, rtol=2e-5, atol=2e-6)
    attn.forward(q, k[:, :256], v[:, :256], token_tags=tags)
    packed = kernel_inputs[-1][2]
    torch.testing.assert_close(grams[0], packed[0])
    assert not torch.equal(grams[1], packed[1])


@pytest.mark.parametrize("v_dtype", V_DTYPES)
def test_deco_cuda_graph_with_a_key_padding_mask(
    require_deco_kernels,
    deco_recipe,
    kernel_inputs: list,
    monkeypatch: pytest.MonkeyPatch,
    v_dtype: str,
) -> None:
    """A replay recomputes the weighted bases for changed Q/K, modality tags and padding, and
    layers sharing tags/mask inside one captured graph reuse a single key_order and prefix_lengths."""
    device = require_deco_kernels(v_dtype)
    batch_size, seq_len, num_heads = 2, 2048, 2
    attn = _backend(num_heads, deco_recipe(v_dtype))
    attn2 = _backend(num_heads, deco_recipe(v_dtype))
    q, k, v = _random_qkv(batch_size, seq_len, num_heads, device)
    q2, k2, v2 = _random_qkv(batch_size, seq_len, num_heads, device, seed=3)
    token_tags = torch.zeros(seq_len, dtype=torch.int32, device=device)
    token_tags[1800:] = 1
    lengths = torch.tensor([[2000], [1850]], device=device)
    positions = torch.arange(seq_len, device=device)
    key_padding_mask = positions < lengths

    attn.forward(q, k, v, token_tags=token_tags.clone(), key_padding_mask=key_padding_mask.clone())
    rows, _, grams = kernel_inputs[-1]
    assert rows is None and grams.shape == (2, batch_size, num_heads, HEAD_DIM, HEAD_DIM)

    captured_perms: list[torch.Tensor] = []
    captured_lens: list[torch.Tensor] = []
    orig_prepare = deco_attention.prepare

    def spy_prepare(*args, **kwargs):
        captured_perms.append(kwargs["perm"])
        captured_lens.append(kwargs["valid_seq_lens"])
        return orig_prepare(*args, **kwargs)

    graph = torch.cuda.CUDAGraph()
    with monkeypatch.context() as mp:
        mp.setattr(deco_attention, "prepare", spy_prepare)
        with torch.cuda.graph(graph):
            graph_out = attn.forward(
                q, k, v, token_tags=token_tags, key_padding_mask=key_padding_mask
            )
            graph_out2 = attn2.forward(
                q2, k2, v2, token_tags=token_tags, key_padding_mask=key_padding_mask
            )
    assert len(captured_perms) == 2
    assert captured_perms[0] is captured_perms[1]
    assert captured_lens[0] is captured_lens[1]
    captured_grams = kernel_inputs[-2][2]

    new_q, new_k, new_v = _random_qkv(batch_size, seq_len, num_heads, device, seed=1)
    new_q2, new_k2, new_v2 = _random_qkv(batch_size, seq_len, num_heads, device, seed=4)
    audio_first = torch.zeros_like(token_tags)
    audio_first[:300] = 2
    for new_mask, new_tags in (
        (key_padding_mask.clone(), token_tags.clone()),
        (positions < lengths - 700, token_tags.clone()),
        (torch.ones_like(key_padding_mask), audio_first),
    ):
        expected = attn.forward(
            new_q, new_k, new_v, token_tags=new_tags, key_padding_mask=new_mask
        ).clone()
        expected_grams = kernel_inputs[-1][2]
        expected2 = attn2.forward(
            new_q2, new_k2, new_v2, token_tags=new_tags, key_padding_mask=new_mask
        ).clone()
        q.copy_(new_q)
        k.copy_(new_k)
        v.copy_(new_v)
        q2.copy_(new_q2)
        k2.copy_(new_k2)
        v2.copy_(new_v2)
        key_padding_mask.copy_(new_mask)
        token_tags.copy_(new_tags)
        graph_out.fill_(float("nan"))
        graph_out2.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(graph_out, expected)
        assert torch.equal(graph_out2, expected2)
        assert torch.equal(captured_grams, expected_grams)


@pytest.mark.parametrize("v_dtype", V_DTYPES)
def test_deco_cuda_graph(require_deco_kernels, v_dtype: str) -> None:
    """A forward is captured after an eager forward of its shape and replays onto new inputs,
    also after eager forwards of other shapes and other token tags. A sequence length first met
    under capture is rejected with a clear error."""
    device = require_deco_kernels(v_dtype)
    batch_size, seq_len, num_heads = 1, 384, 2
    attn = _backend(num_heads, DeCoQuantAttentionConfig(v_dtype=v_dtype))
    q, k, v = _random_qkv(batch_size, seq_len, num_heads, device)
    token_tags = torch.zeros(seq_len, dtype=torch.int32, device=device)
    token_tags[:64] = 1

    attn.forward(q, k, v, token_tags=token_tags)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_out = attn.forward(q, k, v, token_tags=token_tags)

    for other_len in (128, 1024, 256, 512, 640, 768):
        other_tags = torch.zeros(other_len, dtype=torch.int32, device=device)
        other_tags[:64] = 1
        attn.forward(*_random_qkv(batch_size, other_len, num_heads, device), token_tags=other_tags)
    new_q, new_k, new_v = _random_qkv(batch_size, seq_len, num_heads, device, seed=1)
    expected = attn.forward(new_q, new_k, new_v, token_tags=token_tags).clone()
    q.copy_(new_q)
    k.copy_(new_k)
    v.copy_(new_v)
    graph_out.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(graph_out, expected)

    # The preparation builds its inputs for a sequence length on first use, outside capture.
    unseen_len = next(_UNSEEN_LENGTHS)
    unseen = _random_qkv(batch_size, unseen_len, num_heads, device)
    num_bytes = deco_attention.workspace_size(batch_size, unseen_len, num_heads, device, v_dtype)
    workspace = torch.empty(num_bytes, dtype=torch.uint8, device=device)
    with pytest.raises(RuntimeError, match="eagerly once before capturing"):
        with torch.cuda.graph(torch.cuda.CUDAGraph()):
            deco_attention.prepare(*unseen, workspace, v_dtype)


def test_deco_mxfp8_qk_and_wide_nvfp4(require_deco_kernels) -> None:
    """MXFP8 QK (0/0, 16/16, 32/32, 16/32), 256-channel NVFP4 (64/64), separate bases, and fused
    qk_smoothing honor prefix masks, NaN padding, multicast main launches, zero/far-anchor blocks,
    monotonic compensation accuracy, and CUDA graph capture on SM100/SM103/SM107 GPUs."""
    from unittest.mock import patch

    from tensorrt_llm._torch.visual_gen.cute_dsl_kernels.blackwell.deco_attention.tcgen05.fp8pv import (
        launch as fp8pv_launch,
    )
    from tensorrt_llm.visual_gen.args import _DECO_MAX_COMPENSATION_CHANNELS

    device = require_deco_kernels("fp8")
    if torch.cuda.get_device_capability(device) not in {(10, 0), (10, 3), (10, 7)}:
        pytest.skip("MXFP8 QK and 256-channel NVFP4 require SM100/SM103/SM107.")
    assert "mxfp8" in deco_backend.supported_qk_dtypes()
    for qk_fmt in deco_attention.qk_formats():
        assert _DECO_MAX_COMPENSATION_CHANNELS[qk_fmt] == deco_attention.max_comp_channels(qk_fmt)
    assert deco_attention.max_comp_channels(None) == deco_attention.max_comp_channels("nvfp4")
    with pytest.raises(ValueError, match="unsupported QK format"):
        deco_attention.rank_pair(None, qk="MXFP8")

    # 1. Direct numerical contract of modality_k_mean (0.7 visual / 0.3 nonvisual, sole group, empty).
    km_k = torch.empty((3, 128, 2, 128), dtype=torch.bfloat16, device=device)
    km_k[:, :64] = 2.0
    km_k[:, 64:] = 10.0
    km_tags = torch.zeros(128, dtype=torch.int64, device=device)
    km_tags[64:] = 1
    km_mask = torch.zeros((3, 128), dtype=torch.bool, device=device)
    km_mask[0, :] = True  # mixed visual + nonvisual -> 0.7 * 2 + 0.3 * 10 = 4.4
    km_mask[1, :64] = True  # visual-only -> 2.0
    # sample 2: fully masked -> 0.0
    km_out = deco_attention.modality_k_mean(km_k, km_tags, km_mask, k_rows=64)
    torch.testing.assert_close(km_out[0], torch.full_like(km_out[0], 4.4), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(km_out[1], torch.full_like(km_out[1], 2.0), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(km_out[2], torch.zeros_like(km_out[2]), rtol=0.0, atol=0.0)
    # Grouped k: head h of the result is head h // 2 of k.
    km_grouped = deco_attention.modality_k_mean(km_k, km_tags, km_mask, k_rows=64, heads=4)
    torch.testing.assert_close(km_grouped, km_out.repeat_interleave(2, dim=1), rtol=0.0, atol=0.0)
    with pytest.raises(ValueError, match="heads must be a positive multiple"):
        deco_attention.modality_k_mean(km_k, km_tags, km_mask, k_rows=64, heads=3)

    # 2. Host check: k_mean overlapping workspace is rejected.
    num_heads = 2
    q, k, v = _random_qkv(2, 1032, num_heads, device, q_scale=4.0)
    ws_sm = torch.empty(
        deco_attention.workspace_size(
            2, 1032, num_heads, device, "fp8", (16, 16), qk="mxfp8", qk_smoothing=True
        ),
        dtype=torch.uint8,
        device=device,
    )
    grams_tmp = deco_attention.modality_grams(
        q,
        k,
        torch.zeros(1032, dtype=torch.int64, device=device),
        None,
        q_rows=128,
        k_rows=128,
        visual_weight=0.7,
    )
    k_mean_alias = ws_sm[: 2 * num_heads * 128 * 4].view(torch.float32).view(2, num_heads, 128)
    for bad_k_mean, match in (
        (None, "qk_smoothing with grams requires k_mean"),
        (
            torch.zeros((2, num_heads, 128), dtype=torch.bfloat16, device=device),
            "qk_smoothing with grams requires k_mean",
        ),
        (
            torch.zeros((2, num_heads + 1, 128), dtype=torch.float32, device=device),
            "qk_smoothing with grams requires k_mean",
        ),
        (k_mean_alias, "k_mean overlaps the preparation workspace"),
    ):
        with pytest.raises(ValueError, match=match):
            deco_attention.prepare(
                q,
                k,
                v,
                ws_sm,
                "fp8",
                (16, 16),
                grams=grams_tmp,
                qk="mxfp8",
                qk_smoothing=True,
                k_mean=bad_k_mean,
            )

    # 3. Monotonic compensation accuracy across both batch elements with NaN-filled padded tails.
    lens = (800, 960)
    mask = (
        torch.arange(q.shape[1], device=device)[None] < torch.tensor(lens, device=device)[:, None]
    )
    k_nan, v_nan = k.clone(), v.clone()
    k_nan[~mask] = float("nan")
    v_nan[~mask] = float("nan")
    refs = [
        torch.nn.functional.scaled_dot_product_attention(
            q[b : b + 1, :n].transpose(1, 2).float(),
            k[b : b + 1, :n].transpose(1, 2).float(),
            v[b : b + 1, :n].transpose(1, 2).float(),
        ).transpose(1, 2)
        for b, n in enumerate(lens)
    ]

    def _rel_errs(out: torch.Tensor) -> tuple[float, float]:
        assert torch.equal(out[0, lens[0] :], torch.zeros_like(out[0, lens[0] :]))
        assert torch.equal(out[1, lens[1] :], torch.zeros_like(out[1, lens[1] :]))
        return tuple(
            float((out[b : b + 1, :n].float() - refs[b]).norm() / refs[b].norm())
            for b, n in enumerate(lens)
        )

    errs_by_cfg = {}
    for qk_dtype, rank in (
        ("nvfp4", (32, 32)),
        ("nvfp4", (64, 64)),
        ("mxfp8", (0, 0)),
        ("mxfp8", (16, 16)),
        ("mxfp8", (32, 32)),
        ("mxfp8", (16, 32)),
    ):
        recipe = DeCoQuantAttentionConfig(
            qk_dtype=qk_dtype, v_dtype="fp8", q_channels=rank[0], k_channels=rank[1]
        )
        out = _backend(num_heads, recipe).forward(
            q, k_nan, v_nan, key_padding_mask=mask, token_tags=Modality.VISUAL
        )
        errs_by_cfg[(qk_dtype, rank)] = _rel_errs(out)
    # Every compensated MXFP8 rank beats uncompensated MXFP8 (0, 0), NVFP4 (64, 64) beats (32, 32),
    # and every configuration stays within a tight absolute tolerance against FP32 SDPA on both samples.
    abs_limits = {
        ("nvfp4", (32, 32)): 0.14,
        ("nvfp4", (64, 64)): 0.12,
        ("mxfp8", (0, 0)): 0.06,
        ("mxfp8", (16, 16)): 0.05,
        ("mxfp8", (32, 32)): 0.05,
        ("mxfp8", (16, 32)): 0.05,
    }
    for b in range(2):
        for cfg, limit in abs_limits.items():
            assert errs_by_cfg[cfg][b] < limit, f"b={b} {cfg}: {errs_by_cfg[cfg][b]} >= {limit}"
        assert errs_by_cfg[("nvfp4", (64, 64))][b] < errs_by_cfg[("nvfp4", (32, 32))][b]
        for rank in ((16, 16), (32, 32), (16, 32)):
            assert errs_by_cfg[("mxfp8", rank)][b] < errs_by_cfg[("mxfp8", (0, 0))][b]

    # Verify Operands.qk == "mxfp8" directly and capture CUDA Graph.
    ws_mx = torch.empty(
        deco_attention.workspace_size(2, 1032, num_heads, device, "fp8", (16, 16), qk="mxfp8"),
        dtype=torch.uint8,
        device=device,
    )
    ops_mx = deco_attention.prepare(q, k_nan, v_nan, ws_mx, "fp8", (16, 16), qk="mxfp8")
    assert ops_mx.qk == "mxfp8"
    recipe = DeCoQuantAttentionConfig(qk_dtype="mxfp8", v_dtype="fp8", q_channels=16, k_channels=16)
    attn = _backend(num_heads, recipe)
    eager = attn.forward(q, k_nan, v_nan, key_padding_mask=mask, token_tags=Modality.VISUAL)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = attn.forward(q, k_nan, v_nan, key_padding_mask=mask, token_tags=Modality.VISUAL)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(eager, captured)

    # 4. Main-launch + cluster_m=2 multicast for MXFP8 (16, 16) and NVFP4 (64, 64).
    sm_count = torch.cuda.get_device_properties(device).multi_processor_count
    mc_b, mc_s, mc_h = 1, 512, max(2, ((sm_count + 3) // 4) * 2)
    _, n_full, _ = fp8pv_launch.split_plan(mc_s, mc_s, mc_h, mc_b, sm_count)
    assert n_full > 0 and n_full % 2 == 0 and min(sm_count, n_full) % 2 == 0
    assert ((mc_s + 255) // 256) % 2 == 0
    q_mc, k_mc, v_mc = _random_qkv(mc_b, mc_s, mc_h, device, q_scale=4.0, seed=3)
    ref_mc = torch.nn.functional.scaled_dot_product_attention(
        q_mc.transpose(1, 2).float(), k_mc.transpose(1, 2).float(), v_mc.transpose(1, 2).float()
    ).transpose(1, 2)
    for qk_dtype, rank, limit in (("mxfp8", (16, 16), 0.06), ("nvfp4", (64, 64), 0.12)):
        ws_mc = torch.empty(
            deco_attention.workspace_size(mc_b, mc_s, mc_h, device, "fp8", rank, qk=qk_dtype),
            dtype=torch.uint8,
            device=device,
        )
        o_mc = torch.empty_like(q_mc)
        deco_attention.attention(
            deco_attention.prepare(q_mc, k_mc, v_mc, ws_mc, "fp8", rank, qk=qk_dtype), o_mc
        )
        for q_tile in (slice(0, 256), slice(256, 512)):
            err = float(
                (o_mc[:, q_tile].float() - ref_mc[:, q_tile]).norm() / ref_mc[:, q_tile].norm()
            )
            assert err < limit, f"cluster_m=2 {qk_dtype} {rank} tile {q_tile}: {err}"

    # 5. Edge blocks on MXFP8: all-zero Q, far-anchor constant Q = K = 8192, and a two-tile
    # mid-range anchor test (67,108,880 vs 67,108,888 in [2^26, 2^27) with V = 1 vs 0) whose
    # exact weight is 1/257 with FAR_ANCHOR_LOG2 = 2^16 and would be 1/17 with a 2^27 limit.
    v_nc = (torch.randn((1, 512, 2, 128), device=device) + 1.0).bfloat16()
    v_unif = v_nc.float().mean(dim=1, keepdim=True).expand_as(v_nc)
    ws_edge = torch.empty(
        deco_attention.workspace_size(1, 512, 2, device, "fp8", (0, 0), qk="mxfp8"),
        dtype=torch.uint8,
        device=device,
    )
    for q_edge, k_edge in (
        (torch.zeros_like(v_nc), torch.randn_like(v_nc)),
        (torch.full_like(v_nc, 8192.0), torch.full_like(v_nc, 8192.0)),
    ):
        o_edge = torch.empty_like(v_nc)
        deco_attention.attention(
            deco_attention.prepare(q_edge, k_edge, v_nc, ws_edge, "fp8", (0, 0), qk="mxfp8"), o_edge
        )
        assert torch.isfinite(o_edge).all()
        assert float((o_edge.float() - v_unif).norm() / v_unif.norm()) < 0.02

    from tensorrt_llm._torch.visual_gen.cute_dsl_kernels.blackwell.deco_attention.inputs import (
        hadamard,
    )

    h128 = hadamard(device).float()
    u_even = (h128[:, 0] + h128[:, 1]) * 0.5
    u_odd = (h128[:, 32] - h128[:, 33]) * 0.5
    q_m6 = (
        (4096.0 * u_even + 1.0 * u_odd)
        .view(1, 1, 1, 128)
        .expand(1, 256, 1, 128)
        .contiguous()
        .bfloat16()
    )
    # Place the two constant-score tiles in kernel tile order so tile 0 has V=1 and tile 1 jumps.
    order_m6 = deco_attention.key_order(256, device)[0]
    k_m6 = torch.empty((1, 256, 1, 128), device=device, dtype=torch.bfloat16)
    k_m6[:, order_m6[:128]] = (2048.0 * u_even + 2.0 * u_odd).bfloat16()
    k_m6[:, order_m6[128:]] = (2048.0 * u_even + 3.0 * u_odd).bfloat16()
    v_m6 = torch.zeros((1, 256, 1, 128), device=device, dtype=torch.bfloat16)
    v_m6[:, order_m6[:128]] = 1.0
    o_m6 = torch.empty_like(v_m6)
    deco_attention.attention(
        deco_attention.prepare(q_m6, k_m6, v_m6, ws_edge, "fp8", (0, 0), qk="mxfp8"), o_m6
    )
    assert torch.isfinite(o_m6).all()
    assert abs(float(o_m6.float().mean()) - 1.0 / 257.0) < 1e-3

    # 6. Fused qk_smoothing + separate bases: both tagged (mixed-modality sample 1) and untagged
    # (unequal Q/K Gram sample rates, plus uncompensated rank (0, 0)), including CUDA graph capture.
    q_out = q.clone()
    k_out = k.clone()
    q_out[..., 51] *= 0.02
    k_out[..., 51] = k_out[..., 51] * 8.0 + 120.0
    refs_out = [
        torch.nn.functional.scaled_dot_product_attention(
            q_out[b : b + 1, :n].transpose(1, 2).float(),
            k_out[b : b + 1, :n].transpose(1, 2).float(),
            v[b : b + 1, :n].transpose(1, 2).float(),
        ).transpose(1, 2)
        for b, n in enumerate(lens)
    ]
    tags = torch.zeros(q.shape[1], dtype=torch.int64, device=device)
    tags[-128:] = (
        1  # spans tokens 904..1031: sample 0 (0..799) visual-only, sample 1 (0..959) mixed
    )
    sm_limits = {
        ("mxfp8", (0, 0)): 0.06,
        ("mxfp8", (16, 16)): 0.05,
    }
    for qk_dtype, rank, basis_kind in (
        ("mxfp8", (0, 0), "shared"),
        ("mxfp8", (16, 16), "separate"),
    ):
        cfg_on = DeCoQuantAttentionConfig(
            qk_dtype=qk_dtype,
            v_dtype="fp8",
            q_channels=rank[0],
            k_channels=rank[1],
            basis=basis_kind,
        )
        out_off = deco_attention.run_attention(
            q_out,
            k_out,
            v,
            pv="fp8",
            qk=qk_dtype,
            rank=rank,
            bases=basis_kind,
            qk_smoothing=False,
            key_padding_mask=mask,
            token_tags=tags,
        )
        attn_on = _backend(num_heads, cfg_on)
        out_on = attn_on.forward(q_out, k_out, v, key_padding_mask=mask, token_tags=tags)
        sm_limit = sm_limits[(qk_dtype, rank)]
        for b, n in enumerate(lens):
            assert torch.equal(out_on[b, n:], torch.zeros_like(out_on[b, n:]))
            err_off = float(
                (out_off[b : b + 1, :n].float() - refs_out[b]).norm() / refs_out[b].norm()
            )
            err_on = float(
                (out_on[b : b + 1, :n].float() - refs_out[b]).norm() / refs_out[b].norm()
            )
            assert err_on < 0.5 * err_off, (
                f"b={b} {qk_dtype} {rank} {basis_kind}: {err_off} -> {err_on}"
            )
            assert err_on < sm_limit, (
                f"b={b} {qk_dtype} {rank} {basis_kind}: {err_on} >= {sm_limit}"
            )
        if qk_dtype == "mxfp8" and rank == (16, 16):
            torch.cuda.synchronize()
            g_sm = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_sm):
                cap_sm = attn_on.forward(q_out, k_out, v, key_padding_mask=mask, token_tags=tags)
            g_sm.replay()
            torch.cuda.synchronize()
            assert torch.equal(out_on, cap_sm)

    # Untagged qk_smoothing with unequal Q/K Gram sample rates at (16, 16) and uncompensated (0, 0).
    for rank in ((0, 0), (16, 16)):
        cfg_ut_on = DeCoQuantAttentionConfig(
            qk_dtype="mxfp8",
            v_dtype="fp8",
            q_channels=rank[0],
            k_channels=rank[1],
            q_sample_rate=0.5,
            k_sample_rate=1.0,
        )
        out_ut_off = deco_attention.run_attention(
            q_out,
            k_out,
            v,
            pv="fp8",
            qk="mxfp8",
            rank=rank,
            q_sample_rate=0.5,
            k_sample_rate=1.0,
            qk_smoothing=False,
            key_padding_mask=mask,
        )
        with patch.object(deco_attention, "prepare", wraps=deco_attention.prepare) as spy_prep:
            out_ut_on = _backend(num_heads, cfg_ut_on).forward(
                q_out, k_out, v, key_padding_mask=mask, token_tags=Modality.VISUAL
            )
        assert spy_prep.call_args.kwargs["grams"] is None
        if rank == (0, 0):
            assert spy_prep.call_args.kwargs["rows"] is None
        else:
            assert isinstance(spy_prep.call_args.kwargs["rows"], tuple)
        sm_limit = sm_limits[("mxfp8", rank)]
        for b, n in enumerate(lens):
            err_off = float(
                (out_ut_off[b : b + 1, :n].float() - refs_out[b]).norm() / refs_out[b].norm()
            )
            err_on = float(
                (out_ut_on[b : b + 1, :n].float() - refs_out[b]).norm() / refs_out[b].norm()
            )
            assert err_on < 0.5 * err_off, f"untagged b={b} rank={rank}: {err_off} -> {err_on}"
            assert err_on < sm_limit, f"untagged b={b} rank={rank}: {err_on} >= {sm_limit}"


def test_deco_qk_smoothing_and_separate_bases_all_gpus(require_deco_kernels) -> None:
    """Fused qk_smoothing and separate bases work on every supported DeCo GPU family (SM100/103/107
    and SM120) across all offered PV formats, rank (0, 0) and compensated, tagged, untagged,
    unmasked tail (S % 128 != 0), and constant-offset K channel."""
    device = require_deco_kernels("fp8")
    num_heads = 2
    q, k, v = _random_qkv(2, 1032, num_heads, device, q_scale=2.0)
    q[..., 51] *= 0.02
    k[..., 51] = k[..., 51] * 8.0 + 120.0
    # Near-constant large-offset K channel to guard against negative FP32 diagonal cancellation.
    k[..., 7] = 120.5
    lens = (800, 960)
    mask = (
        torch.arange(q.shape[1], device=device)[None] < torch.tensor(lens, device=device)[:, None]
    )
    tags = torch.zeros(q.shape[1], dtype=torch.int64, device=device)
    tags[-128:] = 1
    refs = [
        torch.nn.functional.scaled_dot_product_attention(
            q[b : b + 1, :n].transpose(1, 2).float(),
            k[b : b + 1, :n].transpose(1, 2).float(),
            v[b : b + 1, :n].transpose(1, 2).float(),
        ).transpose(1, 2)
        for b, n in enumerate(lens)
    ]
    ref_full = torch.nn.functional.scaled_dot_product_attention(
        q.transpose(1, 2).float(), k.transpose(1, 2).float(), v.transpose(1, 2).float()
    ).transpose(1, 2)
    for v_dtype in deco_backend.supported_v_dtypes():
        for rank, basis_kind, use_tags, use_mask in (
            ((0, 0), "shared", False, True),
            ((32, 32), "separate", True, True),
            ((32, 32), "separate", False, True),
            ((32, 32), "separate", False, False),
        ):
            cfg_on = DeCoQuantAttentionConfig(
                v_dtype=v_dtype,
                q_channels=rank[0],
                k_channels=rank[1],
                basis=basis_kind,
            )
            kw = dict(
                key_padding_mask=mask if use_mask else None,
                token_tags=tags if use_tags else Modality.VISUAL,
            )
            out_off = deco_attention.run_attention(
                q,
                k,
                v,
                pv=v_dtype,
                rank=rank,
                bases=basis_kind,
                qk_smoothing=False,
                key_padding_mask=mask if use_mask else None,
                token_tags=tags if use_tags else None,
            )
            out_on = _backend(num_heads, cfg_on).forward(q, k, v, **kw)
            abs_limit = 0.22 if v_dtype == "nvfp4" else (0.15 if rank == (0, 0) else 0.11)
            if use_mask:
                for b, n in enumerate(lens):
                    assert torch.equal(out_on[b, n:], torch.zeros_like(out_on[b, n:]))
                    err_off = float(
                        (out_off[b : b + 1, :n].float() - refs[b]).norm() / refs[b].norm()
                    )
                    err_on = float(
                        (out_on[b : b + 1, :n].float() - refs[b]).norm() / refs[b].norm()
                    )
                    assert err_on < 0.5 * err_off, (
                        f"{v_dtype} {rank} {basis_kind} tags={use_tags}: {err_off}->{err_on}"
                    )
                    assert err_on < abs_limit, (
                        f"{v_dtype} {rank} {basis_kind} tags={use_tags}: {err_on} >= {abs_limit}"
                    )
            else:
                err_off = float((out_off.float() - ref_full).norm() / ref_full.norm())
                err_on = float((out_on.float() - ref_full).norm() / ref_full.norm())
                assert err_on < 0.5 * err_off, f"unmasked {v_dtype} {rank}: {err_off}->{err_on}"
                assert err_on < abs_limit, f"unmasked {v_dtype} {rank}: {err_on} >= {abs_limit}"

    # Multi-channel constant-offset K covariance guard: with 64 constant BF16 channels at 241.0 and
    # 64 unit-variance channels, separate-basis Gk must place zero energy on the constant channels.
    from tensorrt_llm._torch.visual_gen.cute_dsl_kernels.blackwell.deco_attention.inputs import (
        hadamard,
    )

    s_const = 1024
    q_c = torch.ones((1, s_const, 1, 128), device=device, dtype=torch.bfloat16)
    k_c = torch.randn((1, s_const, 1, 128), device=device, dtype=torch.bfloat16)
    v_c = torch.randn((1, s_const, 1, 128), device=device, dtype=torch.bfloat16)
    k_c[..., :64] = 241.0
    tags_c = torch.zeros(s_const, dtype=torch.int64, device=device)
    tags_c[-17:] = 1
    grams_c, km_c = deco_attention.modality_grams_and_k_mean(
        q_c, k_c, tags_c, None, q_rows=s_const, k_rows=s_const
    )
    ws_c = torch.empty(
        deco_attention.workspace_size(
            1, s_const, 1, device, "fp8", (32, 32), bases="separate", qk_smoothing=True
        ),
        dtype=torch.uint8,
        device=device,
    )
    ops_c = deco_attention.prepare(
        q_c,
        k_c,
        v_c,
        ws_c,
        "fp8",
        (32, 32),
        grams=grams_c,
        bases="separate",
        qk_smoothing=True,
        k_mean=km_c,
    )
    v_in = (ops_c.basis[0][0, 0].double() @ hadamard(device).double().t()) / (128.0**0.5)
    assert float(v_in[:, :64].pow(2).sum()) < 1e-4
    assert float(v_in[:, 64:].pow(2).sum()) > 31.9

    # Crest-factor reverse amplification, boundary sinks, and short-Q/long-K cross-attention:
    # Channels 0..3 have large uniform Q and small interior K with leading and trailing sink spikes; channel 8 has a
    # large K offset and scale imbalance.
    q_ra, k_ra, v_ra = _random_qkv(1, 2048, num_heads, device, q_scale=2.0, seed=11)
    q_ra[..., :4] *= 3.0
    k_ra[..., :4] *= 0.1
    k_ra[:, :8, :, :2] = 36.0
    k_ra[:, -8:, :, 2:4] = -36.0
    q_ra[..., 8] *= 0.02
    k_ra[..., 8] = k_ra[..., 8] * 8.0 + 120.0
    ws_ra = torch.empty(
        deco_attention.workspace_size(1, 2048, num_heads, device, "fp8", (0, 0), qk_smoothing=True),
        dtype=torch.uint8,
        device=device,
    )
    ops_ra = deco_attention.prepare(q_ra, k_ra, v_ra, ws_ra, "fp8", (0, 0), qk_smoothing=True)
    d_ra = ops_ra.buffers["transform"][..., :256].view(torch.bfloat16).float()
    assert bool((d_ra[..., :4] > 1.3).all()), d_ra[..., :4]
    assert bool((d_ra[..., 8] > 5.0).all()), d_ra[..., 8]

    q_cx = q_ra[:, :256].contiguous()
    ref_cx = _sdpa(q_cx, k_ra, v_ra)
    out_cx_off = deco_attention.run_attention(
        q_cx, k_ra, v_ra, pv="fp8", qk_smoothing=False, shared_sequence=False
    )
    out_cx_on = DeCoAttention(
        num_heads=num_heads,
        quant_attention_config=DeCoQuantAttentionConfig(v_dtype="fp8"),
        is_cross_attention=True,
    ).forward(q_cx, k_ra, v_ra, token_tags=Modality.VISUAL, kv_token_tags=Modality.VISUAL)
    err_cx_off = _relative_error(out_cx_off, ref_cx)
    err_cx_on = _relative_error(out_cx_on, ref_cx)
    assert err_cx_on < 0.5 * err_cx_off and err_cx_on < 0.12, (err_cx_off, err_cx_on)

    # Direct deterministic checks of safe_k_center branches, dead-channel identity, and the 512/513 draw boundary:
    had = hadamard(device)
    q_br = torch.ones((1, 513, 1, 128), device=device, dtype=torch.bfloat16)
    k_br = torch.ones((1, 513, 1, 128), device=device, dtype=torch.bfloat16)
    k_br[:, 1::2] = -1.0
    v_br = torch.zeros_like(q_br)
    # Channel 0: positive mean (+511 - 10) / 512 > 0, negative midrange (1 - 10) / 2 = -4.5 -> m_safe == 0.
    k_br[:, :, 0, 0] = 1.0
    k_br[:, 0, 0, 0] = -10.0
    # Channel 1: positive mean (~9.98), smaller positive midrange (10 + 2) / 2 = 6.0 -> m_safe == 6.0.
    k_br[:, :, 0, 1] = 10.0
    k_br[:, 0, 0, 1] = 2.0
    # Channel 2: dead Q and dead K -> d == 1, inv_d == 1, m_safe == 0.
    q_br[:, :, 0, 2] = 0.0
    k_br[:, :, 0, 2] = 0.0
    # Channel 3: spike placed only at token 447 (sampled at S=512, skipped by strided interior at S=513).
    k_br[:, 447, 0, 3] = 64.0
    # Channel 4: repeating [-8, 16, 16, 16] has mean 10 but midrange 4 -> m_safe == 4 (mean would raise peak 16 -> 18).
    k_br[:, :, 0, 4] = 16.0
    k_br[:, ::4, 0, 4] = -8.0
    ws_br = torch.empty(
        deco_attention.workspace_size(1, 513, 1, device, "fp8", (0, 0), qk_smoothing=True),
        dtype=torch.uint8,
        device=device,
    )
    ops_513 = deco_attention.prepare(q_br, k_br, v_br, ws_br, "fp8", (0, 0), qk_smoothing=True)
    d_513, inv_513, m_513 = (
        x[0, 0].float() for x in _decode_transform_record(ops_513.buffers["transform"], had)
    )
    assert abs(float(m_513[0])) < 1e-4, float(m_513[0])
    assert abs(float(m_513[1]) - 6.0) < 0.05, float(m_513[1])
    assert float(d_513[2]) == 1.0 and float(inv_513[2]) == 1.0 and abs(float(m_513[2])) < 1e-5
    assert abs(float(d_513[3]) - 1.0) < 0.05, float(d_513[3])
    assert abs(float(m_513[4]) - 4.0) < 0.05, float(m_513[4])

    ops_512 = deco_attention.prepare(
        q_br[:, :512], k_br[:, :512], v_br[:, :512], ws_br, "fp8", (0, 0), qk_smoothing=True
    )
    d_512, _, _ = _decode_transform_record(ops_512.buffers["transform"], had)
    assert float(d_512[0, 0, 3]) > 4.0, float(d_512[0, 0, 3])

    # Independent PyTorch reference check of transform record (d, 1/d, rotated center) at B=2, H=4, Hkv=2, SQ!=SK:
    q_ref, k_ref, v_ref = _random_qkv(2, 300, 4, device, seq_len_kv=600, seed=29)
    k_ref = (
        k_ref[:, :, ::2] + torch.linspace(-5.0, 9.0, 128, device=device, dtype=torch.bfloat16)
    ).contiguous()
    v_ref = v_ref[:, :, ::2].contiguous()
    vq_lens = torch.tensor([260, 180], dtype=torch.int32, device=device)
    vk_lens = torch.tensor([580, 420], dtype=torch.int32, device=device)
    ws_ref = torch.empty(
        deco_attention.workspace_size(
            2, 300, 4, device, "fp8", (16, 16), qk_smoothing=True, seq_len_kv=600
        ),
        dtype=torch.uint8,
        device=device,
    )
    ops_ref = deco_attention.prepare(
        q_ref,
        k_ref,
        v_ref,
        ws_ref,
        "fp8",
        (16, 16),
        qk_smoothing=True,
        valid_q_lens=vq_lens,
        valid_kv_lens=vk_lens,
    )
    d_act, inv_act, _ = _decode_transform_record(ops_ref.buffers["transform"], had)
    c_act = ops_ref.buffers["transform"][..., 512:1024].view(torch.float32)
    k_rep = k_ref.repeat_interleave(2, dim=2)
    for b_i, (nq_v, nk_v) in enumerate(zip(vq_lens.tolist(), vk_lens.tolist())):
        iq = torch.arange(nq_v, device=device)
        ik = (
            torch.arange(nk_v, device=device)
            if nk_v <= 512
            else torch.cat(
                (
                    torch.arange(64, device=device),
                    64 + (torch.arange(384, device=device) * (nk_v - 129)) // 383,
                    (nk_v - 64) + torch.arange(64, device=device),
                )
            )
        )
        qf = q_ref[b_i, iq].double()
        kf = k_rep[b_i, ik].double()
        mu, hi, lo = kf.mean(0), kf.amax(0), kf.amin(0)
        mid = 0.5 * (hi + lo)
        m_exp = torch.where(
            (mu * mid) > 0, mu.sign() * torch.minimum(mu.abs(), mid.abs()), torch.zeros_like(mu)
        )
        kc = kf - m_exp[None]
        eps = 1e-6
        sq = (qf.abs() / (qf.abs().sqrt().mean(-1, keepdim=True).square() + eps)).amax(0)
        sk = (kc.abs() / (kc.abs().sqrt().mean(-1, keepdim=True).square() + eps)).amax(0)
        d_exp = ((sk + eps) / (sq + eps)).sqrt().clamp(1.0 / 32.0, 32.0).bfloat16()
        inv_exp = (1.0 / d_exp.float()).bfloat16()
        c_exp = ((m_exp * inv_act[b_i]) @ had.double()).float()
        assert (
            int((d_act[b_i].bfloat16().view(torch.int16) - d_exp.view(torch.int16)).abs().max())
            <= 2
        )
        assert (
            int((inv_act[b_i].bfloat16().view(torch.int16) - inv_exp.view(torch.int16)).abs().max())
            <= 2
        )
        torch.testing.assert_close(c_act[b_i], c_exp, rtol=2e-4, atol=2e-4)


def test_deco_sm120_prep_cross_compile(
    require_deco_kernels, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cross-compile SM120 NVFP4-PV and FP8-PV prep chains so non-SM120 CI catches trace errors."""
    import cutlass
    import cutlass.cute as cute
    from cutlass import Int32
    from cutlass.cute.runtime import make_ptr

    from tensorrt_llm._torch.visual_gen.cute_dsl_kernels.blackwell.deco_attention import (
        target as deco_target,
    )
    from tensorrt_llm._torch.visual_gen.cute_dsl_kernels.blackwell.deco_attention.constants import (
        Lens,
    )
    from tensorrt_llm._torch.visual_gen.cute_dsl_kernels.blackwell.deco_attention.sm120.fp8pv.prep import (
        _host as fp8_host,
    )
    from tensorrt_llm._torch.visual_gen.cute_dsl_kernels.blackwell.deco_attention.sm120.nvfp4pv.prep import (
        _host as nvfp4_host,
    )
    from tensorrt_llm._torch.visual_gen.cute_dsl_kernels.blackwell.deco_attention.sm120.prep.chain import (
        _dummy_args,
    )

    require_deco_kernels()
    if deco_target.arch() != getattr(cutlass.Arch, "sm_100a", None):
        pytest.skip("SM120 cross-compile check runs once on SM100 pre-merge CI.")
    monkeypatch.setattr(deco_target, "has_redux_f32", lambda: False)
    ptr = make_ptr(Int32, 0, cute.AddressSpace.gmem, assumed_align=4)
    for host in (nvfp4_host, fp8_host):
        args = _dummy_args(host)
        for fused, lens, head_groups in (
            (True, None, 1),
            (False, Lens(seq=ptr), 1),
            (False, Lens(kv=ptr), 2),
        ):
            cute.compile(
                host,
                *args,
                lens,
                cute.runtime.make_fake_stream(),
                fused,
                (32, 32),
                False,
                False,
                True,
                head_groups,
                options="--gpu-arch sm_120a",
            )


def test_deco_hoisted_tags_hit_order_caches_under_compile_and_capture(
    require_deco_kernels, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Hoisted modality_tags hit key_order and _ordered_rows caches across compiled blocks and
    within a CUDA graph capture, including scalar-Modality + tensor kv_token_tags calls."""
    device = require_deco_kernels("fp8")
    seq_q, seq_k, text_len, heads, kv_heads = 2048, 2112, 64, 4, 2
    q = torch.randn(1, seq_q, heads, HEAD_DIM, dtype=torch.bfloat16, device=device)
    k = torch.randn(1, seq_k, kv_heads, HEAD_DIM, dtype=torch.bfloat16, device=device)
    v = torch.randn(1, seq_k, kv_heads, HEAD_DIM, dtype=torch.bfloat16, device=device)

    attn = DeCoAttention(
        layer_idx=0,
        num_heads=heads,
        head_dim=HEAD_DIM,
        num_kv_heads=kv_heads,
        dtype=torch.bfloat16,
        quant_attention_config=DeCoQuantAttentionConfig(),
    )

    # Warm eagerly outside compiled blocks, mirroring Cosmos3 / Qwen-Image / GLM-Image / FLUX.3.
    kv_tags = modality_tags((Modality.TEXT, text_len), (Modality.VISUAL, seq_q), device=device)
    attn(q, k, v, token_tags=Modality.VISUAL, kv_token_tags=kv_tags)

    orig_argsort = torch.argsort
    sorts = 0

    def counting_argsort(*args, **kwargs):
        nonlocal sorts
        sorts += 1
        return orig_argsort(*args, **kwargs)

    monkeypatch.setattr(torch, "argsort", counting_argsort)

    # Under per-block torch.compile, hoisted tags and deferred kernel_tags hit both order caches.
    compiled_block = torch.compile(
        lambda xq, xk, xv, tags: attn(xq, xk, xv, token_tags=Modality.VISUAL, kv_token_tags=tags)
    )
    compiled_block(q, k, v, kv_tags)
    compiled_block(q, k, v, kv_tags)
    assert sorts == 0

    # Under CUDA graph capture, modality_tags reuses the warmed tensor so multi-layer capture
    # computes each order once instead of once per layer.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured_tags = [
            modality_tags((Modality.TEXT, text_len), (Modality.VISUAL, seq_q), device=device)
            for _ in range(3)
        ]
        for t in captured_tags:
            attn(q, k, v, token_tags=Modality.VISUAL, kv_token_tags=t)
    assert all(t is kv_tags for t in captured_tags)
    # One sort for key_order(kv_tags), one for _ordered_rows(q_tags), one for _ordered_rows(kv_tags).
    assert sorts == 3
    graph.replay()
    torch.cuda.synchronize(device)
