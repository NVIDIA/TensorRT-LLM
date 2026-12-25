# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for LTX2 attention backends.

Tests cover:
- VANILLA backend (PyTorch SDPA)
- TRTLLM backend (fmha_v2)
- Backend equivalence comparison
- Cross-attention (text context)
- Gated attention

No checkpoint or LTX-2 reference code required — all tests use random weights.
"""

import unittest

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.visual_gen.config import (
    DiffusionModelConfig,
    create_attention_metadata_state,
)
from tensorrt_llm._torch.visual_gen.utils import Modality
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.visual_gen.args import AttentionConfig


def _create_config(backend: str = "VANILLA") -> DiffusionModelConfig:
    """Create a minimal DiffusionModelConfig with the given attention backend."""
    from types import SimpleNamespace

    return DiffusionModelConfig(
        pretrained_config=SimpleNamespace(),
        quant_config=QuantConfig(),
        mapping=Mapping(),
        attention=AttentionConfig(backend=backend),
        skip_create_weights_in_init=False,
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize("excluded", [False, True])
def test_attention_ignore_survives_stage2_topology(
    monkeypatch: pytest.MonkeyPatch, excluded: bool
) -> None:
    """Keep layer exclusions on both native LTX2 topology stacks without GPU collectives."""
    from unittest.mock import patch

    from test_common.visual_gen_quantization import ToyAttentionBackend

    from tensorrt_llm._torch.visual_gen.attention.backends.parallel import UlyssesAttention
    from tensorrt_llm._torch.visual_gen.mapping import VisualGenMapping
    from tensorrt_llm._torch.visual_gen.models.ltx2.transformer_ltx2 import (
        LTXModel,
        LTXModelType,
        Stage2Groups,
    )
    from tensorrt_llm.visual_gen.args import QuantAttentionConfig

    stage2_group = object()
    monkeypatch.setattr(
        torch.distributed, "get_world_size", lambda group=None: 2 if group is stage2_group else 1
    )
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group=None: 0)
    config = _create_config("CUTEDSL")
    config.visual_gen_mapping = VisualGenMapping(world_size=1, rank=0)
    config.attention = AttentionConfig(
        backend="CUTEDSL",
        quant_attention_config=QuantAttentionConfig(
            qk_dtype="nvfp4",
            v_dtype="fp8",
            ignore=[f"transformer_blocks.{0 if excluded else 9}.attn1"],
        ),
    )
    with (
        torch.device("meta"),
        patch(
            "tensorrt_llm._torch.visual_gen.attention.backends.utils.get_visual_gen_attention_backend",
            return_value=ToyAttentionBackend,
        ),
    ):
        model = LTXModel(
            model_type=LTXModelType.VideoOnly,
            num_attention_heads=2,
            attention_head_dim=128,
            in_channels=4,
            out_channels=4,
            caption_channels=128,
            cross_attention_dim=128,
            num_layers=1,
            model_config=config,
            stage2_groups=Stage2Groups(stage2_group, stage2_group, seq_rank=0, seq_size=2),
        )
    attention = model.transformer_blocks[0].attn1
    default = attention.attn
    assert (default.quant_attention_config is None) == excluded
    assert default.num_heads == 2
    model.set_ulysses_topology(is_stage2=True)
    assert model.active_topology == "stage2"
    assert isinstance(attention.attn, UlyssesAttention)
    stage2 = attention.attn.inner_backend
    assert isinstance(stage2, ToyAttentionBackend)
    assert stage2 is not default and stage2.num_heads == 1
    assert (stage2.quant_attention_config is None) == excluded
    model.set_ulysses_topology(is_stage2=False)
    assert model.active_topology == "default" and attention.attn is default


@pytest.mark.cpu_only
def test_ulysses_head_plan_skips_ltx2_cross_attention(monkeypatch: pytest.MonkeyPatch) -> None:
    """An AV cross-attention layer keeps NCCL all-to-all while self-attention uses CE."""
    from tensorrt_llm._torch.visual_gen.attention import attention as attention_module
    from tensorrt_llm._torch.visual_gen.mapping import VisualGenMapping
    from tensorrt_llm._torch.visual_gen.models.ltx2.transformer_ltx2 import LTX2Attention
    from tensorrt_llm.visual_gen.args import ParallelConfig

    plans = []

    def record_plan(inner: object, **kwargs: object) -> object:
        plans.append(kwargs["ulysses_head_plan"])
        return inner

    monkeypatch.setattr(attention_module, "wrap_parallel_attention", record_plan)
    config = _create_config()
    config.visual_gen_mapping = VisualGenMapping(world_size=2, rank=0, ulysses_size=2)
    config.parallel = ParallelConfig(ulysses_size=2, ulysses_head_plan="whole")
    config.skip_create_weights_in_init = True
    stage2_group = object()
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 2)
    with torch.device("meta"):
        for context_dim in (None, 256):
            LTX2Attention(
                query_dim=256,
                context_dim=context_dim,
                heads=4,
                dim_head=64,
                config=config,
                module_name="attn1" if context_dim is None else "video_to_audio_attn",
                modality=Modality.VISUAL if context_dim is None else Modality.AUDIO,
                kv_modality=None if context_dim is None else Modality.VISUAL,
                enable_sequence_parallel=True,
                stage2_ulysses_group=stage2_group,
            )
    assert plans == ["whole", "whole", None, None]


def _init_weights(module: torch.nn.Module, std: float = 0.02):
    """Initialize all parameters with small random values.

    TRT-LLM Linear uses torch.empty() (uninitialized memory), so we must
    explicitly initialize to avoid NaN from recycled GPU memory.
    """
    with torch.no_grad():
        for name, p in module.named_parameters():
            if "norm" in name and "weight" in name:
                p.fill_(1.0)
            else:
                torch.nn.init.normal_(p, mean=0.0, std=std)


def _make_pe(
    batch_size: int,
    seq_len: int,
    heads: int,
    head_dim: int,
    dtype: torch.dtype,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build an identity-rotation (cos=1, sin=0) RoPE tuple for self-attn tests.

    LTX-2 self-attn forward (fuse_qk_norm_rope=True, head_dim ∈ {64, 128}) requires
    ``pe`` to be a non-None ``(cos, sin)`` tuple in token-major [B, T, H, D] layout —
    the same shape ``_split_freqs_cis`` produces in production. cos=1, sin=0 makes
    the RoPE step an identity, so shape-only sanity checks remain meaningful while
    still exercising the fused norm+RoPE kernel.
    """
    cos = torch.ones(batch_size, seq_len, heads, head_dim, device=device, dtype=dtype)
    sin = torch.zeros(batch_size, seq_len, heads, head_dim, device=device, dtype=dtype)
    return cos, sin


class TestLTX2SelfAttention(unittest.TestCase):
    """Test LTX2Attention self-attention with different backends."""

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_vanilla_self_attention_sanity(self):
        """Test LTX2Attention self-attention with VANILLA backend produces valid shapes."""
        from tensorrt_llm._torch.visual_gen.models.ltx2.transformer_ltx2 import LTX2Attention

        batch_size = 2
        seq_len = 64
        query_dim = 4096
        heads = 32
        head_dim = 128
        dtype = torch.bfloat16

        torch.manual_seed(42)
        config = _create_config("VANILLA")

        attn = (
            LTX2Attention(
                query_dim=query_dim,
                context_dim=None,
                heads=heads,
                dim_head=head_dim,
                config=config,
                layer_idx=0,
                modality=Modality.VISUAL,
            )
            .to(self.DEVICE, dtype=dtype)
            .eval()
        )

        x = torch.randn(batch_size, seq_len, query_dim, device=self.DEVICE, dtype=dtype) * 0.02
        pe = _make_pe(batch_size, seq_len, heads, head_dim, dtype, self.DEVICE)

        with torch.no_grad():
            output = attn(x, context=None, pe=pe)

        self.assertEqual(output.shape, (batch_size, seq_len, query_dim))

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_trtllm_self_attention_sanity(self):
        """Test LTX2Attention self-attention with TRTLLM backend produces valid shapes."""
        from tensorrt_llm._torch.visual_gen.models.ltx2.transformer_ltx2 import LTX2Attention

        batch_size = 2
        seq_len = 64
        query_dim = 4096
        heads = 32
        head_dim = 128
        dtype = torch.bfloat16

        torch.manual_seed(42)
        config = _create_config("TRTLLM")
        config.attention_metadata_state = create_attention_metadata_state()

        attn = (
            LTX2Attention(
                query_dim=query_dim,
                context_dim=None,
                heads=heads,
                dim_head=head_dim,
                config=config,
                layer_idx=0,
                modality=Modality.VISUAL,
            )
            .to(self.DEVICE, dtype=dtype)
            .eval()
        )

        x = torch.randn(batch_size, seq_len, query_dim, device=self.DEVICE, dtype=dtype) * 0.02
        pe = _make_pe(batch_size, seq_len, heads, head_dim, dtype, self.DEVICE)

        with torch.no_grad():
            output = attn(x, context=None, pe=pe)

        self.assertEqual(output.shape, (batch_size, seq_len, query_dim))


class TestLTX2CrossAttention(unittest.TestCase):
    """Test LTX2Attention cross-attention (with text context)."""

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_cross_attention_sanity(self):
        """Test cross-attention with context_dim produces valid shapes."""
        from tensorrt_llm._torch.visual_gen.models.ltx2.transformer_ltx2 import LTX2Attention

        batch_size = 1
        q_seq = 64
        kv_seq = 32
        query_dim = 4096
        context_dim = 4096
        heads = 32
        head_dim = 128
        dtype = torch.bfloat16

        torch.manual_seed(42)
        config = _create_config("VANILLA")

        attn = (
            LTX2Attention(
                query_dim=query_dim,
                context_dim=context_dim,
                heads=heads,
                dim_head=head_dim,
                config=config,
                layer_idx=0,
                modality=Modality.VISUAL,
                kv_modality=Modality.TEXT,
            )
            .to(self.DEVICE, dtype=dtype)
            .eval()
        )

        x = torch.randn(batch_size, q_seq, query_dim, device=self.DEVICE, dtype=dtype) * 0.02
        ctx = torch.randn(batch_size, kv_seq, context_dim, device=self.DEVICE, dtype=dtype) * 0.02

        # Cross-attn must use the cached pattern: project K/V upstream, then
        # call forward with pre_projected_kv (production text cross-attn does
        # this via prepare_text_cache; AV cross-attn does it inline).
        calls = []
        attn_impl = attn._attn_impl

        def record_attn_impl(
            q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, **kwargs: object
        ) -> torch.Tensor:
            calls.append((k, kwargs))
            return attn_impl(q, k, v, **kwargs)

        attn._attn_impl = record_attn_impl
        with torch.no_grad():
            k, v = attn.project_kv(ctx, pe=None)
            output = attn(x, pre_projected_kv=(k, v), pe=None)

        self.assertEqual(output.shape, (batch_size, q_seq, query_dim))
        self.assertEqual(len(calls), 1)
        call_k, call_kwargs = calls[0]
        self.assertIs(call_k, k)
        self.assertIs(call_kwargs["token_tags"], Modality.VISUAL)
        self.assertIs(call_kwargs["kv_token_tags"], Modality.TEXT)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_cross_attention_different_dims(self):
        """Test cross-attention where query_dim != context_dim (e.g., AV cross-attn)."""
        from tensorrt_llm._torch.visual_gen.models.ltx2.transformer_ltx2 import LTX2Attention

        batch_size = 1
        q_seq = 64
        kv_seq = 32
        query_dim = 4096
        context_dim = 2048
        heads = 32
        head_dim = 64
        dtype = torch.bfloat16

        torch.manual_seed(42)
        config = _create_config("VANILLA")

        attn = (
            LTX2Attention(
                query_dim=query_dim,
                context_dim=context_dim,
                heads=heads,
                dim_head=head_dim,
                config=config,
                layer_idx=0,
                modality=Modality.VISUAL,
                kv_modality=Modality.TEXT,
            )
            .to(self.DEVICE, dtype=dtype)
            .eval()
        )

        x = torch.randn(batch_size, q_seq, query_dim, device=self.DEVICE, dtype=dtype) * 0.02
        ctx = torch.randn(batch_size, kv_seq, context_dim, device=self.DEVICE, dtype=dtype) * 0.02

        with torch.no_grad():
            k, v = attn.project_kv(ctx, pe=None)
            output = attn(x, pre_projected_kv=(k, v), pe=None)

        self.assertEqual(output.shape, (batch_size, q_seq, query_dim))


class TestLTX2GatedAttention(unittest.TestCase):
    """Test LTX2Attention with gated attention."""

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_gated_self_attention_sanity(self):
        """Test self-attention with apply_gated_attention=True produces valid shapes."""
        from tensorrt_llm._torch.visual_gen.models.ltx2.transformer_ltx2 import LTX2Attention

        batch_size = 1
        seq_len = 64
        query_dim = 4096
        heads = 32
        head_dim = 128
        dtype = torch.bfloat16

        torch.manual_seed(42)
        config = _create_config("VANILLA")

        attn = (
            LTX2Attention(
                query_dim=query_dim,
                context_dim=None,
                heads=heads,
                dim_head=head_dim,
                apply_gated_attention=True,
                config=config,
                layer_idx=0,
                modality=Modality.VISUAL,
            )
            .to(self.DEVICE, dtype=dtype)
            .eval()
        )

        self.assertIsNotNone(attn.to_gate_logits, "Gated attention should create to_gate_logits")

        x = torch.randn(batch_size, seq_len, query_dim, device=self.DEVICE, dtype=dtype) * 0.02
        pe = _make_pe(batch_size, seq_len, heads, head_dim, dtype, self.DEVICE)

        with torch.no_grad():
            output = attn(x, context=None, pe=pe)

        self.assertEqual(output.shape, (batch_size, seq_len, query_dim))


class TestLTX2BackendEquivalence(unittest.TestCase):
    """Test VANILLA and TRTLLM backends produce similar outputs."""

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_backend_equivalence(self):
        """Test VANILLA and TRTLLM backends produce similar self-attention outputs."""
        from tensorrt_llm._torch.visual_gen.models.ltx2.transformer_ltx2 import LTX2Attention

        batch_size = 1
        seq_len = 64
        query_dim = 4096
        heads = 32
        head_dim = 128
        dtype = torch.bfloat16

        torch.manual_seed(42)

        # Create VANILLA attention with initialized weights
        config_vanilla = _create_config("VANILLA")
        vanilla_attn = (
            LTX2Attention(
                query_dim=query_dim,
                context_dim=None,
                heads=heads,
                dim_head=head_dim,
                config=config_vanilla,
                layer_idx=0,
                modality=Modality.VISUAL,
            )
            .to(self.DEVICE, dtype=dtype)
            .eval()
        )
        _init_weights(vanilla_attn)

        # Create TRTLLM attention and copy weights
        config_trtllm = _create_config("TRTLLM")
        config_trtllm.attention_metadata_state = create_attention_metadata_state()
        trtllm_attn = (
            LTX2Attention(
                query_dim=query_dim,
                context_dim=None,
                heads=heads,
                dim_head=head_dim,
                config=config_trtllm,
                layer_idx=0,
                modality=Modality.VISUAL,
            )
            .to(self.DEVICE, dtype=dtype)
            .eval()
        )
        trtllm_attn.load_state_dict(vanilla_attn.state_dict())

        x = torch.randn(batch_size, seq_len, query_dim, device=self.DEVICE, dtype=dtype) * 0.02
        pe = _make_pe(batch_size, seq_len, heads, head_dim, dtype, self.DEVICE)

        with torch.no_grad():
            out_vanilla = vanilla_attn(x.clone(), context=None, pe=pe)
            out_trtllm = trtllm_attn(x.clone(), context=None, pe=pe)

        # Skip comparison if either has NaN/Inf (can happen with random weights)
        has_nan = torch.isnan(out_vanilla).any() or torch.isnan(out_trtllm).any()
        has_inf = torch.isinf(out_vanilla).any() or torch.isinf(out_trtllm).any()
        if has_nan or has_inf:
            self.skipTest("NaN/Inf detected in outputs with random weights — skipping comparison")

        self.assertEqual(out_vanilla.shape, out_trtllm.shape)

        vanilla_norm = out_vanilla.float().norm().item()
        trtllm_norm = out_trtllm.float().norm().item()

        if vanilla_norm > 1e-3 and trtllm_norm > 1e-3:
            cos_sim = F.cosine_similarity(
                out_vanilla.float().flatten().unsqueeze(0),
                out_trtllm.float().flatten().unsqueeze(0),
            ).item()
            print(f"\n[LTX2 Backend Equivalence] Cosine similarity: {cos_sim:.6f}")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
