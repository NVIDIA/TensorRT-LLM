# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Correctness tests for WanTransformer3DModel against the HuggingFace reference.

Compares our implementation against diffusers WanTransformer3DModel using
identical weights and inputs, asserting cosine similarity >= 0.99.

Two modes are tested:
  - T2V (1.3B): 480x832, no image conditioning
  - I2V (14B 480P): 480x832, CLIP image conditioning

Run all:
    pytest tests/unittest/_torch/visual_gen/test_wan_transformer.py -v -s

Run one:
    pytest tests/unittest/_torch/visual_gen/test_wan_transformer.py -v -s -k t2v
    pytest tests/unittest/_torch/visual_gen/test_wan_transformer.py -v -s -k i2v
"""

import os

os.environ["TLLM_DISABLE_MPI"] = "1"

import gc
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from diffusers.models.transformers.transformer_wan import (
    WanTransformer3DModel as HFWanTransformer3DModel,
)
from transformers.modeling_utils import local_torch_dtype
from utils.llm_data import get_checkpoint

from tensorrt_llm._torch.models.modeling_utils import MetaInitMode
from tensorrt_llm._torch.modules.linear import Linear
from tensorrt_llm._torch.visual_gen.config import (
    DiffusionModelConfig,
    DiffusionPipelineConfig,
    VisualGenArgs,
)
from tensorrt_llm._torch.visual_gen.models.wan.transformer_wan import WanTransformer3DModel
from tensorrt_llm._torch.visual_gen.pipeline_loader import PipelineLoader
from tensorrt_llm.models.modeling_utils import QuantConfig


@pytest.fixture(autouse=True, scope="module")
def _cleanup_mpi_env():
    yield
    os.environ.pop("TLLM_DISABLE_MPI", None)


@pytest.fixture(autouse=True)
def _cleanup_gpu():
    gc.collect()
    torch.cuda.empty_cache()
    yield
    gc.collect()
    torch.cuda.empty_cache()


COS_SIM_THRESHOLD = 0.99
DEVICE = "cuda"
DTYPE = torch.bfloat16
WAN_TIMESTEP_SCALE = 1000.0


# ============================================================================
# Helpers
# ============================================================================


def _cosine_similarity(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.reshape(-1).float()
    b = b.reshape(-1).float()
    return F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item()


def _normalize_wan_timestep(timestep: torch.Tensor) -> torch.Tensor:
    """Convert HF/Diffusers WAN timestep scale to TRT-LLM normalized forward input."""
    return timestep.to(torch.float32) / WAN_TIMESTEP_SCALE


def _load_models(checkpoint_dir: str):
    """Load both the HF reference transformer and our transformer from the same checkpoint.

    Both models receive identical weights (loaded from the HF state_dict).
    Returns (hf_model, our_model) in eval mode on DEVICE with DTYPE.
    """
    hf_model = (
        HFWanTransformer3DModel.from_pretrained(
            checkpoint_dir,
            subfolder="transformer",
            torch_dtype=DTYPE,
        )
        .to(DEVICE)
        .eval()
    )

    args = VisualGenArgs(model=checkpoint_dir)
    model_config = DiffusionPipelineConfig.from_pretrained(checkpoint_dir, args=args).model_configs[
        "transformer"
    ]
    our_model = WanTransformer3DModel(model_config=model_config).to(DEVICE).eval()

    # Initialize our model with the exact same weights as the HF model.
    our_model.load_weights({k: v for k, v in hf_model.state_dict().items()})
    # Run post-load hooks: text projection takes the target dtype; timestep MLP stays FP32.
    our_model.post_load_weights()

    return hf_model, our_model


# ============================================================================
# No-checkpoint unit tests
# ============================================================================

WAN_1_3B_CONFIG = {
    "attention_head_dim": 128,
    "cross_attn_norm": True,
    "eps": 1e-06,
    "ffn_dim": 8960,
    "freq_dim": 256,
    "in_channels": 16,
    "num_attention_heads": 12,
    "num_layers": 30,
    "out_channels": 16,
    "patch_size": [1, 2, 2],
    "qk_norm": "rms_norm_across_heads",
    "rope_max_seq_len": 1024,
    "text_dim": 4096,
    "torch_dtype": "bfloat16",
}


def _make_model_config(config_dict: dict) -> DiffusionModelConfig:
    return DiffusionModelConfig(
        pretrained_config=SimpleNamespace(**config_dict),
        quant_config=QuantConfig(),
        quant_config_dict=None,
        dynamic_weight_quant=False,
        force_dynamic_quantization=False,
        skip_create_weights_in_init=False,
    )


def _is_fp32_layernorm_param(name: str) -> bool:
    if not name.endswith((".weight", ".bias")):
        return False
    if ".norm" in name and "blocks." in name:
        return any(p in name.split(".") for p in ("norm1", "norm2", "norm3"))
    if name in ("norm_out.weight", "norm_out.bias"):
        return True
    if name.startswith("condition_embedder.") and ".norm" in name:
        return True
    return False


def _load_weights_from_hf(trtllm_model: WanTransformer3DModel, hf_sd: dict) -> int:
    """Copy HuggingFace weights into TRT-LLM model. Returns number of tensors loaded."""
    loaded = 0

    def _load_linear(module, hf_key):
        nonlocal loaded
        if f"{hf_key}.weight" not in hf_sd:
            return
        wd = {"weight": hf_sd[f"{hf_key}.weight"]}
        if f"{hf_key}.bias" in hf_sd:
            wd["bias"] = hf_sd[f"{hf_key}.bias"]
        module.load_weights([wd])
        loaded += 1

    for name, module in trtllm_model.named_modules():
        if isinstance(module, Linear):
            if "attn1.qkv_proj" in name:
                base = name.replace(".qkv_proj", "")
                q, k, v = f"{base}.to_q", f"{base}.to_k", f"{base}.to_v"
                if f"{q}.weight" in hf_sd:

                    def _qkv_entry(key):
                        d = {"weight": hf_sd[f"{key}.weight"]}
                        if f"{key}.bias" in hf_sd:
                            d["bias"] = hf_sd[f"{key}.bias"]
                        return d

                    module.load_weights([_qkv_entry(q), _qkv_entry(k), _qkv_entry(v)])
                    loaded += 1
            elif "ffn.up_proj" in name:
                _load_linear(module, name.replace(".ffn.up_proj", ".ffn.net.0.proj"))
            elif "ffn.down_proj" in name:
                _load_linear(module, name.replace(".ffn.down_proj", ".ffn.net.2"))
            else:
                _load_linear(module, name)
        elif hasattr(module, "weight") and f"{name}.weight" in hf_sd:
            with torch.no_grad():
                module.weight.copy_(hf_sd[f"{name}.weight"])
                if getattr(module, "bias", None) is not None and f"{name}.bias" in hf_sd:
                    module.bias.copy_(hf_sd[f"{name}.bias"])
            loaded += 1

    for name, param in trtllm_model.named_parameters():
        if "scale_shift_table" in name and name in hf_sd:
            with torch.no_grad():
                param.copy_(hf_sd[name].view(param.shape))
            loaded += 1

    return loaded


def _transformer_inputs(device: str = "cuda"):
    """Small synthetic inputs for single-step transformer tests."""
    torch.manual_seed(42)
    return (
        torch.randn(1, 16, 1, 64, 64, dtype=torch.bfloat16, device=device),
        torch.tensor([500], dtype=torch.long, device=device),
        torch.randn(1, 128, 4096, dtype=torch.bfloat16, device=device),
    )


@pytest.mark.integration
@pytest.mark.wan_t2v
class TestWanUnit:
    """Fast unit tests — random weights, no checkpoint required."""

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _make_precision_models(
        self,
        num_layers: int,
        expand_timesteps: bool = False,
        construction_dtype: torch.dtype = torch.float32,
    ) -> tuple[HFWanTransformer3DModel, WanTransformer3DModel]:
        config = dict(
            patch_size=(1, 1, 1),
            num_attention_heads=1,
            attention_head_dim=128,
            in_channels=16,
            out_channels=16,
            text_dim=32,
            freq_dim=32,
            ffn_dim=256,
            num_layers=num_layers,
            cross_attn_norm=True,
            qk_norm="rms_norm_across_heads",
            eps=1e-6,
        )
        with torch.random.fork_rng():
            torch.manual_seed(123)
            with local_torch_dtype(torch.float32):
                reference = HFWanTransformer3DModel(**config).eval()
            model_config = _make_model_config(
                {
                    **WAN_1_3B_CONFIG,
                    **config,
                    "hidden_size": 128,
                    "expand_timesteps": expand_timesteps,
                }
            )
            with local_torch_dtype(construction_dtype), MetaInitMode():
                model = WanTransformer3DModel(model_config=model_config)
            loader = PipelineLoader(VisualGenArgs(model="synthetic"), device=str(self.DEVICE))
            loader._materialize_meta_tensors(model)
            model.eval()
        return reference, model

    @torch.no_grad()
    @pytest.mark.parametrize("construction_dtype", [torch.float32, torch.bfloat16])
    def test_checkpoint_preserves_fp32_parameters(self, construction_dtype: torch.dtype) -> None:
        """Loading BF16 projections preserves the checkpoint's FP32 conditioning parameters."""
        reference, model = self._make_precision_models(
            num_layers=1, construction_dtype=construction_dtype
        )
        weights = reference.state_dict()
        model.load_weights(dict(weights))
        model.post_load_weights()

        parameters = dict(model.named_parameters())
        for name, expected in weights.items():
            if (
                name.endswith("scale_shift_table")
                or name.startswith("condition_embedder.time_embedder.")
                or _is_fp32_layernorm_param(name)
            ):
                actual = parameters[name]
                assert actual.dtype == torch.float32, f"{name} must remain FP32"
                torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)

    @torch.no_grad()
    @pytest.mark.parametrize("expand_timesteps", [False, True])
    def test_output_modulation_preserves_fp32_normalization(
        self, tmp_path: Path, expand_timesteps: bool
    ) -> None:
        """The output head rounds after FP32 normalization and modulation."""
        checkpoint, model = self._make_precision_models(
            num_layers=0, expand_timesteps=expand_timesteps
        )
        for parameter in checkpoint.parameters():
            parameter.zero_()
        for channel in range(16):
            checkpoint.patch_embedding.weight[channel, channel, 0, 0, 0] = 1
            checkpoint.proj_out.weight[channel, channel] = 1
        checkpoint.scale_shift_table[:, 0].fill_(0.125)
        checkpoint.scale_shift_table[:, 1].fill_(0.5)
        checkpoint.save_pretrained(tmp_path)
        reference = HFWanTransformer3DModel.from_pretrained(
            tmp_path, torch_dtype=torch.bfloat16
        ).to(self.DEVICE)
        model.load_weights(dict(checkpoint.state_dict()))
        model.post_load_weights()

        hidden_states = torch.linspace(-3, 3, 64, device=self.DEVICE).to(torch.bfloat16)
        hidden_states = hidden_states.reshape(1, 16, 1, 2, 2)
        timestep = torch.tensor([500.0], device=self.DEVICE)
        if expand_timesteps:
            timestep = torch.tensor([[0.0, 500.0, 500.0, 500.0]], device=self.DEVICE)
        encoder_hidden_states = torch.zeros(1, 1, 32, device=self.DEVICE, dtype=torch.bfloat16)
        expected = reference(
            hidden_states=hidden_states,
            timestep=timestep,
            encoder_hidden_states=encoder_hidden_states,
            return_dict=False,
        )[0]
        actual = model(
            hidden_states=hidden_states,
            timestep=_normalize_wan_timestep(timestep),
            encoder_hidden_states=encoder_hidden_states,
        )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_model_structure(self):
        """FFN uses up_proj / down_proj naming (TRT-LLM convention)."""
        cfg = {
            **WAN_1_3B_CONFIG,
            "num_layers": 1,
            "hidden_size": WAN_1_3B_CONFIG["num_attention_heads"]
            * WAN_1_3B_CONFIG["attention_head_dim"],
        }
        model = WanTransformer3DModel(model_config=_make_model_config(cfg))
        names = list(model.state_dict())
        assert any("ffn.up_proj" in n for n in names), "Missing ffn.up_proj"
        assert any("ffn.down_proj" in n for n in names), "Missing ffn.down_proj"

    def test_sanity_forward(self):
        """Model runs a forward pass without error (2 layers, random weights)."""
        cfg = {
            **WAN_1_3B_CONFIG,
            "num_layers": 2,
            "hidden_size": WAN_1_3B_CONFIG["num_attention_heads"]
            * WAN_1_3B_CONFIG["attention_head_dim"],
        }
        model = (
            WanTransformer3DModel(model_config=_make_model_config(cfg))
            .to(self.DEVICE, dtype=torch.bfloat16)
            .eval()
        )
        hs, ts, enc = _transformer_inputs(str(self.DEVICE))
        with torch.inference_mode():
            out = model(
                hidden_states=hs,
                timestep=_normalize_wan_timestep(ts),
                encoder_hidden_states=enc,
            )
        assert out.shape == hs.shape

    @staticmethod
    def _morton_model(device, *, dense_layers, expand_timesteps=False, tau=2.0):
        """2-layer Wan with token_order=morton; layers in ``dense_layers`` run dense FMHA."""
        from tensorrt_llm.visual_gen.args import AttentionConfig, SolAttentionConfig

        cfg = {
            **WAN_1_3B_CONFIG,
            "num_layers": 2,
            "hidden_size": WAN_1_3B_CONFIG["num_attention_heads"]
            * WAN_1_3B_CONFIG["attention_head_dim"],
            "expand_timesteps": expand_timesteps,
        }
        model_config = _make_model_config(cfg)
        model_config.attention = AttentionConfig(
            backend="CUTEDSL",
            sparse_attention_config=SolAttentionConfig(
                tau=tau, token_order="morton", dense_layers=dense_layers
            ),
        )
        model = (
            WanTransformer3DModel(model_config=model_config).to(device, dtype=torch.bfloat16).eval()
        )
        assert model._token_reorder.active
        # Parameters are allocated uninitialized; give them finite values.
        torch.manual_seed(0)
        for param in model.parameters():
            param.normal_(0.0, 0.02)
        return model

    @staticmethod
    def _morton_inputs(device, *, expand_timesteps):
        """T=4 latent frames so the permutation and RoPE see the frame axis: grid (4, 16, 16)."""
        hs = torch.randn(1, 16, 4, 32, 32, dtype=torch.bfloat16, device=device)
        enc = torch.randn(1, 128, 4096, dtype=torch.bfloat16, device=device)
        ts = _normalize_wan_timestep(torch.tensor([500.0], device=device))
        if expand_timesteps:
            # Wan2.2 TI2V-5B style per-patch timestep: [B, S] with a distinct
            # value on the first latent frame so the permutation is exercised.
            frame_tokens = (hs.shape[3] // 2) * (hs.shape[4] // 2)
            ts = ts.reshape(1, 1).expand(1, hs.shape[2] * frame_tokens).clone()
            ts[:, :frame_tokens] = 0.0
        return hs, ts, enc

    @torch.no_grad()
    @pytest.mark.parametrize("expand_timesteps", [False, True])
    def test_morton_token_order_matches_native(self, expand_timesteps):
        """Dense attention is permutation-equivariant, so token_order=morton
        must reproduce the native-order output (2 layers, random weights).
        Both layers are forced dense so the check is backend-exact, not routing-dependent."""
        from tensorrt_llm._torch.visual_gen.token_order import TokenReorder

        model = self._morton_model(
            self.DEVICE, dense_layers=[0, 1], expand_timesteps=expand_timesteps
        )
        hs, ts, enc = self._morton_inputs(self.DEVICE, expand_timesteps=expand_timesteps)

        with torch.inference_mode():
            morton_out = model(hidden_states=hs, timestep=ts, encoder_hidden_states=enc)
            model._token_reorder = TokenReorder("native")
            native_out = model(hidden_states=hs, timestep=ts, encoder_hidden_states=enc)

        assert _cosine_similarity(morton_out, native_out) > 0.999
        torch.testing.assert_close(morton_out.float(), native_out.float(), atol=0.1, rtol=0.05)

    @torch.no_grad()
    def test_morton_token_order_rejects_mismatched_per_token_timesteps(self):
        """A per-token timestep with fewer entries than tokens cannot be permuted
        consistently with the tokens, so the forward must raise, not skip the permutation."""
        model = self._morton_model(self.DEVICE, dense_layers=[0, 1], expand_timesteps=True)
        hs, ts, enc = self._morton_inputs(self.DEVICE, expand_timesteps=True)
        with pytest.raises(ValueError, match="one timestep per token"), torch.inference_mode():
            model(hidden_states=hs, timestep=ts[:, :-1], encoder_hidden_states=enc)

    @torch.no_grad()
    def test_morton_token_order_runs_sparse_sol_layer(self):
        """Morton order through a routed Sol-Attn layer: layer 0 dense, layer 1 sparse.
        The CuTe kernel must actually run (kernel census) and produce finite output."""
        from tensorrt_llm._torch.visual_gen.cute_dsl_kernels.blackwell import sol_attn_backend

        probe = torch.empty(1, 64, 1, 128, device=self.DEVICE, dtype=torch.bfloat16)
        if not sol_attn_backend.sol_attn_supported(probe):
            pytest.skip(sol_attn_backend.sol_attn_ineligible_reason(probe))

        model = self._morton_model(self.DEVICE, dense_layers=[0])
        hs, ts, enc = self._morton_inputs(self.DEVICE, expand_timesteps=False)
        before = sol_attn_backend.get_sol_attn_stats()["kernel_calls"]
        with torch.inference_mode():
            out = model(hidden_states=hs, timestep=ts, encoder_hidden_states=enc)
        torch.cuda.synchronize()
        assert sol_attn_backend.get_sol_attn_stats()["kernel_calls"] > before
        assert out.shape == hs.shape
        assert torch.isfinite(out.float()).all()

    @torch.no_grad()
    def test_allclose_to_hf(self):
        """TRT-LLM output matches HuggingFace when weights are shared (2 layers, random init)."""
        cfg = {
            **WAN_1_3B_CONFIG,
            "num_layers": 2,
            "hidden_size": WAN_1_3B_CONFIG["num_attention_heads"]
            * WAN_1_3B_CONFIG["attention_head_dim"],
        }
        dtype = torch.bfloat16

        hf = (
            HFWanTransformer3DModel(
                patch_size=cfg["patch_size"],
                num_attention_heads=cfg["num_attention_heads"],
                attention_head_dim=cfg["attention_head_dim"],
                in_channels=cfg["in_channels"],
                out_channels=cfg["out_channels"],
                text_dim=cfg["text_dim"],
                freq_dim=cfg["freq_dim"],
                ffn_dim=cfg["ffn_dim"],
                num_layers=cfg["num_layers"],
                cross_attn_norm=cfg["cross_attn_norm"],
                qk_norm=cfg["qk_norm"],
                eps=cfg["eps"],
            )
            .to(self.DEVICE, dtype=dtype)
            .eval()
        )
        trtllm = (
            WanTransformer3DModel(model_config=_make_model_config(cfg))
            .to(self.DEVICE, dtype=dtype)
            .eval()
        )
        loaded = _load_weights_from_hf(trtllm, hf.state_dict())
        print(f"\n  Loaded {loaded} weight tensors HF → TRT-LLM")

        hs, ts, enc = _transformer_inputs(str(self.DEVICE))
        with torch.backends.cuda.sdp_kernel(
            enable_flash=False, enable_math=True, enable_mem_efficient=False
        ):
            hf_out = hf(
                hidden_states=hs, timestep=ts, encoder_hidden_states=enc, return_dict=False
            )[0].float()
            trt_out = trtllm(
                hidden_states=hs,
                timestep=_normalize_wan_timestep(ts),
                encoder_hidden_states=enc,
            ).float()

        torch.testing.assert_close(trt_out, hf_out, atol=0.4, rtol=0.4)


# ============================================================================
# T2V correctness test — Wan2.1-T2V-1.3B
# ============================================================================


@pytest.mark.integration
@pytest.mark.wan_t2v
class TestWanT2VTransformerCorrectness:
    """Output of our T2V transformer must match HF WanTransformer3DModel.

    Model: Wan2.1-T2V-1.3B-Diffusers
      hidden_size=1536, 30 layers, 12 heads, patch_size=(1,2,2)

    Input shape:
      latent  (1, 16, 1, 60, 104)  — 480/8=60, 832/8=104, 1 latent frame
      text    (1, 77, 4096)
      timestep (1,)

    Post-patch sequence length: 1 * (60/2) * (104/2) = 1560 tokens.
    """

    @pytest.fixture(scope="class")
    def t2v_models(self):
        hf_model, our_model = _load_models(get_checkpoint("Wan2.1-T2V-1.3B-Diffusers"))
        yield hf_model, our_model
        del hf_model, our_model
        torch.cuda.empty_cache()

    def test_cosine_similarity(self, t2v_models):
        hf_model, our_model = t2v_models

        torch.manual_seed(42)
        B, C, T, H, W = 1, 16, 1, 60, 104
        text_seq_len = 77

        hidden_states = torch.randn(B, C, T, H, W, device=DEVICE, dtype=DTYPE)
        timestep = torch.tensor([500.0], device=DEVICE, dtype=torch.float32)
        encoder_hidden_states = torch.randn(B, text_seq_len, 4096, device=DEVICE, dtype=DTYPE)

        with torch.no_grad():
            hf_out = hf_model(
                hidden_states=hidden_states,
                timestep=timestep,
                encoder_hidden_states=encoder_hidden_states,
                return_dict=False,
            )[0]

            our_out = our_model(
                hidden_states=hidden_states,
                timestep=_normalize_wan_timestep(timestep),
                encoder_hidden_states=encoder_hidden_states,
            )

        cos_sim = _cosine_similarity(our_out, hf_out)
        max_diff = (our_out.float() - hf_out.float()).abs().max().item()
        print(f"\n  T2V 480x832 cosine_similarity={cos_sim:.6f}  max_diff={max_diff:.6f}")
        print(f"  our_out.shape={our_out.shape}  hf_out.shape={hf_out.shape}")

        assert cos_sim >= COS_SIM_THRESHOLD, (
            f"T2V cosine similarity {cos_sim:.6f} < {COS_SIM_THRESHOLD}. max_diff={max_diff:.6f}"
        )


# ============================================================================
# I2V correctness test — Wan2.1-I2V-14B-480P
# ============================================================================


@pytest.mark.integration
@pytest.mark.wan_i2v
class TestWanI2VTransformerCorrectness:
    """Output of our I2V transformer must match HF WanTransformer3DModel.

    Model: Wan2.1-I2V-14B-480P-Diffusers
      hidden_size=5120, 40 layers, 40 heads, patch_size=(1,2,2)
      in_channels=36 (16 video + 4 mask + 16 condition), add_k_proj present

    Input shape:
      latent        (1, 36, 1, 60, 104)  — 36ch I2V, 480/8=60, 832/8=104
      text          (1, 512, 4096)        — 512 required by hardcoded I2V split
      image_embeds  (1, 257, 1280)        — CLIP ViT-H/14 (256 patches + CLS)
      timestep      (1,)

    Post-patch sequence length: 1 * 30 * 52 = 1560 tokens.
    Cross-attention: image context = total_len - 512 = 257 tokens,
                     text context  = 512 tokens.
    """

    @pytest.fixture(scope="class")
    def i2v_models(self):
        hf_model, our_model = _load_models(get_checkpoint("Wan2.1-I2V-14B-480P-Diffusers"))
        yield hf_model, our_model
        del hf_model, our_model
        torch.cuda.empty_cache()

    def test_cosine_similarity(self, i2v_models):
        hf_model, our_model = i2v_models

        torch.manual_seed(42)
        B, C, T, H, W = 1, 36, 1, 60, 104
        text_seq_len = 512  # hardcoded split in I2V cross-attention
        img_seq_len = 257  # CLIP ViT-H/14 tokens
        img_embed_dim = 1280  # CLIP ViT-H/14 embed dim

        hidden_states = torch.randn(B, C, T, H, W, device=DEVICE, dtype=DTYPE)
        timestep = torch.tensor([500.0], device=DEVICE, dtype=torch.float32)
        encoder_hidden_states = torch.randn(B, text_seq_len, 4096, device=DEVICE, dtype=DTYPE)
        image_embeds = torch.randn(B, img_seq_len, img_embed_dim, device=DEVICE, dtype=DTYPE)

        with torch.no_grad():
            hf_out = hf_model(
                hidden_states=hidden_states,
                timestep=timestep,
                encoder_hidden_states=encoder_hidden_states,
                encoder_hidden_states_image=image_embeds,
                return_dict=False,
            )[0]

            our_out = our_model(
                hidden_states=hidden_states,
                timestep=_normalize_wan_timestep(timestep),
                encoder_hidden_states=encoder_hidden_states,
                encoder_hidden_states_image=image_embeds,
            )

        cos_sim = _cosine_similarity(our_out, hf_out)
        max_diff = (our_out.float() - hf_out.float()).abs().max().item()
        print(f"\n  I2V 480x832 cosine_similarity={cos_sim:.6f}  max_diff={max_diff:.6f}")
        print(f"  our_out.shape={our_out.shape}  hf_out.shape={hf_out.shape}")

        assert cos_sim >= COS_SIM_THRESHOLD, (
            f"I2V cosine similarity {cos_sim:.6f} < {COS_SIM_THRESHOLD}. max_diff={max_diff:.6f}"
        )
