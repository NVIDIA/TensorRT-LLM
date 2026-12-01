# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FLUX 3 VAE modes (pipeline_config.vae_mode): the API, key map, hardware gate and
fallbacks (cpu_only), each custom op against its reference, and the exact / fp8 VAEs
against the eager FP32 Diffusers VAE on the klein checkpoint."""

import math
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from diffusers.models.autoencoders.autoencoder_kl_flux2 import AutoencoderKLFlux2
from flux3_test_utils import tiny_vae
from utils.llm_data import get_checkpoint

# Importing the models package registers every pipeline.
from tensorrt_llm._torch.visual_gen import models  # noqa: F401
from tensorrt_llm._torch.visual_gen.models.flux3 import fast_vae
from tensorrt_llm._torch.visual_gen.models.flux3.fast_vae import api as fast_vae_api
from tensorrt_llm._torch.visual_gen.models.flux3.fast_vae import fast as fast_vae_fast
from tensorrt_llm._torch.visual_gen.models.flux3.fast_vae import modules
from tensorrt_llm._torch.visual_gen.pipeline_registry import PIPELINE_REGISTRY

#: The klein VAE's Diffusers config (vae/config.json), so the key map is checked on CPU.
KLEIN_VAE_CONFIG = dict(
    in_channels=3,
    out_channels=3,
    down_block_types=("DownEncoderBlock2D",) * 4,
    up_block_types=("UpDecoderBlock2D",) * 4,
    block_out_channels=(128, 256, 512, 512),
    layers_per_block=2,
    latent_channels=32,
    norm_num_groups=32,
    mid_block_add_attention=True,
    patch_size=(2, 2),
    batch_norm_eps=1e-4,
)


KLEIN_SUBDIR = "flux-3-image-klein"


def _capability() -> tuple[int, int] | None:
    return torch.cuda.get_device_capability() if torch.cuda.is_available() else None


requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA GPU")
requires_sm80 = pytest.mark.skipif(
    _capability() is None or _capability() < (8, 0), reason="requires SM80+ (split-TF32 dots)"
)
requires_fp8_gpu = pytest.mark.skipif(
    _capability() not in fast_vae.FP8_CAPABILITIES, reason="requires a vae_mode='fp8' GPU (SM120)"
)
requires_cudnn_frontend = pytest.mark.skipif(
    not __import__("importlib").util.find_spec("cudnn"), reason="requires nvidia-cudnn-frontend"
)


def _psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    """PSNR in dB of images in [-1, 1] (peak-to-peak 2)."""
    mse = (a.float() - b.float()).pow(2).mean().item()
    return float("inf") if mse == 0 else 10 * math.log10(4.0 / mse)


# =============================================================================
# CPU: API, key map, hardware gate, defaults
# =============================================================================


@pytest.mark.cpu_only
def test_vae_mode_values() -> None:
    assert fast_vae.VAE_MODES == ("fp32", "exact", "fp8")
    assert fast_vae.DEFAULT_VAE_MODE == "fp32"
    for mode in fast_vae.VAE_MODES:
        assert fast_vae.validate_vae_mode(mode) == mode
    for bad in ("FP8", "bf16", None, 1):
        with pytest.raises(ValueError, match="vae_mode must be one of"):
            fast_vae.validate_vae_mode(bad)


@pytest.mark.cpu_only
@pytest.mark.parametrize("name", ["Flux3ModularPipeline", "Flux3DistilledModularPipeline"])
def test_registry_defaults_vae_mode_fp32(name: str) -> None:
    entry = PIPELINE_REGISTRY[name]
    assert entry.defaults["vae_mode"] == "fp32"
    assert entry.defaults["variant"] is None


@pytest.mark.cpu_only
@pytest.mark.parametrize("fp8_decoder", [False, True])
def test_key_map_is_complete_both_ways(fp8_decoder: bool) -> None:
    with torch.device("meta"):
        diffusers = AutoencoderKLFlux2(**KLEIN_VAE_CONFIG)
        parts = modules.VAEModules(fp8_decoder=fp8_decoder, exact_decoder=True)
    keys = set(diffusers.state_dict().keys())
    key_map = modules.check_key_map(parts, keys)
    # Every module key maps; every Diffusers key but the caller's BatchNorm is consumed.
    assert set(key_map) == set(parts.state_dict().keys())
    assert set(key_map.values()) == keys - set(modules.DIFFUSERS_CALLER_KEYS)
    # Shapes agree up to the 1x1 conv / linear reshape.
    own, theirs = parts.state_dict(), diffusers.state_dict()
    for key, dkey in key_map.items():
        assert own[key].numel() == theirs[dkey].numel(), (key, dkey)
    # Spot-check the non-obvious renames.
    assert key_map["decoder.up.0.block.0.nin_shortcut.weight"] == (
        "decoder.up_blocks.3.resnets.0.conv_shortcut.weight"
    )
    assert (
        key_map["decoder.up.3.upsample.conv.bias"] == "decoder.up_blocks.0.upsamplers.0.conv.bias"
    )
    assert key_map["encoder.quant_conv.weight"] == "quant_conv.weight"
    assert key_map["decoder.mid.attn_1.proj_out.weight"] == (
        "decoder.mid_block.attentions.0.to_out.0.weight"
    )


@pytest.mark.cpu_only
def test_key_map_rejects_missing_and_stray_keys() -> None:
    with torch.device("meta"):
        diffusers = AutoencoderKLFlux2(**KLEIN_VAE_CONFIG)
        parts = modules.VAEModules(fp8_decoder=False, exact_decoder=True)
    keys = set(diffusers.state_dict().keys())
    with pytest.raises(KeyError, match="lacks"):
        modules.check_key_map(parts, keys - {"decoder.conv_in.weight"})
    with pytest.raises(KeyError, match="no part consumes"):
        modules.check_key_map(parts, keys | {"extra.weight"})
    with pytest.raises(KeyError, match="not consumed"):
        modules.check_key_map(parts, keys | {"decoder.up_blocks.9.resnets.0.conv1.weight"})


@pytest.mark.cpu_only
def test_subpixel_weight_matches_nearest_upsample_conv() -> None:
    """nearest-2x + conv3x3(pad 1) == conv_transpose2d(stride 2, pad 1) with the sub-pixel
    weight (fp64 on the CPU, so only the algebra is checked)."""
    from tensorrt_llm._torch.visual_gen.models.flux3.fast_vae.ops import subpixel_transpose_weight

    torch.manual_seed(0)
    x = torch.randn(2, 6, 7, 5, dtype=torch.float64)
    w = torch.randn(4, 6, 3, 3, dtype=torch.float64)
    b = torch.randn(4, dtype=torch.float64)
    ref = F.conv2d(F.interpolate(x, scale_factor=2.0, mode="nearest"), w, b, padding=1)
    out = F.conv_transpose2d(x, subpixel_transpose_weight(w), b, stride=2, padding=1)
    torch.testing.assert_close(out, ref, rtol=0, atol=1e-12)


@pytest.mark.cpu_only
def test_fp32_mode_is_the_diffusers_vae() -> None:
    """Default off: vae_mode='fp32' runs the Diffusers module's own encode / decode."""
    vae = tiny_vae()
    wrapped = fast_vae.build_flux3_vae(vae, "fp32", torch.device("cpu"))
    assert type(wrapped) is fast_vae.Flux3VAE and wrapped.mode == "fp32"
    assert wrapped.vae is vae
    torch.manual_seed(0)
    images = torch.rand(1, 3, 32, 32) * 2 - 1
    with torch.no_grad():
        latents = vae.encode(images).latent_dist.mode()
        decoded = vae.decode(latents, return_dict=False)[0]
    assert torch.equal(wrapped.encode(images), latents)
    assert torch.equal(wrapped.decode(latents), decoded)
    mean, std = wrapped.bn_mean_std(torch.device("cpu"), torch.float32)
    assert torch.equal(mean.flatten(), vae.bn.running_mean)
    assert torch.equal(std.flatten(), torch.sqrt(vae.bn.running_var + vae.config.batch_norm_eps))
    wrapped.warmup([(32, 32)])  # nothing to build


@pytest.mark.cpu_only
def test_hardware_gate() -> None:
    cuda0 = torch.device("cuda", 0)
    assert fast_vae.check_vae_mode("fp32", torch.device("cpu")) == "fp32"
    with pytest.raises(RuntimeError, match="runs on a CUDA device"):
        fast_vae.check_vae_mode("exact", torch.device("cpu"))
    with pytest.raises(RuntimeError, match="runs on a CUDA device"):
        fast_vae.check_vae_mode("fp8", torch.device("cpu"))
    with patch.object(torch.cuda, "get_device_name", return_value="GPU"):
        assert fast_vae.check_vae_mode("exact", cuda0) == "exact"
        for capability in ((8, 0), (8, 9), (9, 0), (10, 0), (7, 5)):
            with patch.object(torch.cuda, "get_device_capability", return_value=capability):
                with pytest.raises(RuntimeError, match="vae_mode='fp8' runs on sm_120"):
                    fast_vae.check_vae_mode("fp8", cuda0)
        with (
            patch.object(torch.cuda, "get_device_capability", return_value=(12, 0)),
            patch.object(fast_vae_api.importlib.util, "find_spec", return_value=None),
        ):
            with pytest.raises(RuntimeError, match="nvidia-cudnn-frontend"):
                fast_vae.check_vae_mode("fp8", cuda0)


@pytest.mark.cpu_only
def test_pipeline_rejects_unknown_vae_mode() -> None:
    from types import SimpleNamespace

    from tensorrt_llm._torch.visual_gen.models.flux3.pipeline_flux3 import Flux3DistilledPipeline

    config = SimpleNamespace(
        primary_pretrained_config=SimpleNamespace(flow_map=True, num_attention_heads=24),
        cpu_offload_config=SimpleNamespace(enable=False),
        cache=None,
        cuda_graph=SimpleNamespace(enable=False),
        attention=SimpleNamespace(sparse_attention_config=None, quant_attention_config=None),
        extra_attrs={"vae_mode": "fp16"},
    )
    with pytest.raises(ValueError, match="vae_mode must be one of"):
        Flux3DistilledPipeline._check_pipeline_config(config)


# =============================================================================
# GPU: ops against their references
# =============================================================================


@requires_fp8_gpu
@requires_cudnn_frontend
@pytest.mark.parametrize(
    "cin,cout,hw,bias,residual",
    [
        (512, 512, 32, "bf16", False),
        (512, 512, 32, "bf16", True),
        (256, 256, 64, "fp32", True),
        (128, 128, 64, None, False),
    ],
)
def test_fp8_conv3x3_matches_reference(
    cin: int, cout: int, hw: int, bias: str | None, residual: bool
) -> None:
    from tensorrt_llm._torch.visual_gen.models.flux3.fast_vae import ops

    torch.manual_seed(0)
    x = torch.randn(1, cin, hw, hw, device="cuda").contiguous(memory_format=torch.channels_last)
    s_x = (x.abs().amax() / 448).reshape(1)
    xq = (x / s_x).to(torch.float8_e4m3fn)
    wq, s_w = modules.quantize_conv3x3_weight(torch.randn(cout, cin, 3, 3, device="cuda") * 0.02)
    b = None
    if bias is not None:
        b = torch.randn(
            cout, device="cuda", dtype=torch.float32 if bias == "fp32" else torch.bfloat16
        )
    r = None
    if residual:
        r = torch.randn(1, cout, hw, hw, device="cuda", dtype=torch.bfloat16)
        r = r.contiguous(memory_format=torch.channels_last)
    out = ops.fp8_conv3x3(xq, s_x, wq, s_w, b, r)
    ref = ops.fp8_conv3x3_reference(xq, s_x, wq, s_w, b, r)
    assert out.dtype == torch.bfloat16 and out.is_contiguous(memory_format=torch.channels_last)
    # Same operands, FP32 accumulation in another order: within one BF16 rounding step.
    torch.testing.assert_close(out.float(), ref.float(), rtol=2**-7, atol=1e-2)


@requires_fp8_gpu
@requires_cudnn_frontend
@pytest.mark.parametrize("c,hw", [(512, 32), (256, 64)])
def test_subpixel_up_conv_matches_reference(c: int, hw: int) -> None:
    from tensorrt_llm._torch.visual_gen.models.flux3.fast_vae import ops

    torch.manual_seed(0)
    x = torch.randn(1, c, hw, hw, device="cuda", dtype=torch.bfloat16)
    x = x.contiguous(memory_format=torch.channels_last)
    wt = ops.subpixel_transpose_weight(torch.randn(c, c, 3, 3, device="cuda") * 0.02)
    bias = torch.randn(c, device="cuda")
    out = ops.subpixel_up_conv(x, wt.to(torch.bfloat16), bias)
    ref = ops.subpixel_up_conv_reference(x, wt, bias)
    assert out.shape == (1, c, 2 * hw, 2 * hw)
    torch.testing.assert_close(out.float(), ref.float(), rtol=2**-7, atol=1e-2)


@requires_fp8_gpu
@pytest.mark.parametrize("t", [16384])
def test_split_attn_e4m3_matches_reference(t: int) -> None:
    from tensorrt_llm._torch.visual_gen.models.flux3.fast_vae import ops

    c = 512
    assert ops.split_attn_supported(c, t) and ops.split_attn_supported(c, 65536)
    assert not ops.split_attn_supported(c, 96 * 96)
    torch.manual_seed(0)
    q = torch.randn(t, c, device="cuda", dtype=torch.bfloat16).t()  # [C, T], strides (1, C)
    k = torch.randn(t, c, device="cuda", dtype=torch.bfloat16).t()
    v = torch.randn(c, t, device="cuda")
    sv = v.abs().amax(dim=-1) / 448
    vq = (v / sv[:, None]).to(torch.float8_e4m3fn).contiguous()
    scale = c**-0.5
    out = ops.split_attn_e4m3(q, k, vq, sv, scale)
    ref = ops.split_attn_e4m3_reference(q, k, vq, sv, scale)
    assert out.shape == (t, c)
    # P rounds to E4M3 in both; a row max or sum in another order can flip one rounding.
    err = (out.float() - ref.float()).abs()
    assert err.mean().item() < 2e-3 * ref.float().abs().mean().item() + 1e-4
    torch.testing.assert_close(out.float(), ref.float(), rtol=0.05, atol=0.02)


@requires_sm80
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_add_norm_swish_conv_out_matches_reference(dtype: torch.dtype) -> None:
    from tensorrt_llm._torch.visual_gen.models.flux3.fast_vae import ops

    torch.manual_seed(0)
    n, c, h, w = 1, 128, 70, 130  # not multiples of the tile
    cl = torch.channels_last
    x = torch.randn(n, c, h, w, device="cuda", dtype=dtype).contiguous(memory_format=cl)
    r = torch.randn(n, c, h, w, device="cuda", dtype=dtype).contiguous(memory_format=cl)
    r_bias = torch.randn(c, device="cuda", dtype=dtype)
    s = x + (r + r_bias.view(1, -1, 1, 1))
    norm_w, norm_b = torch.randn(c, device="cuda"), torch.randn(c, device="cuda")
    scale, shift = modules.group_norm_channel_affine(s, 32, norm_w, norm_b, 1e-6)
    weight = torch.randn(3, c, 3, 3, device="cuda") * 0.05
    bias = torch.randn(3, device="cuda")
    out = ops.add_norm_swish_conv_out_3x3(x, r, r_bias, scale, shift, weight, bias)
    ref = ops.add_norm_swish_conv_out_3x3_reference(x, r, r_bias, scale, shift, weight, bias)
    assert out.dtype == torch.float32 and out.shape == (n, 3, h, w)
    # Split-TF32 products (FP32-level error) accumulated in another order.
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)


# =============================================================================
# GPU: exact / fp8 VAEs on the klein checkpoint
# =============================================================================


def _klein_dir() -> Path:
    """The klein checkpoint; raises FileNotFoundError when LLM_MODELS_ROOT lacks it."""
    return Path(get_checkpoint(KLEIN_SUBDIR))


def _load_klein_vae() -> AutoencoderKLFlux2:
    return (
        AutoencoderKLFlux2.from_pretrained(_klein_dir() / "vae", torch_dtype=torch.float32)
        .cuda()
        .eval()
    )


def _test_image(size: int) -> torch.Tensor:
    """A natural image from the checkpoint's assets, center-cropped and resized to size^2,
    as [1, 3, size, size] in [-1, 1]."""
    import numpy as np
    import PIL.Image

    with PIL.Image.open(_klein_dir() / "teaser.jpg") as image:
        image = image.convert("RGB")
        side = min(image.size)
        left, top = (image.width - side) // 2, (image.height - side) // 2
        image = image.crop((left, top, left + side, top + side)).resize((size, size))
        array = np.asarray(image, dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(array).permute(2, 0, 1)[None].cuda()


@pytest.fixture(scope="module")
def klein_reference() -> tuple[AutoencoderKLFlux2, torch.Tensor, torch.Tensor, torch.Tensor]:
    """(eager FP32 Diffusers VAE, image, its latents, its decode) at 1024^2, TF32 off."""
    if not torch.cuda.is_available():
        pytest.skip("requires a CUDA GPU")
    from tensorrt_llm._torch.visual_gen.models.flux3.fast_vae.ops import (
        true_fp32_conv,
        true_fp32_matmul,
    )

    vae = _load_klein_vae()
    image = _test_image(1024)
    with torch.inference_mode(), true_fp32_conv(), true_fp32_matmul():
        latents = vae.encode(image).latent_dist.mode()
        decoded = vae.decode(latents, return_dict=False)[0]
    return vae, image, latents, decoded


@requires_cuda
@requires_sm80
def test_exact_matches_eager_fp32(klein_reference: tuple) -> None:
    """vae_mode='exact' matches the eager FP32 VAE within FP32 rounding (both TF32 off)."""
    from tensorrt_llm._torch.visual_gen.models.flux3.fast_vae.ops import (
        true_fp32_conv,
        true_fp32_matmul,
    )

    _, image, latents, decoded = klein_reference
    vae = fast_vae.build_flux3_vae(_load_klein_vae(), "exact", torch.device("cuda"))
    with true_fp32_conv(), true_fp32_matmul():
        vae.warmup([(1024, 1024)])
        assert ("encode", (1, 3, 1024, 1024)) in vae._warm, "exact encoder did not compile"
        assert ("decode", (1, 32, 128, 128)) in vae._warm, "exact decoder did not compile"
        out_latents = vae.encode(image)
        out_image = vae.decode(latents)
    # Each threshold is about 10x the error measured on SM120.
    lat_err = (out_latents - latents).abs().max().item()
    assert lat_err < 1e-3 * latents.abs().max().item(), lat_err
    assert _psnr(out_image, decoded) > 90.0
    assert (out_image - decoded).abs().max().item() < 5e-3


@requires_fp8_gpu
@requires_cudnn_frontend
def test_fp8_decode_quality_and_fallback(klein_reference: tuple) -> None:
    """vae_mode='fp8' decodes a natural image's latents close to FP32 (PSNR, LPIPS), and
    falls back to the exact decoder for unsupported shapes."""
    _, _, latents, decoded = klein_reference
    vae = fast_vae.build_flux3_vae(_load_klein_vae(), "fp8", torch.device("cuda"))
    assert vae.supports_output_size(1024, 1024) and vae.supports_output_size(2048, 2048)
    # The split attention takes T = H/8 * W/8 with T/256 a power of two <= 64 or a multiple
    # of 64: 1024x512 (T = 8192) qualifies, 768x768 (T = 9216) and 1536x1536 do not.
    assert vae.supports_output_size(1024, 512)
    assert not vae.supports_output_size(768, 768) and not vae.supports_output_size(1536, 1536)
    assert not vae.supports_output_size(1024, 1000)
    # The logger is shared, so count only the fallback warning (cuDNN plan notes also warn).
    with patch.object(fast_vae_fast.logger, "warning") as warning:
        vae.warmup([(1024, 1024), (768, 768)])
    assert ("decode_fp8", (1, 32, 128, 128)) in vae._warm
    assert ("decode", (1, 32, 96, 96)) in vae._warm  # 768^2 warms the exact decoder
    out = vae.decode(latents)
    psnr = _psnr(out, decoded)
    assert psnr > 33.0, psnr
    import lpips

    scorer = lpips.LPIPS(net="alex", verbose=False).cuda().eval()
    with torch.no_grad():
        score = scorer(out.clamp(-1, 1), decoded.clamp(-1, 1)).item()
    assert score < 0.02, score

    # Shape fallback: 768^2 and batch 2 decode with the exact decoder, with one warning.
    small = latents[..., :96, :96].contiguous()
    with patch.object(fast_vae_fast.logger, "warning", warning):
        out_small = vae.decode(small)
        vae.decode(small)
    fallback = [c for c in warning.call_args_list if "exact decoder" in c.args[0]]
    assert len(fallback) == 1, fallback  # once per shape, at warmup
    with torch.inference_mode():
        ref_small = vae.vae.decode(small, return_dict=False)[0]
    assert _psnr(out_small, ref_small) > 60.0
    assert vae._decode_kind(torch.cat([latents, latents])) == "decode"


@requires_cuda
def test_fp8_mode_rejected_off_sm120() -> None:
    if _capability() in fast_vae.FP8_CAPABILITIES:
        pytest.skip("this GPU runs vae_mode='fp8'")
    with pytest.raises(RuntimeError, match="vae_mode='fp8' runs on"):
        fast_vae.build_flux3_vae(tiny_vae().cuda(), "fp8", torch.device("cuda"))


@requires_cuda
def test_fast_modes_reject_other_vae_architectures() -> None:
    with pytest.raises(ValueError, match="klein VAE architecture"):
        fast_vae.build_flux3_vae(tiny_vae().cuda(), "exact", torch.device("cuda"))


@requires_cuda
def test_exact_unwarmed_shape_runs_eager() -> None:
    """A shape warmup did not compile runs the eager Diffusers VAE (no request-time
    compile)."""
    vae = fast_vae.build_flux3_vae(_load_klein_vae(), "exact", torch.device("cuda"))
    torch.manual_seed(0)
    images = torch.rand(1, 3, 64, 64, device="cuda") * 2 - 1
    with torch.inference_mode():
        expected = vae.vae.encode(images).latent_dist.mode()
    with patch.object(vae, "_compiled", {}):  # any compiled call would raise KeyError
        out = vae.encode(images)
        decoded = vae.decode(expected)
    torch.testing.assert_close(out, expected)
    assert decoded.shape == (1, 3, 64, 64)
