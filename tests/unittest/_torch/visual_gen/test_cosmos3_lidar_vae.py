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
"""Tests for the Cosmos3-Nano-Transfer-Auto LiDAR VAE port.

CPU tests use tiny random configs; the checkpoint test loads the real LiDAR VAE strictly.
"""

import contextlib
import copy
import json
import math
import os

import pytest
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from utils.llm_data import get_checkpoint

from tensorrt_llm._torch.visual_gen.models.cosmos3.lidar_vae import (
    Cosmos3LidarVAE,
    LidarVAEConfig,
    circular_neighborhood_attention,
    full_fp32_math,
    limit_streaming_cache,
    metric_lidar_to_network,
    natten_window_start,
    neighborhood_attention_2d,
    network_lidar_to_metric,
)

TRANSFER_AUTO_CHECKPOINT = "Cosmos3-Nano-Transfer-Auto"
NUM_CHECKPOINT_TENSORS = 297


def _tiny_config_dict():
    network_config = {
        "resolution": [16, 64],
        "in_channels": 3,
        "out_channels": 3,
        "z_dim": 4,
        "base_channels": 16,
        "patch_size": [2, 2],
        "window_size": [3, 5],
        "depths": [1, 1, 1],
        "num_heads": [2, 2, 2],
        "dilation": [1, 1, 1],
        "temporal_downsample": [False, False],
        "temporal_upsample": [False, False],
        "mlp_ratio": 2.0,
        "bottleneck_3d_max_t": 32,
        "circular_padding": True,
        "formulation": "VAE",
        "positional_embedding": "learnable_embedding",
        "bottleneck_3d": True,
        "bottleneck_3d_causal_time": True,
        "bottleneck_3d_rope": True,
        "temporal_mixer": "attention",
        "predict_validity": False,
        "mask_as_input": False,
        "temporal_first_frame_special": False,
        "temporal_expand_wan_style": False,
        "out_patch_size": None,
        "decoder_depths": None,
        "decoder_num_heads": None,
        "decoder_dilation": None,
        "decoder_temporal_upsample": None,
        "dropout": 0.0,
        "mapping_depth": 2,
    }
    return {
        "apply_validity_mask": True,
        "dtype": "float32",
        "fps": 10.0,
        "latent_channels": 4,
        "network_config": network_config,
        "range_projection": {
            "min_range_m": 5.0,
            "max_range_m": 100.0,
            "native_height": 16,
            "native_width": 120,
            "semantic_height": 16,
            "semantic_width": 60,
            "model_width": 64,
            "validity_threshold": 0.5,
            "sensor": "pandar128",
            "intensity_encoding": "unit",
            "invalid_range_m": 0.0,
        },
        "sample_posterior": False,
        "spatial_compression": [8, 8],
        "streaming_chunk_frames": 20,
        "streaming_context_frames": 21,
        "temporal_compression_factor": 1,
    }


def _tiny_model(seed=0):
    torch.manual_seed(seed)
    model = Cosmos3LidarVAE(LidarVAEConfig.from_dict(_tiny_config_dict()))
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("spatial_pe.embedding"):
                param.normal_(std=0.5)
            elif name.endswith(".bias"):
                param.normal_(std=0.1)
    return model.eval()


def _random_metric_clip(num_frames, height=16, width=64, seed=0):
    gen = torch.Generator().manual_seed(seed)
    range_m = torch.rand(1, 1, num_frames, height, width, generator=gen) * 110.0
    intensity = torch.rand(1, 1, num_frames, height, width, generator=gen)
    mask = (torch.rand(1, 1, num_frames, height, width, generator=gen) > 0.3).float()
    return torch.cat([range_m, intensity, mask], dim=1)


# ------------------------------------------------------------------------------------------
# Neighborhood attention
# ------------------------------------------------------------------------------------------


def _natten_centre_window(length, kernel):
    """Window bounds per query from NATTEN's centre-clamp rule (natten/backends/flex.py)."""
    left = kernel // 2
    right = kernel // 2 + (kernel % 2 - 1)
    bounds = []
    for i in range(length):
        centre = min(max(i, left), length - 1 - right)
        bounds.append((centre - left, centre + right))
    return bounds


def _dense_reference(q, k, v, allowed):
    """Masked dense attention in float64; ``allowed`` is ``[H*W, H*W]`` (query, key)."""
    b, h, w, n, d = q.shape
    qf = q.double().reshape(b, h * w, n, d).transpose(1, 2)
    kf = k.double().reshape(b, h * w, n, d).transpose(1, 2)
    vf = v.double().reshape(b, h * w, n, d).transpose(1, 2)
    logits = qf @ kf.transpose(-1, -2)
    logits = logits.masked_fill(~allowed, float("-inf"))
    out = logits.softmax(-1) @ vf
    return out.transpose(1, 2).reshape(b, h, w, n, d)


def _natten_allowed(h, w, kh, kw):
    rows = _natten_centre_window(h, kh)
    cols = _natten_centre_window(w, kw)
    allowed = torch.zeros(h * w, h * w, dtype=torch.bool)
    for qi in range(h):
        for qj in range(w):
            r0, r1 = rows[qi]
            c0, c1 = cols[qj]
            for ki in range(r0, r1 + 1):
                for kj in range(c0, c1 + 1):
                    allowed[qi * w + qj, ki * w + kj] = True
    return allowed


def _random_qkv(shape, seed):
    gen = torch.Generator().manual_seed(seed)
    q = F.normalize(torch.randn(shape, generator=gen), dim=-1) * math.sqrt(10.0)
    k = F.normalize(torch.randn(shape, generator=gen), dim=-1) * math.sqrt(10.0)
    v = torch.randn(shape, generator=gen)
    return q, k, v


@pytest.mark.cpu_only
@pytest.mark.parametrize("length,kernel", [(10, 3), (10, 4), (7, 7), (45, 45), (948, 45), (5, 1)])
def test_window_start_matches_natten_centre_rule(length, kernel):
    starts = natten_window_start(length, kernel, torch.device("cpu")).tolist()
    expected = [lo for lo, _ in _natten_centre_window(length, kernel)]
    assert starts == expected
    assert all(hi - lo + 1 == kernel for lo, hi in _natten_centre_window(length, kernel))


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "h,w,kh,kw,query_tile,max_elements",
    [
        (6, 20, 3, 5, None, 1 << 28),  # interior + both borders, default tile
        (5, 13, 5, 13, None, 1 << 28),  # kernel == input: full attention
        (7, 30, 3, 7, 4, 1),  # partial last tile; one batch item per slice
        (4, 11, 1, 1, None, 1 << 28),  # degenerate 1x1 window
        (9, 23, 5, 9, 16, 1 << 28),  # tile wider than the kernel
    ],
)
def test_neighborhood_attention_matches_dense_reference(h, w, kh, kw, query_tile, max_elements):
    q, k, v = _random_qkv((3, h, w, 2, 8), seed=h * 100 + w)
    out = neighborhood_attention_2d(
        q, k, v, (kh, kw), scale=1.0, query_tile=query_tile, max_gathered_elements=max_elements
    )
    ref = _dense_reference(q, k, v, _natten_allowed(h, w, kh, kw))
    torch.testing.assert_close(out.double(), ref, atol=2e-6, rtol=0)


@pytest.mark.cpu_only
def test_circular_neighborhood_attention_matches_wrapped_reference():
    h, w, kh, kw = 6, 24, 3, 7
    q, k, v = _random_qkv((2, h, w, 2, 8), seed=7)
    rows = _natten_centre_window(h, kh)
    allowed = torch.zeros(h * w, h * w, dtype=torch.bool)
    for qi in range(h):
        for qj in range(w):
            for ki in range(rows[qi][0], rows[qi][1] + 1):
                for kj in range(w):
                    if min((qj - kj) % w, (kj - qj) % w) <= kw // 2:
                        allowed[qi * w + qj, ki * w + kj] = True
    out = circular_neighborhood_attention(q, k, v, (kh, kw), scale=1.0)
    ref = _dense_reference(q, k, v, allowed)
    torch.testing.assert_close(out.double(), ref, atol=2e-6, rtol=0)
    plain = circular_neighborhood_attention(q, k, v, (kh, kw), scale=1.0, circular=False)
    torch.testing.assert_close(
        plain.double(), _dense_reference(q, k, v, _natten_allowed(h, w, kh, kw)), atol=2e-6, rtol=0
    )


@pytest.mark.cpu_only
def test_neighborhood_attention_rejects_oversized_kernel():
    q, k, v = _random_qkv((1, 4, 10, 1, 4), seed=0)
    with pytest.raises(ValueError, match="must fit"):
        neighborhood_attention_2d(q, k, v, (5, 3), scale=1.0)


# ------------------------------------------------------------------------------------------
# Range normalization
# ------------------------------------------------------------------------------------------


@pytest.mark.cpu_only
def test_metric_lidar_to_network_values():
    # Rays: valid mid-range, below min, above max, mask off, mask exactly 0.5, intensity > 1.
    range_m = torch.tensor([52.5, 3.0, 120.0, 30.0, 100.0, 5.0])
    intensity = torch.tensor([0.25, 0.5, 0.5, 0.5, 0.0, 1.5])
    mask = torch.tensor([1.0, 1.0, 1.0, 0.0, 0.5, 1.0])
    video = torch.stack([range_m, intensity, mask]).view(1, 3, 1, 1, 6)
    out = metric_lidar_to_network(video, min_range=5.0, max_range=100.0).view(3, 6)
    torch.testing.assert_close(out[0], torch.tensor([0.0, -1.0, -1.0, -1.0, 1.0, -1.0]))
    torch.testing.assert_close(out[1], torch.tensor([-0.5, -1.0, -1.0, -1.0, -1.0, 1.0]))
    torch.testing.assert_close(out[2], torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 1.0]))


@pytest.mark.cpu_only
def test_network_lidar_to_metric_values():
    norm_range = torch.tensor([0.0, 2.0, -1.0, 0.5])
    norm_intensity = torch.tensor([0.0, 1.0, -3.0, 0.5])
    logits = torch.tensor([3.0, 0.0, 5.0, -0.1])  # p = 0.95, 0.5 (kept), 0.99, 0.475
    raw = torch.stack([norm_range, norm_intensity, logits]).view(1, 3, 1, 1, 4)
    out = network_lidar_to_metric(raw, min_range=5.0, max_range=100.0, validity_threshold=0.5)
    out = out.view(3, 4)
    torch.testing.assert_close(out[0], torch.tensor([52.5, 100.0, 5.0, 0.0]))
    torch.testing.assert_close(out[1], torch.tensor([0.5, 1.0, 0.0, 0.0]))
    torch.testing.assert_close(out[2], torch.tensor([1.0, 1.0, 1.0, 0.0]))


# ------------------------------------------------------------------------------------------
# Model: shapes, latent statistics, streaming
# ------------------------------------------------------------------------------------------


@pytest.mark.cpu_only
@pytest.mark.parametrize("num_frames", [1, 20, 21, 41])
def test_encode_decode_shapes(num_frames):
    model = _tiny_model()
    clip = _random_metric_clip(num_frames)
    latent = model.encode(clip)
    assert latent.shape == (1, 4, num_frames, 2, 8)
    assert model.get_latent_num_frames(num_frames) == num_frames
    decoded = model.decode(latent)
    assert decoded.shape == (1, 3, num_frames, 16, 64)
    assert torch.isfinite(latent).all() and torch.isfinite(decoded).all()
    mask = decoded[:, 2]
    assert set(mask.unique().tolist()) <= {0.0, 1.0}
    assert (decoded[:, :2][mask.unsqueeze(1).expand(-1, 2, -1, -1, -1) == 0] == 0).all()
    valid_range = decoded[:, 0][mask == 1]
    assert ((valid_range >= 5.0) & (valid_range <= 100.0)).all()


@pytest.mark.cpu_only
def test_latent_statistics_are_applied():
    base = _tiny_model()
    shifted = copy.deepcopy(base)
    gen = torch.Generator().manual_seed(3)
    mean = torch.randn(1, 4, 1, 1, 1, generator=gen)
    std = torch.rand(1, 4, 1, 1, 1, generator=gen) + 0.5
    shifted.latent_mean.copy_(mean)
    shifted.latent_std.copy_(std)
    clip = _random_metric_clip(3)
    torch.testing.assert_close(shifted.encode(clip), (base.encode(clip) - mean) / std)
    latent = torch.randn(1, 4, 3, 2, 8, generator=gen)
    torch.testing.assert_close(shifted.decode_raw(latent), base.decode_raw(latent * std + mean))


@pytest.mark.cpu_only
def test_streaming_matches_single_pass_within_max_t():
    # With an unbounded cache and T <= bottleneck_3d_max_t, chunked streaming equals one pass
    # (reference transformer_vae.py:2072-2076).
    model = _tiny_model()
    clip = metric_lidar_to_network(_random_metric_clip(21), min_range=5.0, max_range=100.0)
    with torch.no_grad():
        chunked = model.encode_posterior_mean(clip, chunk_frames=20, context_frames=None)
        single = model.encode_posterior_mean(clip, chunk_frames=21, context_frames=None)
        torch.testing.assert_close(chunked, single, atol=1e-5, rtol=1e-5)
        latent = torch.randn(1, 4, 21, 2, 8, generator=torch.Generator().manual_seed(1))
        chunked = model.decode_network(latent, chunk_frames=20, context_frames=None)
        single = model.decode_network(latent, chunk_frames=21, context_frames=None)
        torch.testing.assert_close(chunked, single, atol=1e-5, rtol=1e-5)


@pytest.mark.cpu_only
def test_streaming_context_is_trimmed():
    model = _tiny_model()
    clip = _random_metric_clip(41)
    long_latent = model.encode(clip)
    short_latent = model.encode(clip[:, :, :21])
    # Chunk 0 (frames 0..19) is computed identically.
    torch.testing.assert_close(long_latent[:, :, :20], short_latent[:, :, :20], atol=1e-6, rtol=0)
    # Frame 20 opens chunk 1 of the 41-frame clip (1 cached frame of context) but is a trailing
    # 1-frame chunk of the 21-frame clip (20 cached frames): results must differ.
    assert not torch.allclose(long_latent[:, :, 20], short_latent[:, :, 20], atol=1e-4)
    # The bounded context also differs from an unbounded cache.
    network_in = metric_lidar_to_network(clip, min_range=5.0, max_range=100.0)
    with torch.no_grad():
        unbounded = model.encode_posterior_mean(network_in, chunk_frames=20, context_frames=None)
    unbounded = (unbounded - model.latent_mean) / model.latent_std
    torch.testing.assert_close(long_latent[:, :, :20], unbounded[:, :, :20], atol=1e-6, rtol=0)
    assert not torch.allclose(long_latent[:, :, 20:], unbounded[:, :, 20:], atol=1e-4)
    decoded_long = model.decode_raw(long_latent)
    decoded_short = model.decode_raw(long_latent[:, :, :21])
    torch.testing.assert_close(decoded_long[:, :, :20], decoded_short[:, :, :20], atol=1e-6, rtol=0)
    assert not torch.allclose(decoded_long[:, :, 20], decoded_short[:, :, 20], atol=1e-4)


@pytest.mark.cpu_only
def test_limit_streaming_cache():
    k = torch.arange(21.0).view(1, 1, 21, 1)
    cache = {"a": (k, k + 100)}
    assert limit_streaming_cache(cache, None, new_frames=20) is cache
    assert limit_streaming_cache(None, 21, new_frames=20) is None
    assert limit_streaming_cache(cache, 20, new_frames=20) is None
    kept = limit_streaming_cache(cache, 21, new_frames=20)["a"]
    assert kept[0].flatten().tolist() == [20.0] and kept[1].flatten().tolist() == [120.0]
    kept = limit_streaming_cache(cache, 21, new_frames=1)["a"]
    assert kept[0].flatten().tolist() == [float(i) for i in range(1, 21)]


# ------------------------------------------------------------------------------------------
# Config and loading
# ------------------------------------------------------------------------------------------


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "path,value",
    [
        (("network_config", "bottleneck_3d"), False),
        (("network_config", "dilation"), [1, 2, 1]),
        (("network_config", "dilation"), [1, 1.5, 1]),  # int() would truncate it to 1
        (("network_config", "dilation"), [1, True, 1]),
        # Integer-valued fields reject fractions, bools and strings instead of truncating.
        (("network_config", "depths"), [1.5, 1, 1]),
        (("network_config", "num_heads"), [2, True, 2]),
        (("network_config", "window_size"), [3, 5.5]),
        (("network_config", "z_dim"), "4"),
        (("streaming_chunk_frames",), 20.5),
        (("temporal_compression_factor",), 1.5),
        (("range_projection", "semantic_width"), 60.5),
        (("network_config", "temporal_downsample"), [True, False]),
        (("network_config", "predict_validity"), True),
        (("network_config", "unknown_flag"), 1),
        (("sample_posterior",), True),
        (("dtype",), "bfloat16"),
        (("spatial_compression",), [16, 16]),
        (("streaming_context_frames",), 10),
        (("range_projection", "model_width"), 72),
        (("range_projection", "unknown_key"), 1),
        (("range_projection", "sensor"), "other_sensor"),
        (("range_projection", "intensity_encoding"), "raw"),
        (("range_projection", "invalid_range_m"), -1.0),
        (("range_projection", "invalid_range_m"), False),
        (("range_projection", "return_selection"), "farthest"),
        (("range_projection", "coordinate_system"), "x_right_y_forward_z_up"),
        (("range_projection", "model_width_transform"), "resize"),
        (("range_projection", "azimuth_start_degrees"), 0.0),
        (("range_projection", "azimuth_end_degrees"), 360.0),
        (("range_projection", "azimuth_endpoint"), True),
        (("range_projection", "azimuth_endpoint"), 0),
        (("range_projection", "semantic_height"), 8),
        (("range_projection", "semantic_width"), 64 + 2),  # wider than model_width
        (("range_projection", "semantic_width"), 15),  # odd padding 64 - 15
        (("range_projection", "semantic_width"), 50),  # does not divide native_width 120
        (("range_projection", "native_width"), 90),  # semantic_width 60 does not divide it
        (("range_projection", "max_range_m"), 5.0),
        (("range_projection", "validity_threshold"), 1.0),
        (("unknown_top_level",), 1),
    ],
)
def test_config_rejects_unsupported_values(path, value):
    config = _tiny_config_dict()
    target = config
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(ValueError):
        LidarVAEConfig.from_dict(config)


@pytest.mark.cpu_only
def test_config_accepts_whole_float_integers():
    config = _tiny_config_dict()
    config["network_config"].update(depths=[1.0, 1, 1], window_size=[3.0, 5], z_dim=4.0)
    config["range_projection"]["semantic_width"] = 60.0
    config["temporal_compression_factor"] = 1.0
    parsed = LidarVAEConfig.from_dict(config)
    assert parsed == LidarVAEConfig.from_dict(_tiny_config_dict())
    assert all(type(v) is int for v in (*parsed.depths, *parsed.window_size, parsed.z_dim))


@pytest.mark.cpu_only
def test_config_range_projection_defaults_and_explicit_values():
    # Absent range_projection keys take the reference defaults; the explicit shipped values
    # (lidar_vae/config.json) are accepted, including integer-valued azimuth degrees.
    config = _tiny_config_dict()
    for key in ("sensor", "intensity_encoding", "invalid_range_m", "validity_threshold"):
        del config["range_projection"][key]
    parsed = LidarVAEConfig.from_dict(config)
    assert (parsed.min_range_m, parsed.max_range_m, parsed.validity_threshold) == (5.0, 100.0, 0.5)
    config["range_projection"].update(
        azimuth_start_degrees=180,
        azimuth_end_degrees=-180.0,
        azimuth_endpoint=False,
        return_selection="nearest",
        coordinate_system="x_forward_y_left_z_up",
        model_width_transform="circular_pad",
    )
    LidarVAEConfig.from_dict(config)


@pytest.mark.cpu_only
def test_config_requires_architecture_keys():
    config = _tiny_config_dict()
    del config["network_config"]["window_size"]
    with pytest.raises(ValueError, match="missing"):
        LidarVAEConfig.from_dict(config)


def _write_checkpoint(folder, config, state):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(json.dumps(config))
    tensors = {k: v.contiguous() for k, v in state.items()}
    save_file(tensors, str(folder / "diffusion_pytorch_model.safetensors"))


@pytest.mark.cpu_only
def test_loader_round_trip_and_strictness(tmp_path):
    model = _tiny_model(seed=5)
    state = model.state_dict()
    _write_checkpoint(tmp_path / "ok" / "lidar_vae", _tiny_config_dict(), state)
    loaded = Cosmos3LidarVAE.from_pretrained(str(tmp_path / "ok"))
    for key, value in loaded.state_dict().items():
        assert torch.equal(value, state[key]), key
    # Identical state must give bitwise-identical output in the same inference state. On CPU,
    # whether a Linear weight requires grad can select a different kernel even under no_grad,
    # so compare with requires_grad disabled, as from_pretrained leaves the loaded model.
    model.requires_grad_(False)
    clip = _random_metric_clip(2)
    torch.testing.assert_close(loaded.encode(clip), model.encode(clip), atol=0, rtol=0)

    missing = dict(state)
    del missing["decoder.mid_3d.0.attn.scale"]
    with pytest.raises(ValueError, match="decoder.mid_3d.0.attn.scale"):
        Cosmos3LidarVAE(model.config).load_checkpoint_state(missing)
    extra = dict(state, **{"encoder.extra.weight": torch.zeros(1)})
    with pytest.raises(ValueError, match="encoder.extra.weight"):
        Cosmos3LidarVAE(model.config).load_checkpoint_state(extra)
    reshaped = dict(state, **{"latent_mean": torch.zeros(4)})
    with pytest.raises(ValueError, match="latent_mean"):
        Cosmos3LidarVAE(model.config).load_checkpoint_state(reshaped)
    bad_std = dict(state, **{"latent_std": torch.zeros(1, 4, 1, 1, 1)})
    with pytest.raises(ValueError, match="latent_std"):
        Cosmos3LidarVAE(model.config).load_checkpoint_state(bad_std)
    _write_checkpoint(tmp_path / "bad" / "lidar_vae", _tiny_config_dict(), missing)
    with pytest.raises(ValueError, match="missing"):
        Cosmos3LidarVAE.from_pretrained(str(tmp_path / "bad"))


@pytest.mark.cpu_only
def test_model_dtype_ignores_global_default_dtype(tmp_path):
    state = _tiny_model(seed=3).state_dict()
    _write_checkpoint(tmp_path / "lidar_vae", _tiny_config_dict(), state)
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        model = Cosmos3LidarVAE.from_pretrained(str(tmp_path))
        tensors = dict(model.named_parameters())
        tensors.update(model.named_buffers())
        assert {"coords", "latent_mean", "latent_std"} <= tensors.keys()
        for name, tensor in tensors.items():
            assert tensor.dtype == torch.float32, name
        clip = _random_metric_clip(2).double()
        latent = model.encode(clip)
        decoded = model.decode(latent.double())
        assert latent.dtype == torch.float32
        assert decoded.dtype == torch.float32
    finally:
        torch.set_default_dtype(previous)


def _tf32_flags():
    return (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)


@contextlib.contextmanager
def _tf32_enabled():
    """TF32 on for CUDA matmuls and cuDNN (as a process may have it); restored afterwards."""
    saved = _tf32_flags()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = saved


def _record_tf32_flags(monkeypatch, model):
    """Record the TF32 flags each time the encoder or decoder network runs."""
    seen = []
    for part in (model.encoder, model.decoder):

        def record(*args, _run=part.forward_stream, **kwargs):
            seen.append(_tf32_flags())
            return _run(*args, **kwargs)

        monkeypatch.setattr(part, "forward_stream", record)
    return seen


def test_encode_and_decode_run_in_full_fp32_like_the_reference(monkeypatch):
    # The reference sets cudnn.allow_tf32 = matmul.allow_tf32 = False before it builds the
    # LiDAR VAE (omni_mot_model.py:356, :380): the port must not inherit TF32 from the process,
    # and must hand the process its own settings back.
    model = _tiny_model()
    seen = _record_tf32_flags(monkeypatch, model)
    with _tf32_enabled():
        latent = model.encode(_random_metric_clip(2))
        assert _tf32_flags() == (True, True)
        decoded = model.decode(latent)
        assert _tf32_flags() == (True, True)
    assert seen == [(False, False), (False, False)]
    assert latent.dtype == decoded.dtype == torch.float32
    assert all(p.dtype == torch.float32 for p in model.parameters())


def test_full_fp32_math_restores_the_flags_on_error():
    with _tf32_enabled():
        with pytest.raises(RuntimeError, match="boom"):
            with full_fp32_math():
                assert _tf32_flags() == (False, False)
                raise RuntimeError("boom")
        assert _tf32_flags() == (True, True)
    previous = _tf32_flags()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        with full_fp32_math():
            pass
        assert _tf32_flags() == (False, False)
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = previous


def test_real_checkpoint_loads_strictly():
    checkpoint_dir = get_checkpoint(TRANSFER_AUTO_CHECKPOINT)
    weights = os.path.join(checkpoint_dir, "lidar_vae", "diffusion_pytorch_model.safetensors")
    with safe_open(weights, framework="pt", device="cpu") as handle:
        checkpoint_keys = set(handle.keys())
    assert len(checkpoint_keys) == NUM_CHECKPOINT_TENSORS
    model = Cosmos3LidarVAE.from_pretrained(checkpoint_dir)
    assert set(model.state_dict()) == checkpoint_keys
    config = model.config
    assert config.resolution == (128, 1808)
    assert config.latent_spatial == (8, 113)
    assert (config.streaming_chunk_frames, config.streaming_context_frames) == (20, 21)
    assert model.latent_mean.shape == (1, 128, 1, 1, 1)
    # The reference loads every persistent tensor, including ``coords`` and the AxialRoPE
    # frequencies, strictly from the checkpoint and never recomputes them, so the stored values
    # drive inference; the loaded model must hold them exactly.
    loaded_state = model.state_dict()
    fresh_state = Cosmos3LidarVAE(config).state_dict()
    with safe_open(weights, framework="pt", device="cpu") as handle:
        for key in sorted(checkpoint_keys):
            assert torch.equal(loaded_state[key], handle.get_tensor(key).float()), key
            # Report, without gating, how far constructor-computed buffers are from stored ones.
            if key == "coords" or key.endswith(("rope.freqs_h", "rope.freqs_w")):
                diff = (fresh_state[key] - loaded_state[key]).abs()
                print(
                    f"[lidar-vae buffers] {key}: fresh vs checkpoint max|diff|="
                    f"{diff.max().item():.3e} differing={int((diff > 0).sum())}/{diff.numel()}"
                )
