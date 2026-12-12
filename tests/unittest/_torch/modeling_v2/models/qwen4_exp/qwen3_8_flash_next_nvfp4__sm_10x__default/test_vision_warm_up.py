# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU tests of the default target's vision tower: after `VisionTower.warm_up`, which
`post_load_weights` runs, a media request of any grid compiles no Triton kernel; and a call that
reads rotary tables kept from an earlier call returns the rows of one that builds them.

The tower is one block deep (the block's kernels are every block's) over random weights at the
checkpoint's shapes, built from the weight table's own `vis_*` declarations.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.configs import Qwen4ExpVisionConfig
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen3_8_flash_next_nvfp4__sm_10x__default import (  # noqa: E501
    vision as V,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen3_8_flash_next_nvfp4__sm_10x__default import (  # noqa: E501
    weights as W,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen3_8_flash_next_nvfp4__sm_10x__default.ops.attention.vision_rope_2d_packed_qk import (  # noqa: E501
    _rotary_neox_inplace_kernel,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen3_8_flash_next_nvfp4__sm_10x__default.ops.vision.triton_pos_embed_interpolate import (  # noqa: E501
    _bilinear_pos_embed_kernel,
)
from tensorrt_llm._torch.modules.fla.layernorm_gated import _layer_norm_fwd_1pass_kernel

assert torch.cuda.is_available(), "the vision tower runs on a CUDA device"

# Qwen3.8-Flash-Next's vision config, one block deep.
_VISION = dict(
    deepstack_visual_indexes=[],
    depth=1,
    dtype="bfloat16",
    hidden_act="gelu_pytorch_tanh",
    hidden_size=1152,
    in_channels=3,
    intermediate_size=4304,
    num_heads=16,
    num_position_embeddings=2304,
    out_hidden_size=2560,
    patch_size=16,
    spatial_merge_size=2,
    temporal_patch_size=2,
)
HIDDEN_OUT = 2560

#: Every Triton kernel the tower launches.
_KERNELS = {
    "rope": _rotary_neox_inplace_kernel,
    "pos_embed": _bilinear_pos_embed_kernel,
    "layer_norm": _layer_norm_fwd_1pass_kernel,
}


def _tower() -> V.VisionTower:
    vcfg = Qwen4ExpVisionConfig(**_VISION)
    d = SimpleNamespace(
        hidden=HIDDEN_OUT,
        dtype=torch.bfloat16,
        v_depth=vcfg.depth,
        v_hidden=vcfg.hidden_size,
        v_inter=vcfg.intermediate_size,
        v_channels=vcfg.in_channels,
        v_tpatch=vcfg.temporal_patch_size,
        v_patch=vcfg.patch_size,
        v_pos_rows=vcfg.num_position_embeddings,
        v_merge_dim=vcfg.hidden_size * vcfg.spatial_merge_size**2,
    )
    gen = torch.Generator(device="cuda").manual_seed(7)
    w = {"embed": torch.empty(8, HIDDEN_OUT, dtype=torch.bfloat16, device="cuda")}
    for entry in W.MODEL_WEIGHTS.WEIGHTS:
        if not entry.name.startswith("vis_"):
            continue
        for key, _, _ in W.MODEL_WEIGHTS._targets(entry, d):
            shape, dtype = entry.shape(d), entry.dtype or d.dtype
            w[key] = (torch.randn(*shape, generator=gen, device="cuda") * 0.02).to(dtype)
    return V.VisionTower(w, vcfg)


def _variants() -> dict:
    """Compiled variants per kernel on this device (through any `heuristics` wrappers)."""
    device = torch.cuda.current_device()
    counts = {}
    for name, kernel in _KERNELS.items():
        while not hasattr(kernel, "device_caches"):
            kernel = kernel.fn
        counts[name] = len(kernel.device_caches[device][0])
    return counts


def test_after_warm_up_no_grid_compiles_a_kernel():
    tower = _tower()
    tower.warm_up()
    torch.cuda.synchronize()
    warmed = _variants()
    assert all(warmed.values()), f"the warm-up compiled nothing: {warmed}"
    gen = torch.Generator(device="cuda").manual_seed(11)
    for grid in ([(1, 16, 16)], [(1, 6, 10)], [(2, 8, 12)], [(1, 62, 90)], [(1, 2, 34), (1, 4, 4)]):
        rows = sum(t * h * w for t, h, w in grid)
        pixels = torch.randn(rows, tower.pixel_width, generator=gen, device="cuda").to(tower.dtype)
        out = tower(pixels, torch.tensor(grid, dtype=torch.int64))
        torch.cuda.synchronize()
        assert out.shape == (rows // 4, HIDDEN_OUT) and bool(torch.isfinite(out).all()), grid
        assert _variants() == warmed, f"{grid} compiled a kernel after the warm-up"


@pytest.fixture
def kept_tables():
    """`_cached_rope_tables`, empty when the test starts and when it ends."""
    tables = V._cached_rope_tables
    tables.cache_clear()
    yield tables
    tables.cache_clear()


def test_kept_rotary_tables_leave_the_rows_bitwise_unchanged(kept_tables, monkeypatch):
    """The second call of a grid reads the first call's tables and returns its rows bit for bit;
    a call on another stream keeps tables of its own and returns the same rows; every kept table
    stays as built."""
    tower = _tower()
    grid = [(1, 62, 90), (2, 8, 12)]
    rows = sum(t * h * w for t, h, w in grid)
    gen = torch.Generator(device="cuda").manual_seed(13)
    pixels = torch.randn(rows, tower.pixel_width, generator=gen, device="cuda").to(tower.dtype)
    grid_thw = torch.tensor(grid, dtype=torch.int64)
    outs = [tower(pixels, grid_thw), tower(pixels, grid_thw)]
    # MV2-EXCEPTION(unit-test): one build per grid and stream is the feature under test.
    info = kept_tables.cache_info()
    assert (info.hits, info.misses, info.currsize) == (1, 1, 1)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        outs.append(tower(pixels, grid_thw))
    torch.cuda.current_stream().wait_stream(side)
    assert kept_tables.cache_info().currsize == 2

    # Every call builds its tables afresh.
    monkeypatch.setattr(V, "_cached_rope_tables", lambda *key: V._rope_tables(*key[:-1]))
    fresh = tower(pixels, grid_thw)
    for out in outs:
        assert torch.equal(out, fresh)
    key = (tuple(grid), tower.merge, V.VISION_ROPE_THETA, tower.head_dim, pixels.device)
    for stream in (torch.cuda.current_stream(), side):
        kept, built = kept_tables(*key, stream), V._rope_tables(*key)
        assert torch.equal(kept[0], built[0]) and torch.equal(kept[1], built[1])
    info = kept_tables.cache_info()
    assert (info.hits, info.misses, info.currsize) == (3, 2, 2)
