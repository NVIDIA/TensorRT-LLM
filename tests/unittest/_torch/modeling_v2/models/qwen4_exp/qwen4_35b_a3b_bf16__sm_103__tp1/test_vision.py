# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The target's vision tower against the built-in one, on Qwen4-35B-A3B's own vision weights.

On the CPU: the tower built over the weight table's `vis_*` declarations (on meta) has this
checkpoint's geometry and reads every GEMM operand at the layout `cublas_mm` takes; its angle
table is the rotary entry's; its per-call ceiling is the largest frame the checkpoint's
processors emit, and its calls are whole frames under it; admission and the splice's host
bookkeeping refuse what the tower cannot serve.

On one GPU, on the checkpoint's `model.visual.*` tensors read through the weight table: the
tower's rows for one image, for two images of different sizes in one call and in two calls,
and for one image at the call ceiling, against the built-in tower
(`Qwen3VisionModelBase(Qwen3VisionModel)`, what `Qwen4ExpForConditionalGeneration` builds) on the
same tensors and pixels, with HF's `Qwen3_5MoeVisionModel` (the class the checkpoint's
`Qwen4ExpVisionModel` subclasses unchanged) in IEEE fp32 as the reference all are measured
against.

The bf16 tolerance, per image. The envelope is the worse, per statistic, of two independent bf16
implementations' error against the fp32 reference: the built-in tower's and HF's own forward in
bf16. (1) The tower's relative L2 and max-abs error against the reference are at most `_BAND`
times the envelope's; (2) the tower and the built-in tower are no further apart, in relative L2,
than `_BAND` times the envelope, and their cosine is at least `_DIRECT_COS`.

The splice, on one GPU, for one image prompt through the built-in's input processor: the token
embedding the shell builds (`_splice_vision`) against the built-in's (`fuse_input_embeds`) at the
placeholder rows the executor computes; and the first attention layer's QSA index query and
compressed index keys, rotated by the target at the prompt's 3-D mRoPE coordinates, against the
built-in `QSAIndexer` on the same projection.
"""

from __future__ import annotations

import contextlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from utils.llm_data import llm_models_root

from tensorrt_llm._torch.configs import Qwen4ExpTextConfig, Qwen4ExpVisionConfig
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen4_35b_a3b_bf16__sm_103__tp1 import (
    vision as V,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen4_35b_a3b_bf16__sm_103__tp1 import (
    weights as WT,
)
from tensorrt_llm.inputs.multimodal import (
    MULTIMODAL_ENCODER_ITEM_METADATA_KEY,
    MultimodalItemMetadata,
    MultimodalParams,
)
from tensorrt_llm.mapping import Mapping

CHECKPOINT = "qwen4_35b_a3b_bf16"

#: (height, width) in pixels of the test images: grids 1x28x42, 1x14x20, and 1x256x256 (65536
#: patch rows, the call ceiling: the image processor's `longest_edge` of 4096x4096 pixels).
_IMAGE_SIZES = ((448, 672), (224, 320), (4096, 4096))
_GRIDS = ([1, 28, 42], [1, 14, 20], [1, 256, 256])

#: The tower's allowed factor over the bf16 envelope (module docstring): one more bf16
#: implementation of the same function, its rounding order its own. Measured on sm_103 over the
#: three images: against the fp32 reference the built-in tower is 0.048-0.061 relative L2, HF's
#: bf16 forward 0.052-0.064 and the tower 0.051-0.066 (the 27 blocks' bf16 residual stream sets
#: that floor); the tower and the built-in are 0.035-0.045 apart, cosine 0.999 or more. The
#: closest statistic to its bound is the 14x20 image's max-abs error, 1.15x the envelope's.
_BAND = 1.25
#: The tower against the built-in tower directly.
_DIRECT_COS = 0.998
#: The relative L2 between the tower's rows and the built-in tower's over the three images, at
#: most (measured above): the image prompt's splice has no fp32 reference of its own.
_DIRECT_REL_L2 = 0.045

_needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")


@pytest.fixture(scope="module")
def checkpoint() -> Path:
    root = llm_models_root()
    path = None if root is None else Path(root) / CHECKPOINT
    if path is None or not (path / "model.safetensors.index.json").is_file():
        pytest.skip(f"{CHECKPOINT} is not under LLM_MODELS_ROOT")
    return path


@pytest.fixture(scope="module")
def configs(checkpoint):
    raw = json.loads((checkpoint / "config.json").read_text())
    return Qwen4ExpTextConfig(**raw["text_config"]), Qwen4ExpVisionConfig(**raw["vision_config"])


def _dims(text, vision) -> SimpleNamespace:
    return WT.model_dims(
        text,
        vision,
        Mapping(world_size=1, tp_size=1, rank=0),
        mtp_enabled=False,
        dtype=torch.bfloat16,
    )


def _vision_manifest(d) -> dict[str, str]:
    """The weight table's vision parameters -> the one checkpoint tensor each is, whole."""
    rows = {}
    for key, sources in WT.MODEL_WEIGHTS.manifest(d).items():
        if not (key.startswith("vis_") or "_vis_" in key):
            continue
        [(ckpt_key, index, transform)] = sources
        assert index is None and transform is None, key
        rows[key] = ckpt_key
    return rows


# ----------------------------------------------------------------- the CPU side ---


@pytest.mark.cpu_only
def test_the_tower_reads_the_weight_tables_vision_rows_at_the_ops_layouts(checkpoint, configs):
    """The tower over the core's declared table (meta): this checkpoint's geometry, and each
    GEMM operand the column-major `[K, N]` view `cublas_mm` reads."""
    d = _dims(*configs)
    with torch.device("meta"):
        w = WT.MODEL_WEIGHTS.declare(d)
    tower = V.VisionTower(w, configs[1])
    assert (tower.depth, tower.heads, tower.head_dim, tower.merge) == (27, 16, 72, 2)
    assert (tower.pixel_width, tower.merge_dim, tower.grid_side) == (1536, 4608, 48)
    assert (tower.out_hidden, tower.dtype) == (2048, torch.bfloat16)
    views = tower._w
    assert tuple(views.patch_w.shape) == (1152, 3, 2, 16, 16)
    assert tuple(views.pos.shape) == (2304, 1152)
    assert len(views.blocks) == 27
    for block in views.blocks:
        for gemm, (k, n) in (
            (block.qkv, (1152, 3456)),
            (block.proj, (1152, 1152)),
            (block.fc1, (1152, 4304)),
            (block.fc2, (4304, 1152)),
        ):
            assert tuple(gemm.shape) == (k, n) and gemm.stride() == (1, k)
        assert tuple(block.qkv_b.shape) == (3456,) and tuple(block.fc1_b.shape) == (4304,)
    assert tuple(views.m_fc1.shape) == (4608, 4608) and views.m_fc1.stride() == (1, 4608)
    assert tuple(views.m_fc2.shape) == (4608, 2048) and views.m_fc2.stride() == (1, 4608)
    # Every vision tensor of the checkpoint is one table entry, and nothing else is.
    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    visual = {k for k in index if k.startswith("model.visual.")}
    assert sorted(_vision_manifest(d).values()) == sorted(visual)


@pytest.mark.cpu_only
def test_the_call_ceiling_is_the_processors_largest_frame(checkpoint):
    """`VISION_CALL_MAX_PATCHES` is the image processor's largest image in patches, and holds
    the video processor's largest frame (its pixel budget covers at least two frames)."""
    image = json.loads((checkpoint / "preprocessor_config.json").read_text())
    video = json.loads((checkpoint / "video_preprocessor_config.json").read_text())
    patch_area = image["patch_size"] ** 2
    assert V.VISION_CALL_MAX_PATCHES == image["size"]["longest_edge"] // patch_area == 65536
    assert video["size"]["longest_edge"] // video["temporal_patch_size"] // patch_area <= (
        V.VISION_CALL_MAX_PATCHES
    )


def _nested_loop_positions(grid, merge):
    """Per-row `(row, col)` in spatial-merge order, by four nested loops."""
    positions = []
    for frames, height, width in grid:
        frame = [
            (block_row * merge + r, block_col * merge + c)
            for block_row in range(height // merge)
            for block_col in range(width // merge)
            for r in range(merge)
            for c in range(merge)
        ]
        positions.extend(frame * frames)
    return positions


@pytest.mark.cpu_only
@pytest.mark.parametrize("grid", [[(1, 28, 42)], [(1, 28, 42), (1, 14, 20)], [(2, 4, 6)]])
def test_the_angle_table_is_the_rotary_entrys_table(grid):
    """`_rope_tables`: positions in spatial-merge order, fp64 angles rounded once to fp32,
    height angles then width angles, `[rows, 36]` contiguous -- what the rotary entry's cells
    are driven with."""
    cos, sin = V._rope_tables(grid, 2, V.VISION_ROPE_THETA, 72, "cpu")
    rope_dim = 36
    inv_freq = 1.0 / (
        V.VISION_ROPE_THETA ** (torch.arange(0, rope_dim, 2, dtype=torch.float64) / rope_dim)
    )
    pos = torch.tensor(_nested_loop_positions(grid, 2), dtype=torch.float64)
    angles = (pos[:, :, None] * inv_freq).flatten(1).to(torch.float32)
    rows = sum(t * h * w for t, h, w in grid)
    for got, want in ((cos, angles.cos()), (sin, angles.sin())):
        assert got.dtype == torch.float32 and got.is_contiguous()
        assert tuple(got.shape) == (rows, rope_dim)
        assert torch.equal(got, want)


@pytest.mark.cpu_only
def test_apply_vision_rope_2d_packed_qk_rotates_qk_in_place_and_leaves_v_untouched():
    """`_apply_vision_rope_2d_packed_qk` rotates the q|k prefix in place in fp32 and leaves v
    bitwise untouched."""
    grid = [(1, 4, 6)]
    rows, heads, head_dim = 24, 16, 72
    half = head_dim // 2
    cos, sin = V._rope_tables(grid, 2, V.VISION_ROPE_THETA, head_dim, "cpu")
    g = torch.Generator().manual_seed(0)
    qkv = torch.randn(rows, 3 * heads, head_dim, generator=g, dtype=torch.bfloat16)
    v_before = qkv[:, 2 * heads :].clone()
    qk_ref = qkv[:, : 2 * heads].to(torch.float64)
    c64 = cos[:, None, :].to(torch.float64)
    s64 = sin[:, None, :].to(torch.float64)
    expected = torch.cat(
        (
            qk_ref[..., :half] * c64 - qk_ref[..., half:] * s64,
            qk_ref[..., :half] * s64 + qk_ref[..., half:] * c64,
        ),
        dim=-1,
    ).to(torch.bfloat16)

    out = V._apply_vision_rope_2d_packed_qk(qkv[:, : 2 * heads], cos, sin)
    assert out.data_ptr() == qkv.data_ptr()
    assert torch.equal(qkv[:, 2 * heads :], v_before)
    assert torch.allclose(qkv[:, : 2 * heads].float(), expected.float(), atol=1e-2, rtol=1e-2)


@pytest.mark.cpu_only
def test_calls_are_whole_frames_under_the_ceiling():
    assert V._frame_calls([(5, 4, 4)], 32) == [[(2, 4, 4)], [(2, 4, 4)], [(1, 4, 4)]]
    grid = [(1, 8, 4), (3, 4, 4), (1, 2, 2)]
    assert V._frame_calls(grid, 48) == [[(1, 8, 4), (1, 4, 4)], [(2, 4, 4), (1, 2, 2)]]
    # The release deployment's step: two 128x256 images, one call at the ceiling.
    two = [(1, 128, 256), (1, 128, 256)]
    assert V._frame_calls(two, V.VISION_CALL_MAX_PATCHES) == [two]
    assert V._frame_calls([(1, 256, 256)], V.VISION_CALL_MAX_PATCHES) == [[(1, 256, 256)]]
    with pytest.raises(AssertionError, match="one frame is 8x10 = 80 patch rows"):
        V._frame_calls([(1, 4, 4), (3, 8, 10)], 64)


_GEOMETRY = SimpleNamespace(merge=2, patch=16, pixel_width=4, dtype=torch.float32)


def _request(image_grid, text_tokens=5):
    """An image request whose prompt is its placeholders and `text_tokens` text tokens."""
    rows = sum(t * h * w for t, h, w in image_grid) // 4
    prompt_len = rows + text_tokens
    patches = sum(t * h * w for t, h, w in image_grid)
    data = {
        "mrope_config": {"mrope_position_ids": torch.zeros(3, 1, prompt_len, dtype=torch.int32)},
        "multimodal_embed_mask_cumsum": torch.cat(
            [torch.arange(1, rows + 1), torch.full((text_tokens,), rows)]
        ),
        "image": {
            "pixel_values": torch.empty(patches, 4, device="meta"),
            "image_grid_thw": torch.tensor(image_grid),
        },
    }
    return SimpleNamespace(py_multimodal_data=data, prompt_len=prompt_len)


@pytest.mark.cpu_only
def test_admission_refuses_a_frame_past_the_ceiling_and_serves_one_at_it():
    V.validate_request(_GEOMETRY, _request([(1, 256, 256)]))
    V.validate_request(_GEOMETRY, SimpleNamespace(py_multimodal_data=None))
    with pytest.raises(ValueError, match=r"frames of 256x258 = 66048 patches \(4096x4128 pixels\)"):
        V.validate_request(_GEOMETRY, _request([(1, 256, 258)]))
    request = _request([(1, 4, 4)])
    request.py_multimodal_data["multimodal_embed_mask_cumsum"][-1] = 3
    with pytest.raises(ValueError, match="holds 3 image/video placeholder tokens"):
        V.validate_request(_GEOMETRY, request)


class _StubTower:
    """Every row of item `i` of modality `m` holds `100 * m + i`."""

    merge = 2

    def __call__(self, pixel_values, grid_thw):
        modality = int(pixel_values[0, 0])
        return torch.cat(
            [
                torch.full((t * h * w // 4, 3), float(100 * modality + item))
                for item, (t, h, w) in enumerate(grid_thw.tolist())
            ]
        )


def _media(modality, grids):
    key, grid_key = V.MEDIA_KEYS["image" if modality == 1 else "video"]
    patches = sum(t * h * w for t, h, w in grids)
    return {key: torch.full((patches, 1), float(modality)), grid_key: torch.tensor(grids)}


@pytest.mark.cpu_only
def test_the_splice_rows_are_in_prompt_order():
    """Images and videos of one request reassembled by `item_refs`; the placeholder count must
    be the tower's."""
    data = {
        "mrope_config": {"mrope_position_ids": torch.zeros(3, 1, 8, dtype=torch.int32)},
        "image": _media(1, [(1, 4, 4), (1, 2, 2)]),
        "video": _media(2, [(2, 2, 4)]),
        MULTIMODAL_ENCODER_ITEM_METADATA_KEY: MultimodalItemMetadata(
            item_refs=[("image", 1), ("video", 0), ("image", 0)]
        ),
    }
    kwargs = {
        "multimodal_params": [MultimodalParams(multimodal_data=data)],
        "mm_token_indices": torch.arange(9),
    }
    rows, indices = V.multimodal_embeds(_StubTower(), kwargs)
    assert rows[:, 0].tolist() == [101.0] + [200.0] * 4 + [100.0] * 4
    assert torch.equal(indices, torch.arange(9))
    assert V.multimodal_embeds(None, {"multimodal_params": []}) is None
    kwargs["mm_token_indices"] = torch.arange(8)
    with pytest.raises(AssertionError, match="8 placeholder rows and the tower produced 9"):
        V.multimodal_embeds(_StubTower(), kwargs)


# ------------------------------------------------------------- against the built-in ---


def _picture(height: int, width: int, seed: int) -> np.ndarray:
    """A deterministic `[H, W, 3]` uint8 picture with both low and high spatial frequencies."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:height, 0:width] / max(height, width)
    rgb = np.stack(
        [np.sin(6 * x + seed), np.cos(5 * y - seed), np.sin(3 * (x + y) + 0.5 * seed)], -1
    )
    rgb = 0.5 + 0.5 * rgb
    for _ in range(4):
        top, left = rng.integers(0, height // 2), rng.integers(0, width // 2)
        rgb[top : top + height // 4, left : left + width // 4] = rng.random(3)
    rgb += 0.04 * rng.standard_normal(rgb.shape)
    return (np.clip(rgb, 0.0, 1.0) * 255).astype(np.uint8)


@pytest.fixture(scope="module")
def media(checkpoint):
    """`[(pixel_values, grid_thw)]` per `_IMAGE_SIZES` image from the checkpoint's image
    processor, the pixels rounded to bf16 once (what the runtime hands the tower)."""
    from PIL import Image
    from transformers import AutoImageProcessor

    processor = AutoImageProcessor.from_pretrained(str(checkpoint))
    out = []
    for n, (height, width) in enumerate(_IMAGE_SIZES):
        batch = processor(images=[Image.fromarray(_picture(height, width, n))], return_tensors="pt")
        out.append(
            (batch["pixel_values"].to(device="cuda", dtype=torch.bfloat16), batch["image_grid_thw"])
        )
    assert [grid.tolist() for _, grid in out] == [[g] for g in _GRIDS]
    return out


@pytest.fixture(scope="module")
def models(checkpoint, configs):
    """`(tower, builtin, hf32, hf16)` on the checkpoint's same vision tensors: this target's
    tower, the built-in tower, and HF's model in fp32 and in bf16."""
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    import safetensors
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
        Qwen3_5MoeVisionConfig,
        Qwen3_5MoeVisionModel,
    )

    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.models.modeling_multimodal_mixin import (
        make_multimodal_encoder_model_config,
    )
    from tensorrt_llm._torch.models.modeling_qwen3vl import Qwen3VisionModel, Qwen3VisionModelBase

    text, vision = configs
    d = _dims(text, vision)
    sources = _vision_manifest(d)
    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    tensors = {}
    for shard in sorted({index[k] for k in sources.values()}):
        with safetensors.safe_open(str(checkpoint / shard), framework="pt", device="cpu") as f:
            tensors.update({k: f.get_tensor(k) for k in f.keys() if k in sources.values()})
    with torch.device("meta"):
        declared = WT.MODEL_WEIGHTS.declare(d)
    w = {}
    for key, ckpt_key in sources.items():
        tensor = tensors[ckpt_key]
        assert (tensor.shape, tensor.dtype) == (declared[key].shape, declared[key].dtype), key
        w[key] = tensor.cuda()
    tower = V.VisionTower(w, vision)

    max_rows = max(t * h * w for t, h, w in _GRIDS)
    config = ModelConfig.from_pretrained(
        str(checkpoint),
        trust_remote_code=True,
        mapping=Mapping(world_size=1, tp_size=1, rank=0),
        attn_backend="TRTLLM",
        max_num_tokens=max_rows,
    )
    with torch.device("cuda"):
        builtin = Qwen3VisionModelBase(
            make_multimodal_encoder_model_config(config), Qwen3VisionModel
        ).eval()
    builtin.load_weights(dict(tensors))
    builtin.visual.setup_attn_metadata(max_rows)

    raw = json.loads((checkpoint / "config.json").read_text())["vision_config"]
    fields = (
        "depth hidden_size hidden_act intermediate_size num_heads in_channels patch_size "
        "spatial_merge_size temporal_patch_size out_hidden_size num_position_embeddings"
    ).split()
    hf_cfg = Qwen3_5MoeVisionConfig(**{k: raw[k] for k in fields})
    hf_cfg._attn_implementation = "sdpa"
    state = {k.removeprefix("model.visual."): t for k, t in tensors.items()}
    hf = []
    for dtype in (torch.float32, torch.bfloat16):
        with torch.device("cuda"):
            model = Qwen3_5MoeVisionModel(hf_cfg)
        model.load_state_dict(state, strict=True)
        # The rotary's `inv_freq` stays fp32, as `from_pretrained` keeps it; `.to` would round it.
        inv_freq = model.rotary_pos_emb.inv_freq.clone()
        model = model.to(dtype).eval()
        model.rotary_pos_emb.inv_freq = inv_freq
        hf.append(model)
    return tower, builtin, *hf


@contextlib.contextmanager
def _ieee_fp32(rows: int):
    """IEEE fp32 for the reference: GEMMs and the patch conv off TF32; SDPA on its math
    backend, or past 4096 rows (where math would hold a `[16, rows, rows]` fp32 score) the
    memory-efficient kernel, which also accumulates in fp32."""
    from torch.nn.attention import SDPBackend, sdpa_kernel

    matmul, conv = torch.backends.cuda.matmul, torch.backends.cudnn.conv
    previous = (matmul.fp32_precision, conv.fp32_precision)
    matmul.fp32_precision = "ieee"
    conv.fp32_precision = "ieee"
    backend = SDPBackend.MATH if rows <= 4096 else SDPBackend.EFFICIENT_ATTENTION
    try:
        with sdpa_kernel(backend):
            yield
    finally:
        matmul.fp32_precision, conv.fp32_precision = previous


def _stats(out: torch.Tensor, ref: torch.Tensor) -> dict:
    o, r = out.double().flatten(), ref.double().flatten()
    return dict(
        max_abs=(o - r).abs().max().item(),
        rel_l2=(torch.linalg.vector_norm(o - r) / torch.linalg.vector_norm(r)).item(),
        cos=torch.nn.functional.cosine_similarity(o, r, dim=0).item(),
    )


def _fmt(stats: dict) -> str:
    return " ".join(f"{k}={v:.4g}" for k, v in stats.items())


@pytest.fixture(scope="module")
def references(models, media):
    """Per image, `(ref, hf16_err)`: the fp32 reference rows `[rows, 2048]` and the bf16 HF
    forward's `_stats` against them."""
    hf32, hf16 = models[2:]
    out = []
    with torch.inference_mode():
        for px, grid in media:
            with _ieee_fp32(px.shape[0]):
                ref = hf32(px.float(), grid_thw=grid).pooler_output
            out.append((ref, _stats(hf16(px, grid_thw=grid).pooler_output, ref)))
    return out


#: case -> (images, the call ceiling the tower runs under).
_CASES = {
    "one_image": ((0,), None),
    "two_images": ((0, 1), None),
    # The ceiling lowered to the first image's 1176 patch rows: one call per image.
    "two_images_two_calls": ((0, 1), 28 * 42),
    "image_at_the_ceiling": ((2,), None),
}


@_needs_gpu
@pytest.mark.parametrize("case", list(_CASES))
def test_the_tower_is_the_builtin_tower(models, media, references, case, monkeypatch):
    """The tower's rows per image within the stated bf16 tolerance of the built-in tower's, on
    the same weights and pixels (see the module docstring)."""
    tower, builtin = models[:2]
    images, cap = _CASES[case]
    px = torch.cat([media[i][0] for i in images])
    grid = torch.cat([media[i][1] for i in images])
    if cap is not None:
        assert V._frame_calls([tuple(_GRIDS[i]) for i in images], cap) == [
            [tuple(_GRIDS[i])] for i in images
        ]
        monkeypatch.setattr(V, "VISION_CALL_MAX_PATCHES", cap)
    with torch.inference_mode():
        ours = tower(px, grid)
        theirs = builtin.encode_batched(px, grid)
    rows = [int(media[i][1].prod()) // 4 for i in images]
    assert ours.dtype == theirs.dtype == torch.bfloat16
    assert ours.shape == theirs.shape == (sum(rows), 2048)
    assert torch.isfinite(ours).all()
    checks = []
    for i, ours_i, theirs_i in zip(images, ours.split(rows), theirs.split(rows)):
        ref, hf16_err = references[i]
        ours_err, theirs_err = _stats(ours_i, ref), _stats(theirs_i, ref)
        envelope = {k: max(theirs_err[k], hf16_err[k]) for k in ("rel_l2", "max_abs")}
        direct = _stats(ours_i, theirs_i)
        print(
            f"\n[{case}] image {i} grid {_GRIDS[i]}: tower-vs-fp32 {_fmt(ours_err)} | "
            f"builtin-vs-fp32 {_fmt(theirs_err)} | hf-bf16-vs-fp32 {_fmt(hf16_err)} | "
            f"tower-vs-builtin {_fmt(direct)}"
        )
        checks.append((i, ours_err, envelope, direct))
    for i, ours_err, envelope, direct in checks:
        for key in ("rel_l2", "max_abs"):
            assert ours_err[key] <= _BAND * envelope[key], (case, i, key, ours_err, envelope)
        assert direct["rel_l2"] <= _BAND * envelope["rel_l2"], (case, i, direct, envelope)
        assert direct["cos"] >= _DIRECT_COS, (case, i, direct)


# ------------------------------------------- the QSA index rotation of an image prompt ---

#: The prompt the image rotation case sends, its image placeholder where the chat template
#: puts one; the image is `_picture(*_IMAGE_SIZES[0], 0)` (grid 1x28x42: 294 placeholder rows).
_IMAGE_PROMPT = "Describe <|vision_start|><|image_pad|><|vision_end|> in one sentence."
#: The tokens per page of the index and position planes the case builds: the engine's.
_TOKENS_PER_BLOCK = 32
#: The rotations' allowed factor over the built-in's own error against the fp32 reference.
_ROTATION_BAND = 1.25
#: What rotating every pair with mRoPE coordinate 0 must miss the fp32 reference by, over the
#: image rows, as a multiple of the bound: the case tells the 3-D rotation from text's.
_COORDINATE_0_MARGIN = 10.0


@pytest.fixture(scope="module")
def image_prompt(checkpoint):
    """`(token_ids, position_ids, pixel_values, image_grid_thw)` of one image prompt as the
    built-in's input processor (`Qwen4ExpInputProcessor`, the checkpoint's own processor
    underneath) emits them: `position_ids` is its `[3, 1, T]`
    `mrope_config.mrope_position_ids`."""
    from PIL import Image

    from tensorrt_llm.inputs import create_input_processor
    from tensorrt_llm.sampling_params import SamplingParams

    processor = create_input_processor(str(checkpoint), None, trust_remote_code=True)
    image = Image.fromarray(_picture(*_IMAGE_SIZES[0], 0))
    ids, extra = processor(
        {"prompt": _IMAGE_PROMPT, "multi_modal_data": {"image": [image]}}, SamplingParams()
    )
    data = extra["multimodal_data"]
    assert data["image"]["image_grid_thw"].tolist() == [_GRIDS[0]]
    positions = data["mrope_config"]["mrope_position_ids"]
    assert tuple(positions.shape) == (3, 1, len(ids))
    return (
        torch.tensor(ids),
        positions,
        data["image"]["pixel_values"],
        data["image"]["image_grid_thw"],
    )


def _meta_core(checkpoint):
    """The target's core built over the checkpoint's config as the engine resolves it (the
    gates' options, the loader's defaults: QSA at the checkpoint's geometry), on meta."""
    M, shell = _meta_shell(checkpoint)
    return M, shell.model


def _meta_shell(checkpoint):
    """The target's shell (`_meta_core`'s core inside it), on meta."""
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen4_35b_a3b_bf16__sm_103__tp1 import (
        modeling as M,
    )
    from tensorrt_llm._torch.models.checkpoints.hf.checkpoint_loader import HfCheckpointLoader
    from tensorrt_llm._torch.pyexecutor.model_loader import ModelLoader
    from tensorrt_llm.llmapi.llm_args import KvCacheConfig, TorchLlmArgs

    llm_args = TorchLlmArgs(
        model=str(checkpoint),
        trust_remote_code=True,
        max_seq_len=5120,
        max_batch_size=64,
        enable_chunked_prefill=False,
        kv_cache_config=KvCacheConfig(enable_block_reuse=False),
    )
    ModelLoader.load_config_and_apply_defaults(str(checkpoint), llm_args, HfCheckpointLoader())
    model_config = ModelConfig.from_pretrained(
        str(checkpoint),
        trust_remote_code=True,
        mapping=Mapping(world_size=1, tp_size=1, rank=0),
        sparse_attention_config=llm_args.sparse_attention_config,
        max_seq_len=llm_args.max_seq_len,
        max_batch_size=llm_args.max_batch_size,
        attn_backend="TRTLLM",
    )
    with torch.device("meta"):
        shell = M.ModelingV2Qwen435bA3bBf16Sm103Tp1(model_config)
    return M, shell


@_needs_gpu
def test_the_splice_of_an_image_prompt_is_the_builtins(checkpoint, configs, models, image_prompt):
    """For one image prompt, the token embedding the shell builds (`_splice_vision`) against the
    built-in's (`fuse_input_embeds` over its `Embedding` at tp1), both at the placeholder rows
    the executor computes (`filter_mm_token_from_input_ids` over `multimodal_token_ids`).

    Given the same tower rows the two embeddings are equal bit for bit, every row: the text
    rows the embedding table's, each image row at its placeholder. Each with its own tower,
    the text rows stay equal bit for bit and the image rows are the two towers' rows, as close
    as `test_the_tower_is_the_builtin_tower` holds them (`_DIRECT_COS`, and within `_BAND` of
    the relative L2 that test measures between them, `_DIRECT_REL_L2`). The token ids are not
    rewritten: PLE and the MTP draft read them."""
    import safetensors

    from tensorrt_llm._torch.models.modeling_multimodal_utils import (
        filter_mm_token_from_input_ids,
        fuse_input_embeds,
    )
    from tensorrt_llm._torch.modules.embedding import Embedding

    ids, _, pixel_values, grid_thw = image_prompt
    tower, builtin = models[:2]
    _, shell = _meta_shell(checkpoint)
    text = configs[0]

    # The embedding table, read through the weight table, into both.
    key = WT.MODEL_WEIGHTS.manifest(_dims(*configs))["embed"][0][0]
    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    with safetensors.safe_open(str(checkpoint / index[key]), framework="pt") as f:
        table = f.get_tensor(key).cuda()
    assert tuple(table.shape) == (text.vocab_size, text.hidden_size)
    shell.model.w["embed"] = torch.nn.Parameter(table, requires_grad=False)
    with torch.device("cuda"):
        embedding = Embedding(text.vocab_size, text.hidden_size, dtype=torch.bfloat16)
    embedding.weight.data.copy_(table)

    ids = ids.cuda()
    mm_token_ids = shell.multimodal_token_ids.cuda()
    text_rows, image_rows = filter_mm_token_from_input_ids(
        ids, vocab_size=text.vocab_size, mm_token_ids=mm_token_ids
    )
    assert torch.equal(image_rows, (ids == shell.model.image_token_id).nonzero().flatten())
    assert image_rows.numel() == _GRIDS[0][1] * _GRIDS[0][2] // 4
    px = pixel_values.to(device="cuda", dtype=torch.bfloat16)
    with torch.inference_mode():
        ours_rows = tower(px, grid_thw)
        theirs_rows = builtin.encode_batched(px, grid_thw)
        given = ids.clone()

        def builtin_splice(rows):
            fused_ids, embeds = fuse_input_embeds(
                embedding,
                ids,
                [rows],
                mm_token_ids=mm_token_ids,
                text_token_indices=text_rows,
                mm_token_indices=image_rows,
            )
            assert fused_ids is None
            return embeds

        same_rows = shell._splice_vision(ids, theirs_rows, image_rows)
        ours = shell._splice_vision(ids, ours_rows, image_rows)
        theirs = builtin_splice(theirs_rows)
    assert torch.equal(ids, given)
    assert ours.dtype == theirs.dtype == torch.bfloat16
    assert ours.shape == theirs.shape == (ids.shape[0], text.hidden_size)

    # The splice: every row equal to the built-in's, given the same tower rows.
    assert torch.equal(same_rows, theirs)
    # Each with its own tower: the text rows the table's, the image rows the towers'.
    assert torch.equal(ours[text_rows], theirs[text_rows])
    assert torch.equal(ours[text_rows], table[ids[text_rows].long()])
    assert torch.equal(ours[image_rows], ours_rows)
    direct = _stats(ours[image_rows], theirs[image_rows])
    print(f"\nimage prompt splice: target-vs-builtin image rows {_fmt(direct)}")
    assert direct["cos"] >= _DIRECT_COS, direct
    assert direct["rel_l2"] <= _BAND * _DIRECT_REL_L2, direct


def _builtin_indexer(core, layer_weights: dict):
    """The built-in's `QSAIndexer` of one attention layer, with that layer's tensors: built as
    `Qwen4ExpAttention` builds it, over the rope parameters `Qwen3Attention` derives."""
    from tensorrt_llm._torch.attention.backends.interface import (
        PositionalEmbeddingParams,
        RopeParams,
    )
    from tensorrt_llm._torch.attention.backends.sparse.qsa.indexer import QSAIndexer
    from tensorrt_llm.functional import PositionEmbeddingType

    text = core.model_config.pretrained_config
    rope_scaling = text.rope_scaling
    pos_embd_params = PositionalEmbeddingParams(
        type=PositionEmbeddingType.from_string(
            rope_scaling.get("type", rope_scaling.get("rope_type"))
        ),
        rope=RopeParams.from_config(text),
        mrope_section=rope_scaling.get("mrope_section", None),
        mrope_interleaved=rope_scaling.get("mrope_interleaved", False),
    )
    attention = SimpleNamespace(
        pretrained_config=text, hidden_size=text.hidden_size, pos_embd_params=pos_embd_params
    )
    params = core.model_config.sparse_attention_config.to_sparse_params(pretrained_config=text)
    with torch.device("cuda"):
        indexer = QSAIndexer(attention, params).eval()
    indexer.index_qk_proj.weight.data.copy_(layer_weights["idx_qk_w"])
    indexer.q_layernorm.weight.data.copy_(layer_weights["idx_qn"])
    indexer.k_layernorm.weight.data.copy_(layer_weights["idx_kn"])
    return indexer


def _planes(rows: int, kv_heads: int, head_dim: int):
    """Empty index and position planes `[pages, 32, kv_heads, head_dim]` / `[pages, 32, 3]`
    holding one request of `rows` tokens, and its block table (pages in reverse, so a page
    is not its column)."""
    pages = -(-rows // _TOKENS_PER_BLOCK) + 1
    index = torch.zeros(
        pages, _TOKENS_PER_BLOCK, kv_heads, head_dim, dtype=torch.bfloat16, device="cuda"
    )
    positions = torch.zeros(pages, _TOKENS_PER_BLOCK, 3, dtype=torch.int32, device="cuda")
    table = torch.arange(pages - 1, -1, -1, dtype=torch.int32, device="cuda")[None]
    return index, positions, table


def _gemma_rms(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    x = x.double()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * (1.0 + weight.double())


def _mrope_fp64(x, coords, theta, rotary_dim, section, only_axis=None):
    """`x` `[T, heads, dim]` NeoX-rotated over its first `rotary_dim` dims in fp64 at `coords`
    `[T, 3]`: pair `j` takes coordinate 1 when `j % 3 == 1 and j < 3 * section[1]`, 2 when
    `j % 3 == 2 and j < 3 * section[2]`, else 0 (the interleaved mRoPE), or `only_axis` for
    every pair."""
    pairs = rotary_dim // 2
    j = torch.arange(pairs, device=x.device)
    axis = torch.where(
        (j % 3 == 1) & (j < 3 * section[1]),
        1,
        torch.where((j % 3 == 2) & (j < 3 * section[2]), 2, 0),
    )
    if only_axis is not None:
        axis = torch.full_like(axis, only_axis)
    inv_freq = 1.0 / theta ** (
        torch.arange(0, rotary_dim, 2, dtype=torch.float64, device=x.device) / rotary_dim
    )
    angles = coords.double()[:, axis] * inv_freq  # [T, pairs]
    cos, sin = angles.cos()[:, None], angles.sin()[:, None]
    x = x.double()
    x1, x2 = x[..., :pairs], x[..., pairs:rotary_dim]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin, x[..., rotary_dim:]], -1)


@_needs_gpu
def test_the_index_rotations_of_an_image_prompt_are_the_builtins(checkpoint, configs, image_prompt):
    """For one image prompt, the first attention layer's QSA index query and compressed index
    keys as the target rotates them (`_attention_rope`, `_index_plane`) against the built-in
    `QSAIndexer`'s (`project`; `update_cache_and_compress`, which runs the fused compression)
    on the same index projection: each within `_ROTATION_BAND` times the built-in's own error
    against an fp64 reference of the interleaved 3-D mRoPE, and the compressed keys equal to
    the built-in's bit for bit (measured on sm_103: index q 0.00166 relative L2 from the
    reference, the built-in 0.00196). Rotating with coordinate 0 alone, as text does, misses that
    reference by over `_COORDINATE_0_MARGIN` times the bound on the image rows: the prompt's
    coordinates tell the two apart."""
    import safetensors

    from tensorrt_llm._torch.attention.backends.sparse.qsa.indexer import _position_coordinates

    ids, position_ids = image_prompt[:2]
    M, core = _meta_core(checkpoint)
    i = core.attn_layers[0]
    image_rows = (ids == core.image_token_id).nonzero().flatten().cuda()
    rows = ids.shape[0]
    pos3 = position_ids.reshape(3, rows).to(device="cuda", dtype=torch.int32).contiguous()
    assert image_rows.numel() == _GRIDS[0][1] * _GRIDS[0][2] // 4
    # The image's height and width coordinates are not its temporal one.
    assert (pos3[1, image_rows] != pos3[0, image_rows]).any()
    assert (pos3[2, image_rows] != pos3[0, image_rows]).any()

    # The layer's index tensors and norms, read through the weight table.
    manifest = WT.MODEL_WEIGHTS.manifest(_dims(*configs))
    names = ("idx_qk_w", "idx_qn", "idx_kn", "q_norm", "k_norm")
    keys = {name: manifest[f"l{i}_{name}"][0][0] for name in names}
    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    w = {}
    for name, key in keys.items():
        with safetensors.safe_open(str(checkpoint / index[key]), framework="pt") as f:
            w[name] = f.get_tensor(key).cuda()

    # One index projection for both: the layer's own over a seeded hidden state.
    generator = torch.Generator(device="cuda").manual_seed(0)
    hidden = torch.randn(rows, core.hidden, generator=generator, device="cuda")
    hidden = hidden.to(torch.bfloat16)
    builtin = _builtin_indexer(core, w)
    with torch.inference_mode():
        qk = builtin.index_qk_proj(hidden)

        # The target: the fused projection row with the index columns in place (the main q/k
        # heads are rotated beside them; their values do not reach the index planes).
        proj = torch.randn(rows, core.attn_in_width, generator=generator, device="cuda").to(
            torch.bfloat16
        )
        proj[:, core.index_col : core.index_col + core.index_width] = qk
        scratch = torch.empty(rows, core.index_scratch_width, dtype=torch.bfloat16, device="cuda")
        layer = SimpleNamespace(**{name: w[name] for name in names[1:]})
        # The fp32 cos|sin table both ropes and the compression read, as `post_load_weights`
        # builds it.
        core._cos_sin = core._rope_table(torch.device("cuda"))
        M._attention_rope(core, proj, scratch, layer, pos3)
        q_target = M._index_query(core, scratch).clone()
        t_index, t_positions, table = _planes(rows, core.index_kv_heads, core.index_head_dim)
        core._bound = SimpleNamespace(
            pools=SimpleNamespace(index_cache={i: t_index}, position_cache=t_positions)
        )
        request = torch.zeros(rows, dtype=torch.int32, device="cuda")
        logical = torch.arange(rows, dtype=torch.int32, device="cuda")
        M._index_plane(core, proj, i, layer, (request, logical, table, _TOKENS_PER_BLOCK, pos3.t()))

        # The built-in, on the same projection and coordinates.
        q_builtin, token_k, coordinates = builtin.project(hidden, position_ids.cuda())
        b_index, b_positions, _ = _planes(rows, core.index_kv_heads, core.index_head_dim)
        manager = SimpleNamespace(
            tokens_per_block=_TOKENS_PER_BLOCK,
            get_index_k_buffer=lambda layer_idx: b_index,
            get_qsa_position_buffer=lambda: b_positions,
            drop_qsa_speculative_record=lambda layer_idx: None,
            commits_qsa_speculative_record=lambda layer_idx: False,
        )
        metadata = SimpleNamespace(
            kv_cache_manager=manager,
            qsa_req_idx_per_token=request,
            qsa_logical_positions=logical,
            qsa_block_table=table,
            is_cuda_graph=False,
            num_contexts=1,
            num_seqs=1,
            num_tokens=rows,
        )
        builtin.update_cache_and_compress(i, token_k, coordinates, metadata)

    # Both stored the same coordinates; the built-in's rows are the processor's own.
    assert torch.equal(_position_coordinates(position_ids, rows).t().cuda().int(), pos3)
    assert torch.equal(t_positions, b_positions)
    page_rows = table[0].long().repeat_interleave(_TOKENS_PER_BLOCK)[:rows]
    within = torch.arange(rows, device="cuda") % _TOKENS_PER_BLOCK
    anchors = torch.arange(core.compress_ratio - 1, rows, core.compress_ratio, device="cuda")
    k_target = t_index[page_rows, within][anchors]
    k_builtin = b_index[page_rows, within][anchors]
    # The compression is the built-in's own kernel on the same raw keys, coordinates and table:
    # the planes are equal bit for bit, the raw keys between the anchors included.
    assert torch.equal(t_index, b_index), _stats(k_target, k_builtin)

    # The fp64 references: the index q norm + rope per row; the group mean of the raw keys,
    # the k norm and the rope at each group's first coordinates.
    rope = (core.theta, core.rotary_dim, core.mrope_section)
    coords = pos3.t()
    q_raw = qk[:, : core.index_heads * core.index_head_dim].reshape(rows, core.index_heads, -1)
    q_normed = _gemma_rms(q_raw, w["idx_qn"], core.eps)
    q_ref = _mrope_fp64(q_normed, coords, *rope)
    k_raw = qk[:, core.index_heads * core.index_head_dim :].reshape(rows, 1, -1)
    groups = len(anchors)
    mean = k_raw[: groups * core.compress_ratio].double()
    mean = mean.reshape(groups, core.compress_ratio, 1, -1).mean(1)
    k_normed = _gemma_rms(mean, w["idx_kn"], core.eps)
    starts = anchors - (core.compress_ratio - 1)
    k_ref = _mrope_fp64(k_normed, coords[starts], *rope)

    image_groups = torch.isin(starts, image_rows) | torch.isin(anchors, image_rows)
    for what, ours, theirs, ref, image in (
        ("index q", q_target, q_builtin, q_ref, image_rows),
        ("compressed k", k_target, k_builtin, k_ref, image_groups.nonzero().flatten()),
    ):
        ours_err, theirs_err = _stats(ours, ref), _stats(theirs, ref)
        print(
            f"\n{what}: target-vs-fp64 {_fmt(ours_err)} | builtin-vs-fp64 {_fmt(theirs_err)} | "
            f"target-vs-builtin {_fmt(_stats(ours, theirs))}"
        )
        for key in ("rel_l2", "max_abs"):
            assert ours_err[key] <= _ROTATION_BAND * theirs_err[key], (what, key, ours_err)
        # Text's rotation (every pair at coordinate 0) on the image rows.
        normed = q_normed if what == "index q" else k_normed
        at = coords if what == "index q" else coords[starts]
        text_rope = _mrope_fp64(normed[image], at[image], *rope, only_axis=0)
        miss = _stats(text_rope, ref[image])["max_abs"]
        bound = _ROTATION_BAND * theirs_err["max_abs"]
        print(
            f"{what}: coordinate-0 rotation misses the image rows by {miss:.4g} (bound {bound:.4g})"
        )
        assert miss > _COORDINATE_0_MARGIN * bound, (what, miss, bound)
