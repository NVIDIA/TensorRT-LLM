# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU tests of the target's vision tower and of its rows' splice into the decoder.

The tower (`vision.py`) is compared with `_inkling2_vision_reference.py`, transformers 5.23's
forward in plain torch: at the small geometry with random weights, and on the release's weights
when the checkpoint is under `LLM_MODELS_ROOT`. The splice runs through the small model
(`_inkling2_small_model.py`): a step's placeholder rows carry the tower's rows and every other
row its token's embedding, and a prompt whose chunks split an image gives the logits of the
prompt computed whole, to the rounding of steps of other sizes.
"""

import json
import os
from types import SimpleNamespace

import _inkling2_small_model as small
import pytest
import torch
from _inkling2_checkpoint import SMALL_TEXT, SMALL_VISION, random_vision_checkpoint, vision_layout
from _inkling2_vision_reference import reference_tower

from tensorrt_llm._torch.configs import Inkling2Config
from tensorrt_llm._torch.modeling_v2.models.inkling2.config import InklingVisionDims
from tensorrt_llm._torch.modeling_v2.models.inkling2.inkling_2_small_nvfp4__sm_103__tep4 import (
    modeling,
    vision,
)
from tensorrt_llm._torch.modeling_v2.models.inkling2.inkling_2_small_nvfp4__sm_103__tep4 import (
    weights as w,
)
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.inputs.multimodal import MultimodalParams, MultimodalRuntimeData

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() != 103,
    reason="the target's kernels are certified on sm_103 only",
)

VOCAB = SMALL_TEXT["unpadded_vocab_size"]
#: Text tokens after the image and decode steps after the prompt where the chunked prompt is
#: compared with the whole one: the compared tokens must be many for the statistics
#: `assert_logits_agree` bounds to be steady, since the small model amplifies rounding.
AFTER_IMAGE = 120
DECODE_STEPS = 16
CHECKPOINT = os.path.join(os.environ.get("LLM_MODELS_ROOT", ""), "Inkling-2-Small")


def _tower(tensors: dict, dims: InklingVisionDims) -> vision.VisionTower:
    """The target's tower over checkpoint-named tensors, through the weight table's transforms."""
    table = {}
    for entry in w.vision_entries(dims):
        table[entry.name] = entry.transform(tuple(tensors[n] for n in entry.sources), None)
    return vision.VisionTower(table, dims)


@pytest.fixture(scope="module")
def small_tower():
    dims = InklingVisionDims.from_config(
        Inkling2Config(vision_config=dict(SMALL_VISION)).vision_config, SMALL_TEXT["hidden_size"]
    )
    tensors = {k: v.cuda() for k, v in random_vision_checkpoint(dims, seed=3).items()}
    return _tower(tensors, dims), tensors, dims


@pytest.mark.parametrize(
    "sizes",
    [[(40, 40)], [(70, 110)], [(120, 80), (40, 40), (33, 161)]],
    ids=["one_tile", "padded_2x3", "three_images"],
)
@torch.inference_mode()
def test_the_tower_gives_the_reference_rows(small_tower, sizes):
    tower, tensors, dims = small_tower
    images = small.random_images(sizes, seed=len(sizes))
    out = tower(images["pixel_values"], images["image_grid_thw"])
    ref = reference_tower(tensors, dims, images["pixel_values"], images["image_grid_thw"])
    assert out.shape == ref.shape == (images["pixel_values"].shape[0], SMALL_TEXT["hidden_size"])
    assert torch.isfinite(out).all()
    # Both in bf16 with the same op order but for the stacked q/k/v GEMM and the GEMM kernels.
    torch.testing.assert_close(out.float(), ref.float(), atol=2e-2, rtol=2e-2)


@torch.inference_mode()
def test_an_image_does_not_change_another_images_rows(small_tower):
    """Attention stays within an image: a second image leaves the first one's rows as they are
    alone."""
    tower, _, _ = small_tower
    pair = small.random_images([(80, 120), (40, 80)], seed=5)
    first_tiles = 2 * 3
    alone = tower(pair["pixel_values"][:first_tiles], pair["image_grid_thw"][:1])
    both = tower(pair["pixel_values"], pair["image_grid_thw"])
    torch.testing.assert_close(both[:first_tiles], alone, atol=0, rtol=0)


@pytest.mark.skipif(
    not os.path.isdir(CHECKPOINT),
    reason="needs the Inkling-2-Small checkpoint under LLM_MODELS_ROOT",
)
@torch.inference_mode()
def test_the_tower_on_the_release_weights_gives_the_reference_rows():
    from safetensors import safe_open

    config = Inkling2Config.from_json_file(os.path.join(CHECKPOINT, "config.json"))
    dims = InklingVisionDims.from_config(config.vision_config, config.text_config.hidden_size)
    with open(os.path.join(CHECKPOINT, "model.safetensors.index.json")) as f:
        weight_map = json.load(f)["weight_map"]
    files = {}
    for name, file in weight_map.items():
        if name.startswith("model.visual."):
            files.setdefault(file, []).append(name)
    tensors = {}
    for file, file_names in files.items():
        with safe_open(os.path.join(CHECKPOINT, file), framework="pt", device="cuda") as f:
            for name in file_names:
                tensors[name] = f.get_tensor(name)
    assert set(tensors) == set(vision_layout(dims))
    images = small.random_images([(200, 280), (40, 120)], seed=7)
    out = _tower(tensors, dims)(images["pixel_values"], images["image_grid_thw"])
    ref = reference_tower(tensors, dims, images["pixel_values"], images["image_grid_thw"])
    assert torch.isfinite(out).all()
    scale = ref.float().abs().amax(dim=-1, keepdim=True)
    err = (out.float() - ref.float()).abs() / scale
    # 23 bf16 layers: the GEMM kernels' rounding differences grow through the residual stream.
    assert err.max() < 0.05 and err.mean() < 2e-3, (err.max().item(), err.mean().item())
    cos = torch.nn.functional.cosine_similarity(out.float(), ref.float(), dim=-1)
    assert cos.min() > 0.999, cos.min().item()


# ---------------------------------------------------------------------- the splice ---


@pytest.fixture(scope="module")
def model():
    with small.SmallModel(seed=0) as m:
        yield m


def _prompt(seed, before=20, tiles=6, after=13):
    g = torch.Generator().manual_seed(seed)
    text = torch.randint(0, small.IMAGE_ID, (before + after,), generator=g).tolist()
    return text[:before] + [small.IMAGE_ID] * tiles + text[before:]


def _run(model, prompt, chunks, images):
    request = model.new_request(prompt)
    try:
        return model.prefill(request, chunks, images=images)[:, :VOCAB]
    finally:
        model.release(request)


def _recording_embeddings(model, monkeypatch) -> list:
    """Record the decoder's first input of every forward: the normalized embeddings, spliced."""
    recorded = []
    real = modeling.rmsnorm_to_bf16
    embed_norm = model.model.model.w.embed_norm

    def record(x, weight, eps):
        out = real(x, weight, eps)
        if weight is embed_norm:
            recorded.append(out)
        return out

    monkeypatch.setattr(modeling, "rmsnorm_to_bf16", record)
    return recorded


@torch.inference_mode()
def test_placeholder_rows_carry_the_towers_rows(model, monkeypatch):
    """The decoder's first input: the tower's rows at the placeholders, the token embeddings
    elsewhere."""
    images = small.random_images([(80, 120)], seed=11)
    prompt = _prompt(seed=12)
    real = modeling.rmsnorm_to_bf16
    recorded = _recording_embeddings(model, monkeypatch)
    _run(model, prompt, [len(prompt)], images)
    (partial,) = recorded
    rows = model.model.vision_tower(images["pixel_values"], images["image_grid_thw"])
    is_image = torch.tensor(prompt, device="cuda") == small.IMAGE_ID
    torch.testing.assert_close(partial[is_image], rows, atol=0, rtol=0)
    text_ids = torch.tensor(prompt, device="cuda")[~is_image]
    core = model.model.model
    embedding = torch.nn.functional.embedding(text_ids, core.w.embed)
    expected = real(embedding, core.w.embed_norm, core.eps)
    torch.testing.assert_close(partial[~is_image], expected, atol=0, rtol=0)


@torch.inference_mode()
def test_the_image_reaches_the_logits_after_it_and_not_before(model):
    prompt = _prompt(seed=13)
    first = _run(model, prompt, [len(prompt)], small.random_images([(80, 120)], seed=14))
    other = _run(model, prompt, [len(prompt)], small.random_images([(80, 120)], seed=15))
    start = prompt.index(small.IMAGE_ID)
    torch.testing.assert_close(first[:start], other[:start], atol=0, rtol=0)
    assert (first[start:] - other[start:]).abs().mean() > 0.05


_THREE = [(80, 120), (40, 80), (80, 40)]


@pytest.mark.parametrize(
    "sizes, chunks",
    [
        ([(80, 120)], [24, 15]),
        ([(80, 120)], [21, 3, 15]),
        ([(80, 120)], [20, 6, 13]),
        (_THREE, [24, 19]),
        (_THREE, [28, 15]),
        (_THREE, [21, 6, 2, 14]),
    ],
    ids=[
        "image_split_in_two",
        "image_over_three_chunks",
        "image_its_own_chunk",
        "first_of_three_images_split",
        "split_between_images",
        "three_images_over_four_chunks",
    ],
)
@torch.inference_mode()
def test_each_chunk_splices_its_slice_of_the_rows(model, monkeypatch, sizes, chunks):
    """A chunk's placeholder rows carry the tower's rows for the image tokens it holds, in
    order, whichever way the chunks split the images. The rows are those of a tower call on all
    the request's images, though a chunk's call takes only the images it reads."""
    images = small.random_images(sizes, seed=16)
    prompt = _prompt(seed=17, tiles=images["pixel_values"].shape[0])
    rows = model.model.vision_tower(images["pixel_values"], images["image_grid_thw"])
    recorded = _recording_embeddings(model, monkeypatch)
    _run(model, prompt, chunks, images)
    assert len(recorded) == len(chunks)
    start = done = 0
    for n, partial in zip(chunks, recorded):
        is_image = torch.tensor(prompt[start : start + n], device="cuda") == small.IMAGE_ID
        count = int(is_image.sum())
        torch.testing.assert_close(partial[is_image], rows[done : done + count], atol=0, rtol=0)
        start, done = start + n, done + count
    assert done == rows.shape[0]


def _run_and_decode(model, prompt, chunks, images, tokens):
    """The prompt's logits `[P, vocab]`, then those of a decode step per token in `tokens`."""
    request = model.new_request(prompt, max_new_tokens=len(tokens) + 1)
    try:
        rows = [model.prefill(request, chunks, images=images)]
        rows += [model.decode([request], [token]) for token in tokens]
        return torch.cat(rows)[:, :VOCAB]
    finally:
        model.release(request)


@torch.inference_mode()
def test_chunks_through_an_image_give_the_whole_prompts_logits(model):
    """Splitting the image between two chunks gives the whole prompt's logits, to the rounding
    of steps of other sizes (`assert_logits_agree`), for the tokens of the second chunk and the
    decode steps after the prompt."""
    images = small.random_images([(80, 120)], seed=16)
    prompt = _prompt(seed=17, after=AFTER_IMAGE)
    g = torch.Generator().manual_seed(1017)
    tokens = torch.randint(0, small.IMAGE_ID, (DECODE_STEPS,), generator=g).tolist()
    whole = _run_and_decode(model, prompt, [len(prompt)], images, tokens)
    chunked = _run_and_decode(model, prompt, [24, len(prompt) - 24], images, tokens)
    small.assert_logits_agree(chunked[24:], whole[24:])


def test_admission_refuses_a_malformed_payload(model):
    tower = model.model.vision_tower
    good = small.random_images([(80, 120)], seed=18)
    request = SimpleNamespace(py_multimodal_data={"image": dict(good)})
    vision.validate_request(tower, request)
    request.py_multimodal_data = {"image": dict(good, pixel_values=good["pixel_values"][:5])}
    with pytest.raises(ValueError, match="describes 6 tiles"):
        vision.validate_request(tower, request)
    request.py_multimodal_data = {"image": dict(good, image_grid_thw=torch.tensor([[1, 0, 3]]))}
    with pytest.raises(ValueError, match="at least one row"):
        vision.validate_request(tower, request)
    request.py_multimodal_data = {
        "image": dict(good),
        "multimodal_embed_mask_cumsum": torch.tensor([3]),
    }
    with pytest.raises(ValueError, match="3 image placeholders"):
        vision.validate_request(tower, request)
    with pytest.raises(ValueError, match="without its vision tower"):
        vision.validate_request(None, request)


@pytest.mark.parametrize("grid", [[1, 104, 1], [1, 2, 104]], ids=["too_tall", "too_wide"])
def test_admission_refuses_an_image_with_a_side_over_the_limit(model, grid):
    """4,096 pixels are 103 tiles with padding, so a side of 104 tiles is over the limit."""
    tower = model.model.vision_tower
    tile = tower.dims.tile_size

    def request(grids):
        tiles = sum(rows * cols for _, rows, cols in grids)
        pixel_values = torch.zeros(tiles, tile, tile, 3, dtype=torch.bfloat16)
        image = {"pixel_values": pixel_values, "image_grid_thw": torch.tensor(grids)}
        return SimpleNamespace(py_multimodal_data={"image": image})

    vision.validate_request(tower, request([[1, 103, 1], [1, 1, 103]]))
    with pytest.raises(ValueError, match="image 1 has .* at most 4096 pixels"):
        vision.validate_request(tower, request([[1, 1, 1], grid]))


# ------------------------------------------- the placeholder id in a request without images ---


def _step(requests) -> dict:
    """What the engine hands the shell for a step of context requests. `requests` holds, per
    request, its prompt, the chunk `[begin, end)` the step computes, and how it carries images:
    None, "whole" (no `multimodal_runtime`), "runtime", or the tiles of each of its images (with
    `multimodal_runtime`; otherwise the request holds one image). The tower of these tests
    returns `pixel_values`, and a request's rows count up from 100 times its number in the step."""
    params, ids = [], []
    for number, (prompt, begin, end, images) in enumerate(requests):
        if images is not None:
            mask = torch.tensor(prompt) == small.IMAGE_ID
            rows = 100.0 * number + torch.arange(int(mask.sum()), dtype=torch.float32)[:, None]
            runtime = None
            if images != "whole":
                runtime = MultimodalRuntimeData(
                    past_seen_token_num=begin, chunk_end_pos=end, embed_mask_cumsum=mask.cumsum(0)
                )
            tiles = images if isinstance(images, list) else [int(mask.sum())]
            grid = torch.tensor([[1, 1, n] for n in tiles], dtype=torch.int64)
            params.append(
                MultimodalParams(
                    multimodal_data={"image": {"pixel_values": rows, "image_grid_thw": grid}},
                    multimodal_runtime=runtime,
                    input_ids_start_offset=len(ids),
                )
            )
        ids.extend(prompt[begin:end])
    placeholders = [row for row, token in enumerate(ids) if token == small.IMAGE_ID]
    return dict(
        multimodal_params=params,
        mm_token_indices=torch.tensor(placeholders, dtype=torch.int64),
    )


def _pixel_values(pixel_values, image_grid_thw):
    return pixel_values


def test_a_placeholder_id_without_images_keeps_its_token_row():
    """The step's indices name the placeholder id in every context request; the rows the shell
    replaces are those of the requests with images, each request's own."""
    image = small.IMAGE_ID
    kwargs = _step(
        [
            ([5, image, 6, image, 7], 0, 5, None),
            ([1, 2, image, image, image, 3, 4, 8, 9], 0, 9, "runtime"),
            ([image, 9], 0, 2, None),
            ([image, image, 3], 0, 3, "whole"),
        ]
    )
    assert kwargs["mm_token_indices"].tolist() == [1, 3, 7, 8, 9, 14, 16, 17]
    rows, indices = vision.multimodal_embeds(_pixel_values, kwargs)
    assert indices.tolist() == [7, 8, 9, 16, 17]
    assert indices.dtype == torch.int64
    assert rows[:, 0].tolist() == [100, 101, 102, 300, 301]


def test_a_chunk_keeps_its_own_rows_beside_another_requests_placeholder_ids():
    image = small.IMAGE_ID
    chunked = [1] * 8 + [image] * 5 + [2] * 4
    kwargs = _step([([image, 5, image, 6], 0, 4, None), (chunked, 10, 16, "runtime")])
    assert kwargs["mm_token_indices"].tolist() == [0, 2, 4, 5, 6]
    rows, indices = vision.multimodal_embeds(_pixel_values, kwargs)
    assert indices.tolist() == [4, 5, 6]
    assert rows[:, 0].tolist() == [102, 103, 104]


def test_a_step_of_requests_with_images_only_keeps_the_engines_indices():
    image = small.IMAGE_ID
    kwargs = _step([([1, image, image], 0, 3, "runtime"), ([image, 2], 0, 2, "whole")])
    rows, indices = vision.multimodal_embeds(_pixel_values, kwargs)
    assert indices is kwargs["mm_token_indices"]
    assert rows[:, 0].tolist() == [0, 1, 100]


def test_a_chunk_runs_the_tower_on_the_images_it_reads_only():
    """A request of three images, of 4, 6 and 2 tiles, over four steps. Each step's tower call
    takes the images that hold the step's placeholders and no other, and the step keeps its
    rows of them. A step without placeholders calls no tower."""
    image = small.IMAGE_ID
    prompt = [1, 2] + [image] * 4 + [3] + [image] * 8 + [4, 5, 6]
    calls = []

    def tower(pixel_values, image_grid_thw):
        calls.append((pixel_values[:, 0].tolist(), image_grid_thw[:, 2].tolist()))
        return pixel_values

    kept = []
    for begin, end in [(0, 5), (5, 9), (9, 15), (15, 18)]:
        embeds = vision.multimodal_embeds(tower, _step([(prompt, begin, end, [4, 6, 2])]))
        kept.append(None if embeds is None else embeds[0][:, 0].tolist())
    assert kept == [[0, 1, 2], [3, 4, 5], [6, 7, 8, 9, 10, 11], None]
    assert calls == [
        ([0, 1, 2, 3], [4]),
        ([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [4, 6]),
        ([4, 5, 6, 7, 8, 9, 10, 11], [6, 2]),
    ]


def test_a_request_short_of_placeholder_rows_fails_the_step():
    """A request's rows never land in the request after it."""
    image = small.IMAGE_ID
    kwargs = _step([([1, image, image, 2], 0, 4, "runtime"), ([image, 3, image], 0, 3, None)])
    indices = kwargs["mm_token_indices"]
    assert indices.tolist() == [1, 2, 4, 6]
    kwargs["mm_token_indices"] = indices[indices != 2]
    with pytest.raises(AssertionError, match="2 rows from the tower and 1 placeholder rows"):
        vision.multimodal_embeds(_pixel_values, kwargs)
