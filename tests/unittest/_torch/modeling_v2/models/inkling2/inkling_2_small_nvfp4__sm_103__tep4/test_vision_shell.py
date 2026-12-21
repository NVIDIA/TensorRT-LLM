# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the shell's side of the target's vision code (`vision.py`): the admission check of
an image payload, and the rows a step takes from the tower.

Both read only the host side of the payload, so a stand-in replaces the tower. The admission
check reads the tower's tile size and nothing else. A step's tower is a function that returns
its `pixel_values`, one number per tile, so a test reads which tiles a call got.
"""

from types import SimpleNamespace
from typing import Any, Optional, Union

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.inkling2.inkling_2_small_nvfp4__sm_103__tep4 import (
    vision,
)
from tensorrt_llm.inputs.multimodal import MultimodalParams, MultimodalRuntimeData

pytestmark = pytest.mark.cpu_only

#: The placeholder token's id in these prompts. The code under test reads rows, not token ids.
IMAGE_ID = 989
#: The release's tile size in pixels: 4,096 pixels are 103 tiles with padding.
TILE = 40
#: What the admission check reads of the tower.
TOWER = SimpleNamespace(dims=SimpleNamespace(tile_size=TILE))


def _payload(grids: list[list[int]]) -> dict[str, torch.Tensor]:
    """An image payload as the input processor makes it, with zero pixels: a tile per cell of
    each image's `(1, rows, columns)` grid."""
    tiles = sum(rows * cols for _, rows, cols in grids)
    return {
        "pixel_values": torch.zeros(tiles, TILE, TILE, 3, dtype=torch.bfloat16),
        "image_grid_thw": torch.tensor(grids, dtype=torch.int64),
    }


def _request(image: dict[str, torch.Tensor], **data: torch.Tensor) -> SimpleNamespace:
    return SimpleNamespace(py_multimodal_data={"image": image, **data})


def test_admission_refuses_a_malformed_payload() -> None:
    good = _payload([[1, 2, 3]])
    vision.validate_request(TOWER, _request(good))
    with pytest.raises(ValueError, match="describes 6 tiles"):
        vision.validate_request(TOWER, _request(dict(good, pixel_values=good["pixel_values"][:5])))
    with pytest.raises(ValueError, match="at least one row"):
        vision.validate_request(
            TOWER, _request(dict(good, image_grid_thw=torch.tensor([[1, 0, 3]])))
        )
    with pytest.raises(ValueError, match="3 image placeholders"):
        vision.validate_request(
            TOWER, _request(good, multimodal_embed_mask_cumsum=torch.tensor([3]))
        )
    with pytest.raises(ValueError, match="without its vision tower"):
        vision.validate_request(None, _request(good))


@pytest.mark.parametrize("grid", [[1, 104, 1], [1, 2, 104]], ids=["too_tall", "too_wide"])
def test_admission_refuses_an_image_with_a_side_over_the_limit(grid: list[int]) -> None:
    """4,096 pixels are 103 tiles with padding, so a side of 104 tiles is over the limit."""
    vision.validate_request(TOWER, _request(_payload([[1, 103, 1], [1, 1, 103]])))
    with pytest.raises(ValueError, match="image 1 has .* at most 4096 pixels"):
        vision.validate_request(TOWER, _request(_payload([[1, 1, 1], grid])))


# ----------------------------------------------------- the rows a step takes from the tower ---

#: How a request of `_step` carries images: None, "whole", "runtime", or its images' tiles.
_Images = Optional[Union[str, list[int]]]


def _step(requests: list[tuple[list[int], int, int, _Images]]) -> dict[str, Any]:
    """What the engine hands the shell for a step of context requests. `requests` holds, per
    request, its prompt, the chunk `[begin, end)` the step computes, and how it carries images:
    None, "whole" (no `multimodal_runtime`), "runtime", or the tiles of each of its images (with
    `multimodal_runtime`; otherwise the request holds one image). The tower of these tests
    returns `pixel_values`, and a request's rows count up from 100 times its number in the step."""
    params, ids = [], []
    for number, (prompt, begin, end, images) in enumerate(requests):
        if images is not None:
            mask = torch.tensor(prompt) == IMAGE_ID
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
    placeholders = [row for row, token in enumerate(ids) if token == IMAGE_ID]
    return dict(
        multimodal_params=params,
        mm_token_indices=torch.tensor(placeholders, dtype=torch.int64),
    )


def _pixel_values(pixel_values: torch.Tensor, image_grid_thw: torch.Tensor) -> torch.Tensor:
    return pixel_values


def test_a_placeholder_id_without_images_keeps_its_token_row() -> None:
    """The step's indices name the placeholder id in every context request; the rows the shell
    replaces are those of the requests with images, each request's own."""
    image = IMAGE_ID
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


def test_a_chunk_keeps_its_own_rows_beside_another_requests_placeholder_ids() -> None:
    image = IMAGE_ID
    chunked = [1] * 8 + [image] * 5 + [2] * 4
    kwargs = _step([([image, 5, image, 6], 0, 4, None), (chunked, 10, 16, "runtime")])
    assert kwargs["mm_token_indices"].tolist() == [0, 2, 4, 5, 6]
    rows, indices = vision.multimodal_embeds(_pixel_values, kwargs)
    assert indices.tolist() == [4, 5, 6]
    assert rows[:, 0].tolist() == [102, 103, 104]


def test_a_step_of_requests_with_images_only_keeps_the_engines_indices() -> None:
    image = IMAGE_ID
    kwargs = _step([([1, image, image], 0, 3, "runtime"), ([image, 2], 0, 2, "whole")])
    rows, indices = vision.multimodal_embeds(_pixel_values, kwargs)
    assert indices is kwargs["mm_token_indices"]
    assert rows[:, 0].tolist() == [0, 1, 100]


def test_a_chunk_runs_the_tower_on_the_images_it_reads_only() -> None:
    """A request of three images, of 4, 6 and 2 tiles, over four steps. Each step's tower call
    takes the images that hold the step's placeholders and no other, and the step keeps its
    rows of them. A step without placeholders calls no tower."""
    image = IMAGE_ID
    prompt = [1, 2] + [image] * 4 + [3] + [image] * 8 + [4, 5, 6]
    calls = []

    def tower(pixel_values: torch.Tensor, image_grid_thw: torch.Tensor) -> torch.Tensor:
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


def test_a_request_short_of_placeholder_rows_fails_the_step() -> None:
    """A request's rows never land in the request after it."""
    image = IMAGE_ID
    kwargs = _step([([1, image, image, 2], 0, 4, "runtime"), ([image, 3, image], 0, 3, None)])
    indices = kwargs["mm_token_indices"]
    assert indices.tolist() == [1, 2, 4, 6]
    kwargs["mm_token_indices"] = indices[indices != 2]
    with pytest.raises(AssertionError, match="2 rows from the tower and 1 placeholder rows"):
        vision.multimodal_embeds(_pixel_values, kwargs)
