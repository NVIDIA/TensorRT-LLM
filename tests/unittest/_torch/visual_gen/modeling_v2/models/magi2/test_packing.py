# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

from tensorrt_llm._torch.visual_gen.modeling_v2.models.magi2.components.transformer import (
    rope_tables,
    time_embedding,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.magi2.packing import (
    TokenLayout,
    patchify_video,
    unpatchify_video,
)

pytestmark = pytest.mark.cpu_only

_LAYOUTS = [
    TokenLayout(video=(3, 2, 4), audio=17, text=9),
    TokenLayout(video=(2, 4, 2), audio=9, text=0, image=(2, 3)),
]


@pytest.mark.parametrize("layout", _LAYOUTS, ids=["text", "image"])
@pytest.mark.parametrize("ranks", [1, 3, 4])
def test_ranks_cover_every_token_once(layout, ranks) -> None:
    rows = -(-layout.num_tokens // ranks)
    video, image, audio, text, mark = layout.segments
    covered = ([], [], [])
    for rank in range(ranks):
        shares = layout.modality_rows(rank * rows, (rank + 1) * rows)
        assert sum(share.stop - share.start for share in shares) == rows
        for table, share in zip(covered, shares):
            table.extend(range(share.start, share.stop))
    assert covered[0] == list(range(video + image))
    assert covered[1] == list(range(audio))
    assert covered[2] == list(range(text + mark + rows * ranks - layout.num_tokens))


@pytest.mark.parametrize("layout", _LAYOUTS, ids=["text", "image"])
def test_positions_and_noise_flags_follow_the_token_order(layout) -> None:
    device = torch.device("cpu")
    positions, noisy = layout.positions(device), layout.is_noisy(device)
    assert positions.shape == (layout.num_tokens, 3) and noisy.shape == (layout.num_tokens,)
    video, image, audio, text, mark = positions.split(layout.segments)
    frames, height, width = layout.video
    assert video[0].tolist() == [0, -(height - 1) / 2, -(width - 1) / 2]
    assert video[-1].tolist() == [frames - 1, (height - 1) / 2, (width - 1) / 2]
    # Audio spans the time of the video and has no place in space.
    assert audio[-1].tolist() == [(layout.audio - 1) // 8, 0, 0]
    assert not text.any()
    if layout.image:
        assert set(image[:, 0].tolist()) == {frames + 2}
        assert mark.tolist() == [[frames + 2, -1.5, -2.0]]
    for expected, flags in zip((True, False, True, False, False), noisy.split(layout.segments)):
        assert (flags == expected).all()


@pytest.mark.parametrize(
    "name, text, image", [("image", 31, (4, 6)), ("text", 1, None), ("empty", 0, None)]
)
def test_rope_and_time_rows_match_the_official_code(name, text, image) -> None:
    official = load_file(Path(__file__).with_name("official_outputs.safetensors"))
    layout = TokenLayout(video=(4, 4, 6), audio=26, text=text, image=image)
    device = torch.device("cpu")
    cos, sin = rope_tables(layout.positions(device), head_dim=128)
    rope = torch.cat([sin, cos], dim=1)[:, ::5]
    times = time_embedding(torch.tensor([0.0, 0.7]), 8)[layout.is_noisy(device).long()]
    torch.testing.assert_close(rope, official[f"rope.{name}"], rtol=0, atol=1e-5)
    torch.testing.assert_close(times, official[f"times.{name}"], rtol=0, atol=1e-4)


def test_patchify_round_trip() -> None:
    latents = torch.randn(5, 3, 2, 4)
    tokens = patchify_video(latents)
    assert torch.equal(tokens[-1], latents[:, -1, -1, -1])
    assert torch.equal(unpatchify_video(tokens, (3, 2, 4)), latents)
