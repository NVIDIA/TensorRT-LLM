# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from tensorrt_llm.bench.benchmark.visual_gen_utils import load_visual_gen_prompts

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize("prompt", ["2026", "null", '"a red fox"', '["red", "blue"]'])
def test_prompt_file_keeps_plain_text_that_is_valid_json(tmp_path, prompt):
    prompt_file = tmp_path / "prompts.txt"
    prompt_file.write_text(f"{prompt}\n", encoding="utf-8")

    requests = load_visual_gen_prompts(None, str(prompt_file), num_prompts=1)

    assert [request.prompt for request in requests] == [prompt]


def test_prompt_file_keeps_jsonl_prompt_fields(tmp_path):
    prompt_file = tmp_path / "prompts.jsonl"
    prompt_file.write_text(
        '{"text":"a red fox"}\n{"prompt":"a blue whale"}\na silver moon\n',
        encoding="utf-8",
    )

    requests = load_visual_gen_prompts(None, str(prompt_file), num_prompts=3)

    assert [request.prompt for request in requests] == [
        "a red fox",
        "a blue whale",
        "a silver moon",
    ]
