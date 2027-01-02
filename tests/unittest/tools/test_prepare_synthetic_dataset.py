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
"""Length distributions of ``trtllm-bench prepare-dataset`` synthetic datasets (no tokenizer download)."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from click.testing import CliRunner
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast

from tensorrt_llm.bench.dataset import prepare_synthetic_data
from tensorrt_llm.bench.dataset.utils import gen_random_tokens

pytestmark = pytest.mark.cpu_only

_NUM_REQUESTS = 200


class _Tokenizer:
    vocab_size = 100000
    eos_token_id = vocab_size - 1


def test_random_tokens_with_optional_eos():
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordLevel({"end": 0, "hi": 1})))
    tokens = gen_random_tokens([16], tokenizer, random_seed=420)
    assert len(tokens[0]) == 16
    assert set(tokens[0]) == {0, 1}

    tokenizer.eos_token = "end"
    assert gen_random_tokens([16], tokenizer, random_seed=420) == [[1] * 16]


def _lengths(tmp_path, command, args, random_seed=420):
    output = tmp_path / "dataset.jsonl"
    root_args = SimpleNamespace(
        tokenizer=_Tokenizer(),
        output=str(output),
        random_seed=random_seed,
        task_id=-1,
        rand_task_id=None,
        lora_dir=None,
    )
    result = CliRunner().invoke(
        command, ["--num-requests", str(_NUM_REQUESTS), *args], obj=root_args
    )
    assert result.exit_code == 0, result.output
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert len(rows) == _NUM_REQUESTS
    return ([len(row["input_ids"]) for row in rows], [row["output_tokens"] for row in rows])


_COMMANDS = [
    pytest.param(
        prepare_synthetic_data.token_norm_dist,
        [
            "--input-mean",
            "1000",
            "--input-stdev",
            "200",
            "--output-mean",
            "500",
            "--output-stdev",
            "100",
        ],
        id="norm",
    ),
    pytest.param(
        prepare_synthetic_data.token_unif_dist,
        [
            "--input-min",
            "100",
            "--input-max",
            "2000",
            "--output-min",
            "50",
            "--output-max",
            "1000",
        ],
        id="unif",
    ),
]


@pytest.mark.parametrize("command, args", _COMMANDS)
def test_input_and_output_lengths_are_not_correlated(tmp_path, command, args):
    input_lens, output_lens = _lengths(tmp_path, command, args)
    # Output lengths come from their own random stream, so they do not track the input lengths.
    assert len(set(input_lens)) > 1 and len(set(output_lens)) > 1
    assert abs(np.corrcoef(input_lens, output_lens)[0, 1]) < 0.3


@pytest.mark.parametrize("command, args", _COMMANDS)
def test_same_seed_is_reproducible(tmp_path, command, args):
    first = _lengths(tmp_path / "first", command, args)
    second = _lengths(tmp_path / "second", command, args)
    assert first == second


def test_norm_dist_accepts_max_numpy_seed(tmp_path):
    # The output lengths use ``random_seed + 1``, which must stay within numpy's 32-bit seed range.
    args = [
        "--input-mean",
        "1000",
        "--input-stdev",
        "0",
        "--output-mean",
        "500",
        "--output-stdev",
        "0",
    ]
    input_lens, output_lens = _lengths(
        tmp_path, prepare_synthetic_data.token_norm_dist, args, random_seed=2**32 - 1
    )
    assert set(input_lens) == {1000} and set(output_lens) == {500}
