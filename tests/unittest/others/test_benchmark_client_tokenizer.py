# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The benchmark client's tokenizer loads through the server's loader, except in slow mode.

`backend_request_func.get_tokenizer` calls `TransformersTokenizer.from_pretrained`, so it loads
every checkpoint the server loads and tokenizes as the server does. Slow mode takes
`AutoTokenizer`'s own result or error, since the server's loader falls back to the fast tokenizer.
"""

from unittest import mock

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import AutoTokenizer, PreTrainedTokenizerFast

from tensorrt_llm.serve.scripts.backend_request_func import get_tokenizer

pytestmark = pytest.mark.cpu_only

# What AutoTokenizer.from_pretrained raises on GLM-5.2's config under transformers 5.x.
_GLM_5_2_CONFIG_ERROR = (
    "The `layer_types` entries must be in ('full_attention', 'sliding_attention', "
    "'chunked_attention', 'linear_attention', 'conv', 'mamba', 'attention', 'sparse', 'dense', "
    "'hybrid', 'moe') but got ['deepseek_sparse_attention', 'deepseek_sparse_attention']"
)


def test_get_tokenizer_routes_through_transformers_tokenizer():
    inner = mock.MagicMock()
    wrapper = mock.MagicMock(tokenizer=inner)
    with mock.patch(
        "tensorrt_llm.tokenizer.TransformersTokenizer.from_pretrained", return_value=wrapper
    ) as routed:
        out = get_tokenizer("dummy/model", trust_remote_code=True)

    routed.assert_called_once_with("dummy/model", trust_remote_code=True)
    # The client uses the Hugging Face tokenizer itself, not the wrapper.
    assert out is inner


def test_benchmarks_use_cached_tekken_backend():
    from test_common.mistral_tekken import load_tekken

    from tensorrt_llm.bench.utils.data import initialize_tokenizer

    adapter = load_tekken("bundled")
    wrapper = mock.Mock(
        is_hub_tokenizer=True,
        tokenizer=adapter.tokenizer,
        transformers_tokenizer=adapter.transformers_tokenizer,
    )
    with mock.patch(
        "tensorrt_llm.tokenizer.TransformersTokenizer.from_pretrained", return_value=wrapper
    ):
        for load in (get_tokenizer, initialize_tokenizer):
            tokenizer = load("dummy/model")
            assert tokenizer.pad_token_id == 11
            assert tokenizer.vocab_size == 131072
            assert tokenizer.encode("hi", add_special_tokens=False) == [8101]


def _write_tokenizer(path):
    tokenizer = Tokenizer(models.WordLevel({"hello": 0, "world": 1, "[UNK]": 2}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.save(str(path / "tokenizer.json"))


def test_loads_a_checkpoint_whose_config_autotokenizer_rejects(tmp_path):
    _write_tokenizer(tmp_path)
    with mock.patch.object(
        AutoTokenizer, "from_pretrained", side_effect=ValueError(_GLM_5_2_CONFIG_ERROR)
    ):
        tokenizer = get_tokenizer(str(tmp_path))

    assert isinstance(tokenizer, PreTrainedTokenizerFast)
    assert tokenizer("hello world").input_ids == [0, 1]


def test_slow_mode_keeps_the_error_of_a_config_autotokenizer_rejects(tmp_path):
    _write_tokenizer(tmp_path)
    error = ValueError(_GLM_5_2_CONFIG_ERROR)
    with mock.patch.object(AutoTokenizer, "from_pretrained", side_effect=error) as loaded:
        with pytest.raises(ValueError) as raised:
            get_tokenizer(str(tmp_path), tokenizer_mode="slow")

    assert raised.value is error
    loaded.assert_called_once_with(str(tmp_path), trust_remote_code=False, use_fast=False)


def test_other_load_errors_propagate(tmp_path):
    _write_tokenizer(tmp_path)
    error = OSError("Can't load tokenizer")
    with mock.patch.object(AutoTokenizer, "from_pretrained", side_effect=error):
        with pytest.raises(OSError) as raised:
            get_tokenizer(str(tmp_path))
    assert raised.value is error
