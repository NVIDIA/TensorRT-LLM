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

import gc
import os
import unittest
from pathlib import Path

import pytest
import torch
from transformers import LlamaConfig

from tensorrt_llm import LLM, SamplingParams
from tensorrt_llm.llmapi import KvCacheConfig, SaveHiddenStatesDecodingConfig

TINY_HIDDEN_SIZE = 512
# Default SaveHiddenStates capture requires num_hidden_layers > 5.
TINY_NUM_LAYERS = 6


def _build_tiny_target_dir(tmp_path: Path) -> Path:
    target_dir = tmp_path / "target"
    config = LlamaConfig(
        architectures=["LlamaForCausalLM"],
        hidden_size=TINY_HIDDEN_SIZE,
        intermediate_size=1024,
        num_hidden_layers=TINY_NUM_LAYERS,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=128,
        vocab_size=256,
        max_position_embeddings=128,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
        torch_dtype="bfloat16",
    )
    config.save_pretrained(target_dir)
    return target_dir


def _run_save_state(tmp_path: Path, layers_to_capture: set[int] | None) -> tuple[dict, list[int]]:
    target_model_dir = _build_tiny_target_dir(tmp_path)
    output_dir = tmp_path / "saved"
    output_dir.mkdir()
    tok_ids = [1, 3, 5, 7, 9]

    spec_config = SaveHiddenStatesDecodingConfig(
        output_directory=str(output_dir),
        write_interval=1,
        file_prefix="data",
        eagle3_layers_to_capture=layers_to_capture,
    )

    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("TLLM_WORKER_USE_SINGLE_PROCESS", "1")
        llm_spec = LLM(
            model=target_model_dir,
            attn_backend="TRTLLM",
            disable_overlap_scheduler=True,
            cuda_graph_config=None,
            max_batch_size=1,
            max_seq_len=128,
            max_num_tokens=128,
            kv_cache_config=KvCacheConfig(enable_block_reuse=False, max_tokens=512),
            enable_chunked_prefill=False,
            load_format="dummy",
            skip_tokenizer_init=True,
            speculative_config=spec_config,
        )
        try:
            sampling_params = SamplingParams(max_tokens=4, temperature=0, end_id=-1)
            for _ in llm_spec.generate_async(tok_ids, sampling_params, streaming=True):
                pass
        finally:
            llm_spec.shutdown()
            del llm_spec
            gc.collect(2)
            torch.cuda.empty_cache()

    saved_path = output_dir / "data_1.pt"
    assert os.path.exists(saved_path)
    return torch.load(saved_path)[0], tok_ids


def test_multi_save_state(tmp_path: Path):
    layers_to_capture = {1, 2, 3}
    saved_data, tok_ids = _run_save_state(tmp_path, layers_to_capture)

    assert saved_data["aux_hidden_states"].shape == (
        len(tok_ids),
        TINY_HIDDEN_SIZE * len(layers_to_capture),
    )
    assert saved_data["hidden_state"].shape == (len(tok_ids), TINY_HIDDEN_SIZE)
    assert saved_data["input_ids"].tolist() == tok_ids


@pytest.mark.parametrize("layers_to_capture", [{-1}, None])
def test_save_state(tmp_path: Path, layers_to_capture: set[int] | None):
    saved_data, tok_ids = _run_save_state(tmp_path, layers_to_capture)

    if layers_to_capture is None:
        assert saved_data["aux_hidden_states"].shape == (
            len(tok_ids),
            TINY_HIDDEN_SIZE * 3,
        )
    else:
        assert "aux_hidden_states" not in saved_data
    assert saved_data["hidden_state"].shape == (len(tok_ids), TINY_HIDDEN_SIZE)
    assert saved_data["input_ids"].tolist() == tok_ids


if __name__ == "__main__":
    unittest.main()
