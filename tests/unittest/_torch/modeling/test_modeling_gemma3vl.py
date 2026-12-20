# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
from transformers import Gemma3Config

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.models.modeling_gemma3vl import Gemma3VLM
from tensorrt_llm.llmapi.llm_args import TorchLlmArgs
from tensorrt_llm.llmapi.llm_utils import apply_model_defaults_to_llm_args


@pytest.mark.cpu_only
def test_gemma3_vlm_rejects_non_flashinfer_attn_backend() -> None:
    model_config = ModelConfig(pretrained_config=Gemma3Config(), attn_backend="TRTLLM")
    with pytest.raises(ValueError, match="requires attn_backend='FLASHINFER'"):
        Gemma3VLM(model_config)


@pytest.mark.cpu_only
def test_gemma3_vlm_defaults_match_the_decoder_backend() -> None:
    args = TorchLlmArgs(model="/tmp/dummy_model")
    apply_model_defaults_to_llm_args(args, Gemma3VLM.get_model_defaults(args))
    model_config = ModelConfig(pretrained_config=Gemma3Config(), attn_backend=args.attn_backend)
    text_config = Gemma3VLM.get_sub_model_config(model_config, "text_config")
    assert text_config.attn_backend == args.attn_backend
