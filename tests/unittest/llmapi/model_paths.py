# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from utils.llm_data import llm_models_root


def get_model_path(model_name):
    return str(llm_models_root() / model_name)


default_model_name = "Qwen3/Qwen3-0.6B"


qwen3_tokenizer_model_name = "Qwen3/Qwen3-0.6B"


llama_model_path = get_model_path(default_model_name)
