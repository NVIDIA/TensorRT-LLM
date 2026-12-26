# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ergo DEP8 prefill on two GB300 trays. Mixed steps retain their generation suffix."""

from tensorrt_llm._torch.modeling_v2._native import load_target_ops
from tensorrt_llm._torch.modeling_v2._router_index import NoTarget

try:
    native_ops = load_target_ops(__name__)
except NoTarget:
    # The same ModelCore supports FlashInfer with the stock NVLink transport.
    native_ops = None
