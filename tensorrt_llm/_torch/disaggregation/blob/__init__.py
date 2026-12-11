# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Mooncake store glue shared by the store KV tier and ``trtllm-serve mooncake_provider``.

- ``keys``: the store key prefix check (``key_stem``).
- ``config``: ``BlobConfig``, the ``blob`` section of a store config.
- ``mooncake_setup``: reads a store config (``load_store_config``), opens the SDK client
  (``open_sdk``), mounts a provider's host memory (``StoreSegment``) and picks a GPU's preferred
  segment.

No module imports torch, ``tensorrt_llm._torch.pyexecutor`` or a store SDK at import time; only
``mooncake_setup.open_sdk`` imports ``mooncake.store``, when called.
"""
