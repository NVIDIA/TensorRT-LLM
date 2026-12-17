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

"""Shared fixtures for the external engine client."""

from __future__ import annotations

import collections
import threading
from queue import Queue
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tensorrt_llm.llmapi.engine_client.grpc_proxy import GenerationExecutorGrpcProxy


def make_stub_proxy(
    *,
    endpoint: str = "10.23.45.67:50051",
    max_queued_responses: int = 16384,
    check_fingerprint: bool = False,
    health_poll_interval: float = 0.2,
) -> GenerationExecutorGrpcProxy:
    """Create a ready proxy without a channel or event loop."""
    from tensorrt_llm.executor.utils import PostprocWorkerConfig
    from tensorrt_llm.llmapi.engine_client.grpc.capabilities import CapabilityCache
    from tensorrt_llm.llmapi.engine_client.grpc_proxy import GenerationExecutorGrpcProxy

    proxy = object.__new__(GenerationExecutorGrpcProxy)
    proxy.endpoint = endpoint
    proxy._closing = False
    proxy._shutdown_lock = threading.Lock()
    proxy._retry_shutdown_sweep = False
    proxy.doing_shutdown = False
    proxy._engine_dead = False
    proxy._engine_lost_notified = False
    proxy._on_engine_lost = None
    proxy._engine_lost_close_task = None
    proxy._fatal_error = None
    proxy._error_queue = Queue()
    proxy._healthy = True
    proxy._verified_ready = True
    proxy._reconnecting = False
    proxy._control_timeout = 2.0
    proxy._engine_lost_timeout = 5.0
    proxy._health_poll_interval = health_poll_interval
    proxy._max_queued_responses = max_queued_responses
    proxy._llm_args = None
    proxy._tokenizer = None
    proxy._hf_model_dir = ""
    proxy._tokenizer_dir = ""
    proxy._check_fingerprint = check_fingerprint
    proxy._generation_eos_token_ids = ()
    proxy._pending_stats_deque = collections.deque()
    proxy._server_info_cache = None
    proxy._verify_tokenizer_files = True
    proxy._cap_notice_gen = 0
    proxy._session_gen = 1
    proxy._results = {}
    proxy._results_lock = threading.Lock()
    proxy._client_id_lock = threading.Lock()
    proxy._client_to_handle = {}
    proxy._handle_to_client = {}
    proxy._client_session_gen = {}
    proxy._stop_entries_by_client = {}
    proxy._frag_states = {}
    proxy._wire_decode_logged_handles = set()
    proxy._close_task = None
    proxy._ack_tasks = set()
    proxy._health_task = None
    proxy._session = None
    proxy._control = None
    proxy._channel = None
    proxy._loop = None
    proxy._thread = None
    proxy._last_iter_seen_by_rank = {}
    proxy._last_load_stat_key = None
    proxy._capabilities = CapabilityCache()
    proxy._last_client_id = 1
    proxy.postproc_config = PostprocWorkerConfig()
    return proxy
