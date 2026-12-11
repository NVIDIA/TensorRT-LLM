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
"""KV round trip: move the prompt KV at the disaggregated hand-off instead of copying it (opt-in,
TRTLLM_KV_ROUND_TRIP=1).

When the context server has handed a request's KV cache to the generation server, it releases its own copy
of the chain's full-attention pages (the windowed SWA and draft pages, shared prefixes and blocks other requests
hold stay). When the generation server finishes decoding, it keeps the prompt pages parked until the context
server has taken the bytes back, and the context server installs them as most-recently-used committed pages.

The package holds the knobs (``config``), records and wire messages (``records``), the transport interface
plus an in-process loopback (``transport``), the thread-safe ledgers (``ledger``), the context / generation
cores driven by the executor (``core``, which re-exports ``ctx_core`` with its ``ctx_*`` mixins and
``gen_core``), their wiring into the executor (``runtime``) and the return path,
on which the generation side copies the prompt pages back into context memory (``transport_return_path``).

Two modules are imported with ``TRTLLM_KV_ROUND_TRIP`` unset: ``config`` (standard library only), which
``py_executor.py`` imports to read ``TRTLLM_KV_ROUND_TRIP`` itself, and ``records``, which a
context rank without KV round trip imports only when a generation rank sends it a KV round trip message, to answer
FENCED. Nothing else here is imported, and nothing here is constructed, unless ``TRTLLM_KV_ROUND_TRIP=1``.
"""
