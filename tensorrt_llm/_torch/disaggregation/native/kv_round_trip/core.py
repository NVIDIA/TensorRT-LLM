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
"""The KV round trip context core and generation core.

Threads and locks:

- Every KVCacheManagerV2 mutation of KV round trip (plan, release, land, abandon, fallback allocation, reserve refill)
  runs on the executor thread, at fixed points of the iteration: ``ctx_plan`` (context end), ``ctx_release``
  (after the request's cache closed), ``pp_apply`` (the lagged decision) and ``ctx_step`` (once per
  iteration). On a tensor-parallel context server ``ctx_step`` agrees its inputs with one allgather, so every
  rank mutates in the same order.
- Transport and listener threads use only the thread-safe calls (``ctx_away_lookup``,
  ``ctx_take_destination``, ``ctx_request_destination``, ``on_message``, ``gen_answer``). They take a record's
  lock and the reserve's leaf mutex, never the KVCacheManagerV2 API lock, and hand everything else to the
  executor as events.
- A record leaves ``PLANNED`` / ``RELEASE_PENDING`` either through the executor (``RELEASING`` under the
  record lock, then ``AWAY``) or through a READY that arrives first (``CANCELLED`` under the lock); a READY
  that finds ``RELEASING`` is answered BUSY and re-presented, so the two sides never both drop their copy.
- A record has at most one destination (``rec.dest``), set under the record lock by whichever of the
  transport's take and the executor's fallback allocation comes first. Once a record is stopping
  (``abort_issued``, a DROP / ABORT from any generation rank) or terminal, no generation rank gets a view or a
  destination of it any more. A destination is reused only after the transport reported it through
  ``ctx_poll`` or reports ``ctx_inflight`` False; until then a dropped record's destination is kept as an
  orphan. One the transport never reports goes back at the reuse bound (``KvRoundTripConfig.reuse_after_s`` after the
  record's last READY lookup): the generation engine issues no copy later than the write window after its
  READY and ends its process when a copy outlives the copy bound, so no store can land after that. A report
  that arrives after the bound is ignored (one owner per destination). A generation rank declared gone
  (``ctx_peer_gone``) only drops records; it never frees a destination early.
- The generation core frees a request's pages only after every context rank of the overlap answered a READY
  or fenced a DROP / ABORT, or (a transport that proves the return quiesced) once the answer deadline passed
  with nothing in flight; it closes the cache at an agreed step (all tensor-parallel ranks in the same
  iteration). A record still open past the reuse bound is counted ``unexpected_quarantine`` (an error): its
  pages stay parked until shutdown.

The code lives in ``ctx_core`` (``KvRoundTripCtxCore``, with its mixins in ``ctx_release``, ``ctx_group``,
``ctx_budget``, ``ctx_land`` and ``ctx_admission``), ``gen_core`` (``KvRoundTripGenCore``, ``ctx_answer``) and
``core_common``; this module re-exports their public names.
"""

from .core_common import EXIT_POLL_S, EXIT_WAIT_MARGIN_S, GPU_LEVEL, _log, _log_error
from .ctx_core import KvRoundTripCtxCore
from .gen_core import KvRoundTripGenCore, ctx_answer

__all__ = [
    "EXIT_POLL_S",
    "EXIT_WAIT_MARGIN_S",
    "GPU_LEVEL",
    "KvRoundTripCtxCore",
    "KvRoundTripGenCore",
    "_log",
    "_log_error",
    "ctx_answer",
]
