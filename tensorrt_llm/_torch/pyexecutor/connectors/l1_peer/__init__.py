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
"""Intra-worker shared L1 over NVLink for context DEP workers (TRTLLM_KV_L1_PEER=1; unset = off, nothing changes).

A request placed on attention-DP rank B of a worker loads the prefix another rank A of the same worker holds in its
KV Cache Manager v2 GPU pool, with D2D copies over fabric-mapped (MNNVL) memory, instead of recomputing it or reading
it from the Mooncake store. Each rank's own GPU pool is its L1; the worker's ranks read each other's.

Pieces:
* `fabric`: every rank exports its pool chunks as FABRIC handles when the connector registers its layout and maps
  the other ranks' pools into reserved VA (start-up, collective, all-or-nothing);
* the KV-cache-aware attention-DP router is the index: its per-request prefix-match allgather says which rank holds
  the longest match; with this on it scores ranks by that worker-wide match (any rank can reach it) wherever a route
  would serve the request, so load balance decides, and ties go to the donor (`KVCacheAwareADPRouter.peer_l1_scoring`,
  `peer_l1_reach`);
* `service`: right after routing the donor pins the matched pages in a transient suspended KV cache and grants them
  (page indices per layer group) once its stream retired their writes; the target's Mooncake store connector offers
  the range as an asynchronous prefix load; the service's loader copies from the donor's mapping (whichever load's
  grant arrived first) and releases the pin;
* `channel`: grants, declines and releases are non-blocking point-to-point MPI on a private communicator.

Failure is never fatal and never blocks the lockstep: a decline seen before the reservation falls back to the store
offer at once; a decline, timeout, short grant, missing window page or copy error after it fails the load, and the
request restarts (dropping its allocation) with the store offered again -- the peer is not.

Enabling it on a context server (DEP, Mooncake store connector, KVCacheManagerV2)::

    attention_dp_config:
      enable_kv_cache_aware_routing: true   # required: the per-rank prefix matches are the index
    kv_cache_config:
      enable_block_reuse: true              # required by that router
      use_kv_cache_manager_v2: true
    env: TRTLLM_KV_L1_PEER=1 (same value on every rank)

The KV-cache-aware router costs a radix-tree probe of every new request on every rank and a 2-int/request allgather
per fetch, and turns off TLLM_ADP_LIGHT_BROADCAST (every rank needs every prompt to probe it). Knobs: see `settings`.

Cross-worker reads (phase B, `global_*` modules): with TRTLLM_KV_L1_GLOBAL=1 as well, a rank also loads a prefix that
a rank of ANOTHER context worker holds, named by the disaggregated frontend's hint (context router type
``load_balancing_kv_l1``, which keeps load-balancing placement), over a ZMQ side channel for pins and NVLink for the
copies; donors' pools are mapped lazily on first use. Unset: exactly the intra-worker behaviour above. Knobs: see
`global_settings`.
"""

from .settings import L1_PEER_ENV, PeerSettings, l1_peer_enabled

__all__ = ["L1_PEER_ENV", "PeerSettings", "get_service", "l1_peer_enabled"]


def get_service():
    """This process's live service, or None. Imported lazily so a connector with the feature off loads nothing."""
    from .service import get_service as _get_service

    return _get_service()
