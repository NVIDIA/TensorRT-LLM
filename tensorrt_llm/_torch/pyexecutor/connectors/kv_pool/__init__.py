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
"""KV cache connector of the KV pool: a context request takes the blocks it does not have from the ranks that do.

The engine already knows how to wait for a prefix that arrives from outside: it asks a connector how many tokens
it can supply, reserves the slots, parks the request, and resumes it when the connector reports the bytes are in
place. This connector answers those questions for the pool:

- how many tokens: the leading blocks, after what this rank's own tree matched, that have a home on another rank's
  GPU or in host memory (`KvPoolAdapter.acquire`, one call to the pool's master);
- where the bytes come from: the pool's mover copies them from those ranks straight into the request's slots, on
  the pool's own threads.

Nothing is saved through this connector. A block becomes a pool block when its rank commits it; see
`kv_pool_adapter.py`.

Enable it on a context server with `kv_connector_config: {connector: kv-pool}` together with the pool switches
(`TRTLLM_KV_POOL=1`, `TRTLLM_KV_POOL_MASTER_FILE`, `TRTLLM_KV_POOL_MOVE=1`).
"""

from typing import Dict, List, Tuple

import numpy as np

from tensorrt_llm.bindings.internal.batch_manager import LlmRequest
from tensorrt_llm.llmapi.llm_args import TorchLlmArgs
from tensorrt_llm.logger import logger
from tensorrt_llm.runtime.kv_cache_manager_v2 import BAD_PAGE_INDEX

from ...kv_pool_adapter import local_adapter, setting
from ..kv_cache_connector import KvCacheConnectorScheduler, KvCacheConnectorWorker, SchedulerOutput

__all__ = ["KvPoolConnectorScheduler", "KvPoolConnectorWorker"]


class _Offer:
    """What the pool offered for one request: blocks [first, first + blocks) and the grant behind them."""

    __slots__ = ("first", "blocks", "grant")

    def __init__(self, first: int, blocks: int, grant):
        self.first, self.blocks, self.grant = first, blocks, grant


class KvPoolConnectorScheduler(KvCacheConnectorScheduler):
    """Decides what a context request takes from the pool."""

    supports_attention_dp = True
    supports_speculative_prefill = True
    supports_scheduler_async_load = True

    def __init__(self, llm_args: TorchLlmArgs) -> None:
        super().__init__(llm_args)
        if not (
            getattr(llm_args, "enable_attention_dp", False)
            or getattr(llm_args, "tensor_parallel_size", 1) == 1
        ):
            raise NotImplementedError(
                "The kv-pool connector needs attention DP or a single rank: each rank holds whole blocks."
            )
        self._tokens_per_block = int(llm_args.kv_cache_config.tokens_per_block)
        self._offers: Dict[int, _Offer] = {}
        # early admission parks at most this many requests ahead of the forward batch: one per load thread
        self.scheduler_async_load_capacity = max(
            1, int(setting("TRTLLM_KV_POOL_LOAD_WORKERS", "2"))
        )
        logger.info(
            f"kv-pool connector scheduler ready (tokens_per_block={self._tokens_per_block})"
        )

    # ---- lookup ----

    def get_num_new_matched_tokens(
        self, request: LlmRequest, num_computed_tokens: int
    ) -> Tuple[int, bool]:
        """Offer the leading blocks that live elsewhere in the pool, beyond what this rank already has."""
        self._drop(request.request_id)
        pool = local_adapter()
        if pool is None or num_computed_tokens % self._tokens_per_block:
            return 0, False
        keys = pool.chain(request, pool.manager._reuse_token_source(request))
        pool.announce_chain(request, keys)
        first = num_computed_tokens // self._tokens_per_block
        # one token short of the prompt: the request still has to run a forward pass
        last = min(len(keys), (request.prompt_len - 1) // self._tokens_per_block)
        if first >= last or pool.loads_refused(request.request_id):
            # a request whose load failed computes its prefix itself (`load_failed`)
            return 0, False
        grant = pool.acquire(keys[first:last])
        if grant is None:
            return 0, False
        self._offers[request.request_id] = _Offer(first, grant.n, grant)
        return grant.n * self._tokens_per_block, True

    def cancel_load(self, request: LlmRequest, start: int, end: int) -> None:
        """Trim the beginning or the end of an offer that has not been loaded yet."""
        offer = self._offers.get(request.request_id)
        if offer is None or offer.blocks == 0 or end <= start:
            return
        first, last = offer.first, offer.first + offer.blocks
        cut_first = max(first, start // self._tokens_per_block)
        cut_last = min(last, (end + self._tokens_per_block - 1) // self._tokens_per_block)
        if cut_first >= cut_last:
            return
        if cut_first == first:
            # the grant lists blocks from its own first block: drop the leading ones
            skip = cut_last - first
            g = offer.grant
            g.src, g.kind, g.slot, g.n = g.src[skip:], g.kind[skip:], g.slot[skip:], g.n - skip
            if g.sums is not None:
                g.sums = g.sums[skip:]
            offer.first, offer.blocks = cut_last, last - cut_last
        elif cut_last == last:
            offer.blocks = cut_first - first
        else:
            raise ValueError("a kv-pool load can only be trimmed at its beginning or its end")
        if offer.blocks <= 0:
            self._drop(request.request_id)

    def update_state_after_alloc(self, request: LlmRequest, block_ids: List[int]):
        self.update_state_after_alloc_by_layer_group(request, [list(block_ids)])

    def update_state_after_alloc_by_layer_group(
        self, request: LlmRequest, block_ids_by_layer_group: List[List[int]]
    ) -> None:
        """The request's slots exist: hand the offer to the pool's load threads."""
        offer = self._offers.pop(request.request_id, None)
        pool = local_adapter()
        if offer is None or pool is None:
            return
        indices = block_ids_by_layer_group[0] if block_ids_by_layer_group else []
        honoured = int(request.py_num_connector_matched_tokens)
        n, remainder = divmod(honoured, self._tokens_per_block)
        slots = np.asarray(indices[offer.first : offer.first + n], np.int64)
        if (
            remainder
            or n < 0
            or n > offer.blocks
            or slots.size != n
            or (slots == BAD_PAGE_INDEX).any()
        ):
            pool.fail_load(request.request_id, offer.grant)
            return
        ready = pool.manager.kv_pool_load_ready(request.py_request_id)
        pool.start_load(request.request_id, offer.grant, slots, ready=ready)

    def start_scheduler_async_loads(self, allocation_fence) -> None:
        """The post-allocation hook already queues the transfer for both scheduler paths.

        The manager records ownership in commit_new_matched_tokens before that hook.
        Our load thread waits on the allocation's CUDA event before writing any page.
        """

    def request_reset(self, request: LlmRequest) -> None:
        self._drop(request.request_id)

    def load_failed(self, request: LlmRequest) -> None:
        """The request's blocks did not arrive and the engine recomputes them: offer it no load until it ends."""
        self._drop(request.request_id)
        pool = local_adapter()
        if pool is not None:
            pool.refuse_loads(request.request_id)

    # ---- nothing is saved through the connector ----

    def build_connector_meta(self, scheduler_output: SchedulerOutput):
        return None

    def request_finished(self, request: LlmRequest, cache_block_ids: List[int]) -> bool:
        # A refusal (`load_failed`) outlives this: the runtime also calls it when it releases a request for
        # recompute, which is exactly when the refusal has to hold.
        self._drop(request.request_id)
        return False

    def request_finished_by_layer_group(
        self, request: LlmRequest, cache_block_ids_by_layer_group: List[List[int]]
    ) -> bool:
        return self.request_finished(request, [])

    def forget_request(self, request_id: int) -> None:
        self._drop(request_id)
        pool = local_adapter()
        if pool is not None:
            pool.forget_refusal(request_id)

    def _drop(self, request_id: int) -> None:
        """Give back an offer that was never loaded."""
        offer = self._offers.pop(request_id, None)
        if offer is not None:
            pool = local_adapter()
            if pool is not None:
                pool.release_grant(offer.grant)


class KvPoolConnectorWorker(KvCacheConnectorWorker):
    """Reports to the engine when a parked request's blocks have arrived. The bytes are moved by the pool."""

    supports_attention_dp = True
    supports_speculative_prefill = True

    def __init__(self, llm_args: TorchLlmArgs) -> None:
        super().__init__(llm_args)

    def register_kv_caches(self, kv_cache_tensor) -> None:
        raise NotImplementedError("The KV pool requires the V2 cache layout")

    def register_kv_cache_layout(self, layout) -> None:
        """Nothing to do: the pool reads the layout from the KV cache manager itself."""

    def start_load_kv(self, stream):
        """Loads are asynchronous only."""

    def wait_for_layer_load(self, layer_idx: int, stream):
        """Whole blocks arrive before the request resumes."""

    def save_kv_layer(self, layer_idx: int, stream):
        """Nothing is saved through the connector."""

    def wait_for_save(self, stream):
        """Nothing is saved through the connector."""

    def get_finished(
        self, finished_gen_req_ids: List[int], started_loading_req_ids: List[int]
    ) -> Tuple[List[int], List[int]]:
        pool = local_adapter()
        if pool is None:
            if started_loading_req_ids:
                raise RuntimeError("KV pool has a pending load without a registered adapter")
            return list(finished_gen_req_ids), []
        return list(finished_gen_req_ids), pool.load_finished(started_loading_req_ids)

    def get_failed_loads(self) -> List[int]:
        """Loads that ended without their blocks (a transfer error, an expired lease, an offer the engine could not
        honour): the engine recomputes those prefixes. The pool's stats line counts them as `recomputed`."""
        pool = local_adapter()
        return sorted(pool.take_failed_loads()) if pool is not None else []
