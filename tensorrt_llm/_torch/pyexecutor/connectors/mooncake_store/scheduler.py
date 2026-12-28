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
"""Scheduler adapter side of the Mooncake store KV cache connector.

Runs on rank 0 under tensor parallelism and on every owner under attention data
parallelism, deciding what to load and what to save for its own requests while
the workers do the moving. Each adapter asks the worker in its own process to
look prefixes up. That needs two pieces of per-request bookkeeping:

* a hash chain, since `KVCacheManagerV2` reports `RequestData.block_hashes`
  empty and a block has no content identity otherwise;
* the page slot index per block ordinal, accumulated across iterations. The
  manager reports only newly allocated indices each step, but a block is
  allocated before it is full and is savable only once it is full.

Prompt hashes and pages both exist before the KV they name is computed, so a
block is published only by the pass that computes its last token, and it
counts as stored only once the worker's `wait_for_save` queued that pass.

Next to a one-model draft on a disaggregated context server, a block's hash
also covers the prompt tokens the draft reads past the block, so a block whose
lookahead runs past the prompt is neither offered nor saved.

With `async_load`, every hit is offered asynchronously: the runtime parks the
request outside the batch, and the transfer is computed from the request's full
page lists when its allocation is reported, then handed to the workers in the
same iteration's metadata, which they bind after the KV cache manager's
allocation fence.
"""

import time
from collections import OrderedDict
from typing import Dict, List, Optional, Set, Tuple

from tensorrt_llm.bindings.internal.batch_manager import LlmRequest
from tensorrt_llm.llmapi.llm_args import TorchLlmArgs
from tensorrt_llm.logger import logger
from tensorrt_llm.runtime.kv_cache_manager_v2 import BAD_PAGE_INDEX

from ...llm_request import LlmRequest as PythonLlmRequest
from ..kv_cache_connector import KvCacheConnectorScheduler, RequestData, SchedulerOutput
from .config import MooncakeStoreConnectorConfig
from .keys import BlockHashChain, ReuseScope
from .metadata import MooncakeStoreMetadata, PageTransfer, RequestTransfers
from .validation import validate_attention_dp_config, validate_llm_args
from .worker import MooncakeStoreConnectorWorker, resolve_local_worker

__all__ = ["MooncakeStoreConnectorScheduler"]

#: Hash chains `probe_num_matched_tokens` keeps for requests not looked up yet,
#: oldest dropped first; a dropped chain is only rebuilt.
PROBE_CHAIN_CACHE_SIZE = 512
#: Oldest probe answer, in seconds, that a lookup reuses in place of its own
#: store query (see `_reusable_probe`). It stays below the lease a deployment
#: gives the probed keys, so they are still leased when the load starts.
PROBE_REUSE_MAX_AGE_S = 15.0


def _multimodal_item_digests(request: LlmRequest) -> Optional[Tuple[bytes, ...]]:
    """Content digest per multimodal item of *request*, in prompt order.

    Returns:
        An empty tuple for a text-only request, one digest per item for a
        multimodal one, and None when the request carries media the digests do
        not describe. The placeholder tokens of such a request say nothing
        about its content, so no key names its pages without naming someone
        else's; the caller leaves it alone.
    """
    # The same three fields `KVCacheManagerV2` reads to decide whether a
    # request is multimodal, so local reuse and the store agree.
    hashes = request.multimodal_hashes
    if hashes:
        # 8 int32 chunks per item, most significant byte first, matching
        # `_hash_to_digest` in kv_cache_manager_v2 and C++ `getNthByte`.
        return tuple(
            b"".join(int(chunk).to_bytes(4, "big", signed=True) for chunk in item_hash)
            for item_hash in hashes
        )
    if request.multimodal_positions or request.multimodal_lengths:
        return None
    return ()


def _reuse_scope(request: LlmRequest) -> Optional[ReuseScope]:
    """The scope *request*'s block hashes belong in, or None to leave it alone.

    None for a request whose pages no key can name without naming someone
    else's. The caller gives such a request neither a lookup nor a save.
    """
    if request.lora_task_id is not None:
        logger.warning_once(
            "mooncake-store is bypassing requests that carry a LoRA adapter: an "
            "adapter id is assigned by whoever submitted the request, so the "
            "same id names different weights on two servers sharing a pool and "
            "a page keyed by it would be served against the wrong weights.",
            key="mooncake-store-lora",
        )
        return None
    digests = _multimodal_item_digests(request)
    if digests is None:
        logger.warning_once(
            "mooncake-store is bypassing requests whose multimodal content "
            "carries no hashes: their prompt tokens do not identify the media "
            "behind them, so a stored page could be served to a different "
            "request.",
            key="mooncake-store-unhashed-multimodal",
        )
        return None
    return ReuseScope(cache_salt=request.cache_salt, multimodal_digests=digests)


class _RequestState:
    """Per-request bookkeeping that has to outlive a single iteration."""

    __slots__ = (
        "chain",
        "tokens",
        "pages",
        "saved_upto",
        "load_first_block",
        "load_blocks",
        "load_async",
        "async_loaded_upto",
        "local_matched_blocks",
        "prompt_len",
        "unsafe_blocks",
        "emitted_saves",
        "unmappable",
        "prompt_tokens",
        "publishes",
    )

    def __init__(self, chain: BlockHashChain, unmappable: bool = False, prompt_tokens: int = 0):
        self.chain = chain
        #: Whether the prompt carries media or prompt embeddings, whose radix keys the chain cannot rebuild.
        self.unmappable = unmappable
        #: Prompt length when the request was first looked up.
        self.prompt_tokens = prompt_tokens
        #: The request's tokens, accumulated from the per-step deltas.
        self.tokens: List[int] = []
        #: Page slot index per block ordinal, per layer group.
        self.pages: Dict[int, List[int]] = {}
        #: First block ordinal not yet handed to the store. Blocks a pass bound
        #: for saving count only once the worker queued them; see
        #: `MooncakeStoreConnectorScheduler._confirm_submitted_saves`.
        self.saved_upto = 0
        #: The offer made by `get_num_new_matched_tokens`, in block ordinals.
        self.load_first_block = 0
        self.load_blocks = 0
        #: Whether that offer is asynchronous, which decides how
        #: `update_state_after_alloc_by_layer_group` settles it.
        self.load_async = False
        #: End of the offer handed to the load workers, in block ordinals.
        #: Those blocks are the store's already, so they are never written
        #: back.
        self.async_loaded_upto = 0
        #: Whole blocks the local KV cache matched at the last lookup. This run
        #: did not compute them, so they are never written back, even when the
        #: pool offers nothing.
        self.local_matched_blocks = 0
        #: Prompt length at the first lookup, which tells a non-final context
        #: chunk from the last one.
        self.prompt_len = 0
        #: Block ordinals whose draft KV did not come from this prompt, which
        #: are never published; see `MooncakeStoreConnectorScheduler._saves_for`.
        self.unsafe_blocks: Set[int] = set()
        #: Whether this request's pages may be saved; see
        #: `MooncakeStoreConnectorScheduler._may_publish`.
        self.publishes = True
        self.emitted_saves = False


class MooncakeStoreConnectorScheduler(KvCacheConnectorScheduler):
    """Chooses which pages the Mooncake pool serves and which it receives."""

    #: Request state is owner-local and lookups go to the worker in this
    #: process, whose attention-DP keys every owner shares.
    supports_attention_dp = True
    #: Block keys cover a one-model draft's prompt lookahead, offers stop at the
    #: last block whose lookahead the prompt holds, and saves publish only the
    #: blocks a pass computed.
    supports_speculative_prefill = True
    #: A query only resets and refills this request's offer state
    #: (`get_num_new_matched_tokens`), the pool lookup (`count_prefix_hit`) is
    #: read-only on the pool, and transfers are built only once the allocation
    #: is reported (`update_state_after_alloc_by_layer_group`) or the batch is
    #: final (`build_connector_meta`), so an admission-time answer has no other
    #: effect on the connector and a repeated query replaces it. The lookup
    #: still feeds the optional prefix-hole stats (`stats_interval`), which
    #: count a re-asked request again. `request_reset` drops the state of a
    #: request whose allocation the KV cache manager freed (`free_resources`,
    #: for example from `KVCacheV2Scheduler.release_context_admission`).
    supports_admission_query = True

    def __init__(self, llm_args: TorchLlmArgs):
        super().__init__(llm_args)

        validate_llm_args(llm_args)
        self._config = MooncakeStoreConnectorConfig.resolve(llm_args)
        validate_attention_dp_config(llm_args, self._config)
        self._tokens_per_block = int(llm_args.kv_cache_config.tokens_per_block)
        # Imported here, as `KVCacheManagerV2` does: the speculative package
        # pulls in every drafter, and processes that import this package without
        # serving, such as `trtllm-serve mooncake_master`, need none of them.
        from tensorrt_llm._torch.speculative import draft_prompt_lookahead

        spec_config = getattr(llm_args, "speculative_config", None)
        if self._config.capacity_only:
            # Keys nothing, so the draft length does not matter, and AUTO is
            # still unresolved in the `llm_args` this scheduler is built from.
            spec_config = None
        if spec_config is not None and spec_config.max_draft_len is None:
            # Vanilla MTP's lookahead is its draft length, so an unresolved one
            # would key draft KV as if the draft read nothing past a block.
            raise RuntimeError(
                "mooncake-store must be built after the speculative config is "
                "resolved from the checkpoint: max_draft_len is still unset, so "
                "the prompt lookahead its block keys cover is unknown."
            )
        # Prompt tokens past a block that the draft's KV in the block depends
        # on: 0 without a draft. The worker refuses every drafter except
        # one-model MTP and EAGLE3 unless this server transfers nothing, so the
        # `None` of an unestablished span never keys a page.
        self._prompt_lookahead = draft_prompt_lookahead(spec_config) or 0
        # Vanilla MTP gets no prompt lookahead at a non-final context chunk's
        # tail, so its draft KV there follows a sampled token, not the prompt
        # the block key names (`draft_prompt_lookahead`).
        self._chunk_tail_breaks_draft_kv = bool(
            self._prompt_lookahead and spec_config.spec_dec_mode.is_mtp_vanilla()
        )
        self._attention_dp = bool(getattr(llm_args, "enable_attention_dp", False))
        self._requests: Dict[int, _RequestState] = {}
        # Chains built by `probe_num_matched_tokens` before the request's lookup.
        self._probe_chains: "OrderedDict[int, BlockHashChain]" = OrderedDict()
        # Request id -> (first block, candidate count, hit blocks, monotonic
        # time) of its latest probe, which its next lookup may reuse.
        self._probe_results: "OrderedDict[int, Tuple[int, int, int, float]]" = OrderedDict()
        self._worker: Optional[MooncakeStoreConnectorWorker] = None
        # Saves bound in the last metadata, by request: the block ordinal they
        # end at. A pass with no saves that still moves the mark or excludes a
        # tail is bound as a confirmation instead. Settled by
        # `_confirm_submitted_saves` at the next build.
        self._unconfirmed_saves: Dict[int, int] = {}
        # Chunk-tail blocks those saves left out; see `_saves_for`. Committed
        # with them, so a pass that never ran excludes nothing.
        self._unconfirmed_unsafe: Dict[int, Set[int]] = {}
        # Asynchronous offers park the request. Their transfers travel in the
        # next metadata, which every worker binds after the KV cache manager has
        # published the allocation fence for the batch. Under tensor parallelism
        # this adapter exists on rank 0 only and every rank loads its own shard;
        # under attention DP each owner loads its own pages.
        self._async_load = self._config.async_load and self._config.role.loads
        self._pending_async_loads: List[RequestTransfers] = []
        self._warn_if_no_chunk_can_park(llm_args)

        logger.warning(
            f"mooncake-store scheduler adapter ready (role={self._config.role.value}, "
            f"tokens_per_block={self._tokens_per_block}, "
            f"prompt_lookahead={self._prompt_lookahead}, async_load={self._async_load})"
        )

    @property
    def loads_async(self) -> bool:
        """Whether hits load asynchronously: `async_load` is on and this role loads."""
        return self._async_load

    def _warn_if_no_chunk_can_park(self, llm_args: TorchLlmArgs) -> None:
        """Warn that `max_uncharged_parks` does nothing while every offer is synchronous.

        Only a chunk whose prefix loads asynchronously parks. The executor
        already warns that admission queries are off under attention DP and
        for a capacity-only role, so those stay quiet here.

        Args:
            llm_args: The server's arguments, read for `admission_query`.
        """
        admission = llm_args.kv_connector_config.admission_query
        if (
            admission is None
            or admission.max_uncharged_parks == 0
            or self._async_load
            or self._attention_dp
            or self._config.capacity_only
        ):
            return
        logger.warning(
            f"kv_connector_config.admission_query.max_uncharged_parks="
            f"{admission.max_uncharged_parks} has no effect. Only a chunk whose "
            "prefix loads asynchronously parks, and mooncake-store loads "
            "asynchronously only with mooncake_store.async_load=True on a role "
            "that loads."
        )

    def wait_for_initialization(self):
        """Bind to the process-local worker, which owns the store handle."""
        self._worker = resolve_local_worker()

    # ---- lookup ----

    def get_num_new_matched_tokens(
        self, request: LlmRequest, num_computed_tokens: int
    ) -> Tuple[int, bool]:
        """Offer the longest stored prefix beyond what the device already has.

        Only whole blocks are offered, starting at the local match and stopping
        short of the prompt's last token. Under a one-model draft a block whose
        prompt lookahead runs past the prompt has no hash, so it is neither
        offered nor, later, saved.

        Args:
            request: The request being scheduled.
            num_computed_tokens: Tokens already matched in the local KV cache.

        Returns:
            Tokens the store can supply, and whether they arrive asynchronously
            (every hit when `async_load` is on). A miss is never asynchronous.
        """
        if self._config.capacity_only:
            # Neither a lookup nor a save will read the hash chain this would
            # otherwise build, which costs a SHA-256 over the whole prompt of
            # every request.
            return 0, False

        scope = _reuse_scope(request)
        if scope is None:
            # Leaving it without a `_RequestState` suppresses its saves too,
            # since `build_connector_meta` skips requests it has no state for.
            return 0, False

        tokens = request.get_tokens(0)
        state = self._state_for(request, tokens, scope)
        # Every query replaces the outstanding offer, which is what makes a
        # repeated admission-time query harmless.
        state.load_first_block = 0
        state.load_blocks = 0
        state.load_async = False
        state.async_loaded_upto = 0
        # Recorded before any early return: a miss must not publish the local
        # prefix either.
        state.local_matched_blocks = num_computed_tokens // self._tokens_per_block

        if not self._config.role.loads:
            return 0, False
        if getattr(request, "py_connector_load_failed", False) is True:
            # Store metadata can outlive an unreachable replica. Recompute
            # this request after a failed read, while retaining the state above
            # so its newly computed pages can still be saved.
            return 0, False

        candidates = self._candidate_hashes(state.chain, len(tokens), num_computed_tokens)
        first_block = num_computed_tokens // self._tokens_per_block
        reused = self._reusable_probe(request.request_id, first_block, len(candidates))
        if not candidates:
            return 0, False

        if reused is None:
            hit_blocks = self._require_worker().count_prefix_hit(candidates)
        elif reused < len(candidates):
            # Only the blocks past the probe's hit are asked again.
            hit_blocks = reused + self._require_worker().count_prefix_hit(candidates[reused:])
        else:
            hit_blocks = reused
        if hit_blocks == 0:
            return 0, False

        state.load_first_block = num_computed_tokens // self._tokens_per_block
        state.load_blocks = hit_blocks
        state.load_async = self._async_load
        logger.debug(
            f"mooncake-store matched {hit_blocks} blocks "
            f"({hit_blocks * self._tokens_per_block} tokens) "
            f"for request {request.request_id}"
            f"{' asynchronously' if state.load_async else ''}"
        )
        return hit_blocks * self._tokens_per_block, state.load_async

    def update_state_after_alloc(self, request: LlmRequest, block_ids: List[int]):
        """Settle an offer against a flat page list, as one layer group.

        The runtime uses the flat form only when it has no per-group view, so
        `block_ids` is the single layer group's list, by block ordinal. The
        work happens in `update_state_after_alloc_by_layer_group`; the base
        class would otherwise fold that form back into this one.

        Args:
            request: The request that was allocated resources.
            block_ids: Its page slot indices, by block ordinal.
        """
        self.update_state_after_alloc_by_layer_group(request, [list(block_ids)])

    def update_state_after_alloc_by_layer_group(
        self, request: LlmRequest, block_ids_by_layer_group: List[List[int]]
    ) -> None:
        """Trim the outstanding offer to what the runtime honoured, and queue an asynchronous one.

        The runtime calls this once per allocation, after it committed the
        honoured count. A synchronous offer is only trimmed: its pages are read
        from the scheduler output in `build_connector_meta`, the same
        iteration. An asynchronous offer parks the request, which
        `build_scheduler_output` then skips until its load lands, so its
        transfer is computed here from the lists, which hold every page of the
        request by block ordinal. It is handed to the workers in the next
        `build_connector_meta`, in the same iteration, and an offer honoured
        with no tokens still queues an empty transfer, because the runtime
        parks the request regardless and only the worker releases it.

        Args:
            request: The request that was allocated resources. Its
                `py_num_connector_matched_tokens` is the honoured part of the
                offer, which may be shorter than the offer when this
                iteration's pages cannot hold all of it.
            block_ids_by_layer_group: Page slot indices per layer group,
                indexed by layer group id, every page of the request by block
                ordinal.

        Raises:
            RuntimeError: When the honoured count is not a whole-block part of
                the offer, or an honoured block of an asynchronous offer has no
                valid destination page in some layer group. The runtime counts
                honoured tokens as computed, so an incomplete load must never
                be reported as finished.
        """
        state = self._requests.get(request.request_id)
        if state is None or state.load_blocks == 0:
            # A bypassed request, a miss, or a role that does not read.
            return
        self._settle_offer(request)
        if not state.load_async:
            return

        # A request the chain cannot write back keeps its pool copies, as in
        # the synchronous path.
        transfers = RequestTransfers(request.request_id, keep_pool_copy=state.unmappable)
        limit = min(
            len(state.chain.hashes),
            min((len(indices) for indices in block_ids_by_layer_group), default=0),
        )
        load_end = state.load_first_block + state.load_blocks
        for block in range(state.load_first_block, load_end):
            if block >= limit:
                raise RuntimeError(
                    f"mooncake-store: honoured prefix block {block} of request "
                    f"{request.request_id} has missing destination pages ({limit} "
                    "addressable); cannot report an incomplete asynchronous load "
                    "as finished"
                )
            block_hash = state.chain.hashes[block]
            for layer_group_id, indices in enumerate(block_ids_by_layer_group):
                page_index = int(indices[block])
                if page_index == BAD_PAGE_INDEX:
                    raise RuntimeError(
                        f"mooncake-store: honoured prefix block {block} of request "
                        f"{request.request_id} has an invalid destination page in "
                        f"layer group {layer_group_id}; cannot report an incomplete "
                        "asynchronous load as finished"
                    )
                transfers.pages.append(PageTransfer(block_hash, layer_group_id, page_index))
        # Consumed here rather than in `build_connector_meta`: the request is not
        # in the scheduler output while it is parked, and must not be loaded a
        # second time when it comes back.
        state.async_loaded_upto = load_end
        state.load_blocks = 0
        self._pending_async_loads.append(transfers)

    # ---- work lists ----

    def build_connector_meta(self, scheduler_output: SchedulerOutput) -> MooncakeStoreMetadata:
        """Turn this iteration's scheduled requests into load and save lists.

        The asynchronous loads queued since the last build travel too, once.
        """
        self._confirm_submitted_saves()
        metadata = MooncakeStoreMetadata()
        metadata.async_loads, self._pending_async_loads = self._pending_async_loads, []
        for request_data in (*scheduler_output.new_requests, *scheduler_output.cached_requests):
            state = self._requests.get(request_data.request_id)
            if state is None:
                # Only requests that went through get_num_new_matched_tokens
                # have a hash chain.
                continue

            state.tokens.extend(request_data.new_tokens)
            state.chain.extend(state.tokens)
            self._record_pages(state, request_data)

            loads = self._loads_for(state, request_data)
            if loads.pages:
                metadata.loads.append(loads)
            # The honoured restore, which this iteration's `computed_position`
            # leaves out; see `_saves_for`.
            num_loaded_tokens = state.load_blocks * self._tokens_per_block

            # Whatever the store just supplied, and whatever the local cache
            # matched, is not ours to write back: the store already has the
            # former, and the latter was never allocated during this run. An
            # asynchronous offer was consumed when its load was queued, and the
            # parked request comes back with all of its pages, so its end is
            # remembered separately.
            state.saved_upto = max(
                state.saved_upto,
                state.local_matched_blocks,
                state.load_first_block + state.load_blocks,
                state.async_loaded_upto,
            )
            # An offer is consumed once. The load is issued in exactly the
            # iteration the runtime allocated pages to hold it.
            state.load_blocks = 0

            chain = self._require_worker()._chain
            if chain is not None:
                # Chain mode: nothing is written on compute. Remember each computed
                # prompt block's radix key, so the host tier's eviction can name it in
                # the pool. Decode pages are not committed to the host tier.
                computed_end = self._addressable_blocks(state)
                mapped_end = min(computed_end, state.prompt_tokens // self._tokens_per_block)
                if state.unmappable:
                    logger.warning_once(
                        "mooncake-store chain mode does not put the pages of requests with media or "
                        "prompt embeddings to the pool: their radix keys cover inputs the chain "
                        "cannot rebuild.",
                        key="mooncake-store-chain-multimodal",
                    )
                else:
                    metadata.chain_map.extend(
                        chain.map_blocks(
                            request_data.request_id, state.tokens, state.chain.hashes, mapped_end
                        )
                    )
                state.saved_upto = max(state.saved_upto, computed_end)
            elif self._config.role.saves and state.publishes:
                saves, saves_end, tail = self._saves_for(state, request_data, num_loaded_tokens)
                if saves.pages:
                    state.emitted_saves = True
                    metadata.saves.append(saves)
                elif tail or saves_end > state.saved_upto:
                    # Nothing publishable, but the mark or the exclusion still
                    # depends on this pass running: a skipped pass retried with
                    # a longer chunk computes this tail from the prompt.
                    metadata.confirms.append(request_data.request_id)
                else:
                    continue
                self._unconfirmed_saves[request_data.request_id] = saves_end
                self._unconfirmed_unsafe[request_data.request_id] = tail
        return metadata

    def probe_num_matched_tokens(self, request: LlmRequest, num_computed_tokens: int) -> int:
        """The offer `get_num_new_matched_tokens` would make now, without recording it.

        Starts no transfer and leaves the request's offer and the hole
        statistics alone, so a scheduler can rank queued requests by what the
        store holds. The hash chain is kept for the request's own lookup.
        """
        if (
            self._config.capacity_only
            or not self._config.role.loads
            or getattr(request, "py_connector_load_failed", False) is True
        ):
            return 0
        scope = _reuse_scope(request)
        if scope is None:
            return 0
        tokens = request.get_tokens(0)
        state = self._requests.get(request.request_id)
        if state is not None:
            chain = state.chain
        else:
            chain = self._probe_chains.pop(request.request_id, None)
            if chain is None:
                chain = BlockHashChain(
                    self._tokens_per_block, scope=scope, prompt_lookahead=self._prompt_lookahead
                )
            self._probe_chains[request.request_id] = chain
            if len(self._probe_chains) > PROBE_CHAIN_CACHE_SIZE:
                self._probe_chains.popitem(last=False)
        chain.extend(tokens)
        candidates = self._candidate_hashes(chain, len(tokens), num_computed_tokens)
        if not candidates:
            return 0
        hit_blocks = self._require_worker().count_prefix_hit(candidates, record_stats=False)
        self._probe_results.pop(request.request_id, None)
        self._probe_results[request.request_id] = (
            num_computed_tokens // self._tokens_per_block,
            len(candidates),
            hit_blocks,
            time.monotonic(),
        )
        if len(self._probe_results) > PROBE_CHAIN_CACHE_SIZE:
            self._probe_results.popitem(last=False)
        return hit_blocks * self._tokens_per_block

    def _reusable_probe(
        self, request_id: int, first_block: int, num_candidates: int
    ) -> Optional[int]:
        """The leading blocks this request's latest probe found, when a lookup may reuse them.

        The probe must be at most `PROBE_REUSE_MAX_AGE_S` old and must have
        covered the same candidate window. A block evicted since then fails the
        load as a clean miss, and the request recomputes. A rank that cannot
        recover a failed load on its own (tensor-parallel peers share each
        page) never reuses a probe, since the probe's keys may have outlived
        their read lease. The answer is consumed either way, so a later
        attempt probes again.

        Returns:
            The probe's hit blocks, or None when the lookup must query the store.
        """
        entry = self._probe_results.pop(request_id, None)
        if entry is None or getattr(self._worker, "_recover_failed_loads", False) is not True:
            return None
        probe_first, probe_candidates, probe_hit, probed_at = entry
        if (
            probe_first != first_block
            or probe_candidates != num_candidates
            or time.monotonic() - probed_at > PROBE_REUSE_MAX_AGE_S
        ):
            return None
        return probe_hit

    def _candidate_hashes(
        self, chain: BlockHashChain, num_tokens: int, num_computed_tokens: int
    ) -> List[bytes]:
        """Hashes of the blocks a lookup may offer: whole blocks from the local
        match up to the block holding the prompt's last token, which the runtime
        must still compute.

        A partial local match means the boundary block is half computed on
        device, and a stored page would overwrite tokens the runtime already
        counted, so nothing is offered then.
        """
        if num_computed_tokens % self._tokens_per_block:
            return []
        first_block = num_computed_tokens // self._tokens_per_block
        last_block = (num_tokens - 1) // self._tokens_per_block
        return chain.hashes[first_block:last_block]

    def request_finished(self, request: LlmRequest, cache_block_ids: List[int]) -> bool:
        """Report whether pages must stay pinned for in-flight saves.

        The answer is "any save was emitted" rather than "a save is in
        flight". Under tensor parallelism only rank 0's adapter answers while
        write completion is known per rank; under attention DP the adapter and
        its worker share the owner. Either way a request whose writes already
        retired, or whose emitted saves were never queued because their pass
        did not run, is reported done by the next `get_finished`, costing one
        iteration.

        Returns:
            True when this request handed any page to the background save
            thread, so freeing its pages now could let a later request
            overwrite bytes mid-transfer.
        """
        self._probe_chains.pop(request.request_id, None)
        self._probe_results.pop(request.request_id, None)
        state = self._requests.pop(request.request_id, None)
        chain = self._worker._chain if self._worker is not None else None
        if chain is not None:
            chain.forget(request.request_id)
        return bool(state is not None and state.emitted_saves)

    def request_reset(self, request: LlmRequest) -> None:
        """Forget a request whose pages were released for it to run again.

        `pages` and `saved_upto` describe the allocation that was just freed,
        and the lookup preceding the next attempt rebuilds the rest. Saves still
        awaiting confirmation belong to that allocation too, so a report about
        them cannot advance the next attempt's save mark. So does an
        asynchronous load not yet handed to the workers; the runtime refuses a
        reset while a load owns the allocation, so this is defensive.
        """
        self._probe_chains.pop(request.request_id, None)
        self._probe_results.pop(request.request_id, None)
        self._requests.pop(request.request_id, None)
        chain = self._worker._chain if self._worker is not None else None
        if chain is not None:
            # The next attempt re-maps from block 0 (idempotent pairs); drop this attempt's key iterator.
            chain.forget(request.request_id)
        self._unconfirmed_saves.pop(request.request_id, None)
        self._unconfirmed_unsafe.pop(request.request_id, None)
        self._pending_async_loads = [
            transfers
            for transfers in self._pending_async_loads
            if transfers.request_id != request.request_id
        ]

    # ---- internals ----

    def _settle_offer(self, request: PythonLlmRequest) -> None:
        """Trim the request's outstanding offer to the whole blocks the runtime honoured.

        Both the load and the computed-block bound of this pass's saves then
        use the honoured count rather than the offer. The runtime sets
        `py_num_connector_matched_tokens` when it commits the honoured part of
        the answer, before it reports the allocation, and it only ever honours
        a whole-block prefix of what was offered.

        Raises:
            RuntimeError: When the honoured count is not a whole-block part of
                the offer. Loading it anyway would leave the runtime treating
                tokens as computed that no page transfer fills.
        """
        state = self._requests.get(request.request_id)
        if state is None or state.load_blocks == 0:
            return
        honoured = int(request.py_num_connector_matched_tokens)
        blocks, remainder = divmod(honoured, self._tokens_per_block)
        if remainder or not 0 <= blocks <= state.load_blocks:
            raise RuntimeError(
                f"mooncake-store: the runtime honoured {honoured} tokens of request "
                f"{request.request_id}, which is not a whole-block part of the "
                f"{state.load_blocks}-block offer"
            )
        state.load_blocks = blocks

    def _confirm_submitted_saves(self) -> None:
        """Count the last bound saves as stored once the worker queued them.

        A confirmation, bound for a pass with nothing to save, is reported the
        same way and settles the same mark and chunk-tail exclusion.

        Bound metadata may never reach `wait_for_save`: the iteration can fail
        between `handle_metadata` and the forward pass, and under attention
        data parallelism or with asynchronous loads, a fleet vote, a
        same-iteration rebuild or a batch the connector emptied can supersede
        it. Such blocks were not computed by a pass that ran, so they are
        emitted again when the request is next scheduled instead of being lost.
        When the executor cannot queue a batch nothing is bound in the first
        place, because only `prepare_resources` publishes a scheduler output.

        The worker's report is taken on every build, even with nothing
        unconfirmed, so a report about a request reset since cannot confirm
        that request's next pass if that pass never runs.
        """
        if not self._config.role.saves:
            return
        submitted = self._require_worker().take_submitted_saves()
        for request_id, saves_end in self._unconfirmed_saves.items():
            state = self._requests.get(request_id)
            if state is not None and request_id in submitted:
                state.saved_upto = max(state.saved_upto, saves_end)
                state.unsafe_blocks.update(self._unconfirmed_unsafe.get(request_id, ()))
        self._unconfirmed_saves.clear()
        self._unconfirmed_unsafe.clear()

    def _require_worker(self) -> MooncakeStoreConnectorWorker:
        if self._worker is None:
            self._worker = resolve_local_worker()
        return self._worker

    def _state_for(
        self, request: LlmRequest, tokens: List[int], scope: ReuseScope
    ) -> _RequestState:
        state = self._requests.get(request.request_id)
        if state is None:
            # A chain a probe already built for this request is reused.
            chain = self._probe_chains.pop(request.request_id, None)
            if chain is None:
                chain = BlockHashChain(
                    self._tokens_per_block, scope=scope, prompt_lookahead=self._prompt_lookahead
                )
            state = _RequestState(
                chain,
                unmappable=bool(scope.multimodal_digests)
                or getattr(request, "py_prompt_embeds", None) is not None,
                prompt_tokens=len(tokens),
            )
            state.prompt_len = len(tokens)
            state.publishes = self._may_publish(request)
            self._requests[request.request_id] = state
        # The lookup runs before the request is scheduled, so the chain has to
        # be ready before any scheduler output exists.
        state.chain.extend(tokens)
        return state

    def _may_publish(self, request: LlmRequest) -> bool:
        """Whether a request's pages can be saved without outliving a rollback.

        Under attention DP a generation pass the attention-DP gate skips can
        release pages without resetting this adapter's page indices, so a later
        save could publish another request's bytes under this request's keys.
        `validate_attention_dp_config` admits a saving role under attention DP
        only on a disaggregated server, but conditional disaggregation can
        still send that server a full request, so only context-only requests,
        which hand off their KV instead of decoding here, are saved.
        """
        if not self._attention_dp:
            return True
        return getattr(request, "is_context_only_request", False) is True

    def _record_pages(self, state: _RequestState, request_data: RequestData) -> None:
        """Append this step's newly allocated page indices, by block ordinal."""
        by_group = request_data.new_block_ids_by_layer_group
        if not by_group:
            # The flat `new_block_ids` the manager also fills does not say
            # which layer group its indices belong to, so it is unusable here.
            return
        for layer_group_id, indices in enumerate(by_group):
            state.pages.setdefault(layer_group_id, []).extend(int(index) for index in indices)

    def _addressable_blocks(self, state: _RequestState) -> int:
        """Block ordinals that are both hashed and backed by a page everywhere."""
        if not state.pages:
            return 0
        return min(len(state.chain.hashes), min(len(indices) for indices in state.pages.values()))

    def _loads_for(self, state: _RequestState, request_data: RequestData) -> RequestTransfers:
        """The honoured part of the offer, one transfer per block.

        Raises:
            RuntimeError: When an honoured block has no destination page. The
                runtime counts honoured tokens as computed, so skipping the
                block would leave it to attend to KV nothing wrote.
        """
        transfers = RequestTransfers(request_data.request_id, keep_pool_copy=state.unmappable)
        limit = self._addressable_blocks(state)
        for offset in range(state.load_blocks):
            block = state.load_first_block + offset
            if block >= limit:
                raise RuntimeError(
                    f"mooncake-store: honoured prefix block {block} of request "
                    f"{request_data.request_id} has no destination page "
                    f"({limit} addressable)"
                )
            if not self._append_pages(state, transfers, block):
                raise RuntimeError(
                    f"mooncake-store: honoured prefix block {block} of request "
                    f"{request_data.request_id} has an invalid destination page "
                    "in some layer group"
                )
        return transfers

    def _saves_for(
        self, state: _RequestState, request_data: RequestData, num_loaded_tokens: int
    ) -> Tuple[RequestTransfers, int, Set[int]]:
        """This pass's newly computed full blocks, and the block ordinal they end at.

        Prompt hashes exist before prefill, and pages can run ahead of
        computation: the post-allocation token-budget trim shrinks a context
        chunk whose pages were already allocated, and a served prefix grows
        capacity past the chunk by any extra KV tokens a one-model draft needs.
        The worker saves after this pass, so only the full blocks it completes
        are publishable.

        Args:
            state: The request's bookkeeping.
            request_data: This iteration's scheduler output for the request.
                Its `computed_position` excludes this iteration's connector
                restore.
            num_loaded_tokens: The honoured restore of this iteration, added
                back to `computed_position`.

        Returns:
            The pages to save, the block ordinal the save mark may advance to,
            and this pass's chunk-tail blocks to exclude from now on. Neither
            the mark nor the exclusion is applied here; the caller applies both
            once the saves are known to have been handed to the store, so a
            pass that never ran (an attention-DP vote, a rebuilt batch) leaves
            no hole for a retry with a different chunk.
        """
        transfers = RequestTransfers(request_data.request_id)
        computed_end = (
            request_data.computed_position + num_loaded_tokens + request_data.num_scheduled_tokens
        )
        limit = min(self._addressable_blocks(state), computed_end // self._tokens_per_block)
        tail: Set[int] = set()
        if self._chunk_tail_breaks_draft_kv and 0 < computed_end < state.prompt_len:
            # The last `_prompt_lookahead` positions of this chunk drafted from
            # a sampled continuation, and no later pass recomputes them.
            first = max(0, computed_end - self._prompt_lookahead) // self._tokens_per_block
            last = (computed_end - 1) // self._tokens_per_block
            tail.update(range(first, last + 1))
        for block in range(state.saved_upto, limit):
            if block not in state.unsafe_blocks and block not in tail:
                self._append_pages(state, transfers, block)
        return transfers, max(state.saved_upto, limit), tail

    def _append_pages(self, state: _RequestState, transfers: RequestTransfers, block: int) -> bool:
        """Add one block's page from every layer group, or none of them.

        Returns:
            Whether the block's pages were added.
        """
        block_hash = state.chain.hashes[block]
        pages: List[PageTransfer] = []
        for layer_group_id, indices in state.pages.items():
            page_index = indices[block]
            if page_index == BAD_PAGE_INDEX:
                # A sliding window dropped the block in this group, and a
                # partial block is not a usable cache entry.
                return False
            pages.append(PageTransfer(block_hash, layer_group_id, page_index))
        transfers.pages.extend(pages)
        return True
