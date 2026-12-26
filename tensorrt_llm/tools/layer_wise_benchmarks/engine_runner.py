# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The layer-wise benchmark's engine path, for models without per-layer modules.

A modeling_v2 target runs its layers as one forward over its own caches and metadata, so the
per-layer runner cannot call them. Here the first N layers (``layer_indices`` must be
``[0, N)``) are built through ``create_py_executor`` exactly as serving builds them -- the
executor's warmup autotunes and captures the CUDA graphs -- and each run pack replays one
generation or eager prefill step of a fixed batch through ``model_engine.forward``. The interface matches
``Runner``: ``create_run_pack(...)`` returns a callable, so ``run.py`` times it the same way.

Run packs use seeded input tokens and cache bytes. Logical page alignment also makes each
request's KV history independent of the physical slots allocated by KV manager V2. DFlash2 maps every dummy
request to its drafter's dummy slot, whose history is zero: the drafter part of the step is
cheaper than in serving.
"""

from __future__ import annotations

import contextlib
import hashlib
import inspect
import json
import os
from typing import Any, Optional

import nvtx
import torch

from tensorrt_llm._torch.pyexecutor.engine.runners.decoder import DecoderRunner
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm._torch.pyexecutor.py_executor_creator import create_py_executor
from tensorrt_llm._torch.pyexecutor.resource_manager import ResourceManagerType
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm._torch.speculative.utils import get_draft_kv_cache_manager
from tensorrt_llm._utils import TensorWrapper, convert_to_torch_tensor
from tensorrt_llm.llmapi.llm_args import DSparkDecodingConfig, PrefillCudaGraphBackend, TorchLlmArgs
from tensorrt_llm.logger import logger

from . import layer_truncation
from .runner import Runner


def select_backend(backend: str, pretrained_model_name_or_path: str, llm_args: dict) -> str:
    """``layers`` or ``engine`` for ``backend``.

    ``auto`` picks the engine where a modeling_v2 target, which has no per-layer modules, is
    built: ``modeling_v2: require`` on a routed architecture, or an architecture with no
    built-in model. Otherwise the layers path measures the built-in model, as before.
    """
    if backend in ("layers", "engine"):
        return backend
    if backend != "auto":
        raise ValueError(f"backend {backend!r}: one of auto, layers, engine")
    from tensorrt_llm._torch.modeling_v2 import _router_index
    from tensorrt_llm._torch.modeling_v2._router_index import ModelingV2Mode

    mode = str(llm_args.get("modeling_v2", ModelingV2Mode.AUTO.value))
    if mode == ModelingV2Mode.OFF.value:
        return "layers"
    if os.path.isdir(pretrained_model_name_or_path):
        config_path = os.path.join(pretrained_model_name_or_path, "config.json")
    else:
        from huggingface_hub import hf_hub_download

        config_path = hf_hub_download(pretrained_model_name_or_path, "config.json")
    with open(config_path) as f:
        architecture = (json.load(f).get("architectures") or [None])[0]
    if architecture not in _router_index.registered_routes():
        return "layers"
    v2_only = architecture in _router_index._V2_ONLY_ARCHITECTURES
    return "engine" if v2_only or mode == ModelingV2Mode.REQUIRE.value else "layers"


def merge_llm_args(base: dict, override: dict) -> dict:
    """``base`` with ``override`` applied, nested dicts merged key by key."""
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = merge_llm_args(merged[key], value)
        else:
            merged[key] = value
    return merged


def cache_regions(kv_cache_manager) -> list[torch.Tensor]:
    """Byte views of every GPU cache pool: KV, indexer and recurrent state alike.

    KV cache manager V2: host-backed pools (sparse KV offload) are skipped, and a pool with
    unmapped holes between its domains gives one view per mapped range.
    """
    impl = getattr(kv_cache_manager, "impl", None)
    if impl is not None and hasattr(impl, "pool_group_descs"):  # KVCacheManagerV2 family
        from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheTier

        regions = []
        for group in impl.pool_group_descs:
            for pool in group.pools:
                if pool.storage_medium != CacheTier.GPU_MEM:
                    continue
                size = int(group.num_slots) * int(pool.slot_bytes)
                ranges = getattr(pool, "mapped_ranges", None) or ((0, size),)
                for start, end in ranges:
                    start, end = int(start), min(int(end), size)
                    if end > start:
                        address = int(pool.base_address) + start
                        wrapper = TensorWrapper(address, torch.uint8, [end - start])
                        regions.append(convert_to_torch_tensor(wrapper))
        return regions
    pool = kv_cache_manager.get_unique_primary_pool()
    return [pool.view(torch.uint8).view(-1)]


def fill_random_(regions: list[torch.Tensor], seed: int) -> None:
    """Fill ``regions`` with seeded random bytes in [0, 64).

    With the top two bits clear, every 1-, 2- and 4-byte float decodes to a finite value below
    2 and FP8 E4M3 never hits its NaN codes, so the pools stay readable whatever format a layer
    stores.
    """
    if not regions:
        return
    generator = torch.Generator(device=regions[0].device).manual_seed(seed)
    for region in regions:
        region.random_(0, 64, generator=generator)


def _slot_view(views: list[tuple[int, torch.Tensor]], slot: int) -> torch.Tensor:
    """Select one physical slot without crossing unmapped address ranges."""
    for first, data in views:
        if first <= slot < first + len(data):
            return data[slot - first]
    raise RuntimeError(f"KV slot {slot} outside mapped memory")


def _fill_logical_pages_(
    manager, batch: ScheduledRequests, regions: list[torch.Tensor], seed: int
) -> None:
    """Keep live history stable across page rotation and changes to the layer prefix."""
    from tensorrt_llm._torch.pyexecutor.kv_cache.sharing._layout import global_layer_ids
    from tensorrt_llm.runtime.kv_cache_manager_v2 import BAD_PAGE_INDEX, CacheTier

    if not regions:
        raise RuntimeError("logical KV fill requires mapped GPU memory")
    mapped = {region.data_ptr(): region for region in regions}
    generator = torch.Generator(device=regions[0].device)
    internal = [int(i) for group_ids in manager.impl.layer_grouping for i in group_ids]
    layers = dict(zip(internal, global_layer_ids(manager, internal), strict=True))
    caches = [
        (r.py_request_id, manager.kv_cache_map[r.py_request_id]) for r in batch.generation_requests
    ]
    if any(not c.is_active or c.has_scratch_slots for _, c in caches):
        raise RuntimeError("expected active, committed history without scratch slots")
    for group in manager.impl.pool_group_descs:
        pools = {}
        for pool in group.pools:
            if pool.storage_medium != CacheTier.GPU_MEM:
                raise RuntimeError("logical KV fill requires GPU pools")
            stride = int(pool.slot_bytes)
            size = int(group.num_slots) * stride
            views = []
            for start, end in getattr(pool, "mapped_ranges", None) or ((0, size),):
                start, end = int(start), min(size, int(end))
                if start >= end:
                    continue
                data = mapped.get(int(pool.base_address) + start)
                if data is None or data.numel() != end - start or start % stride or end % stride:
                    raise RuntimeError("incomplete physical KV slot mapping")
                views.append((start // stride, data.view(-1, stride)))
            pools[int(pool.pool_index)] = views

        seen = set()
        for variant in group.slot_desc.variants:
            live = []
            for request_id, cache in caches:
                pages = cache.get_base_page_indices(variant.layer_group_id)[: cache.num_blocks]
                for block, page in enumerate(pages):
                    if page == BAD_PAGE_INDEX:
                        continue
                    slot = int(page)
                    if slot in seen:
                        raise RuntimeError("logical KV fill requires distinct live slots")
                    seen.add(slot)
                    live.append((request_id, block, slot))

            # A physical slot can pack several layers and roles in a depth-dependent order.
            for index, buffer in enumerate(variant.coalesced_buffers):
                width = int(buffer.single_buffer_size)
                views = pools[index]
                for request_id, block, slot in live:
                    data = _slot_view(views, slot)
                    for offset, key in enumerate(buffer.buffer_ids):
                        layer = layers[int(key.layer_id)]
                        identity = f"{seed}:{layer}:{request_id}:{block}:{key.role}".encode()
                        digest = hashlib.blake2b(identity, digest_size=8).digest()
                        generator.manual_seed(int.from_bytes(digest, "little"))
                        data.narrow(0, offset * width, width).random_(0, 64, generator=generator)
        if not seen:
            raise RuntimeError("logical KV fill requires distinct live slots")


def prefix_num_layers(layer_indices: list[int]) -> int:
    """N for ``layer_indices == [0, N)``; the engine path cannot skip leading layers."""
    n = len(layer_indices)
    if not n or list(layer_indices) != list(range(n)):
        raise ValueError(
            f"layer_indices {layer_indices}: the engine path builds a prefix of the model, so "
            f"they must be 0..N-1; measure a window [a, b) as the difference of two runs"
        )
    return n


def validate_dspark(
    checkpoint_dir: str, depth: int, draft_len: int, query_lengths: list[int] | None = None
) -> None:
    """Check the real DSpark target taps before loading a partial checkpoint."""
    with open(os.path.join(checkpoint_dir, "config.json")) as f:
        raw = json.load(f)
    text = raw.get("text_config") or raw
    taps = text.get("dspark_target_layer_ids") or raw.get("dspark_target_layer_ids") or []
    missing = [i for i in taps if i >= depth]
    if missing:
        raise ValueError(f"DSpark needs target layers {missing} outside the {depth}-layer prefix")
    if (
        draft_len is None
        or draft_len < 1
        or (query_lengths is not None and query_lengths != [draft_len + 1])
    ):
        raise ValueError("DSpark requires a single seq_len_q equal to max_draft_len + 1")


class EngineRunner:
    """Use the serving executor to measure a prefix on fixed decode steps or fresh prompts."""

    def __init__(
        self,
        pretrained_model_name_or_path: str,
        *,
        llm_args: TorchLlmArgs,
        layer_indices: list[int],
        seed: int = 0,
        align_kv_pages: bool = False,
    ) -> None:
        self.layer_indices = list(layer_indices)
        n = prefix_num_layers(self.layer_indices)
        total = layer_truncation.checkpoint_num_layers(pretrained_model_name_or_path)
        if total is None:
            raise ValueError(
                f"{pretrained_model_name_or_path}: the engine path reads the layer count from a "
                "local checkpoint's config.json; pass the checkpoint directory"
            )
        if n > total:
            raise ValueError(f"layer_indices 0..{n - 1}: the checkpoint has {total} layers")
        spec = getattr(llm_args, "speculative_config", None)
        if spec is not None and spec.spec_dec_mode.is_dspark():
            taps = getattr(spec, "target_layer_ids", None)
            if taps and max(taps) >= n:
                raise ValueError(f"DSpark target layers {taps} outside the {n}-layer prefix")
            validate_dspark(pretrained_model_name_or_path, n, spec.max_draft_len)
        num_layers = n if n < total else None
        load_format = getattr(llm_args.load_format, "name", llm_args.load_format)
        executor = None
        try:
            with Runner.truncate_layers_ctx(
                pretrained_model_name_or_path,
                num_layers,
                reads_checkpoint=str(load_format).upper() != "DUMMY",
            ):
                executor = create_py_executor(
                    llm_args, checkpoint_dir=pretrained_model_name_or_path, start_worker=False
                )
            if not isinstance(executor, PyExecutor):
                raise TypeError(
                    f"{pretrained_model_name_or_path} builds a {type(executor).__name__}; the "
                    "engine path replays a generation model's steps"
                )
        except BaseException:
            # A built executor holds GPU memory and communicators; release them before raising.
            if executor is not None:
                executor.shutdown()
            raise
        self.executor = executor
        assert executor.model_engine is not None and executor.resource_manager is not None
        self.model_engine = executor.model_engine
        self.resource_manager = executor.resource_manager
        kv_cache_manager = self.resource_manager.get_resource_manager(
            ResourceManagerType.KV_CACHE_MANAGER
        )
        assert kv_cache_manager is not None and self.model_engine.model is not None
        self.kv_cache_manager = kv_cache_manager
        self.model = self.model_engine.model
        self.model_config: Any = self.model.model_config
        self._cache_regions = cache_regions(self.kv_cache_manager)
        logger.info(
            f"Layer-wise benchmarks: {len(self._cache_regions)} cache pools, "
            f"{sum(r.numel() for r in self._cache_regions) / (1 << 30):.2f} GiB, seeded random fill"
        )
        self._align_kv_pages = align_kv_pages
        self.seed = seed
        self._batch_stack = contextlib.ExitStack()
        self._static_input_ids: Optional[torch.Tensor] = None
        self._start_event: Optional[torch.cuda.Event] = None
        self._nvtx_message: Optional[str] = None
        self._replayed = None
        graph_runner = self.model_engine.cuda_graph_runner
        if graph_runner is not None and graph_runner.enabled:
            graph_runner.register_pre_replay_hook(self._before_replay)

    def _before_replay(self, key, num_tokens, static_tensors, current_inputs) -> None:
        self._replayed = key
        self._static_input_ids = static_tensors["input_ids"][:num_tokens]
        if self._start_event is not None:
            self._start_event.record()
        if self._nvtx_message is not None:
            nvtx.push_range(self._nvtx_message)

    def _managed_dspark(self):
        """Select only the embedded, fixed-width V4.1 draft path with shared pages."""
        spec = self.model_engine.spec_config
        if spec is None:
            return None
        from tensorrt_llm._torch.speculative.dspark_v41 import DSv41DSparkWorker

        worker = self.model_engine._get_spec_worker() if spec.spec_dec_mode.is_dspark() else None
        if not isinstance(worker, DSv41DSparkWorker):
            if self._align_kv_pages:
                raise ValueError("logical KV alignment only supports V4.1 DSpark or no drafter")
            return None
        if (
            not isinstance(spec, DSparkDecodingConfig)
            or not spec.draft_is_embedded_in_target
            or spec.enable_confidence_scheduling
            or worker._context_kv_only
            or worker._draft_kv_manager is not self.kv_cache_manager
            or self.model_config.mapping.enable_attention_dp
            or not self.model_engine.llm_args.disable_overlap_scheduler
        ):
            raise ValueError(
                "V4.1 DSpark GEN requires shared KV, "
                "fixed draft width, attention TP and disabled overlap scheduling"
            )
        return worker

    @staticmethod
    def _reset_draft_batch(worker) -> None:
        """Retire host ownership only. Keep addresses and upload mirrors used by the graphs."""
        worker._draft_prepared_batch = None
        worker._managed_residency.clear()
        worker._private_context_history.clear()
        worker._chunking_ids.clear()
        worker._req_to_slot.clear()
        worker._free_slots.clear()
        worker._free_slots.extend(range(worker._scratch_slot))

    @staticmethod
    def _check_draft_batch(worker, batch: ScheduledRequests, history: int) -> None:
        requests = batch.generation_requests
        slots = worker._batch_to_slot[: len(requests)].tolist()
        if len(set(slots)) != len(requests) or any(
            s < 0 or s >= worker._scratch_slot for s in slots
        ):
            raise RuntimeError("DSpark requires a distinct live slot for each generation request")
        capacities = worker._draft_capacities[: len(requests)].tolist()
        for req, slot, capacity in zip(requests, slots, capacities, strict=True):
            rid = req.py_request_id
            cache = worker._draft_kv_manager.kv_cache_map[rid]
            if (
                worker._req_to_slot.get(rid) != slot
                or worker._managed_residency.get(rid) is not cache
                or cache.history_length != history
                or capacity < history + 1 + len(req.py_draft_tokens or [])
            ):
                raise RuntimeError(
                    "DSpark request has stale history or insufficient draft capacity"
                )

    def _build_batch(
        self, batch_size: int, request_id_begin: int, draft_len: int, seq_len_kv_cache: int
    ) -> ScheduledRequests:
        # The decoder runner's dummy-request factory: the batches its own CUDA-graph warmup uses.
        runner: Any = self.model_engine._runner
        factory = runner._dummy_requests
        config = factory._config
        width = factory.get_runtime_tokens_per_gen_step(draft_len) - 1
        add_kwargs = {}
        is_dspark = config.spec_config is not None and config.spec_config.spec_dec_mode.is_dspark()
        if (
            "materialize_history"
            in inspect.signature(self.kv_cache_manager.add_dummy_requests).parameters
        ):
            # DSpark extends the capacity again for verification. Treat the past
            # as committed, as in graph warmup: SWA scratch cannot rewind a
            # prompt to zero on that second resize. All mapped pools are seeded.
            add_kwargs["materialize_history"] = not self._align_kv_pages and not is_dspark
        if is_dspark:
            # Request zero is the attention-DP dummy and gets a zero-capacity scratch row.
            request_id_begin = max(request_id_begin, 1)
        request_ids = list(range(request_id_begin, request_id_begin + batch_size))
        # token_num = history + the one input token: seq_len_kv_cache tokens are cached.
        requests = self.kv_cache_manager.add_dummy_requests(
            request_ids,
            token_nums=[seq_len_kv_cache + 1] * batch_size,
            is_gen=True,
            max_num_draft_tokens=width,
            kv_reserve_draft_tokens=config.max_draft_loop_tokens,
            use_mrope=config.use_mrope,
            max_beam_width=config.max_beam_width,
            draft_kv_cache_manager=get_draft_kv_cache_manager(
                config.spec_config, self.resource_manager
            ),
            **factory._dummy_request_kwargs(self.resource_manager, batch_size),
            **add_kwargs,
        )
        if requests is None:
            raise RuntimeError(
                f"no KV cache for {batch_size} requests of {seq_len_kv_cache} tokens; raise "
                "kv_cache_config in llm_args or lower the batch / KV length"
            )
        batch = ScheduledRequests()
        batch.generation_requests = requests
        batch = factory.finish_cuda_graph_warmup_request(
            batch, self.resource_manager, batch_size, draft_len
        )
        if batch is None:
            raise RuntimeError(f"could not add the dummy request resources for {batch_size}")
        return self._batch_stack.enter_context(
            factory.release_batch_context(batch, self.resource_manager)
        )

    def _context_decoder(self) -> DecoderRunner:
        runner = self.model_engine._runner
        if not isinstance(runner, DecoderRunner):
            raise ValueError("engine CTX requires a decoder runner")
        return runner

    def _build_context_batch(
        self, batch_size: int, seq_len_q: int, input_ids: torch.Tensor
    ) -> ScheduledRequests:
        """Allocate equally sized fresh prompts via the serving runner's own request factory."""
        factory = self._context_decoder()._dummy_requests
        batch = factory.create_warmup_request(
            self.resource_manager,
            num_tokens=batch_size * seq_len_q,
            num_gen_requests=0,
            num_context_requests=batch_size,
        )
        if batch is None:
            raise RuntimeError(f"no CTX batch available for {batch_size} x {seq_len_q} tokens")
        self._batch_stack.enter_context(factory.release_batch_context(batch, self.resource_manager))
        for request, ids in zip(batch.context_requests, input_ids.tolist(), strict=True):
            if request.context_current_position != 0 or request.context_chunk_size != seq_len_q:
                raise RuntimeError("CTX requires a full prompt with no cached prefix")
            # Use the same seeded prompt for the packer, the Engram history and any lookahead.
            request.get_tokens_range = lambda beam, begin, end, row=ids: row[begin:end]
            request.get_tokens = lambda beam=None, row=ids: [row] if beam is None else row
            request.get_token = lambda beam, pos, row=ids: row[pos]
        return batch

    def create_run_pack(
        self,
        run_type: str,
        *,
        batch_size: int,
        request_id_begin: int,
        seq_len_q: int,
        seq_len_kv_cache: int,
        kv_cache_manager=None,
        attn_workspace=None,
    ):
        """Build one seeded decode step or a batch of independent, uncached prompts."""
        if run_type not in ("GEN", "CTX"):
            raise ValueError(f"unsupported run_type {run_type}")
        if batch_size < 1 or seq_len_q < 1 or seq_len_kv_cache < 0:
            raise ValueError("expected a positive batch and query length and non-negative history")
        if self._align_kv_pages and (
            run_type != "GEN"
            or self.kv_cache_manager.keeps_recurrent_state
            or not hasattr(self.kv_cache_manager, "kv_cache_map")
            or self.kv_cache_manager.enable_block_reuse
        ):
            raise ValueError(
                "align_kv_pages requires attention-only GEN with KV V2 and no block reuse"
            )
        spec = self.model_engine.spec_config
        worker = self._managed_dspark()
        if worker is not None:
            torch.cuda.synchronize()
        self.release_batch()
        if worker is not None:
            self._reset_draft_batch(worker)
        graph_runner = self.model_engine.cuda_graph_runner
        expect_graph = graph_runner is not None and graph_runner.enabled
        vocab_size = self.model_config.pretrained_config.vocab_size
        generator = torch.Generator().manual_seed(self.seed)
        input_ids = torch.randint(
            0, vocab_size, (batch_size, seq_len_q), dtype=torch.int32, generator=generator
        )
        if run_type == "CTX":
            prefill_backend = self.model_engine.llm_args.prefill_cuda_graph_backend
            if (
                request_id_begin
                or seq_len_kv_cache
                or expect_graph
                or prefill_backend != PrefillCudaGraphBackend.DISABLED
                or self.model_engine.spec_config is not None
            ):
                raise ValueError(
                    "engine CTX requires fresh prompts starting at ID 0, eager execution and no drafter"
                )
            batch = self._build_context_batch(batch_size, seq_len_q, input_ids)
            draft_len = 0
            enable_spec_decode = False
        else:
            draft_len = seq_len_q - 1
            if (
                spec is not None
                and spec.spec_dec_mode.is_dspark()
                and draft_len != spec.max_draft_len
            ):
                raise ValueError("DSpark requires seq_len_q equal to max_draft_len + 1")
            batch = self._build_batch(batch_size, request_id_begin, draft_len, seq_len_kv_cache)
            fed_ids = []
            for request, ids in zip(batch.generation_requests, input_ids.tolist(), strict=True):
                request.get_last_tokens = lambda beam=0, token=ids[0]: token
                request.py_draft_tokens = ids[1 : 1 + len(request.py_draft_tokens or [])]
                fed_ids += [ids[0], *request.py_draft_tokens]
            fed_ids = torch.tensor(fed_ids, dtype=torch.int32)
            enable_spec_decode = draft_len > 0 or (
                self.model_engine.spec_config is not None
                and self.model_engine.spec_config.spec_dec_mode.use_one_engine()
            )
        fill_random_(self._cache_regions, self.seed)
        if self._align_kv_pages:
            _fill_logical_pages_(self.kv_cache_manager, batch, self._cache_regions, self.seed)
        batch_stack = self._batch_stack
        checked = [False]

        def run_pack(*, check=False, events=None, nvtx_message=None):
            if batch_stack is not self._batch_stack:
                raise RuntimeError("stale run pack: the batch has been released")
            if worker is not None:
                # Every replay verifies the same input positions. Do not advance the
                # rolling draft window past the capacity of this fixed batch.
                with torch.inference_mode():
                    worker._position_initialized.zero_()
                    worker._valid_len[:batch_size].fill_(min(seq_len_kv_cache, worker._win))
            # events=(start, end) and the NVTX range open just before the graph replay, after
            # the engine's host-side input preparation, so both cover the step's GPU work only.
            self._replayed = None
            # With a CUDA graph the pre-replay hook records the start event.
            self._start_event = events[0] if events is not None and expect_graph else None
            self._nvtx_message = nvtx_message if expect_graph else None
            if events is not None and not expect_graph:
                events[0].record()
            try:
                with (
                    nvtx.annotate(nvtx_message)
                    if nvtx_message is not None and not expect_graph
                    else contextlib.nullcontext()
                ):
                    with torch.inference_mode():
                        outputs = self.model_engine.forward(
                            batch,
                            self.resource_manager,
                            None,
                            enable_spec_decode=enable_spec_decode,
                            runtime_draft_len=draft_len,
                        )
                    if events is not None:
                        events[1].record()
            finally:
                # The hook opened the range if it ran; a failed step leaves no hook state behind.
                if self._nvtx_message is not None and self._replayed is not None:
                    nvtx.pop_range()
                self._start_event = None
                self._nvtx_message = None
            if expect_graph and not checked[0]:
                # A miss runs eagerly (other MoE kernels plus launch overhead); a padded replay
                # runs a larger batch. Either measures another shape.
                key = self._replayed
                if key is None or (key.batch_size, key.draft_len) != (batch_size, draft_len):
                    raise RuntimeError(
                        f"batch_size {batch_size} draft_len {draft_len} replayed "
                        f"{'no CUDA graph' if key is None else key}; capture this batch size "
                        "(batch_size goes into llm_args.cuda_graph_config.batch_sizes)"
                    )
                # The graph's static inputs after the replay: whichever stage copied them, the
                # step must have run the seeded ids, not the dummy requests' tokens.
                assert self._static_input_ids is not None
                fed = self._static_input_ids[: fed_ids.numel()].cpu()
                if not torch.equal(fed, fed_ids):
                    raise RuntimeError(
                        "the replayed step's input_ids are not the seeded ids; the engine's input "
                        "path no longer reads the requests' tokens"
                    )
                checked[0] = True
            if check and run_type == "CTX":
                packed = self._context_decoder()._buffers.input_ids_cuda[: input_ids.numel()]
                if not torch.equal(packed.cpu(), input_ids.flatten()):
                    raise RuntimeError("engine CTX did not pack the seeded prompt ids")
            if check and (
                draft_len
                and self.model_engine.spec_config is not None
                and self.model_engine.spec_config.spec_dec_mode.is_dspark()
            ):
                if worker is not None:
                    self._check_draft_batch(worker, batch, seq_len_kv_cache)
                drafts = outputs["next_draft_tokens"]
                if tuple(drafts.shape) != (batch_size, draft_len):
                    raise RuntimeError(f"DSpark returned draft shape {tuple(drafts.shape)}")
                if not ((drafts >= 0) & (drafts < vocab_size)).all():
                    raise ValueError("DSpark returned a token outside the vocabulary")
                logger.info(
                    f"Layer-wise benchmarks: checked DSpark proposals {tuple(drafts.shape)}"
                )
            if check and isinstance(outputs, dict):
                for name, value in outputs.items():
                    if isinstance(value, torch.Tensor) and value.is_floating_point():
                        if not torch.isfinite(value).all():
                            raise ValueError(f"non-finite values in output {name}")
            return outputs

        return run_pack

    @contextlib.contextmanager
    def replace_routing_method_ctx(self, balance_method, balance_ratio):
        if balance_method.name != "NotModified":
            raise NotImplementedError(
                "the engine path runs the model's own routing; use balance_method NotModified"
            )
        yield

    def release_batch(self) -> None:
        self._batch_stack.close()
        self._batch_stack = contextlib.ExitStack()

    def shutdown(self) -> None:
        self.release_batch()
        self.executor.shutdown()
        logger.info("Layer-wise benchmarks: engine executor shut down")
