# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Helpers of the cache-level tests: real manager classes built as the executor builds them.

Arms (internal level layouts): ``nothing`` (main's tiers), ``cold_page`` (gpu.hi, host.lo) and
``first_last_n`` (gpu.hi, gpu.lo, host.hi, host.lo; the first N / last N policy).
"""

import hashlib
import importlib
from types import SimpleNamespace

import pytest
import torch

import tensorrt_llm  # noqa: F401  (registers torch.ops.trtllm)
from tensorrt_llm._torch.pyexecutor.kv_cache.levels import manager as wiring
from tensorrt_llm._torch.pyexecutor.kv_cache.levels import switch as cache_levels_switch
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.methods.layout import as_layout
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.table import CacheLevelsFacts
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, LlmRequestState, SamplingConfig
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm._utils import TensorWrapper, convert_to_torch_tensor, is_sm_100f
from tensorrt_llm.bindings import DataType
from tensorrt_llm.bindings.internal.batch_manager import CacheType
from tensorrt_llm.llmapi import llm_args
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel, CachePrecision

# A low GPU level is read by the SM100-family attention paths only.
needs_gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_sm_100f(), reason="needs a GPU of the SM100 family"
)
FAMILY_NAMES = ("glm52", "dsv4", "dense", "k3")
FOUR_LEVELS = ("gpu.hi", "gpu.lo", "host.hi", "host.lo")
MAX_FILLERS = 250
_CLASSES = {
    "glm52": "tensorrt_llm._torch.attention.backends.sparse.dsa.cache_manager.DSACacheManagerV2",
    "dsv4": "tensorrt_llm._torch.attention.backends.sparse.deepseek_v4.cache_manager."
    "DeepseekV4CacheManager",
    "dense": "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2.KVCacheManagerV2",
    "k3": "tensorrt_llm._torch.modules.kimi_kda.cache_manager.KimiK3HybridCacheManager",
}


# Debug variables of the levels and of MLA that change what a manager does.
VARIABLES = (
    "TRTLLM_KV_CACHE_LEVELS_TRACE",
    "TRTLLM_MLA_SHORT_SEQ_MHA_THRESHOLD",
)


def reset_switch():
    """Forget the deployment facts and start-up messages of an earlier executor."""
    cache_levels_switch.new_executor()


@pytest.fixture(autouse=True)
def clean_switch(monkeypatch):
    """Start every test without the debug variables and without an earlier executor's state."""
    for name in VARIABLES:
        monkeypatch.delenv(name, raising=False)
    reset_switch()
    yield
    reset_switch()


class Family:
    """A real manager class with a small shape; ``kept`` is first N = last N of the policy."""

    def __init__(self, name, block, kept, max_tokens, host_bytes, filler_blocks=None):
        self.name, self.block, self.kept, self.dtype = name, block, kept, DataType.FP8
        self.max_tokens, self.host_bytes, self.filler_blocks = max_tokens, host_bytes, filler_blocks

    @property
    def cls(self):
        module, _, name = _CLASSES[self.name].rpartition(".")
        return getattr(importlib.import_module(module), name)

    def cache_levels(self, arm, **fields):
        """Return the level layout of an arm as a dict for ``as_layout`` (None: nothing configured)."""
        if arm == "nothing":
            return None
        if arm == "cold_page":
            return dict({"mode": "cold_page"}, **fields)
        assert arm == "first_last_n", arm
        policy = {"name": "first_last_n", "first_n": self.kept, "last_n": self.kept}
        return dict({"mode": "first_last_n", "gpu_lo_fraction": 0.5, "policy": policy}, **fields)

    def pressure_cache_levels(self, arm):
        """Return the layout of a memory-pressure scenario (DeepSeek-V4: a small gpu.lo)."""
        if arm == "first_last_n" and self.name == "dsv4":
            return self.cache_levels(arm, gpu_lo_fraction=0.04)
        return self.cache_levels(arm)

    def options(self, kv_cache_config, provider, **overrides):
        """Return the constructor arguments of the family's manager."""
        options = dict(kv_cache_config=kv_cache_config, tokens_per_block=self.block)
        options.update(dtype=self.dtype, max_batch_size=2, enable_stats=True, mapping=Mapping())
        options.update(cold_page_codec_provider=provider, kv_cache_type=CacheType.SELFKONLY)
        if self.name == "glm52":
            sparse = llm_args.DeepSeekSparseAttentionConfig(index_head_dim=128, index_topk=256)
            options.update(num_layers=2, num_kv_heads=1, head_dim=576, max_seq_len=2048)
            options.update(sparse_attention_config=sparse)
            options.update(pretrained_config=SimpleNamespace(num_hidden_layers=2))
        elif self.name == "dsv4":
            sparse = dict(index_n_heads=64, index_head_dim=128, window_size=self.block)
            sparse.update(compress_ratios=[1, 4, 128], index_topk=512)
            sparse = llm_args.DeepSeekV4SparseAttentionConfig(
                **sparse, skip_indexer_for_short_seqs=False
            )
            options.update(num_layers=3, num_kv_heads=1, head_dim=512, max_seq_len=1024)
            options.update(max_input_len=1024, compressor_dtype=DataType.FLOAT, vocab_size=129280)
            options.update(max_num_tokens=2050, sparse_attn_config=sparse)
        else:
            options.update(kv_cache_type=CacheType.SELF, num_layers=2, num_kv_heads=2, head_dim=64)
            options.update(max_seq_len=2048)
        options.update(overrides)
        return options


FAMILIES = {
    "glm52": Family("glm52", 32, 64, 16384, 64 << 20),
    "dsv4": Family("dsv4", 128, 128, 8192, 256 << 20),
    "dense": Family("dense", 32, 64, 4096, 64 << 20),
    # Kimi K3 as the executor builds it for the checkpoint (a 450 MB recurrent-state slot per
    # request): the host holds a state snapshot of every prompt, so the fillers are few and long.
    "k3": Family("k3", 64, 64, 12288, 12 << 30, filler_blocks=15),
}
#: The families whose managers are built by calling the class (Kimi K3's: the executor's factory).
CONSTRUCTED = ("glm52", "dsv4", "dense")


def _family(family):
    return FAMILIES[family] if isinstance(family, str) else family


def _engine():
    """Return what the cold-page codec factory reads of a model engine."""
    pretrained = SimpleNamespace(model_type="plain", architectures=[])
    model = SimpleNamespace(
        model_config=SimpleNamespace(pretrained_config=pretrained, quant_config=None)
    )
    return SimpleNamespace(
        mapping=SimpleNamespace(has_cp_helix=lambda: False), spec_config=None, model=model
    )


def kv_config(family, arm, cache_levels="arm", **fields):
    """Return the KV cache configuration of an arm; a ``cache_levels`` other than "arm" is used as it is."""
    family = _family(family)
    fields.setdefault("enable_block_reuse", True)
    fields.setdefault("max_tokens", family.max_tokens)
    fields.setdefault("host_cache_size", family.host_bytes)
    if family.name == "dsv4":
        fields.setdefault("event_buffer_max_size", 0)
    if family.name == "k3":  # the Kimi K3 recipes: a recurrent-state snapshot at every prompt end
        fields.setdefault("tokens_per_block", family.block)
        fields.setdefault("use_kv_cache_manager_v2", True)
        snapshots = llm_args.MambaStateConfig(additional_snapshot_offsets_from_end=[0])
        fields.setdefault("mamba_state_config", snapshots)
    if cache_levels == "arm":
        cache_levels = family.cache_levels(arm)
    return llm_args.KvCacheConfig(cache_levels=as_layout(cache_levels), **fields)


def _k3_model_config(spec_config=None, mapping=None):
    """Return what the executor reads of the Kimi K3 model configuration (FP8 KV)."""
    import cache_levels_helpers as kimi_k3

    model_config = kimi_k3._k3_model_config("fp8", spec_config)
    if mapping is not None:
        model_config.mapping = mapping
    return model_config


def _creator(kv_cache_config, manager_cls, compression_config, facts, engine):
    """Return ``KvCacheCreator`` as far as it decides the levels and builds the compression manager."""
    from tensorrt_llm._torch.pyexecutor import _util as util_mod

    creator = object.__new__(util_mod.KvCacheCreator)
    creator._llm_args = SimpleNamespace(
        kv_cache_compression_config=compression_config, attn_backend="TRTLLM"
    )
    creator._model_engine = engine
    creator._cold_page_codec_provider = None
    creator._cold_page_codec_provider_built = False
    creator._kv_cache_manager_cls = manager_cls
    creator._cache_levels_effective = None
    if wiring.read_cache_levels_switch(kv_cache_config) is not None:
        effective = wiring.export_effective_cache_levels(kv_cache_config, manager_cls, facts)
        creator._cache_levels_effective = effective
    return creator


def _construct(family, kv_cache_config, provider, overrides):
    """Return the manager of a family: the class's constructor, or (Kimi K3) the executor's factory."""
    if family.name in CONSTRUCTED:
        return family.cls(**family.options(kv_cache_config, provider, **overrides))
    from tensorrt_llm._torch.pyexecutor import _util as util_mod

    overrides = dict(overrides)
    spec_config = overrides.pop("spec_config", None)
    model_config = _k3_model_config(spec_config, overrides.pop("mapping", None))
    cls = util_mod.get_kv_cache_manager_cls(model_config, kv_cache_config)
    assert cls is family.cls, cls
    options = dict(model_engine=None, kv_cache_manager_cls=cls, mapping=model_config.mapping)
    options.update(kv_cache_config=kv_cache_config, tokens_per_block=family.block)
    options.update(max_seq_len=overrides.pop("max_seq_len", 1024), max_batch_size=2)
    options.update(spec_config=spec_config, sparse_attention_config=None, max_num_tokens=8192)
    options.update(max_beam_width=overrides.pop("max_beam_width", 1), kv_connector_manager=None)
    options.update(is_draft=overrides.pop("is_draft", False), model_config=model_config)
    options.update(estimating_kv_cache=overrides.pop("is_estimating_kv_cache", False))
    options.update(dtype=torch.bfloat16, enable_kv_cache_stats=True)
    options.update(execution_stream=torch.cuda.Stream(), cold_page_codec_provider=provider)
    options.update(overrides)  # enable_locality_domains, disable_overlap_scheduler, ...
    return util_mod._create_kv_cache_manager(**options)


def build(family, arm, kv=None, cache_levels="arm", compression_config=None, **overrides):
    """Build a family's manager in an arm the way the executor does (``kv``: KvCacheConfig fields).

    The executor's builder makes the codec provider or the level method object, which is bound.
    """
    family = _family(family)
    kv_cache_config = kv_config(family, arm, cache_levels=cache_levels, **(kv or {}))
    reset_switch()
    provider = overrides.pop("cold_page_codec_provider", None)
    wanted = compression_config is not None or kv_cache_config.cache_levels is not None
    if provider is None and wanted:
        mapping, spec_config = overrides.get("mapping"), overrides.get("spec_config")
        cp_helix = bool(mapping is not None and mapping.has_cp_helix())
        more, engine = {}, _engine()
        if family.name == "k3":
            more = dict(attn_backend_cls="TrtllmAttention", chunked_prefill=True)
            model = SimpleNamespace(model_config=_k3_model_config(spec_config, mapping))
            k3_mapping = SimpleNamespace(has_cp_helix=lambda: cp_helix)
            engine = SimpleNamespace(mapping=k3_mapping, spec_config=None, model=model)
        sparse = overrides.get("sparse_attn_config", overrides.get("sparse_attention_config"))
        facts = CacheLevelsFacts(
            kv_cache_config=kv_cache_config,
            kv_dtype=overrides.get("dtype", family.dtype),
            attn_backend="TRTLLM",
            cp_helix=cp_helix,
            spec_config=spec_config,
            sparse_attention_config=sparse,
            compression_config=compression_config,
            **more,
        )
        creator = _creator(kv_cache_config, family.cls, compression_config, facts, engine)
        provider = creator._create_kv_cache_compression_manager(kv_cache_config)
    manager = _construct(family, kv_cache_config, provider, overrides)
    if getattr(type(provider), "is_level_method", False):
        # A level method object: main's bind; the executor's resource cycle drives it.
        try:
            provider.bind_kv_cache_managers(manager)
        except BaseException:
            manager.shutdown()
            raise
        manager._compat_method = provider
    return manager


def method_of(manager):
    """Return the level method object the executor drives for this manager (None: it has none)."""
    return getattr(manager, "_compat_method", None)


def levels(manager):
    """Return the built levels as names read off the native manager: "gpu.hi", "gpu.lo", ..."""
    native, names = manager.impl, []
    for index, tier in enumerate(native.cache_tier_list):
        hardware = getattr(tier, "name", str(tier)).rsplit(".", 1)[-1].lower().split("_")[0]
        precision = native.cache_precision(CacheLevel(index)) if native.has_level_table else None
        names.append(f"{hardware}.{'lo' if precision == CachePrecision.LOW else 'hi'}")
    return tuple(names)


def gpu_levels(manager):
    return sum(1 for name in levels(manager) if name.startswith("gpu"))


# ---- driving a manager the way the executor does ------------------------------------------------


def request(request_id, tokens, max_new_tokens=64, **fields):
    return LlmRequest(
        request_id=request_id,
        max_new_tokens=max_new_tokens,
        input_tokens=list(tokens),
        sampling_config=SamplingConfig(1),
        is_streaming=False,
        **fields,
    )


def prompt(family, blocks, seed=1000, extra=0):
    """Return the token ids of a prompt of ``blocks`` whole blocks (+ ``extra`` tokens)."""
    return [seed + token for token in range(blocks * _family(family).block + extra)]


def context_batch(requests):
    batch = ScheduledRequests()
    for one in requests:
        batch.append_context_request(one)
    return batch


def generation_batch(requests):
    batch = ScheduledRequests()
    batch.generation_requests.extend(requests)
    return batch


def prefill(manager, one, chunk=None):
    """Run the scheduler's side of one prefill chunk (a reused prefix returns to the GPU here)."""
    hybrid = hasattr(manager, "prepare_expect_snapshot_points")
    if hybrid:
        manager.prepare_expect_snapshot_points([one])
    assert manager.prepare_context(one)
    remaining = one.prompt_len - one.context_current_position
    one.context_chunk_size = remaining if chunk is None else min(chunk, remaining)
    assert manager.resize_context(one, one.context_chunk_size)
    batch = context_batch([one])
    manager.commit_scheduled_kv_cache_stats(batch)
    if hybrid:
        manager.prepare_resources(batch)
    if method_of(manager) is not None:
        method_of(manager).prepare_resources(batch)
    torch.cuda.synchronize()
    return manager.kv_cache_map[one.py_request_id]


def finish_context(manager, requests):
    """Run the executor's side after a prefill step: advance, commit, let a method move blocks."""
    for one in requests:
        one.move_to_next_context_chunk()
    batch = context_batch(requests)
    manager.update_context_resources(batch)
    if method_of(manager) is not None:
        method_of(manager).update_resources(batch)
    torch.cuda.synchronize()


def start_generation(one, token=7):
    """Add the request's first sampled token: it leaves prefill."""
    one.state = LlmRequestState.GENERATION_IN_PROGRESS
    one.add_new_token(token, 0)
    one.py_num_accepted_draft_tokens = 0
    one.py_rewind_len = 0


def generate(manager, one, steps, token=11):
    """Run ``steps`` generation steps in the order of the overlap loop."""
    for _ in range(steps):
        assert manager.try_allocate_generation(one)
        batch = generation_batch([one])
        if method_of(manager) is not None:
            method_of(manager).prepare_resources(batch)
        one.add_new_token(token, 0)
        manager.update_resources(batch)
        if method_of(manager) is not None:
            method_of(manager).update_resources(batch)
    torch.cuda.synchronize()


def end(manager, one):
    if method_of(manager) is not None:
        method_of(manager).free_resources(one)
    manager.free_resources(one)


def run_prompt(manager, one, pages=None, share_from=None):
    """Prefill a whole prompt in one step, write known bytes into its new level-0 pages, commit."""
    cache = prefill(manager, one)
    if pages is not None:
        pages.fill(one.py_request_id, share_from=share_from)
    finish_context(manager, [one])
    return cache


def block_levels(manager, cache, layer_group=None):
    """Return where each block of a request is, per layer group: "gpu.hi", "gpu.lo" or "-"."""
    native, blocks, result = manager.impl, int(cache.num_blocks), {}
    in_place = native.read_in_place_level is not None
    for group in range(len(native.get_life_cycle_pool_group_indices(CacheLevel(0)))):
        if layer_group is not None and group != layer_group:
            continue
        base = [int(slot) for slot in cache.get_base_page_indices(group)][:blocks]
        low = [int(slot) for slot in cache.get_in_place_page_indices(group)] if in_place else []
        result[group] = [
            "gpu.hi" if slot >= 0 else ("gpu.lo" if in_place and low[block] >= 0 else "-")
            for block, slot in enumerate(base)
        ]
    return result if layer_group is None else result[layer_group]


def history_groups(manager, cache):
    """Return the layer groups that keep every block of the request on the GPU (no window, state)."""
    state = getattr(manager, "ssm_layer_group_id", None)
    return [
        group
        for group, where in block_levels(manager, cache).items()
        if where and "-" not in where and (state is None or group != int(state))
    ]


def _pushed_out(native, level, extra, groups=None):
    stats = native.get_storage_statistics(CacheLevel(level))
    pool_groups = native.get_life_cycle_pool_group_indices(CacheLevel(level))
    return all(
        int(stats[pool_groups[group]].evicted_blocks)
        >= (int(stats[pool_groups[group]].total) if level == 0 else 0) + max(extra, 1)
        for group in (range(len(pool_groups)) if groups is None else groups)
        if native.holds_layer_group(CacheLevel(level), group)
    )


def push_out(manager, family, pages=None, first_id=1000, blocks_each=6, **when):
    """Run filler prompts until earlier pages left the first ``through_levels`` (or ``needed``) levels.

    Judged on the layer groups ``groups``: level 0 evicted more than it holds (+ ``extra``), a lower
    level ``extra``. ``request_fields()``: more arguments of a filler. Returns the number of fillers.
    """
    family = _family(family)
    wanted = when.get("needed")
    wanted = list(range(when.get("through_levels", 1))) if wanted is None else list(wanted)
    extra, groups, fields = when.get("extra", 0), when.get("groups"), when.get("request_fields")
    fillers, max_fillers = 0, when.get("max_fillers", MAX_FILLERS)
    while fillers < max_fillers:
        if all(_pushed_out(manager.impl, level, extra, groups) for level in wanted):
            break
        filler_id = first_id + fillers
        tokens = prompt(family, family.filler_blocks or blocks_each, seed=100000 * filler_id)
        filler = request(filler_id, tokens, **(fields() if fields is not None else {}))
        run_prompt(manager, filler, pages)
        end(manager, filler)
        if pages is not None:
            pages.forget(filler_id)
        fillers += 1
    torch.cuda.synchronize()
    return fillers


def _statistics(manager):
    native = manager.impl
    return [native.get_storage_statistics(CacheLevel(i)) for i in range(len(levels(manager)))]


def dropped(manager):
    return [sum(int(s.capacity_dropped_blocks) for s in level) for level in _statistics(manager)]


def in_use(manager, level):
    return [int(stats.total) - int(stats.free) for stats in _statistics(manager)[level]]


def conversions(manager):
    """Return the pages converted so far, by operation (ENCODE_LOW, DECODE_LOW, RAW_COPY, ...)."""
    pages = manager.impl.migration_op_pages()
    return {str(name).rsplit(".", 1)[-1]: int(count) for name, count in pages.items()}


class Pages:
    """Known bytes in the level-0 pages of requests, for every layer group but a recurrent state."""

    def __init__(self, manager, seed=20261202):
        native = manager.impl
        self.manager, self.views, self.written = manager, {}, {}
        for group in native.pool_group_descs:
            self.views[int(group.pool_group_index)] = [
                convert_to_torch_tensor(
                    TensorWrapper(
                        int(pool.base_address),
                        torch.uint8,
                        [int(group.num_slots), int(pool.slot_bytes)],
                    )
                )
                for pool in group.pools
            ]
        self.pool_group = [int(i) for i in native.get_life_cycle_pool_group_indices(CacheLevel(0))]
        state = getattr(manager, "ssm_layer_group_id", None)
        groups = range(len(self.pool_group))
        self.layer_groups = [g for g in groups if state is None or g != int(state)]
        self.generator = torch.Generator().manual_seed(seed)

    def _views(self, layer_group):
        return self.views[self.pool_group[layer_group]]

    def read(self, layer_group, slot):
        return torch.cat([view[slot] for view in self._views(layer_group)]).clone()

    def write(self, layer_group, slot, data):
        offset = 0
        for view in self._views(layer_group):
            view[slot] = data[offset : offset + view.shape[1]]
            offset += view.shape[1]

    def _random(self, num_bytes):
        # Finite FP8 values: the record codecs store the two NaN codes (0x7F, 0xFF) as 0.
        magnitude = torch.randint(
            0, 0x7F, (num_bytes,), generator=self.generator, dtype=torch.uint8
        )
        sign = torch.randint(0, 2, (num_bytes,), generator=self.generator, dtype=torch.uint8) << 7
        return (magnitude | sign).cuda()

    @staticmethod
    def slots(cache, layer_group):
        return [int(s) for s in cache.get_base_page_indices(layer_group)][: int(cache.num_blocks)]

    def fill(self, request_id, share_from=None):
        """Write random finite FP8 bytes into the request's level-0 blocks without known content."""
        cache = self.manager.kv_cache_map[request_id]
        reused = int(cache.num_committed_tokens) // int(self.manager.tokens_per_block)
        count = 0
        for group in self.layer_groups:
            for block, slot in enumerate(self.slots(cache, group)):
                key, shared = (request_id, group, block), (share_from, group, block)
                if key in self.written:
                    continue
                if share_from is not None and block < reused and shared in self.written:
                    self.written[key] = self.written[shared]
                elif slot >= 0:
                    size = sum(view.shape[1] for view in self._views(group))
                    self.written[key] = self._random(size)
                    self.write(group, slot, self.written[key])
                    count += 1
        torch.cuda.synchronize()
        return count

    def forget(self, request_id, first_block=0):
        for key in [k for k in self.written if k[0] == request_id and k[2] >= first_block]:
            del self.written[key]

    def check(self, request_id, blocks=None):
        """Count the known blocks: same / changed (level 0), low (gpu.lo), absent (no GPU page)."""
        torch.cuda.synchronize()
        cache = self.manager.kv_cache_map[request_id]
        where = block_levels(self.manager, cache)
        result = {"same": 0, "changed": 0, "low": 0, "absent": 0, "changed_by_group": {}}
        digest = hashlib.sha1()
        for (owner, group, block), data in sorted(self.written.items(), key=lambda item: item[0]):
            if owner != request_id or block >= len(where[group]):
                continue
            if blocks is not None and block >= blocks:
                continue
            if where[group][block] != "gpu.hi":
                result["low" if where[group][block] == "gpu.lo" else "absent"] += 1
                continue
            found = self.read(group, self.slots(cache, group)[block])
            digest.update(f"{group}:{block}:".encode() + found.cpu().numpy().tobytes())
            same = torch.equal(found, data)
            result["same" if same else "changed"] += 1
            if not same:
                result["changed_by_group"][group] = result["changed_by_group"].get(group, 0) + 1
        result["digest"] = digest.hexdigest()[:12]
        return result
