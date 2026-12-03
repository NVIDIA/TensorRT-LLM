# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The last decision point of a request, for a level method the executor drives.

The executor frees a request that finished in a pass after the KV cache manager's update of that pass and
BEFORE the compression manager's step end of that pass (``py_executor.py``: the manager's update,
``_handle_responses`` -> ``_terminate_request`` -> ``resource_manager.free_resources``, then
``resource_manager.update_resources``). So ``on_step_end`` never shows a request in the pass it ends in, and
a request that ends in the pass that prefilled it (one generated token) is never shown with committed blocks.
A policy the manager drives itself (the engineering spelling: ``kv_cache_config.level_mix.mode`` / ``policy``)
has its step end right after the manager's commits, so the two spellings of one method did not do the same
thing: found on Kimi K3 (first N / last N: 431 blocks moved against 2,444 on the same load).

What makes them equal: when the executor frees a request that FINISHED, the level method is delivered
``on_request_last_step(request, step)`` while the request's KV cache is still open
(``LevelMethodExposure.free_resources``), with the ``StepInfo`` that pass's step end gets; the default body is
that step end for the one request. Shown here on the real manager classes, with the real method objects and
the calls in the executor's order:

- the four classes (``DSACacheManagerV2``, ``DeepseekV4CacheManager``, ``KimiK3HybridCacheManager``, the plain
  ``KVCacheManagerV2``), first N / last N, a request that ends in the pass that prefilled it and one that ends
  a few passes later: the blocks in gpu.lo when the KV cache is closed are the same under both drives;
- the three methods that ship and a method of an outside author that only overrides ``on_step_end``;
- under memory pressure with a host level: filler requests of one generated token are lowered before they
  leave the GPU; they leave as low pages by a plain copy, their kept first / last blocks as high pages; nothing
  is decoded; the conversation's cached blocks are reused in its next turn;
- who gets no last step: a request that failed, timed out, or is freed without having finished (one that
  was cancelled gets it: it ends where a finished one ends and its blocks stay in the reuse tree); a
  request that is not running for the level API (suspended; handed over to another server); a dummy request;
  a policy the manager drives itself; nothing configured.
"""

import json
import os
from types import SimpleNamespace
from typing import Literal

import pytest
import test_level_mix_compat_common as C
import torch
from pydantic import Field
from test_level_mix_compat_common import clean_switch, needs_gpu  # noqa: F401  (clean_switch: autouse here too)

import tensorrt_llm  # noqa: F401  (registers torch.ops.trtllm)
from tensorrt_llm._torch.kv_cache_compression.level_method import LevelMethodExposure, StepInfo
from tensorrt_llm._torch.kv_cache_compression.level_policy import KvLevelPolicy
from tensorrt_llm._torch.kv_cache_compression.level_policy.level_api import GPU_HI, GPU_LO, request_id_of
from tensorrt_llm._torch.pyexecutor._util import create_kv_cache_compression_manager
from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_switch
from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_wiring as wiring
from tensorrt_llm._torch.pyexecutor.kv_cache.level_mix import LevelMixFacts
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
from tensorrt_llm.bindings.executor import FinishReason
from tensorrt_llm.llmapi.llm_args import (
    AgeOutLevelConfig,
    FirstLastNLevelConfig,
    KvLevelMethodConfig,
    LeastRecentlySelectedLevelConfig,
)

#: Blocks of the prompt of a scenario, per family (DeepSeek-V4's test manager holds 8 blocks of 128 tokens).
PROMPT_BLOCKS = {"glm52": 12, "dsv4": 6, "dense": 12, "k3": 12}
SHARES = {"gpu_lo_fraction": 0.5}
LEVEL = {name: index for index, name in enumerate(("gpu.hi", "gpu.lo", "host.hi", "host.lo"))}


# ---- managers: the method named in kv_cache_compression_config (the executor drives it) against the engineering
#      spelling (the manager drives the policy) ---------------------------------------------------------------------


def _first_last_n(family):
    kept = C.FAMILIES[family].kept
    return FirstLastNLevelConfig(first_n=kept, last_n=kept)


def _from_mains_factory(config):
    """A method object of main's factory for a config class of main's union."""
    return lambda engine, kv_cache_config: create_kv_cache_compression_manager(
        config, model_engine=engine, kv_cache_config=kv_cache_config
    )


def build_with_method(family, make_method, drive="executor", shares=SHARES, kv=None, **overrides):
    """A family's manager built the way the executor's builder builds it for a level method named in
    ``kv_cache_compression_config`` with ``kv_cache_config.level_mix`` = the shares (``KvCacheCreator``: one
    object is asked what its class declares, the layout derived from it is exported, the object handed to the
    manager carries the family's codec provider).

    ``drive="executor"``: main's bind of the object the manager was built with: the executor's resource cycle
    drives it (``C.method_of(manager)``). ``drive="manager"``: that object is never bound; a second object of
    the class is bound by hand, which the manager's own driver drives (``LevelHooks.drive_step``, the driver of
    today's spelling). Either way the object that decides is ``manager._last_step_method``.
    """
    fam = C.FAMILIES[family]
    kv_cache_config = C.kv_config(fam, "method", level_mix=shares, **(kv or {}))
    C.reset_switch()
    engine, more = C._engine(), {}
    if fam.name == "k3":
        more = dict(attn_backend_cls="TrtllmAttention", chunked_prefill=True)
        engine = SimpleNamespace(
            mapping=SimpleNamespace(has_cp_helix=lambda: False),
            spec_config=None,
            model=SimpleNamespace(model_config=C._k3_model_config(None, None)),
        )
    declared = make_method(engine, kv_cache_config)  # asked what its class declares; never bound
    level_mix_switch.apply_level_mix_config(kv_cache_config, reset=True, method=declared)
    assert level_mix_switch.level_mix_enabled()
    facts = LevelMixFacts(
        kv_cache_config=kv_cache_config,
        kv_dtype=fam.dtype,
        attn_backend="TRTLLM",
        compression_config=declared.config,
        **more,
    )
    effective = wiring.export_effective_level_mix(kv_cache_config, fam.cls, facts, method=declared)
    assert level_mix_switch.level_mix_enabled(), effective
    provider = fam.cls.create_level_mix_codec_provider(effective.low_format, engine, kv_cache_config)
    if provider is not None:
        provider.level_mix_attn_backend = "TRTLLM"
    handed = make_method(engine, kv_cache_config)
    if handed.codec_provider is None:
        handed.codec_provider = provider
    manager = C._construct(fam, kv_cache_config, handed, overrides)
    try:
        if drive == "executor":
            handed.bind_kv_cache_managers(manager)
            assert handed.executor_driven and handed.kv is not None, type(manager).__name__
            manager._compat_method = handed  # C.prefill / C.method_of: the resource cycle's object
            manager._last_step_method = handed
        else:
            policy = make_method(engine, kv_cache_config)
            policy.bind_kv_cache_managers(manager)
            assert not policy.executor_driven and policy.kv is not None, type(manager).__name__
            manager._last_step_method = policy
    except BaseException:
        manager.shutdown()
        raise
    return manager


def build_engineering_spelling(family, kv=None):
    """First N / last N in the engineering spelling (``level_mix: {mode: first_last_n, policy: {...}}``, no
    ``kv_cache_compression_config``): the manager's runtime creates the policy and drives it."""
    manager = C.build(family, "first_last_n", kv=kv)
    assert C.method_of(manager) is None and manager._level_mix_mover.policy is not None
    manager._last_step_method = manager._level_mix_mover.policy
    return manager


class Bytes:
    """Known bytes in the pages of requests, and the check that every block holds them where it is.

    On the DSA class the rows of BOTH GPU levels are compared (the pages of gpu.lo through the reader's own
    gather, against the record codec's round trip of what was written); on the other classes the bytes of the
    blocks in gpu.hi are compared and the blocks in gpu.lo are counted."""

    def __init__(self, manager, family, seed):
        self.manager = manager
        self.dsa = self.generic = None
        if family == "glm52":
            from test_level_mix_capacity import _Pages

            self.dsa = _Pages(manager, seed)
        else:
            self.generic = C.Pages(manager, seed)

    def fill(self, request_id, share_from=None):
        if self.dsa is not None:
            self.dsa.write_new_blocks(request_id, share_from)
            torch.cuda.synchronize()
        else:
            self.generic.fill(request_id, share_from=share_from)

    def check(self, request_id):
        cache = self.manager.kv_cache_map[request_id]
        if self.dsa is not None:
            _, low = self.dsa.check([request_id], int(cache.num_blocks))  # every row of both levels
            return {"rows_compared": "gpu.hi and gpu.lo", "low": int((low[0] >= 0).sum())}
        result = self.generic.check(request_id)
        assert result["changed"] == 0, result
        return {"rows_compared": "gpu.hi", "same": result["same"], "low": result["low"], "digest": result["digest"]}


# ---- the executor's order of calls ------------------------------------------------------------------------------


def _free(manager, one, pages=None):
    """``_handle_responses`` -> ``_terminate_request`` -> ``ResourceManager.free_resources``: main frees the
    compression manager first, then the KV cache manager closes the cache. Returns where the request's blocks
    are when the cache is closed (and what the byte check saw)."""
    method = C.method_of(manager)
    if method is not None:
        method.free_resources(one)
    torch.cuda.synchronize()
    cache = manager.kv_cache_map[one.py_request_id]
    where = {"levels": C.block_levels(manager, cache), "committed_tokens": int(cache.num_committed_tokens)}
    if pages is not None:
        where["bytes"] = pages.check(one.py_request_id)
    manager.free_resources(one)
    return where


def prefill_pass(manager, one, pages=None, ends=False):
    """One executor pass that prefills the whole prompt of ``one`` and samples its first token. ``ends``: the
    request finishes with that token (it ends in the pass that prefilled it)."""
    method = C.method_of(manager)
    C.prefill(manager, one)  # the scheduler's side; the method's prepare_resources
    batch = C.context_batch([one])  # the scheduled batch of the pass (the request's last prefill chunk)
    if pages is not None:
        pages.fill(one.py_request_id)  # the forward
    one.move_to_next_context_chunk()  # _update_request_states
    C.start_generation(one)  # _update_requests: the first sampled token
    one.py_decoding_iter = 1
    if ends:
        one.finish_by(FinishReason.LENGTH, 0)
    manager.update_context_resources(batch)  # the commits; a policy the manager drives has its step end here
    where = _free(manager, one, pages) if ends else None
    if method is not None:
        method.update_resources(batch)  # the step end of the pass: a request that ended is closed by now
    torch.cuda.synchronize()
    return where


def generation_pass(manager, one, pages=None, ends=False):
    """One executor pass with one generation step of ``one``. ``ends``: the request finishes with its token."""
    method = C.method_of(manager)
    assert manager.try_allocate_generation(one)
    batch = C.generation_batch([one])
    if method is not None:
        method.prepare_resources(batch)
    if pages is not None:
        pages.fill(one.py_request_id)
    one.add_new_token(11, 0)
    one.py_decoding_iter += 1
    if ends:
        one.finish_by(FinishReason.LENGTH, 0)
    metadata = SimpleNamespace()
    manager.update_resources(batch, metadata)
    where = _free(manager, one, pages) if ends else None
    if method is not None:
        method.update_resources(batch, metadata)
    torch.cuda.synchronize()
    return where


def run_request(manager, one, generation_passes, pages=None):
    """A request's whole life in the executor's order: the prefill pass, then ``generation_passes`` generation
    passes; it finishes in its last pass. Returns where its blocks are when its KV cache is closed."""
    where = prefill_pass(manager, one, pages, ends=generation_passes == 0)
    for step in range(generation_passes):
        where = generation_pass(manager, one, pages, ends=step == generation_passes - 1)
    return where


def _moved_by_cause(manager, group=None):
    """Pages that changed level so far: ``{(from, to, cause): pages}``, of one layer group or of all."""
    moved = {}
    for src, dst, layer_group, cause, pages in manager.impl.get_level_counters()["moved"]:
        if int(pages) and (group is None or int(layer_group) == int(group)):
            key = (int(src), int(dst), str(cause).rsplit(".", 1)[-1])
            moved[key] = moved.get(key, 0) + int(pages)
    return moved


def _conversions(manager, group):
    """Pages of one layer group converted so far, by operation (ENCODE_LOW, DECODE_LOW, RAW_COPY, ...)."""
    pages = manager.impl.migration_op_pages(int(group))
    return {str(name).rsplit(".", 1)[-1]: int(count) for name, count in pages.items()}


def _low_blocks(where, manager):
    """Per layer group that is read in gpu.lo: the blocks of the request that were in gpu.lo."""
    return {
        group: [block for block, level in enumerate(levels) if level == "gpu.lo"]
        for group, levels in where["levels"].items()
        if manager.impl.is_read_in_place_layer_group(group)
    }


def _record(name, entry):
    """Keep what a scenario saw, for the table of the task's note (only under the task's launcher)."""
    out = os.environ.get("LL_OUT")
    if out:
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, name), "a") as handle:
            handle.write(json.dumps(entry, default=str) + "\n")
    print("LAST_STEP " + json.dumps(entry, default=str))


# ---- (1) the four classes: both drives end with the same blocks in gpu.lo ---------------------------------------

SCENARIOS = {
    # name: (tokens taken off the prompt's last block, generation passes after the prefill pass)
    "ends in the pass that prefilled it": (0, 0),
    # The prompt is two tokens short of a full block, so the second generation pass completes a block and one
    # more block of the prompt leaves the kept tail in the request's LAST pass.
    "ends two passes later": (2, 2),
}


def _one_drive(family, drive, short, generation_passes, seed):
    manager = (
        build_engineering_spelling(family)
        if drive == "manager"
        else build_with_method(family, _from_mains_factory(_first_last_n(family)))
    )
    try:
        fam = C.FAMILIES[family]
        assert C.levels(manager)[:2] == ("gpu.hi", "gpu.lo"), C.levels(manager)
        pages = Bytes(manager, family, seed)
        tokens = C.prompt(family, PROMPT_BLOCKS[family])
        one = C.request(1, tokens[: len(tokens) - short], max_new_tokens=1 + generation_passes)
        where = run_request(manager, one, generation_passes, pages)
        method = manager._last_step_method
        return {
            "class": type(manager).__name__,
            "method_class": type(method).__name__,
            "driver": "executor" if getattr(method, "executor_driven", False) else "manager",
            "block_tokens": fam.block,
            "prompt_tokens": len(tokens) - short,
            "committed_tokens": where["committed_tokens"],
            "levels": where["levels"],
            "low": _low_blocks(where, manager),
            "bytes": where["bytes"],
            "moved": {f"{src}->{dst} {cause}": count for (src, dst, cause), count in _moved_by_cause(manager).items()},
            "last_steps": getattr(method, "last_steps", None),
        }
    finally:
        manager.shutdown()
        C.reset_switch()


@needs_gpu
@pytest.mark.parametrize("family", list(C.FAMILY_NAMES))
@pytest.mark.parametrize("scenario", list(SCENARIOS))
def test_both_drives_end_with_the_same_blocks_in_gpu_lo(family, scenario):
    """First N / last N on a real manager class, one request in the executor's order of calls: named in
    ``kv_cache_compression_config`` (the executor drives the method) and in the engineering spelling (the
    manager drives the policy) the request's blocks are at the same levels when its KV cache is closed, and
    every block holds the bytes that were written (gpu.lo: the codec's round trip of them)."""
    short, generation_passes = SCENARIOS[scenario]
    seen = {drive: _one_drive(family, drive, short, generation_passes, 20261271) for drive in ("manager", "executor")}
    by_manager, by_executor = seen["manager"], seen["executor"]
    _record(
        "four-classes.jsonl",
        {
            "family": family,
            "class": by_manager["class"],
            "scenario": scenario,
            "prompt_tokens": by_manager["prompt_tokens"],
            "block_tokens": by_manager["block_tokens"],
            "committed_tokens": {drive: one["committed_tokens"] for drive, one in seen.items()},
            "low": {drive: one["low"] for drive, one in seen.items()},
            "moved": {drive: one["moved"] for drive, one in seen.items()},
            "bytes": {drive: one["bytes"] for drive, one in seen.items()},
            "last_steps": by_executor["last_steps"],
            "same_blocks_in_gpu_lo": by_manager["low"] == by_executor["low"],
            "overlay": os.environ.get("LL_OVERLAY"),
        },
    )
    assert by_manager["driver"] == "manager" and by_executor["driver"] == "executor"
    assert by_manager["method_class"] == by_executor["method_class"] == "FirstLastNPolicy"
    # The policy the manager drives moved blocks: the scenario means something.
    assert any(by_manager["low"].values()), by_manager["low"]
    assert by_executor["low"] == by_manager["low"]
    assert by_executor["levels"] == by_manager["levels"]
    assert by_executor["committed_tokens"] == by_manager["committed_tokens"]
    assert by_executor["bytes"] == by_manager["bytes"]
    assert by_executor["last_steps"] == 1


# ---- the three methods that ship, and a method of an outside author ----------------------------------------------


class _OutsideConfig(KvLevelMethodConfig):
    """The config class of a method that is not in main's union."""

    algorithm: Literal["test_outside_method"] = Field(default="test_outside_method")


class OnlyStepEnd(KvLevelPolicy):
    """A method as an outside author writes it from the guide: it declares gpu.lo and its one cell and
    overrides ``on_step_end`` only. Every committed full block but the first and the newest goes to gpu.lo."""

    requires_levels = (GPU_LO,)
    requires_transfers = ((GPU_HI, GPU_LO),)
    kernel_reads = (GPU_HI, GPU_LO)
    default_lo_fraction = {"gpu": 0.5}

    def __init__(self, config=None, **kwargs):
        super().__init__(config if config is not None else _OutsideConfig(), **kwargs)
        self.steps = []

    def on_step_end(self, requests, step=None, **kwargs):
        self.steps.append((step.kind, step.index, [request_id_of(request) for request in requests]))
        per_block = int(self.kv.tokens_per_block)
        want = {}
        for request in requests:
            end = (self.committed_tokens(request) - int(self.kv.rewind_tail_tokens)) // per_block - 1
            level = self.kv.blocks(request).level
            blocks = [block for block in range(1, min(end, len(level))) if int(level[block]) == 0]
            if blocks:
                want[request_id_of(request)] = blocks
        if want:
            self.kv.transfer(want, GPU_LO)


METHODS = {
    "first_last_n": lambda: _from_mains_factory(FirstLastNLevelConfig(first_n=64, last_n=64)),
    # Every generation step is a round while requests hold anything in gpu.hi; three blocks per round.
    "least_recently_selected": lambda: _from_mains_factory(
        LeastRecentlySelectedLevelConfig(
            hot_fraction=0.0, period=1, sample_period=1, max_blocks_per_round=3, protect_first_n=64, protect_last_n=64
        )
    ),
    "age_out": lambda: _from_mains_factory(AgeOutLevelConfig(max_age_steps=1)),
    "an outside author's method": lambda: (lambda engine, kv_cache_config: OnlyStepEnd()),
}
#: Generation passes of the request that ends later (each method has moved, or left, different blocks by then).
LATER = 3


@needs_gpu
@pytest.mark.parametrize("name", list(METHODS))
def test_every_method_gets_the_last_step(name):
    """Each method on the real ``DSACacheManagerV2``, the same object class under both drivers (the executor's
    resource cycle; the manager's own driver), two requests in the executor's order: one that ends in the pass
    that prefilled it, one that ends ``LATER`` generation passes later. The blocks in gpu.lo when each KV cache
    is closed are the same, every row holds what was written, and the executor-driven object got one last
    step per request without overriding anything for it (``least_recently_selected`` decides in main's
    ``on_generation_step_end`` and does its part of that round in its own ``on_request_last_step``)."""
    seen = {}
    for drive in ("manager", "executor"):
        manager = build_with_method("glm52", METHODS[name](), drive=drive)
        try:
            method = manager._last_step_method
            assert method.executor_driven == (drive == "executor")
            pages = Bytes(manager, "glm52", 20261272)
            ends_at_once = C.request(1, C.prompt("glm52", 12, seed=1000), max_new_tokens=1)
            first = run_request(manager, ends_at_once, 0, pages)
            # Two tokens short of a full block: the second generation pass completes a block.
            later = C.request(2, C.prompt("glm52", 12, seed=50000)[:-2], max_new_tokens=1 + LATER)
            second = run_request(manager, later, LATER, pages)
            seen[drive] = {
                "ends in the pass that prefilled it": (_low_blocks(first, manager), first["levels"], first["bytes"]),
                "ends later": (_low_blocks(second, manager), second["levels"], second["bytes"]),
                "moved": _moved_by_cause(manager).get((LEVEL["gpu.hi"], LEVEL["gpu.lo"], "ALGORITHM"), 0),
                "last_steps": getattr(method, "last_steps", None),
                "steps": list(method.steps) if isinstance(method, OnlyStepEnd) else [],
            }
        finally:
            manager.shutdown()
            C.reset_switch()
    _record(
        "methods.jsonl",
        {
            "method": name,
            "low": {drive: {key: one[key][0] for key in list(one)[:2]} for drive, one in seen.items()},
            "moved_by_algorithm": {drive: one["moved"] for drive, one in seen.items()},
            "last_steps": seen["executor"]["last_steps"],
            "overlay": os.environ.get("LL_OVERLAY"),
        },
    )
    assert seen["executor"]["last_steps"] == 2 and seen["manager"]["last_steps"] == 0
    if name == "an outside author's method":
        # The class knows nothing of the executor's order: the last step of each request arrived as a step
        # end for that one request, with the index of the pass's own step end.
        steps = seen["executor"]["steps"]
        assert [(kind, requests) for kind, _index, requests in steps] == [
            ("context", [1]),  # request 1: its last step (it ended in the pass that prefilled it)
            ("context", []),  # the step end of that pass: the request is closed
            ("context", [2]),  # request 2: the step end of its prefill pass
            ("generation", [2]),
            ("generation", [2]),
            ("generation", [2]),  # its last step
            ("generation", []),  # the step end of its last pass
        ]
        assert [index for _kind, index, _requests in steps] == [1, 1, 2, 3, 4, 5, 5]
    for scenario in ("ends in the pass that prefilled it", "ends later"):
        assert seen["executor"][scenario] == seen["manager"][scenario], scenario
    assert seen["executor"]["moved"] == seen["manager"]["moved"]
    if name != "age_out":
        # (Age out moves a block more than one pass after it was committed: a request that ends in the pass
        # that prefilled it has no block that old, under either driver.)
        at_once = seen["executor"]["ends in the pass that prefilled it"][0]
        # (The hot / cold method moves blocks of generation requests: a request that never was one keeps its.)
        assert any(at_once.values()) or name == "least_recently_selected"
    assert any(seen["executor"]["ends later"][0].values()), name


# ---- memory pressure with a host level: fillers are lowered before they leave the GPU ----------------------------


@needs_gpu
def test_fillers_of_one_generated_token_are_lowered_before_they_leave_the_gpu():
    """Four levels (gpu.hi, gpu.lo, host.hi, host.lo), first N / last N named in ``kv_cache_compression_config``.
    A conversation's first turn ends; filler requests of ONE generated token each (they end in the pass that
    prefilled them) push its pages off the GPU. Each filler's blocks outside its first / last N are in gpu.lo
    when its KV cache is closed, so they leave the GPU as low pages by a plain copy (gpu.lo -> host.lo); only
    the kept first / last blocks leave as high pages (gpu.hi -> host.hi); nothing is decoded and nothing is
    dropped. The conversation's next turn reuses its cached blocks, which hold what was written.

    Without the last step the fillers' whole prompts left gpu.hi in high precision, filled host.hi, and the
    conversation's blocks (the oldest there) were dropped: its next turn reused nothing."""
    from test_cold_page_window_levels import _tree

    kv = {"max_tokens": 8192, "host_cache_size": 18 << 20}
    manager = build_with_method("glm52", _from_mains_factory(FirstLastNLevelConfig(first_n=64, last_n=64)), kv=kv)
    try:
        assert C.levels(manager) == ("gpu.hi", "gpu.lo", "host.hi", "host.lo")
        method = C.method_of(manager)
        native = manager.impl
        pages = Bytes(manager, "glm52", 20261273)
        group = pages.dsa.group
        block = C.FAMILIES["glm52"].block
        hi, lo, host_hi, host_lo = (LEVEL[name] for name in ("gpu.hi", "gpu.lo", "host.hi", "host.lo"))

        # Turn 0 of the conversation: 20 blocks of prompt, three generation passes, it finishes.
        prompt = C.prompt("glm52", 20, seed=1000)
        turn0 = C.request(1, prompt, max_new_tokens=4)
        where = run_request(manager, turn0, 3, pages)
        kept_of_turn0 = [index for index, level in enumerate(where["levels"][group]) if level == "gpu.hi"]
        assert _low_blocks(where, manager)[group] == list(range(2, 18)) and kept_of_turn0[:2] == [0, 1]

        # Fillers of one generated token until every block of the conversation's prompt has left the GPU.
        fillers, filler_blocks = 0, 12
        while True:
            matched, tree = _tree(manager, prompt, group)
            assert matched == len(prompt), "a block of the conversation was dropped"
            if all(int(level) >= host_hi for level in tree["level"][: len(prompt) // block]):
                break
            assert fillers < 120, f"{fillers} fillers did not push the conversation off the GPU"
            filler_prompt = C.prompt("glm52", filler_blocks, seed=100000 * (fillers + 1))
            filler = C.request(100 + fillers, filler_prompt, max_new_tokens=1)
            ended = run_request(manager, filler, 0, pages)
            # (384 - 64) // 32 = 10: blocks 2 to 9 are outside the first 64 and the last 64 tokens.
            assert _low_blocks(ended, manager)[group] == list(range(2, 10)), (fillers, ended["levels"][group])
            pages.dsa.forget_from(100 + fillers, 0)
            fillers += 1
        moved = _moved_by_cause(manager, group)
        ops = _conversions(manager, group)
        dropped = C.dropped(manager)
        kept_blocks = 4 * fillers + len(kept_of_turn0)
        lowered_blocks = 8 * fillers + 16
        _record(
            "pressure.jsonl",
            {
                "fillers": fillers,
                "moved": {f"{src}->{dst} {cause}": count for (src, dst, cause), count in moved.items()},
                "conversions": ops,
                "dropped": dropped,
                "last_steps": method.last_steps,
                "kept_blocks": kept_blocks,
                "lowered_blocks": lowered_blocks,
                "overlay": os.environ.get("LL_OVERLAY"),
            },
        )
        assert method.last_steps == 1 + fillers
        # Every block outside a request's first / last N was lowered by the ALGORITHM, each exactly once.
        assert moved[hi, lo, "ALGORITHM"] == lowered_blocks == ops["ENCODE_LOW"]
        # Memory pressure took only the kept blocks out of gpu.hi (as they are), and the lowered blocks out of
        # gpu.lo (a plain copy); it never moved a page between the two GPU levels or changed a precision.
        assert 0 < moved[hi, host_hi, "PRESSURE"] <= kept_blocks
        assert 0 < moved[lo, host_lo, "PRESSURE"] <= lowered_blocks
        for src, dst, cause in moved:
            assert (src, dst, cause) in {(hi, lo, "ALGORITHM"), (hi, host_hi, "PRESSURE"), (lo, host_lo, "PRESSURE")}
        assert ops["DECODE_LOW"] == 0 and sum(dropped) == 0, (ops, dropped)
        matched, tree = _tree(manager, prompt, group)
        assert tree["level"][:20].tolist() == [host_hi, host_hi] + [host_lo] * 16 + [host_hi, host_hi]

        # Turn 1 of the conversation reuses the cached blocks of turn 0.
        turn1 = C.request(2, prompt + [7000 + token for token in range(2 * block)], max_new_tokens=1)
        cache = C.prefill(manager, turn1)
        reused = int(cache.num_committed_tokens)
        assert reused >= len(prompt), reused
        returned = _moved_by_cause(manager, group)
        # The lowered blocks came back into gpu.lo as they are, the kept ones into gpu.hi; nothing was decoded.
        assert returned.get((host_lo, lo, "RETURN"), 0) == 16 and returned.get((host_hi, hi, "RETURN"), 0) >= 4
        assert _conversions(manager, group)["DECODE_LOW"] == 0
        levels = C.block_levels(manager, cache, group)
        assert levels[:20] == ["gpu.hi"] * 2 + ["gpu.lo"] * 16 + ["gpu.hi"] * 2
        batch = C.context_batch([turn1])
        pages.fill(2, share_from=1)
        checked = pages.check(2)  # every reused row, in both GPU levels
        assert checked["low"] == 16
        turn1.move_to_next_context_chunk()
        C.start_generation(turn1)
        turn1.py_decoding_iter = 1
        turn1.finish_by(FinishReason.LENGTH, 0)
        manager.update_context_resources(batch)
        _free(manager, turn1, pages)
        method.update_resources(batch)
        assert sum(C.dropped(manager)) == 0
    finally:
        manager.shutdown()
        C.reset_switch()


# ---- who gets the last step, and what it is delivered ------------------------------------------------------------


class Recording(KvLevelPolicy):
    """Declares nothing; records the hooks of the executor's cycle that may decide about blocks."""

    def __init__(self, config=None, **kwargs):
        super().__init__(config if config is not None else _OutsideConfig(), **kwargs)
        self.calls = []

    def on_request_last_step(self, request, step=None, **kwargs):
        self.calls.append(("on_request_last_step", request_id_of(request), step))
        super().on_request_last_step(request, step)

    def on_step_end(self, requests, step=None, **kwargs):
        self.calls.append(("on_step_end", [request_id_of(request) for request in requests], step))
        super().on_step_end(requests, step)

    def on_blocks_committed(self, request, first_block, last_block, **kwargs):
        self.calls.append(("on_blocks_committed", request_id_of(request), (first_block, last_block)))

    def on_request_finish(self, request, **kwargs):
        self.calls.append(("on_request_finish", request_id_of(request), None))
        super().on_request_finish(request)

    def forget_request(self, request_id):
        self.calls.append(("forget_request", request_id, None))
        super().forget_request(request_id)

    def names(self):
        return [name for name, _who, _what in self.calls]


def _recording_manager(drive="executor"):
    """The real ``DSACacheManagerV2`` on main's levels (the method declares none) with a recording method.
    ``drive="executor"``: the manager is built with the object (main's hand-over) and main's bind makes the
    executor's cycle its driver; ``drive="manager"``: the object is bound by hand to a manager that was built
    without it, which then drives it itself."""
    fam = C.FAMILIES["glm52"]
    kv_cache_config = C.kv_config(fam, "method", level_mix=None)
    C.reset_switch()
    method = Recording()
    level_mix_switch.apply_level_mix_config(kv_cache_config, reset=True, method=method)
    assert not level_mix_switch.level_mix_enabled()  # a method without a low level runs on main's levels
    manager = C._construct(fam, kv_cache_config, method if drive == "executor" else None, {})
    try:
        method.bind_kv_cache_managers(manager)
        assert method.executor_driven == (drive == "executor") and method.kv is not None
    except BaseException:
        manager.shutdown()
        raise
    if drive == "executor":
        manager._compat_method = method
    manager._last_step_method = method
    return manager, method


@needs_gpu
def test_what_a_finished_request_is_delivered_and_who_gets_no_last_step():
    """The delivery record of the end of a request on the real manager: a request that finished gets
    ``on_request_last_step`` (while its KV cache is open, with the ``StepInfo`` of the pass), whose default is
    a step end for it; then main's ``on_request_finish``; then the manager's notes. So does a request that was
    cancelled. A request that failed, timed out, or is freed without having finished, a suspended one and a
    dummy get main's hook only."""
    manager, method = _recording_manager()
    try:
        # A request that ends in the pass that prefilled it.
        one = C.request(1, C.prompt("glm52", 6), max_new_tokens=1)
        C.prefill(manager, one)
        batch = C.context_batch([one])
        one.move_to_next_context_chunk()
        C.start_generation(one)
        one.py_decoding_iter = 1
        one.finish_by(FinishReason.LENGTH, 0)
        manager.update_context_resources(batch)
        del method.calls[:]
        method.free_resources(one)
        assert method.names() == ["on_request_last_step", "on_step_end", "on_blocks_committed", "on_request_finish"]
        last_step = method.calls[0][2]
        assert isinstance(last_step, StepInfo) and method.calls[1][2] is last_step and method.calls[1][1] == [1]
        # The blocks the pass committed are seen here for the first time.
        assert method.calls[2][1] == 1 and method.calls[2][2][0] == 0 and method.calls[2][2][1] >= 4
        assert (last_step.kind, last_step.index, last_step.attn_metadata) == ("context", 1, None)
        assert [r.py_request_id for r in last_step.scheduled_batch.context_requests] == [1]
        assert last_step.scheduled_batch.generation_requests == []
        assert method.last_steps == 1
        del method.calls[:]
        manager.free_resources(one)
        assert method.names() == ["forget_request"]
        del method.calls[:]
        method.update_resources(batch)  # the step end of the pass: the same index, nobody running
        assert [(name, who, step.index) for name, who, step in method.calls] == [("on_step_end", [], 1)]

        # A request that ends in a generation pass: the last step says so.
        two = C.request(2, C.prompt("glm52", 6, seed=9000), max_new_tokens=3)
        prefill_pass(manager, two)
        generation_pass(manager, two)
        assert manager.try_allocate_generation(two)
        two.add_new_token(11, 0)
        two.py_decoding_iter += 1
        two.finish_by(FinishReason.END_ID, 0)
        batch = C.generation_batch([two])
        manager.update_resources(batch, SimpleNamespace())
        del method.calls[:]
        method.free_resources(two)
        assert method.names()[:2] == ["on_request_last_step", "on_step_end"]
        assert method.names()[-1] == "on_request_finish"
        last_step = method.calls[0][2]
        assert (last_step.kind, last_step.index) == ("generation", 4)
        assert [r.py_request_id for r in last_step.scheduled_batch.generation_requests] == [2]
        manager.free_resources(two)
        method.update_resources(batch, SimpleNamespace())
        assert method.last_steps == 2

        def prefilled(request_id, seed):
            request = C.request(request_id, C.prompt("glm52", 6, seed=seed), max_new_tokens=8)
            prefill_pass(manager, request)
            return request

        def freed(request):
            del method.calls[:]
            method.free_resources(request)
            names = method.names()
            manager.free_resources(request)
            return names

        # Cancelled (the executor: finish_by_reason(CANCELLED)): it ends where a finished request ends and its
        # blocks stay in the reuse tree, so it gets its last decision point too (a policy the manager drives
        # has decided about them by then: the two spellings of a method must agree).
        cancelled = prefilled(3, 20000)
        cancelled.finish_by_reason(FinishReason.CANCELLED)
        assert cancelled.is_generation_complete_state and not cancelled.is_finished_without_error
        assert cancelled.is_finished_due_to_cancellation
        assert freed(cancelled) == ["on_request_last_step", "on_step_end", "on_request_finish"]
        assert method.last_steps == 3
        # Failed (the executor's _handle_errors: the state without a finish reason).
        failed = prefilled(4, 30000)
        failed.state = LlmRequestState.GENERATION_COMPLETE
        assert freed(failed) == ["on_request_finish"]
        # Timed out.
        timed_out = prefilled(5, 40000)
        timed_out.finish_by(FinishReason.TIMED_OUT, 0)
        assert freed(timed_out) == ["on_request_finish"]
        # Freed without having finished (a pause under memory pressure, a recompute).
        paused = prefilled(6, 50000)
        assert freed(paused) == ["on_request_finish"]
        # Finished, but not running for the level API: its KV cache was suspended. (Disaggregated serving
        # makes ``is_running`` False from the snapshot of a hand-over until its end: the same condition.)
        suspended = prefilled(7, 60000)
        suspended.finish_by(FinishReason.LENGTH, 0)
        manager.suspend_request(suspended)
        assert not method.kv.is_running(suspended)
        assert freed(suspended) == ["on_request_finish"]
        # A dummy request (the executor's warm-up).
        dummy = C.request(8, C.prompt("glm52", 2, seed=70000), max_new_tokens=1)
        dummy.is_dummy_request = True
        C.prefill(manager, dummy)
        batch = C.context_batch([dummy])
        dummy.move_to_next_context_chunk()
        dummy.finish_by(FinishReason.LENGTH, 0)
        manager.update_context_resources(batch)
        assert freed(dummy) == ["on_request_finish"]
        assert method.last_steps == 3  # the two that finished and the one that was cancelled
        method.shutdown()
    finally:
        manager.shutdown()
        C.reset_switch()


@needs_gpu
def test_a_request_in_hand_over_gets_no_last_step():
    """Disaggregated serving: from the snapshot of a hand-over until the request ends, its blocks stay in the
    level the snapshot saw them in (``disaggregation/resource/levels.py: begin_handover``; the level API then
    says the request is not running). So it gets no last step, also when it finishes normally: nothing of it
    is lowered, where the same request without a hand-over has its blocks outside the first / last N lowered."""
    from tensorrt_llm._torch.disaggregation.resource import levels as handover

    manager = build_with_method("glm52", _from_mains_factory(FirstLastNLevelConfig(first_n=64, last_n=64)))
    try:
        method = C.method_of(manager)
        pages = Bytes(manager, "glm52", 20261274)
        group = pages.dsa.group
        free = C.request(1, C.prompt("glm52", 12, seed=1000), max_new_tokens=1)
        assert _low_blocks(run_request(manager, free, 0, pages), manager)[group] == list(range(2, 10))
        assert method.last_steps == 1
        # The same pass for a request whose hand-over starts after the manager's update of the pass.
        held = C.request(2, C.prompt("glm52", 12, seed=50000), max_new_tokens=1)
        C.prefill(manager, held)
        batch = C.context_batch([held])
        pages.fill(2)
        held.move_to_next_context_chunk()
        C.start_generation(held)
        held.py_decoding_iter = 1
        held.finish_by(FinishReason.LENGTH, 0)
        manager.update_context_resources(batch)
        handover.begin_handover(manager, 2)
        assert not method.kv.is_running(held)
        where = _free(manager, held, pages)
        method.update_resources(batch)
        assert _low_blocks(where, manager)[group] == [] and set(where["levels"][group]) == {"gpu.hi"}
        assert method.last_steps == 1
        assert not manager._level_mix_handover  # the hold ended with the request
    finally:
        manager.shutdown()
        C.reset_switch()


@needs_gpu
def test_a_policy_the_manager_drives_and_nothing_configured_are_unchanged():
    """A policy the manager drives itself is never delivered a last step: its step end comes right after the
    manager's commits, and the closing of the KV cache is its ``on_request_finish``. With nothing configured
    no object exists that could be delivered anything."""
    manager, policy = _recording_manager(drive="manager")
    try:
        assert not policy.executor_driven
        one = C.request(1, C.prompt("glm52", 6), max_new_tokens=1)
        where = run_request(manager, one, 0)
        assert where["committed_tokens"] == 6 * C.FAMILIES["glm52"].block
        assert "on_request_last_step" not in policy.names() and policy.last_steps == 0
        # The step end of the manager's context update saw the commits; the close forgot the request once.
        assert policy.names() == ["on_step_end", "on_blocks_committed", "on_request_finish", "forget_request"]
    finally:
        manager.shutdown()
        C.reset_switch()
    plain = C.build("glm52", "nothing")
    try:
        assert C.method_of(plain) is None and plain._level_method is None and plain._level_hooks is None
        one = C.request(1, C.prompt("glm52", 6), max_new_tokens=1)
        where = run_request(plain, one, 0)
        assert where["committed_tokens"] == 6 * C.FAMILIES["glm52"].block
        assert set(where["levels"][0]) == {"gpu.hi"}
    finally:
        plain.shutdown()
        C.reset_switch()


class _FakeApi:
    """What the gate of the last step asks of the level API."""

    def __init__(self, running=True):
        self.running = running

    def is_running(self, request):
        return self.running


def _fake_request(**fields):
    fields.setdefault("py_request_id", 1)
    fields.setdefault("is_dummy_request", False)
    fields.setdefault("is_generation_complete_state", True)
    fields.setdefault("is_finished_without_error", True)
    return SimpleNamespace(**fields)


def test_the_gate_of_the_last_step():
    """No GPU: which requests ``LevelMethodExposure.free_resources`` gives a last step, the ``StepInfo`` it
    builds, and that an unbound method does nothing."""

    class Steps(KvLevelPolicy):
        def __init__(self):
            super().__init__(_OutsideConfig())
            self.seen = []

        def on_step_end(self, requests, step=None, **kwargs):
            self.seen.append(([request.py_request_id for request in requests], step))

    assert LevelMethodExposure.on_request_last_step is not KvLevelPolicy.on_request_last_step  # documented twice
    unbound = Steps()
    unbound.free_resources(_fake_request())
    assert unbound.seen == [] and unbound.last_steps == 0

    method = Steps()
    method.kv = _FakeApi()
    method.executor_driven = True
    method.free_resources(_fake_request())
    assert [who for who, _step in method.seen] == [[1]] and method.last_steps == 1
    step = method.seen[0][1]
    assert (step.index, step.kind, step.attn_metadata) == (1, "context", None)
    # A request that sampled more than once ended in a generation pass.
    method.free_resources(_fake_request(py_request_id=2, py_decoding_iter=5))
    assert method.seen[-1][1].kind == "generation" and method.seen[-1][0] == [2]
    assert [r.py_request_id for r in method.seen[-1][1].scheduled_batch.generation_requests] == [2]
    for fields in (
        {"is_finished_without_error": False},  # timed out, failed (not cancelled either)
        {"is_generation_complete_state": False},  # freed without having finished
        {"is_dummy_request": True},
        {"is_dummy": True},
    ):
        before = len(method.seen)
        method.free_resources(_fake_request(**fields))
        assert len(method.seen) == before, fields
    method.kv = _FakeApi(running=False)  # suspended, or being handed over to another server
    method.free_resources(_fake_request())
    assert len(method.seen) == 2 and method.last_steps == 2
    assert method.driver_stats()["executor_free_calls"] == 7
