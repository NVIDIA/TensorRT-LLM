# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The last fixes of the cache levels before the code freeze, one section per fix.

1. THE DEFAULT SHARES OF A METHOD LET THE LONGEST REQUEST IN. A level method named in
   ``kv_cache_compression_config`` without ``kv_cache_config.level_mix`` computes its shares itself: first the
   longest request the configuration allows must fit gpu.hi by itself. That must hold for the pages gpu.hi really
   has once the shares were turned into slots (pages rounded up, the tokens every allocation adds, the reader's
   scratch slots), for every method, on the real manager classes; when the GPU KV budget cannot give that request
   and a gpu.lo, ONE warning says so; and every line of the start-up log names the number that is true.
2. THE SWITCH VARIABLE IS NOT LEFT IN THE PROCESS. A configuration is exported into ``TRTLLM_KV_LEVEL_MIX`` (the
   only variable the cache levels write) while its managers live. When the last of them is shut down the variable
   is what it was before: a later manager, or a process started then, with nothing configured is main.
3. NO PAGE MOVES WHERE THE DESIGN SAYS NONE MAY. For a method the executor drives, blocks move at the decision
   points (``on_step_end``, ``on_blocks_committed``, main's ``on_context_step_end`` / ``on_generation_step_end``,
   ``on_request_last_step``); every other hook is a note: a move asked there is answered NOT_ALLOWED with one
   warning that names the hook. The calls that write on pages and move none (``set_pressure_target``,
   ``set_retention``, ``set_move_lock``) stay allowed in every hook.
4. THE COLD-PAGE WINDOW (main's ``mixed_precision_first_n`` / ``last_n`` of cold-page compression, through the
   levels). Its default split of the host is sized for requests that can be admitted; a request suspended before
   the step end of the pass that prefilled it keeps only its head and tail; a request that shares a prefix
   takes no mark away that another request needs; the window that ends where a request's blocks were last
   committed stays kept (a later request resumes there: main brings exactly those blocks back in high
   precision); both window fields 0 is the plain cold page, also on GLM-5.2's and DeepSeek-V4's classes.
5. TWO REPORTS. What the levels add to statistics, metrics and events has ONE guard, "a hardware holds both
   precisions": with one precision per hardware the created event counts every level as main does. And where
   a hardware does hold both, the cold view of the iteration statistics has one row per cache level below the
   GPU with that level's own slot size: gpu.lo is not cold storage, and host and disk levels of different page
   sizes are not summed under one slot size.
6. ONE WARNING. A level below the GPU exists but gpu.hi has no level its pages go to under memory pressure
   (first N / last N with a host that holds low precision only): every page pressure pushes out of gpu.hi is
   dropped and nothing of its prompt can be reused. That follows from "memory pressure never changes precision"
   and stays; the start-up says it once, with what to configure to keep those pages.
8. THE LAST LOOK, three small things (the item the orchestrator added from the last look's verification): a
   request that was CANCELLED gets its last decision point too, so the two spellings of a method leave its
   blocks at the same levels and the cold-page window keeps only its head and tail; the batch of a last step
   is the executor's batch type; an empty override declines the last look.
"""

import collections
import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import test_cold_page_window_levels as W
import test_level_mix_compat_common as C
import torch
from test_level_method_last_step import _from_mains_factory, _OutsideConfig, build_with_method
from test_level_mix_compat_common import clean_switch, needs_gpu  # noqa: F401  (clean_switch: autouse here too)
from test_level_method_interface import _built_by_hand
from test_level_mix_capacity import (
    BLOCK,
    _chunked_provider,
    _context_batch,
    _generation_batch,
    _Pages,
    _request,
    _scheduler,
    _start_generation,
)

import tensorrt_llm  # noqa: F401  (registers torch.ops.trtllm)
from tensorrt_llm._torch.kv_cache_compression.level_policy import FirstLastNPolicy, KvLevelPolicy
from tensorrt_llm._torch.kv_cache_compression.level_policy.level_api import GPU_HI, GPU_LO
from tensorrt_llm._torch.kv_cache_compression.cold_page.cold_page import ColdPage
from tensorrt_llm._torch.kv_cache_compression.level_method import NOTE_HOOKS
from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_api, level_mix_switch
from tensorrt_llm._torch.pyexecutor.kv_cache_stats import append_kv_cache_iteration_stats
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
from tensorrt_llm.bindings.executor import FinishReason
from tensorrt_llm.llmapi.llm_args import (
    AgeOutLevelConfig,
    ColdPageQuantizationCompressionConfig,
    FirstLastNLevelConfig,
    KvCacheConfig,
    LeastRecentlySelectedLevelConfig,
)
from tensorrt_llm.runtime import kv_cache_manager_v2 as native_kv


class _Log:
    """The lines the package's logger was asked to write (it does not propagate to ``logging``)."""

    def __init__(self):
        self.lines = []

    @property
    def text(self):
        return "\n".join(self.lines)

    def clear(self):
        del self.lines[:]

    def having(self, words):
        return [line for line in self.lines if words in line]


@pytest.fixture
def log(monkeypatch):
    from tensorrt_llm.logger import logger

    captured = _Log()
    monkeypatch.setattr(logger, "info", lambda message, *args, **kwargs: captured.lines.append(str(message)))
    monkeypatch.setattr(
        logger, "warning", lambda message, *args, **kwargs: captured.lines.append("WARNING " + str(message))
    )
    return captured


# ---- 1. the default shares of a method and the longest request -------------------------------------------------------

#: The methods that ship with a low GPU level, as main's factory builds them from their config classes.
METHODS = {
    "first_last_n": lambda family: FirstLastNLevelConfig(
        first_n=C.FAMILIES[family].kept, last_n=C.FAMILIES[family].kept
    ),
    "age_out": lambda family: AgeOutLevelConfig(max_age_steps=1),
    "least_recently_selected": lambda family: LeastRecentlySelectedLevelConfig(),
}
#: (family, GPU KV budget in tokens, max_seq_len): both target manager classes and Kimi K3's, budgets from "the
#: longest request is a small part" to "the longest request is the whole budget".
GRID = [
    ("glm52", 16384, 2048),  # the verifier's case: gpu.hi was built with 56 pages = 1,792 tokens
    ("glm52", 16384, 1024),
    ("glm52", 16384, 8192),
    ("glm52", 4096, 2048),
    ("glm52", 4096, 4096),  # the whole budget: it cannot hold that request and a gpu.lo
    ("glm52", 65536, 2048),
    ("glm52", 65536, 16384),
    ("dsv4", 8192, 1024),
    ("dsv4", 8192, 512),
    ("dsv4", 32768, 1024),
    ("dsv4", 4096, 1024),
    ("k3", 12288, 1024),
    ("k3", 12288, 2048),
    ("k3", 24576, 2048),
]
#: The low format of a family's manager when the user gives none of the shares: Kimi K3's dense layers take the
#: lossless page format by name (the lane's recipe); the two target classes their own record format.
ONLY_THE_FORMAT = {"k3": {"low_format": "raw"}}


def _methods_of(family):
    # The selection of sparse attention exists on the two sparse classes only.
    return [name for name in METHODS if name != "least_recently_selected" or family in ("glm52", "dsv4")]


def _shares(manager):
    return {row["level"]: (row["share"], row["source"]) for row in manager._level_mix_rules["shares"]}


def _admits(manager, family, tokens, request_id):
    """Whether a request of ``tokens`` tokens (its prompt and 16 generated ones) is admitted and its prompt
    allocated in one chunk, the scheduler's way; the request is ended again."""
    one = C.request(request_id, [1000 + token for token in range(tokens - 16)], max_new_tokens=16)
    refusal = manager.level_mix_refusal(one)
    try:
        C.prefill(manager, one)
        allocated = True
    except AssertionError:
        allocated = False
    if one.py_request_id in manager.kv_cache_map:
        C.end(manager, one)
    return refusal is None and allocated


def _built_alone(family, method, budget, max_seq_len):
    """The family's manager with nothing configured, then with the method ALONE (no share written)."""
    kv = dict(max_tokens=budget, host_cache_size=0)
    plain = C.build(family, "nothing", kv=kv, max_seq_len=max_seq_len)
    try:
        mains_longest = int(plain.max_seq_len)
        mains_slots = C.slots(plain)
        mains_admits = _admits(plain, family, mains_longest, 1)
    finally:
        plain.shutdown()
    C.reset_switch()
    manager = build_with_method(
        family,
        _from_mains_factory(METHODS[method](family)),
        shares=ONLY_THE_FORMAT.get(family),
        kv=kv,
        max_seq_len=max_seq_len,
    )
    return SimpleNamespace(longest=mains_longest, slots=mains_slots, admits=mains_admits), manager


@needs_gpu
@pytest.mark.parametrize("family,budget,max_seq_len", GRID)
def test_a_methods_default_shares_let_the_longest_request_in(family, budget, max_seq_len, log):
    """Every shipped method alone, over a grid of GPU KV budgets and ``max_seq_len``: gpu.hi as it was BUILT
    holds the longest request the configuration allows (what the manager serves with nothing configured), such
    a request is admitted and allocated, and the start-up log names that number; or, when the budget cannot
    hold that request and a gpu.lo, gpu.lo has the least default share and one warning says what the longest
    request is now."""
    assert mains_admits_the_longest(family, budget, max_seq_len)
    for method in _methods_of(family):
        log.clear()
        main, manager = _built_alone(family, method, budget, max_seq_len)
        try:
            where = (family, method, budget, max_seq_len)
            shares = _shares(manager)
            assert shares[GPU_LO][1] == f"default of {method}", (where, shares)
            assert shares[GPU_HI][0] == pytest.approx(1 - shares[GPU_LO][0])
            limit = manager.level_mix_request_limit()
            # Every line that names the longest request names the one number that is true.
            assert f"Level-mix shares: the longest request (prompt and generated tokens) is {limit} tokens" in log.text
            assert f"the longest request (prompt and generated tokens) is {limit} tokens" in "\n".join(
                log.having("Level-mix admission: ")
            )
            # gpu.hi holds what main serves with nothing configured; only when the budget cannot give that request
            # and a gpu.lo does gpu.lo have the least default share and the longest request shorten.
            lets_in, least = limit >= main.longest, shares[GPU_LO][0] == pytest.approx(0.1)
            assert lets_in or least, (
                f"{where}: gpu.hi holds {limit} tokens of one request, main serves {main.longest}, and gpu.lo has "
                f"{shares[GPU_LO][0]} of the GPU KV budget: the default shares do not let the longest request in "
                "although the budget can give it and a gpu.lo"
            )
            assert _admits(manager, family, main.longest if lets_in else limit, 2), where
            # No line claims bytes for the longest request that the built level does not have.
            assert not log.having("must fit gpu.hi by itself and takes")
            # What the manager keeps of the check against its built pools, and its ONE line: the request the
            # configuration allows fits, or ONE warning says that it cannot and what the longest request is now.
            fit = manager._level_mix_default_fit
            said = log.having("Level-mix default shares: ")
            assert len(said) == 1, (where, said)
            assert fit["longest_request_held"] == limit, (where, fit)
            assert shares[GPU_LO][0] <= fit["planned_gpu_lo_share"] + 1e-5
            cannot = log.having("cannot hold the longest request the configuration allows")
            if fit["fits"]:
                assert lets_in and not cannot and not said[0].startswith("WARNING"), (where, said)
                assert limit == fit["longest_request_asked"], (where, fit)
                assert f"({limit} tokens: max_seq_len = {max_seq_len}" in said[0]
            else:
                assert least and cannot == said and said[0].startswith("WARNING Level-mix default shares: "), said
                assert f"and the longest request is {limit} tokens" in said[0]
                assert limit < fit["longest_request_asked"], (where, fit)
            # A request one block longer than the limit is refused directly, as before.
            longer = C.request(3, [7] * (limit + C.FAMILIES[family].block - 16), max_new_tokens=16)
            assert manager.level_mix_refusal(longer) is not None
        finally:
            method_object = C.method_of(manager)
            if method_object is not None:
                method_object.shutdown()
            manager.shutdown()
            C.reset_switch()


def mains_admits_the_longest(family, budget, max_seq_len):
    """The reference of the grid: with nothing configured the manager serves a request of its ``max_seq_len``."""
    plain = C.build(family, "nothing", kv=dict(max_tokens=budget, host_cache_size=0), max_seq_len=max_seq_len)
    try:
        return _admits(plain, family, int(plain.max_seq_len), 1)
    finally:
        plain.shutdown()
        C.reset_switch()


@needs_gpu
def test_the_verifiers_case_of_the_longest_request(log):
    """``DSACacheManagerV2``, a budget of 16,384 tokens, ``max_seq_len`` 2,048, first N / last N alone: gpu.hi
    holds at least 2,048 tokens, a request of 2,016 + 16 tokens is allocated (as with nothing configured and
    with a pinned share), and no line of the log says 1,792."""
    main, manager = _built_alone("glm52", "first_last_n", 16384, 2048)
    try:
        assert main.longest == 2048 and main.admits
        hi_slots = C.slots(manager)[0][0]
        assert hi_slots * C.FAMILIES["glm52"].block >= 2048, hi_slots
        assert manager.level_mix_request_limit() == 2048
        assert _admits(manager, "glm52", 2016 + 16, 2)
        assert "is 1792 tokens" not in log.text  # (the one line that names 1,792 says what was built first)
        fit = manager._level_mix_default_fit
        assert fit["fits"] and fit["rebuilds"] >= 1 and fit["gpu_lo_share"] < fit["planned_gpu_lo_share"]
        (said,) = log.having("Level-mix default shares: ")
        assert f"gpu.lo's default share is {fit['gpu_lo_share']:.4f} of the GPU KV budget, not the planned" in said
    finally:
        C.method_of(manager).shutdown()
        manager.shutdown()


@needs_gpu
def test_the_reader_scratch_slots_are_part_of_the_longest_request(monkeypatch, log):
    """Read through the ``direct`` connection the DSA reader takes scratch slots from the level-0 pool, and the
    longest request is sized beside them: the default shares still let the configuration's longest request in."""
    monkeypatch.setenv("TRTLLM_KV_LEVEL_MIX_READ", "direct")
    main, manager = _built_alone("glm52", "first_last_n", 16384, 2048)
    try:
        mover = manager._level_mix_mover
        assert mover.reader.read_mode == "direct" and mover.level0_scratch_slots >= 1
        assert manager.level_mix_request_limit() == 2048 == main.longest
        assert manager._level_mix_default_fit["fits"]
        assert _admits(manager, "glm52", 2048, 2)
    finally:
        C.method_of(manager).shutdown()
        manager.shutdown()


class Quarter(KvLevelPolicy):
    """A method of an outside author that states a fixed default share and no rule of its own."""

    requires_levels = (GPU_LO,)
    requires_transfers = ((GPU_HI, GPU_LO),)
    kernel_reads = (GPU_HI, GPU_LO)
    default_lo_fraction = {"gpu": 0.75}


@needs_gpu
def test_a_fixed_default_of_an_outside_method_and_a_pinned_share(log):
    """The base class's rule is every method's: a fixed default (0.75 here) is kept where it leaves gpu.hi the
    longest request and lowered where it does not. A share the user wrote is never touched: the longest request
    is then what that share leaves, as before."""
    outside = lambda engine, kv_cache_config: Quarter(_OutsideConfig(), model_engine=engine)  # noqa: E731
    default = "default of test_outside_method"
    # 2,048 of 65,536 tokens: a quarter of the budget holds it.
    manager = build_with_method("glm52", outside, shares=None, kv=dict(max_tokens=65536, host_cache_size=0))
    try:
        assert _shares(manager)[GPU_LO] == (0.75, default)
        assert manager.level_mix_request_limit() == 2048 and manager._level_mix_default_fit["rebuilds"] == 0
    finally:
        C.method_of(manager).shutdown()
        manager.shutdown()
    C.reset_switch()
    # 2,048 of 4,096 tokens: a quarter does not; gpu.lo takes what that request leaves.
    manager = build_with_method("glm52", outside, shares=None, kv=dict(max_tokens=4096, host_cache_size=0))
    try:
        share, source = _shares(manager)[GPU_LO]
        assert source == default and 0.1 <= share < 0.5
        assert manager.level_mix_request_limit() == 2048
    finally:
        C.method_of(manager).shutdown()
        manager.shutdown()
    C.reset_switch()
    # Pinned by the user: built as written, whatever it leaves.
    log.clear()
    manager = build_with_method(
        "glm52", outside, shares={"gpu_lo_fraction": 0.75}, kv=dict(max_tokens=4096, host_cache_size=0)
    )
    try:
        assert _shares(manager)[GPU_LO] == (0.75, "given")
        assert manager.level_mix_request_limit() < 2048
        assert getattr(manager, "_level_mix_default_fit", None) is None
        assert not log.having("Level-mix default shares: ")
    finally:
        C.method_of(manager).shutdown()
        manager.shutdown()


# ---- 2. the switch variable is not left in the process ---------------------------------------------------------------

ENV = level_mix_switch.LEVEL_MIX_ENV


def _plain_manager(family="glm52"):
    """A manager with NOTHING configured, built without the executor's "new executor" reset: what a later LLM
    of the same process gets from whatever the process still carries."""
    fam = C.FAMILIES[family]
    return C._construct(fam, C.kv_config(fam, "nothing", host_cache_size=0), None, {})


def _is_main(manager):
    """No level, no method, no hook: the manager main builds."""
    native = manager.impl
    return (
        C.levels(manager) == ("gpu.hi",)
        and not native.has_level_table
        and native.read_in_place_level is None
        and manager._level_mix is None
        and manager._level_plan is None
        and manager._level_mix_effective is None
        and manager._level_method is None
        and manager._level_mix_mover is None
        and manager._level_hooks is None
        and manager.level_mix_request_limit() is None
    )


def _method_manager(family="glm52", **kv):
    kept = C.FAMILIES[family].kept
    return build_with_method(
        family, _from_mains_factory(FirstLastNLevelConfig(first_n=kept, last_n=kept)), kv=dict(host_cache_size=0, **kv)
    )


def _shut_down(manager):
    method = C.method_of(manager)
    if method is not None:
        method.shutdown()
    manager.shutdown()


def _child_sees():
    """What a process started now inherits of the switch."""
    code = "import os; print(repr(os.environ.get(%r)))" % ENV
    return subprocess.run([sys.executable, "-c", code], stdout=subprocess.PIPE, universal_newlines=True).stdout.strip()


@needs_gpu
def test_the_switch_is_gone_when_the_managers_of_a_level_method_are_shut_down():
    """Build with a method, shut down, build plain: the variable is exported while the method's manager lives and
    is not in the process afterwards; the plain manager built then (without any reset) is main, and so is what a
    process started then inherits."""
    assert ENV not in os.environ
    with_method = _method_manager()
    try:
        assert os.environ.get(ENV) == "first_last_n:64:64" and level_mix_switch.switch_is_from_config()
        assert level_mix_api.level_hooks_active()
        assert C.levels(with_method) == ("gpu.hi", "gpu.lo")
    finally:
        _shut_down(with_method)
    assert ENV not in os.environ, f"{ENV}={os.environ.get(ENV)!r} is left in the process after the shutdown"
    assert not level_mix_switch.level_mix_enabled() and not level_mix_api.level_hooks_active()
    assert _child_sees() == "None"
    plain = _plain_manager()
    try:
        assert _is_main(plain)
        assert ENV not in os.environ
    finally:
        plain.shutdown()


@needs_gpu
def test_a_plain_manager_stays_plain_beside_a_level_method_in_both_orders():
    """Two live managers of one process, one with a level method and one with nothing configured, built in either
    order and shut down in either order: the plain one is main all the time (no level, no method, no hook; a
    request runs as on main), and the variable is gone when the manager with the method is."""
    for plain_first in (True, False):
        for plain_closed_first in (True, False):
            assert ENV not in os.environ
            if plain_first:
                plain = _plain_manager()
                with_method = _method_manager()
            else:
                with_method = _method_manager()
                plain = _plain_manager()
            try:
                assert os.environ.get(ENV) == "first_last_n:64:64"
                assert _is_main(plain), (plain_first, plain_closed_first)
                assert C.levels(with_method) == ("gpu.hi", "gpu.lo") and C.method_of(with_method).kv is not None
                # A request on the plain manager: prefilled, generating, ended; nothing of the levels is created.
                one = C.request(1, C.prompt("glm52", 6), max_new_tokens=8)
                C.run_prompt(plain, one)
                C.start_generation(one)
                C.generate(plain, one, 3)
                C.end(plain, one)
                assert _is_main(plain)
                # And the method's manager moves blocks of its own request meanwhile.
                other = C.request(2, C.prompt("glm52", 12, seed=5000), max_new_tokens=8)
                C.run_prompt(with_method, other)
                C.start_generation(other)
                C.generate(with_method, other, 3)
                assert with_method._level_mix_mover.pages_moved > 0
                C.end(with_method, other)
            finally:
                if plain_closed_first:
                    plain.shutdown()
                    assert os.environ.get(ENV) == "first_last_n:64:64"  # the method's manager still lives
                    _shut_down(with_method)
                else:
                    _shut_down(with_method)
                    assert ENV not in os.environ
                    assert _is_main(plain)
                    plain.shutdown()
            assert ENV not in os.environ and not level_mix_api.level_hooks_active()


@needs_gpu
def test_the_users_own_variable_is_what_it_was(monkeypatch):
    """The variable the USER set is not the process's to remove: it is the same after the managers it turned on
    were shut down, also where a model family's narrower setting had replaced it meanwhile."""
    monkeypatch.setenv(ENV, "first_last_n:64:64")
    manager = C.build("glm52", "nothing", kv=dict(host_cache_size=0))  # the variable alone turns the levels on
    try:
        assert C.levels(manager) == ("gpu.hi", "gpu.lo") and not level_mix_switch.switch_is_from_config()
    finally:
        manager.shutdown()
    assert os.environ.get(ENV) == "first_last_n:64:64"


def test_release_exported_switch_takes_back_exactly_what_the_process_wrote(monkeypatch):
    """The function behind it, without a GPU: an exported value is removed; a narrowed user value is put back; a
    value the process did not write is left alone."""
    monkeypatch.delenv(ENV, raising=False)
    level_mix_switch.apply_level_mix_config(None, reset=True)
    # Exported from a configuration, then narrowed for the model family.
    level_mix_switch.export_effective_setting("first_last_n:64:64")
    assert os.environ[ENV] == "first_last_n:64:64" and level_mix_switch.switch_is_from_config()
    level_mix_switch.export_effective_setting("cold_page_host")
    level_mix_switch.release_exported_switch()
    assert ENV not in os.environ and not level_mix_switch.switch_is_from_config()
    level_mix_switch.release_exported_switch()  # nothing to take back: nothing happens
    assert ENV not in os.environ
    # The user's variable, narrowed while a manager ran.
    monkeypatch.setenv(ENV, "cold_page")
    level_mix_switch.export_effective_setting("cold_page_host")
    assert os.environ[ENV] == "cold_page_host"
    level_mix_switch.release_exported_switch()
    assert os.environ[ENV] == "cold_page"
    # The user's variable, untouched: left alone; and one the user changed after an export is not removed.
    level_mix_switch.release_exported_switch()
    assert os.environ[ENV] == "cold_page"
    monkeypatch.delenv(ENV)
    level_mix_switch.export_effective_setting("first_last_n:8:8")
    monkeypatch.setenv(ENV, "off")
    level_mix_switch.release_exported_switch()
    assert os.environ[ENV] == "off"


# ---- 3. no page moves where the design says none may ------------------------------------------------------------------

#: The hooks of the executor's cycle (FRAMEWORK 5.2): the decision points, where blocks may move ...
DECISION_POINTS = (
    "on_step_end",
    "on_blocks_committed",
    "on_context_step_end",
    "on_generation_step_end",
    "on_request_last_step",
)
#: ... and main's three hooks that are no decision point.
MAINS_NOTES = ("on_request_init", "on_generation_step_begin", "on_request_finish")


class AsksInEveryHook(KvLevelPolicy):
    """A method that asks, from EVERY hook the executor's cycle delivers, for the move of one committed block of
    a running request that still sits in gpu.hi (never its first block or its newest ones), and sets and
    clears a move lock on that request's first block in the same hook (a call that writes and moves nothing)."""

    requires_levels = (GPU_LO,)
    requires_transfers = ((GPU_HI, GPU_LO),)
    kernel_reads = (GPU_HI, GPU_LO)

    def __init__(self, config=None, **kwargs):
        super().__init__(config if config is not None else _OutsideConfig(), **kwargs)
        self.known = {}
        self.answers = collections.defaultdict(list)  # hook -> the answers of its transfers
        self.hints = collections.Counter()  # hook -> move locks that were set (and cleared again)

    def _ask(self, hook):
        per_block = int(self.kv.tokens_per_block)
        for request_id in list(self.known):
            if not self.kv.is_running(request_id):
                continue
            end = (self.committed_tokens(request_id) - int(self.kv.rewind_tail_tokens)) // per_block - 1
            level = self.kv.blocks(request_id).level
            hot = [block for block in range(1, min(end, len(level))) if int(level[block]) == 0]
            if not hot:
                continue
            self.hints[hook] += self.kv.set_move_lock(request_id, [0], True)
            self.kv.set_move_lock(request_id, [0], False)
            self.answers[hook].append(self.kv.transfer({request_id: hot[:1]}, GPU_LO)[request_id][0].value)
            return

    def on_request_init(self, request, **kwargs):
        self.known[int(request.py_request_id)] = request
        self._ask("on_request_init")

    def on_generation_step_begin(self, scheduled_batch, **kwargs):
        self._ask("on_generation_step_begin")

    def on_step_end(self, requests, step=None, **kwargs):
        self._ask("on_step_end")
        super().on_step_end(requests, step, **kwargs)  # reports the new commits to on_blocks_committed

    def on_blocks_committed(self, request, first_block, last_block, **kwargs):
        self._ask("on_blocks_committed")

    def on_context_step_end(self, requests, **kwargs):
        self._ask("on_context_step_end")

    def on_generation_step_end(self, scheduled_batch, **kwargs):
        self._ask("on_generation_step_end")

    def on_request_last_step(self, request, step=None, **kwargs):
        self._ask("on_request_last_step")

    def on_request_finish(self, request, **kwargs):
        self._ask("on_request_finish")
        super().on_request_finish(request, **kwargs)

    def forget_request(self, request_id):
        self.known.pop(int(request_id), None)
        super().forget_request(request_id)


@needs_gpu
def test_only_the_decision_points_of_an_executor_driven_method_move_pages(log):
    """The real scheduler and the real manager, four levels, eight requests in flight together, prefilled in
    chunks. The method asks for a move from every hook of the executor's cycle. The five decision points move
    pages; ``on_request_init``,
    ``on_generation_step_begin`` and ``on_request_finish`` move none: every block is answered NOT_ALLOWED,
    with ONE warning per hook that names it, while a call that only writes (a move lock) is served there.
    Every block of every request holds what was written."""
    count = 8
    budget = 16 * BLOCK
    generated = 48
    kv = KvCacheConfig(
        max_tokens=8192, enable_block_reuse=True, host_cache_size=96 << 20,
        level_mix={"gpu_lo_fraction": 0.5, "host_lo_fraction": 0.5},
    )
    method = AsksInEveryHook()
    manager = _built_by_hand(
        kv, method, provider=_chunked_provider(), max_seq_len=2048, max_batch_size=count, max_num_tokens=budget
    )
    try:
        method.bind_kv_cache_managers(manager)
        assert method.executor_driven
        mover = manager._level_mix_mover
        assert mover.level_names == ("gpu.hi", "gpu.lo", "host.hi", "host.lo") and manager.can_evict
        pages = _Pages(manager, 20261257)
        scheduler = _scheduler(manager, count, budget)
        lengths = [30 * BLOCK + 7 * index + 5 for index in range(count)]
        requests = [
            _request(index + 1, [100000 * (index + 1) + token for token in range(length)], max_new_tokens=generated)
            for index, length in enumerate(lengths)
        ]
        max_blocks = -(-(max(lengths) + generated + 8) // BLOCK)
        active = list(requests)
        together = 0
        iterations = 0
        while active:
            iterations += 1
            assert iterations < 3000, [request.py_request_id for request in active]
            output = scheduler.schedule_request(active, set())  # admission, suspension and resume happen here
            assert not output.failed_requests and not output.recompute_paused_requests
            context, generation = list(output.context_requests), list(output.generation_requests)
            together = max(together, len(context) + len(generation))
            batch = _context_batch(context)
            for request in generation:
                batch.generation_requests.append(request)
            method.prepare_resources(batch)
            for request in context + generation:
                pages.write_new_blocks(request.py_request_id)  # the forward
            for request in context:
                request.move_to_next_context_chunk()
            manager.update_context_resources(_context_batch(context))
            for request in context:
                if request.context_remaining_length == 0:
                    _start_generation(request)
            for request in generation:
                request.add_new_token(11, 0)
            manager.update_resources(_generation_batch(generation))
            finished = [
                request for request in generation if request.max_beam_num_tokens - request.prompt_len > generated
            ]
            for request in finished:  # the executor frees finished requests before the step end
                pages.check([request.py_request_id], max_blocks)
                request.finish_by(FinishReason.LENGTH, 0)  # as the sampler finishes it: it gets its last step
                method.free_resources(request)
                manager.free_resources(request)
                active.remove(request)
            method.update_resources(batch)
            torch.cuda.synchronize()
        assert together > 1, together  # several requests in one pass
        answers = {hook: collections.Counter(found) for hook, found in method.answers.items()}
        # Every hook of the cycle was delivered and asked.
        assert set(answers) == set(DECISION_POINTS) | set(MAINS_NOTES), sorted(answers)
        # The decision points move pages ...
        for hook in DECISION_POINTS:
            assert answers[hook]["moved"] > 0, (hook, answers[hook])
        # ... main's three other hooks move none: NOT_ALLOWED, one warning that names the hook; a call that
        # only writes is served.
        for hook in MAINS_NOTES:
            assert set(answers[hook]) == {"not_allowed"}, (
                f"{hook} is no decision point (FRAMEWORK 5.2), yet a transfer asked from it was answered "
                f"{dict(answers[hook])}"
            )
            assert log.text.count(f"WARNING Level API: transfer was called from {hook}, which is a note") == 1, hook
            assert method.hints[hook] > 0, (hook, dict(method.hints))
        # Every page that became low was moved by a decision point, encoded once, and nothing was decoded.
        moved = sum(answers[hook]["moved"] for hook in DECISION_POINTS)
        state = mover.state()
        ops = state["migration_op_pages"]
        assert state["pages_moved"] == moved and ops["ENCODE_LOW"] == moved and ops["DECODE_LOW"] == 0, (moved, ops)
        assert method.kv.moves_refused_in_notes == sum(sum(answers[hook].values()) for hook in MAINS_NOTES)
        assert method.last_steps == count and state["policy_driver"] == "executor"
        # And the list of the notes names them.
        assert set(DECISION_POINTS).isdisjoint(NOTE_HOOKS) and set(MAINS_NOTES) <= set(NOTE_HOOKS)
    finally:
        manager.shutdown()


# ---- 4. the cold-page window ---------------------------------------------------------------------------------------

needs_marks = pytest.mark.skipif(
    not W.NATIVE_MARKS, reason="the installed native KV cache manager has no page pressure target (PAGE_PRESSURE)"
)
WINDOW = dict(mixed_precision_first_n=64, mixed_precision_last_n=64)  # two blocks of 32 tokens each
LEVEL_GPU, LEVEL_HOST_HI, LEVEL_HOST_LO = 0, 1, 2


def _mains_kept(history, num_blocks, first=64, last=64, block=BLOCK):
    """Main's own rule: the blocks its high layers do NOT release at this history (the native sliding-window
    rule of a window of ``last + 1`` tokens with ``first`` sink tokens)."""
    stale = native_kv.AttnLifeCycle.make(last + 1, first, block).get_stale_range(int(history), block)
    return sorted(set(range(num_blocks)) - set(range(int(stale.beg), int(stale.end))))


def _levels_of_pages(manager, request_id, group):
    return np.asarray(manager.kv_cache_map[request_id].get_page_info(int(group))["level"]).tolist()


def _dropped(manager, level, group):
    """Pages of one layer group dropped at a level so far (the native counters)."""
    return sum(
        int(pages)
        for at, layer_group, pages in manager.impl.get_level_counters()["dropped"]
        if int(at) == level and int(layer_group) == int(group)
    )


def _prompt_that_ends(manager, method, io, request_id, blocks):
    """A prompt of whole blocks whose request ends in the pass that prefilled it (the executor's order: the
    manager's update, the request is freed, then the compression manager's step end). Returns its tokens."""
    tokens = [100000 * request_id + token for token in range(blocks * BLOCK)]
    request = _request(request_id, tokens)
    W._prefill_chunk(manager, request, request.prompt_len)
    batch = _context_batch([request])
    method.prepare_resources(batch)
    io.write_new(request_id)
    request.move_to_next_context_chunk()
    manager.update_context_resources(batch)
    request.finish_by(FinishReason.LENGTH, 0)
    method.free_resources(request)
    manager.free_resources(request)
    method.update_resources(batch)
    torch.cuda.synchronize()
    return tokens


@needs_gpu
@needs_marks
def test_the_default_split_of_the_window_is_sized_for_requests_that_can_be_admitted(log):
    """ONLY main's two fields and the mode (no share), on a manager built for requests of 16,384 tokens whose
    gpu.hi holds 1,536. Prompts of 24 blocks (half of what gpu.hi admits), each keeping 4 of its blocks, fill
    3 / 4 of host.lo: no kept page is dropped from host.hi while host.lo still has room, and every prompt can
    be reused whole. That holds because the typical request the split is sized for is half of what gpu.hi
    admits, not half of ``max_seq_len``."""
    method = W._window_method()
    manager = W._built(W._kv(host_bytes=24 << 20), method, max_seq_len=16384)
    try:
        io = W._Io(manager, 20261258)
        group = io.group
        slots = [W._pages(manager, level, group) for level in range(3)]
        # A prompt of 24 blocks keeps blocks 0, 1 (the first 64 tokens) and 22, 23 (the last 64); 20 are
        # quantized. As many prompts as fill 3 / 4 of host.lo ...
        kept = _mains_kept(24 * BLOCK, 24)
        assert kept == [0, 1, 22, 23]
        count = (3 * slots[LEVEL_HOST_LO] // 4) // 20
        assert count >= 6, slots
        prompts = [_prompt_that_ends(manager, method, io, 100 + index, 24) for index in range(count)]
        # ... and three more push the last of them off the GPU.
        for index in range(3):
            _prompt_that_ends(manager, method, io, 900 + index, 24)
        in_use = [W._pages(manager, level, group, "in_use") for level in range(3)]
        assert _dropped(manager, LEVEL_HOST_HI, group) == 0, (
            f"{_dropped(manager, LEVEL_HOST_HI, group)} kept pages were dropped from host.hi (slots {slots}, in "
            f"use {in_use}) while host.lo had room: the default split is too small for the requests that run"
        )
        assert in_use[LEVEL_HOST_LO] < slots[LEVEL_HOST_LO]
        for tokens in prompts:
            matched, info = W._tree(manager, tokens, group)
            assert matched == 24 * BLOCK
            assert info["level"].tolist() == [LEVEL_HOST_HI if block in kept else LEVEL_HOST_LO for block in range(24)]
        # The split and what the log says of it.
        assert ColdPage.admitted_tokens(manager) == 1536
        typical = 1536 // 2
        default = method.high_share(BLOCK, typical)
        rows = {row["level"]: row for row in manager._level_plan.share_rows()}
        assert rows["host.hi"]["source"] == rows["host.lo"]["source"] == "default of quantization_for_cold_page"
        assert rows["host.hi"]["share"] == pytest.approx(default, abs=1e-5), rows
        # Sized for max_seq_len / 2 = 8,192 tokens it would be 4.6 % of the host.
        assert default == pytest.approx(0.4) and method.high_share(BLOCK, 16384 // 2) < 0.05
        (said,) = log.having("Cold-page window (first 64, last 64")
        assert f"sized for a typical request of {typical} tokens (half of the 1536 tokens gpu.hi holds" in said
    finally:
        manager.shutdown()


@needs_gpu
@needs_marks
def test_a_request_suspended_before_the_step_end_of_its_prefill_pass_keeps_its_head_and_tail():
    """The overlap loop: the scheduler of the next pass suspends a request whose prefill pass was launched and
    not yet updated (no step end of the method for it). Its blocks carry the marks of that pass's step begin:
    every block. The look at the suspension leaves main's kept set, and memory pressure then quantizes the
    rest."""
    method = W._window_method()
    manager = W._built(W._kv(), method)
    try:
        io = W._Io(manager, 20261259)
        group = io.group
        blocks = 24
        request = _request(1, list(range(5000, 5000 + (blocks - 1) * BLOCK + 7)), max_new_tokens=100)
        W._prefill_chunk(manager, request, request.prompt_len)  # the scheduler: create, allocate
        batch = _context_batch([request])
        method.prepare_resources(batch)  # the step begin of the pass: every block is the request's newest
        assert W._marks(manager, 1, group) == [LEVEL_HOST_HI] * blocks
        io.write_new(1)  # the forward is launched ...
        request.move_to_next_context_chunk()  # ... and the executor advances the request (_update_request_states)
        manager.suspend_request(request)  # the next pass's scheduler, before this pass's update is delivered
        kept = _mains_kept(request.prompt_len, blocks)
        assert kept == [0, 1, 21, 22, 23]
        assert W._marks(manager, 1, group) == [LEVEL_HOST_HI if block in kept else -1 for block in range(blocks)]
        W._fill(manager, method, io, 100, W._pages(manager, LEVEL_GPU, group) + blocks)
        assert _levels_of_pages(manager, 1, group) == [
            LEVEL_HOST_HI if block in kept else LEVEL_HOST_LO for block in range(blocks)
        ]
    finally:
        manager.shutdown()


@needs_gpu
@needs_marks
def test_a_request_that_shares_a_prefix_takes_no_mark_another_request_needs():
    """Request A (640 tokens and two generated ones) is suspended. Request B shares A's first 18 blocks,
    prefills 6 more and ends: its window moved past the shared blocks and its look clears their marks. Blocks
    16 and 17 are in A's last 100 tokens: the method puts their marks back, and under memory pressure every
    block of A's kept head and tail leaves the GPU as it is (main keeps them)."""
    method = W._window_method(first_n=40, last_n=100)
    manager = W._built(W._kv({"mode": "cold_page", "host_lo_fraction": 0.6}), method)
    try:
        io = W._Io(manager, 20261260)
        group = io.group
        prompt = list(range(5000, 5000 + 20 * BLOCK))
        a = _request(1, prompt, max_new_tokens=100)
        W._prefill_pass(manager, method, io, a)
        _start_generation(a)
        assert manager.try_allocate_generation(a)
        for _ in range(2):
            batch = _generation_batch([a])
            assert manager.try_allocate_generation(a)
            method.prepare_resources(batch)
            a.add_new_token(9, 0)
            io.write_new(1)
            manager.update_resources(batch, SimpleNamespace())
            method.update_resources(batch, SimpleNamespace())
        torch.cuda.synchronize()
        cache = manager.kv_cache_map[1]
        history = max(int(cache.history_length), int(cache.num_committed_tokens))
        blocks = int(cache.num_blocks)
        kept_a = _mains_kept(history, blocks, first=40, last=100)
        assert 16 in kept_a and 17 in kept_a, (history, kept_a)
        marks_a = [LEVEL_HOST_HI if block in kept_a else -1 for block in range(blocks)]
        assert W._marks(manager, 1, group) == marks_a
        manager.suspend_request(a)
        b = _request(2, prompt[: 18 * BLOCK] + list(range(70000, 70000 + 6 * BLOCK)))
        W._prefill_chunk(manager, b, b.prompt_len)
        batch = _context_batch([b])
        method.prepare_resources(batch)
        io.write_new(2, share_from=1)
        b.move_to_next_context_chunk()
        manager.update_context_resources(batch)
        b.finish_by(FinishReason.LENGTH, 0)
        method.free_resources(b)  # B's last look: its window is at its own end, blocks 2 to 19 are outside it
        manager.free_resources(b)
        method.update_resources(batch)
        assert W._marks(manager, 1, group) == marks_a, "B's look took marks away that A's tail needs"
        assert method.marks_restored >= 2
        W._fill(manager, method, io, 100, W._pages(manager, LEVEL_GPU, group) + blocks)
        levels = _levels_of_pages(manager, 1, group)
        assert [levels[block] for block in kept_a] == [LEVEL_HOST_HI] * len(kept_a), (kept_a, levels)
        assert LEVEL_HOST_LO in levels  # and the blocks outside A's window were quantized
    finally:
        manager.shutdown()


@needs_gpu
@needs_marks
def test_the_window_at_the_commit_point_stays_kept_on_a_manager_that_commits_at_snapshot_points():
    """Kimi K3's manager class commits a prompt at its snapshot point (the prompt end); what the request
    generates afterwards is not committed, and a later request resumes at that point. Main then brings back
    the first N and the last N tokens BEFORE that point in high precision. So the blocks of that window keep
    their mark while the request's own tail slides on with the generated tokens (before: only the head and one
    block of it were still marked when the request ended, 5 blocks where main keeps 9)."""
    family = "k3"
    block = C.FAMILIES[family].block
    config = ColdPageQuantizationCompressionConfig(mixed_precision_first_n=256, mixed_precision_last_n=256)
    manager = C.build(family, "cold_page", compression_config=config)
    try:
        method = C.method_of(manager)
        assert type(method) is ColdPage and C.levels(manager) == ("gpu.hi", "host.hi", "host.lo")
        group = method._marked_groups[0]
        tokens = C.prompt(family, 14, extra=7)  # 903 tokens: 14 full blocks and a block that is being written
        one = C.request(1, tokens, max_new_tokens=600)
        C.run_prompt(manager, one)
        cache = manager.kv_cache_map[1]
        assert int(cache.num_committed_tokens) == 903
        C.start_generation(one)
        C.generate(manager, one, 240)
        assert int(cache.num_committed_tokens) == 903 and int(cache.history_length) == 903 + 240
        blocks = int(cache.num_blocks)
        # Main's kept set where a later request resumes (903 tokens): the head and the window before that point.
        resume = _mains_kept(903, 15, first=256, last=256, block=block)
        assert resume == [0, 1, 2, 3, 10, 11, 12, 13, 14]
        # The request's own tail by now: the last 256 of 1,143 tokens.
        own_tail = [ordinal for ordinal in _mains_kept(903 + 240, blocks, first=256, last=256, block=block) if ordinal > 3]
        assert own_tail and min(own_tail) > 12
        marks = np.asarray(cache.get_page_info(group)["pressure_target"]).tolist()
        assert [ordinal for ordinal, mark in enumerate(marks) if mark == LEVEL_HOST_HI] == sorted(set(resume) | set(own_tail))
        one.finish_by(FinishReason.LENGTH, 0)
        C.end(manager, one)
        # What a later request finds in the reuse tree: 903 tokens, the head and the window before them marked.
        matched, info = W._tree(manager, tokens + [11] * 240, group)
        assert matched == 903
        marked = [ordinal for ordinal, mark in enumerate(info["pressure_target"].tolist()) if mark == LEVEL_HOST_HI]
        # (The tree's copy of the partial last block, block 14, starts without a mark: that is the native
        # manager's, see notes/last-fixes.md; every full block of main's kept set is marked.)
        assert marked in ([0, 1, 2, 3, 10, 11, 12, 13], resume), marked
    finally:
        method = C.method_of(manager)
        if method is not None:
            method.shutdown()
        manager.shutdown()


@needs_gpu
@pytest.mark.parametrize("family", ["glm52", "dsv4"])
def test_both_window_fields_zero_is_the_plain_cold_page(family):
    """``kv_cache_config.level_mix: {mode: cold_page}`` with main's cold-page configuration whose two window
    fields are 0 (and no other option), on GLM-5.2's and DeepSeek-V4's classes: the plain cold page of the
    levels (gpu.hi + host.lo, the family's own codec, no method object, no refusal), exactly what the mode
    alone builds. An option of main's NVFP4 codec stays refused there."""
    seen = {}
    for name, compression in (
        ("the mode alone", None),
        ("both fields 0", ColdPageQuantizationCompressionConfig()),
        ("both fields 0, written out", ColdPageQuantizationCompressionConfig(mixed_precision_first_n=0, mixed_precision_last_n=0)),
    ):
        manager = C.build(family, "cold_page", compression_config=compression)
        try:
            assert C.method_of(manager) is None and manager._level_method is None, name
            assert manager._level_mix_mover is not None and manager._level_mix_mover.policy is None
            seen[name] = (
                C.levels(manager),
                manager._level_plan.low_format,
                manager._level_plan.matrix.rows(),
                C.slots(manager),
                type(manager._level_mix_mover.manager).__name__,
            )
        finally:
            manager.shutdown()
        C.reset_switch()
    assert seen["the mode alone"][0] == ("gpu.hi", "host.lo")
    assert seen["both fields 0"] == seen["both fields 0, written out"] == seen["the mode alone"]
    with pytest.raises(ValueError, match="cannot be combined with kv_cache_compression_config"):
        C.build(family, "cold_page", compression_config=ColdPageQuantizationCompressionConfig(skip_rope_quantization=True))
    C.reset_switch()


# ---- 5. two reports --------------------------------------------------------------------------------------------------


def _created_event(manager):
    """``num_blocks_per_cache_level`` of the manager's created event, and main's count of it: every level's
    configured bytes over the bytes of one level-0 block."""
    manager.flush_iteration_events()
    created = {
        tuple(int(count) for count in event.data.num_blocks_per_cache_level)
        for event in manager.get_latest_events(0)
        if type(event.data).__name__ == "KVCacheCreatedData"
    }
    assert len(created) == 1, created  # (a manager may publish the event more than once: always the same)
    bytes_per_block = manager.get_cache_bytes_per_token() * manager.tokens_per_block
    mains = [int(tier.quota // bytes_per_block) for tier in manager.kv_cache_manager_py_config.cache_tiers]
    return list(created.pop()), mains


@needs_gpu
@pytest.mark.parametrize("family", ["glm52", "dsv4"])
def test_the_created_event_of_one_precision_per_hardware_is_mains(family, tmp_path):
    """Cold page offloading (gpu.hi + host.lo, and with a disk + disk.lo): the created event counts every level
    as main counts it, as before the levels existed. With both precisions on a hardware a low level is counted
    with its own page (and the event names its levels)."""
    events = dict(event_buffer_max_size=65536)
    sizes = dict(glm52=(1 << 20, 256 << 20), dsv4=(64 << 20, 3 << 30))[family]  # a small host, a disk below it
    disk = dict(events, host_cache_size=sizes[0], disk_cache_size=sizes[1], disk_cache_path=str(tmp_path))
    for arm, kv in (("nothing", events), ("cold_page", events), ("nothing", disk), ("cold_page", disk)):
        manager = C.build(family, arm, kv=kv)
        try:
            names = C.levels(manager)
            assert len({name.split(".")[0] for name in names}) == len(names), names  # one level per hardware
            assert not manager._stats_levels_by_precision()
            counts, mains = _created_event(manager)
            assert counts == mains, (family, arm, names, counts, mains)
        finally:
            manager.shutdown()
        C.reset_switch()
    manager = C.build(family, "first_last_n", kv=events, level_mix=C.FAMILIES[family].pressure_level_mix("first_last_n"))
    try:
        assert C.levels(manager) == ("gpu.hi", "gpu.lo", "host.hi", "host.lo") and manager._stats_levels_by_precision()
        counts, mains = _created_event(manager)
        native = manager.impl
        groups = range(len(native.get_life_cycle_pool_group_indices(native_kv.CacheLevel(0))))
        for level in (1, 3):  # the low levels: the level's bytes over the bytes one block takes THERE
            own = sum(wiring_page_bytes(native, level, group) for group in groups)
            assert counts[level] == int(native.get_quota(native_kv.CacheLevel(level)) // own), (level, counts)
        for level in (0, 2):
            assert counts[level] == mains[level]
    finally:
        manager.shutdown()


def wiring_page_bytes(native, level, group):
    from tensorrt_llm._torch.pyexecutor.kv_cache.level_mix_wiring import _page_bytes

    return _page_bytes(native, level, group)


def _cold_rows(manager):
    """The cold view of the iteration statistics as the server serializes it, and the storage rows."""
    report = manager.get_iteration_stats()
    serialized = {}
    append_kv_cache_iteration_stats(serialized, report)
    return report, serialized.get("kvCacheIterationStatsByColdPoolGroup", {}), serialized["kvCacheStorageStats"]


@needs_gpu
@pytest.mark.parametrize("family", ["glm52", "dsv4"])
def test_the_cold_view_has_one_row_per_level_below_the_gpu(family):
    """gpu.hi, gpu.lo, host.hi, host.lo after a memory-pressure round trip: the cold view has a row for every
    pool group of host.hi and of host.lo and none for gpu.lo; a row's blocks and slot size are those of the
    storage row of its level and pool group; the totals are the host's, without the slots of gpu.lo."""
    fam = C.FAMILIES[family]
    manager = C.build(family, "first_last_n", level_mix=fam.pressure_level_mix("first_last_n"))
    try:
        assert C.levels(manager) == ("gpu.hi", "gpu.lo", "host.hi", "host.lo")
        tokens = C.prompt(family, 8 if fam.block == 32 else 6)
        first = C.request(1, tokens)
        groups = C.history_groups(manager, C.run_prompt(manager, first))
        C.end(manager, first)
        C.push_out(manager, family, blocks_each=8 if fam.block == 32 else 6, needed=[0, 1], extra=4, groups=groups)
        report, cold, storage = _cold_rows(manager)
        by_level_and_group = {(row["cacheLevel"], row["poolGroupId"]): row for row in storage}
        assert cold and all(row["cacheLevel"] in (2, 3) for row in cold.values()), cold
        assert sorted(cold) == sorted(f"{level}.{group}" for level, group in by_level_and_group if level >= 2)
        for key, row in cold.items():
            level, group = (int(part) for part in key.split("."))
            own = by_level_and_group[level, group]
            assert (row["cacheLevel"], row["coldPoolGroupId"]) == (level, group)
            assert row["slotSize"] == own["slotSize"], (key, row["slotSize"], own["slotSize"])
            assert row["secondaryMaxNumBlocks"] == own["totalNumBlocks"]
            assert row["secondaryFreeNumBlocks"] + row["secondaryUsedNumBlocks"] == row["secondaryMaxNumBlocks"]
        host_slots = sum(row["totalNumBlocks"] for (level, _), row in by_level_and_group.items() if level >= 2)
        gpu_lo_slots = sum(row["totalNumBlocks"] for (level, _), row in by_level_and_group.items() if level == 1)
        assert gpu_lo_slots > 0
        assert sum(row["secondaryMaxNumBlocks"] for row in cold.values()) == host_slots
        # Pages did leave the GPU (they are cached there, not held by a request: free of the row's point of view).
        in_host = sum(
            row["totalNumBlocks"] - row["freeNumBlocks"] for (level, _), row in by_level_and_group.items() if level >= 2
        )
        assert in_host > 0
        assert sum(row["secondaryFreeNumBlocks"] for row in cold.values()) == host_slots - sum(
            row["secondaryUsedNumBlocks"] for row in cold.values()
        )
        # The high and the low host level hold pages of different sizes: each row carries its own.
        sizes = {level: {tuple(row["slotSize"]) for key, row in cold.items() if key.startswith(level + ".")} for level in "23"}
        assert sizes["2"] != sizes["3"], sizes
    finally:
        method = C.method_of(manager)
        if method is not None:
            method.shutdown()
        manager.shutdown()


@needs_gpu
@pytest.mark.parametrize("arm", ["nothing", "cold_page"])
def test_the_cold_view_of_one_precision_per_hardware_is_mains(arm):
    """Nothing configured, and one precision per hardware: main's cold view (a cold pool group, summed over the
    levels below level 0, keyed by its id; no row names a cache level), which is what main's own builder makes
    of the same storage statistics."""
    manager = C.build("glm52", arm)
    try:
        assert not manager._stats_levels_by_precision()
        tokens = C.prompt("glm52", 8)
        first = C.request(1, tokens)
        groups = C.history_groups(manager, C.run_prompt(manager, first))
        C.end(manager, first)
        C.push_out(manager, "glm52", blocks_each=8, needed=[0], extra=4, groups=groups)
        report, cold, storage = _cold_rows(manager)
        assert sorted(cold) == ["0"] and "cacheLevel" not in cold["0"] and cold["0"]["coldPoolGroupId"] == 0
        assert all(row.cache_level is None for row in report.by_cold_pool_group.values())
        levels = [manager.impl.get_storage_statistics(native_kv.CacheLevel(level)) for level in range(2)]
        mains = manager._build_cold_pool_group_iteration_stats(
            manager._stats_life_cycle_metadata(), levels[0], levels[1:], levels[0], levels[1:]
        )
        assert sorted(mains) == [0]
        assert cold["0"]["secondaryMaxNumBlocks"] == mains[0].stats.secondary_max_num_blocks == int(levels[1][0].total)
        assert cold["0"]["slotSize"] == list(mains[0].slot_size)
    finally:
        manager.shutdown()


# ---- 6. one warning: gpu.hi without a pressure successor while a level below the GPU exists --------------------------

NO_SUCCESSOR = "have no level to go to under memory pressure"


def _warnings_of(manager):
    return [warning for warning in manager._level_mix_rules["warnings"] if NO_SUCCESSOR in warning]


@needs_gpu
@pytest.mark.parametrize("family", ["glm52", "dsv4", "k3"])
def test_one_warning_when_gpu_hi_has_no_pressure_successor_below_the_gpu(family, log):
    """First N / last N with ``host_lo_fraction: 1.0`` (gpu.hi, gpu.lo, host.lo): the layout is built as asked
    (nobody refuses it), and ONE start-up warning says that every page pressure pushes out of gpu.hi is dropped,
    that nothing of such a prompt can be reused, and what to configure to keep those pages (a host.hi share).
    The four-level layout, two GPU levels without a host, the cold page and nothing configured say nothing."""
    fam = C.FAMILIES[family]
    low_host = dict(fam.level_mix("first_last_n"), host_lo_fraction=1.0)
    manager = C.build(family, "first_last_n", level_mix=low_host)
    try:
        assert C.levels(manager) == ("gpu.hi", "gpu.lo", "host.lo") and manager._gpu_hi_ends_chain
        (warning,) = _warnings_of(manager)
        assert "a level below the GPU exists (host.lo), but pages of gpu.hi " + NO_SUCCESSOR in warning
        assert "is DROPPED" in warning and "nothing of such a prompt can be reused" in warning
        assert "kv_cache_config.level_mix.host_lo_fraction below 1" in warning
        logged = [line for line in log.lines if NO_SUCCESSOR in line]
        assert len(logged) == 1 and logged[0].startswith("WARNING Level-mix rules of "), logged
    finally:
        manager.shutdown()
    C.reset_switch()
    four = dict(fam.level_mix("first_last_n"), host_lo_fraction=0.5)
    no_host = fam.level_mix("first_last_n")
    for arm, level_mix, kv, levels in (
        ("first_last_n", four, None, ("gpu.hi", "gpu.lo", "host.hi", "host.lo")),
        ("first_last_n", no_host, dict(host_cache_size=0), ("gpu.hi", "gpu.lo")),
        ("cold_page", "arm", None, ("gpu.hi", "host.lo")),
        ("nothing", "arm", None, ("gpu.hi", "host.hi")),
    ):
        log.clear()
        manager = C.build(family, arm, kv=kv, level_mix=level_mix)
        try:
            assert C.levels(manager) == levels, (arm, C.levels(manager))
            rules = getattr(manager, "_level_mix_rules", None)
            assert not [warning for warning in (rules or {}).get("warnings", []) if NO_SUCCESSOR in warning]
            assert not [line for line in log.lines if NO_SUCCESSOR in line]
        finally:
            manager.shutdown()
        C.reset_switch()


# ---- 8. the last look: a cancelled request, the batch type, how to decline -----------------------------------------


class _AsksTheBatch(KvLevelPolicy):
    """An outside author's method that reads the batch of every step end the way the executor's batches allow."""

    requires_levels = (GPU_LO,)
    requires_transfers = ((GPU_HI, GPU_LO),)
    kernel_reads = (GPU_HI, GPU_LO)

    def __init__(self, config=None, **kwargs):
        super().__init__(config if config is not None else _OutsideConfig(), **kwargs)
        self.batches = []

    def on_step_end(self, requests, step=None, **kwargs):
        self.batches.append((type(step.scheduled_batch).__name__, [r.py_request_id for r in step.scheduled_batch.all_requests()], step.kind))


class _Declines(FirstLastNPolicy):
    """First N / last N that wants no decision at a request's end: an empty override."""

    def on_request_last_step(self, request, step=None, **kwargs):
        pass


def _ends_in_its_prefill_pass(manager, method, reason, request_id=1, blocks=12):
    """A prompt whose request ends in the pass that prefilled it, the executor's order; ``reason``: how it
    ended (LENGTH: the sampler finished it; CANCELLED: ``_handle_canceled_requests``). Returns the levels of
    its blocks when the KV cache is closed."""
    one = C.request(request_id, C.prompt("glm52", blocks, seed=1000 * request_id), max_new_tokens=8)
    C.prefill(manager, one)  # the scheduler's side, and the method's prepare_resources
    one.move_to_next_context_chunk()
    batch = C.context_batch([one])
    manager.update_context_resources(batch)
    one.finish_by(reason, 0)
    levels = None
    try:
        method.free_resources(one)
        levels = C.block_levels(manager, manager.kv_cache_map[one.py_request_id])
    finally:
        manager.free_resources(one)
    method.update_resources(batch)
    torch.cuda.synchronize()
    return levels


@needs_gpu
def test_a_cancelled_request_gets_its_last_look():
    """First N / last N, a request that ends in the pass that prefilled it: cancelled or finished, its blocks
    outside the kept head and tail are in gpu.lo when its KV cache is closed (as under the manager's drive,
    where the step end comes before anything is freed). A request that failed gets none."""
    from test_level_method_last_step import build_engineering_spelling

    manager = _method_manager()
    try:
        method = C.method_of(manager)
        finished = _ends_in_its_prefill_pass(manager, method, FinishReason.LENGTH, 1)
        cancelled = _ends_in_its_prefill_pass(manager, method, FinishReason.CANCELLED, 2)
        assert method.last_steps == 2
        assert cancelled == finished, (cancelled, finished)
        assert any("gpu.lo" in where for where in finished.values()), finished
        failed = C.request(3, C.prompt("glm52", 12, seed=3000), max_new_tokens=8)
        C.prefill(manager, failed)
        failed.move_to_next_context_chunk()
        manager.update_context_resources(C.context_batch([failed]))
        failed.state = LlmRequestState.GENERATION_COMPLETE  # no finish reason: a failed request for the executor
        method.free_resources(failed)
        manager.free_resources(failed)
        assert method.last_steps == 2
    finally:
        _shut_down(manager)
    C.reset_switch()
    # The manager's own driver (the engineering spelling) leaves the same blocks in gpu.lo.
    by_manager = build_engineering_spelling("glm52", kv=dict(host_cache_size=0))
    try:
        one = C.request(1, C.prompt("glm52", 12, seed=1000), max_new_tokens=8)
        C.run_prompt(by_manager, one)
        reference = C.block_levels(by_manager, by_manager.kv_cache_map[1])
        C.end(by_manager, one)
        assert reference == finished, (reference, finished)
    finally:
        by_manager.shutdown()


@needs_gpu
@needs_marks
def test_the_window_keeps_only_head_and_tail_of_a_prompt_that_was_cancelled_in_its_prefill_pass():
    """The cold-page window: a 20-block prompt whose request is CANCELLED in the pass that prefilled it keeps
    the mark on blocks 0, 1, 18, 19 only, as one that finished there (it kept all 20: the whole prompt would
    have left the GPU unquantized)."""
    method = W._window_method()
    manager = W._built(W._kv(), method)
    try:
        io = W._Io(manager, 20261261)
        group = io.group
        seen = {}
        for request_id, reason in ((1, FinishReason.LENGTH), (2, FinishReason.CANCELLED)):
            tokens = [100000 * request_id + token for token in range(20 * BLOCK)]
            request = _request(request_id, tokens)
            W._prefill_chunk(manager, request, request.prompt_len)
            batch = _context_batch([request])
            method.prepare_resources(batch)
            io.write_new(request_id)
            request.move_to_next_context_chunk()
            manager.update_context_resources(batch)
            request.finish_by(reason, 0)
            method.free_resources(request)
            manager.free_resources(request)
            method.update_resources(batch)
            _, info = W._tree(manager, tokens, group)
            seen[reason] = [block for block, mark in enumerate(info["pressure_target"].tolist()) if mark == LEVEL_HOST_HI]
        assert seen[FinishReason.LENGTH] == [0, 1, 18, 19]
        assert seen[FinishReason.CANCELLED] == [0, 1, 18, 19], seen
        assert method.last_steps == 2
    finally:
        manager.shutdown()


@needs_gpu
def test_the_batch_of_a_last_step_is_the_executors_batch_type_and_an_empty_override_declines():
    """``step.scheduled_batch`` of a last step is a ``ScheduledRequests`` like that of every other step end (a
    method may call ``all_requests()`` on it); a method that overrides ``on_request_last_step`` with an empty
    body gets no decision at a request's end: the blocks stay in gpu.hi."""
    from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests

    outside = lambda engine, kv_cache_config: _AsksTheBatch(model_engine=engine)  # noqa: E731
    manager = build_with_method("glm52", outside, kv=dict(host_cache_size=0))
    try:
        method = C.method_of(manager)
        _ends_in_its_prefill_pass(manager, method, FinishReason.LENGTH, 1)
        assert method.last_steps == 1
        kinds = {name for name, _ids, _kind in method.batches}
        assert kinds == {ScheduledRequests.__name__}, method.batches
        assert ("ScheduledRequests", [1], "context") in method.batches  # the last step: this one request
    finally:
        _shut_down(manager)
    C.reset_switch()
    declines = lambda engine, kv_cache_config: _Declines(  # noqa: E731
        FirstLastNLevelConfig(first_n=64, last_n=64), model_engine=engine
    )
    manager = build_with_method("glm52", declines, kv=dict(host_cache_size=0))
    try:
        method = C.method_of(manager)
        levels = _ends_in_its_prefill_pass(manager, method, FinishReason.LENGTH, 1)
        assert method.last_steps == 1 and manager._level_mix_mover.pages_moved == 0, levels
    finally:
        _shut_down(manager)
