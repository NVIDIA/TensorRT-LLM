# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Level-mix compatibility, part 2: what a REQUEST does with the manager, in three arms.

Block reuse and partial reuse, chunked prefill, generation with draft tokens and rewind (speculative decoding
as far as the manager sees it), memory pressure and the reuse of pages that left the GPU, suspend / resume,
eviction priorities, the reuse policies (off, per request), two running requests that share a prefix.

Each scenario runs on a fresh REAL manager of each family (``DSACacheManagerV2`` = GLM-5.2's class,
``DeepseekV4CacheManager``, the plain ``KVCacheManagerV2``) in each arm: nothing configured (the reference),
cold page offloading (no low GPU level), first N / last N (builds gpu.lo); the pressure scenarios add
``cold_page_raw``, the cold-page levels with the lossless page format, where bytes can be compared. Known bytes
are written into every level-0 page of every layer group; afterwards every block is looked up where the
manager has it and compared.

``judge`` records what each arm did and compares the arm with the reference in the keys that MUST be equal
(reused tokens, committed tokens, capacities, pages changed, pages missing). ``PINNED`` holds what is NOT
equal today, each with "intended" or "TO FIX": the tests assert today's behaviour, so they fail loudly when the
product changes.
"""

import pytest
import torch
from test_level_mix_compat_common import (  # noqa: F401  (clean_switch is an autouse fixture)
    ARMS,
    FAMILIES,
    HYBRID,
    MAX_FILLERS,
    Pages,
    block_levels,
    clean_switch,
    conversions,
    dropped,
    end,
    evicted,
    finish_context,
    generate,
    generation_batch,
    gpu_levels,
    history_groups,
    in_use,
    judge,
    levels,
    lossy,
    needs_gpu,
    not_run,
    pinned,
    positive,
    prefill,
    prompt,
    push_out,
    request,
    run_arms,
    run_prompt,
    slots,
    start_generation,
    with_low_blocks,
)

from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel

PRESSURE_ARMS = ARMS + ("cold_page_raw",)

# A small GPU budget for the pressure scenarios (tokens), and a host level that takes what leaves the GPU.
SMALL = {
    "glm52": dict(max_tokens=1536, host_cache_size=96 << 20),
    "dsv4": dict(max_tokens=4096, host_cache_size=3 << 30),
    "dense": dict(max_tokens=1536, host_cache_size=96 << 20),
    "k3": dict(max_tokens=1536, host_cache_size=12 << 30),
}


def _blocks(family):
    """Blocks of the test prompt: 8 blocks of 32 tokens, or 6 blocks of 128 (DeepSeek-V4: max_seq_len 1024)
    or of 64 (Kimi K3)."""
    return 8 if family.block == 32 else 6


def _low_blocks(family):
    """Blocks of the test prompt the first N / last N method moves into gpu.lo: all but the kept head and the
    kept tail (first N = last N = ``family.kept`` tokens)."""
    family = FAMILIES[family] if isinstance(family, str) else family
    return _blocks(family) - 2 * (family.kept // family.block)


def _count(levels_by_group, name):
    return sum(1 for where in levels_by_group.values() for level in where if level == name)


def _history_levels(manager, cache):
    """Block levels of the layer group that holds the most blocks on the GPU (the full history)."""
    by_group = block_levels(manager, cache)
    group = max(by_group, key=lambda g: sum(1 for level in by_group[g] if level != "-"))
    return by_group[group]


def _found(found, groups=None):
    """``groups``: the layer groups that keep every block of a request (the full history). A reused block of
    such a layer group must hold the first request's bytes; a window layer whose reuse policy does not share
    the window's pages gets pages of its own, so its count says nothing about bytes."""
    result = dict(pages_changed=found["changed"], pages_present=found["same"] + found["low"], pages_missing=found["absent"],
                  pages_in_gpu_lo=found["low"], level0_bytes_digest=found.get("digest"))
    if groups is not None:
        by_group = found.get("changed_by_group", {})
        result["full_history_pages_changed"] = sum(by_group.get(group, 0) for group in groups)
    return result


# ---- block reuse -----------------------------------------------------------------------------------------------------


def _reuse(manager, family, arm, partial=False):
    """A prompt is prefilled, committed and ended; a second request with the same prompt (or, ``partial``, with
    a prefix that ends in the middle of a block) reuses it."""
    pages = Pages(manager)
    blocks = _blocks(family)
    tokens = prompt(family, blocks)
    first = request(1, tokens)
    cache = run_prompt(manager, first, pages)
    first_levels = _history_levels(manager, cache)
    groups = history_groups(manager, cache)
    end(manager, first)
    before = conversions(manager)
    if partial:
        # The prefix ends half a block into a block of the middle (in gpu.lo in the first N / last N arm).
        cut = (blocks // 2) * family.block + family.block // 2
        second_tokens = tokens[:cut] + [900000 + token for token in range(family.block)]
    else:
        second_tokens = tokens + [7, 8, 9]
    second = request(2, second_tokens)
    cache = prefill(manager, second)
    reused = int(cache.num_committed_tokens)
    reused_position = int(second.context_current_position)
    pages.fill(2, share_from=1)
    found = pages.check(2, blocks=reused // family.block)
    second_levels = _history_levels(manager, cache)
    finish_context(manager, [second])
    after = conversions(manager)
    end(manager, second)
    return dict(
        reused_tokens=reused,
        reused_position=reused_position,
        first_request_levels="".join("L" if level == "gpu.lo" else ("H" if level == "gpu.hi" else "-") for level in first_levels),
        second_request_levels="".join("L" if level == "gpu.lo" else ("H" if level == "gpu.hi" else "-") for level in second_levels),
        decode_low_by_reuse=after.get("DECODE_LOW", 0) - before.get("DECODE_LOW", 0),
        encode_low=after.get("ENCODE_LOW", 0),
        decode_low=after.get("DECODE_LOW", 0),
        **_found(found, groups),
    )


REUSE_KEYS = ["reused_tokens", "reused_position", "pages_changed", "pages_present", "pages_missing"]
REUSE_SHOW = ["first_request_levels", "second_request_levels", "pages_in_gpu_lo", "encode_low", "decode_low_by_reuse"]

# (test, family) -> arm -> (status, what, note); see common.judge. What is NOT as the reference today, on the
# tree states the note lists. "intended": by design. "TO FIX": should go; the work item is the one of
# notes/census/REQUIREMENTS.md section 3.
PARTLY_REUSED_LOW_BLOCK = (
    "DIFFERENT",
    {"reused_tokens": None, "reused_position": None},
    "intended (FRAMEWORK 3.7 item 2, roadmap step 9; requirement R4; in the tree since 14:36Z, "
    "level_mix_reuse.reuse_cut): a prefix that ends inside a block that sits in gpu.lo is reused up to the "
    "block boundary before it and the tokens of that block are computed again; no low page is decoded "
    "(decode_low_by_reuse is the reference's 0), so nothing is quantized a second time",
)
# DeepSeek-V4: the block the prefix ends in is not reused, so its pages are not among the request's reused pages.
PARTLY_REUSED_LOW_BLOCK_DSV4 = (
    "DIFFERENT",
    {"reused_tokens": None, "reused_position": None, "pages_present": None, "pages_missing": None},
    PARTLY_REUSED_LOW_BLOCK[2],
)
DRAFT_OVER_ALLOCATION = (
    "DIFFERENT",
    {"all_capacities": None, "capacities": None},
    "TO FIX (work item 7, FRAMEWORK conflict C4): with a low GPU level try_allocate_generation allocates up to "
    "history + 2 x (1 + draft tokens), two tokens more than main in this scenario; the rule sits in the manager, "
    "not in the method class. The committed tokens and every byte are the reference's",
)


REUSE_OFF_NARROWED = (
    "NARROWED",
    None,
    "intended today: without block reuse nothing is committed, a transfer method could move nothing, so no low "
    "GPU level is built and main's levels run (one warning). A method that moves uncommitted blocks would change "
    "this (work item 2)",
)
MAINS_CODEC_ON_A_RECORD_FAMILY = (
    "REFUSED",
    "cannot be combined with kv_cache_compression_config",
    "TO FIX (work item 24, unification stage U2): the family's low format is its own record, so main's "
    "cold-page codec has no level to write; main's configuration alone (no level_mix) still runs main's code",
)
PLAIN_COLD_PAGE_ON_A_RECORD_FAMILY = (
    "DIFFERENT",
    {"level0_bytes_digest": None},
    "intended (the last fixes, item 4): main's cold-page configuration with both window fields 0 and no option of "
    "its codec, on the cold-page layout of the levels, is the plain cold page: the family's own record codec "
    "writes the pages (no method object), so the bytes that come back are the record codec's, not main's NVFP4",
)
PINNED = {
    ("partial", "glm52"): {"first_last_n": PARTLY_REUSED_LOW_BLOCK},
    ("partial", "dsv4"): {"first_last_n": PARTLY_REUSED_LOW_BLOCK_DSV4},
    ("partial", "dense"): {"first_last_n": PARTLY_REUSED_LOW_BLOCK},
    ("draft", "glm52"): {"first_last_n": DRAFT_OVER_ALLOCATION},
    ("draft", "dsv4"): {"first_last_n": DRAFT_OVER_ALLOCATION},
    ("draft", "dense"): {"first_last_n": DRAFT_OVER_ALLOCATION},
    # Every page of a converted life cycle comes back with other bytes (8 of the prompt's 8 pages); DeepSeek-V4's
    # sliding-window pages are not converted and come back as written (2, with the suspended request's own 3).
    ("pressure", "glm52"): {"cold_page": lossy(8, 0)},
    ("pressure", "dsv4"): {"cold_page": lossy(6, 2)},
    ("pressure", "dense"): {"cold_page": lossy(8, 0)},
    ("pressure", "k3"): {"cold_page": lossy(6, 0)},
    ("suspend", "k3"): {"cold_page": lossy(6, 0)},
    ("suspend", "glm52"): {"cold_page": lossy(8, 0)},
    ("suspend", "dsv4"): {"cold_page": lossy(6, 3)},
    ("suspend", "dense"): {"cold_page": lossy(8, 0)},
    # (The reuse policies per_request / per_conversation are no longer refused with a method that moves pages:
    # the prompt they commit moves, one warning says that generated blocks stay in gpu.hi.)
    # A recurrent-state manager with speculative decoding: first N / last N is not validated, main's levels run.
    ("draft", "k3"): {
        "first_last_n": (
            "NARROWED",
            None,
            "intended today (work item 42): speculative decoding on a recurrent-state manager was not validated "
            "with a low-precision GPU level, so the method is inactive and main's levels run (one warning)",
        )
    },
    ("reuse_off", "glm52"): {"first_last_n": REUSE_OFF_NARROWED},
    ("reuse_off", "dsv4"): {"first_last_n": REUSE_OFF_NARROWED},
    ("reuse_off", "dense"): {"first_last_n": REUSE_OFF_NARROWED},
    ("longest", "glm52"): {
        "first_last_n": (
            "DIFFERENT",
            {"longest_prompt_blocks": 56, "max_seq_len_blocks": 56},
            "intended (the owner, 08:27Z and 09:31Z: a ratio matter): a request must fit gpu.hi by itself, and "
            "gpu.hi has 1 - gpu_lo_fraction of the GPU budget (here half: 56 blocks for 112); the manager's "
            "max_seq_len is clamped to it, so no request is longer",
        )
    },
    ("mains_cold_page", "glm52"): {
        "cold_page": PLAIN_COLD_PAGE_ON_A_RECORD_FAMILY,
        "first_last_n": MAINS_CODEC_ON_A_RECORD_FAMILY,
    },
    ("mains_cold_page", "dsv4"): {
        # Main's own limit, with nothing of level-mix: its NVFP4 cold-page codec does not take this manager.
        "nothing": ("REFUSED", "NVFP4 cold-page compression requires an Attention key buffer", "main's own limit"),
        # (The cold-page layout with both window fields 0 is the plain cold page of the levels: it works, with
        # the family's record codec; there is no reference to compare it with here.)
        "first_last_n": MAINS_CODEC_ON_A_RECORD_FAMILY,
    },
    ("mains_cold_page", "k3"): {
        "first_last_n": (
            "REFUSED",
            "cannot be combined with kv_cache_compression_config on KimiK3HybridCacheManager: its low-precision "
            "levels hold the 'nvfp4_rows' format",
            "TO FIX (work item 24, unification stage U2): as the plain manager",
        ),
    },
    ("mains_cold_page", "dense"): {
        # Work item 11 is done (the plain manager builds gpu.lo); what is left is work item 24.
        "first_last_n": (
            "REFUSED",
            "cannot be combined with kv_cache_compression_config on KVCacheManagerV2: its low-precision levels "
            "hold the 'nvfp4_rows' format",
            "TO FIX (work item 24, unification stage U2): the low levels of the plain manager hold the NVFP4 row "
            "records the dense staging reads, so main's cold-page codec has no level to write",
        ),
    },
}


def _pinned(test, family):
    return pinned(PINNED, test, family)


@needs_gpu
@pytest.mark.parametrize("family", list(FAMILIES))
def test_block_reuse_of_whole_blocks(family):
    results = run_arms(family, _reuse)
    # With gpu.lo: the method moved the middle of the prompt (each block quantized once), the reused blocks are
    # read where they are, nothing is decoded.
    low = _low_blocks(family)
    moved = {"first_request_levels": with_low_blocks(low), "pages_in_gpu_lo": low, "encode_low": low, "decode_low": 0}
    problems = judge("block reuse (whole blocks)", family, results, REUSE_KEYS, _pinned("reuse", family), REUSE_SHOW,
                     require={"first_last_n": moved})
    assert not problems, "\n".join(problems)
    # The reference reuses every whole block of the prompt and finds every byte.
    blocks = _blocks(FAMILIES[family])
    assert results["nothing"]["reused_tokens"] == blocks * FAMILIES[family].block
    assert results["nothing"]["pages_changed"] == 0


@needs_gpu
@pytest.mark.parametrize("family", list(FAMILIES))
def test_partial_reuse_of_a_block(family):
    results = run_arms(family, lambda manager, fam, arm: _reuse(manager, fam, arm, partial=True))
    # Also compared: whether the reuse decoded a low-precision page (a block that sits in gpu.lo is partly
    # reused: its tokens are copied into a new level-0 page, which is a decode, and they are encoded a second
    # time when that block leaves the kept tail).
    # With gpu.lo the scenario must be what it says: the block the prefix ends in sat in gpu.lo.
    problems = judge("partial reuse (prefix ends inside a block)", family, results,
                     REUSE_KEYS + ["decode_low_by_reuse"], _pinned("partial", family), REUSE_SHOW,
                     require={"first_last_n": {"first_request_levels": with_low_blocks(_low_blocks(family))}})
    assert not problems, "\n".join(problems)
    # The reference reuses the prefix up to its last token, half a block into the middle block, every byte.
    fam = FAMILIES[family]
    if family in HYBRID:
        # NOT APPLICABLE as partial reuse: a recurrent-state manager reuses a prefix only up to a state
        # snapshot, and there is none inside the prompt, so nothing is reused in any arm.
        assert results["nothing"]["reused_tokens"] == 0
    else:
        assert results["nothing"]["reused_tokens"] == (_blocks(fam) // 2) * fam.block + fam.block // 2
    assert results["nothing"]["pages_changed"] == 0 and results["nothing"]["decode_low_by_reuse"] == 0


# ---- chunked prefill -------------------------------------------------------------------------------------------------


def _chunked(manager, family, arm):
    """A prompt prefilled in chunks of two blocks, and the same length in one step: the same committed tokens
    and the same level of every block at the end."""
    pages = Pages(manager)
    blocks = _blocks(family)
    one = request(1, prompt(family, blocks))
    chunks = 0
    while one.context_remaining_length > 0:
        prefill(manager, one, chunk=2 * family.block)
        pages.fill(1)
        finish_context(manager, [one])
        chunks += 1
    cache = manager.kv_cache_map[1]
    chunked_levels = block_levels(manager, cache)
    committed = int(cache.num_committed_tokens)
    found = pages.check(1)
    whole = request(2, prompt(family, blocks, seed=500000))
    whole_cache = run_prompt(manager, whole, pages)
    whole_levels = block_levels(manager, whole_cache)
    result = dict(
        chunks=chunks,
        committed_tokens=committed,
        same_levels_as_one_step=chunked_levels == whole_levels,
        block_levels="".join("L" if level == "gpu.lo" else ("H" if level == "gpu.hi" else "-") for level in _history_levels(manager, cache)),
        encode_low=conversions(manager).get("ENCODE_LOW", 0),
        decode_low=conversions(manager).get("DECODE_LOW", 0),
        **_found(found),
    )
    end(manager, one)
    end(manager, whole)
    return result


@needs_gpu
@pytest.mark.parametrize("family", list(FAMILIES))
def test_chunked_prefill(family):
    results = run_arms(family, _chunked)
    keys = ["chunks", "committed_tokens", "same_levels_as_one_step", "pages_changed", "pages_present", "pages_missing"]
    # With gpu.lo: the middle of the chunked prompt is in gpu.lo at the end; it and the one-step prompt were
    # quantized once each; nothing was decoded.
    low = _low_blocks(family)
    moved = {"block_levels": with_low_blocks(low), "pages_in_gpu_lo": low, "encode_low": 2 * low, "decode_low": 0}
    problems = judge("chunked prefill", family, results, keys, _pinned("chunked", family),
                     ["block_levels", "pages_in_gpu_lo", "encode_low", "decode_low"], require={"first_last_n": moved})
    assert not problems, "\n".join(problems)
    reference = results["nothing"]
    assert reference["chunks"] == _blocks(FAMILIES[family]) // 2 and reference["pages_changed"] == 0
    assert reference["committed_tokens"] == _blocks(FAMILIES[family]) * FAMILIES[family].block
    assert reference["same_levels_as_one_step"]


# ---- speculative decoding as the manager sees it: draft tokens and the rewind -----------------------------------------

DRAFT_LEN = 3
ACCEPTED = [0, 3, 1, 0, 2, 3, 0, 0, 1, 2] * 4


def _draft_and_rewind(manager, family, arm):
    """Generation with draft tokens: every step allocates 1 + max_draft_len tokens and the update gives back
    what was not accepted. The capacities and the committed tokens of every step, and the bytes of every block
    that stays, must be the reference's."""
    pages = Pages(manager)
    blocks = _blocks(family) - 2
    one = request(1, prompt(family, blocks, extra=family.block - 2), max_new_tokens=200)
    run_prompt(manager, one, pages)
    cache = manager.kv_cache_map[1]
    start_generation(one)
    capacities, committed = [], []
    for accepted in ACCEPTED:
        one.py_draft_tokens = [0] * DRAFT_LEN
        assert manager.try_allocate_generation(one)
        pages.fill(1)
        for _ in range(1 + accepted):
            one.add_new_token(5, 0)
        one.py_num_accepted_draft_tokens = accepted
        one.py_rewind_len = DRAFT_LEN - accepted
        manager.update_resources(generation_batch([one]))
        capacity = int(cache.capacity)
        capacities.append(capacity)
        committed.append(int(cache.num_committed_tokens))
        pages.forget(1, first_block=-(-capacity // family.block))
    found = pages.check(1)
    result = dict(
        capacities=capacities[-6:],
        committed=committed[-6:],
        all_capacities=hash(tuple(capacities)) & 0xFFFFFF,
        all_committed=hash(tuple(committed)) & 0xFFFFFF,
        block_levels="".join("L" if level == "gpu.lo" else ("H" if level == "gpu.hi" else "-") for level in _history_levels(manager, cache)),
        prompt_tokens=int(one.prompt_len),
        max_draft_len=int(manager.max_draft_len),
        encode_low=conversions(manager).get("ENCODE_LOW", 0),
        decode_low=conversions(manager).get("DECODE_LOW", 0),
        **_found(found),
    )
    end(manager, one)
    return result


@needs_gpu
@pytest.mark.parametrize("family", list(FAMILIES))
def test_draft_tokens_and_rewind(family):
    from tensorrt_llm.llmapi.llm_args import MTPDecodingConfig

    results = run_arms(family, _draft_and_rewind, spec_config=lambda arm: MTPDecodingConfig(max_draft_len=DRAFT_LEN))
    keys = ["all_capacities", "all_committed", "capacities", "committed", "max_draft_len", "pages_changed",
            "pages_present", "pages_missing"]
    # With gpu.lo: blocks of the request moved while it generated with draft tokens, none was decoded.
    moved = {"block_levels": lambda value: isinstance(value, str) and "L" in value, "pages_in_gpu_lo": positive,
             "encode_low": positive, "decode_low": 0}
    narrowed = _pinned("draft", family).get("first_last_n", ("WORKS",))[0] == "NARROWED"
    problems = judge("speculative decoding: draft tokens and rewind (MTP, draft layers in the target's manager)",
                     family, results, keys, _pinned("draft", family),
                     ["block_levels", "pages_in_gpu_lo", "encode_low", "decode_low"],
                     require=None if narrowed else {"first_last_n": moved})
    assert not problems, "\n".join(problems)
    reference = results["nothing"]
    assert reference.get("pages_changed") == 0 and reference["max_draft_len"] == DRAFT_LEN
    generated = sum(1 + accepted for accepted in ACCEPTED)
    if family in HYBRID:
        # A recurrent-state manager commits at its snapshot points: the prompt, nothing of what is generated.
        assert reference["committed"][-1] == reference["prompt_tokens"]
    else:
        # Every step commits the token before the drafts and what was accepted.
        assert reference["committed"][-1] == reference["prompt_tokens"] + generated
    # The capacity is one step ahead of what was generated.
    assert reference["capacities"][-1] == reference["prompt_tokens"] + generated + 2


# ---- memory pressure: pages leave the GPU and a later request reuses them --------------------------------------------


def _pressure(manager, family, arm):
    """A prompt is prefilled with known bytes and ended; distinct filler prompts push its pages out of every
    GPU level; a second request with the same prompt brings them back."""
    pages = Pages(manager)
    blocks = _blocks(family)
    tokens = prompt(family, blocks)
    first = request(1, tokens)
    groups = history_groups(manager, run_prompt(manager, first, pages))
    end(manager, first)
    fillers = push_out(manager, family, blocks_each=blocks, through_levels=gpu_levels(manager), extra=blocks,
                       groups=groups)
    before = conversions(manager)
    second = request(2, tokens + [7, 8, 9])
    cache = prefill(manager, second)
    reused = int(cache.num_committed_tokens)
    by_level = [int(count) for count in cache.cached_tokens_by_level]
    pages.fill(2, share_from=1)
    found = pages.check(2, blocks=reused // family.block)
    levels = _history_levels(manager, cache)
    finish_context(manager, [second])
    after = conversions(manager)
    end(manager, second)
    return dict(
        reused_tokens=reused,
        pushed_out=fillers < MAX_FILLERS,
        reused_from_below_the_gpu=sum(by_level[gpu_levels(manager):]) > 0,
        tokens_by_level=by_level,
        block_levels="".join("L" if level == "gpu.lo" else ("H" if level == "gpu.hi" else "-") for level in levels),
        conversions_by_the_reuse={key: after[key] - before.get(key, 0) for key in after if after[key] - before.get(key, 0)},
        conversions=after,
        fillers=fillers,
        slots_by_level=slots(manager),
        dropped_for_lack_of_room_by_level=dropped(manager),
        # Pages that left the low GPU level because a method's transfer needed room in it (None: no such level).
        pages_displaced_from_gpu_lo_by_transfers=(
            sum(pages for (level, _pool_group), pages in manager._level_mix_displaced_pages().items() if level == 1)
            if gpu_levels(manager) == 2
            else None
        ),
        **_found(found, groups),
    )


PRESSURE_KEYS = ["reused_tokens", "pushed_out", "reused_from_below_the_gpu", "pages_changed", "pages_present",
                 "pages_missing"]
PRESSURE_SHOW = ["tokens_by_level", "block_levels", "pages_in_gpu_lo", "conversions_by_the_reuse", "fillers",
                 "slots_by_level", "dropped_for_lack_of_room_by_level", "level0_bytes_digest",
                 "full_history_pages_changed", "pages_displaced_from_gpu_lo_by_transfers"]
# What the arm with gpu.lo must show by itself under pressure: blocks were quantized by the method, they came back
# to gpu.lo (read in place), none was decoded.
PRESSURE_MOVED = {
    "pages_in_gpu_lo": positive,
    "conversions": lambda value: value.get("ENCODE_LOW", 0) > 0 and value.get("DECODE_LOW", 0) == 0,
}


@needs_gpu
@pytest.mark.parametrize("family", list(FAMILIES))
def test_memory_pressure_and_reuse_from_below_the_gpu(family):
    results = run_arms(family, _pressure, arms=PRESSURE_ARMS, kv=SMALL[family],
                       level_mix=FAMILIES[family].pressure_level_mix)
    problems = judge("memory pressure: pages leave the GPU and are reused", family, results, PRESSURE_KEYS,
                     _pinned("pressure", family), PRESSURE_SHOW, require={"first_last_n": PRESSURE_MOVED})
    assert not problems, "\n".join(problems)
    reference = results["nothing"]
    assert reference["pushed_out"] and reference["reused_from_below_the_gpu"] and reference["pages_changed"] == 0
    assert reference["reused_tokens"] == _blocks(FAMILIES[family]) * FAMILIES[family].block


# ---- suspend / resume ------------------------------------------------------------------------------------------------


def _suspend_resume(manager, family, arm):
    """A request that generates is suspended; fillers push its pages out of the GPU; it is resumed and goes on.
    Its committed blocks and the block it was writing come back."""
    pages = Pages(manager)
    blocks = _blocks(family) - 1
    one = request(1, prompt(family, blocks, extra=family.block // 2), max_new_tokens=64)
    run_prompt(manager, one, pages)
    start_generation(one)
    generate(manager, one, 3)
    pages.fill(1)
    cache = manager.kv_cache_map[1]
    committed_before = int(cache.num_committed_tokens)
    groups = history_groups(manager, cache)
    manager.suspend_request(one)
    fillers = push_out(manager, family, blocks_each=_blocks(family), through_levels=gpu_levels(manager),
                       extra=_blocks(family), first_id=2000, groups=groups)
    before = conversions(manager)
    resumed = bool(manager.resume_request(one))
    torch.cuda.synchronize()
    found = pages.check(1) if resumed else dict(same=0, changed=0, low=0, absent=0, digest=None)
    levels = _history_levels(manager, cache) if resumed else []
    after = conversions(manager)
    if resumed:
        generate(manager, one, 2)
    result = dict(
        resumed=resumed,
        pushed_out=fillers < MAX_FILLERS,
        committed_tokens=(committed_before, int(cache.num_committed_tokens)),
        block_levels="".join("L" if level == "gpu.lo" else ("H" if level == "gpu.hi" else "-") for level in levels),
        conversions=after,
        conversions_by_the_resume={key: after[key] - before.get(key, 0) for key in after if after[key] - before.get(key, 0)},
        fillers=fillers,
        **_found(found),
    )
    end(manager, one)
    return result


@needs_gpu
@pytest.mark.parametrize("family", list(FAMILIES))
def test_suspend_and_resume_under_pressure(family):
    results = run_arms(family, _suspend_resume, arms=PRESSURE_ARMS, kv=SMALL[family],
                       level_mix=FAMILIES[family].pressure_level_mix)
    keys = ["resumed", "pushed_out", "committed_tokens", "pages_changed", "pages_present", "pages_missing"]
    problems = judge("suspend / resume under memory pressure", family, results, keys, _pinned("suspend", family),
                     ["block_levels", "pages_in_gpu_lo", "conversions_by_the_resume", "fillers"],
                     require={"first_last_n": PRESSURE_MOVED})
    assert not problems, "\n".join(problems)
    reference = results["nothing"]
    assert reference["resumed"] and reference["pushed_out"] and reference["pages_changed"] == 0
    # The committed tokens before the suspension, and two more generation steps after the resume (a
    # recurrent-state manager commits the prompt only).
    before, after = reference["committed_tokens"]
    assert before > (_blocks(FAMILIES[family]) - 1) * FAMILIES[family].block
    assert after == before + (0 if family in HYBRID else 2)


# ---- eviction priorities ---------------------------------------------------------------------------------------------


def _priorities(manager, family, arm):
    """``cold_tier_offload_min_priority`` = 50. A prompt of the default priority (35) and a prompt whose tokens
    are retained with priority 80 are ended. (1) Default-priority fillers: pressure takes the lowest priority
    first and DROPS pages below the floor instead of offloading them: the first prompt is gone, the retained
    one stays on the GPU. (2) Fillers retained with priority 80 as well: now the retained prompt is the oldest
    of its priority; it is offloaded (at or above the floor) and reused from below the GPU."""
    from tensorrt_llm.bindings.executor import KvCacheRetentionConfig

    def retained():
        return dict(
            kv_cache_retention_config=KvCacheRetentionConfig(
                [KvCacheRetentionConfig.TokenRangeRetentionConfig(0, None, 80)], decode_retention_priority=80
            )
        )

    blocks = _blocks(family)
    low_tokens = prompt(family, blocks, seed=1000)
    high_tokens = prompt(family, blocks, seed=300000)
    low = request(1, low_tokens)
    high = request(2, high_tokens, **retained())
    run_prompt(manager, low)
    cache = run_prompt(manager, high)
    groups = history_groups(manager, cache)
    priorities = sorted({int(priority) for group in groups for priority in cache.get_page_priorities(group)})
    end(manager, low)
    end(manager, high)

    def dropped_by_priority():
        return [
            sum(int(stats.priority_dropped_blocks) for stats in manager.impl.get_storage_statistics(CacheLevel(level)))
            for level in range(len(manager.impl.cache_tier_list))
        ]

    # (1) Sixty default-priority fillers (several times what GPU level 0 holds).
    for index in range(60):
        filler = request(3000 + index, prompt(family, blocks, seed=100000 * (3000 + index)))
        run_prompt(manager, filler)
        end(manager, filler)
    dropped_after_1 = dropped_by_priority()
    # Everything that was pushed so far is below the floor: main never offloads such a page, so nothing but
    # the retained prompt (which is still on the GPU) can be below the GPU now.
    below_the_gpu_after_1 = [sum(in_use(manager, level)) for level in range(gpu_levels(manager), len(levels(manager)))]
    left_gpu_lo = [sum(evicted(manager, level)) for level in range(1, gpu_levels(manager))]
    # The account of gpu.lo after these fillers (a manager with a low GPU level): the pages that ENTERED it (the
    # method's moves, by the native counters), the pages in it now, and the pages the level-mix runtime counted
    # as displaced by a transfer that needed room there. The difference "entered - in it" left the level.
    gpu_lo = {}
    if gpu_levels(manager) == 2 and hasattr(manager.impl, "get_level_counters"):
        counted = manager.impl.get_level_counters()
        gpu_lo = dict(
            entered=sum(int(pages) for _src, dst, _group, _cause, pages in counted["moved"] if int(dst) == 1),
            moved_on_by_the_native_counters=sum(
                int(pages) for src, _dst, _group, _cause, pages in counted["moved"] if int(src) == 1
            ),
            in_use=sum(in_use(manager, 1)),
            dropped_there_by_the_native_counters=sum(
                int(pages) for level, _group, pages in counted["dropped"] if int(level) == 1
            ),
            displaced_by_transfers=sum(
                pages for (level, _pool_group), pages in manager._level_mix_displaced_pages().items() if level == 1
            ),
            released_with_their_block=sum(
                pages for (level, _pool_group), pages in manager._level_mix_released_pages().items() if level == 1
            ),
            # What the scenario itself knows: every prompt so far (62) had its middle blocks moved once.
            moved_by_the_scenario=62 * (blocks - 2 * (family.kept // family.block)),
            released_in_the_statistics=sum(
                int(row.get("releasedBlocks", 0)) for row in manager.get_iteration_stats().storage_stats
                if int(row["cacheLevel"]) == 1
            ),
        )
    again_low = request(11, low_tokens + [7])
    reused_low = int(prefill(manager, again_low).num_committed_tokens)
    finish_context(manager, [again_low])
    end(manager, again_low)
    # (2) Retained fillers until the retained prompt's pages have left the GPU levels.
    fillers = push_out(manager, family, blocks_each=blocks, through_levels=gpu_levels(manager), extra=blocks,
                       first_id=4000, groups=groups, request_fields=retained)
    again_high = request(12, high_tokens + [7], **retained())
    cache = prefill(manager, again_high)
    reused_high = int(cache.num_committed_tokens)
    by_level = [int(count) for count in cache.cached_tokens_by_level]
    finish_context(manager, [again_high])
    end(manager, again_high)
    return dict(
        priorities_of_the_retained_prompt=priorities,
        default_priority_prompt_reused=reused_low,
        default_priority_pages_were_dropped=sum(dropped_after_1) > 0,
        pages_below_the_floor_that_reached_a_level_below_the_gpu=sum(below_the_gpu_after_1),
        pages_in_use_below_the_gpu_after_the_default_fillers=below_the_gpu_after_1,
        pages_evicted_from_gpu_lo_by_the_default_fillers=left_gpu_lo,
        gpu_lo_account_after_the_default_fillers=gpu_lo,
        dropped_for_lack_of_room_by_level=dropped(manager),
        retained_prompt_reused=reused_high,
        retained_prompt_came_from_below_the_gpu=sum(by_level[gpu_levels(manager):]) > 0,
        pushed_out=fillers < MAX_FILLERS,
        priority_dropped_by_level=dropped_after_1,
        retained_prompt_tokens_by_level=by_level,
        retained_fillers=fillers,
    )


@needs_gpu
@pytest.mark.parametrize("family", list(FAMILIES))
def test_offload_priority_floor_and_retention(family):
    kv = dict(SMALL[family], cold_tier_offload_min_priority=50)
    results = run_arms(family, _priorities, kv=kv, level_mix=FAMILIES[family].pressure_level_mix)
    keys = ["priorities_of_the_retained_prompt", "default_priority_prompt_reused", "default_priority_pages_were_dropped",
            "pages_below_the_floor_that_reached_a_level_below_the_gpu", "retained_prompt_reused",
            "retained_prompt_came_from_below_the_gpu", "pushed_out"]
    def every_page_that_left_gpu_lo_is_counted(account):
        # The method moved the middle of every prompt into gpu.lo (the scenario's own count). A page that is no
        # longer there left in one of two ways, and each is counted:
        # - a later transfer needed room in gpu.lo: the page was dropped there (it is below the offload floor)
        #   or moved on; the native counters count it AT gpu.lo, and the runtime counts it as displaced by a
        #   transfer (Kimi K3's class here: its gpu.lo is small);
        # - its prompt lost its first block (dropped from level 0 under pressure, below the floor) and was
        #   pruned from the reuse tree, its pages in gpu.lo included: no native statistic counts these, the
        #   statistics report them as "released" (GLM-5.2's class and the plain manager here).
        left = account.get("entered", 0) - account.get("in_use", 0)
        native = account.get("moved_on_by_the_native_counters", 0) + account.get("dropped_there_by_the_native_counters", 0)
        return (
            account.get("entered") == account["moved_by_the_scenario"]
            and account["in_use"] > 0
            and account["released_with_their_block"] + native == left
            and account["displaced_by_transfers"] == native
            and account["released_in_the_statistics"] == account["released_with_their_block"]
        )

    problems = judge("eviction priorities: offload floor and retention priority", family, results, keys,
                     _pinned("priorities", family),
                     ["priority_dropped_by_level", "pages_in_use_below_the_gpu_after_the_default_fillers",
                      "pages_evicted_from_gpu_lo_by_the_default_fillers", "dropped_for_lack_of_room_by_level",
                      "retained_prompt_tokens_by_level", "retained_fillers", "gpu_lo_account_after_the_default_fillers"],
                     require={"first_last_n": {"gpu_lo_account_after_the_default_fillers": every_page_that_left_gpu_lo_is_counted}})
    assert not problems, "\n".join(problems)
    reference = results["nothing"]
    assert reference["default_priority_prompt_reused"] == 0 and reference["default_priority_pages_were_dropped"]
    assert reference["retained_prompt_reused"] > 0 and reference["retained_prompt_came_from_below_the_gpu"]


# ---- reuse policies --------------------------------------------------------------------------------------------------


def _conversation(manager, family, arm):
    """Turn 1 (a prompt and 40 generated tokens) ends; turn 2 sends turn 1's prompt, its answer and more. What
    turn 2 reuses depends on the reuse policy: the generated tokens are committed under ``all_reusable``."""
    pages = Pages(manager)
    blocks = _blocks(family) - 2
    tokens = prompt(family, blocks)
    one = request(1, tokens, max_new_tokens=64)
    run_prompt(manager, one, pages)
    start_generation(one, token=7)
    generate(manager, one, 39, token=11)
    cache = manager.kv_cache_map[1]
    committed_turn1 = int(cache.num_committed_tokens)
    end(manager, one)
    answer = [7] + [11] * 39
    two = request(2, tokens + answer + [900000 + token for token in range(family.block)])
    cache = prefill(manager, two)
    reused = int(cache.num_committed_tokens)
    pages.fill(2, share_from=1)
    found = pages.check(2, blocks=min(reused // family.block, blocks))
    finish_context(manager, [two])
    end(manager, two)
    return dict(committed_turn1=committed_turn1, reused_turn2=reused, prompt_tokens=len(tokens),
                encode_low=conversions(manager).get("ENCODE_LOW", 0),
                decode_low=conversions(manager).get("DECODE_LOW", 0), **_found(found))


CONVERSATION_KEYS = ["committed_turn1", "reused_turn2", "pages_changed", "pages_present", "pages_missing"]


@needs_gpu
@pytest.mark.parametrize("policy", ["all_reusable", "per_request", "per_conversation"])
@pytest.mark.parametrize("family", list(FAMILIES))
def test_reuse_policy(family, policy):
    from tensorrt_llm.llmapi.llm_args import BlockReuseConfig

    results = run_arms(family, _conversation, kv=dict(block_reuse_config=BlockReuseConfig(policy=policy)))
    # With gpu.lo, where the arm runs: the method moved blocks of the committed prompt, turn 2 reads them where
    # they are, nothing was decoded.
    moved = {"pages_in_gpu_lo": positive, "encode_low": positive, "decode_low": 0}
    refused = _pinned(f"policy_{policy}", family).get("first_last_n", ("WORKS",))[0] == "REFUSED"
    problems = judge(f"reuse policy {policy}: a second turn reuses the first", family, results, CONVERSATION_KEYS,
                     _pinned(f"policy_{policy}", family), ["pages_in_gpu_lo", "encode_low", "decode_low"],
                     require=None if refused else {"first_last_n": moved})
    assert not problems, "\n".join(problems)
    # The reference: turn 2 reuses turn 1's prompt, and under all_reusable its answer too (all but the last
    # generated token, which was never fed back).
    reference = results["nothing"]
    # (A recurrent-state manager commits and reuses the prompt only, under every policy.)
    expected = reference["prompt_tokens"] + (39 if policy == "all_reusable" and family not in HYBRID else 0)
    assert reference["committed_turn1"] == expected and reference["reused_turn2"] == expected
    assert reference["pages_changed"] == 0


@needs_gpu
@pytest.mark.parametrize("policy", ["per_request", "per_conversation"])
@pytest.mark.parametrize("family", ["glm52", "dsv4"])
def test_a_reuse_policy_that_commits_only_the_prompt_is_one_warning(family, policy, monkeypatch):
    """First N / last N with ``per_request`` / ``per_conversation`` is no longer refused: the manager starts
    with its four levels and says ONCE that the prompt's blocks move and the generated blocks stay in gpu.hi.
    Cold page offloading (no method that moves pages) says nothing."""
    from test_level_mix_compat_common import start

    from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_wiring as wiring
    from tensorrt_llm.llmapi.llm_args import BlockReuseConfig

    said = []
    original = wiring.logger.warning
    monkeypatch.setattr(wiring.logger, "warning", lambda message, *more: (said.append(str(message)), original(message, *more)))
    for arm, expected in (("first_last_n", 1), ("cold_page", 0)):
        del said[:]
        started = start(family, arm, kv=dict(block_reuse_config=BlockReuseConfig(policy=policy)))
        try:
            assert not started.refused, started.detail
            about_the_policy = [message for message in said if f"block_reuse_config.policy={policy!r}" in message]
            assert len(about_the_policy) == expected, said
            if expected:
                assert "the generated blocks stay in gpu.hi" in about_the_policy[0]
                assert started.facts["levels"] == ("gpu.hi", "gpu.lo", "host.hi", "host.lo")
        finally:
            started.close()


@needs_gpu
@pytest.mark.parametrize("family", list(FAMILIES))
def test_block_reuse_off(family):
    if family in HYBRID:
        not_run("block reuse off", family,
                "the scenario's driver does not fit a recurrent-state manager without block reuse: the reference "
                "itself raises 'User-provided base page indices is too short' (seen in run cf-t0a); the start-up "
                "row covers the family")
    results = run_arms(family, _reuse, kv=dict(enable_block_reuse=False))
    problems = judge("block reuse off", family, results, REUSE_KEYS, _pinned("reuse_off", family), REUSE_SHOW)
    assert not problems, "\n".join(problems)
    assert results["nothing"]["reused_tokens"] == 0


# ---- two running requests that share a prefix -------------------------------------------------------------------------


def _shared_prefix(manager, family, arm):
    """Two requests with the same prompt run at once: the second reuses the first's committed blocks while the
    first still holds them; both generate; both find every byte."""
    pages = Pages(manager)
    blocks = _blocks(family)
    tokens = prompt(family, blocks)
    # (A recurrent-state manager reuses up to a state snapshot, taken at the end of the first prompt: there the
    # first prompt is the whole blocks, so that its end is a prefix of the second.)
    one = request(1, tokens + ([] if family.name in HYBRID else [5]), max_new_tokens=64)
    run_prompt(manager, one, pages)
    start_generation(one)
    two = request(2, tokens + [6], max_new_tokens=64)
    cache_two = prefill(manager, two)
    reused = int(cache_two.num_committed_tokens)
    pages.fill(2, share_from=1)
    finish_context(manager, [two])
    start_generation(two)
    for _ in range(4):
        generate(manager, one, 1)
        generate(manager, two, 1)
    found_one = pages.check(1, blocks=blocks)
    found_two = pages.check(2, blocks=blocks)
    cache_one = manager.kv_cache_map[1]
    shared = sum(
        1
        for a, b, c, d in zip(
            cache_one.get_base_page_indices(0), cache_two.get_base_page_indices(0),
            block_levels(manager, cache_one, 0), block_levels(manager, cache_two, 0),
        )
        if c == d == "gpu.hi" and int(a) == int(b)
    )
    result = dict(
        reused_by_the_second=reused,
        pages_changed=found_one["changed"] + found_two["changed"],
        pages_present=found_one["same"] + found_one["low"] + found_two["same"] + found_two["low"],
        pages_missing=found_one["absent"] + found_two["absent"],
        pages_in_gpu_lo=found_one["low"] + found_two["low"],
        level0_pages_shared=shared,
        levels_first="".join("L" if level == "gpu.lo" else ("H" if level == "gpu.hi" else "-") for level in _history_levels(manager, cache_one)),
        levels_second="".join("L" if level == "gpu.lo" else ("H" if level == "gpu.hi" else "-") for level in _history_levels(manager, cache_two)),
        encode_low=conversions(manager).get("ENCODE_LOW", 0),
    )
    end(manager, one)
    end(manager, two)
    return result


@needs_gpu
@pytest.mark.parametrize("family", list(FAMILIES))
def test_two_running_requests_share_a_prefix(family):
    results = run_arms(family, _shared_prefix)
    keys = ["reused_by_the_second", "pages_changed", "pages_present", "pages_missing"]
    # With gpu.lo: the shared middle blocks are in gpu.lo for BOTH requests and were quantized once.
    low = _low_blocks(family)
    moved = {"levels_first": with_low_blocks(low), "levels_second": with_low_blocks(low), "pages_in_gpu_lo": 2 * low,
             "encode_low": low}
    problems = judge("block reuse: a prefix shared by two running requests", family, results, keys,
                     _pinned("shared", family), ["levels_first", "levels_second", "pages_in_gpu_lo", "level0_pages_shared", "encode_low"],
                     require={"first_last_n": moved})
    assert not problems, "\n".join(problems)
    reference = results["nothing"]
    assert reference["pages_changed"] == 0
    assert reference["reused_by_the_second"] == _blocks(FAMILIES[family]) * FAMILIES[family].block


# ---- warm-up: dummy requests ------------------------------------------------------------------------------------------


def _warm_up(manager, family, arm):
    """The executor's warm-up: dummy context and generation requests are added and freed; the manager is as
    empty afterwards as before."""
    from test_level_mix_compat_common import in_use

    before = [in_use(manager, level) for level in range(len(manager.impl.cache_tier_list))]
    context = manager.add_dummy_requests([901, 902], token_nums=[3 * family.block, family.block + 5])
    generation = manager.add_dummy_requests([903], token_nums=[2 * family.block + 1], is_gen=True)
    held = sum(in_use(manager, 0))
    for one in list(context or []) + list(generation or []):
        manager.free_resources(one)
    after = [in_use(manager, level) for level in range(len(manager.impl.cache_tier_list))]
    return dict(
        dummy_requests=(len(context or []), len(generation or [])),
        pages_held_by_the_dummies=held > 0,
        empty_again=[sum(level) for level in after] == [sum(level) for level in before],
        requests_left=len(manager.kv_cache_map),
    )


@needs_gpu
@pytest.mark.parametrize("family", list(FAMILIES))
def test_warm_up_dummy_requests(family):
    results = run_arms(family, _warm_up)
    keys = ["dummy_requests", "pages_held_by_the_dummies", "empty_again", "requests_left"]
    problems = judge("warm-up (dummy requests)", family, results, keys, _pinned("warm_up", family))
    assert not problems, "\n".join(problems)
    # (This row cannot depend on a level method: dummy requests commit nothing, so no method has a block to move.)
    reference = results["nothing"]
    assert reference["dummy_requests"] == (2, 1) and reference["pages_held_by_the_dummies"]
    assert reference["empty_again"] and reference["requests_left"] == 0


# ---- the longest request ---------------------------------------------------------------------------------------------


def _longest_request(manager, family, arm):
    """The longest prompt (in blocks) an empty manager admits as one request, the way the scheduler asks: first
    the level method's own refusal (``level_mix_refusal``; main has none), then the allocation. Main's rule is
    "what the GPU level holds"; with a level method a request must fit gpu.hi by itself."""
    longest, refusal = 0, None
    limit_blocks = int(manager.max_seq_len) // family.block
    for blocks in range(4, limit_blocks + 1, 4):
        one = request(blocks, prompt(family, blocks, seed=10000 * blocks, extra=-1))
        sentence = manager.level_mix_refusal(one) if hasattr(manager, "level_mix_refusal") else None
        taken = False
        if sentence is None:
            try:
                taken = bool(manager.prepare_context(one)) and bool(
                    manager.resize_context(one, one.prompt_len - one.context_current_position)
                )
            except Exception as error:  # main raises for a request beyond its page table
                sentence = f"raised {type(error).__name__}: {error}"
        if taken:
            longest = blocks
            finish_context(manager, [one])
        if one.py_request_id in manager.kv_cache_map:
            end(manager, one)
        if not taken:
            refusal = sentence or "the allocation answered False"
            break
    return dict(longest_prompt_blocks=longest, max_seq_len_blocks=limit_blocks,
                first_refusal=(refusal or "none up to max_seq_len")[:200],
                gpu_blocks_reported=int(manager.get_kv_cache_stats().max_num_blocks),
                slots_by_level=slots(manager))


# A GPU budget of 4096 tokens and requests of up to 4096 tokens: the budget, not max_seq_len, bounds a request.
LONGEST = {
    "glm52": dict(kv=dict(max_tokens=4096, host_cache_size=96 << 20), max_seq_len=4096),
    "dense": dict(kv=dict(max_tokens=4096, host_cache_size=96 << 20), max_seq_len=4096),
    "dsv4": dict(kv=dict(max_tokens=4096, host_cache_size=3 << 30), max_seq_len=4096, max_input_len=4096,
                 max_num_tokens=4100),
    "k3": dict(kv=dict(max_tokens=4096, host_cache_size=12 << 30), max_seq_len=4096),
}
# The longest prompt of the reference, in blocks: what the GPU level of 4096 tokens holds (GLM-5.2's class keeps
# indexer keys beside the latent, so the budget buys fewer blocks), or max_seq_len (DeepSeek-V4: 4096 tokens).
LONGEST_REFERENCE = {"glm52": 112, "dense": 128, "dsv4": 32}


@needs_gpu
@pytest.mark.parametrize("family", list(FAMILIES))
def test_longest_request(family):
    results = run_arms(family, _longest_request, **LONGEST[family])
    problems = judge("the longest request (admission)", family, results, ["longest_prompt_blocks", "max_seq_len_blocks"],
                     _pinned("longest", family), ["gpu_blocks_reported", "slots_by_level", "first_refusal"])
    assert not problems, "\n".join(problems)
    if family in LONGEST_REFERENCE:
        assert results["nothing"]["longest_prompt_blocks"] == LONGEST_REFERENCE[family]
    assert results["nothing"]["longest_prompt_blocks"] > 0


# ---- main's own cold-page compression, and the same configuration together with a level method ------------------------


@needs_gpu
@pytest.mark.parametrize("family", list(FAMILIES))
def test_mains_cold_page_compression_config(family):
    """``kv_cache_compression_config: quantization_for_cold_page`` in every arm. The reference arm IS main's
    cold-page compression (its codec below the GPU, no level list). With a level method the same field only
    gives the options of the low codec, where the family's low format is main's page."""
    from tensorrt_llm.llmapi.llm_args import ColdPageQuantizationCompressionConfig

    results = run_arms(family, _pressure, kv=SMALL[family], level_mix=FAMILIES[family].pressure_level_mix,
                       compression_config=lambda arm: ColdPageQuantizationCompressionConfig())
    keys = PRESSURE_KEYS + ["level0_bytes_digest"]
    problems = judge("main's cold-page compression (kv_cache_compression_config: quantization_for_cold_page)",
                     family, results, keys, _pinned("mains_cold_page", family), PRESSURE_SHOW)
    assert not problems, "\n".join(problems)
    if "refused" not in results["nothing"]:
        assert results["nothing"]["pushed_out"] and results["nothing"]["reused_from_below_the_gpu"]


# The cold-page method with main's window, per family: what its arm shows BY ITSELF. The kept head and tail
# (first N = last N = the family's kept tokens) leave the GPU as they are (host.hi) and return byte for byte; the
# rest is quantized (host.lo) and returns lossy.
WINDOW_KEPT_AND_QUANTIZED = {
    "reused_tokens": 256,
    "tokens_by_level": [0, 128, 128],  # gpu.hi, host.hi (the kept blocks), host.lo (the rest)
    "pages_present": 4,
    "pages_changed": 4,
    "pages_missing": 0,
}
WINDOW_ARM = {
    "glm52": WINDOW_KEPT_AND_QUANTIZED,
    "dense": WINDOW_KEPT_AND_QUANTIZED,
    # TO FIX (the cold-page window task, notes/cpw; work item 17): on DeepSeek-V4 under this load the prompt is
    # NOT reused. The window's layout gives host.hi its share of the host, where only the compressed history
    # holds slots; the sliding-window caches and the compressor state keep slots in host.lo only (151 and 140
    # here), the 86 filler prompts overflow them, the first prompt's pages are dropped for lack of room, and a
    # prompt without them cannot be reused. Cold page offloading without the window reuses it under the same
    # load (test_memory_pressure_and_reuse_from_below_the_gpu).
    "dsv4": {"reused_tokens": 0, "reused_from_below_the_gpu": False},
}
WINDOW_DIFFERS_FROM_MAINS = (
    "DIFFERENT",
    {"pages_changed": 4, "pages_missing": 0, "level0_bytes_digest": None},
    "intended: main keeps the first / last N TOKENS in high-precision layers of its own (so every page of the "
    "low layer comes back lossy, and this test finds the kept tokens in pages it did not write); the cold-page "
    "method of the levels keeps the first / last N BLOCKS as they are in host.hi. The arm is judged by what it "
    "shows itself (WINDOW_ARM)",
)
for _family in ("glm52", "dense"):
    PINNED[("mains_cold_page_window", _family)] = {
        "cold_page": WINDOW_DIFFERS_FROM_MAINS,
        "first_last_n": PINNED[("mains_cold_page", _family)]["first_last_n"],
    }
PINNED[("mains_cold_page_window", "dsv4")] = {
    "nothing": PINNED[("mains_cold_page", "dsv4")]["nothing"],
    "first_last_n": MAINS_CODEC_ON_A_RECORD_FAMILY,
}


@needs_gpu
@pytest.mark.parametrize("family", list(FAMILIES))
def test_mains_cold_page_window(family):
    """Main's cold-page compression with its first / last N window (``mixed_precision_first_n / last_n`` of
    the compression config), through the builder the executor uses: with nothing configured main's own window
    (high-precision layers of its own); with cold page offloading the cold-page METHOD object with the window
    as its option, bound and driven by the resource cycle (levels gpu.hi, host.hi, host.lo)."""
    from tensorrt_llm.llmapi.llm_args import ColdPageQuantizationCompressionConfig

    if family in HYBRID:
        not_run("main's cold-page first / last N window (mixed_precision_first_n / last_n of the compression config)",
                family, "not driven on a recurrent-state manager by this file (the window task's own tests, "
                "test_cold_page_window_levels.py, run DSACacheManagerV2 and DeepseekV4CacheManager)")

    def config(arm):
        kept = FAMILIES[family].kept
        return ColdPageQuantizationCompressionConfig(mixed_precision_first_n=kept, mixed_precision_last_n=kept)

    results = run_arms(family, _pressure, kv=SMALL[family], level_mix=FAMILIES[family].pressure_level_mix,
                       compression_config=config)
    keys = PRESSURE_KEYS + ["level0_bytes_digest"]
    problems = judge("main's cold-page first / last N window (mixed_precision_first_n / last_n of the compression config)",
                     family, results, keys, _pinned("mains_cold_page_window", family), PRESSURE_SHOW,
                     require={"cold_page": WINDOW_ARM[family]})
    assert not problems, "\n".join(problems)
    # The arm builds the window's levels: a high and a low level below the GPU, no low GPU level.
    assert tuple(results["cold_page"]["levels"]) == ("gpu.hi", "host.hi", "host.lo")
    if "refused" not in results["nothing"]:
        # Main's own window: the prompt is pushed out and reused from below the GPU.
        reference = results["nothing"]
        assert reference["pushed_out"] and reference["reused_from_below_the_gpu"]
        assert reference["reused_tokens"] == _blocks(FAMILIES[family]) * FAMILIES[family].block
