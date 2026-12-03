# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Level-mix compatibility, part 4: the layouts other model families bring, in three arms.

Sliding windows, sink tokens and the reuse policies of a window layer (REQUIRED / OPTIONAL / PRIVATE /
SINK_REQUIRED_ONLY) on the plain ``KVCacheManagerV2``; DeepSeek-V4's own sliding-window life cycles; beam
search (the reference on the plain manager; the arms are refused at start-up today); recurrent state and
snapshot commits, with and without a replay region, on a real ``NemotronHybridCacheManager``.

Arms: nothing configured (the reference), cold page offloading (no low GPU level), first N / last N (builds
gpu.lo where the family reads one). See ``test_level_mix_compat_common.py`` for the record and ``judge``;
``PINNED`` holds what is not equal to the reference today, each with "intended" or "TO FIX".
"""

import pytest
import torch
from test_level_mix_compat_common import (  # noqa: F401  (clean_switch is an autouse fixture)
    ARMS,
    FAMILIES,
    Pages,
    block_levels,
    clean_switch,
    conversions,
    end,
    generation_batch,
    judge,
    levels,
    lossy,
    needs_gpu,
    pinned,
    prompt,
    record,
    reset_switch,
    run_arms,
    run_prompt,
    start_generation,
    with_low_blocks,
)
from test_level_mix_compat_requests import (
    PRESSURE_ARMS,
    PRESSURE_KEYS,
    PRESSURE_MOVED,
    PRESSURE_SHOW,
    REUSE_KEYS,
    REUSE_SHOW,
)
from test_level_mix_compat_requests import _pressure as pressure_scenario
from test_level_mix_compat_requests import _reuse as reuse_scenario

from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, SamplingConfig
from tensorrt_llm.bindings import DataType

# (test, family) -> arm -> (status, what, note); see common.judge. What is NOT as the reference today.
BEAMS_REFUSED_WITH_GPU_LO = (
    "REFUSED",
    "beam search (max_beam_width=2) with a low-precision GPU level: the readers of that level build one "
    "two-level page table per request, not one per beam",
    "a real conflict (work item 37: the two-level read with beams); without a low GPU level beams run",
)
BEAMS_NOT_ON_THE_STAGING = (
    "NARROWED",
    None,
    "intended today: the plain manager reads gpu.lo through main's staging, which is not validated with beam "
    "search (a reason of level_mix_staging.dense_staging_unsupported_reasons), so the method is inactive and "
    "main's levels run (one warning); work item 37 for the two-level read with beams",
)
HYBRID_LOSSY = (
    "DIFFERENT",
    {"attention_bytes_equal": False},
    "intended: the attention pages are stored lossily, as main's cold-page compression stores them; the "
    "recurrent state returns bit for bit; with the lossless format (cold_page_raw) every byte returns",
)
HYBRID_NARROWED = (
    "NARROWED",
    None,
    "TO FIX (work item 42): the hybrid manager declares no reader for gpu.lo, so first N / last N builds no low "
    "level on it and main's levels run",
)
PINNED = {
    ("beams", "glm52"): {"first_last_n": BEAMS_REFUSED_WITH_GPU_LO},
    ("beams", "dsv4"): {"first_last_n": BEAMS_REFUSED_WITH_GPU_LO},
    ("beams", "dense"): {"first_last_n": BEAMS_NOT_ON_THE_STAGING},
    ("hybrid_snapshots", "hybrid"): {"cold_page": HYBRID_LOSSY, "first_last_n": HYBRID_NARROWED},
    ("hybrid_replay", "hybrid"): {"cold_page": HYBRID_LOSSY, "first_last_n": HYBRID_NARROWED},
}
# Every page that left the GPU came back with other bytes: the 8 pages of the full-history layer and the window
# layer's (2, or 3 with sink tokens).
for _shape, _changed in (("max_attention_window", 10), ("REQUIRED", 10), ("REQUIRED_with_sinks", 11),
                         ("OPTIONAL_with_sinks", 11), ("PRIVATE_with_sinks", 11), ("SINK_REQUIRED_ONLY", 11)):
    PINNED[(f"window_pressure_{_shape}", "dense")] = {"cold_page": lossy(_changed, 0)}
# The pages of the WINDOW layer that the reference itself reports as "changed": under these reuse policies a
# second request does not share the first request's window pages, so they hold what the second request wrote.
# (The full-history layer's pages are compared with what was written, in every layout: 0 changed.)
WINDOW_PAGES_NOT_SHARED = {"OPTIONAL_with_sinks": 3, "PRIVATE_with_sinks": 3, "SINK_REQUIRED_ONLY": 2}


def _pinned(test, family):
    return pinned(PINNED, test, family)


SMALL = dict(max_tokens=1536, host_cache_size=96 << 20)


# ---- sliding windows and sink tokens on the plain manager -------------------------------------------------------------


def _window_layers(reuse_policy, sink_tokens):
    """Two layers of the plain manager: layer 0 keeps a 64-token sliding window (and ``sink_tokens`` attention
    sinks) with the given reuse policy, layer 1 the full history."""
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
        KVCacheLayerOwner,
        KVCacheLayerSpec,
        Role,
    )
    from tensorrt_llm.runtime.kv_cache_manager_v2 import ReusePolicy

    common = dict(owner=KVCacheLayerOwner.TARGET, dtype=DataType.FP8, num_kv_heads=2, head_dim=64,
                  buffer_roles=(Role.KEY, Role.VALUE))
    return (
        KVCacheLayerSpec(global_layer_id=0, sliding_window_size=64, num_sink_tokens=sink_tokens,
                         reuse_policy=getattr(ReusePolicy, reuse_policy), **common),
        KVCacheLayerSpec(global_layer_id=1, **common),
    )


WINDOW_SHAPES = {
    "max_attention_window": dict(kv=dict(max_attention_window=[64, 2048])),
    "REQUIRED": dict(layer_specs=lambda arm: _window_layers("REQUIRED", None)),
    "REQUIRED_with_sinks": dict(layer_specs=lambda arm: _window_layers("REQUIRED", 32)),
    "OPTIONAL_with_sinks": dict(layer_specs=lambda arm: _window_layers("OPTIONAL", 32)),
    "PRIVATE_with_sinks": dict(layer_specs=lambda arm: _window_layers("PRIVATE", 32)),
    "SINK_REQUIRED_ONLY": dict(layer_specs=lambda arm: _window_layers("SINK_REQUIRED_ONLY", 32)),
}


@needs_gpu
@pytest.mark.parametrize("shape", list(WINDOW_SHAPES))
def test_sliding_window_and_sink_tokens_reuse(shape):
    """Block reuse with a window layer next to a full-history layer, without memory pressure."""
    results = run_arms("dense", reuse_scenario, **WINDOW_SHAPES[shape])
    # With gpu.lo: the middle blocks of the full-history layer moved (the window layer holds no slots there).
    moved = {"first_request_levels": with_low_blocks(4), "pages_in_gpu_lo": 4, "encode_low": 4, "decode_low": 0}
    problems = judge(f"sliding window / sink tokens ({shape}): block reuse", "dense", results,
                     REUSE_KEYS + ["full_history_pages_changed"],
                     _pinned(f"window_reuse_{shape}", "dense"), REUSE_SHOW, require={"first_last_n": moved})
    assert not problems, "\n".join(problems)
    _check_window_reference(results["nothing"], shape)


def _check_window_reference(reference, shape):
    """The reference of a window layout, against what was WRITTEN: every reused block of the full-history layer
    holds the first request's bytes; the window layer's pages do too where its reuse policy shares them."""
    assert reference["reused_tokens"] == 256
    assert reference["full_history_pages_changed"] == 0
    assert reference["pages_changed"] == WINDOW_PAGES_NOT_SHARED.get(shape, 0)


@needs_gpu
@pytest.mark.parametrize("shape", list(WINDOW_SHAPES))
def test_sliding_window_and_sink_tokens_under_pressure(shape):
    """The same layouts when pages leave the GPU and are reused from the host."""
    arguments = dict(WINDOW_SHAPES[shape])
    kv = dict(SMALL, **arguments.pop("kv", {}))
    results = run_arms("dense", pressure_scenario, arms=PRESSURE_ARMS, kv=kv, **arguments)
    problems = judge(f"sliding window / sink tokens ({shape}): memory pressure", "dense", results, PRESSURE_KEYS,
                     _pinned(f"window_pressure_{shape}", "dense"), PRESSURE_SHOW, require={"first_last_n": PRESSURE_MOVED})
    assert not problems, "\n".join(problems)
    reference = results["nothing"]
    _check_window_reference(reference, shape)
    assert reference["pushed_out"] and reference["reused_from_below_the_gpu"]
    # The lossless arm returns the full-history layer byte for byte as well.
    assert results["cold_page_raw"]["full_history_pages_changed"] == 0


# ---- beam search (the plain manager) ----------------------------------------------------------------------------------


def _beams(manager, family, arm):
    """Two beams: the prompt is one beam, generation widens the cache to two and each step grows both."""
    pages = Pages(manager)
    one = LlmRequest(request_id=1, max_new_tokens=32, input_tokens=prompt(family, 4, extra=5),
                     sampling_config=SamplingConfig(2), is_streaming=False)
    run_prompt(manager, one, pages)
    cache = manager.kv_cache_map[1]
    start_generation(one)
    one.add_new_token(7, 1)
    widths, capacities = [], []
    for _ in range(family.block + 4):
        assert manager.try_allocate_generation(one)
        one.add_new_token(11, 0)
        one.add_new_token(12, 1)
        manager.update_resources(generation_batch([one]))
        widths.append(int(cache.beam_width))
        capacities.append(int(cache.capacity))
    found = pages.check(1, blocks=4)
    result = dict(beam_width=widths[-1], capacity=capacities[-1], pages_changed=found["changed"],
                  pages_present=found["same"] + found["low"])
    end(manager, one)
    return result


BEAM_FAMILIES = ("glm52", "dsv4", "dense")  # main refuses beam search on a recurrent-state manager (Kimi K3)


@needs_gpu
@pytest.mark.parametrize("family", BEAM_FAMILIES)
def test_beam_search(family):
    """Two beams in every arm. Cold page offloading builds no low GPU level and runs them as the reference
    does; with a low GPU level beams are refused (the plain manager: its staging does not read them, so the
    method is inactive)."""
    results = run_arms(family, _beams, max_beam_width=2)
    problems = judge("beam search (two beams)", family, results, ["beam_width", "capacity", "pages_changed", "pages_present"],
                     _pinned("beams", family))
    assert not problems, "\n".join(problems)
    assert results["cold_page"]["beam_width"] == 2 and tuple(results["cold_page"]["levels"]) == ("gpu.hi", "host.lo")
    reference = results["nothing"]
    assert reference["beam_width"] == 2 and reference["pages_changed"] == 0 and reference["pages_present"] > 0


@needs_gpu
@pytest.mark.parametrize("family", BEAM_FAMILIES)
def test_beam_search_with_the_cold_page_window(family):
    """Main refuses beams for its own cold-page window (the argument check); the cold-page method with the
    window as its option does too, with its sentence, when a manager is built with beams."""
    from test_level_mix_compat_common import start

    from tensorrt_llm.llmapi.llm_args import ColdPageQuantizationCompressionConfig

    kept = FAMILIES[family].kept
    window = ColdPageQuantizationCompressionConfig(mixed_precision_first_n=kept, mixed_precision_last_n=kept)
    started = start(family, "cold_page", compression_config=window, max_beam_width=2)
    try:
        record("beam search with the cold-page first / last N window", family, "cold_page", started.status, started.detail)
        assert started.refused, started.detail
        assert "beam search (max_beam_width=2) with the cold-page first / last N window" in started.message
    finally:
        started.close()
    # One beam: the same layout starts.
    started = start(family, "cold_page", compression_config=window)
    try:
        assert not started.refused and started.facts["levels"] == ("gpu.hi", "host.hi", "host.lo"), started.detail
    finally:
        started.close()


# ---- locality domains (mock localization: the KV cache IS split into domains) ------------------------------------------


def _place_requests(monkeypatch):
    """What the executor does for a new request of a localized manager: ask the manager for its domain."""
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

    original = KVCacheManagerV2.prepare_context

    def patched(self, req, *arguments, **keywords):
        if self.num_locality_domains > 1 and getattr(req, "py_locality_domain_id", None) is None:
            req.py_locality_domain_id = self.pick_locality_domain()
        return original(self, req, *arguments, **keywords)

    monkeypatch.setattr(KVCacheManagerV2, "prepare_context", patched)


def _with_domains(scenario):
    def wrapped(manager, family, arm):
        observation = dict(scenario(manager, family, arm))
        observation["domains"] = int(manager.num_locality_domains)
        return observation

    return wrapped


LOCALITY_REFUSED_WITH_GPU_LO = (
    "REFUSED",
    "locality domains with a low-precision GPU level: the native manager splits only the hot GPU tier into "
    "locality domains",
    "a real conflict natively (work item 34): a GPU level below level 0 has no slots per domain",
)
# The plain manager is split into two domains with the mock; GLM-5.2's and DeepSeek-V4's classes resolve one
# domain in these shapes (a property of the classes, in the reference too).
LOCALITY_DOMAINS = {"dense": 2, "glm52": 1, "dsv4": 1}
for _family in LOCALITY_DOMAINS:
    for _test in ("locality_reuse", "locality_pressure"):
        PINNED[(_test, _family)] = {"first_last_n": LOCALITY_REFUSED_WITH_GPU_LO}
PINNED[("locality_pressure", "glm52")]["cold_page"] = lossy(8, 0)
PINNED[("locality_pressure", "dsv4")]["cold_page"] = lossy(6, 2)
PINNED[("locality_pressure", "dense")]["cold_page"] = lossy(8, 0)
# Pipeline parallelism, per rank: the lossy cold-page arm (each rank holds its own layers of every block).
for _rank in (0, 1):
    PINNED[(f"ranks_pressure_{_rank}", "glm52")] = {"cold_page": lossy(8, 0)}
    PINNED[(f"ranks_pressure_{_rank}", "dense")] = {"cold_page": lossy(8, 0)}
    PINNED[(f"ranks_pressure_{_rank}", "dsv4")] = {"cold_page": lossy(6, 2)}


@needs_gpu
@pytest.mark.parametrize("family", list(LOCALITY_DOMAINS))
def test_locality_domains_with_the_mock(family, monkeypatch):
    """``enable_locality_domains`` with ``TRT_LLM_MOCK_LOCALIZATION_SUPPORT=1``. Without a low GPU level (cold
    page offloading) the manager starts, split into the reference's domains, and block reuse and memory
    pressure run as the reference; with a low GPU level it is refused, with the native reason."""
    monkeypatch.setenv("TRT_LLM_MOCK_LOCALIZATION_SUPPORT", "1")
    _place_requests(monkeypatch)
    results = run_arms(family, _with_domains(reuse_scenario), enable_locality_domains=True)
    problems = judge("locality domains (mock localization): block reuse", family, results, REUSE_KEYS + ["domains"],
                     _pinned("locality_reuse", family), REUSE_SHOW)
    assert not problems, "\n".join(problems)
    assert results["nothing"]["domains"] == LOCALITY_DOMAINS[family] and results["nothing"]["pages_changed"] == 0
    assert results["nothing"]["reused_tokens"] == (8 if FAMILIES[family].block == 32 else 6) * FAMILIES[family].block
    kv = dict(max_tokens=4096 if family == "dsv4" else 1536, host_cache_size=(3 << 30) if family == "dsv4" else (96 << 20))
    results = run_arms(family, _with_domains(pressure_scenario), arms=PRESSURE_ARMS, kv=kv, enable_locality_domains=True)
    problems = judge("locality domains (mock localization): memory pressure", family, results, PRESSURE_KEYS + ["domains"],
                     _pinned("locality_pressure", family), PRESSURE_SHOW)
    assert not problems, "\n".join(problems)
    reference = results["nothing"]
    assert reference["domains"] == LOCALITY_DOMAINS[family]
    assert reference["pushed_out"] and reference["reused_from_below_the_gpu"] and reference["pages_changed"] == 0


# ---- pipeline parallelism: both ranks ------------------------------------------------------------------------------------


@needs_gpu
@pytest.mark.parametrize("family", ("glm52", "dsv4", "dense"))
def test_pipeline_parallelism_two_ranks(family, monkeypatch):
    """Two pipeline-parallel ranks, each built in this process as the rank's own manager (one process stands for
    one rank: the collective that agrees the init status answers with the rank's own). On each rank block reuse
    and memory pressure run in every arm as that rank's reference; with a level method both ranks build the same
    level list, split by the same shares."""
    from tensorrt_llm._torch.pyexecutor.kv_cache import kv_cache_manager_v2 as manager_module
    from tensorrt_llm.mapping import Mapping

    monkeypatch.setattr(manager_module, "_sync_kv_cache_manager_init_status", lambda status, mapping: status)
    kv = dict(max_tokens=4096 if family == "dsv4" else 1536, host_cache_size=(3 << 30) if family == "dsv4" else (96 << 20))
    level_names, shares = {}, {}
    for rank in (0, 1):
        mapping = Mapping(world_size=2, rank=rank, pp_size=2)

        def scenario(manager, fam, arm):
            observation = dict(reuse_scenario(manager, fam, arm))
            quotas = [int(manager.impl.get_quota(_cache_level(level))) for level in range(len(levels(manager)))]
            observation["gpu_lo_share"] = round(quotas[1] / (quotas[0] + quotas[1]), 3) if len(quotas) > 2 and levels(manager)[1] == "gpu.lo" else None
            return observation

        results = run_arms(family, scenario, mapping=mapping)
        low = (8 if FAMILIES[family].block == 32 else 6) - 2 * (FAMILIES[family].kept // FAMILIES[family].block)
        moved = {"first_request_levels": with_low_blocks(low), "pages_in_gpu_lo": positive_count, "decode_low": 0}
        problems = judge(f"pipeline parallelism, rank {rank} of 2: block reuse", family, results, REUSE_KEYS,
                         _pinned("ranks_reuse", family), REUSE_SHOW + ["gpu_lo_share"], require={"first_last_n": moved})
        assert not problems, "\n".join(problems)
        assert results["nothing"]["pages_changed"] == 0 and results["nothing"]["reused_tokens"] > 0
        for arm, observation in results.items():
            level_names.setdefault(arm, []).append(tuple(observation["levels"]))
            shares.setdefault(arm, []).append(observation.get("gpu_lo_share"))
        if (family, rank) == ("dsv4", 1):
            # DeepSeek-V4's rank 1 holds the layers with compress ratio 128: its GPU level has 8,192 slots in
            # the reference too, which no few hundred prompts fill. Block reuse (above) is this rank's run.
            record("pipeline parallelism, rank 1 of 2: memory pressure", family, "all", "NOT RUN",
                   "this rank's GPU level (8,192 slots, in the reference too) is not filled by the scenario's prompts")
            continue
        results = run_arms(family, pressure_scenario, arms=PRESSURE_ARMS, kv=kv, mapping=mapping,
                           level_mix=FAMILIES[family].pressure_level_mix)
        problems = judge(f"pipeline parallelism, rank {rank} of 2: memory pressure", family, results, PRESSURE_KEYS,
                         _pinned(f"ranks_pressure_{rank}", family), PRESSURE_SHOW, require={"first_last_n": PRESSURE_MOVED})
        assert not problems, "\n".join(problems)
        assert results["nothing"]["pushed_out"] and results["nothing"]["pages_changed"] == 0
    # Both ranks: the same levels in every arm, and the same share of the GPU budget for gpu.lo.
    for arm, names in level_names.items():
        assert names[0] == names[1], (arm, names)
    assert level_names["first_last_n"][0] == ("gpu.hi", "gpu.lo", "host.hi", "host.lo")
    assert all(share is not None and share > 0 for share in shares["first_last_n"]), shares
    if family != "dsv4":
        # Equal layers on both ranks: the same share of the GPU budget for gpu.lo. (DeepSeek-V4's ranks hold
        # different layers, and each rank's level 0 is raised to hold one longest request of ITS layers, in
        # the reference too; so the shares differ: 0.407 and 0.5 in run cf-d2.)
        assert shares["first_last_n"][0] == shares["first_last_n"][1], shares


def positive_count(value):
    return isinstance(value, int) and value > 0


def _cache_level(index):
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel

    return CacheLevel(index)


# ---- recurrent state and snapshots (a hybrid manager) -----------------------------------------------------------------


@needs_gpu
@pytest.mark.parametrize("replay", [False, True], ids=["snapshots", "snapshots_and_replay_region"])
def test_recurrent_state_and_snapshots(replay):
    """A real ``NemotronHybridCacheManager`` (two Mamba2 layers, two attention layers; a snapshot at the prompt
    end; with ``replay`` also MTP replay, whose history is a request region with a fixed slot count): the
    prompt's attention pages AND its state snapshot are pushed off the GPU and reused. The builder and the
    round trip are the helpers of ``test_level_mix_families.py``."""
    families = pytest.importorskip("test_level_mix_families")
    level_mix = {
        "nothing": None,
        "cold_page": {"mode": "cold_page"},
        "cold_page_raw": {"mode": "cold_page", "low_format": "raw"},
        "first_last_n": dict(families.FIRST_LAST_N, gpu_lo_fraction=0.5),
    }
    results = {}
    for arm in PRESSURE_ARMS:
        reset_switch()
        try:
            manager = families._hybrid_manager(level_mix[arm], replay)
        except (NotImplementedError, ValueError, RuntimeError) as error:
            results[arm] = {"refused": f"{type(error).__name__}: {error}"}
            reset_switch()
            continue
        try:
            names = levels(manager)
            result = families._hybrid_round_trip(manager)
            results[arm] = dict(
                reused_blocks=result.reused_blocks,
                state_returned_bit_for_bit=bool(result.states) and all(bool(torch.all(state == 3)) for state in result.states),
                state_left_the_gpu_and_returned=result.state_pages_restored > 0,
                attention_bytes_equal=families._same_bytes(result),
                tokens_by_level=result.by_level,
                levels=names,
                narrowed=arm != "nothing" and not manager.impl.has_level_table,
                narrowed_why="; ".join(getattr(getattr(manager, "_level_mix_effective", None), "reasons", []) or []),
                snapshot_commits=bool(manager.kv_cache_manager_py_config.commit_min_snapshot),
                regions=len(manager.kv_cache_manager_py_config.regions),
            )
        except Exception as error:
            results[arm] = {"crashed": f"{type(error).__name__}: {error}"}
        finally:
            manager.shutdown()
            reset_switch()
    name = "recurrent state and snapshots" + (" with a replay region" if replay else "")
    keys = ["reused_blocks", "state_returned_bit_for_bit", "state_left_the_gpu_and_returned", "attention_bytes_equal",
            "snapshot_commits", "regions"]
    problems = judge(name, "hybrid (NemotronHybridCacheManager)", results, keys,
                     _pinned(f"hybrid_{'replay' if replay else 'snapshots'}", "hybrid"), ["tokens_by_level", "levels"])
    assert not problems, "\n".join(problems)
    assert results["nothing"]["state_returned_bit_for_bit"] and results["nothing"]["attention_bytes_equal"]
