# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Level-mix compatibility, part 1: does the manager START with each other mechanism of KV cache manager V2?

For every mechanism that is switched on by a constructor argument or a configuration field, a real manager of
each family (``DSACacheManagerV2`` = GLM-5.2's class, ``DeepseekV4CacheManager``, the plain ``KVCacheManagerV2``)
is built in three arms: nothing configured (the reference), cold page offloading (no low GPU level), first N /
last N (builds gpu.lo). What happens is recorded (``test_level_mix_compat_common.record``) and compared with
``EXPECTED``, which is TODAY'S behaviour: the levels that were built, a narrowing to main's levels, or the exact
refusal. A refusal that names no real conflict of that arm carries ``TO FIX`` in ``EXPECTED``.

The argument checks that run before the model is loaded (``KvCacheConfig`` / ``TorchLlmArgs`` validators) are
the second half of the file; they need no GPU.

Not here, by the owner's instruction: disaggregated serving and KV connectors (both are refused at start-up
today; they are listed in the note, not tested).
"""

import pytest
from test_level_mix_compat_common import (  # noqa: F401  (clean_switch is an autouse fixture)
    ARMS,
    FAMILIES,
    clean_switch,
    needs_gpu,
    record,
    start,
)

from tensorrt_llm.llmapi.llm_args import BlockReuseConfig, KvCacheConfig
from tensorrt_llm.mapping import CpType, Mapping

W = "WORKS"


def R(fragment):
    """Refused at start-up; the message contains ``fragment``."""
    return ("REFUSED", fragment)


def N(fragment=""):
    """Narrowed: the manager starts with main's levels (no level list); the reason contains ``fragment``."""
    return ("NARROWED", fragment)


def both(expected):
    """The same in the two arms with a level method."""
    return {"cold_page": expected, "first_last_n": expected}


# The levels each arm builds on each family when nothing else is switched on (the baseline every mechanism is
# compared with).
BASE_LEVELS = {
    "glm52": {
        "nothing": ("gpu.hi", "host.hi"),
        "cold_page": ("gpu.hi", "host.lo"),
        "first_last_n": ("gpu.hi", "gpu.lo", "host.hi", "host.lo"),
    },
    "dsv4": {
        "nothing": ("gpu.hi", "host.hi"),
        "cold_page": ("gpu.hi", "host.lo"),
        "first_last_n": ("gpu.hi", "gpu.lo", "host.hi", "host.lo"),
    },
    "dense": {
        "nothing": ("gpu.hi", "host.hi"),
        "cold_page": ("gpu.hi", "host.lo"),
        "first_last_n": ("gpu.hi", "gpu.lo", "host.hi", "host.lo"),
    },
    "k3": {
        "nothing": ("gpu.hi", "host.hi"),
        "cold_page": ("gpu.hi", "host.lo"),
        "first_last_n": ("gpu.hi", "gpu.lo", "host.hi", "host.lo"),
    },
}

# Work item 11 is done (task "one reader", 2026-12-02): the plain manager class reads gpu.lo through the default
# connection (main's staging), so first N / last N builds the four levels on it. Where the staging cannot read
# (a reason of level_mix_staging.dense_staging_unsupported_reasons) the method is inactive: main's levels.
NOT_ON_THE_STAGING = "a low-precision GPU level cannot be read here: "

# What every mechanism does unless EXPECTED says otherwise: the manager starts, with the levels of the arm.
DEFAULT = {
    "glm52": {"nothing": W, "cold_page": W, "first_last_n": W},
    "dsv4": {"nothing": W, "cold_page": W, "first_last_n": W},
    "dense": {"nothing": W, "cold_page": W, "first_last_n": W},
    "k3": {"nothing": W, "cold_page": W, "first_last_n": W},
}

# The refusals that stay, each by the condition it depends on (level_mix.check_deployment is the one place).
BEAMS_GPU_LO = R("beam search (max_beam_width=2) with a low-precision GPU level: the readers of that level build")
LOCALITY_GPU_LO = R("locality domains with a low-precision GPU level: the native manager splits only the hot GPU")
HELIX = R("HELIX context parallelism: no codec of the low-precision levels is built for a context-parallel rank")
REBALANCE = R("kv_cache_config.enable_kv_pool_rebalance: the pool auto-tuner is off in a manager whose levels have precisions")
NEEDS_HOST = R("needs a host or disk cache level below the GPU")
ONE_GPU_LEVEL = both(N())
MAINS_CODEC_DECLINES = N("main's cold-page codec does not support")
# Main's own refusals of a recurrent-state manager, with nothing of level-mix configured.
HYBRID_NO_BEAMS = R("MambaHybridCacheManager + beam search is not supported yet")
HYBRID_NO_REBALANCE = R("V2 Mamba block reuse is not compatible with enable_kv_pool_rebalance")
HYBRID_SPECULATION = N("speculative decoding on a hybrid (recurrent-state) manager was not validated with a low-precision GPU level")
NO_LOCALITY_HERE = R("locality domain execution is disabled on this device")


def every_arm(expected):
    return {"nothing": expected, "cold_page": expected, "first_last_n": expected}


# mechanism -> family -> arm -> W | N(fragment) | R(fragment): what is NOT "the manager starts with the levels
# of the arm". The work items are those of notes/census/REQUIREMENTS.md section 3 (28: refuse only what
# conflicts). Lifted by the task fix-compat (2026-12-02): beam search and locality domains without a low GPU
# level, pipeline parallelism, the reuse policies per_request / per_conversation (a warning), the disk
# prefetch setting, a disk without a host; GLM-5.2's class with sparse KV offload runs main's levels.
EXPECTED = {
    # Refused with a low GPU level only: the readers of gpu.lo build one two-level table per request (work item
    # 37). The plain manager with first N / last N: the dense staging names beam search as a deployment it does
    # not read, so the method is inactive there (main's levels). A recurrent-state manager: main refuses beams.
    "beam search": {
        "glm52": {"first_last_n": BEAMS_GPU_LO},
        "dsv4": {"first_last_n": BEAMS_GPU_LO},
        "dense": {"first_last_n": N(NOT_ON_THE_STAGING + "beam search is not validated on the staging copy")},
        "k3": every_arm(HYBRID_NO_BEAMS),
    },
    # Refused with a low GPU level only (natively a GPU tier below level 0 sits in one domain: work item 34).
    # On this node the plain manager refuses by itself without the mock variable (no locality-domain execution
    # on one GPU), whatever the levels: the layouts file runs it with the mock variable, on two domains.
    "locality domains": {
        "glm52": {"first_last_n": LOCALITY_GPU_LO},
        "dsv4": {"first_last_n": LOCALITY_GPU_LO},
        "dense": {"nothing": NO_LOCALITY_HERE, "cold_page": NO_LOCALITY_HERE, "first_last_n": LOCALITY_GPU_LO},
        "k3": {"first_last_n": LOCALITY_GPU_LO},
    },
    # Stays refused, with its own sentence (the codec of the low levels is not built for a HELIX rank). The
    # plain manager and Kimi K3's are not refused: main's cold-page codec declines HELIX, so cold_page runs
    # main's levels, and the dense staging names context parallelism, so first N / last N does too.
    "context parallelism (helix)": {
        "glm52": both(HELIX),
        "dsv4": both(HELIX),
        "dense": {
            "cold_page": MAINS_CODEC_DECLINES,
            "first_last_n": N(NOT_ON_THE_STAGING + "context parallelism: the Helix generation path does not enter"),
        },
        "k3": {
            "cold_page": MAINS_CODEC_DECLINES,
            "first_last_n": N(NOT_ON_THE_STAGING + "context parallelism: the Helix generation path does not enter"),
        },
    },
    # TO FIX natively (work item 19): the native auto-tuner is off for every manager with a level list.
    "pool auto-tuner": {
        "glm52": both(REBALANCE),
        "dsv4": both(REBALANCE),
        "dense": both(REBALANCE),
        "k3": every_arm(HYBRID_NO_REBALANCE),
    },
    # A real conflict, refused by the argument check: cold page offloading IS a level below the GPU. First N /
    # last N needs none: two levels, gpu.hi and gpu.lo.
    "no host cache": {family: {"cold_page": NEEDS_HOST} for family in FAMILIES},
    # By design until these managers get their level list (work item 21): one GPU level, main's levels.
    "estimation build": {family: ONE_GPU_LEVEL for family in FAMILIES},
    "separate draft manager": {family: ONE_GPU_LEVEL for family in FAMILIES},
    # Intended today: nothing is committed without block reuse, so a transfer method could move nothing.
    "block reuse off": {family: {"first_last_n": N("enable_block_reuse=False")} for family in FAMILIES},
    # Main's cold-page codec declines NGRAM speculation on the plain manager and on Kimi K3's: main's levels.
    # A recurrent-state manager with speculative decoding and first N / last N: not validated, main's levels.
    "speculative decoding: NGRAM": {
        "dense": {"cold_page": MAINS_CODEC_DECLINES},
        "k3": {"cold_page": MAINS_CODEC_DECLINES, "first_last_n": HYBRID_SPECULATION},
    },
    "speculative decoding: MTP (draft layers in the target's manager)": {"k3": {"first_last_n": HYBRID_SPECULATION}},
    # The plain manager reads gpu.lo through main's staging, which the row move of a dynamic tree does not
    # follow (main refuses the same with its own staging): the method is inactive, main's levels run. GLM-5.2's
    # and DeepSeek-V4's classes read gpu.lo through their own readers and START with four levels: START-UP ONLY,
    # the row move with blocks in gpu.lo was NOT run (it needs the sparse backends' real attention metadata).
    "speculative decoding: dynamic tree (MTP)": {
        "dense": {"first_last_n": N(NOT_ON_THE_STAGING + "dynamic-tree speculative decoding moves accepted KV rows")},
        "k3": {"first_last_n": HYBRID_SPECULATION},
    },
    # Both target classes declare no low format with sparse KV offload and run main's levels, with one warning
    # (the offload itself as on main). Real support: work item 35.
    "sparse KV offload": {
        "glm52": {
            "cold_page": N("declares no low-precision KV format for this deployment"),
            "first_last_n": N("sparse KV cache offload"),
        },
        "dsv4": {
            "cold_page": N("declares no low-precision KV format for this deployment"),
            "first_last_n": N("sparse KV cache offload"),
        },
    },
}
# The levels of a mechanism that changes them: a disk without a host (the manager accepts what the argument
# check accepts: a host OR a disk below the GPU).
LEVELS = {
    "disk without a host": {
        "nothing": ("gpu.hi", "disk.hi"),
        "cold_page": ("gpu.hi", "disk.lo"),
        "first_last_n": ("gpu.hi", "gpu.lo", "disk.hi", "disk.lo"),
    },
}


def _expected(mechanism, family, arm):
    return EXPECTED.get(mechanism, {}).get(family, {}).get(arm, DEFAULT[family][arm])


def _mechanisms(tmp_path):
    """name -> the arguments of ``common.build`` that switch the mechanism on."""
    disk = dict(disk_cache_size=128 << 20, disk_cache_path=str(tmp_path))
    return {
        "baseline": {},
        "beam search": dict(max_beam_width=2),
        "locality domains": dict(enable_locality_domains=True),
        "pipeline parallelism": dict(mapping=Mapping(world_size=2, rank=0, pp_size=2)),
        "context parallelism (helix)": dict(
            mapping=Mapping(world_size=2, rank=0, cp_size=2, cp_config={"cp_type": CpType.HELIX})
        ),
        "tensor parallelism": dict(mapping=Mapping(world_size=2, rank=0, tp_size=2)),
        "attention DP": dict(mapping=Mapping(world_size=2, rank=0, tp_size=2, enable_attention_dp=True)),
        "pool auto-tuner": dict(kv=dict(enable_kv_pool_rebalance=True)),
        "disk cache": dict(kv=dict(disk)),
        "disk write-through": dict(kv=dict(disk, disk_write_through=True, disk_io_threads=2)),
        "disk keeps copies": dict(kv=dict(disk, disk_keep_copy_after_restore=True)),
        "disk prefetch": dict(kv=dict(disk, disk_prefetch_num_reqs=2)),
        "no host cache": dict(kv=dict(host_cache_size=0)),
        "disk without a host": dict(kv=dict(disk, host_cache_size=0)),
        "KV events": dict(kv=dict(event_buffer_max_size=1024)),
        "estimation build": dict(is_estimating_kv_cache=True),
        "separate draft manager": dict(is_draft=True),
        "block reuse off": dict(kv=dict(enable_block_reuse=False)),
        "partial reuse off": dict(kv=dict(enable_partial_reuse=False)),
        "reuse per_request": dict(kv=dict(block_reuse_config=BlockReuseConfig(policy="per_request"))),
        "reuse per_conversation": dict(kv=dict(block_reuse_config=BlockReuseConfig(policy="per_conversation"))),
        "branch snapshots": dict(kv=dict(block_reuse_config=BlockReuseConfig(enable_branch_snapshot=True))),
        "offload priority floor": dict(kv=dict(cold_tier_offload_min_priority=50)),
        "CUDA graph batch": dict(max_cuda_graph_batch_size=2),
        "overlap scheduler off": dict(disable_overlap_scheduler=True),
        "joint target / draft reuse": dict(joint_kv_cache_reuse=True),
        "SWA scratch reuse": dict(kv=dict(enable_swa_scratch_reuse=True)),
        "speculative decoding: MTP (draft layers in the target's manager)": dict(
            spec_config=lambda: _spec("MTPDecodingConfig", max_draft_len=3)
        ),
        "speculative decoding: NGRAM": dict(spec_config=lambda: _spec("NGramDecodingConfig", max_draft_len=4)),
        # Dynamic-tree speculative decoding (one-model MTP): accepted draft tokens' KV rows are moved inside the
        # cache pools after every step.
        "speculative decoding: dynamic tree (MTP)": dict(
            spec_config=lambda: _spec("MTPDecodingConfig", max_draft_len=3, use_dynamic_tree=True, dynamic_tree_max_topK=2)
        ),
        "sparse KV offload": "family",
    }


def _spec(name, **fields):
    from tensorrt_llm.llmapi import llm_args

    return getattr(llm_args, name)(**fields)


def _sparse_offload(family):
    """The constructor arguments that switch sparse KV offload on for a family (None: the family has none)."""
    from tensorrt_llm.llmapi.llm_args import DeepSeekSparseAttentionConfig, DeepSeekV4SparseAttentionConfig

    if family == "glm52":
        return dict(
            sparse_attention_config=DeepSeekSparseAttentionConfig(
                index_head_dim=128, index_topk=256, enable_kv_cache_offload=True
            )
        )
    if family == "dsv4":
        return dict(
            sparse_attn_config=DeepSeekV4SparseAttentionConfig(
                index_n_heads=64,
                index_head_dim=128,
                window_size=FAMILIES[family].block,
                compress_ratios=[1, 4, 128],
                index_topk=512,
                skip_indexer_for_short_seqs=False,
                enable_kv_cache_offload=True,
            )
        )
    return None


MECHANISM_NAMES = list(_mechanisms("/tmp"))


@needs_gpu
@pytest.mark.parametrize("family", list(FAMILIES))
@pytest.mark.parametrize("mechanism", MECHANISM_NAMES)
def test_manager_starts_with(mechanism, family, tmp_path, monkeypatch):
    """One mechanism on one family, three arms: built (with which levels), narrowed, or refused (the message)."""
    arguments = _mechanisms(tmp_path)[mechanism]
    if arguments == "family":
        arguments = _sparse_offload(family)
        if arguments is None:
            pytest.skip(f"{mechanism}: not a mechanism of the {family} manager class")
    arguments = {key: (value() if callable(value) else value) for key, value in arguments.items()}
    if "mapping" in arguments:
        # One process stands for one rank: the collective that agrees the init status across ranks answers
        # with this rank's own status.
        from tensorrt_llm._torch.pyexecutor.kv_cache import kv_cache_manager_v2 as manager_module

        monkeypatch.setattr(
            manager_module, "_sync_kv_cache_manager_init_status", lambda status, mapping: status
        )
    problems = []
    for arm in ARMS:
        started = start(family, arm, **dict(arguments))
        try:
            record(f"start-up with: {mechanism}", family, arm, started.status, started.detail,
                   levels=started.facts.get("levels"))
            expected = _expected(mechanism, family, arm)
            if isinstance(expected, tuple):
                where = started.message if started.refused else started.detail
                if started.status != expected[0] or expected[1] not in where:
                    problems.append(
                        f"{arm}: expected {expected[0]} with {expected[1]!r}; saw {started.status}: {started.detail}"
                    )
            elif started.status != expected:
                problems.append(f"{arm}: expected {expected}; saw {started.status}: {started.detail}")
            elif mechanism == "baseline" and started.facts["levels"] != BASE_LEVELS[family][arm]:
                problems.append(f"{arm}: levels {started.facts['levels']}, expected {BASE_LEVELS[family][arm]}")
            elif mechanism in LEVELS and started.facts["levels"] != LEVELS[mechanism][arm]:
                problems.append(f"{arm}: levels {started.facts['levels']}, expected {LEVELS[mechanism][arm]}")
        finally:
            started.close()
    assert not problems, f"{mechanism} on {family}:\n" + "\n".join(problems)


# ---- the argument checks (no GPU) ------------------------------------------------------------------------------------


def _kv(level_mix, **fields):
    fields.setdefault("max_tokens", 4096)
    fields.setdefault("host_cache_size", 64 << 20)
    return KvCacheConfig(level_mix=level_mix, **fields)


def _args(level_mix, kv_fields=None, **fields):
    from tensorrt_llm.llmapi.llm_args import TorchLlmArgs

    return TorchLlmArgs(model="/tmp/dummy_model", kv_cache_config=_kv(level_mix, **(kv_fields or {})), **fields)


def _level_mix_of(arm):
    return FAMILIES["glm52"].level_mix(arm)


def _try(build):
    try:
        build()
        return "WORKS", "accepted by the argument check"
    except Exception as error:  # pydantic wraps the validator's ValueError
        text = str(error)
        # The validator's own sentence (pydantic adds a header and a footer).
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        sentence = next((line for line in lines if line.startswith("Value error,")), lines[-1] if lines else text)
        return "REFUSED", f"{type(error).__name__}: {sentence}"


def _argument_cases():
    from tensorrt_llm.llmapi.llm_args import (
        ColdPageQuantizationCompressionConfig,
        TriAttentionKvCacheCompressionConfig,
    )

    def sleep(level_mix):
        from tensorrt_llm.llmapi.llm_args import SleepConfig

        return _args(level_mix, sleep_config=SleepConfig())

    def remote_level(level_mix):
        from tensorrt_llm.llmapi.llm_args import RemoteCacheConfig, RemoteLevelConfig

        return _kv(level_mix, remote_cache_config=RemoteCacheConfig(directory="/tmp", level=RemoteLevelConfig(size=1 << 30)))

    def remote_donor(level_mix):
        from tensorrt_llm.llmapi.llm_args import RemoteCacheConfig, RemoteDonorConfig

        return _kv(level_mix, remote_cache_config=RemoteCacheConfig(directory="/tmp", donor=RemoteDonorConfig(size=1 << 30)))

    return {
        "V1 manager (use_kv_cache_manager_v2=False)": lambda level_mix: _kv(level_mix, use_kv_cache_manager_v2=False),
        "main's mixed dtype (dtype=mixed_nvfp4_fp8)": lambda level_mix: _kv(
            level_mix, dtype="mixed_nvfp4_fp8", mixed_precision_first_n=64, mixed_precision_last_n=64
        ),
        "remote cache level": remote_level,
        "remote donor without a level": remote_donor,
        "main's cold-page compression config": lambda level_mix: _args(
            level_mix, kv_cache_compression_config=ColdPageQuantizationCompressionConfig()
        ),
        "main's cold-page window (mixed_precision_first_n / last_n)": lambda level_mix: _args(
            level_mix,
            kv_cache_compression_config=ColdPageQuantizationCompressionConfig(
                mixed_precision_first_n=64, mixed_precision_last_n=64
            ),
        ),
        "TriAttention (another compression algorithm)": lambda level_mix: _args(
            level_mix,
            kv_fields=dict(enable_block_reuse=False),
            kv_cache_compression_config=TriAttentionKvCacheCompressionConfig.model_construct(algorithm="triattention"),
        ),
        "beam search (argument check)": lambda level_mix: _args(level_mix, max_beam_width=2),
        "sleep mode (sleep_config)": sleep,
        "chunked prefill (argument)": lambda level_mix: _args(level_mix, enable_chunked_prefill=True),
        "CUDA graphs (argument)": lambda level_mix: _args(level_mix, cuda_graph_config={}),
        "overlap scheduler off (argument)": lambda level_mix: _args(level_mix, disable_overlap_scheduler=True),
    }


# mechanism -> arm -> W | R("fragment"): TODAY'S answers of the argument check where it does not accept.
EXPECTED_ARGUMENTS = {
    # Stays (FRAMEWORK 9.2): level-mix is a feature of KV cache manager V2.
    "V1 manager (use_kv_cache_manager_v2=False)": both(R("kv_cache_config.level_mix requires use_kv_cache_manager_v2")),
    # Stays until main's mixed dtype runs as gpu.hi + gpu.lo + first N / last N (work item 25, stage U3).
    "main's mixed dtype (dtype=mixed_nvfp4_fp8)": both(R("cannot be combined with dtype='mixed_nvfp4_fp8'")),
    # TO FIX natively (work item 20): the level list has no remote group.
    "remote cache level": both(R("cannot be combined with remote_cache_config.level")),
    # Stays by design (FRAMEWORK chapter 8): one compression slot, and TriAttention changes the physical KV length.
    "TriAttention (another compression algorithm)": both(
        R("cannot be combined with kv_cache_compression_config.algorithm='triattention'")
    ),
    # The argument check and the manager agree: beams are refused with a low GPU level, not without one.
    "beam search (argument check)": {"first_last_n": R("requires single-beam execution")},
}


@pytest.mark.parametrize("mechanism", list(_argument_cases()))
def test_argument_check_with(mechanism):
    """What the validators that run before the model is loaded say, per arm."""
    case = _argument_cases()[mechanism]
    problems = []
    for arm in ARMS:
        status, detail = _try(lambda: case(_level_mix_of(arm)))
        record(f"argument check: {mechanism}", "arguments", arm, status, detail)
        expected = EXPECTED_ARGUMENTS.get(mechanism, {}).get(arm, W)
        if isinstance(expected, tuple):
            if not (status == "REFUSED" and expected[1] in detail):
                problems.append(f"{arm}: expected a refusal with {expected[1]!r}; saw {status}: {detail}")
        elif status != expected:
            problems.append(f"{arm}: expected {expected}; saw {status}: {detail}")
    assert not problems, f"{mechanism}:\n" + "\n".join(problems)
