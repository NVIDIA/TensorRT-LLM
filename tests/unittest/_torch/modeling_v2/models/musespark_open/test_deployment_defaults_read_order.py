# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""No deployment-default switch is read before the deployment defaults are applied.

``deployment_defaults.apply`` runs while ``PyTorchModelEngine`` builds the model (``modeling_v2_resolve``). A switch
read earlier in ``_create_py_executor``, or in a constructor called there (``DwdpManager.__init__``), keeps its unset
value and the profile's value is silently ignored (``TRTLLM_DWDP_JIT_FORM_LAYERS`` was). The import-order guard in
``deployment_defaults`` only covers reads at module import; this scan covers the start-up code before the model.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_only

_REPO = next(
    p for p in Path(__file__).resolve().parents if (p / "tensorrt_llm" / "_torch").is_dir()
)
_TORCH = _REPO / "tensorrt_llm" / "_torch"
_DEFAULTS = _TORCH / "_experimental/modeling_v2/models/musespark_open/deployment_defaults.py"
_KEY = re.compile(r"^(MUSESPARK_OPEN|TRTLLM|TLLM)_[A-Z0-9_]+$")


def _profile_keys() -> set[str]:
    keys = set()
    for node in ast.walk(ast.parse(_DEFAULTS.read_text())):
        if isinstance(node, ast.Dict):
            for k in node.keys:
                if isinstance(k, ast.Constant) and isinstance(k.value, str) and _KEY.match(k.value):
                    keys.add(k.value)
    return keys


def _env_reads(nodes, consts: dict[str, str], before: int = 1 << 30) -> dict[str, int]:
    """``os.environ.get / os.getenv / os.environ[...]`` keys read in ``nodes`` above line ``before``."""
    reads = {}
    for node in (n for top in nodes for n in ast.walk(top)):
        if getattr(node, "lineno", before) >= before:
            continue
        arg = None
        if isinstance(node, ast.Call) and node.args:
            f = ast.unparse(node.func)
            if f in ("os.environ.get", "os.getenv", "environ.get", "getenv"):
                arg = node.args[0]
        elif isinstance(node, ast.Subscript) and ast.unparse(node.value) in (
            "os.environ",
            "environ",
        ):
            arg = node.slice
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
            reads[arg.value] = node.lineno
        elif isinstance(arg, ast.Name) and arg.id in consts:
            reads[consts[arg.id]] = node.lineno
    return reads


def _module(path: Path):
    tree = ast.parse(path.read_text())
    consts = {
        t.id: n.value.value
        for n in tree.body
        if isinstance(n, ast.Assign)
        and isinstance(n.value, ast.Constant)
        and isinstance(n.value.value, str)
        for t in n.targets
        if isinstance(t, ast.Name)
    }
    return tree, consts


def _function(tree, name: str, cls: str | None = None):
    scope = tree.body
    if cls is not None:
        scope = next(n for n in scope if isinstance(n, ast.ClassDef) and n.name == cls).body
    return next(n for n in scope if isinstance(n, ast.FunctionDef) and n.name == name)


def test_no_profile_switch_read_before_the_model_is_built():
    keys = _profile_keys()
    assert "TRTLLM_DWDP_JIT_FORM_LAYERS" in keys and len(keys) > 50

    creator, creator_consts = _module(_TORCH / "pyexecutor/py_executor_creator.py")
    fn = _function(creator, "_create_py_executor")
    model_build = min(
        n.lineno
        for n in ast.walk(fn)
        if isinstance(n, ast.Call) and ast.unparse(n.func) == "PyTorchModelEngine"
    )
    early = {
        k: f"py_executor_creator.py:{line}"
        for k, line in _env_reads([fn], creator_consts, model_build).items()
    }

    dwdp, dwdp_consts = _module(_TORCH / "pyexecutor/dwdp.py")
    init = _function(dwdp, "__init__", cls="DwdpManager")
    early.update(
        {
            k: f"dwdp.py:{line} (DwdpManager.__init__)"
            for k, line in _env_reads([init], dwdp_consts).items()
        }
    )

    late = {k: where for k, where in early.items() if k in keys}
    assert not late, (
        f"deployment-default switches read before the defaults are applied (their profile value would be "
        f"ignored): {late}; read them after the model is built, or keep them in the role environment"
    )


# Switches the GB300 recipes set in the role environment until they moved into the profiles. Every
# place that names one, with when it runs; a new reader must be added here after checking it runs after
# ``deployment_defaults.apply`` (model build). Module-level readers must also be in ``IMPORT_READERS``, so ``apply``
# refuses to set a switch whose reader was imported first.
_MV = "_torch/_experimental/modeling_v2/models/musespark_open/muse_spark_open_816b_a42b_nvfp4__"
MOVED_READERS: dict[str, set[str]] = {
    "MUSESPARK_OPEN_DEP8_SERVER_ROLE": {  # the targets' weight load (model build) and the executor's runtime
        f"{_MV}sm_103__dwdp/weights.py:placement_file",
        f"{_MV}sm_103__dwdp/weights.py:role",
        f"{_MV}sm_107__dep8/online_eplb.py:config",
        f"{_MV}sm_107__dep8/runtime.py:disagg_ctx_limits",
        f"{_MV}sm_107__dep8/weights.py:placement_file",
        f"{_MV}sm_107__dep8/weights.py:role",
        "_torch/pyexecutor/py_executor.py:PyExecutor._event_loop_wrapper",
        "_torch/pyexecutor/py_executor.py:PyExecutor._init_one_response_gather",
        "_torch/pyexecutor/py_executor.py:one_response_gather_refusal",
    },
    "MUSESPARK_OPEN_DROP_PATHS": {  # the TEP8 target's import, inside ``route``; the sm107 lever table (not on sm103)
        f"{_MV}sm_103__tep8/modeling.py:<module>",
        f"{_MV}sm_107__tep/levers.py:<module>",
    },
    "TLLM_ADP_ERROR_VOTE_GATE": {
        "_torch/disaggregation/orchestration/coordinator.py:DisaggTransferCoordinator.__init__"
    },
    "TLLM_KV_CACHE_MANAGER_V2_GPU_PIECE_MAX_MIB": {  # the KV cache manager; atrium's rank set-up (both after the model)
        "_torch/pyexecutor/kv_cache/kv_cache_manager_v2.py:_gpu_piece_max_exponent",
        "_torch/pyexecutor/kv_cache/experimental/atrium/adapters/trtllm/connector.py:_setup",
    },
    "TLLM_KV_CACHE_MANAGER_V2_KEY_CHAIN_MEMO": set(),  # C++ only (function-local static, see the C++ check)
    "TLLM_KV_CACHE_MANAGER_V2_LAZY_SLOT_SCRUB": set(),
    "TLLM_KV_CACHE_MANAGER_V2_NATIVE_SWA_PRIORITY": {  # KVCacheManagerV2.__init__ -> _setup_priority_knobs
        "_torch/pyexecutor/kv_cache/kv_cache_manager_v2.py:KVCacheManagerV2._setup_priority_knobs"
    },
    "TLLM_KV_CACHE_MANAGER_V2_STREAM_ORDERED_EVENTS": set(),
    "TRTLLM_ALWAYS_STEP": {"_torch/pyexecutor/py_executor.py:PyExecutor.__init__"},
    "TRTLLM_DFLASH_FIXUP_FAST": {
        "_torch/models/modeling_dflash.py:<module>"
    },  # the drafter's import
    "TRTLLM_KV_HOST_TIER_DROP_PAGE_CACHE": {  # after the KV cache creator (py_executor_creator, after the model)
        "_torch/pyexecutor/kv_cache/host_tier_memory.py:drop_page_cache",
        "_torch/pyexecutor/kv_cache/host_tier_memory.py:drop_page_cache_enabled",
    },
    "TRTLLM_KV_TRANSFER_NUM_THREADS": {
        "_torch/disaggregation/native/transfer.py:<module>"
    },  # the transceiver's import
    "TRTLLM_RELEASE_COMPILE_WORKERS": {  # after warm-up
        "_torch/pyexecutor/compile_worker_release.py:release_compile_workers",
        "_torch/pyexecutor/compile_worker_release.py:release_compile_workers_enabled",
    },
    "TRTLLM_RT_POST_SAME_SLOT_PREP": {
        "_torch/pyexecutor/rt_post_budget.py:<module>"
    },  # imported in PyExecutor.__init__
}
#: the GB300 profile each moved switch is in, per profile (the recipes set it there before)
MOVED_PROFILES: dict[str, set[str]] = {
    "gb300-dwdp-ctx": {
        "MUSESPARK_OPEN_DEP8_SERVER_ROLE",
        "TLLM_KV_CACHE_MANAGER_V2_GPU_PIECE_MAX_MIB",
        "TLLM_KV_CACHE_MANAGER_V2_KEY_CHAIN_MEMO",
        "TLLM_KV_CACHE_MANAGER_V2_LAZY_SLOT_SCRUB",
        "TLLM_KV_CACHE_MANAGER_V2_NATIVE_SWA_PRIORITY",
        "TLLM_KV_CACHE_MANAGER_V2_STREAM_ORDERED_EVENTS",
        "TRTLLM_KV_HOST_TIER_DROP_PAGE_CACHE",
        "TRTLLM_KV_TRANSFER_NUM_THREADS",
        "TRTLLM_RELEASE_COMPILE_WORKERS",
    },
    "gb300-dep16-gen-b32": {
        "MUSESPARK_OPEN_DEP8_SERVER_ROLE",
        "TLLM_ADP_ERROR_VOTE_GATE",
        "TLLM_KV_CACHE_MANAGER_V2_GPU_PIECE_MAX_MIB",
        "TLLM_KV_CACHE_MANAGER_V2_LAZY_SLOT_SCRUB",
        "TLLM_KV_CACHE_MANAGER_V2_STREAM_ORDERED_EVENTS",
        "TRTLLM_DFLASH_FIXUP_FAST",
        "TRTLLM_KV_HOST_TIER_DROP_PAGE_CACHE",
        "TRTLLM_RELEASE_COMPILE_WORKERS",
    },
    **{
        f"gb300-tep8-gen-b{cap}-sep": {
            "MUSESPARK_OPEN_DROP_PATHS",
            "TLLM_KV_CACHE_MANAGER_V2_LAZY_SLOT_SCRUB",
            "TRTLLM_ALWAYS_STEP",
            "TRTLLM_RT_POST_SAME_SLOT_PREP",
        }
        for cap in (8, 16, 31, 40)
    },
}

#: The release line's switches (``deployment_defaults.SM107_RELEASE``) the recipes set in the role environment until
#: they moved into the sm107 profiles: every place that names one, with when it runs (see MOVED_READERS).
_MSO = "_torch/_experimental/modeling_v2/models/musespark_open/"
SM107_MOVED_READERS: dict[str, set[str]] = {
    # The sm107 targets' modules: ``route`` imports them after ``apply`` (module-level readers are in IMPORT_READERS).
    "MUSESPARK_OPEN_DLF_HOP_CLUSTERLESS": {
        f"{_MV}sm_107__tep/ops/allreduce/drafter_hop.py:DrafterHopWorkspace.__init__",
    },
    "MUSESPARK_OPEN_DLF_HOP_TRIGGER": {
        f"{_MV}sm_107__tep/ops/allreduce/drafter_hop.py:DrafterHopWorkspace.__init__",
    },
    "MUSESPARK_OPEN_DRAFTER_HOP_TWO_SHOT_BF16": {
        f"{_MV}sm_107__tep/kernels/drafter_hops/hops.py:<module>",
    },
    "MUSESPARK_OPEN_DRAFTER_NOISE_LOCAL_MASK": {
        f"{_MV}sm_107__tep/ops/embedding/replicated_gather.py:local_row_enabled",
    },
    "MUSESPARK_OPEN_DRAFTER_QKV_PIN": {
        f"{_MV}sm_107__tep/kernels/drafter_gemm_pin/pin.py:_qkv_knob_rows",
    },
    "MUSESPARK_OPEN_DRAFTER_QKV_PIN__ROWS": {
        f"{_MV}sm_107__tep/kernels/drafter_gemm_pin/pin.py:_qkv_knob_rows",
    },
    "MUSESPARK_OPEN_DRAFT_HEAD_TAIL": {
        f"{_MV}sm_107__tep/kernels/draft_head/head_tail.py:install",
        f"{_MV}sm_107__tep/kernels/draft_head/head_tail.py:mode_from_env",
    },
    "MUSESPARK_OPEN_DRAFT_HEAD_TAIL__MAX_REQUESTS": {
        f"{_MV}sm_107__tep/kernels/draft_head/head_tail.py:max_requests_from_env",
    },
    "MUSESPARK_OPEN_DSH_ROWSHARD_FAN": {f"{_MV}sm_107__tep/kernels/drafter_hops/hops.py:<module>"},
    "MUSESPARK_OPEN_DSH_ROWSHARD_MIN_ROWS": {
        f"{_MV}sm_107__tep/kernels/drafter_hops/hops.py:<module>",
    },
    "MUSESPARK_OPEN_EDGE_PEX": {
        f"{_MV}sm_107__tep/kernels/replicated_experts/ring_buddy.py:_edge_pex_wrap",
    },
    "MUSESPARK_OPEN_H1_GROUP_ROWS": {
        f"{_MV}sm_107__tep/kernels/h1_shared/install.py:H1Moe._h1_serves",
        f"{_MV}sm_107__tep/kernels/h1_shared/install.py:H1State.__init__",
        f"{_MV}sm_107__tep/kernels/h1_shared/install.py:install",
    },
    "MUSESPARK_OPEN_H1_PLACEFREE": {
        f"{_MV}sm_107__tep/kernels/h1_shared/install.py:<module>",
        f"{_MV}sm_107__tep/ops/moe/h1_ep_router.py:<module>",
    },
    "MUSESPARK_OPEN_H1_POOL_TACTIC": {f"{_MV}sm_107__tep/ops/comm/projection_publish.py:<module>"},
    "MUSESPARK_OPEN_H1_TCX": {f"{_MV}sm_107__tep/ops/moe/h1_ep_router.py:<module>"},
    "MUSESPARK_OPEN_H1_TCX_MODE": {f"{_MV}sm_107__tep/ops/moe/h1_ep_router.py:<module>"},
    "MUSESPARK_OPEN_LOWDENSE_FC_TP8_ROWS": {f"{_MV}sm_107__tep/spec_worker.py:<module>"},
    "MUSESPARK_OPEN_LOWFRONT2_RRS_MODE": {
        f"{_MV}sm_107__tep/kernels/router_gemm/router.py:<module>",
        f"{_MV}sm_107__tep/ops/moe/router_row_split.py:<module>",
    },
    "MUSESPARK_OPEN_LOWJUMP_DA_MODE": {f"{_MV}sm_107__tep/ops/moe/ring_buddy_assign.py:<module>"},
    "MUSESPARK_OPEN_LOWJUMP_DA_MODE__MIN_ROWS": {
        f"{_MV}sm_107__tep/ops/moe/ring_buddy_assign.py:<module>",
    },
    "MUSESPARK_OPEN_LOWMOE_FOLDX": {f"{_MV}sm_107__tep/ops/moe/router_fold.py:<module>"},
    "MUSESPARK_OPEN_PDLB_FOLD": {f"{_MV}sm_107__tep/kernels/capture_fold/fold.py:<module>"},
    "MUSESPARK_OPEN_PDLC_ONE_STREAM_DEFER_CLOSE": {f"{_MV}sm_107__tep/dispatch.py:<module>"},
    "MUSESPARK_OPEN_PDLC_STAGE_SLOT_IDS": {f"{_MV}sm_107__tep/runtime.py:<module>"},
    "MUSESPARK_OPEN_PEX_ROWS_SLOTS": {f"{_MV}sm_107__tep/ops/moe/pex_kernel.py:<module>"},
    "MUSESPARK_OPEN_PP_FMK_V53": {
        f"{_MV}sm_107__pp/kernels/fmk_pure_context_fmha/stage_library.py:<module>",
    },
    "MUSESPARK_OPEN_PREFILL_CUTEDSL_MAX_ROWS": {
        f"{_MV}sm_107__tep/kernels/prefill_cutedsl_experts/install.py:<module>",
    },
    "MUSESPARK_OPEN_PROJECTION_PUBLISH_MAX_ROWS": {
        f"{_MV}sm_107__tep/kernels/projection_publish/publish.py:<module>",
    },
    "MUSESPARK_OPEN_RB_SPLIT": {f"{_MV}sm_107__tep/ops/moe/ring_buddy_cuda16.py:<module>"},
    "MUSESPARK_OPEN_ROUTER_TCX": {f"{_MV}sm_107__tep/ops/moe/router_push.py:<module>"},
    "MUSESPARK_OPEN_ROUTER_TCX__MAX_ROWS": {f"{_MV}sm_107__tep/ops/moe/router_push.py:<module>"},
    "MUSESPARK_OPEN_ROUTER_TCX__MIN_ROWS": {f"{_MV}sm_107__tep/ops/moe/router_push.py:<module>"},
    "MUSESPARK_OPEN_RSOPT_COMPACT_Q": {
        f"{_MV}sm_107__tep/kernels/split_sampler/target_head.py:<module>",
        f"{_MV}sm_107__tep/kernels/split_sampler/target_head.py:_e2_parse_knobs",
    },
    "MUSESPARK_OPEN_RSOPT_E2": {
        f"{_MV}sm_107__tep/kernels/split_sampler/target_head.py:_e2_parse_knobs",
    },
    "MUSESPARK_OPEN_RSOPT_E2_MAX_ROWS": {
        f"{_MV}sm_107__tep/kernels/split_sampler/target_head.py:_e2_parse_knobs",
    },
    "MUSESPARK_OPEN_RSOPT_E2_XCHG": {
        f"{_MV}sm_107__tep/kernels/split_sampler/target_head.py:<module>",
        f"{_MV}sm_107__tep/kernels/split_sampler/target_head.py:_e2_parse_knobs",
    },
    "MUSESPARK_OPEN_RSOPT_FAST": {
        f"{_MV}sm_107__tep/kernels/split_sampler/target_head.py:<module>",
        f"{_MV}sm_107__tep/kernels/split_sampler/target_head.py:_e2_parse_knobs",
    },
    "MUSESPARK_OPEN_SAMPLED_WALK_TAIL": {f"{_MV}sm_107__tep/kernels/verify_fold/fold.py:<module>"},
    "MUSESPARK_OPEN_SM107_TEP8_DRAFTER_KF_WINDOW": {
        f"{_MV}sm_107__tep/drafter.py:<module>",
        f"{_MV}sm_107__tep/kernels/wide_drafter_window_attention/attention.py:<module>",
    },
    "MUSESPARK_OPEN_SM107_TEP8_DRAFTER_KF_WINDOW__MAX_REQUESTS": {
        f"{_MV}sm_107__tep/kernels/wide_drafter_window_attention/attention.py:<module>",
    },
    "MUSESPARK_OPEN_SM107_TEP8_DRAFTER_WIDE_WINDOW": {
        f"{_MV}sm_107__tep/drafter.py:<module>",
        f"{_MV}sm_107__tep/kernels/wide_drafter_window_attention/attention.py:<module>",
    },
    "MUSESPARK_OPEN_SM107_TEP8_DRAFTER_WIDE_WINDOW__MAX_REQUESTS": {
        f"{_MV}sm_107__tep/kernels/wide_drafter_window_attention/attention.py:<module>",
    },
    "MUSESPARK_OPEN_SM107_TEP8_DRAFTER_WIDE_WINDOW__MIN_REQUESTS": {
        f"{_MV}sm_107__tep/kernels/wide_drafter_window_attention/attention.py:<module>",
    },
    "MUSESPARK_OPEN_SM107_TEP8_SWA_KF_T5": {
        f"{_MV}sm_107__tep/ops/attention/swa_block.py:<module>",
    },
    "MUSESPARK_OPEN_SM107_TEP8_SWA_KF_T5_O2": {
        f"{_MV}sm_107__tep/ops/attention/swa_t5o2_tep8.py:<module>",
    },
    "MUSESPARK_OPEN_SM107_TEP8_SWA_KF_T5_O2__BDDF_MAX_REQUESTS": {
        f"{_MV}sm_107__tep/ops/attention/swa_block.py:<module>",
    },
    "MUSESPARK_OPEN_SM107_TEP8_SWA_KF_T5_O2__OTC": {
        f"{_MV}sm_107__tep/ops/attention/swa_t5_otc.py:<module>",
    },
    "MUSESPARK_OPEN_SM107_TEP8_SWA_KF_T5__MIN_REQUESTS": {
        f"{_MV}sm_107__tep/ops/attention/swa_block.py:<module>",
    },
    "MUSESPARK_OPEN_TEP16_ASSIGN_CUDA": {f"{_MV}sm_107__tep/ops/moe/ring_buddy_assign.py:<module>"},
    "MUSESPARK_OPEN_TEP8_FINALIZE_SPARSE": {
        f"{_MV}sm_107__tep/ops/moe/finalize_allreduce_transport.py:<module>",
        f"{_MV}sm_107__tep/ops/moe/ring_buddy_assign.py:<module>",
    },
    "MUSESPARK_OPEN_TEP8_PEX16_EXPERTS": {f"{_MV}sm_107__tep/ops/moe/pex_experts.py:<module>"},
    "MUSESPARK_OPEN_TEP8_PEX16_EXPERTS__PA1K": {
        f"{_MV}sm_107__tep/ops/moe/pex_experts.py:<module>",
        f"{_MV}sm_107__tep/ops/moe/pex_kernel.py:<module>",
    },
    "MUSESPARK_OPEN_TEP8_PEX16_EXPERTS__PA1K_MIN_ROWS": {
        f"{_MV}sm_107__tep/ops/moe/pex_experts.py:<module>",
    },
    "MUSESPARK_OPEN_TEP8_PEXS_T8": {f"{_MV}sm_107__tep/ops/moe/pex_experts.py:<module>"},
    "MUSESPARK_OPEN_TEP8_PEXS_T8__ARMED": {f"{_MV}sm_107__tep/ops/moe/pex_experts.py:<module>"},
    "MUSESPARK_OPEN_TEP8_PEX_EXPERTS": {f"{_MV}sm_107__tep/ops/moe/pex_experts.py:<module>"},
    "MUSESPARK_OPEN_TEP8_PEX_EXPERTS__CLAIM": {f"{_MV}sm_107__tep/ops/moe/pex_experts.py:<module>"},
    "MUSESPARK_OPEN_TEP8_PEX_EXPERTS__DIE": {f"{_MV}sm_107__tep/ops/moe/pex_experts.py:<module>"},
    "MUSESPARK_OPEN_TEP8_PEX_EXPERTS__ENTRY": {f"{_MV}sm_107__tep/ops/moe/pex_experts.py:<module>"},
    "MUSESPARK_OPEN_TEP8_PEX_EXPERTS__FC2K": {f"{_MV}sm_107__tep/ops/moe/pex_experts.py:<module>"},
    "MUSESPARK_OPEN_TEP8_PEX_EXPERTS__PA1K": {f"{_MV}sm_107__tep/ops/moe/pex_experts.py:<module>"},
    "MUSESPARK_OPEN_TEP8_PEX_EXPERTS__RXF": {f"{_MV}sm_107__tep/ops/moe/pex_experts.py:<module>"},
    "MUSESPARK_OPEN_TEP8_ROUTER_FOLD": {f"{_MV}sm_107__tep/kernels/router_gemm/router.py:<module>"},
    "MUSESPARK_OPEN_TEP8_ROUTER_FOLD__TRIGGER": {
        f"{_MV}sm_107__tep/kernels/router_gemm/router.py:<module>",
    },
    "MUSESPARK_OPEN_TEP8_ROUTER_TC_DEFAULT": {f"{_MV}sm_107__tep/ops/moe/router_push.py:<module>"},
    "MUSESPARK_OPEN_TEP8_ROUTE_RSEL": {f"{_MV}sm_107__tep/ops/moe/router_push.py:<module>"},
    "MUSESPARK_OPEN_TEP8_SHARED_EP_BF16_RING_WIDE": {
        f"{_MV}sm_107__tep/weights.py:_shared_ep_bf16_ring_wide",
        f"{_MV}sm_107__tep/weights.py:install_loaded_features",
    },
    "MUSESPARK_OPEN_TEP8_SHARED_EP_EPLB_WIN64": {
        f"{_MV}sm_107__tep/ops/moe/shared_ep_assign.py:<module>",
    },
    "MUSESPARK_OPEN_TEP8_SHARED_EP_EXPERT_KF01C71": {
        f"{_MV}sm_107__tep/ops/moe/shared_ep_cute_experts.py:SharedEpCuteExpertsSm107Chain.__init__",
        f"{_MV}sm_107__tep/ops/moe/shared_ep_cute_experts.py:make",
    },
    "MUSESPARK_OPEN_TEP8_SHARED_EP_FC1_PDL": {
        f"{_MV}sm_107__tep/kernels/shared_ep/install.py:<module>",
    },
    "MUSESPARK_OPEN_TEP8_SHARED_EP_POOL_PRIORITY_MIN_ROWS": {
        f"{_MV}sm_107__tep/kernels/shared_ep/install.py:<module>",
    },
    "MUSESPARK_OPEN_TEP8_SHARED_EP_PREFERRED_CONFIG": {
        f"{_MV}sm_107__tep/kernels/shared_ep/install.py:SharedEpState.tile_config",
        f"{_MV}sm_107__tep/kernels/shared_ep/install.py:preferred_config",
    },
    "MUSESPARK_OPEN_TEP8_TILE_FAST": {f"{_MV}sm_107__tep/ops/moe/ring_buddy_assign.py:<module>"},
    "MUSESPARK_OPEN_TEP8_WIDE64_TOKEN_TILE": {
        f"{_MV}sm_107__tep/kernels/dense_gemms/dispatcher.py:<module>",
    },
    "MUSESPARK_OPEN_TEP8_WIDE_HOP_MAX_ROWS": {f"{_MV}sm_107__tep/layers.py:<module>"},
    "MUSESPARK_OPEN_TOPK_DRAFT40": {
        f"{_MV}sm_107__tep/ops/gemm/fixed_low_m_gemm.py:configure",
        f"{_MV}sm_107__tep/ops/gemm/splitk_gemm.py:<module>",
    },
    "MUSESPARK_OPEN_TOPK_EDGE40": {f"{_MV}sm_107__tep/kernels/edge_pex/edgepex_op.py:<module>"},
    "MUSESPARK_OPEN_TOPK_GATHER_TRIGGER": {
        f"{_MV}sm_107__tep/ops/comm/pool_gather_fp4quant.py:<module>",
    },
    "MUSESPARK_OPEN_TOPSTEP_POOL_TRIGGER": {
        f"{_MV}sm_107__tep/ops/comm/pool_publish_fp4quant.py:<module>",
    },
    "MUSESPARK_OPEN_TSS_INLINE_ROWS": {
        f"{_MV}sm_107__tep/ops/runtime/step_commit_inline.py:<module>",
    },
    "MUSESPARK_OPEN_TSS_INLINE_WORDS": {
        f"{_MV}sm_107__tep/ops/runtime/step_commit_inline.py:<module>",
    },
    "MUSESPARK_OPEN_TSS_QKV_DEEP_RING": {
        f"{_MV}sm_107__tep/kernels/dense_gemms/dispatcher.py:wide_steps",
    },
    # routing.apply_deployment_defaults runs expert_cubins.apply after deployment_defaults.apply.
    "MUSESPARK_OPEN_EXPERT_CUBINS": {
        f"{_MSO}expert_cubins.py:apply",
        f"{_MSO}expert_cubins.py:resolve",
    },
    # The executor: PyExecutor.__init__ and later (pp_stage_agree reads the executor's environment snapshot).
    "TLLM_GEN_BURST_BASE": {"_torch/pyexecutor/py_executor.py:_GenBurstCap.__init__"},
    "TLLM_GEN_BURST_GATE": {
        "_torch/pyexecutor/py_executor.py:PyExecutor.__init__",
        "_torch/pyexecutor/py_executor.py:_GenBurstCap.__init__",
    },
    "TLLM_GEN_BURST_MHI": {"_torch/pyexecutor/py_executor.py:_GenBurstCap.__init__"},
    "TLLM_GEN_BURST_QOFF": {"_torch/pyexecutor/py_executor.py:_GenBurstCap.__init__"},
    "TLLM_GEN_BURST_QTHR": {"_torch/pyexecutor/py_executor.py:_GenBurstCap.__init__"},
    "TLLM_KV_ONBOARD_AHEAD": {"_torch/pyexecutor/kv_cache/onboard_ahead.py:OnboardAhead.from_env"},
    "TLLM_PP_EARLY_KV_SEND": {"_torch/pyexecutor/py_executor.py:PyExecutor._init_pp_early_kv_send"},
    "TLLM_PP_STAGE_AGREE_EARLY_ACCEPT": {
        "_torch/pyexecutor/pp_stage_agree.py:early_accept_setting",
    },
    # The KV cache transceiver's import (create_kv_cache_transceiver, after the model); in IMPORT_READERS.
    "TRTLLM_ADMHOST_DESCRIBE_SHADOW": {
        "_torch/disaggregation/resource/cache_reuse.py:<module>",
        "_torch/disaggregation/resource/cache_reuse.py:_shadow_every",
    },
    "TRTLLM_ADMHOST_FAST_DESCRIBE": {"_torch/disaggregation/resource/cache_reuse.py:<module>"},
    # The head sampler's CUDA source: a function-local static, read at its first draft-path call.
    "MUSESPARK_OPEN_DRAFT_PATH_LATTICE": set(),
}
MOVED_READERS.update(SM107_MOVED_READERS)


def _sites(keys: set[str]) -> dict[str, set[str]]:
    """``<file>:<scope>`` of every place under tensorrt_llm/ (but the profiles) that names one of ``keys``: a string
    literal, or a module constant holding one (its uses; the assignment and docstrings are not reads)."""
    root = _REPO / "tensorrt_llm"
    out: dict[str, set[str]] = {k: set() for k in keys}
    for path in root.rglob("*.py"):
        if path == _DEFAULTS or "__pycache__" in path.parts:
            continue
        src = path.read_text(errors="replace")
        if not any(k in src for k in keys):
            continue
        tree = ast.parse(src)
        parents = {c: n for n in ast.walk(tree) for c in ast.iter_child_nodes(n)}

        def scope(node):
            names = []
            while node in parents:
                node = parents[node]
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    names.append(node.name)
            return ".".join(reversed(names)) or "<module>"

        skip = {
            id(n.body[0].value)
            for n in ast.walk(tree)
            if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
            and n.body
            and isinstance(n.body[0], ast.Expr)
            and isinstance(n.body[0].value, ast.Constant)
        }
        consts = {}
        for n in tree.body:
            if (
                isinstance(n, (ast.Assign, ast.AnnAssign))
                and isinstance(n.value, ast.Constant)
                and n.value.value in keys
            ):
                for t in n.targets if isinstance(n, ast.Assign) else [n.target]:
                    if isinstance(t, ast.Name):
                        consts[t.id] = n.value.value
                skip.add(id(n.value))
        rel = path.relative_to(root).as_posix()
        for n in ast.walk(tree):
            if (
                isinstance(n, ast.Constant)
                and isinstance(n.value, str)
                and n.value in keys
                and id(n) not in skip
            ):
                out[n.value].add(f"{rel}:{scope(n)}")
            elif isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id in consts:
                out[consts[n.id]].add(f"{rel}:{scope(n)}")
    return out


def _defaults_module():
    import importlib.util

    spec = importlib.util.spec_from_file_location("_deployment_defaults_under_test", _DEFAULTS)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # (it imports nothing of tensorrt_llm at module level)
    return mod


def test_the_moved_switches_are_in_their_profiles():
    dd = _defaults_module()
    shapes = {
        "gb300-dwdp-ctx": (1, "ctx", 16, 4, False, False),
        "gb300-dep16-gen-b32": (16, "gen", 32, 1, True, False),
        **{f"gb300-tep8-gen-b{c}-sep": (8, "gen", c, 1, False, True) for c in (8, 16, 31, 40)},
    }
    missing = {}
    for name, (tp, role, mbs, dwdp, adp, sep) in shapes.items():
        switches, got = dd.gb300_profile(tp, role, mbs, dwdp, adp, sep)
        assert got == name
        lost = MOVED_PROFILES[name] - set(switches)
        if lost:
            missing[name] = sorted(lost)
    assert not missing, (
        f"switches the recipes no longer set are missing from their profiles: {missing}"
    )


def test_the_sm107_moved_switches_are_the_release_table():
    """Every switch of ``SM107_RELEASE`` is listed above with its readers, and nothing else is."""
    dd = _defaults_module()
    assert set(SM107_MOVED_READERS) == set().union(*map(set, dd.SM107_RELEASE.values()))


def test_every_reader_of_a_moved_switch_runs_after_the_defaults():
    found = _sites(set(MOVED_READERS))
    new = {k: sorted(found[k] - v) for k, v in MOVED_READERS.items() if found[k] - v}
    assert not new, (
        f"new readers of switches the deployment defaults set at model build: {new}; check each runs "
        f"after the model is built and add it to MOVED_READERS, or keep the switch in the recipes"
    )
    dd = _defaults_module()
    unguarded = {
        k: s
        for k, sites in found.items()
        for s in sites
        if s.endswith(":<module>")
        and s.split(":")[0][:-3].replace("/", ".")
        not in {m.split("tensorrt_llm.", 1)[1] for m in dd.IMPORT_READERS.get(k, ())}
    }
    assert not unguarded, (
        f"module-level readers missing from IMPORT_READERS (apply would not refuse them): {unguarded}"
    )


def test_no_moved_switch_is_read_when_the_cpp_library_loads():
    """The C++ readers of the moved switches are function-local static variables (first use: the KV cache manager),
    never a namespace-scope initializer that runs when libtensorrt_llm loads
    (``TLLM_KV_CACHE_MANAGER_V2_FAST_PAGES`` is one, so it stays in the recipes)."""
    at_load = {}
    for path in (_REPO / "cpp" / "tensorrt_llm").rglob("*.cpp"):
        text = path.read_text(errors="replace")
        for key in (k for k in MOVED_READERS if f'"{k}"' in text):
            lines = text.splitlines()
            for i, line in enumerate(lines):
                if f'"{key}"' not in line:
                    continue
                # the initializer holding this getenv: the nearest line above that assigns from a lambda / call
                head = next(
                    (
                        lines[j]
                        for j in range(i, max(i - 8, -1), -1)
                        if "= []()" in lines[j] or "= read" in lines[j]
                    ),
                    "",
                )
                if head and not head.startswith((" ", "\t")):
                    at_load.setdefault(key, []).append(f"{path.relative_to(_REPO)}:{i + 1}")
    assert not at_load, (
        f"moved switches read by a C++ namespace-scope initializer (at library load): {at_load}"
    )
