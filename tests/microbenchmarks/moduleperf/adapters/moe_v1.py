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

"""V1 ``ConfigurableMoE`` adapter (impl key ``v1_configurable``).

The adapter composes bench_moe's verified model presets, mapping construction,
module construction, routing-control input realization, and introspection
helpers.  It deliberately does not copy bench_moe's executor or timing loop:
the shared moduleperf runner owns warmup, CUDA-graph capture, iteration timing,
and result aggregation.
"""

from __future__ import annotations

import contextlib
import dataclasses
import gc
import hashlib
import itertools
import json
import os
from typing import Any, Callable, Iterable, Mapping, Optional

from ..recipes.moe_v1_models import V1ModelInfo, get_v1_model_info, get_v1_model_spec
from ..specs import (
    CaseSpec,
    RunContext,
    RunSpec,
    make_candidate_id,
    make_run_spec,
    resolve_parallel_mode_layout,
)
from .base import (
    InputPack,
    ModuleAdapterBase,
    ModuleAdapterSkip,
    ModuleHandle,
    version_incompatible_errors_as_skip,
)

# Keep this fallback aligned with bench_moe.backend.MoeBackendType
# (tests/microbenchmarks/bench_moe/backend.py:34-44). Runtime construction still
# imports bench_moe's ConfigSpec/backend registry; the literal tuple only makes
# CPU-only validation and dry-run expansion possible without torch.
_BACKEND_VALUES = (
    "CUTLASS",
    "TRTLLM",
    "CUTEDSL",
    "DEEPGEMM",
    "DENSEGEMM",
    "MEGAMOE_DEEPGEMM",
    "MEGAMOE_CUTEDSL",
)

# Same ordering as bench_moe.specs._FORCED_COMM_ENV_VALUES. AUTO is not a comm
# search value in bench_moe because it aliases a concrete strategy
# (tests/microbenchmarks/bench_moe/search.py:635-648).
_FORCED_COMM_METHODS = (
    "NVLINK_ONE_SIDED",
    "NVLINK_TWO_SIDED",
    "DEEPEP",
    "DEEPEPLOWLATENCY",
    "ALLGATHER",
)
_FUSED_COMM_BACKENDS = frozenset({"MEGAMOE_DEEPGEMM", "MEGAMOE_CUTEDSL"})
_MNNVL_COMM_METHODS = frozenset({"NVLINK_ONE_SIDED", "NVLINK_TWO_SIDED"})
_BASE_PARALLEL_AXIS_VALUES = ("DEP", "TEP", "DTP", "TTP")


def _stable_seed(*parts: Any) -> int:
    payload = json.dumps(parts, sort_keys=True, separators=(",", ":"), default=str).encode()
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "little") & (
        (1 << 63) - 1
    )


def _default_hybrid_parallel_modes(world_size: int) -> tuple[str, ...]:
    """Even non-degenerate TP x EP hybrid names for one world size.

    This is the same declarative axis enumeration as
    ``bench_moe.mapping.default_hybrid_parallel_modes``
    (tests/microbenchmarks/bench_moe/mapping.py:134-163); it is kept torch-free
    because expansion must run on CPU-only control nodes.
    """
    size = int(world_size)
    if size < 4:
        return ()
    divisors = [d for d in range(1, size + 1) if size % d == 0]
    grids: list[tuple[int, int]] = []
    for moe_tp in (
        max((d for d in divisors if d * d <= size), default=None),
        min((d for d in divisors if d * d >= size), default=None),
    ):
        if moe_tp is None:
            continue
        moe_ep = size // moe_tp
        if moe_tp == 1 or moe_ep == 1 or (moe_tp, moe_ep) in grids:
            continue
        grids.append((moe_tp, moe_ep))
    grids.sort()
    return tuple(f"{attn}TP{tp}EP{ep}" for tp, ep in grids for attn in ("D", "T"))


def v1_weight_provenance(*, model_key: str, quant_algo: str, weight_seed: int) -> dict[str, Any]:
    """Return the mandatory weight-provenance metadata for a V1 candidate."""
    return {
        "recipe": "bench_moe_configurable_moe",
        "weight_source": "synthetic_deterministic",
        "weight_layout": "bench_moe_quantize_util_create_weights_load_weights_post_load",
        "layout_version": "bench_moe_configurable_moe/v1",
        "checkpoint": None,
        "construction_path": "bench_moe.build._build_moe_module",
        "model_preset": model_key,
        "quant_algo": quant_algo,
        "weight_seed": int(weight_seed),
        "weight_seed_scope": "candidate_and_random_seed_rank_independent",
    }


@contextlib.contextmanager
def _seeded_torch_rng(torch: Any, seed: int):
    """Temporarily seed CPU and CUDA torch RNGs, restoring both afterwards."""
    cpu_state = torch.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    try:
        yield
    finally:
        torch.set_rng_state(cpu_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


def _restore_env(env_before: Mapping[str, Optional[str]]) -> None:
    for key, value in env_before.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value


class MoeV1Adapter(ModuleAdapterBase):
    """Adapter around bench_moe's V1 ``ConfigurableMoE`` instantiation path."""

    name = "moe_v1"
    module = "moe"

    def __init__(
        self,
        *,
        model_info_resolver: Optional[Callable[[str], V1ModelInfo]] = None,
        model_spec_resolver: Optional[Callable[..., Any]] = None,
        backend_values: Optional[Iterable[str]] = None,
        feasibility_checker: Optional[
            Callable[[Mapping[str, Any], V1ModelInfo, int], Optional[str]]
        ] = None,
    ) -> None:
        self._model_info_resolver = model_info_resolver or get_v1_model_info
        self._model_spec_resolver = model_spec_resolver or get_v1_model_spec
        self._backend_values = tuple(str(v).upper() for v in (backend_values or _BACKEND_VALUES))
        self._feasibility_checker = feasibility_checker
        self._model_info_cache: dict[str, V1ModelInfo] = {}
        self._runtime_feasibility_deps: Any = ...

    # ------------------------------------------------------------------
    # CPU-safe row validation and candidate expansion
    # ------------------------------------------------------------------

    def _model_info(self, model_key: str) -> V1ModelInfo:
        if model_key not in self._model_info_cache:
            self._model_info_cache[model_key] = self._model_info_resolver(model_key)
        return self._model_info_cache[model_key]

    def validate_row(self, row: Mapping[str, str]) -> CaseSpec:
        case = super().validate_row(row)
        if case.impl != "v1_configurable":
            raise ValueError(
                f"moe_v1 adapter only accepts impl='v1_configurable', got {case.impl!r}"
            )
        if case.model == "custom":
            raise ValueError(
                "v1_configurable requires case.model to name a bench_moe BUILT_IN_MODELS "
                "preset; the closed MoE CSV schema has no custom shape columns"
            )
        if case.recipe:
            raise ValueError(
                "v1_configurable does not use the recipe column; model shape comes from "
                "bench_moe BUILT_IN_MODELS"
            )
        if bool(case.config.get("simulated_parallel", False)):
            raise ValueError(
                "v1_configurable does not support simulated_parallel=true: ConfigurableMoE "
                "uses a real tensorrt_llm Mapping and communication peers"
            )
        try:
            info = self._model_info(case.model)
        except KeyError as exc:
            raise ValueError(str(exc).strip('"')) from exc

        config = dict(case.config)
        backend = str(config.get("backend") or "TRTLLM").upper()
        if backend not in self._backend_values:
            raise ValueError(
                f"v1_configurable backend must be one of {list(self._backend_values)}, "
                f"got {backend!r}"
            )
        config["backend"] = backend
        config["comm_method"] = str(config.get("comm_method") or "AUTO").upper()
        config["dtype"] = str(config.get("dtype") or "bfloat16").lower()
        if config["dtype"] not in {"bfloat16", "float16"}:
            raise ValueError(
                f"v1_configurable dtype must be bfloat16/float16, got {config['dtype']!r}"
            )

        row_quant = config.get("quant")
        quant_source = "row" if row_quant else ("preset" if info.quant_algo else "default_no_quant")
        effective_quant = str(row_quant or info.quant_algo or "NO_QUANT").upper()
        config["quant"] = effective_quant

        workload = dict(case.workload)
        workload.update(
            {
                "routing_mode": str(workload.get("routing_mode") or "native").lower(),
                "comm_pattern": workload.get("comm_pattern") or "balanced_alltoall",
                "expert_pattern": workload.get("expert_pattern") or "balanced",
                "routing_seed": int(workload.get("routing_seed", 0)),
                "num_experts": int(info.num_experts),
                "top_k": int(info.top_k),
                "hidden_size": int(info.hidden_size),
                "intermediate_size": int(info.intermediate_size),
                "routing_method": info.routing_method,
                "router_fp32": bool(info.router_fp32),
            }
        )
        per_rank = workload.get("per_rank_num_tokens")
        if (
            per_rank is not None
            and not bool(config.get("enable_attention_dp", False))
            and int(case.world_size) > 1
        ):
            raise ValueError(
                "v1_configurable cannot represent explicit per_rank_num_tokens for "
                "non-attention-DP replicated batches in the shared CSV schema: bench_moe "
                "expects the list to sum to num_tokens * world_size, while the moduleperf "
                "schema requires sum == num_tokens; leave the column empty or use attention DP"
            )

        provenance = dict(case.provenance)
        provenance.update(
            {
                "model_preset_source": "bench_moe.specs.BUILT_IN_MODELS",
                "quant_source": quant_source,
                "v1_adapter_contract": "moduleperf.moe_v1/v1",
            }
        )
        return dataclasses.replace(case, workload=workload, config=config, provenance=provenance)

    def search_axes(self, case: CaseSpec) -> Mapping[str, Iterable[Any]]:
        """Declare the bench_moe ConfigSpec axes supported by this adapter."""
        parallel_modes = _BASE_PARALLEL_AXIS_VALUES + _default_hybrid_parallel_modes(
            int(case.world_size)
        )
        return {
            "backend": self._backend_values,
            "parallel_mode": parallel_modes,
            # bench_moe reserves cuda_graph for full search and puts comm innermost
            # (tests/microbenchmarks/bench_moe/search.py:221-230,649-653).
            "cuda_graph": (True, False),
            "comm_method": _FORCED_COMM_METHODS,
        }

    @staticmethod
    def _layout_from_requested(
        requested: Mapping[str, Any], world_size: int
    ) -> tuple[int, int, bool]:
        mode = str(requested.get("parallel_mode") or "").upper()
        if mode == "CUSTOM":
            ep = int(requested["moe_ep_size"])
            tp = int(requested["moe_tp_size"])
            enable_dp = bool(requested.get("enable_attention_dp", False))
        else:
            resolved = resolve_parallel_mode_layout(mode, int(world_size))
            if resolved is None:
                raise ValueError(f"parallel_mode={mode!r} has no layout")
            ep, tp, enable_dp = resolved
        if ep * tp != int(world_size):
            raise ValueError(
                f"parallel_mode={mode}: moe_ep_size * moe_tp_size = {ep} * {tp} = "
                f"{ep * tp} must equal world_size={world_size}"
            )
        return int(ep), int(tp), bool(enable_dp)

    @classmethod
    def _normalized_requested_config(
        cls, requested: Mapping[str, Any], world_size: int
    ) -> dict[str, Any]:
        out = dict(requested)
        mode = str(out.get("parallel_mode") or "").upper()
        if mode and mode != "CUSTOM":
            ep, tp, enable_dp = cls._layout_from_requested(out, world_size)
            out["moe_ep_size"] = ep
            out["moe_tp_size"] = tp
            out["enable_attention_dp"] = enable_dp
        return out

    @staticmethod
    def _parallel_mode_enable_dp(mode: str, world_size: int) -> Optional[bool]:
        """Return the attention-DP bit implied by a named mode, or None for CUSTOM."""
        name = str(mode).upper()
        if name == "CUSTOM":
            return None
        resolved = resolve_parallel_mode_layout(name, int(world_size))
        if resolved is None:
            return None
        return bool(resolved[2])

    @staticmethod
    def _axis_names(search_axes: tuple[str, ...]) -> tuple[str, ...]:
        aliases = {"comm": "comm_method", "parallel": "parallel_mode"}
        return tuple(aliases.get(axis, axis) for axis in search_axes)

    def expand(self, case: CaseSpec) -> Iterable[RunSpec]:
        """Expand with bench_moe's backend/parallel-mode-dependent comm axis.

        The generic Cartesian core cannot express two bench_moe generation rules
        (tests/microbenchmarks/bench_moe/search.py:177-198,221-240): fused-comm
        backends use comm_method=NONE, and parallel modes without attention DP
        collapse the comm axis to AUTO.  Applying those rules here is essential:
        otherwise a comm search on TEP/TTP produces only pruned forced-comm rows
        and loses the valid AUTO candidate, and a backend search loses every
        MegaMoE candidate.  Layout-dependent fields are normalized before
        pruning so the prune hook, candidate id, and raw row all describe the
        same executable candidate.
        """
        from ..runner.search import parse_search_spec

        try:
            requested_axes = parse_search_spec(case.config.get("search", "none"))
        except ValueError as exc:
            yield make_run_spec(case, prune_reason=f"invalid_search:{exc}")
            return

        if requested_axes == ("full",):
            enabled = {"backend", "parallel_mode", "cuda_graph", "comm_method"}
        else:
            enabled = set(self._axis_names(requested_axes))
        declared = {"backend", "parallel_mode", "cuda_graph", "comm_method"}
        missing = sorted(enabled - declared)
        if missing:
            yield make_run_spec(
                case,
                prune_reason=f"search_axis_not_declared:{','.join(missing)}",
            )
            return

        parallel_axis = _BASE_PARALLEL_AXIS_VALUES + _default_hybrid_parallel_modes(
            int(case.world_size)
        )
        backends = (
            self._backend_values
            if "backend" in enabled
            else (str(case.config.get("backend") or "TRTLLM").upper(),)
        )
        parallel_modes = (
            parallel_axis
            if "parallel_mode" in enabled
            else (str(case.config.get("parallel_mode") or "CUSTOM").upper(),)
        )
        cuda_graph_options = (
            (True, False)
            if "cuda_graph" in enabled
            else (bool(case.config.get("cuda_graph", False)),)
        )
        comm_methods = (
            _FORCED_COMM_METHODS
            if "comm_method" in enabled
            else (str(case.config.get("comm_method") or "AUTO").upper(),)
        )

        runs: list[RunSpec] = []
        for backend, parallel_mode, cuda_graph in itertools.product(
            backends, parallel_modes, cuda_graph_options
        ):
            backend_name = str(backend).upper()
            mode_name = str(parallel_mode).upper()
            # Order and conditional axes mirror bench_moe.search.expand_search.
            effective_comm = (
                ("NONE",) if backend_name in _FUSED_COMM_BACKENDS else tuple(comm_methods)
            )
            if effective_comm != ("NONE",):
                enable_dp = self._parallel_mode_enable_dp(mode_name, int(case.world_size))
                if enable_dp is False:
                    effective_comm = ("AUTO",)
            for comm_method in effective_comm:
                overrides = {
                    "backend": backend_name,
                    "parallel_mode": mode_name,
                    "cuda_graph": bool(cuda_graph),
                    "comm_method": str(comm_method).upper(),
                }
                base_run = make_run_spec(case, overrides)
                try:
                    normalized = self._normalized_requested_config(
                        base_run.requested_config, int(case.world_size)
                    )
                except Exception:
                    normalized = dict(base_run.requested_config)
                run = RunSpec(
                    case=case,
                    candidate_id=make_candidate_id(case, normalized),
                    requested_config=normalized,
                )
                try:
                    reason = self.prune_candidate(run)
                except Exception as exc:
                    reason = f"prune_hook_error:{type(exc).__name__}:{exc}"
                if reason:
                    run = RunSpec(
                        case=case,
                        candidate_id=run.candidate_id,
                        requested_config=run.requested_config,
                        prune_reason=str(reason),
                    )
                runs.append(run)

        max_configs = case.config.get("max_configs")
        if max_configs is not None and int(max_configs) >= 0:
            valid_count = 0
            limited: list[RunSpec] = []
            for run in runs:
                if run.prune_reason:
                    limited.append(run)
                    continue
                valid_count += 1
                if valid_count > int(max_configs):
                    limited.append(
                        RunSpec(
                            case=run.case,
                            candidate_id=run.candidate_id,
                            requested_config=run.requested_config,
                            prune_reason=f"truncated_by_max_configs:{int(max_configs)}",
                        )
                    )
                else:
                    limited.append(run)
            runs = limited
        yield from runs

    def _runtime_feasibility_reason(self, run: RunSpec) -> Optional[str]:
        """Ask bench_moe's runtime leaf contract when its imports are available.

        Dry-run expansion must remain useful on CPU-only control nodes where
        TensorRT-LLM cannot be imported, so import failure means "unknown here"
        rather than valid or invalid. Once imports exist, checker errors are
        explicit prune reasons instead of silent passes.
        """
        if self._runtime_feasibility_deps is ...:
            try:
                import torch

                if not torch.cuda.is_available():
                    raise RuntimeError("cuda unavailable")
                from bench_moe.search import _check_backend_can_implement

                from tensorrt_llm._torch.moe.fused_moe.activation import (
                    SwigluActivation,
                    SwigluBiasActivation,
                    activation_constant_names,
                )

                self._runtime_feasibility_deps = (
                    torch,
                    _check_backend_can_implement,
                    SwigluActivation,
                    SwigluBiasActivation,
                    activation_constant_names,
                )
            except Exception:
                self._runtime_feasibility_deps = None
        if self._runtime_feasibility_deps is None:
            return None
        (
            torch,
            check_backend_can_implement,
            SwigluActivation,
            SwigluBiasActivation,
            activation_constant_names,
        ) = self._runtime_feasibility_deps
        try:
            model, _workload, config = self._runtime_specs(run)
            dtype_name = str(run.requested_config.get("dtype") or "bfloat16")
            act_dtype = torch.bfloat16 if dtype_name == "bfloat16" else torch.float16
            # Exact backend-leaf arguments from bench_moe.search.is_candidate_valid
            # (tests/microbenchmarks/bench_moe/search.py:250-273). The rest of
            # is_candidate_valid is not called here because its topology gates use
            # local_mpi_size(); expansion runs before the per-candidate mpirun group.
            ok, reason = check_backend_can_implement(
                config.backend,
                model.quant_algo_enum,
                act_dtype,
                model.swiglu_gptoss_style,
                model.activation_type_enum,
                expert_bias=(
                    model.swiglu_gptoss_style if model.expert_bias is None else model.expert_bias
                ),
                activation_constants=(
                    activation_constant_names(SwigluActivation(clamp=model.swiglu_clamp))
                    if model.swiglu_clamp is not None
                    else activation_constant_names(
                        SwigluBiasActivation(
                            gate_sigmoid_scale=model.swiglu_alpha,
                            linear_offset=model.swiglu_beta,
                            clamp=model.swiglu_limit,
                        )
                    )
                    if model.swiglu_gptoss_style and model.expert_bias is False
                    else frozenset()
                ),
            )
        except Exception as exc:
            return f"runtime_feasibility_error:{type(exc).__name__}:{exc}"
        if not ok:
            return f"runtime_infeasible:{reason or 'bench_moe rejected candidate'}"
        return None

    def prune_candidate(self, run: RunSpec) -> Optional[str]:
        """Apply the torch-free structural subset of bench_moe feasibility.

        The rules and messages mirror ``bench_moe.search.is_candidate_valid``
        (tests/microbenchmarks/bench_moe/search.py:275-402). Backend leaf
        ``can_implement`` verdicts require the runtime implementation registry
        and are enforced again at build time by comparing the actual backend;
        they are not duplicated here.
        """
        requested = dict(run.requested_config)
        world_size = int(run.case.world_size)
        if bool(requested.get("cuda_graph", False)) != bool(
            run.case.config.get("cuda_graph", False)
        ):
            return (
                "unsupported_search_axis:cuda_graph expansion would change module construction "
                "but the frozen P0 runner derives TimingConfig from the base case; prune rather "
                "than measure the wrong timing mode"
            )
        try:
            info = self._model_info(str(run.case.model))
        except KeyError as exc:
            return f"unknown_model:{exc}"

        backend = str(requested.get("backend") or "").upper()
        if backend not in self._backend_values:
            return f"invalid_backend:{backend}"
        try:
            moe_ep, moe_tp, enable_dp = self._layout_from_requested(requested, world_size)
        except Exception as exc:
            return f"invalid_mapping:{exc}"

        if int(info.num_experts) % int(moe_ep) != 0:
            return (
                f"invalid_expert_sharding:num_experts={info.num_experts} not divisible "
                f"by moe_ep_size={moe_ep}"
            )
        if int(info.top_k) > int(info.num_experts):
            return f"invalid_routing:top_k={info.top_k} exceeds num_experts={info.num_experts}"

        if info.post_expert_norm_eps is not None:
            pure_ep = moe_tp == 1 and moe_ep == world_size
            pure_tp = moe_ep == 1 and moe_tp == world_size and not enable_dp
            if not (pure_ep or pure_tp):
                return (
                    "unsupported_model_layout:MuseSparkOpen requires pure MoE EP or "
                    "pure MoE TP without attention DP"
                )

        if backend == "DENSEGEMM" and moe_ep > 1:
            return f"unsupported_backend_layout:DENSEGEMM does not support EP (ep_size={moe_ep})"
        if backend in _FUSED_COMM_BACKENDS and moe_tp > 1:
            return (
                f"unsupported_backend_layout:{backend} does not support MoE-TP "
                f"(moe_tp_size={moe_tp})"
            )
        if backend == "MEGAMOE_DEEPGEMM" and not enable_dp and world_size > 1:
            return (
                "unsupported_backend_layout:MEGAMOE_DEEPGEMM does not support TEP "
                f"(enable_attention_dp=False, parallel_size={world_size}>1)"
            )

        if backend == "DENSEGEMM" and moe_ep == 1 and moe_tp > 1:
            if int(info.intermediate_size) % moe_tp != 0:
                return (
                    f"invalid_alignment:DENSEGEMM DTP intermediate_size={info.intermediate_size} "
                    f"not divisible by moe_tp_size={moe_tp}"
                )
            per_tp_k = int(info.intermediate_size) // moe_tp
            if per_tp_k % 256 != 0:
                return (
                    f"invalid_alignment:DENSEGEMM DTP intermediate_size/tp={per_tp_k} "
                    "not aligned to FC2 MMA tile-K=256"
                )

        quant = str(requested.get("quant") or "NO_QUANT").upper()
        if backend in {"CUTEDSL", "TRTLLM"} and quant == "NVFP4" and moe_tp > 1:
            if int(info.intermediate_size) % moe_tp != 0:
                return (
                    f"invalid_alignment:{backend} NVFP4 intermediate_size={info.intermediate_size} "
                    f"not divisible by moe_tp_size={moe_tp}"
                )
            per_tp_k = int(info.intermediate_size) // moe_tp
            if per_tp_k % 128 != 0:
                return (
                    f"invalid_alignment:{backend} NVFP4 intermediate_size/tp={per_tp_k} "
                    "not aligned to NVFP4 weight alignment=128"
                )
        if quant == "FP8_BLOCK_SCALES" and moe_tp > 1:
            if int(info.intermediate_size) % moe_tp != 0:
                return (
                    "invalid_alignment:FP8_BLOCK_SCALES intermediate_size="
                    f"{info.intermediate_size} not divisible by moe_tp_size={moe_tp}"
                )
            per_tp_k = int(info.intermediate_size) // moe_tp
            if per_tp_k % 128 != 0:
                return (
                    "invalid_alignment:FP8_BLOCK_SCALES intermediate_size/tp="
                    f"{per_tp_k} not aligned to FP8 quant block size=128"
                )

        forced = str(requested.get("comm_method") or "AUTO").upper()
        if forced not in {"AUTO", "NONE"}:
            if backend in _FUSED_COMM_BACKENDS:
                return (
                    "unsupported_comm_backend:forced external comm is not meaningful for "
                    f"{backend}, whose scheduler kind is FUSED_COMM"
                )
            if not enable_dp:
                return f"invalid_comm_layout:comm_method={forced} requires enable_attention_dp=True"
            if moe_tp != 1 and forced != "ALLGATHER":
                return f"invalid_comm_layout:comm_method={forced} requires moe_tp_size=1 (got {moe_tp})"
            if world_size == 1:
                return f"invalid_comm_layout:comm_method={forced} has no effect at world_size=1"
            # moduleperf currently launches a single-node MPI layout. Under that
            # invariant the MNNVL gate in bench_moe is always intranode, while
            # DeepEP's intranode gate reduces to ep==world in {2,4,8}
            # (tests/microbenchmarks/bench_moe/search.py:65-102).
            if forced in _MNNVL_COMM_METHODS and moe_ep > world_size:
                return (
                    f"invalid_comm_topology:comm_method={forced} cannot cover moe_ep_size={moe_ep}"
                )
            if forced == "DEEPEP" and not (moe_ep == world_size and world_size in {2, 4, 8}):
                return (
                    f"invalid_comm_topology:comm_method=DEEPEP requires single-node "
                    f"moe_ep_size==world_size in {{2, 4, 8}}, got ep={moe_ep}, world={world_size}"
                )

        runtime_reason = self._runtime_feasibility_reason(run)
        if runtime_reason:
            return runtime_reason

        if self._feasibility_checker is not None:
            try:
                reason = self._feasibility_checker(requested, info, world_size)
            except Exception as exc:
                return f"feasibility_checker_error:{type(exc).__name__}:{exc}"
            if reason:
                return str(reason)
        return None

    # ------------------------------------------------------------------
    # GPU construction lifecycle (runtime imports are deliberately local)
    # ------------------------------------------------------------------

    def _runtime_specs(self, run: RunSpec) -> tuple[Any, Any, Any]:
        from bench_moe.specs import ConfigSpec, RoutingControlSpec, WorkloadSpec

        case = run.case
        requested = dict(run.requested_config)
        quant = str(requested.get("quant") or "NO_QUANT").upper()
        quant_source = str(case.provenance.get("quant_source") or "preset")
        runtime_quant = None if quant == "NO_QUANT" else quant
        model = self._model_spec_resolver(
            case.model,
            quant_algo=runtime_quant,
            override_quant=(quant_source == "row"),
        )
        config = ConfigSpec(
            backend=str(requested.get("backend") or "TRTLLM").upper(),
            parallel_mode=str(requested.get("parallel_mode") or "CUSTOM").upper(),
            moe_ep_size=int(requested["moe_ep_size"]),
            moe_tp_size=int(requested["moe_tp_size"]),
            enable_attention_dp=bool(requested.get("enable_attention_dp", False)),
            comm_method=str(requested.get("comm_method") or "AUTO").upper(),
            cuda_graph=bool(requested.get("cuda_graph", False)),
            use_low_precision_moe_combine=False,
        )
        workload_spec = WorkloadSpec(
            num_tokens=int(case.workload["num_tokens"]),
            routing_control=RoutingControlSpec(
                routing_mode=str(case.workload.get("routing_mode") or "native"),
                comm_pattern=str(case.workload.get("comm_pattern") or "balanced_alltoall"),
                expert_pattern=str(case.workload.get("expert_pattern") or "balanced"),
                routing_pattern_file=case.workload.get("routing_pattern_file"),
                per_rank_num_tokens=(
                    tuple(int(v) for v in case.workload["per_rank_num_tokens"])
                    if case.workload.get("per_rank_num_tokens") is not None
                    else None
                ),
                seed=int(case.workload.get("routing_seed", 0)),
            ),
        )
        return model, workload_spec, config

    @staticmethod
    def _runtime_dtypes(torch: Any, model: Any, dtype_name: str) -> tuple[Any, Any]:
        from tensorrt_llm._torch.moe.fused_moe.routing import (
            DeepSeekV3MoeRoutingMethod,
            DeepSeekV4MoeRoutingMethod,
            MiniMaxM3MoeRoutingMethod,
        )

        act_dtype = torch.bfloat16 if dtype_name == "bfloat16" else torch.float16
        # Exact bench_moe routing-logit dtype policy
        # (tests/microbenchmarks/bench_moe/cli.py:77-83).
        fp32_routing = bool(model.router_fp32) or model.routing_method_cls in (
            DeepSeekV3MoeRoutingMethod,
            DeepSeekV4MoeRoutingMethod,
            MiniMaxM3MoeRoutingMethod,
        )
        return act_dtype, torch.float32 if fp32_routing else act_dtype

    @version_incompatible_errors_as_skip
    def build(self, run: RunSpec, ctx: RunContext) -> ModuleHandle:
        if int(ctx.world_size) != int(run.case.world_size):
            raise ValueError(
                f"case world_size={run.case.world_size} does not match runtime world_size={ctx.world_size}"
            )
        if not str(ctx.device).startswith("cuda"):
            raise ModuleAdapterSkip(f"cuda_required:v1_configurable cannot build on {ctx.device}")

        import torch
        from bench_moe.build import (
            _backend_name_from_module,
            _build_moe_module,
            _calculate_num_chunks_safe,
            _comm_method_name,
            _epilogue_activation_name,
            _scheduler_kind_name,
        )
        from bench_moe.case_runner import _force_comm_env
        from bench_moe.mapping import _build_mapping_from_config, _resolve_mapping_layout
        from bench_moe.routing import _build_routing_plan, _per_rank_tokens

        from tensorrt_llm._torch.autotuner import AutoTuner
        from tensorrt_llm._torch.moe.fused_moe.impl_environment import MoEEnvFlag

        model, workload, config = self._runtime_specs(run)
        world_size = int(run.case.world_size)
        try:
            moe_ep_size, _moe_tp_size, enable_dp = _resolve_mapping_layout(config, world_size)
        except ValueError as exc:
            raise ModuleAdapterSkip(f"invalid_mapping:{exc}") from exc

        rc_spec = workload.routing_control
        routing_plan = None
        try:
            if rc_spec.is_active:
                routing_plan = _build_routing_plan(
                    rc_spec,
                    num_tokens=int(workload.num_tokens),
                    world_size=world_size,
                    top_k=int(model.top_k),
                    num_experts=int(model.num_experts),
                    moe_ep_size=int(moe_ep_size),
                    enable_dp=bool(enable_dp),
                )
                per_rank = list(routing_plan.per_rank_num_tokens)
            else:
                per_rank = _per_rank_tokens(workload, world_size, enable_dp=bool(enable_dp))
        except Exception as exc:
            raise ModuleAdapterSkip(f"routing_plan_error:{type(exc).__name__}:{exc}") from exc

        try:
            mapping = _build_mapping_from_config(config, world_size)
        except ValueError as exc:
            raise ModuleAdapterSkip(f"invalid_mapping:{exc}") from exc
        if int(mapping.rank) != int(ctx.rank):
            raise ModuleAdapterSkip(
                f"mapping_rank_mismatch:bench_moe mpi_rank={mapping.rank}, moduleperf rank={ctx.rank}"
            )

        dtype_name = str(run.requested_config.get("dtype") or "bfloat16")
        act_dtype, routing_logits_dtype = self._runtime_dtypes(torch, model, dtype_name)
        device = torch.device(ctx.device)
        if device.index is None:
            device = torch.device(f"cuda:{torch.cuda.current_device()}")
        local_num_tokens = int(per_rank[ctx.rank]) if ctx.rank < len(per_rank) else 0
        all_rank_num_tokens: Optional[list[int]] = list(per_rank)
        # Exact bench_moe semantics: non-attention-DP replicated batches pass
        # None so the scheduler derives token counts from x.shape[0]
        # (tests/microbenchmarks/bench_moe/case_runner.py:501-504).
        if not bool(mapping.enable_attention_dp):
            all_rank_num_tokens = None

        shared_expert_key = MoEEnvFlag.SHARED_EXPERT_FUSION.value
        env_keys = ("TRTLLM_FORCE_COMM_METHOD", "ENABLE_PERFECT_ROUTER", shared_expert_key)
        env_before = {key: os.environ.get(key) for key in env_keys}
        weight_seed = _stable_seed(
            "moduleperf-moe-v1-weights", run.candidate_id, int(ctx.random_seed)
        )
        moe = None
        try:
            AutoTuner.get().setup_distributed_state(mapping)
            AutoTuner.get().clear_cache()
            _force_comm_env(config.comm_method, env_before["TRTLLM_FORCE_COMM_METHOD"])

            # Weight generation and packing are delegated wholesale to
            # bench_moe.build._build_moe_module. That verified path constructs
            # the quantization fixture at tests/microbenchmarks/bench_moe/build.py:438-462,
            # creates backend-aware weights at lines 504-509, then load_weights /
            # post_load_weights at lines 511-512. For NVFP4 the underlying packed
            # weight/scale layout is generated by tests/unittest/_torch/moe/quantize_utils.py:749-853.
            # No weight-layout or packing decision is reimplemented in moduleperf.
            with _seeded_torch_rng(torch, weight_seed):
                moe, routing_logits_dtype = _build_moe_module(
                    model=model,
                    config=config,
                    mapping=mapping,
                    moe_backend=config.backend,
                    use_cuda_graph=bool(config.cuda_graph),
                    # Same symmetric-memory workspace sizing as bench_moe:
                    # global per-rank maximum, never this rank's local count
                    # (tests/microbenchmarks/bench_moe/case_runner.py:526-534).
                    max_num_tokens=max(int(max(per_rank)) if per_rank else 0, 1),
                    use_low_precision_moe_combine=bool(config.use_low_precision_moe_combine),
                    enable_perfect_router=False,
                    dtype=act_dtype,
                    routing_logits_dtype=routing_logits_dtype,
                    device=device,
                )
        except Exception:
            _restore_env(env_before)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            raise

        state: dict[str, Any] = {
            "model_spec": model,
            "workload_spec": workload,
            "config_spec": config,
            "mapping": mapping,
            "per_rank_num_tokens": per_rank,
            "local_num_tokens": local_num_tokens,
            "all_rank_num_tokens": all_rank_num_tokens,
            "routing_plan": routing_plan,
            "act_dtype": act_dtype,
            "routing_logits_dtype": routing_logits_dtype,
            "device": device,
            "env_before": env_before,
            "weight_seed": int(weight_seed),
            "input_cache": {},
        }
        try:
            actual_backend = _backend_name_from_module(moe)
            scheduler_kind = _scheduler_kind_name(moe)
            actual_comm_method = _comm_method_name(moe)
            actual_epilogue_activation = _epilogue_activation_name(moe)
            num_chunks = _calculate_num_chunks_safe(moe, all_rank_num_tokens)
        except Exception:
            self.reset(ModuleHandle(module=moe, state=state, introspection={}))
            raise
        quant = str(run.requested_config.get("quant") or "NO_QUANT").upper()
        introspection = {
            "actual_backend": actual_backend,
            "scheduler_kind": scheduler_kind,
            "actual_comm_method": actual_comm_method,
            "actual_epilogue_activation": actual_epilogue_activation,
            "num_chunks": num_chunks,
            "actual_config": {
                "backend": actual_backend,
                "requested_backend": config.backend,
                "scheduler_kind": scheduler_kind,
                "comm_method": actual_comm_method,
                "requested_comm_method": config.comm_method,
                "parallel_mode": config.parallel_mode,
                "moe_ep_size": int(mapping.moe_ep_size),
                "moe_tp_size": int(mapping.moe_tp_size),
                "enable_attention_dp": bool(mapping.enable_attention_dp),
                "cuda_graph": bool(config.cuda_graph),
                "quant_algo": quant,
                "dtype": dtype_name,
                "num_experts": int(model.num_experts),
                "top_k": int(model.top_k),
                "hidden_size": int(model.hidden_size),
                "intermediate_size": int(model.intermediate_size),
                "max_num_tokens": max(int(max(per_rank)) if per_rank else 0, 1),
                "epilogue_activation": actual_epilogue_activation,
                "num_chunks": num_chunks,
            },
            "weight_provenance": v1_weight_provenance(
                model_key=str(run.case.model),
                quant_algo=quant,
                weight_seed=weight_seed,
            ),
            "parallel_mapping": {
                "world_size": world_size,
                "parallel_mode": config.parallel_mode,
                "moe_ep_size": int(mapping.moe_ep_size),
                "moe_tp_size": int(mapping.moe_tp_size),
                "enable_attention_dp": bool(mapping.enable_attention_dp),
                "simulated_parallel": False,
                "rank": int(mapping.rank),
            },
        }
        handle = ModuleHandle(module=moe, state=state, introspection=introspection)
        if actual_backend != config.backend.upper():
            reason = (
                f"backend_fallback:requested backend {config.backend!r} "
                f"fell back to {actual_backend!r}"
            )
            self.reset(handle)
            raise ModuleAdapterSkip(reason)
        return handle

    @version_incompatible_errors_as_skip
    def make_inputs(self, run: RunSpec, handle: ModuleHandle, ctx: RunContext) -> InputPack:
        from bench_moe.case_runner import _select_routing_inputs
        from bench_moe.utils import _make_inputs

        state = handle.state
        model = state["model_spec"]
        workload = state["workload_spec"]
        mapping = state["mapping"]
        per_rank = list(state["per_rank_num_tokens"])
        local_num_tokens = int(state["local_num_tokens"])
        # PLAN section 4.1 requires inputs to be a pure function of the
        # candidate identity plus the runner seed.  Rank is included because
        # attention-DP shards are intentionally distinct inputs on each rank;
        # it is absent from the weight seed because weights must be identical
        # across ranks before EP/TP sharding.
        input_seed = _stable_seed(
            "moduleperf-moe-v1-input",
            run.candidate_id,
            int(ctx.random_seed),
            int(ctx.rank),
            local_num_tokens,
        )
        x, router_logits = _make_inputs(
            local_num_tokens,
            int(model.hidden_size),
            int(model.num_experts),
            state["act_dtype"],
            state["routing_logits_dtype"],
            state["device"],
            seed=int(input_seed),
            cache=state["input_cache"],
        )

        rc_spec = workload.routing_control
        routing_inputs = None
        if rc_spec.is_active and state.get("routing_plan") is not None:
            routing_inputs, rc_skip = _select_routing_inputs(
                moe=handle.module,
                model=model,
                rc_spec=rc_spec,
                routing_plan=state["routing_plan"],
                rank=int(ctx.rank),
                moe_ep_size=int(mapping.moe_ep_size),
                enable_attention_dp=bool(mapping.enable_attention_dp),
                base_router_logits=router_logits,
                device=state["device"],
                act_dtype=state["act_dtype"],
                routing_logits_dtype=state["routing_logits_dtype"],
            )
            if routing_inputs is None:
                assert rc_skip is not None
                raise ModuleAdapterSkip(rc_skip.skip_reason)
            router_logits = routing_inputs.router_logits

        tensors = {
            "x": x,
            "router_logits": router_logits,
        }
        if routing_inputs is not None and routing_inputs.materialized_ids is not None:
            tensors["materialized_ids"] = routing_inputs.materialized_ids
            tensors["materialized_scales"] = routing_inputs.materialized_scales
        metadata = {
            "local_num_tokens": local_num_tokens,
            "per_rank_num_tokens": per_rank,
            "all_rank_num_tokens": state["all_rank_num_tokens"],
            "routing_control_active": bool(rc_spec.is_active),
            "routing_mode": rc_spec.routing_mode,
            "forced_routing_active": bool(rc_spec.is_active and rc_spec.routing_mode == "forced"),
        }
        if routing_inputs is not None:
            metadata.update(
                {
                    "routing_path": routing_inputs.routing_path,
                    "routing_realization_status": routing_inputs.realization_status,
                    "routing_realization_reason": routing_inputs.realization_reason,
                    "routing_warnings": list(routing_inputs.warnings),
                }
            )
        if isinstance(handle.introspection, dict) and isinstance(
            handle.introspection.get("actual_config"), dict
        ):
            actual_config = handle.introspection["actual_config"]
            actual_config["routing_control_active"] = bool(rc_spec.is_active)
            actual_config["routing_mode"] = rc_spec.routing_mode
            if routing_inputs is not None:
                actual_config["routing_path"] = routing_inputs.routing_path
                actual_config["routing_realization_status"] = routing_inputs.realization_status
                actual_config["routing_realization_reason"] = routing_inputs.realization_reason
                actual_config["routing_warnings"] = list(routing_inputs.warnings)
        return InputPack(tensors=tensors, metadata=metadata, seed=int(input_seed))

    @version_incompatible_errors_as_skip
    def run(self, handle: ModuleHandle, inputs: InputPack) -> Callable[[], Any]:
        moe = handle.module
        x = inputs.tensors["x"]
        router_logits = inputs.tensors["router_logits"]
        all_rank_num_tokens = inputs.metadata.get("all_rank_num_tokens")

        if inputs.metadata.get("forced_routing_active"):
            from bench_moe.routing import _maybe_install_routing_control_patch

            patch_cm = _maybe_install_routing_control_patch(
                moe,
                inputs.tensors.get("materialized_ids"),
                inputs.tensors.get("materialized_scales"),
                active=True,
            )
            try:
                patch_cm.__enter__()
            except Exception:
                raise
            if isinstance(handle.state, dict):
                handle.state["routing_patch_cm"] = patch_cm

        # bench_moe runs its tactical autotune pre-pass after construction and
        # before any warmup/timed forward (case_runner.py:818-825).  ``run()``
        # is the same untimed setup point in moduleperf, so invoke the verified
        # helper here rather than making the returned measurement callable change
        # behavior on its first invocation.  The helper wraps one forward in
        # ``torch.inference_mode(), autotune(cache_path=...)`` plus the NCCL
        # window discard scope (bench_moe/timing/autotune.py:58-65).  As in
        # bench_moe, an autotune exception is recorded but does not prevent the
        # subsequent measurement attempt.
        try:
            from bench_moe.timing import _run_autotune

            autotune_status = _run_autotune(
                moe,
                x,
                router_logits,
                all_rank_num_tokens,
                False,
            )
        except Exception as exc:
            autotune_status = f"failed:{type(exc).__name__}: {exc}"
        if isinstance(handle.state, dict):
            handle.state["bench_moe_autotune_status"] = autotune_status
        if isinstance(handle.introspection, dict) and isinstance(
            handle.introspection.get("actual_config"), dict
        ):
            handle.introspection["actual_config"]["bench_moe_autotune_status"] = autotune_status
            handle.introspection["actual_config"]["bench_moe_autotune_fast"] = False

        # Every invocation of the returned callable is the same tuned module
        # boundary.  Its inference and NCCL-window lifetime semantics copy
        # bench_moe's ordinary forward closure (bench_moe/timing/eager.py:87-91)
        # and the pre-capture/capture passes used by cuda_graph timing.
        def timed_call():
            import torch
            from tensorrt_llm._torch.nccl_window_tensor_scope import (
                discard_nccl_window_tensor_outputs,
            )

            with torch.inference_mode(), discard_nccl_window_tensor_outputs(
                (x, router_logits)
            ):
                return moe.forward(x, router_logits, all_rank_num_tokens=all_rank_num_tokens)

        return timed_call

    def reset(self, handle: ModuleHandle) -> None:
        state = handle.state if isinstance(handle.state, dict) else dict(handle.state)
        patch_cm = state.pop("routing_patch_cm", None)
        if patch_cm is not None:
            try:
                patch_cm.__exit__(None, None, None)
            except Exception:
                pass

        module = handle.module
        destroy = getattr(module, "destroy", None)
        if callable(destroy):
            try:
                destroy()
            except Exception:
                pass

        env_before = state.get("env_before")
        if isinstance(env_before, Mapping):
            _restore_env(env_before)

        try:
            from tensorrt_llm._torch.autotuner import AutoTuner
            from tensorrt_llm._torch.moe.fused_moe.impl_environment import collect_moe_environment

            AutoTuner.get().clear_cache()
            collect_moe_environment(force=True)
        except Exception:
            pass

        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        if isinstance(handle.state, dict):
            handle.state.clear()
        gc.collect()


__all__ = ["MoeV1Adapter", "v1_weight_provenance"]
