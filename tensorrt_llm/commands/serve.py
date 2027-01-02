# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import asyncio
import atexit
import contextlib
import gc
import json
import os
import re
import secrets
import signal
import socket
import subprocess  # nosec B404
import sys
import tempfile
import time
import uuid
from importlib.util import find_spec
from pathlib import Path
from types import FrameType
from typing import (TYPE_CHECKING, Any, Dict, Iterator, Literal, NoReturn,
                    Optional, Sequence, Set)

import click
import pydantic
import torch
import uvloop
import yaml
from strenum import StrEnum
from torch.cuda import device_count

from tensorrt_llm import LLM as PyTorchLLM
from tensorrt_llm import MultimodalEncoder
from tensorrt_llm._errors import ConfigInputError
from tensorrt_llm._torch.mmap_utils import \
    RELEASE_CHECKPOINT_PAGE_CACHE_ENV as _RELEASE_CHECKPOINT_PAGE_CACHE_ENV
from tensorrt_llm._utils import mpi_rank
from tensorrt_llm._utils import normalize_disagg_role as _serving_role
from tensorrt_llm._utils import set_prometheus_multiproc_dir
from tensorrt_llm.commands import _telemetry as _command_telemetry
from tensorrt_llm.commands._config_overrides import (ConfigOverride,
                                                     ConfigOverrideError,
                                                     apply_config_overrides,
                                                     parse_config_overrides)
from tensorrt_llm.commands._serve_stability import stability_option
from tensorrt_llm.commands.mooncake import (mooncake_donor, mooncake_master,
                                            mooncake_pool_report)
from tensorrt_llm.commands.serve_cli._net import (_bind_listener,
                                                  _diagnose_port_in_use,
                                                  _listener_address_family,
                                                  _publish_bound_address)
from tensorrt_llm.commands.utils import (collect_explicit_cli_keys,
                                         get_is_diffusion_only_model)
from tensorrt_llm.executor.mpi_session import find_free_ipc_addr
from tensorrt_llm.executor.startup_checks import no_visible_gpu_error
from tensorrt_llm.executor.utils import MAX_NUM_FRONTENDS, LlmLauncherEnvs
from tensorrt_llm.inputs.multimodal import MultimodalServerConfig
from tensorrt_llm.llmapi.disagg_utils import (
    CtxGenServerConfig, DisaggClusterConfig, DisaggServerConfig,
    MetadataServerConfig, ServerRole, extract_disagg_cluster_config,
    parse_disagg_config_file, parse_metadata_server_config_file,
    validate_config_bool, validate_internal_request_auth_key)
from tensorrt_llm.llmapi.engine_client._endpoint_config import (
    read_engine_endpoint, validate_engine_env_overrides)
from tensorrt_llm.llmapi.llm_args import (SERVE_CLI_CONFIG_FIELDS,
                                          BaseCudaGraphConfig,
                                          CacheTransceiverConfig, KvCacheConfig,
                                          KvCacheConnectorConfig, SleepConfig,
                                          TorchLlmArgs, build_cli_config)
from tensorrt_llm.llmapi.llm_utils import update_llm_args_with_extra_dict
from tensorrt_llm.llmapi.reasoning import (ReasoningParserFactory,
                                           detect_auto_reasoning_parser)
from tensorrt_llm.llmapi.reasoning.registry import REASONING_PARSERS
from tensorrt_llm.llmapi.reasoning.resolvers import DEEPSEEK_R1_ONLY_MODEL_TYPES
from tensorrt_llm.logger import logger, severity_map
from tensorrt_llm.mapping import CpType
from tensorrt_llm.serve import OpenAIDisaggServer, OpenAIServer, envs
from tensorrt_llm.serve._frontend_processes import (
    _frontend_affinity_sockets, _init_multi_frontend_mode,
    _signal_frontend_ready, _spawn_attached_frontends,
    _terminate_attached_frontends, _watch_attached_frontends)
from tensorrt_llm.serve.middleware.user_middleware import \
    _apply_fastapi_middlewares
from tensorrt_llm.serve.multi_frontend import (LAUNCHER_UDS_ENV,
                                               LAUNCHER_UDS_NAME,
                                               MultiFrontendServing)
from tensorrt_llm.serve.parsers.tool.registry import (TOOL_PARSERS,
                                                      resolve_auto_tool_parser)
from tensorrt_llm.tools.importlib_utils import import_custom_module_from_dir
from tensorrt_llm.usage import TerminalOutcome, apply_usage_session_config
from tensorrt_llm.usage import config as _telemetry_config
from tensorrt_llm.usage import (get_observed_signal,
                                record_termination_observation,
                                set_lifecycle_phase, set_usage_context)
from tensorrt_llm.usage.usage_lib import _mark_visual_gen

if TYPE_CHECKING:
    from mpi4py import MPI

    # Type-only: the visual_gen tree is imported lazily inside the VisualGen
    # code paths so plain LLM serving never pays its import cost.
    from tensorrt_llm.visual_gen.args import VisualGenArgs

# Popen for the disaggregated proxy's process guard.
_child_p_global: Optional[subprocess.Popen] = None


class _VisualGenStartupTermination(BaseException):

    def __init__(self, signum: int) -> None:
        super().__init__(signum)
        self.signum = signum


def _terminate_visual_gen_startup(signum: int,
                                  frame: Optional[FrameType]) -> NoReturn:
    del frame
    raise _VisualGenStartupTermination(signum)


def _report_observed_child_failure(return_code: int, component: str,
                                   lifecycle_phase: str) -> None:
    """Preserve a child failure for the parent's authoritative exit boundary."""
    # A child terminated as part of an already-observed process signal is a
    # shutdown consequence, not evidence that the child caused the shutdown.
    if get_observed_signal():
        return
    if return_code < 0:
        signal_number = -return_code
        exit_code = 128 + signal_number
    else:
        signal_number = 0
        exit_code = return_code
    record_termination_observation(
        TerminalOutcome(
            termination_kind="worker_failure",
            component=component,
            reporting_source="supervisor",
            exit_code_known=True,
            exit_code=exit_code,
            signal_number=signal_number,
        ),
        lifecycle_phase=lifecycle_phase,
    )


def _apply_effective_telemetry_config(llm_args: dict,
                                      *,
                                      telemetry: bool,
                                      component: str = "server") -> dict:
    """Apply a parsed config opt-out before later setup can fail.

    Returns the mapping to use; never modifies ``llm_args``. The caller
    rebinds its name to the result.
    """
    telemetry_config = llm_args.get("telemetry_config")
    if telemetry_config is not None:
        if not telemetry:
            telemetry_config = telemetry_config.model_copy(
                update={"disabled": True})
            llm_args = {**llm_args, "telemetry_config": telemetry_config}
        apply_usage_session_config(
            telemetry_config,
            default_usage_context="cli_serve",
            component=component,
            lifecycle_phase="config_validation",
        )
    return llm_args


def _pop_bool_config_option(config: dict[str, Any], key: str) -> bool:
    return validate_config_bool(config.pop(key, False), key)


def is_non_default_or_required(param_name, value, explicit_cli_keys):
    """
    Check if a parameter should be explicitly included in llm_args.

    Returns True if parameter is either:
    1. Always required (core params that must be present), OR
    2. Set explicitly on the CLI (its name or one of its constructor
       scalars is in `explicit_cli_keys`), OR
    3. Different from its default value in the backend's LlmArgs class
    """
    always_include = {
        "model", "backend", "tokenizer", "custom_tokenizer",
        "post_processor_hook", "postprocess_tokenizer_dir"
    }

    if param_name in always_include:
        return True

    if value is None:
        return False

    if param_name in explicit_cli_keys:
        return True

    # LlmArgs fields built from CLI scalars whose names differ from the field
    # name (e.g. `--free_gpu_memory_fraction` constructs `kv_cache_config`).
    cli_derived_fields = {
        **SERVE_CLI_CONFIG_FIELDS,
    }
    if any(s in explicit_cli_keys
           for s in cli_derived_fields.get(param_name, ())):
        return True

    llm_args_class = TorchLlmArgs

    field_info = llm_args_class.model_fields.get(param_name)
    if not field_info:
        return False

    default = field_info.default
    if callable(default):
        default = default()
    elif field_info.default_factory is not None:
        default = field_info.get_default(call_default_factory=True)

    return value != default


# CLI/API defaults are sourced from the TorchLlmArgs field defaults so they stay
# in lock-step with the args class and can't drift.
_LLM_ARGS_FIELDS = TorchLlmArgs.model_fields


def _parse_config_overrides(
        assignments: Sequence[str]) -> tuple[ConfigOverride, ...]:
    try:
        return parse_config_overrides(
            assignments,
            allowed_roots=_LLM_ARGS_FIELDS,
        )
    except ConfigOverrideError as error:
        raise click.BadParameter(str(error), param_hint="--set") from error


def _apply_config_overrides(
        config: Dict[str, Any],
        overrides: Sequence[ConfigOverride]) -> Dict[str, Any]:
    try:
        return apply_config_overrides(config, overrides)
    except ConfigOverrideError as error:
        raise click.BadParameter(str(error), param_hint="--set") from error


def get_llm_args(
        model: str,
        tokenizer: Optional[str] = None,
        custom_tokenizer: Optional[str] = None,
        post_processor_hook: Optional[str] = None,
        backend: str = "pytorch",
        generation_config: str = _LLM_ARGS_FIELDS["generation_config"].default,
        max_beam_width: int = _LLM_ARGS_FIELDS["max_beam_width"].default,
        max_batch_size: int = _LLM_ARGS_FIELDS["max_batch_size"].default,
        max_num_tokens: int = _LLM_ARGS_FIELDS["max_num_tokens"].default,
        max_seq_len: int = None,
        tensor_parallel_size: int = 1,
        pipeline_parallel_size: int = 1,
        context_parallel_size: int = 1,
        cp_config: Optional[dict] = None,
        moe_expert_parallel_size: Optional[int] = None,
        gpus_per_node: Optional[int] = None,
        free_gpu_memory_fraction: float = 0.9,
        kv_cache_dtype: str = "auto",
        num_postprocess_workers: int = 0,
        num_serve_frontends: int = 1,
        trust_remote_code: bool = False,
        revision: Optional[str] = None,
        reasoning_parser: Optional[str] = None,
        otlp_traces_endpoint: Optional[str] = None,
        enable_chunked_prefill: bool = False,
        enable_attention_dp: bool = False,
        video_pruning_rate: Optional[float] = None,
        telemetry: bool = True,
        agent_percentage: float = 0.0,
        agent_types: Optional[str] = None,
        explicit_cli_keys: Optional[Set[str]] = None,
        enable_locality_domains: bool = False,
        **llm_args_extra_dict: Any):

    explicit_cli_keys = explicit_cli_keys or set()

    if gpus_per_node is None:
        gpus_per_node = device_count()
        if gpus_per_node == 0:
            raise no_visible_gpu_error()

    # TODO: This manual cp_type conversion can be removed once cp_config
    # is refactored to a typed Pydantic model with enum coercion
    if cp_config is not None and "cp_type" in cp_config:
        cp_config = cp_config.copy()
        try:
            cp_config["cp_type"] = CpType[cp_config["cp_type"].upper()]
        except KeyError:
            raise ValueError(f"Invalid cp_type: {cp_config['cp_type']}. " \
                             f"Must be one of: {', '.join([t.name for t in CpType])}")

    cli_maybe_overrides = {
        "model":
        model,
        "backend":
        backend,
        "generation_config":
        generation_config,
        "tokenizer":
        tokenizer,
        "custom_tokenizer":
        custom_tokenizer,
        "post_processor_hook":
        post_processor_hook,
        "postprocess_tokenizer_dir":
        tokenizer or model,
        "kv_cache_config":
        build_cli_config("kv_cache_config",
                         free_gpu_memory_fraction=free_gpu_memory_fraction,
                         kv_cache_dtype=kv_cache_dtype),
        "cp_config":
        cp_config,
        "scheduler_config":
        None,
        "max_batch_size":
        max_batch_size,
        "max_beam_width":
        max_beam_width,
        "tensor_parallel_size":
        tensor_parallel_size,
        "pipeline_parallel_size":
        pipeline_parallel_size,
        "context_parallel_size":
        context_parallel_size,
        "moe_expert_parallel_size":
        moe_expert_parallel_size,
        "gpus_per_node":
        gpus_per_node,
        "trust_remote_code":
        trust_remote_code,
        "max_num_tokens":
        max_num_tokens,
        "max_seq_len":
        max_seq_len,
        "num_postprocess_workers":
        num_postprocess_workers,
        "num_serve_frontends":
        num_serve_frontends,
        "enable_chunked_prefill":
        enable_chunked_prefill,
        "enable_attention_dp":
        enable_attention_dp,
        "enable_locality_domains":
        enable_locality_domains,
        "revision":
        revision,
        "reasoning_parser":
        reasoning_parser,
        "otlp_traces_endpoint":
        otlp_traces_endpoint,
        "multimodal_config":
        build_cli_config("multimodal_config",
                         video_pruning_rate=video_pruning_rate)
        if video_pruning_rate is not None else None,
        "telemetry_config":
        _telemetry_config.TelemetryConfig(
            disabled=not telemetry,
            usage_context=_telemetry_config.UsageContext.CLI_SERVE),
        "agent_percentage":
        agent_percentage,
        "agent_types":
        agent_types,
    }

    llm_args = {
        param: value
        for param, value in cli_maybe_overrides.items()
        if is_non_default_or_required(param, value, explicit_cli_keys)
    }

    return llm_args, llm_args_extra_dict


def _build_llm_args_from_disagg_server_cfg(other_args: Dict) -> Dict:
    """Construct llm_args from a disaggregated server config's `other_args`.

    `other_args` is a single source — there is no separate CLI / YAML
    distinction here. Every key is user-set, so we pass all keys as
    `explicit_cli_keys` to `get_llm_args` to bypass the value-based filter
    that would otherwise drop fields equal to their LlmArgs class defaults
    (e.g. `tensor_parallel_size: 1`).

    Do NOT pass `explicit_cli_keys` to `update_llm_args_with_extra_dict`:
    `llm_args_extra_dict` here is just the catch-all for kwargs that didn't
    match `get_llm_args`'s named signature (e.g. `quant_config`,
    `lora_config`, `pytorch_backend_config`) — it isn't a separate YAML
    being overridden. Passing the explicit set would trigger the merge
    function's "drop YAML keys claimed by explicit CLI" filter and
    silently lose those kwargs.
    """
    disagg_explicit_keys = set(other_args)
    llm_args, llm_args_extra_dict = get_llm_args(
        **other_args, explicit_cli_keys=disagg_explicit_keys)
    return update_llm_args_with_extra_dict(llm_args, llm_args_extra_dict)


def _reserve_multi_frontend_port(host: str, port: int,
                                 family: socket.AddressFamily) -> socket.socket:
    """Refuse a port another server uses; return a lock to hold while serving.

    SO_REUSEPORT would let a second server of the same user join the port. A
    plain bind catches any listener (SO_REUSEADDR ignores TIME_WAIT), and an
    abstract Unix socket named after the port catches a launcher that has not
    started listening yet.
    """
    lock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        lock.bind(f"\0trtllm-serve-{os.geteuid()}-{port}")
    except OSError as e:
        lock.close()
        raise RuntimeError(f"Port {port} is already reserved by another "
                           f"multi-frontend trtllm-serve: {e}") from e
    try:
        with socket.socket(family, socket.SOCK_STREAM) as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind((host, port))
    except OSError as e:
        lock.close()
        raise RuntimeError(
            f"Failed to bind socket to {host}:{port}: {e}. "
            f"Port holder(s): {_diagnose_port_in_use(port)}") from e
    return lock


@contextlib.contextmanager
def _provision_kv_cache_pool(llm_args: dict,
                             owns_engine: bool = True) -> Iterator[dict]:
    """Bring up the shared cache this server joins, for its lifetime.

    A connector backed by a cluster-wide pool needs that pool reachable before
    any rank opens a handle, and the LLM constructor spawns the ranks, so this
    wraps the construction. A deployment that provisions the pool externally is
    detected and left alone.

    Only the process that owns the engine does this. An attached frontend
    re-execs this command line but shares the launcher's executor, so it would
    otherwise render a second client config over the first.

    Yields the mapping to pass to the LLM constructor; never modifies
    ``llm_args``. The caller binds the yielded mapping (``as llm_args``).
    """
    if not owns_engine:
        yield llm_args
        return

    from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import \
        maybe_provision_pool

    connector_config = llm_args.get("kv_connector_config")
    if isinstance(connector_config, dict):
        # A YAML section arrives unvalidated, and the pool has to be described
        # before the LLM constructor would coerce it. The validated model is
        # handed on so it is not parsed twice.
        connector_config = KvCacheConnectorConfig(**connector_config)
        llm_args = {**llm_args, "kv_connector_config": connector_config}

    with maybe_provision_pool(connector_config):
        yield llm_args


def _listen_on_launcher_uds(llm: PyTorchLLM) -> tuple[socket.socket, str]:
    """Bind and listen on the Unix socket for launcher-owned forwarded routes.

    Queued startup probes are answered as soon as uvicorn accepts, instead of
    waiting for the next connection-refusal retry in an attached frontend.

    It lives in the multi-frontend ipc dir, which is private to the user and
    removed, socket file included, when the executor proxy shuts down.
    """
    # Populated by the classic IPC or external gRPC executor proxy in launcher mode.
    ipc_dir = getattr(llm._executor, "_multi_frontend_ipc_dir", None)
    if not ipc_dir:
        raise ValueError(
            "num_serve_frontends > 1 requires the classic IPC or external gRPC "
            "executor proxy in multi-frontend mode")
    path = os.path.join(ipc_dir, LAUNCHER_UDS_NAME)
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        sock.bind(path)
        sock.listen(socket.SOMAXCONN)
    except OSError:
        sock.close()
        raise
    return sock, path


def _share_prometheus_multiproc_dir(llm, ipc_dir: str) -> None:
    """Give every frontend one PROMETHEUS_MULTIPROC_DIR before spawning them.

    Not via set_prometheus_multiproc_dir(): it keeps only its latest
    TemporaryDirectory alive, so OpenAIServer's later call would delete this one.
    """
    if envs.PROMETHEUS_MULTIPROC_DIR:
        return
    if llm.args.return_perf_metrics or llm.args.perf_metrics_output_dir:
        path = tempfile.mkdtemp(prefix="prometheus_", dir=ipc_dir)
        os.environ["PROMETHEUS_MULTIPROC_DIR"] = path
        logger.info(
            f"Shared PROMETHEUS_MULTIPROC_DIR for all frontends: {path}")


def _resolve_default_num_serve_frontends(
        llm_args: dict,
        *,
        requested: bool,
        port: int,
        grpc: bool,
        report_addr: Optional[str],
        enable_sleep_mode: bool,
        enable_checkpoint_mode: bool = False) -> dict:
    """Fall back to one frontend where the default count cannot run.

    An explicit count (CLI, --config YAML or --set) is left alone, so the
    guard that owns the conflict still rejects it.

    Returns the mapping to use; never modifies ``llm_args``. The caller
    rebinds its name to the result.
    """
    num_frontends = llm_args.get("num_serve_frontends", 1)
    if requested or num_frontends <= 1:
        return llm_args
    if grpc:
        # OpenEngine supports several frontends, but only when asked to.
        reason = "--grpc"
    elif port == 0 or report_addr:
        reason = "--port 0 / --report_addr"
    elif llm_args.get("orchestrator_type") is not None:
        reason = f"orchestrator_type={llm_args['orchestrator_type']!r}"
    elif llm_args.get("enable_resource_governor"):
        reason = "enable_resource_governor"
    elif enable_sleep_mode:
        reason = "--enable_sleep_mode"
    elif enable_checkpoint_mode:
        reason = "--enable_checkpoint_mode"
    else:
        return llm_args
    logger.info(
        f"num_serve_frontends defaults to {num_frontends} for the OpenAI HTTP "
        f"server only; running 1 frontend because of {reason}. Pass "
        "--num_serve_frontends explicitly to override.")
    return {**llm_args, "num_serve_frontends": 1}


def _bool_setting(value: object) -> bool:
    """A boolean LLM argument as TorchLlmArgs reads it; False if it does not parse.

    A value that does not parse is left to the LLM arguments' own validation.
    """
    try:
        return pydantic.TypeAdapter(bool).validate_python(value)
    except pydantic.ValidationError:
        return False


def _kv_events_enabled(cache: KvCacheConfig | dict | None) -> bool:
    """Nested --set overrides can turn a validated config back into a dict."""
    if cache is None:
        return False
    events = (cache.get("kv_events_config")
              if isinstance(cache, dict) else cache.kv_events_config)
    if isinstance(events, dict):
        return _bool_setting(events.get("enable_kv_cache_events"))
    return events is not None and events.enable_kv_cache_events


def _dense_dwdp_setting(dwdp_config: object) -> bool:
    """Whether a ``dwdp_config`` value of the LLM arguments enables dense DWDP.

    The value is a ``DwdpConfig`` once the YAML is merged, or a mapping; a
    value that does not parse is left to the LLM arguments' own validation.
    """
    if isinstance(dwdp_config, dict):
        return _bool_setting(dwdp_config.get("enable_dense"))
    return getattr(dwdp_config, "enable_dense", False) is True


#: The ``TRTLLM_DISAGG_ROLE`` of the servers of a disaggregated MPI launch, by
#: server type.
_DISAGG_SERVER_ROLES = {"ctx": "context", "gen": "generation"}

_DENSE_DWDP_FOR_CONTEXT_ONLY = (
    "dwdp_config.enable_dense is for context servers only: dense DWDP gathers "
    "the dense weights of every covered layer in every forward, decode steps "
    "included.")


def _effective_remote_disagg_env(
        server_role: str | None,
        llm_args: dict[str, object]) -> tuple[str | None, str | None, bool]:
    """Return ``(role, role_source, benchmark_gen_only)`` for a remote frontend.

    Matches the precedence of ``--server_role``, YAML ``env_overrides``, and
    ``envs`` before ``LLM.__init__`` applies ``env_overrides``.
    """
    env_overrides = llm_args.get("env_overrides")
    overrides = env_overrides if isinstance(env_overrides, dict) else {}
    if server_role is not None:
        role = _serving_role(server_role.strip())
        role_source: str | None = "--server_role"
    elif ("TRTLLM_DISAGG_ROLE" in overrides
          and overrides["TRTLLM_DISAGG_ROLE"] is not None):
        role = _serving_role(str(overrides["TRTLLM_DISAGG_ROLE"]).strip())
        role_source = "env_overrides.TRTLLM_DISAGG_ROLE"
    else:
        raw_env = envs.TRTLLM_DISAGG_ROLE
        role = _serving_role(None if raw_env is None else raw_env.strip())
        role_source = "TRTLLM_DISAGG_ROLE"

    if ("TRTLLM_DISAGG_BENCHMARK_GEN_ONLY" in overrides
            and overrides["TRTLLM_DISAGG_BENCHMARK_GEN_ONLY"] is not None):
        benchmark_gen_only = (str(
            overrides["TRTLLM_DISAGG_BENCHMARK_GEN_ONLY"]) == "1")
    else:
        benchmark_gen_only = bool(envs.TRTLLM_DISAGG_BENCHMARK_GEN_ONLY)
    return role, role_source, benchmark_gen_only


def _check_context_only_settings(llm_args: dict, *, warn: bool) -> None:
    """Refuse dense DWDP on a generation server; warn without the context role.

    Dense DWDP (``dwdp_config.enable_dense``) gathers dense weights for every
    covered layer in every forward, including decode steps, so it targets
    context servers. :func:`_serving_role` reads the role from
    ``TRTLLM_DISAGG_ROLE``. ``launch_server`` and external gRPC servers publish
    it from ``--server_role``; the disaggregated MPI worker publishes it from
    the server type; a local gRPC server keeps its environment value. A server
    without the context role logs a warning naming the remedy. This check runs
    before the LLM builds, so a refused launch fails before model loading.

    Args:
        llm_args: The merged LLM arguments of the server.
        warn: Whether to log the warning; an attached frontend repeats its
            launcher's check without it.

    Raises:
        click.BadParameter: Dense DWDP is refused for the server's role.
    """
    if not _dense_dwdp_setting(llm_args.get("dwdp_config")):
        return
    role = _serving_role(envs.TRTLLM_DISAGG_ROLE)
    if role == "generation":
        raise click.BadParameter(
            f"{_DENSE_DWDP_FOR_CONTEXT_ONLY} Remove it from this server's "
            "configuration.")
    if warn and role != "context":
        logger.warning(
            "dwdp_config.enable_dense is set on a server without the context "
            "role, where dense DWDP gathers the dense weights of every covered "
            "layer in every forward, decode steps included. It is meant for "
            "context servers and refused on generation servers; launch "
            "context servers with --server_role CONTEXT (a gRPC server with "
            "TRTLLM_DISAGG_ROLE=context) so that the role is checked.")


def _refuse_dense_dwdp_on_generation_servers(
        disagg_cfg: DisaggServerConfig) -> None:
    """Refuse dense DWDP on the generation servers of a disaggregated MPI launch.

    Every rank of the launch runs this on the same configuration before the
    world is split, so a refused launch exits on every rank. The server
    process of an instance's leader would refuse it too, but only once the
    instance's other ranks wait for its MPI tasks, which then never come.

    Raises:
        click.BadParameter: A generation server enables dense DWDP, in its own
            settings or in the top-level ones it inherits.
    """
    for server_cfg in disagg_cfg.server_configs:
        if (_DISAGG_SERVER_ROLES.get(server_cfg.type) == "generation" and
                _dense_dwdp_setting(server_cfg.other_args.get("dwdp_config"))):
            raise click.BadParameter(
                f"{_DENSE_DWDP_FOR_CONTEXT_ONLY} Set it under context_servers "
                "only: the generation servers also inherit the top-level "
                "settings.")


def _set_rank_info_auth_key(llm_args: dict, key: bytes) -> None:
    """Provision native transfer authentication before executor workers are spawned."""
    config = llm_args.get("cache_transceiver_config")
    if config is None:
        return
    elif isinstance(config, dict):
        config = CacheTransceiverConfig(**config)
    else:
        config = config.model_copy(deep=True)
    config._rank_info_auth_key = key
    llm_args["cache_transceiver_config"] = config


def _apply_default_checkpoint_page_cache_release(llm_args: dict,
                                                 default_value: str = "auto"
                                                 ) -> None:
    """Propagate effective TRTLLM_RELEASE_CHECKPOINT_PAGE_CACHE via env_overrides.

    Precedence is explicit ``llm_args["env_overrides"]`` (server YAML), then
    the current process ``os.environ``, then ``default_value``. Forwarding the
    effective value through ``env_overrides`` ensures existing MPI workers
    observe the same setting as rank 0.
    """
    overrides = llm_args.get("env_overrides")
    if overrides and _RELEASE_CHECKPOINT_PAGE_CACHE_ENV in overrides:
        return
    env_value = envs.TRTLLM_RELEASE_CHECKPOINT_PAGE_CACHE
    effective_value = default_value if env_value is None else env_value
    llm_args["env_overrides"] = {
        **(overrides or {}),
        _RELEASE_CHECKPOINT_PAGE_CACHE_ENV: effective_value,
    }


def _has_colocated_disagg_instances(world_comm: "MPI.Intracomm",
                                    sub_comm: "MPI.Intracomm",
                                    instance_idx: int) -> bool:
    """Return whether any host running ``sub_comm`` also hosts another instance.

    Collective over ``world_comm`` and ``sub_comm``: every rank must call this
    before branching on leader vs. worker roles.
    """
    from mpi4py import MPI

    host_comm = world_comm.Split_type(MPI.COMM_TYPE_SHARED)
    try:
        local_colocated = len(set(host_comm.allgather(instance_idx))) > 1
    finally:
        host_comm.Free()
    return any(sub_comm.allgather(local_colocated))


def launch_server(
        host: str,
        port: int,
        llm_args: dict,
        tool_parser: Optional[str] = None,
        middleware: Sequence[str] = (),
        chat_template: Optional[str] = None,
        metadata_server_cfg: Optional[MetadataServerConfig] = None,
        server_role: Optional[ServerRole] = None,
        disagg_cluster_config: Optional[DisaggClusterConfig] = None,
        multimodal_server_config: Optional[MultimodalServerConfig] = None,
        served_model_name: Optional[str] = None,
        allow_request_chat_template: bool = False,
        num_input_processor_workers: int = 8,
        num_media_load_workers: int = 8,
        multi_frontend_enabled: bool = True,
        internal_disagg_auth_key: Optional[str] = None,
        report_addr: Optional[str] = None,
        enable_runtime_control_endpoints: bool = False,
        runtime_control_api_key: Optional[str] = None,
        enable_checkpoint_mode: bool = False,
        enable_prompt_embeds: bool = False,
        verbatim_model_name: bool = False,
        offload_frontend_dir: Optional[str] = None,
        offload_bind_interface: Optional[str] = None,
        offload_disagg_launch: Optional[dict[str, Any]] = None,
        offload_allow_loopback: bool = True,
        offload_static_gen_host: Optional[str] = None) -> None:

    # Model validation normalizes graph settings; keep those changes local to
    # this launch as well as edits to the outer mapping.
    llm_args = dict(llm_args)
    cuda_graph_config = llm_args.get("cuda_graph_config")
    if isinstance(cuda_graph_config, BaseCudaGraphConfig):
        llm_args["cuda_graph_config"] = cuda_graph_config.model_copy(deep=True)

    # Publish an explicit serving role before constructing/spawning the model.
    # Remote-tail context workers use it to omit generation-only weights.
    if server_role is not None:
        role = server_role.name.lower()
        os.environ[DisaggLauncherEnvs.TLLM_DISAGG_ROLE] = role
        # MPI workers can predate this process (trtllm-llmapi-launch) and then
        # never see the variable above; forward it through worker_main's
        # explicit environment overrides as well.
        llm_args["env_overrides"] = {
            **(llm_args.get("env_overrides") or {}),
            DisaggLauncherEnvs.TLLM_DISAGG_ROLE.value:
            role,
        }

    backend = llm_args["backend"]
    model = served_model_name or llm_args["model"]
    if internal_disagg_auth_key is not None:
        _set_rank_info_auth_key(llm_args,
                                internal_disagg_auth_key.encode("utf-8"))

    multi_frontend = _init_multi_frontend_mode(llm_args, multi_frontend_enabled)
    if offload_frontend_dir is not None and multi_frontend.is_attached_frontend:
        raise ValueError(
            "Offload launch requires a local generation engine, but this "
            "process is configured to attach to an existing engine.")
    if not multi_frontend_enabled:
        # Entry points that disable multi-frontend mode must not hand the knob
        # to the LLM constructor, which rejects unknown keys.
        llm_args.pop("num_serve_frontends", None)
    _check_context_only_settings(llm_args,
                                 warn=not multi_frontend.is_attached_frontend)
    # An attached frontend gets the launcher's socket from its spawn env; the
    # launcher is its parent.
    multi_frontend_serving = None
    if multi_frontend.is_attached_frontend:
        attached_launcher_uds = envs.consume(LAUNCHER_UDS_ENV)
        if attached_launcher_uds is not None:
            multi_frontend_serving = MultiFrontendServing(
                launcher_uds=attached_launcher_uds,
                is_launcher=False,
                launcher_pid=os.getppid(),
                frontend_id=envs.TLLM_EXECUTOR_FRONTEND_ID,
                num_frontends=multi_frontend.num_frontends)
    if enable_runtime_control_endpoints and multi_frontend.num_frontends > 1:
        raise click.BadParameter(
            "Runtime control endpoints require num_serve_frontends=1 because "
            "replay protection is local to each frontend.")
    # Same hazard the disaggregated fleet guard covers: _spawn_attached_frontends
    # re-execs this command line verbatim, so with port 0 every frontend binds
    # its own kernel-assigned port instead of sharing one, and every frontend
    # also re-runs _publish_bound_address, leaving the reader with whichever
    # child wrote last.
    if (port == 0 or report_addr) and multi_frontend.num_frontends > 1:
        raise click.BadParameter(
            "port 0 and --report_addr are only supported with a single serving "
            f"frontend, but num_serve_frontends={multi_frontend.num_frontends}."
        )
    if multi_frontend.is_launcher or multi_frontend.is_attached_frontend:
        # The Responses API store is per-process in-memory: with several
        # frontends behind one SO_REUSEPORT port, a follow-up request may
        # land on a sibling that has no record of the previous response.
        # Disable storage group-wide (OpenAIServer.enable_store).
        if not envs.TRTLLM_RESPONSES_API_DISABLE_STORE:
            if offload_frontend_dir is not None:
                logger.warning(
                    "offload_generation_frontend: stateful Responses API "
                    "storage (store/previous_response_id) is disabled because "
                    "offload requires multiple frontends and "
                    "num_postprocess_workers > 0; the per-frontend in-memory "
                    "store cannot be shared across frontends.")
            else:
                logger.warning(
                    "num_serve_frontends > 1: stateful Responses API storage "
                    "(store/previous_response_id) is disabled; the per-frontend "
                    "in-memory store cannot be shared across frontends. Pass "
                    "--num_serve_frontends 1 to keep it.")
        os.environ["TRTLLM_RESPONSES_API_DISABLE_STORE"] = "1"

    address_family = _listener_address_family("server", host, port)
    # port == 0 lets the kernel pick the port; the caller then needs a way
    # to learn it, either by service discovery or by report_addr.
    assert port > 0 or disagg_cluster_config is not None or report_addr, (
        "Port must be specified unless disagg cluster config or "
        "--report_addr is provided")
    port_lock = (_reserve_multi_frontend_port(host, port, address_family)
                 if multi_frontend.is_launcher else contextlib.nullcontext())
    # Every frontend process binds its own listening socket on the same port;
    # the kernel load-balances accepts across them.
    reuse_port = multi_frontend.is_launcher or multi_frontend.is_attached_frontend
    with port_lock, _bind_listener("server",
                                   host,
                                   port,
                                   family=address_family,
                                   reuse_port=reuse_port) as s:
        if port == 0:
            port = s.getsockname()[1]

        # Only now is the address final, and the socket stays bound from here
        # until uvicorn takes it over, so no one can steal the port in between.
        _publish_bound_address(report_addr, host, port)

        # The affinity ports are bound before the LLM is created, so the
        # executor's outgoing connections cannot take one of them.
        with (_frontend_affinity_sockets(
                host, port, address_family, multi_frontend,
                llm_args.get("serve_frontend_affinity_port_stride"),
                _diagnose_port_in_use) as
              (affinity_socket, attached_affinity_sockets),
              _provision_kv_cache_pool(
                  llm_args,
                  owns_engine=not multi_frontend.is_attached_frontend
                  and envs.TLLM_ENGINE_ENDPOINT is None) as llm_args):
            if backend == 'pytorch':
                llm_args = dict(llm_args)
                llm_args.pop("build_config", None)
                default_page_cache = ("0" if (
                    envs.TLLM_DISAGG_RUN_REMOTE_MPI_SESSION_CLIENT == "1"
                    and envs.TLLM_DISAGG_COLOCATED_INSTANCES == "1") else
                                      "auto")
                _apply_default_checkpoint_page_cache_release(
                    llm_args, default_value=default_page_cache)
                if offload_frontend_dir is not None and multi_frontend.is_launcher:
                    from tensorrt_llm.serve._offload_frontend import \
                        prepare_offload_dir
                    if not internal_disagg_auth_key:
                        raise click.BadParameter(
                            "offload_generation_frontend requires internal_request_auth_key"
                        )
                    prepare_offload_dir(offload_frontend_dir)
                    llm_args["_offload_frontend_config"] = {
                        "dir": offload_frontend_dir,
                        "auth_key": internal_disagg_auth_key,
                        "bind_host": host,
                        "bind_interface": offload_bind_interface,
                        "allow_loopback": offload_allow_loopback,
                        "static_gen_host": offload_static_gen_host,
                        "deployment_id": envs.TRTLLM_DISAGG_DEPLOYMENT_ID
                        or None,
                    }
                llm = PyTorchLLM(**llm_args)
            else:
                raise click.BadParameter(
                    f"{backend} is not a known backend, check help for available options.",
                    param_hint="backend")

            # The finally below is the cleanup boundary for the attached
            # frontends and for llm (whose shutdown() is idempotent if
            # uvicorn lifespan already closed it, and otherwise closes it
            # when server setup or uvloop.run fails before lifespan).
            frontend_children = []
            stop_watching_frontends = None
            sockets = [s]
            if affinity_socket is not None:
                sockets.append(affinity_socket)
            launcher_uds_sock = None
            offload_attach_path = None
            try:
                if multi_frontend.is_launcher and offload_frontend_dir is not None:
                    from tensorrt_llm.serve._offload_frontend import \
                        publish_offload_attach_manifest
                    assert internal_disagg_auth_key is not None
                    offload_attach_path = publish_offload_attach_manifest(
                        offload_frontend_dir,
                        llm,
                        multi_frontend.num_frontends,
                        internal_disagg_auth_key,
                        offload_disagg_launch,
                        envs.TRTLLM_DISAGG_DEPLOYMENT_ID or None,
                        launcher_host=host,
                        launcher_port=port,
                        served_model_name=served_model_name,
                        allow_loopback=offload_allow_loopback,
                        server_socket=s)
                elif multi_frontend.is_launcher:
                    launcher_uds_sock, launcher_uds_path = _listen_on_launcher_uds(
                        llm)
                    _share_prometheus_multiproc_dir(
                        llm, os.path.dirname(launcher_uds_path))
                    frontend_children = _spawn_attached_frontends(
                        llm,
                        multi_frontend.num_frontends,
                        extra_env={LAUNCHER_UDS_ENV: launcher_uds_path},
                        report_failure=_report_observed_child_failure,
                        affinity_sockets=attached_affinity_sockets)
                    stop_watching_frontends = _watch_attached_frontends(
                        frontend_children)
                    multi_frontend_serving = MultiFrontendServing(
                        launcher_uds=launcher_uds_path,
                        is_launcher=True,
                        num_frontends=multi_frontend.num_frontends)
                    sockets.append(launcher_uds_sock)

                server = OpenAIServer(
                    generator=llm,
                    model=model,
                    tool_parser=tool_parser,
                    server_role=server_role,
                    metadata_server_cfg=metadata_server_cfg,
                    disagg_cluster_config=disagg_cluster_config,
                    multimodal_server_config=multimodal_server_config,
                    chat_template=chat_template,
                    allow_request_chat_template=allow_request_chat_template,
                    input_processor_workers=num_input_processor_workers,
                    media_load_workers=num_media_load_workers,
                    internal_disagg_auth_key=internal_disagg_auth_key,
                    enable_runtime_control_endpoints=
                    enable_runtime_control_endpoints,
                    runtime_control_api_key=runtime_control_api_key,
                    enable_checkpoint_mode=enable_checkpoint_mode,
                    multi_frontend_serving=multi_frontend_serving,
                    graceful_shutdown_timeout=llm.args.
                    serve_graceful_shutdown_timeout_s,
                    enable_prompt_embeds=enable_prompt_embeds,
                    verbatim_model_name=verbatim_model_name)
                _apply_fastapi_middlewares(server.app, middleware)
                _executor = getattr(llm, "_executor", None)
                if multi_frontend.is_launcher and offload_frontend_dir is not None:
                    from tensorrt_llm.serve._offload_frontend import \
                        install_offload_readiness_gate
                    assert internal_disagg_auth_key is not None
                    install_offload_readiness_gate(
                        server.app,
                        offload_frontend_dir,
                        _executor,
                        internal_disagg_auth_key,
                        envs.TRTLLM_DISAGG_DEPLOYMENT_ID or None,
                    )
                elif getattr(_executor, "_is_remote_offload_frontend", False):
                    from tensorrt_llm.serve._offload_frontend import \
                        install_offload_readiness_gate
                    install_offload_readiness_gate(
                        server.app,
                        None,
                        _executor,
                        None,
                        None,
                    )

                # Optionally disable GC (default: not disabled)
                if envs.TRTLLM_SERVER_DISABLE_GC:
                    gc.disable()

                executor = getattr(llm, "_executor", None)
                set_on_engine_lost = getattr(executor, "set_on_engine_lost",
                                             None)
                if callable(set_on_engine_lost):

                    def _stop_on_engine_lost(proxy: object) -> None:
                        if getattr(proxy, "doing_shutdown", False):
                            return
                        endpoint = getattr(proxy, "endpoint", "<engine>")
                        reason = (
                            f"External trtllm.engine.v1 engine {endpoint} was lost; "
                            "initiating frontend shutdown")
                        signal_once = getattr(server, "_signal_shutdown_once",
                                              None)
                        if callable(signal_once):
                            signal_once(reason)
                        else:
                            logger.error(reason)
                            signal.raise_signal(signal.SIGINT)

                    set_on_engine_lost(_stop_on_engine_lost)

                _signal_frontend_ready(multi_frontend)
                uvloop.run(server(host, port, sockets=sockets))
            finally:
                try:
                    if stop_watching_frontends is not None:
                        stop_watching_frontends.set()
                    if frontend_children:
                        _terminate_attached_frontends(frontend_children)
                    if launcher_uds_sock is not None:
                        # Its file goes with the ipc dir (see _listen_on_launcher_uds).
                        launcher_uds_sock.close()
                    if offload_attach_path is not None:
                        try:
                            os.unlink(offload_attach_path)
                        except OSError:
                            pass
                finally:
                    shutdown = getattr(llm, "shutdown", None)
                    if callable(shutdown):
                        if sys.exc_info()[0] is not None:
                            try:
                                shutdown()
                            except Exception as shutdown_exc:
                                logger.error(
                                    f"Failed to shut down LLM during launch_server cleanup: {shutdown_exc}"
                                )
                        else:
                            shutdown()


def launch_mm_encoder_server(
    host: str,
    port: int,
    encoder_args: dict,
    metadata_server_cfg: Optional[MetadataServerConfig] = None,
    allow_request_chat_template: bool = False,
) -> None:
    # Never write into the caller's mapping; every edit below is on this copy.
    encoder_args = dict(encoder_args)
    model = encoder_args["model"]
    encoder_args.pop("build_config", None)
    mm_encoder = MultimodalEncoder(**encoder_args)

    server = OpenAIServer(
        generator=mm_encoder,
        model=model,
        server_role=ServerRole.MM_ENCODER,
        metadata_server_cfg=metadata_server_cfg,
        tool_parser=None,
        allow_request_chat_template=allow_request_chat_template,
        graceful_shutdown_timeout=mm_encoder.args.
        serve_graceful_shutdown_timeout_s)
    uvloop.run(server(host, port))


# HF causal-LM architecture -> TRT-LLM text-embedding architecture. The embeddings
# subcommand declares embedding intent (cf. SGLang --is-embedding); this maps known
# sentence-transformers decoder backbones onto their pooling+normalize wrapper class.
# To support another decoder embedder, add its HF architecture here and a matching
# `*ForTextEmbedding` model class (see Qwen3ForTextEmbedding in modeling_qwen3.py).
# Architectures absent from this map are left as declared (the model self-routes).
_EMBEDDING_ARCH_MAP = {
    "Qwen3ForCausalLM": "Qwen3ForTextEmbedding",
}

# Qwen3-Reranker checkpoints declare their causal-LM architecture because they
# are trained to answer yes or no. The rerank command supplies the serving
# intent needed to select the scalar text-reranking wrapper.
_RERANK_ARCHITECTURE = "Qwen3ForTextReranking"
_RERANK_ARCH_MAP = {"Qwen3ForCausalLM": _RERANK_ARCHITECTURE}


def _is_pplx_decider_checkpoint(model: str,
                                revision: Optional[str] = None) -> bool:
    """Return whether a checkpoint has the pplx-decider decision contract."""
    try:
        if os.path.isdir(model):
            decision_config_file = os.path.join(model, "decision_config.json")
            if not os.path.isfile(decision_config_file):
                return False
        else:
            from transformers.utils.hub import cached_file
            decision_config_file = cached_file(
                model,
                "decision_config.json",
                revision=revision,
                _raise_exceptions_for_missing_entries=False,
                _raise_exceptions_for_connection_errors=False,
            )
            if decision_config_file is None:
                return False

        with open(decision_config_file) as config_file:
            decision_config = json.load(config_file)
    except (OSError, ValueError) as e:
        logger.warning(
            f"Could not read decision config for embedding routing ({model}): {e}"
        )
        return False

    from tensorrt_llm.serve.render.pplx_decision import \
        validate_pplx_checkpoint_contract
    try:
        validate_pplx_checkpoint_contract(decision_config,
                                          require_calibration=False)
    except ValueError:
        return False
    return True


def _resolve_embedding_architecture_override(
        model: str,
        trust_remote_code: bool,
        revision: Optional[str] = None) -> Optional[dict]:
    """Return a `model_kwargs` architecture override for a known embedder.

    Returns `None` to leave the model's declared architecture unchanged.
    Qwen3-Embedding ships as `Qwen3ForCausalLM` (a causal decoder) plus a
    sentence-transformers pooling/normalize pipeline. Overriding `architectures`
    flips both the model-class selection (`get_model_architecture`) and the
    encoder-vs-generation routing (`is_generation_model`) with one change.
    """
    try:
        from transformers import AutoConfig
        hf_config = AutoConfig.from_pretrained(
            model, trust_remote_code=trust_remote_code, revision=revision)
        architectures = getattr(hf_config, "architectures", None) or []
    except Exception as e:  # noqa: BLE001 - config read is best-effort
        logger.warning(
            f"Could not read model config for embedding routing ({model}): {e}")
        return None

    if not architectures:
        return None
    architecture = architectures[0]
    if architecture == "Qwen3_5Model" and _is_pplx_decider_checkpoint(
            model, revision):
        from tensorrt_llm.serve.render.pplx_decision import \
            PPLX_DECIDER_ARCHITECTURE
        target = PPLX_DECIDER_ARCHITECTURE
    else:
        target = _EMBEDDING_ARCH_MAP.get(architecture)
    if target is None:
        return None

    # Best-effort sanity check on a local checkpoint: warn (don't fail) if the
    # sentence-transformers pooling layout is absent. The subcommand is explicit
    # embedding intent, so we still proceed with last-token pooling + L2 norm.
    if target == "Qwen3ForTextEmbedding" and os.path.isdir(model):
        pooling_cfg = os.path.join(model, "1_Pooling", "config.json")
        if not os.path.isfile(pooling_cfg):
            logger.warning(
                f"{model} maps to {target} but has no 1_Pooling/config.json; "
                "proceeding with last-token pooling + L2 normalize.")

    logger.info(f"Embedding routing: overriding architecture "
                f"{architecture} -> {target}")
    return {"architectures": [target]}


def _reject_encode_only_extra_model_inputs(
        cuda_graph_config: Any, server_name: Literal["embeddings",
                                                     "rerank"]) -> None:
    """Reject encoder CUDA graph extra model inputs for HTTP encode servers.

    The embeddings and rerank request schemas have no field for extra model
    inputs, so the servers call llm.encode() without them and every request
    would miss the declared inputs.
    `cuda_graph_config` is the raw --config mapping or a parsed config object.
    """
    if isinstance(cuda_graph_config, dict):
        specs = cuda_graph_config.get("extra_model_inputs")
    else:
        specs = getattr(cuda_graph_config, "extra_model_inputs", None)
    if specs:
        raise click.BadParameter(
            "cuda_graph_config.extra_model_inputs is not supported by "
            f"trtllm-serve {server_name}: its request schema has no field for "
            "extra model inputs. Pass them through the Python llm.encode() "
            "API instead.",
            param_hint="config")


def _resolve_rerank_architecture_override(
        model: str,
        trust_remote_code: bool,
        revision: Optional[str] = None) -> Optional[dict]:
    """Route a published Qwen3-Reranker checkpoint to its scoring model."""
    try:
        from transformers import AutoConfig
        hf_config = AutoConfig.from_pretrained(
            model, trust_remote_code=trust_remote_code, revision=revision)
        architectures = getattr(hf_config, "architectures", None) or []
    except Exception as e:  # noqa: BLE001 - custom config errors
        raise click.BadParameter(
            f"Could not read model config for rerank routing ({model}): {e}",
            param_hint="model") from e

    if not architectures:
        raise click.BadParameter(
            f"Model {model!r} does not declare an architecture; rerank "
            f"requires {_RERANK_ARCHITECTURE}.",
            param_hint="model")

    source = architectures[0]
    if source == _RERANK_ARCHITECTURE:
        return None

    target = _RERANK_ARCH_MAP.get(source)
    if target is None:
        raise click.BadParameter(
            f"Unsupported rerank architecture {source!r}; expected "
            f"Qwen3ForCausalLM or {_RERANK_ARCHITECTURE}.",
            param_hint="model")

    if os.path.isdir(model):
        score_config = os.path.join(model, "1_LogitScore", "config.json")
        if not os.path.isfile(score_config):
            logger.warning(
                f"{model} maps to {target} but has no "
                "1_LogitScore/config.json; proceeding with the standard "
                "Qwen3-Reranker yes/no token IDs.")

    logger.info(f"Rerank routing: overriding architecture {source} -> {target}")
    return {"architectures": [target]}


def launch_embedding_server(
    host: str,
    port: int,
    llm_args: dict,
    max_queue_delay: float,
    max_queue_size: int,
    metadata_server_cfg: Optional[MetadataServerConfig] = None,
) -> None:
    # Never write into the caller's mapping; every edit below is on this copy.
    llm_args = dict(llm_args)
    model = llm_args["model"]
    llm_args.pop("build_config", None)
    # encode_only is forced on below; drop any value coming from --config to avoid
    # a duplicate keyword argument.
    llm_args.pop("encode_only", None)

    # Sentence-transformers decoder embedders (e.g. Qwen3-Embedding) declare a
    # causal-LM architecture; remap it to the text-embedding model class so the
    # forward returns pooled+normalized sentence embeddings instead of LM logits.
    override = _resolve_embedding_architecture_override(
        model, llm_args.get("trust_remote_code", False),
        llm_args.get("revision"))
    if override is not None:
        model_kwargs = dict(llm_args.get("model_kwargs") or {})
        if "architectures" in model_kwargs:
            # A user-supplied model_kwargs.architectures (e.g. via --config) wins;
            # log so the suppressed auto-remap isn't a silent surprise.
            logger.info(
                "Embedding routing: keeping user-supplied model_kwargs "
                f"architectures={model_kwargs['architectures']} (auto-remap to "
                f"{override['architectures']} suppressed).")
        else:
            model_kwargs["architectures"] = override["architectures"]
        llm_args["model_kwargs"] = model_kwargs

    # Encoder-only (embedding) serving uses the synchronous llm.encode() fast path
    # (no KV cache / sampler / scheduler), coalesced behind the dynamic batcher.
    llm = PyTorchLLM(encode_only=True, **llm_args)

    server = OpenAIServer(
        generator=llm,
        model=model,
        server_role=ServerRole.EMBEDDING,
        metadata_server_cfg=metadata_server_cfg,
        tool_parser=None,
        embedding_max_queue_delay=max_queue_delay,
        embedding_max_queue_size=max_queue_size,
        graceful_shutdown_timeout=llm.args.serve_graceful_shutdown_timeout_s)
    asyncio.run(server(host, port))


def launch_rerank_server(
    host: str,
    port: int,
    llm_args: dict,
    max_queue_delay: float,
    max_queue_size: int,
    metadata_server_cfg: Optional[MetadataServerConfig] = None,
) -> None:
    # Never write into the caller's mapping; every edit below is on this copy.
    llm_args = dict(llm_args)
    model = llm_args["model"]
    llm_args.pop("build_config", None)
    llm_args.pop("encode_only", None)

    model_kwargs = dict(llm_args.get("model_kwargs") or {})
    configured_architectures = model_kwargs.get("architectures")
    if configured_architectures is not None:
        if configured_architectures != [_RERANK_ARCHITECTURE]:
            raise click.BadParameter(
                "Unsupported rerank architecture override "
                f"{configured_architectures!r}; expected "
                f"[{_RERANK_ARCHITECTURE!r}].",
                param_hint="config")
    else:
        override = _resolve_rerank_architecture_override(
            model, llm_args.get("trust_remote_code", False),
            llm_args.get("revision"))
        if override is not None:
            model_kwargs["architectures"] = override["architectures"]

    if model_kwargs:
        llm_args["model_kwargs"] = model_kwargs

    llm = PyTorchLLM(encode_only=True, **llm_args)
    server = OpenAIServer(
        generator=llm,
        model=model,
        server_role=ServerRole.RERANK,
        metadata_server_cfg=metadata_server_cfg,
        tool_parser=None,
        embedding_max_queue_delay=max_queue_delay,
        embedding_max_queue_size=max_queue_size,
        graceful_shutdown_timeout=llm.args.serve_graceful_shutdown_timeout_s)
    asyncio.run(server(host, port))


def launch_visual_gen_server(
        host: str,
        port: int,
        model: str,
        visual_gen_args: Optional["VisualGenArgs"] = None,
        metadata_server_cfg: Optional[MetadataServerConfig] = None,
        middleware: Sequence[str] = (),
        media_load_workers: int = 8,
):
    """Launch a VISUAL_GEN model server for image/video generation.

    Args:
        host: Server hostname.
        port: Server port.
        model: Model path or HuggingFace Hub model ID.
        visual_gen_args: Optional validated VisualGenArgs for model configuration.
        metadata_server_cfg: Unsupported for standalone VisualGen serving;
            passing a non-``None`` value raises ``ValueError``.
        media_load_workers: Size of the pool that reads uploads and
            ``format='path'`` references.
    """
    from tensorrt_llm import _visual_gen_work_log as work_log
    from tensorrt_llm.media.encoding import _x264_preset
    from tensorrt_llm.serve.api.visual_gen.utils import \
        check_path_response_policy

    if metadata_server_cfg is not None:
        raise ValueError(
            "--metadata_server_config_file is not supported for VisualGen serving."
        )

    # Refuse a misconfigured path-response switch or MP4 preset before the model loads.
    check_path_response_policy()
    _x264_preset()

    # Only global rank 0 serves HTTP; in external multi-rank launch ranks > 0
    # must become workers before binding, else every rank on a multi-GPU node
    # races the same port and all but one die EADDRINUSE. VisualGen() on a
    # worker rank never returns (sys.exit in __init__).
    from tensorrt_llm._torch.visual_gen.executor import (
        _detect_external_launch, visual_gen_args_log_record)
    from tensorrt_llm.visual_gen import VisualGen
    ext = _detect_external_launch()
    if ext is not None and ext[0] != 0:
        VisualGen(model=model, args=visual_gen_args)
        return

    # Reserve the listening (host, port) by binding the socket *before*
    # constructing the VisualGen pipeline, then hand the bound socket to
    # uvicorn. VisualGen initialization can take many minutes; if we deferred
    # the bind until uvicorn started, anything else on the host could grab the
    # port in that window and trtllm-serve would die at bind() time.
    address_family = _listener_address_family("VisualGen server", host, port)
    with _bind_listener("VisualGen server", host, port,
                        family=address_family) as s:
        logger.info(f"Initializing VisualGen ({model})")

        previous_sigterm_handler = signal.signal(signal.SIGTERM,
                                                 _terminate_visual_gen_startup)
        visual_gen_model = None
        try:
            visual_gen_model = VisualGen(model=model, args=visual_gen_args)

            n_workers = visual_gen_model.args.parallel_config.n_workers
            logger.info(
                work_log.format_work_record(
                    work_log.ARGS_TAG,
                    visual_gen_args_log_record(visual_gen_model.args)))
            logger.info(f"World size: {n_workers}")
            logger.info(
                f"CFG size: {visual_gen_model.args.parallel_config.cfg_size}")
            logger.info("Ulysses size: "
                        f"{visual_gen_model.args.parallel_config.ulysses_size}")

            from tensorrt_llm.serve.api.visual_gen.server import (
                VisualGenServer, apply_user_middlewares)

            server = VisualGenServer(generator=visual_gen_model,
                                     model=model,
                                     metadata_server_cfg=metadata_server_cfg,
                                     media_load_workers=media_load_workers)
            apply_user_middlewares(server.app, middleware)
            uvloop.run(server(host, port, sockets=[s]))
        except _VisualGenStartupTermination as e:
            if visual_gen_model is not None:
                visual_gen_model.shutdown()
            raise SystemExit(128 + e.signum) from None
        finally:
            signal.signal(
                signal.SIGTERM,
                signal.SIG_DFL if previous_sigterm_handler is None else
                previous_sigterm_handler,
            )


class _DeferredParserChoice(click.Choice):
    """Choice type whose validation runs after ``--custom_module_dirs`` loads plugins."""

    def convert(self, value, param, ctx):
        if value is None:
            return None
        return str(value)


def _validate_parser_choice(value: str, choices: list[str],
                            param_name: str) -> str:
    ctx = click.get_current_context(silent=True)
    param = (next((p for p in ctx.command.params
                   if p.name == param_name), None) if ctx is not None else None)
    try:
        return click.Choice(choices).convert(value, param, ctx)
    except click.BadParameter as exc:
        if exc.param is None and exc.param_hint is None:
            raise click.BadParameter(exc.message,
                                     ctx=ctx,
                                     param_hint=f"'--{param_name}'") from exc
        raise


@click.command("serve")
@click.argument("model", type=str)
@stability_option(
    "--tokenizer",
    type=str,
    default=None,
    help="Path or name of the tokenizer. When using the PyTorch backend, "
    "this replaces the default HuggingFace tokenizer.",
    status="beta")
@stability_option(
    "--custom_tokenizer",
    type=str,
    default=None,
    help=
    "Custom tokenizer type: alias (e.g., 'deepseek_v32') or Python import path "
    "(e.g., 'tensorrt_llm.tokenizer.deepseek_v32.DeepseekV32Tokenizer').",
    status="prototype")
@stability_option(
    "--post_processor_hook",
    type=str,
    default=None,
    help="Python import path of a user post-processing hook applied after "
    "detokenization and before the per-endpoint response formatter (e.g. "
    "'my_pkg.guardrail.MyPostProcessorHook'). The class must be importable "
    "and picklable, take no constructor arguments, and be callable as "
    "'__call__(chunk) -> verdict' (see tensorrt_llm.llmapi.engine_client.postprocessor_hook). "
    "It runs once per output, per streaming chunk, and may rewrite, "
    "suppress, or terminate the output; it owns its own per-request state.",
    status="prototype")
@stability_option("--host",
                  type=str,
                  default="localhost",
                  help="Hostname of the server.",
                  status="beta")
@stability_option("--port",
                  type=int,
                  default=8000,
                  help="Port of the server.",
                  status="beta")
@stability_option(
    "--backend",
    type=click.Choice(["pytorch"]),
    default="pytorch",
    help="The backend to use to serve the model. Default is pytorch backend.",
    status="deprecated")
@stability_option(
    "--generation-config",
    type=click.Choice(["auto", "trtllm"]),
    default=_LLM_ARGS_FIELDS["generation_config"].default,
    help="Sampling defaults source. 'auto' loads supported values from the "
    "model's generation_config.json; 'trtllm' uses TRT-LLM defaults.",
    status="prototype")
@stability_option("--custom_module_dirs",
                  type=click.Path(exists=True,
                                  readable=True,
                                  path_type=Path,
                                  resolve_path=True),
                  default=None,
                  multiple=True,
                  help="Paths to custom module directories to import.",
                  status="prototype")
@stability_option('--log_level',
                  type=click.Choice(severity_map.keys()),
                  default='info',
                  help="The logging level.",
                  status="beta")
@stability_option("--max_beam_width",
                  type=int,
                  default=_LLM_ARGS_FIELDS["max_beam_width"].default,
                  help="Maximum number of beams for beam search decoding.",
                  status="beta")
@stability_option(
    "--max_batch_size",
    type=int,
    default=_LLM_ARGS_FIELDS["max_batch_size"].default,
    help="Maximum number of requests that the engine can schedule.",
    status="beta")
@stability_option(
    "--max_num_tokens",
    type=int,
    default=_LLM_ARGS_FIELDS["max_num_tokens"].default,
    help=
    "Maximum number of batched input tokens after padding is removed in each batch.",
    status="beta")
@stability_option(
    "--max_seq_len",
    type=int,
    default=None,
    help="Maximum total length of one request, including prompt and outputs. "
    "If unspecified, the value is deduced from the model config.",
    status="beta")
@stability_option("--tensor_parallel_size",
                  "--tp_size",
                  type=int,
                  default=1,
                  help='Tensor parallelism size.',
                  status='beta')
@stability_option("--pipeline_parallel_size",
                  "--pp_size",
                  type=int,
                  default=1,
                  help='Pipeline parallelism size.',
                  status='beta')
@stability_option("--context_parallel_size",
                  "--cp_size",
                  type=int,
                  default=1,
                  help='Context parallelism size.',
                  status='beta')
@stability_option("--moe_expert_parallel_size",
                  "--ep_size",
                  type=int,
                  default=None,
                  help="expert parallelism size",
                  status="beta")
@stability_option(
    "--moe_cluster_parallel_size",
    "--cluster_size",
    type=int,
    default=None,
    help="[Deprecated] Expert cluster parallelism size. "
    "This option is no longer supported and will be removed in a future release.",
    status="deprecated")
@stability_option(
    "--gpus_per_node",
    type=int,
    default=None,
    help=
    "Number of GPUs per node. Default to None, and it will be detected automatically.",
    status="beta")
@stability_option("--free_gpu_memory_fraction",
                  "--kv_cache_free_gpu_memory_fraction",
                  type=float,
                  default=0.9,
                  help="Free GPU memory fraction reserved for KV Cache, "
                  "after allocating model weights and buffers.",
                  status="beta")
@stability_option(
    "--kv_cache_dtype",
    type=click.Choice(("auto", "fp8", "nvfp4")),
    default="auto",
    help="KV cache quantization dtype for PyTorch backend. "
    "'auto' uses checkpoint/model metadata; explicit values force override.",
    status="prototype")
@stability_option("--num_postprocess_workers",
                  type=int,
                  default=0,
                  help="Number of workers to postprocess raw responses "
                  "to comply with OpenAI protocol.",
                  status="prototype")
@stability_option(
    "--num_serve_frontends",
    type=click.IntRange(min=1, max=MAX_NUM_FRONTENDS),
    # LlmArgs keeps 1: only trtllm-serve spawns frontends.
    default=8,
    help="Number of HTTP or OpenEngine frontend processes serving one "
    "executor; values > 1 share the serving port via "
    "SO_REUSEPORT (classic IPC or external gRPC executor path). Without an "
    "explicit value, --grpc, TLLM_ENGINE_ENDPOINT, and single-frontend-only "
    "configurations default to 1.",
    status="beta")
@stability_option("--num_input_processor_workers",
                  type=click.IntRange(min=1),
                  default=8,
                  help="Size of the dedicated thread pool that runs the HF "
                  "input processor (multimodal preprocess) on the chat "
                  "and completion endpoints.",
                  status="prototype")
@stability_option("--num_media_load_workers",
                  type=click.IntRange(min=1),
                  default=8,
                  help="Size of the dedicated thread pool that decodes media "
                  "payloads (image / video / audio) for multimodal "
                  "requests. A VisualGen server reads uploads and "
                  "format='path' references on it.",
                  status="prototype")
@stability_option("--trust_remote_code",
                  is_flag=True,
                  default=False,
                  help="Flag for HF transformers.",
                  status="beta")
@stability_option("--hf_revision",
                  "--revision",
                  "revision",
                  type=str,
                  default=None,
                  help="The revision to use for the HuggingFace model "
                  "(branch name, tag name, or commit id). "
                  "Prefer --hf_revision over --revision.",
                  status="beta")
@stability_option(
    "--config",
    "--extra_llm_api_options",
    "extra_llm_api_options",
    type=str,
    default=None,
    help="Path to a YAML configuration file. Explicit CLI flags take precedence "
    "over values in this file, while --set overrides both. Can be specified "
    "as either --config or --extra_llm_api_options.",
    status="prototype")
@stability_option(
    "--set",
    "config_overrides",
    type=str,
    multiple=True,
    help="Override a canonical LlmArgs path as PATH=YAML_VALUE. Repeatable; "
    "applied after --config and dedicated CLI flags. Not supported for "
    "startup, telemetry, environment, server-only, or VisualGen settings.",
    status="prototype")
@stability_option(
    "--reasoning_parser",
    type=_DeferredParserChoice(["auto"] + list(ReasoningParserFactory.keys())),
    default=None,
    help="Specify the parser for reasoning models. "
    "Use 'auto' to automatically select based on the model.",
    status="prototype")
@stability_option("--tool_parser",
                  type=_DeferredParserChoice(["auto"] + TOOL_PARSERS.names()),
                  default=None,
                  help="Specify the parser for tool models. "
                  "Use 'auto' to automatically select based on the model.",
                  status="prototype")
@stability_option("--metadata_server_config_file",
                  type=str,
                  default=None,
                  help="Path to metadata server config file",
                  status="prototype")
@stability_option(
    "--server_role",
    type=str,
    default=None,
    help="Server role for disaggregated serving. "
    "CONTEXT=prefill (prompt processing), GENERATION=decode (token generation), "
    "MM_ENCODER=multimodal encoder. "
    "Required when using service registry.",
    status="prototype")
@stability_option("--otlp_traces_endpoint",
                  type=str,
                  default=None,
                  help="Target URL to which OpenTelemetry traces will be sent.",
                  status="prototype")
@stability_option(
    "--telemetry/--no-telemetry",
    default=True,
    help="Enable or disable anonymous usage telemetry collection.",
    status="beta")
@stability_option("--disagg_cluster_uri",
                  type=str,
                  default=None,
                  help="URI of the disaggregated cluster.",
                  status="prototype")
@stability_option("--enable_chunked_prefill",
                  is_flag=True,
                  default=False,
                  help="Enable chunked prefill",
                  status="prototype")
@stability_option("--enable_attention_dp",
                  is_flag=True,
                  default=False,
                  help="Enable attention data parallel.",
                  status="beta")
@stability_option(
    "--enable_locality_domains",
    is_flag=True,
    default=False,
    help="Enable locality domain execution for supported PyTorch backend ops.",
    status="prototype")
@stability_option(
    "--media_io_kwargs",
    type=str,
    default=None,
    help="Keyword arguments for media I/O as a JSON string. "
    "Keys are modality names (\"video\", \"image\", \"audio\") "
    "whose values are dicts of keyword arguments forwarded to "
    "the corresponding loader. The keys format and device are unsupported. "
    "Example: '{\"video\": {\"extract_audio\": true, "
    "\"num_frames\": 16}}' to enable audio extraction from "
    "video files. Video key enable_fast_seek (default false): jump to the "
    "keyframe before each sampled frame instead of decoding every frame. "
    "Faster when a long video is sampled sparsely. Enable only for trusted "
    "inputs: a crafted file can make each jump decode most of the file "
    "again. A seek does not see a parameter-set change in a sample that is "
    "not a keyframe, so such a stream can return other pixels than an "
    "in-order decode. Requests cannot set it. A server keys the KV cache "
    "and encoder outputs it computes from frames decoded through fast seek "
    "apart from those of an in-order decode. A generation-first "
    "disaggregated deployment stores context KV under the generation "
    "server's key, so its context and generation servers must decode "
    "videos alike: the same enable_fast_seek and "
    "OPENCV_FFMPEG_CAPTURE_OPTIONS and one OpenCV build. To change the "
    "setting, restart the context servers first and the generation "
    "servers last.",
    status="prototype")
@stability_option("--video_pruning_rate",
                  type=float,
                  default=None,
                  help="Pruning rate for video frames in multimodal models. "
                  "Applied by Efficient Video Sampling (EVS). "
                  "None disables EVS, values in [0, 1) enable pruning.",
                  status="prototype")
@stability_option("--chat_template",
                  type=str,
                  default=None,
                  help="Specify a custom chat template. "
                  "Can be a file path or one-liner template string",
                  status="prototype")
@stability_option(
    "--allow_request_chat_template",
    is_flag=True,
    default=False,
    help="Allow clients to supply per-request chat_template values. "
    "Only enable this for trusted clients.",
    status="prototype")
@stability_option(
    "--enable_prompt_embeds",
    is_flag=True,
    default=False,
    help="Accept precomputed input embeddings (prompt_embeds) on "
    "/v1/completions and as chat content parts. Payloads are torch.save "
    "files of one tensor, decoded without unpickling; only enable this for "
    "trusted clients.",
    status="prototype")
@stability_option(
    "--middleware",
    multiple=True,
    type=str,
    help="FastAPI middleware import path to add to the server app. "
    "Can be specified multiple times. Each value must point to either "
    "a middleware class or an async HTTP middleware function.",
    status="prototype")
@stability_option(
    "--grpc",
    is_flag=True,
    default=False,
    help="Run the selected gRPC protocol instead of the OpenAI HTTP server.",
    status="prototype")
@stability_option("--grpc-protocol",
                  type=click.Choice(["smg", "openengine"]),
                  default="smg",
                  help="Protocol used when --grpc is enabled.",
                  status="prototype")
@stability_option(
    "--openengine-metrics-port",
    type=click.IntRange(1, 65535),
    default=None,
    help="OpenEngine Prometheus HTTP port (default: 8001). "
    "Enabled by return_perf_metrics or perf_metrics_output_dir in the engine configuration.",
    status="prototype")
@stability_option(
    "--openengine-metrics-host",
    type=str,
    default=None,
    help="Bind address for OpenEngine Prometheus (default: --host).",
    status="prototype")
@stability_option(
    "--openengine-enable-load-metrics",
    is_flag=True,
    default=False,
    help=
    "Expose per-rank KV occupancy for OpenEngine routing, independently of KV events.",
    status="prototype")
@stability_option(
    "--served_model_name",
    type=str,
    default=None,
    help="The model name used in the API. If not specified, the model path is "
    "used as the model name. This is useful when the model path is long or "
    "when you want to expose a custom name to clients.",
    status="prototype")
@stability_option(
    "--enable_visual_gen",
    is_flag=True,
    default=False,
    help="Enable VisualGen runtime for model checkpoints that support both LLM "
    "and Visual Generation. Not required if --visual_gen_args specified "
    "or the model supports Visual Generation only.",
    status="prototype")
@stability_option("--visual_gen_args",
                  type=str,
                  default=None,
                  help="Path to a YAML file with VisualGen engine args.",
                  status="prototype")
@stability_option(
    "--agent_percentage",
    type=float,
    default=0.0,
    help="The percentage of agent requests to schedule. Defaults to 0.0. "
    "Should be between 0.0 and 1.0.",
    status="prototype")
@stability_option(
    "--agent_types",
    type=str,
    default=None,
    help=
    "Types of agents to schedule. Now Only Support Open Deep Research agent.",
    status="prototype")
@stability_option(
    "--report_addr",
    type=str,
    default=None,
    help="Write the host:port this server actually bound to this file, "
    "atomically, once the socket is bound. Lets --port 0 be used and have the "
    "launcher read the kernel-assigned port back instead of reserving one up "
    "front.",
    status="prototype")
@stability_option(
    "--enable_checkpoint_mode",
    is_flag=True,
    default=False,
    help=
    "Enable experimental resident checkpoint lifecycle and authenticated control endpoints.",
    status="prototype")
@stability_option(
    "--enable_sleep_mode",
    is_flag=True,
    default=False,
    help=
    "Enable runtime-memory checkpointing and authenticated HTTP control endpoints.",
    status="prototype")
def serve(
    model: str,
    tokenizer: Optional[str],
    custom_tokenizer: Optional[str],
    post_processor_hook: Optional[str],
    host: str,
    port: int,
    log_level: str,
    backend: str,
    generation_config: str,
    max_beam_width: int,
    max_batch_size: int,
    max_num_tokens: int,
    max_seq_len: int,
    tensor_parallel_size: int,
    pipeline_parallel_size: int,
    context_parallel_size: int,
    moe_expert_parallel_size: Optional[int],
    moe_cluster_parallel_size: Optional[int],
    gpus_per_node: Optional[int],
    free_gpu_memory_fraction: float,
    kv_cache_dtype: str,
    num_postprocess_workers: int,
    num_serve_frontends: int,
    num_input_processor_workers: int,
    num_media_load_workers: int,
    trust_remote_code: bool,
    revision: Optional[str],
    extra_llm_api_options: Optional[str],
    config_overrides: tuple[str, ...],
    reasoning_parser: Optional[str],
    tool_parser: Optional[str],
    metadata_server_config_file: Optional[str],
    server_role: Optional[str],
    otlp_traces_endpoint: Optional[str],
    enable_chunked_prefill: bool,
    enable_attention_dp: bool,
    disagg_cluster_uri: Optional[str],
    media_io_kwargs: Optional[str],
    agent_percentage: float,
    agent_types: Optional[str],
    video_pruning_rate: Optional[float],
    telemetry: bool,
    custom_module_dirs: list[Path],
    chat_template: Optional[str],
    allow_request_chat_template: bool,
    enable_prompt_embeds: bool,
    middleware: tuple[str, ...],
    grpc: bool,
    grpc_protocol: str,
    openengine_enable_load_metrics: bool,
    openengine_metrics_port: Optional[int],
    openengine_metrics_host: Optional[str],
    enable_visual_gen: bool,
    served_model_name: Optional[str],
    visual_gen_args: Optional[str],
    report_addr: Optional[str],
    enable_locality_domains: bool,
    enable_sleep_mode: bool,
    enable_checkpoint_mode: bool,
) -> None:
    """Running an OpenAI API compatible server

    MODEL: model name or Hugging Face checkpoint path
    """
    is_visual_gen = enable_visual_gen or visual_gen_args is not None
    if is_visual_gen:
        # VisualGen reports no startup error category or startup state.
        _mark_visual_gen()
    logger.set_level(log_level)
    try:
        engine_endpoint = read_engine_endpoint()
    except ValueError as exc:
        raise click.UsageError(str(exc)) from exc
    if engine_endpoint is not None:
        conflicting = {
            "--grpc (--grpc-protocol smg)": grpc
            and grpc_protocol != "openengine",
            "--enable_sleep_mode": enable_sleep_mode,
            "--enable_checkpoint_mode": enable_checkpoint_mode,
            "--visual_gen_args": visual_gen_args,
            "--enable_visual_gen": enable_visual_gen,
            "--media_io_kwargs": media_io_kwargs is not None,
            "--video_pruning_rate": video_pruning_rate is not None,
            "--post_processor_hook": post_processor_hook,
            "--enable_prompt_embeds": enable_prompt_embeds,
        }
        used = [name for name, value in conflicting.items() if value]
        if used:
            raise click.UsageError(
                f"TLLM_ENGINE_ENDPOINT cannot be combined with {', '.join(used)}"
            )
        if server_role is not None and server_role.strip().upper() not in (
                "CONTEXT", "GENERATION"):
            raise click.UsageError(
                "TLLM_ENGINE_ENDPOINT only supports --server_role CONTEXT or "
                f"GENERATION, got {server_role!r}")

        if gpus_per_node is None:
            # No executor runs here, so the node needs no GPU.
            gpus_per_node = 1
    if enable_checkpoint_mode and enable_sleep_mode:
        raise click.UsageError(
            "--enable_checkpoint_mode and --enable_sleep_mode cannot be combined. "
            "Resident checkpoint mode does not release memory.")
    if enable_checkpoint_mode and grpc:
        raise click.UsageError(
            "--enable_checkpoint_mode requires the PyTorch HTTP server.")
    if enable_checkpoint_mode and any(
            value is not None for value in (server_role, disagg_cluster_uri,
                                            metadata_server_config_file)):
        raise click.UsageError(
            "Checkpoint mode does not support --server_role, "
            "--disagg_cluster_uri or --metadata_server_config_file.")
    if enable_sleep_mode and backend != "pytorch":
        raise click.UsageError(
            "--enable_sleep_mode is only supported by the PyTorch backend.")
    if enable_sleep_mode and grpc:
        raise click.UsageError(
            "--enable_sleep_mode is only supported by the HTTP server.")
    runtime_control_api_key = None
    if enable_sleep_mode or enable_checkpoint_mode:
        runtime_control_api_key = envs.TRTLLM_RUNTIME_CONTROL_API_KEY
        if not runtime_control_api_key:
            raise click.UsageError(
                "Runtime controls require TRTLLM_RUNTIME_CONTROL_API_KEY.")

    if not grpc and grpc_protocol != "smg":
        raise click.UsageError("--grpc-protocol requires --grpc")
    if openengine_enable_load_metrics and (not grpc
                                           or grpc_protocol != "openengine"):
        raise click.UsageError(
            "--openengine-enable-load-metrics requires --grpc --grpc-protocol openengine"
        )
    if openengine_metrics_port is not None and (not grpc or grpc_protocol
                                                != "openengine"):
        raise click.UsageError(
            "--openengine-metrics-port requires --grpc --grpc-protocol openengine"
        )
    if openengine_metrics_host is not None and (not grpc or grpc_protocol
                                                != "openengine"):
        raise click.UsageError(
            "--openengine-metrics-host requires --grpc --grpc-protocol openengine"
        )
    if openengine_metrics_port is not None and openengine_metrics_port == port:
        raise click.UsageError(
            "--openengine-metrics-port must differ from --port")

    if moe_cluster_parallel_size is not None:
        logger.warning(
            "--moe_cluster_parallel_size / --cluster_size is deprecated and "
            "no longer supported. This option will be removed in a future release."
        )

    for custom_module_dir in custom_module_dirs:
        try:
            import_custom_module_from_dir(custom_module_dir)
        except Exception as e:
            logger.error(
                f"Failed to import custom module from {custom_module_dir}: {e}")
            raise e

    if tool_parser is not None:
        tool_parser = _validate_parser_choice(tool_parser,
                                              ["auto"] + TOOL_PARSERS.names(),
                                              "tool_parser")
    if reasoning_parser is not None:
        reasoning_parser = _validate_parser_choice(
            reasoning_parser, ["auto"] + list(ReasoningParserFactory.keys()),
            "reasoning_parser")

    if tool_parser == "auto":
        resolved = resolve_auto_tool_parser(model)
        if resolved is None:
            supported_model_types = ", ".join(TOOL_PARSERS.model_types())
            raise click.BadParameter(
                f"Cannot auto-detect tool parser for model '{model}'. "
                f"Supported model types for auto-detection: {supported_model_types}. "
                f"Please specify a parser explicitly: "
                f"{TOOL_PARSERS.names()}",
                param_hint="--tool_parser")
        logger.info(f"Auto-detected tool parser: {resolved}")
        tool_parser = resolved

    if reasoning_parser == "auto":
        detected = detect_auto_reasoning_parser(model)
        if detected.parser is not None:
            logger.info(f"Auto-detected reasoning parser: {detected.parser}")
        elif detected.no_parser_needed:
            logger.info(f"The chat template of model '{model}' never opens a "
                        f"reasoning block; serving without a reasoning parser.")
        else:
            supported_model_types = ", ".join(
                f"{model_type} (R1 only)" if model_type in
                DEEPSEEK_R1_ONLY_MODEL_TYPES else model_type
                for model_type in REASONING_PARSERS.model_types())
            raise click.BadParameter(
                f"Cannot auto-detect reasoning parser for model '{model}'. "
                f"Supported model types for auto-detection: "
                f"{supported_model_types}. "
                f"Please specify a parser explicitly: "
                f"{list(ReasoningParserFactory.keys())}",
                param_hint="--reasoning_parser")
        reasoning_parser = detected.parser
    if "--revision" in sys.argv:
        logger.warning("--revision is deprecated, use --hf_revision instead.")

    explicit_cli_keys = collect_explicit_cli_keys(
        exclude=("extra_llm_api_options", "config", "config_overrides"))

    if not is_visual_gen and get_is_diffusion_only_model(model):
        is_visual_gen = True
        _mark_visual_gen()
    # Honor YAML telemetry opt-out before --set parsing can raise an error.
    raw_llm_args_extra_dict = {}
    if not is_visual_gen and extra_llm_api_options is not None:
        with open(extra_llm_api_options, 'r') as f:
            raw_llm_args_extra_dict = yaml.safe_load(f)
        if raw_llm_args_extra_dict is None:
            raw_llm_args_extra_dict = {}
        elif not isinstance(raw_llm_args_extra_dict, dict):
            raise ConfigInputError("Configuration file root must be a mapping.")
    if not is_visual_gen:
        _command_telemetry.apply_raw_config_telemetry_opt_out(
            raw_llm_args_extra_dict,
            usage_context=_telemetry_config.UsageContext.CLI_SERVE,
            component="server",
            explicit_cli_telemetry="telemetry" in explicit_cli_keys,
        )
    if config_overrides and is_visual_gen:
        raise click.BadParameter(
            "--set configures LlmArgs and is not supported by VisualGen.",
            param_hint="--set")
    parsed_config_overrides = _parse_config_overrides(config_overrides)

    if enable_prompt_embeds and is_visual_gen:
        raise click.UsageError(
            "--enable_prompt_embeds is not supported by VisualGen.")

    if (enable_sleep_mode or enable_checkpoint_mode) and is_visual_gen:
        raise click.UsageError(
            "Runtime controls are only supported by the HTTP "
            "text-generation server.")

    try:
        media_options = json.loads(
            media_io_kwargs) if media_io_kwargs is not None else None
        multimodal_server_config = MultimodalServerConfig(
            media_io_kwargs=media_options)
    except json.JSONDecodeError as error:
        raise ValueError(
            f"Invalid JSON for media_io_kwargs: {error}") from error
    except ValueError as error:
        raise click.BadParameter(str(error),
                                 param_hint="--media_io_kwargs") from error

    def _serve_llm():
        # Remote frontends construct an LLM client but start no local
        # inference engine to count in startup telemetry.
        if engine_endpoint is None:
            try:
                from tensorrt_llm.usage.usage_lib import _mark_llm_startup
                _mark_llm_startup()
            except Exception:
                pass
        nonlocal server_role, allow_request_chat_template
        llm_args_extra_dict = dict(raw_llm_args_extra_dict)
        extra_allow_request_chat_template = _pop_bool_config_option(
            llm_args_extra_dict, "allow_request_chat_template")
        allow_request_chat_template = (allow_request_chat_template
                                       or extra_allow_request_chat_template)
        internal_disagg_auth_key = validate_internal_request_auth_key(
            llm_args_extra_dict.pop("internal_request_auth_key", None))
        offload_disagg_config_file = llm_args_extra_dict.pop(
            "offload_generation_frontend_disagg_config", None)
        offload_gen_instance_idx = llm_args_extra_dict.pop(
            "offload_generation_frontend_instance_idx", None)
        if offload_disagg_config_file is not None:
            if (not isinstance(offload_disagg_config_file, str)
                    or not offload_disagg_config_file.strip()):
                raise click.UsageError(
                    "offload_generation_frontend_disagg_config must be a "
                    "non-empty path string")
            offload_disagg_config_file = offload_disagg_config_file.strip()
        if offload_gen_instance_idx is not None:
            if offload_disagg_config_file is None:
                raise click.UsageError(
                    "offload_generation_frontend_instance_idx requires "
                    "offload_generation_frontend_disagg_config")
            if (isinstance(offload_gen_instance_idx, bool)
                    or not isinstance(offload_gen_instance_idx, int)
                    or offload_gen_instance_idx < 0):
                raise click.UsageError(
                    "offload_generation_frontend_instance_idx must be a "
                    "non-negative integer")
        # Apply to the raw mapping first so a higher-precedence override can
        # replace an invalid YAML value before nested config construction.
        llm_args_extra_dict = _apply_config_overrides(llm_args_extra_dict,
                                                      parsed_config_overrides)
        env_overrides = llm_args_extra_dict.get("env_overrides")
        if isinstance(env_overrides, dict):
            try:
                validate_engine_env_overrides(env_overrides,
                                              process_endpoint=engine_endpoint)
            except ValueError as exc:
                raise click.UsageError(str(exc)) from exc

        llm_args, _ = get_llm_args(
            model=model,
            tokenizer=tokenizer,
            custom_tokenizer=custom_tokenizer,
            post_processor_hook=post_processor_hook,
            backend=backend,
            generation_config=generation_config,
            max_beam_width=max_beam_width,
            max_batch_size=max_batch_size,
            max_num_tokens=max_num_tokens,
            max_seq_len=max_seq_len,
            tensor_parallel_size=tensor_parallel_size,
            pipeline_parallel_size=pipeline_parallel_size,
            context_parallel_size=context_parallel_size,
            moe_expert_parallel_size=moe_expert_parallel_size,
            moe_cluster_parallel_size=moe_cluster_parallel_size,
            gpus_per_node=gpus_per_node,
            free_gpu_memory_fraction=free_gpu_memory_fraction,
            kv_cache_dtype=kv_cache_dtype,
            num_postprocess_workers=num_postprocess_workers,
            num_serve_frontends=num_serve_frontends,
            trust_remote_code=trust_remote_code,
            revision=revision,
            reasoning_parser=reasoning_parser,
            otlp_traces_endpoint=otlp_traces_endpoint,
            enable_chunked_prefill=enable_chunked_prefill,
            enable_attention_dp=enable_attention_dp,
            enable_locality_domains=enable_locality_domains,
            video_pruning_rate=video_pruning_rate,
            telemetry=telemetry,
            agent_percentage=agent_percentage,
            agent_types=agent_types,
            explicit_cli_keys=explicit_cli_keys)

        set_top_level_fields = {
            override.path[0]
            for override in parsed_config_overrides if len(override.path) == 1
        }
        merge_explicit_cli_keys = explicit_cli_keys - set_top_level_fields
        llm_args = update_llm_args_with_extra_dict(
            llm_args,
            llm_args_extra_dict,
            explicit_cli_keys=merge_explicit_cli_keys)
        # Reapply to the effective mapping so --set remains the final source
        # even when an explicit convenience flag targets the same nested field.
        llm_args = _apply_config_overrides(llm_args, parsed_config_overrides)
        if "internal_request_auth_key" in llm_args:
            try:
                internal_disagg_auth_key = validate_internal_request_auth_key(
                    llm_args.pop("internal_request_auth_key"))
            except ValueError as exc:
                raise click.UsageError(str(exc)) from exc
        if enable_sleep_mode and llm_args.get("sleep_config") is None:
            llm_args = {**llm_args, "sleep_config": SleepConfig()}
        if enable_checkpoint_mode:
            from tensorrt_llm.executor.checkpoint import (
                CHECKPOINT_ENABLE_ENV, CHECKPOINT_REQUIRED_ENV)
            if llm_args.get("kv_connector_config") is not None:
                raise click.UsageError(
                    "Checkpoint mode does not support KV connectors.")
            explicit_frontends = (
                "num_serve_frontends" in explicit_cli_keys
                or "num_serve_frontends" in llm_args_extra_dict
                or "num_serve_frontends" in set_top_level_fields)
            if explicit_frontends and llm_args.get("num_serve_frontends",
                                                   1) != 1:
                raise click.UsageError(
                    "Checkpoint mode requires num_serve_frontends=1.")
            overrides = dict(llm_args.get("env_overrides") or {})
            overrides[CHECKPOINT_ENABLE_ENV] = "1"
            for key, value in CHECKPOINT_REQUIRED_ENV.items():
                previous = (overrides[key] if key in overrides else
                            envs.environment_variables[key].read())
                if previous is not None and previous != value:
                    logger.warning(
                        f"Checkpoint mode overrides {key}: {previous} -> {value}."
                    )
                overrides[key] = value
            llm_args["env_overrides"] = overrides
        else:
            from tensorrt_llm.executor.checkpoint import checkpoint_enabled
            if checkpoint_enabled(llm_args.get("env_overrides")):
                raise click.UsageError(
                    "Native checkpoint controls require --enable_checkpoint_mode."
                )

        explicit_frontends_requested = (
            "num_serve_frontends" in explicit_cli_keys
            or "num_serve_frontends" in llm_args_extra_dict
            or "num_serve_frontends" in set_top_level_fields)
        if engine_endpoint is not None:

            def _coerce_external_engine_int(name: str, value: object, *,
                                            default: int) -> int:
                if value is None:
                    return default
                if isinstance(value, bool):
                    raise click.UsageError(
                        f"TLLM_ENGINE_ENDPOINT requires integer {name}, got {value!r}"
                    )
                if isinstance(value, int):
                    return value
                if isinstance(value, str):
                    stripped = value.strip()
                    if re.fullmatch(r"[+-]?[0-9]+", stripped):
                        return int(stripped)
                raise click.UsageError(
                    f"TLLM_ENGINE_ENDPOINT requires integer {name}, got {value!r}"
                )

            if llm_args.get("post_processor_hook"):
                raise click.UsageError(
                    "TLLM_ENGINE_ENDPOINT cannot be combined with post_processor_hook"
                )
            if llm_args.get("generation_config") == "auto":
                raise click.UsageError(
                    "TLLM_ENGINE_ENDPOINT does not support generation_config='auto'; "
                    "use 'trtllm' instead")
            if llm_args.get("multimodal_config") is not None:
                raise click.UsageError(
                    "TLLM_ENGINE_ENDPOINT does not support multimodal_config")
            if llm_args.get("cache_transceiver_config") is not None:
                raise click.UsageError(
                    "TLLM_ENGINE_ENDPOINT does not support cache_transceiver_config"
                )
            if llm_args.get("kv_connector_config") is not None:
                raise click.UsageError(
                    "TLLM_ENGINE_ENDPOINT does not support kv_connector_config")
            if _kv_events_enabled(llm_args.get("kv_cache_config")):
                raise click.UsageError(
                    "TLLM_ENGINE_ENDPOINT does not support "
                    "kv_cache_config.kv_events_config.enable_kv_cache_events")
            effective_role, role_source, benchmark_gen_only = (
                _effective_remote_disagg_env(server_role, llm_args))
            if (not grpc and effective_role == "generation"
                    and internal_disagg_auth_key is None
                    and not benchmark_gen_only):
                raise click.UsageError(
                    f"TLLM_ENGINE_ENDPOINT with {role_source} GENERATION "
                    "requires internal_request_auth_key")
            if ((metadata_server_config_file is not None or disagg_cluster_uri
                 is not None or llm_args.get("disagg_cluster") is not None)
                    and server_role is None):
                raise click.UsageError(
                    "TLLM_ENGINE_ENDPOINT requires --server_role (CONTEXT or "
                    "GENERATION) when disagg_cluster or "
                    "metadata_server_config_file is provided")
            if llm_args.get("sleep_config") is not None:
                raise click.UsageError(
                    "TLLM_ENGINE_ENDPOINT does not support sleep_config")
            if llm_args.get("enable_lora") or llm_args.get(
                    "lora_config") is not None:
                raise click.UsageError(
                    "TLLM_ENGINE_ENDPOINT does not support LoRA (enable_lora / lora_config)"
                )
            if llm_args.get("skip_tokenizer_init"):
                raise click.UsageError(
                    "TLLM_ENGINE_ENDPOINT requires tokenizer; do not set "
                    "skip_tokenizer_init")
            if explicit_frontends_requested:
                coerced_frontends = _coerce_external_engine_int(
                    "num_serve_frontends",
                    llm_args.get("num_serve_frontends"),
                    default=1)
                if coerced_frontends < 1:
                    raise click.UsageError(
                        "TLLM_ENGINE_ENDPOINT requires num_serve_frontends >= 1, "
                        f"got {coerced_frontends}")
                updated_llm_args = {
                    **llm_args,
                    "num_serve_frontends": coerced_frontends,
                }
            else:
                updated_llm_args = {**llm_args, "num_serve_frontends": 1}
            postprocess_workers = _coerce_external_engine_int(
                "num_postprocess_workers",
                llm_args.get("num_postprocess_workers"),
                default=0)
            if postprocess_workers < 0:
                raise click.UsageError(
                    "TLLM_ENGINE_ENDPOINT requires non-negative "
                    f"num_postprocess_workers, got {postprocess_workers}")
            if "num_postprocess_workers" in updated_llm_args:
                updated_llm_args[
                    "num_postprocess_workers"] = postprocess_workers
            beam_width = _coerce_external_engine_int(
                "max_beam_width", llm_args.get("max_beam_width"), default=1)
            if beam_width > 1:
                raise click.UsageError(
                    "TLLM_ENGINE_ENDPOINT does not support max_beam_width > 1")
            if beam_width < 1:
                raise click.UsageError(
                    "TLLM_ENGINE_ENDPOINT requires max_beam_width=1, "
                    f"got {beam_width}")
            if "max_beam_width" in updated_llm_args:
                updated_llm_args["max_beam_width"] = beam_width
            llm_args = updated_llm_args
        else:
            llm_args = _resolve_default_num_serve_frontends(
                llm_args,
                requested=explicit_frontends_requested,
                port=port,
                grpc=grpc,
                report_addr=report_addr,
                enable_sleep_mode=enable_sleep_mode,
                enable_checkpoint_mode=enable_checkpoint_mode)

        llm_args = _apply_effective_telemetry_config(llm_args,
                                                     telemetry=telemetry)
        # Preserve requested settings for failures before entering the LLM constructor.
        if engine_endpoint is None:
            try:
                from tensorrt_llm.usage.usage_lib import \
                    _capture_startup_context
                _capture_startup_context(requested=llm_args)
            except Exception:
                pass

        metadata_server_cfg = parse_metadata_server_config_file(
            metadata_server_config_file)

        # Specify disagg_cluster_config in config file or through command line "--disagg_cluster_uri",
        # but disagg_cluster_uri takes precedence over cluster uri in config file
        disagg_cluster_config = llm_args.get("disagg_cluster")
        llm_args = {k: v for k, v in llm_args.items() if k != "disagg_cluster"}
        if disagg_cluster_config:
            disagg_cluster_config = extract_disagg_cluster_config(
                disagg_cluster_config, disagg_cluster_uri)
        elif disagg_cluster_uri:
            disagg_cluster_config = DisaggClusterConfig(
                cluster_uri=disagg_cluster_uri)

        if metadata_server_cfg is not None or disagg_cluster_config is not None:
            assert (
                server_role is not None
            ), "server_role is required when metadata_server_cfg or disagg_cluster_config is provided"
        if server_role is not None:
            valid_roles = [
                role.name for role in ServerRole
                if role is not ServerRole.VISUAL_GEN
            ]
            try:
                server_role = ServerRole[server_role.upper()]
            except KeyError:
                raise ValueError(f"Invalid server role: {server_role}. "
                                 f"Must be one of: {', '.join(valid_roles)}")
            if server_role is ServerRole.VISUAL_GEN:
                raise ValueError(
                    "ServerRole.VISUAL_GEN is served by VisualGenServer; omit "
                    "--server_role VISUAL_GEN when serving an LLM or launch a "
                    "VisualGen model.")
        _apply_default_checkpoint_page_cache_release(llm_args,
                                                     default_value="auto")
        if offload_disagg_config_file is not None and grpc:
            raise click.UsageError(
                "offload_generation_frontend_disagg_config is not supported "
                "with --grpc")
        if grpc:
            effective_num_serve_frontends = llm_args.get(
                "num_serve_frontends", num_serve_frontends)
            if effective_num_serve_frontends != 1 and grpc_protocol != "openengine":
                raise click.UsageError(
                    "Multiple gRPC frontends require --grpc-protocol openengine."
                )

            # gRPC mode: launch gRPC server instead of OpenAI HTTP server
            # Check for unsupported arguments that are silently ignored in gRPC mode
            allow_remote_openengine_role = (engine_endpoint is not None
                                            and grpc_protocol == "openengine")
            unsupported_args = {
                "tool_parser":
                tool_parser,
                "middleware":
                middleware if middleware else None,
                "chat_template":
                chat_template,
                "allow_request_chat_template":
                allow_request_chat_template
                if allow_request_chat_template else None,
                "enable_prompt_embeds":
                enable_prompt_embeds if enable_prompt_embeds else None,
                "metadata_server_config_file":
                metadata_server_config_file,
                "server_role":
                None if allow_remote_openengine_role else server_role,
                "disagg_cluster_config":
                disagg_cluster_config,
            }
            for name, value in unsupported_args.items():
                if value is not None:
                    raise ConfigInputError(
                        f"Argument '{name}' is not supported when running in gRPC mode. "
                        f"The gRPC server is designed for use with external routers that handle "
                        f"these features (e.g., tool parsing, chat templates).")
            if allow_remote_openengine_role and server_role is not None:
                role = server_role.name.lower()
                os.environ[DisaggLauncherEnvs.TLLM_DISAGG_ROLE] = role
                llm_args = {
                    **llm_args,
                    "env_overrides": {
                        **(llm_args.get("env_overrides") or {}),
                        DisaggLauncherEnvs.TLLM_DISAGG_ROLE.value:
                        role,
                    },
                }
            if internal_disagg_auth_key is not None:
                _set_rank_info_auth_key(
                    llm_args, internal_disagg_auth_key.encode("utf-8"))
            if grpc_protocol == "smg":
                if find_spec("smg_grpc_proto") is None:
                    raise ConfigInputError(
                        "gRPC serving with the SMG protocol requires the optional "
                        "'smg-grpc-proto' package. Install it with: "
                        'pip install "tensorrt_llm[grpc-smg]"')

                from tensorrt_llm.grpc.smg.server import launch_smg_server

                _check_context_only_settings(llm_args, warn=True)
                if media_options:
                    logger.warning(
                        "--media_io_kwargs has no effect with --grpc-protocol smg. "
                        "This route does not load video or audio and decodes "
                        "images without options.")
                launch_smg_server(host=host,
                                  port=port,
                                  llm_args=llm_args,
                                  served_model_name=served_model_name)
            else:
                try:
                    from tensorrt_llm.grpc.openengine.server import \
                        launch_server as launch_grpc_server
                except ImportError as error:
                    raise click.ClickException(
                        f"Failed to import OpenEngine support: {error}. "
                        "Restore the required gRPC runtime with `python -m pip "
                        "install \"grpcio>=1.73.1,<2\" "
                        "\"grpcio-health-checking>=1.73.1,<1.82\"`.") from error

                grpc_multi_frontend = _init_multi_frontend_mode(llm_args,
                                                                enabled=True)
                _check_context_only_settings(
                    llm_args, warn=not grpc_multi_frontend.is_attached_frontend)
                with _provision_kv_cache_pool(
                        llm_args,
                        owns_engine=not grpc_multi_frontend.is_attached_frontend
                        and engine_endpoint is None) as llm_args:
                    launch_grpc_server(
                        host=host,
                        port=port,
                        llm_args=llm_args,
                        served_model_name=served_model_name,
                        report_failure=_report_observed_child_failure,
                        enable_load_metrics=openengine_enable_load_metrics,
                        media_io_kwargs=multimodal_server_config.
                        media_io_kwargs,
                        metrics_host=openengine_metrics_host,
                        metrics_port=8001 if openengine_metrics_port is None
                        else openengine_metrics_port,
                        subagent_affinity_auth_key=internal_disagg_auth_key)
        else:
            if engine_endpoint is not None:
                try:
                    import tensorrt_llm.llmapi.engine_client.grpc_proxy  # noqa: F401
                except ImportError as error:
                    raise click.ClickException(
                        f"Failed to import the trtllm.engine.v1 gRPC client: {error}. "
                        "Restore its runtime with `python -m pip install "
                        "\"grpcio>=1.73.1,<2\" "
                        "\"grpcio-health-checking>=1.73.1,<1.82\" "
                        "\"protobuf>=6.33.6,<7\" \"uvloop>=0.19.0,<0.23.0\"`."
                    ) from error
            # Default: launch OpenAI HTTP server
            offload_frontend_dir: Optional[str] = None
            offload_bind_interface: Optional[str] = None
            offload_disagg_launch: Optional[dict[str, Any]] = None
            offload_allow_loopback: bool = True
            offload_static_gen_host: Optional[str] = None
            if offload_disagg_config_file is not None:
                if engine_endpoint is not None:
                    raise click.UsageError(
                        "offload_generation_frontend_disagg_config is not "
                        "supported with TLLM_ENGINE_ENDPOINT")
                if extra_llm_api_options is None:
                    raise click.UsageError(
                        "offload_generation_frontend_disagg_config requires "
                        "--config <gen_config.yaml> on a shared filesystem")
                if disagg_cluster_config is not None or metadata_server_cfg is not None:
                    raise click.UsageError(
                        "offload_generation_frontend_disagg_config is "
                        "incompatible with dynamic disagg_cluster or "
                        "metadata_server")
                if enable_sleep_mode or enable_checkpoint_mode:
                    raise click.UsageError(
                        "offload_generation_frontend_disagg_config is "
                        "incompatible with sleep/checkpoint runtime controls")
                from tensorrt_llm.llmapi.disagg_utils import extract_disagg_cfg
                from tensorrt_llm.serve._offload_config import (
                    _open_verified_regular_file, serialize_effective_llm_args)
                from tensorrt_llm.serve._offload_frontend import (
                    is_confirmed_same_host_deployment, offload_gen_instance_dir,
                    resolve_standalone_offload_gen_index)
                try:
                    os.close(_open_verified_regular_file(extra_llm_api_options))
                    dcfg_fd = _open_verified_regular_file(
                        offload_disagg_config_file)
                    with os.fdopen(dcfg_fd, "r", encoding="utf-8") as dcfg_fh:
                        raw_dcfg = yaml.safe_load(dcfg_fh)
                    if not isinstance(raw_dcfg, dict):
                        raise ValueError(
                            "offload_generation_frontend_disagg_config must "
                            "contain a YAML mapping")
                    offload_dcfg = extract_disagg_cfg(**raw_dcfg)
                except (OSError, ValueError, PermissionError,
                        yaml.YAMLError) as exc:
                    raise click.UsageError(str(exc)) from exc
                if not getattr(offload_dcfg, "offload_generation_frontend",
                               False):
                    raise click.UsageError(
                        "offload_generation_frontend_disagg_config requires "
                        "offload_generation_frontend: true in the referenced "
                        "disaggregated config")
                disagg_auth = offload_dcfg.internal_request_auth_key
                if (internal_disagg_auth_key is not None
                        and internal_disagg_auth_key != disagg_auth):
                    raise click.UsageError(
                        "internal_request_auth_key in standalone config does "
                        "not match offload_generation_frontend_disagg_config")
                internal_disagg_auth_key = disagg_auth
                allow_request_chat_template = (
                    allow_request_chat_template
                    or offload_dcfg.allow_request_chat_template)
                nfe_eff = llm_args.get("num_serve_frontends", 1)
                npp_eff = llm_args.get("num_postprocess_workers", 0)
                if (isinstance(nfe_eff, bool) or not isinstance(nfe_eff, int)
                        or nfe_eff <= 1):
                    raise click.UsageError(
                        "offload_generation_frontend_disagg_config requires "
                        "num_serve_frontends > 1")
                if (isinstance(npp_eff, bool) or not isinstance(npp_eff, int)
                        or npp_eff <= 0):
                    raise click.UsageError(
                        "offload_generation_frontend_disagg_config requires "
                        "num_postprocess_workers > 0")
                orch = llm_args.get("orchestrator_type")
                if orch in ("ray", "rpc"):
                    raise click.UsageError(
                        "offload_generation_frontend_disagg_config does not "
                        f"support orchestrator_type={orch!r}")
                if llm_args.get(
                        "serve_frontend_affinity_port_stride") is not None:
                    raise click.UsageError(
                        "offload_generation_frontend_disagg_config does not "
                        "support serve_frontend_affinity_port_stride")
                if (llm_args.get("enable_attention_dp")
                        and envs.TRTLLM_PROXY_BATCH_REQUESTS == "1"):
                    raise click.UsageError(
                        "offload_generation_frontend_disagg_config with "
                        "enable_attention_dp is incompatible with "
                        "TRTLLM_PROXY_BATCH_REQUESTS=1; unset "
                        "TRTLLM_PROXY_BATCH_REQUESTS or set it to 0.")
                try:
                    gen_idx, sc_idx = resolve_standalone_offload_gen_index(
                        offload_dcfg,
                        host,
                        port,
                        explicit_gen_idx=offload_gen_instance_idx)
                except ValueError as exc:
                    raise click.UsageError(str(exc)) from exc
                offload_dep_id = envs.TRTLLM_DISAGG_DEPLOYMENT_ID or None
                offload_frontend_dir = offload_gen_instance_dir(
                    offload_disagg_config_file,
                    gen_idx,
                    deployment_id=offload_dep_id)
                offload_bind_interface = (
                    offload_dcfg.offload_generation_frontend_bind_interface)
                offload_static_gen_host = offload_dcfg.server_configs[
                    sc_idx].hostname
                offload_allow_loopback = is_confirmed_same_host_deployment(
                    offload_dcfg.hostname, offload_static_gen_host)
                sa_opts: dict[str, Any] = {
                    "tool_parser":
                    tool_parser,
                    "middleware":
                    list(middleware) if middleware else None,
                    "chat_template":
                    chat_template,
                    "allow_request_chat_template":
                    allow_request_chat_template,
                    "served_model_name":
                    served_model_name,
                    "num_input_processor_workers":
                    num_input_processor_workers,
                    "num_media_load_workers":
                    num_media_load_workers,
                    "enable_prompt_embeds":
                    enable_prompt_embeds,
                    "server_role": (server_role.name if isinstance(
                        server_role, ServerRole) else server_role),
                    "media_io_kwargs":
                    (multimodal_server_config.media_io_kwargs
                     if multimodal_server_config is not None else None),
                }
                offload_disagg_launch = {
                    "disagg_config_file":
                    os.path.abspath(offload_disagg_config_file),
                    "instance_idx":
                    sc_idx,
                    "standalone_config_file":
                    os.path.abspath(extra_llm_api_options),
                    "standalone_effective_llm_args":
                    serialize_effective_llm_args(llm_args),
                    "standalone_serve_options":
                    sa_opts,
                }
            launch_server(
                host=host,
                port=port,
                llm_args=llm_args,
                tool_parser=tool_parser,
                middleware=middleware,
                chat_template=chat_template,
                metadata_server_cfg=metadata_server_cfg,
                server_role=server_role,
                disagg_cluster_config=disagg_cluster_config,
                multimodal_server_config=multimodal_server_config,
                served_model_name=served_model_name,
                allow_request_chat_template=allow_request_chat_template,
                num_input_processor_workers=num_input_processor_workers,
                num_media_load_workers=num_media_load_workers,
                internal_disagg_auth_key=internal_disagg_auth_key,
                report_addr=report_addr,
                enable_prompt_embeds=enable_prompt_embeds,
                enable_runtime_control_endpoints=enable_sleep_mode,
                enable_checkpoint_mode=enable_checkpoint_mode,
                runtime_control_api_key=runtime_control_api_key,
                offload_frontend_dir=offload_frontend_dir,
                offload_bind_interface=offload_bind_interface,
                offload_disagg_launch=offload_disagg_launch,
                offload_allow_loopback=offload_allow_loopback,
                offload_static_gen_host=offload_static_gen_host)

    def _serve_visual_gen():
        from tensorrt_llm.visual_gen.args import VisualGenArgs

        parsed_visual_gen_args = (VisualGenArgs.from_yaml(visual_gen_args)
                                  if visual_gen_args is not None else None)

        launch_visual_gen_server(host=host,
                                 port=port,
                                 model=model,
                                 visual_gen_args=parsed_visual_gen_args,
                                 middleware=middleware,
                                 media_load_workers=num_media_load_workers)

    # Only the OpenAI HTTP path publishes the bound address. Fail loudly rather
    # than leaving a launcher waiting forever on a file nobody writes.
    if report_addr and (grpc or is_visual_gen):
        raise click.BadParameter(
            "--report_addr is only supported for the OpenAI HTTP server, not "
            f"the {'gRPC' if grpc else 'VisualGen'} server.")
    if is_visual_gen:
        if grpc:
            raise click.UsageError(
                "--grpc is not supported by the VisualGen server")
        if engine_endpoint is not None:
            raise click.UsageError(
                "TLLM_ENGINE_ENDPOINT is not supported by the VisualGen server")
        if metadata_server_config_file is not None:
            raise click.UsageError(
                "--metadata_server_config_file is not supported by the "
                "VisualGen server")
        _serve_visual_gen()
    else:
        _serve_llm()


@click.command("mm_embedding_serve")
@click.argument("model", type=str)
@stability_option("--host",
                  type=str,
                  default="localhost",
                  help="Hostname of the server.",
                  status="beta")
@stability_option("--port",
                  type=int,
                  default=8000,
                  help="Port of the server.",
                  status="beta")
@stability_option('--log_level',
                  type=click.Choice(severity_map.keys()),
                  default='info',
                  help="The logging level.",
                  status="beta")
@stability_option(
    "--max_batch_size",
    type=int,
    default=_LLM_ARGS_FIELDS["max_batch_size"].default,
    help="Maximum number of requests that the engine can schedule.",
    status="beta")
@stability_option(
    "--max_num_tokens",
    type=int,
    default=16384,  # set higher default max_num_tokens for multimodal encoder
    help=
    "Maximum number of batched input tokens after padding is removed in each batch.",
    status="beta")
@stability_option(
    "--gpus_per_node",
    type=int,
    default=None,
    help="Number of GPUs per node. Default to None, and it will be "
    "detected automatically.",
    status="beta")
@stability_option("--trust_remote_code",
                  is_flag=True,
                  default=False,
                  help="Flag for HF transformers.",
                  status="beta")
@stability_option(
    "--config",
    "--extra_encoder_options",
    "extra_encoder_options",
    type=str,
    default=None,
    help="Path to a YAML configuration file. Explicit CLI flags take precedence "
    "over values in this file. Prefer --config over --extra_encoder_options.",
    status="prototype")
@stability_option("--hf_revision",
                  "--revision",
                  "revision",
                  type=str,
                  default=None,
                  help="The revision to use for the HuggingFace model "
                  "(branch name, tag name, or commit id).",
                  status="beta")
@stability_option("--free_gpu_memory_fraction",
                  type=float,
                  default=0.9,
                  help="Free GPU memory fraction reserved for KV Cache, "
                  "after allocating model weights and buffers.",
                  status="beta")
@stability_option("--tensor_parallel_size",
                  "--tp_size",
                  type=int,
                  default=1,
                  help="Tensor parallelism size.",
                  status="beta")
@stability_option("--metadata_server_config_file",
                  type=str,
                  default=None,
                  help="Path to metadata server config file",
                  status="prototype")
@stability_option(
    "--allow_request_chat_template",
    is_flag=True,
    default=False,
    help="Allow clients to supply per-request chat_template values. "
    "Only enable this for trusted clients.",
    status="prototype")
@stability_option(
    "--telemetry/--no-telemetry",
    default=True,
    help="Enable or disable anonymous usage telemetry collection.",
    status="beta")
def serve_encoder(
    model: str,
    host: str,
    port: int,
    log_level: str,
    max_batch_size: int,
    max_num_tokens: int,
    gpus_per_node: Optional[int],
    trust_remote_code: bool,
    extra_encoder_options: Optional[str],
    revision: Optional[str],
    free_gpu_memory_fraction: float,
    tensor_parallel_size: int,
    metadata_server_config_file: Optional[str],
    allow_request_chat_template: bool,
    telemetry: bool,
):
    """Running an OpenAI API compatible server

    MODEL: model name or Hugging Face checkpoint path
    """
    logger.set_level(log_level)

    if "--extra_encoder_options" in sys.argv:
        logger.warning(
            "--extra_encoder_options is deprecated, use --config instead.")

    explicit_cli_keys = collect_explicit_cli_keys(
        exclude=("extra_encoder_options", "config"))

    llm_args, _ = get_llm_args(
        model=model,
        max_batch_size=max_batch_size,
        max_num_tokens=max_num_tokens,
        gpus_per_node=gpus_per_node,
        trust_remote_code=trust_remote_code,
        revision=revision,
        free_gpu_memory_fraction=free_gpu_memory_fraction,
        tensor_parallel_size=tensor_parallel_size,
        telemetry=telemetry,
        explicit_cli_keys=explicit_cli_keys)

    encoder_args_extra_dict = {}
    if extra_encoder_options is not None:
        with open(extra_encoder_options, 'r') as f:
            encoder_args_extra_dict = yaml.safe_load(f)
        if encoder_args_extra_dict is None:
            encoder_args_extra_dict = {}
        elif not isinstance(encoder_args_extra_dict, dict):
            raise ConfigInputError("Configuration file root must be a mapping.")
    _command_telemetry.apply_raw_config_telemetry_opt_out(
        encoder_args_extra_dict,
        usage_context=_telemetry_config.UsageContext.CLI_SERVE,
        component="server",
        explicit_cli_telemetry="telemetry" in explicit_cli_keys,
    )
    extra_allow_request_chat_template = _pop_bool_config_option(
        encoder_args_extra_dict, "allow_request_chat_template")
    allow_request_chat_template = (allow_request_chat_template
                                   or extra_allow_request_chat_template)
    encoder_args = update_llm_args_with_extra_dict(
        llm_args, encoder_args_extra_dict, explicit_cli_keys=explicit_cli_keys)

    encoder_args = _apply_effective_telemetry_config(encoder_args,
                                                     telemetry=telemetry)

    metadata_server_cfg = parse_metadata_server_config_file(
        metadata_server_config_file)

    launch_mm_encoder_server(
        host=host,
        port=port,
        encoder_args=encoder_args,
        metadata_server_cfg=metadata_server_cfg,
        allow_request_chat_template=allow_request_chat_template)


def _prepare_encode_only_llm_args(
    *,
    model: str,
    max_batch_size: int,
    max_num_tokens: int,
    trust_remote_code: bool,
    revision: Optional[str],
    extra_llm_api_options: Optional[str],
    telemetry: bool,
    server_name: Literal["embeddings", "rerank"],
) -> dict:
    """Resolve shared LLM arguments for single-GPU encode-only servers."""
    explicit_cli_keys = collect_explicit_cli_keys(exclude=("config", ))
    llm_args, _ = get_llm_args(
        model=model,
        max_batch_size=max_batch_size,
        max_num_tokens=max_num_tokens,
        trust_remote_code=trust_remote_code,
        revision=revision,
        tensor_parallel_size=1,
        telemetry=telemetry,
        explicit_cli_keys=explicit_cli_keys,
    )

    extra_dict = {}
    if extra_llm_api_options is not None:
        with open(extra_llm_api_options, "r", encoding="utf-8") as config_file:
            extra_dict = yaml.safe_load(config_file)
        if extra_dict is None:
            extra_dict = {}
        elif not isinstance(extra_dict, dict):
            raise ConfigInputError("Configuration file root must be a mapping.")

    _command_telemetry.apply_raw_config_telemetry_opt_out(
        extra_dict,
        usage_context=_telemetry_config.UsageContext.CLI_SERVE,
        component="server",
        explicit_cli_telemetry="telemetry" in explicit_cli_keys,
    )
    llm_args = update_llm_args_with_extra_dict(
        llm_args, extra_dict, explicit_cli_keys=explicit_cli_keys)
    llm_args = _apply_effective_telemetry_config(llm_args, telemetry=telemetry)

    effective_tp = llm_args.get("tensor_parallel_size") or 1
    effective_pp = llm_args.get("pipeline_parallel_size") or 1
    effective_cp = llm_args.get("context_parallel_size") or 1
    if effective_tp > 1 or effective_pp > 1 or effective_cp > 1:
        raise click.BadParameter(
            f"The {server_name} server is single-GPU only; multi-GPU "
            "(TP/PP/CP) is not supported yet. Got "
            f"tensor_parallel_size={effective_tp}, "
            f"pipeline_parallel_size={effective_pp}, "
            f"context_parallel_size={effective_cp} from --config.",
            param_hint="config")

    _reject_encode_only_extra_model_inputs(llm_args.get("cuda_graph_config"),
                                           server_name)

    return llm_args


@click.command("embeddings")
@click.argument("model", type=str)
@stability_option("--host",
                  type=str,
                  default="localhost",
                  help="Hostname of the server.",
                  status="beta")
@stability_option("--port",
                  type=int,
                  default=8000,
                  help="Port of the server.",
                  status="beta")
@stability_option('--log_level',
                  type=click.Choice(severity_map.keys()),
                  default='info',
                  help="The logging level.",
                  status="beta")
@stability_option(
    "--max_batch_size",
    type=int,
    default=_LLM_ARGS_FIELDS["max_batch_size"].default,
    help="Maximum batch size coalesced into a single encode() call.",
    status="beta")
@stability_option(
    "--max_num_tokens",
    type=int,
    default=8192,
    help="Maximum number of batched input tokens in each encode() call.",
    status="beta")
@stability_option(
    "--max_queue_delay",
    type=click.FloatRange(min=0.0),
    default=0.005,
    help="Dynamic-batching hold window in seconds: how long an incoming request "
    "waits for others to join its batch before being dispatched (mirrors Triton's "
    "max_queue_delay_microseconds).",
    status="prototype")
@stability_option(
    "--max_queue_size",
    type=click.IntRange(min=1),
    default=2048,
    help="Maximum number of in-flight queued requests; further requests are "
    "rejected with HTTP 429 (mirrors Triton's max_queue_size).",
    status="prototype")
@stability_option("--trust_remote_code",
                  is_flag=True,
                  default=False,
                  help="Flag for HF transformers.",
                  status="beta")
@stability_option(
    "--config",
    "--extra_llm_api_options",
    "extra_llm_api_options",
    type=str,
    default=None,
    help="Path to a YAML configuration file. Explicit CLI flags take precedence "
    "over values in this file.",
    status="prototype")
@stability_option("--hf_revision",
                  "--revision",
                  "revision",
                  type=str,
                  default=None,
                  help="The revision to use for the HuggingFace model "
                  "(branch name, tag name, or commit id).",
                  status="beta")
@stability_option("--metadata_server_config_file",
                  type=str,
                  default=None,
                  help="Path to metadata server config file",
                  status="prototype")
@stability_option(
    "--telemetry/--no-telemetry",
    default=True,
    help="Enable or disable anonymous usage telemetry collection.",
    status="beta")
def serve_embedding(
    model: str,
    host: str,
    port: int,
    log_level: str,
    max_batch_size: int,
    max_num_tokens: int,
    max_queue_delay: float,
    max_queue_size: int,
    trust_remote_code: bool,
    extra_llm_api_options: Optional[str],
    revision: Optional[str],
    metadata_server_config_file: Optional[str],
    telemetry: bool,
):
    """Run an OpenAI-compatible /v1/embeddings server for encoder-only models.

    Coalesces concurrent requests with a dynamic batcher and serves them through
    the synchronous llm.encode() fast path (no KV cache / sampler / scheduler).
    Single-GPU only: the command does not expose tensor/pipeline parallelism.

    MODEL: model name | HF checkpoint path
    """
    logger.set_level(log_level)

    llm_args = _prepare_encode_only_llm_args(
        model=model,
        max_batch_size=max_batch_size,
        max_num_tokens=max_num_tokens,
        trust_remote_code=trust_remote_code,
        revision=revision,
        extra_llm_api_options=extra_llm_api_options,
        telemetry=telemetry,
        server_name="embeddings",
    )

    metadata_server_cfg = parse_metadata_server_config_file(
        metadata_server_config_file)

    launch_embedding_server(host=host,
                            port=port,
                            llm_args=llm_args,
                            max_queue_delay=max_queue_delay,
                            max_queue_size=max_queue_size,
                            metadata_server_cfg=metadata_server_cfg)


@click.command("rerank")
@click.argument("model", type=str)
@click.option("--host",
              type=str,
              default="localhost",
              help="Hostname of the server.")
@click.option("--port", type=int, default=8000, help="Port of the server.")
@click.option('--log_level',
              type=click.Choice(severity_map.keys()),
              default='info',
              help="The logging level.")
@click.option("--max_batch_size",
              type=int,
              default=_LLM_ARGS_FIELDS["max_batch_size"].default,
              help="Maximum batch size coalesced into a single encode() call.")
@click.option(
    "--max_num_tokens",
    type=int,
    default=8192,
    help="Maximum number of batched input tokens in each encode() call.")
@click.option(
    "--max_queue_delay",
    type=click.FloatRange(min=0.0),
    default=0.005,
    help="Dynamic-batching hold window in seconds: how long an incoming request "
    "waits for others to join its batch before being dispatched.")
@click.option(
    "--max_queue_size",
    type=click.IntRange(min=1),
    default=2048,
    help="Maximum number of in-flight queued requests; further requests are "
    "rejected with HTTP 429.")
@click.option("--trust_remote_code",
              is_flag=True,
              default=False,
              help="Flag for HF transformers.")
@click.option(
    "--config",
    "--extra_llm_api_options",
    "extra_llm_api_options",
    type=str,
    default=None,
    help="Path to a YAML configuration file. Explicit CLI flags take precedence "
    "over values in this file.")
@click.option("--hf_revision",
              "--revision",
              "revision",
              type=str,
              default=None,
              help="The revision to use for the HuggingFace model "
              "(branch name, tag name, or commit id).")
@click.option("--metadata_server_config_file",
              type=str,
              default=None,
              help="Path to metadata server config file")
@click.option("--telemetry/--no-telemetry",
              default=True,
              help="Enable or disable anonymous usage telemetry collection.")
def serve_rerank(
    model: str,
    host: str,
    port: int,
    log_level: str,
    max_batch_size: int,
    max_num_tokens: int,
    max_queue_delay: float,
    max_queue_size: int,
    trust_remote_code: bool,
    extra_llm_api_options: Optional[str],
    revision: Optional[str],
    metadata_server_config_file: Optional[str],
    telemetry: bool,
) -> None:
    """Run a /rerank, /v1/rerank, and /v2/rerank server.

    MODEL: model name | HF checkpoint path
    """
    logger.set_level(log_level)
    llm_args = _prepare_encode_only_llm_args(
        model=model,
        max_batch_size=max_batch_size,
        max_num_tokens=max_num_tokens,
        trust_remote_code=trust_remote_code,
        revision=revision,
        extra_llm_api_options=extra_llm_api_options,
        telemetry=telemetry,
        server_name="rerank",
    )

    metadata_server_cfg = parse_metadata_server_config_file(
        metadata_server_config_file)
    launch_rerank_server(host, port, llm_args, max_queue_delay, max_queue_size,
                         metadata_server_cfg)


@click.command("disaggregated")
@stability_option(
    "-c",
    "--config",
    "--config_file",
    "config_file",
    type=str,
    default=None,
    help="Path to the disaggregated serving configuration YAML file.",
    status="beta")
@stability_option("-m",
                  "--metadata_server_config_file",
                  type=str,
                  default=None,
                  help="Path to metadata server config file",
                  status="prototype")
@stability_option("-t",
                  "--server_start_timeout",
                  type=int,
                  default=180,
                  help="Server start timeout",
                  status="beta")
@stability_option("-r",
                  "--request_timeout",
                  type=int,
                  default=180,
                  help="Request timeout in seconds. A streamed response "
                  "from a worker may run longer: it times out only after "
                  "this many seconds without data.",
                  status="beta")
@stability_option("-l",
                  '--log_level',
                  type=click.Choice(severity_map.keys()),
                  default='info',
                  help="The logging level.",
                  status="beta")
@stability_option("-s",
                  "--schedule_style",
                  type=click.Choice(["context_first", "generation_first"],
                                    case_sensitive=False),
                  default=None,
                  help="The schedule style for the disaggregated server.",
                  status="beta")
@stability_option(
    "--metrics-log-interval",
    type=int,
    default=0,
    help="[Deprecated] The interval of logging metrics in seconds. "
    "This option is not connected to any functionality and will be removed in a future release.",
    status="deprecated")
@stability_option(
    "--telemetry/--no-telemetry",
    default=True,
    help="Enable or disable anonymous usage telemetry collection.",
    status="beta")
@stability_option(
    "--report_addr",
    type=str,
    default=None,
    help="Write the host:port this server actually bound to this file, "
    "atomically, once the socket is bound. Lets the config set port 0 and "
    "have the launcher read the kernel-assigned port back instead of "
    "reserving one up front.",
    status="prototype")
def disaggregated(
    config_file: Optional[str],
    metadata_server_config_file: Optional[str],
    server_start_timeout: int,
    request_timeout: int,
    log_level: str,
    metrics_log_interval: int,
    schedule_style: str,
    telemetry: bool,
    report_addr: Optional[str],
):
    """Running server in disaggregated mode"""

    set_usage_context(_telemetry_config.UsageContext.DISAGGREGATED.value)
    logger.set_level(log_level)
    set_prometheus_multiproc_dir()

    if metrics_log_interval != 0:
        logger.warning(
            "--metrics-log-interval is deprecated and not connected to any "
            "functionality. This option will be removed in a future release.")

    if "--config_file" in sys.argv:
        logger.warning("--config_file is deprecated, use --config instead.")

    _command_telemetry.apply_disaggregated_telemetry_config(
        config_file,
        telemetry=telemetry,
    )
    from tensorrt_llm.serve._offload_frontend import (
        maybe_rewrite_offloaded_gen_urls, run_with_offload_watch,
        start_offload_gen_managers)
    disagg_cfg = parse_disagg_config_file(config_file)
    if getattr(disagg_cfg, "offload_generation_frontend", False):
        if metadata_server_config_file:
            raise click.BadParameter(
                "offload_generation_frontend does not support "
                "--metadata_server_config_file",
                param_hint="--metadata_server_config_file")
        from tensorrt_llm.executor.zmq_wire.transport import get_zmq_wire_mode
        wire_mode = get_zmq_wire_mode()
        if wire_mode != "off":
            raise click.UsageError(
                "offload_generation_frontend is unsupported with "
                f"TLLM_ENGINE_PROTO_MODE={wire_mode!r}; "
                "set TLLM_ENGINE_PROTO_MODE=off.")
    maybe_rewrite_offloaded_gen_urls(disagg_cfg)
    if schedule_style:
        disagg_cfg.schedule_style = schedule_style

    # Preserve a non-empty cluster-wide deployment ID only when offload is
    # enabled so multi-node manifests match; default-off launches always stamp
    # a fresh UUID (matching upstream behavior even if an empty env var exists).
    inherited_deployment_id = envs.TRTLLM_DISAGG_DEPLOYMENT_ID or None
    shared_offload_deployment_id = (inherited_deployment_id if getattr(
        disagg_cfg, "offload_generation_frontend", False) else None)
    if shared_offload_deployment_id is not None:
        os.environ[DisaggLauncherEnvs.TLLM_DISAGG_DEPLOYMENT_ID] = (
            shared_offload_deployment_id)
    else:
        os.environ[
            DisaggLauncherEnvs.TLLM_DISAGG_DEPLOYMENT_ID] = uuid.uuid4().hex

    logger.info(f"Reserving disaggregated server address "
                f"{disagg_cfg.hostname}:{disagg_cfg.port} (pid={os.getpid()})")
    metadata_server_cfg = parse_metadata_server_config_file(
        metadata_server_config_file)

    # Topology from explicit config (num_workers + disagg_coordinator_url):
    # (a) url set -> delegate to that external coordinator; (b) url absent,
    # num_workers>1 -> implicit in-process coordinator + delegating fleet;
    # (c) url absent, num_workers==1 -> single self-contained server.
    num_workers = disagg_cfg.num_workers
    coordinator_url = disagg_cfg.disagg_coordinator_url
    os.environ.pop(DisaggLauncherEnvs.TLLM_DISAGG_ROLE, None)

    # Only topology (c) below binds the public socket in this process. The fleet
    # paths hand the port to N SO_REUSEPORT workers, which with port 0 would each
    # get a *different* kernel-assigned port instead of sharing one, so reject
    # the combination rather than publishing an address that serves 1/N requests.
    if (disagg_cfg.port == 0 or report_addr) and (coordinator_url
                                                  or num_workers > 1):
        raise click.BadParameter(
            "port 0 and --report_addr are only supported for a single "
            f"self-contained disaggregated server, but num_workers={num_workers} "
            f"and disagg_coordinator_url={coordinator_url!r} select a fleet.")

    if coordinator_url:
        # (a) External coordinator: fork a fleet of delegating servers (or a
        # single one) pointed at it; never start a coordinator in this process.
        _serve_disagg_fleet(disagg_cfg, config_file,
                            metadata_server_config_file, request_timeout,
                            server_start_timeout, num_workers, coordinator_url)
        return

    if num_workers > 1:
        # (b) Implicit coordinator in this process (on port-1) + a delegating
        # uvicorn fleet (workers=N) on the public port. See below.
        os.environ[DisaggLauncherEnvs.TLLM_DISAGG_ROLE] = "coordinator"
        _serve_coordinator_and_fleet(
            disagg_cfg,
            config_file,
            metadata_server_config_file,
            metadata_server_cfg,
            request_timeout,
            server_start_timeout,
            num_workers,
            offload_deployment_id=shared_offload_deployment_id)
        return

    # (c) num_workers==1, no external coordinator: a single disagg server with an
    # in-process (local) coordinator. Pre-bind the socket (validates port), serve.
    os.environ[DisaggLauncherEnvs.TLLM_DISAGG_ROLE] = "server_coordinator"
    address_family = _listener_address_family("disaggregated server",
                                              disagg_cfg.hostname,
                                              disagg_cfg.port,
                                              policy="ipv4")
    with _bind_listener("disaggregated server",
                        disagg_cfg.hostname,
                        disagg_cfg.port,
                        family=address_family) as s:
        if disagg_cfg.port == 0:
            disagg_cfg.port = s.getsockname()[1]

        _publish_bound_address(report_addr, disagg_cfg.hostname,
                               disagg_cfg.port)

        server = OpenAIDisaggServer(
            config=disagg_cfg,
            req_timeout_secs=request_timeout,
            server_start_timeout_secs=server_start_timeout,
            metadata_server_cfg=metadata_server_cfg,
            metrics_interval_secs=metrics_log_interval)

        # Disable GC by default
        #   When concurrency is high, the number of Python objects increases, so
        #   GC runs frequently and takes a long time to process. In this case,
        #   requests are not immediately forwarded to CTX workers and GEN workers,
        #   causing them to run with small batch sizes. Disabling GC can mitigate
        #   this problem.
        #   By testing this feature, we didn't observe significant RSS or VMS
        #   increment, and observed that `count0` (obtained by `gc.get_count()`)
        #   increases by fewer than 1,000 after every 200,000 requests, while the
        #   maximum value of `count0` exceeded 3,000,000 during the test.
        if envs.TRTLLM_DISAGG_SERVER_DISABLE_GC:
            gc.disable()

        set_lifecycle_phase("serving")
        offload_mgrs = start_offload_gen_managers(
            disagg_cfg,
            config_file,
            shared_offload_deployment_id,
            server_start_timeout=server_start_timeout)
        try:
            coro = server(disagg_cfg.hostname, disagg_cfg.port, sockets=[s])
            uvloop.run(
                run_with_offload_watch(coro, offload_mgrs
                                       ) if offload_mgrs else coro)
        finally:
            for mgr in offload_mgrs:
                mgr.stop()


def _launch_disagg_fleet(disagg_cfg, config_file, metadata_server_config_file,
                         request_timeout, server_start_timeout, num_workers,
                         coordinator_url):
    """Launch delegating disaggregated-server workers.

    Each worker has its own ``Popen`` running ``_run_fleet_worker`` on the shared
    public port and pointing at ``coordinator_url``. Separate processes allow an
    explicit per-worker ``TLLM_DISAGG_WORKER_PROCESS_ID`` and independent
    ``SO_REUSEPORT`` sockets. MPI/PMIX/SLURM environment variables are stripped.

    Returns the list of ``Popen`` handles.
    """
    from tensorrt_llm.llmapi.disagg_utils import disagg_process_id_space
    public_host, public_port = disagg_cfg.hostname, disagg_cfg.port
    base_env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("SLURM_", "PMIX_", "PMI_", "OMPI_", "UCX_",
                             "I_MPI_", "HYDRA_", "MPI_"))
    }
    # Fleet frontends delegate to the coordinator; do not inherit its role.
    base_env.pop(DisaggLauncherEnvs.TLLM_DISAGG_ROLE, None)
    # num_workers is explicit config now; ensure no stale WEB_CONCURRENCY leaks in
    # and re-forks each plain-HTTP worker into a nested fleet.
    base_env.pop("WEB_CONCURRENCY", None)
    base_env[DisaggWorkerEnvs.TLLM_DISAGG_COORDINATOR_URL] = coordinator_url
    base_env[DisaggWorkerEnvs.TLLM_DISAGG_CONFIG_FILE] = os.path.abspath(
        config_file)
    if metadata_server_config_file:
        base_env[DisaggWorkerEnvs.TLLM_DISAGG_METADATA_CONFIG_FILE] = \
            os.path.abspath(metadata_server_config_file)
    else:
        base_env.pop(DisaggWorkerEnvs.TLLM_DISAGG_METADATA_CONFIG_FILE, None)
    base_env[DisaggWorkerEnvs.TLLM_DISAGG_REQUEST_TIMEOUT] = str(
        request_timeout)
    base_env[DisaggWorkerEnvs.TLLM_DISAGG_SERVER_START_TIMEOUT] = str(
        server_start_timeout)
    base_env[DisaggWorkerEnvs.TLLM_DISAGG_SCHEDULE_STYLE] = \
        disagg_cfg.schedule_style
    # Propagate the parent's log level so fleet workers' INFO logs (e.g. the
    # per-request [ttft_split] / [coord_api] breakdowns) are not dropped.
    base_env[DisaggWorkerEnvs.TLLM_DISAGG_LOG_LEVEL] = logger.level

    cmd = [
        sys.executable, "-c",
        "from tensorrt_llm.commands.serve import _run_fleet_worker; "
        "_run_fleet_worker()"
    ]
    logger.info(
        f"Launching disagg fleet: {num_workers} SO_REUSEPORT workers on "
        f"{public_host}:{public_port}, coordinator={coordinator_url}")

    procid_space = disagg_process_id_space()
    if not 1 <= num_workers <= procid_space:
        raise ValueError(
            f"num_workers must be between 1 and {procid_space}, got {num_workers}"
        )
    fleet = []
    for i in range(num_workers):
        worker_env = dict(base_env)
        # Explicit per-worker process index (no shared counter file).
        worker_env[DisaggWorkerEnvs.TLLM_DISAGG_WORKER_PROCESS_ID] = str(i)
        p = subprocess.Popen(cmd,
                             env=worker_env,
                             stdout=sys.stdout,
                             stderr=sys.stderr)
        logger.info(f"Disagg fleet worker {i} launched (pid={p.pid})")
        fleet.append(p)

    def _cleanup():
        for p in fleet:
            if p.poll() is None:
                p.terminate()
        deadline = time.monotonic() + 10
        for p in fleet:
            try:
                p.wait(timeout=max(0, deadline - time.monotonic()))
            except Exception:
                p.kill()
                p.wait()

    atexit.register(_cleanup)
    signal.signal(signal.SIGTERM, _command_telemetry.raise_signal_exit)
    signal.signal(signal.SIGINT, _command_telemetry.raise_signal_exit)
    return fleet


def _serve_disagg_fleet(disagg_cfg, config_file, metadata_server_config_file,
                        request_timeout, server_start_timeout, num_workers,
                        coordinator_url):
    """External coordinator: fork the delegating fleet and block on it.

    No coordinator is started in this process -- the fleet delegates to the
    already-running coordinator at ``coordinator_url``.
    """
    fleet = _launch_disagg_fleet(disagg_cfg, config_file,
                                 metadata_server_config_file, request_timeout,
                                 server_start_timeout, num_workers,
                                 coordinator_url)
    set_lifecycle_phase("serving")
    # Block until any worker exits; a nonzero exit from any worker is a failure.
    try:
        while True:
            for i, p in enumerate(fleet):
                rc = p.poll()
                if rc is not None:
                    if rc != 0:
                        _report_observed_child_failure(rc, "disagg_worker",
                                                       "serving")
                        raise RuntimeError(
                            f"Disagg fleet worker {i} (pid={p.pid}) exited with "
                            f"code {rc}")
                    # A clean exit of one worker ends the fleet.
                    return
            time.sleep(1)
    finally:
        for process in fleet:
            if process.poll() is None:
                process.terminate()


_COORDINATOR_UDS_NAME = "coordinator.sock"
# Linux's sun_path holds 108 bytes, including the terminating NUL.
_MAX_UDS_PATH_BYTES = 107


def _make_coordinator_uds_dir(public_port: int) -> tempfile.TemporaryDirectory:
    """Create a new directory for the coordinator's Unix socket.

    The directory is created with mode 0o700, so only this user can reach the
    socket inside it. It is made in the temporary directory, or in /tmp when
    the socket path there would not fit in a Unix socket address.
    """
    prefix = f"trtllm_disagg_coord_{public_port}_"
    uds_dir = tempfile.TemporaryDirectory(prefix=prefix)
    uds_path = os.path.join(uds_dir.name, _COORDINATOR_UDS_NAME)
    if len(os.fsencode(uds_path)) <= _MAX_UDS_PATH_BYTES:
        return uds_dir
    uds_dir.cleanup()
    logger.warning(f"Coordinator socket path {uds_path} is longer than "
                   f"{_MAX_UDS_PATH_BYTES} bytes; creating its directory in "
                   f"/tmp instead.")
    return tempfile.TemporaryDirectory(prefix=prefix, dir="/tmp")  # nosec B108


def _serve_coordinator_and_fleet(disagg_cfg,
                                 config_file,
                                 metadata_server_config_file,
                                 metadata_server_cfg,
                                 request_timeout,
                                 server_start_timeout,
                                 num_workers,
                                 offload_deployment_id=None):
    """workers>1, no external URL: coordinator server here + a delegating fleet.

    This process runs the coordinator server (owns the ctx/gen routers, cluster
    state, and centralized ZMQ ingest) on ``port-1``; a uvicorn fleet on the
    public port delegates to it.
    """
    from tensorrt_llm.serve.coordinator_server import CoordinatorServer
    from tensorrt_llm.serve.disagg_coordinator import DisaggCoordinatorService

    public_host, public_port = disagg_cfg.hostname, disagg_cfg.port
    coord_port = envs.TRTLLM_DISAGG_COORDINATOR_PORT
    if coord_port is None:
        coord_port = public_port - 1
    if getattr(disagg_cfg, "offload_generation_frontend", False):
        num_gens = sum(1 for sc in disagg_cfg.server_configs
                       if sc.type != "ctx")
        base_offload = disagg_cfg.offload_generation_frontend_port
        offload_ports = range(base_offload, base_offload + num_gens)
        if coord_port in offload_ports:
            raise ValueError(
                f"offload_generation_frontend_port range {list(offload_ports)} "
                f"collides with effective coordinator port {coord_port}")
    # The fleet is co-located with the implicit coordinator, so route its hot
    # /select,/finish over a Unix domain socket (avoids the TCP loopback stack
    # that dominated per-request latency). Opt-out via the UDS env = "0".
    use_uds = envs.TRTLLM_DISAGG_COORDINATOR_UDS
    # Set before the try so that its finally also cleans up after a failed
    # startup.
    from tensorrt_llm.serve import _offload_frontend as _offload_fe
    coord_socket = None
    fleet = []
    offload_mgrs: list[_offload_fe.OffloadGenFrontendManager] = []
    # The socket lives in a new directory that only this user can enter; the
    # permissions uvicorn sets on the socket file itself do not widen that.
    coord_uds_dir = _make_coordinator_uds_dir(public_port) if use_uds else None
    try:
        coord_uds = (os.path.join(coord_uds_dir.name, _COORDINATOR_UDS_NAME)
                     if coord_uds_dir is not None else None)
        # Fleet points at the UDS when enabled; the TCP port stays up for health.
        coord_url = f"unix:{coord_uds}" if coord_uds else \
            f"http://{public_host}:{coord_port}"

        # Bind the coordinator's TCP socket here rather than letting uvicorn bind the
        # hostname, so this listener starts the same way as the standalone server and
        # the fleet workers. uvicorn would resolve the name itself, and a hostname
        # whose AAAA record is link-local resolves to fe80:: with scope id 0 -- which
        # the kernel always rejects with "invalid argument", because the scope id can
        # only be derived from an interface name. Binding AF_INET here also surfaces a
        # port conflict with the same diagnostics as the other two listeners.
        coord_socket = _bind_listener("coordinator",
                                      public_host,
                                      coord_port,
                                      family=_listener_address_family(
                                          "coordinator",
                                          public_host,
                                          coord_port,
                                          policy="ipv4"))
        offload_mgrs = _offload_fe.start_offload_gen_managers(
            disagg_cfg,
            config_file,
            offload_deployment_id,
            server_start_timeout=server_start_timeout)

        # 1. Launch the delegating fleet pointed at the implicit coordinator we start
        #    below (port-1 for TCP; UDS for the hot path). Workers hold
        #    CoordinatorClients (no core), so they can't race the ZMQ ingest bind.
        fleet = _launch_disagg_fleet(disagg_cfg, config_file,
                                     metadata_server_config_file,
                                     request_timeout, server_start_timeout,
                                     num_workers, coord_url)

        # 2. Build + serve the coordinator in this process. It OWNS routing state and
        #    builds the owner routers itself (single shared namespace-aware core + ONE
        #    ZMQ ingest server, started once here).
        def _client_factory(router, role, max_retries=1):
            from tensorrt_llm.serve.openai_client import OpenAIHttpClient
            return OpenAIHttpClient(
                router,
                role,
                request_timeout,
                max_retries,
                internal_disagg_auth_key=disagg_cfg.internal_request_auth_key,
                frontend_affinity=disagg_cfg.ctx_frontend_affinity)

        coordinator = DisaggCoordinatorService(
            disagg_cfg,
            _client_factory,
            metadata_config=metadata_server_cfg,
            server_start_timeout_secs=server_start_timeout,
            request_timeout_secs=request_timeout,
            allow_local_generation=bool(coord_uds)
            and envs.TRTLLM_DISAGG_LOCAL_GENERATION)
        logger.info(f"Coordinator serving on {public_host}:{coord_port} "
                    f"(uds={coord_uds}) (fleet on public port {public_port})")
        set_lifecycle_phase("serving")

        fleet_drain_timeout = 5.0 if offload_mgrs else 10.0

        def _drain_fleet() -> None:
            _drain_disagg_fleet(fleet, fleet_drain_timeout)

        async def _serve_and_monitor():
            server_task = asyncio.create_task(
                CoordinatorServer(
                    coordinator,
                    request_auth_key=disagg_cfg.internal_request_auth_key)(
                        public_host,
                        coord_port,
                        uds=coord_uds,
                        keep_alive_timeout=disagg_cfg.server_keep_alive_timeout,
                        sockets=[coord_socket]))

            async def _monitor_fleet():
                while True:
                    _offload_fe.check_offload_managers(offload_mgrs)
                    for i, process in enumerate(fleet):
                        return_code = process.poll()
                        if return_code is not None:
                            if return_code != 0:
                                _report_observed_child_failure(
                                    return_code, "disagg_worker", "serving")
                                raise RuntimeError(
                                    f"Disagg fleet worker {i} (pid={process.pid}) "
                                    f"exited with code {return_code}")
                            return
                    await asyncio.sleep(1)

            monitor_task = asyncio.create_task(_monitor_fleet())
            done, pending = await asyncio.wait(
                (server_task, monitor_task),
                return_when=asyncio.FIRST_COMPLETED)
            # If the fleet monitor finished while the coordinator is still
            # serving, drain public fleet workers BEFORE stopping the
            # coordinator so in-flight /finish calls can still complete.
            if server_task in pending and fleet:
                await asyncio.to_thread(_drain_fleet)
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            for task in done:
                task.result()

        asyncio.run(_serve_and_monitor())
    finally:
        # Stop public fleet admission first so in-flight requests drain while
        # offloaded GEN frontends and PostprocWorkers remain available.
        _drain_disagg_fleet(fleet, 5.0 if offload_mgrs else 10.0)
        for mgr in offload_mgrs:
            mgr.stop()
        if coord_socket is not None:
            coord_socket.close()
        if coord_uds_dir is not None:
            coord_uds_dir.cleanup()


def _drain_disagg_fleet(fleet: list, timeout_s: float) -> None:
    """Terminate fleet workers and wait up to ``timeout_s`` before SIGKILL."""
    if not fleet:
        return
    for process in fleet:
        if process.poll() is None:
            process.terminate()
    deadline = time.monotonic() + timeout_s
    survivors = []
    for process in fleet:
        if process.poll() is None:
            try:
                process.wait(timeout=max(0.0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                survivors.append(process)
    for process in survivors:
        if process.poll() is None:
            process.kill()
    for process in survivors:
        process.wait()


def _init_fleet_worker_process():
    """Per-process setup shared by every fleet worker (one OS process each).

    Restores logging/GC state for the fresh ``python -c`` interpreter and tags
    every log line with this worker's PID so the shared-stdout fleet output stays
    attributable.
    """
    # A worker is a plain HTTP process, never an MPI rank; drop WEB_CONCURRENCY so
    # it is never itself re-forked into multiple uvicorn workers.
    os.environ.pop("WEB_CONCURRENCY", None)
    if envs.TRTLLM_DISAGG_SERVER_DISABLE_GC:
        gc.disable()

    # This is a fresh Python process, so the TRT-LLM logger defaults to WARNING
    # and would drop the workers' INFO logs (per-request [ttft_split] /
    # [coord_api]). Restore the parent's level.
    _worker_log_level = envs.TRTLLM_DISAGG_LOG_LEVEL
    if _worker_log_level:
        logger.set_level(_worker_log_level)

    # All N fleet workers share one stdout; tag every trtllm log line from this
    # worker with its PID so interleaved fleet output is attributable.
    import logging as _logging
    for _h in _logging.getLogger("TRT-LLM").handlers:
        _h.setFormatter(
            _logging.Formatter(
                fmt=
                f"[%(asctime)s] [fleet-worker pid={os.getpid()}] %(message)s",
                datefmt="%m/%d/%Y-%H:%M:%S"))


def _build_disagg_server_from_env() -> "OpenAIDisaggServer":
    """Build one delegating disagg server from the env the launcher exported.

    Fully stateless -- reads config + coordinator URL via ``tensorrt_llm.serve.envs``
    (exported by the launcher via ``DisaggWorkerEnvs``);
    the server holds a remote ``CoordinatorClient`` so routing/readiness are
    delegated to the coordinator. The worker's process index (for the snowflake
    disagg-id) is read from ``TLLM_DISAGG_WORKER_PROCESS_ID``, which the launcher
    set explicitly per worker (see ``worker_local_process_id``).
    """
    config_file = envs.TRTLLM_DISAGG_CONFIG_FILE
    coordinator_url = envs.TRTLLM_DISAGG_COORDINATOR_URL
    metadata_config_file = envs.TRTLLM_DISAGG_METADATA_CONFIG_FILE
    request_timeout = envs.TRTLLM_DISAGG_REQUEST_TIMEOUT
    server_start_timeout = envs.TRTLLM_DISAGG_SERVER_START_TIMEOUT

    from tensorrt_llm.serve._offload_frontend import \
        maybe_rewrite_offloaded_gen_urls
    disagg_cfg = parse_disagg_config_file(config_file)
    if getattr(disagg_cfg, "offload_generation_frontend", False):
        if metadata_config_file:
            raise ValueError("offload_generation_frontend does not support "
                             "metadata_server_config_file")
        from tensorrt_llm.executor.zmq_wire.transport import get_zmq_wire_mode
        wire_mode = get_zmq_wire_mode()
        if wire_mode != "off":
            raise ValueError("offload_generation_frontend is unsupported with "
                             f"TLLM_ENGINE_PROTO_MODE={wire_mode!r}; "
                             "set TLLM_ENGINE_PROTO_MODE=off.")
    maybe_rewrite_offloaded_gen_urls(disagg_cfg)
    schedule_style = envs.TRTLLM_DISAGG_SCHEDULE_STYLE
    if schedule_style:
        disagg_cfg.schedule_style = schedule_style
    metadata_server_cfg = parse_metadata_server_config_file(
        metadata_config_file)

    server = OpenAIDisaggServer(config=disagg_cfg,
                                req_timeout_secs=request_timeout,
                                server_start_timeout_secs=server_start_timeout,
                                metadata_server_cfg=metadata_server_cfg,
                                coordinator_url=coordinator_url)
    if (envs.TRTLLM_DISAGG_LOCAL_GENERATION
            and not disagg_cfg.disagg_coordinator_url
            and coordinator_url.startswith("unix:")):
        from tensorrt_llm.serve.disagg_coordinator import CoordinatorClient
        if isinstance(server._coordinator, CoordinatorClient):
            server._coordinator.enable_local_generation()
    logger.info(f"Disagg server built, coordinator={coordinator_url}")
    return server


def _run_fleet_worker():
    """Run one fleet worker process.

    Each ``Popen`` receives an explicit ``TLLM_DISAGG_WORKER_PROCESS_ID`` and
    binds its own ``SO_REUSEPORT`` socket on the shared public port.
    """
    apply_usage_session_config(
        default_usage_context=_telemetry_config.UsageContext.DISAGGREGATED.
        value,
        component="server",
        lifecycle_phase="config_validation",
    )
    return _command_telemetry.run_with_terminal_reporting(
        _run_fleet_worker_impl,
        default_usage_context=_telemetry_config.UsageContext.DISAGGREGATED.
        value,
        infer_signal_from_exit_code=True,
    )


def _run_fleet_worker_impl():
    """Build and run one fleet worker inside its telemetry boundary."""
    _init_fleet_worker_process()
    server = _build_disagg_server_from_env()
    host, port = server._config.hostname, server._config.port

    s = socket.socket(
        _listener_address_family("fleet worker", host, port, policy="ipv4"),
        socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    # SO_REUSEPORT: every worker binds the same (host, port); the kernel spreads
    # connections across the workers' accept queues by 4-tuple hash.
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
    try:
        s.bind((host, port))
    except OSError as e:
        raise RuntimeError(
            f"Fleet worker failed to SO_REUSEPORT-bind {host}:{port}: {e}")
    pidx = envs.TRTLLM_DISAGG_WORKER_PROCESS_ID
    logger.info(f"Fleet worker process_id={pidx} bound {host}:{port} "
                f"(SO_REUSEPORT)")
    set_lifecycle_phase("serving")
    asyncio.run(server(host, port, sockets=[s]))


def set_cuda_device():
    if (envs.OMPI_COMM_WORLD_RANK):
        env_global_rank = int(envs.OMPI_COMM_WORLD_RANK)
    elif (envs.SLURM_PROCID):
        env_global_rank = int(envs.SLURM_PROCID)
    else:
        raise RuntimeError("Could not determine rank from environment")
    device_id = env_global_rank % device_count()
    print(
        f"env_global_rank: {env_global_rank}, set device_id: {device_id} before importing mpi4py"
    )
    torch.cuda.set_device(device_id)


_ATTENTION_TP_MISMATCH = (
    "the same attention tensor parallelism (tensor_parallel_size, "
    "or 1 with enable_attention_dp) in context_servers and "
    "generation_servers")


def _drafter_reads_helix_sharded_context(
        decoding_type: Optional[str], attention_backend: Optional[str]) -> bool:
    """Whether a speculative_config's drafter reads a helix-sharded context.

    Only the standalone MLA DSpark drafter's CUTEDSL block decode does.
    """
    return decoding_type == "DSpark" and attention_backend == "CUTEDSL"


def _shared_draft_kv_blocker(server_configs: list[CtxGenServerConfig],
                             *,
                             check_attention_tp: bool = True) -> Optional[str]:
    """What keeps the context and generation servers from sharing draft KV, or None.

    A config may list only one side: a DWDP context MPI world launches its
    context servers from a config without generation servers, which run as a
    separate launch. Such a config is checked for its own side; the peer
    handshake rejects a pair whose sides disagree.
    """
    if not server_configs or not all(
            cfg.other_args.get("speculative_config") for cfg in server_configs):
        return ("speculative_config in both context_servers and "
                "generation_servers")
    # Ranks hold the same KV heads when their attention TP matches: attention
    # DP keeps every head on each rank.
    if check_attention_tp and len({
            1 if cfg.other_args.get("enable_attention_dp", False) else
            cfg.other_args.get("tensor_parallel_size", 1)
            for cfg in server_configs
    }) != 1:
        return _ATTENTION_TP_MISMATCH
    if any(
            cfg.other_args.get("context_parallel_size", 1) != 1
            for cfg in server_configs
    ) and not all(
            _drafter_reads_helix_sharded_context(
                cfg.other_args["speculative_config"].get("decoding_type"),
                cfg.other_args["speculative_config"].get("attention_backend"))
            for cfg in server_configs):
        return ("context_parallel_size 1, or DSpark with attention_backend "
                "CUTEDSL, in both sections")
    for cfg in server_configs:
        spec = cfg.other_args["speculative_config"]
        backend = spec.get("attention_backend")
        if not ((spec.get("decoding_type") == "DFlash" and backend == "TRTLLM")
                or (spec.get("decoding_type") == "DSpark"
                    and backend in (None, "AUTO", "TRTLLM", "CUTEDSL"))):
            return ("speculative_config to be DFlash with attention_backend "
                    "TRTLLM, or DSpark with attention_backend AUTO, TRTLLM "
                    "or CUTEDSL, in both sections")
        if (spec.get("draft_len_schedule") is not None
                or spec.get("max_concurrency") is not None):
            return "draft_len_schedule and max_concurrency to be unset in both sections"
        if cfg.other_args.get("attn_backend", "TRTLLM") != "TRTLLM":
            return "attn_backend TRTLLM in both sections"
        if cfg.other_args.get("pipeline_parallel_size", 1) != 1:
            return "pipeline_parallel_size 1 in both sections"
        if cfg.other_args.get("kv_cache_compression_config") is not None:
            return "kv_cache_compression_config to be unset in both sections"
        kv_cache = cfg.other_args.get("kv_cache_config") or {}
        if str(kv_cache.get("dtype", "auto")).lower().startswith("mixed_"):
            return "a uniform KV cache dtype in both sections"
        tokens_per_block = kv_cache.get("tokens_per_block", 32)
        if (spec.get("decoding_type") == "DSpark" and backend == "CUTEDSL"
                and (tokens_per_block <= 1 or 128 % tokens_per_block)):
            # The CuTe DSL MLA block decode pages by any divisor of 128 above 1.
            return ("kv_cache_config.tokens_per_block to divide 128 for "
                    "DSpark with attention_backend CUTEDSL in both sections")
    # Each worker's gate reads its drafter's backend, so sections naming
    # different backends could decide differently (unset is AUTO).
    if len({(cfg.other_args["speculative_config"].get("decoding_type"),
             cfg.other_args["speculative_config"].get("attention_backend")
             or "AUTO")
            for cfg in server_configs}) != 1:
        return ("the same speculative_config decoding_type and "
                "attention_backend in both sections")
    # Each worker's gate decides which page sizes its drafter reads (a manager
    # hosting draft layers also reads 128-token pages); equal pages, or pages
    # every gate admits, keep both workers' decisions the same.
    page_sizes = {(cfg.other_args.get("kv_cache_config")
                   or {}).get("tokens_per_block", 32)
                  for cfg in server_configs}
    all_cutedsl = all(
        _drafter_reads_helix_sharded_context(
            cfg.other_args["speculative_config"].get("decoding_type"),
            cfg.other_args["speculative_config"].get("attention_backend"))
        for cfg in server_configs)
    if len(page_sizes) > 1 and not all_cutedsl and not page_sizes <= {
            16, 32, 64
    }:
        return ("kv_cache_config.tokens_per_block to be equal in both "
                "sections, or 16, 32, or 64 in both")
    return None


def _shared_draft_kv_default(server_configs, blocker: Optional[str]) -> str:
    """Default TRTLLM_DISAGG_SHARED_DRAFT_KV value set by the launcher.

    The launcher sets it when the variable is unset or "auto". Only a config
    that lists both sides and passes the check turns sharing on.
    A one-sided config cannot see how the other side is launched, and a
    generation server started with the variable unset keeps a separate draft
    KV cache, so it gets "0"; sharing across separate launches needs the
    variable set to "1" on both.
    """
    sides = {cfg.type for cfg in server_configs}
    return "auto" if blocker is None and sides == {"ctx", "gen"} else "0"


@click.command("disaggregated_mpi_worker")
@stability_option(
    "-c",
    "--config",
    "--config_file",
    "config_file",
    type=str,
    default=None,
    help="Path to the disaggregated serving configuration YAML file.",
    status="beta")
@stability_option('--log_level',
                  type=click.Choice(severity_map.keys()),
                  default='info',
                  help="The logging level.",
                  status="beta")
@stability_option(
    "--telemetry/--no-telemetry",
    default=True,
    help="Enable or disable anonymous usage telemetry collection.",
    status="beta")
def disaggregated_mpi_worker(config_file: Optional[str], log_level: str,
                             telemetry: bool):
    """Launching disaggregated MPI worker"""

    _command_telemetry.apply_disaggregated_telemetry_config(
        config_file,
        telemetry=telemetry,
    )
    disagg_cfg = parse_disagg_config_file(config_file)
    # The servers launched here run a single frontend each, so they bind no
    # affinity ports for the disaggregated server to send conversations to.
    if disagg_cfg.ctx_frontend_affinity is not None:
        raise ValueError(
            "disaggregated_mpi_worker runs one serving frontend per server; "
            "remove num_serve_frontends and serve_frontend_affinity_port_stride "
            "from context_servers, or launch the context servers with trtllm-serve."
        )
    _refuse_dense_dwdp_on_generation_servers(disagg_cfg)

    from tensorrt_llm._utils import mpi_rank
    if envs.TLLM_DISAGG_RUN_REMOTE_MPI_SESSION_CLIENT != "1":
        set_cuda_device()
    # Importing mpi4py after setting CUDA device. This is needed to work around an issue with mpi4py and CUDA
    from mpi4py.futures import MPICommExecutor

    from tensorrt_llm._utils import global_mpi_rank, set_mpi_comm
    from tensorrt_llm.llmapi.disagg_utils import split_world_comm

    blocker = _shared_draft_kv_blocker(disagg_cfg.server_configs)
    if blocker is not None and envs.TRTLLM_DISAGG_SHARED_DRAFT_KV == "1":
        raise click.UsageError(
            f"TRTLLM_DISAGG_SHARED_DRAFT_KV=1 requires {blocker}.")
    shared_draft_kv = envs.TRTLLM_DISAGG_SHARED_DRAFT_KV
    # Left unset, each worker decides: a manager hosting draft layers shares
    # (its gate compares global KV heads and the peers reshard its views), and
    # other managers keep a separate draft KV cache. That holds when the sides
    # differ only in attention TP, and for a one-sided config, whose other side
    # is launched separately and decides the same way.
    sides = {cfg.type for cfg in disagg_cfg.server_configs}
    attention_tp_only = (blocker == _ATTENTION_TP_MISMATCH
                         and sides == {"ctx", "gen"}
                         and _shared_draft_kv_blocker(
                             disagg_cfg.server_configs,
                             check_attention_tp=False) is None)
    one_sided = blocker is None and sides != {"ctx", "gen"}
    if shared_draft_kv == "auto" or (shared_draft_kv is None
                                     and not attention_tp_only
                                     and not one_sided):
        resolved = _shared_draft_kv_default(disagg_cfg.server_configs, blocker)
        os.environ["TRTLLM_DISAGG_SHARED_DRAFT_KV"] = resolved
        if blocker is not None:
            reason = blocker
        elif resolved == "0":
            reason = ("the configuration lists only context or only generation "
                      "servers; sharing across separate launches needs the "
                      "variable set to 1 on both")
        else:
            reason = (
                "the context and generation configurations pass every check; "
                "each worker logs its own shared-draft-KV decision")
        logger.info(
            f"TRTLLM_DISAGG_SHARED_DRAFT_KV unset or 'auto' resolved to "
            f"'{resolved}': {reason}.")
    elif shared_draft_kv is None:
        why = ("the sections differ only in attention tensor parallelism"
               if attention_tp_only else
               "the configuration lists only context or only generation "
               "servers")
        logger.info(
            f"TRTLLM_DISAGG_SHARED_DRAFT_KV left unset: {why}, so a manager "
            "hosting draft layers shares draft KV and other managers keep a "
            "separate draft KV cache.")

    # Run a server with the underlying LLM invokes a RemoteMPISessionClient
    if envs.TLLM_DISAGG_RUN_REMOTE_MPI_SESSION_CLIENT == "1":
        instance_idx = envs.TLLM_DISAGG_INSTANCE_IDX
        server_cfg = disagg_cfg.server_configs[int(instance_idx)]

        llm_args = _build_llm_args_from_disagg_server_cfg(server_cfg.other_args)

        # Ignore the non-LLM args
        llm_args = {k: v for k, v in llm_args.items() if k != "router"}
        _launch_disaggregated_server(config_file, llm_args)
        return

    from mpi4py import MPI

    is_leader, instance_idx, sub_comm = split_world_comm(
        disagg_cfg.server_configs)
    colocated_instances = _has_colocated_disagg_instances(
        MPI.COMM_WORLD, sub_comm, instance_idx)

    logger.set_level(log_level)
    set_mpi_comm(sub_comm)
    logger.info(
        f"mpi_session is provided for LLM instance. Global MPI rank: {global_mpi_rank()}, sub-comm MPI rank: {mpi_rank()}"
    )

    # Leader ranks will start the trtllm-server using its own server config
    # and start a RemoteMPISessionServer to accept MPI tasks
    if is_leader:
        os.environ[DisaggLauncherEnvs.TLLM_DISAGG_INSTANCE_IDX] = str(
            instance_idx)
        os.environ[DisaggLauncherEnvs.TLLM_DISAGG_COLOCATED_INSTANCES] = (
            "1" if colocated_instances else "0")
        server_cfg = disagg_cfg.server_configs[instance_idx]

        # NOTE: the resulting llm_args is currently unused; _launch_disaggregated_leader
        # does not take it. Keeping the call symmetric with the client branch above
        # so any future use of llm_args here behaves the same way.
        _build_llm_args_from_disagg_server_cfg(server_cfg.other_args)

        _launch_disaggregated_leader(sub_comm, instance_idx, config_file,
                                     log_level)

    else:
        # Common workers
        with MPICommExecutor(sub_comm) as executor:
            if not is_leader and executor is not None:
                raise RuntimeError(
                    f"rank{global_mpi_rank()} should not have executor")


class DisaggLauncherEnvs(StrEnum):
    TLLM_DISAGG_INSTANCE_IDX = "TLLM_DISAGG_INSTANCE_IDX"
    TLLM_DISAGG_RUN_REMOTE_MPI_SESSION_CLIENT = "TLLM_DISAGG_RUN_REMOTE_MPI_SESSION_CLIENT"
    TLLM_DISAGG_DEPLOYMENT_ID = "TRTLLM_DISAGG_DEPLOYMENT_ID"
    TLLM_DISAGG_ROLE = "TRTLLM_DISAGG_ROLE"
    TLLM_DISAGG_COLOCATED_INSTANCES = "TLLM_DISAGG_COLOCATED_INSTANCES"


class DisaggWorkerEnvs(StrEnum):
    # Passed from the `disaggregated` coordinator to the fleet of worker processes
    # (one Popen per worker) via env, then read by _run_fleet_worker in each worker.
    TLLM_DISAGG_COORDINATOR_URL = "TRTLLM_DISAGG_COORDINATOR_URL"
    TLLM_DISAGG_CONFIG_FILE = "TRTLLM_DISAGG_CONFIG_FILE"
    TLLM_DISAGG_METADATA_CONFIG_FILE = "TRTLLM_DISAGG_METADATA_CONFIG_FILE"
    TLLM_DISAGG_REQUEST_TIMEOUT = "TRTLLM_DISAGG_REQUEST_TIMEOUT"
    TLLM_DISAGG_SERVER_START_TIMEOUT = "TRTLLM_DISAGG_SERVER_START_TIMEOUT"
    TLLM_DISAGG_SCHEDULE_STYLE = "TRTLLM_DISAGG_SCHEDULE_STYLE"
    # Parent's logger level; the forked uvicorn fleet is a fresh process that
    # otherwise defaults to WARNING and drops the workers' INFO logs.
    TLLM_DISAGG_LOG_LEVEL = "TRTLLM_DISAGG_LOG_LEVEL"
    # Coordinator transport (read in _serve_coordinator_and_fleet): PORT overrides
    # the coordinator TCP port (default public_port-1); UDS="1" (default) routes the
    # co-located fleet's hot /select,/finish over a Unix domain socket, "0" for TCP.
    TLLM_DISAGG_COORDINATOR_PORT = "TRTLLM_DISAGG_COORDINATOR_PORT"
    TLLM_DISAGG_COORDINATOR_UDS = "TRTLLM_DISAGG_COORDINATOR_UDS"
    # Per-fleet-worker process index (0..N-1) → the snowflake disagg-id process_id
    # field so co-located workers never collide; the launcher sets one distinct
    # value per worker Popen (see worker_local_process_id). Defaults to 0 if unset.
    TLLM_DISAGG_WORKER_PROCESS_ID = "TRTLLM_DISAGG_WORKER_PROCESS_ID"


def _launch_disaggregated_server(disagg_config_file: str, llm_args: dict):
    # Launching the server
    instance_idx = envs.TLLM_DISAGG_INSTANCE_IDX
    assert instance_idx is not None, f"{DisaggLauncherEnvs.TLLM_DISAGG_INSTANCE_IDX} should be set by the launcher"
    disagg_config = parse_disagg_config_file(disagg_config_file)
    server_cfg = disagg_config.server_configs[int(instance_idx)]

    # Set disagg role for telemetry (server_cfg.type is 'ctx' or 'gen')
    os.environ[DisaggLauncherEnvs.TLLM_DISAGG_ROLE] = _DISAGG_SERVER_ROLES.get(
        server_cfg.type, "")

    logger.info(
        f"rank {mpi_rank()} for index {instance_idx} launch the disagg server")

    offload_gen = bool(
        getattr(disagg_config, "offload_generation_frontend", False)
        and server_cfg.type != "ctx")
    launch_kwargs: dict[str, Any] = {
        "allow_request_chat_template":
        disagg_config.allow_request_chat_template,
        # Disagg ctx/gen MPI workers enter multi-frontend mode only when
        # offload_generation_frontend is enabled on the generation server.
        "multi_frontend_enabled": offload_gen,
    }
    if offload_gen:
        from tensorrt_llm.serve._offload_frontend import (
            is_confirmed_same_host_deployment, offload_gen_instance_dir)
        idx_int = int(instance_idx)
        gen_idx = sum(1 for sc in disagg_config.server_configs[:idx_int]
                      if sc.type != "ctx")
        offload_dep_id = envs.TRTLLM_DISAGG_DEPLOYMENT_ID or None
        offload_dir = offload_gen_instance_dir(disagg_config_file,
                                               gen_idx,
                                               deployment_id=offload_dep_id)
        os.makedirs(offload_dir, mode=0o700, exist_ok=True)
        launch_kwargs["offload_frontend_dir"] = offload_dir
        launch_kwargs["offload_bind_interface"] = (
            disagg_config.offload_generation_frontend_bind_interface)
        launch_kwargs["offload_allow_loopback"] = (
            is_confirmed_same_host_deployment(disagg_config.hostname,
                                              server_cfg.hostname))
        launch_kwargs["offload_static_gen_host"] = server_cfg.hostname
        launch_kwargs["offload_disagg_launch"] = {
            "disagg_config_file": os.path.abspath(disagg_config_file),
            "instance_idx": idx_int,
        }
    internal_disagg_auth_key = getattr(disagg_config,
                                       "internal_request_auth_key", None)
    if internal_disagg_auth_key is not None:
        launch_kwargs["internal_disagg_auth_key"] = internal_disagg_auth_key

    launch_server(host=server_cfg.hostname,
                  port=server_cfg.port,
                  llm_args=llm_args,
                  **launch_kwargs)


def _launch_disaggregated_leader(sub_comm, instance_idx: int, config_file: str,
                                 log_level: str):
    global _child_p_global  # Declare usage of global variable
    # Assuming logger and mpi_rank are available from module imports or passed in
    from tensorrt_llm._utils import mpi_rank
    from tensorrt_llm.executor.mpi_session import split_mpi_env
    from tensorrt_llm.llmapi.mgmn_leader_node import \
        launch_server_main as launch_remote_mpi_session_server

    # This mimics the behavior of trtllm-llmapi-launch
    # TODO: Make the port allocation atomic
    free_ipc_addr = find_free_ipc_addr()
    os.environ[LlmLauncherEnvs.TLLM_SPAWN_PROXY_PROCESS] = "1"
    os.environ[
        LlmLauncherEnvs.TLLM_SPAWN_PROXY_PROCESS_IPC_ADDR.value] = free_ipc_addr
    os.environ[LlmLauncherEnvs.TLLM_SPAWN_PROXY_PROCESS_IPC_HMAC_KEY.
               value] = secrets.token_hex(32)
    os.environ[DisaggLauncherEnvs.TLLM_DISAGG_RUN_REMOTE_MPI_SESSION_CLIENT.
               value] = "1"
    os.environ[DisaggLauncherEnvs.TLLM_DISAGG_INSTANCE_IDX] = str(instance_idx)

    logger.debug(f"proxy controller address: {free_ipc_addr}")

    # The MPI-related environment variables will invoke duplicate MPI_Init in
    # the forked process, so we need to remove them before launching the server
    # process.
    non_mpi_env, mpi_env = split_mpi_env()

    assert LlmLauncherEnvs.TLLM_SPAWN_PROXY_PROCESS in non_mpi_env
    assert LlmLauncherEnvs.TLLM_SPAWN_PROXY_PROCESS_IPC_ADDR in non_mpi_env
    assert LlmLauncherEnvs.TLLM_SPAWN_PROXY_PROCESS_IPC_HMAC_KEY in non_mpi_env
    assert DisaggLauncherEnvs.TLLM_DISAGG_INSTANCE_IDX in non_mpi_env
    assert DisaggLauncherEnvs.TLLM_DISAGG_RUN_REMOTE_MPI_SESSION_CLIENT in non_mpi_env

    # Two steps:
    # 1. Run the LLM-API Proxy in a separate process for streaming performance.
    #      The Proxy will create a RemoteMpiSessionClient as mpi_session in LLM
    #      class.
    guard_path = Path(
        __file__).resolve().parents[1] / "llmapi" / "_llmapi_process_guard.py"
    command = [
        sys.executable, "-S",
        str(guard_path), "--parent-pid",
        str(os.getpid()), "--term-grace", "5", "--autonomous", "--role",
        "proxy", "--", "python3", sys.argv[0], "disaggregated_mpi_worker", "-c",
        config_file, "--log_level", log_level
    ]
    logger.info(
        f"rank {mpi_rank()} step1: preparing to launch command: {command}")

    # Store original signal handlers
    original_sigterm_handler = signal.getsignal(signal.SIGTERM)
    original_sigint_handler = signal.getsignal(signal.SIGINT)

    # Register new signal handlers
    signal.signal(signal.SIGTERM, _command_telemetry.raise_signal_exit)
    signal.signal(signal.SIGINT, _command_telemetry.raise_signal_exit)

    _child_p_global = None
    failure_pending = False
    try:
        # MPI_Abort and SIGKILL bypass finally. The guard remains the owner of
        # the proxy group and reclaims it when this leader disappears.
        _child_p_global = subprocess.Popen(
            command,
            env=non_mpi_env,
            stdout=sys.stdout,  # Redirect to parent's stdout
            stderr=sys.stderr,  # Redirect to parent's stderr
            start_new_session=True)

        logger.info(
            f"Parent process (PID {os.getpid()}) launched proxy guard (PID {_child_p_global.pid})."
        )

        logger.info(f"rank {mpi_rank()} step2: start the mpi session server")
        # 2. Run the RemoteMpiSessionServer to accept MPI tasks
        assert sub_comm is not None
        assert sub_comm.Get_rank() == 0
        # This is a blocking call
        launch_remote_mpi_session_server(sub_comm)

    except BaseException:
        failure_pending = True
        raise
    finally:
        # Restore original signal handlers
        signal.signal(signal.SIGTERM, original_sigterm_handler)
        signal.signal(signal.SIGINT, original_sigint_handler)

        if _child_p_global:  # If Popen was successful and object exists
            logger.info(
                f"Parent process (PID {os.getpid()}) in finally block. Stopping proxy guard (PID: {_child_p_global.pid})."
            )
            # Check if child is still running
            if _child_p_global.poll() is None:
                _child_p_global.terminate()
                try:
                    _child_p_global.wait(timeout=30)
                except subprocess.TimeoutExpired as error:
                    message = (
                        f"Proxy guard {_child_p_global.pid} cleanup is "
                        "still pending after 30s; retaining its process-group ownership"
                    )
                    logger.error(message)
                    # Killing the guard could strand its payload. Leave it
                    # responsible for cleanup and preserve an existing failure.
                    if not failure_pending:
                        raise RuntimeError(message) from error

    # Check if the process was launched and assert it's terminated
    if _child_p_global and hasattr(_child_p_global,
                                   'pid') and _child_p_global.pid is not None:
        final_status = _child_p_global.poll()
        assert final_status is not None, \
            f"The subprocess (PID {_child_p_global.pid}) should be terminated, but its status is {final_status}"
        logger.info(
            f"Subprocess (PID {_child_p_global.pid}) final status: {final_status}"
        )
    elif _child_p_global is None:
        # This implies Popen might have failed or was not reached.
        # If Popen failed, an exception would likely have occurred earlier.
        logger.info(
            "Child process was not assigned to _child_p_global, skipping final termination assertion."
        )


def _visual_gen_requested(args: Sequence[str]) -> bool:
    """Detect the explicit VisualGen flags of ``serve`` before Click parses them."""
    for arg in args:
        if arg == "--":
            break
        if arg.split("=", 1)[0] in ("--enable_visual_gen", "--visual_gen_args"):
            return True
    return False


class DefaultGroup(_command_telemetry.TelemetryGroup):
    """Custom Click group to allow default command behavior"""

    def resolve_command(self, ctx, args):
        # If the first argument is not a recognized subcommand, assume "serve"
        if args and args[0] not in self.commands:
            result = "serve", self.commands["serve"], args
        else:
            result = super().resolve_command(ctx, args)
        if result[0] == "serve" and _visual_gen_requested(result[2]):
            # Marked before Click parses the serve options, so a VisualGen
            # launch rejected by Click also reports no startup error category
            # or startup state.
            _mark_visual_gen()
        return result


main = DefaultGroup(
    telemetry_usage_context=_telemetry_config.UsageContext.CLI_SERVE,
    telemetry_component="server",
    commands={
        "serve": serve,
        "disaggregated": disaggregated,
        "disaggregated_mpi_worker": disaggregated_mpi_worker,
        "mm_embedding_serve": serve_encoder,
        "embeddings": serve_embedding,
        # The part of a Mooncake pool that outlives and is shared by every
        # server, a donor lending a node's memory to it, and the report of
        # what they collectively contributed to it.
        "mooncake_donor": mooncake_donor,
        "mooncake_master": mooncake_master,
        "mooncake_pool_report": mooncake_pool_report,
        "rerank": serve_rerank,
    })

if __name__ == "__main__":
    main()
