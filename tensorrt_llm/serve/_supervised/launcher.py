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
"""Launcher bridge from ``trtllm-serve`` CLI to the stdlib-only supervisor.

Imported ONLY when ``--frontend != "legacy"``. Keeps all CLI validation,
configuration serialization, and ``os.execv`` handoff out of ``commands/serve.py``.
"""

from __future__ import annotations

import dataclasses
import math
import os
import secrets
import shutil
import sys
import tempfile
import typing
from enum import Enum
from pathlib import Path
from typing import Any, Mapping, Sequence

import click
import pydantic

from tensorrt_llm._utils import mpi_disabled, mpi_world_size
from tensorrt_llm.executor.mpi_session import external_mpi_comm_available
from tensorrt_llm.executor.utils import (
    _MAX_IPC_SOCKET_PATH_BYTES,
    MAX_NUM_FRONTENDS,
    SupervisedEngineConfig,
    get_spawn_proxy_process_env,
    supervised_dead_marker_name,
    supervised_request_shm_token,
)
from tensorrt_llm.inputs.multimodal import MultimodalServerConfig
from tensorrt_llm.llmapi.disagg_utils import DisaggClusterConfig, MetadataServerConfig, ServerRole
from tensorrt_llm.serve import envs
from tensorrt_llm.serve._supervised.proc_manager import (
    _STRIPPED_FRONTEND_ENV_KEYS,
    _STRIPPED_FRONTEND_ENV_PREFIXES,
    SupervisorSpec,
)
from tensorrt_llm.serve._supervised.protocol import FrontendSpec, parse_frontend, write_json_fd

_SUPERVISOR_SCRIPT = str((Path(__file__).resolve().parent / "_supervisor_main.py"))


_SUPERVISOR_FORBIDDEN_OVERRIDE_KEYS: frozenset[str] = frozenset(
    {
        "TRTLLM_DISAGG_ROLE",
        "TRTLLM_RESPONSES_API_DISABLE_STORE",
    }
)


def resolve_frontend(raw: str) -> FrontendSpec:
    """Resolve ``--frontend`` reading ``TLLM_SERVE_FRONTEND_BIN`` via ``serve/envs.py``."""
    try:
        return parse_frontend(raw, env_bin=envs.TLLM_SERVE_FRONTEND_BIN)
    except ValueError as exc:
        raise click.UsageError(str(exc)) from exc


_BOOL_ADAPTER = pydantic.TypeAdapter(bool)


def _parse_llm_bool(llm_args: Mapping[str, Any], key: str, *, default: bool = False) -> bool:
    """Validate a boolean ``TorchLlmArgs`` field with Pydantic's exact boolean rules."""
    if key not in llm_args:
        return default
    raw = llm_args[key]
    try:
        return _BOOL_ADAPTER.validate_python(raw)
    except pydantic.ValidationError as exc:
        raise click.BadParameter(f"{key} must be a boolean, got {raw!r}.") from exc


def _parse_graceful_shutdown_timeout_ms(llm_args: Mapping[str, Any]) -> int | None:
    """Validate ``serve_graceful_shutdown_timeout_s`` and convert to milliseconds (or ``None``)."""
    graceful_s = llm_args.get("serve_graceful_shutdown_timeout_s")
    if graceful_s is None:
        return None
    if (
        isinstance(graceful_s, bool)
        or not isinstance(graceful_s, (int, float))
        or not math.isfinite(graceful_s)
        or graceful_s <= 0
    ):
        raise click.BadParameter(
            "serve_graceful_shutdown_timeout_s must be a positive number of seconds, "
            f"got {graceful_s!r}."
        )
    ms_float = float(graceful_s) * 1000.0
    if not math.isfinite(ms_float):
        raise click.BadParameter(
            "serve_graceful_shutdown_timeout_s is too large to convert to milliseconds, "
            f"got {graceful_s!r}."
        )
    return int(ms_float)


def _normalize_supervised_llm_args(
    llm_args: Mapping[str, Any],
) -> tuple[dict[str, Any], int | None, bool]:
    """Validate and normalize shared supervised ``llm_args`` fields before serialization."""
    normalized = dict(llm_args)
    drain_timeout_ms = _parse_graceful_shutdown_timeout_ms(normalized)
    trust_remote_code = _parse_llm_bool(normalized, "trust_remote_code", default=False)
    if "trust_remote_code" in normalized:
        normalized["trust_remote_code"] = trust_remote_code
    return normalized, drain_timeout_ms, trust_remote_code


def _preserve_literal_discriminators(model: pydantic.BaseModel, dumped: Any) -> Any:
    """Keep single-value ``Literal`` discriminator tags when serializing with ``exclude_unset``."""
    if not isinstance(dumped, dict):
        return dumped
    for field_name, field_info in type(model).model_fields.items():
        if field_name in dumped:
            dumped[field_name] = _preserve_nested_discriminators(
                getattr(model, field_name, None), dumped[field_name]
            )
            continue
        ann = field_info.annotation
        if typing.get_origin(ann) is typing.Literal and len(typing.get_args(ann)) == 1:
            dumped[field_name] = _to_jsonable(getattr(model, field_name))
    return dumped


def _preserve_nested_discriminators(orig: Any, dumped: Any) -> Any:
    if isinstance(orig, pydantic.BaseModel):
        return _preserve_literal_discriminators(orig, dumped)
    if isinstance(orig, dict) and isinstance(dumped, dict):
        for k, v in orig.items():
            dk = str(k)
            if dk in dumped:
                dumped[dk] = _preserve_nested_discriminators(v, dumped[dk])
        return dumped
    if isinstance(orig, (list, tuple)) and isinstance(dumped, list) and len(orig) == len(dumped):
        return [_preserve_nested_discriminators(o, d) for o, d in zip(orig, dumped)]
    return dumped


def _to_jsonable(value: Any) -> Any:
    """Recursively convert ``llm_args`` and serving config objects into JSON-safe data."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, pydantic.BaseModel):
        dumped = _preserve_literal_discriminators(
            value, value.model_dump(mode="json", exclude_unset=True)
        )
        return _to_jsonable(dumped)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: _to_jsonable(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, dict):
        return {str(k): _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_to_jsonable(v) for v in value]
    raise TypeError(f"Unsupported value of type {type(value).__name__} in supervised configuration")


def _has_enabled_sleep_config(llm_args: dict[str, Any]) -> bool:
    sleep_cfg = llm_args.get("sleep_config")
    if sleep_cfg is None:
        return False
    if isinstance(sleep_cfg, dict):
        return bool(sleep_cfg.get("enable_sleep", True))
    return bool(getattr(sleep_cfg, "enable_sleep", True))


def validate_supervised_launch(
    spec: FrontendSpec,
    *,
    llm_args: dict[str, Any],
    explicit_frontends_requested: bool,
    engine_endpoint: str | None,
    port: int,
    report_addr: str | None,
    grpc: bool,
    is_visual_gen: bool,
    enable_sleep_mode: bool,
    enable_checkpoint_mode: bool,
    server_role: ServerRole | None,
    disagg_cluster_config: DisaggClusterConfig | None,
    metadata_server_cfg: MetadataServerConfig | None,
    internal_disagg_auth_key: str | None = None,
    middleware: Sequence[str] = (),
    custom_tokenizer: str | None = None,
    post_processor_hook: str | None = None,
    custom_module_dirs: Sequence[str] = (),
) -> tuple[int, dict[str, Any]]:
    """Validate CLI / YAML combinations for supervised PR 2 launch.

    Returns ``(num_frontends, normalized_llm_args)``.
    """
    if grpc:
        raise click.UsageError(
            "--frontend is only supported for the OpenAI HTTP server, not --grpc."
        )
    if is_visual_gen:
        raise click.UsageError("--frontend is not supported by the VisualGen server.")
    if (
        enable_sleep_mode
        or enable_checkpoint_mode
        or (engine_endpoint is None and _has_enabled_sleep_config(llm_args))
    ):
        raise click.UsageError(
            "--frontend is not yet supported with sleep/checkpoint mode; use --frontend=legacy."
        )
    if (
        server_role is not None
        or envs.TRTLLM_DISAGG_ROLE
        or disagg_cluster_config is not None
        or metadata_server_cfg is not None
        or internal_disagg_auth_key is not None
    ):
        raise click.UsageError(
            "Disaggregated worker roles (including TRTLLM_DISAGG_ROLE), service-discovery "
            "registration, and internal_disagg_auth_key are not yet supported by "
            "--frontend in Mode 1/Mode 4; use --frontend=legacy."
        )

    env_overrides = llm_args.get("env_overrides")
    if env_overrides is not None:
        if not isinstance(env_overrides, dict):
            raise click.BadParameter("env_overrides must be a mapping.")
        forbidden_env = sorted(
            str(k)
            for k in env_overrides
            if str(k) in _STRIPPED_FRONTEND_ENV_KEYS
            or str(k) in _SUPERVISOR_FORBIDDEN_OVERRIDE_KEYS
            or str(k).startswith(_STRIPPED_FRONTEND_ENV_PREFIXES)
        )
        if forbidden_env:
            raise click.UsageError(
                "env_overrides cannot set supervisor-managed or MPI launcher variables in "
                f"--frontend mode: {', '.join(forbidden_env)}"
            )

    if not isinstance(port, int) or isinstance(port, bool) or port < 0 or port > 65535:
        raise click.BadParameter(f"--port must be between 0 and 65535, got {port!r}.")
    if port == 0 and not report_addr and engine_endpoint is None:
        # Allowed for ephemeral test runs, still bounded to K=1 below.
        pass

    backend = llm_args.get("backend")
    if backend not in (None, "pytorch"):
        raise click.UsageError(
            f"--frontend only supports the PyTorch backend, got backend={backend!r}."
        )
    if llm_args.get("encode_only") or llm_args.get("mm_encoder_only"):
        raise click.UsageError(
            "--frontend does not support encoder-only servers; use --frontend=legacy."
        )
    if _parse_llm_bool(llm_args, "enable_resource_governor", default=False):
        raise click.UsageError(
            "--frontend does not yet support enable_resource_governor=True because "
            "supervised frontends cannot access the in-process resource governor queue; "
            "use --frontend=legacy."
        )

    num_postproc = llm_args.get("num_postprocess_workers", 0)
    if isinstance(num_postproc, bool) or not isinstance(num_postproc, int) or num_postproc != 0:
        raise click.UsageError(
            "--frontend requires num_postprocess_workers=0 because supervised "
            f"frontends run postprocessing outside the engine (got {num_postproc!r})."
        )

    if get_spawn_proxy_process_env():
        raise click.UsageError(
            "External MPI launcher (trtllm-llmapi-launch / TLLM_SPAWN_PROXY_PROCESS=1) "
            "is not yet supported by --frontend; use --frontend=legacy."
        )

    orch = llm_args.get("orchestrator_type")
    if engine_endpoint is None:
        if orch is not None:
            raise click.UsageError(
                f"--frontend does not support orchestrator_type={orch!r} in local mode."
            )
        env_override_disables_mpi = isinstance(env_overrides, dict) and any(
            str(k) == "TLLM_DISABLE_MPI" and str(v) == "1" for k, v in env_overrides.items()
        )
        if mpi_disabled() or env_override_disables_mpi:
            raise click.UsageError(
                "--frontend local mode requires MPI (TLLM_DISABLE_MPI=1 selects Ray)."
            )

    world_size = (
        int(llm_args.get("tensor_parallel_size", 1))
        * int(llm_args.get("pipeline_parallel_size", 1))
        * int(llm_args.get("context_parallel_size", 1))
    )
    if mpi_world_size() > 1 or (
        engine_endpoint is None and external_mpi_comm_available(world_size)
    ):
        raise click.UsageError(
            "External MPI launches (mpirun/srun) are not yet supported by "
            "--frontend; use --frontend=legacy."
        )

    raw_frontends = llm_args.get("num_serve_frontends", 1)
    if (
        not isinstance(raw_frontends, int)
        or isinstance(raw_frontends, bool)
        or raw_frontends < 1
        or raw_frontends > MAX_NUM_FRONTENDS
    ):
        raise click.BadParameter(
            f"num_serve_frontends must be an integer between 1 and {MAX_NUM_FRONTENDS}, "
            f"got {raw_frontends!r}."
        )

    updated = dict(llm_args)
    effective_custom_tokenizer = custom_tokenizer or updated.get("custom_tokenizer")
    effective_post_processor_hook = post_processor_hook or updated.get("post_processor_hook")
    if spec.kind == "rust":
        if middleware:
            raise click.UsageError(
                "--middleware is not supported by --frontend=rust; "
                "refusing to start without configured middleware."
            )
        if effective_custom_tokenizer:
            raise click.UsageError("custom_tokenizer is not supported by --frontend=rust.")
        if effective_post_processor_hook:
            raise click.UsageError("post_processor_hook is not supported by --frontend=rust.")
        if custom_module_dirs:
            raise click.UsageError("--custom_module_dirs is not supported by --frontend=rust.")
        if explicit_frontends_requested and raw_frontends != 1:
            raise click.UsageError(
                f"--frontend=rust requires num_serve_frontends=1 (got {raw_frontends})."
            )
        num_frontends = 1
        updated["num_serve_frontends"] = 1
    elif engine_endpoint is not None:
        if explicit_frontends_requested and raw_frontends != 1:
            raise click.UsageError(
                "External engine endpoint (TLLM_ENGINE_ENDPOINT) requires "
                f"num_serve_frontends=1 (got {raw_frontends})."
            )
        num_frontends = 1
        updated["num_serve_frontends"] = 1
    else:
        num_frontends = raw_frontends
        if num_frontends > 1 and (port == 0 or report_addr):
            raise click.BadParameter(
                "Multiple supervised frontends require a fixed non-zero --port "
                "and cannot be combined with --port 0 or --report_addr."
            )

    # Validate affinity port stride if provided.
    raw_stride = updated.get("serve_frontend_affinity_port_stride")
    if raw_stride is not None:
        if isinstance(raw_stride, bool) or not isinstance(raw_stride, int) or raw_stride < 0:
            raise click.BadParameter(
                "serve_frontend_affinity_port_stride must be a non-negative int, "
                f"got {raw_stride!r}."
            )
        if raw_stride > 0 and port > 0:
            max_port = port + raw_stride * num_frontends
            if max_port > 65535:
                raise click.BadParameter(
                    f"Affinity ports exceed 65535 (port={port}, stride={raw_stride}, "
                    f"num_frontends={num_frontends})."
                )

    updated, _, _ = _normalize_supervised_llm_args(updated)

    return num_frontends, updated


def _engine_ipc_dir_fits(directory: str, socket_filenames: tuple[str, ...]) -> bool:
    """Return True if every engine IPC socket path under ``directory`` fits within 107 bytes."""
    return all(
        len(os.path.join(directory, name).encode("utf-8")) <= _MAX_IPC_SOCKET_PATH_BYTES
        and len(os.fsencode(os.path.join(directory, name))) <= _MAX_IPC_SOCKET_PATH_BYTES
        for name in socket_filenames
    )


def _allocate_engine_ipc_dir(socket_filenames: tuple[str, ...]) -> str:
    """Allocate a private ``0o700`` IPC directory whose engine sockets stay within 107 bytes."""
    parent_candidates: list[str] = []
    for candidate in (tempfile.gettempdir(), "/tmp"):  # nosec B108
        if candidate and candidate not in parent_candidates:
            parent_candidates.append(candidate)

    last_err: OSError | None = None
    for parent_dir in parent_candidates:
        if not os.path.isdir(parent_dir):
            continue
        ipc_dir: str | None = None
        try:
            ipc_dir = tempfile.mkdtemp(prefix="tllm_sup_", dir=parent_dir)
            if not _engine_ipc_dir_fits(ipc_dir, socket_filenames):
                shutil.rmtree(ipc_dir, ignore_errors=True)
                continue
            os.chmod(ipc_dir, 0o700)
            return ipc_dir
        except OSError as exc:
            last_err = exc
            if ipc_dir is not None:
                shutil.rmtree(ipc_dir, ignore_errors=True)
            continue

    msg = (
        f"Unable to allocate supervised engine IPC directory within "
        f"{_MAX_IPC_SOCKET_PATH_BYTES}-byte Unix socket limit"
    )
    if last_err is not None:
        raise OSError(msg) from last_err
    raise OSError(msg)


def _allocate_engine_config(
    *,
    llm_args: dict[str, Any],
    num_frontends: int,
    custom_module_dirs: Sequence[str],
    log_level: str,
) -> dict[str, Any]:
    """Allocate private IPC directory, ZMQ addresses, epoch, session IDs, and HMAC keys."""
    engine_epoch = secrets.token_hex(16)
    short_epoch = engine_epoch[:8]
    session_ids = [str(secrets.randbits(63)) for _ in range(num_frontends)]

    req_name = f"req-{short_epoch}"
    ctrl_name = f"ctrl-{short_epoch}"
    owner_name = f"owner-{short_epoch}"
    result_names = tuple(f"r{lane}-{session_ids[lane][:8]}" for lane in range(num_frontends))
    socket_filenames = (req_name, ctrl_name, owner_name, *result_names)

    ipc_dir = _allocate_engine_ipc_dir(socket_filenames)
    try:
        request_addr = f"ipc://{os.path.join(ipc_dir, req_name)}"
        control_addr = f"ipc://{os.path.join(ipc_dir, ctrl_name)}"
        owner_shutdown_addr = f"ipc://{os.path.join(ipc_dir, owner_name)}"
        result_addrs = [f"ipc://{os.path.join(ipc_dir, name)}" for name in result_names]

        hmac_key = secrets.token_bytes(32)
        rpc_hmac_key = secrets.token_bytes(32)
        owner_hmac_key = secrets.token_bytes(32)
        dead_marker_path = os.path.join(ipc_dir, supervised_dead_marker_name(engine_epoch))

        world_size = (
            int(llm_args.get("tensor_parallel_size", 1))
            * int(llm_args.get("pipeline_parallel_size", 1))
            * int(llm_args.get("context_parallel_size", 1))
        )

        # Validate addresses, Unix path length limits, and invariants immediately.
        SupervisedEngineConfig(
            ipc_dir=ipc_dir,
            request_addr=request_addr,
            result_addrs=tuple(result_addrs),
            control_addr=control_addr,
            owner_shutdown_addr=owner_shutdown_addr,
            hmac_key=hmac_key,
            rpc_hmac_key=rpc_hmac_key,
            owner_hmac_key=owner_hmac_key,
            engine_epoch=engine_epoch,
            bounded_send_timeout_ms=5000,
            sndhwm=1024,
            rcvhwm=1024,
        )

        return {
            "engine_cmd": [
                sys.executable,
                "-m",
                "tensorrt_llm.serve._supervised.engine_main",
            ],
            "ipc_dir": ipc_dir,
            "engine_epoch": engine_epoch,
            "request_shm_token": supervised_request_shm_token(engine_epoch),
            "session_ids": session_ids,
            "request_addr": request_addr,
            "result_addrs": result_addrs,
            "control_addr": control_addr,
            "owner_shutdown_addr": owner_shutdown_addr,
            "dead_marker_path": dead_marker_path,
            "hmac_key_hex": hmac_key.hex(),
            "rpc_hmac_key_hex": rpc_hmac_key.hex(),
            "owner_hmac_key_hex": owner_hmac_key.hex(),
            "bounded_send_timeout_ms": 5000,
            "sndhwm": 1024,
            "rcvhwm": 1024,
            "model_world_size": world_size,
            "llm_args": _to_jsonable(llm_args),
            "custom_module_dirs": [str(p) for p in custom_module_dirs],
            "log_level": log_level,
        }
    except BaseException:
        shutil.rmtree(ipc_dir, ignore_errors=True)
        raise


def build_supervisor_spec(
    spec: FrontendSpec,
    *,
    host: str,
    port: int,
    llm_args: dict[str, Any],
    num_frontends: int,
    engine_endpoint: str | None = None,
    tool_parser: str | None = None,
    middleware: Sequence[str] = (),
    chat_template: str | None = None,
    metadata_server_cfg: MetadataServerConfig | None = None,
    server_role: ServerRole | None = None,
    disagg_cluster_config: DisaggClusterConfig | None = None,
    multimodal_server_config: MultimodalServerConfig | None = None,
    served_model_name: str | None = None,
    allow_request_chat_template: bool = False,
    num_input_processor_workers: int = 8,
    num_media_load_workers: int = 8,
    internal_disagg_auth_key: str | None = None,
    report_addr: str | None = None,
    enable_prompt_embeds: bool = False,
    custom_module_dirs: Sequence[str] = (),
    log_level: str = "info",
) -> SupervisorSpec:
    """Build the complete ``SupervisorSpec`` handed across ``os.execv``."""
    normalized_llm_args, drain_timeout_ms, trust_remote_code = _normalize_supervised_llm_args(
        llm_args
    )
    instance_id = secrets.token_hex(12)
    mode = "external_grpc" if engine_endpoint is not None else "local_mpi"
    engine_config: dict[str, Any] | None = None

    if mode == "local_mpi":
        engine_config = _allocate_engine_config(
            llm_args=normalized_llm_args,
            num_frontends=num_frontends,
            custom_module_dirs=custom_module_dirs,
            log_level=log_level,
        )

    try:
        if spec.kind == "rust":
            assert spec.binary_path is not None
            frontend_cmd = [spec.binary_path]
        else:
            frontend_cmd = [
                sys.executable,
                "-m",
                "tensorrt_llm.serve._supervised.python_frontend",
            ]

        raw_stride = normalized_llm_args.get("serve_frontend_affinity_port_stride")
        affinity_port_stride = (
            raw_stride if isinstance(raw_stride, int) and raw_stride > 0 else None
        )

        model_source = str(normalized_llm_args["model"])
        tokenizer_source = (
            str(normalized_llm_args["tokenizer"])
            if normalized_llm_args.get("tokenizer")
            else model_source
        )

        # Language-agnostic frontend configuration. Keep true model/tokenizer
        # source distinct from the API display alias ``served_model_name``.
        frontend_config: dict[str, Any] = {
            "host": host,
            "model_source": model_source,
            "model": served_model_name or model_source,
            "served_model_name": served_model_name,
            "tokenizer_source": tokenizer_source,
            "tokenizer": normalized_llm_args.get("tokenizer"),
            "revision": normalized_llm_args.get("revision"),
            "tokenizer_revision": normalized_llm_args.get("tokenizer_revision"),
            "trust_remote_code": trust_remote_code,
            "chat_template": chat_template,
            "allow_request_chat_template": bool(allow_request_chat_template),
            "tool_parser": tool_parser,
            "reasoning_parser": normalized_llm_args.get("reasoning_parser"),
            "multimodal_server_config": _to_jsonable(multimodal_server_config),
            "enable_prompt_embeds": bool(enable_prompt_embeds),
            "num_input_processor_workers": int(num_input_processor_workers),
            "num_media_load_workers": int(num_media_load_workers),
            "log_level": log_level,
        }

        if spec.kind == "python":
            frontend_config["python_compat"] = {
                "llm_args": _to_jsonable(normalized_llm_args),
                "middleware": list(middleware),
                "metadata_server_cfg": _to_jsonable(metadata_server_cfg),
                "server_role": server_role.name if server_role is not None else None,
                "disagg_cluster_config": _to_jsonable(disagg_cluster_config),
                "multimodal_server_config": _to_jsonable(multimodal_server_config),
                "internal_disagg_auth_key": internal_disagg_auth_key,
                "custom_module_dirs": [str(p) for p in custom_module_dirs],
            }

        return SupervisorSpec(
            instance_id=instance_id,
            mode=mode,
            frontend_kind=spec.kind,
            frontend_cmd=frontend_cmd,
            num_frontends=num_frontends,
            host=host,
            port=port,
            report_addr=report_addr,
            affinity_port_stride=affinity_port_stride,
            grpc_target=engine_endpoint,
            engine_config=engine_config,
            frontend_config=frontend_config,
            drain_timeout_ms=drain_timeout_ms,
        )
    except BaseException:
        if engine_config and engine_config.get("ipc_dir"):
            shutil.rmtree(engine_config["ipc_dir"], ignore_errors=True)
        raise


def exec_supervisor(spec: SupervisorSpec, *, log_level: str = "info") -> None:
    """Replace the current process with the stdlib-only ``_supervisor_main.py``."""
    spec_fd: int | None = None
    try:
        spec_fd = write_json_fd(spec.to_dict(), label="tllm-sup-spec", readonly=True)
        os.set_inheritable(spec_fd, True)
        argv = [
            sys.executable,
            _SUPERVISOR_SCRIPT,
            "--spec-fd",
            str(spec_fd),
            "--log-level",
            log_level,
        ]
        os.execv(sys.executable, argv)  # nosec B606 - trusted Python supervisor entrypoint without shell
    except BaseException:
        if spec_fd is not None:
            try:
                os.close(spec_fd)
            except OSError:
                pass
        if spec.engine_config and spec.engine_config.get("ipc_dir"):
            shutil.rmtree(spec.engine_config["ipc_dir"], ignore_errors=True)
        raise
