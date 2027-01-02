# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ipaddress
import logging
import os
import uuid
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Annotated, Any, Dict, List, Literal, Optional, Tuple

import yaml
from mpi4py.MPI import COMM_WORLD, Comm
from mpi4py.util import pkl5
from pydantic import (ConfigDict, Field, TypeAdapter, ValidationError,
                      model_validator)

from .. import disaggregated_params as _disaggregated_params
from .._utils import global_mpi_rank, global_mpi_size
from .utils import StrictBaseModel

# Legacy imports of the request ID helpers share the same generator state.
DISAGG_COUNTER_BITS = _disaggregated_params.DISAGG_COUNTER_BITS
DISAGG_NODE_ID_BITS = _disaggregated_params.DISAGG_NODE_ID_BITS
DISAGG_PROCESS_ID_BITS = _disaggregated_params.DISAGG_PROCESS_ID_BITS
DISAGG_TIMESTAMP_BITS = _disaggregated_params.DISAGG_TIMESTAMP_BITS
MIN_GLOBAL_ID = _disaggregated_params.MIN_GLOBAL_ID
get_global_disagg_request_id = _disaggregated_params.get_global_disagg_request_id
get_local_request_id = _disaggregated_params.get_local_request_id

__all__ = [
    'InternalRequestAuthKey',
    'ServerConfig',
    'parse_disagg_config_file',
    'extract_server_configs',
    'split_world_comm',
    'get_usage_tokens_from_ctx',
    'rewrite_usage_info_from_ctx',
    'rewrite_usage_response_from_ctx',
    'validate_internal_request_auth_key',
]

_NonEmptyStr = Annotated[str, Field(strict=True, min_length=1)]
_AuthKey = _NonEmptyStr
InternalRequestAuthKey = _AuthKey | None
_NON_EMPTY_STR_ADAPTER = TypeAdapter(Optional[_NonEmptyStr])


def validate_config_bool(value: Any, field_name: str) -> bool:
    if isinstance(value, bool):
        return value
    raise ValueError(
        f"{field_name} must be a boolean, got {type(value).__name__}")


def validate_config_non_negative_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(
            f"{field_name} must be a non-negative integer, got {value!r}")
    return value


def _validate_non_empty_str(value: object, field_name: str) -> str | None:
    """Validate an optional non-empty string without including its value in errors."""
    try:
        return _NON_EMPTY_STR_ADAPTER.validate_python(value)
    except ValidationError:
        raise ValueError(f"{field_name} must be a non-empty string") from None


def validate_internal_request_auth_key(value: object) -> str | None:
    """Validate the serving auth key without including its value in errors."""
    return _validate_non_empty_str(value, "internal_request_auth_key")


def validate_etcd_client_options(subject: str, user: Optional[str],
                                 password: Optional[str],
                                 ca_cert: Optional[str],
                                 cert_key: Optional[str],
                                 cert_cert: Optional[str]) -> None:
    """Check the combinations of etcd credentials and TLS files."""
    if (user is None) != (password is None):
        raise ValueError(f"{subject} user and password must be set together")
    if user is not None and ca_cert is None:
        raise ValueError(
            f"{subject} user and password require ca_cert: the etcd client "
            "sends its authentication token only over a TLS connection")
    if (cert_key is None) != (cert_cert is None):
        raise ValueError(
            f"{subject} cert_key and cert_cert must be set together")
    if cert_key is not None and ca_cert is None:
        raise ValueError(f"{subject} cert_key and cert_cert require ca_cert")


def _extract_internal_request_auth_key(
        top_level_key: Optional[str], context_servers: dict,
        generation_servers: dict) -> Optional[str]:
    top_level_key = validate_internal_request_auth_key(top_level_key)
    section_keys = []
    for server_type, servers in (("context_servers", context_servers),
                                 ("generation_servers", generation_servers)):
        section_key = servers.pop("internal_request_auth_key", None)
        if section_key is None:
            continue
        section_keys.append(
            (server_type, validate_internal_request_auth_key(section_key)))

    for server_type, section_key in section_keys:
        if top_level_key is not None and section_key != top_level_key:
            raise ValueError(
                "internal_request_auth_key must match between the top-level "
                f"config and {server_type}")

    if top_level_key is None and section_keys:
        unique_keys = {section_key for _, section_key in section_keys}
        if len(unique_keys) != 1:
            raise ValueError(
                "internal_request_auth_key must match between context_servers "
                "and generation_servers")
        top_level_key = section_keys[0][1]

    return top_level_key


class ServerRole(IntEnum):
    CONTEXT = 0
    GENERATION = 1
    MM_ENCODER = 2
    VISUAL_GEN = 3
    EMBEDDING = 4
    RERANK = 5


@dataclass
class CtxGenServerConfig():
    type: Literal['ctx', 'gen']
    hostname: Optional[str] = None
    port: Optional[int] = None
    instance_num_ranks: int = 1
    other_args: dict = field(default_factory=dict)


@dataclass
class RouterConfig():
    type: str = "round_robin"
    args: dict = field(default_factory=dict)
    server_role: ServerRole = None


@dataclass
class ConditionalDisaggConfig():
    max_local_prefill_length: int = 0


@dataclass
class OtlpConfig():
    otlp_traces_endpoint: Optional[
        str] = None  # Target URL to which OpenTelemetry traces will be sent


@dataclass
class MinimalInstances:
    context_servers: int = 1  # the minimal number of context servers
    generation_servers: int = 1  # the minimal number of generation servers


_ETCD_OPTION_NAMES = ("user", "password", "ca_cert", "cert_key", "cert_cert",
                      "record_auth_key")


@dataclass
class DisaggClusterConfig:
    cluster_uri: str  # the uri of the cluster storage
    cluster_name: str = ""  # the name of the cluster, used like a namespace
    minimal_instances: Optional[MinimalInstances] = None
    heartbeat_interval_sec: int = 5  # the worker will send heartbeat to the cluster storage every heartbeat_interval_sec seconds
    inactive_timeout_sec: int = 10  # the worker will be considered inactive if it doesn't send heartbeat for inactive_timeout_sec seconds
    user: Annotated[
        Optional[_NonEmptyStr],
        Field(description="User name for an `etcd://` cluster_uri. Requires "
              "`password` and `ca_cert`.")] = None
    password: Annotated[
        Optional[_NonEmptyStr],
        Field(description="Password for an `etcd://` cluster_uri. Requires "
              "`user` and `ca_cert`.")] = field(default=None, repr=False)
    ca_cert: Annotated[
        Optional[_NonEmptyStr],
        Field(description="Path to the PEM file of the CA certificate used to "
              "verify etcd. Enables TLS for an `etcd://` cluster_uri.")] = None
    cert_key: Annotated[
        Optional[_NonEmptyStr],
        Field(description="Path to the PEM file of the client key. Requires "
              "`cert_cert` and `ca_cert`.")] = None
    cert_cert: Annotated[
        Optional[_NonEmptyStr],
        Field(description="Path to the PEM file of the client certificate. "
              "Requires `cert_key` and `ca_cert`.")] = None
    record_auth_key: Annotated[
        Optional[_AuthKey],
        Field(description="Shared secret used to sign and verify the records "
              "in an `etcd://` cluster storage. When set, records without a "
              "valid signature are ignored by readers. Set the same value on "
              "the disaggregated server and on every worker.")] = field(
                  default=None, repr=False)

    def __post_init__(self) -> None:
        self.validate_etcd_options()

    def cluster_storage_options(self) -> Dict[str, str]:
        """The etcd settings that are set, as keyword arguments for the cluster storage."""
        return {
            name: getattr(self, name)
            for name in _ETCD_OPTION_NAMES if getattr(self, name) is not None
        }

    def validate_etcd_options(self) -> None:
        """Check the etcd settings; errors name the setting but not its value."""
        for name in _ETCD_OPTION_NAMES:
            _validate_non_empty_str(getattr(self, name),
                                    f"disagg_cluster {name}")
        validate_etcd_client_options("disagg_cluster", self.user, self.password,
                                     self.ca_cert, self.cert_key,
                                     self.cert_cert)
        options = self.cluster_storage_options()
        if options and not self.cluster_uri.startswith("etcd://"):
            raise ValueError(
                f"disagg_cluster settings for etcd ({', '.join(options)}) "
                "require an etcd:// cluster_uri")


# The output-length predictors (serve/output_length_predictor.py implements them).
OutputLengthPredictorName = Literal["ridge", "ridge_gbm"]


class OutputLengthPredictionConfig(StrictBaseModel):
    """Generation priority from an online prediction of each request's output length.

    After the context phase the orchestrator predicts the reply's length from the
    conversation's earlier replies (``conversation_params.conversation_id``) and the
    prompt length, never from ``max_tokens``, and sets the generation request's
    ``priority`` (higher for shorter replies). The predictor learns online in the
    coordinator. Generation servers order by it with
    ``scheduler_config.waiting_queue_policy: priority``. Requires
    ``schedule_style: context_first``; a request served without a context
    phase (conditional disaggregation) gets the prior's priority.
    """

    predictor: OutputLengthPredictorName = Field(
        default="ridge",
        description=(
            "'ridge': a ridge regression on the request's history features, "
            "refit every 120 s. 'ridge_gbm': also a gradient-boosted tree "
            "ensemble refit every 300 s in a separate process, which needs "
            "numpy and scikit-learn in the server's Python environment "
            "(checked at startup)."))


@dataclass
class DisaggServerConfig():
    server_configs: List[CtxGenServerConfig]
    hostname: str = "localhost"
    port: int = 8000
    ctx_router_config: Optional[RouterConfig] = None
    gen_router_config: Optional[RouterConfig] = None
    conditional_disagg_config: Optional[ConditionalDisaggConfig] = None
    bounded_replay_on_generation: bool = False
    otlp_config: Optional[OtlpConfig] = None
    max_retries: int = 1
    perf_metrics_max_requests: int = 0
    return_perf_metrics: bool = False
    perf_metrics_output_dir: Optional[str] = None
    disagg_cluster_config: Optional[DisaggClusterConfig] = None
    node_id: int = uuid.getnode(
    ) % 256  # Assuming only one disagg-server is running on a machine, modulo 256.
    # If this causes collisions, users can set node_id manually within range [0, 255] in config
    schedule_style: Literal['context_first',
                            'generation_first'] = 'context_first'
    allow_request_chat_template: bool = False
    # Drop conversation history from generation_only requests to shrink the gen
    # worker's request body / JSON-parse GIL cost at high concurrency. Enable
    # ONLY for text-only, non-harmony deployments (see _get_gen_request).
    gen_strip_message_history: bool = False
    # Ask context workers to return prompt_token_ids as a base64 int32 buffer so
    # the orchestrator relays a string instead of materializing the token-id list
    # on its event loop. Text-only, non-harmony deployments (see _get_ctx_request).
    gen_tokids_ctxbytes: bool = False
    # Number of uvicorn disagg-server worker processes to fork on the public port.
    # >1 means a fleet of delegating servers behind one coordinator. Replaces the
    # WEB_CONCURRENCY env var (explicit config over implicit env).
    num_workers: int = 1
    # URL of an already-running coordinator (e.g. "http://host:8332"). When set the
    # fleet delegates to it; when absent, num_workers>1 starts an implicit in-process
    # coordinator and num_workers==1 runs a single self-contained server.
    disagg_coordinator_url: Optional[str] = None
    # HTTP keep-alive timeout (seconds) of the uvicorn listeners: the
    # client-facing one, plus the coordinator's when it runs in-process.
    # Raise it (e.g. 3600) when clients hold large idle connection pools and hit
    # "Connection reset by peer" on a reused connection.
    server_keep_alive_timeout: int = 10
    internal_request_auth_key: Optional[str] = None
    # Parent-session header for sub-agent routing, e.g. "X-Dynamo-Parent-Session-ID".
    # Requires conversation routing; see docs/source/features/subagent-routing.md.
    conversation_affinity_header_for_subagents: Optional[str] = None
    # Apply parent affinity to context only (default), or context and generation.
    subagent_affinity_scope: Literal['context', 'both'] = 'context'
    # (num_serve_frontends, serve_frontend_affinity_port_stride) of the context
    # servers when they expose per-frontend affinity ports: context requests
    # with a conversation id go to the port of one frontend.
    ctx_frontend_affinity: Optional[Tuple[int, int]] = None
    # Generation priority from the predicted output length; None: off.
    output_length_prediction: Optional[OutputLengthPredictionConfig] = None
    # Move attached GEN frontends and postprocessing to the coordinator.
    offload_generation_frontend: bool = False
    offload_generation_frontend_bind_interface: Optional[str] = None
    offload_generation_frontend_port: int = 18677

    def __post_init__(self) -> None:
        # A config built in code gets the pooled dispatch checks of a parsed one.
        if self.ctx_router_config is not None or self.gen_router_config is not None:
            _check_pooled_router_args(self.ctx_router_config,
                                      self.gen_router_config,
                                      self.output_length_prediction is not None)


class MetadataServerConfig(StrictBaseModel):
    """Settings of the metadata server that context and generation servers register with."""

    # Keeps the values of rejected fields, such as credentials, out of errors.
    model_config = ConfigDict(hide_input_in_errors=True)

    server_type: Literal['etcd'] = Field(
        description="Type of the metadata server.")
    hostname: str = Field(default="localhost",
                          description="Host of the metadata server.")
    port: int = Field(default=2379, description="Port of the metadata server.")
    health_check_timeout: float = Field(
        default=5.0,
        description="Seconds without a healthy response after which a server "
        "is considered dead.")
    refresh_interval: float = Field(
        default=10.0,
        description="Seconds between fetches of the latest server list.")
    user: Optional[str] = Field(
        default=None,
        description="User name for the metadata server. Requires `password` "
        "and `ca_cert`.")
    password: Optional[str] = Field(
        default=None,
        repr=False,
        description="Password for the metadata server. Requires `user` and "
        "`ca_cert`.")
    ca_cert: Optional[str] = Field(
        default=None,
        description="Path to the CA certificate used to verify the metadata "
        "server. Enables TLS.")
    cert_key: Optional[str] = Field(
        default=None,
        description="Path to the client key. Requires `cert_cert` and "
        "`ca_cert`.")
    cert_cert: Optional[str] = Field(
        default=None,
        description="Path to the client certificate. Requires `cert_key` and "
        "`ca_cert`.")
    record_auth_key: Optional[_AuthKey] = Field(
        default=None,
        repr=False,
        description="Shared secret used to sign and verify server records. "
        "When set, records without a valid signature are ignored by readers.")

    @model_validator(mode="after")
    def _validate_credentials(self) -> "MetadataServerConfig":
        validate_etcd_client_options("metadata server", self.user,
                                     self.password, self.ca_cert, self.cert_key,
                                     self.cert_cert)
        return self


def get_usage_tokens_from_ctx(
        ctx_usage: Optional[Any]) -> tuple[Optional[int], int]:
    if ctx_usage is None:
        return None, 0

    prompt_tokens = ctx_usage.prompt_tokens
    cached_tokens = 0
    prompt_tokens_details = ctx_usage.prompt_tokens_details
    if prompt_tokens_details is not None:
        cached_tokens = prompt_tokens_details.cached_tokens
    return prompt_tokens, cached_tokens


def rewrite_usage_info_from_ctx(usage: Optional[Any],
                                ctx_usage: Optional[Any]) -> Optional[Any]:
    prompt_tokens, cached_tokens = get_usage_tokens_from_ctx(ctx_usage)
    if prompt_tokens is None or usage is None:
        return usage

    from tensorrt_llm.serve.openai_protocol import PromptTokensDetails

    usage.prompt_tokens = prompt_tokens
    usage.total_tokens = prompt_tokens + (usage.completion_tokens or 0)
    usage.prompt_tokens_details = PromptTokensDetails(
        cached_tokens=cached_tokens)
    return usage


def rewrite_usage_response_from_ctx(response: Any,
                                    ctx_usage: Optional[Any]) -> Any:
    rewrite_usage_info_from_ctx(response.usage, ctx_usage)
    return response


def get_ctx_gen_server_addrs(
        server_configs: list[CtxGenServerConfig]
) -> tuple[list[str], list[str]]:
    ctx_server_urls = []
    gen_server_urls = []
    for cfg in server_configs:
        if cfg.type == "ctx":
            ctx_server_urls.append(f"{cfg.hostname}:{cfg.port}")
        else:
            gen_server_urls.append(f"{cfg.hostname}:{cfg.port}")

    return ctx_server_urls, gen_server_urls


def _normalize_disagg_host(host: Optional[str]) -> str:
    return (host or "").strip().lower().strip("[]").rstrip(".")


def _is_loopback_disagg_host(host: Optional[str]) -> bool:
    h = _normalize_disagg_host(host)
    if not h:
        return False
    if h in ("localhost", "::1"):
        return True
    try:
        return ipaddress.ip_address(h).is_loopback
    except ValueError:
        return False


def parse_disagg_config_file(yaml_config_file: str):

    with open(yaml_config_file, 'r') as file:

        config = yaml.safe_load(file)
        disagg_server_config = extract_disagg_cfg(**config)

        return disagg_server_config


def _resolve_engram_sharing(context: dict, generation: dict) -> None:
    """Resolve the two workers independently after top-level argument inheritance."""
    from .llm_args import EngramRuntimeConfig

    shards = None
    for role, worker in (("context", context), ("generation", generation)):
        if worker.get("num_instances", 1) == 0:
            continue
        runtime = EngramRuntimeConfig.model_validate(
            worker.get("engram_config") or {})
        if runtime.fabric_sharing is None:
            continue
        fabric = runtime.fabric_sharing.for_server(role)
        tp = worker.get("tensor_parallel_size", 1)
        if role == "generation" and shards is not None:
            if fabric.num_export_shards not in (None, shards):
                raise ValueError(
                    "num_export_shards must match the context Engram exchange size"
                )
            fabric = fabric.model_copy(update={"num_export_shards": shards})
        # Attention DP can select a smaller group based on the checkpoint head count.
        if not worker.get("enable_attention_dp"):
            shards = fabric.shard_count(tp)
        elif role == "generation" and (not fabric.num_export_shards
                                       or tp % fabric.num_export_shards):
            raise ValueError(
                "num_export_shards must divide generation tensor_parallel_size")
        else:
            shards = fabric.num_export_shards
        worker["engram_config"] = runtime.model_copy(update={
            "fabric_sharing": fabric
        }).model_dump(exclude_none=True)


def extract_disagg_cfg(
        hostname: str = 'localhost',
        port: int = 8000,
        max_retries: int = 1,
        perf_metrics_max_requests: int = 0,
        return_perf_metrics: bool = False,
        perf_metrics_output_dir: Optional[str] = None,
        context_servers: Optional[dict] = None,
        generation_servers: Optional[dict] = None,
        conditional_disagg_config: Optional[dict] = None,
        bounded_replay_on_generation: bool = False,
        otlp_config: Optional[dict] = None,
        disagg_cluster: Optional[dict] = None,
        node_id: Optional[int] = None,
        schedule_style: Literal['context_first',
                                'generation_first'] = 'context_first',
        allow_request_chat_template: bool = False,
        gen_strip_message_history: bool = False,
        gen_tokids_ctxbytes: bool = False,
        num_workers: int = 1,
        disagg_coordinator_url: Optional[str] = None,
        server_keep_alive_timeout: int = 10,
        internal_request_auth_key: Optional[str] = None,
        conversation_affinity_header_for_subagents: Optional[str] = None,
        subagent_affinity_scope: Literal['context', 'both'] = 'context',
        output_length_prediction: Optional[OutputLengthPredictionConfig] = None,
        offload_generation_frontend: bool = False,
        offload_generation_frontend_bind_interface: Optional[str] = None,
        offload_generation_frontend_port: int = 18677,
        **kwargs: Any) -> DisaggServerConfig:
    context_servers = context_servers or {}
    generation_servers = generation_servers or {}
    internal_request_auth_key = _extract_internal_request_auth_key(
        internal_request_auth_key, context_servers, generation_servers)

    bounded_replay_on_generation = validate_config_bool(
        bounded_replay_on_generation, "bounded_replay_on_generation")
    inherited_args = {
        **kwargs, "bounded_replay_on_generation": bounded_replay_on_generation
    }

    # If parameters are specified outside the context_severs and generation_servers sections,
    # make sure they match
    # Also inherit the values from the top-level
    for key, value in inherited_args.items():
        for server_type, servers in [("context_servers", context_servers),
                                     ("generation_servers", generation_servers)
                                     ]:
            if key in servers:
                if servers[key] != value:
                    raise ValueError(
                        f"Parameter {key} is specified both in the top-level and in the {server_type} section, but with different values"
                    )
            else:
                # Inherit the value from the top-level
                servers[key] = value

    if context_servers.get("engram_config") or generation_servers.get(
            "engram_config"):
        _resolve_engram_sharing(context_servers, generation_servers)

    ctx_frontend_affinity = None
    ctx_num_frontends = context_servers.get("num_serve_frontends", 1)
    ctx_port_stride = context_servers.get("serve_frontend_affinity_port_stride")
    if ctx_num_frontends > 1 and ctx_port_stride is not None:
        ctx_frontend_affinity = (ctx_num_frontends, ctx_port_stride)

    server_configs = []
    disagg_cluster_config = None
    ctx_router_config = extract_router_config(context_servers)
    gen_router_config = extract_router_config(generation_servers)
    ctx_router_config.server_role = ServerRole.CONTEXT
    gen_router_config.server_role = ServerRole.GENERATION
    _check_pooled_router_args(ctx_router_config, gen_router_config,
                              output_length_prediction is not None)
    if gen_router_config.args.get("max_requests_per_server") is not None:
        # The pooled generation router fails a request that waits for a seat past
        # the context servers' KV transfer timeout. This is the fallback until the
        # context servers report their own value in /server_info.
        gen_router_config.args["kv_transfer_timeout_ms"] = (
            _ctx_kv_transfer_timeout_ms(context_servers))
    if disagg_cluster:
        disagg_cluster_config = extract_disagg_cluster_config(disagg_cluster)
    else:
        server_configs = extract_ctx_gen_cfgs(
            type="ctx", **context_servers) + extract_ctx_gen_cfgs(
                type="gen", **generation_servers)

    conditional_disagg_config = ConditionalDisaggConfig(
        **conditional_disagg_config) if conditional_disagg_config else None

    otlp_config = OtlpConfig(**otlp_config) if otlp_config else None

    config = DisaggServerConfig(
        server_configs=server_configs,
        hostname=hostname,
        port=port,
        ctx_router_config=ctx_router_config,
        gen_router_config=gen_router_config,
        conditional_disagg_config=conditional_disagg_config,
        bounded_replay_on_generation=bounded_replay_on_generation,
        otlp_config=otlp_config,
        max_retries=max_retries,
        perf_metrics_max_requests=perf_metrics_max_requests,
        return_perf_metrics=return_perf_metrics,
        perf_metrics_output_dir=perf_metrics_output_dir,
        disagg_cluster_config=disagg_cluster_config)
    if node_id is not None:
        node_id_space = 1 << DISAGG_NODE_ID_BITS
        if not 0 <= node_id < node_id_space:
            raise ValueError(
                f"node_id must be in range [0, {node_id_space}), got {node_id}")
        config.node_id = node_id
    if schedule_style:
        config.schedule_style = schedule_style
    config.allow_request_chat_template = validate_config_bool(
        allow_request_chat_template, "allow_request_chat_template")
    config.gen_strip_message_history = gen_strip_message_history
    config.gen_tokids_ctxbytes = gen_tokids_ctxbytes
    config.num_workers = num_workers
    config.disagg_coordinator_url = disagg_coordinator_url
    config.server_keep_alive_timeout = validate_config_non_negative_int(
        server_keep_alive_timeout, "server_keep_alive_timeout")
    config.internal_request_auth_key = internal_request_auth_key
    config.conversation_affinity_header_for_subagents = (
        conversation_affinity_header_for_subagents)
    if (conversation_affinity_header_for_subagents
            and internal_request_auth_key is None):
        raise ValueError("conversation_affinity_header_for_subagents requires "
                         "internal_request_auth_key")
    if subagent_affinity_scope not in ('context', 'both'):
        raise ValueError(
            "subagent_affinity_scope must be 'context' or 'both', got "
            f"{subagent_affinity_scope!r}")
    config.subagent_affinity_scope = subagent_affinity_scope
    config.ctx_frontend_affinity = ctx_frontend_affinity
    if output_length_prediction is not None:
        config.output_length_prediction = (
            OutputLengthPredictionConfig.model_validate(
                output_length_prediction))
        check_output_length_prediction_schedule(config)
    config.offload_generation_frontend = validate_config_bool(
        offload_generation_frontend, "offload_generation_frontend")
    config.offload_generation_frontend_bind_interface = (
        _validate_non_empty_str(offload_generation_frontend_bind_interface,
                                "offload_generation_frontend_bind_interface"))
    if (isinstance(offload_generation_frontend_port, bool)
            or not isinstance(offload_generation_frontend_port, int)
            or not (1 <= offload_generation_frontend_port <= 65535)):
        raise ValueError(
            "offload_generation_frontend_port must be an integer in [1, 65535]")
    config.offload_generation_frontend_port = offload_generation_frontend_port
    if config.offload_generation_frontend:
        if config.internal_request_auth_key is None:
            raise ValueError(
                "offload_generation_frontend requires internal_request_auth_key"
            )
        if config.disagg_coordinator_url is not None:
            raise ValueError(
                "offload_generation_frontend does not support disagg_coordinator_url"
            )
        gens = [sc for sc in config.server_configs if sc.type != "ctx"]
        if not gens:
            raise ValueError(
                "offload_generation_frontend requires static generation servers "
                "(dynamic disagg_cluster is unsupported)")
        if len(gens) != 1:
            raise ValueError(
                "offload_generation_frontend currently requires exactly one static "
                f"generation server, got {len(gens)}")
        ctx_addrs = {(_normalize_disagg_host(sc.hostname), sc.port)
                     for sc in config.server_configs
                     if sc.type == "ctx" and sc.hostname and sc.port is not None
                     }
        for idx, sc in enumerate(gens):
            if (_normalize_disagg_host(sc.hostname), sc.port) in ctx_addrs:
                raise ValueError(
                    "offload_generation_frontend does not support shared "
                    f"context/generation address {sc.hostname}:{sc.port} on gen {idx}"
                )
        if offload_generation_frontend_port + len(gens) - 1 > 65535:
            raise ValueError("offload_generation_frontend_port exceeds 65535")
        offload_ports = set(
            range(offload_generation_frontend_port,
                  offload_generation_frontend_port + len(gens)))
        reserved_coord_ports = {config.port}
        if offload_ports & reserved_coord_ports:
            raise ValueError(
                f"offload_generation_frontend_port range {sorted(offload_ports)} "
                f"collides with coordinator port(s) {sorted(reserved_coord_ports)}"
            )
        local_ctx_ports = {
            sc.port
            for sc in config.server_configs if sc.type == "ctx"
            and sc.port is not None and _is_loopback_disagg_host(sc.hostname)
        }
        if offload_ports & local_ctx_ports:
            raise ValueError(
                f"offload_generation_frontend_port range {sorted(offload_ports)} "
                f"collides with local loopback context port(s) "
                f"{sorted(local_ctx_ports)}")
        coord_host_norm = _normalize_disagg_host(config.hostname)
        local_gen_ports = {
            sc.port
            for sc in gens if sc.port is not None and (
                _is_loopback_disagg_host(sc.hostname) or
                (coord_host_norm
                 and _normalize_disagg_host(sc.hostname) == coord_host_norm))
        }
        if offload_ports & local_gen_ports:
            raise ValueError(
                f"offload_generation_frontend_port range {sorted(offload_ports)} "
                f"collides with co-located generation port(s) "
                f"{sorted(local_gen_ports)}")
        for idx, sc in enumerate(gens):
            if not sc.hostname or sc.port is None:
                raise ValueError(
                    f"offload_generation_frontend requires explicit urls on gen {idx}"
                )
            other = sc.other_args or {}
            orch = other.get("orchestrator_type")
            if orch in ("ray", "rpc"):
                raise ValueError(
                    f"offload_generation_frontend does not support orchestrator_type={orch!r}"
                )
            if other.get("serve_frontend_affinity_port_stride") is not None:
                raise ValueError(
                    "offload_generation_frontend does not support "
                    f"serve_frontend_affinity_port_stride on gen {idx}")
            nfe = other.get("num_serve_frontends", 1)
            npp = other.get("num_postprocess_workers", 0)
            if isinstance(nfe, bool) or not isinstance(nfe, int) or nfe <= 1:
                raise ValueError(
                    f"offload_generation_frontend requires num_serve_frontends > 1 on gen {idx}"
                )
            if isinstance(npp, bool) or not isinstance(npp, int) or npp <= 0:
                raise ValueError(
                    f"offload_generation_frontend requires num_postprocess_workers > 0 on gen {idx}"
                )
            if (other.get("enable_attention_dp") and os.environ.get(
                    "TRTLLM_PROXY_BATCH_REQUESTS", "0") == "1"):
                raise ValueError(
                    "offload_generation_frontend with enable_attention_dp is "
                    "incompatible with TRTLLM_PROXY_BATCH_REQUESTS=1; unset "
                    "TRTLLM_PROXY_BATCH_REQUESTS or set it to 0.")
    _warn_if_subagent_affinity_inactive(config)
    return config


def check_output_length_prediction_schedule(config: DisaggServerConfig) -> None:
    """Refuse output_length_prediction with schedule_style generation_first.

    Runs again in OpenAIDisaggregatedService, after the CLI / env override of schedule_style.
    """
    if (config.output_length_prediction is not None
            and config.schedule_style == "generation_first"):
        # The prediction needs the context phase's prompt length; a
        # generation_first request reaches its generation server without it.
        raise ValueError("output_length_prediction requires schedule_style "
                         "'context_first'")


def _warn_if_subagent_affinity_inactive(config: DisaggServerConfig) -> None:
    """Warn when the configured fleets do not support sub-agent affinity."""
    if not config.conversation_affinity_header_for_subagents:
        return

    # Conditional disaggregation uses a KV-cache-aware generation router.
    if (config.subagent_affinity_scope == 'both'
            and config.conditional_disagg_config is not None):
        logging.warning(
            "subagent_affinity_scope='both' is unsupported with conditional "
            "disaggregation: conditional disagg requires a KV-cache-aware "
            "generation router, which conflicts with the 'conversation' router "
            "that gen-side sub-agent affinity needs. Gen-side sub-agent affinity "
            "will not take effect; use subagent_affinity_scope='context'.")

    def _router_type(router_config: Optional[RouterConfig]) -> Optional[str]:
        return router_config.type if router_config is not None else None

    relevant = [("context", _router_type(config.ctx_router_config))]
    if config.subagent_affinity_scope == 'both':
        relevant.append(("generation", _router_type(config.gen_router_config)))

    # Match create_router()'s case-insensitive type resolution.
    non_conversation = [
        fleet for fleet, rtype in relevant
        if (rtype or "").lower() != "conversation"
    ]
    if non_conversation:
        logging.warning(
            "conversation_affinity_header_for_subagents="
            f"{config.conversation_affinity_header_for_subagents!r} with "
            f"subagent_affinity_scope={config.subagent_affinity_scope!r} requires "
            "the 'conversation' router on the "
            f"{', '.join(non_conversation)} fleet(s), but they use a different "
            "router type; sub-agent instance affinity will be inactive there.")


def _ctx_kv_transfer_timeout_ms(context_servers: dict) -> Optional[int]:
    """``context_servers.cache_transceiver_config.kv_transfer_timeout_ms``, else its default.

    The pooled generation router prefers the value the context servers report in
    ``/server_info`` (their own ``--config``); this one applies until they do.
    """
    cfg = context_servers.get("cache_transceiver_config") or {}
    if "kv_transfer_timeout_ms" in cfg:
        return cfg["kv_transfer_timeout_ms"]
    from .llm_args import CacheTransceiverConfig
    return CacheTransceiverConfig.model_fields["kv_transfer_timeout_ms"].default


def extract_ctx_gen_cfgs(type: Literal['ctx', 'gen'],
                         num_instances: int = 1,
                         urls: Optional[List[str]] = None,
                         **kwargs: Any) -> List[CtxGenServerConfig]:

    hostnames = []
    ports = []
    if urls:
        for url in urls:
            hostname, port_str = url.split(':')
            port = int(port_str)
            hostnames.append(hostname)
            ports.append(port)

        if len(hostnames) != num_instances:
            raise ValueError(
                f"Number of hostnames ({len(hostnames)}) should be equal to the number of instances ({num_instances})"
            )

        if len(ports) != num_instances:
            raise ValueError(
                f"Number of ports ({len(ports)}) should be equal to the number of instances ({num_instances})"
            )

    else:
        hostnames = [None] * num_instances
        ports = [None] * num_instances

    # Compute the number of ranks per instance
    instance_num_ranks = kwargs.get('tensor_parallel_size', 1) * kwargs.get(
        'pipeline_parallel_size', 1) * kwargs.get('context_parallel_size', 1)

    cfgs = []
    for hostname, port in zip(hostnames, ports):
        cfgs.append(
            CtxGenServerConfig(type=type,
                               hostname=hostname,
                               port=port,
                               instance_num_ranks=instance_num_ranks,
                               other_args=kwargs))
    return cfgs


BUILTIN_ROUTER_TYPES: frozenset[str] = frozenset(
    {"round_robin", "load_balancing", "kv_cache_aware", "conversation"})


def _is_builtin_router(router_config: Optional[RouterConfig]) -> bool:
    router_type = router_config.type if router_config is not None else None
    return isinstance(
        router_type,
        str) and router_type.strip().lower() in BUILTIN_ROUTER_TYPES


def _check_pooled_router_args(ctx_router_config: Optional[RouterConfig],
                              gen_router_config: Optional[RouterConfig],
                              predicts_output_length: bool) -> None:
    """Validate the pooled generation dispatch options of both routers.

    For every router type, `max_queue_wait_s` is a generation router option
    that needs `max_requests_per_server`. A built-in router also gets the
    `queue_order` rules, and its null options and default `queue_order` are
    dropped. A custom router plugin gets its arguments as written.
    """
    # Imported here: seat_pool pulls in the executor request types.
    from tensorrt_llm.serve.seat_pool import (ORDER_PRIORITY,
                                              ORDER_SHORTEST_PREVIOUS_TURN,
                                              POOLED_DISPATCH_OPTIONS,
                                              QUEUE_ORDERS, is_positive_number)

    for role, config in (("context_servers", ctx_router_config),
                         ("generation_servers", gen_router_config)):
        args = config.args if config is not None else {}
        builtin = _is_builtin_router(config)
        if builtin:
            for pooled_key in POOLED_DISPATCH_OPTIONS[1:]:
                if pooled_key in args and args[pooled_key] is None:
                    del args[pooled_key]
            order = args.get("queue_order")
            if order is not None and (not isinstance(order, str)
                                      or order.lower() not in QUEUE_ORDERS):
                raise ValueError(f"{role}.router.queue_order={order!r} must "
                                 f"be one of {', '.join(QUEUE_ORDERS)}")
            if order is not None and order.lower() == ORDER_PRIORITY:
                del args["queue_order"]
            elif order is not None:
                args["queue_order"] = order.lower()
        for pooled_key in (POOLED_DISPATCH_OPTIONS[1:] if builtin else
                           ("max_queue_wait_s", )):
            if args.get(pooled_key) is None:
                continue
            if role == "context_servers":
                raise ValueError(
                    f"context_servers.router.{pooled_key} is a generation "
                    "router option (pooled generation dispatch); remove it, or "
                    "set it on generation_servers.router together with "
                    "max_requests_per_server")
            if args.get("max_requests_per_server") is None:
                raise ValueError(f"generation_servers.router.{pooled_key} "
                                 "needs max_requests_per_server")
    gen_args = gen_router_config.args if gen_router_config is not None else {}
    if not _is_builtin_router(gen_router_config):
        return
    max_queue_wait_s = gen_args.get("max_queue_wait_s")
    if max_queue_wait_s is not None and not is_positive_number(
            max_queue_wait_s):
        raise ValueError(
            f"generation_servers.router.max_queue_wait_s={max_queue_wait_s!r} "
            "must be a positive number")
    if gen_args.get("queue_order") == ORDER_SHORTEST_PREVIOUS_TURN:
        if max_queue_wait_s is None:
            raise ValueError(
                "generation_servers.router.queue_order shortest_previous_turn "
                "needs max_queue_wait_s, which bounds the wait of a "
                "conversation whose previous turn was long")
        if predicts_output_length:
            raise ValueError(
                "generation_servers.router.queue_order: shortest_previous_turn "
                "ignores the request priority that output_length_prediction "
                "sets; remove one of them")


def extract_router_config(server_cfg: dict) -> RouterConfig:

    args = server_cfg.pop("router", {})
    raw_router_type = args.pop("type", RouterConfig.type)
    # Match built-in router names case-insensitively (ignoring surrounding whitespace,
    # matching ``create_router``) while preserving spelling for custom plugin paths
    # (e.g. ``pkg.mod:MyRouter``).
    router_type_lower = raw_router_type.strip().lower() if isinstance(
        raw_router_type, str) else raw_router_type
    router_type = (router_type_lower if router_type_lower
                   in BUILTIN_ROUTER_TYPES else raw_router_type)

    if router_type_lower == "kv_cache_aware":
        # The cache-aware router loads the servers' tokenizer and prompt renderer
        # the way they do: from their model, at its revision, in their checkpoint
        # format.
        server_args = {
            "model_path": server_cfg.get("model"),
            "revision": server_cfg.get("revision",
                                       server_cfg.get("hf_revision")),
            "checkpoint_format": server_cfg.get("checkpoint_format"),
        }
        for key, value in server_args.items():
            if value is not None:
                args.setdefault(key, value)

    if router_type_lower in BUILTIN_ROUTER_TYPES:
        # Built-in routers consume server-level batching / tokenization defaults.
        # ConversationRouter only uses enable_tokenization_cache (batching knobs
        # are no-ops there). Custom routers receive only explicit router args.
        extract_keys = (
            ["enable_tokenization_cache"]
            if router_type_lower == "conversation" else
            ["max_batch_size", "max_num_tokens", "enable_tokenization_cache"])
        for key in extract_keys:
            if key in server_cfg:
                args[key] = server_cfg[key]

        # tokens_per_block lives under kv_cache_config; built-in cache-aware /
        # conversation routers must use the same block size as the worker or
        # block hashes never match. Carry the explicit server value over unless
        # the router block already set it.
        kv_cache_config = server_cfg.get("kv_cache_config") or {}
        if "tokens_per_block" not in args and "tokens_per_block" in kv_cache_config:
            args["tokens_per_block"] = kv_cache_config["tokens_per_block"]

    return RouterConfig(type=router_type, args=args)


def get_server_configs_dict(
        server_configs: List[CtxGenServerConfig]) -> Tuple[int, dict]:

    num_workers = 0
    server_dict = {}

    # check for duplicate server configs
    for cfg in server_configs:
        url = (cfg.hostname, cfg.port)
        if url in server_dict:
            cfg_prev = server_dict[url]
            if cfg_prev.type == cfg.type:
                raise ValueError(
                    f"Duplicated {cfg.type} server config for {url}")
            # mixed server, config should be the same
            if cfg_prev.other_args != cfg.other_args:
                raise ValueError(
                    f"Server config for {url} has different args:\n{cfg_prev.other_args}\n{cfg.other_args}"
                )
        else:
            server_dict[url] = cfg
            num_workers += cfg.instance_num_ranks

    return num_workers, server_dict


def extract_disagg_cluster_config(
        cluster_config_dict: Dict[str, Any],
        cluster_uri: Optional[str] = None) -> DisaggClusterConfig:
    """
    Build the DisaggClusterConfig from the cluster_config_dict.
    Use the default value of DisaggClusterConfig and MinimalInstances if the corresponding fields are not provided.
    If cluster_uri is provided, it will override the cluster_uri in the cluster_config_dict.
    """
    # Never write into the caller's mapping (it is nested in the user's YAML);
    # replace minimal_instances on this copy only.
    cluster_config_dict = dict(cluster_config_dict)

    def update_dataclass(obj, data_dict: Dict[str, Any]):
        for key, value in data_dict.items():
            if key not in obj.__dataclass_fields__:
                raise KeyError(
                    f"Key {key} not found in {obj.__class__.__name__}")
            if value is not None:
                setattr(obj, key, value)
        return obj

    cluster_config_dict["minimal_instances"] = update_dataclass(
        MinimalInstances(), cluster_config_dict.get("minimal_instances", {}))
    cluster_config = update_dataclass(
        DisaggClusterConfig(cluster_uri or cluster_config_dict["cluster_uri"]),
        cluster_config_dict,
    )
    cluster_config.validate_etcd_options()
    return cluster_config


def split_world_comm(
        server_configs: List[CtxGenServerConfig]) -> Tuple[bool, int, Comm]:

    # Check that MPI_COMM_WORLD size is compatible with the number of workers
    global_size = global_mpi_size()
    global_rank = global_mpi_rank()

    [num_workers, server_dict] = get_server_configs_dict(server_configs)
    assert global_size == num_workers, f"global_size ({global_size}) should be equal to the number of distinct workers ({num_workers})"

    # Identify the leader ranks and the instance idx for each rank
    is_leader = False
    offset = 0
    instance_idx = 0
    instance_sub_rank = 0
    for idx, cfg in enumerate(server_configs):
        if (cfg.hostname, cfg.port) not in server_dict:
            continue
        server_dict.pop((cfg.hostname, cfg.port))
        if global_rank >= offset and global_rank < offset + cfg.instance_num_ranks:
            instance_idx = idx
            instance_sub_rank = global_rank - offset
            # The first rank in each instance is the leader
            if global_rank == offset:
                is_leader = True
        offset += cfg.instance_num_ranks

    # Split MPI_COMM_WORLD into sub-communicators based on rank_instance_idx
    sub_comm = COMM_WORLD.Split(color=instance_idx, key=instance_sub_rank)
    sub_rank = sub_comm.Get_rank()
    if sub_rank != instance_sub_rank:
        raise RuntimeError(
            f"Expected sub_rank {sub_rank} to be equal to instance_sub_rank {instance_sub_rank}"
        )

    sub_comm.Barrier()

    logging.info(
        f"global_rank: {global_rank}, instance_idx: {instance_idx}, sub_rank: {sub_rank}, is_leader: {is_leader}"
    )

    return is_leader, instance_idx, pkl5.Intracomm(sub_comm)


def parse_metadata_server_config_file(
    metadata_server_config_file: Optional[str]
) -> Optional[MetadataServerConfig]:
    if metadata_server_config_file is None:
        return None

    with open(metadata_server_config_file, 'r') as file:
        config = yaml.safe_load(file)
        return MetadataServerConfig(**config)


def disagg_process_id_space() -> int:
    """Number of distinct process_id slots in the snowflake id (2^bits)."""
    return 1 << DISAGG_PROCESS_ID_BITS


def worker_local_process_id() -> int:
    """Return this fleet worker's process index.

    The fleet launcher sets ``TRTLLM_DISAGG_WORKER_PROCESS_ID`` to a distinct
    value per process. A standalone disaggregated server defaults to 0.
    """
    process_id = int(os.environ.get("TRTLLM_DISAGG_WORKER_PROCESS_ID", "0"))
    process_id_space = disagg_process_id_space()
    if not 0 <= process_id < process_id_space:
        raise ValueError(
            "TRTLLM_DISAGG_WORKER_PROCESS_ID must be between 0 and "
            f"{process_id_space - 1}, got {process_id}")
    return process_id
