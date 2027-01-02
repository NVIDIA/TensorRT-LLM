# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

import pytest
import yaml

from tensorrt_llm import disaggregated_params
from tensorrt_llm.disaggregated_params import (MIN_GLOBAL_ID,
                                               get_global_disagg_request_id,
                                               get_local_request_id)
from tensorrt_llm.llmapi import disagg_utils

# isort: off
from tensorrt_llm.llmapi.disagg_utils import (
    CtxGenServerConfig, DisaggServerConfig, disagg_process_id_space,
    extract_ctx_gen_cfgs, extract_router_config, extract_disagg_cfg,
    get_ctx_gen_server_addrs, get_server_configs_dict, parse_disagg_config_file,
    worker_local_process_id)
# isort: on

pytestmark = pytest.mark.cpu_only


def get_yaml_config():
    config = {
        "hostname": "test_host",
        "port": 9000,
        "context_servers": {
            "max_batch_size": 1,
            "num_instances": 2,
            "urls": ["host1:8001", "host2:8002"],
            "tensor_parallel_size": 2,
            "pipeline_parallel_size": 1,
        },
        "generation_servers": {
            "router": {
                "type": "load_balancing",
                "use_tokens": False,
            },
            "max_batch_size": 1,
            "num_instances": 1,
            "urls": ["host3:8003"],
            "tensor_parallel_size": 1,
            "pipeline_parallel_size": 1,
        },
    }
    return config


def get_yaml_config_with_disagg_cluster():
    config = {
        "hostname": "test_host",
        "port": 9000,
        "context_servers": {
            "max_batch_size": 1,
            "tensor_parallel_size": 2,
            "pipeline_parallel_size": 1,
        },
        "generation_servers": {
            "router": {
                "type": "load_balancing",
                "use_tokens": False,
            },
            "max_batch_size": 1,
            "tensor_parallel_size": 1,
            "pipeline_parallel_size": 1,
        },
        "disagg_cluster": {
            "cluster_uri": "http://test_host:9000",
            "cluster_name": "test_cluster",
            "minimal_instances": {
                "context_servers": 2,
                "generation_servers": 2,
            },
            "heartbeat_interval_sec": 1,
            "inactive_timeout_sec": 2,
        },
    }
    return config


@pytest.fixture
def sample_yaml_config(request):
    if request.param == "disagg_cluster":
        config = get_yaml_config_with_disagg_cluster()
    else:
        config = get_yaml_config()
    return config


@pytest.fixture
def sample_yaml_file(sample_yaml_config, tmp_path):
    config = sample_yaml_config

    yaml_file = tmp_path / "test_config.yaml"
    with open(yaml_file, "w") as f:
        yaml.dump(config, f)
    return yaml_file


def verify_disagg_config(config: DisaggServerConfig,
                         sample_yaml_config: str = ""):
    assert config.hostname == "test_host"
    assert config.port == 9000
    assert config.ctx_router_config.type == "round_robin"
    assert config.gen_router_config.type == "load_balancing"
    if sample_yaml_config == "":
        assert len(config.server_configs) == 3


@pytest.mark.parametrize("sample_yaml_config", ["disagg_cluster", ""],
                         indirect=True)
def test_parse_disagg_config_file(sample_yaml_file, sample_yaml_config):
    config = parse_disagg_config_file(sample_yaml_file)
    assert isinstance(config, DisaggServerConfig)
    verify_disagg_config(config, sample_yaml_config)


@pytest.mark.parametrize("sample_yaml_config", ["disagg_cluster", ""],
                         indirect=True)
def test_extract_disagg_cfg(sample_yaml_config):
    sample_yaml_config.update({
        "gen_tokids_ctxbytes":
        True,
        "num_workers":
        4,
        "disagg_coordinator_url":
        "http://coordinator:7999",
    })
    config = extract_disagg_cfg(**sample_yaml_config)
    assert isinstance(config, DisaggServerConfig)
    verify_disagg_config(config, sample_yaml_config)
    assert config.gen_tokids_ctxbytes is True
    assert config.num_workers == 4
    assert config.disagg_coordinator_url == "http://coordinator:7999"


def test_bounded_replay_on_generation_reaches_both_workers():
    config = extract_disagg_cfg(**get_yaml_config(),
                                bounded_replay_on_generation=True)

    assert config.bounded_replay_on_generation is True
    assert {
        server.other_args["bounded_replay_on_generation"]
        for server in config.server_configs
    } == {True}
    assert config.conditional_disagg_config is None


@pytest.mark.parametrize("ctx_frontends, expected", [
    ({
        "num_serve_frontends": 8,
        "serve_frontend_affinity_port_stride": 10
    }, (8, 10)),
    ({
        "num_serve_frontends": 8
    }, None),
    ({
        "num_serve_frontends": 1,
        "serve_frontend_affinity_port_stride": 10
    }, None),
])
def test_extract_disagg_cfg_ctx_frontend_affinity(ctx_frontends, expected):
    config = get_yaml_config()
    config["context_servers"].update(ctx_frontends)
    assert extract_disagg_cfg(**config).ctx_frontend_affinity == expected


def test_disaggregated_mpi_worker_rejects_ctx_frontend_affinity(tmp_path):
    from click.testing import CliRunner

    from tensorrt_llm.commands import serve

    config = get_yaml_config()
    config["context_servers"].update({
        "num_serve_frontends": 8,
        "serve_frontend_affinity_port_stride": 10
    })
    config_file = tmp_path / "disagg.yaml"
    config_file.write_text(yaml.safe_dump(config))

    result = CliRunner().invoke(serve.disaggregated_mpi_worker,
                                ["-c", str(config_file), "--no-telemetry"])

    assert isinstance(result.exception, ValueError)
    assert "one serving frontend per server" in str(result.exception)


def test_extract_disagg_metrics_controls():
    yaml_config = get_yaml_config()
    yaml_config["context_servers"]["return_perf_metrics"] = False
    yaml_config["generation_servers"]["return_perf_metrics"] = False
    config = extract_disagg_cfg(
        **yaml_config,
        return_perf_metrics=True,
        perf_metrics_output_dir="/tmp/perf",
    )

    assert config.return_perf_metrics is True
    assert config.perf_metrics_output_dir == "/tmp/perf"
    assert all("perf_metrics_output_dir" not in server.other_args
               for server in config.server_configs)


@pytest.mark.parametrize("node_id", [-1, 256])
def test_extract_disagg_cfg_rejects_out_of_range_node_id(node_id):
    with pytest.raises(ValueError, match="node_id must be in range"):
        extract_disagg_cfg(node_id=node_id)


def test_server_keep_alive_timeout(tmp_path):
    # Absent key keeps the historical 10s default.
    assert extract_disagg_cfg(
        **get_yaml_config()).server_keep_alive_timeout == 10

    # A top-level override reaches the config...
    cfg = get_yaml_config()
    cfg["server_keep_alive_timeout"] = 3600
    assert extract_disagg_cfg(**cfg).server_keep_alive_timeout == 3600

    # ...and survives the YAML file parser.
    yaml_file = tmp_path / "keep_alive_config.yaml"
    with open(yaml_file, "w") as f:
        yaml.dump(cfg, f)
    assert parse_disagg_config_file(yaml_file).server_keep_alive_timeout == 3600

    # Zero is valid.
    cfg["server_keep_alive_timeout"] = 0
    assert extract_disagg_cfg(**cfg).server_keep_alive_timeout == 0


@pytest.mark.parametrize("value", [None, "10", 10.0, True, False, -1])
def test_server_keep_alive_timeout_rejects_invalid_values(value):
    cfg = get_yaml_config()
    cfg["server_keep_alive_timeout"] = value
    with pytest.raises(
            ValueError,
            match="server_keep_alive_timeout must be a non-negative integer"):
        extract_disagg_cfg(**cfg)


@pytest.mark.parametrize("sample_yaml_config", [""], indirect=True)
def test_extract_disagg_cfg_internal_request_auth_key(sample_yaml_config):
    sample_yaml_config["internal_request_auth_key"] = "test-secret"

    config = extract_disagg_cfg(**sample_yaml_config)

    assert config.internal_request_auth_key == "test-secret"
    assert "internal_request_auth_key" not in config.server_configs[
        0].other_args


@pytest.mark.parametrize("sample_yaml_config", [""], indirect=True)
def test_extract_disagg_cfg_accepts_matching_section_auth_keys(
        sample_yaml_config):
    sample_yaml_config["context_servers"][
        "internal_request_auth_key"] = "test-secret"
    sample_yaml_config["generation_servers"][
        "internal_request_auth_key"] = "test-secret"

    config = extract_disagg_cfg(**sample_yaml_config)

    assert config.internal_request_auth_key == "test-secret"
    assert "internal_request_auth_key" not in config.server_configs[
        0].other_args


@pytest.mark.parametrize("sample_yaml_config", [""], indirect=True)
def test_extract_disagg_cfg_rejects_mismatched_section_auth_keys(
        sample_yaml_config):
    sample_yaml_config["context_servers"][
        "internal_request_auth_key"] = "ctx-secret"
    sample_yaml_config["generation_servers"][
        "internal_request_auth_key"] = "gen-secret"

    with pytest.raises(ValueError, match="must match"):
        extract_disagg_cfg(**sample_yaml_config)


def test_extract_disagg_cfg_rejects_invalid_internal_request_auth_key():
    with pytest.raises(
            ValueError,
            match="internal_request_auth_key must be a non-empty string"):
        extract_disagg_cfg(internal_request_auth_key="")


def test_extract_disagg_cfg_rejects_non_string_internal_request_auth_key():
    with pytest.raises(
            ValueError,
            match="internal_request_auth_key must be a non-empty string"):
        extract_disagg_cfg(internal_request_auth_key=123)


def test_extract_ctx_gen_cfgs():
    configs = extract_ctx_gen_cfgs(
        type="ctx",
        num_instances=2,
        urls=["host1:8001", "host2:8002"],
        tensor_parallel_size=2,
        pipeline_parallel_size=1,
    )
    assert len(configs) == 2
    assert configs[0].hostname == "host1"
    assert configs[0].port == 8001
    assert configs[0].instance_num_ranks == 2


@pytest.mark.parametrize("server_type", ["ctx", "gen"])
@pytest.mark.parametrize("address,hostname", [
    ("127.0.0.1:8000", "127.0.0.1"),
    ("worker.example:8000", "worker.example"),
    ("[::1]:8000", "::1"),
    ("[2001:db8::10]:8000", "2001:db8::10"),
    ("[fe80::1%eth0]:8000", "fe80::1%eth0"),
])
def test_ctx_gen_server_address_round_trip(server_type, address, hostname):
    configs = extract_ctx_gen_cfgs(type=server_type, urls=[address])

    assert configs[0].hostname == hostname
    assert configs[0].port == 8000
    context_addresses, generation_addresses = get_ctx_gen_server_addrs(configs)
    addresses = context_addresses if server_type == "ctx" else generation_addresses
    assert addresses == [address]


def test_ctx_gen_server_address_formats_existing_ipv6_config():
    configs = [
        CtxGenServerConfig(type="ctx", hostname="::1", port=8000),
        CtxGenServerConfig(type="gen", hostname="::1", port=8001),
    ]

    assert get_ctx_gen_server_addrs(configs) == (["[::1]:8000"], ["[::1]:8001"])


@pytest.mark.parametrize("address", [
    "::1:8000",
    "http://worker:8000",
    "[::1]",
    "worker:not-a-port",
    "[::1:8000",
    "[[::1]]:8000",
    "[[::1]:8000",
    "[::1]]:8000",
    "[worker.example]:8000",
    "[127.0.0.1]:8000",
    "[2001:db8::zz]:8000",
    "[fe80::1%]:8000",
    "worker:8000:extra",
])
def test_ctx_gen_server_address_rejects_invalid_input(address):
    with pytest.raises(ValueError) as exc_info:
        extract_ctx_gen_cfgs(type="ctx", urls=[address])
    assert repr(address) in str(exc_info.value)
    assert "expected host:port or [addr]:port" in str(exc_info.value)


@pytest.mark.parametrize("sample_yaml_config", [""], indirect=True)
def test_extract_router_config(sample_yaml_config):
    ctx_server_config = sample_yaml_config["context_servers"]
    gen_server_config = sample_yaml_config["generation_servers"]
    ctx_router_config = extract_router_config(ctx_server_config)
    gen_router_config = extract_router_config(gen_server_config)
    assert ctx_router_config.type == "round_robin"  # use default
    assert gen_router_config.type == "load_balancing"
    assert gen_router_config.args["use_tokens"] == False
    assert gen_router_config.args["max_batch_size"] == 1
    assert "max_num_tokens" not in gen_router_config.args


def test_extract_router_config_propagates_tokens_per_block():
    # tokens_per_block lives under kv_cache_config and must reach the router so
    # block hashes match the worker's KV cache.
    cfg = {
        "router": {
            "type": "kv_cache_aware"
        },
        "max_batch_size": 8,
        "kv_cache_config": {
            "tokens_per_block": 128
        },
    }
    router_config = extract_router_config(cfg)
    assert router_config.args["tokens_per_block"] == 128

    # An explicit router-level value is not overwritten.
    cfg2 = {
        "router": {
            "type": "kv_cache_aware",
            "tokens_per_block": 64
        },
        "kv_cache_config": {
            "tokens_per_block": 128
        },
    }
    assert extract_router_config(cfg2).args["tokens_per_block"] == 64

    # No kv_cache_config -> nothing propagated.
    assert "tokens_per_block" not in extract_router_config({
        "router": {
            "type": "kv_cache_aware"
        }
    }).args


def test_extract_router_config_propagates_kv_model_path() -> None:
    cfg = {
        "model": "/models/gpt-oss-checkpoint",
        "router": {
            "type": "kv_cache_aware"
        },
    }
    router_config = extract_router_config(cfg)
    assert router_config.args["model_path"] == "/models/gpt-oss-checkpoint"


@pytest.mark.parametrize("router_type", ["kv_cache_aware", "KV_CACHE_AWARE"])
@pytest.mark.parametrize("revision_key", ["revision", "hf_revision"])
def test_extract_router_config_propagates_kv_checkpoint(router_type,
                                                        revision_key) -> None:
    """A cache-aware router, however its type is spelled, reads the servers' checkpoint."""
    cfg = {
        "model": "mistralai/Mistral-Native",
        revision_key: "0123abcd",
        "checkpoint_format": "mistral",
        "router": {
            "type": router_type
        },
    }
    router_config = extract_router_config(cfg)
    assert router_config.type == "kv_cache_aware"
    assert router_config.args == {
        "model_path": "mistralai/Mistral-Native",
        "revision": "0123abcd",
        "checkpoint_format": "mistral",
    }

    # An explicit router value wins; other router types do not tokenize.
    cfg["router"] = {"type": router_type, "checkpoint_format": "HF"}
    assert extract_router_config(cfg).args["checkpoint_format"] == "HF"
    cfg["router"] = {"type": "load_balancing"}
    assert extract_router_config(cfg).args == {}
    assert extract_router_config({"router": {"type": router_type}}).args == {}


def test_extract_disagg_cfg_gives_the_top_level_checkpoint_format_to_kv_routers(
) -> None:
    config = extract_disagg_cfg(
        checkpoint_format="mistral_large_3",
        context_servers={
            "num_instances": 1,
            "urls": ["localhost:8001"],
            "router": {
                "type": "kv_cache_aware"
            },
        },
        generation_servers={
            "num_instances": 1,
            "urls": ["localhost:8002"],
        },
    )
    assert config.ctx_router_config.args[
        "checkpoint_format"] == "mistral_large_3"
    assert "checkpoint_format" not in config.gen_router_config.args


def test_get_server_configs_dict():
    server_configs = [
        CtxGenServerConfig(type="ctx",
                           hostname="host1",
                           port=8001,
                           instance_num_ranks=2),
        CtxGenServerConfig(type="gen",
                           hostname="host2",
                           port=8002,
                           instance_num_ranks=1),
    ]
    num_workers, server_dict = get_server_configs_dict(server_configs)
    assert num_workers == 3
    assert len(server_dict) == 2
    assert ("host1", 8001) in server_dict
    assert ("host2", 8002) in server_dict


def test_request_id_helpers_are_reexported() -> None:
    assert disagg_utils.get_global_disagg_request_id is get_global_disagg_request_id
    assert disagg_utils.get_local_request_id is get_local_request_id


# test get_global_disagg_request_id
@pytest.mark.parametrize("multithread", [True, False],
                         ids=["multithread", "singlethread"])
def test_get_global_disagg_request_id(multithread):
    iter = 10000
    # (node_id, process_id) pairs — the pair uniquely identifies a fleet worker.
    # Mix of distinct nodes and distinct processes on the same node.
    worker_ids = [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (3, 5), (7, 2),
                  (10, 0), (10, 3), (255, 63)]
    thread_num = len(worker_ids)

    def get_ids(worker_ids):
        all_ids = [[] for _ in range(len(worker_ids))]
        for i in range(iter):
            if i % (4000 // thread_num) == 0:
                time.sleep(0.001)
            for j, (node_id, process_id) in enumerate(worker_ids):
                all_ids[j].append(
                    get_global_disagg_request_id(node_id, process_id))
        return all_ids

    if multithread:
        with ThreadPoolExecutor(max_workers=len(worker_ids)) as executor:
            all_worker_ids = [
                ids[0]
                for ids in executor.map(get_ids, [[w] for w in worker_ids])
            ]
    else:
        all_worker_ids = get_ids(worker_ids)

    all_ids = set(i for ids in all_worker_ids for i in ids)
    # Each (node_id, process_id) worker's ids must be globally unique across all.
    assert len(all_ids) == iter * len(worker_ids)
    assert all(id >= MIN_GLOBAL_ID and id < ((1 << 63) - 1) for id in all_ids)


@pytest.mark.parametrize("concurrent", [False, True])
def test_global_disagg_ids_do_not_repeat_when_millisecond_counter_wraps(
        monkeypatch: pytest.MonkeyPatch, concurrent: bool) -> None:
    """Cross two counter windows while every clock observation returns the same millisecond."""
    monkeypatch.setattr(disaggregated_params.time, "monotonic", lambda: 100.0)
    monkeypatch.setattr(disaggregated_params,
                        "_global_disagg_request_id_counter", 0)
    monkeypatch.setattr(disaggregated_params,
                        "_global_disagg_request_id_timestamp_ms", -1)
    count = 2 * (1 << disaggregated_params.DISAGG_COUNTER_BITS) + 1

    def allocate(_: int) -> int:
        """Use the same real node/process namespace from every caller."""
        return get_global_disagg_request_id(1, 2)

    if concurrent:
        with ThreadPoolExecutor(max_workers=4) as pool:
            identities = list(pool.map(allocate, range(count)))
    else:
        identities = [allocate(index) for index in range(count)]
    assert len(identities) == count
    assert len(set(identities)) == count
    assert all(MIN_GLOBAL_ID <= value < (1 << 63) - 1 for value in identities)
    # Logical time can lead the physical clock after a burst. A subsequent
    # observation must not reuse the ID of work that is still active/retained.
    monkeypatch.setattr(disaggregated_params.time, "monotonic", lambda: 100.001)
    assert allocate(count) not in identities


def test_global_disagg_id_space_exhaustion_does_not_wrap(
    monkeypatch: pytest.MonkeyPatch, ) -> None:
    """Reject exhaustion instead of reusing an identity still held by old work."""
    monkeypatch.setattr(disaggregated_params.time, "monotonic", lambda: 0.0)
    monkeypatch.setattr(disaggregated_params,
                        "_global_disagg_request_id_counter", 0)
    monkeypatch.setattr(disaggregated_params,
                        "_global_disagg_request_id_timestamp_ms",
                        (1 << disaggregated_params.DISAGG_TIMESTAMP_BITS) - 1)
    with pytest.raises(RuntimeError, match="identity space is exhausted"):
        get_global_disagg_request_id(0, 0)


def test_get_global_disagg_request_id_range_validation():
    # node_id: 8 bits [0,256); process_id: 6 bits [0,64).
    with pytest.raises(ValueError):
        get_global_disagg_request_id(256, 0)
    with pytest.raises(ValueError):
        get_global_disagg_request_id(0, 64)
    # valid extremes
    assert get_global_disagg_request_id(255, 63) >= MIN_GLOBAL_ID
    assert get_global_disagg_request_id(0, 0) >= MIN_GLOBAL_ID


def test_worker_local_process_id_range_validation(monkeypatch):
    process_id_space = disagg_process_id_space()
    monkeypatch.setenv("TRTLLM_DISAGG_WORKER_PROCESS_ID",
                       str(process_id_space - 1))
    assert worker_local_process_id() == process_id_space - 1

    monkeypatch.setenv("TRTLLM_DISAGG_WORKER_PROCESS_ID", str(process_id_space))
    with pytest.raises(ValueError):
        worker_local_process_id()


def test_get_local_request_id():
    last_id = MIN_GLOBAL_ID - 100
    ids = set()
    for i in range(1000):
        last_id = get_local_request_id(last_id)
        assert last_id >= 0
        assert last_id < MIN_GLOBAL_ID
        ids.add(last_id)
    assert len(ids) == 1000
    assert min(ids) == 0
    assert max(ids) == MIN_GLOBAL_ID - 1
    assert max(ids) - min(ids) == MIN_GLOBAL_ID - 1


def _yaml_config_with_conversation_routers():
    """Configure conversation routing on both fleets for sub-agent affinity."""
    config = get_yaml_config()
    config["context_servers"]["router"] = {"type": "conversation"}
    config["generation_servers"]["router"] = {"type": "conversation"}
    return config


def test_subagent_affinity_scope_defaults_to_context():
    config = extract_disagg_cfg(**get_yaml_config())
    assert config.subagent_affinity_scope == "context"
    assert config.conversation_affinity_header_for_subagents is None


def test_subagent_affinity_scope_rejects_invalid_value():
    with pytest.raises(ValueError, match="subagent_affinity_scope"):
        extract_disagg_cfg(**get_yaml_config(),
                           subagent_affinity_scope="everything")


def test_subagent_affinity_requires_key_at_config_load() -> None:
    with pytest.raises(ValueError, match="requires internal_request_auth_key"):
        extract_disagg_cfg(
            **get_yaml_config(),
            conversation_affinity_header_for_subagents="x-parent-id")


@pytest.mark.parametrize("key_location",
                         ["top_level", "context_servers", "generation_servers"])
def test_subagent_affinity_accepts_resolved_key(key_location: str) -> None:
    config = get_yaml_config()
    config["conversation_affinity_header_for_subagents"] = "x-parent-id"
    key_config = config if key_location == "top_level" else config[key_location]
    key_config["internal_request_auth_key"] = "secret"

    assert extract_disagg_cfg(**config).internal_request_auth_key == "secret"


def test_subagent_affinity_warns_when_ctx_router_not_conversation(caplog):
    # Default ctx router is round_robin, not conversation -> instance affinity
    # for "context" scope is inactive; expect a startup warning.
    with caplog.at_level(logging.WARNING):
        config = extract_disagg_cfg(
            **get_yaml_config(),
            conversation_affinity_header_for_subagents=
            "X-Dynamo-Parent-Session-ID",
            internal_request_auth_key="secret",
        )
    assert config.conversation_affinity_header_for_subagents == "X-Dynamo-Parent-Session-ID"
    assert "conversation" in caplog.text
    assert "context" in caplog.text


def test_subagent_affinity_no_warning_when_router_prerequisite_met(caplog):
    with caplog.at_level(logging.WARNING):
        extract_disagg_cfg(
            **_yaml_config_with_conversation_routers(),
            conversation_affinity_header_for_subagents=
            "X-Dynamo-Parent-Session-ID",
            internal_request_auth_key="secret",
        )
    assert "router type" not in caplog.text


def test_subagent_affinity_both_scope_warns_with_conditional_disagg(caplog):
    # "both" scope + conditional disaggregation is unsupported (router-type
    # conflict); expect a warning rather than a hard rejection.
    with caplog.at_level(logging.WARNING):
        extract_disagg_cfg(
            **_yaml_config_with_conversation_routers(),
            conversation_affinity_header_for_subagents=
            "X-Dynamo-Parent-Session-ID",
            internal_request_auth_key="secret",
            subagent_affinity_scope="both",
            conditional_disagg_config={"max_local_prefill_length": 32},
        )
    assert "unsupported with conditional" in caplog.text


def test_subagent_affinity_inert_when_header_unset(caplog):
    # No configured header -> feature off -> no warnings even with a non-conversation
    # router or conditional disagg present.
    with caplog.at_level(logging.WARNING):
        extract_disagg_cfg(
            **get_yaml_config(),
            subagent_affinity_scope="both",
            conditional_disagg_config={"max_local_prefill_length": 32},
        )
    assert "sub-agent" not in caplog.text.lower()
    assert "subagent_affinity_scope" not in caplog.text


@pytest.mark.parametrize(
    "decoding_type, backend, blocked",
    [("DSpark", "CUTEDSL", False), ("DSpark", "TRTLLM", True),
     ("DFlash", "CUTEDSL", True)],
)
def test_shared_draft_kv_under_helix_needs_the_cutedsl_dspark_drafter(
        decoding_type, backend, blocked):
    from types import SimpleNamespace

    from tensorrt_llm.commands.serve import _shared_draft_kv_blocker

    spec = {"decoding_type": decoding_type, "attention_backend": backend}
    configs = [
        SimpleNamespace(
            type=role,
            other_args={
                "speculative_config": spec,
                "tensor_parallel_size": 1,
                "context_parallel_size": 2,
            },
        ) for role in ("ctx", "gen")
    ]
    blocker = _shared_draft_kv_blocker(configs)
    assert (blocker is not None) == blocked


@pytest.mark.parametrize(
    "backend, tokens_per_block, blocked",
    # Equal TRTLLM pages reach the worker gates: a manager hosting draft layers
    # reads 128-token pages, other managers keep a separate draft KV cache.
    [("CUTEDSL", 128, False), ("CUTEDSL", 64, False), ("CUTEDSL", 96, True),
     ("TRTLLM", 128, False), ("TRTLLM", 64, False)],
)
def test_shared_draft_kv_page_size_follows_the_dspark_drafter_backend(
        backend, tokens_per_block, blocked):
    from types import SimpleNamespace

    from tensorrt_llm.commands.serve import _shared_draft_kv_blocker

    spec = {"decoding_type": "DSpark", "attention_backend": backend}
    configs = [
        SimpleNamespace(
            type=role,
            other_args={
                "speculative_config": spec,
                "tensor_parallel_size": 1,
                "kv_cache_config": {
                    "tokens_per_block": tokens_per_block
                },
            },
        ) for role in ("ctx", "gen")
    ]
    blocker = _shared_draft_kv_blocker(configs)
    assert (blocker is not None) == blocked


@pytest.mark.parametrize(
    "context_backend, generation_backend, blocked",
    [("CUTEDSL", "TRTLLM", True), ("TRTLLM", "AUTO", True),
     (None, "AUTO", False), ("TRTLLM", "TRTLLM", False)],
)
def test_shared_draft_kv_needs_one_drafter_backend_in_both_sections(
        context_backend: Optional[str], generation_backend: Optional[str],
        blocked: bool) -> None:
    """Sections whose drafters name different backends would decide differently."""
    from types import SimpleNamespace

    from tensorrt_llm.commands.serve import _shared_draft_kv_blocker

    configs = [
        SimpleNamespace(
            type=role,
            other_args={
                "speculative_config": {
                    "decoding_type": "DSpark",
                    "attention_backend": backend
                },
                "kv_cache_config": {
                    "tokens_per_block": 64
                },
            },
        ) for role, backend in (("ctx", context_backend), ("gen",
                                                           generation_backend))
    ]
    blocker = _shared_draft_kv_blocker(configs)
    assert (blocker is not None) == blocked
    if blocked:
        assert "attention_backend in both sections" in blocker


@pytest.mark.parametrize(
    "roles_with_spec, blocked",
    [((("ctx", True), ), False), ((("ctx", True), ("ctx", True)), False),
     ((("ctx", True), ("ctx", False)), True),
     ((("ctx", True), ("gen", False)), True), ((("gen", True), ), False),
     ((), True)],
)
def test_shared_draft_kv_checks_a_one_sided_config_for_its_own_side(
        roles_with_spec, blocked):
    """A DWDP context MPI world's config lists only its context servers."""
    from types import SimpleNamespace

    from tensorrt_llm.commands.serve import _shared_draft_kv_blocker

    spec = {"decoding_type": "DSpark", "attention_backend": "CUTEDSL"}
    configs = [
        SimpleNamespace(
            type=role,
            other_args={
                "tensor_parallel_size": 1,
                "kv_cache_config": {
                    "tokens_per_block": 64
                },
                **({
                    "speculative_config": spec
                } if has_spec else {}),
            },
        ) for role, has_spec in roles_with_spec
    ]
    blocker = _shared_draft_kv_blocker(configs)
    assert (blocker is not None) == blocked


@pytest.mark.parametrize(
    "roles, blocker, expected",
    [(("ctx", "gen"), None, "auto"), (("ctx", "ctx"), None, "0"),
     (("gen", ), None, "0"), (("ctx", "gen"), "a reason", "0")],
)
def test_launcher_shares_draft_kv_by_default_only_when_both_sides_are_listed(
        roles, blocker, expected):
    """A one-sided config leaves sharing off unless it is asked for.

    A DWDP context MPI world lists only its context servers and cannot see
    how the generation side is launched.
    """
    from types import SimpleNamespace

    from tensorrt_llm.commands.serve import _shared_draft_kv_default

    configs = [SimpleNamespace(type=role, other_args={}) for role in roles]
    assert _shared_draft_kv_default(configs, blocker) == expected
