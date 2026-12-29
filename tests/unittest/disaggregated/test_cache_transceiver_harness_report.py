# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""Unit tests for the KV cache transceiver harness report.py helpers.

CPU-only — no GPU, MPI, or tensorrt_llm dependency.
"""

import csv
import json
import os
import socket
import subprocess
import sys
import types
from pathlib import Path
from typing import Any, Callable, Optional

import pytest

__extra_import_path__ = ["~/examples/disaggregated/slurm/cache_transceiver_test"]

import report
from report import (
    RID_COMBINATION_STRIDE,
    RID_REQLEN_STRIDE,
    _is_kv_data_header,
    _parse_cpp_recv_csvs,
    _parse_proto_info,
    _parse_proto_info_by_case,
    _parse_python_csvs,
    _rank_best_per_combination,
    _read_status,
    _TransportAcc,
    aggregate,
    build_cases,
    decode_rid,
    emit_launch_vars,
    emit_ucx_env,
)
from submit import validate

pytestmark = pytest.mark.cpu_only


@pytest.fixture
def sample_cfg():
    return {
        "slurm": {
            "partition": "batch",
            "account": "test",
            "job_time": "00:10:00",
            "job_name": "ctt",
        },
        "hardware": {"gpus_per_node": 2},
        "environment": {
            "container_image": "nvcr.io/test:latest",
            "container_mount": "/mnt:/mnt",
            "work_dir": "/tmp/ctt_test",
            "trtllm_repo": "",
            "trtllm_wheel_path": "",
            "build_wheel": False,
            "cuda_architectures": "",
        },
        "test_matrix": {
            "combinations": [
                {"backend": "UCX", "runtime": "CPP"},
                {"backend": "NIXL", "runtime": "CPP"},
                {"backend": "NIXL", "runtime": "PYTHON"},
            ],
            "cache_manager_versions": ["V1", "V2"],
            "request_lengths": [100, 1000],
            "num_requests_per_length": 4,
            "warmup_requests": 1,
        },
        "kv_cache": {
            "num_layers": 32,
            "num_kv_heads": 8,
            "head_dim": 128,
            "tokens_per_block": 32,
            "dtype": "HALF",
            "max_tokens_in_buffer": 16384,
        },
        "parallel": {"ctx_tp": 2, "ctx_pp": 1, "gen_tp": 2, "gen_pp": 1},
        "ucx_env_sweep": [
            {"name": "all", "env": {"UCX_TLS": "all"}},
            {"name": "tcp_only", "env": {"UCX_TLS": "tcp"}},
        ],
        "run": {
            "timeout_per_cell_s": 60,
            "max_sweep_s": 180,
            "capture_proto_info": True,
        },
    }


# ---------------------------------------------------------------------------
# build_cases
# ---------------------------------------------------------------------------
class TestBuildCases:
    @pytest.mark.parametrize("versions", [None, ["V1"]])
    def test_python_only_without_v2_rejects_empty_matrix(self, sample_cfg, versions):
        """A requested Python test cannot silently succeed without running a case."""
        sample_cfg["test_matrix"]["combinations"] = [{"backend": "NIXL", "runtime": "PYTHON"}]
        if versions is None:
            sample_cfg["test_matrix"].pop("cache_manager_versions")
        else:
            sample_cfg["test_matrix"]["cache_manager_versions"] = versions
        with pytest.raises(ValueError, match="no supported cases"):
            build_cases(sample_cfg)

    def test_dropped_combination_identified(self, sample_cfg, caplog):
        """Warn about a requested runtime even when other combinations remain valid."""
        sample_cfg["test_matrix"]["cache_manager_versions"] = ["V1"]
        cases = build_cases(sample_cfg)
        assert cases
        assert "NIXL/PYTHON has no supported cache manager version" in caplog.text

    def test_submit_rejects_empty_matrix_before_launch(self, sample_cfg, capfd):
        """Submission fails before reserving GPUs for an unsupported matrix."""
        sample_cfg["test_matrix"]["combinations"] = [{"backend": "NIXL", "runtime": "PYTHON"}]
        sample_cfg["test_matrix"]["cache_manager_versions"] = ["V1"]
        with pytest.raises(SystemExit) as error:
            validate(sample_cfg)
        assert error.value.code == 1
        assert "Test matrix contains no supported cases" in capfd.readouterr().err

    def test_basic(self, sample_cfg):
        cases = build_cases(sample_cfg)
        labels = [c["label"] for c in cases]
        assert "UCX/CPP/V1" in labels
        assert "NIXL/CPP/V1" in labels
        assert "NIXL/PYTHON/V1" not in labels
        assert "NIXL/PYTHON/V2" in labels
        # V2 + CPP should be skipped
        assert "UCX/CPP/V2" not in labels
        assert "NIXL/CPP/V2" not in labels

    def test_v1_only(self, sample_cfg):
        sample_cfg["test_matrix"]["cache_manager_versions"] = ["V1"]
        cases = build_cases(sample_cfg)
        assert all(c["cache_manager"] == "V1" for c in cases)

    def test_combos_backward_compat(self, sample_cfg):
        combos = sample_cfg["test_matrix"].pop("combinations")
        sample_cfg["test_matrix"]["combos"] = combos
        cases = build_cases(sample_cfg)
        assert len(cases) > 0
        assert cases[0]["backend"] == "UCX"

    def test_v2_python_only(self, sample_cfg):
        cases = build_cases(sample_cfg)
        v2_cases = [c for c in cases if c["cache_manager"] == "V2"]
        assert all(c["runtime"] == "PYTHON" for c in v2_cases)


# ---------------------------------------------------------------------------
# decode_rid
# ---------------------------------------------------------------------------
class TestDecodeRid:
    @pytest.mark.parametrize(
        "ci,li,r",
        [(0, 0, 0), (1, 2, 3), (5, 9, 99), (99, 99, 9999)],
    )
    def test_roundtrip(self, ci, li, r):
        rid = ci * RID_COMBINATION_STRIDE + li * RID_REQLEN_STRIDE + r
        assert decode_rid(rid) == (ci, li, r)

    def test_zero(self):
        assert decode_rid(0) == (0, 0, 0)


# ---------------------------------------------------------------------------
# emit_launch_vars / emit_ucx_env
# ---------------------------------------------------------------------------
class TestEmitHelpers:
    def test_emit_launch_vars(self, sample_cfg, capfd):
        emit_launch_vars(sample_cfg)
        out = capfd.readouterr().out
        assert "N=" in out
        assert "IMAGE=" in out
        assert "NUM_SWEEPS=" in out
        assert "PER_SWEEP_TIMEOUT=" in out

    def test_emit_ucx_env(self, sample_cfg, capfd):
        emit_ucx_env(sample_cfg, 0)
        out = capfd.readouterr().out
        assert "export CTT_SWEEP_NAME=" in out
        assert "export UCX_TLS=" in out

    def test_emit_ucx_env_second_sweep(self, sample_cfg, capfd):
        emit_ucx_env(sample_cfg, 1)
        out = capfd.readouterr().out
        assert "tcp_only" in out


# ---------------------------------------------------------------------------
# CSV parsing
# ---------------------------------------------------------------------------
class TestParseCppRecvCsvs:
    def test_basic(self, tmp_path):
        # C++ names files "<instanceId>_<rank>_recv.csv" (instanceId is a UUID).
        csv_path = tmp_path / "3c9f0e2a-1111-2222-3333-444455556666_0_recv.csv"
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["RequestID", "Bandwidth(Gbps)", "Bandwidth(Gbps)"])
            w.writerow([1000000, 80.0, 160.0])  # rid=1M -> ci=1,li=0,r=0
        result = _parse_cpp_recv_csvs(str(tmp_path))
        assert 1000000 in result
        # mean of (80/8, 160/8) = mean(10, 20) = 15 GB/s
        bws = result[1000000]
        assert len(bws) == 1
        assert abs(bws[0] - 15.0) < 0.01

    def test_renamed_pattern(self, tmp_path):
        # Legacy "rank_*" prefix must still parse (backward compatibility).
        csv_path = tmp_path / "rank_0_recv__c0.csv"
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["RequestID", "Bandwidth(Gbps)"])
            w.writerow([0, 40.0])
        result = _parse_cpp_recv_csvs(str(tmp_path))
        assert 0 in result
        assert abs(result[0][0] - 5.0) < 0.01  # 40/8

    def test_empty_dir(self, tmp_path):
        assert _parse_cpp_recv_csvs(str(tmp_path)) == {}


class TestParsePythonCsvs:
    def test_basic(self, tmp_path):
        csv_path = tmp_path / "py_abc_0.csv"
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(
                f,
                fieldnames=["unique_rid", "throughput_mbs", "task_type", "other"],
            )
            w.writeheader()
            w.writerow(
                {
                    "unique_rid": "0",
                    "throughput_mbs": "1048.576",
                    "task_type": "KVSendTask",
                    "other": "",
                }
            )
            # Recv task should be ignored
            w.writerow(
                {
                    "unique_rid": "0",
                    "throughput_mbs": "2000.0",
                    "task_type": "KVRecvTask",
                    "other": "",
                }
            )
            # Aux sends are tiny metadata transfers; they must not drag the
            # KV bandwidth stats down.
            w.writerow(
                {
                    "unique_rid": "0",
                    "throughput_mbs": "1.0",
                    "task_type": "AuxSendTask",
                    "other": "",
                }
            )
        result = _parse_python_csvs(str(tmp_path))
        assert 0 in result
        # 1048.576 MiB/s * 1024^2 / 1e9 ≈ 1.0995 GB/s
        assert len(result[0]) == 1
        assert abs(result[0][0] - 1048.576 * 1024 * 1024 / 1e9) < 0.001

    def test_cpp_naming_without_py_prefix(self, tmp_path):
        """PerfLogManager prefers the C++ output-path env var for naming.

        With TRTLLM_KVCACHE_TIME_OUTPUT_PATH set, Python task CSVs are named
        "<instanceUuid>_<rank>.csv" (no py_ prefix); the parser must find them
        by header columns instead of file name.
        """
        csv_path = tmp_path / "cd93dae6-1111-2222-3333-444455556666_3.csv"
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(
                f,
                fieldnames=["unique_rid", "throughput_mbs", "task_type"],
            )
            w.writeheader()
            w.writerow({"unique_rid": "0", "throughput_mbs": "1048.576", "task_type": "KVSendTask"})
        result = _parse_python_csvs(str(tmp_path))
        assert 0 in result
        assert abs(result[0][0] - 1048.576 * 1024 * 1024 / 1e9) < 0.001

    def test_ignores_cpp_csvs_in_same_dir(self, tmp_path):
        """C++ CSVs sharing the directory must not contribute samples.

        C++ send/recv and gen-summary CSVs lack the unique_rid/throughput_mbs
        columns, so the header check skips them.
        """
        with open(
            tmp_path / "3c9f0e2a-aaaa-bbbb-cccc-ddddeeeeffff_0_recv.csv", "w", newline=""
        ) as f:
            w = csv.writer(f)
            w.writerow(["RequestID", "Bandwidth(Gbps)"])
            w.writerow([0, 10.0])
        with open(
            tmp_path / "3c9f0e2a-aaaa-bbbb-cccc-ddddeeeeffff_0_gen_transfer_summary.csv",
            "w",
            newline="",
        ) as f:
            w = csv.writer(f)
            w.writerow(["timestamp", "RequestID", "gen_side_transfer_time(ms)", "kv_cache_size"])
            w.writerow(["2026-01-01 00:00:00.000", 0, 1.0, 1024])
        assert _parse_python_csvs(str(tmp_path)) == {}

    def test_empty_dir(self, tmp_path):
        assert _parse_python_csvs(str(tmp_path)) == {}


# ---------------------------------------------------------------------------
# Transport parsing
# ---------------------------------------------------------------------------
class TestTransportAcc:
    def test_is_kv_data_header(self):
        assert _is_kv_data_header("cfg#0 ucp_put from 0 to 1 (cuda/cuda)")
        assert _is_kv_data_header("cfg#1 rendezvous remote memory read (cuda)")
        assert not _is_kv_data_header("cfg#2 tagged message (cuda)")
        assert not _is_kv_data_header("cfg#3 active message (host)")
        assert not _is_kv_data_header("cfg#4 ucp_put from 0 to 1 (host)")

    def test_basic_transport(self):
        acc = _TransportAcc()
        acc.feed("cfg#0 ucp_put (cuda/cuda)")
        acc.feed("  | rendezvous zero-copy | cuda_ipc/cuda |")
        ranked = acc.ranked()
        assert "cuda_ipc" in ranked

    def test_sw_emul(self):
        acc = _TransportAcc()
        acc.feed("cfg#0 ucp_put (cuda/cuda)")
        acc.feed("  | software emulation | tcp/eth0 |")
        ranked = acc.ranked()
        assert "tcp(sw-emul)" in ranked

    def test_empty(self):
        acc = _TransportAcc()
        assert acc.ranked() == []

    def test_kv_only_excludes_control_transport(self):
        acc = _TransportAcc()
        acc.feed("cfg#0 tagged message (cuda/cuda)")
        acc.feed("  | eager short | self/memory |")

        assert acc.ranked() == ["self"]
        assert acc.ranked(kv_only=True) == []


class TestParseProtoInfo:
    def _write_log(self, path, lines):
        with open(path, "w") as f:
            f.write("\n".join(lines) + "\n")

    def test_basic(self, tmp_path):
        self._write_log(
            tmp_path / "rank0.log",
            [
                "cfg#0 ucp_put (cuda/cuda)",
                "  | rendezvous zero-copy | rc_mlx5/mlx5_0:1 |",
            ],
        )
        result = _parse_proto_info(str(tmp_path / "rank*.log"))
        assert "rc_mlx5" in result

    def test_kv_only_ignores_control_traffic_and_env_echo(self, tmp_path):
        self._write_log(
            tmp_path / "rank0.log",
            [
                "export UCX_TLS=all,self,rc_mlx5",
                "cfg#0 tagged message (cuda/cuda)",
                "  | eager short | self/memory |",
            ],
        )

        result = _parse_proto_info(str(tmp_path / "rank*.log"), kv_only=True)

        assert result == []

    def test_kv_only_parses_weighted_multi_lane_transport(self, tmp_path):
        self._write_log(
            tmp_path / "rank0.log",
            [
                "cfg#0 ucp_put (cuda/cuda)",
                "  | rendezvous zero-copy | 50% on rc_mlx5/mlx5_0:1 and 50% on rc_mlx5/mlx5_1:1 |",
            ],
        )

        result = _parse_proto_info(str(tmp_path / "rank*.log"), kv_only=True)

        assert result == ["rc_mlx5"]

    def test_no_files(self, tmp_path):
        result = _parse_proto_info(str(tmp_path / "rank*.log"))
        assert result == []

    def test_by_case(self, tmp_path):
        self._write_log(
            tmp_path / "rank0.log",
            [
                "[CTT_CASE_BEGIN] ci=0 label=UCX/CPP/V1",
                "cfg#0 ucp_put (cuda/cuda)",
                "  | rendezvous | cuda_ipc/cuda |",
                "[CTT_CASE_BEGIN] ci=1 label=NIXL/PYTHON/V2",
                "cfg#0 ucp_put (cuda/cuda)",
                "  | rendezvous | rc_mlx5/cuda |",
            ],
        )
        result = _parse_proto_info_by_case(str(tmp_path / "rank*.log"))
        assert "cuda_ipc" in result[0]
        assert "rc_mlx5" in result[1]

    def test_by_case_kv_only_ignores_control_traffic(self, tmp_path):
        self._write_log(
            tmp_path / "rank0.log",
            [
                "[CTT_CASE_BEGIN] ci=0 label=NIXL/PYTHON/V2",
                "export UCX_TLS=all,self",
                "cfg#0 tagged message (cuda/cuda)",
                "  | eager short | self/memory |",
            ],
        )

        result = _parse_proto_info_by_case(str(tmp_path / "rank*.log"), kv_only=True)

        assert result == {0: []}


# ---------------------------------------------------------------------------
# Status merging
# ---------------------------------------------------------------------------
class TestReadStatus:
    def test_merge_worst_severity(self, tmp_path):
        status_dir = tmp_path / "status"
        status_dir.mkdir()
        with open(status_dir / "sweep0_ctx.jsonl", "w") as f:
            f.write(json.dumps({"combination_idx": 0, "reqlen_idx": 0, "status": "PASS"}) + "\n")
        with open(status_dir / "sweep0_gen.jsonl", "w") as f:
            f.write(
                json.dumps(
                    {
                        "combination_idx": 0,
                        "reqlen_idx": 0,
                        "status": "MISMATCH",
                        "reason": "data mismatch",
                    }
                )
                + "\n"
            )
        result = _read_status(str(tmp_path), 0)
        assert result[(0, 0)]["status"] == "MISMATCH"

    def test_missing_files(self, tmp_path):
        (tmp_path / "status").mkdir()
        result = _read_status(str(tmp_path), 0)
        assert result == {}


# ---------------------------------------------------------------------------
# Best per combination
# ---------------------------------------------------------------------------
class TestRankBest:
    def test_picks_highest_bw(self):
        by_combination = [
            {
                "combination": "NIXL/PYTHON/V2",
                "sweeps": [
                    {
                        "sweep": "all",
                        "status": "PASS",
                        "per_gpu_BW_GBps": 10.0,
                        "aggregate_BW_GBps": 20.0,
                        "env": {"UCX_TLS": "all"},
                        "selected_transport": "cuda_ipc",
                    },
                    {
                        "sweep": "tcp",
                        "status": "PASS",
                        "per_gpu_BW_GBps": 5.0,
                        "aggregate_BW_GBps": 10.0,
                        "env": {"UCX_TLS": "tcp"},
                        "selected_transport": "tcp",
                    },
                ],
            }
        ]
        best = _rank_best_per_combination(by_combination)
        assert len(best) == 1
        assert best[0]["best_sweep"] == "all"
        assert best[0]["per_gpu_BW_GBps"] == 10.0

    def test_skips_non_pass(self):
        by_combination = [
            {
                "combination": "UCX/CPP/V1",
                "sweeps": [
                    {
                        "sweep": "all",
                        "status": "TIMEOUT",
                        "per_gpu_BW_GBps": None,
                        "aggregate_BW_GBps": None,
                        "env": {"UCX_TLS": "all"},
                        "selected_transport": "",
                    }
                ],
            }
        ]
        best = _rank_best_per_combination(by_combination)
        assert best == []


# ---------------------------------------------------------------------------
# Full aggregate
# ---------------------------------------------------------------------------
class TestAggregate:
    def _setup_work_dir(self, tmp_path, sample_cfg):
        work = tmp_path / "work"
        sample_cfg["environment"]["work_dir"] = str(work)
        # Use only 1 sweep and 1 combination for simplicity
        sample_cfg["test_matrix"]["combinations"] = [{"backend": "NIXL", "runtime": "PYTHON"}]
        sample_cfg["test_matrix"]["cache_manager_versions"] = ["V2"]
        sample_cfg["ucx_env_sweep"] = [{"name": "default", "env": {"UCX_TLS": "all"}}]
        sample_cfg["test_matrix"]["request_lengths"] = [100, 1000]
        sample_cfg["test_matrix"]["warmup_requests"] = 1
        sample_cfg["test_matrix"]["num_requests_per_length"] = 2

        # Create CSV for gen side (C++ recv)
        gen_csv = work / "csv" / "0" / "gen"
        gen_csv.mkdir(parents=True)
        with open(
            gen_csv / "5d7b1f80-aaaa-bbbb-cccc-ddddeeeeffff_0_recv.csv", "w", newline=""
        ) as f:
            w = csv.writer(f)
            w.writerow(["RequestID", "Bandwidth(Gbps)"])
            # warmup rid (r=0) should be excluded
            w.writerow([0 * RID_COMBINATION_STRIDE + 0 * RID_REQLEN_STRIDE + 0, 80.0])
            # timed rids (r=1,2) for reqlen_idx=1 (longest=1000)
            w.writerow([0 * RID_COMBINATION_STRIDE + 1 * RID_REQLEN_STRIDE + 1, 160.0])
            w.writerow([0 * RID_COMBINATION_STRIDE + 1 * RID_REQLEN_STRIDE + 2, 200.0])

        # Create empty ctx CSV dir for Python parsing
        ctx_csv = work / "csv" / "0" / "ctx"
        ctx_csv.mkdir(parents=True)

        # Create logs dir (empty)
        (work / "logs").mkdir(parents=True)

        # Status
        status = work / "status"
        status.mkdir(parents=True)
        with open(status / "sweep0_gen.jsonl", "w") as f:
            for li in range(2):
                f.write(
                    json.dumps(
                        {
                            "combination_idx": 0,
                            "reqlen_idx": li,
                            "status": "PASS",
                        }
                    )
                    + "\n"
                )

        return work

    def test_aggregate_produces_json(self, tmp_path, sample_cfg):
        work = self._setup_work_dir(tmp_path, sample_cfg)
        out_path = str(work / "results.json")
        aggregate(sample_cfg, out_path)

        assert os.path.exists(out_path)
        with open(out_path) as f:
            data = json.load(f)
        assert "by_combination" in data
        assert data["req_len"] == 1000
        assert len(data["by_combination"]) == 1
        assert data["by_combination"][0]["combination"] == "NIXL/PYTHON/V2"

        # Best file should also be written
        best_path = str(work / "results.best.json")
        assert os.path.exists(best_path)

    def test_aggregate_requires_kv_data_transport(self, tmp_path, sample_cfg):
        work = self._setup_work_dir(tmp_path, sample_cfg)
        with open(work / "logs" / "sweep0_gen_rank0.log", "w") as f:
            f.write(
                "[CTT_CASE_BEGIN] ci=0 label=NIXL/PYTHON/V2\n"
                "export UCX_TLS=all,self\n"
                "cfg#0 tagged message (cuda/cuda)\n"
                "  | eager short | self/memory |\n"
            )

        out_path = str(work / "results.json")
        results = aggregate(sample_cfg, out_path, require_kv_transport=True)

        sweep = results["by_combination"][0]["sweeps"][0]
        assert sweep["selected_transport"] == ""


# ---------------------------------------------------------------------------
# resolve_ctx_addr & launch.slurm CTX_NODE routing
# ---------------------------------------------------------------------------
def _patch_ctx_addr_resolvers(
    monkeypatch: pytest.MonkeyPatch,
    *,
    get_local_ip_fn: Callable[[], str],
    local_ipv4s: Optional[list[str]] = None,
    net_if_addrs_fn: Optional[Callable[[], dict[str, list[Any]]]] = None,
    verify_fn: Optional[Callable[[str], Optional[str]]] = None,
    getaddrinfo_fn: Optional[Callable[..., list[Any]]] = None,
) -> None:
    """Stub psutil, TensorRT-LLM address helpers, and socket.getaddrinfo for resolve_ctx_addr."""
    psutil_mod = types.ModuleType("psutil")
    if net_if_addrs_fn is not None:
        psutil_mod.net_if_addrs = net_if_addrs_fn
    else:
        addrs = [
            types.SimpleNamespace(family=socket.AF_INET, address=addr)
            for addr in (local_ipv4s or [])
        ]
        psutil_mod.net_if_addrs = lambda: {"eth0": addrs}
    monkeypatch.setitem(sys.modules, "psutil", psutil_mod)
    utils_mod = types.ModuleType("tensorrt_llm._torch.disaggregation.native.utils")
    utils_mod.get_local_ip = get_local_ip_fn
    init_mod = types.ModuleType("tensorrt_llm._torch.distributed.initialization")
    if verify_fn is not None:
        init_mod._resolve_verified_local_unicast_addr = verify_fn
    monkeypatch.setitem(sys.modules, utils_mod.__name__, utils_mod)
    monkeypatch.setitem(sys.modules, init_mod.__name__, init_mod)
    if getaddrinfo_fn is None:

        def _no_dns(*_args: object, **_kwargs: object) -> list[Any]:
            raise OSError("stubbed getaddrinfo")

        getaddrinfo_fn = _no_dns
    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo_fn)


class TestResolveCtxAddr:
    def test_main_prints_verified_routable_ip_and_redirects_banners(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
    ) -> None:
        def _noisy_local_ip() -> str:
            print("[TensorRT-LLM] TensorRT LLM version: 1.4.0")
            return "10.20.30.40"

        _patch_ctx_addr_resolvers(
            monkeypatch,
            get_local_ip_fn=_noisy_local_ip,
            local_ipv4s=["10.20.30.40"],
            verify_fn=lambda ip: ip if ip == "10.20.30.40" else None,
        )
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "report.py",
                str(tmp_path / "config.json"),
                "--resolve-ctx-addr",
                "compute-node-stale",
            ],
        )
        report.main()
        captured = capfd.readouterr()
        assert captured.out == "CTT_CTX_ADDR=10.20.30.40\n"
        assert "[TensorRT-LLM] TensorRT LLM version: 1.4.0" in captured.err

    def test_prefers_verified_local_ip_from_fallback_host(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patch_ctx_addr_resolvers(
            monkeypatch,
            get_local_ip_fn=lambda: pytest.fail(
                "get_local_ip must not run when fallback_host resolves to a local IP"
            ),
            local_ipv4s=["127.0.1.1", "192.0.2.7", "198.51.100.7"],
            verify_fn=lambda ip: ip if ip == "192.0.2.7" else None,
            getaddrinfo_fn=lambda *_args, **_kwargs: [
                (socket.AF_INET, socket.SOCK_STREAM, 0, "", ("127.0.1.1", 0)),
                (socket.AF_INET, socket.SOCK_STREAM, 0, "", ("198.51.100.9", 0)),
                (socket.AF_INET, socket.SOCK_STREAM, 0, "", ("192.0.2.7", 0)),
            ],
        )
        addr, candidates = report.resolve_ctx_addr_info("ctx-peer-nic")
        assert addr == "192.0.2.7"
        assert candidates == ["192.0.2.7", "198.51.100.7"]

    def test_main_prints_verified_ip_on_rc7_module_surface(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
    ) -> None:
        _patch_ctx_addr_resolvers(
            monkeypatch,
            get_local_ip_fn=lambda: pytest.fail(
                "get_local_ip must not run when fallback_host resolves to a local IP"
            ),
            local_ipv4s=["192.0.2.7"],
            verify_fn=None,
            getaddrinfo_fn=lambda *_args, **_kwargs: [
                (socket.AF_INET, socket.SOCK_STREAM, 0, "", ("198.51.100.9", 0)),
                (socket.AF_INET, socket.SOCK_STREAM, 0, "", ("192.0.2.7", 0)),
            ],
        )
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "report.py",
                str(tmp_path / "config.json"),
                "--resolve-ctx-addr",
                "ctx01",
            ],
        )
        report.main()
        assert capfd.readouterr().out == "CTT_CTX_ADDR=192.0.2.7\n"

    @pytest.mark.parametrize(
        ("ctx_dns_ip", "probe_ip", "gen_dns_ip", "expected_host", "expected_dial_ip"),
        [
            ("192.0.2.7", "192.0.2.7", "198.51.100.7", "192.0.2.7", "198.51.100.7"),
            ("192.0.2.7", "192.0.2.7", "203.0.113.90", "192.0.2.7", "192.0.2.7"),
            ("127.0.1.1", "192.0.2.7", "198.51.100.7", "192.0.2.7", "198.51.100.7"),
            ("127.0.1.1", "198.51.100.7", "203.0.113.90", "198.51.100.7", "198.51.100.7"),
            ("127.0.1.1", "127.0.0.1", "198.51.100.7", "192.0.2.7", "198.51.100.7"),
            ("127.0.1.1", "127.0.0.1", "203.0.113.90", "192.0.2.7", "192.0.2.7"),
        ],
        ids=[
            "ctx_mgmt_gen_fabric",
            "ctx_mgmt_gen_stale",
            "ctx_loopback_probe_mgmt_gen_fabric",
            "ctx_loopback_probe_second_nic_gen_stale",
            "ctx_loopback_probe_loopback_gen_fabric",
            "ctx_loopback_probe_loopback_gen_stale",
        ],
    )
    def test_multi_nic_dns_views_and_loopback_probe(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capfd: pytest.CaptureFixture[str],
        ctx_dns_ip: str,
        probe_ip: str,
        gen_dns_ip: str,
        expected_host: str,
        expected_dial_ip: str,
    ) -> None:
        _patch_ctx_addr_resolvers(
            monkeypatch,
            get_local_ip_fn=lambda: probe_ip,
            local_ipv4s=["192.0.2.7", "198.51.100.7"],
            getaddrinfo_fn=lambda *_args, **_kwargs: [
                (socket.AF_INET, socket.SOCK_STREAM, 0, "", (ctx_dns_ip, 0)),
            ],
        )
        monkeypatch.setattr(
            sys,
            "argv",
            ["report.py", str(tmp_path / "config.json"), "--resolve-ctx-addr", "ctx01"],
        )
        report.main()
        assert (
            capfd.readouterr().out
            == f"CTT_CTX_ADDR={expected_host}\nCTT_CTX_CANDIDATES=192.0.2.7,198.51.100.7\n"
        )
        monkeypatch.setattr(
            socket,
            "getaddrinfo",
            lambda *_args, **_kwargs: [
                (socket.AF_INET, socket.SOCK_STREAM, 0, "", (gen_dns_ip, 0))
            ],
        )
        assert (
            report.select_ctx_addr(expected_host, "ctx01", ["192.0.2.7", "198.51.100.7"])
            == expected_dial_ip
        )

    def test_falls_back_when_unverified(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _patch_ctx_addr_resolvers(
            monkeypatch,
            get_local_ip_fn=lambda: "203.0.113.77",
            local_ipv4s=[],
            verify_fn=lambda ip: None,
            getaddrinfo_fn=lambda *_args, **_kwargs: [
                (socket.AF_INET, socket.SOCK_STREAM, 0, "", ("198.51.100.9", 0)),
            ],
        )
        assert report.resolve_ctx_addr("compute-node-01") == "compute-node-01"

    def test_preserves_explicit_ipv4_host(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _patch_ctx_addr_resolvers(
            monkeypatch,
            get_local_ip_fn=lambda: pytest.fail("discovery must not run for an IPv4 literal"),
            net_if_addrs_fn=lambda: pytest.fail("interface scan must not run for an IPv4 literal"),
            verify_fn=lambda ip: pytest.fail("verifier must not run for an IPv4 literal"),
            getaddrinfo_fn=lambda *_args, **_kwargs: pytest.fail(
                "getaddrinfo must not run for an IPv4 literal"
            ),
        )
        assert report.resolve_ctx_addr("192.0.2.9") == "192.0.2.9"

    def test_propagates_unexpected_resolver_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def _boom() -> str:
            raise RuntimeError("boom")

        _patch_ctx_addr_resolvers(
            monkeypatch,
            get_local_ip_fn=_boom,
            local_ipv4s=["10.20.30.40"],
            verify_fn=lambda ip: ip,
        )
        with pytest.raises(RuntimeError, match="boom"):
            report.resolve_ctx_addr("compute-node-stale")


class TestLaunchSlurmCtxAddr:
    @staticmethod
    def _run_launcher(
        tmp_path: Path,
        sample_cfg: dict[str, Any],
        *,
        fail_resolve: bool = False,
        empty_resolve: bool = False,
        ctx_candidates: Optional[str] = None,
    ) -> tuple[subprocess.CompletedProcess[str], list[dict[str, Any]], str]:
        work_dir = tmp_path / "work"
        work_dir.mkdir()
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        record_file = tmp_path / "srun_records.jsonl"

        cfg = dict(sample_cfg)
        cfg["environment"] = dict(sample_cfg["environment"], work_dir=str(work_dir))
        cfg["ucx_env_sweep"] = sample_cfg["ucx_env_sweep"][:1]
        cfg_path = tmp_path / "config.json"
        cfg_path.write_text(json.dumps(cfg))

        scontrol = bin_dir / "scontrol"
        scontrol.write_text("#!/bin/bash\nprintf 'ctx-sched-node\\ngen-sched-node\\n'\n")
        scontrol.chmod(0o755)

        # Model Slurm 25.11.8 --export=ALL,K=V precedence: an already-exported
        # variable in os.environ takes precedence over K=V in --export=ALL,...
        srun = bin_dir / "srun"
        srun.write_text(
            f"""#!{sys.executable}
import argparse, json, os, sys

args = sys.argv[1:]
nodelist, mpi, export_str, cmd = None, None, "", []
i = 0
while i < len(args):
    a = args[i]
    if a.startswith("--nodelist="):
        nodelist = a.split("=", 1)[1]; i += 1
    elif a == "--nodelist":
        nodelist = args[i + 1]; i += 2
    elif a.startswith("--mpi="):
        mpi = a.split("=", 1)[1]; i += 1
    elif a == "--mpi":
        mpi = args[i + 1]; i += 2
    elif a.startswith("--export="):
        export_str = a.split("=", 1)[1]; i += 1
    elif a == "--export":
        export_str = args[i + 1]; i += 2
    elif a.startswith("--") or a.startswith("-N"):
        i += 1 if ("=" in a or a.startswith("-N")) else 2
    else:
        cmd = args[i:]; break

parts = [p for p in export_str.split(",") if p]
has_all = "ALL" in parts
eff_env = os.environ.copy() if has_all else {{}}
for item in parts:
    if "=" in item:
        k, v = item.split("=", 1)
        if not (has_all and k in eff_env):
            eff_env[k] = v

if any(a == "--resolve-ctx-addr" or a.startswith("--resolve-ctx-addr=") for a in cmd):
    ap = argparse.ArgumentParser()
    ap.add_argument("--resolve-ctx-addr", required=True)
    ap.add_argument("config")
    parsed = ap.parse_args(cmd[2:])
    with open({str(record_file)!r}, "a") as f:
        f.write(json.dumps({{
            "step": "resolve",
            "nodelist": nodelist,
            "mpi": mpi,
            "config": parsed.config,
            "fallback_host": parsed.resolve_ctx_addr,
        }}) + "\\n")
    label = "0: " if os.environ.get("SLURM_LABELIO") else ""
    out_f = open(os.environ["SRUN_OUTPUT"], "w") if os.environ.get("SRUN_OUTPUT") else sys.stdout
    err_f = open(os.environ["SRUN_ERROR"], "w") if os.environ.get("SRUN_ERROR") else sys.stderr
    if {fail_resolve!r}:
        print(f"{{label}}container startup diagnostic", file=out_f)
        print("resolve stderr diagnostic", file=err_f)
        sys.exit(1)
    print(f"{{label}}== container entrypoint banner ==", file=out_f)
    if not {empty_resolve!r}:
        print(f"{{label}}CTT_CTX_ADDR={"192.0.2.7" if ctx_candidates else "10.20.30.40"}", file=out_f)
        if {ctx_candidates!r}:
            print(f"{{label}}CTT_CTX_CANDIDATES={ctx_candidates}", file=out_f)
    sys.exit(0)

if cmd and cmd[0] == "bash" and len(cmd) >= 3 and "--role" in cmd[2]:
    role = "ctx" if "--role ctx" in cmd[2] else "gen"
    with open({str(record_file)!r}, "a") as f:
        f.write(json.dumps({{
            "step": role,
            "nodelist": nodelist,
            "ctx_node": eff_env.get("CTX_NODE"),
            "ctt_ctx_host": eff_env.get("CTT_CTX_HOST"),
            "ctt_ctx_candidates": eff_env.get("CTT_CTX_CANDIDATES"),
            "script": cmd[2],
        }}) + "\\n")
    sys.exit(0)

sys.exit(0)
"""
        )
        srun.chmod(0o755)

        ctt_dir = os.path.dirname(os.path.abspath(report.__file__))
        env = os.environ.copy()
        env.update(
            {
                "PATH": f"{bin_dir}:{env.get('PATH', '')}",
                "CTT_SCRIPT_DIR": ctt_dir,
                "CTT_CONFIG": str(cfg_path),
                "SLURM_JOB_ID": "9876",
                "SLURM_JOB_NODELIST": "ctx-sched-node,gen-sched-node",
                # Simulate a submitter shell that exported CTX_NODE and Slurm I/O vars.
                "CTX_NODE": "stale-inherited-host",
                "SLURM_LABELIO": "1",
                "SRUN_OUTPUT": str(tmp_path / "redirected.out"),
                "SRUN_ERROR": str(tmp_path / "redirected.err"),
            }
        )
        res = subprocess.run(
            ["bash", os.path.join(ctt_dir, "launch.slurm")],
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        records = (
            [json.loads(line) for line in record_file.read_text().splitlines() if line.strip()]
            if record_file.exists()
            else []
        )
        return res, records, str(cfg_path)

    def test_routes_gen_to_resolved_ip_with_inherited_ctx_node(
        self, tmp_path: Path, sample_cfg: dict[str, Any]
    ) -> None:
        res, records, cfg_path = self._run_launcher(tmp_path, sample_cfg)
        assert res.returncode == 0, f"launch.slurm failed:\n{res.stdout}\n{res.stderr}"
        by_step = {r["step"]: r for r in records}
        assert by_step["resolve"]["nodelist"] == "ctx-sched-node"
        assert by_step["resolve"]["mpi"] == "pmix"
        assert by_step["resolve"]["config"] == cfg_path
        assert by_step["resolve"]["fallback_host"] == "ctx-sched-node"
        assert by_step["ctx"]["nodelist"] == "ctx-sched-node"
        assert by_step["gen"]["nodelist"] == "gen-sched-node"
        assert by_step["gen"]["ctx_node"] == "10.20.30.40"
        assert "== container entrypoint banner ==" in res.stderr
        assert list((tmp_path / "work" / "logs").glob("ctx_addr_*")) == []

    @pytest.mark.parametrize(
        ("gen_dns_ip", "expected_ctx_node"),
        [
            ("198.51.100.7", "198.51.100.7"),
            ("203.0.113.90", "192.0.2.7"),
        ],
        ids=["gen_sees_peer_fabric", "gen_sees_stale_hosts"],
    )
    def test_multi_nic_exports_candidates_and_selects_at_gen_leader(
        self,
        tmp_path: Path,
        sample_cfg: dict[str, Any],
        monkeypatch: pytest.MonkeyPatch,
        gen_dns_ip: str,
        expected_ctx_node: str,
    ) -> None:
        res, records, _ = self._run_launcher(
            tmp_path,
            sample_cfg,
            ctx_candidates="192.0.2.7,198.51.100.7",
        )
        assert res.returncode == 0, f"launch.slurm failed:\n{res.stdout}\n{res.stderr}"
        by_step = {r["step"]: r for r in records}
        gen_step = by_step["gen"]
        # Selection runs in the gen leader driver, not as a per-rank prelude command.
        assert "python3 -c" not in gen_step["script"]
        assert gen_step["ctx_node"] == "192.0.2.7"
        assert gen_step["ctt_ctx_host"] == "ctx-sched-node"
        assert gen_step["ctt_ctx_candidates"] == "192.0.2.7,198.51.100.7"

        monkeypatch.setattr(
            socket,
            "getaddrinfo",
            lambda *_args, **_kwargs: [
                (socket.AF_INET, socket.SOCK_STREAM, 0, "", (gen_dns_ip, 0))
            ],
        )
        selected = report.select_ctx_addr(
            gen_step["ctx_node"],
            gen_step["ctt_ctx_host"],
            [c for c in gen_step["ctt_ctx_candidates"].split(",") if c],
        )
        assert selected == expected_ctx_node

        pytest.importorskip("zmq")
        monkeypatch.syspath_prepend(os.path.dirname(os.path.abspath(__file__)))
        from test_cache_transceiver_harness import _load_driver_subset

        driver = _load_driver_subset(
            "cache_transceiver_harness_gen_sock",
            {"_open_gen_leader_sock"},
            {"os": os, "select_ctx_addr": report.select_ctx_addr},
        )
        monkeypatch.setenv("CTT_CTX_HOST", gen_step["ctt_ctx_host"])
        monkeypatch.setenv("CTT_CTX_CANDIDATES", gen_step["ctt_ctx_candidates"])
        dialed: list[str] = []

        class _RecSock:
            def setsockopt(self, *args: object, **kwargs: object) -> None:
                pass

            def connect(self, endpoint: str) -> None:
                dialed.append(endpoint)

        fake_ctx = types.SimpleNamespace(socket=lambda kind: _RecSock())
        driver._open_gen_leader_sock(fake_ctx, gen_step["ctx_node"], 18888, 5000)
        assert dialed == [f"tcp://{expected_ctx_node}:18888"]

    @pytest.mark.parametrize("mode", ["nonzero_exit", "empty_output"])
    def test_fails_fast_when_ctx_addr_resolution_fails(
        self, tmp_path: Path, sample_cfg: dict[str, Any], mode: str
    ) -> None:
        res, records, _ = self._run_launcher(
            tmp_path,
            sample_cfg,
            fail_resolve=(mode == "nonzero_exit"),
            empty_resolve=(mode == "empty_output"),
        )
        assert res.returncode == 1
        expected_err = (
            "ERROR: failed to resolve ctx address"
            if mode == "nonzero_exit"
            else "ERROR: resolved ctx address is empty"
        )
        assert expected_err in res.stderr
        if mode == "nonzero_exit":
            assert "container startup diagnostic" in res.stderr
            assert "resolve stderr diagnostic" in res.stderr
        else:
            assert "== container entrypoint banner ==" in res.stderr
        assert [r["step"] for r in records] == ["resolve"]
