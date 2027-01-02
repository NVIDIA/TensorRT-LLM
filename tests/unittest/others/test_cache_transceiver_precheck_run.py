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
"""Unit tests for the disagg cache-transceiver precheck DRIVER.

Target: tests/scripts/perf-sanity/cache_transceiver_precheck/run_precheck.py

Two halves:

- Pure-logic tests (no torch / tensorrt_llm / MPI): wire format, rid/seed
  scheme, rendezvous + abort-flag files, StatusRecorder, bandwidth CSV
  parsing, schedule/timeout derivation.

- Internal-API contract tests (import tensorrt_llm, no GPU work): the
  precheck drives TRT-LLM internals directly (_torch.pyexecutor.*,
  bindings.internal.*, private llm_utils resolvers), which carry no stability
  promise. run_precheck.load_internal_apis() is the single owner of those
  imports; these tests exercise it plus the constructor/signature shapes the
  driver relies on, so an upstream refactor fails HERE in pre-merge CI
  instead of aborting the SLURM disagg perf pipeline at runtime.
"""

import base64
import errno
import ipaddress
import json
import os
import socket
import sys
import types
from pathlib import Path
from typing import Optional

import pytest
from test_common.executor_wire import EMPTY_DATA_TRANSCEIVER_STATE

__extra_import_path__ = ["~/tests/scripts/perf-sanity/cache_transceiver_precheck"]
import run_precheck as rp

pytestmark = pytest.mark.cpu_only

KEY = b"k" * 32

_DEEPSEEK_V4_CONFIGS = [
    (suite, path)
    for suite in ("perf", "perf-sanity")
    for path in sorted(
        (Path(rp.__file__).parents[2] / suite / "disaggregated").glob("*deepseek-v4*.yaml")
    )
]
assert _DEEPSEEK_V4_CONFIGS, "No DeepSeek V4 disaggregated configurations found"


# --------------------------------------------------------------------------- #
# rid / seed scheme
# --------------------------------------------------------------------------- #
def test_make_rid_unique_and_dense_within_session():
    num_ctx, num_gen, seqs = 3, 2, 50
    rids = set()
    for gj in range(num_gen):
        for ci in range(num_ctx):
            session = [rp.make_rid(ci, gj, num_ctx, s) for s in range(seqs)]
            # Dense in-session sequence: consecutive rids -> unique low-12-bit
            # tags among any 4096 consecutive requests (tagFromRequestId).
            assert session == list(range(session[0], session[0] + seqs))
            rids.update(session)
    assert len(rids) == num_ctx * num_gen * seqs
    assert all(r >= 1 for r in rids)


def test_seed_for_deterministic_and_distinct():
    assert rp.seed_for(7, 3) == rp.seed_for(7, 3)  # rank-independent by construction
    seeds = {rp.seed_for(rid, layer) for rid in (1, 2, 3) for layer in (0, 1, 2)}
    assert len(seeds) == 9
    assert all(0 <= s <= 0x7FFFFFFF for s in seeds)


@pytest.mark.parametrize(("prompt_len", "expected_blocks"), ((1024, 8), (7408, 58)))
def test_request_block_views_excludes_untransferred_speculative_page(prompt_len, expected_blocks):
    """V2's reserved MTP tokens must not expand the verified transfer range."""
    tokens_per_block = 128
    num_allocated = (prompt_len + 2 + tokens_per_block - 1) // tokens_per_block
    allocated = [-1] + list(range(num_allocated))
    buffer = object()

    def get_batch_cache_indices(request_ids, layer_idx):
        assert request_ids == [7]
        assert layer_idx == 4
        return [allocated]

    def get_buffers(global_layer, kv_layout):
        assert global_layer == 4
        assert kv_layout == "HND"
        return buffer

    kvm = types.SimpleNamespace(
        tokens_per_block=tokens_per_block,
        pp_layers=[4],
        get_batch_cache_indices=get_batch_cache_indices,
        get_buffers=get_buffers,
    )

    views = list(rp._request_block_views(kvm, rid=7, prompt_len=prompt_len))

    assert views == [(4, buffer, list(range(expected_blocks)))]


@pytest.mark.parametrize("available_blocks", [0, 1])
def test_request_block_views_rejects_prompt_under_allocation(available_blocks):
    allocated = [-1] + list(range(available_blocks))
    kvm = types.SimpleNamespace(
        tokens_per_block=128,
        pp_layers=[4],
        get_batch_cache_indices=lambda _request_ids, layer_idx: [allocated],
        get_buffers=lambda *_args, **_kwargs: pytest.fail(
            "buffer lookup must not occur after under-allocation"
        ),
    )

    with pytest.raises(
        rp._TransferError,
        match=rf"rid=7 layer=4: required=2 available={available_blocks}",
    ):
        list(rp._request_block_views(kvm, rid=7, prompt_len=256))


# --------------------------------------------------------------------------- #
# HMAC control-channel wire format
# --------------------------------------------------------------------------- #
def test_pack_unpack_roundtrip():
    obj = ["go", {"li": 0, "rep": 1, "wave": [0, 1]}]
    assert rp.unpack_msg(rp.pack_msg(obj, KEY), KEY) == obj


def test_unpack_rejects_tampered_frame():
    raw = bytearray(rp.pack_msg(["hello", {}], KEY))
    raw[0] ^= 0xFF
    with pytest.raises(rp._TransferError, match="HMAC"):
        rp.unpack_msg(bytes(raw), KEY)


def test_unpack_rejects_wrong_key():
    raw = rp.pack_msg(["hello", {}], KEY)
    with pytest.raises(rp._TransferError, match="HMAC"):
        rp.unpack_msg(raw, b"x" * 32)


def test_unpack_rejects_short_frame():
    with pytest.raises(rp._TransferError, match="too short"):
        rp.unpack_msg(b"tiny", KEY)


@pytest.mark.parametrize("opaque_state", [None, b""])
def test_params_to_wire_encodes_empty_state(opaque_state: bytes | None) -> None:
    p = types.SimpleNamespace(
        first_gen_tokens=[1],
        req_id=42,
        opaque_state=opaque_state,
        draft_tokens=None,
        ctx_dp_rank=0,
        disagg_info_endpoint="tcp://h:1",
    )
    assert base64.b64decode(rp.params_to_wire(p)["opaque_state"]) == EMPTY_DATA_TRANSCEIVER_STATE


def test_params_to_wire_is_json_safe():
    p = types.SimpleNamespace(
        first_gen_tokens=[1, 2],
        req_id=42,
        opaque_state=b"\x00\x01binary",
        draft_tokens=None,
        ctx_dp_rank=3,
        disagg_info_endpoint="tcp://h:1",
    )
    wire = rp.params_to_wire(p)
    decoded = json.loads(json.dumps(wire))  # must survive the ZMQ JSON hop
    assert base64.b64decode(decoded["opaque_state"]) == p.opaque_state
    assert decoded["req_id"] == 42
    assert decoded["ctx_dp_rank"] == 3
    assert decoded["ctx_info_endpoint"] == "tcp://h:1"


# --------------------------------------------------------------------------- #
# Rendezvous + abort-flag files
# --------------------------------------------------------------------------- #
def test_addr_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    path = rp.addr_path(str(tmp_path), 0, 1)
    rp.write_addr(path, {"host": "h", "port": 5, "key": KEY.hex()})
    assert os.stat(path).st_mode & 0o777 == 0o600  # carries the HMAC key
    payload = rp.wait_for_addr(path, timeout_s=5)
    assert (payload["host"], payload["port"], payload["job"]) == ("h", 5, "123")


def test_wait_for_addr_rejects_stale_job(tmp_path, monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "old-run")
    path = rp.addr_path(str(tmp_path), 0, 0)
    rp.write_addr(path, {"host": "h", "port": 5, "key": KEY.hex()})
    monkeypatch.setenv("SLURM_JOB_ID", "new-run")  # requeued job, reused work dir
    with pytest.raises(rp._Timeout):
        rp.wait_for_addr(path, timeout_s=1.5)


def test_wait_for_addr_times_out_on_missing_file(tmp_path):
    with pytest.raises(rp._Timeout):
        rp.wait_for_addr(rp.addr_path(str(tmp_path), 0, 0), timeout_s=0)


def test_wait_for_addr_stops_once_the_abort_flag_is_up(tmp_path, monkeypatch):
    """A ctx that failed before publishing raises the flag; gen stops waiting, with its reason."""
    monkeypatch.setenv("SLURM_JOB_ID", "7")
    work = str(tmp_path)
    rp.raise_abort_flag(work, "ctx_0 UNHANDLED_ERROR: FileExistsError")
    with pytest.raises(rp._PeerAbort, match="abandoned: ctx_0 UNHANDLED_ERROR: FileExistsError"):
        rp.wait_for_addr(rp.addr_path(work, 0, 0), timeout_s=5, work_dir=work)


def test_abort_flag_roundtrip_and_write_once(tmp_path, monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "1")
    work = str(tmp_path)
    assert rp.abort_flag_reason(work) is None
    rp.raise_abort_flag(work, "first failure\nsecond line ignored")
    assert rp.abort_flag_reason(work) == "first failure"
    rp.raise_abort_flag(work, "later failure")  # write-once: first reason wins
    assert rp.abort_flag_reason(work) == "first failure"


def test_abort_flag_stale_job_ignored(tmp_path, monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "old")
    rp.raise_abort_flag(str(tmp_path), "stale")
    monkeypatch.setenv("SLURM_JOB_ID", "new")
    assert rp.abort_flag_reason(str(tmp_path)) is None


def test_shared_file_write_survives_a_spurious_eexist(tmp_path, monkeypatch):
    """NFS can fail every create of one name with EEXIST; a fresh name gets through."""
    real_open = os.open
    poisoned = []

    def open_poisoning_the_first_created_name(path, flags, *args, **kwargs):
        if str(path).startswith(str(tmp_path)) and flags & os.O_CREAT:
            if not poisoned or path in poisoned:
                poisoned.append(path)
                raise FileExistsError(17, "File exists", path)
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", open_poisoning_the_first_created_name)
    path = tmp_path / "status" / "gen_0.status"
    rp.atomic_write_shared_file(str(path), "PASS gen_0\n")

    assert len(poisoned) == 1  # mkstemp() moved on instead of retrying the poisoned name
    assert os.path.basename(poisoned[0]).startswith(".")  # a leftover misses status/*.status
    assert path.read_text() == "PASS gen_0\n"
    assert path.stat().st_mode & 0o777 == 0o644
    assert os.listdir(path.parent) == ["gen_0.status"]  # no temp file left behind


def test_shared_file_write_removes_its_temp_file_on_failure(tmp_path, monkeypatch):
    def failing_replace(_src, _dst):
        raise OSError(5, "Input/output error")

    monkeypatch.setattr(os, "replace", failing_replace)
    with pytest.raises(OSError, match="Input/output error"):
        rp.atomic_write_shared_file(str(tmp_path / "gen_0.json"), "{}")
    assert os.listdir(tmp_path) == []


# --------------------------------------------------------------------------- #
# StatusRecorder
# --------------------------------------------------------------------------- #
def _read_status(tmp_path, name):
    with open(os.path.join(str(tmp_path), "status", f"{name}.status")) as f:
        text = f.read()
    with open(os.path.join(str(tmp_path), "status", f"{name}.json")) as f:
        doc = json.load(f)
    return text, doc


def test_recorder_pass(tmp_path):
    metadata = {"model_dir_resolved": True, "synthetic_kv_shape": False}
    rec = rp.StatusRecorder(str(tmp_path), "gen", 0, is_leader=True, metadata=metadata)
    metadata["model_dir_resolved"] = False
    rec.record("ctx_0", 1024, "PASS")
    text, doc = _read_status(tmp_path, "gen_0")
    assert text.startswith("RUNNING")  # not final yet: a SIGKILL must not read as PASS
    assert doc["overall"] == "RUNNING"
    assert doc["model_dir_resolved"] is True
    assert doc["synthetic_kv_shape"] is False
    rec.finalize(extra={"transceiver_runtime": "CPP"})
    text, doc = _read_status(tmp_path, "gen_0")
    assert text.startswith("PASS gen_0")
    assert doc["overall"] == "PASS"
    assert doc["transceiver_runtime"] == "CPP"
    assert doc["model_dir_resolved"] is True
    assert doc["synthetic_kv_shape"] is False


@pytest.mark.parametrize(
    "checkpoint,case_status,model_dir_resolved,synthetic_kv_shape",
    [
        ("unresolved", "INIT_ERROR", False, True),
        ("gqa", "PASS", True, False),
        ("sparse", "TIMEOUT", True, True),
        ("malformed", "TRANSFER_ERROR", True, True),
    ],
)
def test_runner_persists_checkpoint_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    checkpoint: str,
    case_status: str,
    model_dir_resolved: bool,
    synthetic_kv_shape: bool,
) -> None:
    """Carry actual checkpoint resolution through successful and failed status writes."""
    models_root = tmp_path / "models"
    model_dir = models_root / "model"
    if checkpoint != "unresolved":
        model_dir.mkdir(parents=True)
        hf_config = {
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
        }
        if checkpoint == "sparse":
            hf_config["index_head_dim"] = 128
        config_text = "{" if checkpoint == "malformed" else json.dumps(hf_config)
        (model_dir / "config.json").write_text(config_text)
    monkeypatch.setenv("LLM_MODELS_ROOT", str(models_root))
    config_path = tmp_path / "precheck.yaml"
    config_path.write_text(
        json.dumps(
            {
                "metadata": {"model_dir_name": "model"},
                "hardware": {"gpus_per_node": 1, "num_ctx_servers": 1, "num_gen_servers": 1},
                "worker_config": {
                    role: {
                        "tensor_parallel_size": 1,
                        "cache_transceiver_config": {"backend": "NIXL"},
                    }
                    for role in ("ctx", "gen")
                },
            }
        )
    )
    args = rp.parse_args(
        [
            "--role",
            "gen",
            "--server-idx",
            "0",
            "--config",
            str(config_path),
            "--work-dir",
            str(tmp_path),
        ]
    )
    plan, side = rp.load_plan(args)
    monkeypatch.setitem(sys.modules, "mpi4py", types.SimpleNamespace(MPI=None))
    runner = rp.PrecheckRunner(args, plan, side, types.SimpleNamespace(Get_rank=lambda: 0))
    runner.recorder.record("ctx_0", 64, case_status, "example outcome")
    _, doc = _read_status(tmp_path, "gen_0")
    assert doc["overall"] == ("RUNNING" if case_status == "PASS" else "FAIL")
    assert doc["model_dir_resolved"] is model_dir_resolved
    assert doc["synthetic_kv_shape"] is synthetic_kv_shape
    runner.recorder.finalize(
        extra={"transceiver_runtime": "PYTHON", "kv_cache_manager": "V2", "per_gpu_bw_gbps": 2.5}
    )
    _, doc = _read_status(tmp_path, "gen_0")
    assert doc["overall"] == ("PASS" if case_status == "PASS" else "FAIL")
    assert doc["cases"][0]["status"] == case_status
    assert doc["model_dir_resolved"] is model_dir_resolved
    assert doc["synthetic_kv_shape"] is synthetic_kv_shape
    assert doc["transceiver_runtime"] == "PYTHON"
    assert doc["kv_cache_manager"] == "V2"
    assert doc["per_gpu_bw_gbps"] == 2.5


def test_recorder_failure_summary_first_line_only(tmp_path):
    rec = rp.StatusRecorder(str(tmp_path), "ctx", 1, is_leader=True)
    rec.record("gen_0", 1024, "PASS")
    rec.record("gen_1", 2048, "TRANSFER_ERROR", "boom\ntraceback line\nmore")
    rec.finalize()
    text, doc = _read_status(tmp_path, "ctx_1")
    assert text.startswith("FAIL ctx_1")
    assert "boom | traceback line" in text
    assert "more" not in text  # full reason only in the json
    assert doc["overall"] == "FAIL"
    assert doc["cases"][1]["reason"].endswith("more")


def test_recorder_skip_is_not_a_failure(tmp_path):
    rec = rp.StatusRecorder(str(tmp_path), "gen", 0, is_leader=True)
    rec.record("ctx_0", 0, "SKIP", "fail-fast")
    assert rec.failed_cases() == []
    rec.finalize()
    text, _ = _read_status(tmp_path, "gen_0")
    assert text.startswith("PASS")


def test_recorder_non_leader_writes_nothing(tmp_path):
    rec = rp.StatusRecorder(str(tmp_path), "gen", 0, is_leader=False)
    rec.record("ctx_0", 0, "TRANSFER_ERROR", "x")
    rec.finalize()
    assert not os.path.exists(os.path.join(str(tmp_path), "status"))


def test_recorder_reports_a_write_failure_then_recovers(tmp_path, capfd):
    """Only the leader writes, so a raise would strand the other ranks in a collective."""
    work = tmp_path / "work"
    work.write_text("")  # a file where the work dir belongs: every status write fails
    rec = rp.StatusRecorder(str(work), "gen", 0, is_leader=True)
    rec.record("ctx_0", 1024, "MISMATCH", "pair=13 layer=0")  # must not raise
    err = capfd.readouterr().err
    assert f"STATUS_WRITE_ERROR: NotADirectoryError: [Errno 20] Not a directory: '{work}" in err
    # The root cause reaches the log even though no file holds it.
    assert "verdict: FAIL gen_0: 1 case(s) failed; first: peer=ctx_0 req_len=1024 MISMATCH" in err

    work.unlink()  # the filesystem recovers
    rec.record("ctx_1", 1024, "PASS")
    rec.finalize()
    text, doc = _read_status(work, "gen_0")
    assert text.startswith("FAIL gen_0: 1 case(s) failed; first: peer=ctx_0")
    assert [case["peer"] for case in doc["cases"]] == ["ctx_0", "ctx_1"]


def test_recorder_writes_the_status_line_before_the_json(tmp_path, monkeypatch):
    """The gate reads only the .status line, so a failed .json write must not hold it back."""
    real_write = rp.atomic_write_shared_file

    def write_all_but_json(path, *args, **kwargs):
        if path.endswith(".json"):
            raise OSError(5, "Input/output error", path)
        real_write(path, *args, **kwargs)

    monkeypatch.setattr(rp, "atomic_write_shared_file", write_all_but_json)
    rec = rp.StatusRecorder(str(tmp_path), "gen", 0, is_leader=True)
    rec.record("ctx_0", 1024, "MISMATCH", "pair=13 layer=0")
    status = (tmp_path / "status" / "gen_0.status").read_text()
    assert status.startswith(
        "FAIL gen_0: 1 case(s) failed; first: peer=ctx_0 req_len=1024 MISMATCH"
    )


# --------------------------------------------------------------------------- #
# Bandwidth CSV parsing
# --------------------------------------------------------------------------- #
def test_parse_bandwidth_gbps_median(tmp_path):
    # C++ names timing CSVs "<instanceId>_<rank>_<tag>.csv" (instanceId is a
    # runtime UUID), so the parser must suffix-match, not expect "rank_*".
    path = tmp_path / "3c9f0e2a-1111-2222-3333-444455556666_2_recv.csv"
    path.write_text("RequestID,Bandwidth(Gbps),Delay(ms)\n1,80,0\n2,160,0\n3,240,0\n")
    # Gbps -> GB/s (/8); median of [10, 20, 30]
    assert rp.parse_bandwidth_gbps(str(tmp_path), 2) == 20.0


def test_parse_bandwidth_gbps_duplicate_columns_mean(tmp_path):
    # C++ repeats the Bandwidth(Gbps) column once per transmission; the parser
    # must average them per request (DictReader would keep only the last).
    (tmp_path / "uuid_0_recv.csv").write_text(
        "RequestID,Bandwidth(Gbps),Bandwidth(Gbps)\n1,80,240\n"
    )
    # mean(80, 240) = 160 Gbps -> /8 = 20 GB/s
    assert rp.parse_bandwidth_gbps(str(tmp_path), 0) == 20.0


def test_parse_bandwidth_gbps_rank_suffix_no_cross_match(tmp_path):
    # Rank 1 must not pick up rank 11's file (the suffix's leading "_").
    (tmp_path / "uuid_11_recv.csv").write_text("RequestID,Bandwidth(Gbps)\n1,80\n")
    assert rp.parse_bandwidth_gbps(str(tmp_path), 1) is None
    assert rp.parse_bandwidth_gbps(str(tmp_path), 11) == 10.0


def test_parse_bandwidth_gbps_missing_or_malformed(tmp_path):
    assert rp.parse_bandwidth_gbps(str(tmp_path), 0) is None
    (tmp_path / "uuid_0_recv.csv").write_text("RequestID,Delay(ms)\n1,0\n")
    assert rp.parse_bandwidth_gbps(str(tmp_path), 0) is None


def test_parse_python_bandwidth_gbps(tmp_path):
    # PerfLogManager gives TRTLLM_KVCACHE_TIME_OUTPUT_PATH top priority and
    # names task CSVs "<instanceUuid>_<rank>.csv" (no fixed prefix); the
    # parser identifies them by header columns, not name.
    (tmp_path / "cd93dae6-9d75-4b0e-8a89-2c9e2f0f1a2b_0.csv").write_text(
        "task_type,throughput_mbs\nKVSendTask,1024\nKVRecvTask,\n"
    )
    (tmp_path / "cd93dae6-9d75-4b0e-8a89-2c9e2f0f1a2b_1.csv").write_text(
        "task_type,throughput_mbs\nKVSendTask,3072\n"
    )
    # MiB/s -> GB/s (*1024^2/1e9); median of [1024, 3072] MiB/s = 2048 MiB/s
    expected = 2048 * 1024 * 1024 / 1e9
    assert abs(rp.parse_python_bandwidth_gbps(str(tmp_path)) - expected) < 1e-9
    assert rp.parse_python_bandwidth_gbps(str(tmp_path / "nowhere")) is None


def test_parse_python_bandwidth_gbps_ignores_cpp_csvs(tmp_path):
    # C++ send/recv and gen-summary CSVs share csv_dir; they lack the
    # task_type/throughput_mbs columns and must not contribute samples.
    (tmp_path / "uuid_0_recv.csv").write_text("RequestID,Bandwidth(Gbps)\n1,80\n")
    (tmp_path / "uuid_0_gen_transfer_summary.csv").write_text(
        "RequestID,gen_side_transfer_time(ms),kv_cache_size\n1,1.0,1024\n"
    )
    assert rp.parse_python_bandwidth_gbps(str(tmp_path)) is None


def test_parse_bandwidth_gbps_ignores_gen_summary(tmp_path):
    # "<uuid>_<rank>_gen_transfer_summary.csv" must not match the
    # "_<rank>_recv.csv" suffix.
    (tmp_path / "uuid_0_gen_transfer_summary.csv").write_text(
        "RequestID,gen_side_transfer_time(ms),kv_cache_size\n1,1.0,1024\n"
    )
    assert rp.parse_bandwidth_gbps(str(tmp_path), 0) is None


# --------------------------------------------------------------------------- #
# Schedule / timeout derivation
# --------------------------------------------------------------------------- #
def _plan(**overrides):
    plan = {
        "request_lengths": [64, 128],
        "warmup_requests": 1,
        "num_requests": 2,
        "n_pairs": 3,
        "wave_size": 2,
        "rendezvous_timeout_s": 600,
        "wireup_timeout_s": 300,
        "wave_timeout_s": 180,
        "setup_timeout_s": 600,
        "peer_progress_timeout_s": 900,
    }
    plan.update(overrides)
    return plan


def test_schedule_covers_all_cells_in_lockstep_order():
    plan = _plan()
    sched = rp._schedule(plan)
    # 2 lengths x (1 warmup + 2 measured) reps x 2 waves ([0,1] and [2])
    assert len(sched) == 2 * 3 * 2
    assert sched[0] == (0, 64, 0, [0, 1])
    assert sched[1] == (0, 64, 0, [2])
    assert sched[-1] == (1, 128, 2, [2])


def test_timeout_budgets():
    plan = _plan()
    # Peer count is deliberately absent: active peer progress refreshes this
    # bounded no-progress interval for every serialized waiter.
    assert rp.hello_timeout_s(plan) == 900
    # Only the schedule's FIRST rep pays the NIXL wire-up allowance.
    assert rp.wave_timeout_s(plan, 0, 0) == 180 + 300
    assert rp.wave_timeout_s(plan, 0, 1) == 180
    assert rp.wave_timeout_s(plan, 1, 0) == 180


@pytest.mark.parametrize("role", ["ctx", "gen"])
def test_peer_progress_marker_is_atomic_and_run_stamped(tmp_path, monkeypatch, role):
    monkeypatch.setenv("SLURM_JOB_ID", "111")
    runner = types.SimpleNamespace(
        role=role,
        is_leader=True,
        work_dir=str(tmp_path),
        server_idx=2,
    )
    rp.publish_peer_progress(runner, "peer_0 first wave")
    first = rp.read_peer_progress(str(tmp_path), role, 2)
    assert isinstance(first, int)

    rp.publish_peer_progress(runner, "peer_0 second wave")
    assert rp.read_peer_progress(str(tmp_path), role, 2) != first

    monkeypatch.setenv("SLURM_JOB_ID", "222")
    assert rp.read_peer_progress(str(tmp_path), role, 2) is None


def test_ctx_control_wait_refreshes_only_on_target_gen_progress(monkeypatch):
    class Again(Exception):
        pass

    class FakeSocket:
        def __init__(self):
            self.calls = 0

        def recv(self):
            self.calls += 1
            if self.calls <= 2:
                raise Again
            return rp.pack_msg(("done", {}), KEY)

    runner = types.SimpleNamespace(
        is_leader=True,
        work_dir="/unused",
        comm=types.SimpleNamespace(bcast=lambda value, root=0: value),
        _zmq=lambda: (types.SimpleNamespace(Again=Again), None),
    )
    progress = iter((10, 11, 11))
    monotonic = iter((0.0, 1.0, 2.0, 3.0))
    progress_reads = []

    def read_progress(work_dir, role, server_idx):
        progress_reads.append((role, server_idx))
        return next(progress)

    monkeypatch.setattr(rp, "read_peer_progress", read_progress)
    monkeypatch.setattr(rp.time, "monotonic", lambda: next(monotonic))
    arms = []

    def arm(what, seconds, python_alarm, publish_progress=True):
        arms.append((what, seconds, python_alarm, publish_progress))

    msg = rp._recv_ctx_control(
        runner,
        FakeSocket(),
        KEY,
        peer_idx=3,
        what="bye gen_3",
        timeout_s=5,
        arm=arm,
        refresh_from_gen_progress=True,
    )
    assert msg[0] == "done"
    assert arms == [
        ("bye gen_3", 5, False, True),
        ("bye gen_3", 5, False, False),
    ]
    assert progress_reads == [("gen", 3), ("gen", 3), ("gen", 3)]


def test_ctx_control_wait_times_out_without_progress(monkeypatch):
    class Again(Exception):
        pass

    class FakeSocket:
        def recv(self):
            raise Again

    runner = types.SimpleNamespace(
        is_leader=True,
        work_dir="/unused",
        comm=types.SimpleNamespace(bcast=lambda value, root=0: value),
        _zmq=lambda: (types.SimpleNamespace(Again=Again), None),
    )
    monotonic = iter((0.0, 6.0))
    monkeypatch.setattr(rp, "read_peer_progress", lambda work_dir, role, server_idx: None)
    monkeypatch.setattr(rp.time, "monotonic", lambda: next(monotonic))
    with pytest.raises(rp._Timeout, match="made no progress for 5s"):
        rp._recv_ctx_control(
            runner,
            FakeSocket(),
            KEY,
            peer_idx=3,
            what="hello gen_3",
            timeout_s=5,
            arm=lambda *args, **kwargs: None,
            refresh_from_gen_progress=True,
        )


def test_watchdog_tracks_each_phase_budget(monkeypatch):
    class FakeHangDetector:
        instance = None

        def __init__(self, timeout, on_detected):
            self.timeout = timeout
            self.on_detected = on_detected
            self.checkpoints = []
            FakeHangDetector.instance = self

        def start(self):
            pass

        def checkpoint(self):
            self.checkpoints.append(self.timeout)

        def cancel_task(self):
            pass

        def stop(self):
            pass

    api = types.SimpleNamespace(HangDetector=FakeHangDetector)
    monkeypatch.setattr(rp, "load_internal_apis", lambda: api)
    runner = types.SimpleNamespace(
        role="gen",
        is_leader=False,
        server_idx=0,
        side={"num_peers": 1},
        recorder=types.SimpleNamespace(record=lambda *args: None, finalize=lambda: None),
    )
    previous_alarm_handler = rp.signal.getsignal(rp.signal.SIGALRM)
    arm, disarm, stop, _ = rp._install_watchdog(runner, _plan(), rank=0)
    try:
        arm("setup", seconds=600)
        arm("first wave", seconds=480)
        arm("steady wave")
        assert FakeHangDetector.instance.checkpoints == [660, 540, 240]
    finally:
        disarm()
        stop()
        rp.signal.signal(rp.signal.SIGALRM, previous_alarm_handler)


# --------------------------------------------------------------------------- #
# Transfer ownership
# --------------------------------------------------------------------------- #
def _ctx_finish_runner(monkeypatch, check_status):
    events = []
    monkeypatch.setitem(
        sys.modules,
        "tensorrt_llm",
        types.SimpleNamespace(logger=types.SimpleNamespace(info=lambda *_args, **_kwargs: None)),
    )
    runner = object.__new__(rp.PrecheckRunner)
    runner.xcvr = types.SimpleNamespace(check_context_transfer_status=check_status)
    runner.llm_request_state = types.SimpleNamespace(DISAGG_TRANS_ERROR="error")
    runner.server_idx = 0
    runner.rank = 0
    runner._consensus_error = lambda err: None if err is None else repr(err)
    runner._free_all = lambda reqs: events.append(("free", sorted(reqs)))
    return runner, events


def test_ctx_finish_wave_frees_only_after_every_request_completes(monkeypatch):
    runner, events = _ctx_finish_runner(monkeypatch, lambda _n: ([101, 102], []))
    reqs = {
        0: types.SimpleNamespace(py_request_id=101, state="in_progress"),
        1: types.SimpleNamespace(py_request_id=102, state="in_progress"),
    }

    runner.ctx_finish_wave(reqs)

    assert events == [("free", [0, 1])]


def test_ctx_finish_wave_retains_pages_after_transfer_failure(monkeypatch):
    runner, events = _ctx_finish_runner(monkeypatch, lambda _n: ([101], [102]))
    reqs = {
        0: types.SimpleNamespace(py_request_id=101, state="in_progress"),
        1: types.SimpleNamespace(py_request_id=102, state="in_progress"),
    }

    with pytest.raises(rp._FatalTransferError, match=r"ctx transfer failed for pairs \[1\]"):
        runner.ctx_finish_wave(reqs)

    assert events == []


def test_ctx_finish_wave_block_all_requires_terminal_status(monkeypatch):
    # A request still nonterminal after block-all returns exceeded the
    # kv_transfer_timeout deadline (Python) or violated the true block-all
    # contract (C++); both classify as a page-retaining gate failure.
    runner, events = _ctx_finish_runner(monkeypatch, lambda _n: ([101], []))
    reqs = {
        0: types.SimpleNamespace(py_request_id=101, state="in_progress"),
        1: types.SimpleNamespace(py_request_id=102, state="in_progress"),
    }

    with pytest.raises(rp._FatalTransferError, match="block-all returned before terminal"):
        runner.ctx_finish_wave(reqs)

    assert events == []


def _gen_run_wave_runner(monkeypatch, outcome):
    requests = {}
    events = []
    states = types.SimpleNamespace(
        DISAGG_GENERATION_TRANS_COMPLETE="complete",
        DISAGG_TRANS_ERROR="error",
    )
    monkeypatch.setitem(
        sys.modules,
        "torch",
        types.SimpleNamespace(
            cuda=types.SimpleNamespace(synchronize=lambda: events.append("cuda_sync"))
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "tensorrt_llm",
        types.SimpleNamespace(logger=types.SimpleNamespace(info=lambda *_args, **_kwargs: None)),
    )

    def make_request(_is_ctx, rid, _req_len, _runtime, ctx_params=None):
        req = types.SimpleNamespace(py_request_id=rid, state="in_progress")
        requests[rid] = req
        return req

    monkeypatch.setattr(rp, "make_request", make_request)
    monkeypatch.setattr(rp, "add_sequence", lambda *_args: None)

    def check_status(_at_least_request_num):
        completed, failed, cancelled = outcome(requests)
        for rid in completed:
            requests[rid].state = states.DISAGG_GENERATION_TRANS_COMPLETE
        for rid in failed:
            requests[rid].state = states.DISAGG_TRANS_ERROR
        return completed, failed, [requests[rid] for rid in cancelled]

    runner = object.__new__(rp.PrecheckRunner)
    runner.runtime = "PYTHON"
    runner.kvm = object()
    runner.use_v2 = True
    runner.server_idx = 0
    runner.rank = 0
    runner.llm_request_state = states
    runner.plan = {"verify_data": False, "warmup_requests": 0}
    runner.xcvr = types.SimpleNamespace(
        request_and_receive_async=lambda _req: None,
        check_gen_transfer_status=check_status,
    )
    runner.comm = types.SimpleNamespace(allgather=lambda value: [value])
    runner._owned = lambda _wave: [0, 1]
    runner._pair_rid = lambda _peer, _li, _rep, pair: 101 + pair
    runner._consensus_error = lambda err: None if err is None else repr(err)
    runner._free_all = lambda reqs: events.append(("free", sorted(reqs)))
    return runner, events


def test_gen_run_wave_frees_only_after_every_receive_completes(monkeypatch):
    runner, events = _gen_run_wave_runner(monkeypatch, lambda _reqs: ([101, 102], [], []))

    ok, detail = runner.gen_run_wave(0, 0, 64, 0, [0, 1], {0: object(), 1: object()})

    assert ok and not detail
    assert events == ["cuda_sync", ("free", [0, 1])]


@pytest.mark.parametrize(
    ("outcome", "message"),
    (
        (lambda _reqs: ([101], [102], []), r"failed=\[102\]"),
        (lambda _reqs: ([101], [], [102]), r"cancelled=\[102\]"),
        # Nonterminal after the block-all deadline: a gate failure, not a
        # keep-polling condition.
        (lambda _reqs: ([101], [], []), r"missing=\[102\]"),
    ),
)
def test_gen_run_wave_retains_pages_without_all_successes(monkeypatch, outcome, message):
    runner, events = _gen_run_wave_runner(monkeypatch, outcome)

    with pytest.raises(rp._FatalTransferError, match=message):
        runner.gen_run_wave(0, 0, 64, 0, [0, 1], {0: object(), 1: object()})

    assert events == []


@pytest.mark.parametrize(
    ("failing_resolver", "message"),
    (
        ("runtime", "refusing to validate a runtime"),
        ("manager", "refusing to assume V1"),
    ),
)
def test_model_preference_resolution_fails_closed(monkeypatch, failing_resolver, message):
    def resolve_runtime(_shim, _model_cls, _hf_view):
        if failing_resolver == "runtime":
            raise RuntimeError("runtime resolution failed")

    def resolve_manager(_args, _model_cls, _hf_view):
        if failing_resolver == "manager":
            raise RuntimeError("manager resolution failed")
        return True

    api = types.SimpleNamespace(
        resolve_transceiver_runtime_auto=resolve_runtime,
        resolve_kv_cache_manager_v2_auto=resolve_manager,
        TorchLlmArgs=lambda **kwargs: types.SimpleNamespace(**kwargs),
        MTPDecodingConfig=lambda **kwargs: types.SimpleNamespace(**kwargs),
    )
    monkeypatch.setattr(rp, "load_internal_apis", lambda: api)
    monkeypatch.setattr(rp, "_lookup_model_cls", lambda _model_dir: (object(), object()))
    cache_cfg = types.SimpleNamespace(transceiver_runtime="auto")
    side = {
        "use_kv_cache_manager_v2": "auto",
        "parallel": {"tp": 1, "pp": 1, "cp": 1},
    }

    with pytest.raises(RuntimeError, match=message):
        rp.resolve_model_prefs("/model", side, cache_cfg)


# --------------------------------------------------------------------------- #
# Model preference resolution
# --------------------------------------------------------------------------- #
def test_resolve_model_prefs_allows_registered_class_without_preference_hook(monkeypatch):
    model_cls = type("ModelWithoutPreferenceHook", (), {})
    cache_cfg = types.SimpleNamespace(transceiver_runtime="CPP")
    calls = []

    def resolve_v2(shim, resolved_model_cls, pretrained_config):
        calls.append((shim, resolved_model_cls, pretrained_config))
        return False

    hf_view = object()
    monkeypatch.setattr(rp, "_lookup_model_cls", lambda _model_dir: (model_cls, hf_view))
    monkeypatch.setattr(
        rp,
        "load_internal_apis",
        lambda: types.SimpleNamespace(
            TorchLlmArgs=lambda **kwargs: types.SimpleNamespace(**kwargs),
            resolve_kv_cache_manager_v2_auto=resolve_v2,
        ),
    )

    use_v2 = rp.resolve_model_prefs(
        "/models/example",
        {
            "use_kv_cache_manager_v2": "auto",
            "parallel": {"tp": 1, "pp": 1, "cp": 1},
        },
        cache_cfg,
    )

    assert use_v2 is False
    assert len(calls) == 1
    assert calls[0][1:] == (model_cls, hf_view)


# --------------------------------------------------------------------------- #
# Transfer ownership
# --------------------------------------------------------------------------- #


def test_ctx_finish_wave_retains_pages_when_block_all_raises(monkeypatch):
    def check_status(_n):
        raise RuntimeError("interrupted")

    runner, events = _ctx_finish_runner(monkeypatch, check_status)
    reqs = {0: types.SimpleNamespace(py_request_id=101, state="in_progress")}

    with pytest.raises(rp._FatalTransferError, match="interrupted"):
        runner.ctx_finish_wave(reqs)

    assert events == []


def test_ctx_finish_wave_does_not_free_when_peer_rank_is_unsafe(monkeypatch):
    runner, events = _ctx_finish_runner(monkeypatch, lambda _n: ([101, 102], []))
    reqs = {
        0: types.SimpleNamespace(py_request_id=101, state="in_progress"),
        1: types.SimpleNamespace(py_request_id=102, state="in_progress"),
    }
    runner._consensus_error = lambda _err: "rank 1 did not prove completion"

    with pytest.raises(rp._FatalTransferError, match="rank 1 did not prove completion"):
        runner.ctx_finish_wave(reqs)

    assert events == []


def test_ctx_finish_wave_consensus_exception_is_fatal(monkeypatch):
    runner, events = _ctx_finish_runner(monkeypatch, lambda _n: ([101], []))
    reqs = {0: types.SimpleNamespace(py_request_id=101, state="in_progress")}

    def fail_consensus(_error):
        raise RuntimeError("MPI consensus failed")

    runner._consensus_error = fail_consensus

    with pytest.raises(rp._FatalTransferError, match="MPI consensus failed"):
        runner.ctx_finish_wave(reqs)

    assert events == []


def test_ctx_finish_wave_timeout_skips_consensus_and_free(monkeypatch):
    def check_status(_n):
        raise rp._Timeout("deadline")

    runner, events = _ctx_finish_runner(monkeypatch, check_status)
    consensus_calls = []
    runner._consensus_error = lambda err: consensus_calls.append(err)
    reqs = {0: types.SimpleNamespace(py_request_id=101, state="in_progress")}

    with pytest.raises(rp._Timeout, match="deadline"):
        runner.ctx_finish_wave(reqs)

    assert consensus_calls == []
    assert events == []


def test_ctx_run_wave_setup_error_retains_allocated_pages(monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "tensorrt_llm",
        types.SimpleNamespace(logger=types.SimpleNamespace(info=lambda *_args, **_kwargs: None)),
    )
    monkeypatch.setattr(
        rp,
        "make_request",
        lambda _is_ctx, rid, _req_len, _runtime: types.SimpleNamespace(
            py_request_id=rid, context_phase_params=None
        ),
    )
    monkeypatch.setattr(rp, "add_sequence", lambda *_args: None)
    monkeypatch.setattr(rp, "fill_request", lambda *_args: None)

    calls = {"send": 0, "free": 0}

    def respond(_req):
        calls["send"] += 1
        if calls["send"] == 2:
            raise RuntimeError("injected setup failure")

    runner = object.__new__(rp.PrecheckRunner)
    runner.runtime = "PYTHON"
    runner.kvm = object()
    runner.use_v2 = True
    runner.server_idx = 0
    runner.rank = 0
    runner.is_leader = True
    runner.side = {"parallel": {"enable_attention_dp": False}}
    runner.mapping = types.SimpleNamespace(pp_rank=0)
    runner.xcvr = types.SimpleNamespace(respond_and_send_async=respond)
    runner.comm = types.SimpleNamespace(
        gather=lambda obj, root=0: [obj],
        bcast=lambda obj, root=0: obj,
    )
    runner._owned = lambda _wave: [0, 1]
    runner._pair_rid = lambda _peer, _li, _rep, pair: 101 + pair
    runner._consensus_error = lambda err: None if err is None else repr(err)
    runner._free_all = lambda _reqs: calls.__setitem__("free", calls["free"] + 1)

    with pytest.raises(rp._FatalTransferError, match="injected setup failure"):
        runner.ctx_run_wave(0, 0, 64, 0, [0, 1])

    assert calls == {"send": 2, "free": 0}


def test_ctx_run_wave_post_dispatch_collective_error_is_fatal(monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "tensorrt_llm",
        types.SimpleNamespace(logger=types.SimpleNamespace(info=lambda *_args, **_kwargs: None)),
    )
    monkeypatch.setattr(
        rp,
        "make_request",
        lambda _is_ctx, rid, _req_len, _runtime: types.SimpleNamespace(
            py_request_id=rid, context_phase_params=object()
        ),
    )
    monkeypatch.setattr(rp, "add_sequence", lambda *_args: None)
    monkeypatch.setattr(rp, "fill_request", lambda *_args: None)

    runner = object.__new__(rp.PrecheckRunner)
    runner.runtime = "PYTHON"
    runner.kvm = object()
    runner.use_v2 = True
    runner.server_idx = 0
    runner.rank = 0
    runner.is_leader = True
    runner.side = {"parallel": {"enable_attention_dp": False}}
    runner.mapping = types.SimpleNamespace(pp_rank=0)
    runner.xcvr = types.SimpleNamespace(respond_and_send_async=lambda _req: None)
    runner.comm = types.SimpleNamespace(
        gather=lambda _obj, root=0: (_ for _ in ()).throw(RuntimeError("MPI gather failed")),
        bcast=lambda obj, root=0: obj,
    )
    runner._owned = lambda _wave: [0]
    runner._pair_rid = lambda *_args: 101
    runner._consensus_error = lambda _err: None

    with pytest.raises(rp._FatalTransferError, match="MPI gather failed"):
        runner.ctx_run_wave(0, 0, 64, 0, [0])


def test_gen_run_wave_checks_python_status_on_empty_owner_rank(monkeypatch):
    calls = []

    def outcome(requests):
        calls.append(dict(requests))
        return [], [], []

    runner, events = _gen_run_wave_runner(monkeypatch, outcome)
    runner._owned = lambda _wave: []

    ok, detail = runner.gen_run_wave(0, 0, 64, 0, [0, 1], {})

    assert ok and not detail
    assert calls == [{}]
    assert events == ["cuda_sync", ("free", [])]


def test_gen_run_wave_setup_error_retains_allocated_pages(monkeypatch):
    runner, events = _gen_run_wave_runner(monkeypatch, lambda _reqs: ([], [], []))
    calls = 0

    def receive(_req):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("injected setup failure")

    runner.xcvr.request_and_receive_async = receive

    with pytest.raises(rp._FatalTransferError, match="injected setup failure"):
        runner.gen_run_wave(0, 0, 64, 0, [0, 1], {0: object(), 1: object()})

    assert calls == 2
    assert events == []


def test_gen_run_wave_does_not_free_when_peer_rank_is_unsafe(monkeypatch):
    runner, events = _gen_run_wave_runner(monkeypatch, lambda _reqs: ([101, 102], [], []))
    consensus_calls = []

    def consensus(error):
        consensus_calls.append(error)
        # First call covers receive setup; the second is the transfer-release
        # proof and models another rank reporting a nonterminal request.
        return None if len(consensus_calls) == 1 else "rank 1 did not prove completion"

    runner._consensus_error = consensus

    with pytest.raises(rp._FatalTransferError, match="rank 1 did not prove completion"):
        runner.gen_run_wave(0, 0, 64, 0, [0, 1], {0: object(), 1: object()})

    assert consensus_calls == [None, None]
    assert events == ["cuda_sync"]


def test_gen_run_wave_transfer_consensus_exception_is_fatal(monkeypatch):
    runner, events = _gen_run_wave_runner(monkeypatch, lambda _reqs: ([101, 102], [], []))
    consensus_calls = 0

    def consensus(_error):
        nonlocal consensus_calls
        consensus_calls += 1
        if consensus_calls == 2:
            raise RuntimeError("MPI transfer consensus failed")
        return None

    runner._consensus_error = consensus

    with pytest.raises(rp._FatalTransferError, match="MPI transfer consensus failed"):
        runner.gen_run_wave(0, 0, 64, 0, [0, 1], {0: object(), 1: object()})

    assert events == ["cuda_sync"]


def test_gen_run_wave_timeout_skips_transfer_consensus_and_free(monkeypatch):
    def timeout(_reqs):
        raise rp._Timeout("deadline")

    runner, events = _gen_run_wave_runner(monkeypatch, timeout)
    consensus_calls = []

    def consensus(error):
        consensus_calls.append(error)
        return None

    runner._consensus_error = consensus

    with pytest.raises(rp._Timeout, match="deadline"):
        runner.gen_run_wave(0, 0, 64, 0, [0, 1], {0: object(), 1: object()})

    # Receive setup reaches consensus before block-all. The timeout itself
    # must propagate directly into the process-fatal path.
    assert consensus_calls == [None]
    assert events == []


def test_hard_abort_unquiesced_persists_verdict_before_abort(monkeypatch):
    class AbortSentinel(Exception):
        pass

    events = []
    recorder = types.SimpleNamespace(
        record=lambda *args: events.append(("record", *args)),
        finalize=lambda **kwargs: events.append(("finalize", kwargs)),
    )
    runner = types.SimpleNamespace(
        is_leader=True,
        recorder=recorder,
        work_dir="/tmp/precheck",
        use_v2=True,
        runtime="PYTHON",
        comm=object(),
        xcvr=types.SimpleNamespace(shutdown=lambda: events.append(("shutdown",))),
    )
    monkeypatch.setattr(rp.signal, "alarm", lambda seconds: events.append(("alarm", seconds)))
    monkeypatch.setattr(
        rp,
        "raise_abort_flag",
        lambda work_dir, reason: events.append(("abort_flag", work_dir, reason)),
    )
    monkeypatch.setattr(
        rp,
        "_coordinate_abort_after_leader_flush",
        lambda comm: events.append(("coordinate", comm)),
    )

    def abort_process(comm):
        events.append(("abort", comm))
        raise AbortSentinel

    monkeypatch.setattr(rp, "_hard_abort_process", abort_process)

    with pytest.raises(AbortSentinel):
        rp._hard_abort_unquiesced(
            runner,
            {"what": "ctx wave"},
            rp._FatalTransferError("completion unproven"),
        )

    assert events == [
        ("alarm", 0),
        ("record", "ctx wave", 0, "TRANSFER_ERROR", "completion unproven"),
        (
            "abort_flag",
            "/tmp/precheck",
            "ctx wave TRANSFER_ERROR: completion unproven",
        ),
        (
            "finalize",
            {
                "extra": {
                    "kv_cache_manager": "V2",
                    "transceiver_runtime": "PYTHON",
                }
            },
        ),
        ("coordinate", runner.comm),
        ("abort", runner.comm),
    ]


def test_hard_abort_unquiesced_still_aborts_when_status_write_fails(monkeypatch):
    class AbortSentinel(Exception):
        pass

    runner = types.SimpleNamespace(
        is_leader=True,
        recorder=types.SimpleNamespace(
            record=lambda *_args: (_ for _ in ()).throw(OSError("disk full")),
        ),
        work_dir="/tmp/precheck",
        use_v2=True,
        runtime="PYTHON",
        comm=object(),
    )
    monkeypatch.setattr(rp.signal, "alarm", lambda _seconds: None)
    monkeypatch.setattr(rp, "_coordinate_abort_after_leader_flush", lambda _comm: None)
    monkeypatch.setattr(
        rp,
        "_hard_abort_process",
        lambda _comm: (_ for _ in ()).throw(AbortSentinel()),
    )

    with pytest.raises(AbortSentinel):
        rp._hard_abort_unquiesced(
            runner,
            {"what": "ctx wave"},
            rp._FatalTransferError("completion unproven"),
        )


def test_ctx_peer_loop_reraises_fatal_transfer(monkeypatch):
    fatal = rp._FatalTransferError("not quiesced")
    runner = types.SimpleNamespace(
        side={"num_peers": 1},
        is_leader=False,
        recorder=types.SimpleNamespace(record=lambda *_args: None),
    )
    recorded = []

    def serve(*_args, **_kwargs):
        raise fatal

    monkeypatch.setattr(rp, "ctx_serve_peer", serve)

    with pytest.raises(rp._FatalTransferError, match="not quiesced"):
        rp._serve_gen_peers(
            runner,
            plan={},
            arm=lambda *_args, **_kwargs: None,
            disarm=lambda: None,
            record_peer_failure=lambda *args: recorded.append(args),
        )

    assert recorded == []


def test_gen_peer_loop_reraises_fatal_transfer(monkeypatch):
    fatal = rp._FatalTransferError("not quiesced")
    runner = types.SimpleNamespace(
        side={"num_peers": 1},
        recorder=types.SimpleNamespace(record=lambda *_args: None),
    )
    recorded = []
    monkeypatch.setattr(rp, "_consensus_abort_reason", lambda _runner: None)

    def run_peer(*_args, **_kwargs):
        raise fatal

    monkeypatch.setattr(rp, "gen_run_peer", run_peer)

    with pytest.raises(rp._FatalTransferError, match="not quiesced"):
        rp._drive_ctx_peers(
            runner,
            arm=lambda *_args, **_kwargs: None,
            disarm=lambda: None,
            record_peer_failure=lambda *args: recorded.append(args),
        )

    assert recorded == []


class _AbortSentinel(Exception):
    """Raised by a patched hard-abort function in place of ending the test process."""


@pytest.mark.parametrize("scenario", ["leader", "non_leader", "leader_cannot_record"])
def test_hard_abort_unhandled_records_the_error_then_aborts(tmp_path, monkeypatch, capfd, scenario):
    monkeypatch.setenv("SLURM_JOB_ID", "7")
    work = str(tmp_path)
    alarms, slept, aborted = [], [], []

    def abort_process(comm):
        aborted.append(comm)
        raise _AbortSentinel

    monkeypatch.setattr(rp.signal, "alarm", alarms.append)
    monkeypatch.setattr(rp, "time", types.SimpleNamespace(sleep=slept.append))
    monkeypatch.setattr(rp, "_hard_abort_process", abort_process)
    is_leader = scenario != "non_leader"
    runner = types.SimpleNamespace(
        role="ctx",
        server_idx=2,
        rank=0 if is_leader else 3,
        is_leader=is_leader,
        work_dir=work,
        comm=object(),
        recorder=rp.StatusRecorder(work, "ctx", 2, is_leader=is_leader),
    )
    if scenario == "leader_cannot_record":
        # The abort must still happen when the verdict cannot be recorded.
        def failing_record(*_args):
            raise RuntimeError("cannot record")

        runner.recorder.record = failing_record

    def publish_addr():
        raise FileExistsError(17, "File exists", "/work/rendezvous/.ctx2_gen0.addr.k3x9q1")

    with pytest.raises(FileExistsError) as raised:
        publish_addr()
    with pytest.raises(_AbortSentinel):
        rp._hard_abort_unhandled(runner, raised.value)

    assert aborted == [runner.comm]
    assert alarms == [0]  # a pending watchdog alarm must not interrupt the verdict write
    detail = "FileExistsError: [Errno 17] File exists: '/work/rendezvous/.ctx2_gen0.addr.k3x9q1'"
    err = capfd.readouterr().err
    assert f"] UNHANDLED_ERROR: {detail}" in err  # the gate greps this line
    assert "in publish_addr" in err  # the traceback names the raising frame
    if is_leader:  # peers fail fast, even when the verdict could not be recorded
        assert rp.abort_flag_reason(work) == f"ctx_2 UNHANDLED_ERROR: {detail}"
    if scenario == "leader":
        text, doc = _read_status(tmp_path, "ctx_2")
        assert text.startswith(
            f"FAIL ctx_2: 1 case(s) failed; first: peer=- req_len=0 UNHANDLED_ERROR: {detail}"
        )
        assert doc["overall"] == "FAIL"
    if scenario == "non_leader":
        # No verdict (only the leader writes one), but peers still fail fast.
        assert os.listdir(work) == ["precheck.abort"]
        assert rp.abort_flag_reason(work) == f"ctx_2 r3 UNHANDLED_ERROR: {detail}"
    # Only a non-leader waits, in case the leader failed too and is still writing its verdict.
    assert slept == ([rp.ABORT_COORDINATION_TIMEOUT_S] if scenario == "non_leader" else [])


@pytest.mark.parametrize("role", ["ctx", "gen"])
@pytest.mark.parametrize(
    ("error", "expected_handler"),
    [
        (FileExistsError(17, "File exists"), "_hard_abort_unhandled"),
        (RuntimeError("leader-only zmq bind failed"), "_hard_abort_unhandled"),
        (rp._FatalTransferError("not quiesced"), "_hard_abort_unquiesced"),
        (rp._Timeout("deadline"), "_hard_abort_unquiesced"),
    ],
    ids=["unhandled_oserror", "unhandled_other", "ownership_fatal", "ownership_timeout"],
)
def test_main_routes_a_peer_loop_error_to_a_hard_abort(monkeypatch, role, error, expected_handler):
    """The error may be this rank's alone; returning from main() would hang in MPI_Finalize."""

    def do_nothing(*_args, **_kwargs):
        pass

    def peer_loop(*_args):
        raise error

    # Stub out MPI, CUDA, the plan, the runner and the watchdog so main() runs on the CPU.
    ns = types.SimpleNamespace
    comm = ns(Get_rank=lambda: 0, Get_size=lambda: 1)
    monkeypatch.setitem(sys.modules, "mpi4py", ns(MPI=ns(COMM_WORLD=comm)))
    monkeypatch.setitem(
        sys.modules, "torch", ns(cuda=ns(set_device=do_nothing, device_count=lambda: 1))
    )
    monkeypatch.setitem(sys.modules, "tensorrt_llm", ns(logger=ns(set_level=do_nothing)))
    monkeypatch.setenv("UCX_PROTO_INFO", "used")  # main() setdefault()s it; monkeypatch undoes it
    plan = dict(_kv_shape=None, _model_dir=None, n_pairs=1, request_lengths=[1], setup_timeout_s=1)
    monkeypatch.setattr(rp, "load_plan", lambda _args: (plan, {"parallel": {"world_size": 1}}))
    runner = ns(
        role=role,
        server_idx=0,
        is_leader=True,
        use_v2=True,
        runtime="CPP",
        setup=do_nothing,
        _consensus_error=do_nothing,
    )
    monkeypatch.setattr(rp, "PrecheckRunner", lambda *_args: runner)
    # _install_watchdog returns (arm, disarm, stop, current_cell).
    monkeypatch.setattr(
        rp, "_install_watchdog", lambda *_args: (do_nothing,) * 3 + ({"what": "-"},)
    )
    monkeypatch.setattr(rp, "_serve_gen_peers" if role == "ctx" else "_drive_ctx_peers", peer_loop)
    calls = []
    for handler_name in ("_hard_abort_unhandled", "_hard_abort_unquiesced"):

        def fake_hard_abort(runner_arg, *args, handler_name=handler_name):
            calls.append((handler_name, runner_arg, args[-1]))  # the exception comes last
            raise _AbortSentinel

        monkeypatch.setattr(rp, handler_name, fake_hard_abort)

    with pytest.raises(_AbortSentinel):
        rp.main(["--role", role, "--server-idx", "0", "--config", "x", "--work-dir", "x"])

    assert calls == [(expected_handler, runner, error)]


# --------------------------------------------------------------------------- #
# Internal-API contract (imports tensorrt_llm; no GPU work)
# --------------------------------------------------------------------------- #
class TestInternalApiContract:
    @pytest.fixture(scope="class")
    def api(self):
        pytest.importorskip("tensorrt_llm")
        return rp.load_internal_apis()

    def test_loader_caches(self, api):
        assert rp.load_internal_apis() is api

    def test_create_kv_cache_transceiver_signature(self, api):
        import inspect

        params = inspect.signature(api.create_kv_cache_transceiver).parameters
        # Exactly the positional call shape PrecheckRunner.setup uses.
        assert list(params)[:5] == [
            "mapping",
            "dist",
            "kv_cache_manager",
            "attention_type",
            "cache_transceiver_config",
        ]

    def test_transceiver_interface_methods(self, api):
        import importlib

        mod = importlib.import_module(api.create_kv_cache_transceiver.__module__)
        base = mod.KvCacheTransceiver
        for meth in (
            "respond_and_send_async",
            "request_and_receive_async",
            "check_context_transfer_status",
            "check_gen_transfer_status",
        ):
            assert hasattr(base, meth), f"KvCacheTransceiver lost {meth}"

    @pytest.mark.parametrize(
        "manager_attr",
        [pytest.param("KVCacheManager", marks=pytest.mark.post_merge), "KVCacheManagerV2"],
    )
    def test_kv_cache_manager_ctor_kwargs(self, api, manager_attr):
        import inspect

        params = inspect.signature(getattr(api, manager_attr).__init__).parameters
        needed = {
            "num_layers",
            "num_kv_heads",
            "head_dim",
            "tokens_per_block",
            "max_seq_len",
            "max_batch_size",
            "mapping",
            "dtype",
            "spec_config",
        }
        if manager_attr == "KVCacheManagerV2":
            needed |= {"vocab_size", "is_disagg"}
        missing = needed - set(params)
        assert not missing, f"{manager_attr} ctor lost kwargs: {sorted(missing)}"

    def test_serving_resolvers(self, api):
        import inspect

        # The driver calls the serving resolver with real LLM args, the model
        # class, and its pretrained config.
        v2 = inspect.signature(api.resolve_kv_cache_manager_v2_auto).parameters
        assert list(v2)[:3] == ["llm_args", "model_cls", "pretrained_config"]
        assert all(p.default is not inspect.Parameter.empty for p in list(v2.values())[1:])
        rt = inspect.signature(api.resolve_transceiver_runtime_auto).parameters
        assert list(rt)[:1] == ["llm_args"] and len(rt) >= 3

    def test_model_preference_resolver_supports_v2(self, api, monkeypatch):
        class _PreferV2:
            @classmethod
            def get_preferred_kv_cache_manager_version(cls, pretrained_config=None):
                return "V2"

        monkeypatch.setattr(rp, "load_internal_apis", lambda: api)
        monkeypatch.setattr(
            rp,
            "_lookup_model_cls",
            lambda model_dir: (_PreferV2, types.SimpleNamespace()),
        )
        cache_cfg = api.CacheTransceiverConfig(backend="NIXL", transceiver_runtime="PYTHON")

        assert rp.resolve_model_prefs(
            "/tmp/dummy_model",
            {
                "use_kv_cache_manager_v2": "auto",
                "parallel": {"tp": 1, "pp": 1, "cp": 1},
            },
            cache_cfg,
        )

    def test_deepseek_v4_auto_selects_kv_cache_manager_v2(self, api, tmp_path):
        model_dir = tmp_path / "deepseek-v4"
        model_dir.mkdir()
        (model_dir / "config.json").write_text(
            json.dumps({"architectures": ["DeepseekV4ForCausalLM"]})
        )
        side = {
            "architecture": "LlamaForCausalLM",
            "use_kv_cache_manager_v2": "auto",
            "parallel": {"tp": 1, "pp": 1, "cp": 1},
        }
        cache_cfg = api.CacheTransceiverConfig(backend="NIXL", transceiver_runtime="PYTHON")

        assert rp.resolve_model_prefs(str(model_dir), side, cache_cfg) is True

    @pytest.mark.parametrize("role", ["ctx", "gen"])
    @pytest.mark.parametrize(
        "config_path",
        [pytest.param(path, id=f"{suite}/{path.stem}") for suite, path in _DEEPSEEK_V4_CONFIGS],
    )
    def test_deepseek_v4_declared_architecture_without_checkpoint(
        self, api: object, tmp_path: Path, role: str, config_path: Path
    ) -> None:
        """All DeepSeek V4 disagg configurations resolve V2/PYTHON without weights."""
        import yaml

        cfg = yaml.safe_load(config_path.read_text())
        assert rp.pcfg.resolve_model_dir(cfg, llm_models_root=str(tmp_path)) is None
        side = rp.pcfg.side_plan(rp.pcfg.resolve_plan(cfg), role)
        assert side["architecture"] == "DeepseekV4ForCausalLM"
        cache_cfg = api.CacheTransceiverConfig(**side["cache_transceiver_config"])
        assert rp.resolve_model_prefs(None, side, cache_cfg) is True
        assert cache_cfg.transceiver_runtime == "PYTHON"

    def test_resolved_contract_includes_pipelined_runtime_promotion(self, api: object) -> None:
        """Record the final Python runtime when pipelining promotes an unset runtime."""
        cfg = {
            "hardware": {"gpus_per_node": 1, "num_ctx_servers": 1, "num_gen_servers": 1},
            "worker_config": {
                role: {
                    "cache_transceiver_config": {
                        "backend": "NIXL",
                        "transceiver_runtime": None,
                        "enable_pipelined_transfer": True,
                    },
                    "kv_cache_config": {"use_kv_cache_manager_v2": True},
                }
                for role in ("ctx", "gen")
            },
        }
        runner = rp.PrecheckRunner.__new__(rp.PrecheckRunner)
        runner.plan = rp.pcfg.resolve_plan(cfg)
        runner.role, runner.is_leader = "ctx", False
        resolved = runner._resolve_transfer_config(dict(rp.pcfg.FALLBACK_KV_SHAPE))
        assert resolved.transceiver_runtime == "PYTHON"
        assert runner.transfer_contract["ctx"]["runtime"] == "PYTHON"
        assert runner.transfer_contract["gen"]["runtime"] == "PYTHON"

    def test_enum_members(self, api):
        for enum, members in (
            (api.DataType, ("FP8", "HALF", "BF16")),
            (api.CacheTypeCpp, ("SELF", "SELFKONLY")),
            (api.AttentionTypeCpp, ("DEFAULT", "MLA")),
            (api.LlmRequestState, ("DISAGG_GENERATION_TRANS_COMPLETE", "DISAGG_TRANS_ERROR")),
            (
                api.LlmRequestType,
                ("LLMREQUEST_TYPE_CONTEXT_ONLY", "LLMREQUEST_TYPE_GENERATION_ONLY"),
            ),
        ):
            for m in members:
                assert hasattr(enum, m), f"{enum} lost member {m}"

    def test_hang_detector_surface(self, api):
        import inspect

        params = inspect.signature(api.HangDetector.__init__).parameters
        assert {"timeout", "on_detected"} <= set(params)
        for meth in ("start", "checkpoint", "cancel_task", "stop"):
            assert hasattr(api.HangDetector, meth), f"HangDetector lost {meth}"

    def test_config_constructors(self, api):
        cache_cfg = api.CacheTransceiverConfig(backend="UCX", max_tokens_in_buffer=1024)
        assert hasattr(cache_cfg, "transceiver_runtime")
        llm_args = api.TorchLlmArgs(model="/tmp/model", tensor_parallel_size=2)
        assert llm_args.tensor_parallel_size == 2
        api.KvCacheConfigCpp(max_tokens=64, enable_block_reuse=False)
        api.MTPDecodingConfig(num_nextn_predict_layers=1)
        api.Mapping(
            world_size=1,
            rank=0,
            gpus_per_node=1,
            tp_size=1,
            pp_size=1,
            cp_size=1,
            enable_attention_dp=False,
        )
        assert hasattr(api.Distributed, "get")

    def test_local_address_helpers_contract(self, api) -> None:
        ip = api.get_local_ip()
        assert isinstance(ip, str)
        assert isinstance(ipaddress.ip_address(ip), ipaddress.IPv4Address)
        local_addrs = rp._local_unicast_ipv4s()
        assert ipaddress.IPv4Address("255.255.255.255") not in local_addrs
        assert ipaddress.IPv4Address("127.0.0.1") not in local_addrs

    def test_load_internal_apis_and_watchdog_setup_on_rc7_surface(
        self, api, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Real loader + _install_watchdog must succeed without rc9-only init symbols."""
        import tensorrt_llm._torch.distributed.initialization as dist_init

        monkeypatch.setattr(rp, "_INTERNAL_APIS", None)
        monkeypatch.delattr(dist_init, "_resolve_verified_local_unicast_addr", raising=False)
        runner = types.SimpleNamespace(
            role="gen",
            is_leader=False,
            server_idx=0,
            side={"num_peers": 1},
            recorder=types.SimpleNamespace(record=lambda *args: None, finalize=lambda: None),
        )
        previous_alarm_handler = rp.signal.getsignal(rp.signal.SIGALRM)
        disarm = stop = None
        try:
            arm, disarm, stop, _ = rp._install_watchdog(runner, _plan(), rank=0)
            arm("setup", seconds=600)
            assert rp._INTERNAL_APIS is not None
            assert callable(rp._INTERNAL_APIS.get_local_ip)
        finally:
            if disarm is not None:
                disarm()
            if stop is not None:
                stop()
            rp.signal.signal(rp.signal.SIGALRM, previous_alarm_handler)

    def test_params_wire_roundtrip_through_real_bindings(self, api):
        source = api.DisaggregatedParams(
            ctx_request_id=42,
            first_gen_tokens=[7, 8],
            opaque_state=EMPTY_DATA_TRANSCEIVER_STATE,
            draft_tokens=[9],
            ctx_dp_rank=1,
            ctx_info_endpoint="tcp://host:1234",
        ).get_context_phase_params()
        restored = rp.params_from_wire(rp.params_to_wire(source))
        assert rp.params_to_wire(restored) == rp.params_to_wire(source)

    def test_make_request_shapes(self, api):
        ctx_req = rp.make_request(True, rid=11, req_len=8, runtime="CPP")
        assert ctx_req.py_request_id == 11
        py_ctx = rp.make_request(True, rid=12, req_len=8, runtime="PYTHON")
        assert py_ctx.py_disaggregated_params.request_type == "context_only"
        ctx_params = api.DisaggregatedParams(
            ctx_request_id=13,
            first_gen_tokens=[1],
            opaque_state=EMPTY_DATA_TRANSCEIVER_STATE,
            ctx_dp_rank=0,
        ).get_context_phase_params()
        gen_req = rp.make_request(False, rid=13, req_len=8, runtime="CPP", ctx_params=ctx_params)
        assert gen_req.py_request_id == 13
        py_gen = rp.make_request(False, rid=14, req_len=8, runtime="PYTHON", ctx_params=ctx_params)
        assert py_gen.py_disaggregated_params.request_type == "generation_only"


@pytest.mark.parametrize(
    "model_dir,declared,registered,expected",
    [
        (None, "Declared", True, True),
        ("/checkpoint", "Declared", True, False),
        (None, None, False, None),
        (None, "Unknown", False, None),
        ("/checkpoint", "Declared", False, None),
    ],
)
def test_architecture_fallback_precedence(
    monkeypatch: pytest.MonkeyPatch,
    model_dir: str | None,
    declared: str | None,
    registered: bool,
    expected: bool | None,
) -> None:
    """Checkpoint identity wins; unknown or missing identity still fails closed."""
    checkpoint_cls = object() if model_dir and registered else None
    declared_cls = object() if registered or model_dir else None
    view = object() if model_dir else None
    registry_calls = []
    resolver_calls = []

    def get_registered_model_class(name: str) -> object | None:
        """Record the full scalar used to select the exact declared class."""
        registry_calls.append(name)
        assert name == declared
        return declared_cls

    def resolve_v2(args: object, cls: object, config: object) -> bool:
        """Capture the identity and checkpoint view passed to serving's resolver."""
        resolver_calls.append((cls, config))
        return cls is declared_cls

    monkeypatch.setattr(rp, "_lookup_model_cls", lambda _: (checkpoint_cls, view))
    api = types.SimpleNamespace(
        get_registered_model_class=get_registered_model_class,
        TorchLlmArgs=lambda **kwargs: types.SimpleNamespace(**kwargs),
        resolve_kv_cache_manager_v2_auto=resolve_v2,
    )
    monkeypatch.setattr(rp, "load_internal_apis", lambda: api)
    side = {
        "architecture": declared,
        "use_kv_cache_manager_v2": "auto",
        "parallel": {"tp": 1, "pp": 1, "cp": 1},
    }
    cache_cfg = types.SimpleNamespace(transceiver_runtime="PYTHON")
    if expected is None:
        with pytest.raises(RuntimeError, match="refusing to assume V1"):
            rp.resolve_model_prefs(model_dir, side, cache_cfg)
        assert not resolver_calls
    else:
        assert rp.resolve_model_prefs(model_dir, side, cache_cfg) is expected
        assert resolver_calls == [(checkpoint_cls if model_dir else declared_cls, view)]
    assert registry_calls == ([declared] if model_dir is None and declared else [])


@pytest.mark.parametrize("failure", ["resolution", "rank_contract", "api_import"])
def test_setup_rejects_rank_divergence_before_construction(
    monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    """All ranks synchronize local errors before entering GPU constructors."""
    runner = rp.PrecheckRunner.__new__(rp.PrecheckRunner)
    runner.transfer_contract = {"ctx": {"use_v2": True}}
    calls = []

    def allgather(value: object) -> list:
        """Emulate one remote rank disagreeing at the correct collective."""
        calls.append(value)
        if len(calls) == 1:
            return [value, "missing architecture" if failure == "resolution" else ""]
        return [value, {"ctx": {"use_v2": False}}]

    runner.comm = types.SimpleNamespace(allgather=allgather)
    if failure != "api_import":
        runner._resolve_transfer_config = lambda shape: object()

    def load_api() -> object:
        """Fail the real preparation import when testing rank-local errors."""
        if failure == "api_import":
            raise ImportError("native binding unavailable")
        return types.SimpleNamespace()

    monkeypatch.setattr(rp, "load_internal_apis", load_api)
    with pytest.raises(
        RuntimeError,
        match=(
            "configuration resolution"
            if failure != "rank_contract"
            else "contract mismatch within instance"
        ),
    ):
        runner.setup({}, 32)
    assert len(calls) == (2 if failure == "rank_contract" else 1)


@pytest.mark.parametrize("role", ["ctx", "gen"])
def test_resolved_contract_preserves_role_asymmetry(
    monkeypatch: pytest.MonkeyPatch, role: str
) -> None:
    """Both peers derive the same full contract despite role and path differences."""
    import precheck_config as pcfg

    cfg = {
        "metadata": {"architecture": "Example"},
        "hardware": {"gpus_per_node": 1, "num_ctx_servers": 1, "num_gen_servers": 1},
        "worker_config": {
            side: {
                "cache_transceiver_config": {
                    "backend": "DEFAULT",
                    "transceiver_runtime": "CPP" if side == "ctx" else "PYTHON",
                },
                "kv_cache_config": {
                    "use_kv_cache_manager_v2": side == "gen",
                    "dtype": "half" if side == "ctx" else "fp16",
                },
            }
            for side in ("ctx", "gen")
        },
    }

    def make_cache_config(**kwargs: object) -> object:
        """Stand in for external pydantic config with its backend resolver surface."""
        return types.SimpleNamespace(**kwargs, _resolve_default_backend=lambda: ("NIXL", None))

    monkeypatch.setattr(
        rp,
        "load_internal_apis",
        lambda: types.SimpleNamespace(
            CacheTransceiverConfig=make_cache_config,
            resolve_cache_transceiver_config=lambda cfg: None,
            get_registered_model_class=lambda name: object(),
        ),
    )
    runner = rp.PrecheckRunner.__new__(rp.PrecheckRunner)
    runner.plan = pcfg.resolve_plan(cfg)
    runner.role, runner.is_leader = role, False
    shape = dict(pcfg.FALLBACK_KV_SHAPE, source="different local path")
    resolved = runner._resolve_transfer_config(shape)
    assert runner.use_v2 is (role == "gen")
    assert resolved.transceiver_runtime == ("CPP" if role == "ctx" else "PYTHON")
    expected = {"backend": "NIXL", "kv_dtype": "fp16"}
    assert runner.transfer_contract["ctx"] == dict(expected, use_v2=False, runtime="CPP")
    assert runner.transfer_contract["gen"] == dict(expected, use_v2=True, runtime="PYTHON")
    assert "source" not in runner.transfer_contract["kv_shape"]


@pytest.mark.parametrize("invalid_role", ["ctx", "gen"])
@pytest.mark.parametrize(
    "use_v2,runtime,pipelined,error",
    [
        (False, "PYTHON", False, "Python transceiver requires KVCacheManagerV2"),
        (False, None, True, "Python transceiver requires KVCacheManagerV2"),
        (True, "CPP", False, "KVCacheManagerV2 requires"),
    ],
)
def test_setup_rejects_invalid_manager_runtime_before_construction(
    monkeypatch: pytest.MonkeyPatch,
    invalid_role: str,
    use_v2: bool,
    runtime: str | None,
    pipelined: bool,
    error: str,
) -> None:
    """Reject either peer's invalid resolved pairing before GPU construction."""
    cfg = {
        "hardware": {"gpus_per_node": 1, "num_ctx_servers": 1, "num_gen_servers": 1},
        "worker_config": {
            role: {
                "cache_transceiver_config": {
                    "backend": "NIXL",
                    "transceiver_runtime": runtime if role == invalid_role else "CPP",
                    "enable_pipelined_transfer": pipelined if role == invalid_role else False,
                },
                "kv_cache_config": {
                    "use_kv_cache_manager_v2": use_v2 if role == invalid_role else False,
                },
            }
            for role in ("ctx", "gen")
        },
    }

    def make_cache_config(**kwargs: object) -> types.SimpleNamespace:
        return types.SimpleNamespace(**kwargs, _resolve_default_backend=lambda: ("NIXL", None))

    def resolve_cache_config(cache_cfg: types.SimpleNamespace) -> None:
        if cache_cfg.enable_pipelined_transfer:
            cache_cfg.transceiver_runtime = "PYTHON"

    def forbid_construction(**kwargs: object) -> None:
        pytest.fail("Invalid configuration reached GPU/distributed resource construction")

    monkeypatch.setattr(
        rp,
        "load_internal_apis",
        lambda: types.SimpleNamespace(
            CacheTransceiverConfig=make_cache_config,
            resolve_cache_transceiver_config=resolve_cache_config,
            Mapping=forbid_construction,
        ),
    )
    runner = rp.PrecheckRunner.__new__(rp.PrecheckRunner)
    runner.plan = rp.pcfg.resolve_plan(cfg)
    runner.role, runner.is_leader = "ctx", False
    errors: list[str] = []

    def allgather(value: str) -> list[str]:
        errors.append(value)
        return [value]

    runner.comm = types.SimpleNamespace(allgather=allgather)
    with pytest.raises(RuntimeError, match=error):
        runner.setup(dict(rp.pcfg.FALLBACK_KV_SHAPE), 32)
    assert len(errors) == 1
    assert error in errors[0]


def _make_ctx_leader_runner(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    role: str = "ctx",
    num_peers: int = 1,
    plan: Optional[dict] = None,
) -> rp.PrecheckRunner:
    """Construct an initialized rank-0 PrecheckRunner with a stub MPI communicator."""
    monkeypatch.setitem(sys.modules, "mpi4py", types.SimpleNamespace(MPI=None))
    args = rp.parse_args(
        [
            "--role",
            role,
            "--server-idx",
            "0",
            "--config",
            str(tmp_path / "precheck.yaml"),
            "--work-dir",
            str(tmp_path),
        ]
    )
    return rp.PrecheckRunner(
        args,
        {} if plan is None else plan,
        {"role": role, "num_peers": num_peers},
        types.SimpleNamespace(Get_rank=lambda: 0, bcast=lambda val, root=0: val),
    )


def _patch_precheck_net(
    monkeypatch: pytest.MonkeyPatch,
    *,
    local_ipv4s: list[str],
    get_local_ip_fn,
    getaddrinfo_fn=None,
) -> None:
    """Stub psutil, socket.getaddrinfo, and load_internal_apis().get_local_ip."""
    psutil_mod = types.ModuleType("psutil")
    addrs = [types.SimpleNamespace(family=socket.AF_INET, address=a) for a in local_ipv4s]
    psutil_mod.net_if_addrs = lambda: {"eth0": addrs}
    monkeypatch.setitem(sys.modules, "psutil", psutil_mod)
    if getaddrinfo_fn is None:

        def _no_dns(*_args: object, **_kwargs: object) -> list:
            raise OSError("stubbed getaddrinfo")

        getaddrinfo_fn = _no_dns
    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo_fn)
    verified_set = {
        str(ip)
        for a in local_ipv4s
        for ip in (ipaddress.ip_address(a),)
        if isinstance(ip, ipaddress.IPv4Address)
        and not (
            ip.is_loopback
            or ip.is_unspecified
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_reserved
        )
    }
    monkeypatch.setattr(
        rp,
        "load_internal_apis",
        lambda: types.SimpleNamespace(
            get_local_ip=get_local_ip_fn,
            resolve_verified_local_unicast_addr=lambda ip: ip if ip in verified_set else None,
        ),
    )


def _run_serve_gen_peers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, num_peers: int = 1
) -> dict:
    """Run _serve_gen_peers through ZMQ bind/publish and return the written addr JSON."""
    pytest.importorskip("zmq")
    monkeypatch.setenv("SLURM_JOB_ID", "4242")
    runner = _make_ctx_leader_runner(tmp_path, monkeypatch, num_peers=num_peers)
    bound_socks = []
    monkeypatch.setattr(
        rp, "ctx_serve_peer", lambda r, sock, peer_idx, arm, disarm, key: bound_socks.append(sock)
    )
    try:
        rp._serve_gen_peers(
            runner,
            {},
            lambda *a, **k: None,
            lambda: None,
            lambda peer, exc: pytest.fail(f"unexpected peer failure: {peer} {exc}"),
        )
    finally:
        for sock in bound_socks:
            if sock is not None:
                sock.close(linger=0)
    return json.loads(Path(rp.addr_path(str(tmp_path), 0, 0)).read_text())


def test_serve_gen_peers_publishes_verified_routable_ip_over_slurm_nodename(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Publish the verified local IPv4 address instead of SLURMD_NODENAME."""
    monkeypatch.setenv("SLURMD_NODENAME", "compute-node-stale")
    _patch_precheck_net(
        monkeypatch,
        local_ipv4s=["10.20.30.40"],
        get_local_ip_fn=lambda: "10.20.30.40",
    )
    addr = _run_serve_gen_peers(tmp_path, monkeypatch)
    assert addr["host"] == "10.20.30.40"
    assert isinstance(addr["port"], int) and addr["port"] > 0


def test_serve_gen_peers_prefers_hostname_fabric_on_multi_nic(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Resolve SLURMD_NODENAME on ctx first so multi-NIC keeps the peer fabric IP."""
    monkeypatch.setenv("SLURMD_NODENAME", "ctx01")
    _patch_precheck_net(
        monkeypatch,
        local_ipv4s=["127.0.1.1", "10.200.1.23", "192.168.80.23"],
        get_local_ip_fn=lambda: pytest.fail(
            "get_local_ip must not run when SLURMD_NODENAME resolves to a local NIC"
        ),
        getaddrinfo_fn=lambda *_args, **_kwargs: [
            (socket.AF_INET, socket.SOCK_STREAM, 0, "", ("127.0.1.1", 0)),
            (socket.AF_INET, socket.SOCK_STREAM, 0, "", ("198.51.100.9", 0)),
            (socket.AF_INET, socket.SOCK_STREAM, 0, "", ("192.168.80.23", 0)),
        ],
    )
    addr = _run_serve_gen_peers(tmp_path, monkeypatch)
    assert addr["host"] == "192.168.80.23"
    assert addr["nodename"] == "ctx01"
    assert addr["local_addrs"] == ["10.200.1.23", "192.168.80.23"]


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
def test_gen_open_session_multi_nic_dns_views(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    ctx_dns_ip: str,
    probe_ip: str,
    gen_dns_ip: str,
    expected_host: str,
    expected_dial_ip: str,
) -> None:
    """Gen honors its DNS match for multi-NIC ctx iff ctx owns that address."""
    zmq = pytest.importorskip("zmq")
    monkeypatch.setenv("SLURM_JOB_ID", "4244")
    monkeypatch.setenv("SLURMD_NODENAME", "ctx01")
    _patch_precheck_net(
        monkeypatch,
        local_ipv4s=["192.0.2.7", "198.51.100.7"],
        get_local_ip_fn=lambda: probe_ip,
        getaddrinfo_fn=lambda *_args, **_kwargs: [
            (socket.AF_INET, socket.SOCK_STREAM, 0, "", (ctx_dns_ip, 0)),
        ],
    )
    addr = _run_serve_gen_peers(tmp_path, monkeypatch)
    port = addr["port"]
    key = bytes.fromhex(addr["key"])
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *_args, **_kwargs: [(socket.AF_INET, socket.SOCK_STREAM, 0, "", (gen_dns_ip, 0))],
    )
    dialed: list[str] = []

    class _RecordingReq:
        def setsockopt(self, *args: object, **kwargs: object) -> None:
            pass

        def connect(self, endpoint: str) -> None:
            dialed.append(endpoint)

        def send(self, data: bytes) -> None:
            msg = rp.unpack_msg(data, key)
            assert msg[0] == "hello"

        def recv(self) -> bytes:
            return rp.pack_msg(
                ("welcome", {"fingerprint": "fp", "transfer_contract": {}}),
                key,
            )

        def close(self, *args: object, **kwargs: object) -> None:
            pass

    gen_runner = _make_ctx_leader_runner(
        tmp_path,
        monkeypatch,
        role="gen",
        num_peers=1,
        plan={"fingerprint": "fp", "rendezvous_timeout_s": 5, "peer_progress_timeout_s": 5},
    )
    monkeypatch.setattr(
        zmq.Context,
        "instance",
        classmethod(lambda cls: types.SimpleNamespace(socket=lambda kind: _RecordingReq())),
    )
    sock = None
    try:
        sock, _ = rp._gen_open_session(
            gen_runner,
            0,
            lambda *a, **k: None,
        )
    finally:
        if sock is not None:
            sock.close(linger=0)
    assert dialed == [f"tcp://{expected_dial_ip}:{port}"]
    assert addr["host"] == expected_host


def test_serve_gen_peers_falls_back_when_local_ip_is_unverified(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep SLURMD_NODENAME when no local unicast IPv4 interface exists."""
    monkeypatch.setenv("SLURMD_NODENAME", "compute-node-01")
    _patch_precheck_net(
        monkeypatch,
        local_ipv4s=[],
        get_local_ip_fn=lambda: "203.0.113.77",
        getaddrinfo_fn=lambda *_args, **_kwargs: [
            (socket.AF_INET, socket.SOCK_STREAM, 0, "", ("198.51.100.9", 0)),
        ],
    )
    addr = _run_serve_gen_peers(tmp_path, monkeypatch)
    assert addr["host"] == "compute-node-01"
    assert isinstance(addr["port"], int) and addr["port"] > 0


def test_serve_gen_peers_honors_explicit_ipv4_slurm_nodename(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Honor an IPv4 literal in SLURMD_NODENAME without calling load_internal_apis."""
    monkeypatch.setenv("SLURMD_NODENAME", "192.0.2.9")
    monkeypatch.setattr(
        rp,
        "load_internal_apis",
        lambda: pytest.fail("load_internal_apis must not be called for an IPv4 literal"),
    )
    addr = _run_serve_gen_peers(tmp_path, monkeypatch)
    assert addr["host"] == "192.0.2.9"


def test_serve_gen_peers_propagates_unexpected_resolver_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Let unexpected discovery errors propagate instead of falling back to hostname."""
    monkeypatch.setenv("SLURMD_NODENAME", "compute-node-stale")

    def _boom() -> str:
        raise RuntimeError("boom")

    _patch_precheck_net(
        monkeypatch,
        local_ipv4s=["10.20.30.40"],
        get_local_ip_fn=_boom,
    )
    with pytest.raises(RuntimeError, match="boom"):
        _run_serve_gen_peers(tmp_path, monkeypatch)


def test_serve_gen_peers_propagates_zmq_bind_error_without_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bind wildcard once and propagate ZMQ bind errors without hostname fallback."""
    zmq = pytest.importorskip("zmq")
    monkeypatch.setenv("SLURM_JOB_ID", "4243")
    monkeypatch.setenv("SLURMD_NODENAME", "compute-node-01")
    _patch_precheck_net(
        monkeypatch,
        local_ipv4s=["10.20.30.40"],
        get_local_ip_fn=lambda: "10.20.30.40",
    )
    runner = _make_ctx_leader_runner(tmp_path, monkeypatch, num_peers=2)
    bind_calls = []

    class _FailingSocket:
        def setsockopt(self, *args: object, **kwargs: object) -> None:
            pass

        def bind_to_random_port(self, addr: str) -> int:
            bind_calls.append(addr)
            raise zmq.ZMQError(errno.EADDRINUSE)

    monkeypatch.setattr(
        zmq.Context,
        "instance",
        classmethod(lambda cls: types.SimpleNamespace(socket=lambda kind: _FailingSocket())),
    )
    with pytest.raises(zmq.ZMQError) as exc_info:
        rp._serve_gen_peers(
            runner,
            {},
            lambda *a, **k: None,
            lambda: None,
            lambda peer, exc: pytest.fail(f"unexpected peer failure: {peer} {exc}"),
        )
    assert exc_info.value.errno == errno.EADDRINUSE
    assert bind_calls == ["tcp://*"]
