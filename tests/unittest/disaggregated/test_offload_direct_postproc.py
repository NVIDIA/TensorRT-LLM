# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only unit and multi-rank ADP E2E tests for hardened offload direct postproc push."""

from __future__ import annotations

import asyncio
import json
import os
import pickle
import socket
import stat
import threading
import time
from types import SimpleNamespace

import pytest
import torch
import yaml
import zmq

from tensorrt_llm._torch.pyexecutor.llm_request import LlmResponse, LlmResult
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm._torch.pyexecutor.request_delivery import ResponseChannel
from tensorrt_llm.bindings import executor as tllm
from tensorrt_llm.commands import serve as serve_mod
from tensorrt_llm.executor.base_worker import BaseWorker
from tensorrt_llm.executor.direct_postproc import (
    FRAME_DIRECT_RESPONSES,
    DirectPostprocSender,
    Rank0DirectControlServer,
    _DirectPyResult,
    assert_non_wildcard_tcp_endpoint,
    build_direct_reg_fp_msg,
    decode_reg_fp_dp,
    decode_response_item,
    derive_offload_keys,
    encode_response_item,
    pack_direct_frame,
    read_signed_manifest,
    resolve_offload_bind_ip,
    unpack_direct_frame,
    write_signed_manifest,
)
from tensorrt_llm.executor.ipc import FusedIpcQueue, HmacVerificationError, IpcQueue, ZeroMqQueue
from tensorrt_llm.executor.logprobs import Logprob, reduce_prompt_logprobs
from tensorrt_llm.executor.request import GenerationRequest, PostprocArgs, PostprocParams
from tensorrt_llm.executor.utils import ErrorResponse, OffloadWorkerConfig, namespace_client_id
from tensorrt_llm.executor.worker import _incoming_requests
from tensorrt_llm.llmapi.disagg_utils import extract_disagg_cfg
from tensorrt_llm.llmapi.engine_client.postproc_worker import PostprocWorker
from tensorrt_llm.llmapi.engine_client.proxy import GenerationExecutorProxy
from tensorrt_llm.sampling_params import SamplingParams
from tensorrt_llm.serve._offload_frontend import (
    OffloadGenFrontendManager,
    _ensure_private_dir,
    maybe_rewrite_offloaded_gen_urls,
    run_offload_attached_frontend,
)

pytestmark = pytest.mark.cpu_only


def _base_cfg() -> dict:
    return {
        "hostname": "localhost",
        "port": 8000,
        "internal_request_auth_key": "test-cluster-secret",
        "context_servers": {"num_instances": 1, "urls": ["ctx0:8001"]},
        "generation_servers": {
            "num_instances": 1,
            "urls": ["gen0:8003"],
            "num_serve_frontends": 3,
            "num_postprocess_workers": 2,
        },
    }


def _synth_rsp(rid: int, cid: int, toks: list[int], is_final: bool, **py_kw) -> LlmResponse:
    res = tllm.Result()
    res.is_final, res.output_token_ids = is_final, [list(toks)]
    res.finish_reasons = [tllm.FinishReason.LENGTH if is_final else tllm.FinishReason.NOT_FINISHED]
    res.sequence_index, res.decoding_iter = 0, len(toks)
    py_res = _DirectPyResult(**py_kw)
    return LlmResponse(
        request_id=rid, result=LlmResult(res, py_res, is_final=is_final), client_id=cid
    )  # type: ignore[arg-type]


def _stub_ex(rank: int, ws: int) -> PyExecutor:
    ex = PyExecutor.__new__(PyExecutor)
    ex.dist = SimpleNamespace(
        rank=rank, world_size=ws, mapping=SimpleNamespace(tp_group=list(range(ws)))
    )
    ex.enable_attention_dp, ex.gather_all_responses, ex._response_channel = (
        True,
        False,
        ResponseChannel(),
    )
    ex._stage_responses, ex._staged_responses, ex._direct_postproc_sender = False, [], None
    ex._direct_postproc_closed, ex._event_loop_error, ex._hang_diagnostics = False, None, None
    return ex


class _StubTok:
    def decode(self, ids, **_kw) -> str:
        return " ".join(f"t{t}" for t in ids)

    def convert_ids_to_tokens(self, ids):
        return [f"t{t}" for t in ids]


def _lp_summary(record, _args):
    o = record.outputs[0]
    return {
        "tokens": list(o.token_ids),
        "lp": o.logprobs,
        "clp": o.cumulative_logprob,
        "plp": o.prompt_logprobs,
    }


def test_offload_config_validation_url_rewrite_and_cpu_frontend(tmp_path, monkeypatch):
    assert extract_disagg_cfg(**_base_cfg()).offload_generation_frontend is False
    cases = (
        (lambda c: c.pop("internal_request_auth_key"), "internal_request_auth_key"),
        (
            lambda c: c.__setitem__("disagg_coordinator_url", "http://c:7999"),
            "disagg_coordinator_url",
        ),
        (
            lambda c: c["generation_servers"].__setitem__("num_serve_frontends", 1),
            "num_serve_frontends",
        ),
        (
            lambda c: c["generation_servers"].__setitem__("num_postprocess_workers", 0),
            "num_postprocess_workers",
        ),
        (
            lambda c: c["generation_servers"].update(
                {"num_instances": 2, "urls": ["gen0:8003", "gen1:8004"]}
            ),
            "exactly one static generation server",
        ),
    )
    for mut, err in cases:
        cfg = _base_cfg()
        mut(cfg)
        with pytest.raises(ValueError, match=err):
            extract_disagg_cfg(**cfg, offload_generation_frontend=True)
    with pytest.raises(ValueError, match="dynamic disagg_cluster"):
        extract_disagg_cfg(
            hostname="localhost",
            port=8000,
            internal_request_auth_key="k",
            disagg_cluster={"cluster_uri": "etcd://localhost:2379"},
            offload_generation_frontend=True,
        )

    cfg_on = extract_disagg_cfg(
        **_base_cfg(),
        offload_generation_frontend=True,
        offload_generation_frontend_bind_interface="lo",
        offload_generation_frontend_port=19677,
    )
    maybe_rewrite_offloaded_gen_urls(cfg_on)
    gens = [(s.hostname, s.port) for s in cfg_on.server_configs if s.type != "ctx"]
    assert gens == [("127.0.0.1", 19677)]
    assert all(s.hostname == "ctx0" for s in cfg_on.server_configs if s.type == "ctx")

    cfg_yaml = tmp_path / "disagg.yaml"
    cfg_yaml.write_text(yaml.safe_dump(_base_cfg()), encoding="utf-8")
    captured: dict = {}
    monkeypatch.setattr(
        torch.cuda, "device_count", lambda: (_ for _ in ()).throw(AssertionError("no CUDA"))
    )
    monkeypatch.setattr(serve_mod, "launch_server", lambda **kw: captured.update(kw))
    monkeypatch.delenv("TRTLLM_DISAGG_ROLE", raising=False)
    fe_spec = {
        "disagg_config_file": str(cfg_yaml),
        "instance_idx": 1,
        "model": "/dummy",
        "host": "127.0.0.1",
        "port": 19677,
        "gpus_per_node": 4,
    }
    monkeypatch.setenv("TLLM_OFFLOAD_FE_SPEC", json.dumps(fe_spec))
    try:
        run_offload_attached_frontend()
    finally:
        monkeypatch.delenv("TRTLLM_DISAGG_ROLE", raising=False)
    assert captured["llm_args"]["gpus_per_node"] == 4 and captured["port"] == 19677


def test_security_non_wildcard_signed_manifests_and_zero_pickle_frames(tmp_path, monkeypatch):
    for ep in ("tcp://0.0.0.0:*", "tcp://*:*", "tcp://[::]:*"):
        with pytest.raises(ValueError, match="wildcard"):
            assert_non_wildcard_tcp_endpoint(ep)
    assert resolve_offload_bind_ip(interface="lo") == "127.0.0.1"
    with pytest.raises(ValueError, match="Failed to resolve IPv4"):
        resolve_offload_bind_ip(interface="nonexistent_if9")

    auth, nonce = "super-secret-cluster-key", "nonce-1234"
    keys = derive_offload_keys(auth, nonce, 2)
    mp = tmp_path / "manifest.json"
    body = {"ppw_direct_addrs": ["tcp://127.0.0.1:50001"], "deployment_id": "dep-a"}
    write_signed_manifest(str(mp), body, auth_key=auth, session_nonce=nonce)
    assert stat.S_IMODE(os.stat(mp).st_mode) == 0o600
    raw = mp.read_text(encoding="utf-8")
    assert all(
        s not in raw for s in (auth, keys.frontend.hex(), keys.rpc.hex(), keys.direct_ppw.hex())
    )
    payload, got_nonce = read_signed_manifest(
        str(mp), auth_key=auth, expected_deployment_id="dep-a"
    )
    assert got_nonce == nonce and payload["ppw_direct_addrs"] == ["tcp://127.0.0.1:50001"]
    with pytest.raises(HmacVerificationError):
        read_signed_manifest(str(mp), auth_key="wrong-key")
    with pytest.raises(ValueError, match="deployment_id"):
        read_signed_manifest(str(mp), auth_key=auth, expected_deployment_id="dep-b")
    doc = json.loads(raw)
    doc["payload"]["ppw_direct_addrs"] = ["tcp://127.0.0.1:6666"]
    mp.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(HmacVerificationError):
        read_signed_manifest(str(mp), auth_key=auth)

    monkeypatch.setattr(
        pickle, "loads", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("no pickle"))
    )
    frame = pack_direct_frame(FRAME_DIRECT_RESPONSES, [["E", 7, "err", 1]], keys.direct_ppw)
    assert unpack_direct_frame(frame, keys.direct_ppw) == (
        FRAME_DIRECT_RESPONSES,
        [["E", 7, "err", 1]],
    )
    for bad in (b"short", frame[:-1] + bytes([frame[-1] ^ 0xFF]), b"\x80\x05" + b"A" * 40):
        with pytest.raises(HmacVerificationError):
            unpack_direct_frame(bad, keys.direct_ppw)
    gd = decode_reg_fp_dp(("GD", [1], 42, "req-1"))
    assert (
        gd.request_type == "generation_only"
        and gd.ctx_request_id == 42
        and gd.disagg_request_id == "req-1"
    )


def test_multi_rank_adp_direct_push_e2e_logprobs_launcher_and_zero_leak(tmp_path):
    """End-to-end 2-rank ADP test: direct push + logprobs + frontend_id=0 + exact map cleanup."""
    auth, nonce = b"adp-e2e-auth-key", "e2e-nonce-1"
    keys = derive_offload_keys(auth, nonce, 1)
    feedin_q = ZeroMqQueue(
        ("tcp://127.0.0.1:*", keys.ppw_feedins[0]), is_server=True, socket_type=zmq.PAIR
    )
    feedin_q.socket.setsockopt(zmq.SNDTIMEO, 1000)
    feedin_q.socket.setsockopt(zmq.LINGER, 0)
    lanes = [
        ZeroMqQueue(
            (f"ipc://{tmp_path}/res_{i}.sock", keys.frontend), is_server=True, socket_type=zmq.PULL
        )
        for i in range(3)
    ]
    meta_addr = (f"ipc://{tmp_path}/meta_0.sock", keys.frontend)
    ppw = PostprocWorker(
        feedin_q.address,
        [q.address for q in lanes],
        tokenizer_dir=None,  # type: ignore[arg-type]
        record_creator=PostprocWorker.default_record_creator,
        direct_pull_hmac=keys.direct_ppw,
        direct_bind_ip="127.0.0.1",
        direct_port_file=str(tmp_path / "ppw_port.txt"),
        meta_ipc_addr=meta_addr,
    )
    ppw._tokenizer = _StubTok()  # type: ignore[assignment]
    assert ppw._direct_pull_endpoint and ppw._direct_pull_endpoint.startswith("tcp://127.0.0.1:")

    dm = tmp_path / ".offnode_ppw_direct.json"
    dp_doc = {
        "ppw_direct_addrs": [ppw._direct_pull_endpoint],
        "num_ppw": 1,
        "deployment_id": "dep-e2e",
    }
    write_signed_manifest(
        str(dm), dp_doc, auth_key=auth, session_nonce=nonce, purpose="manifest:direct_ppw"
    )
    meta_tx = ZeroMqQueue(meta_addr, is_server=False, socket_type=zmq.DEALER)

    worker = BaseWorker.__new__(BaseWorker)
    worker.rank, worker.doing_shutdown = 0, True
    worker._results, worker._client_id_to_request_id, worker._results_lock = (
        {},
        {},
        threading.RLock(),
    )
    worker._refused_client_ids, worker._direct_postproc_enabled = set(), True
    worker._direct_pending_register, worker._direct_early_retired = set(), set()
    worker.start = worker._handle_background_error = lambda: None  # type: ignore[method-assign]
    worker._get_logprob_params = lambda _req: None  # type: ignore[method-assign]
    next_rid, early_retire = [100], []

    def _enqueue(req: GenerationRequest) -> int:
        rid, next_rid[0] = next_rid[0], next_rid[0] + 1
        if req.id in early_retire:
            worker._retire_direct_client_ids([req.id])
        return rid

    worker._enqueue_request = _enqueue  # type: ignore[method-assign]
    ex0, ex1 = _stub_ex(0, 2), _stub_ex(1, 2)
    ctrl_srv = Rank0DirectControlServer(
        "127.0.0.1",
        on_retire=worker._retire_direct_client_ids,
        on_fallback=ex0._deliver_remote_fallback_responses,
    )
    ocfg = OffloadWorkerConfig(
        str(tmp_path / "ep.json"),
        str(dm),
        "127.0.0.1",
        nonce,
        auth,
        keys.direct_ppw,
        keys.ppw_feedins,
        "dep-e2e",
    )
    ex0.set_direct_postproc_config(ocfg, on_retire_client_ids=worker._retire_direct_client_ids)
    ex1.set_direct_postproc_config(ocfg, rank0_control_addr=(ctrl_srv.address, ctrl_srv.hmac_key))

    ppw_errs: list[BaseException] = []

    def _run_ppw() -> None:
        try:
            asyncio.run(ppw._batched_put())
        except BaseException as exc:
            ppw_errs.append(exc)
        finally:
            for p in [ppw._pull_pipe, *ppw._push_pipes]:
                if p.socket is not None:
                    p.socket.setsockopt(zmq.LINGER, 0)
                p.close()

    ppw_t = threading.Thread(target=_run_ppw, daemon=True)
    ppw_t.start()
    try:
        rc = zmq.Context()
        rs = rc.socket(zmq.PUSH)
        rs.setsockopt(zmq.LINGER, 0)
        rs.connect(ppw._direct_pull_endpoint)
        rs.send(b"\x80\x05forged-pickle" + b"\x00" * 32)
        rs.close()
        rc.term()

        cid_lp = namespace_client_id(1, 1)
        sp_lp = SamplingParams(max_tokens=2, logprobs=2, prompt_logprobs=1)
        pp_lp = PostprocParams(post_processor=_lp_summary, postproc_args=PostprocArgs())
        req_lp = GenerationRequest([10, 11, 12], sp_lp, streaming=True, postproc_params=pp_lp)
        req_lp.set_id(cid_lp)
        meta_tx.put(build_direct_reg_fp_msg(req_lp))
        assert worker.submit(req_lp) is None and cid_lp not in worker._results
        prows = [reduce_prompt_logprobs(torch.randn(2, 20), [11, 12], 1)]
        plast = torch.log_softmax(torch.randn(1, 20), dim=-1)
        r_a = _synth_rsp(
            100,
            cid_lp,
            [4],
            False,
            log_probs=[[{4: Logprob(-0.2, 1)}]],
            cum_log_probs=[-0.2],
            context_prompt_logprob_rows=prows,
            context_prompt_last_logprobs=plast,
        )
        r_b = _synth_rsp(
            100, cid_lp, [5], True, log_probs=[[{5: Logprob(-0.3, 1)}]], cum_log_probs=[-0.5]
        )
        ex1._gather_and_publish_responses([(100, r_a)])
        ex1._gather_and_publish_responses([(100, r_b)])
        outs1, dl = [], time.monotonic() + 5.0
        while len(outs1) < 2 and time.monotonic() < dl:
            outs1.extend(lanes[1].get(timeout=2.0))
        assert not ppw_errs and [o.is_final for o in outs1] == [False, True]
        assert outs1[0].res["plp"] is not None and len(outs1[0].res["plp"]) == 3
        assert outs1[-1].res["tokens"] == [4, 5] and len(outs1[-1].res["lp"]) == 2
        assert outs1[-1].res["clp"] == pytest.approx(-0.5)

        cid_race = namespace_client_id(2, 9999)
        early_retire.append(cid_race)
        req_race = GenerationRequest([1, 2], SamplingParams(max_tokens=1))
        req_race.set_id(cid_race)
        worker.submit(req_race)
        assert cid_race not in worker._client_id_to_request_id

        n_reqs, sp_fast = 80, SamplingParams(max_tokens=1)
        for i in range(n_reqs):
            cid = namespace_client_id(2, i + 1)
            req = GenerationRequest([1, 2], sp_fast, streaming=True)
            req.set_id(cid)
            meta_tx.put(build_direct_reg_fp_msg(req))
            worker.submit(req)
            (ex0 if i % 2 == 0 else ex1)._gather_and_publish_responses(
                [(200 + i, _synth_rsp(200 + i, cid, [7], True))]
            )
        got2, dl = 0, time.monotonic() + 5.0
        while got2 < n_reqs and time.monotonic() < dl:
            got2 += len(lanes[2].get(timeout=2.0))
        assert got2 == n_reqs
        dl = time.monotonic() + 5.0
        while worker._client_id_to_request_id and time.monotonic() < dl:
            time.sleep(0.02)
        assert not worker._client_id_to_request_id
        assert not worker._direct_pending_register and not worker._direct_early_retired

        cid_r0, cid_r1 = namespace_client_id(0, 11), namespace_client_id(0, 12)
        ex0._gather_and_publish_responses([(301, _synth_rsp(301, cid_r0, [8], True))])
        ex1._gather_and_publish_responses([(302, _synth_rsp(302, cid_r1, [9], True))])
        r0_ch, dl = [], time.monotonic() + 5.0
        while len(r0_ch) < 2 and time.monotonic() < dl:
            r0_ch.extend(ex0._response_channel.await_any(timeout=0.5, is_shutdown=lambda: False))
        assert {r.client_id for r in r0_ch} == {cid_r0, cid_r1}
        feedin_q.put(
            [PostprocWorker.Input(r, sampling_params=sp_fast, streaming=True) for r in r0_ch]
        )
        outs0, dl = [], time.monotonic() + 5.0
        while len(outs0) < 2 and time.monotonic() < dl:
            outs0.extend(lanes[0].get(timeout=2.0))
        assert all(isinstance(o, PostprocWorker.Output) for o in outs0)
        assert {o.client_id for o in outs0} == {cid_r0, cid_r1} and not ppw_errs
    finally:
        if ppw_t.is_alive():
            try:
                ppw.request_stop()
            except Exception:
                pass
            try:
                feedin_q.put(None)
            except Exception:
                pass
        ppw_t.join(timeout=5.0)
        ex0._close_direct_postproc()
        ex1._close_direct_postproc()
        ctrl_srv.close()
        for q in [meta_tx, feedin_q, *lanes]:
            if q.socket is not None:
                q.socket.setsockopt(zmq.LINGER, 0)
            q.close()


def test_direct_postproc_sender_bounded_queue_backpressure(tmp_path):
    """DirectPostprocSender enforces max_queue_size with deterministic TimeoutError."""
    auth, nonce = b"bp-auth-key", "bp-nonce"
    keys = derive_offload_keys(auth, nonce, 1)
    ctx = zmq.Context()
    pull = ctx.socket(zmq.PULL)
    pull.setsockopt(zmq.LINGER, 0)
    pull.bind("tcp://127.0.0.1:*")
    ep = pull.getsockopt_string(zmq.LAST_ENDPOINT)
    mp = tmp_path / ".offnode_ppw_direct.json"
    dp_doc = {"ppw_direct_addrs": [ep], "num_ppw": 1}
    write_signed_manifest(
        str(mp), dp_doc, auth_key=auth, session_nonce=nonce, purpose="manifest:direct_ppw"
    )
    entered, release = threading.Event(), threading.Event()
    errors: list[Exception] = []
    ocfg = OffloadWorkerConfig(
        str(tmp_path / "ep.json"),
        str(mp),
        "127.0.0.1",
        nonce,
        auth,
        keys.direct_ppw,
        keys.ppw_feedins,
    )
    sender = DirectPostprocSender(
        ocfg,
        rank=1,
        max_queue_size=2,
        max_queue_bytes=1 << 20,
        enqueue_timeout_s=0.15,
        on_error=errors.append,
    )
    orig_ensure = sender._ensure_ppw_addrs

    def _gated_ensure():
        entered.set()
        release.wait(timeout=5.0)
        return orig_ensure()

    sender._ensure_ppw_addrs = _gated_ensure  # type: ignore[method-assign]
    try:
        cid = namespace_client_id(1, 1)
        sender.send_responses([(0, _synth_rsp(0, cid, [0], False))])
        assert entered.wait(timeout=3.0)
        sender.send_responses([(1, _synth_rsp(1, cid, [1], False))])
        sender.send_responses([(2, _synth_rsp(2, cid, [2], False))])
        with pytest.raises(TimeoutError, match="queue full"):
            sender.send_responses([(3, _synth_rsp(3, cid, [3], False))])
        assert any(isinstance(e, TimeoutError) for e in errors)
    finally:
        release.set()
        sender.close(timeout_s=3.0)
        pull.close()
        ctx.term()


def test_direct_sender_no_deadlock_and_error_propagation(tmp_path):
    """P0-1/P0-6/P2-5: multi-batch > max_queue_bytes does not deadlock; errors raise on any rank."""
    auth, nonce = b"dl-auth-key", "dl-nonce"
    keys = derive_offload_keys(auth, nonce, 1)
    ctx = zmq.Context()
    pull = ctx.socket(zmq.PULL)
    pull.setsockopt(zmq.LINGER, 0)
    pull.bind("tcp://127.0.0.1:*")
    ep = pull.getsockopt(zmq.LAST_ENDPOINT).decode()
    mp = tmp_path / ".offnode_ppw_direct.json"
    write_signed_manifest(
        str(mp),
        {"ppw_direct_addrs": [ep], "num_ppw": 1},
        auth_key=auth,
        session_nonce=nonce,
        purpose="manifest:direct_ppw",
    )
    ocfg = OffloadWorkerConfig(
        str(tmp_path / "ep.json"),
        str(mp),
        "127.0.0.1",
        nonce,
        auth,
        keys.direct_ppw,
        keys.ppw_feedins,
    )
    # Tiny byte cap smaller than 2 batches: producer must wake consumer instead of deadlocking.
    sender = DirectPostprocSender(
        ocfg, rank=1, max_queue_size=4, max_queue_bytes=200, enqueue_timeout_s=3.0
    )
    try:
        cid = namespace_client_id(1, 7)
        for i in range(4):
            sender.send_responses([(i, _synth_rsp(i, cid, [i], False))])
        got = 0
        dl = time.monotonic() + 3.0
        while got < 4 and time.monotonic() < dl:
            if pull.poll(timeout=50):
                ftype, body = unpack_direct_frame(pull.recv(), keys.direct_ppw)
                assert ftype == FRAME_DIRECT_RESPONSES and len(body) == 1
                got += 1
        assert got == 4 and sender.error is None
    finally:
        sender.close(timeout_s=3.0)
        pull.close()
        ctx.term()

    # Background error propagates via PyExecutor._check_direct_postproc_error on non-zero ranks.
    ex = _stub_ex(1, 2)
    missing_cfg = OffloadWorkerConfig(
        str(tmp_path / "ep2.json"),
        str(tmp_path / "missing.json"),
        "127.0.0.1",
        nonce,
        auth,
        keys.direct_ppw,
        keys.ppw_feedins,
    )
    bad_sender = DirectPostprocSender(missing_cfg, rank=1, wait_timeout_s=0.15)
    ex._direct_postproc_sender = bad_sender
    try:
        bad_sender.send_responses([(1, _synth_rsp(1, namespace_client_id(1, 1), [1], True))])
        dl = time.monotonic() + 3.0
        while bad_sender.error is None and time.monotonic() < dl:
            time.sleep(0.02)
        with pytest.raises(RuntimeError, match="DirectPostprocSender"):
            ex._check_direct_postproc_error()
    finally:
        bad_sender.close(timeout_s=2.0)


def test_postproc_error_cleanup_zero_leak_and_codec_fidelity(tmp_path):
    """P0-5/P1-4: errors/exceptions/late-REG_FP leave zero leaks; full codec & metadata fidelity."""
    from tensorrt_llm.disaggregated_params import DisaggregatedParams

    # Codec fidelity: tag D scalar metadata, 0-D & bfloat16 tensors, request_id=None, disallowed dtype.
    res = tllm.Result()
    res.is_final = True
    res.is_sequence_final = True
    res.output_token_ids = [[4, 5]]
    res.finish_reasons = [tllm.FinishReason.END_ID]
    res.sequence_index = 1
    res.decoding_iter = 2
    py_res = _DirectPyResult(
        log_probs=[[{4: Logprob(-0.1, 1)}]],
        cum_log_probs=[-0.1],
        context_logits=torch.tensor(1.5, dtype=torch.bfloat16),
    )
    llm_res = LlmResult(res, py_res, is_final=True, time_breakdown_metrics={"gen": 1.2})  # type: ignore[arg-type]
    llm_res.ctx_computed_tokens = 12
    llm_res.ctx_first_begin = 3
    llm_res.ctx_num_chunks = 2
    llm_res.spec_dec_totals = (8, 5)
    rsp = LlmResponse(request_id=77, result=llm_res, client_id=99)
    rsp.request_id = None  # type: ignore[assignment]
    got_rid, dec = decode_response_item(encode_response_item(77, rsp))
    assert (
        got_rid == 77 and dec.result.ctx_computed_tokens == 12 and dec.result.ctx_first_begin == 3
    )
    assert dec.result.ctx_num_chunks == 2 and dec.result.spec_dec_totals == (8, 5)
    assert dec.result.get_result().is_sequence_final is True
    assert (
        dec.result.context_logits.shape == () and dec.result.context_logits.dtype == torch.bfloat16
    )
    with pytest.raises(ValueError, match="Disallowed tensor dtype"):
        decode_response_item(
            [
                "R",
                1,
                1,
                "D",
                [True, [[1]], [1], 0, 1],
                [True],
                {"context_logits": {"__T__": ["load", [], b""]}},
            ]
        )

    # DisaggregatedParams preserves non-opaque metadata across REG_FP.
    dp_in = DisaggregatedParams(
        request_type="generation_only",
        first_gen_tokens=[9],
        ctx_request_id=55,
        opaque_state=b"secret",
        disagg_request_id="d-55",
        ctx_dp_rank=2,
        ctx_info_endpoint=["tcp://10.0.0.1:1234"],
        schedule_style="context_first",
    )
    req_dp = GenerationRequest([1, 2], SamplingParams(max_tokens=1), disaggregated_params=dp_in)
    req_dp.set_id(10)
    dp_out = decode_reg_fp_dp(build_direct_reg_fp_msg(req_dp)[4])
    assert (
        dp_out.opaque_state is None
        and dp_out.ctx_dp_rank == 2
        and dp_out.schedule_style == "context_first"
    )

    # PostprocWorker error & exception cleanup leaves _pre_reg_fp / _pending_direct / perf set empty.
    auth, nonce = b"ppw-leak-key", "ppw-leak-nonce"
    keys = derive_offload_keys(auth, nonce, 1)
    feedin_q = ZeroMqQueue(
        ("tcp://127.0.0.1:*", keys.ppw_feedins[0]), is_server=True, socket_type=zmq.PAIR
    )
    feedin_q.socket.setsockopt(zmq.SNDTIMEO, 1000)
    feedin_q.socket.setsockopt(zmq.LINGER, 0)
    lanes = [
        ZeroMqQueue(
            (f"ipc://{tmp_path}/r_{i}.sock", keys.frontend), is_server=True, socket_type=zmq.PULL
        )
        for i in range(2)
    ]
    meta_addr = (f"ipc://{tmp_path}/m_0.sock", keys.ppw_meta)
    ppw = PostprocWorker(
        feedin_q.address,
        [q.address for q in lanes],
        tokenizer_dir=None,  # type: ignore[arg-type]
        record_creator=PostprocWorker.default_record_creator,
        direct_pull_hmac=keys.direct_ppw,
        direct_bind_ip="127.0.0.1",
        direct_port_file=str(tmp_path / "p.txt"),
        meta_ipc_addr=meta_addr,
    )
    ppw._tokenizer = _StubTok()  # type: ignore[assignment]
    meta_tx = ZeroMqQueue(meta_addr, is_server=False, socket_type=zmq.DEALER)
    dir_ctx = zmq.Context()
    dir_tx = dir_ctx.socket(zmq.PUSH)
    dir_tx.setsockopt(zmq.LINGER, 0)
    dir_tx.connect(ppw._direct_pull_endpoint)
    ppw_errs: list[BaseException] = []

    def _run() -> None:
        try:
            asyncio.run(ppw._batched_put())
        except BaseException as exc:
            ppw_errs.append(exc)
        finally:
            for p in [ppw._pull_pipe, *ppw._push_pipes]:
                if p.socket is not None:
                    p.socket.setsockopt(zmq.LINGER, 0)
                p.close()

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    try:
        # Case A: RequestError via legacy feedin after REG_FP is confirmed stored in _pre_reg_fp.
        cid_a = namespace_client_id(1, 1)
        req_a = GenerationRequest([1, 2], SamplingParams(max_tokens=2))
        req_a.set_id(cid_a)
        meta_tx.put(build_direct_reg_fp_msg(req_a))
        dl_a = time.monotonic() + 3.0
        while cid_a not in ppw._pre_reg_fp and time.monotonic() < dl_a:
            time.sleep(0.01)
        assert cid_a in ppw._pre_reg_fp
        feedin_q.put([PostprocWorker.Input(ErrorResponse(cid_a, "bad req", 1))])
        got_a = lanes[1].get(timeout=3.0)
        assert (
            len(got_a) == 1 and isinstance(got_a[0], ErrorResponse) and got_a[0].client_id == cid_a
        )
        assert cid_a not in ppw._pre_reg_fp

        # Case B: Error confirmed delivered BEFORE late REG_FP arrives; late REG_FP is dropped.
        cid_b = namespace_client_id(1, 2)
        feedin_q.put([PostprocWorker.Input(ErrorResponse(cid_b, "early err", 2))])
        got_b = lanes[1].get(timeout=3.0)
        assert (
            len(got_b) == 1 and isinstance(got_b[0], ErrorResponse) and got_b[0].client_id == cid_b
        )
        req_b = GenerationRequest([1, 2], SamplingParams(max_tokens=2))
        req_b.set_id(cid_b)
        meta_tx.put(build_direct_reg_fp_msg(req_b))
        # Synchronize via a sentinel REG_FP for cid_c below to prove cid_b's late REG_FP was processed.

        # Case C: IncompleteContextLogitsError on non-final streaming chunk + follow-up chunk dropped.
        cid_c = namespace_client_id(1, 3)
        req_c = GenerationRequest(
            [10, 11, 12, 13], SamplingParams(max_tokens=2, prompt_logprobs=1), streaming=True
        )
        req_c.set_id(cid_c)
        meta_tx.put(build_direct_reg_fp_msg(req_c))
        dl_c = time.monotonic() + 3.0
        while cid_c not in ppw._pre_reg_fp and time.monotonic() < dl_c:
            time.sleep(0.01)
        assert cid_c in ppw._pre_reg_fp and cid_b not in ppw._pre_reg_fp
        short_rows = [reduce_prompt_logprobs(torch.randn(1, 16), [11], 1)]
        r_c1 = _synth_rsp(3, cid_c, [4], False, context_prompt_logprob_rows=short_rows)
        r_c2 = _synth_rsp(3, cid_c, [5], True)
        dir_tx.send(
            pack_direct_frame(
                FRAME_DIRECT_RESPONSES, [encode_response_item(3, r_c1)], keys.direct_ppw
            )
        )
        dir_tx.send(
            pack_direct_frame(
                FRAME_DIRECT_RESPONSES, [encode_response_item(3, r_c2)], keys.direct_ppw
            )
        )
        got_c = lanes[1].get(timeout=3.0)
        assert (
            len(got_c) == 1 and isinstance(got_c[0], ErrorResponse) and got_c[0].client_id == cid_c
        )
        dl_end = time.monotonic() + 2.0
        while (ppw._pre_reg_fp or ppw._pending_direct) and time.monotonic() < dl_end:
            time.sleep(0.01)
        assert (
            not ppw._pre_reg_fp and not ppw._pending_direct and not ppw._direct_return_perf_metrics
        )
        assert not ppw_errs
    finally:
        try:
            ppw.request_stop()
            feedin_q.put(None)
            t.join(timeout=5.0)
        finally:
            dir_tx.close()
            dir_ctx.term()
            for q in [meta_tx, feedin_q, *lanes]:
                if q.socket is not None:
                    q.socket.setsockopt(zmq.LINGER, 0)
                q.close()
        assert not t.is_alive()
        assert not ppw_errs
        assert ppw._direct_pull_sock is None and ppw._direct_pull_ctx is None
        assert ppw._meta_pull_pipe is None


def test_security_dos_resilience_manifest_freshness_and_manager_lifecycle(tmp_path):
    """P0-2/P0-3/P0-7/P1-1/P1-6/P1-7/P2-1/P2-4 security & lifecycle hardening checks."""
    # P2-1: alternate unspecified IPv6 / malformed endpoints rejected.
    for bad_ep in ("tcp://[::0]:*", "tcp://[0:0:0:0:0:0:0:0]:*", "tcp://0:*", "tcp://[::]"):
        with pytest.raises(ValueError):
            assert_non_wildcard_tcp_endpoint(bad_ep)

    # P0-2: strict deployment_id rejects None, stale created_at rejected, purpose domain-separated.
    mp = tmp_path / "m.json"
    write_signed_manifest(
        str(mp),
        {"deployment_id": None, "created_at": 100.0},
        auth_key="k",
        session_nonce="n",
        purpose="manifest:attach",
    )
    with pytest.raises(ValueError, match="deployment_id"):
        read_signed_manifest(
            str(mp), auth_key="k", expected_deployment_id="dep-1", purpose="manifest:attach"
        )
    with pytest.raises(ValueError, match="stale"):
        read_signed_manifest(str(mp), auth_key="k", purpose="manifest:attach", min_created_at=200.0)
    with pytest.raises(HmacVerificationError):
        read_signed_manifest(str(mp), auth_key="k", purpose="manifest:direct_ppw")

    # P1-7: _ensure_private_dir rejects symlink; OffloadGenFrontendManager stops cleanly.
    target = tmp_path / "real"
    target.mkdir()
    link = tmp_path / "link"
    link.symlink_to(target)
    with pytest.raises(ValueError, match="symlink"):
        _ensure_private_dir(str(link))
    mgr = OffloadGenFrontendManager(str(tmp_path / "never.json"), local_port=19877, auth_key="k")
    mgr.start()
    time.sleep(0.05)
    mgr.stop()
    assert not mgr._thread.is_alive() and mgr.startup_error is None

    # P2-4: port collision with coordinator and unsupported orchestrator_type rejected.
    cfg_col = _base_cfg()
    with pytest.raises(ValueError, match="collides"):
        extract_disagg_cfg(
            **cfg_col, offload_generation_frontend=True, offload_generation_frontend_port=8000
        )
    cfg_ray = _base_cfg()
    cfg_ray["generation_servers"]["orchestrator_type"] = "ray"
    with pytest.raises(ValueError, match="orchestrator_type"):
        extract_disagg_cfg(**cfg_ray, offload_generation_frontend=True)

    # P0-7: forged TCP frame on launcher result_queue is dropped without raising.
    res_q = FusedIpcQueue(
        ("tcp://127.0.0.1:*", os.urandom(32)),
        is_server=True,
        fuse_message=False,
        socket_type=zmq.PULL,
    )
    res_q.queue.socket.setsockopt(zmq.LINGER, 0)
    px = GenerationExecutorProxy.__new__(GenerationExecutorProxy)
    px.doing_shutdown = True
    px.result_queue = res_q
    px._offload_cfg = object()  # type: ignore[assignment]
    px._DISPATCH_RESULT_POLL_TIMEOUT_S = 0.2
    ctx = zmq.Context()
    rogue = ctx.socket(zmq.PUSH)
    rogue.setsockopt(zmq.LINGER, 0)
    rogue.connect(res_q.address[0])
    try:
        rogue.send(b"\x53\x01forged-proto" + b"\x00" * 32)
        assert px.dispatch_result_task() is True
    finally:
        rogue.close()
        res_q.close()

    # P1-1: forged 0x53 frame on worker_request_queue with serve_engine_wire_enabled dropped cleanly.
    req_q = IpcQueue(
        ("tcp://127.0.0.1:*", os.urandom(32)),
        is_server=True,
        socket_type=zmq.PULL,
        serve_engine_wire_enabled=True,
    )
    req_q.socket.setsockopt(zmq.LINGER, 0)
    tx_valid = IpcQueue(req_q.address, is_server=False, socket_type=zmq.PUSH)
    rogue2 = ctx.socket(zmq.PUSH)
    rogue2.setsockopt(zmq.LINGER, 0)
    rogue2.connect(req_q.address[0])
    try:
        rogue2.send(b"\x53\x01forged-serve-engine" + b"\x00" * 32)
        valid_req = GenerationRequest([1, 2], SamplingParams(max_tokens=1))
        valid_req.set_id(77)
        tx_valid.put(valid_req)
        tx_valid.put(None)
        got_reqs = list(
            _incoming_requests(req_q, worker=SimpleNamespace(), ignore_hmac_errors=True)
        )
        assert len(got_reqs) == 1 and isinstance(got_reqs[0], GenerationRequest)
        assert got_reqs[0].id == 77
    finally:
        rogue2.close()
        tx_valid.close()
        req_q.close()

    # P1-6: malformed authenticated frame does not kill Rank0DirectControlServer.
    retired: list[int] = []
    srv = Rank0DirectControlServer(
        "127.0.0.1", on_retire=retired.extend, on_fallback=lambda _: None
    )
    c_tx = ctx.socket(zmq.PUSH)
    c_tx.setsockopt(zmq.LINGER, 0)
    c_tx.connect(srv.address)
    try:
        c_tx.send(pack_direct_frame(2, ["not-an-int"], srv.hmac_key))
        c_tx.send(pack_direct_frame(2, [42], srv.hmac_key))
        dl = time.monotonic() + 2.0
        while 42 not in retired and time.monotonic() < dl:
            time.sleep(0.02)
        assert retired == [42]
    finally:
        c_tx.close()
        srv.close()
        ctx.term()


def test_review_hardening_regressions(tmp_path, monkeypatch):
    """Regressions for all PR #23511 review threads (codec, cap, abort, bind, lifecycle, stats)."""
    from tensorrt_llm.executor.direct_postproc import _estimate_batch_bytes
    from tensorrt_llm.serve import _offload_frontend as ofe

    # Thread #3 & #18: additional_*_outputs preserved and _DirectPyResult has explicit slots.
    extra_gen = {"routed_experts": torch.tensor([[1, 2], [3, 4]], dtype=torch.int32)}
    extra_ctx = {"ctx_feat": torch.tensor([0.5, 1.5], dtype=torch.float32)}
    r_add = _synth_rsp(
        81,
        namespace_client_id(1, 5),
        [4],
        True,
        additional_generation_outputs=extra_gen,
        additional_context_outputs=extra_ctx,
    )
    _, dec_add = decode_response_item(encode_response_item(81, r_add))
    assert torch.equal(
        dec_add.result.additional_generation_outputs["routed_experts"], extra_gen["routed_experts"]
    )
    assert torch.equal(dec_add.result.additional_context_outputs["ctx_feat"], extra_ctx["ctx_feat"])
    assert not hasattr(dec_add.result._py_result, "nonexistent_codec_field")

    # Thread #4: affinity port stride rejected with offload_generation_frontend=True.
    cfg_aff = _base_cfg()
    cfg_aff["generation_servers"]["serve_frontend_affinity_port_stride"] = 1
    with pytest.raises(ValueError, match="serve_frontend_affinity_port_stride"):
        extract_disagg_cfg(**cfg_aff, offload_generation_frontend=True)

    # Thread #5 & #8: logprob-heavy & timing-heavy responses hit max_queue_bytes
    # (strict TimeoutError) before max_queue_size.
    big_lps = [
        [{tok: Logprob(-0.1, rank + 1) for rank, tok in enumerate(range(10))} for _ in range(20)]
    ]
    r_lp1 = _synth_rsp(1, namespace_client_id(1, 1), [1], False, log_probs=big_lps)
    r_lp2 = _synth_rsp(2, namespace_client_id(1, 2), [2], False, log_probs=big_lps)
    est = _estimate_batch_bytes([(1, r_lp1)])
    assert est > 6000
    r_tbm = _synth_rsp(3, namespace_client_id(1, 3), [3], True)
    r_tbm.result.time_breakdown_metrics = {
        f"step_{i}": {"fwd": 1.0, "sample": 0.2} for i in range(40)
    }
    est_tbm = _estimate_batch_bytes([(3, r_tbm)])
    assert est_tbm > 4000
    auth, nonce = b"lp-bp-key", "lp-bp-nonce"
    keys = derive_offload_keys(auth, nonce, 1)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        dead_port = probe.getsockname()[1]
    mp_bp = tmp_path / ".offnode_ppw_direct.json"
    write_signed_manifest(
        str(mp_bp),
        {"ppw_direct_addrs": [f"tcp://127.0.0.1:{dead_port}"], "num_ppw": 1},
        auth_key=auth,
        session_nonce=nonce,
        purpose="manifest:direct_ppw",
    )
    ocfg_bp = OffloadWorkerConfig(
        str(tmp_path / "ep_bp.json"),
        str(mp_bp),
        "127.0.0.1",
        nonce,
        auth,
        keys.direct_ppw,
        keys.ppw_feedins,
    )
    # Hold consumer deterministically: high item cap (10), tight byte cap -> strict TimeoutError on byte limit.
    bp_entered, bp_release = threading.Event(), threading.Event()
    sender_bp = DirectPostprocSender(
        ocfg_bp,
        rank=1,
        max_queue_size=10,
        max_queue_bytes=est + 100,
        enqueue_timeout_s=0.15,
    )
    orig_bp_ensure = sender_bp._ensure_ppw_addrs

    def _gated_bp_ensure():
        bp_entered.set()
        bp_release.wait(timeout=5.0)
        return orig_bp_ensure()

    sender_bp._ensure_ppw_addrs = _gated_bp_ensure  # type: ignore[method-assign]
    try:
        sender_bp.send_responses([(1, r_lp1)])
        assert bp_entered.wait(timeout=3.0)
        sender_bp.send_responses([(2, r_lp2)])
        with pytest.raises(TimeoutError, match="queue full"):
            sender_bp.send_responses([(3, r_tbm)])
    finally:
        bp_release.set()
        sender_bp.close(timeout_s=3.0)

    # Thread #6 & #14 (A180): small join cap emits terminal ErrorResponse(should_abort=True)
    # on one asyncio loop and awaits task completion before closing pipes.
    async def _run_join_cap_check() -> None:
        feedin_q = ZeroMqQueue(
            ("tcp://127.0.0.1:*", keys.ppw_feedins[0]), is_server=True, socket_type=zmq.PAIR
        )
        feedin_q.socket.setsockopt(zmq.SNDTIMEO, 1000)
        feedin_q.socket.setsockopt(zmq.LINGER, 0)
        lanes = [
            ZeroMqQueue(
                (f"ipc://{tmp_path}/cap_r_{i}.sock", keys.frontend),
                is_server=True,
                socket_type=zmq.PULL,
            )
            for i in range(2)
        ]
        meta_addr = (f"ipc://{tmp_path}/cap_m_0.sock", keys.ppw_meta)
        ppw = PostprocWorker(
            feedin_q.address,
            [q.address for q in lanes],
            tokenizer_dir=None,  # type: ignore[arg-type]
            record_creator=PostprocWorker.default_record_creator,
            direct_pull_hmac=keys.direct_ppw,
            direct_bind_ip="127.0.0.1",
            meta_ipc_addr=meta_addr,
        )
        ppw._tokenizer = _StubTok()  # type: ignore[assignment]
        ppw._MAX_PENDING_DIRECT_JOINS = 2
        meta_tx = ZeroMqQueue(meta_addr, is_server=False, socket_type=zmq.DEALER)
        meta_tx.setup_lazily()
        meta_tx.socket.setsockopt(zmq.SNDTIMEO, 1000)
        ppw_task = asyncio.create_task(ppw._batched_put())
        try:
            for i in range(1, 4):
                req = GenerationRequest([1, 2], SamplingParams(max_tokens=2))
                req.set_id(namespace_client_id(1, i))
                meta_tx.put(build_direct_reg_fp_msg(req))
            evicted = await asyncio.to_thread(lanes[1].get, 3.0)
            assert len(evicted) == 1 and isinstance(evicted[0], ErrorResponse)
            assert (
                evicted[0].client_id == namespace_client_id(1, 1)
                and evicted[0].should_abort is True
            )
        finally:
            try:
                ppw.request_stop()
                feedin_q.put(None)
                await asyncio.wait_for(ppw_task, timeout=5.0)
            except BaseException:
                ppw_task.cancel()
                with contextlib.suppress(BaseException):
                    await ppw_task
            finally:
                for q in [meta_tx, feedin_q, *lanes, ppw._pull_pipe, *ppw._push_pipes]:
                    if q.socket is not None:
                        q.socket.setsockopt(zmq.LINGER, 0)
                    q.close()

    import contextlib

    asyncio.run(_run_join_cap_check())

    # Thread #7: _cleanup_resources terminates frontends BEFORE PPWs.
    order: list[str] = []
    monkeypatch.setattr(ofe, "_terminate_attached_frontends", lambda ps: order.extend(ps))
    mgr_order = OffloadGenFrontendManager(
        str(tmp_path / "unused.json"), local_port=19878, auth_key="k"
    )
    mgr_order._fe_procs = ["fe0", "fe1"]  # type: ignore[list-item]
    mgr_order._ppw_procs = ["ppw0"]  # type: ignore[list-item]
    mgr_order._cleanup_resources()
    assert order == ["fe0", "fe1", "ppw0"]

    # Thread #9: live GEN-first manifest (old created_at, live socket + live RPC session) attaches;
    # abandoned manifest times out.
    srv_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv_sock.bind(("127.0.0.1", 0))
    srv_sock.listen(1)
    live_port = srv_sock.getsockname()[1]
    monkeypatch.setattr(ofe, "_probe_offload_rpc_session", lambda *a, **k: 7)
    try:
        m_live = tmp_path / "live_attach.json"
        write_signed_manifest(
            str(m_live),
            {
                "attach_info": {
                    "request_addr": f"tcp://127.0.0.1:{live_port}",
                    "rpc_addr": f"tcp://127.0.0.1:{live_port}",
                },
                "deployment_id": None,
                "created_at": time.time() - 60.0,
            },
            auth_key="k",
            session_nonce="n-live",
            purpose="manifest:attach",
        )
        mgr_live = OffloadGenFrontendManager(
            str(m_live), local_port=19879, auth_key="k", attach_timeout_s=2.0
        )
        got_m, got_n, got_epoch = mgr_live._wait_for_live_manifest()
        assert got_m is not None and got_n == "n-live" and got_epoch == 7
    finally:
        srv_sock.close()

    m_dead = tmp_path / "dead_attach.json"
    write_signed_manifest(
        str(m_dead),
        {
            "attach_info": {
                "request_addr": f"tcp://127.0.0.1:{dead_port}",
                "rpc_addr": f"tcp://127.0.0.1:{dead_port}",
            },
            "deployment_id": None,
            "created_at": time.time(),
        },
        auth_key="k",
        session_nonce="n-dead",
        purpose="manifest:attach",
    )
    mgr_dead = OffloadGenFrontendManager(
        str(m_dead), local_port=19880, auth_key="k", attach_timeout_s=0.4
    )
    with pytest.raises(TimeoutError, match="abandoned manifest"):
        mgr_dead._wait_for_live_manifest()

    # Thread #11: offloaded attached frontend /metrics must not drain Rank-0 stats queue.
    from tensorrt_llm.serve.openai_server import OpenAIServer

    called_get_stats = []
    fake_srv = SimpleNamespace(
        _is_offload_attached_frontend=True,
        _is_visual_gen=False,
        generator=SimpleNamespace(
            get_stats=lambda *a, **k: called_get_stats.append(1),
            args=SimpleNamespace(enable_iter_perf_stats=True),
        ),
    )
    resp = asyncio.run(OpenAIServer.get_iteration_stats(fake_srv))  # type: ignore[arg-type]
    assert resp.body == b"[]" and not called_get_stats

    # Thread #12: uses_direct_postproc stays latched True after _close_direct_postproc().
    ex = _stub_ex(0, 2)
    ex.set_direct_postproc_config(ocfg_bp)
    assert ex.uses_direct_postproc is True
    ex._close_direct_postproc()
    assert ex.uses_direct_postproc is True and ex._direct_postproc_sender is None

    # Thread #16: read_signed_manifest rejects bool created_at and NaN JSON constant.
    m_bool = tmp_path / "bool_ts.json"
    write_signed_manifest(
        str(m_bool),
        {"created_at": True},
        auth_key="k",
        session_nonce="n1",
        purpose="manifest:attach",
    )
    with pytest.raises(ValueError, match="stale"):
        read_signed_manifest(
            str(m_bool), auth_key="k", purpose="manifest:attach", min_created_at=0.5
        )
    m_nan = tmp_path / "nan.json"
    m_nan.write_text('{"payload": {"created_at": NaN}, "session_nonce": "n", "manifest_mac": "x"}')
    with pytest.raises(ValueError, match="non-finite"):
        read_signed_manifest(str(m_nan), auth_key="k", purpose="manifest:attach")

    # Thread #17: _send_request strips postproc_params on a shallow copy without mutating caller's request.
    px_cp = GenerationExecutorProxy.__new__(GenerationExecutorProxy)
    px_cp.doing_shutdown = True
    px_cp._serve_engine_wire_mode = "off"
    px_cp._request_sender = None
    px_cp._direct_ppw_meta_lock = threading.Lock()
    sent_meta, sent_reqs = [], []
    px_cp._direct_ppw_meta_queues = [SimpleNamespace(put=sent_meta.append)]  # type: ignore[list-item]
    px_cp.request_queue = SimpleNamespace(put=sent_reqs.append)  # type: ignore[assignment]
    pp_orig = PostprocParams(post_processor=_lp_summary, postproc_args=PostprocArgs())
    req_orig = GenerationRequest([1, 2], SamplingParams(max_tokens=2), postproc_params=pp_orig)
    req_orig.set_id(namespace_client_id(1, 9))
    px_cp._send_request(req_orig)
    assert req_orig.postproc_params is pp_orig
    assert sent_reqs[0].postproc_params is None and len(sent_meta) == 1

    # Thread #18: resolve_offload_bind_ip honors explicit 127.0.0.1 and checks allow_loopback on interface="lo".
    assert resolve_offload_bind_ip(bind_host="127.0.0.1", allow_loopback=True) == "127.0.0.1"
    with pytest.raises(ValueError, match="disallowed"):
        resolve_offload_bind_ip(bind_host="127.0.0.1", allow_loopback=False)
    with pytest.raises(ValueError, match="disallowed"):
        resolve_offload_bind_ip(interface="lo", allow_loopback=False)


def test_round2_review_regressions(tmp_path, monkeypatch):
    """Regressions for Round-2 CodeRabbit threads (#19, #24, #26, #28, #29, #31)."""
    from tensorrt_llm._utils import AdjustedSteadyClock
    from tensorrt_llm.serve import _offload_frontend as ofe
    from tensorrt_llm.serve.multi_frontend import SharedClockOffset
    from tensorrt_llm.serve.openai_server import OpenAIServer

    # Thread #24: disallowed dtype in fallback frame isolates failure and still delivers sibling valid response.
    bad_rsp = _synth_rsp(
        1,
        10,
        [4],
        True,
        additional_generation_outputs={"cpx": torch.tensor([1 + 2j], dtype=torch.complex64)},
    )
    enc_bad = encode_response_item(1, bad_rsp)
    assert enc_bad[0] == "E" and enc_bad[1] == 10
    delivered_fb: list[tuple[int, object]] = []
    srv = Rank0DirectControlServer(
        "127.0.0.1", on_retire=lambda _: None, on_fallback=delivered_fb.extend
    )
    zctx = zmq.Context()
    tx = zctx.socket(zmq.PUSH)
    tx.setsockopt(zmq.LINGER, 0)
    tx.connect(srv.address)
    try:
        good_item = encode_response_item(2, _synth_rsp(2, 20, [7], True))
        raw_bad_dtype_item = [
            "R",
            3,
            30,
            "D",
            [True, [[1]], [1], 0, 1],
            [True],
            {"additional_generation_outputs": {"cpx": {"__T__": ["complex64", [1], b"\x00" * 8]}}},
        ]
        tx.send(pack_direct_frame(3, [raw_bad_dtype_item, good_item], srv.hmac_key))
        dl = time.monotonic() + 2.0
        while not delivered_fb and time.monotonic() < dl:
            time.sleep(0.02)
        assert len(delivered_fb) == 1 and delivered_fb[0][0] == 2
    finally:
        tx.close()
        srv.close()

    # Thread #26 (A180): per-client chunk cap in _pending_direct emits ErrorResponse(should_abort=True)
    # on one asyncio loop and awaits task completion before closing pipes.
    auth, nonce = b"r2-auth-key", "r2-nonce"
    keys = derive_offload_keys(auth, nonce, 1)

    async def _run_chunk_cap_check() -> None:
        import contextlib

        feedin_q = ZeroMqQueue(
            ("tcp://127.0.0.1:*", keys.ppw_feedins[0]), is_server=True, socket_type=zmq.PAIR
        )
        feedin_q.socket.setsockopt(zmq.SNDTIMEO, 1000)
        feedin_q.socket.setsockopt(zmq.LINGER, 0)
        lanes = [
            ZeroMqQueue(
                (f"ipc://{tmp_path}/c_r_{i}.sock", keys.frontend),
                is_server=True,
                socket_type=zmq.PULL,
            )
            for i in range(2)
        ]
        meta_addr = (f"ipc://{tmp_path}/c_m_0.sock", keys.ppw_meta)
        ppw = PostprocWorker(
            feedin_q.address,
            [q.address for q in lanes],
            tokenizer_dir=None,  # type: ignore[arg-type]
            record_creator=PostprocWorker.default_record_creator,
            direct_pull_hmac=keys.direct_ppw,
            direct_bind_ip="127.0.0.1",
            meta_ipc_addr=meta_addr,
        )
        ppw._tokenizer = _StubTok()  # type: ignore[assignment]
        ppw._MAX_PENDING_CHUNKS_PER_CLIENT = 2
        d_tx = zctx.socket(zmq.PUSH)
        d_tx.setsockopt(zmq.LINGER, 0)
        d_tx.setsockopt(zmq.SNDTIMEO, 1000)
        d_tx.connect(ppw._direct_pull_endpoint)
        ppw_task = asyncio.create_task(ppw._batched_put())
        try:
            cid_ov = namespace_client_id(1, 55)
            for step in range(3):
                chunk = encode_response_item(55, _synth_rsp(55, cid_ov, [step], False))
                d_tx.send(pack_direct_frame(FRAME_DIRECT_RESPONSES, [chunk], keys.direct_ppw))
            got_ov = await asyncio.to_thread(lanes[1].get, 3.0)
            assert len(got_ov) == 1 and isinstance(got_ov[0], ErrorResponse)
            assert got_ov[0].client_id == cid_ov and got_ov[0].should_abort is True
            assert cid_ov not in ppw._pending_direct
        finally:
            try:
                feedin_q.put(None)
                await asyncio.wait_for(ppw_task, timeout=5.0)
            except BaseException:
                ppw_task.cancel()
                with contextlib.suppress(BaseException):
                    await ppw_task
            finally:
                d_tx.close()
                for q in [feedin_q, *lanes, ppw._pull_pipe, *ppw._push_pipes]:
                    if q.socket is not None:
                        q.socket.setsockopt(zmq.LINGER, 0)
                    q.close()

    asyncio.run(_run_chunk_cap_check())

    # Thread #28: start_offload_gen_managers rolls back ownership if manager start() fails.
    stopped: list[int] = []
    acquired: list[int] = []

    class _StubMgr:
        def __init__(self, *_a, **_kw) -> None:
            self.idx = len(acquired)

        def acquire_ownership(self) -> None:
            acquired.append(self.idx)

        def start(self) -> None:
            raise RuntimeError("boom on manager start")

        def stop(self) -> None:
            stopped.append(self.idx)

    monkeypatch.setattr(ofe, "OffloadGenFrontendManager", _StubMgr)
    cfg2 = _base_cfg()
    dcfg2 = extract_disagg_cfg(**cfg2, offload_generation_frontend=True)
    with pytest.raises(RuntimeError, match="boom on manager start"):
        ofe.start_offload_gen_managers(dcfg2, str(tmp_path / "disagg.yaml"), "dep-2")
    assert acquired == [0] and stopped == [0]

    # Thread #29: coordinator restart reloads replacement PPW endpoints and delivers responses.
    p1 = zctx.socket(zmq.PULL)
    p2 = zctx.socket(zmq.PULL)
    p1.setsockopt(zmq.LINGER, 0)
    p2.setsockopt(zmq.LINGER, 0)
    p1.bind("tcp://127.0.0.1:*")
    p2.bind("tcp://127.0.0.1:*")
    ep1, ep2 = p1.getsockopt_string(zmq.LAST_ENDPOINT), p2.getsockopt_string(zmq.LAST_ENDPOINT)
    mp_rel = tmp_path / ".offnode_ppw_direct.json"
    write_signed_manifest(
        str(mp_rel),
        {"ppw_direct_addrs": [ep1], "num_ppw": 1},
        auth_key=auth,
        session_nonce=nonce,
        purpose="manifest:direct_ppw",
    )
    ocfg_rel = OffloadWorkerConfig(
        str(tmp_path / "ep_rel.json"),
        str(mp_rel),
        "127.0.0.1",
        nonce,
        auth,
        keys.direct_ppw,
        keys.ppw_feedins,
    )
    sender_rel = DirectPostprocSender(ocfg_rel, rank=1, send_timeout_ms=200)
    try:
        cid_r = namespace_client_id(1, 77)
        sender_rel.send_responses([(1, _synth_rsp(1, cid_r, [1], False))])
        assert p1.poll(timeout=2000)
        ftype1, _ = unpack_direct_frame(p1.recv(), keys.direct_ppw)
        assert ftype1 == FRAME_DIRECT_RESPONSES
        # Simulate coordinator restart: close old PPW, publish replacement PPW endpoint.
        p1.close()
        write_signed_manifest(
            str(mp_rel),
            {"ppw_direct_addrs": [ep2], "num_ppw": 1},
            auth_key=auth,
            session_nonce=nonce,
            purpose="manifest:direct_ppw",
        )
        sender_rel._last_manifest_check = 0.0
        sender_rel.send_responses([(2, _synth_rsp(2, cid_r, [2], True))])
        assert p2.poll(timeout=3000)
        ftype2, body2 = unpack_direct_frame(p2.recv(), keys.direct_ppw)
        assert ftype2 == FRAME_DIRECT_RESPONSES and len(body2) == 1
        assert sender_rel.error is None
    finally:
        sender_rel.close(timeout_s=3.0)
        p1.close()
        p2.close()
        zctx.term()

    # Thread #31: loopback POST /steady_clock_offset must NOT overwrite synced remote GEN offset on offloaded FE.
    shared_clk = SharedClockOffset(str(tmp_path / "clk"))
    (tmp_path / "clk").mkdir()
    shared_clk.publish(-12.5)
    off_srv = SimpleNamespace(
        _is_offload_attached_frontend=True,
        _adjusted_steady_clock=AdjustedSteadyClock(time_source=lambda: 100.0),
        _shared_clock_offset=shared_clk,
    )
    off_srv._adjusted_steady_clock.set_reference_offset(-12.5)
    r_clk = asyncio.run(OpenAIServer.set_steady_clock_offset(off_srv, offset=0.0))  # type: ignore[arg-type]
    assert r_clk.status_code == 200
    assert off_srv._adjusted_steady_clock.now() == 87.5 and shared_clk.poll() == -12.5

    # Thread #19 & Round-4 #4/#19: exercise real PyExecutor._fetch_and_enqueue_requests with
    # batch_wait_timeout_ms=5000 on idle direct-postproc rank; must NOT wait an extra 5s batch fill.
    from contextlib import nullcontext

    from tensorrt_llm._torch.pyexecutor.executor_request_queue import ExecutorRequestQueue

    ex_idle = _stub_ex(0, 2)
    assert ex_idle._idle_direct_postproc_poll_timeout() is None
    ex_idle._direct_postproc_latched = True
    fake_sender = SimpleNamespace(error=None)
    ex_idle._direct_postproc_sender = fake_sender
    dp_timeout = ex_idle._idle_direct_postproc_poll_timeout()
    assert dp_timeout is not None and 0 < dp_timeout.total_seconds() <= 0.5
    req_q = ExecutorRequestQueue(
        dist=ex_idle.dist,
        max_batch_size=8,
        enable_iter_perf_stats=False,
        batch_wait_timeout_ms=5000,
    )

    class _WQ(list):
        def add_requests(self, rs):
            self.extend(rs)

    ex_idle.executor_request_queue = req_q
    ex_idle.enable_iter_perf_stats = False
    ex_idle.kv_connector_manager = None
    ex_idle.kv_cache_transceiver = None
    ex_idle._disagg_coordinator = SimpleNamespace(
        has_retiring_gen_receives=False, requires_gen_cancellation_consensus=False
    )
    ex_idle._disable_mpi = False
    ex_idle.control_requests = []
    ex_idle.canceled_req_ids = []
    ex_idle.is_shutdown = False
    ex_idle.is_warmup = False
    ex_idle._benchmark_sweep = False
    ex_idle._benchmark_stage_draining = False
    ex_idle.is_benchmark_disagg = False
    ex_idle._waiting_queue_needs_clock = False
    ex_idle.request_accumulated = []
    ex_idle.active_requests = []
    ex_idle.waiting_queue = _WQ()
    ex_idle.max_batch_size = 8
    ex_idle.hang_detector = SimpleNamespace(pause=lambda: nullcontext())
    ex_idle.request_broadcaster = SimpleNamespace(broadcast=lambda reqs, **kw: reqs)
    ex_idle._flush_staged_responses = lambda: None
    ex_idle._idle_kv_transfer_poll_timeout = lambda: None
    ex_idle._has_pending_context_retirement = lambda: False
    ex_idle._has_pending_connector_transfers = lambda: False
    ex_idle._check_kv_transfer_timeouts = lambda: None
    ex_idle._handle_special_queue_items = lambda reqs: reqs
    ex_idle.dist.tp_broadcast = lambda obj, root=0: obj

    # Set sender error as soon as the queue enters its bounded wait; fetch must return in ~0.5s, NOT 5.5s.
    orig_get = req_q.get_from_request_queue
    captured_wait_for_batch: list[bool] = []

    def _spied_get(timeout, **kwargs):
        captured_wait_for_batch.append(bool(kwargs.get("wait_for_batch")))
        fake_sender.error = RuntimeError("delayed idle send failure")
        return orig_get(timeout, **kwargs)

    req_q.get_from_request_queue = _spied_get  # type: ignore[method-assign]
    t0 = time.monotonic()
    ex_idle._fetch_and_enqueue_requests(ex_idle.waiting_queue, total_num_live_requests=0)
    elapsed = time.monotonic() - t0
    assert captured_wait_for_batch == [False]
    assert elapsed < 2.0, (
        f"idle fetch waited too long ({elapsed:.2f}s) with batch_wait_timeout_ms=5000"
    )
    assert ex_idle.waiting_queue == []
    with pytest.raises(RuntimeError, match="delayed idle send failure"):
        ex_idle._check_direct_postproc_error()


def test_round3_review_regressions(tmp_path, monkeypatch):
    """Regressions for Round-3 threads (#34 IMMEDIATE/retire, #38 coord port env, #39 pdeathsig)."""
    import subprocess
    import sys

    # Thread #34 (A81): with ZMQ_IMMEDIATE=1, keep dead port bound (not listening), gate forced
    # reload deterministically on replacement publication, verify send precedes retirement.
    auth, nonce = b"r3-auth-key", "r3-nonce"
    keys = derive_offload_keys(auth, nonce, 1)
    dead_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    zctx = zmq.Context()
    live_pull = zctx.socket(zmq.PULL)
    sender = None
    try:
        dead_sock.bind(("127.0.0.1", 0))
        dead_port = dead_sock.getsockname()[1]
        live_pull.setsockopt(zmq.LINGER, 0)
        live_pull.bind("tcp://127.0.0.1:*")
        live_ep = live_pull.getsockopt_string(zmq.LAST_ENDPOINT)
        mp = tmp_path / ".offnode_ppw_direct.json"
        write_signed_manifest(
            str(mp),
            {"ppw_direct_addrs": [f"tcp://127.0.0.1:{dead_port}"], "num_ppw": 1},
            auth_key=auth,
            session_nonce=nonce,
            purpose="manifest:direct_ppw",
        )
        events_order: list[str] = []
        retired: list[int] = []
        reload_hit = threading.Event()
        replacement_published = threading.Event()
        ocfg = OffloadWorkerConfig(
            str(tmp_path / "ep.json"),
            str(mp),
            "127.0.0.1",
            nonce,
            auth,
            keys.direct_ppw,
            keys.ppw_feedins,
        )

        def _on_retire(cids: list[int]) -> None:
            events_order.append("retire")
            retired.extend(cids)

        sender = DirectPostprocSender(
            ocfg, rank=0, send_timeout_ms=100, on_retire_client_ids=_on_retire
        )
        orig_reload = sender._maybe_reload_ppw_socks

        def _gated_reload(ctx, socks, *, force=False):
            if force:
                reload_hit.set()
                assert replacement_published.wait(timeout=5.0)
            res = orig_reload(ctx, socks, force=force)
            if force:
                events_order.append("reloaded")
            return res

        sender._maybe_reload_ppw_socks = _gated_reload  # type: ignore[method-assign]
        cid = namespace_client_id(1, 91)
        sender.send_responses([(91, _synth_rsp(91, cid, [1], True))])
        assert reload_hit.wait(timeout=3.0)
        # Must NOT have retired while connected only to unavailable dead_port.
        assert retired == []
        write_signed_manifest(
            str(mp),
            {"ppw_direct_addrs": [live_ep], "num_ppw": 1},
            auth_key=auth,
            session_nonce=nonce,
            purpose="manifest:direct_ppw",
        )
        replacement_published.set()
        assert live_pull.poll(timeout=3000)
        ftype, body = unpack_direct_frame(live_pull.recv(), keys.direct_ppw)
        assert ftype == FRAME_DIRECT_RESPONSES and len(body) == 1
        assert sender.close(timeout_s=3.0) is None
        assert retired == [cid] and sender.error is None
        assert events_order.index("reloaded") < events_order.index("retire")
    finally:
        if sender is not None:
            sender.close(timeout_s=3.0)
        dead_sock.close()
        live_pull.close()
        zctx.term()

    # Thread #38 / A178: TRTLLM_DISAGG_COORDINATOR_PORT only collides when the coordinator
    # control port (not num_workers > 1 worker-rank config parsing) overlaps offload ports.
    monkeypatch.setenv("TRTLLM_DISAGG_COORDINATOR_PORT", "18677")
    cfg_env = _base_cfg()
    cfg_env["num_workers"] = 2
    parsed_env = extract_disagg_cfg(**cfg_env, offload_generation_frontend=True)
    assert parsed_env.offload_generation_frontend is True
    with pytest.raises(ValueError, match="collides"):
        extract_disagg_cfg(
            **_base_cfg(),
            offload_generation_frontend=True,
            offload_generation_frontend_port=8000,
        )
    monkeypatch.delenv("TRTLLM_DISAGG_COORDINATOR_PORT", raising=False)

    # Thread #39 / Round-5 #17: child armed with arm_parent_death_signal releases listener on supervisor SIGKILL,
    # with process-group cleanup in an outer finally so a regression cannot leak a 30s orphan.
    if sys.platform == "linux":
        import signal as _signal

        port_file = tmp_path / "child_port.txt"
        child_code = (
            "import os, signal, socket, sys, time; "
            "from tensorrt_llm.executor.direct_postproc import arm_parent_death_signal; "
            "arm_parent_death_signal(int(sys.argv[2])); "
            "s = socket.socket(socket.AF_INET, socket.SOCK_STREAM); "
            "s.bind(('127.0.0.1', 0)); s.listen(1); "
            "tmp = sys.argv[1] + '.tmp'; "
            "open(tmp, 'w').write(str(s.getsockname()[1])); "
            "os.replace(tmp, sys.argv[1]); "
            "time.sleep(30)"
        )
        sup_code = (
            "import os, subprocess, sys, time; "
            f"subprocess.Popen([sys.executable, '-c', {child_code!r}, {str(port_file)!r}, str(os.getpid())]); "
            "time.sleep(30)"
        )
        sup_env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
        sup = subprocess.Popen(
            [sys.executable, "-c", sup_code],
            env=sup_env,
            start_new_session=True,
        )
        try:
            try:
                dl = time.monotonic() + 25.0
                while not port_file.is_file() and time.monotonic() < dl:
                    time.sleep(0.05)
                assert port_file.is_file()
                c_port = int(port_file.read_text().strip())
            finally:
                sup.kill()
                sup.wait(timeout=5.0)
            # Once supervisor is SIGKILLed, kernel SIGTERMs the child and releases c_port.
            released, dl = False, time.monotonic() + 5.0
            while time.monotonic() < dl:
                try:
                    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
                        probe.bind(("127.0.0.1", c_port))
                        released = True
                        break
                except OSError:
                    time.sleep(0.05)
            assert released
        finally:
            try:
                os.killpg(sup.pid, _signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                sup.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                pass


def test_round4_review_regressions(tmp_path, monkeypatch):
    """Regressions for Round-4 review comments (#3, #5, #7, #9-#11, #13-#16)."""
    import sys
    from http.server import BaseHTTPRequestHandler, HTTPServer

    from tensorrt_llm._utils import get_steady_clock_now_in_seconds
    from tensorrt_llm.executor.base_worker import AwaitResponseHelper
    from tensorrt_llm.executor.direct_postproc import (
        arm_parent_death_signal,
        wrap_direct_postproc_response,
    )
    from tensorrt_llm.llmapi.disagg_utils import extract_disagg_cfg
    from tensorrt_llm.llmapi.engine_client.result import GenerationResult
    from tensorrt_llm.serve._offload_frontend import OffloadGenFrontendManager, SharedClockOffset

    # #3: _close_direct_postproc propagates close() error into _event_loop_error without clobbering existing error.
    ex_drain = _stub_ex(0, 2)
    ex_drain._event_loop_error = None
    ex_drain._direct_postproc_sender = SimpleNamespace(close=lambda: RuntimeError("drain failed"))
    err = ex_drain._close_direct_postproc()
    assert isinstance(err, RuntimeError) and "drain failed" in str(ex_drain._event_loop_error)
    ex_keep = _stub_ex(0, 2)
    ex_keep._event_loop_error = ValueError("original loop err")
    ex_keep._direct_postproc_sender = SimpleNamespace(close=lambda: RuntimeError("secondary"))
    ex_keep._close_direct_postproc()
    assert isinstance(ex_keep._event_loop_error, ValueError)

    # #5: generation_logits is faithfully encoded/decoded over zero-pickle codec.
    gen_logits = torch.randn(1, 16, dtype=torch.float16)
    rsp_gl = _synth_rsp(55, namespace_client_id(1, 55), [7], True)
    rsp_gl.result.generation_logits = gen_logits
    _, dec_gl = decode_response_item(encode_response_item(55, rsp_gl))
    assert dec_gl.result.generation_logits is not None
    assert torch.allclose(dec_gl.result.generation_logits, gen_logits)

    # #7: arm_parent_death_signal raises OSError when libc.prctl returns -1.
    if sys.platform == "linux":
        import ctypes

        fake_libc = SimpleNamespace(prctl=lambda *a: -1)
        monkeypatch.setattr(ctypes, "CDLL", lambda *a, **k: fake_libc)
        with pytest.raises(OSError, match="PR_SET_PDEATHSIG"):
            arm_parent_death_signal(os.getppid())
        monkeypatch.undo()

    # #9: AwaitResponseHelper surfaces zmq.Again on PPW feed-in queue fatally into engine._event_loop_error.
    class _TimeoutQ:
        def put(self, _batch):
            raise zmq.Again("ppw stalled")

    eng_stub = SimpleNamespace(_event_loop_error=None)
    w_stub = SimpleNamespace(
        engine=eng_stub,
        enable_postprocess_parallel=True,
        postproc_queues=[_TimeoutQ()],
        frontend_result_queues=None,
        result_queue=None,
        _pop_result=lambda _cid: None,
        _has_background_error=lambda: False,
        _results={},
        _client_id_to_request_id={},
        _refused_client_ids=set(),
        _direct_postproc_enabled=False,
        postproc_config=SimpleNamespace(enabled=True, num_postprocess_workers=1),
    )
    helper = AwaitResponseHelper(w_stub)
    with pytest.raises(RuntimeError, match="feed-in send timed out"):
        helper.handle_for_ipc_batched([ErrorResponse(1, "boom", 1)])
    assert isinstance(eng_stub._event_loop_error, RuntimeError)

    # #10: deferred worker startup schedules late store_host_donor when late_delay_seconds > 0.
    from tensorrt_llm.executor.worker import _start_deferred_worker

    donor_calls = {"late": 0}
    started = {"n": 0}
    eng_donor = SimpleNamespace(
        worker_started=False,
        store_host_donor=SimpleNamespace(
            late_delay_seconds=5.0,
            schedule_late=lambda: donor_calls.__setitem__("late", donor_calls["late"] + 1),
        ),
        start_worker=lambda: started.__setitem__("n", started["n"] + 1),
    )
    _start_deferred_worker(eng_donor)
    assert donor_calls["late"] == 1 and started["n"] == 1

    # #11: shared context/GEN address rejected when offload=True, allowed when offload=False.
    shared_cfg = {
        "hostname": "127.0.0.1",
        "port": 8000,
        "internal_request_auth_key": "k-shared",
        "context_servers": {"num_instances": 1, "urls": ["10.0.0.1:8001"]},
        "generation_servers": {
            "num_instances": 1,
            "urls": ["10.0.0.1:8001"],
            "num_serve_frontends": 2,
            "num_postprocess_workers": 1,
        },
    }
    extract_disagg_cfg(**shared_cfg, offload_generation_frontend=False)
    with pytest.raises(ValueError, match="shared context/generation address"):
        extract_disagg_cfg(**shared_cfg, offload_generation_frontend=True)

    # #13: cancelled prompt-logprobs with empty output tokens converts AssertionError -> terminal ErrorResponse.
    rsp_empty = _synth_rsp(
        77,
        namespace_client_id(1, 77),
        [],
        True,
        context_prompt_logprob_rows=[reduce_prompt_logprobs(torch.randn(1, 16), [11], 1)],
    )
    wrapped = wrap_direct_postproc_response(
        rsp_empty,
        SamplingParams(max_tokens=4, prompt_logprobs=1),
        [10, 11],
        False,
    )
    assert isinstance(wrapped, ErrorResponse) and wrapped.client_id == rsp_empty.client_id

    # #14 (N3): ErrorResponse(should_abort=True) preserves original error even if abort() raises,
    # and calls abort() exactly once.
    reported: list[str] = []
    abort_calls = {"n": 0}

    def _failing_abort() -> None:
        abort_calls["n"] += 1
        raise RuntimeError("cancel send failed")

    gr = GenerationResult.__new__(GenerationResult)
    gr._error_msg = None
    gr._done = False
    gr._aborted = False
    gr.abort = _failing_abort  # type: ignore[method-assign]
    gr._background_error_handler = lambda: reported.append  # type: ignore[assignment]
    gr._handle_response(ErrorResponse(42, "original ppw error", 42, should_abort=True))
    assert abort_calls["n"] == 1
    assert gr._done is True and gr._error_msg == "original ppw error"
    assert reported == ["original ppw error"]

    # #15/#16 & N2/N3: drive OffloadGenFrontendManager._run() end-to-end with a distinct
    # GEN-side config path, ephemeral port, and a clock endpoint that first fails (503) then recovers.
    calls = {"n": 0}

    class _ClockHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            calls["n"] += 1
            if calls["n"] <= 2:
                self.send_response(503)
                self.end_headers()
                return
            now = get_steady_clock_now_in_seconds() + 5.0
            body = json.dumps({"receive_ts": now, "transmit_ts": now}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    srv = HTTPServer(("127.0.0.1", 0), _ClockHandler)
    t_srv = threading.Thread(target=srv.serve_forever, daemon=True)
    t_srv.start()
    try:
        url = f"http://127.0.0.1:{srv.server_address[1]}"
        from tensorrt_llm.serve import _offload_frontend as _ofe

        att_dir = tmp_path / "mgr_alias_dir"
        att_dir.mkdir(mode=0o700)
        att_file = att_dir / ".offnode_gen_attach.json"
        write_signed_manifest(
            str(att_file),
            {
                "attach_info": {
                    "mode": "classic",
                    "offnode": True,
                    "gen_ip": "127.0.0.1",
                    "request_addr": "tcp://127.0.0.1:49999",
                    "launcher_result_addr": "tcp://127.0.0.1:49998",
                    "ppw_feedin_addrs": ["tcp://127.0.0.1:49997"],
                    "direct_postproc_active": False,
                    "num_frontends": 2,
                    "model_world_size": 1,
                    "rpc_addr": "tcp://127.0.0.1:49996",
                },
                "num_frontends": 2,
                "tokenizer_dir": str(tmp_path),
                "trust_remote_code": False,
                "input_processor_runs_without_gpu": True,
                "post_processor_hook": None,
                "disagg_launch": {
                    "disagg_config_file": "/mnt/gen/disagg.yaml",
                    "instance_idx": 3,
                },
                "model": "stub-model",
                "gpus_per_node": 1,
                "launcher_url": url,
            },
            auth_key=b"k-mgr-alias",
            session_nonce="nonce-mgr-alias",
            purpose="manifest:attach",
        )
        captured_fe_specs: list[dict] = []
        fe_spawn_calls = {"n": 0}
        sync_outcomes: list[str] = []
        clock_ready = threading.Event()
        orig_sync = _ofe._sync_remote_gen_clock

        def _tracking_sync(l_url, clk, **kw):
            qual, delay = orig_sync(l_url, clk, **kw)
            sync_outcomes.append(qual)
            if qual == "fine":
                clock_ready.set()
            return qual, delay

        class _LiveProc:
            pid = 99999

            def poll(self):
                return None

            def terminate(self):
                pass

            def wait(self, timeout=None):
                return 0

            def kill(self):
                pass

        def _fake_spawn_group(self_mgr, cmd, envs, ready_env, target):
            if ready_env == "TLLM_FRONTEND_READY_FD":
                fe_spawn_calls["n"] += 1
                for e in envs:
                    captured_fe_specs.append(json.loads(e["TLLM_OFFLOAD_FE_SPEC"]))
            procs = [_LiveProc() for _ in envs]
            target.extend(procs)
            return procs

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as free_s:
            free_s.bind(("127.0.0.1", 0))
            ephemeral_port = free_s.getsockname()[1]

        monkeypatch.setattr(_ofe, "_sync_remote_gen_clock", _tracking_sync)
        monkeypatch.setattr(_ofe, "probe_tcp_endpoint", lambda *a, **k: True)
        monkeypatch.setattr(_ofe, "_probe_offload_rpc_session", lambda *a, **k: 1)
        monkeypatch.setattr(OffloadGenFrontendManager, "_spawn_group", _fake_spawn_group)
        mgr_alias = OffloadGenFrontendManager(
            str(att_file),
            local_port=ephemeral_port,
            auth_key="k-mgr-alias",
            bind_host="127.0.0.1",
            gen_host="127.0.0.1",
            coordinator_config_file="/mnt/coord/disagg.yaml",
        )
        mgr_alias._remote_probe_interval_s = 0.05
        mgr_alias.start()
        try:
            assert clock_ready.wait(timeout=5.0), (
                "Manager failed to retry clock sync on monitor tick"
            )
            assert sync_outcomes[0] == "none" and "fine" in sync_outcomes[1:]
            assert fe_spawn_calls["n"] == 1
            assert len(captured_fe_specs) == 1
            assert captured_fe_specs[0]["disagg_config_file"] == "/mnt/coord/disagg.yaml"
            assert captured_fe_specs[0]["instance_idx"] == 3
            assert mgr_alias._ipc_dir is not None
            assert abs(SharedClockOffset(mgr_alias._ipc_dir).poll() + 5.0) < 0.5
        finally:
            mgr_alias.stop()
    finally:
        srv.shutdown()
        srv.server_close()
        t_srv.join(timeout=3.0)


def test_round5_review_regressions(tmp_path, monkeypatch):
    """Regressions for Round-5 review comments (#3-#16)."""
    import ast

    # #3: launch_server launcher offload branch publishes manifest without calling _spawn_attached_frontends,
    # whereas default-off branch calls _spawn_attached_frontends.
    import contextlib
    import inspect
    import socket
    import subprocess

    from tensorrt_llm.commands import serve as serve_mod
    from tensorrt_llm.executor import base_worker as bw_mod
    from tensorrt_llm.executor import direct_postproc as dp_mod
    from tensorrt_llm.executor.direct_postproc import (
        DirectPostprocSender,
        build_direct_dereg_fp_msg,
        build_direct_reg_fp_msg,
        derive_offload_keys,
        read_signed_manifest,
        resolve_offload_bind_ip,
    )
    from tensorrt_llm.executor.ipc import HmacVerificationError, IpcQueue
    from tensorrt_llm.executor.request import GenerationRequest
    from tensorrt_llm.executor.utils import OffloadWorkerConfig, PostprocWorkerConfig
    from tensorrt_llm.llmapi.disagg_utils import extract_disagg_cfg
    from tensorrt_llm.llmapi.engine_client.postproc_worker import PostprocWorker
    from tensorrt_llm.llmapi.engine_client.proxy import GenerationExecutorProxy
    from tensorrt_llm.serve import _offload_frontend as ofe_mod

    for offload_on in (True, False):
        events: list[str] = []
        captured_llm_kwargs: dict = {}

        class _StubLlm:
            args = SimpleNamespace(serve_graceful_shutdown_timeout_s=0)

            def __init__(self, **kw):
                captured_llm_kwargs.update(kw)

            def shutdown(self):
                events.append("shutdown")

        @contextlib.contextmanager
        def _fake_bind(*a, **k):
            yield SimpleNamespace(
                getsockname=lambda: ("127.0.0.1", 19777),
                close=lambda: events.append("sock_close"),
            )

        @contextlib.contextmanager
        def _fake_null(*a, **k):
            yield None

        class _StubServer:
            app = None

            def __init__(self, *a, **k):
                pass

            def __call__(self, *sa, **sk):
                return asyncio.sleep(0)

        monkeypatch.setattr(serve_mod, "PyTorchLLM", _StubLlm)
        monkeypatch.setattr(serve_mod, "OpenAIServer", _StubServer)
        monkeypatch.setattr(serve_mod, "_reserve_multi_frontend_port", _fake_null)
        monkeypatch.setattr(serve_mod, "_bind_listener", _fake_bind)
        monkeypatch.setattr(serve_mod, "_signal_frontend_ready", lambda *a, **k: None)
        monkeypatch.setattr(
            serve_mod,
            "_listen_on_launcher_uds",
            lambda _llm: (SimpleNamespace(close=lambda: None), str(tmp_path / "u.sock")),
        )
        monkeypatch.setattr(serve_mod, "_share_prometheus_multiproc_dir", lambda *a, **k: None)
        monkeypatch.setattr(
            serve_mod,
            "_spawn_attached_frontends",
            lambda *a, **k: (events.append("spawn_attached") or []),
        )
        monkeypatch.setattr(
            serve_mod,
            "_watch_attached_frontends",
            lambda *a, **k: threading.Event(),
        )
        pub_dir = tmp_path / f"pub_dir_{offload_on}"
        pub_path = str(pub_dir / ".offnode_gen_attach.json")

        def _fake_publish(*a, **k):
            events.append("publish_offload")
            open(pub_path, "w").write("{}")
            return pub_path

        monkeypatch.setattr(ofe_mod, "publish_offload_attach_manifest", _fake_publish)
        monkeypatch.setattr(serve_mod.uvloop, "run", lambda coro: coro.close())
        monkeypatch.setenv("TRTLLM_RESPONSES_API_DISABLE_STORE", "1")
        serve_mod.launch_server(
            host="127.0.0.1",
            port=19777,
            llm_args={
                "backend": "pytorch",
                "model": "stub-model",
                "num_serve_frontends": 2,
                "num_postprocess_workers": 1,
            },
            internal_disagg_auth_key="k-launch" if offload_on else None,
            offload_frontend_dir=str(pub_dir) if offload_on else None,
            offload_disagg_launch={"disagg_config_file": "/x.yaml", "instance_idx": 0},
        )
        if offload_on:
            assert "publish_offload" in events and "spawn_attached" not in events
            assert "_offload_frontend_config" in captured_llm_kwargs
            assert not os.path.exists(pub_path)
        else:
            assert "spawn_attached" in events and "publish_offload" not in events
            assert "_offload_frontend_config" not in captured_llm_kwargs
    monkeypatch.undo()

    # #4: _drain_disagg_fleet preserves the 10s default-off grace period (worker finishing at 7s is not SIGKILLed).
    class _SlowWorker:
        def __init__(self, finish_at_s: float):
            self.finish_at_s = finish_at_s
            self.terminated = False
            self.killed = False
            self._exited = False

        def poll(self):
            return 0 if self._exited else None

        def terminate(self):
            self.terminated = True

        def wait(self, timeout=None):
            if self.killed or timeout is None or timeout >= self.finish_at_s:
                self._exited = True
                return 0
            raise subprocess.TimeoutExpired("worker", timeout)

        def kill(self):
            self.killed = True
            self._exited = True

    w_default = _SlowWorker(finish_at_s=7.0)
    serve_mod._drain_disagg_fleet([w_default], 10.0)
    assert w_default.terminated and not w_default.killed
    w_short = _SlowWorker(finish_at_s=7.0)
    serve_mod._drain_disagg_fleet([w_short], 5.0)
    assert w_short.terminated and w_short.killed

    # #5: BaseWorker._retire_direct_client_ids cleans up _wire_request_origins and invokes clear_client_wire_state.
    from tensorrt_llm.executor.zmq_wire import worker_bridge as wb_mod

    cleared: list[int] = []
    monkeypatch.setattr(wb_mod, "clear_client_wire_state", lambda _w, cid: cleared.append(cid))
    bw = object.__new__(bw_mod.BaseWorker)
    bw.doing_shutdown = True
    bw._results_lock = threading.RLock()
    bw._client_id_to_request_id = {10: 100}
    bw._direct_pending_register = set()
    bw._direct_early_retired = set()
    bw._wire_request_origins = {10: "origin"}
    bw._serve_engine_wire_state_key = object()
    bw._retire_direct_client_ids([10])
    assert 10 not in bw._client_id_to_request_id
    assert 10 not in bw._wire_request_origins
    assert cleared == [10]
    monkeypatch.undo()

    # #6: direct_postproc.py does not import fcntl at module top level and rejects interface on non-Linux.
    src_tree = ast.parse(inspect.getsource(dp_mod))
    top_imports = {
        alias.name for node in src_tree.body if isinstance(node, ast.Import) for alias in node.names
    }
    assert "fcntl" not in top_imports
    monkeypatch.setattr(dp_mod.sys, "platform", "win32")
    with pytest.raises(ValueError, match="only supported on Linux"):
        resolve_offload_bind_ip(interface="eth0")
    monkeypatch.undo()

    # #7: resolve_offload_bind_ip honors explicit loopback hostname when allow_loopback=True and rejects otherwise.
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, *a, **k: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 0))]
        if host == "localhost"
        else [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.9.9.9", 0))],
    )
    assert resolve_offload_bind_ip(bind_host="localhost", allow_loopback=True) == "127.0.0.1"
    with pytest.raises(ValueError, match="did not resolve to a permitted IPv4"):
        resolve_offload_bind_ip(bind_host="localhost", allow_loopback=False)
    monkeypatch.undo()

    # #8 (R3): non-ASCII manifest_mac raises HmacVerificationError and waiter retries after first
    # failed read (event-gated, no sleep).
    bad_dir = tmp_path / "bad_mac_dir"
    bad_dir.mkdir(mode=0o700)
    bad_file = bad_dir / "manifest.json"
    bad_file.write_text(
        json.dumps({"payload": {"ok": 1}, "session_nonce": "n1", "manifest_mac": "é" * 64}),
        encoding="utf-8",
    )
    with pytest.raises(HmacVerificationError):
        read_signed_manifest(str(bad_file), auth_key=b"k-mac", purpose="manifest:attach")

    first_bad_seen = threading.Event()
    orig_read_mf = ofe_mod.read_signed_manifest

    def _spy_read_mf(*a, **k):
        try:
            return orig_read_mf(*a, **k)
        except HmacVerificationError:
            first_bad_seen.set()
            raise

    monkeypatch.setattr(ofe_mod, "read_signed_manifest", _spy_read_mf)
    monkeypatch.setattr(ofe_mod, "probe_tcp_endpoint", lambda *a, **k: True)
    monkeypatch.setattr(ofe_mod, "_probe_offload_rpc_session", lambda *a, **k: 2)
    mgr_mac = ofe_mod.OffloadGenFrontendManager(str(bad_file), local_port=18688, auth_key="k-mac")

    def _replace_with_valid():
        assert first_bad_seen.wait(timeout=3.0)
        write_signed_manifest(
            str(bad_file),
            {
                "attach_info": {
                    "request_addr": "tcp://127.0.0.1:49999",
                    "rpc_addr": "tcp://127.0.0.1:49998",
                },
                "ok": True,
            },
            auth_key=b"k-mac",
            session_nonce="n-good",
            purpose="manifest:attach",
        )

    t_rep = threading.Thread(target=_replace_with_valid, daemon=True)
    t_rep.start()
    try:
        doc_ok, nonce_ok, epoch_ok = mgr_mac._wait_for_live_manifest()
        assert (
            doc_ok is not None and doc_ok["ok"] is True and nonce_ok == "n-good" and epoch_ok == 2
        )
    finally:
        t_rep.join(timeout=3.0)
    monkeypatch.undo()

    # #9: non-final unsupported dtype sets should_abort=True; final sets False; ErrorResponse preserves flag.
    rsp_nf = _synth_rsp(81, namespace_client_id(1, 81), [5], False)
    rsp_nf.result.generation_logits = torch.zeros(1, 4, dtype=torch.complex64)
    _, dec_nf = decode_response_item(encode_response_item(81, rsp_nf))
    assert isinstance(dec_nf, ErrorResponse) and dec_nf.should_abort is True
    rsp_fin = _synth_rsp(82, namespace_client_id(1, 82), [5], True)
    rsp_fin.result.generation_logits = torch.zeros(1, 4, dtype=torch.complex64)
    _, dec_fin = decode_response_item(encode_response_item(82, rsp_fin))
    assert isinstance(dec_fin, ErrorResponse) and dec_fin.should_abort is False
    _, dec_err = decode_response_item(
        encode_response_item(83, ErrorResponse(83, "explicit", 83, should_abort=True))
    )
    assert isinstance(dec_err, ErrorResponse) and dec_err.should_abort is True

    # #10: failed _open_push / _open_pushes closes opened sockets so ctx.term() never hangs.
    closed_count = {"n": 0}

    class _FakeSock:
        def __init__(self, fail_connect: bool):
            self._fail = fail_connect

        def setsockopt(self, *a):
            pass

        def connect(self, addr):
            if self._fail:
                raise zmq.ZMQError(errno=22, msg="bad addr")

        def close(self, linger=None):
            closed_count["n"] += 1

    class _FakeCtx:
        def __init__(self):
            self.n = 0

        def socket(self, _stype):
            self.n += 1
            return _FakeSock(fail_connect=(self.n == 2))

    s_stub = DirectPostprocSender.__new__(DirectPostprocSender)
    s_stub._sndhwm = 8
    s_stub._send_ms = 50
    with pytest.raises(zmq.ZMQError):
        s_stub._open_pushes(_FakeCtx(), ["tcp://127.0.0.1:1", "tcp://127.0.0.1:2"])
    assert closed_count["n"] == 2

    # #11 (A81): 2-PPW partial manifest replacement delivers lane 0 EXACTLY ONCE and lane 1 to
    # replacement; dead port stays bound (not listening) and reload gates on publication.
    p_dir = tmp_path / "partial_reload"
    p_dir.mkdir(mode=0o700)
    p_mf = str(p_dir / ".offnode_ppw_direct.json")
    p_keys = derive_offload_keys(b"k-part", "nonce-part", 2)
    zctx = zmq.Context()
    s0 = zctx.socket(zmq.PULL)
    s1_live = zctx.socket(zmq.PULL)
    dead_probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    p_sender = None
    try:
        p0 = s0.bind_to_random_port("tcp://127.0.0.1")
        p1_live = s1_live.bind_to_random_port("tcp://127.0.0.1")
        dead_probe.bind(("127.0.0.1", 0))
        dead_p1 = dead_probe.getsockname()[1]
        write_signed_manifest(
            p_mf,
            {"ppw_direct_addrs": [f"tcp://127.0.0.1:{p0}", f"tcp://127.0.0.1:{dead_p1}"]},
            auth_key=b"k-part",
            session_nonce="nonce-part",
            purpose="manifest:direct_ppw",
        )
        p_cfg = OffloadWorkerConfig(
            endpoints_path=str(p_dir / "ep.json"),
            direct_ppw_endpoints_file=p_mf,
            bind_ip="127.0.0.1",
            session_nonce="nonce-part",
            auth_key=b"k-part",
            direct_ppw_hmac=p_keys.direct_ppw,
            ppw_feedin_hmacs=p_keys.ppw_feedins,
        )
        p_retired: list[int] = []
        p_order: list[str] = []
        reload_waiting = threading.Event()
        manifest_updated = threading.Event()
        lane0_sends = {"n": 0}

        sock_lanes: dict[int, int] = {}

        def _p_retire(cids: list[int]) -> None:
            p_order.append(f"retire:{sorted(cids)}")
            p_retired.extend(cids)

        p_sender = DirectPostprocSender(
            p_cfg,
            rank=0,
            on_retire_client_ids=_p_retire,
            send_timeout_ms=100,
        )
        orig_open = p_sender._open_push
        orig_send_nb = p_sender._sock_send_noblock
        orig_p_reload = p_sender._maybe_reload_ppw_socks

        def _wrapped_open(ctx, addr):
            sock = orig_open(ctx, addr)
            sock_lanes[id(sock)] = 0 if addr.endswith(f":{p0}") else 1
            return sock

        def _counted_send(sock, frame):
            orig_send_nb(sock, frame)
            if sock_lanes.get(id(sock)) == 0:
                lane0_sends["n"] += 1
            else:
                p_order.append("lane1_sent")

        def _gated_p_reload(ctx, socks, *, force=False):
            if force:
                reload_waiting.set()
                assert manifest_updated.wait(timeout=5.0)
            return orig_p_reload(ctx, socks, force=force)

        p_sender._open_push = _wrapped_open  # type: ignore[method-assign]
        p_sender._sock_send_noblock = _counted_send  # type: ignore[method-assign]
        p_sender._maybe_reload_ppw_socks = _gated_p_reload  # type: ignore[method-assign]

        r_lane0 = _synth_rsp(100, namespace_client_id(1, 2), [11], True)  # cid % 2 == 0
        r_lane1 = _synth_rsp(101, namespace_client_id(1, 3), [22], True)  # cid % 2 == 1
        p_sender.send_responses([(100, r_lane0), (101, r_lane1)])
        assert reload_waiting.wait(timeout=3.0)
        write_signed_manifest(
            p_mf,
            {"ppw_direct_addrs": [f"tcp://127.0.0.1:{p0}", f"tcp://127.0.0.1:{p1_live}"]},
            auth_key=b"k-part",
            session_nonce="nonce-part",
            purpose="manifest:direct_ppw",
        )
        manifest_updated.set()
        assert p_sender.close(timeout_s=3.0) is None
        s0.setsockopt(zmq.RCVTIMEO, 1000)
        s1_live.setsockopt(zmq.RCVTIMEO, 1000)
        f0 = s0.recv()
        f1 = s1_live.recv()
        assert unpack_direct_frame(f0, p_keys.direct_ppw)[1][0][2] == r_lane0.client_id
        assert unpack_direct_frame(f1, p_keys.direct_ppw)[1][0][2] == r_lane1.client_id
        assert lane0_sends["n"] == 1
        # Crucial: lane 0 MUST NOT receive a duplicate second copy after lane 1's partial reload.
        s0.setsockopt(zmq.RCVTIMEO, 200)
        with pytest.raises(zmq.Again):
            s0.recv()
        assert set(p_retired) == {r_lane0.client_id, r_lane1.client_id}
        assert p_order.index("lane1_sent") < max(
            i for i, ev in enumerate(p_order) if ev.startswith("retire:")
        )
    finally:
        if p_sender is not None:
            p_sender.close(timeout_s=3.0)
        dead_probe.close()
        s0.close(linger=0)
        s1_live.close(linger=0)
        zctx.term()

    # #12: offload ports checked against local loopback context listeners, remote context allowed.
    base_ctx_cfg = {
        "hostname": "127.0.0.1",
        "port": 8000,
        "internal_request_auth_key": "k-ctx-port",
        "generation_servers": {
            "num_instances": 1,
            "urls": ["10.0.0.2:8003"],
            "num_serve_frontends": 2,
            "num_postprocess_workers": 1,
        },
    }
    extract_disagg_cfg(
        **base_ctx_cfg,
        context_servers={"num_instances": 1, "urls": ["10.0.0.9:18677"]},
        offload_generation_frontend=True,
    )
    with pytest.raises(ValueError, match="local loopback context port"):
        extract_disagg_cfg(
            **base_ctx_cfg,
            context_servers={"num_instances": 1, "urls": ["127.0.0.1:18677"]},
            offload_generation_frontend=True,
        )

    # #13: PostprocWorker bounds total retained bytes in _pending_direct across unmatched clients.
    async def _run_byte_cap_and_dereg():
        z = zmq.Context()
        hmac_k = b"\x33" * 32
        meta_k = b"\x44" * 32
        feed_addr = (f"ipc://{tmp_path}/feed_r5.ipc", meta_k)
        push_addr = (f"ipc://{tmp_path}/push_r5.ipc", meta_k)
        meta_addr = (f"ipc://{tmp_path}/meta_r5.ipc", meta_k)
        feed_s = z.socket(zmq.PAIR)
        feed_s.bind(feed_addr[0])
        push_s = z.socket(zmq.PULL)
        push_s.bind(push_addr[0])
        port_f = str(tmp_path / "r5_ppw.port")
        monkeypatch.setattr(PostprocWorker, "_MAX_PENDING_DIRECT_BYTES", 2048)
        ppw = PostprocWorker(
            pull_pipe_addr=feed_addr,
            push_pipe_addrs=[push_addr],
            tokenizer_dir=None,  # type: ignore[arg-type]
            record_creator=PostprocWorker.default_record_creator,
            direct_pull_hmac=hmac_k,
            direct_bind_ip="127.0.0.1",
            direct_port_file=port_f,
            meta_ipc_addr=meta_addr,
        )
        ppw._tokenizer = _StubTok()  # type: ignore[assignment]
        meta_q = IpcQueue(meta_addr, is_server=False, socket_type=zmq.DEALER, name="r5_meta_tx")
        direct_tx = z.socket(zmq.PUSH)
        direct_tx.setsockopt(zmq.LINGER, 0)
        direct_tx.connect(ppw._direct_pull_endpoint)
        gen = ppw._mainloop()
        try:
            # Two unmatched clients each carrying a ~1600B tensor exceed 2048B budget (< count caps).
            c1, c2 = namespace_client_id(0, 501), namespace_client_id(0, 502)
            r1 = _synth_rsp(501, c1, [1], False)
            r1.result.generation_logits = torch.zeros(1, 400, dtype=torch.float32)  # 1600B
            r2 = _synth_rsp(502, c2, [1], False)
            r2.result.generation_logits = torch.zeros(1, 400, dtype=torch.float32)  # 1600B
            direct_tx.send(
                pack_direct_frame(
                    FRAME_DIRECT_RESPONSES,
                    [encode_response_item(501, r1), encode_response_item(502, r2)],
                    hmac_k,
                )
            )
            batch = await asyncio.wait_for(gen.__anext__(), timeout=5.0)
            evicted = [x for x in batch if isinstance(x, ErrorResponse)]
            assert len(evicted) == 1 and evicted[0].client_id == c1 and evicted[0].should_abort
            assert c1 not in ppw._pending_direct and c2 in ppw._pending_direct
            assert 0 < ppw._pending_direct_bytes <= 2048

            # #16: Proxy rollback DEREG_FP after REG_FP (and reversed order DEREG_FP before REG_FP)
            # leaves zero retained join state in PPW.
            cid_rb = namespace_client_id(0, 601)
            cid_early = namespace_client_id(0, 602)
            req_rb = GenerationRequest(
                prompt_token_ids=[1, 2],
                sampling_params=SamplingParams(max_tokens=4),
            )
            req_rb.set_id(cid_rb)
            sent_meta: list = []

            class _ClosedSender:
                _closed = False

                def send(self, _payload):
                    self._closed = True
                    return False

                def close(self, *a, **k):
                    return False

            p_rb = object.__new__(GenerationExecutorProxy)
            p_rb._direct_ppw_meta_queues = [SimpleNamespace(put=sent_meta.append)]
            p_rb._direct_ppw_meta_lock = threading.Lock()
            p_rb._request_sender = _ClosedSender()
            with pytest.raises(RuntimeError, match="background request writer"):
                p_rb._send_request(req_rb)
            assert sent_meta == []

            # Also verify unbatched request_queue.put() failure emits DEREG_FP rollback.
            sent_unbatched: list = []
            p_ub = object.__new__(GenerationExecutorProxy)
            p_ub._direct_ppw_meta_queues = [SimpleNamespace(put=sent_unbatched.append)]
            p_ub._direct_ppw_meta_lock = threading.Lock()
            p_ub._request_sender = None
            p_ub.request_queue = SimpleNamespace(
                put=lambda _r: (_ for _ in ()).throw(RuntimeError("put failed"))
            )
            with pytest.raises(RuntimeError, match="put failed"):
                p_ub._send_request(req_rb)
            assert sent_unbatched[0][0] == "REG_FP" and sent_unbatched[1] == ("DEREG_FP", cid_rb)

            # Feed both orders into the live PPW: (REG_FP then DEREG_FP) and (DEREG_FP then REG_FP).
            req_early = GenerationRequest(
                prompt_token_ids=[1, 2],
                sampling_params=SamplingParams(max_tokens=4),
            )
            req_early.set_id(cid_early)
            meta_q.put(
                [
                    sent_unbatched[0],
                    sent_unbatched[1],
                    build_direct_dereg_fp_msg(cid_early),
                    build_direct_reg_fp_msg(req_early),
                    build_direct_dereg_fp_msg(c2),
                ]
            )
            # Restore ample byte cap so r_probe cannot evict c2; only DEREG_FP(c2) removes c2.
            monkeypatch.setattr(PostprocWorker, "_MAX_PENDING_DIRECT_BYTES", 64 * 1024)
            # Drain meta_q in FIFO order via a probe request that joins a direct response and yields batch.
            cid_probe = namespace_client_id(0, 603)
            req_probe = GenerationRequest(
                prompt_token_ids=[1, 2],
                sampling_params=SamplingParams(max_tokens=4),
            )
            req_probe.set_id(cid_probe)
            meta_q.put([build_direct_reg_fp_msg(req_probe)])
            r_probe = _synth_rsp(603, cid_probe, [7], True)
            direct_tx.send(
                pack_direct_frame(
                    FRAME_DIRECT_RESPONSES,
                    [encode_response_item(603, r_probe)],
                    hmac_k,
                )
            )
            probe_batch = await asyncio.wait_for(gen.__anext__(), timeout=5.0)
            assert any(getattr(x, "client_id", None) == cid_probe for x in probe_batch)
            assert not any(isinstance(x, ErrorResponse) and x.client_id == c2 for x in probe_batch)
            assert cid_rb not in ppw._pre_reg_fp and cid_early not in ppw._pre_reg_fp
            assert c2 not in ppw._pending_direct and ppw._pending_direct_bytes == 0
        finally:
            await gen.aclose()
            for p in [ppw._pull_pipe, *ppw._push_pipes]:
                if p.socket is not None:
                    p.socket.setsockopt(zmq.LINGER, 0)
                p.close()
            ppw._close_direct_pipes()
            direct_tx.close(linger=0)
            meta_q.close()
            feed_s.close(linger=0)
            push_s.close(linger=0)
            z.term()

    asyncio.run(_run_byte_cap_and_dereg())
    monkeypatch.undo()

    # #14: GenerationExecutorProxy rejects offload when TLLM_ENGINE_PROTO_MODE != off.
    stub_llm_args = SimpleNamespace(
        num_serve_frontends=2,
        garbage_collection_gen0_threshold=None,
        enable_resource_governor=False,
        env_overrides=None,
    )
    for mode in ("auto", "strict"):
        monkeypatch.setenv("TLLM_ENGINE_PROTO_MODE", mode)
        with pytest.raises(ValueError, match="TLLM_ENGINE_PROTO_MODE"):
            GenerationExecutorProxy(
                worker_kwargs={"llm_args": stub_llm_args},
                model_world_size=1,
                postproc_worker_config=PostprocWorkerConfig(num_postprocess_workers=2),
                offload_frontend_config={
                    "dir": str(tmp_path),
                    "auth_key": "k-proto",
                    "bind_host": "127.0.0.1",
                },
            )
    monkeypatch.delenv("TLLM_ENGINE_PROTO_MODE", raising=False)

    # #15: failed offload endpoints_path read routes through _fail_initialization.
    fail_calls: list[Exception] = []

    def _fake_fail_init(self_p, exc, orig=None):
        fail_calls.append(exc)
        for q_attr in (
            "result_queue",
            "_error_queue",
            "mp_stats_queue",
            "kv_events_queue",
            "_control_queue",
            "request_queue",
        ):
            q = getattr(self_p, q_attr, None)
            if q is not None and hasattr(q, "close"):
                try:
                    q.close()
                except Exception:
                    pass
        self_p._cleanup_multi_frontend_ipc_dir()
        raise exc

    monkeypatch.setattr(GenerationExecutorProxy, "_start_executor_workers", lambda self_p, kw: None)
    monkeypatch.setattr(GenerationExecutorProxy, "_fail_initialization", _fake_fail_init)
    with pytest.raises(RuntimeError, match="Failed to read offload endpoints"):
        GenerationExecutorProxy(
            worker_kwargs={"llm_args": stub_llm_args},
            model_world_size=1,
            mpi_session=SimpleNamespace(n_workers=1),
            postproc_worker_config=PostprocWorkerConfig(num_postprocess_workers=1),
            offload_frontend_config={
                "dir": str(tmp_path),
                "auth_key": "k-ep",
                "bind_host": "127.0.0.1",
            },
        )
    assert len(fail_calls) == 1
    monkeypatch.undo()


@pytest.mark.cpu_only
def test_cross_node_fallback_timeout_and_standalone_serve(tmp_path, monkeypatch):
    """Regressions for /raid path fallback, attach_timeout_s, and standalone trtllm-serve offload."""
    import yaml
    from click.testing import CliRunner

    from tensorrt_llm.commands import serve as serve_mod
    from tensorrt_llm.llmapi.disagg_utils import extract_disagg_cfg, parse_disagg_config_file
    from tensorrt_llm.serve import _offload_frontend as ofe_mod

    # 1a. _resolve_coordinator_path preserves HF repo IDs & reachable paths, falls back on missing abs paths.
    coord_model = tmp_path / "scratch_model"
    coord_tok = tmp_path / "scratch_tok"
    coord_model.mkdir()
    coord_tok.mkdir()
    missing_raid_model = str(tmp_path / "nonexistent_raid" / "model")
    missing_raid_tok = str(tmp_path / "nonexistent_raid" / "tok")
    assert ofe_mod._resolve_coordinator_path("meta-llama/Llama-3", str(coord_model)) == (
        "meta-llama/Llama-3"
    )
    assert ofe_mod._resolve_coordinator_path(str(coord_model), missing_raid_model) == str(
        coord_model
    )
    assert ofe_mod._resolve_coordinator_path(
        missing_raid_model, missing_raid_tok, str(coord_model)
    ) == str(coord_model)
    assert ofe_mod._resolve_coordinator_path(missing_raid_model, "org/hf-model") == "org/hf-model"

    # 1b & 2. start_offload_gen_managers propagates server_start_timeout (floor 600s) and
    # extracts fallbacks ONLY from generation_servers (never leaking context_servers).
    disagg_yaml = tmp_path / "disagg_fallback.yaml"
    disagg_yaml.write_text(
        yaml.safe_dump(
            {
                "hostname": "127.0.0.1",
                "port": 8000,
                "backend": "pytorch",
                "internal_request_auth_key": "k-r6",
                "offload_generation_frontend": True,
                "context_servers": {
                    "num_instances": 1,
                    "urls": ["10.0.0.1:8001"],
                    "model": str(coord_model),
                    "tokenizer": str(coord_tok),
                },
                "generation_servers": {
                    "num_instances": 1,
                    "urls": ["10.0.0.2:8002"],
                    "num_serve_frontends": 3,
                    "num_postprocess_workers": 2,
                },
            }
        ),
        encoding="utf-8",
    )
    dcfg = parse_disagg_config_file(str(disagg_yaml))
    monkeypatch.setattr(ofe_mod.OffloadGenFrontendManager, "start", lambda self: None)
    mgrs_1800 = ofe_mod.start_offload_gen_managers(
        dcfg, str(disagg_yaml), None, server_start_timeout=1800
    )
    try:
        assert len(mgrs_1800) == 1
        assert mgrs_1800[0]._attach_timeout_s == 1800.0
        # CTX model/tokenizer must NEVER be used as GEN fallback.
        assert mgrs_1800[0]._fallback_model is None
        assert mgrs_1800[0]._fallback_tokenizer_dir is None
    finally:
        for m in mgrs_1800:
            m.stop()

    # When generation_servers explicitly provides coordinator equivalents, they are extracted.
    disagg_gen_fb = tmp_path / "disagg_gen_fallback.yaml"
    disagg_gen_fb.write_text(
        yaml.safe_dump(
            {
                "hostname": "127.0.0.1",
                "port": 8000,
                "backend": "pytorch",
                "internal_request_auth_key": "k-r6",
                "offload_generation_frontend": True,
                "context_servers": {"num_instances": 1, "urls": ["10.0.0.1:8001"]},
                "generation_servers": {
                    "num_instances": 1,
                    "urls": ["10.0.0.2:8002"],
                    "model": str(coord_model),
                    "tokenizer": str(coord_tok),
                    "num_serve_frontends": 3,
                    "num_postprocess_workers": 2,
                },
            }
        ),
        encoding="utf-8",
    )
    dcfg_gen_fb = parse_disagg_config_file(str(disagg_gen_fb))
    mgrs_gen_fb = ofe_mod.start_offload_gen_managers(
        dcfg_gen_fb, str(disagg_gen_fb), None, server_start_timeout=1800
    )
    try:
        assert mgrs_gen_fb[0]._fallback_model == str(coord_model)
        assert mgrs_gen_fb[0]._fallback_tokenizer_dir == str(coord_tok)
    finally:
        for m in mgrs_gen_fb:
            m.stop()

    mgrs_short = ofe_mod.start_offload_gen_managers(
        dcfg, str(disagg_yaml), None, server_start_timeout=120
    )
    try:
        assert mgrs_short[0]._attach_timeout_s == 600.0
    finally:
        for m in mgrs_short:
            m.stop()

    mgrs_default = ofe_mod.start_offload_gen_managers(dcfg, str(disagg_yaml), None)
    try:
        assert mgrs_default[0]._attach_timeout_s == 600.0
    finally:
        for m in mgrs_default:
            m.stop()
    monkeypatch.undo()

    # 1c & 4a. Manager._run + run_offload_attached_frontend resolve unreachable /raid paths and standalone config.
    gen_mount = tmp_path / "gen_mount"
    coord_mount = tmp_path / "coord_mount"
    gen_mount.mkdir()
    coord_mount.mkdir()
    gen_sa_yaml_on_coord = coord_mount / "gen_standalone.yaml"
    gen_sa_yaml_on_coord.write_text(
        yaml.safe_dump(
            {
                "offload_generation_frontend_disagg_config": str(gen_mount / "disagg_sa.yaml"),
                "allow_request_chat_template": True,
                "num_serve_frontends": 3,
                "num_postprocess_workers": 2,
                "max_batch_size": 32,
                "tensor_parallel_size": 2,
                "model": missing_raid_model,
                "postprocess_tokenizer_dir": missing_raid_tok,
            }
        ),
        encoding="utf-8",
    )
    coord_disagg_sa = coord_mount / "disagg_sa.yaml"
    coord_disagg_sa.write_text(
        yaml.safe_dump(
            {
                "hostname": "127.0.0.1",
                "port": 8000,
                "backend": "pytorch",
                "internal_request_auth_key": "k-sa-e2e",
                "offload_generation_frontend": True,
                "context_servers": {"num_instances": 1, "urls": ["10.0.0.1:8001"]},
                "generation_servers": {
                    "num_instances": 1,
                    "urls": ["10.0.0.2:8002"],
                    "model": str(coord_model),
                    "tokenizer": str(coord_tok),
                    "num_serve_frontends": 3,
                    "num_postprocess_workers": 2,
                },
            }
        ),
        encoding="utf-8",
    )
    # Cross-mount standalone config path resolution.
    remapped = ofe_mod._resolve_standalone_config_path(
        {
            "disagg_config_file": str(gen_mount / "disagg_sa.yaml"),
            "standalone_config_file": str(gen_mount / "gen_standalone.yaml"),
        },
        str(coord_disagg_sa),
    )
    assert remapped == str(gen_sa_yaml_on_coord)

    # Symlink rejection for _open_verified_regular_file.
    sym_cfg = tmp_path / "sym_gen.yaml"
    sym_cfg.symlink_to(gen_sa_yaml_on_coord)
    with pytest.raises(ValueError, match="not a symlink"):
        ofe_mod._open_verified_regular_file(str(sym_cfg))

    attach_dir = tmp_path / "sa_attach_dir"
    attach_dir.mkdir(mode=0o700)
    attach_path = attach_dir / ".offnode_gen_attach.json"
    write_signed_manifest(
        str(attach_path),
        {
            "attach_info": {
                "request_addr": "tcp://127.0.0.1:59100",
                "launcher_result_addr": "tcp://127.0.0.1:59101",
                "rpc_addr": "tcp://127.0.0.1:59102",
                "ppw_feedin_addrs": ["tcp://127.0.0.1:59103"],
                "direct_postproc_active": False,
                "model_world_size": 2,
                "gen_ip": "127.0.0.1",
            },
            "num_frontends": 3,
            "gpus_per_node": 2,
            "model": missing_raid_model,
            "tokenizer_dir": missing_raid_tok,
            "trust_remote_code": False,
            "input_processor_runs_without_gpu": True,
            "post_processor_hook": None,
            "disagg_launch": {
                "disagg_config_file": str(gen_mount / "disagg_sa.yaml"),
                "instance_idx": 1,
                "standalone_config_file": str(gen_mount / "gen_standalone.yaml"),
                "standalone_serve_options": {
                    "max_batch_size": 64,
                    "tensor_parallel_size": 2,
                    "tool_parser": "qwen3",
                    "served_model_name": "my-gen-model",
                    "num_input_processor_workers": 4,
                    "num_media_load_workers": 3,
                    "enable_prompt_embeds": True,
                    "server_role": "GENERATION",
                },
            },
            "deployment_id": None,
            "launcher_url": None,
        },
        auth_key=b"k-sa-e2e",
        session_nonce="nonce-sa",
        purpose="manifest:attach",
    )
    captured_ppw_specs: list[dict] = []
    captured_fe_specs: list[dict] = []
    mgr_sa = ofe_mod.OffloadGenFrontendManager(
        str(attach_path),
        local_port=18911,
        auth_key="k-sa-e2e",
        bind_host="127.0.0.1",
        coordinator_config_file=str(coord_disagg_sa),
        fallback_model=str(coord_model),
        fallback_tokenizer_dir=str(coord_tok),
    )

    def _fake_spawn_sa(cmd, envs, ready_key, bucket):
        if ready_key == "TLLM_PPW_READY_FD":
            for env in envs:
                captured_ppw_specs.append(json.loads(env["TLLM_OFFNODE_PPW_SPEC"]))
        elif ready_key == "TLLM_FRONTEND_READY_FD":
            for env in envs:
                captured_fe_specs.append(json.loads(env["TLLM_OFFLOAD_FE_SPEC"]))
            mgr_sa._stop_event.set()
        return [SimpleNamespace(poll=lambda: None)]

    monkeypatch.setattr(ofe_mod, "probe_tcp_endpoint", lambda *a, **k: True)
    monkeypatch.setattr(ofe_mod, "_probe_offload_rpc_session", lambda *a, **k: 1)
    monkeypatch.setattr(mgr_sa, "_spawn_group", _fake_spawn_sa)
    mgr_sa._run()
    mgr_sa.stop()
    assert len(captured_ppw_specs) == 1
    assert captured_ppw_specs[0]["tokenizer_dir"] == str(coord_tok)
    assert len(captured_fe_specs) == 2
    fe_spec = captured_fe_specs[0]
    assert fe_spec["model"] == str(coord_model)
    assert fe_spec["tokenizer"] == str(coord_tok)
    assert fe_spec["standalone_config_file"] == str(gen_sa_yaml_on_coord)
    assert fe_spec["standalone_serve_options"]["max_batch_size"] == 64

    # Drive real run_offload_attached_frontend() with that exact standalone fe_spec.
    launched_calls: list[dict] = []
    monkeypatch.setattr(serve_mod, "launch_server", lambda **kwargs: launched_calls.append(kwargs))
    monkeypatch.setenv("TLLM_OFFLOAD_FE_SPEC", json.dumps(fe_spec))
    ofe_mod.run_offload_attached_frontend()
    assert len(launched_calls) == 1
    lc = launched_calls[0]
    assert lc["host"] == "127.0.0.1" and lc["port"] == 18911
    assert lc["llm_args"]["model"] == str(coord_model)
    # Standalone YAML did not specify input tokenizer; postprocess_tokenizer_dir must not pollute it.
    assert lc["llm_args"].get("tokenizer") is None
    assert lc["llm_args"]["postprocess_tokenizer_dir"] == str(coord_tok)
    assert lc["llm_args"]["max_batch_size"] == 64
    assert lc["tool_parser"] == "qwen3"
    assert lc["served_model_name"] == "my-gen-model"
    assert lc["allow_request_chat_template"] is True
    assert lc["num_input_processor_workers"] == 4
    assert lc["num_media_load_workers"] == 3
    assert lc["enable_prompt_embeds"] is True
    assert lc["server_role"].name == "GENERATION"
    assert lc["internal_disagg_auth_key"] == "k-sa-e2e"
    monkeypatch.undo()

    # 4b. resolve_standalone_offload_gen_index matching & error cases.
    multi_dcfg = extract_disagg_cfg(
        hostname="127.0.0.1",
        port=8000,
        internal_request_auth_key="k-multi",
        offload_generation_frontend=False,
        context_servers={"num_instances": 1, "urls": ["10.0.0.1:8001"]},
        generation_servers={
            "num_instances": 2,
            "urls": ["10.0.0.10:8002", "10.0.0.11:8003"],
            "num_serve_frontends": 2,
            "num_postprocess_workers": 1,
        },
    )
    assert ofe_mod.resolve_standalone_offload_gen_index(multi_dcfg, "10.0.0.10", 8002) == (0, 1)
    assert ofe_mod.resolve_standalone_offload_gen_index(multi_dcfg, "10.0.0.11", 8003) == (1, 2)
    assert ofe_mod.resolve_standalone_offload_gen_index(multi_dcfg, "0.0.0.0", 8003) == (1, 2)
    assert ofe_mod.resolve_standalone_offload_gen_index(
        multi_dcfg, "10.0.0.99", 9999, explicit_gen_idx=1
    ) == (1, 2)
    with pytest.raises(ValueError, match="offload_generation_frontend_instance_idx"):
        ofe_mod.resolve_standalone_offload_gen_index(multi_dcfg, "10.0.0.99", 9999)
    with pytest.raises(ValueError, match="offload_generation_frontend_instance_idx"):
        ofe_mod.resolve_standalone_offload_gen_index(
            multi_dcfg, "10.0.0.10", 8002, explicit_gen_idx=5
        )

    # 4c. Standalone CLI `trtllm-serve MODEL --config gen.yaml` wires offload_frontend_dir & validates errors.
    gen_local_model = tmp_path / "gen_local_raid_model"
    gen_local_model.mkdir()
    (gen_local_model / "config.json").write_text('{"model_type": "llama"}', encoding="utf-8")
    cli_disagg = tmp_path / "cli_disagg.yaml"
    cli_disagg.write_text(
        yaml.safe_dump(
            {
                "hostname": "127.0.0.1",
                "port": 8000,
                "backend": "pytorch",
                "internal_request_auth_key": "k-cli-sa",
                "offload_generation_frontend": True,
                "offload_generation_frontend_bind_interface": "lo",
                "context_servers": {"num_instances": 1, "urls": ["10.0.0.1:8001"]},
                "generation_servers": {
                    "num_instances": 1,
                    "urls": ["127.0.0.1:8002"],
                    "num_serve_frontends": 3,
                    "num_postprocess_workers": 2,
                },
            }
        ),
        encoding="utf-8",
    )
    cli_gen = tmp_path / "cli_gen.yaml"
    cli_gen.write_text(
        yaml.safe_dump(
            {
                "offload_generation_frontend_disagg_config": str(cli_disagg),
                "num_serve_frontends": 3,
                "num_postprocess_workers": 2,
                "max_batch_size": 48,
            }
        ),
        encoding="utf-8",
    )
    cli_captured: list[dict] = []
    monkeypatch.setattr(serve_mod, "device_count", lambda: 4)
    monkeypatch.setattr(serve_mod, "launch_server", lambda **kw: cli_captured.append(kw))
    runner = CliRunner()
    res = runner.invoke(
        serve_mod.serve,
        [
            str(gen_local_model),
            "--host",
            "127.0.0.1",
            "--port",
            "8002",
            "--tool_parser",
            "qwen3",
            "--config",
            str(cli_gen),
        ],
    )
    assert res.exit_code == 0, res.output
    assert len(cli_captured) == 1
    cc = cli_captured[0]
    assert cc["offload_frontend_dir"] == ofe_mod.offload_gen_instance_dir(str(cli_disagg), 0)
    assert cc["offload_bind_interface"] == "lo"
    assert cc["internal_disagg_auth_key"] == "k-cli-sa"
    odl = cc["offload_disagg_launch"]
    assert odl["disagg_config_file"] == os.path.abspath(str(cli_disagg))
    assert odl["standalone_config_file"] == os.path.abspath(str(cli_gen))
    assert odl["instance_idx"] == 1
    assert odl["standalone_effective_llm_args"]["max_batch_size"] == 48
    assert odl["standalone_serve_options"]["tool_parser"] == "qwen3"

    # Negative CLI validations: mismatched auth key, num_serve_frontends <= 1, grpc, symlink disagg config.
    bad_auth_gen = tmp_path / "bad_auth_gen.yaml"
    bad_auth_gen.write_text(
        yaml.safe_dump(
            {
                "offload_generation_frontend_disagg_config": str(cli_disagg),
                "internal_request_auth_key": "wrong-key",
                "num_serve_frontends": 3,
                "num_postprocess_workers": 2,
            }
        ),
        encoding="utf-8",
    )
    res_bad_auth = runner.invoke(
        serve_mod.serve, [str(gen_local_model), "--config", str(bad_auth_gen)]
    )
    assert res_bad_auth.exit_code != 0 and "does not match" in res_bad_auth.output

    bad_nfe_gen = tmp_path / "bad_nfe_gen.yaml"
    bad_nfe_gen.write_text(
        yaml.safe_dump(
            {
                "offload_generation_frontend_disagg_config": str(cli_disagg),
                "num_serve_frontends": 1,
                "num_postprocess_workers": 2,
            }
        ),
        encoding="utf-8",
    )
    res_bad_nfe = runner.invoke(
        serve_mod.serve, [str(gen_local_model), "--config", str(bad_nfe_gen)]
    )
    assert res_bad_nfe.exit_code != 0 and "num_serve_frontends > 1" in res_bad_nfe.output

    res_grpc = runner.invoke(
        serve_mod.serve, [str(gen_local_model), "--grpc", "--config", str(cli_gen)]
    )
    assert res_grpc.exit_code != 0 and "--grpc" in res_grpc.output

    sym_disagg = tmp_path / "sym_disagg.yaml"
    sym_disagg.symlink_to(cli_disagg)
    bad_sym_gen = tmp_path / "bad_sym_gen.yaml"
    bad_sym_gen.write_text(
        yaml.safe_dump(
            {
                "offload_generation_frontend_disagg_config": str(sym_disagg),
                "num_serve_frontends": 3,
                "num_postprocess_workers": 2,
            }
        ),
        encoding="utf-8",
    )
    res_sym = runner.invoke(serve_mod.serve, [str(gen_local_model), "--config", str(bad_sym_gen)])
    assert res_sym.exit_code != 0 and "not a symlink" in res_sym.output
    monkeypatch.undo()


@pytest.mark.cpu_only
def test_offload_session_epoch_rpc_ownership_and_ipc_bounds(tmp_path, monkeypatch):
    """Verify RPC session/epoch probing, deployment-scoped dirs, owner locks, and UDS path bounds."""
    from tensorrt_llm.executor.rpc.rpc_server import RPCServer
    from tensorrt_llm.executor.worker import GenerationExecutorWorker
    from tensorrt_llm.llmapi.engine_client.proxy import GenerationExecutorFrontendProxy
    from tensorrt_llm.serve import _offload_frontend as ofe_mod

    # A20 + A100: authenticated TCP RPCServer (force_router=True) verifies live session identity
    # and mints monotonically increasing attach epochs that keep frontend client IDs disjoint.
    auth_key = b"k-rpc-epoch"
    nonce = "nonce-live-session"
    keys = derive_offload_keys(auth_key, nonce, 1)

    class _ProbeWorkerStub:
        def __init__(self) -> None:
            self._offload_attach_epoch_lock = threading.Lock()
            self._offload_attach_epoch = 0
            self._offload_session_identity = {
                "session_nonce": nonce,
                "req_addr": "tcp://127.0.0.1:45555",
                "deployment_id": "dep-alpha",
            }

        claim_offload_attach_epoch = GenerationExecutorWorker.claim_offload_attach_epoch

    worker_stub = _ProbeWorkerStub()
    rpc_srv = RPCServer(worker_stub, hmac_key=keys.rpc)
    rpc_srv.bind("tcp://127.0.0.1:*", force_router=True)
    rpc_srv.start()
    try:
        ep1 = ofe_mod._probe_offload_rpc_session(
            rpc_srv.address, keys.rpc, nonce, "tcp://127.0.0.1:45555", "dep-alpha"
        )
        ep2 = ofe_mod._probe_offload_rpc_session(
            rpc_srv.address, keys.rpc, nonce, "tcp://127.0.0.1:45555", "dep-alpha"
        )
        assert (ep1, ep2) == (1, 2)
        with pytest.raises(ValueError, match="rejected offload session nonce"):
            ofe_mod._probe_offload_rpc_session(
                rpc_srv.address, keys.rpc, "wrong-nonce", "tcp://127.0.0.1:45555", "dep-alpha"
            )
        with pytest.raises(ValueError, match="identity mismatch"):
            ofe_mod._probe_offload_rpc_session(
                rpc_srv.address, keys.rpc, nonce, "tcp://127.0.0.1:49999", "dep-alpha"
            )
        with pytest.raises(ValueError, match="deployment_id mismatch"):
            ofe_mod._probe_offload_rpc_session(
                rpc_srv.address, keys.rpc, nonce, "tcp://127.0.0.1:45555", "dep-beta"
            )
    finally:
        rpc_srv.shutdown()

    # Client IDs stay disjoint across coordinator restart attach epochs for the same frontend_id.
    fe_a = object.__new__(GenerationExecutorFrontendProxy)
    fe_a._frontend_id = 1
    fe_a._num_frontends = 2
    fe_a._attach_epoch = 1
    fe_a._last_client_id = 0
    fe_b = object.__new__(GenerationExecutorFrontendProxy)
    fe_b._frontend_id = 1
    fe_b._num_frontends = 2
    fe_b._attach_epoch = 2
    fe_b._last_client_id = 0
    cid_a = fe_a._get_next_client_id()
    cid_b = fe_b._get_next_client_id()
    assert cid_a != cid_b
    from tensorrt_llm.executor.utils import get_frontend_id

    assert get_frontend_id(cid_a) == 1 and get_frontend_id(cid_b) == 1

    # A60: neighboring disagg YAMLs in one directory get distinct rendezvous dirs; explicit
    # deployment_id produces identical dir tag across cross-mount path aliases.
    dir_a = ofe_mod.offload_gen_instance_dir(str(tmp_path / "a.yaml"), 0)
    dir_b = ofe_mod.offload_gen_instance_dir(str(tmp_path / "b.yaml"), 0)
    assert dir_a != dir_b
    dir_dep1 = ofe_mod.offload_gen_instance_dir(
        str(tmp_path / "x.yaml"), 0, deployment_id="shared-dep"
    )
    dir_dep2 = ofe_mod.offload_gen_instance_dir(
        str(tmp_path / "y.yaml"), 0, deployment_id="shared-dep"
    )
    assert dir_dep1 == dir_dep2

    # A41: exclusive owner lock rejects a concurrent second coordinator synchronously.
    lock_dir = str(tmp_path / "owned_slot")
    fd1 = ofe_mod._acquire_owner_lock(lock_dir)
    try:
        with pytest.raises(RuntimeError, match="already owns"):
            ofe_mod._acquire_owner_lock(lock_dir)
    finally:
        ofe_mod._release_owner_lock(fd1)
    fd2 = ofe_mod._acquire_owner_lock(lock_dir)
    ofe_mod._release_owner_lock(fd2)

    # A169: _create_offload_ipc_dir falls back to /tmp when TMPDIR exceeds Linux 107B sun_path limit.
    deep_tmp = tmp_path / ("d" * 40) / ("e" * 40) / ("f" * 20)
    deep_tmp.mkdir(parents=True)
    monkeypatch.setenv("TMPDIR", str(deep_tmp))
    ipc_dir = ofe_mod._create_offload_ipc_dir(num_frontends=16, num_feedins=8)
    try:
        assert ipc_dir.startswith("/tmp/")
        assert len(os.path.join(ipc_dir, "ppw_meta_7.sock").encode("utf-8")) <= 107
        assert len(os.path.join(ipc_dir, "result_15.sock").encode("utf-8")) <= 107
    finally:
        import shutil

        shutil.rmtree(ipc_dir, ignore_errors=True)

    # A179: TLLM_ENGINE_ENDPOINT is scrubbed from child frontend env.
    assert "TLLM_ENGINE_ENDPOINT" in ofe_mod._SCRUB_ENV
    assert ofe_mod._is_loopback_host_name("localhost.") is True
    assert ofe_mod._is_loopback_host_name("127.0.0.1") is True
    assert ofe_mod._is_loopback_host_name("10.0.0.5") is False


@pytest.mark.cpu_only
def test_offload_manifest_guards_readiness_gate_and_clock_metrics(tmp_path, monkeypatch):
    """Verify manifest guards (A65/A84/A166), readiness gate (A150/A185), and clock/metrics (A53/A125)."""
    from fastapi import FastAPI
    from starlette.testclient import TestClient

    from tensorrt_llm.serve import _offload_frontend as ofe_mod
    from tensorrt_llm.serve.openai_server import OpenAIServer
    from tensorrt_llm.serve.perf_metrics import (
        AdjustedSteadyClock,
        build_metrics_headers,
        build_request_metrics_record,
    )

    # A84: tokenizer resolution preserves skip_tokenizer_init=True -> None and never emits objects.
    assert (
        ofe_mod._resolve_manifest_tokenizer_dir(
            SimpleNamespace(skip_tokenizer_init=True, tokenizer="/tok", model="/m")
        )
        is None
    )
    assert (
        ofe_mod._resolve_manifest_tokenizer_dir(
            SimpleNamespace(
                skip_tokenizer_init=False,
                postprocess_tokenizer_dir=None,
                _configured_tokenizer="/cfg/tok",
                tokenizer=SimpleNamespace(name_or_path="/wrapped/tok"),
                model="/m",
            )
        )
        == "/cfg/tok"
    )
    assert (
        ofe_mod._resolve_manifest_tokenizer_dir(
            SimpleNamespace(
                skip_tokenizer_init=False,
                postprocess_tokenizer_dir=None,
                _configured_tokenizer=None,
                tokenizer=SimpleNamespace(name_or_path="/wrapped/tok"),
                model="/m",
            )
        )
        == "/wrapped/tok"
    )

    # A65 & A166: manager rejects manifests missing trust_remote_code or GPU-requiring input processor
    # before spawning any child group.
    for bad_fields, match in (
        ({"input_processor_runs_without_gpu": True}, "trust_remote_code"),
        (
            {"trust_remote_code": False, "input_processor_runs_without_gpu": False},
            "runs_without_gpu",
        ),
    ):
        gdir = tmp_path / f"guard_{match}"
        gdir.mkdir(mode=0o700)
        gfile = gdir / ".offnode_gen_attach.json"
        payload = {
            "attach_info": {
                "request_addr": "tcp://127.0.0.1:49999",
                "rpc_addr": "tcp://127.0.0.1:49998",
                "launcher_result_addr": "tcp://127.0.0.1:49997",
                "ppw_feedin_addrs": ["tcp://127.0.0.1:49996"],
                "model_world_size": 1,
                "gen_ip": "127.0.0.1",
            },
            "num_frontends": 2,
            "gpus_per_node": 1,
            "model": "/m",
            "disagg_launch": {"disagg_config_file": "/d.yaml", "instance_idx": 1},
            **bad_fields,
        }
        write_signed_manifest(
            str(gfile), payload, auth_key=b"k-g", session_nonce="n-g", purpose="manifest:attach"
        )
        spawned = []
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as free_s:
            free_s.bind(("127.0.0.1", 0))
            free_port = free_s.getsockname()[1]
        mgr = ofe_mod.OffloadGenFrontendManager(str(gfile), local_port=free_port, auth_key="k-g")
        monkeypatch.setattr(ofe_mod, "probe_tcp_endpoint", lambda *a, **k: True)
        monkeypatch.setattr(ofe_mod, "_probe_offload_rpc_session", lambda *a, **k: 1)
        monkeypatch.setattr(mgr, "_spawn_group", lambda *a, **k: spawned.append(a))
        mgr._run()
        assert spawned == []
        assert isinstance(mgr.startup_error, ValueError) and match in str(mgr.startup_error)

    # A150: readiness gate blocks generation endpoints with 503 until signed .offnode_ppw_ready.json
    # arrives for the live session while keeping /health and /steady_clock_offset 200.
    gate_dir = tmp_path / "gate_dir"
    gate_dir.mkdir(mode=0o700)
    app = FastAPI()

    @app.get("/health")
    async def _health():
        return {"ok": True}

    @app.get("/steady_clock_offset")
    async def _clk():
        return {"receive_ts": 1.0, "transmit_ts": 1.0}

    @app.get("/health_generate")
    async def _hgen():
        return {"ok": True}

    @app.post("/v1/completions")
    async def _comp():
        return {"id": "ok"}

    fake_ex = SimpleNamespace(
        _offload_cfg=SimpleNamespace(session_nonce="n-gate"),
        _offload_attach={"ppw_feedin_addrs": ["tcp://127.0.0.1:1", "tcp://127.0.0.1:2"]},
    )
    ofe_mod.install_offload_readiness_gate(app, str(gate_dir), fake_ex, "k-gate", "dep-gate")
    client = TestClient(app)
    assert client.get("/health").status_code == 200
    assert client.get("/steady_clock_offset").status_code == 200
    assert client.get("/health_generate").status_code == 503
    assert client.post("/v1/completions").status_code == 503
    write_signed_manifest(
        str(gate_dir / ofe_mod.OFFLOAD_PPW_READY_FILENAME),
        {"num_ppw": 2, "deployment_id": "dep-gate"},
        auth_key="k-gate",
        session_nonce="n-gate",
        purpose="manifest:ppw_ready",
    )
    assert client.get("/health_generate").status_code == 200
    assert client.post("/v1/completions").status_code == 200

    # A125 + A53 + R8: strict <=10ms RTT clock gating (no coarse publication above 10ms)
    # and uncalibrated remote GEN timestamp omission with preserved local HTTP & same-host durations.
    from datetime import timedelta

    from tensorrt_llm.serve.multi_frontend import SharedClockOffset

    clk_dir = tmp_path / "clk_a125"
    clk_dir.mkdir()
    sclk = SharedClockOffset(str(clk_dir))
    probes = [
        (0.030, 0.005),  # 30ms RTT -> rejected (> 10ms)
        (0.030, 0.080),  # 30ms RTT even with large offset -> still rejected (no coarse pub)
        (0.004, 0.081),  # 4ms RTT <= 10ms -> fine accept
    ]
    probe_idx = [0]
    clock_vals = iter([100.0, 100.030, 200.0, 200.030, 300.0, 300.004])
    monkeypatch.setattr(
        "tensorrt_llm._utils.get_steady_clock_now_in_seconds", lambda: next(clock_vals)
    )

    def _fake_urlopen(_url, timeout=2.0):
        idx = probe_idx[0]
        probe_idx[0] = idx + 1
        delay, offset = probes[idx]
        t0 = (idx + 1) * 100.0
        t12 = t0 + delay / 2.0 + offset
        body = json.dumps({"receive_ts": t12, "transmit_ts": t12}).encode()

        class _Resp:
            status = 200

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self):
                return body

        return _Resp()

    monkeypatch.setattr(ofe_mod.urllib.request, "urlopen", _fake_urlopen)
    q1, d1 = ofe_mod._sync_remote_gen_clock("http://gen:8003", sclk, max_probes=1, warmup=False)
    assert q1 == "none" and d1 is None and sclk.poll() is None
    q2, d2 = ofe_mod._sync_remote_gen_clock("http://gen:8003", sclk, max_probes=1, warmup=False)
    assert q2 == "none" and d2 is None and sclk.poll() is None
    q3, d3 = ofe_mod._sync_remote_gen_clock(
        "http://gen:8003", sclk, best_delay=d2, max_probes=1, warmup=False
    )
    assert q3 == "fine" and d3 is not None and abs(sclk.poll() + 0.081) < 1e-6

    # Verify OpenAIServer._apply_shared_clock_offset shifts only _remote_gen_clock on offload.
    offload_srv = SimpleNamespace(
        _is_offload_attached_frontend=True,
        _adjusted_steady_clock=AdjustedSteadyClock(),
        _remote_gen_clock=AdjustedSteadyClock(),
        _remote_gen_clock_calibrated=False,
    )
    OpenAIServer._apply_shared_clock_offset(offload_srv, -2.5)  # type: ignore[arg-type]
    assert offload_srv._adjusted_steady_clock._reference_offset == 0.0
    assert offload_srv._remote_gen_clock._reference_offset == -2.5
    assert offload_srv._remote_gen_clock_calibrated is True

    # Uncalibrated remote GEN omits raw GEN timestamps while keeping local HTTP & GEN durations.
    timing = SimpleNamespace(
        arrival_time=timedelta(seconds=500.0),
        first_scheduled_time=timedelta(seconds=500.010),
        first_token_time=timedelta(seconds=500.050),
        last_token_time=timedelta(seconds=500.200),
        kv_cache_transfer_start=timedelta(seconds=500.002),
        kv_cache_transfer_end=timedelta(seconds=500.007),
        kv_cache_size=1024,
    )
    kv_m = SimpleNamespace(
        num_total_allocated_blocks=4,
        num_new_allocated_blocks=1,
        num_reused_blocks=3,
        num_missed_blocks=1,
        kv_cache_hit_rate=0.75,
    )
    spec_m = SimpleNamespace(
        acceptance_rate=0.0,
        total_accepted_draft_tokens=0,
        total_draft_tokens=0,
    )
    perf_m = SimpleNamespace(
        first_iter=1,
        last_iter=5,
        timing_metrics=timing,
        kv_cache_metrics=kv_m,
        speculative_decoding=spec_m,
    )
    res_obj = SimpleNamespace(outputs=[SimpleNamespace(request_perf_metrics=perf_m)])
    raw_req = SimpleNamespace(
        state=SimpleNamespace(
            server_arrival_time=10.0,
            server_first_token_time=10.06,
            input_processing_metrics={},
        )
    )
    rec_uncal = build_request_metrics_record(
        res_obj, raw_req, phase="gen", omit_uncalibrated_engine_times=True
    )
    assert rec_uncal is not None
    gen_tm = rec_uncal["phases"]["gen"]["timing_metrics"]
    assert gen_tm["arrival_time"] is None
    assert gen_tm["server_arrival_time"] == 10.0
    hdrs = build_metrics_headers([rec_uncal])
    assert "gen_ttft;dur=50.000000" in hdrs["Server-Timing"]
    assert "gen_kv_transfer;dur=5.000000" in hdrs["Server-Timing"]


@pytest.mark.cpu_only
def test_offload_multimodal_rejection_cancel_settlement_and_group_filtering(tmp_path, monkeypatch):
    """Verify A40 multimodal rejection, A175 cancel settlement, A50 group filter, and A80 close."""
    from fastapi import HTTPException

    from tensorrt_llm.llmapi.engine_client.proxy import _DirectMetaGrantCoordinator
    from tensorrt_llm.serve.openai_disagg_service import (
        OpenAIDisaggregatedService,
        _request_has_raw_media,
    )

    # A40: raw media detection & pre-reservation rejection on gen_first and conditional/gen-only ctx_first.
    chat_with_img = SimpleNamespace(
        messages=[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}],
        multi_modal_data=None,
        media=None,
        input=None,
    )
    chat_text_only = SimpleNamespace(
        messages=[{"role": "user", "content": "hello"}],
        multi_modal_data=None,
        media=None,
        input=None,
    )
    assert _request_has_raw_media(chat_with_img) is True
    assert _request_has_raw_media(chat_text_only) is False

    svc_stub = SimpleNamespace(
        _config=SimpleNamespace(offload_generation_frontend=True),
        conditional_disagg_config=None,
        _get_arrival_time=lambda _h: (_ for _ in ()).throw(
            AssertionError("must fail before setup")
        ),
    )
    with pytest.raises(HTTPException) as exc_gf:
        asyncio.run(
            OpenAIDisaggregatedService._send_disagg_request_gen_first(svc_stub, chat_with_img)
        )  # type: ignore[arg-type]
    assert exc_gf.value.status_code == 400

    # A175 + R8: _DirectMetaGrantCoordinator.cancel_request settles pre-GEN queued requests with
    # ErrorResponse(..., should_abort=False) so callers never hang.
    import collections

    settled: list[tuple[int, ErrorResponse]] = []
    coord = object.__new__(_DirectMetaGrantCoordinator)
    coord._num_lanes = 1
    coord._lock = threading.Lock()
    coord._closing = False
    coord._closed = False
    coord._fatal_error = None
    coord._to_send = [collections.deque([(42, b"reg", b"frame", "res-obj")])]
    coord._in_flight = [{}]
    coord._gen_pending_cids = [set()]
    coord._gen_outbox = collections.deque()
    coord._pending_cancel_cids = set()
    coord._dereg_to_send = [collections.deque()]
    coord._dereg_queued_cids = [set()]
    coord._dereg_in_flight = [{}]
    coord._cancelled_before_send = set()
    coord._wake = lambda: None
    coord._fail_result = lambda cid, _res, err: settled.append((cid, err))
    assert coord.cancel_request(42) is True
    assert len(settled) == 1 and settled[0][0] == 42
    assert isinstance(settled[0][1], ErrorResponse) and settled[0][1].should_abort is False

    # A50: PyExecutor._filter_direct_sequence_group_responses delivers group-ending response once,
    # drops late siblings for the same (parent_id, client_id), and allows client_id reuse.
    ex = _stub_ex(rank=1, ws=2)
    ex._direct_ended_groups = {}
    r_err1 = LlmResponse(
        request_id=10,
        error_msg="group failed",
        client_id=100,
        ends_sequence_group=True,
    )
    r_late = LlmResponse(
        request_id=10,
        error_msg="late sibling",
        client_id=100,
        ends_sequence_group=False,
    )
    r_other_client = LlmResponse(
        request_id=10,
        error_msg="different client",
        client_id=200,
        ends_sequence_group=True,
    )
    out = ex._filter_direct_sequence_group_responses(
        [(10, r_err1), (11, r_late), (10, r_other_client)]
    )
    assert [r.client_id for _, r in out] == [100, 200]
    ex._retire_direct_ended_group(10, 100)
    assert (10, 100) not in ex._direct_ended_groups and (10, 200) in ex._direct_ended_groups

    # A80: DirectPostprocSender.close() tries an already-present manifest once for queued work
    # and clears callbacks on return so engine references cannot leak.
    auth, nonce = b"k-a80", "n-a80"
    keys = derive_offload_keys(auth, nonce, 1)
    zctx = zmq.Context()
    pull = zctx.socket(zmq.PULL)
    pull.setsockopt(zmq.LINGER, 0)
    pull.bind("tcp://127.0.0.1:*")
    ep = pull.getsockopt_string(zmq.LAST_ENDPOINT)
    mf = tmp_path / ".offnode_ppw_direct.json"
    write_signed_manifest(
        str(mf),
        {"ppw_direct_addrs": [ep], "num_ppw": 1},
        auth_key=auth,
        session_nonce=nonce,
        purpose="manifest:direct_ppw",
    )
    ocfg = OffloadWorkerConfig(
        str(tmp_path / "ep_a80.json"),
        str(mf),
        "127.0.0.1",
        nonce,
        auth,
        keys.direct_ppw,
        keys.ppw_feedins,
    )
    sender = DirectPostprocSender(ocfg, rank=0, on_error=lambda _e: None)
    try:
        cid = namespace_client_id(1, 303)
        sender.send_responses([(303, _synth_rsp(303, cid, [9], True))])
        assert sender.close(timeout_s=3.0) is None
        assert sender._on_error is None and sender._on_retire is None
        assert pull.poll(timeout=2000)
        ftype, body = unpack_direct_frame(pull.recv(), keys.direct_ppw)
        assert ftype == FRAME_DIRECT_RESPONSES and len(body) == 1
    finally:
        pull.close()
        zctx.term()


@pytest.mark.cpu_only
def test_offload_review_round8_regressions(tmp_path, monkeypatch):
    """Cover round-8 review fixes: live readiness, bounded writer, grant/sweep, multimodal, config."""
    import collections as _collections
    import queue as _queue

    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from tensorrt_llm.llmapi.engine_client.proxy import (
        OffloadNotReadyError,
        RequestQueueFullError,
        _DirectMetaGrantCoordinator,
        _request_has_local_multimodal_handles,
        _RequestSender,
    )
    from tensorrt_llm.serve import _offload_frontend as ofe_mod
    from tensorrt_llm.serve.openai_disagg_service import _check_offload_multimodal_portable_ctx

    # 1. Live feed-in owner confirmation gates generation & batch creation, keeps reads/cancel open.
    ready_flag = [False]
    app = FastAPI()

    @app.get("/health")
    async def _h():
        return {"ok": True}

    @app.get("/steady_clock_offset")
    async def _clk():
        return {"receive_ts": 1.0, "transmit_ts": 1.0}

    @app.get("/health_generate")
    async def _hg():
        return {"ok": True}

    @app.post("/v1/messages/batches")
    async def _batch_create():
        return {"id": "b1"}

    @app.get("/v1/messages/batches/b1")
    async def _batch_get():
        return {"id": "b1"}

    @app.post("/v1/messages/batches/b1/cancel")
    async def _batch_cancel():
        return {"id": "b1", "status": "canceling"}

    live_ex = SimpleNamespace(
        _is_remote_offload_frontend=True,
        check_offload_generation_ready=lambda: ready_flag[0],
    )
    ofe_mod.install_offload_readiness_gate(app, str(tmp_path), live_ex, "k-live", "dep-live")
    client = TestClient(app)
    assert client.get("/health").status_code == 200
    assert client.get("/steady_clock_offset").status_code == 200
    assert client.get("/v1/messages/batches/b1").status_code == 200
    assert client.post("/v1/messages/batches/b1/cancel").status_code == 200
    assert client.get("/health_generate").status_code == 503
    assert client.post("/v1/messages/batches").status_code == 503
    ready_flag[0] = True
    assert client.get("/health_generate").status_code == 200
    assert client.post("/v1/messages/batches").status_code == 200
    ready_flag[0] = False  # Disconnect/reattach invalidation takes effect immediately.
    assert client.post("/v1/messages/batches").status_code == 503

    # Verify OffloadNotReadyError and RequestQueueFullError carry HTTP 503 status.
    assert OffloadNotReadyError("not ready").http_status == 503
    assert RequestQueueFullError("full").http_status == 503

    # 2. Separate input/output tokenizers and coordinator asset resolution fail-fast on GEN-only path.
    coord_m = tmp_path / "coord_model"
    coord_m.mkdir()
    assert ofe_mod._resolve_effective_gen_asset(
        "model", str(tmp_path / "missing_gen"), is_local_on_gen=True, coord_equivalent=str(coord_m)
    ) == str(coord_m)
    with pytest.raises(ValueError, match="does not exist on the coordinator"):
        ofe_mod._resolve_effective_gen_asset(
            "model", "relative/gen_local_dir", is_local_on_gen=True, coord_equivalent=None
        )
    assert (
        ofe_mod._resolve_effective_gen_asset(
            "model", "org/hf-hub-repo", is_local_on_gen=False, coord_equivalent=None
        )
        == "org/hf-hub-repo"
    )
    target_args: dict = {"tokenizer": "orig-in-tok", "postprocess_tokenizer_dir": "orig-out-tok"}
    ofe_mod._apply_resolved_gen_spec(
        target_args,
        {
            "model": str(coord_m),
            "input_tokenizer": None,
            "postprocess_tokenizer_dir": str(coord_m),
            "skip_tokenizer_init": True,
        },
    )
    assert target_args["tokenizer"] is None
    assert target_args["postprocess_tokenizer_dir"] == str(coord_m)
    assert target_args["skip_tokenizer_init"] is True

    # 3. Portable CTX multimodal handoff checks (block reuse, mRoPE, prompt_embeds).
    text_req = SimpleNamespace(
        messages=[{"role": "user", "content": "hi"}],
        multi_modal_data=None,
        media=None,
        input=None,
        prompt_embeds=None,
    )
    svc_reuse = SimpleNamespace(
        _config=SimpleNamespace(bounded_replay_on_generation=False, server_configs=[]),
        _gen_router=SimpleNamespace(_server_info={"g0": {"kv_cache_enable_block_reuse": True}}),
        _ctx_router=SimpleNamespace(_server_info={}),
    )
    assert _check_offload_multimodal_portable_ctx(svc_reuse, text_req) is not None
    svc_mrope = SimpleNamespace(
        _config=SimpleNamespace(bounded_replay_on_generation=False, server_configs=[]),
        _gen_router=SimpleNamespace(
            _server_info={"g0": {"kv_cache_enable_block_reuse": False, "use_mrope": True}}
        ),
        _ctx_router=SimpleNamespace(_server_info={}),
    )
    assert _check_offload_multimodal_portable_ctx(svc_mrope, text_req) is not None
    svc_ok = SimpleNamespace(
        _config=SimpleNamespace(bounded_replay_on_generation=False, server_configs=[]),
        _gen_router=SimpleNamespace(
            _server_info={"g0": {"kv_cache_enable_block_reuse": False, "use_mrope": False}}
        ),
        _ctx_router=SimpleNamespace(_server_info={}),
    )
    assert _check_offload_multimodal_portable_ctx(svc_ok, text_req) is None

    # Local multimodal handle detection blocks cross-node tensor handle export.
    from tensorrt_llm.disaggregated_params import DisaggregatedParams

    mm_req = GenerationRequest(
        prompt_token_ids=[1, 2],
        sampling_params=SamplingParams(max_tokens=2),
    )
    mm_req.multimodal_params = SimpleNamespace(
        multimodal_data={"image": {"__shared_tensor__": "shm://local"}},
        _is_shared_tensor_dict=lambda d: isinstance(d, dict) and "__shared_tensor__" in d,
        multimodal_runtime=None,
    )
    assert _request_has_local_multimodal_handles(mm_req) is True
    dp_handle_req = GenerationRequest(
        prompt_token_ids=[1, 2],
        sampling_params=SamplingParams(max_tokens=2),
        disaggregated_params=DisaggregatedParams(
            request_type="generation_only",
            mrope_position_ids_handle=b"local-handle",
        ),
    )
    assert _request_has_local_multimodal_handles(dp_handle_req) is True

    # 4. REG_FP preserves multimodal_positions/multimodal_lengths on DisaggregatedParams.
    from tensorrt_llm.executor.direct_postproc import decode_reg_fp_dp

    req_mm = GenerationRequest(
        prompt_token_ids=[10, 20, 30],
        sampling_params=SamplingParams(max_tokens=2),
        disaggregated_params=DisaggregatedParams(
            request_type="generation_only",
            first_gen_tokens=[42],
            ctx_request_id=7,
            multimodal_positions=[1],
            multimodal_lengths=[2],
        ),
    )
    req_mm.set_id(namespace_client_id(1, 77))
    msg_mm = build_direct_reg_fp_msg(req_mm)
    dp_dec = decode_reg_fp_dp(msg_mm[4])
    assert dp_dec.multimodal_positions == [1]
    assert dp_dec.multimodal_lengths == [2]

    # 5. Bounded non-grant writer rejects submissions at capacity with 503 while preserving cancel reserve.
    from tensorrt_llm.llmapi.engine_client.proxy import _PrebuiltOffloadFrame

    gate_evt = threading.Event()
    sent_payloads: list[bytes] = []
    sender_err_q: _queue.Queue = _queue.Queue()

    class _BlockingQueue:
        def setup_lazily(self) -> None:
            return None

        def send_raw_noblock(self, payload: bytes, timeout_ms: int = 50) -> bool:
            if not gate_evt.wait(timeout=timeout_ms / 1000.0):
                return False
            sent_payloads.append(payload)
            return True

    sender = _RequestSender(
        _BlockingQueue(),  # type: ignore[arg-type]
        sender_err_q,
        batch_requests=False,
        bounded_offload=True,
        max_pending=2,
        cancel_reserve=2,
    )
    try:
        assert sender.try_reserve_submission() is True
        assert sender.try_reserve_submission() is True
        assert sender.try_reserve_submission() is False
        assert (
            sender.send(
                _PrebuiltOffloadFrame(b"req1"), is_submission=True, reserved_submission=True
            )
            is True
        )
        assert (
            sender.send(
                _PrebuiltOffloadFrame(b"req2"), is_submission=True, reserved_submission=True
            )
            is True
        )
        # Cancel still succeeds via dedicated cancel reserve while submission slots are saturated.
        assert (
            sender.send(
                _PrebuiltOffloadFrame(b"cancel1"), is_submission=False, dedup_key=("cancel", 1)
            )
            is True
        )
        gate_evt.set()
        sender.close(timeout=2.0)
        assert sender_err_q.empty()
        assert b"req1" in sent_payloads and b"req2" in sent_payloads and b"cancel1" in sent_payloads
    finally:
        gate_evt.set()
        sender.close(timeout=2.0)

    # 6. _DirectMetaGrantCoordinator reserves withdrawal capacity & cancels unsent outbox entry cleanly.
    settled2: list[tuple[int, ErrorResponse]] = []
    coord2 = object.__new__(_DirectMetaGrantCoordinator)
    coord2._num_lanes = 1
    coord2._lock = threading.Lock()
    coord2._closing = False
    coord2._closed = False
    coord2._fatal_error = None
    coord2._to_send = [_collections.deque()]
    coord2._in_flight = [{}]
    coord2._gen_pending_cids = [{99}]
    coord2._gen_outbox = _collections.deque([("REQ", 99, 0, b"gen-frame", "res-99")])
    coord2._pending_cancel_cids = set()
    coord2._dereg_to_send = [_collections.deque()]
    coord2._dereg_queued_cids = [set()]
    coord2._dereg_in_flight = [{}]
    coord2._cancelled_before_send = set()
    coord2._wake = lambda: None
    coord2._fail_result = lambda cid, _res, err: settled2.append((cid, err))
    assert coord2.cancel_request(99) is True
    assert len(coord2._gen_outbox) == 0
    assert 99 in coord2._dereg_queued_cids[0]
    assert len(settled2) == 1 and settled2[0][0] == 99 and settled2[0][1].should_abort is False

    # 7. Non-loopback bind requirement rejects loopback when allow_loopback=False.
    with pytest.raises(ValueError):
        resolve_offload_bind_ip(bind_host="127.0.0.1", allow_loopback=False)

    # 8. Worker live feed-in confirmation state machine invalidates on disconnect and reattach.
    from tensorrt_llm.executor.worker import GenerationExecutorWorker

    w = object.__new__(GenerationExecutorWorker)
    w._offload_attach_epoch_lock = threading.Lock()
    w._offload_feedin_lock = threading.Lock()
    w._offload_session_identity = {"session_nonce": "nonce-w", "req_addr": "tcp://10.0.0.2:1"}
    w._offload_attach_epoch = 1
    w._offload_feedin_epoch = 1
    w._offload_feedin_count = 2
    w._offload_feedin_peer_fds = [{10}, {11}]
    w._offload_feedin_stale_fds = [set(), set()]
    w._offload_feedin_handshaked = [True, True]
    w._offload_feedin_confirmed = [False, False]
    assert w.get_offload_feedin_status("nonce-w")["ready"] is False
    assert w.confirm_offload_feedin_ready("nonce-w", 1, 0) is True
    assert w.get_offload_feedin_status("nonce-w")["ready"] is False
    assert w.confirm_offload_feedin_ready("nonce-w", 1, 1) is True
    assert w.get_offload_feedin_status("nonce-w")["ready"] is True
    # Reattach epoch invalidates previous confirmations immediately.
    claimed = w.claim_offload_attach_epoch("nonce-w")
    assert claimed["matched"] is True and claimed["attach_epoch"] == 2
    assert w.get_offload_feedin_status("nonce-w")["ready"] is False
