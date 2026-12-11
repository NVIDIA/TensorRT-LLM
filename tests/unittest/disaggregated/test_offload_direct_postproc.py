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
            "num_instances": 2,
            "urls": ["gen0:8003", "gen1:8004"],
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
    assert gens == [("127.0.0.1", 19677), ("127.0.0.1", 19678)]
    assert all(s.hostname == "ctx0" for s in cfg_on.server_configs if s.type == "ctx")

    cfg_yaml = tmp_path / "disagg.yaml"
    cfg_yaml.write_text(yaml.safe_dump(_base_cfg()), encoding="utf-8")
    captured: dict = {}
    monkeypatch.setattr(
        torch.cuda, "device_count", lambda: (_ for _ in ()).throw(AssertionError("no CUDA"))
    )
    monkeypatch.setattr(serve_mod, "launch_server", lambda **kw: captured.update(kw))
    fe_spec = {
        "disagg_config_file": str(cfg_yaml),
        "instance_idx": 1,
        "model": "/dummy",
        "host": "127.0.0.1",
        "port": 19677,
        "gpus_per_node": 4,
    }
    monkeypatch.setenv("TLLM_OFFLOAD_FE_SPEC", json.dumps(fe_spec))
    run_offload_attached_frontend()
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
    meta_tx = ZeroMqQueue(meta_addr, is_server=False, socket_type=zmq.PUSH)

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
    meta_tx = ZeroMqQueue(meta_addr, is_server=False, socket_type=zmq.PUSH)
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
        feedin_q.put(None)
        t.join(timeout=5.0)
        assert not ppw_errs
        assert ppw._direct_pull_sock is None and ppw._direct_pull_ctx is None
        assert ppw._meta_pull_pipe is None
        dir_tx.close()
        dir_ctx.term()
        for q in [meta_tx, feedin_q, *lanes]:
            if q.socket is not None:
                q.socket.setsockopt(zmq.LINGER, 0)
            q.close()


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
        assert px._get_result_queue_item() == (False, None)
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
        tx_valid.put(None)
        assert (
            list(_incoming_requests(req_q, worker=SimpleNamespace(), ignore_hmac_errors=True)) == []
        )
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

    # Thread #6 & #14: small join cap emits terminal ErrorResponse(should_abort=True) instead of silent drop.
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
    meta_tx = ZeroMqQueue(meta_addr, is_server=False, socket_type=zmq.PUSH)
    t_ppw = threading.Thread(target=lambda: asyncio.run(ppw._batched_put()), daemon=True)
    t_ppw.start()
    try:
        for i in range(1, 4):
            req = GenerationRequest([1, 2], SamplingParams(max_tokens=2))
            req.set_id(namespace_client_id(1, i))
            meta_tx.put(build_direct_reg_fp_msg(req))
        evicted = lanes[1].get(timeout=3.0)
        assert len(evicted) == 1 and isinstance(evicted[0], ErrorResponse)
        assert evicted[0].client_id == namespace_client_id(1, 1) and evicted[0].should_abort is True
    finally:
        feedin_q.put(None)
        t_ppw.join(timeout=5.0)
        for q in [meta_tx, feedin_q, *lanes, ppw._pull_pipe, *ppw._push_pipes]:
            if q.socket is not None:
                q.socket.setsockopt(zmq.LINGER, 0)
            q.close()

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

    # Thread #9: live GEN-first manifest (old created_at, live socket) attaches; abandoned manifest times out.
    srv_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv_sock.bind(("127.0.0.1", 0))
    srv_sock.listen(1)
    live_port = srv_sock.getsockname()[1]
    try:
        m_live = tmp_path / "live_attach.json"
        write_signed_manifest(
            str(m_live),
            {
                "attach_info": {"request_addr": f"tcp://127.0.0.1:{live_port}"},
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
        got_m, got_n = mgr_live._wait_for_live_manifest()
        assert got_m is not None and got_n == "n-live"
    finally:
        srv_sock.close()

    m_dead = tmp_path / "dead_attach.json"
    write_signed_manifest(
        str(m_dead),
        {
            "attach_info": {"request_addr": f"tcp://127.0.0.1:{dead_port}"},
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

    # Thread #26: per-client chunk cap in _pending_direct emits ErrorResponse(should_abort=True) and clears backlog.
    auth, nonce = b"r2-auth-key", "r2-nonce"
    keys = derive_offload_keys(auth, nonce, 1)
    feedin_q = ZeroMqQueue(
        ("tcp://127.0.0.1:*", keys.ppw_feedins[0]), is_server=True, socket_type=zmq.PAIR
    )
    feedin_q.socket.setsockopt(zmq.SNDTIMEO, 1000)
    feedin_q.socket.setsockopt(zmq.LINGER, 0)
    lanes = [
        ZeroMqQueue(
            (f"ipc://{tmp_path}/c_r_{i}.sock", keys.frontend), is_server=True, socket_type=zmq.PULL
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
    d_tx.connect(ppw._direct_pull_endpoint)
    t_ppw = threading.Thread(target=lambda: asyncio.run(ppw._batched_put()), daemon=True)
    t_ppw.start()
    try:
        cid_ov = namespace_client_id(1, 55)
        for step in range(3):
            chunk = encode_response_item(55, _synth_rsp(55, cid_ov, [step], False))
            d_tx.send(pack_direct_frame(FRAME_DIRECT_RESPONSES, [chunk], keys.direct_ppw))
        got_ov = lanes[1].get(timeout=3.0)
        assert len(got_ov) == 1 and isinstance(got_ov[0], ErrorResponse)
        assert got_ov[0].client_id == cid_ov and got_ov[0].should_abort is True
        assert cid_ov not in ppw._pending_direct
    finally:
        feedin_q.put(None)
        t_ppw.join(timeout=5.0)
        d_tx.close()
        for q in [feedin_q, *lanes, ppw._pull_pipe, *ppw._push_pipes]:
            if q.socket is not None:
                q.socket.setsockopt(zmq.LINGER, 0)
            q.close()

    # Thread #28: start_offload_gen_managers rolls back earlier managers if a later start() fails.
    stopped: list[int] = []
    created: list[int] = []

    class _StubMgr:
        def __init__(self, *_a, **_kw) -> None:
            self.idx = len(created)
            created.append(self.idx)

        def start(self) -> None:
            if self.idx == 1:
                raise RuntimeError("boom on second manager")

        def stop(self) -> None:
            stopped.append(self.idx)

    monkeypatch.setattr(ofe, "OffloadGenFrontendManager", _StubMgr)
    cfg2 = _base_cfg()
    cfg2["generation_servers"]["num_instances"] = 2
    cfg2["generation_servers"]["urls"] = ["10.0.0.2:8003", "10.0.0.3:8003"]
    dcfg2 = extract_disagg_cfg(**cfg2, offload_generation_frontend=True)
    with pytest.raises(RuntimeError, match="boom on second manager"):
        ofe.start_offload_gen_managers(dcfg2, str(tmp_path / "disagg.yaml"), "dep-2")
    assert stopped == [0]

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

    # Thread #34: with ZMQ_IMMEDIATE=1, sending to an unavailable PPW endpoint does NOT prematurely
    # retire client_id; once replacement PPW manifest appears, response delivers and retires afterward.
    auth, nonce = b"r3-auth-key", "r3-nonce"
    keys = derive_offload_keys(auth, nonce, 1)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        dead_port = probe.getsockname()[1]
    zctx = zmq.Context()
    live_pull = zctx.socket(zmq.PULL)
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
    retired: list[int] = []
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
        ocfg, rank=0, send_timeout_ms=250, on_retire_client_ids=retired.extend
    )
    try:
        # Thread #34/#20: confirm sender actually connected & attempted send to old dead_port before replacing.
        old_attempted = threading.Event()
        orig_open = sender._open_push

        def _track_open(c, addr):
            s = orig_open(c, addr)
            if f":{dead_port}" in addr:
                old_attempted.set()
            return s

        sender._open_push = _track_open  # type: ignore[method-assign]
        cid = namespace_client_id(1, 91)
        sender.send_responses([(91, _synth_rsp(91, cid, [1], True))])
        assert old_attempted.wait(timeout=3.0)
        # Must NOT have retired while connected only to unavailable dead_port.
        assert retired == []
        # Publish live replacement PPW so reload retry delivers to live_pull and retires afterward.
        write_signed_manifest(
            str(mp),
            {"ppw_direct_addrs": [live_ep], "num_ppw": 1},
            auth_key=auth,
            session_nonce=nonce,
            purpose="manifest:direct_ppw",
        )
        assert live_pull.poll(timeout=3000)
        ftype, body = unpack_direct_frame(live_pull.recv(), keys.direct_ppw)
        assert ftype == FRAME_DIRECT_RESPONSES and len(body) == 1
        dl = time.monotonic() + 2.0
        while cid not in retired and time.monotonic() < dl:
            time.sleep(0.02)
        assert retired == [cid] and sender.error is None
    finally:
        sender.close(timeout_s=3.0)
        live_pull.close()
        zctx.term()

    # Thread #38: TRTLLM_DISAGG_COORDINATOR_PORT collision with offload_generation_frontend_port rejected.
    monkeypatch.setenv("TRTLLM_DISAGG_COORDINATOR_PORT", "18677")
    cfg_env = _base_cfg()
    cfg_env["num_workers"] = 2
    with pytest.raises(ValueError, match="collides"):
        extract_disagg_cfg(**cfg_env, offload_generation_frontend=True)
    monkeypatch.delenv("TRTLLM_DISAGG_COORDINATOR_PORT", raising=False)

    # Thread #39: child armed with arm_parent_death_signal releases listener when supervisor dies (SIGKILL).
    if sys.platform == "linux":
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
        sup = subprocess.Popen([sys.executable, "-c", sup_code], env=sup_env)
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
    from tensorrt_llm.serve._offload_frontend import (
        OffloadGenFrontendManager,
        SharedClockOffset,
        _sync_remote_gen_clock,
    )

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

    # #14: ErrorResponse(should_abort=True) preserves original error even if abort() raises.
    reported: list[str] = []
    gr = GenerationResult.__new__(GenerationResult)
    gr._error_msg = None
    gr._done = False
    gr._aborted = False
    gr.abort = lambda: (_ for _ in ()).throw(RuntimeError("cancel send failed"))  # type: ignore[method-assign]
    gr._background_error_handler = lambda: reported.append  # type: ignore[assignment]
    gr._handle_response(ErrorResponse(42, "original ppw error", 42, should_abort=True))
    assert gr._done is True and gr._error_msg == "original ppw error"
    assert reported == ["original ppw error"]

    # #15: OffloadGenFrontendManager stores & prefers coordinator_config_file over GEN manifest path.
    mgr_alias = OffloadGenFrontendManager(
        str(tmp_path / "att.json"),
        local_port=18677,
        auth_key="k",
        coordinator_config_file="/mnt/coord/disagg.yaml",
    )
    assert mgr_alias._coordinator_config_file == "/mnt/coord/disagg.yaml"

    # #16: _sync_remote_gen_clock returns False during transient 503 and True once HTTP is ready.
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
        clk_dir = tmp_path / "clk_retry"
        clk_dir.mkdir()
        sclk = SharedClockOffset(str(clk_dir))
        url = f"http://127.0.0.1:{srv.server_address[1]}"
        assert _sync_remote_gen_clock(url, sclk) is False
        assert _sync_remote_gen_clock(url, sclk) is True
        assert abs(sclk.poll() + 5.0) < 0.5
    finally:
        srv.shutdown()
        srv.server_close()
        t_srv.join(timeout=3.0)
