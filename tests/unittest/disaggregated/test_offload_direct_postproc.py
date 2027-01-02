# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only unit and multi-rank ADP E2E tests for hardened offload direct postproc push."""

from __future__ import annotations

import asyncio
import json
import os
import pickle
import stat
import threading
import time
from collections import OrderedDict
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest
import torch
import yaml
import zmq

from tensorrt_llm._torch.pyexecutor.llm_request import LlmResponse, LlmResult
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm._torch.pyexecutor.request_delivery import ResponseChannel
from tensorrt_llm.bindings import executor as tllm
from tensorrt_llm.commands import serve as serve_mod
from tensorrt_llm.executor._direct_codec import (
    FRAME_DIRECT_ACK,
    FRAME_DIRECT_RESPONSES,
    FRAME_FALLBACK_ACK,
    FRAME_FALLBACK_RESPONSES,
    FRAME_RETIRE_ACK,
    _DirectPyResult,
    _estimate_batch_bytes,
    build_direct_reg_fp_msg,
    decode_reg_fp_dp,
    pack_direct_frame,
    unpack_direct_frame,
)
from tensorrt_llm.executor._offload_session import (
    OffloadFeedinAuth,
    assert_non_wildcard_tcp_endpoint,
    configure_feedin_client,
    derive_offload_keys,
    read_signed_manifest,
    resolve_offload_bind_ip,
    write_offload_ppw_ready,
    write_signed_manifest,
)
from tensorrt_llm.executor.base_worker import BaseWorker
from tensorrt_llm.executor.direct_postproc import DirectPostprocSender, Rank0DirectControlServer
from tensorrt_llm.executor.ipc import HmacVerificationError, ZeroMqQueue
from tensorrt_llm.executor.logprobs import Logprob, reduce_prompt_logprobs
from tensorrt_llm.executor.request import GenerationRequest, PostprocArgs, PostprocParams
from tensorrt_llm.executor.utils import ErrorResponse, OffloadWorkerConfig, namespace_client_id
from tensorrt_llm.executor.worker import GenerationExecutorWorker
from tensorrt_llm.llmapi.disagg_utils import extract_disagg_cfg
from tensorrt_llm.llmapi.engine_client._offload_output import LauncherOutput
from tensorrt_llm.llmapi.engine_client.postproc_worker import PostprocWorker
from tensorrt_llm.sampling_params import SamplingParams
from tensorrt_llm.serve._offload_config import resolve_frontend_launch
from tensorrt_llm.serve._offload_frontend import (
    install_offload_readiness_gate,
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
    coord_cfg = _base_cfg()
    coord_cfg["offload_generation_frontend"] = True
    coord_cfg["context_servers"]["max_batch_size"] = 8
    coord_cfg["generation_servers"]["max_batch_size"] = 32
    cfg_yaml.write_text(yaml.safe_dump(coord_cfg), encoding="utf-8")
    captured: dict = {}
    monkeypatch.setattr(
        torch.cuda, "device_count", lambda: (_ for _ in ()).throw(AssertionError("no CUDA"))
    )
    monkeypatch.setattr(serve_mod, "launch_server", lambda **kw: captured.update(kw))
    monkeypatch.delenv("TRTLLM_DISAGG_ROLE", raising=False)
    # A GEN-only MPI launcher publishes index zero. CTX occupies that slot on the coordinator.
    fe_spec, _ = resolve_frontend_launch(
        {
            "disagg_launch": {"disagg_config_file": "gen.yaml", "instance_idx": 0},
            "model": str(tmp_path),
            "gpus_per_node": 4,
        },
        local_port=19677,
        coordinator_config_file=str(cfg_yaml),
        fallback_model=None,
        fallback_tokenizer_dir=None,
        fallback_postprocess_tokenizer_dir=None,
    )
    monkeypatch.setenv("TLLM_OFFLOAD_FE_SPEC", json.dumps(fe_spec))
    try:
        run_offload_attached_frontend()
        assert captured["llm_args"]["max_batch_size"] == 32
        assert os.environ["TRTLLM_DISAGG_ROLE"] == "generation"
    finally:
        monkeypatch.delenv("TRTLLM_DISAGG_ROLE", raising=False)
    assert captured["llm_args"]["gpus_per_node"] == 4 and captured["port"] == 19677


def test_offload_ppw_uses_tokenizer_object_path(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    # GEN published the object's name_or_path without an explicit input or output path.
    manifest = {
        "disagg_launch": {"disagg_config_file": "gen.yaml"},
        "model": "org/model",
        "gpus_per_node": 1,
        "input_tokenizer": None,
        "postprocess_tokenizer_dir": None,
        "tokenizer_dir": "local-tokenizer",
        "tokenizer_dir_is_local_path": True,
    }

    def resolve() -> tuple[dict, str | None]:
        return resolve_frontend_launch(
            manifest,
            local_port=19677,
            coordinator_config_file=None,
            fallback_model=str(tmp_path),
            fallback_tokenizer_dir=None,
            fallback_postprocess_tokenizer_dir=None,
        )

    with pytest.raises(ValueError, match="GEN tokenizer_dir"):
        resolve()
    (tmp_path / "local-tokenizer").mkdir()
    spec, ppw_tok = resolve()
    assert ppw_tok == "local-tokenizer"
    assert spec["input_tokenizer"] is None and spec["postprocess_tokenizer_dir"] is None
    del manifest["tokenizer_dir"]
    assert resolve()[1] == manifest["model"]


def test_worker_config_repr_keeps_credentials_private():
    from tensorrt_llm.executor.utils import WorkerCommIpcAddrs

    secret = b"private-test-marker"
    keys = derive_offload_keys(secret, "session", 1)
    cfg = OffloadWorkerConfig("a", "b", "ip", "session", secret, keys.direct_ppw, keys.ppw_feedins)
    addr = ("ipc://local", secret)
    worker = WorkerCommIpcAddrs(addr, addr, addr, offload_config=cfg)
    for obj in (cfg, worker, keys):
        assert "private-test-marker" not in repr(obj)
        assert repr(keys.direct_ppw) not in repr(obj)


def test_direct_encoding_failure_keeps_sequence_and_request_scope():
    from tensorrt_llm.executor._direct_codec import (
        decode_response_item,
        encode_response_item,
        response_item_sequence,
    )

    result = SimpleNamespace(is_final=False, log_probs=torch.zeros(1, dtype=torch.complex64))
    item = encode_response_item(3, SimpleNamespace(client_id=9, result=result), sequence=4)
    assert response_item_sequence(item) == 4
    rid, error = decode_response_item(item)
    assert rid == 3 and error.client_id == 9 and error.should_abort
    assert "Unsupported tensor dtype" in error.error_msg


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


@pytest.mark.asyncio
async def test_offload_feedin_authenticates_each_connection() -> None:
    """A plain PAIR or a stale PPW cannot take the lane before or after a valid peer."""
    from zmq.utils.monitor import recv_monitor_message

    key, other = derive_offload_keys(b"master", "session", 2).ppw_feedins
    auth = OffloadFeedinAuth(key)
    feed = ZeroMqQueue(("tcp://127.0.0.1:*", key), is_server=True, socket_setup=auth.configure)
    monitor = feed.get_monitor_socket(
        zmq.EVENT_HANDSHAKE_SUCCEEDED
        | zmq.EVENT_HANDSHAKE_FAILED_AUTH
        | zmq.EVENT_HANDSHAKE_FAILED_PROTOCOL
        | zmq.EVENT_DISCONNECTED
    )

    def expect(event: int) -> None:
        assert monitor.poll(3000)
        assert recv_monitor_message(monitor)["event"] == event

    def reject(epoch: int | None, client_key: bytes = key) -> None:
        with feed.context.socket(zmq.PAIR) as peer:
            peer.reconnect_ivl = -1
            if epoch is not None:
                configure_feedin_client(peer, client_key, epoch)
            peer.connect(feed.address[0])
            expect(
                zmq.EVENT_HANDSHAKE_FAILED_PROTOCOL
                if epoch is None or client_key != key
                else zmq.EVENT_HANDSHAKE_FAILED_AUTH
            )
            expect(zmq.EVENT_DISCONNECTED)
            assert not feed.socket.poll(0, zmq.POLLOUT)

    async def deliver(epoch: int) -> None:
        ppw = PostprocWorker(
            feed.address,
            [],
            tokenizer_dir=None,
            record_creator=PostprocWorker.default_record_creator,
            coordinator_managed=True,
            feedin_epoch=epoch,
        )
        try:
            await ppw._connect_and_confirm_feedin(timeout_s=3.0)
            expect(zmq.EVENT_HANDSHAKE_SUCCEEDED)
            assert feed.socket.poll(3000, zmq.POLLOUT)
            feed.socket.send(b"private", zmq.NOBLOCK)
            assert await asyncio.wait_for(ppw._pull_pipe.socket.recv(), 3) == b"private"
        finally:
            ppw._close_legacy_pull_pipe()
        expect(zmq.EVENT_DISCONNECTED)

    try:
        auth.allow_epoch(1)
        reject(None)
        reject(1, other)
        await deliver(1)
        auth.allow_epoch(2)
        reject(1)
        await deliver(2)
    finally:
        feed.close()


@pytest.mark.asyncio
async def test_offload_readiness_requires_signed_current_epoch(tmp_path) -> None:
    cfg = SimpleNamespace(
        session_nonce="nonce",
        auth_key=b"secret",
        deployment_id=None,
        direct_ppw_endpoints_file=str(tmp_path / "direct.json"),
    )
    worker = SimpleNamespace(
        _offload_feedin_cfg=cfg,
        _offload_session_identity={"session_nonce": cfg.session_nonce},
        _offload_feedin_lock=threading.Lock(),
        _offload_feedin_count=1,
        _offload_feedin_epoch=2,
        _offload_feedin_owner_fds=[1],
    )
    status = GenerationExecutorWorker.get_offload_feedin_status
    assert status(worker)["connected"] == [True] and not status(worker)["ready"]
    # A cached positive RPC must not bypass the launcher's local manifest check.
    app = Mock()
    executor = SimpleNamespace(
        _offload_cfg=cfg,
        _offload_attach={"ppw_feedin_addrs": ["tcp://127.0.0.1:1"]},
        check_offload_generation_ready=lambda: True,
    )
    install_offload_readiness_gate(app, str(tmp_path), executor, "secret", None)
    downstream, send = AsyncMock(), AsyncMock()
    gate = app.add_middleware.call_args.args[0](downstream)
    scope = {"type": "http", "path": "/health_generate"}
    await gate(scope, AsyncMock(), send)
    downstream.assert_not_awaited()
    assert send.await_args_list[0].args[0]["status"] == 503
    for epoch in (1, 2):
        write_offload_ppw_ready(
            str(tmp_path),
            auth_key=cfg.auth_key,
            session_nonce=cfg.session_nonce,
            deployment_id=None,
            num_ppw=1,
            attach_epoch=epoch,
        )
        assert status(worker)["ready"] is (epoch == 2)
    await gate(scope, AsyncMock(), send)
    downstream.assert_awaited_once()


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
            ("tcp://127.0.0.1:*" if i == 0 else f"ipc://{tmp_path}/res_{i}.sock", keys.frontend),
            is_server=True,
            socket_type=zmq.PULL,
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
        coordinator_managed=True,
        ppw_index=0,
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

    def register(req):
        meta_tx.put(build_direct_reg_fp_msg(req))
        assert meta_tx.get(timeout=3.0) == ("GRANT", req.id)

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
            ppw.start()
        except BaseException as exc:
            ppw_errs.append(exc)
        finally:
            for p in [ppw._pull_pipe, *ppw._push_pipes]:
                if p is None:
                    continue
                if p.socket is not None:
                    p.socket.setsockopt(zmq.LINGER, 0)
                p.close()

    ppw_t = threading.Thread(target=_run_ppw, daemon=True)
    ppw_t.start()
    try:
        cid_lp = namespace_client_id(1, 1)
        sp_lp = SamplingParams(
            max_tokens=2, logprobs=2, prompt_logprobs=1, return_context_logits=True
        )
        pp_lp = PostprocParams(post_processor=_lp_summary, postproc_args=PostprocArgs())
        req_lp = GenerationRequest([10, 11, 12], sp_lp, streaming=True, postproc_params=pp_lp)
        req_lp.set_id(cid_lp)
        register(req_lp)
        assert worker.submit(req_lp) is None and cid_lp not in worker._results
        logits = torch.arange(20, dtype=torch.float32)
        prows = [reduce_prompt_logprobs(torch.stack([logits, -logits]), [11, 12], 1)]
        plast = torch.log_softmax(logits[None, :], dim=-1)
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
        prompt = outs1[0].res["plp"]
        assert [
            row[t].logprob for row, t in zip(prompt, [11, 12, 4], strict=True)
        ] == pytest.approx([*prows[0][:, 0].tolist(), plast[0, 4].item()])
        final = outs1[-1].res
        assert final["tokens"] == [4, 5]
        assert [
            row[t].logprob for row, t in zip(final["lp"], final["tokens"], strict=True)
        ] == pytest.approx([-0.2, -0.3])
        assert final["clp"] == pytest.approx(-0.5)

        cid_race = namespace_client_id(2, 9999)
        early_retire.append(cid_race)
        req_race = GenerationRequest([1, 2], SamplingParams(max_tokens=1))
        req_race.set_id(cid_race)
        worker.submit(req_race)
        assert cid_race not in worker._client_id_to_request_id

        n_reqs, sp_fast = 4, SamplingParams(max_tokens=1)
        for i in range(n_reqs):
            cid = namespace_client_id(2, i + 1)
            req = GenerationRequest([1, 2], sp_fast, streaming=True)
            req.set_id(cid)
            register(req)
            worker.submit(req)
            (ex0 if i % 2 == 0 else ex1)._gather_and_publish_responses(
                [(200 + i, _synth_rsp(200 + i, cid, [7], True))]
            )
        outs2, dl = [], time.monotonic() + 5.0
        while len(outs2) < n_reqs and time.monotonic() < dl:
            outs2.extend(lanes[2].get(timeout=2.0))
        assert sorted(o.client_id for o in outs2) == [
            namespace_client_id(2, i + 1) for i in range(n_reqs)
        ]
        assert all(o.is_final for o in outs2)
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
        heartbeat_seen = False
        sequence = 0
        while (len(outs0) < 2 or not heartbeat_seen) and time.monotonic() < dl:
            message = lanes[0].get(timeout=2.0)
            assert isinstance(message, LauncherOutput)
            assert message.ppw_index == 0 and message.instance_id == ppw._ppw_instance_id
            assert message.sequence == sequence
            sequence += 1
            heartbeat_seen |= not message.batch
            outs0.extend(message.batch)
        assert heartbeat_seen
        assert all(isinstance(o, PostprocWorker.Output) for o in outs0)
        assert sorted(o.client_id for o in outs0) == [cid_r0, cid_r1]
        assert all(o.is_final for o in outs0)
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
        assert not ppw_t.is_alive(), "PostprocWorker did not stop"
        ex0._close_direct_postproc()
        ex1._close_direct_postproc()
        ctrl_srv.close()
        for q in [meta_tx, feedin_q, *lanes]:
            if q.socket is not None:
                q.socket.setsockopt(zmq.LINGER, 0)
            q.close()
        assert not ppw_errs


def _capture_stream(fallback: bool) -> tuple[DirectPostprocSender, int, bytes, list[bytes]]:
    key = b"stream-test"
    cfg = OffloadWorkerConfig("", "", "127.0.0.1", "nonce", key, key, (key,))
    sender = DirectPostprocSender(
        cfg,
        rank=1,
        rank0_control_addr=("inproc://control", key),
        wait_timeout_s=0 if fallback else 60,
        auto_start=False,
    )
    cid = namespace_client_id(0 if fallback else 1, 7)
    sock = Mock()
    sock.recv.side_effect = zmq.Again()
    for token in (1, 2, 3):
        rsp = _synth_rsp(42, cid, [token], token == 3)
        sender._process_batch(Mock(), fallback, [(42, rsp)], [sock], sock)
    assert not sender._next_sequence
    return sender, cid, key, [call.args[0] for call in sock.send.call_args_list]


@pytest.mark.asyncio
@pytest.mark.parametrize("error_final", [False, True])
async def test_direct_stream_missing_middle_chunk(error_final: bool) -> None:
    from tensorrt_llm.executor._direct_codec import encode_response_item

    _, cid, key, (first, _, final) = _capture_stream(False)
    if error_final:
        item = encode_response_item(42, ErrorResponse(cid, "failed", 42), sequence=3)
        final = pack_direct_frame(FRAME_DIRECT_RESPONSES, [item], key)
    worker = PostprocWorker.__new__(PostprocWorker)
    worker._records, worker._direct_metadata = {}, {}
    worker._direct_errored_cids, worker._direct_dereg_cids = OrderedDict(), OrderedDict()
    worker._locally_finished_client_ids = OrderedDict()
    worker._retired_frontend_epochs = set()
    worker._post_processor_hook = None
    registration = ("REG_FP_SYNC", cid, SamplingParams(max_tokens=3), None, None, True)
    assert worker._register_direct(registration, False) == ("GRANT", cid)
    batch, handle = [], AsyncMock()
    assert await worker._process_direct_frame(first, key, batch, handle) is None
    handle.assert_awaited_once()
    worker._records[cid] = Mock(id=42)
    ack = await worker._process_direct_frame(final, key, batch, handle)
    assert ack is not None and unpack_direct_frame(ack, key) == (FRAME_DIRECT_ACK, [cid])
    handle.assert_awaited_once()
    assert len(batch) == 1 and isinstance(batch[0], ErrorResponse)
    assert batch[0].client_id == cid and "expected 2, got 3" in str(batch[0].error_msg)
    assert not worker._records and not worker._direct_metadata


@pytest.mark.parametrize("drop", ["middle", "final", "ack", None])
def test_fallback_stream_delivery(drop: str | None) -> None:
    sender, cid, key, (first, middle, final) = _capture_stream(True)
    server = Rank0DirectControlServer.__new__(Rank0DirectControlServer)
    server.hmac_key, server._fallback_sequences = key, {}
    published = []
    server._on_fallback = published.extend

    def deliver(frame: bytes) -> bytes | None:
        kind, body = unpack_direct_frame(frame, key)
        assert kind == FRAME_FALLBACK_RESPONSES
        return server._publish_fallback(body)

    assert deliver(first) is None
    if drop == "middle":
        with pytest.raises(RuntimeError, match="expected 2, got 3"):
            deliver(final)
        assert len(published) == 1
        return
    assert deliver(middle) is None
    ack = None
    if drop != "final":
        ack = deliver(final)
        assert len(published) == 3 and not server._fallback_sequences
        assert ack is not None and unpack_direct_frame(ack, key) == (FRAME_FALLBACK_ACK, [cid])

    ctrl = Mock()
    assert sender._acks
    if drop is None:
        ctrl.recv.side_effect = [ack, zmq.Again()]
        sender._drain_direct_acks([], ctrl)
        assert not sender._acks
    else:
        # A retirement receipt on the same socket cannot confirm a lost fallback.
        ctrl.recv.side_effect = [pack_direct_frame(FRAME_RETIRE_ACK, [cid], key), zmq.Again()]
        errors = []
        sender._on_error = errors.append
        sender._stop = True
        with patch.object(sender, "_open_dealer", return_value=ctrl):
            sender._loop()
        assert errors == [sender.error] and "ACK timed out" in str(sender.error)


@pytest.mark.parametrize("limit", ["count", "bytes"])
def test_direct_postproc_sender_bounded_queue_backpressure(limit: str) -> None:
    key = b"queue-test"
    cfg = OffloadWorkerConfig("", "", "127.0.0.1", "nonce", key, key, (key,))
    cid = namespace_client_id(1, 1)
    empty = [(1, _synth_rsp(1, cid, [], False))]
    response = _synth_rsp(1, cid, [], False)
    response.result.get_result().output_token_ids = [[], [4]]
    batch = [(1, response)]
    errors = []
    # Stop the consumer so the second batch must observe the first one in the queue.
    with patch.object(DirectPostprocSender, "_loop", return_value=None):
        sender = DirectPostprocSender(
            cfg,
            rank=1,
            enqueue_timeout_s=0,
            on_error=errors.append,
            max_queue_size=1 if limit == "count" else 2,
            max_queue_bytes=2 * _estimate_batch_bytes(empty) if limit == "bytes" else 1 << 20,
        )
    try:
        sender.send_responses(batch)
        with pytest.raises(TimeoutError, match="queue full") as exc:
            sender.send_responses(empty)
        assert errors == [exc.value]
    finally:
        sender.close()
