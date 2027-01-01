# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Round-trip tests for worker->client media IPC via SharedTensorContainer handles.

The producer (worker) replaces ``PipelineOutput`` media tensors with handle dicts;
the client rebuilds them. CUDA IPC handles cannot be opened in the process that
created them, so the producer runs in a spawned subprocess and the consumer in the
main process, mirroring the real worker/client split.
"""

import multiprocessing as mp
import os
import time
import unittest
from unittest import mock

import torch
import torch.distributed as dist
import zmq
from torch.distributed.constants import default_pg_timeout

from tensorrt_llm._torch.visual_gen.executor import (
    DiffusionExecutor,
    DiffusionRequest,
    DiffusionResponse,
    _set_worker_resource_tracker_cloexec,
    run_diffusion_worker,
)
from tensorrt_llm._torch.visual_gen.output import PipelineOutput
from tensorrt_llm.executor.ipc import RequestSendCancelled, ZeroMqQueue
from tensorrt_llm.visual_gen import VisualGenArgs, VisualGenParams


def _producer(q, device):
    """Build a PipelineOutput, convert its media tensors to handle dicts, hand off."""
    try:
        _set_worker_resource_tracker_cloexec()
        video = torch.arange(2 * 3 * 4 * 5 * 3, dtype=torch.uint8).reshape(2, 3, 4, 5, 3).to(device)
        audio = torch.randn(2, 2, 100).to(device)
        output = PipelineOutput(video=video, audio=audio, frame_rate=24.0)
        output.to_handle()
        q.put(("ok", output, video.cpu(), audio.cpu()))
        # Stay alive until the consumer has rebuilt the views (IPC refcount).
        q.get()
    except Exception as e:  # noqa: BLE001 - surface producer errors to the test
        q.put(("error", repr(e), None, None))


class TestExecutorSharedTensorIPC(unittest.TestCase):
    def _run_roundtrip(self, device):
        mp.set_start_method("spawn", force=True)
        q = mp.Queue()
        try:
            producer = mp.Process(target=_producer, args=(q, device))
            producer.start()
            status, output, ref_video, ref_audio = q.get(timeout=120)
            self.assertEqual(status, "ok", msg=str(output))
            # Media fields cross the IPC as handle dicts, not tensors.
            self.assertIsInstance(output.video, dict)
            self.assertIn("method_key", output.video)
            self.assertIsInstance(output.audio, dict)

            resp = DiffusionResponse(request_id=0, output=output)
            resp.output.to_tensor()
            q.put("done")

            self.assertTrue(torch.equal(resp.output.video.cpu(), ref_video))
            self.assertTrue(torch.equal(resp.output.audio.cpu(), ref_audio))
            self.assertEqual(resp.output.frame_rate, 24.0)
            producer.join()
        finally:
            q.close()
            q.join_thread()

    def test_roundtrip_cpu(self):
        self._run_roundtrip("cpu")

    @unittest.skipIf(not torch.cuda.is_available(), "CUDA not available")
    def test_roundtrip_cuda(self):
        torch.cuda.set_device(0)
        self._run_roundtrip("cuda")

    def test_restore_noop_without_handles(self):
        """A response carrying plain tensors (handle-passing off) is untouched."""
        video = torch.zeros(1, 2, 3, 4, 3, dtype=torch.uint8)
        resp = DiffusionResponse(request_id=1, output=PipelineOutput(video=video))
        resp.output.to_tensor()
        self.assertIs(resp.output.video, video)

    def test_restore_skipped_for_non_pipeline_output(self):
        """READY responses carry a plain dict output; the client's isinstance guard skips it."""
        resp = DiffusionResponse(request_id=-1, output={"status": "READY"})
        if isinstance(resp.output, PipelineOutput):  # mirrors DiffusionRemoteClient guard
            resp.output.to_tensor()
        self.assertEqual(resp.output, {"status": "READY"})

    def test_roundtrip_local_same_process(self):
        """Same-process handoff: media stays in-process (local=True), not cross-process IPC."""
        video = torch.arange(2 * 3 * 4 * 5 * 3, dtype=torch.uint8).reshape(2, 3, 4, 5, 3)
        audio = torch.randn(2, 2, 100)
        output = PipelineOutput(video=video, audio=audio, frame_rate=24.0)
        output.to_handle(local=True)
        self.assertIsInstance(output.video, dict)
        self.assertIsInstance(output.audio, dict)
        resp = DiffusionResponse(request_id=2, output=output)
        resp.output.to_tensor()
        self.assertTrue(torch.equal(resp.output.video, video))
        self.assertTrue(torch.equal(resp.output.audio, audio))
        self.assertEqual(resp.output.frame_rate, 24.0)


def _expected_video() -> torch.Tensor:
    return torch.arange(2 * 3 * 4 * 5 * 3, dtype=torch.uint8).reshape(2, 3, 4, 5, 3)


class _StubPipeline:
    """Stand-in for BasePipeline covering exactly what the executor touches."""

    supports_dynamic_batching = False
    default_generation_params: dict = {}
    extra_param_specs: dict = {}
    _warmed_up_shapes: set = set()

    def warmup_cache_key(self, height, width, num_frames):
        return (height, width, num_frames)

    def prepare_request(self, req):
        pass

    def request_warmup_cache_key(self, req):
        return (req.params.height, req.params.width, req.params.num_frames)

    def infer(self, req):
        return PipelineOutput(video=_expected_video(), frame_rate=24.0)

    def run_inference(self, req):
        return self.infer(req)

    def cleanup(self):
        pass


def _stub_load_pipeline(self):
    self.pipeline = _StubPipeline()


def _diffusion_worker_entry(rank, world_size, master_port, req_addr, resp_addr, req_key, resp_key):
    """Run the real ``run_diffusion_worker`` with only the pipeline stubbed out.

    The env scrub mirrors a worker spawned by a plain single-process client;
    CUDA is forced off so dist init picks gloo and the stub stays on CPU.
    """
    for var in (
        "RANK",
        "WORLD_SIZE",
        "LOCAL_RANK",
        "MASTER_ADDR",
        "MASTER_PORT",
        "SLURM_PROCID",
        "SLURM_NTASKS",
    ):
        os.environ.pop(var, None)
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")

    with (
        mock.patch("torch.cuda.is_available", return_value=False),
        mock.patch.object(DiffusionExecutor, "_load_pipeline", _stub_load_pipeline),
    ):
        run_diffusion_worker(
            rank=rank,
            world_size=world_size,
            master_addr="127.0.0.1",
            master_port=master_port,
            request_queue_addr=req_addr,
            response_queue_addr=resp_addr,
            visual_gen_args=VisualGenArgs(model="/tmp/model"),
            req_hmac_key=req_key,
            resp_hmac_key=resp_key,
            local_rank=rank,
            use_client_store=True,
        )


class TestSpawnWorkerResponseHandleMode(unittest.TestCase):
    """A spawned worker must return cross-process response handles.

    Drives the real ``run_diffusion_worker`` + serve loop + ZMQ response path
    with world_size=2 (gloo, CPU) and asserts the client-side rebuild
    succeeds. Any wrongly-local handle mode (e.g. derived from the
    environment, which the worker entry mutates for dist init) ships a
    same-process REBUILD_LOCAL handle the client cannot rebuild.
    """

    _IPC_TIMEOUT_S = 180.0
    _SHUTDOWN_SEND_TIMEOUT_S = 60.0
    _POLL_INTERVAL_S = 0.5

    @staticmethod
    def _format_worker_states(workers) -> str:
        return ", ".join(
            f"rank {rank}: pid={p.pid}, alive={p.is_alive()}, exitcode={p.exitcode}"
            for rank, p in enumerate(workers)
        )

    def _assert_workers_alive(self, workers, context: str) -> None:
        exited = [
            f"rank {rank} (pid={p.pid}, exitcode={p.exitcode})"
            for rank, p in enumerate(workers)
            if p.exitcode is not None
        ]
        if exited:
            self.fail(f"spawned worker(s) exited while {context}: {', '.join(exited)}")

    def _put_while_workers_alive(self, queue, item, workers, timeout: float) -> None:
        deadline = time.monotonic() + timeout

        def should_stop() -> bool:
            return any(p.exitcode is not None for p in workers) or time.monotonic() >= deadline

        try:
            queue.put_interruptible(item, should_stop=should_stop)
        except RequestSendCancelled:
            self._assert_workers_alive(workers, "waiting to send IPC message")
            self.fail(
                f"timed out after {timeout:.0f}s waiting to send IPC message "
                f"({self._format_worker_states(workers)})"
            )

    def _poll_while_workers_alive(self, queue, workers, deadline: float, timeout: float) -> None:
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self._assert_workers_alive(workers, "waiting for response")
                self.fail(
                    f"no response from spawned workers within {timeout:.0f}s "
                    f"({self._format_worker_states(workers)})"
                )
            if queue.poll(timeout=min(self._POLL_INTERVAL_S, remaining)):
                return
            self._assert_workers_alive(workers, "waiting for response")

    def test_spawn_worker_response_rebuilds_in_client(self):
        ctx = mp.get_context("spawn")
        world_size = 2
        req_key, resp_key = os.urandom(32), os.urandom(32)

        rendezvous_store = None
        requests_ipc = None
        responses_ipc = None
        workers = []
        try:
            # Own the rendezvous store and bind OS-assigned loopback IPC ports
            # before spawning workers, mirroring DiffusionRemoteClient.
            rendezvous_store = dist.TCPStore(
                "127.0.0.1",
                0,
                is_master=True,
                wait_for_workers=False,
                timeout=default_pg_timeout,
            )
            requests_ipc = ZeroMqQueue(
                ("tcp://127.0.0.1:*", req_key),
                is_server=True,
                socket_type=zmq.PUSH,
                use_hmac_encryption=True,
            )
            responses_ipc = ZeroMqQueue(
                ("tcp://127.0.0.1:*", resp_key),
                is_server=True,
                socket_type=zmq.PULL,
                use_hmac_encryption=True,
            )

            workers = [
                ctx.Process(
                    target=_diffusion_worker_entry,
                    args=(
                        rank,
                        world_size,
                        rendezvous_store.port,
                        requests_ipc.address_endpoint,
                        responses_ipc.address_endpoint,
                        req_key,
                        resp_key,
                    ),
                )
                for rank in range(world_size)
            ]

            for p in workers:
                p.start()

            self._put_while_workers_alive(
                requests_ipc,
                DiffusionRequest(
                    request_id=7,
                    prompt=["stub"],
                    params=VisualGenParams(height=8, width=8, num_frames=2),
                ),
                workers,
                timeout=self._IPC_TIMEOUT_S,
            )

            resp = None
            response_deadline = time.monotonic() + self._IPC_TIMEOUT_S
            while resp is None or resp.request_id != 7:
                self._poll_while_workers_alive(
                    responses_ipc,
                    workers,
                    deadline=response_deadline,
                    timeout=self._IPC_TIMEOUT_S,
                )
                resp = responses_ipc.get()

            self.assertIsNone(resp.error_msg, msg=str(resp.error_msg))
            # A wrongly-local handle raises here (crossed a process boundary).
            resp.output.to_tensor()
            self.assertTrue(torch.equal(resp.output.video, _expected_video()))

            # shutdown broadcast
            self._put_while_workers_alive(
                requests_ipc, None, workers, timeout=self._SHUTDOWN_SEND_TIMEOUT_S
            )
            for p in workers:
                p.join(timeout=60)
                self.assertEqual(p.exitcode, 0)
        finally:
            for p in workers:
                if p.is_alive():
                    p.terminate()
            for p in workers:
                if p.pid is not None:
                    p.join(timeout=30)
                    if p.is_alive():
                        p.kill()
                        p.join(timeout=10)
            for q in (requests_ipc, responses_ipc):
                if q is not None:
                    if q.socket:
                        q.socket.setsockopt(zmq.LINGER, 0)
                    q.close()
            rendezvous_store = None


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    unittest.main()
