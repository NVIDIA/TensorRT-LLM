# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Dual-baseline zero-tolerance performance comparison harness and CPU self-tests."""

from __future__ import annotations

import asyncio
import dataclasses
import enum
import math
import os
import random
import tempfile
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from types import ModuleType
from typing import Protocol, cast

import grpc
import pytest

from tensorrt_llm._torch.pyexecutor.llm_request import LlmResponse, LlmResult, PyResult
from tensorrt_llm.bindings import executor as tllm
from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.contracts.engine.v1 import grpc_stubs, wire_codec
from tensorrt_llm.executor.base_worker import BaseWorker
from tensorrt_llm.executor.grpc import DirectGrpcEngineServer, DirectGrpcServerConfig
from tensorrt_llm.executor.request import GenerationRequest

pytestmark = [pytest.mark.cpu_only, pytest.mark.threadleak(enabled=False)]


class PerfPath(enum.Enum):
    """Five comparison paths for rank-0 direct gRPC performance verification."""

    A0_INPROCESS = "A0_inprocess"
    A1_ZMQ_PROXY = "A1_zmq_proxy"
    A2_CURRENT_2HOP = "A2_current_2hop"
    B1_DIRECT_TCP = "B1_direct_tcp"
    B2_DIRECT_UDS = "B2_direct_uds"


@dataclasses.dataclass(frozen=True, slots=True)
class RequestTrace:
    """Per-request arrival timestamps enabling true ITL (distinct from TPOT) computation."""

    handle: int
    submit_ns: int
    token_arrival_ns: tuple[int, ...]
    output_tokens: tuple[int, ...]

    @property
    def ttft_ms(self) -> float:
        if not self.token_arrival_ns:
            return math.nan
        return (self.token_arrival_ns[0] - self.submit_ns) / 1e6

    @property
    def tpot_ms(self) -> float:
        n = len(self.token_arrival_ns)
        if n < 2:
            return 0.0
        return (self.token_arrival_ns[-1] - self.token_arrival_ns[0]) / ((n - 1) * 1e6)

    @property
    def itl_samples_ms(self) -> tuple[float, ...]:
        if len(self.token_arrival_ns) < 2:
            return ()
        return tuple(
            (self.token_arrival_ns[i] - self.token_arrival_ns[i - 1]) / 1e6
            for i in range(1, len(self.token_arrival_ns))
        )


@dataclasses.dataclass(frozen=True, slots=True)
class Rank0ResourceSample:
    """Rank-0 process CPU, wall duration, and frame coalescing telemetry for one run."""

    cpu_time_ms: float
    wall_time_ms: float
    frames_emitted: int
    rows_emitted: int

    @property
    def cpu_util_pct(self) -> float:
        return (100.0 * self.cpu_time_ms / self.wall_time_ms) if self.wall_time_ms > 0 else 0.0

    @property
    def avg_rows_per_frame(self) -> float:
        return (self.rows_emitted / self.frames_emitted) if self.frames_emitted > 0 else 0.0


@dataclasses.dataclass(frozen=True, slots=True)
class RunSummary:
    """Aggregated latency, throughput, resource, and hard-veto counters for one arm run."""

    path: PerfPath
    pair_index: int
    ttft_p50_ms: float
    ttft_p99_ms: float
    itl_p50_ms: float
    itl_p99_ms: float
    tpot_mean_ms: float
    throughput_tok_s: float
    resource: Rank0ResourceSample
    output_mismatches: int = 0
    slow_consumer_disconnects: int = 0
    leaked_threads: int = 0
    leaked_blobs: int = 0


@dataclasses.dataclass(frozen=True, slots=True)
class PairedGateVerdict:
    """Zero-tolerance one-sided LCB comparison verdict between baseline and candidate."""

    metric: str
    mean_improvement: float
    lcb_improvement: float
    passed: bool
    pilot_mode: bool
    hard_veto_reasons: tuple[str, ...]


def percentile(values: Sequence[float], pct: float) -> float:
    """Compute linear-interpolated percentile in [0, 100]."""
    if not values:
        return math.nan
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (max(0.0, min(100.0, float(pct))) / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(rank))
    hi = min(len(ordered) - 1, lo + 1)
    frac = rank - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def build_alternating_schedule(
    num_pairs: int,
    baseline: PerfPath,
    candidate: PerfPath,
) -> list[tuple[int, PerfPath]]:
    """Build an ABBA-alternating paired execution schedule cancelling linear host drift."""
    if num_pairs <= 0:
        raise ValueError(f"num_pairs must be positive, got {num_pairs}")
    schedule: list[tuple[int, PerfPath]] = []
    for pair_idx in range(num_pairs):
        if pair_idx % 2 == 0:
            schedule.append((pair_idx, baseline))
            schedule.append((pair_idx, candidate))
        else:
            schedule.append((pair_idx, candidate))
            schedule.append((pair_idx, baseline))
    return schedule


def summarize_traces(
    path: PerfPath,
    pair_index: int,
    traces: Sequence[RequestTrace],
    resource: Rank0ResourceSample,
    *,
    expected_tokens: Sequence[tuple[int, ...]] | None = None,
    slow_consumer_disconnects: int = 0,
    leaked_threads: int = 0,
    leaked_blobs: int = 0,
) -> RunSummary:
    """Aggregate per-request traces into TTFT, true ITL, TPOT, throughput, and veto counts."""
    ttfts = [t.ttft_ms for t in traces if not math.isnan(t.ttft_ms)]
    itls = [sample for t in traces for sample in t.itl_samples_ms]
    tpots = [t.tpot_ms for t in traces if len(t.token_arrival_ns) >= 2]
    total_tokens = sum(len(t.output_tokens) for t in traces)
    wall_s = max(1e-9, resource.wall_time_ms / 1000.0)
    mismatches = 0
    if expected_tokens is not None:
        for trace, exp in zip(traces, expected_tokens):
            if trace.output_tokens != exp:
                mismatches += 1
        mismatches += abs(len(traces) - len(expected_tokens))
    return RunSummary(
        path=path,
        pair_index=pair_index,
        ttft_p50_ms=percentile(ttfts, 50.0),
        ttft_p99_ms=percentile(ttfts, 99.0),
        itl_p50_ms=percentile(itls, 50.0) if itls else 0.0,
        itl_p99_ms=percentile(itls, 99.0) if itls else 0.0,
        tpot_mean_ms=(sum(tpots) / len(tpots)) if tpots else 0.0,
        throughput_tok_s=total_tokens / wall_s,
        resource=resource,
        output_mismatches=mismatches,
        slow_consumer_disconnects=slow_consumer_disconnects,
        leaked_threads=leaked_threads,
        leaked_blobs=leaked_blobs,
    )


def evaluate_paired_gate(
    metric: str,
    baseline_runs: Sequence[RunSummary],
    candidate_runs: Sequence[RunSummary],
    *,
    higher_is_better: bool = False,
    min_improvement: float = 0.0,
    alpha: float = 0.05,
    pilot_mode: bool = False,
    bootstrap_samples: int = 1000,
    seed: int = 42,
) -> PairedGateVerdict:
    """Evaluate zero-tolerance one-sided LCB and hard-veto gates on paired arm runs."""
    if len(baseline_runs) != len(candidate_runs) or not baseline_runs:
        raise ValueError("baseline_runs and candidate_runs must be non-empty and equally paired")

    vetoes: list[str] = []
    for run in candidate_runs:
        if run.output_mismatches > 0:
            vetoes.append(f"pair {run.pair_index}: {run.output_mismatches} output mismatches")
        if run.slow_consumer_disconnects > 0:
            vetoes.append(
                f"pair {run.pair_index}: {run.slow_consumer_disconnects} slow_consumer disconnects"
            )
        if run.leaked_threads > 0:
            vetoes.append(f"pair {run.pair_index}: {run.leaked_threads} leaked threads")
        if run.leaked_blobs > 0:
            vetoes.append(f"pair {run.pair_index}: {run.leaked_blobs} leaked blobs")

    rel_diffs: list[float] = []
    for b_run, c_run in zip(baseline_runs, candidate_runs):
        b_val = float(getattr(b_run, metric))
        c_val = float(getattr(c_run, metric))
        if b_val <= 0.0 or math.isnan(b_val) or math.isnan(c_val):
            raise ValueError(f"Non-positive or NaN metric {metric!r}: base={b_val}, cand={c_val}")
        rel = ((c_val - b_val) / b_val) if higher_is_better else ((b_val - c_val) / b_val)
        rel_diffs.append(rel)

    mean_imp = sum(rel_diffs) / len(rel_diffs)
    rng = random.Random(seed)
    n = len(rel_diffs)
    boot_means: list[float] = []
    for _ in range(max(1, int(bootstrap_samples))):
        sample_sum = sum(rel_diffs[rng.randrange(n)] for _ in range(n))
        boot_means.append(sample_sum / n)
    lcb = percentile(boot_means, 100.0 * alpha)
    # Pilot mode (3-run directional check) checks directional mean + hard vetoes;
    # full gate enforces one-sided LCB >= min_improvement (0.0 for zero-tolerance).
    stat_ok = (mean_imp >= min_improvement) if pilot_mode else (lcb >= min_improvement)
    return PairedGateVerdict(
        metric=metric,
        mean_improvement=mean_imp,
        lcb_improvement=lcb,
        passed=(not vetoes) and stat_ok,
        pilot_mode=pilot_mode,
        hard_veto_reasons=tuple(vetoes),
    )


def run_paired_comparison(
    num_pairs: int,
    baseline: PerfPath,
    candidate: PerfPath,
    run_arm: Callable[[PerfPath, int], RunSummary],
    *,
    metric: str = "itl_p99_ms",
    higher_is_better: bool = False,
    pilot_mode: bool = False,
) -> tuple[list[tuple[int, PerfPath]], PairedGateVerdict]:
    """Execute alternating paired runs and return the schedule plus gate verdict."""
    schedule = build_alternating_schedule(num_pairs, baseline, candidate)
    base_map: dict[int, RunSummary] = {}
    cand_map: dict[int, RunSummary] = {}
    for pair_idx, path in schedule:
        summary = run_arm(path, pair_idx)
        if path == baseline:
            base_map[pair_idx] = summary
        else:
            cand_map[pair_idx] = summary
    base_runs = [base_map[i] for i in range(num_pairs)]
    cand_runs = [cand_map[i] for i in range(num_pairs)]
    verdict = evaluate_paired_gate(
        metric,
        base_runs,
        cand_runs,
        higher_is_better=higher_is_better,
        pilot_mode=pilot_mode,
    )
    return schedule, verdict


class _AsyncBidiStream(Protocol):
    async def write(self, msg: pb.session_pb2.ClientMessage) -> None: ...
    async def read(self) -> pb.session_pb2.ServerMessage: ...
    def cancel(self) -> bool: ...


def _make_burst_llm_response(client_id: int, tok: int, *, is_final: bool) -> LlmResponse:
    t_res = tllm.Result()
    t_res.is_final = is_final
    t_res.is_sequence_final = is_final
    t_res.output_token_ids = [[tok]]
    t_res.sequence_index = 0
    t_res.decoding_iter = 1
    t_res.finish_reasons = [
        tllm.FinishReason.END_ID if is_final else tllm.FinishReason.NOT_FINISHED
    ]
    py_res = PyResult(prompt_len=4, max_new_tokens=16, return_log_probs=False)
    llm_res = LlmResult(t_res, py_res, is_final=is_final)
    return LlmResponse(client_id, result=llm_res, client_id=client_id)


class _MultiStepFakeWorker:
    """Deterministic multi-token streaming fake worker for CPU perf harness dry-runs."""

    def __init__(self, tokens_per_req: int = 8) -> None:
        self.result_queue: object | None = None
        self.postproc_queues: object | None = None
        self.frontend_result_queues: object | None = None
        self.engine = None
        self.llm_args = None
        self.max_seq_len = 256
        self.vocab_size = 256
        self._lock = threading.Lock()
        self._next_cid = 1
        self._tokens_per_req = tokens_per_req

    def set_result_queue(self, queue: object) -> None:
        self.result_queue = queue

    def _get_next_client_id(self) -> int:
        with self._lock:
            self._next_cid += 1
            return self._next_cid

    def _pop_result(self, _cid: int) -> None:
        return None

    def abort_request(self, _cid: int) -> None:
        return None

    def submit(self, request: GenerationRequest) -> None:
        cid = int(request.id or 0)
        q = self.result_queue
        assert q is not None and hasattr(q, "put")
        for step in range(self._tokens_per_req):
            q.put(
                [
                    _make_burst_llm_response(
                        cid, 10 + step, is_final=(step == self._tokens_per_req - 1)
                    )
                ]
            )


def test_true_itl_catches_bursty_delivery_that_tpot_hides() -> None:
    """True token-timestamp ITL must expose P99 burst stalls even when mean TPOT is identical."""
    # Smooth stream: 10 tokens spaced uniformly by 10 ms -> TPOT = 10 ms, P99 ITL = 10 ms.
    smooth = RequestTrace(
        handle=1,
        submit_ns=0,
        token_arrival_ns=tuple((i + 1) * 10_000_000 for i in range(10)),
        output_tokens=tuple(range(10)),
    )
    # Bursty stream: 90 ms total span across 9 intervals (same TPOT = 10 ms!),
    # but one 82 ms stall followed by 8 x 1 ms burst -> P99 ITL > 75 ms!
    bursty_times = [10_000_000, 92_000_000] + [92_000_000 + k * 1_000_000 for k in range(1, 9)]
    bursty = RequestTrace(
        handle=2,
        submit_ns=0,
        token_arrival_ns=tuple(bursty_times),
        output_tokens=tuple(range(10)),
    )
    assert smooth.tpot_ms == pytest.approx(10.0)
    assert bursty.tpot_ms == pytest.approx(10.0)
    assert percentile(smooth.itl_samples_ms, 99.0) == pytest.approx(10.0)
    assert percentile(bursty.itl_samples_ms, 99.0) > 75.0


def test_paired_alternating_schedule_lcb_pilot_and_hard_veto() -> None:
    """Verify ABBA schedule, LCB pass/fail discrimination, 3-run pilot mode, and hard vetoes."""
    sched = build_alternating_schedule(3, PerfPath.A1_ZMQ_PROXY, PerfPath.B2_DIRECT_UDS)
    assert sched == [
        (0, PerfPath.A1_ZMQ_PROXY),
        (0, PerfPath.B2_DIRECT_UDS),
        (1, PerfPath.B2_DIRECT_UDS),
        (1, PerfPath.A1_ZMQ_PROXY),
        (2, PerfPath.A1_ZMQ_PROXY),
        (2, PerfPath.B2_DIRECT_UDS),
    ]

    def _make_summary(
        path: PerfPath, pair: int, itl_p99: float, *, mismatch: int = 0
    ) -> RunSummary:
        return RunSummary(
            path=path,
            pair_index=pair,
            ttft_p50_ms=5.0,
            ttft_p99_ms=8.0,
            itl_p50_ms=1.0,
            itl_p99_ms=itl_p99,
            tpot_mean_ms=1.0,
            throughput_tok_s=1000.0,
            resource=Rank0ResourceSample(
                cpu_time_ms=10.0, wall_time_ms=100.0, frames_emitted=50, rows_emitted=100
            ),
            output_mismatches=mismatch,
        )

    # Clear improvement passes zero-tolerance LCB >= 0.
    _, ok_verdict = run_paired_comparison(
        5,
        PerfPath.A2_CURRENT_2HOP,
        PerfPath.B2_DIRECT_UDS,
        lambda p, i: _make_summary(p, i, 2.0 if p == PerfPath.A2_CURRENT_2HOP else 1.4),
        metric="itl_p99_ms",
    )
    assert ok_verdict.passed and ok_verdict.lcb_improvement > 0.25

    # Small regression fails zero-tolerance LCB >= 0.
    _, reg_verdict = run_paired_comparison(
        5,
        PerfPath.A1_ZMQ_PROXY,
        PerfPath.B1_DIRECT_TCP,
        lambda p, i: _make_summary(p, i, 1.5 if p == PerfPath.A1_ZMQ_PROXY else 1.6),
        metric="itl_p99_ms",
    )
    assert not reg_verdict.passed and reg_verdict.lcb_improvement < 0.0

    # Output mismatch triggers hard veto even with massive latency win in 3-run pilot mode.
    _, veto_verdict = run_paired_comparison(
        3,
        PerfPath.A2_CURRENT_2HOP,
        PerfPath.B2_DIRECT_UDS,
        lambda p, i: _make_summary(
            p,
            i,
            5.0 if p == PerfPath.A2_CURRENT_2HOP else 1.0,
            mismatch=(1 if p == PerfPath.B2_DIRECT_UDS and i == 1 else 0),
        ),
        pilot_mode=True,
    )
    assert not veto_verdict.passed
    assert veto_verdict.pilot_mode is True
    assert any("output mismatches" in r for r in veto_verdict.hard_veto_reasons)


@pytest.mark.asyncio
async def test_live_direct_tcp_vs_uds_pilot_dry_run(
    native_mods: tuple[ModuleType, ModuleType],
) -> None:
    """Run a live 3-pair TCP vs UDS CPU pilot dry-run collecting real TTFT/ITL/TPOT/CPU metrics."""
    rm, sm = native_mods
    expected_seq = tuple(10 + i for i in range(6))

    async def _measure_endpoint(endpoint: str, path: PerfPath, pair_idx: int) -> RunSummary:
        base_threads = {t.name for t in threading.enumerate()}
        worker = _MultiStepFakeWorker(tokens_per_req=len(expected_seq))
        srv = DirectGrpcEngineServer(
            worker=cast(BaseWorker, worker),
            config=DirectGrpcServerConfig(endpoint=endpoint),
            ring_module=rm,
            service_module=sm,
        )
        srv.start()
        traces: list[RequestTrace] = []
        frames = 0
        rows = 0
        t_wall0 = time.perf_counter()
        t_cpu0 = time.process_time()
        try:
            async with grpc.aio.insecure_channel(srv.bound_address) as ch:
                stub = grpc_stubs.SessionServiceStub(ch)
                stream = cast(_AsyncBidiStream, stub.Stream())
                await stream.write(
                    pb.session_pb2.ClientMessage(
                        open=pb.session_pb2.SessionOpen(
                            version=pb.common_pb2.ProtocolVersion(major=1, minor=3),
                            frontend_label=path.value,
                        )
                    )
                )
                acc = await asyncio.wait_for(stream.read(), timeout=5.0)
                assert acc.WhichOneof("payload") == "accepted"

                for h in range(1, 5):
                    submit_ns = time.perf_counter_ns()
                    await stream.write(
                        pb.session_pb2.ClientMessage(
                            submit_batch=pb.session_pb2.SubmitBatch(
                                requests=[
                                    pb.request_pb2.Request(
                                        handle=h,
                                        prompt_tokens=[1, 2, 3, 4],
                                        streaming=True,
                                        stop=pb.request_pb2.StopParams(
                                            end_id=2, max_tokens=len(expected_seq)
                                        ),
                                    )
                                ]
                            )
                        )
                    )
                    arrivals: list[int] = []
                    toks: list[int] = []
                    done = False
                    while not done:
                        msg = await asyncio.wait_for(stream.read(), timeout=5.0)
                        if msg.WhichOneof("payload") != "frame":
                            continue
                        now_ns = time.perf_counter_ns()
                        frames += 1
                        decoded_rows = wire_codec.decode_frame(msg.frame)
                        rows += len(decoded_rows)
                        for row in decoded_rows:
                            if row.handle != h:
                                continue
                            for tok in row.tokens:
                                toks.append(int(tok))
                                arrivals.append(now_ns)
                            if row.finish != int(pb.common_pb2.FINISH_REASON_NOT_FINISHED):
                                done = True
                    traces.append(RequestTrace(h, submit_ns, tuple(arrivals), tuple(toks)))
                stream.cancel()
        finally:
            leaked_blobs = srv.blob_service.accounting_snapshot().blob_count
            srv.stop(grace_ms=500)
        wall_ms = (time.perf_counter() - t_wall0) * 1000.0
        cpu_ms = (time.process_time() - t_cpu0) * 1000.0
        leaked_threads = sum(
            1
            for t in threading.enumerate()
            if t.name not in base_threads and "direct-grpc" in t.name.lower()
        )
        return summarize_traces(
            path,
            pair_idx,
            traces,
            Rank0ResourceSample(cpu_ms, wall_ms, frames, rows),
            expected_tokens=[expected_seq] * len(traces),
            leaked_threads=leaked_threads,
            leaked_blobs=leaked_blobs,
        )

    with tempfile.TemporaryDirectory(prefix="tllm_perf_") as tmpdir:
        os.chmod(tmpdir, 0o700)
        tcp_runs: list[RunSummary] = []
        uds_runs: list[RunSummary] = []
        for pair_idx, path in build_alternating_schedule(
            3, PerfPath.B1_DIRECT_TCP, PerfPath.B2_DIRECT_UDS
        ):
            ep = (
                "127.0.0.1:0"
                if path == PerfPath.B1_DIRECT_TCP
                else f"unix://{Path(tmpdir) / f'p{pair_idx}.sock'}"
            )
            summary = await _measure_endpoint(ep, path, pair_idx)
            assert summary.output_mismatches == 0
            assert summary.leaked_threads == 0
            assert summary.leaked_blobs == 0
            assert summary.ttft_p50_ms >= 0.0
            assert summary.throughput_tok_s > 0.0
            assert summary.resource.avg_rows_per_frame >= 1.0
            (tcp_runs if path == PerfPath.B1_DIRECT_TCP else uds_runs).append(summary)
        assert len(tcp_runs) == 3 and len(uds_runs) == 3
