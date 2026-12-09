# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Four-rank Ultra compact MoE exchange, numerical controls and CUDA Graph replay.

This four-rank test uses complete Ultra expert matrices and real native
collectives. It guards preprocessing before dispatch, linear scale transport,
rank ordering, dummy rows and graph replay.
The dense BF16 projection operands are small binary fractions, so their FP32
accumulation is exact regardless of GEMM row count. Model-level accuracy with
arbitrary checkpoint projections is a separate GSM8K measurement.
"""

import json
import math
import os
import statistics
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

__extra_import_path__ = ["."]
from _moe_lockstep import lockstep  # noqa: E402

DEADLINE_S = 600
HIDDEN, LATENT, INTERMEDIATE, EXPERTS, LOCAL_EXPERTS, TOP_K = 8192, 2048, 5120, 512, 128, 22
CASES = (
    ("balanced_decode", (40, 40, 40, 40), None),
    ("ragged_dummy", (17, 1, 1, 9), 2),
    ("prefill", (2048, 2048, 2048, 2048), None),
)


def _layer(rank):
    from tensorrt_llm._torch.modeling_v2.models.nemotron_h.nemotron3_ultra_nvfp4__sm_100__dep4 import (
        modeling,
        weights,
    )

    shared = torch.Generator(device="cuda").manual_seed(81723)
    gate = (
        torch.randint(-2, 3, (EXPERTS, HIDDEN), generator=shared, device="cuda")
        .to(torch.bfloat16)
        .div_(128)
    )
    latent = (
        torch.randint(-2, 3, (LATENT, HIDDEN), generator=shared, device="cuda")
        .to(torch.bfloat16)
        .div_(64)
    )
    generator = torch.Generator(device="cuda").manual_seed(12345 + rank)
    up = torch.randint(
        0,
        256,
        (LOCAL_EXPERTS, INTERMEDIATE, LATENT // 2),
        dtype=torch.uint8,
        device="cuda",
        generator=generator,
    )
    down = torch.randint(
        0,
        256,
        (LOCAL_EXPERTS, LATENT, INTERMEDIATE // 2),
        dtype=torch.uint8,
        device="cuda",
        generator=generator,
    )

    def scales(rows, columns):
        exponents = torch.randint(
            -3, 0, (LOCAL_EXPERTS, rows, columns), generator=generator, device="cuda"
        )
        linear = torch.exp2(exponents.float()).to(torch.float8_e4m3fn)
        core = SimpleNamespace(moe_backend="CUTEDSL")
        return torch.stack([weights._expert_s(value, core) for value in linear])

    index = torch.arange(LOCAL_EXPERTS, device="cuda")
    unused = torch.empty(0, device="cuda", dtype=torch.bfloat16)
    layer = modeling._Moe(
        gate=gate.t(),
        gate_bias=torch.arange(EXPERTS, device="cuda", dtype=torch.float32) / 65536,
        fc1_lat=latent.t(),
        fc2_lat=unused,
        sh_up=unused,
        sh_up_is=unused,
        sh_up_ws=unused,
        sh_down=unused,
        sh_down_is=unused,
        sh_down_ws=unused,
        fc1_w=up,
        fc1_s=scales(INTERMEDIATE, LATENT // 16),
        fc2_w=down,
        fc2_s=scales(LATENT, INTERMEDIATE // 16),
        x_global_scale=torch.tensor([137.0], dtype=torch.float32, device="cuda"),
        out1_scale=torch.full((LOCAL_EXPERTS,), 137.0, device="cuda"),
        out1_gate_scale=(torch.exp2((index % 3).float()) / (137.0 * 128)).contiguous(),
        out2_scale=(torch.exp2(((index + 1) % 3).float()) / (137.0 * 64)).contiguous(),
    )
    dims = SimpleNamespace(
        top_k=TOP_K,
        routed_scale=5.0,
        num_experts=EXPERTS,
        moe_inter=INTERMEDIATE,
        expert_offset=rank * LOCAL_EXPERTS,
        local_experts=LOCAL_EXPERTS,
    )
    return modeling, layer, dims


def _input(rank, rows, seed, dummy):
    generator = torch.Generator(device="cuda").manual_seed(seed + rank * 977)
    value = (
        torch.randint(-4, 5, (rows, HIDDEN), generator=generator, device="cuda")
        .to(torch.bfloat16)
        .div_(8)
    )
    if rank == dummy:
        value.zero_()
    return value


def _bf16_payloads(modeling, layer, dims, value):
    logits = modeling.cublas_mm(value, layer.gate, out_dtype=torch.float32)
    weights, ids = modeling.noaux_tc_op(
        logits, layer.gate_bias, 1, 1, dims.top_k, dims.routed_scale
    )
    latent = modeling.cublas_mm(value, layer.fc1_lat)
    return [latent, ids.to(torch.int32), weights.to(torch.float32)]


def _payloads(modeling, layer, dims, value):
    latent, ids, weights = _bf16_payloads(modeling, layer, dims, value)
    quantized, scales = modeling.fp4_quantize(latent, layer.x_global_scale, 16, False, False)
    return [
        quantized.view(torch.uint8),
        scales.view(torch.uint8).reshape(value.shape[0], LATENT // 16),
        ids.to(torch.int32),
        weights.to(torch.float32),
    ]


def _distribution(actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype == torch.bfloat16
    assert bool(torch.isfinite(actual).all()) and bool(torch.isfinite(expected).all())
    a, b = actual.float(), expected.float()
    if torch.count_nonzero(b).item() == 0:
        assert torch.count_nonzero(a).item() == 0
        return dict(relative_l2=0.0, cosine=1.0, normalized_error_p99=0.0)
    difference = a - b
    relative_l2 = (
        difference.square().mean().sqrt() / b.square().mean().sqrt().clamp_min(1e-20)
    ).item()
    cosine = torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0).item()
    normalized = difference.abs() / b.abs().amax(-1, keepdim=True).clamp_min(1e-20)
    p99 = torch.quantile(normalized.flatten(), 0.99).item()
    # Same two-GEMM distribution band as the separately certified native
    # CuteDSL experts: two BF16 ulps relative RMS, sixteen for row-normalized P99.
    assert relative_l2 <= 2 * 2**-8, (relative_l2, cosine, p99)
    assert cosine >= math.sqrt(1 - (2 * 2**-8) ** 2), (relative_l2, cosine, p99)
    assert p99 <= 16 * 2**-8, (relative_l2, cosine, p99)
    return dict(relative_l2=relative_l2, cosine=cosine, normalized_error_p99=p99)


def _calls(rank, modeling, layer, dims, value, counts):
    pad = max(counts) - value.shape[0]

    def padded():
        return torch.nn.functional.pad(value, (0, 0, 0, pad)) if pad else value

    def reduce(partial):
        return modeling.reducescatter(partial, None, list(range(rank.world)))[: value.shape[0]]

    def baseline():
        gathered = modeling.allgather(padded().contiguous(), None, list(range(rank.world)))
        return reduce(modeling._routed_experts(layer, gathered, dims, "CUTEDSL"))

    def compact():
        return reduce(modeling._compact_routed_experts(layer, padded(), dims, rank.mapping))

    return padded, baseline, compact


def _timings(rank, call):
    samples = []
    for _ in range(5):
        rank.barrier()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        output = call()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
        assert output.shape[-1] == LATENT
    medians = rank.comm.allgather(statistics.median(samples))
    return dict(per_rank_median_ms=medians, max_rank_median_ms=max(medians))


def _check_cases(rank, modeling, layer, dims, records):
    for name, counts, dummy in CASES:
        value = _input(rank.rank, counts[rank.rank], 97001, dummy)
        padded, baseline, compact = _calls(rank, modeling, layer, dims, value, counts)
        rank.barrier()
        # Transport has a zero-error contract. The independent full-hidden
        # path computes the reference before the real grouped payload exchange.
        hidden = modeling.allgather(padded().contiguous(), None, list(range(rank.world)))
        expected_payloads = _payloads(modeling, layer, dims, hidden)
        gathered_payloads = modeling.allgather_payloads(
            _payloads(modeling, layer, dims, padded()), rank.mapping, dim=0, sizes=None
        )
        for actual, expected in zip(gathered_payloads, expected_payloads, strict=True):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        # MTP keeps its latent BF16, with the same int32 ids and FP32 weights.
        expected_mtp = _bf16_payloads(modeling, layer, dims, hidden)
        gathered_mtp = modeling.allgather_payloads(
            _bf16_payloads(modeling, layer, dims, padded()), rank.mapping, dim=0, sizes=None
        )
        for actual, expected in zip(gathered_mtp, expected_mtp, strict=True):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        del expected_mtp, gathered_mtp
        for call in (baseline, compact):
            for _ in range(2):
                call()
            rank.barrier()
        expected, actual = baseline(), compact()
        metrics = _distribution(actual, expected)
        if rank.rank == dummy:
            assert torch.count_nonzero(actual).item() == 0, "dummy rank returned nonzero rows"
        else:
            assert torch.count_nonzero(actual).item() > 0, "nonempty test returned no signal"
        error_per_rank = rank.comm.allgather(metrics)
        timing = {"full_hidden": _timings(rank, baseline), "compact": _timings(rank, compact)}
        record = dict(
            counts=counts,
            dummy_rank=dummy,
            errors=error_per_rank,
            timing=timing,
            bf16_mtp_transport_exact=True,
        )
        records[name] = record
        if rank.rank == 0:
            print("ULTRA_COMPACT_CASE", name, json.dumps(record), flush=True)
        del hidden, expected_payloads, gathered_payloads, expected, actual
        rank.barrier()


def _check_decode_timings(rank, modeling, layer, dims, records):
    timings = {}
    for rows in (10, 60):
        counts = (rows,) * rank.world
        value = _input(rank.rank, rows, 97451, None)
        _, baseline, compact = _calls(rank, modeling, layer, dims, value, counts)
        for call in (baseline, compact):
            for _ in range(2):
                call()
            rank.barrier()
        timings[str(rows)] = {
            "full_hidden": _timings(rank, baseline),
            "compact": _timings(rank, compact),
        }
        # Keep the nonzero random inputs unchanged for both captures. The
        # zero-input replay control below intentionally routes differently.
        captures = []
        for label, call in (("full_hidden", baseline), ("compact", compact)):
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(2):
                    call()
            torch.cuda.current_stream().wait_stream(side)
            rank.barrier()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                output = call()
            captures.append((label, graph, output))
            rank.barrier()
        graph_timings = {}
        for label, graph, output in captures:
            for _ in range(2):
                graph.replay()
            rank.barrier()

            def replay():
                graph.replay()
                return output

            graph_timings[label] = _timings(rank, replay)
        timings[str(rows)]["graph"] = graph_timings
        if rank.rank == 0:
            print("ULTRA_COMPACT_DECODE_TIMING", rows, json.dumps(timings[str(rows)]), flush=True)
    records["decode_timings"] = timings


def _check_graph(rank, modeling, layer, dims, records):
    counts, dummy = (17, 1, 1, 9), 2
    value = _input(rank.rank, counts[rank.rank], 97123, dummy)
    _, baseline, compact = _calls(rank, modeling, layer, dims, value, counts)
    graphs, outputs = [], []
    for call in (baseline, compact):
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):
                call()
        torch.cuda.current_stream().wait_stream(side)
        rank.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = call()
        graphs.append(graph)
        outputs.append(output)
        rank.barrier()
    original = None
    errors = []
    for seed in (97123, 98123, None):
        if seed is None:
            value.zero_()
        else:
            value.copy_(_input(rank.rank, counts[rank.rank], seed, dummy))
        for graph in graphs:
            graph.replay()
        rank.barrier()
        errors.append(_distribution(outputs[1], outputs[0]))
        if seed is None or rank.rank == dummy:
            assert torch.count_nonzero(outputs[1]).item() == 0, "graph retained old token data"
        elif original is None:
            original = outputs[1].clone()
        else:
            assert not torch.equal(outputs[1], original), "new graph input did not change output"
    records["graph"] = rank.comm.allgather(errors)
    if rank.rank == 0:
        print("ULTRA_COMPACT_GRAPH", json.dumps(records["graph"]), flush=True)
    rank.barrier()


def _check_calibration_guard(rank, records):
    from tensorrt_llm._torch.modeling_v2.models.nemotron_h.nemotron3_ultra_nvfp4__sm_100__dep4 import (
        weights,
    )
    from tensorrt_llm._torch.models.checkpoints.hf.rank_striped_read_ahead import coordinate_error

    core = SimpleNamespace(
        dims=SimpleNamespace(attn_layers=[], moe_layers=[0]),
        w={
            "l0_ex_fc1_is": torch.ones(LOCAL_EXPERTS, device="cuda"),
            "l0_ex_fc2_is": torch.ones(LOCAL_EXPERTS, device="cuda"),
        },
        unpad_prefill_moe=False,
        model_config=SimpleNamespace(mapping=rank.mapping),
    )
    if rank.rank == 1:
        core.w["l0_ex_fc1_is"][0] = 2
    local_error = None
    try:
        weights.MODEL_WEIGHTS._check_loaded(core, core.dims)
    except AssertionError as exc:
        local_error = exc
    error = coordinate_error(rank.comm, "materialization", local_error)
    assert error is not None and "Rank 1" in str(error) and "differs across experts" in str(error)

    core.w["l0_ex_fc1_is"].fill_(1)
    weights.MODEL_WEIGHTS._check_loaded(core, core.dims)
    assert weights.MODEL_WEIGHTS.can_exchange_quantized_inputs(core)
    if rank.rank == 1:
        core.w["l0_ex_fc1_is"].fill_(2)
    with patch.dict(os.environ):
        os.environ.pop("TRTLLM_ULTRA_ADP4_COMPACT_MOE", None)
        assert not weights.MODEL_WEIGHTS.can_exchange_quantized_inputs(core)
        core.unpad_prefill_moe = True
        with pytest.raises(ValueError, match="across all expert-parallel ranks"):
            weights.MODEL_WEIGHTS.can_exchange_quantized_inputs(core)
        core.unpad_prefill_moe = False
        os.environ["TRTLLM_ULTRA_ADP4_COMPACT_MOE"] = "1"
        with pytest.raises(ValueError, match="across all expert-parallel ranks"):
            weights.MODEL_WEIGHTS.can_exchange_quantized_inputs(core)
    records["calibration_guard"] = rank.comm.allgather(True)
    assert records["calibration_guard"] == [True] * rank.world
    rank.barrier()


def _rank_main(args):
    rank = lockstep.Rank(args)
    try:
        from tensorrt_llm.mapping import Mapping

        assert rank.world == 4 and torch.cuda.get_device_capability() == (10, 0)
        assert rank.comm.allgather(torch.cuda.current_device()) == [0, 1, 2, 3]
        rank.mapping = Mapping(
            world_size=4,
            rank=rank.rank,
            gpus_per_node=4,
            tp_size=4,
            moe_ep_size=4,
            enable_attention_dp=True,
        )
        modeling, layer, dims = _layer(rank.rank)
        records = {}
        status = lockstep.run_checks(
            rank,
            [
                lambda: _check_calibration_guard(rank, records),
                lambda: _check_cases(rank, modeling, layer, dims, records),
                lambda: _check_decode_timings(rank, modeling, layer, dims, records),
                lambda: _check_graph(rank, modeling, layer, dims, records),
            ],
        )
        if rank.rank == 0:
            output = Path(os.environ.get("ULTRA_COMPACT_PROBE_OUTPUT", "compact-moe.json"))
            output.write_text(json.dumps(records, indent=2) + "\n")
            print("ULTRA_COMPACT_MOE_PROBE_DONE", str(output), flush=True)
        rank.barrier()
        sys.stdout.flush()
        sys.stderr.flush()
        rank.MPI.Finalize()
        os._exit(status)
    except BaseException:
        import traceback

        traceback.print_exc()
        sys.stderr.flush()
        rank.comm.Abort(1)


@pytest.mark.large
def test_ultra_compact_moe_four_ranks():
    lockstep.spawn(__file__, lockstep.parse_args(["--world-size", "4"]), DEADLINE_S)


if __name__ == "__main__":
    options = lockstep.parse_args(sys.argv[1:])
    if options.rank_worker:
        _rank_main(options)
    else:
        lockstep.spawn(__file__, options, DEADLINE_S)
