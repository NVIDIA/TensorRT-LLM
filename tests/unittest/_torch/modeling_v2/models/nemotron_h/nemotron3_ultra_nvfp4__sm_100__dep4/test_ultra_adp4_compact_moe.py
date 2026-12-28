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
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

__extra_import_path__ = ["."]
from _moe_lockstep import launch_four, lockstep  # noqa: E402

DEADLINE_S = 600
HIDDEN, LATENT, INTERMEDIATE, EXPERTS, LOCAL_EXPERTS, TOP_K = 8192, 2048, 5120, 512, 128, 22
CASES = (
    ("balanced_decode", (40, 40, 40, 40), None),
    ("ragged_dummy", (17, 1, 1, 9), 2),
    ("prefill", (2048, 2048, 2048, 2048), None),
)


def _layer(rank, backend="CUTEDSL"):
    from tensorrt_llm._torch.modeling_v2.models.nemotron_h.nemotron3_ultra_nvfp4__sm_100__dep4 import (
        layers as modeling,
    )
    from tensorrt_llm._torch.modeling_v2.models.nemotron_h.nemotron3_ultra_nvfp4__sm_100__dep4 import (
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

    core = SimpleNamespace(moe_backend=backend)
    if backend == "TRTLLM":
        up = torch.stack([weights._expert_w(value, core) for value in up])
        down = torch.stack([weights._expert_w(value, core) for value in down])

    def scales(rows, columns):
        exponents = torch.randint(
            -3, 0, (LOCAL_EXPERTS, rows, columns), generator=generator, device="cuda"
        )
        linear = torch.exp2(exponents.float()).to(torch.float8_e4m3fn)
        packed = torch.stack([weights._expert_s(value, core) for value in linear])
        return packed.view(torch.float8_e4m3fn)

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
    from tensorrt_llm._torch.modeling_v2.catalog.comm.allgather import allgather
    from tensorrt_llm._torch.modeling_v2.catalog.comm.reducescatter import reducescatter

    pad, padding = modeling._dp_padding(
        SimpleNamespace(all_rank_num_tokens=counts), value.shape[0], rank.rank, True, value.device
    )

    def padded():
        return torch.nn.functional.pad(value, (0, 0, 0, pad)) if pad else value

    def reduce(partial):
        return reducescatter(partial, None, list(range(rank.world)))[: value.shape[0]]

    def baseline():
        gathered = allgather(padded().contiguous(), None, list(range(rank.world)))
        return reduce(modeling._routed_experts(layer, gathered, dims, "CUTEDSL"))

    def compact():
        return reduce(
            modeling._compact_routed_experts(layer, padded(), dims, rank.mapping, padding=padding)
        )

    return padded, baseline, compact


def _check_gen_exchange(rank, records):
    """Compare the actual ADP collectives with locally reconstructed inputs and MPI sums."""
    from tensorrt_llm._torch.modeling_v2.catalog.comm.allgather import allgather
    from tensorrt_llm._torch.modeling_v2.catalog.comm.reducescatter import reducescatter

    modeling, layer, dims = _layer(rank.rank, "TRTLLM")
    group = list(range(rank.world))
    rows = 2
    inputs = [_input(i, rows, 1793, None) for i in group]
    gathered = allgather(inputs[rank.rank], None, group)
    torch.testing.assert_close(gathered, torch.cat(inputs), rtol=0, atol=0)
    partial = modeling._routed_experts(layer, gathered, dims, "TRTLLM")
    # Every rank routes the same gathered rows, including the remote padding.
    local = torch.tensor([False, rank.rank == 2], device="cuda")
    padding = allgather(local, None, group)
    masked = modeling._routed_experts(layer, gathered, dims, "TRTLLM", padding=padding)
    assert torch.count_nonzero(masked[padding]).item() == 0
    _distribution(masked[~padding], partial[~padding])
    actual = reducescatter(partial, None, group)
    # Sum the independent expert windows in FP32 and take the owning rank's rows.
    windows = rank.comm.allgather(partial.float().cpu().numpy())
    expected = torch.from_numpy(sum(windows)).cuda().bfloat16().chunk(rank.world)[rank.rank]
    assert torch.count_nonzero(expected).item() > 0
    records["gen_exchange"] = rank.comm.allgather(_distribution(actual, expected))
    rank.barrier()


def _check_cases(rank, modeling, layer, dims, records):
    from tensorrt_llm._torch.modeling_v2.catalog.comm.allgather import allgather

    for name, counts, dummy in CASES:
        value = _input(rank.rank, counts[rank.rank], 97001, dummy)
        padded, baseline, compact = _calls(rank, modeling, layer, dims, value, counts)
        rank.barrier()
        # Transport has a zero-error contract. The independent full-hidden
        # path computes the reference before the real grouped payload exchange.
        hidden = allgather(padded().contiguous(), None, list(range(rank.world)))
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
        record = dict(
            counts=counts,
            dummy_rank=dummy,
            errors=error_per_rank,
            bf16_mtp_transport_exact=True,
        )
        records[name] = record
        if rank.rank == 0:
            print("ULTRA_COMPACT_CASE", name, json.dumps(record), flush=True)
        del hidden, expected_payloads, gathered_payloads, expected, actual
        rank.barrier()


def _check_graph(rank, modeling, layer, dims, records):
    from tensorrt_llm._torch.modeling_v2.catalog.comm.allgather import allgather
    from tensorrt_llm._torch.modeling_v2.catalog.comm.reducescatter import reducescatter

    # Capture an exact bucket. Replays change live rows independently on the
    # four ranks, leaving real, nonzero activations behind the padding mask.
    rows = 17
    group = list(range(rank.world))
    value = _input(rank.rank, rows, 97123, None)
    padding = torch.zeros(rows, dtype=torch.bool, device="cuda")

    def baseline():
        live = value.masked_fill(padding[:, None], 0)
        gathered = allgather(live, None, group)
        return reducescatter(
            modeling._routed_experts(layer, gathered, dims, "CUTEDSL"), None, group
        )

    def compact():
        # Force several FC2 output slices, including a short final slice.
        partial = modeling._compact_routed_experts(
            layer, value, dims, rank.mapping, token_cap=32, padding=padding
        )
        return reducescatter(partial, None, group)

    def noncompact():
        mask = allgather(padding, None, group)
        gathered = allgather(value, None, group)
        partial = modeling._routed_experts(
            layer, gathered, dims, "CUTEDSL", token_cap=32, padding=mask
        )
        return reducescatter(partial, None, group)

    graphs, outputs = [], []
    for call in (baseline, compact, noncompact):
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
    errors = []
    for seed, counts in enumerate(((17, 17, 17, 17), (17, 1, 0, 9), (0, 0, 0, 0), (3, 15, 8, 0))):
        active = counts[rank.rank]
        value.copy_(_input(rank.rank, rows, 97123 + seed, None))
        padding[:active].fill_(False)
        padding[active:].fill_(True)
        for graph in graphs:
            graph.replay()
        rank.barrier()
        for actual in outputs[1:]:
            assert torch.count_nonzero(actual[active:]).item() == 0, "graph kept padded rows"
            if active:
                assert torch.count_nonzero(actual[:active]).item() > 0
            errors.append(_distribution(actual, outputs[0]))
    records["graph"] = rank.comm.allgather(errors)
    if rank.rank == 0:
        print("ULTRA_COMPACT_GRAPH", json.dumps(records["graph"]), flush=True)
    rank.barrier()


def _check_calibration_guard(rank, records):
    from tensorrt_llm._torch.modeling_v2.models.nemotron_h.nemotron3_ultra_nvfp4__sm_100__dep4 import (
        weights,
    )

    core = SimpleNamespace(
        dims=SimpleNamespace(attn_layers=[], moe_layers=[0]),
        w={
            "l0_ex_fc1_is": torch.ones(LOCAL_EXPERTS, device="cuda"),
            "l0_ex_fc2_is": torch.ones(LOCAL_EXPERTS, device="cuda"),
        },
        compact_moe=True,
        compact_required=False,
        model_config=SimpleNamespace(mapping=rank.mapping),
    )
    if rank.rank == 1:
        core.w["l0_ex_fc1_is"][0] = 2
    with pytest.raises(ValueError, match="Rank 1.*differs across experts"):
        weights.MODEL_WEIGHTS.can_exchange_quantized_inputs(core)
    core.w["l0_ex_fc1_is"].fill_(1)
    assert weights.MODEL_WEIGHTS.can_exchange_quantized_inputs(core)
    if rank.rank == 1:
        core.w["l0_ex_fc1_is"].fill_(2)
    assert not weights.MODEL_WEIGHTS.can_exchange_quantized_inputs(core)
    forced = SimpleNamespace(**(vars(core) | {"compact_required": True}))
    with pytest.raises(ValueError, match="across all expert-parallel ranks"):
        weights.MODEL_WEIGHTS.can_exchange_quantized_inputs(forced)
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
                lambda: _check_gen_exchange(rank, records),
                lambda: _check_cases(rank, modeling, layer, dims, records),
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
def test_ultra_compact_moe_four_ranks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    if torch.cuda.device_count() < 4 or any(
        torch.cuda.get_device_capability(i) != (10, 0) for i in range(4)
    ):
        pytest.skip("requires four visible SM100 GPUs")
    monkeypatch.setenv("ULTRA_COMPACT_PROBE_OUTPUT", str(tmp_path / "compact-moe.json"))
    launch_four(__file__, lockstep.parse_args([]))


if __name__ == "__main__":
    options = lockstep.parse_args(sys.argv[1:])
    if options.world_size not in (None, 4):
        raise ValueError("Ultra needs exactly four MPI ranks")
    if options.rank_worker:
        _rank_main(options)
    elif "--launch-child" in sys.argv:
        lockstep.spawn(__file__, options, DEADLINE_S)
    else:
        launch_four(__file__, options)
