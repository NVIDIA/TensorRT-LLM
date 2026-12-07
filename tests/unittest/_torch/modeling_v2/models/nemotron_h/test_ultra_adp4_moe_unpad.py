# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Four-rank layout/transport and real Ultra expert checks for valid-row exchange.

The existing compact-MoE test supplies the same complete512-expert geometry,
binary-fraction local projections, checkpoint-format weights and unchanged
BF16 distribution band. This test introduces no alternative model client and
registers no CI entry before its local four-rank numerical gate has passed.
"""

import json
import os
import sys
from pathlib import Path

import pytest
import torch

__extra_import_path__ = ["../../comm"]
from _lockstep import Rank, parse_args, run_checks, spawn  # noqa: E402
from test_ultra_adp4_compact_moe import LATENT, _distribution, _input, _layer, _payloads, _timings  # noqa: E402

DEADLINE_S = 900
EXPERT_CASES = (
    ("one_prefill_decode", (8192, 5, 5, 5), None),
    ("one_prefill_dummy", (8192, 1, 1, 1), 2),
    ("two_prefills_dummy", (4096, 4096, 7, 1), 3),
)


def _check_host_predicates(rank, records):
    from tensorrt_llm._torch.modeling_v2.models.nemotron_h.adp_moe_layout import (
        AdpMoeLayout,
        make_adp_moe_layout,
    )

    for _, counts, _ in EXPERT_CASES:
        layout = make_adp_moe_layout(counts, 40)
        assert layout is not None and layout.counts == counts
        assert layout.max_rows == max(counts) and layout.total_rows == sum(counts)
    for counts in (
        (8192,) * 4,
        (240, 180, 12, 6),
        (239, 1, 1, 1),
        (8192, 8192, 8191, 1),
        (8193, 1, 1, 1),
        (16384, 5, 5, 5),
    ):
        assert make_adp_moe_layout(counts, 40) is None
    for counts in ((8192, 0, 1, 1), (8192, -1, 1, 1), (1, 1, 1), (True, 1, 1, 1)):
        with pytest.raises(ValueError, match="positive host integer"):
            make_adp_moe_layout(counts, 40)
    with pytest.raises(ValueError, match="max_num_requests"):
        make_adp_moe_layout((8192, 1, 1, 1), 0)
    # A CUDA scalar must be rejected by type without converting its value to a
    # Python integer; otherwise a helper could silently introduce a host sync.
    with pytest.raises(ValueError, match="positive host integer"):
        AdpMoeLayout((torch.tensor(1, device="cuda"), 1, 1, 1))
    records["host_predicates"] = dict(
        generation_and_balanced_path_unchanged=True, true_zero_rows_rejected=True
    )
    rank.barrier()


def _transport_payloads(rank, rows):
    row = torch.arange(rows, device="cuda", dtype=torch.int64).view(rows, 1)
    result = []
    for width, dtype, modulus in (
        (1024, torch.uint8, 251),
        (128, torch.uint8, 239),
        (22, torch.int32, 512),
        (22, torch.float32, 32),
    ):
        column = torch.arange(width, device="cuda", dtype=torch.int64).view(1, width)
        value = (row * 17 + column + rank * 31).remainder(modulus).to(dtype)
        if dtype == torch.float32:
            value.div_(32)
        result.append(value)
    return result


def _check_transport_and_restore(rank, records):
    from tensorrt_llm._torch.distributed import allgather
    from tensorrt_llm._torch.modeling_v2.catalog.comm.reducescatter import reducescatter
    from tensorrt_llm._torch.modeling_v2.models.nemotron_h.adp_moe_layout import (
        gather_compact_moe_payloads,
        make_adp_moe_layout,
        restore_padded_moe_partials,
    )

    cases = [case[1] for case in EXPERT_CASES]
    cases.extend(
        tuple((8192, 5, 5, 5)[(index - rotation) % 4] for index in range(4))
        for rotation in (1, 2, 3)
    )
    saved = []
    for counts in cases:
        layout = make_adp_moe_layout(counts, 40)
        assert layout is not None
        payloads = _transport_payloads(rank.rank, layout.max_rows)
        padded = allgather(payloads, rank.mapping, dim=0, sizes=None)
        compact = gather_compact_moe_payloads(payloads, layout, rank.mapping)
        for actual, old in zip(compact, padded, strict=True):
            expected = torch.cat(
                [
                    old[i * layout.max_rows : i * layout.max_rows + count]
                    for i, count in enumerate(counts)
                ],
                dim=0,
            )
            assert actual.shape == expected.shape and actual.dtype == expected.dtype
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        row = torch.arange(layout.total_rows, device="cuda", dtype=torch.float32).view(-1, 1)
        column = torch.arange(LATENT, device="cuda", dtype=torch.float32).view(1, -1)
        partial = (row.remainder(16) / 4 + column.remainder(8) / 64 + rank.rank / 8).to(
            torch.bfloat16
        )
        restored = restore_padded_moe_partials(partial, layout)
        expected = torch.zeros((4 * layout.max_rows, LATENT), dtype=torch.bfloat16, device="cuda")
        start = 0
        for owner, count in enumerate(counts):
            expected[owner * layout.max_rows : owner * layout.max_rows + count].copy_(
                partial[start : start + count]
            )
            start += count
        torch.testing.assert_close(restored, expected, rtol=0, atol=0)
        old_result = reducescatter(expected, None, list(range(4)))[: counts[rank.rank]]
        new_result = reducescatter(restored, None, list(range(4)))[: counts[rank.rank]]
        torch.testing.assert_close(new_result, old_result, rtol=0, atol=0)
        saved.append(
            dict(
                counts=counts,
                four_payloads_bit_exact=True,
                restored_layout_and_valid_reduce_scatter_bit_exact=True,
            )
        )
        rank.barrier()
    records["transport_restore"] = rank.comm.allgather(saved)


def _check_real_experts(rank, records):
    from tensorrt_llm._torch.modeling_v2.models.nemotron_h.adp_moe_layout import (
        gather_compact_moe_payloads,
        make_adp_moe_layout,
    )

    modeling, layer, dims = _layer(rank.rank)
    checks, timing_calls = [], []
    for name, counts, dummy in EXPERT_CASES:
        layout = make_adp_moe_layout(counts, 40)
        assert layout is not None
        value = _input(rank.rank, counts[rank.rank], 19817, dummy)
        padded = torch.nn.functional.pad(value, (0, 0, 0, layout.max_rows - value.shape[0]))
        local_payloads = _payloads(modeling, layer, dims, padded)
        old_payloads = modeling.allgather_payloads(local_payloads, rank.mapping, dim=0, sizes=None)
        new_payloads = gather_compact_moe_payloads(local_payloads, layout, rank.mapping)
        for new, old in zip(new_payloads, old_payloads, strict=True):
            expected = torch.cat(
                [
                    old[i * layout.max_rows : i * layout.max_rows + count]
                    for i, count in enumerate(counts)
                ],
                dim=0,
            )
            torch.testing.assert_close(new, expected, rtol=0, atol=0)

        def call(selected, padded=padded, count=counts[rank.rank]):
            partial = modeling._compact_routed_experts(
                layer, padded, dims, rank.mapping, layout=selected
            )
            return modeling.reducescatter(partial, None, list(range(4)))[:count]

        old, new = call(None), call(layout)
        metrics = _distribution(new, old)
        if rank.rank == dummy:
            assert torch.count_nonzero(new).item() == 0, (
                "engine-dummy rows retained nonzero expert output"
            )
        else:
            assert torch.count_nonzero(old).item() > 0 and torch.count_nonzero(new).item() > 0
            with pytest.raises(AssertionError):
                _distribution(torch.zeros_like(new), old)
        checks.append(
            dict(
                name=name,
                counts=counts,
                dummy_rank=dummy,
                errors=rank.comm.allgather(metrics),
                unchanged_local_payloads_exact=True,
            )
        )
        timing_calls.append(
            (name, lambda call=call: call(None), lambda call=call, layout=layout: call(layout))
        )
        rank.barrier()
    # Timing is diagnostic and starts only after every full-expert numerical
    # case has passed on every rank. It is not a whole-model or TTFT result.
    timings = {}
    for name, old_call, new_call in timing_calls:
        timings[name] = {
            "old_padded": _timings(rank, old_call),
            "compact_valid": _timings(rank, new_call),
        }
    records["real_experts"] = checks
    records["expert_call_timings_diagnostic_only"] = timings


def _rank_main(args):
    rank = Rank(args)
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
        records = {}
        status = run_checks(
            rank,
            [
                lambda: _check_host_predicates(rank, records),
                lambda: _check_transport_and_restore(rank, records),
                lambda: _check_real_experts(rank, records),
            ],
        )
        if rank.rank == 0:
            output = Path(os.environ.get("ULTRA_UNPAD_PROBE_OUTPUT", "unpad-moe.json"))
            output.write_text(json.dumps(records, indent=2) + "\n")
            print("ULTRA_UNPAD_MOE_PROBE_DONE", str(output), flush=True)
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
def test_ultra_moe_unpad_four_ranks():
    spawn(__file__, parse_args(["--world-size", "4"]), DEADLINE_S)


if __name__ == "__main__":
    options = parse_args(sys.argv[1:])
    if options.rank_worker:
        _rank_main(options)
    else:
        spawn(__file__, options, DEADLINE_S)
