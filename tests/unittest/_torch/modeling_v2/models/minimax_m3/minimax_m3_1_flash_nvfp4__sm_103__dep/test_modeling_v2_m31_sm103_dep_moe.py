# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MoE / norm / dense GEMM pieces of the MiniMax-M3.1 sm_103 DEP target that need no GPU: the decode GEMM tactic
table and its low-M fallback, the MegaMoE bucket ladder each MoE layer takes, and the MXFP8 hand-off contract.
CPU only."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget

try:
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__dep import (  # noqa: E501
        gemm_pins,
        handoff,
        megamoe,
    )
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__dep.limits import (  # noqa: E501
        DepLimits,
    )
except NoTarget as exc:
    pytest.skip(str(exc), allow_module_level=True)

from tensorrt_llm._torch.moe.fused_moe.mega_moe.mega_moe_cute_dsl import (  # noqa: E402
    TrtllmCutedslMegaMoeNvfp4Impl,
)

pytestmark = pytest.mark.cpu_only

# The main model's decode MXFP8 GEMMs (N, K): qkv, o, shared gate_up / down, dense gate_up / down.
MAIN_SHAPES = [(9856, 6144), (6144, 8192), (6144, 6144), (6144, 3072), (24576, 6144), (6144, 12288)]


@pytest.mark.parametrize("n, k", MAIN_SHAPES)
def test_table_covers_every_decode_row_count_of_the_main_shapes(n, k):
    for m in range(1, 257):
        entry = gemm_pins.entry_for(m, n, k)
        assert entry == gemm_pins.HEUR or (isinstance(entry, tuple) and entry[-1] == 1), (m, entry)
    assert gemm_pins.entry_for(257, n, k) is None


def test_every_table_tactic_keeps_the_full_k_reduction_in_one_cta():
    for entry in gemm_pins.TACTICS.values():
        assert entry == gemm_pins.HEUR or entry[4] == 1


@pytest.mark.parametrize(
    "m, expected", [(8, 8), (9, 16), (64, 64), (65, 128), (176, 256), (256, 256)]
)
def test_bucket_is_the_next_power_of_two(m, expected):
    assert gemm_pins.bucket(m) == expected


@pytest.mark.parametrize(
    "m, n, sms, expected",
    [
        (32, 4096, 152, None),
        (33, 4096, 152, ((256, 64), (2, 1), True, False, 1)),
        (176, 4096, 152, ((256, 64), (2, 1), True, False, 1)),
        (176, 9856, 152, None),
        (100, 9856, 152, ((256, 128), (2, 1), True, False, 1)),
        (257, 4096, 152, None),
    ],
)
def test_low_m_tactic_fits_the_token_tiles_in_one_wave(m, n, sms, expected):
    assert gemm_pins.lowm_candidate(m, n, sms) == expected


def test_offer_is_taken_only_by_the_offered_tensor():
    module = SimpleNamespace()
    x = torch.zeros(4, 8)
    q8 = torch.zeros(4, 8)
    sf = torch.zeros(16, dtype=torch.uint8)
    handoff.offer(module, x, q8, sf)
    assert handoff.take(module, x.clone()) is None
    assert handoff.take(module, x) is None, "a miss drops the offer"
    handoff.offer(module, x, q8, sf)
    taken = handoff.take(module, x)
    assert taken[0].shape == (4, 8) and taken[1] is sf
    handoff.offer(module, x, q8, sf)
    handoff.withdraw(module)
    assert handoff.take(module, x) is None


@pytest.fixture
def kernel_installed(monkeypatch):
    """The ladder runs only after the target installed its MegaMoE kernel; these tests check the ladder alone."""
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__dep import (  # noqa: E501
        megamoe_kernel,
    )

    monkeypatch.setattr(megamoe_kernel, "kernel_class_installed", lambda: True)


def _megamoe_backend(cap, weights_created=False):
    backend = object.__new__(TrtllmCutedslMegaMoeNvfp4Impl)
    backend.__dict__.update(
        _maxt_buckets=[cap], _weights_created=weights_created, ep_size=16, _symm_providers={}
    )
    return backend


def _moe_layer(backend):
    return SimpleNamespace(
        block_sparse_moe=SimpleNamespace(experts=SimpleNamespace(backend=backend))
    )


@pytest.mark.parametrize(
    "cap, ladder",
    [
        (64, [16, 32, 48, 64]),
        (96, [16, 32, 48, 64, 80, 96]),
        (112, [16, 32, 48, 64, 80, 96, 112]),
        (176, [16, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176]),
    ],
    ids=["mbs8", "mbs12", "mbs14", "mbs22"],
)
def test_every_megamoe_layer_takes_the_decode_ladder(cap, ladder, kernel_installed):
    limits = DepLimits(
        max_batch_size=cap // 8, max_draft_len=7, max_num_tokens=8192, moe_max_num_tokens=cap
    )
    backends = [_megamoe_backend(cap) for _ in range(3)]
    layers = [_moe_layer(b) for b in backends] + [SimpleNamespace(block_sparse_moe=None)]
    assert megamoe.apply_rungs(layers, limits) == 3
    assert all(b._maxt_buckets == ladder for b in backends)


def test_ladder_of_a_layer_with_buffers_rebuilds_them(kernel_installed):
    backend = _megamoe_backend(64, weights_created=True)
    backend._symm_providers = {64: object()}
    calls = []
    backend.__dict__["_alloc_symm_provider"] = lambda: calls.append(list(backend._maxt_buckets))
    limits = DepLimits(
        max_batch_size=8, max_draft_len=7, max_num_tokens=8192, moe_max_num_tokens=64
    )
    assert megamoe.apply_rungs([_moe_layer(backend)], limits) == 1
    assert calls == [[16, 32, 48, 64]]
