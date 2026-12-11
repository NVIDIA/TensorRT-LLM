# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DEP_SE_SIDE (``se_side``) placement and its co-run band at 8-, 16- and 32-way expert parallelism, on stub layers,
unbuilt MegaMoE local backends and a stub green partition. CPU only.

The install is all or nothing across ranks: a first agreement for the side band (65..128 rows), a second for the low
and mid bands (every bucket up to 128 rows, from 1 row a rank), then, where the MegaMoE backend has the hooks, the
wide side stream at 32-way and the fenceless exchange at 8- and 32-way. Where it engages, the backends take
``corun_band()``; without the side stream the plain aux-stream band reaches the 8-way backends only.
"""

import os
import types

import pytest

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.kernels.megamoe.fork import (
    megamoe_local_plan as local_plan,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__dep import (  # noqa: E501
    corun_band,
    se_side,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops import green_partition
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.moe.megamoe_local.local_impl import (
    TrtllmCutedslMegaMoeLocalNvfp4Impl,
)

pytestmark = pytest.mark.cpu_only

LADDER = (32, 64, 128)
SIDE_STREAM = object()
WIDE_STREAM = object()


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for name in (
        local_plan.SHARED_CORUN_BAND_ENV,
        local_plan.SHARED_CORUN_BAND_DISABLE_ENV,
        local_plan.SHARED_SERIAL_DISABLE_ENV,
        local_plan.SHARED_SERIAL_MAX_ROWS_ENV,
        local_plan.SHARED_SERIAL_MIN_EP_SIZE_ENV,
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(se_side, "_LOGGED", set())
    for flag in ("_LOW_MID", "_WIDE", "_FENCELESS"):
        monkeypatch.setattr(se_side, flag, [False])

    def get(device, main_sms):
        return types.SimpleNamespace(
            num_sms=se_side.NUM_SMS,
            main_sms=frozenset(range(main_sms)),
            side_sms=frozenset(range(main_sms, se_side.NUM_SMS)),
            disjoint=True,
            side_stream=SIDE_STREAM if main_sms == se_side.MAIN_SMS else WIDE_STREAM,
            describe=lambda: f"main {main_sms} of {se_side.NUM_SMS} SMs",
        )

    monkeypatch.setattr(green_partition, "get", get)


class _UnhookedBackend(TrtllmCutedslMegaMoeLocalNvfp4Impl):
    """A MegaMoE backend without the launch-shape and fenceless-exchange hooks (the local backend carries both), so
    the wide side stream and the fenceless exchange decline on it."""

    def __getattribute__(self, name):
        if name in ("set_low_band_launch", "allow_fenceless_exchange_beside_shared"):
            raise AttributeError(name)
        return super().__getattribute__(name)


class _HookedBackend(TrtllmCutedslMegaMoeLocalNvfp4Impl):
    """A backend with the MegaMoE launch-shape and fenceless-exchange hooks the wide side stream and the fenceless
    exchange need."""

    def set_low_band_launch(self, max_bucket, clusters, pushers):
        self.low_band_launch = (max_bucket, clusters, pushers)

    def allow_fenceless_exchange_beside_shared(self):
        return True


def _backend(ep_size, cls=_UnhookedBackend):
    backend = cls.__new__(cls)
    backend._maxt_buckets = list(LADDER)
    backend.tactic_autotune = False
    backend.ep_size = ep_size
    backend._lever_environ = local_plan.lever_environ(os.environ)
    return backend


def _layers(ep_size, count=2, cls=_UnhookedBackend):
    return [
        types.SimpleNamespace(
            block_sparse_moe=types.SimpleNamespace(
                experts=types.SimpleNamespace(backend=_backend(ep_size, cls)),
                shared_experts=object(),
            )
        )
        for _ in range(count)
    ]


def _install(layers, monkeypatch, pin_reason=None, agree=lambda call, ok: ok):
    monkeypatch.setattr(se_side, "pin_decline_reason", lambda layers: pin_reason)
    calls = []

    def all_ranks(ok):
        calls.append(ok)
        return agree(len(calls), ok)

    return se_side.install(layers, lambda moe: True, device=0, all_ranks=all_ranks), calls


def _placements(layer, cells):
    moe = layer.block_sparse_moe
    backend = moe.experts.backend
    return {cell: se_side.placement(moe, backend, *cell) for cell in cells}


# (max rows over ranks, this rank's rows): bucket 32 / 64 / 128 at a full and a light rank.
CELLS = ((20, 20), (20, 3), (50, 50), (50, 10), (96, 40), (96, 10), (128, 0))


@pytest.mark.parametrize("ep_size", se_side.EP_SIZES)
def test_every_bucket_takes_the_side_stream_with_the_low_and_mid_bands(ep_size, monkeypatch):
    layers = _layers(ep_size)
    (count, reason, _), calls = _install(layers, monkeypatch)
    # At 8 and 32 ranks the fenceless exchange (and at 32 the wide side stream) asks too; these backends decline.
    extra = {8: [False], 16: [], 32: [False, False]}[ep_size]
    assert (count, reason, calls) == (2, None, [True, True, *extra])
    assert se_side.corun_band() == se_side.LOW_CORUN_BAND == (0, 128)
    assert se_side.side_pin_min_rows() == 1
    assert corun_band.install(layers, se_side.corun_band(), se_side.EP_SIZES) == 2
    want = {cell: SIDE_STREAM for cell in CELLS}
    want[(128, 0)] = se_side.SERIAL
    assert _placements(layers[0], CELLS) == want


@pytest.mark.parametrize("ep_size", se_side.EP_SIZES)
def test_without_the_pinned_hand_offs_only_the_side_band_engages(ep_size, monkeypatch):
    layers = _layers(ep_size)
    (count, reason, part), _ = _install(layers, monkeypatch, pin_reason="no hand-off")
    assert (count, reason) == (2, None)
    assert se_side.corun_band() == se_side.CORUN_BAND and se_side.side_pin_min_rows() is None
    assert corun_band.install(layers, se_side.corun_band(), se_side.EP_SIZES) == 2
    assert _placements(layers[0], CELLS) == {
        (20, 20): None,  # bucket 32: serial
        (20, 3): None,
        (50, 50): None,  # bucket 64: the plain aux stream
        (50, 10): None,
        (96, 40): SIDE_STREAM,
        (96, 10): se_side.SERIAL,  # below the pinned table's 33 rows
        (128, 0): se_side.SERIAL,
    }
    assert "low and mid rows not installed" in se_side.engagement(count, reason, part)


@pytest.mark.parametrize("ep_size", (16, 32))
def test_the_plain_aux_band_alone_stays_8_way(ep_size):
    layers = _layers(ep_size, count=1)
    assert corun_band.install(layers) == 0
    assert layers[0].block_sparse_moe.experts.backend.shared_corun_band() is None


@pytest.mark.parametrize("ep_size", (4, 64))
def test_a_backend_outside_the_ep_sizes_declines(ep_size, monkeypatch):
    (count, reason, _), calls = _install(_layers(ep_size), monkeypatch)
    assert count == 0 and f"(ep_size {ep_size})" in reason and calls == [False]


@pytest.mark.parametrize("declining_call", (1, 2))
def test_one_rank_declining_keeps_that_agreement_off_on_every_rank(declining_call, monkeypatch):
    layers = _layers(32)
    (count, reason, _), calls = _install(
        layers, monkeypatch, agree=lambda call, ok: ok and call != declining_call
    )
    if declining_call == 1:
        assert (count, reason, calls) == (0, "another rank declined", [True])
        assert not hasattr(layers[0].block_sparse_moe, "_dep_se_side_stream")
    else:
        assert (
            count == 2 and calls[:2] == [True, True] and se_side.corun_band() == se_side.CORUN_BAND
        )


@pytest.mark.parametrize("ep_size", se_side.EP_SIZES)
def test_the_wide_side_stream_and_the_fenceless_exchange_with_the_backend_hooks(
    ep_size, monkeypatch
):
    layers = _layers(ep_size, cls=_HookedBackend)
    (count, reason, part), calls = _install(layers, monkeypatch)
    wide, fenceless = ep_size in se_side.WIDE_EP_SIZES, ep_size in (8, 32)
    assert (count, reason) == (2, None) and calls == [True, True] + [True] * (wide + fenceless)
    assert corun_band.install(layers, se_side.corun_band(), se_side.EP_SIZES) == 2
    assert se_side.arm_fenceless(layers) == (2 if fenceless else 0)
    backend = layers[0].block_sparse_moe.experts.backend
    assert getattr(backend, "low_band_launch", None) == (
        (se_side.WIDE_MAX_BUCKET, *se_side.WIDE_LAUNCH) if wide else None
    )
    assert se_side.WIDE_LAUNCH == (43, 27)
    low = WIDE_STREAM if wide else SIDE_STREAM
    assert _placements(layers[0], ((20, 20), (20, 3), (50, 50), (96, 40))) == {
        (20, 20): low,
        (20, 3): low,
        (50, 50): SIDE_STREAM,
        (96, 40): SIDE_STREAM,
    }
    text = se_side.engagement(count, reason, part, se_side.arm_fenceless(layers))
    assert ("wide side stream on" in text) == wide
    assert ("fenceless exchange on 2 MoE layers" in text) == fenceless
