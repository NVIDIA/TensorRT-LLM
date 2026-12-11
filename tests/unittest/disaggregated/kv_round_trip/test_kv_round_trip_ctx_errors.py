# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""The context core's side of a transport-thread error (CPU fakes, no GPU, no native bindings).

A transport that fails a READY without a destination reports it with ``ctx_transport_error``: the core
stops every writer and abandons the chain once nothing is in flight. A worker allocation that raises an
unexpected error gives its budget share back before the error reaches the transport thread's guard.
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import round_trip_fakes as F  # noqa: E402
from test_kv_round_trip_integ import _away_returning  # noqa: E402

pytestmark = pytest.mark.cpu_only

CtxState = F.records.CtxState


def test_transport_error_aborts_and_abandons_the_chain():
    p = F.make_pair()
    ctx, _view = _away_returning(p)
    rec = ctx.ledger.get(7)
    assert rec.state is CtxState.RETURNING
    ctx.ctx_transport_error(7, "return_path_ctx_error")
    for _ in range(4):
        ctx.ctx_step()
    assert ctx.stats["transport_errors"] == 1
    assert rec.abort_issued
    # No destination may be handed out any more, and the record is gone (abandoned, not landed).
    assert ctx.ctx_take_destination(7, rec.away_ordinals, False, True) is None
    assert ctx.ledger.get(7) is None
    assert ctx.stats["returns_landed"] == 0
    assert "transport_errors=1" in ctx.summary_line()


def test_transport_error_for_an_unknown_request_is_ignored():
    p = F.make_pair()
    ctx = p.ctx[0]
    ctx.ctx_transport_error(99, "return_path_ctx_error")
    ctx.ctx_step()
    assert ctx.stats["transport_errors"] == 0


class _CuError(Exception):
    pass


def test_worker_allocation_error_gives_the_budget_back():
    slot = 256 << 10
    p = F.make_pair(
        kv_kwargs={"reserve_target": 0},
        config_kwargs={"reserve_feed": False, "worker_alloc": True, "worker_alloc_mb": 2},
    )
    ctx, view = _away_returning(p)
    ctx.kv.slot_bytes = slot
    rec = ctx.ledger.get(7)

    def raises(level, ordinals):
        raise _CuError("CUDA_ERROR_INVALID_CONTEXT")

    rec.handle.prepare_return = raises
    with pytest.raises(_CuError):
        ctx.ctx_take_destination(7, view.ordinals, False, True)
    assert ctx._worker_used == 0
    assert ctx.stats["worker_alloc_errors"] == 1
    assert rec.dest is None
