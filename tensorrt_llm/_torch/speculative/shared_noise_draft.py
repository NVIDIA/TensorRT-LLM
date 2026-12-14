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
"""Shared-noise sampled drafting: the Philox window layout it relies on.

A DSpark draft token is normally the greedy Markov argmax of the draft logits. With shared-noise
drafting the Markov chain at block position ``k`` takes

    d_k = argmax(draft_logits_k / T + g_k)

where ``g_k`` is the Gumbel noise the target's vocab-parallel sampler will use at verify row ``k``
of the next step: ``Philox(seed, global vocab index, offset)`` with the offset of that row's
slot. The acceptance rule is unchanged (a draft is accepted iff it equals the target's sample), and
every emitted token is the target's own sample ``argmax(target_logits_k / T + g_k)``, so the output
distribution is exactly the target's. Only the acceptance length changes: two Gumbel-max draws over
different logits that share their noise agree more often than a greedy draft and an independent
sample do.

The draft for step ``n + 1`` is produced during step ``n``, before the host has prepared step
``n + 1``. It can use that step's noise only if its Philox window is known one step ahead, which
needs a window sequence that depends on nothing but the request itself. This module defines it:

* every request counts its own windows (a seeded request per sequence slot, as before; an unseeded
  request per request id instead of through one counter shared by the whole batch, which advances
  with the batch's size and composition), and
* a request's windows sit on a base that no other request shares: the unseeded bases are spread
  ``UNSEEDED_REQUEST_STRIDE`` apart above ``UNSEEDED_OFFSET_BASE``, the seeded ones start at
  ``slot * SEEDED_SLOT_STRIDE``.

Window ``w`` of a request is then ``base + w * window_stride``, the next window is the current one
plus ``window_stride``, and slot ``j`` of a window is ``+ j * _RNG_SLOT_SPAN``. The target sampler
keys its noise on ``(seed, offset)`` alone in this mode (not on the batch row), so the draft needs
no knowledge of where the request sits in the next step's batch either.

Enabled by ``TLLM_DSPARK_SHARED_NOISE_DRAFT=1`` (default off: the window layout and the draft are
then exactly the unmodified ones).
"""

import os

ENV_SHARED_NOISE_DRAFT = "TLLM_DSPARK_SHARED_NOISE_DRAFT"

# Request-id bits that select an unseeded request's base, and the offsets between two bases.
UNSEEDED_REQUEST_ID_BITS = 27
UNSEEDED_REQUEST_STRIDE = 1 << 34
# Offsets between the bases of two seeded sequence slots.
SEEDED_SLOT_STRIDE = 1 << 34


def shared_noise_draft_enabled() -> bool:
    """Whether the shared-noise draft (and the window layout it needs) is on.

    Only ``"1"`` turns it on, as for this tree's other DSpark switches and
    ``TLLM_SPEC_BLOCK_VERIFY``.
    """
    return os.environ.get(ENV_SHARED_NOISE_DRAFT, "0") == "1"


def request_window_base(unseeded_base: int, request_id: int, slot: int, seeded: bool) -> int:
    """First offset of a request's window sequence in shared-noise mode.

    ``unseeded_base`` is the offset below which no unseeded request draws (the sampler's
    ``UNSEEDED_OFFSET_BASE``).
    """
    if seeded:
        return int(slot) * SEEDED_SLOT_STRIDE
    rid = int(request_id) & ((1 << UNSEEDED_REQUEST_ID_BITS) - 1)
    return unseeded_base + rid * UNSEEDED_REQUEST_STRIDE
