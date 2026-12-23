# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bounded device spin-waits of this target (a safety net, default off).

Several kernels of this target wait on flags written by other CTAs or other ranks (cross-rank hops, the row-split
router's multicast words, the persistent expert kernel's tile flags and stream slots, the SWA OTC merge gate). A
peer that never writes (a crashed rank, a launch-order bug) leaves those waits spinning forever.

``SPIN_TIMEOUT_NS`` (the ``spin_timeout`` lever, ``MUSESPARK_OPEN_LEVER_SPIN_TIMEOUT=on`` with its bound in
``MUSESPARK_OPEN_LEVER_SPIN_TIMEOUT__MS``; ``lever_settings.apply`` calls ``configure``):

* 0 (the lever off, the default): every bounded-wait site compiles exactly as the unbounded original (same PTX /
  CUDA text, no timer read).
* > 0: each wait reads ``%globaltimer`` and traps once a single wait exceeds the bound. A hang becomes a CUDA error
  (an illegal-instruction / launch failure) at the next synchronization instead of a stalled server. The inline-PTX
  polls (row-split router) and the SWA OTC tail read the timer only once the first poll failed; the CuTe DSL waits
  (pex kernel, row-sharded drafter hop) read it once before the wait and once per poll.

Sites: ``moe/router_row_split.py`` (poll_v4 / poll_f32), ``moe/pex_kernel.py`` (FC1 tile flags, tag slots, stream
header and rows, the rxf rows), ``attention/swa_t5_otc.py`` (the epoch wait and the O2 flag), and
``allreduce/drafter_hop_rowshard.py`` (its own ``timeout_ns``, passed from here by ``kernels/drafter_hops/hops.py``).

The lever settings are applied after the composition is resolved, which may be after these kernel modules are
imported. So every site reads ``SPIN_TIMEOUT_NS`` when it builds a kernel (never at import), and every compiled-kernel
cache of those sites keys on the value it was built with.

Off by default because the bounded build changes the generated code of hot decode kernels. Turn it on for
debugging hangs, or by default once an A/B shows no step-time change. The former environment variable
``MUSESPARK_OPEN_SPIN_TIMEOUT_MS`` is retired (``levers.RETIRED``): setting it raises.
"""

#: The largest bound (``levers`` ``spin_timeout`` MS high: 600 000 ms).
MAX_TIMEOUT_NS = 600_000 * 1_000_000

#: The bound of one device wait in nanoseconds; 0 = unbounded (the original code).
SPIN_TIMEOUT_NS = 0


def configure(timeout_ns: int = 0) -> None:
    """Set the bound of one device wait (nanoseconds, 0 = unbounded) for the kernels built from now on.

    Raises:
        ValueError: for a bound outside ``0..MAX_TIMEOUT_NS``.
    """
    global SPIN_TIMEOUT_NS
    value = int(timeout_ns)
    if not 0 <= value <= MAX_TIMEOUT_NS:
        raise ValueError(
            f"spin_timeout: timeout_ns={timeout_ns!r} must lie in [0, {MAX_TIMEOUT_NS}]"
        )
    SPIN_TIMEOUT_NS = value


def cache_key() -> tuple:
    """The suffix a compiled-kernel cache of a bounded-wait site adds to its key: empty when off, so the unbounded
    builds keep their keys."""
    return (("spin_timeout_ns", SPIN_TIMEOUT_NS),) if SPIN_TIMEOUT_NS else ()
