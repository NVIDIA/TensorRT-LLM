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
# FORKED_FROM: tensorrt_llm/_torch/moe/fused_moe/mega_moe/megamoe_local_plan.py@0d95ec46cc
"""Host planning for the virtual-die MegaMoE (two stock instances per GPU).

Each GPU runs one stock gen-phase MegaMoE instance per locality domain. EP rank
``g`` becomes virtual ranks ``2 * g`` and ``2 * g + 1``; virtual rank ``v`` owns
``experts_per_virtual_rank`` consecutive global experts, i.e. one half of rank
``g``'s stock local experts, and serves one half of rank ``g``'s rows.

Pure Python with no torch dependency: everything here is integer bookkeeping
that has to be identical on every rank.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

DISABLE_ENV = "TRTLLM_M31_DISABLE_MEGAMOE_LOCAL"
SHARED_SERIAL_DISABLE_ENV = "TRTLLM_M31_DISABLE_MEGAMOE_SHARED_SERIAL"
#: Lever-snapshot key (not an environment variable) a caller sets through
#: ``allow_fenceless_exchange_beside_shared`` to run the fenceless top-k exchange beside a shared expert on the aux
#: stream too; only a caller that keeps that shared expert off the persistent grid's SMs may set it.
FENCELESS_EXCHANGE_CORUN_KEY = "fenceless_exchange_corun"
#: Deferred-reduce launches end with the epoch tail from this many ranks.
EPOCH_TAIL_DEFAULT_MIN_EP_SIZE = 4
#: B18 (PP2NX, default on): the context-phase shared expert runs as an always-routed NVFP4 expert in the MegaMoE
#: launch; this switch keeps the separate shared expert (the MiniMax-M3.1 dep2ctx target reads the same switch).
B18_SE_NVFP4_DISABLE_ENV = "TRTLLM_M31_DISABLE_PF_B18_SE_NVFP4"
#: A single-rank EP group fences locally (no peers), so the split also serves it inside a larger torch.distributed
#: WORLD (pipeline stages, TEP ranks); this switch keeps the WORLD == EP requirement.
SHARED_CORUN_PIN_DISABLE_ENV = "TRTLLM_M31_DISABLE_MEGAMOE_SHARED_CORUN_PIN"
SHARED_SERIAL_MAX_ROWS_ENV = "TRTLLM_M31_MEGAMOE_SHARED_SERIAL_MAX_ROWS"
#: Default largest token bucket (rows per rank) whose MegaMoE launches run the shared expert after the routed launch
#: instead of beside it on the aux stream: every generation-phase bucket.
SHARED_SERIAL_MAX_ROWS = 1024
SHARED_SERIAL_MIN_EP_SIZE_ENV = "TRTLLM_M31_MEGAMOE_SHARED_SERIAL_MIN_EP_SIZE"
#: Default smallest expert-parallel size whose steps may run the shared expert serially: every size.
SHARED_SERIAL_MIN_EP_SIZE = 1
#: ``LO:HI`` rows per rank: the launch buckets above LO up to HI keep the shared expert beside the launch. Unset: none.
SHARED_CORUN_BAND_ENV = "TRTLLM_M31_MEGAMOE_SHARED_CORUN_BAND"
#: ``1``: no co-run band, whatever ``SHARED_CORUN_BAND_ENV`` or a default says.
SHARED_CORUN_BAND_DISABLE_ENV = "TRTLLM_M31_DISABLE_MEGAMOE_SHARED_CORUN_BAND"
SHARED_CORUN_PIN_ABOVE_ROWS_ENV = "TRTLLM_M31_MEGAMOE_SHARED_CORUN_PIN_ABOVE_ROWS"
#: Default token bucket (rows per rank) above which a shared expert beside the MegaMoE launch on the aux stream runs
#: its MXFP8 linears on the pinned GEMM, per pin kernel: the CuTe DSL GEMM pins every bucket that runs beside the
#: launch, the native GEMM only the larger ones.
SHARED_CORUN_PIN_ABOVE_ROWS = 64
SHARED_CORUN_PIN_CUTE_DSL_ABOVE_ROWS = 32
SHARED_CORUN_PIN_KERNEL_ENV = "TRTLLM_M31_MEGAMOE_SHARED_CORUN_PIN_KERNEL"
#: The pinned GEMM: FlashInfer's CuTe DSL GEMM (the default) or the native CUTLASS GEMM.
SHARED_CORUN_PIN_KERNELS = ("cute_dsl", "cutlass")
LEVERS = (
    "VD",
    "ROUTEQ",
    "TAIL",
    "SHARED_SPLIT",
    "WEIGHT_EVICT_FIRST",
    "TOKEN_COMM_PDL",
    "ROUTE_BESIDE_SHARED",
    "ROUTEQ_SPLIT_TAIL",
    "ROUTEQ_PORT",
)

NUM_DOMAINS = 2
CLUSTER_CTAS = 4
HELPER_CTAS = 1
MIN_PUSHER_CTAS = 8


def megamoe_local_requested(environ: Mapping[str, str]) -> bool:
    """On unless the master DISABLE switch is set."""
    return environ.get(DISABLE_ENV) != "1"


def lever_enabled(lever: str, environ: Mapping[str, str]) -> bool:
    """A lever is on unless the backend is off or its own DISABLE switch is set."""
    if lever not in LEVERS:
        raise ValueError(f"unknown MegaMoE-local lever {lever!r}; known: {LEVERS}")
    return megamoe_local_requested(environ) and environ.get(f"{DISABLE_ENV}_{lever}") != "1"


def _non_negative_int(environ: Mapping[str, str], name: str, default: int) -> int:
    value = environ.get(name)
    if value is None:
        return default
    try:
        number = int(value)
    except ValueError:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}") from None
    if number < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return number


def shared_serial_max_rows(environ: Mapping[str, str]) -> int:
    """The serial row threshold: ``TRTLLM_M31_MEGAMOE_SHARED_SERIAL_MAX_ROWS``, else ``SHARED_SERIAL_MAX_ROWS``."""
    return _non_negative_int(environ, SHARED_SERIAL_MAX_ROWS_ENV, SHARED_SERIAL_MAX_ROWS)


def shared_serial_min_ep_size(environ: Mapping[str, str]) -> int:
    """The smallest expert-parallel size that runs serially: ``TRTLLM_M31_MEGAMOE_SHARED_SERIAL_MIN_EP_SIZE``,
    else ``SHARED_SERIAL_MIN_EP_SIZE``."""
    return _non_negative_int(environ, SHARED_SERIAL_MIN_EP_SIZE_ENV, SHARED_SERIAL_MIN_EP_SIZE)


def shared_corun_band(environ: Mapping[str, str]) -> Optional[Tuple[int, int]]:
    """The co-run band ``(LO, HI)`` from ``TRTLLM_M31_MEGAMOE_SHARED_CORUN_BAND=LO:HI``, else None; None with
    ``TRTLLM_M31_DISABLE_MEGAMOE_SHARED_CORUN_BAND=1``."""
    if environ.get(SHARED_CORUN_BAND_DISABLE_ENV) == "1":
        return None
    value = environ.get(SHARED_CORUN_BAND_ENV)
    if value is None:
        return None
    low, separator, high = value.partition(":")
    try:
        band = (int(low), int(high))
    except ValueError:
        band = None
    if not separator or band is None or not 0 <= band[0] < band[1]:
        raise ValueError(
            f"{SHARED_CORUN_BAND_ENV} must be LO:HI rows per rank with 0 <= LO < HI, got {value!r}"
        )
    return band


def shared_expert_serial(
    launch_bucket: Optional[int], ep_size: int, environ: Mapping[str, str]
) -> bool:
    """Whether a MegaMoE launch of token bucket ``launch_bucket`` (rows per rank), at ``ep_size``-way expert
    parallelism, runs the shared expert serially.

    The test is on the launch's bucket, not its row count, so every batch that a captured bucket serves gets the
    same answer. A shared expert on the aux stream beside the persistent MegaMoE kernel can stall it, so every
    generation-phase bucket runs it serially by default; ``TRTLLM_M31_MEGAMOE_SHARED_SERIAL_MAX_ROWS`` narrows that
    scope, ``TRTLLM_M31_MEGAMOE_SHARED_CORUN_BAND=LO:HI`` keeps the aux stream for the buckets above LO up to HI, and
    ``TRTLLM_M31_DISABLE_MEGAMOE_SHARED_SERIAL=1`` keeps it at every size. An unknown bucket runs serially.
    """
    if environ.get(SHARED_SERIAL_DISABLE_ENV) == "1":
        return False
    if ep_size < shared_serial_min_ep_size(environ):
        return False
    band = shared_corun_band(environ)
    if band is not None and launch_bucket is not None and band[0] < launch_bucket <= band[1]:
        return False
    return launch_bucket is None or launch_bucket <= shared_serial_max_rows(environ)


def shared_corun_pin_kernel(environ: Mapping[str, str]) -> str:
    """The pinned GEMM: ``TRTLLM_M31_MEGAMOE_SHARED_CORUN_PIN_KERNEL`` (``cute_dsl`` or ``cutlass``), else
    ``cute_dsl``."""
    kernel = (
        environ.get(SHARED_CORUN_PIN_KERNEL_ENV, "").strip().lower() or SHARED_CORUN_PIN_KERNELS[0]
    )
    if kernel not in SHARED_CORUN_PIN_KERNELS:
        raise ValueError(
            f"{SHARED_CORUN_PIN_KERNEL_ENV}={environ[SHARED_CORUN_PIN_KERNEL_ENV]!r}: expected one of "
            f"{', '.join(SHARED_CORUN_PIN_KERNELS)}"
        )
    return kernel


def shared_corun_pin_above_rows(environ: Mapping[str, str]) -> int:
    """The pin's row floor: ``TRTLLM_M31_MEGAMOE_SHARED_CORUN_PIN_ABOVE_ROWS``, else the pin kernel's default
    (``SHARED_CORUN_PIN_CUTE_DSL_ABOVE_ROWS`` for ``cute_dsl``, ``SHARED_CORUN_PIN_ABOVE_ROWS`` for ``cutlass``)."""
    default = (
        SHARED_CORUN_PIN_CUTE_DSL_ABOVE_ROWS
        if shared_corun_pin_kernel(environ) == "cute_dsl"
        else SHARED_CORUN_PIN_ABOVE_ROWS
    )
    return _non_negative_int(environ, SHARED_CORUN_PIN_ABOVE_ROWS_ENV, default)


def shared_corun_pin(launch_bucket: Optional[int], environ: Mapping[str, str]) -> bool:
    """Whether a shared expert beside a MegaMoE launch of token bucket ``launch_bucket`` (rows per rank) on the aux
    stream runs its MXFP8 linears on the pinned GEMM (``shared_corun_pin_kernel``).

    Only above ``shared_corun_pin_above_rows`` rows per rank; smaller buckets keep the automatic backend choice. An
    unknown bucket (one launch at the full bucket) is pinned. Off with
    ``TRTLLM_M31_DISABLE_MEGAMOE_SHARED_CORUN_PIN=1``.
    """
    if environ.get(SHARED_CORUN_PIN_DISABLE_ENV) == "1":
        return False
    return launch_bucket is None or launch_bucket > shared_corun_pin_above_rows(environ)


def lever_environ(environ: Mapping[str, str]) -> Dict[str, str]:
    """The entries of ``environ`` that the MegaMoE-local levers, the shared-serial scope and the shared-corun pin
    read."""
    return {
        key: value
        for key, value in environ.items()
        if key.startswith("TRTLLM_M31_DISABLE_MEGAMOE")
        or key
        in (
            SHARED_SERIAL_MAX_ROWS_ENV,
            SHARED_SERIAL_MIN_EP_SIZE_ENV,
            SHARED_CORUN_BAND_ENV,
            SHARED_CORUN_PIN_ABOVE_ROWS_ENV,
            SHARED_CORUN_PIN_KERNEL_ENV,
        )
    }


def genphase_levers(
    environ: Mapping[str, str], launch_max_tokens: Optional[int], ep_size: int
) -> Dict[str, bool]:
    """The MegaMoE op's generation-phase kernel levers (its keyword arguments of the same names) for one launch.

    With the backend on, the token comm's batched publish, the sort CTAs' own segment bases and the main kernel's
    single-sync tail are on. The fenceless top-k exchange is on where the shared expert runs serially. Beside a shared
    expert on the aux stream it can deadlock the device (DEP8 serving at the 64-row bucket hangs), so it runs there
    only where the caller keeps that shared expert off the persistent grid's SMs (:data:`FENCELESS_EXCHANGE_CORUN_KEY`
    in the lever snapshot). The token-comm PDL stays off.
    """
    batched_publish = megamoe_local_requested(environ)
    serial = shared_expert_serial(launch_max_tokens, ep_size, environ)
    fenceless_exchange = batched_publish and (
        serial or environ.get(FENCELESS_EXCHANGE_CORUN_KEY) == "1"
    )
    return {
        "weight_evict_first": lever_enabled("WEIGHT_EVICT_FIRST", environ),
        "token_comm_pdl": False,
        "batched_publish": batched_publish,
        "fenceless_exchange": fenceless_exchange,
        "sort_local_prefix": megamoe_local_requested(environ),
        "tail_single_sync": megamoe_local_requested(environ),
    }


def epoch_tail_decline_reason(
    environ: Mapping[str, str],
    launch_max_tokens: Optional[int],
    ep_size: int,
    *,
    deferred: bool,
    norm_emit: bool = False,
    route_quant_fold: bool = False,
) -> Optional[str]:
    """Why a generation-phase launch does not end with the epoch tail, or None when it does.

    The epoch tail (``BlockScaledSwapAbGenphaseMoeKernel.epoch_tail``) is on from
    :data:`EPOCH_TAIL_DEFAULT_MIN_EP_SIZE` ranks. It needs a launch whose deferred top-k reduce waits for the peers'
    arrivals, on the batched publish with ``comm_done_wait`` and without the token-communication PDL, the routing
    norm's sends or the route-quant fold. The kernel checks the token-communication forms it builds as well
    (``epoch_tail_decline_reason`` there) and refuses a request this function would decline.
    """
    if ep_size < EPOCH_TAIL_DEFAULT_MIN_EP_SIZE:
        return f"EP {ep_size} (on from {EPOCH_TAIL_DEFAULT_MIN_EP_SIZE} ranks)"
    if not megamoe_local_requested(environ):
        return "the MegaMoE-local backend is off"
    if ep_size < 2:
        return f"EP {ep_size}"
    if not deferred:
        return (
            "the launch reduces the top-k itself (only the deferred reduce waits for the arrivals)"
        )
    levers = genphase_levers(environ, launch_max_tokens, ep_size)
    if not levers["batched_publish"]:
        return "the batched publish is off (comm_done_wait runs with it)"
    if levers["token_comm_pdl"]:
        return "the token-communication PDL"
    if norm_emit:
        return "the routing norm sent the token communication"
    if route_quant_fold:
        return "the route-quant fold"
    return None


#: At 32 ranks the token communication holds 32 exchange CTAs, a helper and the pushers beside the main kernel's
#: full-device grid, so main clusters wait for those SMs; smaller worlds keep the full-device shape.
COMM_CAP_MIN_EP_SIZE = 32
#: The largest launch bucket a ``None`` entry of the shape table reaches (the generation-phase buckets).
COMM_CAP_MAX_BUCKET = 128
#: Launch shapes ``(main-kernel 4-CTA clusters, token-comm pusher CTAs)`` per bucket (rows per rank; a ``None`` key
#: covers every generation-phase bucket without its own entry) at :data:`COMM_CAP_MIN_EP_SIZE` ranks and up; a bucket
#: not listed keeps the
#: full-device shape. 38 four-CTA clusters (152 SMs) beside 32 exchange CTAs, the helper and 27 pushers fill a 212-SM
#: device exactly. Real EP32 MB (8 nodes x 4 ranks, 4 local experts, CUDA graph, max over ranks; us a layer): routed
#: launch -1.06 / -0.40 at 64 / 80 rows a rank, and -0.3..-0.7 on top of the fenceless exchange beside the side stream;
#: at 24 rows (bucket 32) -0.2, within noise, so bucket 32 keeps the full-device shape. Fewer pushers hurt (bucket 64
#: +0.5 routed / +2.8 served at 13 pushers). Outputs bitwise.
COMM_CAP_DEFAULT_SHAPES: Dict[Optional[int], Tuple[int, int]] = {64: (38, 27), 128: (38, 27)}


def genphase_launch_shape(
    environ: Mapping[str, str], launch_max_tokens: Optional[int], ep_size: int
) -> Dict[str, int]:
    """The MegaMoE op's ``launch_clusters`` / ``launch_pushers`` for one launch, or no keys (full-device shape).

    Fewer pushers and main clusters let the whole main grid be resident beside the token communication's CTAs, so no
    main cluster waits for a communication CTA to leave. Placement only: outputs are bitwise the full-device launch's.
    Off with the backend.
    """
    if (
        launch_max_tokens is None
        or not megamoe_local_requested(environ)
        or ep_size < COMM_CAP_MIN_EP_SIZE
    ):
        return {}
    shapes = COMM_CAP_DEFAULT_SHAPES
    bucket = int(launch_max_tokens)
    shape = shapes.get(bucket)
    if shape is None and bucket <= COMM_CAP_MAX_BUCKET:
        shape = shapes.get(None)
    if shape is None:
        return {}
    return {"launch_clusters": shape[0], "launch_pushers": shape[1]}


def die_aware_requested(environ: Mapping[str, str]) -> bool:
    """Whether the MegaMoE-local backend places its weights die-major and runs the die-aware kernel: on unless the
    backend is off.

    Unlike the levers of :func:`genphase_levers`, this is decided once per layer at weight load (the weight layout
    follows it), so the launch's ``die_aware`` argument comes from the layer's placement, never from this alone.
    """
    return megamoe_local_requested(environ)


def vd_static_rejection(
    *,
    ep_size: int,
    num_experts: int,
    num_slots: int,
    moe_tp_size: int,
    eplb_enabled: bool,
    world_size: Optional[int] = None,
) -> Optional[str]:
    """Why the virtual-die split cannot serve this deployment, or None if it can.

    A load balancer (static or dynamic) migrates the stock expert tensors,
    which the split no longer reads once each half is copied into domain
    memory, so any EPLB declines the split.
    """
    if eplb_enabled:
        return "an expert load balancer is registered (static or dynamic EPLB)"
    if num_slots != num_experts:
        return f"num_slots={num_slots} differs from num_experts={num_experts} (redundant experts)"
    if moe_tp_size != 1:
        return f"moe_tp_size={moe_tp_size}; the split needs moe_tp_size == 1"
    if ep_size < 1:
        return f"ep_size={ep_size}; the split needs an EP group"
    # B18 (default on; TRTLLM_M31_DISABLE_PF_B18_SE_NVFP4=1 turns it off): each rank may hold exactly one more expert
    # (its copy of the always-routed shared expert, an odd count a rank); no launch splits the experts by domain (the
    # die-aware split halves each expert's weight rows, not the experts).
    b18 = (num_experts - ep_size) % (NUM_DOMAINS * ep_size) == 0 and os.environ.get(
        B18_SE_NVFP4_DISABLE_ENV, ""
    ).strip().lower() not in ("1", "true", "on", "yes")
    if num_experts % (NUM_DOMAINS * ep_size) != 0 and not b18:
        return f"num_experts={num_experts} is not divisible by {NUM_DOMAINS} * ep_size={ep_size}"
    # A single-rank EP group fences locally, so it may sit in a larger WORLD (pipeline stages, TEP ranks).
    if world_size is not None and world_size != ep_size and ep_size != 1:
        return f"torch.distributed WORLD={world_size} differs from EP={ep_size}"
    return None


@dataclass(frozen=True)
class VirtualTopology:
    """Expert and peer layout of ``NUM_DOMAINS * ep_size`` virtual ranks."""

    ep_size: int
    num_experts: int

    def __post_init__(self):
        if self.ep_size < 1 or self.num_experts % (NUM_DOMAINS * self.ep_size) != 0:
            raise ValueError(
                f"num_experts={self.num_experts} must split evenly over "
                f"{NUM_DOMAINS} * ep_size={self.ep_size} virtual ranks"
            )

    @property
    def world_size(self) -> int:
        return NUM_DOMAINS * self.ep_size

    @property
    def experts_per_rank(self) -> int:
        return self.num_experts // self.ep_size

    @property
    def experts_per_virtual_rank(self) -> int:
        return self.num_experts // self.world_size

    def virtual_rank(self, ep_rank: int, domain: int) -> int:
        self._check(ep_rank, domain)
        return NUM_DOMAINS * ep_rank + domain

    def split_virtual_rank(self, virtual_rank: int) -> Tuple[int, int]:
        """``(ep_rank, domain)`` of a virtual rank."""
        if not 0 <= virtual_rank < self.world_size:
            raise ValueError(f"virtual rank {virtual_rank} outside [0, {self.world_size})")
        return divmod(virtual_rank, NUM_DOMAINS)

    def owner(self, expert: int) -> int:
        """Virtual rank that owns a global expert."""
        if not 0 <= expert < self.num_experts:
            raise ValueError(f"expert {expert} outside [0, {self.num_experts})")
        return expert // self.experts_per_virtual_rank

    def global_experts(self, virtual_rank: int) -> range:
        self.split_virtual_rank(virtual_rank)
        start = virtual_rank * self.experts_per_virtual_rank
        return range(start, start + self.experts_per_virtual_rank)

    def local_expert_slice(self, domain: int) -> slice:
        """Slice of the stock rank-local expert axis that domain ``domain`` keeps."""
        self._check(0, domain)
        start = domain * self.experts_per_virtual_rank
        return slice(start, start + self.experts_per_virtual_rank)

    def peer_offsets(
        self, base_ptrs: Sequence[int], sub_block_bytes: int, ep_rank: int, domain: int
    ) -> List[int]:
        """By-value peer offsets for the instance ``(ep_rank, domain)``.

        Every GPU holds one symmetric allocation of ``NUM_DOMAINS`` sub-blocks
        of ``sub_block_bytes``; virtual rank ``2 * g + d`` lives at
        ``base_ptrs[g] + d * sub_block_bytes``. The kernel maps a peer as
        ``local_address + offset``, so offsets are relative to this
        instance's own sub-block.
        """
        self._check(ep_rank, domain)
        if len(base_ptrs) != self.ep_size:
            raise ValueError(f"expected {self.ep_size} base pointers, got {len(base_ptrs)}")
        if sub_block_bytes <= 0:
            raise ValueError("sub_block_bytes must be positive")
        own = base_ptrs[ep_rank] + domain * sub_block_bytes
        return [
            base_ptrs[g] + d * sub_block_bytes - own
            for g in range(self.ep_size)
            for d in range(NUM_DOMAINS)
        ]

    def _check(self, ep_rank: int, domain: int) -> None:
        if not 0 <= ep_rank < self.ep_size:
            raise ValueError(f"ep_rank {ep_rank} outside [0, {self.ep_size})")
        if not 0 <= domain < NUM_DOMAINS:
            raise ValueError(f"domain {domain} outside [0, {NUM_DOMAINS})")


def split_rows(num_tokens: int) -> Tuple[range, range]:
    """Row ranges of a rank's tokens served by domain 0 and domain 1."""
    if num_tokens < 0:
        raise ValueError(f"num_tokens={num_tokens} must be non-negative")
    first = (num_tokens + 1) // 2
    return range(0, first), range(first, num_tokens)


def instance_chunk_max_tokens(chunk_max_tokens: Optional[int]) -> Optional[int]:
    """Per-instance lockstep max for the stock bucket selector.

    ``chunk_max_tokens`` is the rank-identical ``max(all_rank_num_tokens)``;
    the largest domain-0 share over ranks is its ceiling half, so every
    rank derives the same per-instance bucket.
    """
    if chunk_max_tokens is None or chunk_max_tokens <= 0:
        return chunk_max_tokens
    return (chunk_max_tokens + 1) // 2


def instance_token_cap(per_rank_cap: int) -> int:
    """Per-instance ladder cap for a stock per-rank cap."""
    if per_rank_cap <= 0:
        raise ValueError(f"per_rank_cap={per_rank_cap} must be positive")
    return (per_rank_cap + 1) // 2


@dataclass(frozen=True)
class PartitionPlan:
    """Persistent-kernel shape of one instance inside one SM partition."""

    partition_sms: int
    clusters: int
    pushers: int

    @property
    def main_ctas(self) -> int:
        return CLUSTER_CTAS * self.clusters + HELPER_CTAS + self.pushers


def plan_partition(
    partition_sms: int, probed_max_clusters: int, min_pushers: int = MIN_PUSHER_CTAS
) -> Optional[PartitionPlan]:
    """Largest cluster count that the probe admits and that leaves the pushers.

    ``probed_max_clusters`` must come from a residency probe in the empty
    partition: asking for more clusters than can be co-resident hangs the
    kernel's tail barrier. Returns None when no shape is admissible.
    """
    if partition_sms <= 0 or probed_max_clusters < 0 or min_pushers < 0:
        raise ValueError("partition_sms must be positive; probe and pushers non-negative")
    for clusters in range(probed_max_clusters, 0, -1):
        pushers = partition_sms - CLUSTER_CTAS * clusters - HELPER_CTAS
        if pushers >= min_pushers:
            return PartitionPlan(partition_sms, clusters, pushers)
    return None


def comm_grid_fits(virtual_world: int, pushers: int, partition_sms: int) -> bool:
    """Whether the token-comm grid (one CTA per peer + helper + pushers) fits one partition."""
    return virtual_world + HELPER_CTAS + pushers <= partition_sms
