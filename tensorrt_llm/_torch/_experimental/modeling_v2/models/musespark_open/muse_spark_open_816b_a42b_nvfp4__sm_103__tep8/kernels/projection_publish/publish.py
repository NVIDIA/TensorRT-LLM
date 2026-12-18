# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fast path ``projection_publish``: decode steps of 33..448 rows (5 to 56 requests at K = 7)
on column-sharded pool / unpool projections that publish from the GEMM, sm103 TEP4.

From 33 rows the built-in MoE multiplies the whole replicated pool (8192 -> 4096) and
unpool (4096 -> 8192) weights on every rank (67 MB each per rank), and ``projection_gathers``
/ ``wide_projection_gathers`` stop at 8 / 32 rows. While ``DecodeTarget`` arms this path for
a decode forward of 33..448 rows (``PublishedProjections.armed``):

* the pool and unpool projections of every publishing layer multiply the rank's column
  slice (16.8 MB) with the slot of the site's multicast transport as the GEMM's output
  (``ops/comm/projection_publish``): the GEMM's epilogue stores are the publication;
* the pre-expert RMSNorm + NVFP4 quantization (``ops/comm/pool_publish_fp4quant``, on the
  MoE preparation stream where the built-in runs it) and the post-FFN join
  (``projection_publish.unpool_publish_join``) poll their rows of the transport, reset
  them, and compute the built-in kernels' arithmetic on the gathered row.

Publishing layers: the pool site of every layer whose built-in pre-expert input is
flashinfer's fused NVFP4 quantization (the NVFP4-expert layers; the BF16-expert layers
keep the built-in path), the unpool site of every layer whose post-FFN join feeds the next
layer's norm (every layer but the last). Each site's calls of a step form one cycle on its
transport's buffers (``buffer_sequence``).

The transports (11.0 MB pool + 22.0 MB unpool per rank at 448 rows; the build logs the
device memory they take, which the multicast allocation rounds up) are built at the first
armed forward, which the engine runs eagerly (its CUDA-graph warm-up): a deployment whose
decode steps never reach 33 rows never allocates them. A forward captured before they
exist runs unarmed, on every rank alike. The build refuses, on every rank alike, and the
steps run the built-in projections when the cuBLAS producer is not the one the census
certified (``projection_publish.producer_refusal``) or a transport cannot be allocated.

``dense_gemm_prefetch`` composes: no dispatcher has a kernel at 33..448 rows, so none
forks a prefetch on these steps, and the slice GEMM first joins the plan's outstanding
forks as the site's dispatcher would (``_join_named_forks``).

Numerics: the consumers are the built-in kernels' bits on the gathered rows. The slice
GEMMs are another cuBLAS kernel than the replicated GEMM's (FP32 accumulation, rounded
once): their outputs differ from the built-in's by the summation order only.

Every rank must take the same path at every call: a rank whose GEMM published while a
peer's did not would leave the peers' consumers polling. Arming reads only the step's row
count; the per-layer choice is fixed at the build, agreed over the TP group; a call that
does not fit the armed shape raises on every rank alike instead of falling back.
"""

from __future__ import annotations

import contextlib
from typing import Iterator, List, Optional, Tuple

import torch

from tensorrt_llm._torch.distributed.communicator import Distributed
from tensorrt_llm._torch.utils import Fp4QuantizedTensor
from tensorrt_llm.logger import logger

from ... import dispatch as _tp_agreement
from ...ops.comm import pool_publish_fp4quant as _pool
from ...ops.comm import pool_publish_fp4quant_fast as _pool_fast
from ...ops.comm import projection_publish as _publish
from ...sm107_defaults import env as _sm107_env
from ..projection_gathers.gathers import MuseSparkOpenTepGatedResidual, MuseSparkOpenTepGatherMoE

#: The rows of the decode steps this path arms. Above 448 rows the published join costs more
#: than the slice GEMMs save (generation-worker decode steps of 57..64 requests), so those
#: steps keep the built-in projections; the transports are sized to this bound.
MIN_ROWS, MAX_ROWS = _publish.MIN_ROWS, 448

#: GB300 TEP8 F11: ``MUSESPARK_OPEN_SM103_TEP8_PUBLISH_SPLITK_ONLY=1`` arms a TP8 build that the cuBLAS
#: producer census does not cover (``producer_refusal``: GB300's 152 SMs, the TP8 census ran on Rubin's 212) for the
#: rows the split-K producer serves alone, when that producer is selected and certified on this device
#: (``projection_publish._splitk_publisher``: ``MUSESPARK_OPEN_TEP8_PUBLISH_SPLITK=1``, wide64, and the
#: ``CERTIFIED_SPLITK_PRODUCERS_TP8`` key with this SM count). Steps of 33..64 rows (5..8 requests at K = 7) then
#: publish both slices from split-K 4 -- sm_103's 8-row pool / unpool cell's split_k, so every row keeps its
#: one-request bits -- and every larger step keeps the built-in replicated projections, as the build refusal gives
#: today; no cuBLAS publication ever runs. A 33..64-row call the split-K producer does not take raises on every rank
#: alike (never an uncertified cuBLAS publication). Unset: the build refuses exactly as before. Read at import;
#: rank-uniform (every rank reads the same env, files and device type).
SPLITK_ONLY_ENV = "MUSESPARK_OPEN_SM103_TEP8_PUBLISH_SPLITK_ONLY"
SPLITK_ONLY = _sm107_env(SPLITK_ONLY_ENV, "0") == "1"

#: GB300 TEP8 F11, 128-row steps = bs16 at K = 7: ``MUSESPARK_OPEN_SM103_TEP8_PUBLISH_WIDE=splitk|cublas``
#: (opt-in, default off) arms the same TP8 build for the 65..``WIDE_MAX_ROWS``-row steps
#: (``MUSESPARK_OPEN_SM103_TEP8_PUBLISH_WIDE_MAX_ROWS``, default 128 = 16 requests), which otherwise multiply the
#: whole replicated pool and unpool weights on every rank (64 MiB per site per layer):
#:   * ``splitk``: each slice publishes from the certified split-K producer in 64-row launches
#:     (``projection_publish.publish_projection_chunked``): every row keeps sm_103's TP8 8-row cell bits
#:     (split_k 4), i.e. the bits it gets at bs1..4; one launch per 64 rows, each element stored once;
#:   * ``splitk1``: the same launches at split_k 1 (``projection_publish.TP8_PUBLISH_SPLITK1_TACTICS``), the 64-row
#:     launches concurrent: every element one full-K accumulation in K order, bitwise equal to the built-in
#:     replicated cuBLAS GEMM (non-split-K nvjet at these rows on GB300); certified by the split-K census key;
#:   * ``cublas``: cuBLAS (``torch.mm`` into the slot) publishes, only when the GB300 TP8 cuBLAS census key
#:     (``projection_publish.CERTIFIED_PRODUCERS_TP8_SM103_WIDE``) covers this process.
#: 33..64-row steps publish only with ``SPLITK_ONLY`` also set (else they keep today's built-in path), so a
#: recipe can move its 128-row steps alone. Read at import; rank-uniform.
WIDE_ENV = "MUSESPARK_OPEN_SM103_TEP8_PUBLISH_WIDE"
WIDE = _sm107_env(WIDE_ENV, "").strip().lower()
if WIDE not in ("", "0", "splitk", "splitk1", "cublas"):
    raise ValueError(f"{WIDE_ENV} must be splitk, splitk1 or cublas, got {WIDE!r}")
WIDE = "" if WIDE == "0" else WIDE
#: ``MUSESPARK_OPEN_TEP8_ROUTE_TAIL`` naming ``pool_fork`` (default off): the 65..``WIDE_MAX_ROWS``-row
#: pool publications of ``WIDE=splitk`` with ``WIDE_ONE`` (one split-K launch, which reads only the weight before its
#: dependency wait) also turn the preparation stream's fork from the post-attention hop into a programmatic edge, as the
#: 33..64-row publications do under ``MUSESPARK_OPEN_TEP8_POOL_PROGRAMMATIC_FORK``. Launch timing only.
POOL_FORK_WIDE = "pool_fork" in [
    v.strip().lower() for v in (_sm107_env("MUSESPARK_OPEN_TEP8_ROUTE_TAIL", "") or "").split(",")
]
WIDE_MAX_ROWS_ENV = "MUSESPARK_OPEN_SM103_TEP8_PUBLISH_WIDE_MAX_ROWS"
WIDE_MAX_ROWS = int(_sm107_env(WIDE_MAX_ROWS_ENV, "") or 128)
if not 65 <= WIDE_MAX_ROWS <= MAX_ROWS:
    raise ValueError(f"{WIDE_MAX_ROWS_ENV} must be in 65..{MAX_ROWS}, got {WIDE_MAX_ROWS}")


def _pool_args(moe) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """(gain, global scale) exactly when the built-in ``prepare_expert_input`` would quantize a
    BF16 ``[33..448, 4096]`` pool output with flashinfer's fused ``rmsnorm_fp4quant``; else None.

    The built-in's conditions that do not depend on the call's tensor (which is a fresh,
    contiguous BF16 CUDA tensor of 33..448 rows on the armed path). Reads nothing that
    differs between ranks.
    """
    from tensorrt_llm._torch.modules.fused_ops.rmsnorm_fp4_quant import rmsnorm_fp4_quant_available
    from tensorrt_llm._torch.moe.fused_moe.moe_op_backend import TRTLLMOpBackend

    backend = getattr(moe.experts, "backend", moe.experts)
    if (
        not getattr(moe, "_pre_expert_quant_fused", True)
        or getattr(moe.experts, "comm", None) is not None
        or not isinstance(getattr(backend, "op_backend", None), TRTLLMOpBackend)
        or not getattr(backend, "has_nvfp4", False)
        or getattr(backend, "fc31_act_scale", None) is not None
        or MAX_ROWS > getattr(moe.experts, "moe_max_num_tokens", MAX_ROWS)
        or moe.expert_hidden_size != _pool.HIDDEN
        or not rmsnorm_fp4_quant_available()
    ):
        return None
    scale = getattr(backend, "fc31_input_scale", None)
    if scale is None or scale.numel() != 1 or scale.dtype != torch.float32:
        return None
    if moe._pre_expert_quant_gain is None:
        # The built-in's lazily cached gain, computed the built-in's way.
        moe._pre_expert_quant_gain = (moe.pre_expert_norm.weight.float() + 1).to(torch.bfloat16)
    gain = moe._pre_expert_quant_gain
    if (
        gain.dtype != torch.bfloat16
        or tuple(gain.shape) != (_pool.HIDDEN,)
        or not gain.is_contiguous()
    ):
        return None
    return gain, scale.reshape(1)


def _join_fits(join, next_norm, gain) -> bool:
    """Whether the built-in join of 33..448 rows runs its Triton kernel (``_fused_enabled`` and
    the operands' dtypes); the call's residual is checked per call."""
    return (
        bool(getattr(join, "_fused_enabled", False))
        and next_norm.use_gemma
        and next_norm.weight.dtype == torch.bfloat16
        and next_norm.weight.is_contiguous()
        and tuple(next_norm.weight.shape) == (_publish.UNPOOL_HIDDEN,)
        and (
            gain is None
            or (
                gain.dtype == torch.bfloat16
                and gain.is_contiguous()
                and tuple(gain.shape) == (_publish.UNPOOL_HIDDEN,)
            )
        )
    )


def _join_named_forks(module) -> None:
    """Join the dense GEMM plan's forks the site's dispatcher would have joined before its GEMM."""
    dispatcher = module.__dict__.get("_low_m_dispatcher")
    site = getattr(dispatcher, "site", None)
    if site is None:
        return
    site.plan.join()
    if site.plan.named_forks:
        site.plan.join_role(site.role)


class _ForkStream(torch.cuda.ExternalStream):
    """Opt-in: a layer's MoE preparation stream (the same CUDA stream) that records, while capturing,
    the nodes its last fork (``wait_stream``, the built-in ``prepare_moe_inputs``' fork after the post-attention hop)
    made it depend on, when they are exactly one kernel node: ``project`` may then make that edge programmatic."""

    fork_sources = None

    def wait_stream(self, stream):
        sources = None
        if torch.cuda.is_current_stream_capturing():
            deps = _publish.capture_dependencies(stream)
            if deps is not None and _publish.single_kernel_node(deps[0]):
                sources = deps[0]
        super().wait_stream(stream)
        self.fork_sources = sources


class PublishedProjections:
    """The decode steps of 33..448 rows on the published projections: armed per forward by
    ``DecodeTarget``.

    Logs once per row count and site that an armed call published, so a served log shows
    what the captured decode steps run.
    """

    def __init__(self, model, comm) -> None:
        self._layers = list(model.layers)
        self.mapping = self._layers[0].mapping
        self._comm = comm
        self.pool: Optional[_publish.PublishTransport] = None
        self.unpool: Optional[_publish.PublishTransport] = None
        self.pool_layers: Tuple[int, ...] = ()
        self.unpool_layers: Tuple[int, ...] = ()
        self._built = False
        self._refused: Optional[str] = None
        #: The largest step the build armed (``SPLITK_ONLY`` lowers it to the split-K producer's rows).
        self._max_rows = MAX_ROWS
        self._splitk_only = False
        #: The smallest step the build armed (``WIDE`` without ``SPLITK_ONLY`` raises it to 65).
        self._min_rows = MIN_ROWS
        #: The producer of the 65..``_max_rows``-row slices under ``WIDE`` ("splitk" | "cublas" | "").
        self._wide = ""
        self._armed = False
        self._rows = 0
        self._reported = set()
        #: Slots published in the current forward and not consumed yet.
        self._unconsumed = 0

    @property
    def is_armed(self) -> bool:
        return self._armed

    def takes(self, rows: int) -> bool:
        """Whether a decode forward of ``rows`` rows runs on the published projections.

        33..448 rows, unless the build refused, or the forward is captured before the first
        eager armed forward built the transports (every rank captures the same graphs, so
        every rank answers alike).
        """
        if not self._min_rows <= rows <= self._max_rows or self._refused is not None:
            return False
        if not self._built and (
            torch.cuda.is_current_stream_capturing() or torch.compiler.is_compiling()
        ):
            logger.warning_once(
                "[musespark_open] projection_publish: a decode forward of 33..448 rows was captured "
                "before an eager one built the transports; it runs the built-in projections",
                key="musespark_open.projection_publish.unbuilt",
            )
            return False
        return True

    @contextlib.contextmanager
    def armed(self, rows: int) -> Iterator[None]:
        """Arm every publishing layer for one decode forward of ``rows`` rows (building the
        transports first if this is the first armed forward); disarm on any exit.

        Raises:
            RuntimeError: if the forward returned with a published slot that no consumer took
                (a slot is never read through the multicast address, and an unconsumed one
                would hold its data into the buffer's next call).
        """
        if not self._built:
            self._build()
        if self._refused is not None or not self._min_rows <= rows <= self._max_rows:
            # Refused, or above a split-K-only build's rows (only the building forward can get here so: takes()
            # answers by the build afterwards): the built-in projections, on every rank alike.
            yield
            return
        self._armed = True
        self._rows = int(rows)
        self._unconsumed = 0
        try:
            yield
            if self._unconsumed:
                raise RuntimeError(
                    f"[musespark_open] projection_publish: a {rows}-row decode forward returned with "
                    f"{self._unconsumed} published slot(s) no consumer took"
                )
        finally:
            self._armed = False
            self._rows = 0
            self._unconsumed = 0

    def _build(self) -> None:
        """Choose the publishing layers, build both transports, assign buffers (collective).

        Every refusal is agreed over the TP group: the layer choice and the producer check
        through ``agreed_refusal``, a transport that cannot be built because its
        construction raises on every rank alike.
        """
        self._built = True
        layers = self._layers
        pool_layers: List[int] = []
        unpool_layers: List[int] = []
        for index, layer in enumerate(layers):
            moe = layer.feed_forward
            if isinstance(moe, MuseSparkOpenTepGatherMoE) and _pool_args(moe) is not None:
                pool_layers.append(index)
            if index + 1 < len(layers) and isinstance(layer.add_ffn, MuseSparkOpenTepGatedResidual):
                gain = (
                    layer.post_ffn_norm.gain()
                    if callable(getattr(layer.post_ffn_norm, "gain", None))
                    else None
                )
                if _join_fits(layer.add_ffn, layers[index + 1].pre_qkv_proj_norm, gain):
                    unpool_layers.append(index)
        local = (tuple(pool_layers), tuple(unpool_layers))
        everyone = Distributed.get(self.mapping).tp_allgather(local, small_payload=True)
        reason = None
        if any(tuple(map(tuple, other)) != local for other in everyone):
            reason = "the TP ranks chose different publishing layers"
        elif len(pool_layers) < 2 or len(unpool_layers) < 2:
            reason = (
                f"fewer than two publishing layers (pool {len(pool_layers)}, unpool "
                f"{len(unpool_layers)})"
            )
        else:
            reason = _publish.producer_refusal(
                torch.device("cuda", torch.cuda.current_device()), self.mapping.tp_size
            )
            if reason is not None and WIDE and self.mapping.tp_size == 8:
                reason = self._arm_wide(reason)
            elif reason is not None and SPLITK_ONLY and self.mapping.tp_size == 8:
                if _publish._splitk_publisher() is not None:
                    logger.info(
                        f"[musespark_open] projection_publish: {SPLITK_ONLY_ENV}=1: the cuBLAS producer is "
                        f"not certified here ({reason}); {MIN_ROWS}..{_publish.SPLITK_MAX_ROWS}-row steps "
                        "publish from the certified split-K producer only, larger steps keep the built-in "
                        "projections"
                    )
                    reason = None
                    self._max_rows = _publish.SPLITK_MAX_ROWS
                    self._splitk_only = True
                else:
                    reason = f"{reason}; {SPLITK_ONLY_ENV}=1 but the split-K producer is not certified here"
        reason = _tp_agreement.agreed_refusal(self.mapping, reason)
        if reason is not None:
            self._max_rows, self._splitk_only, self._min_rows, self._wide = (
                MAX_ROWS,
                False,
                MIN_ROWS,
                "",
            )
        if reason is None:
            try:
                self.pool = _publish.PublishTransport(
                    self.mapping,
                    _publish.local_columns(_publish.POOL_HIDDEN, self.mapping.tp_size),
                    MAX_ROWS,
                    comm=self._comm,
                )
                self.unpool = _publish.PublishTransport(
                    self.mapping,
                    _publish.local_columns(_publish.UNPOOL_HIDDEN, self.mapping.tp_size),
                    MAX_ROWS,
                    comm=self._comm,
                )
            except RuntimeError as error:
                # PublishTransport agrees its outcome over the group before it raises, so
                # every rank lands here alike.
                self.pool = self.unpool = None
                reason = f"a transport could not be built: {error}"
        if reason is not None:
            self._refused = reason
            logger.warning(
                f"[musespark_open] projection_publish: not armed ({reason}); 33..448-row decode "
                "steps run the built-in projections"
            )
            return
        for index, buffer in zip(pool_layers, _publish.buffer_sequence(len(pool_layers))):
            layers[index].feed_forward._published_pool_buffer = buffer
        for index, buffer in zip(unpool_layers, _publish.buffer_sequence(len(unpool_layers))):
            layers[index].feed_forward._published_unpool_buffer = buffer
            layers[index].add_ffn._published_unpool_buffer = buffer
        self.pool_layers = tuple(pool_layers)
        self.unpool_layers = tuple(unpool_layers)
        self.pool.start_guard_watch("pool")
        self.unpool.start_guard_watch("unpool")
        logger.info(
            f"[musespark_open] projection_publish: decode steps of {MIN_ROWS}..{MAX_ROWS} rows publish "
            f"the pool slice from {len(pool_layers)} layers and the unpool slice from "
            f"{len(unpool_layers)} layers into multicast transports "
            f"({(self.pool.nbytes + self.unpool.nbytes) / 2**20:.1f} MiB per rank, "
            f"{(self.pool.allocated + self.unpool.allocated) / 2**20:.1f} MiB of device memory)"
        )

    def _arm_wide(self, reason: str) -> Optional[str]:
        """``WIDE``: lift the TP8 cuBLAS census refusal for 65..``WIDE_MAX_ROWS``-row steps (and 33..64 with
        ``SPLITK_ONLY``) when the chosen producer is certified here; else the refusal, extended. Same answer on every
        rank (same env, files and device type); agreed by the caller."""
        splitk = _publish._splitk_publisher() is not None
        if WIDE in ("splitk", "splitk1") and not splitk:
            return f"{reason}; {WIDE_ENV}={WIDE} but the split-K producer is not certified here"
        if WIDE == "splitk1":
            k1_reason = _publish.splitk1_refusal()
            if k1_reason is not None:
                return f"{reason}; {WIDE_ENV}=splitk1: {k1_reason}"
        if WIDE == "cublas":
            wide_reason = _publish.wide_producer_refusal(
                torch.device("cuda", torch.cuda.current_device())
            )
            if wide_reason is not None:
                return f"{reason}; {WIDE_ENV}=cublas: {wide_reason}"
        if SPLITK_ONLY and not splitk:
            return f"{reason}; {SPLITK_ONLY_ENV}=1 but the split-K producer is not certified here"
        self._wide = WIDE
        self._max_rows = WIDE_MAX_ROWS
        self._min_rows = MIN_ROWS if SPLITK_ONLY else _publish.SPLITK_MAX_ROWS + 1
        self._splitk_only = False
        logger.info(
            f"[musespark_open] projection_publish: {WIDE_ENV}={WIDE}: the TP8 cuBLAS census does not cover "
            f"this device ({reason}); {self._min_rows}..{self._max_rows}-row steps publish "
            + (f"(33..64 from split-K, {SPLITK_ONLY_ENV}=1) " if SPLITK_ONLY else "")
            + f"65..{self._max_rows} from "
            + {
                "splitk": "the certified split-K producer in 64-row launches",
                "splitk1": "split_k-1 64-row launches (bitwise = the built-in replicated GEMM)",
                "cublas": "GB300-certified cuBLAS",
            }[WIDE]
            + "; other steps keep the built-in projections"
        )
        return None

    def _report(self, site: str, rows: int) -> None:
        if (site, rows) in self._reported:
            return
        self._reported.add((site, rows))
        logger.info(
            f"[musespark_open] projection_publish: a {rows}-row decode step publishes the {site} "
            "slice from its GEMM"
        )

    def _check_rows(self, tensor: torch.Tensor, what: str) -> int:
        rows = tensor.shape[0] if tensor.dim() == 2 else -1
        if rows != self._rows or tensor.dtype != torch.bfloat16 or not tensor.is_contiguous():
            raise RuntimeError(
                f"[musespark_open] projection_publish: armed for {self._rows} rows, the {what} got "
                f"{tuple(tensor.shape)} {tensor.dtype} contiguous={tensor.is_contiguous()}"
            )
        return rows

    def project(self, moe, module, hidden_states: torch.Tensor) -> Optional[torch.Tensor]:
        """The slot the rank's slice GEMM of ``module`` just published into, or None when this
        layer's site does not publish."""
        if module is moe.pooler:
            site, transport = "pool", self.pool
            buffer = getattr(moe, "_published_pool_buffer", None)
        elif module is moe.unpooler:
            site, transport = "unpool", self.unpool
            buffer = getattr(moe, "_published_unpool_buffer", None)
        else:
            return None
        if buffer is None:
            return None
        rows = self._check_rows(hidden_states, f"{site} projection")
        slot = transport.slot(buffer, rows)
        columns = transport.columns
        begin = self.mapping.tp_rank * columns
        _join_named_forks(module)
        weight = module.weight[begin : begin + columns]
        if self._splitk_only and _publish._splitk_tactic(hidden_states, weight, slot) is None:
            raise RuntimeError(
                f"[musespark_open] projection_publish: {SPLITK_ONLY_ENV}=1 armed a {rows}-row step whose {site} "
                f"slice the split-K producer does not take (hidden {tuple(hidden_states.shape)}, weight "
                f"{tuple(weight.shape)}); the cuBLAS producer is not certified here"
            )
        if self._wide and rows > _publish.SPLITK_MAX_ROWS:
            if (
                POOL_FORK_WIDE
                and site == "pool"
                and self._wide == "splitk"
                and getattr(_publish, "WIDE_ONE", False)
                and getattr(_publish, "TEP8_POOL_PROGRAMMATIC", False)
                and _publish.wide_splitk_tactic(hidden_states.shape[1], weight.shape[0], rows)
                is not None
            ):
                self._programmatic_pool_fork(moe, hidden_states, weight, slot, wide=True)
            if self._wide in ("splitk", "splitk1"):
                chunked = (
                    _publish.publish_projection_chunked
                    if self._wide == "splitk"
                    else _publish.publish_projection_chunked_k1
                )
                if not chunked(hidden_states, weight, slot):
                    raise RuntimeError(
                        f"[musespark_open] projection_publish: {WIDE_ENV}={self._wide} armed a {rows}-row step whose "
                        f"{site} slice the split-K producer does not take (hidden {tuple(hidden_states.shape)}, "
                        f"weight {tuple(weight.shape)})"
                    )
            else:
                torch.mm(hidden_states, weight.t(), out=slot)
            self._unconsumed += 1
            self._report(site, rows)
            return slot
        if self._wide and _publish._splitk_tactic(hidden_states, weight, slot) is None:
            raise RuntimeError(
                f"[musespark_open] projection_publish: {WIDE_ENV}={self._wide} with {SPLITK_ONLY_ENV}=1 armed a "
                f"{rows}-row step whose {site} slice the split-K producer does not take"
            )
        if site == "pool" and getattr(_publish, "TEP8_POOL_PROGRAMMATIC", False):
            self._programmatic_pool_fork(moe, hidden_states, weight, slot)
        _publish.publish_projection(hidden_states, weight, slot)
        self._unconsumed += 1
        self._report(site, rows)
        return slot

    def _programmatic_pool_fork(self, moe, hidden_states, weight, slot, wide: bool = False) -> None:
        """While capturing, turn the preparation stream's fork edge from the post-attention hop into a programmatic
        edge, when the split-K producer (which waits on its prerequisite grid before reading) publishes this call."""
        stream = getattr(moe, "_prepare_stream", None)
        sources = getattr(stream, "fork_sources", None)
        if (
            not isinstance(stream, _ForkStream)
            or sources is None
            or not torch.cuda.is_current_stream_capturing()
        ):
            return
        stream.fork_sources = None
        if torch.cuda.current_stream().cuda_stream != stream.cuda_stream:
            return
        if not wide and _publish._splitk_tactic(hidden_states, weight, slot) is None:
            return
        try:
            changed = _publish.programmatic_from(stream, sources)
        except RuntimeError as error:
            logger.warning_once(
                f"{error}; the pool GEMM keeps the full fork edge",
                key="musespark_open.projection_publish.programmatic_fork_failed",
            )
            return
        if changed and (self._rows, "programmatic") not in self._reported:
            self._reported.add((self._rows, "programmatic"))
            logger.info(
                f"[musespark_open] projection_publish: {self._rows}-row steps launch the pool GEMM as a programmatic "
                f"dependent of the post-attention hop ({_publish.TEP8_POOL_PROGRAMMATIC_ENV}=1)"
            )

    def consume_pool(self, moe, pooled: torch.Tensor) -> Optional[Fp4QuantizedTensor]:
        """The pre-expert NVFP4 input from the published pool slot ``pooled``, or None when
        ``pooled`` is not this layer's slot."""
        buffer = getattr(moe, "_published_pool_buffer", None)
        if buffer is None or not self.pool.is_slot(pooled, buffer, self._rows):
            return None
        args = _pool_args(moe)
        if args is None:
            raise RuntimeError(
                f"[musespark_open] projection_publish: layer {moe.layer_idx}'s pool slice was "
                "published but its pre-expert quantization no longer fits"
            )
        gain, global_scale = args
        if _pool_fast.ENABLED and self.pool.world == 8:
            # MUSESPARK_OPEN_TEP8_POOL_QUANT_FAST=1: the same consumer four threads wide per row (same bits)
            fp4, scale = _pool_fast.pool_publish_rmsnorm_fp4quant_fast(
                self.pool,
                buffer,
                self._rows,
                gain,
                global_scale,
                moe.pre_expert_norm.variance_epsilon,
            )
        else:
            fp4, scale = _pool.pool_publish_rmsnorm_fp4quant(
                self.pool,
                buffer,
                self._rows,
                gain,
                global_scale,
                moe.pre_expert_norm.variance_epsilon,
            )
        self._unconsumed -= 1
        return Fp4QuantizedTensor(fp4, scale, is_sf_swizzled=False)

    def consume_unpool(
        self,
        join,
        residual: torch.Tensor,
        branch: torch.Tensor,
        eps: float,
        next_norm,
        gain: Optional[torch.Tensor],
    ):
        """The post-FFN join's ``(updated, next_input)`` from the published unpool slot
        ``branch``, or None when ``branch`` is not this layer's slot."""
        buffer = getattr(join, "_published_unpool_buffer", None)
        if buffer is None or not self.unpool.is_slot(branch, buffer, self._rows):
            return None
        rows = self._rows
        if not (
            _join_fits(join, next_norm, gain)
            and residual.dim() == 2
            and tuple(residual.shape) == (rows, _publish.UNPOOL_HIDDEN)
            and residual.dtype == torch.float32
            and residual.is_contiguous()
        ):
            raise RuntimeError(
                "[musespark_open] projection_publish: the post-FFN join was handed a published "
                f"unpool slot but the call is not the built-in Triton join's (residual "
                f"{tuple(residual.shape)} {residual.dtype}); the unpool GEMM already published"
            )
        alpha, beta = join.coefficients()
        joined = _publish.unpool_publish_join(
            self.unpool,
            buffer,
            rows,
            residual,
            gain,
            alpha,
            beta,
            next_norm.weight,
            eps,
            next_norm.variance_epsilon,
            join._preqkv_norm_fp32,
        )
        self._unconsumed -= 1
        return joined


def check(model, layer_kwargs: dict) -> None:
    """Whether ``install`` may run on ``model``; changes nothing.

    Raises:
        ValueError: if the model is not TP4 or TP8 (two trays, the TP8
            census's producer), the kernels cannot be built here, or the
            projection gathers did not fuse both sites (this path rides their classes).
    """
    layers = list(model.layers)
    mapping = layers[0].mapping
    if mapping.tp_size not in _publish.WORLDS:
        raise ValueError(
            f"[musespark_open] projection_publish serves TP{'/TP'.join(map(str, _publish.WORLDS))}, "
            f"got TP{mapping.tp_size}"
        )
    if not (_pool.available() and _publish.available()):
        raise ValueError(
            "[musespark_open] projection_publish needs CuTe DSL, flashinfer's RMSNormFP4QuantKernel "
            "and Triton"
        )
    if not (layer_kwargs.get("fused_unpool_gather") and layer_kwargs.get("fused_pool_gather")):
        raise ValueError(
            "[musespark_open] projection_publish defers both projections through projection_gathers, "
            "which did not fuse both sites here"
        )
    for layer in layers:
        if not isinstance(layer.feed_forward, MuseSparkOpenTepGatherMoE) or not isinstance(
            layer.add_ffn, MuseSparkOpenTepGatedResidual
        ):
            raise ValueError(
                f"[musespark_open] projection_publish rides projection_gathers' MoE and join classes, "
                f"which layer {layer.layer_idx} does not run"
            )


def install(model) -> PublishedProjections:
    """Hand one ``PublishedProjections`` to every layer's MoE and post-FFN join.

    Collective over the TP group (the transports' communicator split); call ``check``
    first, agreed over the group. The transports themselves are built at the first armed
    forward.
    """
    from tensorrt_llm._torch.distributed.ops import _get_mnnvl_workspace_comm

    layers = list(model.layers)
    published = PublishedProjections(model, _get_mnnvl_workspace_comm(layers[0].mapping))
    for layer in layers:
        layer.feed_forward._published = published
        layer.add_ffn._published = published
    if getattr(_publish, "TEP8_POOL_PROGRAMMATIC", False) and layers[0].mapping.tp_size == 8:
        # Every layer's preparation stream records its fork sources (the same CUDA stream, rewrapped)
        wrapped = 0
        for layer in layers:
            moe = layer.feed_forward
            base = getattr(moe, "_prepare_stream", None)
            if base is not None and not isinstance(base, _ForkStream):
                moe._prepare_stream = _ForkStream(base.cuda_stream, device=base.device)
                wrapped += 1
        logger.info(
            f"[musespark_open] projection_publish: {_publish.TEP8_POOL_PROGRAMMATIC_ENV}=1, {wrapped} layers' MoE "
            "preparation streams record their fork for a programmatic pool GEMM edge"
        )
    logger.info(
        f"[musespark_open] projection_publish: decode steps of {MIN_ROWS}..{MAX_ROWS} rows in "
        f"{len(layers)} layers will publish the pool / unpool slices from their GEMMs (transports "
        "built at the first armed forward)"
    )
    return published
