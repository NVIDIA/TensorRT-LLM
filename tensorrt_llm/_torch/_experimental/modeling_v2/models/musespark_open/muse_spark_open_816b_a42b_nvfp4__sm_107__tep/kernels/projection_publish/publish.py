# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fast path ``projection_publish``: decode steps of 33..448 rows (5 to 56 requests at K = 7)
on column-sharded pool / unpool projections that publish from the GEMM, TEP4 or TEP8.

From 33 rows the built-in MoE multiplies the whole replicated pool (8192 -> 4096) and
unpool (4096 -> 8192) weights on every rank (67 MB each per rank), and ``projection_gathers``
stops at 8 rows. While ``DecodeTarget`` arms this path for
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
import os
from typing import Iterator, List, Optional, Tuple

import torch

from tensorrt_llm._torch.distributed.communicator import Distributed
from tensorrt_llm._torch.utils import Fp4QuantizedTensor
from tensorrt_llm.logger import logger

from ... import dispatch as _tp_agreement
from ...ops.comm import pool_publish_fp4quant as _pool
from ...ops.comm import projection_publish as _publish
from ..projection_gathers.gathers import MuseSparkOpenTepGatedResidual, MuseSparkOpenTepGatherMoE

#: The rows of the decode steps this path arms; the transports are sized to this bound.
#: Default 448 (5..56 requests at K = 7). MUSESPARK_OPEN_PROJECTION_PUBLISH_MAX_ROWS
#: raises it up to the comm layer's bound (512 = 64 requests): at 456..512 rows the built-in projections
#: cost more than the published path (replicated pool / unpool
#: weights on every rank, two standalone norm / quant kernels). Rows above 448 need the TP8 producer
#: census at those rows (the census key is unchanged).
MAX_ROWS_DEFAULT = 448
MIN_ROWS = _publish.MIN_ROWS
MAX_ROWS = int(os.environ.get("MUSESPARK_OPEN_PROJECTION_PUBLISH_MAX_ROWS", "") or MAX_ROWS_DEFAULT)
if not MIN_ROWS <= MAX_ROWS <= _publish.MAX_ROWS:
    raise ValueError(
        f"MUSESPARK_OPEN_PROJECTION_PUBLISH_MAX_ROWS={MAX_ROWS} outside {MIN_ROWS}..{_publish.MAX_ROWS}"
    )
#: With MAX_ROWS above 448, the steps of up to 448 rows keep today's
#: transports (sized to 448 rows: the same kernels, the same bits and the same cost as stock), and only
#: the 449..MAX_ROWS-row steps publish into a second pair sized to MAX_ROWS ("split"). Chosen per forward
#: from the row count alone, so every captured graph bakes in one pair, on every rank alike.
SPLIT_ROWS = MAX_ROWS_DEFAULT
SPLIT = MAX_ROWS > SPLIT_ROWS
if MAX_ROWS != MAX_ROWS_DEFAULT:
    logger.info(
        f"[musespark_open] projection_publish: MAX_ROWS {MAX_ROWS} (env; default {MAX_ROWS_DEFAULT}); "
        + (
            f"split transports: {MIN_ROWS}..{SPLIT_ROWS}-row steps on the {SPLIT_ROWS}-row pair, "
            f"{SPLIT_ROWS + 1}..{MAX_ROWS} on a {MAX_ROWS}-row pair"
            if SPLIT
            else f"one {MAX_ROWS}-row pair for every step"
        )
    )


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
    """With ``projection_publish.TEP8_POOL_PROGRAMMATIC``: a layer's MoE preparation stream (the
    same CUDA stream) that records, while capturing, the nodes its last fork (``wait_stream``, the
    built-in ``prepare_moe_inputs``' fork after the post-attention hop) made it depend on, when
    they are exactly one kernel node: ``project`` may then make that edge programmatic."""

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
        #: SPLIT: the pair the 449..MAX_ROWS-row steps publish into (None: those steps run the
        #: built-in projections, as stock does).
        self.pool_wide: Optional[_publish.PublishTransport] = None
        self.unpool_wide: Optional[_publish.PublishTransport] = None
        self._wide_refused: Optional[str] = None
        #: The pair the armed forward uses (``armed``).
        self._pool_t: Optional[_publish.PublishTransport] = None
        self._unpool_t: Optional[_publish.PublishTransport] = None
        self.pool_layers: Tuple[int, ...] = ()
        self.unpool_layers: Tuple[int, ...] = ()
        self._built = False
        self._refused: Optional[str] = None
        self._armed = False
        self._rows = 0
        self._reported = set()
        #: Slots published in the current forward and not consumed yet.
        self._unconsumed = 0
        #: ``decode_qkv_mxfp8``'s records, when it is installed: the joins of the layers it
        #: targets (``_decode_qkv_target``) also write the next input in MXFP8 for it.
        self.decode_qkv = None

    @property
    def is_armed(self) -> bool:
        return self._armed

    def takes(self, rows: int) -> bool:
        """Whether a decode forward of ``rows`` rows runs on the published projections.

        33..448 rows, unless the build refused, or the forward is captured before the first
        eager armed forward built the transports (every rank captures the same graphs, so
        every rank answers alike). From ``projection_publish.publish_min_rows()`` instead of 33
        (``tep8_publish_splitk``'s MIN_ROWS, split-K producer only): the 2..4-request steps then
        publish and join as 5..8-request steps do, and the 9..32-row gathers stand down for them
        (``MuseSparkOpenTepGatherMoE`` and the join take an armed publication first).
        """
        if rows < MIN_ROWS and rows < _publish.publish_min_rows():
            return False
        if rows > MAX_ROWS or self._refused is not None:
            return False
        if SPLIT and rows > SPLIT_ROWS and self._wide_refused is not None:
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
        if self._refused is not None:
            yield
            return
        wide = int(rows) > self.pool.max_rows
        if wide and self.pool_wide is None:
            # SPLIT, the wide pair refused (agreed over the group): these rows run the built-in
            # projections on every rank alike, as stock's 449..512-row steps do.
            yield
            return
        self._pool_t, self._unpool_t = (
            (self.pool_wide, self.unpool_wide) if wide else (self.pool, self.unpool)
        )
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
            self._pool_t = self._unpool_t = None
            if self.decode_qkv is not None:
                self.decode_qkv.discard()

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
        reason = _tp_agreement.agreed_refusal(self.mapping, reason)
        narrow_rows = SPLIT_ROWS if SPLIT else MAX_ROWS
        if reason is None:
            try:
                # Built first and in stock's order, so the <=448-row pair is the stock pair.
                self.pool = _publish.PublishTransport(
                    self.mapping,
                    _publish.local_columns(_publish.POOL_HIDDEN, self.mapping.tp_size),
                    narrow_rows,
                    comm=self._comm,
                )
                self.unpool = _publish.PublishTransport(
                    self.mapping,
                    _publish.local_columns(_publish.UNPOOL_HIDDEN, self.mapping.tp_size),
                    narrow_rows,
                    comm=self._comm,
                )
            except RuntimeError as error:
                # PublishTransport agrees its outcome over the group before it raises, so
                # every rank lands here alike.
                self.pool = self.unpool = None
                reason = f"a transport could not be built: {error}"
        if reason is None and SPLIT:
            try:
                self.pool_wide = _publish.PublishTransport(
                    self.mapping,
                    _publish.local_columns(_publish.POOL_HIDDEN, self.mapping.tp_size),
                    MAX_ROWS,
                    comm=self._comm,
                )
                self.unpool_wide = _publish.PublishTransport(
                    self.mapping,
                    _publish.local_columns(_publish.UNPOOL_HIDDEN, self.mapping.tp_size),
                    MAX_ROWS,
                    comm=self._comm,
                )
            except RuntimeError as error:
                # Agreed over the group like the narrow pair: every rank keeps the built-in
                # projections at 449..MAX_ROWS rows alike.
                self.pool_wide = self.unpool_wide = None
                self._wide_refused = f"the {MAX_ROWS}-row transports could not be built: {error}"
                logger.warning(
                    f"[musespark_open] projection_publish: {self._wide_refused}; "
                    f"{SPLIT_ROWS + 1}..{MAX_ROWS}-row decode steps run the built-in projections"
                )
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
        pairs = [(self.pool, self.unpool)]
        if self.pool_wide is not None:
            self.pool_wide.start_guard_watch("pool_wide")
            self.unpool_wide.start_guard_watch("unpool_wide")
            pairs.append((self.pool_wide, self.unpool_wide))
            # The pool consumer is compiled per transport capacity (CuTe, cached): compile the
            # wide pair's here, eagerly, so a 449..MAX_ROWS-row forward never compiles under a
            # capture (stock compiles its one capacity at its first armed forward, also eager).
            compile_fn = getattr(_pool, "_compile", None)
            if compile_fn is not None and not torch.cuda.is_current_stream_capturing():
                compile_fn(
                    self.pool_wide.device.index,
                    self.pool_wide.world,
                    self.pool_wide.max_rows,
                    False,
                    int(_publish.GUARD_NS),
                    False,
                    bool(getattr(_pool, "_NORM_PREFETCH", False)),
                )
        top = MAX_ROWS if self._wide_refused is None else SPLIT_ROWS
        logger.info(
            f"[musespark_open] projection_publish: decode steps of {MIN_ROWS}..{top} rows publish "
            f"the pool slice from {len(pool_layers)} layers and the unpool slice from "
            f"{len(unpool_layers)} layers into multicast transports ("
            + " + ".join(
                f"{p.max_rows}-row pair {(p.nbytes + u.nbytes) / 2**20:.1f} MiB per rank, "
                f"{(p.allocated + u.allocated) / 2**20:.1f} MiB of device memory"
                for p, u in pairs
            )
            + ")"
        )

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
            site, transport = "pool", self._pool_t
            buffer = getattr(moe, "_published_pool_buffer", None)
        elif module is moe.unpooler:
            site, transport = "unpool", self._unpool_t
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
        if site == "pool" and getattr(_publish, "TEP8_POOL_PROGRAMMATIC", False):
            self._programmatic_pool_fork(moe, hidden_states, weight, slot)
        _publish.publish_projection(hidden_states, weight, slot)
        self._unconsumed += 1
        self._report(site, rows)
        return slot

    def _programmatic_pool_fork(self, moe, hidden_states, weight, slot) -> None:
        """While capturing, turn the preparation stream's fork edge from the post-attention hop
        into a programmatic edge, when the split-K producer (which waits on its prerequisite grid
        before reading) publishes this call."""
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
        if _publish._splitk_tactic(hidden_states, weight, slot) is None:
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
                "dependent of the post-attention hop (tep8_pool_programmatic)"
            )

    def consume_pool(self, moe, pooled: torch.Tensor) -> Optional[Fp4QuantizedTensor]:
        """The pre-expert NVFP4 input from the published pool slot ``pooled``, or None when
        ``pooled`` is not this layer's slot."""
        buffer = getattr(moe, "_published_pool_buffer", None)
        if buffer is None or not self._pool_t.is_slot(pooled, buffer, self._rows):
            return None
        args = _pool_args(moe)
        if args is None:
            raise RuntimeError(
                f"[musespark_open] projection_publish: layer {moe.layer_idx}'s pool slice was "
                "published but its pre-expert quantization no longer fits"
            )
        gain, global_scale = args
        fp4, scale = _pool.pool_publish_rmsnorm_fp4quant(
            self._pool_t,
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
        if buffer is None or not self._unpool_t.is_slot(branch, buffer, self._rows):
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
        target = getattr(join, "_decode_qkv_target", None)
        if self.decode_qkv is not None and target is not None:
            updated, next_input, values, scales = _publish.unpool_publish_join_mxfp8(
                self._unpool_t,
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
            self.decode_qkv.offer(target, next_input, values, scales)
            self._unconsumed -= 1
            return updated, next_input
        # pdlB: a capture layer's join also stores the DFlash capture view capture_fold handed it
        # (``_capture_fold``) when the cluster join runs; else capture_fold makes the built-in capture.
        capture = getattr(join, "_capture_fold", None)
        joined = _publish.unpool_publish_join(
            self._unpool_t,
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
            capture=capture,
        )
        if capture is not None and _publish.capture_stored():
            join._capture_stored = True
        self._unconsumed -= 1
        return joined


def check(model, layer_kwargs: dict) -> None:
    """Whether ``install`` may run on ``model``; changes nothing.

    Raises:
        ValueError: if the model is not TP4 or TP8 (two trays, with the TP8 census's
            producer), the kernels cannot be built here, or the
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
        # Every layer's preparation stream records its fork sources (the same stream, rewrapped).
        wrapped = 0
        for layer in layers:
            moe = layer.feed_forward
            base = getattr(moe, "_prepare_stream", None)
            if base is not None and not isinstance(base, _ForkStream):
                moe._prepare_stream = _ForkStream(base.cuda_stream, device=base.device)
                wrapped += 1
        logger.info(
            f"[musespark_open] projection_publish: tep8_pool_programmatic: {wrapped} layers' MoE "
            "preparation streams record their fork for a programmatic pool GEMM edge"
        )
    logger.info(
        f"[musespark_open] projection_publish: decode steps of {MIN_ROWS}..{MAX_ROWS} rows in "
        f"{len(layers)} layers will publish the pool / unpool slices from their GEMMs (transports "
        "built at the first armed forward)"
    )
    return published
