# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sync Ulysses for MiniMax-H3 whose ranks store into each other's receive buffers.

``wrap_parallel_attention`` returns this wrapper for a sync-Ulysses layer that passes the layer
check, and ``H3UlyssesAttention`` otherwise. The wrapper uses the peer-write exchange for the
groups and calls that pass their own checks and runs the all-to-all exchange of its base class
for the others:

* layer (``wrap_peer_write_attention``, at construction): an FA4 adapter and a runtime that
  owns the exchange;
* group (``UlyssesPeerWrite.prepare``, collective, once the weights are loaded): the Ulysses
  group is the world group, on one node, with 2, 4 or 8 ranks, SM100 on every rank, peer
  access, native peer atomics and symmetric memory;
* call (``_peer_write_decline``): BF16, batch 1, heads divisible by the ranks, a power-of-two
  head dimension, no autograd, no adapter input besides the key-padding mask.

Every check reads facts that all ranks of the group share, so the ranks decide alike.

Only a pipeline prepares the exchange (``H3PipelineBase.post_load_weights``), so a model built
without one keeps the all-to-all exchange. There is no CUDA-graph check for the same reason:
MiniMax-H3 pipelines refuse CUDA graphs.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist

from tensorrt_llm._torch.visual_gen.parallel.ulysses_peer_write import UlyssesPeerWrite
from tensorrt_llm.logger import logger

from ....catalog.comm.ulysses_peer_write import ulysses_peer_write_output, ulysses_peer_write_qkv
from .attention_adapters.fa4 import H3FA4Attention
from .ulysses_attention import H3UlyssesAttention

if TYPE_CHECKING:
    from .attention_adapters.runtime import H3AttentionRuntime

# Adapters with a peer-write path: dense BF16 attention whose forward takes and returns
# rows-first tensors and needs nothing but Q/K/V and the padding inputs below.
_PEER_WRITE_ADAPTERS = (H3FA4Attention,)
# The padding inputs describe the full sequence and reach the inner adapter unchanged.
_PEER_WRITE_KWARGS = frozenset({"batch_size", "seq_len", "seq_len_kv", "key_padding_mask"})
# What a declining layer or call keeps: the first half of its one log line.
_KEEPS_ALL_TO_ALL = "keeps the all-to-all exchange"


def _log_decline(group: Any, keeps: str, reason: str) -> None:
    """Report once per reason, from the group's first rank, what a layer or a call keeps.

    Never call it from code a compiled block traces: guard the call with
    ``torch.compiler.is_compiling()``.
    """
    if dist.get_rank(group) != 0:
        return
    logger.info_once(
        f"MiniMax-H3 Ulysses attention {keeps}: {reason}.",
        key=("h3_ulysses_peer_write", id(group), keeps, reason),
    )


class H3UlyssesPeerWriteExchanges:
    """Peer-write Ulysses exchanges of a pipeline, one per process group, on ``H3AttentionRuntime``.

    A layer takes its exchange when it is built, which allocates nothing. Until ``prepare()``
    has run on every rank of the group, and again after ``cleanup()``, the exchange is not
    available and the layers run the all-to-all exchange.
    """

    def __init__(self) -> None:
        self.exchanges: dict[Any, UlyssesPeerWrite] = {}

    def get_exchange(self, group: Any) -> UlyssesPeerWrite:
        """Return the exchange of ``group``, creating it once.

        Args:
            group: Ulysses process group.
        """
        exchange = self.exchanges.get(group)
        if exchange is None:
            # prepare() resolves the device index from the current CUDA device.
            exchange = UlyssesPeerWrite(group, torch.device("cuda"))
            self.exchanges[group] = exchange
        return exchange

    def prepare(self) -> None:
        """Collectively decide, per group, whether its ranks can use the exchange.

        Every rank calls it at the same point of loading and outside compiled code: after the
        weights are on the GPU and before the first forward. Repeated calls return at once.
        """
        for exchange in self.exchanges.values():
            exchange.prepare()

    def cleanup(self) -> None:
        """Collectively release the receive buffers; ``prepare()`` arms the exchanges again."""
        for exchange in self.exchanges.values():
            exchange.release()


class H3UlyssesPeerWriteAttention(H3UlyssesAttention):
    """Sync Ulysses around an H3 adapter with the peer-write exchange where a call can use it."""

    def __init__(self, inner: Any, group: Any, exchange: UlyssesPeerWrite) -> None:
        """Initialize the wrapper.

        Args:
            inner: Underlying local-head attention adapter; it takes and returns rows-first
                tensors.
            group: Ulysses process group.
            exchange: The group's peer-write exchange.
        """
        super().__init__(inner, group)
        self.peer_write = exchange

    def _inputs_decline(
        self, batch: int, rows: int, device: torch.device, kwargs: dict[str, Any]
    ) -> str | None:
        """Why the adapter inputs of this call have no peer-write path, or None."""
        for key, value in kwargs.items():
            if key not in _PEER_WRITE_KWARGS and value is not None:
                return f"attention input {key!r} has no peer-write path"
        mask = kwargs.get("key_padding_mask")
        if mask is not None and (
            mask.ndim != 2
            or mask.shape[0] != batch
            or mask.shape[1] != rows * self.size
            or mask.device != device
            or mask.dtype != torch.bool
        ):
            return "the key-padding mask is ineligible"
        return None

    def _peer_write_decline(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, kwargs: dict[str, Any]
    ) -> str | None:
        """Why this call keeps the all-to-all exchange, from facts every rank shares.

        Plain comparisons only: a compiled block traces this method.
        """
        if (
            q.ndim != 4
            or q.shape[2] != self.size * self.inner.num_heads
            or q.shape[3] != self.inner.head_dim
        ):
            return "Q/K/V do not match the inner attention's heads"
        reason = self._inputs_decline(q.shape[0], q.shape[1], q.device, kwargs)
        if reason is not None:
            return reason
        return ulysses_peer_write_qkv.decline_reason(self.peer_write, q, k, v)

    def _peer_write_forward(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, kwargs: dict[str, Any]
    ) -> torch.Tensor | None:
        """Peer-write exchange around the inner attention, or None for the all-to-all path.

        The returned ``[batch, rows, heads, dim]`` tensor is a borrowed view of this rank's
        receive buffer, valid until this group's next attention call starts its exchange. The
        H3 attention layer flattens it and feeds ``to_out`` right away, which queues its last
        reader before the next block runs. Do not keep it across attention calls.
        """
        reason = self._peer_write_decline(q, k, v, kwargs)
        if reason is not None:
            # Compiled code traces the decline and does not log it.
            if not torch.compiler.is_compiling():
                _log_decline(self.group, _KEEPS_ALL_TO_ALL, reason)
            return None
        batch, rows = q.shape[:2]
        qkv = ulysses_peer_write_qkv(self.peer_write, q, k, v)
        return self._peer_write_attend(qkv, batch, rows, kwargs)

    def _peer_write_attend(
        self, qkv: torch.Tensor, batch: int, rows: int, kwargs: dict[str, Any]
    ) -> torch.Tensor:
        """Inner attention on this rank's received planes, then the output exchange."""
        seq = rows * self.size
        q, k, v = qkv.unbind(0)
        kwargs.update(batch_size=batch, seq_len=seq, seq_len_kv=seq)
        out = self.inner.forward(q=q, k=k, v=v, **kwargs)
        out = out.reshape(batch, seq, self.inner.num_heads, self.inner.head_dim)
        return ulysses_peer_write_output(self.peer_write, out)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        **kwargs: Any,
    ) -> torch.Tensor:
        # An exchange that is not available (not prepared, declined by its group, released)
        # logs nothing per call, and a compiled block traces the all-to-all exchange alone.
        if self.peer_write.available:
            out = self._peer_write_forward(q, k, v, kwargs)
            if out is not None:
                return out
        return super().forward(q, k, v, **kwargs)


def wrap_peer_write_attention(
    inner: Any, group: Any, runtime: H3AttentionRuntime
) -> H3UlyssesPeerWriteAttention | None:
    """Return the peer-write wrapper of a sync-Ulysses layer, or None for the stock wrapper.

    Args:
        inner: Local-head H3 attention adapter.
        group: Ulysses process group.
        runtime: The ``H3AttentionRuntime`` that owns the group's exchange.
    """
    if type(inner) not in _PEER_WRITE_ADAPTERS:
        _log_decline(group, _KEEPS_ALL_TO_ALL, f"{type(inner).__name__} has no peer-write path")
        return None
    exchange = runtime.get_resource(H3UlyssesPeerWriteExchanges).get_exchange(group)
    return H3UlyssesPeerWriteAttention(inner, group, exchange)
