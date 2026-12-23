# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sync Ulysses for MiniMax-H3 whose ranks store into each other's receive buffers.

``wrap_parallel_attention`` returns this wrapper for a sync-Ulysses layer that passes the layer
check, and ``H3UlyssesAttention`` otherwise. The wrapper uses the peer-write exchange for the
groups and calls that pass their own checks and runs the all-to-all exchange of its base class
for the others:

* layer (``wrap_peer_write_attention``, at construction): an FA4 or unquantized dense CUTEDSL
  adapter and a runtime that owns the exchange;
* group (``UlyssesPeerWrite.prepare``, collective, once the weights are loaded): the Ulysses
  group is the world group with 2, 4 or 8 ranks, SM100, SM103 or SM107 on every rank, on one
  node with peer access and native peer atomics or on nodes of one multi-node NVLink domain,
  and symmetric memory;
* call (``_peer_write_decline``): BF16, batch 1, heads divisible by the ranks, a power-of-two
  head dimension, no autograd, no adapter input besides the padding inputs.

Every check reads facts that all ranks of the group share, so the ranks decide alike.

A layer of the wrapper that runs the fused QKV projection kernel also stores Q/K/V from that
kernel's epilogue straight into the head owners (``forward_push``), which removes the Q/K/V
store launch of the exchange. ``_select_peer_push`` decides this per layer at construction and
``h3_qkv_qk_norm_rope_push.decline_reason`` per call; a layer or a call that cannot push
projects Q/K/V locally and hands them to the exchange. The kernel is compiled at load, once
``prepare`` has accepted the layer's group (``H3UlyssesPeerWriteExchanges.prepare``): a group
that ``prepare`` declines compiles nothing.

On SM100 for FA4 and SM100/SM103 for unquantized dense CUTEDSL, a layer of the wrapper with at
least two heads a rank also returns the output of all its heads but the last to the peers that
own its rows by copy engine, while the last head attends (``_peer_write_attend_ce_output``);
the output store kernel carries what is left. ``_select_ce_output`` decides this per layer at
construction and the adapter's ``last_head_apart_decline`` per sequence length; a layer or a
length that does not qualify, and every call of a group that spans hosts, attends all heads in
one call and returns the whole output with the store kernel.

Only a pipeline prepares the exchange (``H3PipelineBase.post_load_weights``), so a model built
without one keeps the all-to-all exchange. There is no CUDA-graph check for the same reason:
MiniMax-H3 pipelines refuse CUDA graphs. The pipeline also lets the exchanges recover at the
start of every request (``H3PipelineBase.forward``): an attention call that raised on every
rank between its two exchanges is closed there, so the request that follows is served.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist

from tensorrt_llm._torch.visual_gen.parallel.ulysses_peer_write import UlyssesPeerWrite
from tensorrt_llm.logger import logger

from ....catalog.comm.ulysses_peer_write import ulysses_peer_write_output, ulysses_peer_write_qkv
from ..ops.qkv_qk_rope_push import h3_qkv_qk_norm_rope_push
from .attention_adapters.cute_fmha import H3CuteFMHAAttention
from .attention_adapters.fa4 import H3FA4Attention
from .ulysses_attention import H3UlyssesAttention

if TYPE_CHECKING:
    from .attention_adapters.runtime import H3AttentionRuntime

# Adapters with a peer-write path: dense BF16 attention whose forward takes and returns
# rows-first tensors and needs nothing but Q/K/V and the padding inputs below.
_PEER_WRITE_ADAPTERS = (H3FA4Attention, H3CuteFMHAAttention)
# The padding inputs describe the full sequence and reach the inner adapter unchanged.
_PEER_WRITE_KWARGS = frozenset(
    {"batch_size", "seq_len", "seq_len_kv", "key_padding_mask", "valid_seq_len"}
)


def _supports_peer_write(inner: Any) -> bool:
    if type(inner) is H3FA4Attention:
        return True
    return type(inner) is H3CuteFMHAAttention and inner.is_dense


# What a declining layer or call keeps: the first half of its one log line.
_KEEPS_ALL_TO_ALL = "keeps the all-to-all exchange"
_KEEPS_LOCAL_QKV = "projects Q/K/V locally instead of storing them from the QKV GEMM"
_KEEPS_OUTPUT_STORE = "returns its whole output with the store kernel"
_CE_OUTPUT_SPANS_HOSTS = "the group spans hosts"
# Shapes whose output-return answer stays cached. The key holds the sequence length, and a
# server sees many of them.
_MAX_CE_OUTPUT_SHAPES = 64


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
        # Per exchange: the layers that push and whose PUSH kernel is not compiled yet.
        self._push_layers: dict[UlyssesPeerWrite, list[H3UlyssesPeerWriteAttention]] = {}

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

    def add_push_layer(self, layer: H3UlyssesPeerWriteAttention) -> None:
        """Have the PUSH kernel of a layer that pushes compiled once its group is accepted.

        ``prepare()`` compiles it, for all such layers of a group at once. For a layer built
        after its group was accepted the kernel is compiled here, so that no first exchange
        compiles it.

        Args:
            layer: A wrapper around one of these exchanges whose ``peer_push`` is set.
        """
        self._push_layers.setdefault(layer.peer_write, []).append(layer)
        self._warm_push(layer.peer_write)

    def prepare(self, cross_host_geometry: tuple[int, int, int] | None = None) -> None:
        """Collectively decide, per group, whether its ranks can use the exchange.

        Every rank calls it at the same point of loading and outside compiled code: after the
        weights are on the GPU and before the first forward. Repeated calls return at once.

        Then, on this rank alone, the PUSH kernel is compiled for every accepted group with
        layers that push (``add_push_layer``). A compile error is raised here, as a load error
        of this rank. A declined group compiles nothing.

        Args:
            cross_host_geometry: Full packed row budget, QKV heads and head dimension for the
                fixed cross-host reservation. Omit it to let the first exchange reserve.
        """
        for exchange in self.exchanges.values():
            exchange.prepare()
            if cross_host_geometry is not None:
                exchange.reserve_cross_host(*cross_host_geometry)
        # Behind the collectives of every group of this runtime: a rank that raises here leaves
        # no peer in one of them.
        for exchange in list(self._push_layers):
            self._warm_push(exchange)

    def _warm_push(self, exchange: UlyssesPeerWrite) -> None:
        """Compile the PUSH kernel for the layers that wait for it, if their group is accepted.

        No collective: which kernel stores Q/K/V is the sending rank's business
        (``_select_peer_push``), so a rank whose kernel cannot run stops pushing alone.
        """
        if not exchange.available:
            return
        # Compile now, where an error is a load error on this rank. At the first attention call
        # it would strike between the kernel's stores and the barrier the peers wait in. After
        # an error the layers keep waiting, so that a repeated prepare() raises again.
        can_run = h3_qkv_qk_norm_rope_push.warm(group_size=exchange.size)
        layers = self._push_layers.pop(exchange)
        if can_run:
            return
        for layer in layers:
            layer.peer_push = False
        _log_decline(exchange.group, _KEEPS_LOCAL_QKV, "the PUSH kernel cannot run on this device")

    def recover(self) -> None:
        """Collectively close, per group, an attention call that every rank abandoned.

        Every rank calls it at the same point, outside compiled code and outside an attention
        call: the pipeline does so at the start of every request, so that a request whose
        attention raised on every rank does not cost the next one. One object collective per
        available exchange. Raises on every rank alike when the ranks of a group cannot be
        realigned (``UlyssesPeerWrite.recover``).
        """
        for exchange in self.exchanges.values():
            exchange.recover()

    def cleanup(self) -> None:
        """Collectively release the receive buffers; ``prepare()`` arms the exchanges again."""
        for exchange in self.exchanges.values():
            exchange.release()


class H3UlyssesPeerWriteAttention(H3UlyssesAttention):
    """Sync Ulysses around an H3 adapter with the peer-write exchange where a call can use it."""

    def __init__(
        self,
        inner: Any,
        group: Any,
        exchange: UlyssesPeerWrite,
        *,
        peer_push: bool = False,
        ce_output: bool = False,
    ) -> None:
        """Initialize the wrapper.

        Args:
            inner: Underlying local-head attention adapter; it takes and returns rows-first
                tensors.
            group: Ulysses process group.
            exchange: The group's peer-write exchange.
            peer_push: Whether the layer's QKV GEMM stores Q/K/V into the head owners
                (``forward_push``). ``H3UlyssesPeerWriteExchanges`` turns it off for a layer
                whose kernel cannot run on the device.
            ce_output: Whether the output of all local heads but the last returns by copy
                engine. Needs an adapter with ``forward_last_head_apart`` and
                ``last_head_apart_decline``.
        """
        super().__init__(inner, group)
        self.peer_write = exchange
        self.peer_push = peer_push
        self.ce_output = ce_output
        # Per Q shape, key rows and device: why a call returns its whole output with the store
        # kernel (None: the copy engine returns the first heads).
        self._ce_output_declines: dict[tuple, str | None] = {}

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
        valid_seq_len = kwargs.get("valid_seq_len")
        if valid_seq_len is not None and (
            type(valid_seq_len) is not int or not 0 <= valid_seq_len <= rows * self.size
        ):
            return "valid_seq_len is ineligible"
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
        if self.ce_output:
            return self._peer_write_attend_ce_output(q, k, v, kwargs)
        out = self.inner.forward(q=q, k=k, v=v, **kwargs)
        out = out.reshape(batch, seq, self.inner.num_heads, self.inner.head_dim)
        return ulysses_peer_write_output(self.peer_write, out)

    @torch.compiler.disable
    def _peer_write_attend_ce_output(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, kwargs: dict[str, Any]
    ) -> torch.Tensor:
        """Attention with the last local head apart; the others' output returns by copy engine.

        The inner adapter attends local heads ``0 .. n - 2`` of this rank's planes, the
        exchange queues copy-engine copies of that output to the peers that own its rows on a
        side stream, the adapter attends head ``n - 1`` meanwhile, and the exchange stores that
        head, this rank's own rows of the first heads and the query rows the adapter computed
        for all heads in a call of their own, makes the compute stream wait for the copies and
        queues the output barrier. The receive buffers end up as ``ulysses_peer_write_output``
        leaves them and the barrier is the same one, so the returned view and its lifetime are
        the same. Nothing here waits on the host.

        Compiler-disabled as a whole: the attention kernel is compiler-disabled already, so a
        compiled block breaks its graph here whether or not the copies are queued in between,
        and the next graph receives the returned view as an input instead of as an operator
        result.

        A call whose attention would not give the same bits with the last head apart (FA4
        splits the keys of a short sequence over all local heads), or would take one more FA4
        round that way, keeps the single attention call and the store kernel for its whole
        output: this path changes how the output travels, never its bits. The adapter decides
        from the shapes and the GPU model, which the ranks share, and from FA4's forward
        setting: the rounds are those of its one-CTA forward, and with the 2-CTA forward
        enabled every call keeps the single attention call. The exchange issues the same two
        barriers either way.
        """
        exchange = self.peer_write
        if exchange.spans_hosts:
            # No run has shown copy-engine copies reaching the peers' mappings on other hosts.
            reason = _CE_OUTPUT_SPANS_HOSTS
        else:
            # One answer per shape: the adapter asks the device for its architecture and SMs.
            valid_seq_len = kwargs.get("valid_seq_len")
            eff_keys = k.shape[1] if valid_seq_len is None else valid_seq_len
            shape = (q.shape, eff_keys, q.device)
            if shape not in self._ce_output_declines:
                if len(self._ce_output_declines) >= _MAX_CE_OUTPUT_SHAPES:
                    self._ce_output_declines.clear()
                k_eff = k[:, :eff_keys] if eff_keys < k.shape[1] else k
                self._ce_output_declines[shape] = self.inner.last_head_apart_decline(q, k_eff)
            reason = self._ce_output_declines[shape]
        if reason is not None:
            _log_decline(self.group, _KEEPS_OUTPUT_STORE, reason)
            out = self.inner.forward(q=q, k=k, v=v, **kwargs)
            out = out.reshape(q.shape[0], q.shape[1], self.inner.num_heads, self.inner.head_dim)
            return ulysses_peer_write_output(exchange, out)
        last, tail = self.inner.forward_last_head_apart(
            q=q, k=k, v=v, between=exchange.start_ce_output, **kwargs
        )
        return exchange.finish_ce_output(last, tail)

    def forward_push(
        self,
        hidden_states: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor] | None,
        weight: torch.Tensor,
        norm_q_weight: torch.Tensor,
        norm_k_weight: torch.Tensor,
        kwargs: dict[str, Any],
    ) -> torch.Tensor | None:
        """One attention call whose QKV projection stores into the head owners.

        The fused QKV GEMM of this rank writes every (row, head) of Q, K and V straight into
        the receive planes of the rank that owns the head, the inner attention runs on this
        rank's planes, and the peer-write output exchange returns the result.

        Args:
            hidden_states: The layer input ``[1, rows, hidden]``.
            rotary_emb: ``(cos, sin)`` of this rank's rows, or None.
            weight: The stacked ``[Q; K; V]`` projection weight.
            norm_q_weight: Per-head Q RMSNorm weight.
            norm_k_weight: Per-head K RMSNorm weight.
            kwargs: The inner adapter's optional inputs, as ``forward`` receives them.

        Returns:
            ``[batch, rows, heads, dim]``, a borrowed view with the lifetime of
            ``_peer_write_forward``'s result, or None when the layer does not push or this
            call cannot: the caller then projects Q/K/V itself and calls ``forward``. The
            decision per call reads only facts that every rank shares.
        """
        exchange = self.peer_write
        if (
            not self.peer_push
            or not exchange.available
            or hidden_states.ndim != 3
            or hidden_states.device != exchange.device
        ):
            return None
        batch, rows = hidden_states.shape[:2]
        # A call that the exchange cannot serve at all, pushed or not, returns None without a
        # line: the caller takes ``forward`` next, which declines it for the same reason and
        # reports it.
        if (
            exchange.push_decline_reason(
                batch, rows, self.size * self.inner.num_heads, self.inner.head_dim
            )
            is not None
            or self._inputs_decline(batch, rows, hidden_states.device, kwargs) is not None
        ):
            return None
        reason = h3_qkv_qk_norm_rope_push.decline_reason(
            exchange,
            weight=weight,
            norm_q_weight=norm_q_weight,
            norm_k_weight=norm_k_weight,
            hidden_states=hidden_states,
            rotary_emb=rotary_emb,
        )
        if reason is not None:
            # Compiled code traces the decline and does not log it.
            if not torch.compiler.is_compiling():
                _log_decline(self.group, _KEEPS_LOCAL_QKV, reason)
            return None
        assert rotary_emb is not None
        cos, sin = rotary_emb
        qkv = h3_qkv_qk_norm_rope_push(
            exchange,
            hidden_states.reshape(rows, hidden_states.shape[-1]),
            weight,
            norm_q_weight,
            norm_k_weight,
            cos,
            sin,
        )
        return self._peer_write_attend(qkv, batch, rows, kwargs)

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


def _select_peer_push(inner: Any, exchange: UlyssesPeerWrite, fused_qkv_epilogue: bool) -> bool:
    """Whether a peer-write layer also stores Q/K/V from its QKV GEMM, from load-time facts.

    Nothing is compiled here: the kernel of a layer that pushes is compiled once ``prepare``
    has accepted the layer's group (``H3UlyssesPeerWriteExchanges.add_push_layer``). Which
    kernel stores Q/K/V is the sending rank's business: the receive planes, the barrier and
    the returned view are the same either way.

    Args:
        inner: Local-head H3 attention adapter.
        exchange: The peer-write exchange of the layer's group.
        fused_qkv_epilogue: Whether the layer runs the fused QKV projection kernel.
    """
    # ``prepare`` is going to decline such a group, and says why: its layers keep the
    # all-to-all exchange, and no kernel is compiled for them.
    if exchange.host_decline_reason():
        return False
    if not fused_qkv_epilogue:
        reason = "the layer does not run the fused QKV projection kernel"
    else:
        reason = h3_qkv_qk_norm_rope_push.layer_decline_reason(
            group_size=exchange.size, local_heads=inner.num_heads, head_dim=inner.head_dim
        )
    if reason is None:
        return True
    _log_decline(exchange.group, _KEEPS_LOCAL_QKV, reason)
    return False


def _select_ce_output(inner: Any) -> bool:
    """Whether a peer-write layer returns the output of its first heads by copy engine.

    FA4 (SM100) and unquantized dense CUTEDSL (SM100/SM103) can attend the last local head
    apart, and a rank with one head has no head group to return ahead of it. How the output
    travels is the sending rank's business: the receive buffers and the barrier are the same
    either way.

    Args:
        inner: Local-head H3 attention adapter.
    """
    if not torch.cuda.is_available() or inner.num_heads < 2:
        return False
    capability = torch.cuda.get_device_capability()
    if type(inner) is H3FA4Attention:
        return capability == (10, 0)
    if type(inner) is H3CuteFMHAAttention:
        return inner.is_dense and capability in ((10, 0), (10, 3))
    return False


def wrap_peer_write_attention(
    inner: Any, group: Any, runtime: H3AttentionRuntime, *, fused_qkv_epilogue: bool
) -> H3UlyssesPeerWriteAttention | None:
    """Return the peer-write wrapper of a sync-Ulysses layer, or None for the stock wrapper.

    Args:
        inner: Local-head H3 attention adapter.
        group: Ulysses process group.
        runtime: The ``H3AttentionRuntime`` that owns the group's exchange.
        fused_qkv_epilogue: Whether the layer runs the fused QKV projection kernel.
    """
    if not _supports_peer_write(inner):
        _log_decline(group, _KEEPS_ALL_TO_ALL, f"{type(inner).__name__} has no peer-write path")
        return None
    exchanges = runtime.get_resource(H3UlyssesPeerWriteExchanges)
    exchange = exchanges.get_exchange(group)
    wrapper = H3UlyssesPeerWriteAttention(
        inner,
        group,
        exchange,
        peer_push=_select_peer_push(inner, exchange, fused_qkv_epilogue),
        ce_output=_select_ce_output(inner),
    )
    if wrapper.peer_push:
        exchanges.add_push_layer(wrapper)
    return wrapper
