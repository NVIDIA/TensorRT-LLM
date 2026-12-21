# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The checkpoint reader of the Qwen4-35B-A3B ModelCores: the weight table, its loader and the
roles both checkpoints store as they are read.

A ModelCore's `weights.py` lists one `W` per weight role (shape, checkpoint source, the rank's
cut, dtype, the relayout into its kernels' layout) and subclasses `WeightTable`, which unrolls
the list into declaration, manifest and load. This module holds what both ModelCores read the
same way: the table type and loader, the coverage checks, the cuts of a rank's heads, the
checkpoint keys, the roles copied one to one (`hyper_connection`, `mixer`,
`attention_out_and_norms`, `index_branch`, the GDN gating, the PLE side path, the vision tower,
the MTP front end), the host-resident PLE n-gram table and the shell's `lm_head`. The relayouts
(fused GEMM operands, the routed experts) are each ModelCore's.

Parameters (`core.w`, an `nn.ParameterDict`) are keyed `l{i}_<name>` for decoder layer `i`,
`l{num_hidden_layers}_mtp_<name>` for the MTP module, `l{b}_vis_<name>` for vision block `b`,
and bare names otherwise.

A cut is applied to the checkpoint entry before it is materialized, so a rank reads only its
share (a lazy safetensors slice reads only those bytes) and never an off-window expert.

`WeightTable.load` asserts coverage both ways: every parameter written once, and every
checkpoint key consumed or predicted by the ModelCore's `expected_unconsumed`.
"""

from __future__ import annotations

import mmap
import os
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Callable

import torch
from cuda.bindings import runtime as cudart
from torch import nn

from tensorrt_llm._utils import CUASSERT
from tensorrt_llm.logger import logger

from .. import ple_host_table as _ple_host

ALL_LAYERS = object()

Cut = tuple[slice, ...]


@dataclass(frozen=True)
class W:
    """One weight role; `d` below is the ModelCore's `rank_dims` bundle.

    `shape(d)` is the declared shape at this rank's share. `src` is a key template (`{p}` is
    the layer prefix) or `(d, i) -> [(key, index[, cut]), ...]`: `index` addresses the
    parameter (None for all of it), a tuple `key` hands its tensors to `transform` together.
    `cut(d)` is this rank's rows or columns of the checkpoint tensor (one per key for a tuple
    key; None reads it whole). `layers` is `ALL_LAYERS`, None (not per-layer) or
    `d -> iterable[int]`. `transform(t, d)` relayouts the cut tensor(s) on the target device.
    """

    name: str
    shape: Callable[[Any], tuple[int, ...]]
    src: str | Callable
    dtype: torch.dtype | None = None
    cut: Callable[[Any], Any] | None = None
    transform: Callable | None = None
    layers: object | None = ALL_LAYERS

    def layer_indices(self, d: SimpleNamespace) -> list[int] | None:
        if self.layers is None:
            return None
        if self.layers is ALL_LAYERS:
            return list(range(d.num_layers))
        return list(self.layers(d))

    def sources(self, d: SimpleNamespace, i: int | None, prefix: str) -> list[tuple]:
        """`[(checkpoint key or key tuple, index into the param | None, cut | None), ...]`."""
        rows = self.src(d, i) if callable(self.src) else [(self.src.format(p=prefix), None)]
        cut = self.cut(d) if self.cut is not None else None
        out = []
        for row in rows:
            if len(row) == 3:
                assert self.cut is None, f"{self.name}: a source with its own cut takes no W.cut"
                out.append(tuple(row))
            else:
                out.append((*row, cut))
        return out


# ----------------------------------------------------------- host residency --
# The PLE n-gram table is a `cuda` tensor over registered, device-mapped host pages (not a
# host-side gather): the gather's row indices are produced on device inside the decode graph.

#: `cudaHostRegister` flags: mapped (kernels may dereference the pages), portable (all contexts).
_CUDA_HOST_REGISTER_PORTABLE = 0x01
_CUDA_HOST_REGISTER_MAPPED = 0x02


def _local_cpus(device) -> set | None:
    """CPUs local to `device`'s PCI function that this process may run on, or None."""
    try:
        props = torch.cuda.get_device_properties(device)
        path = (
            f"/sys/bus/pci/devices/{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:"
            f"{props.pci_device_id:02x}.0/local_cpulist"
        )
        with open(path) as fh:
            text = fh.read().strip()
    except (OSError, AttributeError, RuntimeError):
        return None
    cpus = set()
    for part in filter(None, text.split(",")):
        lo, _, hi = part.partition("-")
        cpus.update(range(int(lo), int(hi or lo) + 1))
    return (cpus & os.sched_getaffinity(0)) or None


class _RegisteredHostBuffer:
    """A pageable CPU mapping of its own, registered (pinned, mapped) for the device.

    Unregistered before its pages are unmapped: freeing registered pages would leave the
    driver mapping memory the OS may hand out again. The mapping is advised `MADV_HUGEPAGE`
    before the registration faults it in, so the table sits on transparent huge pages whatever
    torch's CPU allocator does (TensorRT LLM imports torch with mimalloc's THP advice off): on
    GB300 the device's random row gathers from 64 KiB pages run several times slower. Not
    torch's pinned allocator, which rounds an allocation up to the next power of two.
    """

    def __init__(self, nbytes: int, device=None) -> None:
        self.pointer = 0
        # Bound now: at interpreter shutdown the module may already be torn down.
        self._unregister = cudart.cudaHostUnregister
        # Registration faults the pages in on this thread, so they land on its NUMA node:
        # run on `device`'s local CPUs meanwhile to put the table next to its GPU.
        local = _local_cpus(device) if device is not None else None
        previous = os.sched_getaffinity(0) if local else None
        if local:
            os.sched_setaffinity(0, local)
        try:
            self._mapping = mmap.mmap(-1, nbytes, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
            try:
                self._mapping.madvise(mmap.MADV_HUGEPAGE)
            except OSError as error:  # a kernel without transparent huge pages
                logger.warning(
                    f"madvise(MADV_HUGEPAGE) failed for the host-resident PLE table ({error}); "
                    "the device's row gathers from its base pages run several times slower"
                )
            # Shares the mapping's pages, and keeps the mapping alive while it lives.
            self._storage = torch.frombuffer(self._mapping, dtype=torch.uint8)
            pointer = self._storage.data_ptr()
            CUASSERT(
                cudart.cudaHostRegister(
                    pointer, nbytes, _CUDA_HOST_REGISTER_PORTABLE | _CUDA_HOST_REGISTER_MAPPED
                )
            )
            self.pointer = pointer
        finally:
            if previous:
                os.sched_setaffinity(0, previous)

    def __del__(self) -> None:
        pointer, self.pointer = self.pointer, 0
        if pointer:
            self._unregister(pointer)


def _host_resident_empty(
    rows: int, cols: int, dtype, device
) -> tuple[torch.Tensor, _RegisteredHostBuffer]:
    """`(table, owner)`: `[rows, cols]` of `dtype` on `device` in host memory; keep `owner`
    alive."""
    assert device.type == "cuda", f"host offload needs a cuda device to map into; got {device}"
    itemsize = torch.empty(0, dtype=dtype).element_size()
    host = _RegisteredHostBuffer(rows * cols * itemsize, device)
    return _device_view(host.pointer, rows, cols, dtype, device), host


def _device_view(host_pointer: int, rows: int, cols: int, dtype, device) -> torch.Tensor:
    """`[rows, cols]` `dtype` view of mapped host pages at `host_pointer`."""
    (device_pointer,) = CUASSERT(cudart.cudaHostGetDevicePointer(host_pointer, 0))
    itemsize = torch.empty(0, dtype=dtype).element_size()

    # No public torch API wraps a pointer the caching allocator did not hand out. Bytes
    # (`|u1`), because `__cuda_array_interface__` has no float8 typestr; reinterpreted below.
    interface = SimpleNamespace(
        __cuda_array_interface__={
            "shape": (rows, cols * itemsize),
            "typestr": "|u1",
            "data": (int(device_pointer), False),
            "version": 3,
            "strides": None,
        }
    )
    table = torch.as_tensor(interface, device=device).view(dtype)
    # A copy here (`as_tensor` may copy instead of view) would be a silent device allocation of
    # the whole table.
    assert table.data_ptr() == int(device_pointer), (
        "torch.as_tensor copied the host-mapped buffer instead of viewing it, "
        "so the table would be device-resident after all"
    )
    assert table.shape == (rows, cols) and table.dtype == dtype, (table.shape, table.dtype)
    return table


# --------------------------------------------------------- checkpoint keys --

LM = "model.language_model"
VISUAL = "model.visual"
MTP = "mtp"
MTP_LAYER = "mtp.layers.0"


def read_entry(entry, cut: Cut | None) -> torch.Tensor:
    """Materialize `entry`, reading only `cut` of it (a 0-dim entry rejects `[:]`)."""
    if cut is None:
        return entry if getattr(entry, "ndim", 1) == 0 else entry[:]
    return entry[cut[0]] if len(cut) == 1 else entry[cut]


# --- cuts: this rank's block of rows or columns of a checkpoint tensor ---


def span(start: int, width: int) -> slice:
    return slice(start, start + width)


def q_rows(d) -> Cut:
    """`q_proj` rows of this rank's q heads: each head's q rows, then its gate rows."""
    return (span(d.q_head_start * 2 * d.head_dim, 2 * d.q_width),)


def kv_rows(d) -> Cut:
    return (span(d.kv_head_start * d.head_dim, d.kv_width),)


def o_cols(d) -> Cut:
    return (slice(None), span(d.q_head_start * d.head_dim, d.q_width))


def key_rows(d, section: int) -> Cut:
    """Rows of this rank's key heads in section 0 (q) or 1 (k) of a `[q | k | v]` GDN tensor."""
    return (span(section * d.key_dim_total + d.k_head_start * d.head_k_dim, d.key_dim),)


def value_rows(d, base: int = 0) -> Cut:
    return (span(base + d.v_head_start * d.head_v_dim, d.value_dim),)


def value_head_rows(d) -> Cut:
    """One row per value head (`in_proj_a`, `in_proj_b`, `A_log`, `dt_bias`)."""
    return (span(d.v_head_start, d.num_v_heads),)


def value_cols(d) -> Cut:
    return (slice(None), span(d.v_head_start * d.head_v_dim, d.value_dim))


# --- which layers carry a weight ---


def attn_layers(d):
    """The full-attention layers (`i % 4 == 3` on this checkpoint)."""
    return [i for i, a in enumerate(d.is_attn) if a]


def gdn_layers(d):
    return [i for i, a in enumerate(d.is_attn) if not a]


def vision_blocks(d):
    """The vision tower's blocks. Keyed `l{b}_vis_*`: block `b`, not decoder layer `b`."""
    return range(d.v_depth)


def mtp_only(d):
    """The MTP module, at its own layer index `num_hidden_layers`, only when it is live."""
    return [d.num_layers] if d.mtp_enabled else []


# --- where the bytes come from ---


def ple(suffix):
    return lambda d, i: [(f"{LM}.layers.{d.ple_layer}.ple.{suffix}", None)]


def ngram_prefix(ple_layer: int) -> str:
    """The n-gram submodule, holding the shards (and, quantized, their per-tensor scale)."""
    return f"{LM}.layers.{ple_layer}.ple.ple_embedding.ngram_embedding"


def visual(suffix):
    return lambda d, i: [(f"{VISUAL}.{suffix}", None)]


def vision_block(suffix):
    return lambda d, i: [(f"{VISUAL}.blocks.{i}.{suffix}", None)]


def window(d) -> tuple[int, int]:
    """(first expert, count) of this rank's routed-expert window, trunk and draft alike."""
    return d.expert_offset, d.local_experts


def trunk_mlp(i):
    return f"{LM}.layers.{i}.mlp"


def mtp_mlp(i):
    return f"{MTP_LAYER}.mlp"


def attn_in_sources(d, i):
    """Trunk attention input sources: q/k/v_proj at this rank's heads, replicated index_qk_proj."""
    p = f"{LM}.layers.{i}.self_attn"
    keys = (
        f"{p}.q_proj.weight",
        f"{p}.k_proj.weight",
        f"{p}.v_proj.weight",
        f"{p}.indexer.index_qk_proj.weight",
    )
    return [(keys, None, (q_rows(d), kv_rows(d), kv_rows(d), None))]


def mtp_attn_in_sources(d, i):
    """`attn_in_sources` for the draft layer."""
    p = f"{MTP_LAYER}.self_attn"
    keys = (
        f"{p}.q_proj.weight",
        f"{p}.k_proj.weight",
        f"{p}.v_proj.weight",
        f"{p}.indexer.index_qk_proj.weight",
    )
    return [(keys, None, (q_rows(d), kv_rows(d), kv_rows(d), None))]


# --- the roles both checkpoints store as they are read ---

#: (parameter tag, checkpoint module) of the two per-layer hyper-connection gates.
HC_MODULES = (("ahc", "attn_hyper_connection"), ("mhc", "mlp_hyper_connection"))


def hyper_connection(tag, src, layers):
    """The four weights of one gated-residual hyper-connection; `src(name)` names the source."""
    return (
        W(f"{tag}_norm", shape=lambda d: (d.stream,), src=src("hc_norm"), layers=layers),
        W(
            f"{tag}_down",
            shape=lambda d: (d.hc_lowrank, d.stream),
            src=src("input_mix_weight_down"),
            layers=layers,
        ),
        W(
            f"{tag}_up",
            shape=lambda d: (d.stream, d.hc_lowrank),
            src=src("input_mix_weight_up"),
            layers=layers,
        ),
        W(
            f"{tag}_inject",
            shape=lambda d: (d.hc_count, d.stream),
            src=src("block_inject_weight"),
            layers=layers,
        ),
    )


def hyper_connections(tag_prefix: str, module_prefix: str, layers) -> tuple[W, ...]:
    """Both hyper-connection gates of a layer (`HC_MODULES`): the trunk's at `{p}` with tag
    prefix "", the MTP module's under its own prefix."""
    return tuple(
        w
        for tag, module in HC_MODULES
        for w in hyper_connection(
            f"{tag_prefix}{tag}",
            lambda name, m=module: f"{module_prefix}.{m}.{name}.weight",
            layers,
        )
    )


def mixer(tag, prefix, layers):
    """A stack-final hyper-connection mixer: a layer's gate minus the injection weight."""
    return (
        W(
            f"{tag}_norm",
            shape=lambda d: (d.stream,),
            src=f"{prefix}.hc_norm.weight",
            layers=layers,
        ),
        W(
            f"{tag}_down",
            shape=lambda d: (d.hc_lowrank, d.stream),
            src=f"{prefix}.input_mix_weight_down.weight",
            layers=layers,
        ),
        W(
            f"{tag}_up",
            shape=lambda d: (d.stream, d.hc_lowrank),
            src=f"{prefix}.input_mix_weight_up.weight",
            layers=layers,
        ),
    )


def attention_out_and_norms(tag, prefix, layers):
    """o_proj at this rank's q heads, and the replicated per-head q/k norms."""
    return (
        W(
            f"{tag}o_w",
            shape=lambda d: (d.hidden, d.q_width),
            src=f"{prefix}.o_proj.weight",
            cut=o_cols,
            layers=layers,
        ),
        W(
            f"{tag}q_norm",
            shape=lambda d: (d.head_dim,),
            src=f"{prefix}.q_norm.weight",
            layers=layers,
        ),
        W(
            f"{tag}k_norm",
            shape=lambda d: (d.head_dim,),
            src=f"{prefix}.k_norm.weight",
            layers=layers,
        ),
    )


def index_branch(tag, prefix, layers):
    """The QSA index branch's two per-head norms; its projection is part of `attn_in_w`."""
    return (
        W(
            f"{tag}idx_qn",
            shape=lambda d: (d.index_head_dim,),
            src=f"{prefix}.q_layernorm.weight",
            layers=layers,
        ),
        W(
            f"{tag}idx_kn",
            shape=lambda d: (d.index_head_dim,),
            src=f"{prefix}.k_layernorm.weight",
            layers=layers,
        ),
    )


#: The Gated-DeltaNet gating at this rank's value heads (before the conv in the table).
GDN_GATING = (
    W(
        "A_log",
        shape=lambda d: (d.num_v_heads,),
        src="{p}.linear_attn.A_log",
        cut=value_head_rows,
        layers=gdn_layers,
    ),
    W(
        "dt_bias",
        shape=lambda d: (d.num_v_heads,),
        src="{p}.linear_attn.dt_bias",
        cut=value_head_rows,
        layers=gdn_layers,
    ),
)

#: The Gated-DeltaNet output side at this rank's value heads (after the conv in the table).
GDN_OUTPUT = (
    W(
        "gnorm",
        shape=lambda d: (d.head_v_dim,),
        src="{p}.linear_attn.norm.weight",
        layers=gdn_layers,
    ),
    W(
        "out_w",
        shape=lambda d: (d.hidden, d.value_dim),
        src="{p}.linear_attn.out_proj.weight",
        cut=value_cols,
        layers=gdn_layers,
    ),
)

#: The replicated router of every MoE layer.
ROUTER = W("router", shape=lambda d: (d.num_experts, d.hidden), src="{p}.mlp.gate.weight")

#: The token embedding.
EMBED = W(
    "embed", shape=lambda d: (d.vocab, d.hidden), src=f"{LM}.embed_tokens.weight", layers=None
)

#: PLE, on its one decoder layer, but the n-gram table itself (declared at load) and its scale.
PLE_ROWS = (
    W(
        "ple_key_w",
        shape=lambda d: (d.stream, d.hidden),
        src=ple("key_proj.weight"),
        layers=None,
    ),
    W(
        "ple_val_w",
        shape=lambda d: (d.ple_embed_dim, d.hidden),
        src=ple("value_proj.weight"),
        layers=None,
    ),
    W("ple_nk", shape=lambda d: (d.stream,), src=ple("norm_key.weight"), layers=None),
    W("ple_nq", shape=lambda d: (d.stream,), src=ple("norm_query.weight"), layers=None),
    W("ple_nc", shape=lambda d: (d.stream,), src=ple("norm_conv.weight"), layers=None),
    W(
        "ple_conv_w",
        shape=lambda d: (d.stream, 1, d.ple_conv_kernel),
        src=ple("conv1d.weight"),
        layers=None,
    ),
    W(
        "ple_mult",
        shape=lambda d: (d.ngram_size,),
        dtype=torch.int64,
        src=ple("ple_embedding.layer_multipliers"),
        layers=None,
    ),
    W(
        "ple_vocab",
        shape=lambda d: (d.ngram_heads,),
        dtype=torch.int64,
        src=ple("ple_embedding.ngram_heads_vocab_sizes"),
        layers=None,
    ),
    W(
        "ple_offs",
        shape=lambda d: (d.ngram_heads,),
        dtype=torch.int64,
        src=ple("ple_embedding.ngram_heads_offsets"),
        layers=None,
    ),
)

#: The vision tower: all bf16, replicated, one-to-one, no transform.
VISION_ROWS = (
    W(
        "vis_patch_w",
        shape=lambda d: (d.v_hidden, d.v_channels, d.v_tpatch, d.v_patch, d.v_patch),
        src=visual("patch_embed.proj.weight"),
        layers=None,
    ),
    W(
        "vis_patch_b",
        shape=lambda d: (d.v_hidden,),
        src=visual("patch_embed.proj.bias"),
        layers=None,
    ),
    W(
        "vis_pos",
        shape=lambda d: (d.v_pos_rows, d.v_hidden),
        src=visual("pos_embed.weight"),
        layers=None,
    ),
    W(
        "vis_n1_w",
        shape=lambda d: (d.v_hidden,),
        src=vision_block("norm1.weight"),
        layers=vision_blocks,
    ),
    W(
        "vis_n1_b",
        shape=lambda d: (d.v_hidden,),
        src=vision_block("norm1.bias"),
        layers=vision_blocks,
    ),
    W(
        "vis_qkv_w",
        shape=lambda d: (3 * d.v_hidden, d.v_hidden),
        src=vision_block("attn.qkv.weight"),
        layers=vision_blocks,
    ),
    W(
        "vis_qkv_b",
        shape=lambda d: (3 * d.v_hidden,),
        src=vision_block("attn.qkv.bias"),
        layers=vision_blocks,
    ),
    W(
        "vis_proj_w",
        shape=lambda d: (d.v_hidden, d.v_hidden),
        src=vision_block("attn.proj.weight"),
        layers=vision_blocks,
    ),
    W(
        "vis_proj_b",
        shape=lambda d: (d.v_hidden,),
        src=vision_block("attn.proj.bias"),
        layers=vision_blocks,
    ),
    W(
        "vis_n2_w",
        shape=lambda d: (d.v_hidden,),
        src=vision_block("norm2.weight"),
        layers=vision_blocks,
    ),
    W(
        "vis_n2_b",
        shape=lambda d: (d.v_hidden,),
        src=vision_block("norm2.bias"),
        layers=vision_blocks,
    ),
    W(
        "vis_fc1_w",
        shape=lambda d: (d.v_inter, d.v_hidden),
        src=vision_block("mlp.linear_fc1.weight"),
        layers=vision_blocks,
    ),
    W(
        "vis_fc1_b",
        shape=lambda d: (d.v_inter,),
        src=vision_block("mlp.linear_fc1.bias"),
        layers=vision_blocks,
    ),
    W(
        "vis_fc2_w",
        shape=lambda d: (d.v_hidden, d.v_inter),
        src=vision_block("mlp.linear_fc2.weight"),
        layers=vision_blocks,
    ),
    W(
        "vis_fc2_b",
        shape=lambda d: (d.v_hidden,),
        src=vision_block("mlp.linear_fc2.bias"),
        layers=vision_blocks,
    ),
    # The merger's norm runs before the 4-to-1 shuffle, so it is `hidden` wide.
    W(
        "vis_m_n_w",
        shape=lambda d: (d.v_hidden,),
        src=visual("merger.norm.weight"),
        layers=None,
    ),
    W("vis_m_n_b", shape=lambda d: (d.v_hidden,), src=visual("merger.norm.bias"), layers=None),
    W(
        "vis_m_fc1_w",
        shape=lambda d: (d.v_merge_dim, d.v_merge_dim),
        src=visual("merger.linear_fc1.weight"),
        layers=None,
    ),
    W(
        "vis_m_fc1_b",
        shape=lambda d: (d.v_merge_dim,),
        src=visual("merger.linear_fc1.bias"),
        layers=None,
    ),
    W(
        "vis_m_fc2_w",
        shape=lambda d: (d.hidden, d.v_merge_dim),
        src=visual("merger.linear_fc2.weight"),
        layers=None,
    ),
    W(
        "vis_m_fc2_b",
        shape=lambda d: (d.hidden,),
        src=visual("merger.linear_fc2.bias"),
        layers=None,
    ),
)

#: The MTP draft module's two-branch front end, at layer index num_hidden_layers, only when live;
#: its keys carry no `{p}`.
MTP_FRONT = (
    W(
        "mtp_pre_e_norm",
        shape=lambda d: (d.hidden,),
        src=f"{MTP}.pre_fc_norm_embedding.weight",
        layers=mtp_only,
    ),
    # `[hc_count * hidden]`: the module's input is the trunk's four-stream residual.
    W(
        "mtp_pre_h_norm",
        shape=lambda d: (d.stream,),
        src=f"{MTP}.pre_fc_norm_hidden.weight",
        layers=mtp_only,
    ),
    W(
        "mtp_fc_e",
        shape=lambda d: (d.hidden, d.hidden),
        src=f"{MTP}.fc_embedding.weight",
        layers=mtp_only,
    ),
    W(
        "mtp_fc_h",
        shape=lambda d: (d.hidden, d.hidden),
        src=f"{MTP}.fc_hidden.weight",
        layers=mtp_only,
    ),
)

#: The draft layer's replicated router.
MTP_ROUTER = W(
    "mtp_router",
    shape=lambda d: (d.num_experts, d.hidden),
    src=f"{MTP_LAYER}.mlp.gate.weight",
    layers=mtp_only,
)


# ----------------------------------------------------------------- the loader --


class WeightTable:
    """`declare`, `manifest` and `load` over `WEIGHTS`, at one rank's share.

    A ModelCore's subclass sets `WEIGHTS` and `RELEASE_AFTER` and implements `dims` (its
    `rank_dims` bundle for a core) and `expected_unconsumed` (the checkpoint keys a rank leaves
    unread). `declare` and `manifest` share `_targets`, so they agree on which parameters exist.
    """

    WEIGHTS: tuple[W, ...] = ()
    #: Parameter-key suffixes after which `load` empties the CUDA cache, so peak load memory stays
    #: near one parameter.
    RELEASE_AFTER: tuple[str, ...] = ()

    def dims(self, core) -> SimpleNamespace:
        raise NotImplementedError

    def expected_unconsumed(self, d: SimpleNamespace, keys) -> set:
        """Keys this rank leaves unread, computed from `d`, not the checkpoint, so a real
        weight's key can never land here."""
        raise NotImplementedError

    def declare(self, d: SimpleNamespace) -> nn.ParameterDict:
        """Allocate every weight at this rank's share (meta-init intercepts `torch.empty`)."""
        w = nn.ParameterDict()
        for entry in self.WEIGHTS:
            dtype = entry.dtype or d.dtype
            for key, _, _ in self._targets(entry, d):
                w[key] = nn.Parameter(
                    torch.empty(*entry.shape(d), dtype=dtype), requires_grad=False
                )
        return w

    def _targets(self, entry: W, d: SimpleNamespace) -> list[tuple[str, int | None, str]]:
        """`[(param key, layer index | None, checkpoint layer prefix), ...]` of one entry."""
        if not getattr(d, "vision_enabled", True) and entry.name.startswith("vis_"):
            return []
        layers = entry.layer_indices(d)
        if layers is None:
            return [(entry.name, None, "")]
        return [(f"l{i}_{entry.name}", i, f"{LM}.layers.{i}") for i in layers]

    def manifest(self, d: SimpleNamespace) -> dict[str, list[tuple]]:
        """Param key -> `[(checkpoint key, index | None, cut | None, transform | None), ...]`."""
        rows: dict[str, list[tuple]] = {}
        for entry in self.WEIGHTS:
            for key, i, prefix in self._targets(entry, d):
                rows[key] = [
                    (ckpt, index, cut, entry.transform)
                    for ckpt, index, cut in entry.sources(d, i, prefix)
                ]
        return rows

    def read(self, weights, ckpt_key, cut, transform, d, device=None) -> torch.Tensor:
        """One manifest source -> its destination's tensor: keys read through cuts, transformed."""
        multi = isinstance(ckpt_key, tuple)
        keys = ckpt_key if multi else (ckpt_key,)
        cuts = (cut if cut is not None else (None,) * len(keys)) if multi else (cut,)
        assert len(cuts) == len(keys), (ckpt_key, cut)
        for key in keys:
            if key not in weights:
                raise ValueError(f"checkpoint key missing: {key}")
        src_all = tuple(read_entry(weights[key], c) for key, c in zip(keys, cuts))
        if device is not None:
            src_all = tuple(t.to(device, non_blocking=True) for t in src_all)
        if transform is not None:
            return transform(src_all if multi else src_all[0], d)
        assert len(src_all) == 1, "a multi-key row needs a transform"
        return src_all[0]

    def fill(self, param: nn.Parameter, sources, weights, d: SimpleNamespace) -> set:
        """Fill `param` from its manifest rows on the parameter's device; return the keys read."""
        consumed = set()
        for ckpt_key, index, cut, transform in sources:
            dst = param.data if index is None else param.data[index]
            src = self.read(weights, ckpt_key, cut, transform, d, dst.device)
            if dst.shape != src.shape:
                raise ValueError(
                    f"checkpoint tensor {ckpt_key} has shape {tuple(src.shape)}; expected "
                    f"{tuple(dst.shape)}"
                )
            if src.dtype != dst.dtype:
                raise ValueError(
                    f"checkpoint tensor {ckpt_key} has dtype {src.dtype}; expected {dst.dtype}"
                )
            dst.copy_(src, non_blocking=True)
            consumed.update(ckpt_key if isinstance(ckpt_key, tuple) else (ckpt_key,))
        return consumed

    def load(self, model, weights) -> None:
        """Fill every declared parameter and assert checkpoint coverage both ways."""
        core = model.model
        d = self.dims(core)
        # Declared before the manifest: its height comes from the shards.
        rows_per_shard = declare_ngram_table(core, d, weights)
        try:
            self._fill_declared(model, d, weights, rows_per_shard)
        except BaseException:
            close_ngram_table(core)
            raise

    def _fill_declared(self, model, d: SimpleNamespace, weights, rows_per_shard: int) -> None:
        core = model.model
        manifest = self.manifest(d)
        manifest["ple_table"] = ngram_table_sources(d, rows_per_shard)
        consumed: set = set()

        assert set(manifest.keys()) == set(core.w.keys()), (
            "manifest/parameter drift",
            set(manifest.keys()) ^ set(core.w.keys()),
        )
        for param_key, sources in manifest.items():
            if param_key == "ple_table":
                consumed |= fill_ngram_table(core, d, weights, rows_per_shard)
                continue
            consumed |= self.fill(core.w[param_key], sources, weights, d)
            if param_key.endswith(self.RELEASE_AFTER):
                torch.cuda.empty_cache()

        # The shell owns lm_head (untied, bf16); read only the rows it built.
        if "lm_head.weight" not in weights:
            raise ValueError("checkpoint key missing: lm_head.weight")
        lm_head_shape = tuple(weights["lm_head.weight"].shape)
        if lm_head_shape != (d.vocab, d.hidden):
            raise ValueError(
                f"checkpoint tensor lm_head.weight has shape {lm_head_shape}; expected "
                f"({d.vocab}, {d.hidden})"
            )
        cut, pad = lm_head_share(model.lm_head.weight.shape[0], d.vocab, d.tp_rank)
        assert tuple(model.lm_head.weight.shape[1:]) == (d.hidden,), (
            f"the shell built lm_head {tuple(model.lm_head.weight.shape)}; this checkpoint's "
            f"is a dense [{d.vocab}, {d.hidden}] weight"
        )
        consumed |= self.fill(
            model.lm_head.weight, [("lm_head.weight", None, cut, pad)], weights, d
        )
        # Every parameter outside `core.w` must be lm_head.
        shell = {n for n, _ in model.named_parameters() if not n.startswith("model.w.")}
        assert shell == {"lm_head.weight"}, f"unfed shell parameters: {sorted(shell)}"

        if core.w["embed"].is_cuda:
            torch.cuda.synchronize(core.w["embed"].device)
        leftover = set(weights.keys()) - consumed
        expected = self.expected_unconsumed(d, weights.keys())
        if leftover != expected:
            skipped = [
                part
                for enabled, part in (
                    (getattr(d, "vision_enabled", True), "the vision tower"),
                    (d.mtp_enabled, "the MTP module"),
                )
                if not enabled
            ]
            extra = f" and {', '.join(skipped)}" if skipped else ""
            raise ValueError(
                "checkpoint coverage: leftover keys are not exactly this rank's off-window "
                f"experts{extra}; unexpected {sorted(leftover - expected)[:8]}, missed "
                f"{sorted(expected - leftover)[:8]}"
            )


def lm_head_share(rows: int, vocab: int, tp_rank: int) -> tuple[Cut, Callable]:
    """The cut and the pad that fill an lm_head the shell built with `rows` rows.

    Whole under attention DP (`rows == vocab`), else a vocab-parallel shard; an uneven vocab
    leaves the last shard short, zero-padded as the built-in LMHead does.
    """
    start = 0 if rows == vocab else tp_rank * rows
    stop = min(start + rows, vocab)
    assert start < stop, (rows, vocab, tp_rank)

    def pad(t: torch.Tensor, d) -> torch.Tensor:
        if t.shape[0] == rows:
            return t.contiguous()
        out = torch.zeros(rows, t.shape[1], dtype=t.dtype, device=t.device)
        out[: t.shape[0]] = t
        return out

    return (slice(start, stop),), pad


# ---------------------------------------------------------- the n-gram table --


def ngram_shard_keys(d: SimpleNamespace) -> list[str]:
    """The n-gram table's shard keys, in concatenation order."""
    prefix = ngram_prefix(d.ple_layer)
    return [f"{prefix}.shard_{s}.weight" for s in range(d.ple_shards)]


def ngram_table_sources(d: SimpleNamespace, rows_per_shard: int) -> list[tuple]:
    """`ple_table` manifest rows: shard `s`, read whole, fills rows from `s * rows_per_shard`."""
    return [
        (key, (span(s * rows_per_shard, rows_per_shard),), None, None)
        for s, key in enumerate(ngram_shard_keys(d))
    ]


def declare_ngram_table(core, d: SimpleNamespace, weights) -> int:
    """Register the n-gram table at the height its shards concatenate to; return rows per shard.

    The shards are contiguous row chunks (global row `r` is shard `r // rows_per_shard`), so
    the flat buffer takes the hash's global rows. On CUDA it is host memory the device
    addresses, stored as `core.ple_host_mode` says (`ple_host_table`); otherwise an ordinary
    allocation on the weights' device. The table is stored at `d.ple_table_dtype`, the
    checkpoint's own.
    """
    keys = ngram_shard_keys(d)
    for key in keys:
        if key not in weights:
            raise ValueError(f"checkpoint key missing: {key}")
    shapes = {tuple(weights[key].shape) for key in keys}
    if len(shapes) != 1:
        raise ValueError(
            f"the n-gram table's {len(keys)} shards do not share one shape: "
            f"{sorted(shapes)}; they are concatenated as equal contiguous row "
            f"chunks and an uneven one would shift every row above it"
        )
    rows_per_shard, head_dim = shapes.pop()
    if head_dim != d.ple_head_dim:
        raise ValueError(
            f"the n-gram table is {head_dim} wide but {d.ngram_heads} heads must "
            f"tile ple_embed_dim {d.ple_embed_dim}, i.e. {d.ple_head_dim}"
        )
    dtypes = {weights[key].dtype for key in keys}
    if dtypes != {d.ple_table_dtype}:
        raise ValueError(
            f"the n-gram table shards store dtypes {sorted(map(str, dtypes))}; this ModelCore "
            f"declares {d.ple_table_dtype} and does not convert it"
        )
    dtype = d.ple_table_dtype
    device = core.w["embed"].device
    rows = d.ple_shards * rows_per_shard
    check_ngram_id_space(d, weights, rows)
    mode = core.ple_host_mode
    identity = None
    if mode == _ple_host.NODE:
        _, read = _ple_host.shard_rows(weights, keys, rows_per_shard, read_entry)
        identity = _ple_host.table_identity(read, rows, head_dim, dtype, *keys)
    mapping = core.mapping
    core._ple_table_host = _ple_host.PleHostTable(
        mode,
        rows,
        head_dim,
        dtype,
        device,
        rank=mapping.tp_rank,
        world=mapping.tp_size,
        dp=core.dp_size,
        private=_host_resident_empty,
        identity=identity,
    )
    bind_ngram_table(core)
    return rows_per_shard


def check_ngram_id_space(d: SimpleNamespace, weights, rows: int) -> None:
    """Raise `ValueError` unless a table of `rows` rows holds the id space the checkpoint's
    per-head offsets and vocabulary sizes address, padded to a multiple of
    `ngram_vocab_divisor` by less than one divisor.

    An id past the end is a device-side assert that poisons the process. Shards padded one by
    one carry more padding than that, and do not concatenate to the padded id space: every id
    past the first shard would read a shifted row."""
    prefix = f"{LM}.layers.{d.ple_layer}.ple.ple_embedding"
    offsets = [
        int(v) for v in read_entry(weights[f"{prefix}.ngram_heads_offsets"], None).reshape(-1)
    ]
    vocab = [
        int(v) for v in read_entry(weights[f"{prefix}.ngram_heads_vocab_sizes"], None).reshape(-1)
    ]
    if len(offsets) != d.ngram_heads or len(vocab) != d.ngram_heads:
        raise ValueError(
            f"the n-gram table declares {len(offsets)} offsets and {len(vocab)} vocabulary sizes; "
            f"expected {d.ngram_heads} heads"
        )
    if any(o < 0 or v <= 0 for o, v in zip(offsets, vocab)):
        raise ValueError(
            f"the n-gram table has invalid per-head offsets {offsets} or vocabulary sizes {vocab}"
        )
    used = max(o + v for o, v in zip(offsets, vocab))
    divisor = d.ngram_vocab_divisor
    if used > rows:
        raise ValueError(
            f"the n-gram table has {rows} rows but its per-head offsets and vocabulary sizes "
            f"address {used}"
        )
    if rows % divisor or rows - used >= divisor:
        raise ValueError(
            f"the n-gram table has {rows} rows for an id space of {used}: not padded to a "
            f"multiple of make_ngram_vocab_size_divisible_by {divisor} by less than one "
            "divisor. Shards padded one by one do not concatenate to the padded id space, and "
            "every id past the first shard would read a shifted row"
        )


def bind_ngram_table(core) -> None:
    """`core.w["ple_table"]` as the host table's current view (a placeholder until a `node`
    table is mapped)."""
    host = core._ple_table_host
    table = host.table
    if table is None:
        table = torch.empty(0, host.cols, dtype=host.dtype, device="meta")
    core.w["ple_table"] = nn.Parameter(table, requires_grad=False)
    # Host offload relies on `nn.Parameter` sharing storage rather than copying.
    assert core.w["ple_table"].data_ptr() == table.data_ptr(), (
        "wrapping the n-gram table in nn.Parameter moved its storage"
    )


def close_ngram_table(core) -> None:
    """Release the n-gram table (in `node`, its chunks and the broker names other processes of
    the host may wait on); `ple_table` becomes the placeholder."""
    host = core._ple_table_host
    if host is None:
        return
    host.close()
    bind_ngram_table(core)
    core._ple_table_host = None


def fill_ngram_table(core, d: SimpleNamespace, weights, rows_per_shard: int) -> set:
    """Fill this rank's rows of the n-gram table (`ple_host_table`); return the shard keys."""
    keys = ngram_shard_keys(d)
    copy, read = _ple_host.shard_rows(weights, keys, rows_per_shard, read_entry)
    core._ple_table_host.fill(copy, read)
    bind_ngram_table(core)
    return set(keys)
