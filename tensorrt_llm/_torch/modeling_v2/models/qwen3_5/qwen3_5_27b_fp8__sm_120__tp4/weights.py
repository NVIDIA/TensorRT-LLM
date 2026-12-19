# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Weight loader: Qwen3.6-27B-FP8 (HF ``Qwen3_5ForConditionalGeneration``) / sm_120 / tp4.

Each TP rank reads only its own slices of the checkpoint (lazy safetensors slices) and builds
the tensors the forward runs on. The checkpoint is FP8 block-scaled (e4m3 weights, bf16
``weight_scale_inv`` on a 128x128 grid); the vision tower is not loaded.

API (what ``modeling.py`` calls)
--------------------------------
``Qwen35Dims.from_config(config, tp_size)``
    Dimensions and per-rank sizes from the HF config (text config or the composite one).
``weight_manifest(dims, options, include_mtp)``
    ``{name: (shape, dtype)}`` of every per-rank tensor, computed without touching the
    checkpoint. Use it to declare parameters; ``load`` checks every tensor against it.
``CheckpointReader(path)``
    Lazy view of a safetensors checkpoint directory (``model.safetensors.index.json``).
    Any object with ``keys()`` and ``read(key, rows=None, cols=None)`` works, e.g. a dict
    wrapper in tests.
``iter_rank_weights(reader, dims, rank, options, device, include_mtp=True)``
    Yields ``(name, tensor)`` for one rank, layer by layer, on ``device``.
``load_rank_weights(...)``
    The same, collected into a dict; also checks the manifest and that every checkpoint
    key was consumed (the vision tower and, without ``include_mtp``, ``mtp.*`` aside).

Names (per rank, no module prefix; ``L`` is the layer index, ``mtp.layers.0`` for the MTP
layer, which is a full-attention layer with a dense MLP)::

    embed_tokens.weight                 bf16 [vocab/tp, hidden]  vocab-sharded, rank r owns
                                        ids [r*vocab/tp, (r+1)*vocab/tp)
    norm.weight                         bf16 [hidden]
    lm_head.weight                      bf16 [vocab/tp, hidden]  vocab-sharded, rank r owns
                                        ids [r*vocab/tp, (r+1)*vocab/tp)
    layers.L.input_layernorm.weight, layers.L.post_attention_layernorm.weight
    layers.L.mlp.gate_up.weight         e4m3 [2*inter/tp, hidden]  rows [gate ; up]
    layers.L.mlp.gate_up.weight_scale   int32 UE8M0 kernel layout (see below)
    layers.L.mlp.down.weight            e4m3 [hidden, inter/tp]  (column split)
    layers.L.mlp.down.weight_scale      int32
  linear-attention (Gated-DeltaNet) layers::
    layers.L.linear_attn.in_proj_qkvz.weight  rows [q ; k ; v ; z] of this rank
                                        (q,k: key_heads/tp*key_dim; v,z: value_heads/tp*value_dim)
                                        bf16 by default (dequantized from FP8);
                                        e4m3 + ``.weight_scale`` int32 with
                                        ``options.keep_fp8_qkvz``
    layers.L.linear_attn.in_proj_ba.weight    bf16 [2*value_heads/tp, hidden]  rows [b ; a]
    layers.L.linear_attn.conv1d.weight  bf16 [conv_dim/tp, 1, kernel]  rows [q ; k ; v]
    layers.L.linear_attn.A_log, dt_bias bf16 [value_heads/tp]
    layers.L.linear_attn.norm.weight    bf16 [value_dim]  replicated
    layers.L.linear_attn.out_proj.weight / .weight_scale   e4m3 [hidden, value_heads/tp*value_dim]
  full-attention layers::
    layers.L.self_attn.qkv_proj.weight  e4m3 [(2*q_heads + 2*kv_heads)/tp*head_dim, hidden]
                                        rows [q ; k ; v]; ``q`` keeps the checkpoint's
                                        per-head interleave of query and output gate
    layers.L.self_attn.qkv_proj.weight_scale   int32
    layers.L.self_attn.o_proj.weight / .weight_scale   e4m3 [hidden, q_heads/tp*head_dim]
    layers.L.self_attn.q_norm.weight, k_norm.weight    bf16 [head_dim]
  MTP only::
    mtp.fc.weight [hidden, 2*hidden], mtp.pre_fc_norm_embedding.weight,
    mtp.pre_fc_norm_hidden.weight, mtp.norm.weight, mtp.layers.0.* as above.
    The drafter shares the target's embedding and lm_head.

FP8 weights are re-smoothed at load so every 128x128 block scale is a power of two (the SM120
GEMM reads UE8M0 scales) and ``weight_scale`` is stored in the int32 layout the GEMM reads
(`ops.gemm.fp8_block_scale_mm.kernel_scale`). Slicing on 128-row/column boundaries commutes
with the re-smoothing (blocks are independent), so each rank re-smooths its own slice.
``finalize=False`` skips the re-smoothing and returns ``weight_scale`` as fp32 block scales
(the checkpoint values, sliced), which is how the reconstruction test compares bytes.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Dict, Iterator, Mapping, Optional, Protocol, Tuple

import torch

from .ops.gemm import fp8_block_scale_mm as fp8mm
from .options import Sm120Tp4Options

BLOCK = fp8mm.BLOCK
_LM = "model.language_model"
_VISUAL_PREFIXES = ("model.visual.", "visual.")
e4m3 = torch.float8_e4m3fn
bf16 = torch.bfloat16


class Reader(Protocol):
    def keys(self) -> Any: ...

    def read(self, key: str, rows: Optional[slice] = None, cols: Optional[slice] = None): ...


class CheckpointReader:
    """Lazy safetensors reader: ``read`` copies only the requested rows/columns."""

    def __init__(self, path: str) -> None:
        from safetensors import safe_open

        self._path = path
        with open(os.path.join(path, "model.safetensors.index.json")) as f:
            self._file_of: Dict[str, str] = json.load(f)["weight_map"]
        self._safe_open = safe_open
        self._open: Dict[str, Any] = {}

    def keys(self):
        return self._file_of.keys()

    def _handle(self, key: str):
        fn = self._file_of[key]
        if fn not in self._open:
            self._open[fn] = self._safe_open(os.path.join(self._path, fn), "pt")
        return self._open[fn]

    def read(self, key: str, rows: Optional[slice] = None, cols: Optional[slice] = None):
        sl = self._handle(key).get_slice(key)
        shape = sl.get_shape()
        if rows is None and cols is None:
            return sl[:] if shape else sl[...]
        if len(shape) == 1:
            assert cols is None
            return sl[rows]
        if len(shape) == 2:
            return sl[
                rows if rows is not None else slice(None), cols if cols is not None else slice(None)
            ]
        assert cols is None, f"{key}: column slice on a {len(shape)}-D tensor"
        return sl[rows]


class DictReader:
    """`Reader` over in-memory tensors (tests)."""

    def __init__(self, tensors: Mapping[str, torch.Tensor]) -> None:
        self._t = tensors

    def keys(self):
        return self._t.keys()

    def read(self, key, rows=None, cols=None):
        t = self._t[key]
        if rows is not None:
            t = t[rows]
        if cols is not None:
            t = t[:, cols]
        return t.clone()


class _Tracked:
    """Wraps a reader to record which keys were read."""

    def __init__(self, reader: Reader) -> None:
        self.reader = reader
        self.used: set = set()

    def read(self, key, rows=None, cols=None):
        self.used.add(key)
        return self.reader.read(key, rows, cols)


@dataclass(frozen=True)
class Qwen35Dims:
    """Model dimensions and the per-rank sizes at ``tp_size``."""

    hidden: int
    inter: int
    vocab: int
    num_layers: int
    is_attn: Tuple[bool, ...]
    q_heads: int
    kv_heads: int
    head_dim: int
    lin_k_heads: int
    lin_v_heads: int
    lin_k_dim: int
    lin_v_dim: int
    conv_kernel: int
    tp: int
    has_mtp: bool

    @classmethod
    def from_config(cls, config: Any, tp_size: int) -> "Qwen35Dims":
        def get(c, name, default=None):
            if isinstance(c, Mapping):
                return c.get(name, default)
            return getattr(c, name, default)

        c = get(config, "text_config") or config
        layer_types = tuple(get(c, "layer_types"))
        d = cls(
            hidden=get(c, "hidden_size"),
            inter=get(c, "intermediate_size"),
            vocab=get(c, "vocab_size"),
            num_layers=get(c, "num_hidden_layers"),
            is_attn=tuple(t == "full_attention" for t in layer_types),
            q_heads=get(c, "num_attention_heads"),
            kv_heads=get(c, "num_key_value_heads"),
            head_dim=get(c, "head_dim"),
            lin_k_heads=get(c, "linear_num_key_heads"),
            lin_v_heads=get(c, "linear_num_value_heads"),
            lin_k_dim=get(c, "linear_key_head_dim"),
            lin_v_dim=get(c, "linear_value_head_dim"),
            conv_kernel=get(c, "linear_conv_kernel_dim"),
            tp=tp_size,
            has_mtp=bool(get(c, "mtp_num_hidden_layers", 0)),
        )
        d._validate()
        return d

    def _validate(self) -> None:
        assert len(self.is_attn) == self.num_layers
        for name, n in (
            ("num_attention_heads", self.q_heads),
            ("num_key_value_heads", self.kv_heads),
            ("linear_num_key_heads", self.lin_k_heads),
            ("linear_num_value_heads", self.lin_v_heads),
            ("vocab_size", self.vocab),
            ("intermediate_size", self.inter),
        ):
            assert n % self.tp == 0, f"{name}={n} is not divisible by tp={self.tp}"
        # Every rank slice of an FP8 weight must sit on the 128 block grid.
        for name, n in (
            ("q", self.q_heads // self.tp * self.head_dim * 2),
            ("kv", self.kv_heads // self.tp * self.head_dim),
            ("lin q/k", self.lin_k_heads // self.tp * self.lin_k_dim),
            ("lin v/z", self.lin_v_heads // self.tp * self.lin_v_dim),
            ("mlp", self.inter // self.tp),
            ("o_proj in", self.q_heads // self.tp * self.head_dim),
        ):
            assert n % BLOCK == 0, f"per-rank {name} size {n} is not a multiple of {BLOCK}"

    # per-rank sizes
    @property
    def q_rows(self) -> int:  # query + output gate, interleaved per head
        return self.q_heads // self.tp * self.head_dim * 2

    @property
    def kv_rows(self) -> int:
        return self.kv_heads // self.tp * self.head_dim

    @property
    def lk(self) -> int:
        return self.lin_k_heads // self.tp * self.lin_k_dim

    @property
    def lv(self) -> int:
        return self.lin_v_heads // self.tp * self.lin_v_dim

    @property
    def conv_rows(self) -> int:
        return 2 * self.lk + self.lv

    @property
    def vheads(self) -> int:
        return self.lin_v_heads // self.tp

    @property
    def inter_r(self) -> int:
        return self.inter // self.tp

    @property
    def vocab_r(self) -> int:
        return self.vocab // self.tp


# ---------------------------------------------------------------- manifest ---


def weight_manifest(
    dims: Qwen35Dims, options: Sm120Tp4Options, include_mtp: bool = True, finalize: bool = True
) -> Dict[str, Tuple[Optional[tuple], torch.dtype]]:
    """``{name: (shape, dtype)}`` of every per-rank tensor. The shape of an int32
    ``weight_scale`` is ``None``: its layout belongs to the GEMM op, not this table."""
    d = dims
    m: Dict[str, Tuple[Optional[tuple], torch.dtype]] = {}
    scale_dt = torch.int32 if finalize else torch.float32

    def fp8(name: str, rows: int, cols: int) -> None:
        m[f"{name}.weight"] = ((rows, cols), e4m3)
        # The int32 kernel layout belongs to the GEMM op, so its shape is not stated.
        m[f"{name}.weight_scale"] = (
            None if finalize else (-(-rows // BLOCK), cols // BLOCK),
            scale_dt,
        )

    def layer(p: str, attn: bool) -> None:
        m[f"{p}.input_layernorm.weight"] = ((d.hidden,), bf16)
        m[f"{p}.post_attention_layernorm.weight"] = ((d.hidden,), bf16)
        fp8(f"{p}.mlp.gate_up", 2 * d.inter_r, d.hidden)
        fp8(f"{p}.mlp.down", d.hidden, d.inter_r)
        if attn:
            fp8(f"{p}.self_attn.qkv_proj", d.q_rows + 2 * d.kv_rows, d.hidden)
            fp8(f"{p}.self_attn.o_proj", d.hidden, d.q_heads // d.tp * d.head_dim)
            m[f"{p}.self_attn.q_norm.weight"] = ((d.head_dim,), bf16)
            m[f"{p}.self_attn.k_norm.weight"] = ((d.head_dim,), bf16)
        else:
            rows = 2 * d.lk + 2 * d.lv
            if options.keep_fp8_qkvz:
                fp8(f"{p}.linear_attn.in_proj_qkvz", rows, d.hidden)
            else:
                m[f"{p}.linear_attn.in_proj_qkvz.weight"] = ((rows, d.hidden), bf16)
            m[f"{p}.linear_attn.in_proj_ba.weight"] = ((2 * d.vheads, d.hidden), bf16)
            m[f"{p}.linear_attn.conv1d.weight"] = ((d.conv_rows, 1, d.conv_kernel), bf16)
            m[f"{p}.linear_attn.A_log"] = ((d.vheads,), bf16)
            m[f"{p}.linear_attn.dt_bias"] = ((d.vheads,), bf16)
            m[f"{p}.linear_attn.norm.weight"] = ((d.lin_v_dim,), bf16)
            fp8(f"{p}.linear_attn.out_proj", d.hidden, d.lv)

    m["embed_tokens.weight"] = ((d.vocab_r, d.hidden), bf16)
    m["norm.weight"] = ((d.hidden,), bf16)
    m["lm_head.weight"] = ((d.vocab_r, d.hidden), bf16)
    for i in range(d.num_layers):
        layer(f"layers.{i}", d.is_attn[i])
    if include_mtp and d.has_mtp:
        m["mtp.fc.weight"] = ((d.hidden, 2 * d.hidden), bf16)
        m["mtp.pre_fc_norm_embedding.weight"] = ((d.hidden,), bf16)
        m["mtp.pre_fc_norm_hidden.weight"] = ((d.hidden,), bf16)
        m["mtp.norm.weight"] = ((d.hidden,), bf16)
        layer("mtp.layers.0", True)
    return m


# ----------------------------------------------------------------- loading ---


def _rows(start: int, n: int) -> slice:
    return slice(start, start + n)


def _read_fp8(
    rd: _Tracked,
    key: str,
    rows: Optional[slice] = None,
    cols: Optional[slice] = None,
    device="cuda",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """An FP8 weight slice and its fp32 block scales (the same slice on the 128 grid)."""
    w = rd.read(f"{key}.weight", rows, cols).to(device)
    srows = slice(rows.start // BLOCK, -(-rows.stop // BLOCK)) if rows is not None else None
    scols = slice(cols.start // BLOCK, -(-cols.stop // BLOCK)) if cols is not None else None
    for s in (rows, cols):
        if s is not None:
            assert s.start % BLOCK == 0 and s.stop % BLOCK == 0, (key, s)
    s = rd.read(f"{key}.weight_scale_inv", srows, scols).to(device).float()
    assert w.dtype == e4m3, (key, w.dtype)
    return w, s


def _finish_fp8(w: torch.Tensor, s: torch.Tensor, finalize: bool):
    if not finalize:
        return w, s
    w, s = fp8mm.resmooth_weight(w, s)
    return w, fp8mm.kernel_scale(w, s)


def _emit_fp8(name: str, w, s, finalize: bool):
    w, s = _finish_fp8(w.contiguous(), s.contiguous(), finalize)
    yield f"{name}.weight", w
    yield f"{name}.weight_scale", s


def _bf16(rd: _Tracked, key: str, device, rows=None, cols=None) -> torch.Tensor:
    t = rd.read(key, rows, cols).to(device)
    assert t.dtype == bf16, (key, t.dtype)
    return t


def _layer_weights(
    rd: _Tracked,
    d: Qwen35Dims,
    src: str,
    dst: str,
    attn: bool,
    r: int,
    options: Sm120Tp4Options,
    device,
    finalize: bool,
) -> Iterator[Tuple[str, torch.Tensor]]:
    yield f"{dst}.input_layernorm.weight", _bf16(rd, f"{src}.input_layernorm.weight", device)
    yield (
        f"{dst}.post_attention_layernorm.weight",
        _bf16(rd, f"{src}.post_attention_layernorm.weight", device),
    )

    # MLP: gate and up row-split, concatenated [gate ; up]; down column-split.
    n = d.inter_r
    gw, gs = _read_fp8(rd, f"{src}.mlp.gate_proj", _rows(r * n, n), device=device)
    uw, us = _read_fp8(rd, f"{src}.mlp.up_proj", _rows(r * n, n), device=device)
    yield from _emit_fp8(f"{dst}.mlp.gate_up", torch.cat([gw, uw]), torch.cat([gs, us]), finalize)
    dw, ds = _read_fp8(rd, f"{src}.mlp.down_proj", cols=_rows(r * n, n), device=device)
    yield from _emit_fp8(f"{dst}.mlp.down", dw, ds, finalize)

    if attn:
        a = f"{src}.self_attn"
        qw, qs = _read_fp8(rd, f"{a}.q_proj", _rows(r * d.q_rows, d.q_rows), device=device)
        kw, ks = _read_fp8(rd, f"{a}.k_proj", _rows(r * d.kv_rows, d.kv_rows), device=device)
        vw, vs = _read_fp8(rd, f"{a}.v_proj", _rows(r * d.kv_rows, d.kv_rows), device=device)
        yield from _emit_fp8(
            f"{dst}.self_attn.qkv_proj",
            torch.cat([qw, kw, vw]),
            torch.cat([qs, ks, vs]),
            finalize,
        )
        cols = d.q_heads // d.tp * d.head_dim
        ow, os_ = _read_fp8(rd, f"{a}.o_proj", cols=_rows(r * cols, cols), device=device)
        yield from _emit_fp8(f"{dst}.self_attn.o_proj", ow, os_, finalize)
        yield f"{dst}.self_attn.q_norm.weight", _bf16(rd, f"{a}.q_norm.weight", device)
        yield f"{dst}.self_attn.k_norm.weight", _bf16(rd, f"{a}.k_norm.weight", device)
        return

    la = f"{src}.linear_attn"
    # in_proj_qkv checkpoint rows: [q (key_heads*kd) ; k ; v (value_heads*vd)].
    full_k = d.lin_k_heads * d.lin_k_dim
    qkv_rows = (
        _rows(r * d.lk, d.lk),
        _rows(full_k + r * d.lk, d.lk),
        _rows(2 * full_k + r * d.lv, d.lv),
    )
    parts = [_read_fp8(rd, f"{la}.in_proj_qkv", rw, device=device) for rw in qkv_rows]
    parts.append(_read_fp8(rd, f"{la}.in_proj_z", _rows(r * d.lv, d.lv), device=device))
    if options.keep_fp8_qkvz:
        yield from _emit_fp8(
            f"{dst}.linear_attn.in_proj_qkvz",
            torch.cat([p[0] for p in parts]),
            torch.cat([p[1] for p in parts]),
            finalize,
        )
    else:
        # Dequantize on the block grid in fp32, round once to bf16.
        deq = [fp8mm.dequantize_weight(w, s).to(bf16) for w, s in parts]
        yield f"{dst}.linear_attn.in_proj_qkvz.weight", torch.cat(deq)
    yield (
        f"{dst}.linear_attn.in_proj_ba.weight",
        torch.cat(
            [
                _bf16(rd, f"{la}.in_proj_b.weight", device, _rows(r * d.vheads, d.vheads)),
                _bf16(rd, f"{la}.in_proj_a.weight", device, _rows(r * d.vheads, d.vheads)),
            ]
        ),
    )
    yield (
        f"{dst}.linear_attn.conv1d.weight",
        torch.cat([_bf16(rd, f"{la}.conv1d.weight", device, rw) for rw in qkv_rows]),
    )
    for nm in ("A_log", "dt_bias"):
        yield (
            f"{dst}.linear_attn.{nm}",
            _bf16(rd, f"{la}.{nm}", device, _rows(r * d.vheads, d.vheads)),
        )
    yield f"{dst}.linear_attn.norm.weight", _bf16(rd, f"{la}.norm.weight", device)
    ow, os_ = _read_fp8(rd, f"{la}.out_proj", cols=_rows(r * d.lv, d.lv), device=device)
    yield from _emit_fp8(f"{dst}.linear_attn.out_proj", ow, os_, finalize)


def iter_rank_weights(
    reader: Reader,
    dims: Qwen35Dims,
    rank: int,
    options: Optional[Sm120Tp4Options] = None,
    device: Any = "cuda",
    include_mtp: bool = True,
    finalize: bool = True,
    _tracker: Optional[_Tracked] = None,
) -> Iterator[Tuple[str, torch.Tensor]]:
    """Yield ``(name, tensor)`` for TP ``rank`` (see the module docstring for the names)."""
    options = options or Sm120Tp4Options()
    assert 0 <= rank < dims.tp
    rd = _tracker or _Tracked(reader)
    d = dims
    yield (
        "embed_tokens.weight",
        _bf16(rd, f"{_LM}.embed_tokens.weight", device, _rows(rank * d.vocab_r, d.vocab_r)),
    )
    yield "norm.weight", _bf16(rd, f"{_LM}.norm.weight", device)
    yield (
        "lm_head.weight",
        _bf16(rd, "lm_head.weight", device, _rows(rank * d.vocab_r, d.vocab_r)),
    )
    for i in range(d.num_layers):
        yield from _layer_weights(
            rd, d, f"{_LM}.layers.{i}", f"layers.{i}", d.is_attn[i], rank, options, device, finalize
        )
    if include_mtp and d.has_mtp:
        yield "mtp.fc.weight", _bf16(rd, "mtp.fc.weight", device)
        for nm in ("pre_fc_norm_embedding", "pre_fc_norm_hidden", "norm"):
            yield f"mtp.{nm}.weight", _bf16(rd, f"mtp.{nm}.weight", device)
        yield from _layer_weights(
            rd, d, "mtp.layers.0", "mtp.layers.0", True, rank, options, device, finalize
        )


def load_rank_weights(
    reader: Reader,
    dims: Qwen35Dims,
    rank: int,
    options: Optional[Sm120Tp4Options] = None,
    device: Any = "cuda",
    include_mtp: bool = True,
    finalize: bool = True,
) -> Dict[str, torch.Tensor]:
    """Collect `iter_rank_weights`, then check the manifest (names, dtypes, shapes) and that
    every checkpoint key was consumed."""
    options = options or Sm120Tp4Options()
    tracker = _Tracked(reader)
    out = dict(
        iter_rank_weights(reader, dims, rank, options, device, include_mtp, finalize, tracker)
    )
    expected = weight_manifest(dims, options, include_mtp, finalize)
    missing, extra = sorted(set(expected) - set(out)), sorted(set(out) - set(expected))
    if missing or extra:
        raise RuntimeError(f"weight set mismatch: missing {missing[:5]} extra {extra[:5]}")
    for name, (shape, dtype) in expected.items():
        t = out[name]
        if t.dtype != dtype or (shape is not None and tuple(t.shape) != shape):
            raise RuntimeError(f"{name}: got {tuple(t.shape)} {t.dtype}, expected {shape} {dtype}")
    unread = [
        k
        for k in reader.keys()
        if k not in tracker.used
        and not k.startswith(_VISUAL_PREFIXES)
        and (include_mtp or not k.startswith("mtp."))
    ]
    # *_scale_inv of weights read through `_read_fp8` are tracked by that call; in_proj_a/b
    # etc. likewise. Anything left is a checkpoint tensor this loader does not know.
    if unread:
        raise RuntimeError(f"checkpoint keys not loaded: {unread[:8]} ({len(unread)} total)")
    return out
