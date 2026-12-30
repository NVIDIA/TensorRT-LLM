# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""TurboQuant cold-page layout, metadata, and Triton kernel dispatch."""

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Sequence

import torch

from tensorrt_llm._utils import current_cuda_stream
from tensorrt_llm.math_utils import pad_up

from ...pyexecutor.resource_manager import DataType
from ..buffers import KVCCBuffers
from . import turboquant_math as tq_math
from .quantization_for_cold_page import (
    _DEEPSEEK_V4_COMPRESS,
    _DEEPSEEK_V4_CSA_ROLES,
    _DEEPSEEK_V4_HCA_ROLES,
    _DEEPSEEK_V4_NOPE_DIM,
    _DEEPSEEK_V4_ROPE_DIM,
    _DEEPSEEK_V4_ROW_STRIDE,
    _RUNTIME_TYPES,
    ColdPageQuantizationCompression,
    _ColdPageBufferLayout,
    _ColdPageCodecState,
    _ColdPageLayerLayout,
)

if TYPE_CHECKING:
    from transformers import PretrainedConfig

    from tensorrt_llm.llmapi.llm_args import ColdPageQuantizationCompressionConfig
    from tensorrt_llm.runtime.kv_cache_manager_v2 import AttentionLayerConfig

_TORCH_DTYPES = (torch.float16, torch.bfloat16, torch.float8_e4m3fn)
_ALIGNMENT = 16
_MAX_PIECES = 4
_MAX_INSTANCE_WIDTH = 512
_INSTANCE_WIDTH = 256
_BIT_PLANES = {1: (1, 0), 2: (2, 0), 3: (2, 1), 4: (4, 0)}
_LUT_STRIDE = 16  # fp32 entries per codebook in the kernels' centroid table (LUT_STRIDE)
# Fractional bits b + 0.5 give one in _HIGH_GROUP_DIVISOR channels b + 1 bits and the rest b bits,
# as the paper's KV cache experiments do (TurboQuant, Sec. 4.3: 32 of 128 channels): with one BF16
# scale per group, a 128-value vector takes (32 (b + 1) + 96 b + 2 * 16) / 128 = b + 0.5 bits.
_HIGH_GROUP_DIVISOR = 4
# Rows (tokens) of a KV head that can choose its fractional-bit channel split: its first this many
# encoded rows, those of the first encode call that brings values of the head (see
# _tq_split_kernel). The provider passes the split kernel what is left of them until none is.
_SPLIT_VOTE_ROWS = 1024
#: Version of the encoded page layout this codec writes, its `cold_page_format_version`. Bump it
#: with any change that makes a page encoded before it decode differently (the bit planes, the
#: norms, the fractional-bit split-mask layout, or the rotation/codebooks derived from the seed),
#: so a store that outlives a server never mixes the two.
_COLD_PAGE_FORMAT_VERSION = 1
# A 64-bit stand-in for the KVCM addresses when kernels are compiled ahead of use.
_ADDRESS = 1 << 40


def _centroid_table(constants: dict[str, Any]) -> torch.Tensor:
    """The kernels' centroid table: signed codebooks 0 and 1 in code order, fp32.

    Built from the positive centroids of the CB constants and their negations, so a lookup returns
    exactly the value the symmetric codebook gives a code.
    """
    table = torch.zeros(2, _LUT_STRIDE, dtype=torch.float32)
    for row, name in enumerate("01"):
        half = 1 << (constants[f"BITS{name}"] - 1)
        positive = torch.tensor(constants[f"CB{name}"][7 : 7 + half], dtype=torch.float32)
        table[row, : 2 * half] = torch.cat((-positive.flip(0), positive))
    return table


def _power_of_two_pieces(width: int) -> tuple[int, ...]:
    """Split ``width`` into descending powers of two, e.g. 576 -> (512, 64)."""
    return tuple(1 << bit for bit in reversed(range(width.bit_length())) if width >> bit & 1)


def _cuda_stream(stream: int, device: torch.device) -> torch.cuda.Stream:
    """The CUDA stream of a raw handle (0 is the default stream)."""
    if stream:
        return torch.cuda.ExternalStream(stream, device=device)
    return torch.cuda.default_stream(device)


@dataclass(frozen=True)
class _TurboQuantGeometry:
    """Compile-time shape of the cold section of one quantized buffer.

    Buffers with equal geometry share one kernel launch.
    """

    runtime_type: int
    mode: Literal["integer", "fractional"]
    group_bits: tuple[int, ...]
    width: int
    stride: int
    start: int
    rows: int
    tokens_per_page: int

    @property
    def blocked(self) -> bool:
        """Whether an integer-bit row wider than 512 is split into independent TurboQuant instances.

        Decoding accumulates every output value of an instance on chip (at most 512 fp32
        columns of tensor memory, shared with the staged operand), so such a row is coded as
        pieces of 256 values and the rest, decoded on tensor cores.
        """
        return self.mode == "integer" and self.width > _MAX_INSTANCE_WIDTH

    @property
    def pieces(self) -> tuple[int, ...]:
        """Power-of-two widths in which the kernels load a row (and, if blocked, encode it)."""
        if self.blocked:
            full, rest = divmod(self.width, _INSTANCE_WIDTH)
            return (_INSTANCE_WIDTH,) * full + ((rest,) if rest else ())
        return _power_of_two_pieces(self.width)

    @property
    def groups(self) -> tuple[tuple[int, int], ...]:
        """(width, bits) of every coded group of a row, in coordinate order."""
        if self.mode == "fractional":
            # The high-bit group (a quarter of the channels), then the other.
            high = self.width // _HIGH_GROUP_DIVISOR
            return ((high, self.group_bits[0]), (self.width - high, self.group_bits[1]))
        # One set of bit planes; blocked instances own consecutive chunks of it.
        return ((self.width, self.group_bits[0]),)

    @property
    def instances(self) -> tuple[int, ...]:
        """Width of every TurboQuant instance of a row (each has its own scale)."""
        if self.blocked:
            return self.pieces
        return tuple(width for width, _ in self.groups)

    @property
    def element_bytes(self) -> int:
        return 1 if self.runtime_type == 2 else 2

    @property
    def raw_elements(self) -> int:
        return self.stride - self.width

    def regions(self) -> dict[str, int]:
        """Byte offsets of every region of the section, and its total size under "end"."""
        offsets: dict[str, int] = {}
        cursor = 0
        for group, (width, bits) in zip("AB", self.groups):
            for plane, plane_bits in enumerate(_BIT_PLANES[bits]):
                offsets[f"{group}{plane}"] = cursor
                cursor += pad_up(self.rows * width * plane_bits // 8, _ALIGNMENT)
        # One BF16 scale per row and instance.
        offsets["scale"] = cursor
        cursor += pad_up(self.rows * 2 * len(self.instances), _ALIGNMENT)
        if self.mode == "fractional":
            offsets["mask"] = cursor
            cursor += pad_up(self.rows // self.tokens_per_page * self.width // 8, _ALIGNMENT)
        offsets["raw"] = cursor
        cursor += pad_up(self.rows * self.raw_elements * self.element_bytes, _ALIGNMENT)
        offsets["end"] = cursor
        return offsets

    def kernel_constants(
        self, encode: bool, capability: tuple[int, int] = (0, 0)
    ) -> dict[str, Any]:
        """Compile-time arguments and launch options of the encode or decode kernel.

        The returned mapping matches the exact signature of the selected kernel (except integer
        decode, where per-pass ``PASS`` and ``HALVES`` are supplied at warmup; ``HALVES`` is
        included here for ``decode_passes``). ``capability`` is the GPU's compute capability; the
        launch shapes measured on SM100-family GPUs apply only there.
        """
        import triton
        import triton.language as tl

        pieces = self.pieces
        chunk = min(min(width & -width for width in self.instances), 128)
        regions = self.regions()
        groups = self.groups
        planes_a = _BIT_PLANES[groups[0][1]]
        elem = (tl.float16, tl.bfloat16, tl.float8e4nv)[self.runtime_type]
        piece_constants = {f"P{i}": (pieces[i] if i < len(pieces) else 0) for i in range(4)}

        codebooks: dict[str, Any] = {}
        if encode or self.mode == "integer":
            if self.blocked:  # instance 0 and those of its width use CB0, the last one CB1
                coded = ((pieces[0], groups[0][1]), (pieces[-1], groups[0][1]))
            else:
                coded = (groups[0], groups[-1])
            for name, (width, bits) in zip("01", coded):
                # Positive half of the symmetric codebook: thresholds T1..T7, centroids C0..C7.
                centroids, thresholds = tq_math.lloyd_max_codebook(width, bits)
                half = 1 << (bits - 1)
                positive_thresholds = [float(t) for t in thresholds[half:]]
                positive_centroids = [float(c) for c in centroids[half:]]
                codebooks[f"BITS{name}"] = bits
                codebooks[f"CB{name}"] = tuple(
                    positive_thresholds
                    + [0.0] * (7 - len(positive_thresholds))
                    + positive_centroids
                    + [0.0] * (8 - len(positive_centroids))
                )

        if self.mode == "fractional":
            # One program per KV head of a Page: its rows are coded at most 32 at a time (a power
            # of two dividing the head), so any number of tokens per Page fits. Each group is coded
            # over its channels (a quarter of them, then the rest), loaded as power-of-two pieces,
            # one group at a time.
            sub_rows = min(self.tokens_per_page & -self.tokens_per_page, 32)
            block_m = max(16, sub_rows)
            # Codes are rotated and stored in chunks of C coordinates, small enough for 32-row
            # tiles to keep their operands in registers (measured on GB300).
            chunk = min(chunk, 64 if self.width >= 512 else 32)
            group_pieces = tuple(_power_of_two_pieces(width) for width, _ in groups)
            planes_b = _BIT_PLANES[groups[-1][1]]
            # Measured on GB300: few warps per head, so that many heads share an SM. Decoding rows
            # wider than 448 takes four: with fewer, ptxas 13.x (with Triton's
            # --regAllocOptLevel=2) falls back to 32 registers.
            if encode:
                warps = 1 if self.width <= 64 else 2
            else:
                warps = 1 if self.width <= 64 else 2 if self.width <= 448 else 4
            constants: dict[str, Any] = dict(
                ELEM=elem,
                N=self.width,
                N_PAD=triton.next_power_of_2(self.width),
                STRIDE=self.stride,
                QS=self.start,
                **(piece_constants if encode else {}),
                **{
                    f"Q{i}": (group_pieces[0][i] if i < len(group_pieces[0]) else 0)
                    for i in range(4)
                },
                **{
                    f"R{i}": (group_pieces[1][i] if i < len(group_pieces[1]) else 0)
                    for i in range(4)
                },
                C=chunk,
                ROWS=self.rows,
                BLOCK_M=block_m,
                TILE_ROWS=self.tokens_per_page,
                SUB_ROWS=sub_rows,
                **codebooks,
                OFF_A0=regions["A0"],
                W_A0=planes_a[0],
                OFF_A1=regions.get("A1", 0),
                W_A1=planes_a[1],
                OFF_B0=regions["B0"],
                W_B0=planes_b[0],
                OFF_B1=regions.get("B1", 0),
                W_B1=planes_b[1],
                OFF_SCALE=regions["scale"],
                OFF_MASK=regions["mask"],
                OFF_RAW=regions["raw"],
                RAW=self.raw_elements,
                RAW_BLOCK=triton.next_power_of_2(max(self.raw_elements, 1)),
                num_warps=warps,
                num_stages=1 if self.width > 256 else 2,
            )
            return constants

        # Tensor-core tiles of 64+ rows accumulate in tensor memory: 512 fp32 columns shared
        # by the accumulators and the staged operand. Decoding accumulates a whole instance;
        # wider ones use 32-row tiles, whose accumulators live in registers.
        accumulated = max(self.instances)
        if encode and self.width == 128:
            # Small tiles keep more programs in flight; encoding is bound by the host link.
            block_m = 32
        elif encode or accumulated <= 128:
            block_m = 128 if self.width <= 128 else 64
        elif accumulated <= 448:
            block_m = 64
        else:
            block_m = 32
        launch = self._wide_mse_launch(encode, accumulated, capability)
        block_m = launch.pop("block_m", block_m)
        halves = launch.pop("halves", False)
        pages_per_tile, rows_pad = 1, self.rows
        if self.rows < block_m:
            rows_pad = triton.next_power_of_2(self.rows)
            pages_per_tile = block_m // rows_pad
        constants = dict(
            ELEM=elem,
            N=self.width,
            STRIDE=self.stride,
            QS=self.start,
            **piece_constants,
            C=chunk,
            ROWS=self.rows,
            BLOCK_M=block_m,
            PAGES_PER_TILE=pages_per_tile,
            ROWS_PAD=rows_pad,
            BLOCKED=self.blocked,
            **codebooks,
            OFF_A0=regions["A0"],
            W_A0=planes_a[0],
            OFF_A1=regions.get("A1", 0),
            W_A1=planes_a[1],
            OFF_SCALE=regions["scale"],
            OFF_RAW=regions["raw"],
            RAW=self.raw_elements,
            RAW_BLOCK=triton.next_power_of_2(max(self.raw_elements, 1)),
            **{
                "num_warps": 4 if block_m * self.width <= 4096 else 8,
                # Wide rows keep their pieces resident; pipelining their matrix tiles would not fit.
                "num_stages": 1 if self.width > 256 else 2,
                **launch,
            },
        )
        if encode:
            constants["PASS"] = -1
        else:
            constants["HALVES"] = halves
        return constants

    def split_constants(self) -> dict[str, Any]:
        """Compile-time arguments and launch options of ``_tq_split_kernel``."""
        import triton
        import triton.language as tl

        pieces = self.pieces
        high = self.groups[0][0]
        return dict(
            ELEM=(tl.float16, tl.bfloat16, tl.float8e4nv)[self.runtime_type],
            N=self.width,
            N_PAD=triton.next_power_of_2(self.width),
            STRIDE=self.stride,
            QS=self.start,
            **{f"P{i}": (pieces[i] if i < len(pieces) else 0) for i in range(4)},
            TILE_ROWS=self.tokens_per_page,
            K=high,
            SORT_K=triton.next_power_of_2(high),
            num_warps=1 if self.width <= 64 else 2,
        )

    def decode_passes(self, halves: bool) -> tuple[tuple[int, bool], ...]:
        """(PASS, HALVES) of every decode launch of a row.

        Blocked rows decode one instance per pass (PASS), every other row in one pass (-1). With
        ``halves``, a row that is a single integer-bit instance accumulates its output columns in
        two halves; each chunk of its codes is still read once.
        """
        if self.blocked:
            return tuple((decode_pass, False) for decode_pass in range(len(self.instances)))
        single = self.mode == "integer" and len(self.pieces) == 1
        return ((-1, bool(halves) and single),)

    def _wide_mse_launch(
        self, encode: bool, accumulated: int, capability: tuple[int, int]
    ) -> dict[str, int]:
        """Tiles, warps, stages, register cap and decode column halves of integer-bit rows wider than
        256.

        Measured on GB300 (SM103) and used on SM100-family GPUs only; other GPUs keep the generic
        shapes. MLA latents (576 values, three instances) and DeepSeek-V4 CSA rows (448) encode
        fastest with 64-row tiles of 8 warps capped at 128 registers, so that two programs share
        an SM; blocked rows also pipeline their matrix tiles. Decoding takes 128-row tiles; a
        single instance wider than 448 (512 values) accumulates its output columns in two halves
        of 256, whose accumulators fit tensor memory.
        """
        if self.mode != "integer" or self.width <= 256 or capability[0] != 10:
            return {}
        if encode:
            if self.blocked:
                return dict(block_m=64, num_warps=8, num_stages=2, maxnreg=128)
            if accumulated <= 448:
                return dict(block_m=64, num_warps=8, num_stages=1, maxnreg=128)
            return {}
        if self.blocked:
            return dict(block_m=128, num_warps=4, num_stages=1)
        if accumulated <= 448:
            return dict(block_m=128, num_warps=8, num_stages=1)
        if len(self.pieces) == 1:
            return dict(block_m=128, num_warps=8, num_stages=1, halves=True)
        return dict(block_m=32, num_warps=8, num_stages=2)

    @staticmethod
    def grid(constants: dict[str, Any], num_pages: int) -> tuple[int, int]:
        """(programs along the Page axis, tiles per buffer) for a call with ``num_pages``."""
        pages_per_tile = constants.get("PAGES_PER_TILE", 1)
        tile_rows = constants.get("TILE_ROWS", constants["BLOCK_M"])
        tiles = -(-constants["ROWS"] // tile_rows) if pages_per_tile == 1 else 1
        return -(-num_pages // pages_per_tile), tiles


@dataclass
class _TurboQuantLaunch:
    """One kernel launch per call: buffers of one geometry, or every losslessly copied buffer."""

    num_buffers: int
    table: torch.Tensor
    encode_args: tuple
    decode_args: tuple
    encode_constants: dict[str, Any]
    decode_constants: dict[str, Any]
    hot_base: int = 0
    """Address all hot offsets of the table are relative to (the lowest hot buffer)."""
    encode_kernel: Any = None
    """Kernels compiled at configure time and launched without the JIT dispatcher."""
    decode_kernels: tuple = ()
    copy: bool = False
    split: torch.Tensor | None = None
    """Fractional bits: the channel split of every KV head of every buffer, ``[buffers, heads,
    width / 8]`` bytes in the mask format of a cold Page; every encode codes with it."""
    chosen: torch.Tensor | None = None
    """Fractional bits: whether each KV head's split is chosen (int32 ``[buffers, heads]``)."""
    split_kernel: Any = None
    split_rows: int = 0
    """Rows of each KV head encoded while the split kernel still runs (``_SPLIT_VOTE_ROWS``)."""
    split_event: torch.cuda.Event | None = None
    """Recorded after the kernels of the last call that ran the split kernel. Encodes on other
    streams wait for it, so no encode reads a split that another stream is still choosing."""

    @property
    def fractional(self) -> bool:
        return self.split is not None


@dataclass(frozen=True)
class _TurboQuantColdPageMetadata:
    """Launch metadata of one KVCM lifecycle; the tensors live on the KVCM's device."""

    launches: tuple[_TurboQuantLaunch, ...]
    cold_page_bytes: int


class TurboQuantColdPageQuantizationCompression(ColdPageQuantizationCompression):
    """TurboQuant cold pages (arXiv 2504.19874): rotation and Lloyd-Max codebooks (mse).

    Fractional bit widths (2.5, 3.5) code a quarter of the channels of each KV head one bit higher
    than the rest; each KV head's split is chosen once from the first values encoded (see
    ``_tq_split_kernel``).
    """

    _FORMAT_NAME = "TurboQuant"
    _RANGE_ALIGNMENT = 16
    _RANGE_ALIGNMENT_UNIT = "TurboQuant rotation pieces"
    # The rotation is drawn on the CPU from `turboquant_seed`, the codebooks follow from the bits,
    # and fractional-bit split masks are stored inside each encoded page, so the config names the
    # encoding with no extra runtime state in the fingerprint.
    cold_page_format_version = _COLD_PAGE_FORMAT_VERSION

    def __init__(
        self,
        config: "ColdPageQuantizationCompressionConfig",
        *,
        pretrained_config: "PretrainedConfig",
    ) -> None:
        super().__init__(config, pretrained_config=pretrained_config)
        bits = float(config.turboquant_bits)
        self._bits = bits
        self._seed = int(config.turboquant_seed)
        if bits != int(bits):
            # The quarter of the channels with the largest energy gets the next bit width up, the
            # rest the one below.
            self._mode = "fractional"
            self._group_bits = (math.ceil(bits), math.floor(bits))
        else:
            self._mode = "integer"
            self._group_bits = (int(bits),)
        self._parameters: dict[tuple, tuple[torch.Tensor, ...]] = {}

    def build_codec_state(
        self,
        cache_config: object,
        *,
        runtime_dtype: DataType,
        pp_layers: Sequence[int],
        num_kv_heads_per_layer: Sequence[int],
        head_dim_per_layer: Sequence[int],
        is_draft: bool = False,
    ) -> _ColdPageCodecState:
        from tensorrt_llm.runtime.kv_cache_manager_v2 import AttentionLayerConfig

        runtime_type = _RUNTIME_TYPES.get(runtime_dtype)
        attention_layers = [
            layer for layer in cache_config.layers if isinstance(layer, AttentionLayerConfig)
        ]
        if attention_layers and runtime_type is None:
            raise RuntimeError(
                "TurboQuant cold-page compression supports FP16, BF16, or FP8 "
                f"Attention KV, not {runtime_dtype}"
            )
        runtime_type = runtime_type if runtime_type is not None else 0

        skip_rope = self._skip_rope(is_draft)

        layouts: dict[int, _ColdPageLayerLayout] = {}
        deepseek_v4_layers: set[int] = set()
        if getattr(self.pretrained_config, "model_type", None) == "deepseek_v4":
            deepseek_v4_layouts = self._build_deepseek_v4_layer_layouts(
                cache_config,
                attention_layers=attention_layers,
                pp_layers=pp_layers,
                runtime_type=runtime_type,
                skip_rope=skip_rope,
            )
            deepseek_v4_layers = set(deepseek_v4_layouts)
            layouts.update(
                {lid: layout for lid, layout in deepseek_v4_layouts.items() if layout is not None}
            )

        for layer in attention_layers:
            layer_id = int(layer.layer_id)
            if layer_id in deepseek_v4_layers:
                continue
            buffer_roles = {str(buffer.role) for buffer in layer.buffers}
            if "key" not in buffer_roles:
                raise NotImplementedError(
                    "TurboQuant cold-page compression requires an Attention key buffer"
                )
            compressed_roles = ("key", "value") if "value" in buffer_roles else ("key",)
            head_dim = int(head_dim_per_layer[layer_id])
            key_range = self._calculate_quantized_range(
                head_dim,
                skip_rope=skip_rope,
                key_only=compressed_roles == ("key",),
                buffer_name=f"cold-page layer {layer_id} key",
            )
            buffers = [
                _ColdPageBufferLayout(
                    role=role,
                    quantized_range_start=key_range[0] if role == "key" else 0,
                    quantized_range_elements=key_range[1] if role == "key" else head_dim,
                )
                for role in compressed_roles
            ]
            for buffer in buffers:
                self._check_quantized_width(buffer.quantized_range_elements, layer_id, buffer.role)
            buffers += [
                _ColdPageBufferLayout(role=str(buffer.role))
                for buffer in layer.buffers
                if str(buffer.role) not in compressed_roles
            ]
            layouts[layer_id] = _ColdPageLayerLayout(
                layer_id=layer_id,
                num_kv_heads=int(num_kv_heads_per_layer[layer_id]),
                tokens_per_page=int(cache_config.tokens_per_block),
                raw_row_stride_elements=head_dim,
                buffers=tuple(buffers),
            )

        return _ColdPageCodecState(
            layer_layouts=layouts,
            layer_ids=tuple(sorted(layouts)),
            runtime_type=runtime_type,
        )

    def _check_quantized_width(self, width: int, layer_id: int, role: str) -> None:
        if width <= 0 or width % 16:
            raise ValueError(
                "TurboQuant cold pages need a quantized width divisible by 16; "
                f"layer {layer_id} {role} has {width}"
            )
        # Fractional bits code a quarter of the channels and the rest as 16-value pieces.
        if self._mode == "fractional" and width % (16 * _HIGH_GROUP_DIVISOR):
            raise ValueError(
                f"turboquant_bits={self._bits:g} needs quantized widths divisible by "
                f"{16 * _HIGH_GROUP_DIVISOR}; layer {layer_id} {role} has {width}. Set "
                "kv_cache_compression_config.turboquant_bits to 2, 3, or 4 for this model"
            )
        if width >= 2 * _MAX_INSTANCE_WIDTH:
            raise NotImplementedError(
                f"TurboQuant cold pages support fewer than {2 * _MAX_INSTANCE_WIDTH} quantized "
                f"elements per vector; layer {layer_id} {role} has {width}"
            )
        rest = width % _INSTANCE_WIDTH
        if self._mode == "integer" and width > _MAX_INSTANCE_WIDTH and rest & (rest - 1):
            raise NotImplementedError(
                f"TurboQuant cold pages split vectors wider than {_MAX_INSTANCE_WIDTH} into "
                f"{_INSTANCE_WIDTH}-value instances plus a power-of-two rest; layer {layer_id} "
                f"{role} has {width} quantized elements"
            )
        # Widths divisible by 64 below 1024 also give both fractional-bit groups at most 4 pieces.
        if len(_power_of_two_pieces(width // 16)) > _MAX_PIECES:
            raise NotImplementedError(
                f"TurboQuant cold pages split each vector into at most {_MAX_PIECES} power-of-two "
                f"pieces; layer {layer_id} {role} has {width} quantized elements"
            )

    def _build_deepseek_v4_layer_layouts(
        self,
        cache_config: object,
        *,
        attention_layers: Sequence["AttentionLayerConfig"],
        pp_layers: Sequence[int],
        runtime_type: int,
        skip_rope: bool,
    ) -> dict[int, _ColdPageLayerLayout | None]:
        """CSA rows: the 448 NoPE values, and the 64 RoPE values unless ``skip_rope``, are encoded;
        the indexer cache is kept unchanged. None selects the lossless fallback."""

        roles_by_layer, has_csa_cache, _ = self._deepseek_v4_model_layers(
            attention_layers, pp_layers
        )
        layouts: dict[int, _ColdPageLayerLayout | None] = {}
        for layer in attention_layers:
            layer_id = int(layer.layer_id)
            buffer_roles = roles_by_layer.get(layer_id)
            if buffer_roles is None:
                continue
            if buffer_roles != _DEEPSEEK_V4_CSA_ROLES:
                layouts[layer_id] = None
                if has_csa_cache and buffer_roles == _DEEPSEEK_V4_HCA_ROLES:
                    # Co-located with the CSA cache in one lifecycle: owned, but stored as is.
                    layouts[layer_id] = _ColdPageLayerLayout(
                        layer_id=layer_id,
                        num_kv_heads=0,
                        tokens_per_page=0,
                        raw_row_stride_elements=0,
                        buffers=tuple(
                            _ColdPageBufferLayout(role=str(buffer.role)) for buffer in layer.buffers
                        ),
                    )
                continue
            tokens_per_page = self._deepseek_v4_csa_tokens_per_page(
                cache_config, layer, runtime_type=runtime_type
            )
            # A compressed row is 448 NoPE elements followed by 64 RoPE elements.
            range_start, range_elements = self._calculate_quantized_range(
                _DEEPSEEK_V4_ROW_STRIDE,
                skip_rope=skip_rope,
                rope=(_DEEPSEEK_V4_NOPE_DIM, _DEEPSEEK_V4_ROPE_DIM),
                buffer_name=f"cold-page layer {layer_id} {_DEEPSEEK_V4_COMPRESS}",
            )
            self._check_quantized_width(range_elements, layer_id, _DEEPSEEK_V4_COMPRESS)
            layouts[layer_id] = _ColdPageLayerLayout(
                layer_id=layer_id,
                num_kv_heads=1,
                tokens_per_page=tokens_per_page,
                raw_row_stride_elements=_DEEPSEEK_V4_ROW_STRIDE,
                buffers=tuple(
                    _ColdPageBufferLayout(
                        role=str(buffer.role),
                        quantized_range_start=range_start,
                        quantized_range_elements=range_elements,
                    )
                    if str(buffer.role) == _DEEPSEEK_V4_COMPRESS
                    else _ColdPageBufferLayout(role=str(buffer.role))
                    for buffer in layer.buffers
                ),
            )
        return layouts

    def _page_index_location(self, native: Any) -> object:
        return native.ColdPageIndexLocation.DEVICE

    def build_lifecycle_metadata(
        self, buffers: KVCCBuffers, codec_state: _ColdPageCodecState, lifecycles: Sequence[object]
    ) -> tuple[_TurboQuantColdPageMetadata, ...]:
        # Geometry determines table and mask sizes. Reserve all groups before compiling kernels.
        element_bytes = 1 if codec_state.runtime_type == 2 else 2
        layouts = []
        for index, lifecycle in enumerate(lifecycles):
            quantized: dict[_TurboQuantGeometry, list[tuple[int, int, int]]] = {}
            copied: list[tuple[int, int, int, int]] = []
            cursor = 0
            for layer_id, hot_buffers in lifecycle.layers.items():
                layout = codec_state.layer_layouts[int(layer_id)]
                if set(hot_buffers) != {buffer.role for buffer in layout.buffers}:
                    raise ValueError(
                        f"Cold-page layer {layer_id} roles do not match its KVCM layout"
                    )
                rows = layout.num_kv_heads * layout.tokens_per_page
                for buffer in layout.buffers:
                    hot = hot_buffers[buffer.role]
                    raw_base, raw_slot_bytes = int(hot.raw_base), int(hot.raw_slot_bytes)
                    raw_bytes = int(hot.raw_bytes)
                    if raw_base <= 0 or raw_bytes <= 0 or raw_bytes > raw_slot_bytes:
                        raise ValueError("Cold-page hot buffer has invalid address or size")
                    if not buffer.quantized_range_elements:
                        copied.append((raw_base, raw_slot_bytes, raw_bytes, cursor))
                        cursor += pad_up(raw_bytes, _ALIGNMENT)
                        continue
                    if raw_bytes != rows * layout.raw_row_stride_elements * element_bytes:
                        raise ValueError("Hot buffer size does not match TurboQuant geometry")
                    if raw_base % _ALIGNMENT or raw_slot_bytes % _ALIGNMENT:
                        raise ValueError(
                            "TurboQuant hot address and Slot stride must be 16-byte aligned"
                        )
                    geometry = _TurboQuantGeometry(
                        runtime_type=codec_state.runtime_type,
                        mode=self._mode,
                        group_bits=self._group_bits,
                        width=buffer.quantized_range_elements,
                        stride=layout.raw_row_stride_elements,
                        start=buffer.quantized_range_start,
                        rows=rows,
                        tokens_per_page=layout.tokens_per_page,
                    )
                    quantized.setdefault(geometry, []).append((raw_base, raw_slot_bytes, cursor))
                    cursor += geometry.regions()["end"]
            cold_page_bytes = pad_up(cursor, _ALIGNMENT)
            if cold_page_bytes == 0:
                raise ValueError("TurboQuant cold-page lifecycle has no buffers")

            groups = []
            for geometry, entries in quantized.items():
                key = (index, geometry)
                hot_base = min(base for base, _, _ in entries)
                rows = [
                    ((base - hot_base) // element_bytes, slot_bytes // element_bytes, offset)
                    for base, slot_bytes, offset in entries
                ]
                constants = geometry.kernel_constants(True, torch.cuda.get_device_capability())
                buffers.constant((key, "table"), rows, torch.int64)
                buffers.constant((key, "centroids"), _centroid_table(constants))
                if geometry.mode == "fractional":
                    heads = geometry.rows // geometry.tokens_per_page
                    buffers.reserve(
                        (key, "split"), (len(entries), heads, geometry.width // 8), torch.uint8
                    )
                    buffers.reserve((key, "chosen"), (len(entries), heads))
                groups.append((geometry, hot_base, constants))
            copy_args = None
            if copied:
                word_bytes = 4 if all(value % 4 == 0 for entry in copied for value in entry) else 1
                rows = [
                    (base, slot, raw // word_bytes, offset) for base, slot, raw, offset in copied
                ]
                buffers.constant((index, "copy"), rows, torch.int64)
                copy_args = word_bytes, max(row[2] for row in rows)
            layouts.append((groups, copy_args, cold_page_bytes))

        buffers.allocate()
        metadata = []
        for index, (groups, copy_args, cold_page_bytes) in enumerate(layouts):
            launches = [
                self._quantized_launch(buffers, index, geometry, hot_base, constants)
                for geometry, hot_base, constants in groups
            ]
            if copy_args is not None:
                launches.append(self._copy_launch(buffers[index, "copy"], *copy_args))
            metadata.append(_TurboQuantColdPageMetadata(tuple(launches), cold_page_bytes))
        return tuple(metadata)

    def _group_parameters(self, geometry: _TurboQuantGeometry, device: torch.device) -> tuple:
        """Device matrices and codebooks of a geometry, shared by every KVCM of this provider."""

        key = (geometry.width, device)
        if key in self._parameters:
            return self._parameters[key]
        widths = list(geometry.instances)
        if self._mode == "fractional":
            # The high-bit group (its channels in channel order) is rotated by R_hi, the other by
            # R_lo: the diagonal blocks of one matrix.
            rotation = torch.block_diag(
                tq_math.haar_rotation(self._seed, widths[0], tq_math.ROTATION),
                tq_math.haar_rotation(self._seed, widths[1], tq_math.REGULAR_ROTATION),
            )
        else:
            rotation = torch.block_diag(*(tq_math.haar_rotation(self._seed, w) for w in widths))
        encode, decode = rotation.T, rotation
        parameters = (
            encode.to(device=device, dtype=torch.float16).contiguous(),
            decode.to(device=device, dtype=torch.bfloat16).contiguous(),
        )
        self._parameters[key] = parameters
        return parameters

    def _quantized_launch(
        self,
        buffers: KVCCBuffers,
        index: int,
        geometry: _TurboQuantGeometry,
        hot_base: int,
        encode_constants: dict[str, Any],
    ) -> _TurboQuantLaunch:
        from . import turboquant_kernels as kernels

        key = (index, geometry)
        table, centroids = buffers[key, "table"], buffers[key, "centroids"]
        device = table.device
        encode_w, decode_w = self._group_parameters(geometry, device)
        capability = torch.cuda.get_device_capability(device)
        decode_constants = geometry.kernel_constants(False, capability)
        passes = geometry.decode_passes(decode_constants.pop("HALVES", False))
        encode_args = (table, encode_w, centroids)
        launch = _TurboQuantLaunch(
            num_buffers=len(table),
            table=table,
            encode_args=encode_args,
            decode_args=(table, decode_w, centroids),
            encode_constants=encode_constants,
            decode_constants=decode_constants,
            hot_base=hot_base,
        )
        # Compile now: configure() runs at KVCM construction, not on migration. The pointer
        # arguments are compiled for 16-byte aligned addresses, which every launch checks.
        # Triton warmup accepts dtypes for aligned pointer arguments.
        pages, cold, hot = torch.int32, torch.uint8, _TORCH_DTYPES[geometry.runtime_type]
        if geometry.mode == "fractional":
            split, chosen = buffers[key, "split"], buffers[key, "chosen"]
            split.zero_()
            split[..., : split.size(-1) // _HIGH_GROUP_DIVISOR] = 0xFF
            launch.split = split
            launch.chosen = chosen.zero_()
            launch.encode_args = (*encode_args, split)
            # Order the first migration stream after split/chosen initialization on this stream.
            launch.split_event = current_cuda_stream(device.index).record_event()
            sample = (pages, cold, 1 << 20, hot)
            launch.encode_kernel = kernels._tq_encode_fractional_kernel.warmup(
                *sample, *launch.encode_args, grid=(1, 1, 1), **launch.encode_constants
            )
            launch.decode_kernels = (
                kernels._tq_decode_fractional_kernel.warmup(
                    *sample, *launch.decode_args, grid=(1, 1, 1), **launch.decode_constants
                ),
            )
            launch.split_kernel = kernels._tq_split_kernel.warmup(
                pages,
                1 << 20,
                _SPLIT_VOTE_ROWS,
                hot,
                table,
                launch.split,
                launch.chosen,
                grid=(1, 1, 1),
                **geometry.split_constants(),
            )
            kernels_to_load = [launch.encode_kernel, *launch.decode_kernels, launch.split_kernel]
        else:
            sample = (pages, cold, 1 << 20, 1 << 20, hot)
            launch.encode_kernel = kernels._tq_encode_kernel.warmup(
                *sample, *launch.encode_args, grid=(1, 1, 1), **launch.encode_constants
            )
            launch.decode_kernels = tuple(
                kernels._tq_decode_kernel.warmup(
                    *sample,
                    *launch.decode_args,
                    grid=(1, 1, 1),
                    **launch.decode_constants,
                    PASS=decode_pass,
                    HALVES=halves,
                )
                for decode_pass, halves in passes
            )
            kernels_to_load = [launch.encode_kernel, *launch.decode_kernels]
        # Load the modules now, so that an unsupported geometry fails here, not in a migration.
        for kernel in kernels_to_load:
            kernel._init_handles()
        return launch

    def _copy_launch(
        self, table: torch.Tensor, word_bytes: int, max_words: int
    ) -> _TurboQuantLaunch:
        import triton.language as tl

        from . import turboquant_kernels as kernels

        block = 2048
        constants = dict(
            UNIT=tl.int32 if word_bytes == 4 else tl.uint8,
            BLOCK=block,
            ROWS=-(-max_words // block),
            num_warps=4,
        )
        launch = _TurboQuantLaunch(
            num_buffers=len(table),
            table=table,
            encode_args=(table,),
            decode_args=(table,),
            encode_constants=constants,
            decode_constants=constants,
            copy=True,
        )
        launch.encode_kernel, decode_kernel = (
            kernels._copy_kernel.warmup(
                _ADDRESS,
                _ADDRESS,
                1 << 20,
                table,
                grid=(1, 1, 1),
                ENCODE=encode,
                UNIT=constants["UNIT"],
                BLOCK=block,
                num_warps=4,
            )
            for encode in (True, False)
        )
        launch.decode_kernels = (decode_kernel,)
        # As for the quantized launches: a module that cannot load fails here, not in a migration.
        for kernel in (launch.encode_kernel, decode_kernel):
            kernel._init_handles()
        return launch

    def _launch(
        self,
        codec_state: _ColdPageCodecState,
        lifecycle_index: int,
        cold_base: int,
        page_indices: int,
        num_pages: int,
        stream: int,
        encode: bool,
    ) -> None:
        if num_pages == 0:
            return
        if cold_base % _ALIGNMENT:
            raise ValueError("TurboQuant cold pages need a 16-byte aligned cold base address")
        metadata = codec_state.lifecycle_metadata[lifecycle_index]
        for launch in metadata.launches:
            kernels = (launch.encode_kernel,) if encode else launch.decode_kernels
            if launch.copy:
                grid = (num_pages, launch.num_buffers, launch.encode_constants["ROWS"])
                kernels[0][grid](
                    page_indices,
                    cold_base,
                    metadata.cold_page_bytes,
                    *launch.encode_args,
                    stream=stream,
                )
                continue
            constants = launch.encode_constants if encode else launch.decode_constants
            page_programs, tiles = _TurboQuantGeometry.grid(constants, num_pages)
            args = launch.encode_args if encode else launch.decode_args
            if not launch.fractional:
                for kernel in kernels:
                    kernel[(page_programs, launch.num_buffers, tiles)](
                        page_indices,
                        cold_base,
                        metadata.cold_page_bytes,
                        num_pages,
                        launch.hot_base,
                        *args,
                        stream=stream,
                    )
                continue
            # Fractional bits: one program per Page, buffer and KV head (``tiles`` heads).
            vote_rows = _SPLIT_VOTE_ROWS - launch.split_rows
            choosing = encode and vote_rows > 0
            if encode:
                self._wait_for_split(launch, stream)
            if choosing:
                # Heads whose split is not chosen yet choose it from this call's rows among the
                # first _SPLIT_VOTE_ROWS of the lifecycle, however the migrations are batched.
                tokens = constants["TILE_ROWS"]
                launch.split_kernel[(launch.num_buffers, tiles, 1)](
                    page_indices,
                    min(num_pages, -(-vote_rows // tokens)),
                    vote_rows,
                    launch.hot_base,
                    launch.table,
                    launch.split,
                    launch.chosen,
                    stream=stream,
                )
                launch.split_rows += num_pages * tokens
            try:
                for kernel in kernels:
                    kernel[(page_programs, launch.num_buffers, tiles)](
                        page_indices,
                        cold_base,
                        metadata.cold_page_bytes,
                        launch.hot_base,
                        *args,
                        stream=stream,
                    )
            finally:
                # Also when an encode fails to launch: the split kernel is queued either way.
                if choosing:
                    event = torch.cuda.Event()
                    event.record(_cuda_stream(stream, launch.table.device))
                    launch.split_event = event

    @staticmethod
    def _wait_for_split(launch: _TurboQuantLaunch, stream: int) -> None:
        """Order a fractional-bit encode after split initialization and any call that ran the split
        kernel.

        KVCacheManagerV2 runs migrations on many streams. Until the splits are chosen, a call's
        split kernel and its encodes must not overlap initialization or those of another call, or a
        Page could store a split that its codes were not encoded with. Once the recorded event has
        completed, the event is dropped and later calls do not wait.
        """
        event = launch.split_event
        if event is None:
            return
        if event.query():
            launch.split_event = None
            return
        _cuda_stream(stream, launch.table.device).wait_event(event)

    def encode_cold_pages(
        self,
        codec_state: _ColdPageCodecState,
        lifecycle_index: int,
        cold_base: int,
        page_indices: int,
        num_pages: int,
        stream: int,
    ) -> None:
        self._launch(
            codec_state, lifecycle_index, cold_base, page_indices, num_pages, stream, encode=True
        )

    def decode_cold_pages(
        self,
        codec_state: _ColdPageCodecState,
        lifecycle_index: int,
        cold_base: int,
        page_indices: int,
        num_pages: int,
        stream: int,
    ) -> None:
        self._launch(
            codec_state, lifecycle_index, cold_base, page_indices, num_pages, stream, encode=False
        )
